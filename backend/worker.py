"""Pipelined async job orchestrator with SSE event broadcasting."""

from __future__ import annotations

import asyncio
import logging
import shutil
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from backend import downloader, media
from backend.config import CACHE_DIR, CLOUD_MODE, WORK_DIR, SettingsManager
from backend.db import JobStore
from backend.separators.base import PRESETS, SeparationCancelled, SeparationResult
from backend.separators.colab_gpu import ColabGPUSeparator

logger = logging.getLogger(__name__)


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


class EventBroadcaster:
    """Pub/sub queue manager for Server-Sent Events."""

    def __init__(self) -> None:
        self._subscribers: set[asyncio.Queue[dict[str, Any]]] = set()

    def subscribe(self) -> asyncio.Queue[dict[str, Any]]:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=256)
        self._subscribers.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue[dict[str, Any]]) -> None:
        self._subscribers.discard(q)

    def publish(self, event: dict[str, Any]) -> None:
        for q in list(self._subscribers):
            if q.full():
                try:
                    q.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            try:
                q.put_nowait(event)
            except asyncio.QueueFull:
                pass


class PipelineWorker:
    """Runs downloads concurrently while keeping local CPU inference single-file."""

    def __init__(self, store: JobStore, settings_mgr: SettingsManager) -> None:
        self.store = store
        self.settings_mgr = settings_mgr
        self.events = EventBroadcaster()

        self.download_sem = asyncio.Semaphore(2)
        self.local_sep_sem = asyncio.Semaphore(1)
        self.colab_sep_sem = asyncio.Semaphore(1)
        self.hf_sep_sem = asyncio.Semaphore(2)
        self.modal_sep_sem = asyncio.Semaphore(4)

        init_s = settings_mgr.get()
        self.audio_sep = None
        self.bandit_sep = None
        self.colab_sep = ColabGPUSeparator(
            gpu_tier=init_s.colab_gpu_tier,
            idle_timeout_sec=init_s.colab_idle_timeout_min * 60,
            use_drive_cache=init_s.colab_use_drive_cache,
            session_name=init_s.colab_session_name,
        )
        self.hf_sep = None
        self.modal_client = None

        self._tasks: dict[str, asyncio.Task[None]] = {}
        self._cancel_events: dict[str, threading.Event] = {}

    def _get_local_audio_sep(self):
        if self.audio_sep is None:
            from backend.separators.audio_sep import AudioSeparatorBackend

            self.audio_sep = AudioSeparatorBackend()
        return self.audio_sep

    def _get_local_bandit(self):
        if self.bandit_sep is None:
            from backend.separators.bandit_dnr import BanditDnrSeparator

            self.bandit_sep = BanditDnrSeparator()
        return self.bandit_sep

    def _get_hf_sep(self):
        s = self.settings_mgr.get()
        if self.hf_sep is None:
            from backend.separators.hf_zerogpu import HFZeroGPUSeparator

            self.hf_sep = HFZeroGPUSeparator(
                hf_token=s.hf_token,
                sam_model=s.hf_sam_model,
                roformer_model=s.hf_roformer_model,
            )
        return self.hf_sep

    def _get_modal_client(self):
        s = self.settings_mgr.get()
        if self.modal_client is None or self.modal_client.app_name != s.modal_app_name:
            from backend.separators.modal_client import ModalSeparatorClient

            self.modal_client = ModalSeparatorClient(s.modal_app_name)
        return self.modal_client

    def refresh_remote_clients(self) -> None:
        s = self.settings_mgr.get()
        self.colab_sep.configure(
            gpu_tier=s.colab_gpu_tier,
            idle_timeout_sec=s.colab_idle_timeout_min * 60,
            use_drive_cache=s.colab_use_drive_cache,
            session_name=s.colab_session_name,
        )
        if self.hf_sep is not None:
            self.hf_sep.configure(
                hf_token=s.hf_token,
                sam_model=s.hf_sam_model,
                roformer_model=s.hf_roformer_model,
            )
        if self.modal_client is not None and self.modal_client.app_name != s.modal_app_name:
            from backend.separators.modal_client import ModalSeparatorClient

            self.modal_client = ModalSeparatorClient(s.modal_app_name)

    def refresh_modal_client(self) -> None:
        self.refresh_remote_clients()

    async def _emit_job(self, job: dict[str, Any] | None) -> None:
        if job is not None:
            self.events.publish({"type": "job_update", "job": job})

    async def _set_progress(
        self,
        job_id: str,
        *,
        status: str | None = None,
        progress: float | None = None,
        stage_detail: str | None = None,
        **extra: Any,
    ) -> dict[str, Any] | None:
        fields: dict[str, Any] = dict(extra)
        if status is not None:
            fields["status"] = status
        if progress is not None:
            fields["progress"] = round(float(progress), 1)
        if stage_detail is not None:
            fields["stage_detail"] = stage_detail
        updated = await self.store.update_job(job_id, **fields)
        await self._emit_job(updated)
        return updated

    def enqueue(self, job_id: str) -> None:
        cancel_ev = threading.Event()
        self._cancel_events[job_id] = cancel_ev
        task = asyncio.create_task(self._run_job(job_id, cancel_ev))
        self._tasks[job_id] = task
        task.add_done_callback(lambda _t: self._cleanup_task(job_id))

    def _cleanup_task(self, job_id: str) -> None:
        self._tasks.pop(job_id, None)
        self._cancel_events.pop(job_id, None)

    async def cancel_job(self, job_id: str) -> dict[str, Any] | None:
        ev = self._cancel_events.get(job_id)
        if ev is not None:
            ev.set()
        task = self._tasks.get(job_id)
        if task is not None and not task.done():
            task.cancel()
        return await self._set_progress(
            job_id,
            status="cancelled",
            stage_detail="Cancelled",
            error_message="",
        )

    async def retry_job(self, job_id: str) -> dict[str, Any] | None:
        job = await self.store.get_job(job_id)
        if not job:
            return None
        updated = await self._set_progress(
            job_id,
            status="queued",
            progress=0.0,
            stage_detail="Queued",
            error_message="",
        )
        self.enqueue(job_id)
        return updated

    async def rerun_job(
        self, job_id: str, new_preset: str, engine: str | None = None
    ) -> dict[str, Any] | None:
        src_job = await self.store.get_job(job_id)
        if not src_job:
            return None
        if new_preset not in PRESETS:
            raise ValueError(f"Unknown preset: {new_preset}")

        cached_video = src_job.get("source_video_path") or ""
        if not cached_video or not Path(cached_video).is_file():
            cached_video = ""

        new_job = await self.store.create_job(
            source_type=src_job["source_type"],
            url=src_job["url"],
            video_id=src_job["video_id"],
            title=src_job["title"],
            channel=src_job["channel"],
            thumbnail_url=src_job["thumbnail_url"],
            duration_sec=src_job["duration_sec"],
            preset=new_preset,
            engine_requested=engine or src_job["engine_requested"],
            resolution=src_job["resolution"],
            status="queued",
            stage_detail="Queued (cached source)" if cached_video else "Queued",
            source_video_path=cached_video,
        )
        await self._emit_job(new_job)
        self.enqueue(new_job["id"])
        return new_job

    async def shutdown(self) -> None:
        for ev in self._cancel_events.values():
            ev.set()
        for task in list(self._tasks.values()):
            task.cancel()
        if self._tasks:
            await asyncio.gather(*self._tasks.values(), return_exceptions=True)
        await asyncio.to_thread(self.colab_sep.shutdown)

    async def _run_job(self, job_id: str, cancel_ev: threading.Event) -> None:
        loop = asyncio.get_running_loop()
        t_start = time.monotonic()
        last_emit = [0.0, -1.0]  # [timestamp, pct]

        def make_thread_cb(status: str, start_pct: float, span_pct: float):
            def _cb(local_pct: float, detail: str) -> None:
                if cancel_ev.is_set():
                    return
                overall = start_pct + (max(0.0, min(100.0, local_pct)) / 100.0) * span_pct
                now = time.monotonic()
                if (
                    local_pct >= 99.0
                    or (now - last_emit[0]) >= 0.4
                    or abs(overall - last_emit[1]) >= 3.0
                ):
                    last_emit[0] = now
                    last_emit[1] = overall
                    asyncio.run_coroutine_threadsafe(
                        self._set_progress(
                            job_id, status=status, progress=overall, stage_detail=detail
                        ),
                        loop,
                    )

            return _cb

        try:
            job = await self.store.get_job(job_id)
            if not job:
                return

            settings = self.settings_mgr.get()
            work_dir = WORK_DIR / job_id
            work_dir.mkdir(parents=True, exist_ok=True)

            # ------------------------------------------------------------------
            # Stage 1: Download source video (0% -> 30%)
            # ------------------------------------------------------------------
            source_video = Path(job["source_video_path"]) if job.get("source_video_path") else None
            if (source_video is None or not source_video.is_file()) and job["source_type"] == "youtube":
                # Check DB cache by video_id + resolution first
                if job.get("video_id"):
                    cached_row = await self.store.find_cached_source(
                        job["video_id"], job["resolution"]
                    )
                    if cached_row:
                        source_video = Path(cached_row["source_video_path"])
                        await self._set_progress(
                            job_id,
                            status="downloading",
                            progress=28.0,
                            stage_detail="Using cached source video",
                            source_video_path=str(source_video),
                        )

            if source_video is None or not source_video.is_file():
                if job["source_type"] != "youtube":
                    raise RuntimeError("Uploaded source file is missing from disk.")
                async with self.download_sem:
                    if cancel_ev.is_set():
                        raise downloader.DownloadCancelled()
                    await self._set_progress(
                        job_id,
                        status="downloading",
                        progress=2.0,
                        stage_detail="Starting download...",
                    )
                    dl = await downloader.download_video(
                        url=job["url"],
                        video_id=job.get("video_id") or "",
                        resolution=job["resolution"],
                        cache_dir=CACHE_DIR,
                        cookies_browser=settings.cookies_browser,
                        progress_cb=make_thread_cb("downloading", 2.0, 28.0),
                        cancel_event=cancel_ev,
                    )
                    source_video = dl.video_path
                    update_fields: dict[str, Any] = {
                        "source_video_path": str(source_video),
                        "video_id": dl.video_id or job.get("video_id") or "",
                    }
                    if dl.title and (not job.get("title") or job["title"] == job["url"]):
                        update_fields["title"] = dl.title
                    if dl.channel and not job.get("channel"):
                        update_fields["channel"] = dl.channel
                    if dl.duration_sec > 0 and not job.get("duration_sec"):
                        update_fields["duration_sec"] = dl.duration_sec
                    if dl.thumbnail_url and not job.get("thumbnail_url"):
                        update_fields["thumbnail_url"] = dl.thumbnail_url
                    job = await self._set_progress(
                        job_id,
                        progress=30.0,
                        stage_detail="Download complete",
                        **update_fields,
                    ) or job

            if cancel_ev.is_set():
                raise SeparationCancelled()

            # ------------------------------------------------------------------
            # Stage 2: Probe & Extract Audio (30% -> 40%)
            # ------------------------------------------------------------------
            media_info = await media.probe_media(source_video)
            if not media_info.has_audio:
                raise RuntimeError("This video has no audio track.")

            if media_info.duration_sec > 0 and not job.get("duration_sec"):
                await self._set_progress(job_id, duration_sec=media_info.duration_sec)

            preset = job["preset"]
            engine_req = job["engine_requested"]
            is_colab_req = engine_req in ("colab", "colab_gpu")
            try_colab = is_colab_req or (engine_req == "auto" and preset != "fast_local")

            source_audio = work_dir / "source_44k.flac"
            orig_preview_m4a = work_dir / "original_audio.m4a"
            native_audio: Path | None = None

            if try_colab:
                await self._set_progress(
                    job_id,
                    status="extracting",
                    progress=32.0,
                    stage_detail="Extracting native audio track...",
                )
                native_audio = await media.extract_audio_passthrough(source_video, work_dir)
                if native_audio is not None:
                    await media.prepare_browser_audio(native_audio, orig_preview_m4a)
                    await self._set_progress(
                        job_id,
                        status="extracting",
                        progress=40.0,
                        stage_detail="Audio ready (lossless stream copy)",
                        source_audio_path=str(native_audio),
                    )

            if native_audio is None and not source_audio.is_file():
                await self._set_progress(
                    job_id,
                    status="extracting",
                    progress=32.0,
                    stage_detail="Extracting lossless audio...",
                )
                await media.extract_audio_flac(source_video, source_audio, sample_rate=44100)
                await media.prepare_browser_audio(source_audio, orig_preview_m4a)
                await self._set_progress(
                    job_id,
                    status="extracting",
                    progress=40.0,
                    stage_detail="Audio extracted",
                    source_audio_path=str(source_audio),
                )

            if cancel_ev.is_set():
                raise SeparationCancelled()

            # ------------------------------------------------------------------
            # Stage 3: Neural Music Removal (40% -> 88%)
            # ------------------------------------------------------------------
            self.refresh_remote_clients()

            sep_work = work_dir / "sep"
            sep_res: SeparationResult | None = None
            sep_cb = make_thread_cb("separating", 40.0, 48.0)

            # 1) Primary GPU: Google Colab GPU (`colab` CLI, auto-wake + auto-stop)
            if try_colab:
                try:
                    async with self.colab_sep_sem:
                        if cancel_ev.is_set():
                            raise SeparationCancelled()
                        await self._set_progress(
                            job_id,
                            status="separating",
                            progress=42.0,
                            stage_detail=f"Connecting to Colab {settings.colab_gpu_tier} GPU...",
                        )
                        sep_res = await asyncio.to_thread(
                            self.colab_sep.separate,
                            audio_flac=source_audio,
                            native_audio=native_audio,
                            preset=preset,
                            work_dir=sep_work,
                            sfx_gain=settings.sfx_gain,
                            keep_stems=settings.keep_stems,
                            speech_model=settings.speech_only_model,
                            speech_sfx_model=settings.speech_sfx_model,
                            loudnorm=settings.loudnorm,
                            progress_cb=sep_cb,
                            cancel_event=cancel_ev,
                        )
                except SeparationCancelled:
                    raise
                except Exception as exc:
                    if is_colab_req or CLOUD_MODE:
                        raise
                    logger.warning("Colab GPU unavailable (%s); falling back to Local CPU", exc)
                    await self._set_progress(
                        job_id,
                        status="separating",
                        progress=41.0,
                        stage_detail="Colab GPU unavailable — falling back to Local CPU...",
                    )
                    sep_res = None

            if sep_res is None and not source_audio.is_file():
                if CLOUD_MODE:
                    raise RuntimeError(
                        "Local CPU fallback is disabled in cloud mode; check Colab GPU auth/status."
                    )
                await media.extract_audio_flac(source_video, source_audio, sample_rate=44100)

            # 2) Optional explicit Hugging Face ZeroGPU
            if sep_res is None and engine_req == "hf_zerogpu":
                async with self.hf_sep_sem:
                    if cancel_ev.is_set():
                        raise SeparationCancelled()
                    await self._set_progress(
                        job_id,
                        status="separating",
                        progress=42.0,
                        stage_detail="Sending audio to Free HF ZeroGPU...",
                    )
                    hf_sep = self._get_hf_sep()
                    sep_res = await asyncio.to_thread(
                        hf_sep.separate,
                        audio_flac=source_audio,
                        preset=preset,
                        work_dir=sep_work,
                        sfx_gain=settings.sfx_gain,
                        keep_stems=settings.keep_stems,
                        speech_model=settings.speech_only_model,
                        progress_cb=sep_cb,
                        cancel_event=cancel_ev,
                    )

            # 2) Optional Modal GPU if explicitly requested
            if sep_res is None and engine_req == "modal":
                modal_client = self._get_modal_client()
                ok, reason = await asyncio.to_thread(modal_client.check_status, False, False)
                if not ok:
                    raise RuntimeError(f"Modal GPU selected but unavailable: {reason}")
                async with self.modal_sep_sem:
                    await self._set_progress(
                        job_id,
                        status="separating",
                        progress=42.0,
                        stage_detail="Sending audio to Modal L4 GPU...",
                    )
                    sep_res = await asyncio.to_thread(
                        modal_client.separate,
                        audio_flac=source_audio,
                        preset=preset,
                        work_dir=sep_work,
                        sfx_gain=settings.sfx_gain,
                        keep_stems=settings.keep_stems,
                        speech_model=settings.speech_only_model,
                        progress_cb=sep_cb,
                        cancel_event=cancel_ev,
                    )

            if sep_res is None:
                if CLOUD_MODE:
                    raise RuntimeError(
                        "Local CPU fallback is disabled in cloud mode; check Colab GPU auth/status."
                    )
                async with self.local_sep_sem:
                    if cancel_ev.is_set():
                        raise SeparationCancelled()
                    backend = self._get_local_bandit() if preset == "speech_sfx" else self._get_local_audio_sep()
                    await self._set_progress(
                        job_id,
                        status="separating",
                        progress=42.0,
                        stage_detail=f"Running {PRESETS[preset].short_label} locally on CPU...",
                    )
                    sep_res = await asyncio.to_thread(
                        backend.separate,
                        audio_flac=source_audio,
                        preset=preset,
                        work_dir=sep_work,
                        sfx_gain=settings.sfx_gain,
                        keep_stems=settings.keep_stems,
                        speech_model=settings.speech_only_model,
                        progress_cb=sep_cb,
                        cancel_event=cancel_ev,
                    )

            if cancel_ev.is_set():
                raise SeparationCancelled()

            # ------------------------------------------------------------------
            # Stage 4: Loudnorm + Lossless Video Remux (88% -> 100%)
            # ------------------------------------------------------------------
            await self._set_progress(
                job_id,
                status="remuxing",
                progress=90.0,
                stage_detail="Remuxing clean audio onto original video...",
                clean_audio_path=str(sep_res.clean_audio),
                engine_used=sep_res.engine_used,
                model_used=sep_res.model_used,
            )

            clean_preview_m4a = work_dir / "clean_audio.m4a"
            await media.prepare_browser_audio(sep_res.clean_audio, clean_preview_m4a)

            out_dir = Path(settings.output_dir).expanduser()
            out_dir.mkdir(parents=True, exist_ok=True)
            safe_title = media.sanitize_filename(job.get("title") or "cleaned_video")
            base_out = out_dir / f"{safe_title} [{preset}]"
            # Prevent overwriting an earlier export with the same title/preset
            candidate = base_out
            counter = 2
            while any(candidate.with_suffix(ext).exists() for ext in (".mp4", ".mkv", ".m4a")):
                candidate = out_dir / f"{safe_title} [{preset}] ({counter})"
                counter += 1

            final_out = await media.normalize_and_remux(
                original_media=source_video,
                clean_audio=sep_res.clean_audio,
                output_path=candidate,
                audio_only=(job["resolution"] == "audio_only"),
                loudnorm=settings.loudnorm,
                already_normalized=sep_res.already_normalized,
            )

            stems_dir_str = ""
            if settings.keep_stems and sep_res.stems:
                stems_dest = out_dir / f"{candidate.name}_stems"
                stems_dest.mkdir(parents=True, exist_ok=True)
                for s_name, s_path in sep_res.stems.items():
                    if s_path.is_file():
                        shutil.copy2(s_path, stems_dest / f"{s_name}{s_path.suffix or '.flac'}")
                stems_dir_str = str(stems_dest)

            # Remove heavy intermediate audio files; keep lightweight .m4a previews for instant A/B
            source_audio.unlink(missing_ok=True)
            if native_audio is not None:
                native_audio.unlink(missing_ok=True)
            shutil.rmtree(sep_work, ignore_errors=True)
            if not settings.keep_source_cache and job["source_type"] == "youtube":
                source_video.unlink(missing_ok=True)

            elapsed = round(time.monotonic() - t_start, 2)
            await self._set_progress(
                job_id,
                status="done",
                progress=100.0,
                stage_detail=f"Ready ({elapsed:.1f}s · {sep_res.engine_used.upper()})",
                output_path=str(final_out),
                clean_audio_path=str(clean_preview_m4a),
                source_audio_path=str(orig_preview_m4a),
                stems_dir=stems_dir_str,
                processing_sec=elapsed,
                completed_at=_utcnow(),
            )

        except (asyncio.CancelledError, downloader.DownloadCancelled, SeparationCancelled):
            await self._set_progress(
                job_id,
                status="cancelled",
                stage_detail="Cancelled",
            )
        except Exception as exc:
            logger.exception("Job %s failed", job_id)
            await self._set_progress(
                job_id,
                status="error",
                stage_detail="Failed",
                error_message=str(exc),
            )
