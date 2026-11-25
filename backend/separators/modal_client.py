"""Async/sync Modal GPU client with status probing and graceful local fallback."""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path

from backend.separators.base import (
    ProgressCallback,
    SeparationCancelled,
    SeparationResult,
)


def has_modal_credentials() -> bool:
    """Return True if Modal CLI token or env vars are configured on this machine."""
    if os.environ.get("MODAL_TOKEN_ID") and os.environ.get("MODAL_TOKEN_SECRET"):
        return True
    toml_path = Path.home() / ".modal.toml"
    return toml_path.is_file() and toml_path.stat().st_size > 10


class ModalSeparatorClient:
    """Calls the deployed Modal MusicRemoverWorker L4 GPU endpoint."""

    def __init__(self, app_name: str = "yt-clean-pipeline-gpu") -> None:
        self.app_name = app_name
        self._lock = threading.Lock()
        self._last_check_ts = 0.0
        self._last_status: tuple[bool, str] = (False, "Not checked")

    def check_status(self, force: bool = False, live_ping: bool = False) -> tuple[bool, str]:
        """Check whether Modal credentials exist and the deployed worker is reachable."""
        with self._lock:
            now = time.monotonic()
            if not force and not live_ping and (now - self._last_check_ts) < 60.0:
                return self._last_status

            if not has_modal_credentials():
                self._last_status = (False, "Not linked (run: uv run modal setup)")
                self._last_check_ts = now
                return self._last_status

            try:
                import modal

                cls = modal.Cls.from_name(self.app_name, "MusicRemoverWorker")
                if live_ping:
                    info = cls().health.remote()
                    gpu_name = info.get("gpu", "L4")
                    self._last_status = (True, f"Connected ({gpu_name})")
                else:
                    # Lookup succeeds only when deployed
                    cls.hydrate()
                    self._last_status = (True, "Ready (Modal L4 GPU)")
            except Exception as exc:
                msg = str(exc)
                if "not found" in msg.lower():
                    self._last_status = (
                        False,
                        "Not deployed (run: uv run modal deploy modal_worker.py)",
                    )
                else:
                    self._last_status = (False, f"Unavailable: {msg[:100]}")
            self._last_check_ts = now
            return self._last_status

    def separate(
        self,
        *,
        audio_flac: Path,
        preset: str,
        work_dir: Path,
        sfx_gain: float = 1.0,
        keep_stems: bool = False,
        speech_model: str = "vocals_mel_band_roformer.ckpt",
        progress_cb: ProgressCallback | None = None,
        cancel_event: threading.Event | None = None,
    ) -> SeparationResult:
        import modal

        if cancel_event and cancel_event.is_set():
            raise SeparationCancelled("Separation cancelled")

        t0 = time.monotonic()
        work_dir.mkdir(parents=True, exist_ok=True)
        if progress_cb:
            progress_cb(10.0, "Waking Modal L4 GPU & uploading audio...")

        flac_bytes = audio_flac.read_bytes()
        cls = modal.Cls.from_name(self.app_name, "MusicRemoverWorker")
        worker = cls()

        if progress_cb:
            progress_cb(30.0, "Removing music on Modal L4 GPU...")

        result = worker.separate_audio.remote(
            flac_bytes=flac_bytes,
            preset=preset,
            sfx_gain=float(sfx_gain),
            speech_model=speech_model,
            keep_stems=keep_stems,
        )

        if cancel_event and cancel_event.is_set():
            raise SeparationCancelled("Separation cancelled")

        if progress_cb:
            progress_cb(90.0, "Downloading cleaned audio from Modal...")

        clean_path = work_dir / "clean.flac"
        clean_path.write_bytes(result["clean_flac"])

        stems: dict[str, Path] = {}
        if keep_stems:
            for stem_key, field in [
                ("speech", "speech_flac"),
                ("sfx", "sfx_flac"),
                ("music", "music_flac"),
            ]:
                if field in result and result[field]:
                    p = work_dir / f"{stem_key}.flac"
                    p.write_bytes(result[field])
                    stems[stem_key] = p

        if progress_cb:
            progress_cb(100.0, "Modal GPU separation complete")

        return SeparationResult(
            clean_audio=clean_path,
            stems=stems,
            engine_used="modal",
            model_used=str(result.get("model_used") or preset),
            elapsed_sec=round(float(result.get("gpu_seconds") or (time.monotonic() - t0)), 2),
        )
