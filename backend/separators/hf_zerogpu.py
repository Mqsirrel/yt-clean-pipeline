"""Free Hugging Face ZeroGPU audio separation client (no credit card required).

Uses public ZeroGPU Gradio Spaces:
- Speech + SFX (Drop Music Only): `lpeterl/sam-audio-webui` (Meta SAM Audio, prompt="music", residual)
- Speech Only (Max Voice Clarity): `TheStinger/UVR5_UI` (BS-RoFormer-Viperx-1297)
  with automatic fallback to `hugging-apps/bs-roformer-leap-audio-separator`.
"""

from __future__ import annotations

import logging
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import httpx

from backend.separators.base import (
    ProgressCallback,
    SeparationCancelled,
    SeparationResult,
)

logger = logging.getLogger(__name__)

SPACE_SAM_AUDIO = "lpeterl/sam-audio-webui"
SPACE_LEAP_ROFORMER = "hugging-apps/bs-roformer-leap-audio-separator"
SPACE_R3GM_SEP = "r3gm/Audio_separator"
SPACE_UVR_ROFORMER = "TheStinger/UVR5_UI"


def _extract_gradio_path(obj: Any) -> Path | None:
    """Normalize a Gradio file/audio return value into a local Path."""
    if obj is None:
        return None
    if isinstance(obj, Path):
        return obj if obj.is_file() else None
    if isinstance(obj, str):
        p = Path(obj)
        return p if p.is_file() else None
    if isinstance(obj, dict):
        for key in ("path", "name", "url"):
            val = obj.get(key)
            if isinstance(val, str):
                p = Path(val)
                if p.is_file():
                    return p
    return None


def _ensure_flac_44k(src: Path, dst: Path) -> Path:
    """Convert any returned audio file (wav/mp3/flac) into clean 44.1 kHz stereo FLAC."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.suffix.lower() == ".flac":
        shutil.copy2(src, dst)
        return dst
    proc = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(src),
            "-vn",
            "-ac",
            "2",
            "-ar",
            "44100",
            "-sample_fmt",
            "s32",
            "-c:a",
            "flac",
            str(dst),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )
    if proc.returncode != 0 or not dst.is_file():
        raise RuntimeError(f"Failed to normalize HF output audio: {proc.stderr.strip()}")
    return dst


class HFZeroGPUSeparator:
    """Runs audio separation on free Hugging Face ZeroGPU Spaces via gradio_client."""

    def __init__(
        self,
        hf_token: str = "",
        sam_model: str = "sam-audio-base",
        roformer_model: str = "BS-Roformer-Viperx-1297",
    ) -> None:
        self.hf_token = hf_token.strip()
        self.sam_model = sam_model or "sam-audio-base"
        self.roformer_model = roformer_model or "BS-Roformer-Viperx-1297"
        self._lock = threading.Lock()
        self._last_check_ts = 0.0
        self._last_status: tuple[bool, str] = (False, "Not checked")

    def configure(
        self,
        *,
        hf_token: str | None = None,
        sam_model: str | None = None,
        roformer_model: str | None = None,
    ) -> None:
        with self._lock:
            if hf_token is not None:
                self.hf_token = hf_token.strip()
            if sam_model is not None and sam_model.strip():
                self.sam_model = sam_model.strip()
            if roformer_model is not None and roformer_model.strip():
                self.roformer_model = roformer_model.strip()

    def _space_stage(self, space_id: str) -> tuple[str, str]:
        url = f"https://huggingface.co/api/spaces/{space_id}"
        headers = {"Authorization": f"Bearer {self.hf_token}"} if self.hf_token else {}
        with httpx.Client(timeout=8.0) as client:
            r = client.get(url, headers=headers)
            r.raise_for_status()
            data = r.json()
        rt = data.get("runtime") or {}
        stage = str(rt.get("stage") or "UNKNOWN")
        hw = str((rt.get("hardware") or {}).get("current") or "")
        return stage, hw

    def check_status(self, force: bool = False) -> tuple[bool, str]:
        """Check whether the free ZeroGPU Spaces are online and ready."""
        with self._lock:
            now = time.monotonic()
            if not force and (now - self._last_check_ts) < 60.0:
                return self._last_status

            online: list[str] = []
            try:
                st_leap, _ = self._space_stage(SPACE_LEAP_ROFORMER)
                if st_leap == "RUNNING":
                    online.append("BS-RoFormer")
            except Exception:
                try:
                    st_r3gm, _ = self._space_stage(SPACE_R3GM_SEP)
                    if st_r3gm == "RUNNING":
                        online.append("Audio-Separator")
                except Exception:
                    pass
            if self.hf_token:
                try:
                    st_sam, _ = self._space_stage(SPACE_SAM_AUDIO)
                    if st_sam == "RUNNING":
                        online.append("SAM-Audio")
                except Exception:
                    pass

            if online:
                token_note = (
                    " · HF Token Active"
                    if self.hf_token
                    else " · Free Anonymous Quota (add free HF token in Settings for more daily runs)"
                )
                self._last_status = (
                    True,
                    f"Ready ({' + '.join(online)}{token_note})",
                )
            else:
                self._last_status = (
                    False,
                    "ZeroGPU Spaces temporarily unavailable — will use Local CPU",
                )
            self._last_check_ts = now
            return self._last_status

    def _make_client(self, space_id: str, download_dir: Path):
        from gradio_client import Client

        return Client(
            space_id,
            token=self.hf_token or None,
            download_files=str(download_dir),
            verbose=False,
        )

    def _run_sam_audio(
        self,
        *,
        audio_flac: Path,
        work_dir: Path,
        keep_stems: bool,
        progress_cb: ProgressCallback | None,
    ) -> tuple[Path, dict[str, Path], str]:
        from gradio_client import handle_file

        dl_dir = work_dir / "hf_dl"
        dl_dir.mkdir(parents=True, exist_ok=True)
        if progress_cb:
            progress_cb(15.0, f"Uploading audio to Free ZeroGPU ({self.sam_model})...")
        client = self._make_client(SPACE_SAM_AUDIO, dl_dir)
        if progress_cb:
            progress_cb(35.0, "Removing music on Free ZeroGPU (Meta SAM Audio)...")
        res = client.predict(
            model_name=self.sam_model,
            audio_path=handle_file(str(audio_flac)),
            video_path=None,
            prompt="music",
            chunk_duration=30,
            api_name="/process",
        )
        # Returns (isolated_target_music, background_residual_speech_sfx, status_text)
        if not isinstance(res, (list, tuple)) or len(res) < 2:
            raise RuntimeError(f"Unexpected SAM Audio response: {res}")

        music_raw = _extract_gradio_path(res[0])
        clean_raw = _extract_gradio_path(res[1])
        if clean_raw is None:
            raise RuntimeError(
                f"SAM Audio did not return a residual audio file (status: {res[2] if len(res) > 2 else 'unknown'})"
            )

        clean_path = _ensure_flac_44k(clean_raw, work_dir / "clean.flac")
        stems: dict[str, Path] = {}
        if keep_stems and music_raw is not None:
            stems["music"] = _ensure_flac_44k(music_raw, work_dir / "music.flac")
        return clean_path, stems, f"{self.sam_model} ({SPACE_SAM_AUDIO})"

    def _run_roformer_uvr(
        self,
        *,
        audio_flac: Path,
        work_dir: Path,
        keep_stems: bool,
        progress_cb: ProgressCallback | None,
    ) -> tuple[Path, dict[str, Path], str]:
        from gradio_client import handle_file

        dl_dir = work_dir / "hf_dl_uvr"
        dl_dir.mkdir(parents=True, exist_ok=True)
        if progress_cb:
            progress_cb(15.0, f"Uploading audio to Free ZeroGPU ({self.roformer_model})...")
        client = self._make_client(SPACE_UVR_ROFORMER, dl_dir)
        if progress_cb:
            progress_cb(35.0, f"Isolating vocals on Free ZeroGPU ({self.roformer_model})...")

        res = client.predict(
            audio=handle_file(str(audio_flac)),
            model_key=self.roformer_model,
            out_format="flac",
            segment_size=256,
            override_seg_size=False,
            overlap=4,
            batch_size=1,
            norm_thresh=0.9,
            amp_thresh=0.7,
            single_stem="",
            api_name="/roformer_separator",
        )
        if not isinstance(res, (list, tuple)) or len(res) < 2:
            raise RuntimeError(f"Unexpected UVR5 ZeroGPU response: {res}")

        p1 = _extract_gradio_path(res[0])
        p2 = _extract_gradio_path(res[1])
        candidates = [p for p in (p1, p2) if p is not None]
        if not candidates:
            raise RuntimeError("UVR5 ZeroGPU returned no audio files.")

        vocals_raw = None
        music_raw = None
        for p in candidates:
            low = p.name.lower()
            if "vocal" in low:
                vocals_raw = p
            elif "instrument" in low or "other" in low:
                music_raw = p
        if vocals_raw is None:
            # Default stem order in UVR5_UI for BS-Roformer-Viperx-1297 is (Vocals, Instrumental)
            vocals_raw = candidates[0]
            if len(candidates) > 1 and music_raw is None:
                music_raw = candidates[1]

        clean_path = _ensure_flac_44k(vocals_raw, work_dir / "clean.flac")
        stems: dict[str, Path] = {}
        if keep_stems and music_raw is not None:
            stems["music"] = _ensure_flac_44k(music_raw, work_dir / "music.flac")
        return clean_path, stems, f"{self.roformer_model} ({SPACE_UVR_ROFORMER})"

    def _run_roformer_leap(
        self,
        *,
        audio_flac: Path,
        work_dir: Path,
        keep_stems: bool,
        progress_cb: ProgressCallback | None,
    ) -> tuple[Path, dict[str, Path], str]:
        from gradio_client import handle_file

        dl_dir = work_dir / "hf_dl_leap"
        dl_dir.mkdir(parents=True, exist_ok=True)
        if progress_cb:
            progress_cb(25.0, "Using backup Free ZeroGPU (BS-RoFormer Leap)...")
        client = self._make_client(SPACE_LEAP_ROFORMER, dl_dir)
        res = client.predict(
            audio_file=handle_file(str(audio_flac)),
            variant="Standard — Vocals",
            api_name="/separate",
        )
        if not isinstance(res, (list, tuple)) or len(res) < 2:
            raise RuntimeError(f"Unexpected Leap RoFormer response: {res}")

        vocals_raw = _extract_gradio_path(res[0])
        music_raw = _extract_gradio_path(res[1])
        if vocals_raw is None:
            raise RuntimeError("Backup BS-RoFormer Space returned no vocals file.")

        clean_path = _ensure_flac_44k(vocals_raw, work_dir / "clean.flac")
        stems: dict[str, Path] = {}
        if keep_stems and music_raw is not None:
            stems["music"] = _ensure_flac_44k(music_raw, work_dir / "music.flac")
        return clean_path, stems, f"BS-RoFormer ({SPACE_LEAP_ROFORMER})"

    def separate(
        self,
        *,
        audio_flac: Path,
        preset: str,
        work_dir: Path,
        sfx_gain: float = 1.0,
        keep_stems: bool = False,
        speech_model: str = "",
        progress_cb: ProgressCallback | None = None,
        cancel_event: threading.Event | None = None,
    ) -> SeparationResult:
        if cancel_event and cancel_event.is_set():
            raise SeparationCancelled("Separation cancelled")

        t0 = time.monotonic()
        work_dir.mkdir(parents=True, exist_ok=True)

        if preset == "speech_sfx":
            clean_path, stems, model_used = self._run_sam_audio(
                audio_flac=audio_flac,
                work_dir=work_dir,
                keep_stems=keep_stems,
                progress_cb=progress_cb,
            )
        else:
            try:
                clean_path, stems, model_used = self._run_roformer_leap(
                    audio_flac=audio_flac,
                    work_dir=work_dir,
                    keep_stems=keep_stems,
                    progress_cb=progress_cb,
                )
            except Exception as primary_exc:
                if cancel_event and cancel_event.is_set():
                    raise SeparationCancelled("Separation cancelled") from primary_exc
                logger.warning(
                    "Primary ZeroGPU Space (%s) failed (%s); trying backup Space (%s)",
                    SPACE_LEAP_ROFORMER,
                    primary_exc,
                    SPACE_UVR_ROFORMER,
                )
                clean_path, stems, model_used = self._run_roformer_uvr(
                    audio_flac=audio_flac,
                    work_dir=work_dir,
                    keep_stems=keep_stems,
                    progress_cb=progress_cb,
                )

        if cancel_event and cancel_event.is_set():
            raise SeparationCancelled("Separation cancelled")

        if progress_cb:
            progress_cb(100.0, "Free ZeroGPU separation complete")

        return SeparationResult(
            clean_audio=clean_path,
            stems=stems,
            engine_used="hf_zerogpu",
            model_used=model_used,
            elapsed_sec=round(time.monotonic() - t0, 2),
        )
