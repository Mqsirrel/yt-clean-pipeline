"""Local CPU runner for BS-RoFormer, Mel-Band RoFormer, and MDX-Net via audio-separator."""

from __future__ import annotations

import logging
import shutil
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from backend.config import FAST_LOCAL_MODEL, MODELS_DIR
from backend.separators.base import (
    ProgressCallback,
    SeparationCancelled,
    SeparationResult,
    chunked_separate_wav,
)

logger = logging.getLogger(__name__)


def _find_stem_file(files: list[str | Path], output_dir: Path, keyword: str) -> Path | None:
    kw = keyword.lower()
    paren_kw = f"({kw})"
    resolved: list[Path] = []
    for f in files:
        p = Path(f)
        if not p.is_absolute():
            p = output_dir / p
        if p.is_file():
            resolved.append(p)
    # Prefer exact parenthesised stem tag like "(Vocals)" over model-name substrings
    for p in resolved:
        if paren_kw in p.name.lower():
            return p
    for p in resolved:
        if kw in p.name.lower() and "(other)" not in p.name.lower() and "(instrumental)" not in p.name.lower():
            return p
    return None


class AudioSeparatorBackend:
    """Runs BS-RoFormer / Mel-Band RoFormer / MDX-Net locally with RAM-safe chunking."""

    def __init__(self, models_dir: Path | None = None) -> None:
        self.models_dir = models_dir or (MODELS_DIR / "audio_separator")
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self._cached_model_name: str | None = None
        self._separator = None
        self._lock = threading.Lock()

    def _get_separator(self, model_filename: str, output_dir: Path):
        from audio_separator.separator import Separator

        with self._lock:
            if self._separator is None or self._cached_model_name != model_filename:
                sep = Separator(
                    log_level=logging.WARNING,
                    model_file_dir=str(self.models_dir),
                    output_dir=str(output_dir),
                    output_format="FLAC",
                    normalization_threshold=0.95,
                    sample_rate=44100,
                )
                sep.load_model(model_filename=model_filename)
                self._separator = sep
                self._cached_model_name = model_filename
            else:
                self._separator.output_dir = str(output_dir)
                if getattr(self._separator, "model_instance", None) is not None:
                    self._separator.model_instance.output_dir = str(output_dir)
            return self._separator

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
        t0 = time.monotonic()
        work_dir.mkdir(parents=True, exist_ok=True)
        model_filename = FAST_LOCAL_MODEL if preset == "fast_local" else speech_model

        if cancel_event and cancel_event.is_set():
            raise SeparationCancelled("Separation cancelled")

        if progress_cb:
            progress_cb(5.0, f"Loading {model_filename}...")

        tmp_dir = Path(tempfile.mkdtemp(dir=work_dir, prefix="as_"))
        try:
            sep = self._get_separator(model_filename, tmp_dir)

            info = sf.info(audio_flac)
            duration = info.frames / max(1, info.samplerate)

            if duration <= 90.0:
                if progress_cb:
                    progress_cb(20.0, f"Removing music ({model_filename})...")
                out_files = sep.separate(str(audio_flac))
                if cancel_event and cancel_event.is_set():
                    raise SeparationCancelled("Separation cancelled")
                vocals_src = _find_stem_file(out_files, tmp_dir, "vocals")
                if vocals_src is None:
                    # Some models invert stem naming; pick first file that isn't instrumental
                    for f in out_files:
                        p = Path(f) if Path(f).is_absolute() else tmp_dir / f
                        if p.is_file() and "instrumental" not in p.name.lower():
                            vocals_src = p
                            break
                if vocals_src is None:
                    raise RuntimeError(
                        f"audio-separator did not produce a vocals stem: {out_files}"
                    )

                clean_path = work_dir / "clean.flac"
                shutil.move(str(vocals_src), str(clean_path))
                stems: dict[str, Path] = {"speech": clean_path}

                if keep_stems:
                    inst_src = _find_stem_file(out_files, tmp_dir, "instrumental") or _find_stem_file(
                        out_files, tmp_dir, "other"
                    )
                    if inst_src is not None:
                        music_path = work_dir / "music.flac"
                        shutil.move(str(inst_src), str(music_path))
                        stems["music"] = music_path
            else:
                def _run_chunk(chunk_c_t: np.ndarray, sr: int) -> dict[str, np.ndarray]:
                    chunk_dir = Path(tempfile.mkdtemp(dir=tmp_dir, prefix="chunk_"))
                    chunk_in = chunk_dir / "in.wav"
                    sf.write(chunk_in, chunk_c_t.T, sr, format="WAV", subtype="FLOAT")
                    sep.output_dir = str(chunk_dir)
                    if getattr(sep, "model_instance", None) is not None:
                        sep.model_instance.output_dir = str(chunk_dir)
                    out_files = sep.separate(str(chunk_in))
                    vocals_src = _find_stem_file(out_files, chunk_dir, "vocals")
                    if vocals_src is None:
                        raise RuntimeError(f"Missing vocals stem in chunk: {out_files}")
                    v_arr, _ = sf.read(vocals_src, dtype="float32", always_2d=True)
                    result = {"clean": v_arr.T.copy()}
                    if keep_stems:
                        inst_src = _find_stem_file(out_files, chunk_dir, "instrumental") or _find_stem_file(
                            out_files, chunk_dir, "other"
                        )
                        if inst_src is not None:
                            m_arr, _ = sf.read(inst_src, dtype="float32", always_2d=True)
                            result["music"] = m_arr.T.copy()
                    shutil.rmtree(chunk_dir, ignore_errors=True)
                    return result

                stem_paths = chunked_separate_wav(
                    input_audio=audio_flac,
                    output_dir=work_dir,
                    process_chunk_fn=_run_chunk,
                    chunk_sec=60.0,
                    overlap_sec=4.0,
                    progress_cb=progress_cb,
                    cancel_event=cancel_event,
                    stage_label=f"Removing music ({model_filename})",
                )
                clean_path = stem_paths["clean"]
                stems = {"speech": clean_path}
                if "music" in stem_paths:
                    stems["music"] = stem_paths["music"]

            if progress_cb:
                progress_cb(100.0, "Music removal complete")
            return SeparationResult(
                clean_audio=clean_path,
                stems=stems,
                engine_used="local",
                model_used=model_filename,
                elapsed_sec=round(time.monotonic() - t0, 2),
            )
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)
