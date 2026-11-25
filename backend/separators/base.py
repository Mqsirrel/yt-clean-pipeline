"""Base protocol, preset registry, and RAM-safe chunked overlap-add helper."""

from __future__ import annotations

import gc
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Protocol

if TYPE_CHECKING:
    import numpy as np


class SeparationCancelled(Exception):
    """Raised when separation is cancelled by the user."""


@dataclass(frozen=True)
class PresetInfo:
    id: str
    label: str
    short_label: str
    description: str
    default_model: str


PRESETS: dict[str, PresetInfo] = {
    "speech_sfx": PresetInfo(
        id="speech_sfx",
        label="Speech + SFX (Drop Music Only)",
        short_label="Speech + SFX",
        description="BandIt Plus DnR 3-stem separation: removes background music while keeping dialogue and sound effects.",
        default_model="model_bandit_plus_dnr_sdr_11.47.chpt",
    ),
    "speech_only": PresetInfo(
        id="speech_only",
        label="Speech Only (Max Voice Clarity)",
        short_label="Speech Only",
        description="BS/Mel-Band RoFormer vocal isolation: cleanest voice with virtually zero music or background bleed.",
        default_model="vocals_mel_band_roformer.ckpt",
    ),
    "fast_local": PresetInfo(
        id="fast_local",
        label="Fast Local (Quick Offline)",
        short_label="Fast Local",
        description="MDX-Net ONNX vocal isolation: 4-6x faster on local CPU while remaining clean.",
        default_model="Kim_Vocal_2.onnx",
    ),
}


@dataclass
class SeparationResult:
    clean_audio: Path
    stems: dict[str, Path] = field(default_factory=dict)
    engine_used: str = "local"
    model_used: str = ""
    elapsed_sec: float = 0.0
    already_normalized: bool = False


ProgressCallback = Callable[[float, str], None]


class SeparatorBackend(Protocol):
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
    ) -> SeparationResult: ...


def chunked_separate_wav(
    *,
    input_audio: Path,
    output_dir: Path,
    process_chunk_fn: Callable[[np.ndarray, int], dict[str, np.ndarray]],
    chunk_sec: float = 60.0,
    overlap_sec: float = 4.0,
    progress_cb: ProgressCallback | None = None,
    cancel_event: threading.Event | None = None,
    stage_label: str = "Removing music",
) -> dict[str, Path]:
    """
    Process a stereo audio file in overlapping Hann-windowed chunks so peak RAM stays
    bounded on 7.5 GiB machines, writing each resulting stem as a 24-bit FLAC file.

    `process_chunk_fn(chunk_audio_channels_x_samples, sample_rate)` returns a dict of
    `{stem_name: np.ndarray}` with shape `(channels, samples)` matching the chunk length.
    """
    import numpy as np
    import soundfile as sf

    output_dir.mkdir(parents=True, exist_ok=True)
    info = sf.info(input_audio)
    sr = info.samplerate
    total_frames = info.frames
    channels = max(2, info.channels)

    chunk_frames = max(1, int(round(chunk_sec * sr)))
    overlap_frames = max(0, int(round(overlap_sec * sr)))
    if overlap_frames * 2 >= chunk_frames:
        overlap_frames = max(0, chunk_frames // 4)
    hop_frames = max(1, chunk_frames - overlap_frames)

    # Single-chunk fast path
    if total_frames <= chunk_frames or overlap_frames == 0:
        if cancel_event and cancel_event.is_set():
            raise SeparationCancelled("Separation cancelled")
        audio, sr = sf.read(input_audio, dtype="float32", always_2d=True)
        if audio.shape[1] == 1:
            audio = np.repeat(audio, 2, axis=1)
        elif audio.shape[1] > 2:
            audio = audio[:, :2]
        if progress_cb:
            progress_cb(15.0, f"{stage_label} (single pass)...")
        stems = process_chunk_fn(audio.T.copy(), sr)
        out_paths: dict[str, Path] = {}
        for stem_name, stem_arr in stems.items():
            out_path = output_dir / f"{stem_name}.flac"
            sf.write(out_path, stem_arr.T, sr, format="FLAC", subtype="PCM_24")
            out_paths[stem_name] = out_path
        if progress_cb:
            progress_cb(100.0, f"{stage_label} complete")
        del audio, stems
        gc.collect()
        return out_paths

    # Build start offsets covering [0, total_frames)
    starts: list[int] = []
    pos = 0
    while pos < total_frames:
        starts.append(pos)
        if pos + chunk_frames >= total_frames:
            break
        pos += hop_frames

    # Accumulators allocated lazily once stem names are known
    accum_stems: dict[str, np.ndarray] = {}
    weight_sum = np.zeros(total_frames, dtype=np.float32)

    # Smooth raised-cosine (Hann) taper on overlapped edges
    taper = np.hanning(2 * overlap_frames).astype(np.float32)
    fade_in = taper[:overlap_frames]
    fade_out = taper[overlap_frames:]

    with sf.SoundFile(input_audio, "r") as f:
        num_chunks = len(starts)
        for idx, start in enumerate(starts):
            if cancel_event and cancel_event.is_set():
                raise SeparationCancelled("Separation cancelled")

            end = min(total_frames, start + chunk_frames)
            read_len = end - start
            f.seek(start)
            chunk = f.read(read_len, dtype="float32", always_2d=True)
            if chunk.shape[1] == 1:
                chunk = np.repeat(chunk, 2, axis=1)
            elif chunk.shape[1] > 2:
                chunk = chunk[:, :2]

            if progress_cb:
                pct = (idx / max(1, num_chunks)) * 95.0
                progress_cb(pct, f"{stage_label} (chunk {idx + 1}/{num_chunks})...")

            stems = process_chunk_fn(chunk.T.copy(), sr)

            win = np.ones(read_len, dtype=np.float32)
            if idx > 0 and overlap_frames > 0:
                fi_len = min(overlap_frames, read_len)
                win[:fi_len] *= fade_in[:fi_len]
            if idx < num_chunks - 1 and overlap_frames > 0:
                fo_len = min(overlap_frames, read_len)
                win[-fo_len:] *= fade_out[-fo_len:]

            weight_sum[start:end] += win
            for stem_name, stem_arr in stems.items():
                if stem_name not in accum_stems:
                    accum_stems[stem_name] = np.zeros(
                        (channels, total_frames), dtype=np.float32
                    )
                seg = stem_arr[:, :read_len]
                accum_stems[stem_name][:, start:end] += seg * win[None, :]

            del chunk, stems
            gc.collect()

    safe_weights = np.maximum(weight_sum, 1e-8)[None, :]
    out_paths = {}
    for stem_name, acc in accum_stems.items():
        acc /= safe_weights
        out_path = output_dir / f"{stem_name}.flac"
        sf.write(out_path, acc.T, sr, format="FLAC", subtype="PCM_24")
        out_paths[stem_name] = out_path

    if progress_cb:
        progress_cb(100.0, f"{stage_label} complete")
    del accum_stems, weight_sum
    gc.collect()
    return out_paths
