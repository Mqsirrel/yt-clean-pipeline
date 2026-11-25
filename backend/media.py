"""Async ffmpeg/ffprobe helpers and stem mixing utilities."""

from __future__ import annotations

import asyncio
import json
import re
import shutil
from dataclasses import dataclass
from pathlib import Path


@dataclass
class MediaInfo:
    duration_sec: float
    video_codec: str
    audio_codec: str
    has_video: bool
    has_audio: bool
    sample_rate: int


def sanitize_filename(name: str, fallback: str = "cleaned_video") -> str:
    """Create a filesystem-safe, clean filename stem."""
    cleaned = re.sub(r'[\\/:*?"<>|\x00-\x1f]+', "_", (name or "").strip())
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" .")
    return (cleaned[:120] or fallback).strip()


async def _run_proc(*args: str) -> tuple[int, str, str]:
    proc = await asyncio.create_subprocess_exec(
        *args,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout_b, stderr_b = await proc.communicate()
    return (
        proc.returncode or 0,
        stdout_b.decode("utf-8", errors="replace"),
        stderr_b.decode("utf-8", errors="replace"),
    )


async def probe_media(path: Path) -> MediaInfo:
    """Inspect audio/video streams of a media file using ffprobe."""
    rc, out, err = await _run_proc(
        "ffprobe",
        "-v",
        "error",
        "-show_format",
        "-show_streams",
        "-of",
        "json",
        str(path),
    )
    if rc != 0:
        raise RuntimeError(f"ffprobe failed for {path.name}: {err.strip()}")
    data = json.loads(out)
    streams = data.get("streams") or []
    fmt = data.get("format") or {}

    video_codec = ""
    audio_codec = ""
    sample_rate = 44100
    has_video = False
    has_audio = False

    for st in streams:
        ctype = st.get("codec_type")
        if ctype == "video" and not has_video:
            # Skip attached cover art pictures
            disp = st.get("disposition") or {}
            if not disp.get("attached_pic"):
                has_video = True
                video_codec = str(st.get("codec_name") or "")
        elif ctype == "audio" and not has_audio:
            has_audio = True
            audio_codec = str(st.get("codec_name") or "")
            if st.get("sample_rate"):
                sample_rate = int(st["sample_rate"])

    duration = float(fmt.get("duration") or 0.0)
    if duration <= 0.0:
        for st in streams:
            if st.get("duration"):
                duration = max(duration, float(st["duration"]))

    return MediaInfo(
        duration_sec=duration,
        video_codec=video_codec,
        audio_codec=audio_codec,
        has_video=has_video,
        has_audio=has_audio,
        sample_rate=sample_rate,
    )


async def extract_audio_flac(
    input_media: Path, output_flac: Path, sample_rate: int = 44100
) -> Path:
    """Extract stereo 24-bit 44.1 kHz lossless FLAC audio from input video/audio."""
    output_flac.parent.mkdir(parents=True, exist_ok=True)
    rc, _, err = await _run_proc(
        "ffmpeg",
        "-y",
        "-i",
        str(input_media),
        "-vn",
        "-ac",
        "2",
        "-ar",
        str(sample_rate),
        "-sample_fmt",
        "s32",
        "-c:a",
        "flac",
        str(output_flac),
    )
    if rc != 0 or not output_flac.is_file():
        raise RuntimeError(f"ffmpeg audio extraction failed: {err.strip()}")
    return output_flac


async def extract_audio_passthrough(input_media: Path, output_dir: Path) -> Path | None:
    """Losslessly copy compressed audio stream (.opus/.m4a/.ogg/.mp3) without re-encoding."""
    info = await probe_media(input_media)
    if not info.has_audio:
        return None
    ext_map = {
        "opus": ".opus",
        "aac": ".m4a",
        "mp3": ".mp3",
        "vorbis": ".ogg",
    }
    ext = ext_map.get(info.audio_codec.lower())
    if not ext:
        return None

    output_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir / f"source_native{ext}"
    rc, _, _ = await _run_proc(
        "ffmpeg",
        "-y",
        "-i",
        str(input_media),
        "-vn",
        "-c:a",
        "copy",
        str(target),
    )
    if rc != 0 or not target.is_file() or target.stat().st_size == 0:
        target.unlink(missing_ok=True)
        return None
    return target


def mix_stems_flac(
    stem_paths_and_gains: list[tuple[Path, float]], output_flac: Path
) -> Path:
    """Sum stem audio files with gains and apply gentle peak protection."""
    import numpy as np
    import soundfile as sf

    output_flac.parent.mkdir(parents=True, exist_ok=True)
    mixed: np.ndarray | None = None
    target_sr = 44100

    for stem_path, gain in stem_paths_and_gains:
        if gain <= 0.0:
            continue
        data, sr = sf.read(stem_path, dtype="float32", always_2d=True)
        target_sr = sr
        scaled = data * float(gain)
        if mixed is None:
            mixed = scaled
        else:
            min_len = min(mixed.shape[0], scaled.shape[0])
            if scaled.shape[0] > mixed.shape[0]:
                padded = np.zeros_like(scaled)
                padded[: mixed.shape[0]] = mixed
                mixed = padded
                mixed[: scaled.shape[0]] += scaled
            else:
                mixed[:min_len] += scaled[:min_len]

    if mixed is None:
        raise ValueError("No stems with positive gain provided to mix.")

    # Soft peak limiter if sum exceeds 0.98 FS so speech + SFX never clips harshly
    peak = float(np.max(np.abs(mixed)))
    if peak > 0.98:
        mixed = np.tanh(mixed * (0.95 / peak)) * 0.98

    sf.write(output_flac, mixed, target_sr, format="FLAC", subtype="PCM_24")
    return output_flac


async def prepare_browser_audio(input_audio: Path, output_m4a: Path) -> Path:
    """Create a fast-seeking AAC track for browser A/B preview playback."""
    output_m4a.parent.mkdir(parents=True, exist_ok=True)
    if input_audio.suffix.lower() == ".m4a" and input_audio.is_file():
        shutil.copy2(input_audio, output_m4a)
        return output_m4a

    rc, _, err = await _run_proc(
        "ffmpeg",
        "-y",
        "-i",
        str(input_audio),
        "-vn",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-movflags",
        "+faststart",
        str(output_m4a),
    )
    if rc != 0 or not output_m4a.is_file():
        raise RuntimeError(f"ffmpeg preview audio encode failed: {err.strip()}")
    return output_m4a


async def _compute_fast_gain_db(clean_audio: Path, target_mean_db: float = -18.0) -> float:
    """Measure mean audio level in a fast linear pass instead of 192 kHz loudnorm."""
    rc, _, err = await _run_proc(
        "ffmpeg",
        "-hide_banner",
        "-i",
        str(clean_audio),
        "-af",
        "volumedetect",
        "-f",
        "null",
        "-",
    )
    if rc != 0:
        return 0.0
    m = re.search(r"mean_volume:\s*(-?\d+(?:\.\d+)?)\s*dB", err)
    if not m:
        return 0.0
    mean_db = float(m.group(1))
    if mean_db <= -70.0:
        return 0.0
    return max(-6.0, min(12.0, target_mean_db - mean_db))


async def normalize_and_remux(
    *,
    original_media: Path,
    clean_audio: Path,
    output_path: Path,
    audio_only: bool = False,
    loudnorm: bool = True,
    already_normalized: bool = False,
) -> Path:
    """Remux clean audio onto the original video with -c:v copy (zero video re-encoding)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    info = await probe_media(original_media)

    direct_m4a = clean_audio.suffix.lower() == ".m4a" and (already_normalized or not loudnorm)

    if audio_only or not info.has_video:
        target = output_path.with_suffix(".m4a")
        if direct_m4a:
            shutil.copy2(clean_audio, target)
            return target
        if loudnorm:
            gain_db = await _compute_fast_gain_db(clean_audio)
            af_args = ["-af", f"volume={gain_db:.2f}dB,alimiter=limit=0.95:attack=5:release=50"]
        else:
            af_args = []
        rc, _, err = await _run_proc(
            "ffmpeg",
            "-y",
            "-i",
            str(clean_audio),
            "-vn",
            *af_args,
            "-c:a",
            "aac",
            "-b:a",
            "256k",
            "-movflags",
            "+faststart",
            str(target),
        )
        if rc != 0 or not target.is_file():
            raise RuntimeError(f"ffmpeg audio output failed: {err.strip()}")
        return target

    # MP4 cleanly supports h264, hevc, av1, vp9 in modern FFmpeg; fallback to .mkv if needed
    mp4_friendly = info.video_codec.lower() in {"h264", "hevc", "h265", "av1", "vp9", "mpeg4"}
    target = output_path.with_suffix(".mp4" if mp4_friendly else ".mkv")
    extra = ["-movflags", "+faststart"] if target.suffix == ".mp4" else []

    if direct_m4a:
        audio_encode_args = ["-c:a", "copy"]
    else:
        if loudnorm:
            gain_db = await _compute_fast_gain_db(clean_audio)
            af_args = ["-af", f"volume={gain_db:.2f}dB,alimiter=limit=0.95:attack=5:release=50"]
        else:
            af_args = []
        audio_encode_args = [*af_args, "-c:a", "aac", "-b:a", "256k"]

    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(original_media),
        "-i",
        str(clean_audio),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-map",
        "0:s?",
        "-c:v",
        "copy",
        "-c:s",
        "copy",
        *audio_encode_args,
        "-shortest",
        *extra,
        str(target),
    ]
    rc, _, err = await _run_proc(*cmd)
    if rc != 0 and target.suffix == ".mp4":
        # Safe container fallback to MKV (still bit-exact -c:v copy)
        target = output_path.with_suffix(".mkv")
        cmd[-1] = str(target)
        cmd = [c for c in cmd if c not in {"-movflags", "+faststart"}]
        rc, _, err = await _run_proc(*cmd)

    if rc != 0 or not target.is_file():
        raise RuntimeError(f"ffmpeg remux failed: {err.strip()}")
    return target
