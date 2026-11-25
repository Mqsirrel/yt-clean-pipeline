"""Tests for ffmpeg audio extraction, stem mixing, and lossless -c:v copy remuxing."""

from __future__ import annotations

import asyncio
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from backend import media


@pytest.mark.asyncio
async def test_extract_mix_and_lossless_remux(tmp_path: Path) -> None:
    src_mp4 = tmp_path / "sample.mp4"
    proc = await asyncio.create_subprocess_exec(
        "ffmpeg",
        "-y",
        "-f",
        "lavfi",
        "-i",
        "testsrc=duration=3:size=320x240:rate=30",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:duration=3:sample_rate=44100",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        str(src_mp4),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    _, err = await proc.communicate()
    assert proc.returncode == 0, err.decode()

    orig_info = await media.probe_media(src_mp4)
    assert orig_info.has_video and orig_info.has_audio
    assert orig_info.video_codec == "h264"

    native_path = await media.extract_audio_passthrough(src_mp4, tmp_path)
    assert native_path is not None
    assert native_path.is_file() and native_path.suffix == ".m4a"

    preview_m4a = tmp_path / "preview.m4a"
    await media.prepare_browser_audio(native_path, preview_m4a)
    assert preview_m4a.is_file() and preview_m4a.stat().st_size == native_path.stat().st_size

    flac_path = tmp_path / "extracted.flac"
    await media.extract_audio_flac(src_mp4, flac_path, sample_rate=44100)
    assert flac_path.is_file()

    # Mix two synthetic stems with peak protection
    sr = 44100
    t = np.linspace(0.0, 3.0, sr * 3, endpoint=False, dtype=np.float32)
    s1 = np.stack([0.6 * np.sin(2 * np.pi * 600 * t)] * 2, axis=1)
    s2 = np.stack([0.6 * np.sin(2 * np.pi * 1200 * t)] * 2, axis=1)
    p1, p2 = tmp_path / "s1.flac", tmp_path / "s2.flac"
    sf.write(p1, s1, sr, format="FLAC", subtype="PCM_24")
    sf.write(p2, s2, sr, format="FLAC", subtype="PCM_24")

    mixed_flac = tmp_path / "mixed.flac"
    media.mix_stems_flac([(p1, 1.0), (p2, 1.0)], mixed_flac)
    mixed_data, _ = sf.read(mixed_flac, dtype="float32")
    assert float(np.max(np.abs(mixed_data))) <= 0.99

    out_mp4 = await media.normalize_and_remux(
        original_media=src_mp4,
        clean_audio=mixed_flac,
        output_path=tmp_path / "cleaned",
        audio_only=False,
        loudnorm=True,
    )
    assert out_mp4.is_file()
    out_info = await media.probe_media(out_mp4)
    assert out_info.video_codec == "h264"
    assert abs(out_info.duration_sec - orig_info.duration_sec) < 0.25

    # Direct stream-copy remux when Colab already returned normalized .m4a
    out_direct = await media.normalize_and_remux(
        original_media=src_mp4,
        clean_audio=preview_m4a,
        output_path=tmp_path / "cleaned_direct",
        audio_only=False,
        loudnorm=True,
        already_normalized=True,
    )
    assert out_direct.is_file()
    direct_info = await media.probe_media(out_direct)
    assert direct_info.video_codec == "h264"
    assert direct_info.audio_codec == "aac"
    assert abs(direct_info.duration_sec - orig_info.duration_sec) < 0.25
