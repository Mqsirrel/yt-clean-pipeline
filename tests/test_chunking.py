"""Tests for RAM-safe Hann overlap-add audio chunking."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from backend.separators.base import chunked_separate_wav


def test_chunked_overlap_add_identity(tmp_path: Path) -> None:
    sr = 8000
    dur = 135.0
    t = np.linspace(0.0, dur, int(sr * dur), endpoint=False, dtype=np.float32)
    left = 0.4 * np.sin(2 * np.pi * 440.0 * t)
    right = 0.3 * np.cos(2 * np.pi * 880.0 * t)
    stereo = np.stack([left, right], axis=1).astype(np.float32)

    in_path = tmp_path / "input.flac"
    sf.write(in_path, stereo, sr, format="FLAC", subtype="PCM_24")

    calls = 0

    def identity_fn(chunk_c_t: np.ndarray, _sr: int) -> dict[str, np.ndarray]:
        nonlocal calls
        calls += 1
        return {"clean": chunk_c_t.copy()}

    out_dir = tmp_path / "out"
    stems = chunked_separate_wav(
        input_audio=in_path,
        output_dir=out_dir,
        process_chunk_fn=identity_fn,
        chunk_sec=60.0,
        overlap_sec=4.0,
    )
    assert calls >= 3
    recon, r_sr = sf.read(stems["clean"], dtype="float32", always_2d=True)
    assert r_sr == sr
    assert recon.shape == stereo.shape
    assert not np.isnan(recon).any()
    max_err = float(np.max(np.abs(recon - stereo)))
    assert max_err < 1e-4, f"Reconstruction error too high: {max_err}"
