"""Download, verify, and manifest-register the pinned Silero VAD v5 ONNX model."""

from __future__ import annotations

import hashlib
import json
import urllib.request
from pathlib import Path

import numpy as np
import onnxruntime as ort

SILERO_VAD_URL = (
    "https://github.com/snakers4/silero-vad/raw/v5.1.2/src/silero_vad/data/silero_vad.onnx"
)
MAX_ASSET_BYTES = 24 * 1024 * 1024


def download_atomic(url: str, dest: Path) -> None:
    if dest.is_file() and dest.stat().st_size > 100_000:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"[build-vad-model] Downloading {url} -> {dest}")
    req = urllib.request.Request(url, headers={"User-Agent": "ytclean-build-vad/1.0"})
    with urllib.request.urlopen(req, timeout=60.0) as resp, tmp.open("wb") as out:
        out.write(resp.read())
    tmp.replace(dest)


def verify_silero_v5(onnx_path: Path) -> None:
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    inputs = [(i.name, i.shape, i.type) for i in sess.get_inputs()]
    outputs = [(o.name, o.shape, o.type) for o in sess.get_outputs()]
    print(f"[build-vad-model] Inputs:  {inputs}")
    print(f"[build-vad-model] Outputs: {outputs}")

    sr_meta = next((i for i in sess.get_inputs() if i.name == "sr"), None)
    sr_rank = len(sr_meta.shape) if sr_meta and sr_meta.shape is not None else 0
    sr_arr = (
        np.array(16000, dtype=np.int64)
        if sr_rank == 0
        else np.array([16000], dtype=np.int64)
    )
    print(f"[build-vad-model] Verified sr tensor rank={sr_rank} shape={sr_arr.shape}")

    state = np.zeros((2, 1, 128), dtype=np.float32)
    context = np.zeros(64, dtype=np.float32)
    probs: list[float] = []

    for _ in range(10):
        chunk = np.zeros(512, dtype=np.float32)
        audio_in = np.concatenate([context, chunk])[None, :]  # [1, 576]
        out_prob, out_state = sess.run(
            None,
            {"input": audio_in, "state": state, "sr": sr_arr},
        )
        p = float(np.asarray(out_prob).reshape(-1)[0])
        assert 0.0 <= p <= 1.0 and np.isfinite(p), f"Invalid VAD probability: {p}"
        probs.append(p)
        state = np.asarray(out_state, dtype=np.float32)
        context = chunk[-64:]

    assert max(probs) < 0.15, f"Expected near-zero speech prob on silence, got {probs}"

    # Verify non-zero voice-like signal changes output cleanly without crashing
    t = np.arange(512, dtype=np.float32) / 16000.0
    voiced = 0.25 * np.sin(2 * np.pi * 220.0 * t) + 0.12 * np.sin(2 * np.pi * 440.0 * t)
    audio_in = np.concatenate([context, voiced])[None, :]
    out_prob, _ = sess.run(None, {"input": audio_in, "state": state, "sr": sr_arr})
    p_voiced = float(np.asarray(out_prob).reshape(-1)[0])
    assert 0.0 <= p_voiced <= 1.0 and np.isfinite(p_voiced)
    print(f"[build-vad-model] Smoke check OK: silence_max={max(probs):.4f}, tone={p_voiced:.4f}")


def patch_manifest(pwa_dir: Path, sha256: str, size_bytes: int) -> None:
    manifest_path = pwa_dir / "models.manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    aux = manifest.setdefault("auxiliary", {})
    aux["sileroVad"] = {
        "id": "silero-vad",
        "variant": "silero-vad-v5",
        "displayLabel": "Silero VAD v5",
        "dir": "vad",
        "file": "silero_vad.onnx",
        "sha256": sha256,
        "sizeBytes": size_bytes,
        "parts": 1,
        "bundled": True,
        "upstreamUrl": None,
        "buildCommand": ".venv/bin/python pwa/scripts/build-vad-model.py",
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    pwa_dir = Path(__file__).resolve().parent.parent
    out_path = pwa_dir / "public" / "models" / "vad" / "silero_vad.onnx"
    download_atomic(SILERO_VAD_URL, out_path)

    raw = out_path.read_bytes()
    size_bytes = len(raw)
    assert 100_000 < size_bytes <= MAX_ASSET_BYTES, f"Unexpected VAD model size: {size_bytes}"
    sha256 = hashlib.sha256(raw).hexdigest()

    verify_silero_v5(out_path)
    patch_manifest(pwa_dir, sha256, size_bytes)
    print(f"[build-vad-model] Manifest updated: size={size_bytes} bytes, sha256={sha256}")


if __name__ == "__main__":
    main()
