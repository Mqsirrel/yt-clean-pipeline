"""Download, verify, and manifest-register the micro-ONNX GTCRN residual de-bleeder (~0.51 MiB).

Produces:
  - pwa/public/models/restorer/gtcrn.onnx
  - pwa/models.manifest.json -> auxiliary.gtcrnRestorer
"""

from __future__ import annotations

import hashlib
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np
import onnxruntime as ort

GTCRN_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
    "speech-enhancement-models/gtcrn_simple.onnx"
)
MAX_ASSET_BYTES = 2 * 1024 * 1024


def download_atomic(url: str, dest: Path) -> None:
    if dest.is_file() and dest.stat().st_size > 100_000:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"[build-gtcrn] Downloading {url} -> {dest}", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "ytclean-build-gtcrn/1.0"})
    with urllib.request.urlopen(req, timeout=60.0) as resp, tmp.open("wb") as out:
        out.write(resp.read())
    tmp.replace(dest)


def verify_gtcrn(onnx_path: Path) -> None:
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_names = [i.name for i in sess.get_inputs()]
    out_names = [o.name for o in sess.get_outputs()]
    print(f"[build-gtcrn] Inputs: {in_names} | Outputs: {out_names}", flush=True)
    assert in_names == ["mix", "conv_cache", "tra_cache", "inter_cache"]
    assert out_names == ["enh", "conv_cache_out", "tra_cache_out", "inter_cache_out"]

    conv = np.zeros((2, 1, 16, 16, 33), dtype=np.float32)
    tra = np.zeros((2, 3, 1, 1, 16), dtype=np.float32)
    inter = np.zeros((2, 1, 33, 16), dtype=np.float32)
    win = np.sqrt(np.hanning(512 + 1)[:-1]).astype(np.float32)

    # 1) Noise suppression check
    rng = np.random.default_rng(7)
    noise = (0.04 * rng.standard_normal(16000)).astype(np.float32)
    in_pow = 0.0
    out_pow = 0.0
    for f in range(40):
        fr = noise[f * 256 : f * 256 + 512] * win
        sp = np.fft.rfft(fr)
        mix = np.stack([sp.real, sp.imag], axis=-1).astype(np.float32)[None, :, None, :]
        enh, conv, tra, inter = sess.run(
            None, {"mix": mix, "conv_cache": conv, "tra_cache": tra, "inter_cache": inter}
        )
        assert np.all(np.isfinite(enh)), "GTCRN produced non-finite values"
        in_pow += float(np.sum(np.abs(sp) ** 2))
        out_pow += float(np.sum(enh[0, :, 0, 0] ** 2 + enh[0, :, 0, 1] ** 2))
    noise_atten_db = 10.0 * np.log10((out_pow + 1e-12) / (in_pow + 1e-12))
    assert noise_atten_db < -15.0, f"Expected strong noise attenuation, got {noise_atten_db:.2f} dB"

    # 2) Modulated speech-like formant sweep preservation check (static sines look like stationary hum!)
    conv.fill(0.0)
    tra.fill(0.0)
    inter.fill(0.0)
    t = np.arange(16000, dtype=np.float32) / 16000.0
    f0 = 160.0 + 45.0 * np.sin(2 * np.pi * 3.5 * t)
    phase = 2 * np.pi * np.cumsum(f0) / 16000.0
    syllable_env = 0.5 + 0.5 * np.sin(2 * np.pi * 4.0 * t)
    voiced = (syllable_env * (0.22 * np.sin(phase) + 0.14 * np.sin(2 * phase) + 0.08 * np.sin(3 * phase))).astype(np.float32)
    in_pow = 0.0
    out_pow = 0.0
    for f in range(40):
        fr = voiced[f * 256 : f * 256 + 512] * win
        sp = np.fft.rfft(fr)
        mix = np.stack([sp.real, sp.imag], axis=-1).astype(np.float32)[None, :, None, :]
        enh, conv, tra, inter = sess.run(
            None, {"mix": mix, "conv_cache": conv, "tra_cache": tra, "inter_cache": inter}
        )
        in_pow += float(np.sum(np.abs(sp) ** 2))
        out_pow += float(np.sum(enh[0, :, 0, 0] ** 2 + enh[0, :, 0, 1] ** 2))
    tone_ratio_db = 10.0 * np.log10((out_pow + 1e-12) / (in_pow + 1e-12))
    assert tone_ratio_db > -6.0, f"Speech-like modulated formants attenuated too strongly: {tone_ratio_db:.2f} dB"
    print(
        f"[build-gtcrn] Smoke check OK: noise_atten={noise_atten_db:.1f} dB, harmonic_retain={tone_ratio_db:.1f} dB",
        flush=True,
    )


def patch_manifest(pwa_dir: Path, sha256: str, size_bytes: int) -> None:
    manifest_path = pwa_dir / "models.manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    aux = manifest.setdefault("auxiliary", {})
    aux["gtcrnRestorer"] = {
        "id": "gtcrn-restorer",
        "variant": "gtcrn-16k-stream",
        "displayLabel": "GTCRN Speech De-Bleeder",
        "dir": "restorer",
        "file": "gtcrn.onnx",
        "sha256": sha256,
        "sizeBytes": size_bytes,
        "parts": 1,
        "bundled": True,
        "upstreamUrl": None,
        "buildCommand": ".venv/bin/python pwa/scripts/build-gtcrn-model.py",
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    pwa_dir = Path(__file__).resolve().parent.parent
    out_path = pwa_dir / "public" / "models" / "restorer" / "gtcrn.onnx"
    download_atomic(GTCRN_URL, out_path)

    raw = out_path.read_bytes()
    size_bytes = len(raw)
    assert 100_000 < size_bytes <= MAX_ASSET_BYTES, f"Unexpected GTCRN size: {size_bytes}"
    digest = hashlib.sha256(raw).hexdigest()

    verify_gtcrn(out_path)
    patch_manifest(pwa_dir, digest, size_bytes)
    print(
        f"[build-gtcrn] OK: {out_path} ({size_bytes / 1024:.1f} KiB, sha256={digest[:12]}...)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
