"""Generate native dynamic-INT8 MRX ONNX weights (DynamicQuantizeLSTM + MatMulInteger)
and split into <=15 MiB Cloudflare Workers static asset chunks.
"""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic

MRX_UPSTREAM_URL = (
    "https://huggingface.co/audiojs/mrx/resolve/"
    "dedc823a0bea2ed085d19e8b7f32589d35169ee8/mrx.int8.onnx"
)
EXPECTED_ORIG_SHA256 = "462c11df2213ea99df7f1bd23e211591aa9346f836885911035969c779497b87"
MAX_PART_BYTES = 15 * 1024 * 1024  # Split into ~15 MiB parts (< 25 MiB Cloudflare limit)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def ensure_source_model(cache_path: Path) -> Path:
    if cache_path.is_file() and cache_path.stat().st_size > 1_000_000:
        return cache_path
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_suffix(".part")
    print(f"[build-mrx-dq] Downloading upstream mrx.int8.onnx -> {cache_path}")
    urllib.request.urlretrieve(MRX_UPSTREAM_URL, tmp)
    tmp.replace(cache_path)
    return cache_path


def fold_int8_cast_mul_to_fp32(src_path: Path, dst_fp32_path: Path) -> None:
    model = onnx.load(str(src_path))
    init_map = {i.name: numpy_helper.to_array(i) for i in model.graph.initializer}

    cast_vals = {
        n.output[0]: init_map[n.input[0]].astype(np.float32)
        for n in model.graph.node
        if n.op_type == "Cast"
        and n.input[0] in init_map
        and init_map[n.input[0]].dtype == np.int8
    }

    mul_vals: dict[str, np.ndarray] = {}
    for n in model.graph.node:
        if n.op_type != "Mul":
            continue
        a, b = n.input[0], n.input[1]
        if a in cast_vals and b in init_map:
            mul_vals[n.output[0]] = (cast_vals[a] * init_map[b]).astype(np.float32)
        elif b in cast_vals and a in init_map:
            mul_vals[n.output[0]] = (cast_vals[b] * init_map[a]).astype(np.float32)

    m_fp32 = onnx.ModelProto()
    m_fp32.CopyFrom(model)
    del m_fp32.graph.node[:]
    for n in model.graph.node:
        if n.output[0] in cast_vals or n.output[0] in mul_vals:
            continue
        m_fp32.graph.node.append(n)

    used_inputs = {inp for n in m_fp32.graph.node for inp in n.input}
    del m_fp32.graph.initializer[:]
    for i in model.graph.initializer:
        if i.name in used_inputs:
            m_fp32.graph.initializer.append(i)
    for name, arr in mul_vals.items():
        if name in used_inputs:
            m_fp32.graph.initializer.append(numpy_helper.from_array(arr, name=name))

    onnx.save(m_fp32, str(dst_fp32_path))


def verify_snr(orig_path: Path, dq_path: Path, min_snr_db: float = 35.0) -> list[float]:
    sess_orig = ort.InferenceSession(str(orig_path), providers=["CPUExecutionProvider"])
    sess_dq = ort.InferenceSession(str(dq_path), providers=["CPUExecutionProvider"])

    rng = np.random.default_rng(2026)
    frames = 345
    feeds = {
        "mag_1024": np.abs(rng.standard_normal((1, 513, frames), dtype=np.float32)) * 0.25,
        "mag_2048": np.abs(rng.standard_normal((1, 1025, frames), dtype=np.float32)) * 0.25,
        "mag_8192": np.abs(rng.standard_normal((1, 4097, frames), dtype=np.float32)) * 0.25,
    }
    out_orig = sess_orig.run(None, feeds)
    out_dq = sess_dq.run(None, feeds)
    snrs: list[float] = []
    for idx, (a, b) in enumerate(zip(out_orig, out_dq)):
        snr = float(10.0 * np.log10(np.sum(a**2) / (np.sum((a - b) ** 2) + 1e-12)))
        snrs.append(round(snr, 2))
        if snr < min_snr_db:
            raise RuntimeError(f"Output #{idx} SNR {snr:.2f} dB < {min_snr_db} dB")
    return snrs


def main() -> int:
    pwa_dir = Path(__file__).resolve().parent.parent
    out_dir = pwa_dir / "public" / "models" / "mrx"
    manifest_path = pwa_dir / "models.manifest.json"

    src_cache = Path.home() / ".cache" / "audiojs" / "neural" / "mrx" / "mrx.int8.onnx"
    src_path = ensure_source_model(src_cache)

    with tempfile.TemporaryDirectory(prefix="mrx_dq_build_") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        fp32_path = tmp_dir / "mrx_fp32.onnx"
        dq_path = tmp_dir / "mrx-dq.int8.onnx"

        fold_int8_cast_mul_to_fp32(src_path, fp32_path)
        quantize_dynamic(
            model_input=str(fp32_path),
            model_output=str(dq_path),
            op_types_to_quantize=["MatMul", "LSTM"],
            weight_type=QuantType.QUInt8,
            per_channel=True,
        )

        snrs = verify_snr(src_path, dq_path)
        raw_bytes = dq_path.read_bytes()
        digest = hashlib.sha256(raw_bytes).hexdigest()
        size_bytes = len(raw_bytes)

        out_dir.mkdir(parents=True, exist_ok=True)
        for old_part in out_dir.glob("mrx-dq.int8.onnx.part*"):
            old_part.unlink()

        half = (size_bytes + 1) // 2
        if half > MAX_PART_BYTES:
            raise RuntimeError(f"Split chunk {half} exceeds MAX_PART_BYTES={MAX_PART_BYTES}")

        parts = [raw_bytes[:half], raw_bytes[half:]]
        for idx, chunk in enumerate(parts):
            (out_dir / f"mrx-dq.int8.onnx.part{idx}").write_bytes(chunk)

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["models"]["mrx"]["fastVariant"].update(
            {
                "file": "mrx-dq.int8.onnx",
                "sha256": digest,
                "sizeBytes": size_bytes,
                "parts": len(parts),
            }
        )
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

        print(
            f"[build-mrx-dq] OK: {size_bytes} bytes ({size_bytes / 1048576:.2f} MB) "
            f"sha256={digest[:12]}... parts={[len(p) for p in parts]} snrs={snrs}dB"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
