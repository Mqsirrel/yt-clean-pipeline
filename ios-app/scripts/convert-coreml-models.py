"""Convert canonical UVR MDX ONNX models (mdx-9703, voc-ft) to Core ML .mlpackage.

Outputs per model into --out-dir:
  - <model_id>.mlpackage (FP16 MLProgram, iOS 18+, static [1, 4, dimF, 256] input)
  - <model_id>.ref.npz (deterministic input `x_ref` and FP32 ONNX output `y_ref`)
And writes <out-dir>/ios-models.manifest.json.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DEFAULT_DIM_T = 256
DEFAULT_SEED = 42
MIN_ONNX_BYTES = 1_000_000
MIN_TORCH_PARITY_SNR_DB = 60.0
PRECISION_MODES = ("fp16", "fp16-no-bn", "fp16-safe", "fp32")


@dataclass(frozen=True)
class CoreMLModelSpec:
    id: str
    manifest_id: str
    display_label: str
    upstream_url: str
    onnx_filename: str
    n_fft: int
    hop: int
    dim_f: int
    dim_t: int
    compensate: float
    hf_air_preserve: bool
    is_instrumental: bool

    @property
    def package_name(self) -> str:
        return f"{self.id}.mlpackage"

    @property
    def archive_name(self) -> str:
        return f"{self.id}.mlmodelc.zip"


MODEL_SPECS: dict[str, CoreMLModelSpec] = {
    "mdx-9703": CoreMLModelSpec(
        id="mdx-9703",
        manifest_id="mdx",
        display_label="UVR MDX-Net 9703 (Core ML FP16)",
        upstream_url=(
            "https://huggingface.co/k2-fsa/sherpa-onnx-models/resolve/main/"
            "source-separation-models/UVR_MDXNET_1_9703.onnx"
        ),
        onnx_filename="UVR_MDXNET_1_9703.onnx",
        n_fft=6144,
        hop=1024,
        dim_f=2048,
        dim_t=DEFAULT_DIM_T,
        compensate=1.035,
        hf_air_preserve=True,
        is_instrumental=False,
    ),
    "voc-ft": CoreMLModelSpec(
        id="voc-ft",
        manifest_id="vocft",
        display_label="UVR MDX-Net Voc_FT (Core ML FP16)",
        upstream_url=(
            "https://github.com/TRvlvr/model_repo/releases/download/"
            "all_public_uvr_models/UVR-MDX-NET-Voc_FT.onnx"
        ),
        onnx_filename="UVR-MDX-NET-Voc_FT.onnx",
        n_fft=7680,
        hop=1024,
        dim_f=3072,
        dim_t=DEFAULT_DIM_T,
        compensate=1.021,
        hf_air_preserve=True,
        is_instrumental=False,
    ),
}


def snr_db(ref: np.ndarray, est: np.ndarray) -> float:
    """Compute signal-to-noise ratio in dB between reference and estimated tensors."""
    ref_f64 = np.asarray(ref, dtype=np.float64)
    est_f64 = np.asarray(est, dtype=np.float64)
    signal_power = float(np.sum(ref_f64 * ref_f64))
    noise_power = float(np.sum((ref_f64 - est_f64) ** 2))
    return float(10.0 * np.log10((signal_power + 1e-12) / (noise_power + 1e-12)))


def resolve_model_specs(model_ids: list[str] | None) -> list[CoreMLModelSpec]:
    """Resolve requested model IDs against MODEL_SPECS in canonical order."""
    if not model_ids:
        return list(MODEL_SPECS.values())
    specs: list[CoreMLModelSpec] = []
    for mid in model_ids:
        if mid not in MODEL_SPECS:
            valid = ", ".join(MODEL_SPECS.keys())
            raise ValueError(f"Unknown model id '{mid}'. Expected one of: {valid}")
        specs.append(MODEL_SPECS[mid])
    return specs


def download_file(url: str, dest: Path, min_bytes: int = MIN_ONNX_BYTES) -> Path:
    """Download a file atomically via .part suffix if not already cached."""
    if dest.is_file() and dest.stat().st_size >= min_bytes:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"[convert-coreml] Downloading {url} -> {dest}", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "ytclean-ios-coreml/1.0"})
    with urllib.request.urlopen(req, timeout=300.0) as resp, tmp.open("wb") as fout:
        while chunk := resp.read(1024 * 1024):
            fout.write(chunk)
    size = tmp.stat().st_size
    if size < min_bytes:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"Downloaded file {url} too small ({size} bytes < {min_bytes}).")
    tmp.replace(dest)
    return dest


def build_manifest_dict(specs: list[CoreMLModelSpec]) -> dict[str, object]:
    """Build initial ios-models.manifest.json structure before Apple Silicon verification."""
    models_map: dict[str, dict[str, object]] = {}
    for spec in specs:
        models_map[spec.id] = {
            "id": spec.id,
            "manifestId": spec.manifest_id,
            "displayLabel": spec.display_label,
            "nFft": spec.n_fft,
            "hop": spec.hop,
            "dimF": spec.dim_f,
            "dimT": spec.dim_t,
            "compensate": spec.compensate,
            "hfAirPreserve": spec.hf_air_preserve,
            "isInstrumental": spec.is_instrumental,
            "packageName": spec.package_name,
            "archiveName": spec.archive_name,
            "sha256": None,
            "sizeBytes": None,
            "verifiedSnrDb": None,
            "latencyMs": None,
            "downloadUrl": None,
        }
    return {
        "version": 1,
        "targetIos": "18.0",
        "computeUnits": "cpuAndNeuralEngine",
        "models": models_map,
    }


def make_reference_input(spec: CoreMLModelSpec, seed: int = DEFAULT_SEED) -> np.ndarray:
    """Create a deterministic [1, 4, dimF, dimT] float32 spectrogram tensor."""
    rng = np.random.default_rng(seed)
    return (rng.standard_normal((1, 4, spec.dim_f, spec.dim_t)) * 0.25).astype(np.float32)


def resolve_compute_precision(ct_mod, mode: str):
    """Map precision mode string to a coremltools compute_precision setting."""
    if mode == "fp16":
        return ct_mod.precision.FLOAT16
    if mode == "fp16-no-bn":
        return ct_mod.transform.FP16ComputePrecision(
            op_selector=lambda op: op.op_type != "batch_norm"
        )
    if mode == "fp16-safe":
        return ct_mod.transform.FP16ComputePrecision(
            op_selector=lambda op: op.op_type not in ("batch_norm", "matmul")
        )
    if mode == "fp32":
        return ct_mod.precision.FLOAT32
    raise ValueError(f"Unsupported precision mode '{mode}'. Expected one of: {', '.join(PRECISION_MODES)}")


def convert_single_model(
    spec: CoreMLModelSpec,
    onnx_path: Path,
    out_dir: Path,
    seed: int = DEFAULT_SEED,
    precision: str = "fp16-safe",
) -> Path:
    """Convert one FP32 ONNX model to Core ML .mlpackage and save reference tensors."""
    try:
        import coremltools as ct
        import onnx
        import onnxruntime as ort
        import torch
        from onnx2torch import convert as onnx2torch_convert
    except ImportError as exc:
        raise RuntimeError(
            "Missing ML conversion dependencies (onnx, onnxruntime, torch, onnx2torch, coremltools)."
        ) from exc

    print(f"[convert-coreml] Loading ONNX: {onnx_path}", flush=True)
    onnx_model = onnx.load(str(onnx_path))

    x_ref = make_reference_input(spec, seed=seed)
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name
    y_ref = np.asarray(sess.run([out_name], {in_name: x_ref})[0], dtype=np.float32)

    print(f"[convert-coreml] Converting {spec.id} to PyTorch via onnx2torch...", flush=True)
    pt_model = onnx2torch_convert(onnx_model)
    pt_model.eval()
    with torch.no_grad():
        x_torch = torch.from_numpy(x_ref)
        y_torch = pt_model(x_torch).detach().cpu().numpy().astype(np.float32)

    pt_snr = snr_db(y_ref, y_torch)
    print(f"[convert-coreml] {spec.id} PyTorch-vs-ONNX SNR = {pt_snr:.2f} dB", flush=True)
    if pt_snr < MIN_TORCH_PARITY_SNR_DB:
        raise RuntimeError(
            f"{spec.id}: onnx2torch fidelity check failed (SNR {pt_snr:.2f} dB < {MIN_TORCH_PARITY_SNR_DB} dB)."
        )

    traced = torch.jit.trace(pt_model, x_torch)
    traced.eval()

    print(
        f"[convert-coreml] Converting {spec.id} to Core ML ({precision}, .mlpackage, iOS 18)...",
        flush=True,
    )
    compute_precision = resolve_compute_precision(ct, precision)
    mlmodel = ct.convert(
        traced,
        convert_to="mlprogram",
        compute_precision=compute_precision,
        minimum_deployment_target=ct.target.iOS18,
        inputs=[ct.TensorType(name="spec", shape=(1, 4, spec.dim_f, spec.dim_t), dtype=np.float32)],
        outputs=[ct.TensorType(name="mask_spec", dtype=np.float32)],
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    pkg_path = out_dir / spec.package_name
    mlmodel.save(str(pkg_path))

    ref_path = out_dir / f"{spec.id}.ref.npz"
    np.savez(ref_path, x_ref=x_ref, y_ref=y_ref)
    print(f"[convert-coreml] Saved {pkg_path} and {ref_path}", flush=True)
    return pkg_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert UVR MDX ONNX models to Core ML .mlpackage.")
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(MODEL_SPECS.keys()),
        help=f"Models to convert (choices: {', '.join(MODEL_SPECS.keys())})",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("ios-app/.cache/onnx"),
        help="Directory to cache downloaded FP32 ONNX weights.",
    )
    parser.add_argument(
        "--onnx-dir",
        type=Path,
        default=None,
        help="Optional local directory containing pre-downloaded ONNX files.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("ios-app/models-out"),
        help="Output directory for .mlpackage, .ref.npz, and ios-models.manifest.json.",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Seed for deterministic reference tensor.")
    parser.add_argument(
        "--precision",
        choices=PRECISION_MODES,
        default="fp16-safe",
        help="Core ML compute precision strategy.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    specs = resolve_model_specs(args.models)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    for spec in specs:
        if args.onnx_dir is not None:
            onnx_path = args.onnx_dir / spec.onnx_filename
            if not onnx_path.is_file():
                raise FileNotFoundError(f"Expected local ONNX file not found: {onnx_path}")
        else:
            onnx_path = download_file(spec.upstream_url, args.cache_dir / spec.onnx_filename)
        convert_single_model(spec, onnx_path, args.out_dir, seed=args.seed, precision=args.precision)

    manifest = build_manifest_dict(specs)
    manifest_path = args.out_dir / "ios-models.manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[convert-coreml] Wrote {manifest_path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
