"""Compile, verify SNR >= 35 dB on Apple Silicon (CPU_AND_NE), and zip Core ML models."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

FIXED_ZIP_DT = (2026, 1, 1, 0, 0, 0)
DEFAULT_MIN_SNR_DB = 35.0
DEFAULT_REPO = "Mqsirrel/yt-clean-pipeline"


def snr_db(ref: np.ndarray, est: np.ndarray) -> float:
    """Compute signal-to-noise ratio in dB between reference and estimated tensors."""
    ref_f64 = np.asarray(ref, dtype=np.float64)
    est_f64 = np.asarray(est, dtype=np.float64)
    signal_power = float(np.sum(ref_f64 * ref_f64))
    noise_power = float(np.sum((ref_f64 - est_f64) ** 2))
    return float(10.0 * np.log10((signal_power + 1e-12) / (noise_power + 1e-12)))


def sha256_file(path: Path) -> str:
    """Return lowercase hex SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as fin:
        while chunk := fin.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def zip_directory_deterministic(src_dir: Path, dest_zip: Path) -> Path:
    """Archive src_dir (including its top-level folder name) deterministically to dest_zip."""
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Directory to zip does not exist: {src_dir}")
    dest_zip.parent.mkdir(parents=True, exist_ok=True)
    tmp_zip = dest_zip.with_suffix(dest_zip.suffix + ".part")
    root_parent = src_dir.parent
    files = sorted(p for p in src_dir.rglob("*") if p.is_file())
    if not files:
        raise RuntimeError(f"No files found inside {src_dir}")

    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for file_path in files:
            rel = file_path.relative_to(root_parent).as_posix()
            info = zipfile.ZipInfo(filename=rel, date_time=FIXED_ZIP_DT)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            zf.writestr(info, file_path.read_bytes())

    tmp_zip.replace(dest_zip)
    return dest_zip


def build_release_download_url(repo: str, release_tag: str, archive_name: str) -> str:
    """Construct canonical GitHub Releases download URL."""
    clean_tag = release_tag.strip()
    return f"https://github.com/{repo}/releases/download/{clean_tag}/{archive_name}"


def update_manifest_with_verified_model(
    manifest: dict[str, object],
    model_id: str,
    *,
    sha256: str,
    size_bytes: int,
    verified_snr_db: float,
    latency_ms: float,
    release_tag: str | None = None,
    repo: str = DEFAULT_REPO,
) -> dict[str, object]:
    """Update a model entry in ios-models.manifest.json with verification results."""
    models = manifest.get("models")
    if not isinstance(models, dict) or model_id not in models:
        raise KeyError(f"Model '{model_id}' missing from manifest.")
    entry = models[model_id]
    if not isinstance(entry, dict):
        raise TypeError(f"Manifest entry for '{model_id}' must be a dict.")
    archive_name = str(entry.get("archiveName") or f"{model_id}.mlmodelc.zip")
    entry["sha256"] = sha256
    entry["sizeBytes"] = int(size_bytes)
    entry["verifiedSnrDb"] = round(float(verified_snr_db), 2)
    entry["latencyMs"] = round(float(latency_ms), 2)
    if release_tag:
        entry["downloadUrl"] = build_release_download_url(repo, release_tag, archive_name)
    return manifest


def ensure_macos_coreml_runtime() -> None:
    """Fail cleanly when invoked outside macOS / Apple Silicon Core ML tooling."""
    if platform.system() != "Darwin":
        raise RuntimeError(
            "verify-coreml-models.py requires macOS with Xcode coremlcompiler (run on GitHub Actions macos-15)."
        )
    if shutil.which("xcrun") is None:
        raise RuntimeError("xcrun not found on PATH; Xcode Command Line Tools required.")


def verify_single_model(
    model_id: str,
    out_dir: Path,
    *,
    min_snr_db: float = DEFAULT_MIN_SNR_DB,
) -> tuple[float, float, float, Path, str, int]:
    """Compile .mlpackage -> .mlmodelc, predict on CPU_AND_NE, assert SNR, and zip."""
    try:
        import coremltools as ct
    except ImportError as exc:
        raise RuntimeError("coremltools is required on macOS to verify .mlpackage outputs.") from exc

    pkg_path = out_dir / f"{model_id}.mlpackage"
    ref_path = out_dir / f"{model_id}.ref.npz"
    if not pkg_path.exists():
        raise FileNotFoundError(f"Missing Core ML package: {pkg_path}")
    if not ref_path.is_file():
        raise FileNotFoundError(f"Missing reference tensors: {ref_path}")

    compiled_parent = out_dir / "compiled"
    compiled_parent.mkdir(parents=True, exist_ok=True)
    compiled_dir = compiled_parent / f"{model_id}.mlmodelc"
    if compiled_dir.exists():
        shutil.rmtree(compiled_dir)

    print(f"[verify-coreml] Compiling {pkg_path} -> {compiled_dir}", flush=True)
    subprocess.run(
        ["xcrun", "coremlcompiler", "compile", str(pkg_path), str(compiled_parent)],
        check=True,
    )
    if not compiled_dir.is_dir():
        raise RuntimeError(f"coremlcompiler did not produce expected directory: {compiled_dir}")

    ref_data = np.load(ref_path)
    x_ref = np.asarray(ref_data["x_ref"], dtype=np.float32)
    y_ref = np.asarray(ref_data["y_ref"], dtype=np.float32)

    print(f"[verify-coreml] Running CPU_AND_NE inference for {model_id}...", flush=True)
    model = ct.models.MLModel(str(pkg_path), compute_units=ct.ComputeUnit.CPU_AND_NE)
    _ = model.predict({"spec": x_ref})  # Warmup compile/ANE cache
    t0 = time.perf_counter()
    pred = model.predict({"spec": x_ref})
    latency_ms = (time.perf_counter() - t0) * 1000.0

    y_coreml = np.asarray(pred["mask_spec"], dtype=np.float32)
    computed_snr = snr_db(y_ref, y_coreml)
    max_abs_err = float(np.max(np.abs(y_ref - y_coreml)))
    print(
        f"[verify-coreml] {model_id}: SNR={computed_snr:.2f} dB, "
        f"max_abs_err={max_abs_err:.5f}, latency={latency_ms:.1f} ms",
        flush=True,
    )
    if computed_snr < min_snr_db:
        raise AssertionError(
            f"{model_id}: Core ML SNR {computed_snr:.2f} dB is below gate {min_snr_db:.2f} dB"
        )

    zip_path = out_dir / f"{model_id}.mlmodelc.zip"
    zip_directory_deterministic(compiled_dir, zip_path)
    digest = sha256_file(zip_path)
    size_bytes = zip_path.stat().st_size
    return computed_snr, max_abs_err, latency_ms, zip_path, digest, size_bytes


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify compiled Core ML models on macOS Apple Silicon.")
    parser.add_argument("--models", nargs="+", default=["mdx-9703", "voc-ft"])
    parser.add_argument("--out-dir", type=Path, default=Path("ios-app/models-out"))
    parser.add_argument("--min-snr-db", type=float, default=DEFAULT_MIN_SNR_DB)
    parser.add_argument("--release-tag", type=str, default="")
    parser.add_argument("--repo", type=str, default=DEFAULT_REPO)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    ensure_macos_coreml_runtime()

    manifest_path = args.out_dir / "ios-models.manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    rows: list[str] = []
    for model_id in args.models:
        snr, max_err, latency_ms, zip_path, digest, size_bytes = verify_single_model(
            model_id, args.out_dir, min_snr_db=args.min_snr_db
        )
        update_manifest_with_verified_model(
            manifest,
            model_id,
            sha256=digest,
            size_bytes=size_bytes,
            verified_snr_db=snr,
            latency_ms=latency_ms,
            release_tag=args.release_tag or None,
            repo=args.repo,
        )
        rows.append(
            f"{model_id:<10} SNR={snr:6.2f} dB  maxErr={max_err:.5f}  "
            f"lat={latency_ms:6.1f} ms  zip={size_bytes / (1024 * 1024):.2f} MiB  {zip_path.name}"
        )

    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("\n=== Core ML Verification Summary ===")
    for row in rows:
        print(row)
    return 0


if __name__ == "__main__":
    sys.exit(main())
