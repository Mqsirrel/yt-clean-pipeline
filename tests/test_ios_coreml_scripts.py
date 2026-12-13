"""Unit tests for Phase 1 Core ML conversion & verification script helpers."""

from __future__ import annotations

import importlib.util
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "ios-app" / "scripts"


def _load_script(name: str, filename: str):
    path = SCRIPTS_DIR / filename
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


convert_mod = _load_script("convert_coreml_models", "convert-coreml-models.py")
verify_mod = _load_script("verify_coreml_models", "verify-coreml-models.py")


def test_model_specs_match_pwa_manifest():
    pwa_manifest = json.loads((REPO_ROOT / "pwa" / "models.manifest.json").read_text(encoding="utf-8"))
    for spec in convert_mod.MODEL_SPECS.values():
        entry = pwa_manifest["models"][spec.manifest_id]
        mdx = entry["mdx"]
        assert spec.n_fft == mdx["nFft"]
        assert spec.hop == mdx["hop"]
        assert spec.dim_f == mdx["dimF"]
        assert spec.dim_t == mdx["dimT"]
        assert spec.compensate == pytest.approx(mdx["compensate"])
        assert spec.hf_air_preserve is bool(mdx["hfAirPreserve"])


def test_snr_db_accuracy():
    ref = np.ones((1, 4, 8, 8), dtype=np.float32)
    assert convert_mod.snr_db(ref, ref) > 100.0
    noisy = ref + 0.01
    assert 39.0 < convert_mod.snr_db(ref, noisy) < 41.0
    assert verify_mod.snr_db(ref, noisy) == pytest.approx(convert_mod.snr_db(ref, noisy))


def test_resolve_model_specs_rejects_unknown():
    specs = convert_mod.resolve_model_specs(["mdx-9703"])
    assert [s.id for s in specs] == ["mdx-9703"]
    with pytest.raises(ValueError, match="Unknown model id"):
        convert_mod.resolve_model_specs(["nonexistent"])


def test_deterministic_zip_reproducible(tmp_path: Path):
    src = tmp_path / "mdx-9703.mlmodelc"
    (src / "weights").mkdir(parents=True)
    (src / "model.mil").write_text("program(1.3) {}\n", encoding="utf-8")
    (src / "weights" / "weight.bin").write_bytes(b"\x01\x02\x03\x04" * 64)

    zip_a = tmp_path / "a.mlmodelc.zip"
    zip_b = tmp_path / "b.mlmodelc.zip"
    verify_mod.zip_directory_deterministic(src, zip_a)
    verify_mod.zip_directory_deterministic(src, zip_b)

    assert verify_mod.sha256_file(zip_a) == verify_mod.sha256_file(zip_b)
    with zipfile.ZipFile(zip_a, "r") as zf:
        names = sorted(zf.namelist())
        assert names == ["mdx-9703.mlmodelc/model.mil", "mdx-9703.mlmodelc/weights/weight.bin"]


def test_manifest_update_populates_release_metadata():
    specs = convert_mod.resolve_model_specs(["mdx-9703", "voc-ft"])
    manifest = convert_mod.build_manifest_dict(specs)
    assert manifest["targetIos"] == "18.0"
    assert manifest["computeUnits"] == "cpuAndNeuralEngine"

    verify_mod.update_manifest_with_verified_model(
        manifest,
        "voc-ft",
        sha256="abc123",
        size_bytes=123456,
        verified_snr_db=44.567,
        latency_ms=18.234,
        release_tag="ios-models-v1",
    )
    entry = manifest["models"]["voc-ft"]
    assert entry["sha256"] == "abc123"
    assert entry["sizeBytes"] == 123456
    assert entry["verifiedSnrDb"] == 44.57
    assert entry["latencyMs"] == 18.23
    assert entry["downloadUrl"] == (
        "https://github.com/Mqsirrel/yt-clean-pipeline/releases/download/ios-models-v1/voc-ft.mlmodelc.zip"
    )


def test_verify_runtime_guard_on_non_macos(monkeypatch):
    monkeypatch.setattr(verify_mod.platform, "system", lambda: "Linux")
    with pytest.raises(RuntimeError, match="requires macOS"):
        verify_mod.ensure_macos_coreml_runtime()


def test_resolve_compute_precision_modes():
    class _FakeOp:
        def __init__(self, op_type: str):
            self.op_type = op_type

    class _FakeFP16ComputePrecision:
        def __init__(self, op_selector):
            self.op_selector = op_selector

    class _FakeCt:
        class precision:
            FLOAT16 = "fp16"
            FLOAT32 = "fp32"

        class transform:
            FP16ComputePrecision = _FakeFP16ComputePrecision

    assert convert_mod.resolve_compute_precision(_FakeCt, "fp16") == "fp16"
    assert convert_mod.resolve_compute_precision(_FakeCt, "fp32") == "fp32"
    no_bn = convert_mod.resolve_compute_precision(_FakeCt, "fp16-no-bn")
    assert no_bn.op_selector(_FakeOp("conv")) is True
    assert no_bn.op_selector(_FakeOp("batch_norm")) is False
    safe = convert_mod.resolve_compute_precision(_FakeCt, "fp16-safe")
    assert safe.op_selector(_FakeOp("conv")) is True
    assert safe.op_selector(_FakeOp("batch_norm")) is False
    assert safe.op_selector(_FakeOp("matmul")) is False
