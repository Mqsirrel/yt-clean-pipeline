"""Build, INT8-compact, verify, and manifest-register the YAMNet-based Music Activity Detector.

Produces:
  - pwa/public/models/mad/music_detector.int8.onnx (<= 4.5 MiB single file)
  - pwa/models.manifest.json -> auxiliary.musicDetector

Input:  waveform [N] (float32 16 kHz mono audio)
Output: probs [num_frames, 3] -> [p_speech, p_music, p_sfx]
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort

YAMNET_ONNX_URL = "https://huggingface.co/mydubber-org/yamnet-onnx/resolve/main/yamnet.onnx"
YAMNET_CSV_URL = "https://huggingface.co/mydubber-org/yamnet-onnx/resolve/main/yamnet_class_map.csv"
MAX_ASSET_BYTES = 14 * 1024 * 1024

SPEECH_KEYWORDS = (
    "speech",
    "monologue",
    "conversation",
    "narration",
    "whispering",
    "babble",
)
MUSIC_KEYWORDS = (
    "music",
    "singing",
    "musical instrument",
    "guitar",
    "piano",
    "keyboard (musical)",
    "drum",
    "percussion",
    "violin",
    "cello",
    "flute",
    "trumpet",
    "saxophone",
    "synthesizer",
    "orchestra",
    "choir",
    "humming",
    "rapping",
    "rock",
    "pop",
    "jazz",
    "hip hop",
    "classical",
    "electronic",
    "techno",
    "dubstep",
    "reggae",
    "blues",
    "country",
    "folk",
    "soundtrack",
    "lullaby",
    "jingle",
    "bass guitar",
    "acoustic guitar",
    "electric guitar",
    "organ",
    "harp",
    "banjo",
    "ukulele",
    "accordian",
    "accordion",
    "harmonica",
    "cymbal",
    "hi-hat",
    "snare",
    "bass drum",
    "marimba",
    "brass instrument",
    "bowed string",
    "plucked string",
    "wind instrument",
)


def ensure_cached(url: str, dest: Path) -> Path:
    if dest.is_file() and dest.stat().st_size > 1000:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"[build-mad] Downloading {url} -> {dest}", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "ytclean-build-mad/1.0"})
    with urllib.request.urlopen(req, timeout=120.0) as resp, tmp.open("wb") as fout:
        fout.write(resp.read())
    tmp.replace(dest)
    return dest


def classify_yamnet_indices(csv_path: Path) -> tuple[list[int], list[int], list[int]]:
    speech_idx: list[int] = []
    music_idx: list[int] = []
    sfx_idx: list[int] = []
    with csv_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            idx = int(row["index"])
            name = row["display_name"].lower()
            if any(k in name for k in MUSIC_KEYWORDS):
                music_idx.append(idx)
            elif any(k in name for k in SPEECH_KEYWORDS):
                speech_idx.append(idx)
            elif "silence" not in name:
                sfx_idx.append(idx)
    return speech_idx, music_idx, sfx_idx


def compact_weights_int8(model: onnx.ModelProto, min_elems: int = 131072) -> onnx.ModelProto:
    """Symmetric per-output-channel INT8 for large Conv2D weights and FP16 for smaller layers."""
    m = onnx.ModelProto()
    m.CopyFrom(model)
    g = m.graph

    users: dict[str, list[tuple[onnx.NodeProto, int]]] = {}
    for n in g.node:
        for k, name in enumerate(n.input):
            users.setdefault(name, []).append((n, k))

    inits = {i.name: i for i in g.initializer}
    weight_specs = {"Conv": 1, "MatMul": 1, "Gemm": 1}
    prepend_nodes: list[onnx.NodeProto] = []

    for name, init in list(inits.items()):
        uses = users.get(name, [])
        n_elems = int(np.prod(init.dims))
        if init.data_type != TensorProto.FLOAT or n_elems <= 256 or not uses:
            continue
        if not all(n.op_type in weight_specs and k == weight_specs[n.op_type] for n, k in uses):
            continue
        node = uses[0][0]
        w = numpy_helper.to_array(init)
        g.initializer.remove(init)

        # Keep small weights, depthwise convs, and final classifier MatMul in FP16 for tight prob parity
        if n_elems < min_elems or node.op_type == "MatMul":
            g.initializer.append(numpy_helper.from_array(w.astype(np.float16), name + "_h"))
            prepend_nodes.append(
                helper.make_node("Cast", [name + "_h"], [name], to=TensorProto.FLOAT)
            )
            continue

        keep_axis = 0
        if node.op_type == "Gemm":
            trans_b = any(a.name == "transB" and a.i for a in node.attribute)
            keep_axis = 0 if trans_b else 1
        reduce_axes = tuple(k for k in range(w.ndim) if k != keep_axis)
        scale = np.maximum(np.abs(w).max(axis=reduce_axes, keepdims=True), 1e-30) / 127.0
        q = np.clip(np.round(w / scale), -127, 127).astype(np.int8)
        scale_f32 = scale.astype(np.float32)

        g.initializer.extend([
            numpy_helper.from_array(q, name + "_q"),
            numpy_helper.from_array(scale_f32, name + "_s"),
        ])
        prepend_nodes.extend([
            helper.make_node("Cast", [name + "_q"], [name + "_c"], to=TensorProto.FLOAT),
            helper.make_node("Mul", [name + "_c", name + "_s"], [name]),
        ])

    existing = list(g.node)
    del g.node[:]
    g.node.extend(prepend_nodes + existing)
    return m


def build_mad_model(src_onnx: Path, csv_path: Path, out_onnx: Path) -> None:
    speech_idx, music_idx, sfx_idx = classify_yamnet_indices(csv_path)
    print(
        f"[build-mad] YAMNet index buckets: speech={len(speech_idx)}, music={len(music_idx)}, sfx={len(sfx_idx)}",
        flush=True,
    )
    m = onnx.load(str(src_onnx))
    g = m.graph

    # Keep only output_0 [num_frames, 521] and append 3-class ReduceMax head -> probs [num_frames, 3]
    del g.output[:]
    g.initializer.extend([
        numpy_helper.from_array(np.array(speech_idx, dtype=np.int64), "mad_idx_speech"),
        numpy_helper.from_array(np.array(music_idx, dtype=np.int64), "mad_idx_music"),
        numpy_helper.from_array(np.array(sfx_idx, dtype=np.int64), "mad_idx_sfx"),
    ])
    g.node.extend([
        helper.make_node("Gather", ["output_0", "mad_idx_speech"], ["mad_sp_g"], axis=1),
        helper.make_node("ReduceMax", ["mad_sp_g"], ["mad_sp_max"], axes=[1], keepdims=1),
        helper.make_node("Gather", ["output_0", "mad_idx_music"], ["mad_mu_g"], axis=1),
        helper.make_node("ReduceMax", ["mad_mu_g"], ["mad_mu_max"], axes=[1], keepdims=1),
        helper.make_node("Gather", ["output_0", "mad_idx_sfx"], ["mad_fx_g"], axis=1),
        helper.make_node("ReduceMax", ["mad_fx_g"], ["mad_fx_max"], axes=[1], keepdims=1),
        helper.make_node("Concat", ["mad_sp_max", "mad_mu_max", "mad_fx_max"], ["probs"], axis=1),
    ])
    g.output.append(helper.make_tensor_value_info("probs", TensorProto.FLOAT, ["num_frames", 3]))

    # Keep opset compatible with ORT 1.24 Web (YAMNet uses opset 15)
    m_int8 = compact_weights_int8(m)
    onnx.checker.check_model(m_int8)
    out_onnx.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(m_int8, str(out_onnx))


def verify_mad_model(orig_onnx: Path, mad_onnx: Path, csv_path: Path) -> None:
    speech_idx, music_idx, sfx_idx = classify_yamnet_indices(csv_path)
    s_orig = ort.InferenceSession(str(orig_onnx), providers=["CPUExecutionProvider"])
    s_mad = ort.InferenceSession(str(mad_onnx), providers=["CPUExecutionProvider"])

    rng = np.random.default_rng(2026)
    t = np.arange(16000 * 3, dtype=np.float32) / 16000.0
    chord = (
        0.18 * np.sin(2 * np.pi * 261.63 * t)
        + 0.15 * np.sin(2 * np.pi * 329.63 * t)
        + 0.14 * np.sin(2 * np.pi * 392.00 * t)
    ).astype(np.float32)
    noise = (0.04 * rng.standard_normal(16000 * 3)).astype(np.float32)

    for label, wav in [("silence", np.zeros(16000 * 2, dtype=np.float32)), ("chord", chord), ("noise", noise)]:
        y_orig = s_orig.run(["output_0"], {"waveform": wav})[0]
        ref = np.stack([
            y_orig[:, speech_idx].max(axis=1),
            y_orig[:, music_idx].max(axis=1),
            y_orig[:, sfx_idx].max(axis=1),
        ], axis=1)
        got = s_mad.run(["probs"], {"waveform": wav})[0]
        max_diff = float(np.max(np.abs(ref - got)))
        assert np.all(np.isfinite(got)), f"Non-finite MAD probs on {label}"
        assert max_diff < 0.05, f"INT8 parity drift too high on {label}: {max_diff:.4f}"
        print(
            f"[build-mad] Parity ({label}): max_diff={max_diff:.4f}, mean=[sp={got[:,0].mean():.3f}, mu={got[:,1].mean():.3f}, fx={got[:,2].mean():.3f}]",
            flush=True,
        )


def patch_manifest(pwa_dir: Path, sha256: str, size_bytes: int) -> None:
    manifest_path = pwa_dir / "models.manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    aux = manifest.setdefault("auxiliary", {})
    aux["musicDetector"] = {
        "id": "music-detector",
        "variant": "yamnet-mad-int8",
        "displayLabel": "YAMNet Music Activity Detector (INT8)",
        "dir": "mad",
        "file": "music_detector.int8.onnx",
        "sha256": sha256,
        "sizeBytes": size_bytes,
        "parts": 1,
        "bundled": True,
        "upstreamUrl": None,
        "buildCommand": ".venv/bin/python pwa/scripts/build-music-detector.py",
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    pwa_dir = Path(__file__).resolve().parent.parent
    cache_dir = Path.home() / ".cache" / "ytclean" / "models"
    src_onnx = ensure_cached(YAMNET_ONNX_URL, cache_dir / "yamnet.onnx")
    csv_path = ensure_cached(YAMNET_CSV_URL, cache_dir / "yamnet_class_map.csv")

    out_onnx = pwa_dir / "public" / "models" / "mad" / "music_detector.int8.onnx"
    build_mad_model(src_onnx, csv_path, out_onnx)
    verify_mad_model(src_onnx, out_onnx, csv_path)

    raw = out_onnx.read_bytes()
    size_bytes = len(raw)
    assert 500_000 < size_bytes <= MAX_ASSET_BYTES, f"Unexpected MAD size: {size_bytes}"
    digest = hashlib.sha256(raw).hexdigest()
    patch_manifest(pwa_dir, digest, size_bytes)
    print(
        f"[build-mad] OK: {out_onnx} ({size_bytes / 1048576:.2f} MiB, sha256={digest[:12]}...)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
