"""Build and verify ultra-fast pure-Conv2D ONNX models for browser WASM & WebGPU:
1. spleeter-wiener.fp16.onnx (3 split parts <= 14.5 MiB each):
   Clean fused 2-stem Wiener mask U-Net (~37.4 MB) with NCHW [B, 2, T, 1024] I/O,
   static Conv/ConvTranspose padding (zero ConstantOfShape/Slice bloat), and FP32 Wiener ratio.
2. mdx-9703.fp16.onnx (1 file ~14.15 MiB):
   UVR_MDXNET_1_9703 converted safely to FP16 weights/compute with single-consumer BN folding
   and FP32 I/O [B, 4, 2048, 256].
"""

from __future__ import annotations

import hashlib
import json
import sys
import tarfile
import tempfile
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort

SPLEETER_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
    "source-separation-models/sherpa-onnx-spleeter-2stems-fp16.tar.bz2"
)
MDX_URL = (
    "https://huggingface.co/k2-fsa/sherpa-onnx-models/resolve/main/"
    "source-separation-models/UVR_MDXNET_1_9703.onnx"
)
MAX_PART_BYTES = int(14.5 * 1024 * 1024)  # Strictly < 15 MiB (< 25 MiB Cloudflare limit)


def patch_manifest(pwa_dir: Path, model_id: str, updates: dict, sub_key: str | None = None) -> None:
    """Update a model entry (or nested sub-key such as mdx/fastVariant) in pwa/models.manifest.json."""
    manifest_path = pwa_dir / "models.manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    target = manifest["models"][model_id]
    if sub_key:
        target = target[sub_key]
    target.update(updates)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def ensure_cached(url: str, cache_path: Path) -> Path:
    if cache_path.is_file() and cache_path.stat().st_size > 1_000_000:
        return cache_path
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_suffix(cache_path.suffix + ".part")
    print(f"[build-fast-models] Downloading {url} -> {cache_path}")
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(cache_path)
    return cache_path


def snr_db(ref: np.ndarray, est: np.ndarray) -> float:
    return float(10.0 * np.log10((np.sum(ref**2) + 1e-12) / (np.sum((ref - est) ** 2) + 1e-12)))


def extract_clean_spleeter_branch(src_path: Path, prefix: str, in_fp16_name: str):
    """Strip wrapper Transpose/Cast/Pad/ConstantOfShape/Slice/Mul from one Spleeter stem
    and return clean NCHW nodes ending at FP16 Sigmoid mask output."""
    m = onnx.load(str(src_path))
    raw_inits = {i.name: numpy_helper.to_array(i) for i in m.graph.initializer}

    # Map upstream tensor -> tensor replacing Identity, Pad_k outputs, and Slice_j+1 outputs
    tensor_remap: dict[str, str] = {}
    conv_pad_inputs: dict[str, str] = {}  # pad_out -> pad_data_in
    slice_pair_map: dict[str, str] = {}  # slice_out -> up_convt_out

    nodes_by_out = {}
    for n in m.graph.node:
        for o in n.output:
            nodes_by_out[o] = n
        if n.op_type == "Identity":
            tensor_remap[n.output[0]] = n.input[0]

    for n in m.graph.node:
        if n.op_type == "Pad":
            conv_pad_inputs[n.output[0]] = n.input[0]
        elif n.op_type == "Slice":
            src = n.input[0]
            src_node = nodes_by_out.get(src)
            if src_node and src_node.op_type == "ConvTranspose":
                slice_pair_map[n.output[0]] = src
            elif src in slice_pair_map:
                slice_pair_map[n.output[0]] = slice_pair_map[src]

    # /Transpose_output_0 -> in_fp16_name directly
    tensor_remap["/Transpose_output_0"] = in_fp16_name
    for pad_out, pad_in in conv_pad_inputs.items():
        tensor_remap[pad_out] = pad_in
    for sl_out, ct_out in slice_pair_map.items():
        tensor_remap[sl_out] = ct_out

    def resolve_alias(name: str) -> str:
        seen: set[str] = set()
        while name in tensor_remap and name not in seen:
            seen.add(name)
            name = tensor_remap[name]
        return name

    def map_name(name: str) -> str:
        resolved = resolve_alias(name)
        if resolved == in_fp16_name:
            return resolved
        return f"{prefix}{resolved}"

    kept_ops = {"Conv", "ConvTranspose", "BatchNormalization", "LeakyRelu", "Relu", "Concat", "Sigmoid"}
    candidate_nodes: list[onnx.NodeProto] = []
    sigmoid_out_orig = ""

    for n in m.graph.node:
        if n.op_type not in kept_ops:
            continue
        candidate_nodes.append(n)
        if n.op_type == "Sigmoid":
            sigmoid_out_orig = map_name(n.output[0])

    # Keep only nodes backward-reachable from Sigmoid (drops dead /Concat_0..5 pad helpers).
    live_tensors: set[str] = {sigmoid_out_orig}
    reachable_nodes: list[onnx.NodeProto] = []
    for n in reversed(candidate_nodes):
        mapped_outs = [map_name(o) for o in n.output]
        if any(mo in live_tensors for mo in mapped_outs):
            reachable_nodes.append(n)
            for inp in n.input:
                live_tensors.add(map_name(inp))
    reachable_nodes.reverse()

    clean_nodes: list[onnx.NodeProto] = []
    used_inits: set[str] = set()
    sigmoid_out = sigmoid_out_orig

    for n in reachable_nodes:
        new_node = onnx.NodeProto()
        new_node.op_type = n.op_type
        new_node.name = f"{prefix}{n.name or n.op_type}"
        for inp in n.input:
            resolved_in = resolve_alias(inp)
            mapped_in = in_fp16_name if resolved_in == in_fp16_name else f"{prefix}{resolved_in}"
            new_node.input.append(mapped_in)
            if resolved_in in raw_inits:
                used_inits.add(resolved_in)
        for out in n.output:
            new_node.output.append(map_name(out))

        # Copy and update attributes
        has_pads = False
        for attr in n.attribute:
            a = onnx.AttributeProto()
            a.CopyFrom(attr)
            if n.op_type in ("Conv", "ConvTranspose") and attr.name == "pads":
                has_pads = True
                # Only update conv..conv5 and up1..up6 (preserve up7 dilated conv's pads=[3,3,3,3])
                if any(k in (n.name or "") for k in ("/conv", "/up1", "/up2", "/up3", "/up4", "/up5", "/up6")):
                    del a.ints[:]
                    a.ints.extend([1, 1, 2, 2])
            new_node.attribute.append(a)
        if not has_pads and n.op_type in ("Conv", "ConvTranspose"):
            if any(k in (n.name or "") for k in ("/conv", "/up1", "/up2", "/up3", "/up4", "/up5", "/up6")):
                new_node.attribute.append(helper.make_attribute("pads", [1, 1, 2, 2]))

        clean_nodes.append(new_node)

    branch_inits = [
        numpy_helper.from_array(raw_inits[k], name=f"{prefix}{k}")
        for k in sorted(used_inits)
    ]
    return clean_nodes, branch_inits, sigmoid_out


def build_spleeter_wiener(pwa_dir: Path, cache_dir: Path) -> None:
    tar_path = ensure_cached(SPLEETER_URL, cache_dir / "sherpa-onnx-spleeter-2stems-fp16.tar.bz2")
    with tempfile.TemporaryDirectory(prefix="spleeter_build_") as td_str:
        td = Path(td_str)
        with tarfile.open(tar_path, "r:bz2") as tf:
            tf.extractall(td, filter="data")

        voc_path = next(td.rglob("vocals.fp16.onnx"))
        acc_path = next(td.rglob("accompaniment.fp16.onnx"))

        v_nodes, v_inits, v_sig = extract_clean_spleeter_branch(voc_path, "v_", "x16")
        a_nodes, a_inits, a_sig = extract_clean_spleeter_branch(acc_path, "a_", "x16")

        eps = numpy_helper.from_array(np.array([1e-7], dtype=np.float32), name="wiener_eps")

        # Cast Sigmoid masks to FP32 before squaring/dividing to prevent FP16 underflow.
        fusion_nodes = [
            helper.make_node("Cast", ["x"], ["x16"], name="cast_in", to=TensorProto.FLOAT16),
            *v_nodes,
            *a_nodes,
            helper.make_node("Cast", [v_sig], ["v_mask32"], name="cast_v32", to=TensorProto.FLOAT),
            helper.make_node("Cast", [a_sig], ["a_mask32"], name="cast_a32", to=TensorProto.FLOAT),
            helper.make_node("Mul", ["v_mask32", "v_mask32"], ["v_sq"], name="wiener_v_sq"),
            helper.make_node("Mul", ["a_mask32", "a_mask32"], ["a_sq"], name="wiener_a_sq"),
            helper.make_node("Add", ["v_sq", "a_sq"], ["va_sum"], name="wiener_sum"),
            helper.make_node("Add", ["va_sum", "wiener_eps"], ["va_denom"], name="wiener_denom"),
            helper.make_node("Div", ["v_sq", "va_denom"], ["mask"], name="wiener_div"),
        ]

        x_vi = helper.make_tensor_value_info("x", TensorProto.FLOAT, ["B", 2, "T", 1024])
        y_vi = helper.make_tensor_value_info("mask", TensorProto.FLOAT, ["B", 2, "T", 1024])
        graph = helper.make_graph(
            fusion_nodes,
            "spleeter_wiener_fp16",
            [x_vi],
            [y_vi],
            initializer=[*v_inits, *a_inits, eps],
        )
        fused = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
        fused.ir_version = 9
        onnx.checker.check_model(fused)

        fused_path = td / "spleeter-wiener.fp16.onnx"
        onnx.save(fused, str(fused_path))

        # Verify against reference vocals.fp16 + accompaniment.fp16 on T=512
        rng = np.random.default_rng(2026)
        mag_test = np.abs(rng.standard_normal((1, 2, 512, 1024), dtype=np.float32)) * 0.5 + 0.05
        # Original models expect [2, num_splits, 512, 1024]
        orig_feed = np.transpose(mag_test, (1, 0, 2, 3))
        sv = ort.InferenceSession(str(voc_path), providers=["CPUExecutionProvider"])
        sa = ort.InferenceSession(str(acc_path), providers=["CPUExecutionProvider"])
        ov = np.transpose(sv.run(None, {"x": orig_feed})[0], (1, 0, 2, 3))
        oa = np.transpose(sa.run(None, {"x": orig_feed})[0], (1, 0, 2, 3))
        ref_mask = (ov**2) / (ov**2 + oa**2 + 1e-7)

        sf = ort.InferenceSession(str(fused_path), providers=["CPUExecutionProvider"])
        est_mask = sf.run(None, {"x": mag_test})[0]
        # Original wraps mag * mask, so divide ref by mag if needed? Wait: compare mag*ref_mask vs mag*est_mask!
        ref_out = mag_test * ((ov**2) / (ov**2 + oa**2 + 1e-7))
        est_out = mag_test * est_mask
        s_db = snr_db(ref_out, est_out)
        if s_db < 55.0:
            raise RuntimeError(f"Spleeter fused SNR {s_db:.2f} dB < 55.0 dB")

        # Verify dynamic T=128 and T=256 also run cleanly
        for test_t in (128, 256):
            dyn_x = np.abs(rng.standard_normal((1, 2, test_t, 1024), dtype=np.float32)) * 0.2
            dyn_y = sf.run(None, {"x": dyn_x})[0]
            if dyn_y.shape != (1, 2, test_t, 1024):
                raise RuntimeError(f"Unexpected output shape for T={test_t}: {dyn_y.shape}")

        raw = fused_path.read_bytes()
        size_bytes = len(raw)
        digest = hashlib.sha256(raw).hexdigest()
        out_dir = pwa_dir / "public" / "models" / "spleeter"
        out_dir.mkdir(parents=True, exist_ok=True)
        for old in out_dir.glob("spleeter-wiener.fp16.onnx*"):
            old.unlink()

        parts_count = (size_bytes + MAX_PART_BYTES - 1) // MAX_PART_BYTES
        chunk_size = (size_bytes + parts_count - 1) // parts_count
        part_sizes: list[int] = []
        for i in range(parts_count):
            chunk = raw[i * chunk_size : (i + 1) * chunk_size]
            if len(chunk) > MAX_PART_BYTES:
                raise RuntimeError(f"Spleeter part{i} size {len(chunk)} > {MAX_PART_BYTES}")
            (out_dir / f"spleeter-wiener.fp16.onnx.part{i}").write_bytes(chunk)
            part_sizes.append(len(chunk))

        patch_manifest(
            pwa_dir,
            "spleeter",
            {
                "file": "spleeter-wiener.fp16.onnx",
                "sha256": digest,
                "sizeBytes": size_bytes,
                "parts": parts_count,
            },
        )
        print(
            f"[build-fast-models] spleeter-wiener.fp16.onnx OK: "
            f"{size_bytes/1048576:.2f} MB, parts={part_sizes}, SNR={s_db:.2f} dB, nodes={len(fused.graph.node)}"
        )


def fold_single_consumer_bn_fp32(model: onnx.ModelProto) -> onnx.ModelProto:
    """Safely fold Conv/ConvTranspose -> BatchNormalization ONLY when the Conv output has 1 consumer."""
    m = onnx.ModelProto()
    m.CopyFrom(model)
    consumer_count: Counter[str] = Counter()
    for n in m.graph.node:
        for inp in n.input:
            consumer_count[inp] += 1
    for o in m.graph.output:
        consumer_count[o.name] += 1

    inits = {i.name: numpy_helper.to_array(i).copy() for i in m.graph.initializer}
    node_by_out = {}
    for n in m.graph.node:
        for o in n.output:
            node_by_out[o] = n

    folded_bn_indices: set[int] = set()
    output_remap: dict[str, str] = {}

    for idx, n in enumerate(m.graph.node):
        if n.op_type != "BatchNormalization":
            continue
        conv = node_by_out.get(n.input[0])
        if not conv or conv.op_type not in ("Conv", "ConvTranspose") or consumer_count[n.input[0]] != 1:
            continue
        if conv.op_type == "ConvTranspose":
            group = next((a.i for a in conv.attribute if a.name == "group"), 1)
            if group != 1:
                continue
        w_name = conv.input[1]
        if w_name not in inits or any(k not in inits for k in n.input[1:5]):
            continue
        w = inits[w_name].astype(np.float64)
        c_out = w.shape[0] if conv.op_type == "Conv" else w.shape[1]
        b = (
            inits[conv.input[2]].astype(np.float64)
            if len(conv.input) >= 3 and conv.input[2] in inits
            else np.zeros(c_out, dtype=np.float64)
        )
        gamma = inits[n.input[1]].astype(np.float64)
        beta = inits[n.input[2]].astype(np.float64)
        mean = inits[n.input[3]].astype(np.float64)
        var = inits[n.input[4]].astype(np.float64)
        eps = next((a.f for a in n.attribute if a.name == "epsilon"), 1e-5)

        scale = gamma / np.sqrt(var + eps)
        w_shape = (-1, 1, 1, 1) if conv.op_type == "Conv" else (1, -1, 1, 1)
        new_w = (w * scale.reshape(w_shape)).astype(np.float32)
        new_b = (beta + (b - mean) * scale).astype(np.float32)
        inits[w_name] = new_w
        if len(conv.input) >= 3 and conv.input[2] in inits:
            inits[conv.input[2]] = new_b
        else:
            b_name = f"{conv.name}_bn_bias"
            inits[b_name] = new_b
            conv.input.append(b_name)
        output_remap[n.output[0]] = n.input[0]
        folded_bn_indices.add(idx)

    new_nodes = []
    for idx, n in enumerate(m.graph.node):
        if idx in folded_bn_indices:
            continue
        nn = onnx.NodeProto()
        nn.CopyFrom(n)
        for i, inp in enumerate(nn.input):
            while inp in output_remap:
                inp = output_remap[inp]
            nn.input[i] = inp
        new_nodes.append(nn)

    del m.graph.node[:]
    m.graph.node.extend(new_nodes)

    used_inputs = {inp for n in m.graph.node for inp in n.input}
    del m.graph.initializer[:]
    for name, arr in inits.items():
        if name in used_inputs:
            m.graph.initializer.append(numpy_helper.from_array(arr, name=name))
    return m


def make_dynamic_time_axis(model: onnx.ModelProto) -> onnx.ModelProto:
    """Replace static T=256 on input/output axis 3 with symbolic 'T' and clear stale value_info."""
    m = onnx.ModelProto()
    m.CopyFrom(model)
    for tensor in list(m.graph.input) + list(m.graph.output):
        dims = tensor.type.tensor_type.shape.dim
        if len(dims) >= 1 and not dims[0].dim_param:
            dims[0].ClearField("dim_value")
            dims[0].dim_param = "batch_size"
        if len(dims) >= 4:
            dims[3].ClearField("dim_value")
            dims[3].dim_param = "T"
    del m.graph.value_info[:]
    return m


def convert_internal_fp32_to_fp16(model: onnx.ModelProto) -> onnx.ModelProto:
    m = onnx.ModelProto()
    m.CopyFrom(model)
    for init in m.graph.initializer:
        if init.data_type == TensorProto.FLOAT:
            arr = numpy_helper.to_array(init)
            init.CopyFrom(
                numpy_helper.from_array(np.clip(arr, -65000.0, 65000.0).astype(np.float16), name=init.name)
            )
    for n in m.graph.node:
        if n.op_type == "Constant":
            for attr in n.attribute:
                if attr.name == "value" and attr.t.data_type == TensorProto.FLOAT:
                    arr = numpy_helper.to_array(attr.t)
                    attr.t.CopyFrom(
                        numpy_helper.from_array(np.clip(arr, -65000.0, 65000.0).astype(np.float16))
                    )
        elif n.op_type == "Cast":
            for attr in n.attribute:
                if attr.name == "to" and attr.i == TensorProto.FLOAT:
                    attr.i = TensorProto.FLOAT16

    for vi in m.graph.value_info:
        if vi.type.tensor_type.elem_type == TensorProto.FLOAT:
            vi.type.tensor_type.elem_type = TensorProto.FLOAT16

    in_casts = []
    for inp in m.graph.input:
        if inp.type.tensor_type.elem_type == TensorProto.FLOAT:
            orig = inp.name
            cast_out = orig + "_fp16"
            for n in m.graph.node:
                for i, x in enumerate(n.input):
                    if x == orig:
                        n.input[i] = cast_out
            in_casts.append(
                helper.make_node("Cast", [orig], [cast_out], name=f"cast_in_{orig}", to=TensorProto.FLOAT16)
            )
    for c in reversed(in_casts):
        m.graph.node.insert(0, c)

    out_casts = []
    for out in m.graph.output:
        if out.type.tensor_type.elem_type == TensorProto.FLOAT:
            orig = out.name
            cast_in = orig + "_fp16"
            for n in m.graph.node:
                for i, x in enumerate(n.output):
                    if x == orig:
                        n.output[i] = cast_in
            out_casts.append(
                helper.make_node("Cast", [cast_in], [orig], name=f"cast_out_{orig}", to=TensorProto.FLOAT)
            )
    for c in out_casts:
        m.graph.node.append(c)

    del m.opset_import[:]
    m.opset_import.append(helper.make_opsetid("", 17))
    m.ir_version = 9
    return m


def build_mdx_fp16(pwa_dir: Path, cache_dir: Path) -> None:
    src_path = ensure_cached(MDX_URL, cache_dir / "UVR_MDXNET_1_9703.onnx")
    orig_model = onnx.load(str(src_path))
    folded = make_dynamic_time_axis(fold_single_consumer_bn_fp32(orig_model))

    with tempfile.TemporaryDirectory(prefix="mdx_build_") as td_str:
        td = Path(td_str)
        folded_path = td / "mdx_folded.onnx"
        onnx.save(folded, str(folded_path))

        rng = np.random.default_rng(2026)
        x = rng.standard_normal((1, 4, 2048, 256)).astype(np.float32) * 0.2
        x128 = rng.standard_normal((1, 4, 2048, 128)).astype(np.float32) * 0.2
        s_orig = ort.InferenceSession(str(src_path), providers=["CPUExecutionProvider"])
        s_fold = ort.InferenceSession(str(folded_path), providers=["CPUExecutionProvider"])
        y_orig = s_orig.run(None, {"input": x})[0]
        y_fold = s_fold.run(None, {"input": x})[0]
        y_fold128 = s_fold.run(None, {"input": x128})[0]
        fold_snr = snr_db(y_orig, y_fold)
        if fold_snr < 80.0:
            raise RuntimeError(f"MDX BN-folding SNR {fold_snr:.2f} dB < 80.0 dB")

        m16 = convert_internal_fp32_to_fp16(folded)
        onnx.checker.check_model(m16)
        out_dir = pwa_dir / "public" / "models" / "mdx"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "mdx-9703.fp16.onnx"
        onnx.save(m16, str(out_path))

        s16 = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
        y16 = s16.run(None, {"input": x})[0]
        y16_128 = s16.run(None, {"input": x128})[0]
        fp16_snr = snr_db(y_orig, y16)
        fp16_snr_128 = snr_db(y_fold128, y16_128)
        if fp16_snr < 40.0 or fp16_snr_128 < 40.0:
            raise RuntimeError(f"MDX FP16 SNR too low: T256={fp16_snr:.2f} dB, T128={fp16_snr_128:.2f} dB")

        raw = out_path.read_bytes()
        size_bytes = len(raw)
        if size_bytes > MAX_PART_BYTES:
            raise RuntimeError(f"MDX FP16 size {size_bytes} exceeds MAX_PART_BYTES={MAX_PART_BYTES}")
        digest = hashlib.sha256(raw).hexdigest()

        patch_manifest(
            pwa_dir,
            "mdx",
            {
                "file": "mdx-9703.fp16.onnx",
                "sha256": digest,
                "sizeBytes": size_bytes,
                "parts": 1,
            },
        )
        patch_manifest(
            pwa_dir,
            "mdx",
            {
                "nFft": 6144,
                "hop": 1024,
                "dimF": 2048,
                "dimT": 256,
                "mobileDimT": 128,
                "compensate": 1.035,
            },
            sub_key="mdx",
        )
        print(
            f"[build-fast-models] mdx-9703.fp16.onnx OK: "
            f"{size_bytes/1048576:.2f} MB, fold_SNR={fold_snr:.2f} dB, FP16_SNR(256/128)={fp16_snr:.2f}/{fp16_snr_128:.2f} dB, nodes={len(m16.graph.node)}"
        )


def main() -> int:
    pwa_dir = Path(__file__).resolve().parent.parent
    cache_dir = Path.home() / ".cache" / "ytclean" / "models"
    build_spleeter_wiener(pwa_dir, cache_dir)
    build_mdx_fp16(pwa_dir, cache_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
