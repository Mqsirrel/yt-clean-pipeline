"""Build, verify, split (<= 14.5 MiB/part), and manifest-register Project HYPERCLEAN v3 local models:
1. UVR-MDX-NET-Voc_FT -> pwa/public/models/vocft/voc-ft.fp16.onnx.part0..N
2. UVR-MDX-NET-Inst_HQ_5 -> pwa/public/models/insthq5/inst-hq5.fp16.onnx.part0..N
3. audiojs/scnet (INT8, 12.9 MiB) -> pwa/public/models/scnet/scnet.int8.onnx

Run via:
  uv run --no-sync --with musdb python pwa/scripts/build-v3-local-models.py
"""

from __future__ import annotations

import collections
import gc
import hashlib
import importlib.util
import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort

VOC_FT_URL = "https://github.com/TRvlvr/model_repo/releases/download/all_public_uvr_models/UVR-MDX-NET-Voc_FT.onnx"
INST_HQ5_URL = "https://github.com/TRvlvr/model_repo/releases/download/all_public_uvr_models/UVR-MDX-NET-Inst_HQ_5.onnx"
SCNET_INT8_URL = "https://huggingface.co/audiojs/scnet/resolve/main/scnet.int8.onnx"
SCNET_SHA256 = None  # Verified dynamically and recorded in models.manifest.json
MIN_FP16_SNR_DB = 35.0


def load_build_fast_helpers(scripts_dir: Path):
    spec = importlib.util.spec_from_file_location(
        "build_fast_models", scripts_dir / "build-fast-models.py"
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def make_low_ram_session(model_path: Path | str) -> ort.InferenceSession:
    so = ort.SessionOptions()
    so.intra_op_num_threads = 3
    so.inter_op_num_threads = 1
    so.enable_cpu_mem_arena = False
    so.enable_mem_pattern = False
    return ort.InferenceSession(
        str(model_path), sess_options=so, providers=["CPUExecutionProvider"]
    )


def lookup_mdx_meta(repo_root: Path, onnx_path: Path) -> dict:
    # UVR mdx_model_data.json keys by MD5 of the last 10 MB (or full file); support both
    data_path = repo_root / "data" / "models" / "audio_separator" / "mdx_model_data.json"
    meta_map = json.loads(data_path.read_text(encoding="utf-8")) if data_path.is_file() else {}
    raw = onnx_path.read_bytes()
    full_md5 = hashlib.md5(raw).hexdigest()
    if full_md5 in meta_map:
        return meta_map[full_md5]
    # UVR mdx_model_data.json keys by MD5 of the last 10000 KiB (10,240,000 bytes)
    tail_bytes = 10000 * 1024
    tail_md5 = hashlib.md5(raw[-tail_bytes:]).hexdigest() if len(raw) > tail_bytes else full_md5
    if tail_md5 in meta_map:
        return meta_map[tail_md5]
    # Fallback: probe model input shape
    s = make_low_ram_session(onnx_path)
    shape = s.get_inputs()[0].shape
    dim_f = int(shape[2]) if len(shape) >= 3 and isinstance(shape[2], int) else 2048
    n_fft = 7680 if dim_f == 3072 else 6144
    return {"mdx_n_fft_scale_set": n_fft, "mdx_dim_f_set": dim_f, "compensate": 1.035}


def make_stft_tile(audio_2xn: np.ndarray, n_fft: int, hop: int, dim_f: int, dim_t: int) -> np.ndarray:
    pad = n_fft // 2
    win = (0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n_fft) / n_fft)).astype(np.float32)
    need_samples = (dim_t - 1) * hop + 1
    tile = np.zeros((1, 4, dim_f, dim_t), dtype=np.float32)
    for ch in range(min(2, audio_2xn.shape[0])):
        x = audio_2xn[ch]
        x = np.pad(x, (0, need_samples - len(x))) if len(x) < need_samples else x[:need_samples]
        xp = np.pad(x, (pad, pad), mode="reflect")
        frames = np.lib.stride_tricks.sliding_window_view(xp, n_fft)[::hop][:dim_t] * win
        spec = np.fft.rfft(frames, axis=-1)[:, :dim_f]
        tile[0, ch * 2] = spec.real.T.astype(np.float32)
        tile[0, ch * 2 + 1] = spec.imag.T.astype(np.float32)
    return tile


def compress_mdx_fp16_selective_int8(
    folded_fp32: onnx.ModelProto,
    min_weight_snr_db: float = 36.0,
    skip_edge_convs: int = 4,
) -> onnx.ModelProto:
    """Convert folded FP32 MDX model to FP16 with selective per-channel INT8->FP16 compression."""
    import sys as _sys

    bfm_mod = _sys.modules.get("build_fast_models")
    if bfm_mod is None:
        bfm_mod = load_build_fast_helpers(Path(__file__).resolve().parent)

    m16 = bfm_mod.convert_internal_fp32_to_fp16(folded_fp32)
    f32_inits = {i.name: numpy_helper.to_array(i) for i in folded_fp32.graph.initializer}
    inits = {i.name: numpy_helper.to_array(i) for i in m16.graph.initializer}
    users = collections.defaultdict(list)
    for n in m16.graph.node:
        for k, inp in enumerate(n.input):
            users[inp].append((n, k))

    conv_nodes = [n.name for n in m16.graph.node if n.op_type in ("Conv", "ConvTranspose")]
    skip_names = (
        set(conv_nodes[:skip_edge_convs] + conv_nodes[-skip_edge_convs:])
        if skip_edge_convs > 0 and len(conv_nodes) > 2 * skip_edge_convs
        else set()
    )

    final_nodes: list[onnx.NodeProto] = []
    extra_inits: dict[str, np.ndarray] = {}
    removed_inits: set[str] = set()
    q_count = 0

    for n in m16.graph.node:
        cp = onnx.NodeProto()
        cp.CopyFrom(n)
        if (
            cp.op_type in ("Conv", "ConvTranspose", "MatMul")
            and cp.name not in skip_names
            and len(cp.input) >= 2
            and cp.input[1] in f32_inits
            and len(users[cp.input[1]]) == 1
        ):
            wn = cp.input[1]
            w = f32_inits[wn]
            if w.size >= 4096:
                ax = 0 if cp.op_type == "Conv" else 1
                red = tuple(a for a in range(w.ndim) if a != ax)
                sc = np.maximum(np.abs(w).max(axis=red, keepdims=True), 1e-30) / 127.0
                q = np.clip(np.round(w / sc), -127, 127).astype(np.int8)
                w_snr = bfm_mod.snr_db(w, q.astype(np.float32) * sc.astype(np.float16).astype(np.float32))
                if w_snr >= min_weight_snr_db:
                    qn, cn, sn, dn = f"{wn}_i8", f"{wn}_c16", f"{wn}_s16", f"{wn}_dq"
                    extra_inits[qn] = q
                    extra_inits[sn] = sc.astype(np.float16)
                    removed_inits.add(wn)
                    final_nodes.append(helper.make_node("Cast", [qn], [cn], to=TensorProto.FLOAT16))
                    final_nodes.append(helper.make_node("Mul", [cn, sn], [dn]))
                    cp.input[1] = dn
                    q_count += 1
        final_nodes.append(cp)

    del m16.graph.node[:]
    m16.graph.node.extend(final_nodes)
    del m16.graph.initializer[:]
    for k, v in inits.items():
        if k not in removed_inits:
            m16.graph.initializer.append(numpy_helper.from_array(v, k))
    for k, v in extra_inits.items():
        m16.graph.initializer.append(numpy_helper.from_array(v, k))

    onnx.checker.check_model(m16)
    print(f"[build-v3] Selective INT8->FP16 quantized {q_count} tensors (min_w_snr={min_weight_snr_db} dB, skip_edge={skip_edge_convs})", flush=True)
    return m16


def build_mdx_fp16_variant(
    *,
    model_id: str,
    variant: str,
    display_label: str,
    src_url: str,
    src_filename: str,
    out_dir_name: str,
    out_filename: str,
    is_instrumental: bool,
    pwa_dir: Path,
    repo_root: Path,
    cache_dir: Path,
    bfm,
) -> None:
    import musdb

    src_path = bfm.ensure_cached(src_url, cache_dir / src_filename)
    meta = lookup_mdx_meta(repo_root, src_path)
    n_fft = int(meta.get("mdx_n_fft_scale_set", 6144))
    dim_f = int(meta.get("mdx_dim_f_set", 2048))
    hop = 1024
    dim_t = 256
    compensate = float(meta.get("compensate", 1.035))
    print(
        f"[build-v3] {model_id}: n_fft={n_fft}, dim_f={dim_f}, compensate={compensate}, primary={meta.get('primary_stem', '?')}",
        flush=True,
    )

    mdb_root = repo_root / "data" / "eval" / "musdb"
    mdb = musdb.DB(root=str(mdb_root), download=not mdb_root.exists(), subsets="test")
    tiles = [(tr.name, make_stft_tile(tr.audio.astype(np.float32).T, n_fft, hop, dim_f, dim_t)) for tr in mdb.tracks[:3]]

    with tempfile.TemporaryDirectory(prefix=f"{model_id}_build_") as td_str:
        td = Path(td_str)
        folded_path = td / f"{model_id}_folded.onnx"
        fp16_path = td / out_filename

        orig_model = onnx.load(str(src_path))
        folded = bfm.make_dynamic_time_axis(bfm.fold_single_consumer_bn_fp32(orig_model))
        del orig_model
        gc.collect()
        onnx.save(folded, str(folded_path))

        m16 = bfm.convert_internal_fp32_to_fp16(folded)
        onnx.checker.check_model(m16)
        onnx.save(m16, str(fp16_path))
        del m16
        gc.collect()

        s_orig = make_low_ram_session(src_path)
        inp_name = s_orig.get_inputs()[0].name
        ref_outputs = [s_orig.run(None, {inp_name: x})[0] for _name, x in tiles]
        del s_orig
        gc.collect()

        s_fold = make_low_ram_session(folded_path)
        fold_snrs = [bfm.snr_db(y_ref, s_fold.run(None, {inp_name: x})[0]) for (_, x), y_ref in zip(tiles, ref_outputs)]
        print(f"[build-v3] {model_id} fold SNRs: {[round(s, 2) for s in fold_snrs]} dB", flush=True)
        if min(fold_snrs) < 80.0:
            raise RuntimeError(f"{model_id} fold SNR < 80 dB: {fold_snrs}")
        del s_fold
        gc.collect()

        s16 = make_low_ram_session(fp16_path)
        fp16_snrs = [bfm.snr_db(y_ref, s16.run(None, {inp_name: x})[0]) for (_, x), y_ref in zip(tiles, ref_outputs)]
        y16_128 = s16.run(None, {inp_name: tiles[0][1][:, :, :, :128].copy()})[0]
        assert np.all(np.isfinite(y16_128)), f"{model_id} T=128 produced non-finite output"
        print(f"[build-v3] {model_id} FP16 SNRs: {[round(s, 2) for s in fp16_snrs]} dB", flush=True)
        del s16
        gc.collect()

        chosen = fp16_path
        final_name = out_filename
        if min(fp16_snrs) < MIN_FP16_SNR_DB:
            print(f"[build-v3] WARNING: {model_id} FP16 min SNR {min(fp16_snrs):.2f} < {MIN_FP16_SNR_DB}; using FP32", flush=True)
            chosen = folded_path
            final_name = out_filename.replace(".fp16.onnx", ".fp32.onnx")
        else:
            # Try selective per-channel INT8->FP16 compression with real-audio SNR gate (>= 33.0 dB)
            for min_w_snr, skip_edge in ((36.0, 4), (38.0, 6)):
                comp_path = td / f"{model_id}_i8_fp16_{int(min_w_snr)}.onnx"
                m_comp = compress_mdx_fp16_selective_int8(
                    folded, min_weight_snr_db=min_w_snr, skip_edge_convs=skip_edge
                )
                onnx.save(m_comp, str(comp_path))
                del m_comp
                gc.collect()
                s_comp = make_low_ram_session(comp_path)
                comp_snrs = [bfm.snr_db(y_ref, s_comp.run(None, {inp_name: x})[0]) for (_, x), y_ref in zip(tiles, ref_outputs)]
                y_comp_128 = s_comp.run(None, {inp_name: tiles[0][1][:, :, :, :128].copy()})[0]
                del s_comp
                gc.collect()
                print(
                    f"[build-v3] {model_id} selective INT8->FP16 (w_snr>={min_w_snr}, skip={skip_edge}) SNRs: {[round(s, 2) for s in comp_snrs]} dB",
                    flush=True,
                )
                if np.all(np.isfinite(y_comp_128)) and min(comp_snrs) >= 33.0:
                    chosen = comp_path
                    break

        del folded, ref_outputs, tiles
        gc.collect()

        raw = chosen.read_bytes()
        size_bytes = len(raw)
        digest = hashlib.sha256(raw).hexdigest()

        out_dir = pwa_dir / "public" / "models" / out_dir_name
        out_dir.mkdir(parents=True, exist_ok=True)
        for old in out_dir.glob("*"):
            old.unlink()

        max_part = bfm.MAX_PART_BYTES
        parts_count = (size_bytes + max_part - 1) // max_part
        chunk_size = (size_bytes + parts_count - 1) // parts_count
        part_sizes: list[int] = []
        for i in range(parts_count):
            chunk = raw[i * chunk_size : (i + 1) * chunk_size]
            assert len(chunk) <= max_part
            (out_dir / f"{final_name}.part{i}").write_bytes(chunk)
            part_sizes.append(len(chunk))

        manifest_path = pwa_dir / "models.manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["models"][model_id] = {
            "id": model_id,
            "variant": variant,
            "displayLabel": display_label,
            "dir": out_dir_name,
            "file": final_name,
            "sha256": digest,
            "sizeBytes": size_bytes,
            "parts": parts_count,
            "bundled": True,
            "upstreamUrl": None,
            "buildCommand": "uv run --no-sync --with musdb python pwa/scripts/build-v3-local-models.py",
            "supportsWebGpu": True,
            "webGpuOnly": True,
            "graphOptimizationLevel": "all",
            "preferredWebGpuLayout": None,
            "enableWebGpuMemPattern": True,
            "mdx": {
                "nFft": n_fft,
                "hop": hop,
                "dimF": dim_f,
                "dimT": dim_t,
                "mobileDimT": 128,
                "compensate": compensate,
                "hfAirPreserve": not is_instrumental,
                "isInstrumental": is_instrumental,
            },
            "windowSec": {"standard": 5.94, "lowRam": 2.97},
            "overlapSec": {"standard": 0.4, "lowRam": 0.25},
            "rtfEstimate": {
                "webgpu": {"slope": 0.14, "overhead": 2.0, "min": 3},
                "wasm": {"slope": 0.14, "overhead": 2.0, "min": 3},
            },
        }
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(
            f"[build-v3] {model_id} OK: {size_bytes/1048576:.2f} MiB, parts={part_sizes}, sha256={digest[:12]}...",
            flush=True,
        )


def optimize_scnet_vocal_t256(src_path: Path, target_t: int = 256) -> onnx.ModelProto:
    """Lossless SCNet surgery: prune 3 non-vocal stems, re-target orthonormal DFT/iDFT to target_t,
    replace Pow(x,2)->Mul(x,x), fuse double ReduceMean, and localize Cast+Mul dequant nodes."""
    assert target_t % 2 == 0 and target_t >= 32
    m = onnx.load(str(src_path))
    inits = {i.name: numpy_helper.to_array(i).copy() for i in m.graph.initializer}
    node_by_out = {o: n for n in m.graph.node for o in n.output}

    deq_chains: dict[str, list[onnx.NodeProto]] = {}
    deq_node_ids: set[int] = set()
    cast_nodes: dict[str, tuple[int, onnx.NodeProto]] = {}
    for idx, n in enumerate(m.graph.node):
        if n.op_type == "Cast" and n.input[0] in inits and inits[n.input[0]].dtype in (np.int8, np.float16):
            cast_nodes[n.output[0]] = (idx, n)
    used_casts: set[str] = set()
    for idx, n in enumerate(m.graph.node):
        if n.op_type == "Mul":
            a, b = n.input[0], n.input[1]
            if a in cast_nodes and b in inits:
                ci, cn = cast_nodes[a]
                deq_chains[n.output[0]] = [cn, n]
                deq_node_ids.update((ci, idx))
                used_casts.add(a)
            elif b in cast_nodes and a in inits:
                ci, cn = cast_nodes[b]
                deq_chains[n.output[0]] = [cn, n]
                deq_node_ids.update((ci, idx))
                used_casts.add(b)
    for ok, (ci, cn) in cast_nodes.items():
        if ok not in used_casts:
            deq_chains[ok] = [cn]
            deq_node_ids.add(ci)

    # Prune 3 unused stems (drums, bass, other) from the final 3 ConvTranspose heads (16 -> 4 channels)
    concat_node = node_by_out[m.graph.output[0].name]
    assert concat_node.op_type == "Concat"
    for band_in in concat_node.input:
        ct = node_by_out[node_by_out[band_in].input[0]]
        assert ct.op_type == "ConvTranspose"
        w_in, b_in = ct.input[1], ct.input[2]
        inits[b_in] = np.ascontiguousarray(inits[b_in][12:16])
        if w_in in inits:
            inits[w_in] = np.ascontiguousarray(inits[w_in][:, 12:16, :, :])
        elif w_in in deq_chains:
            ch = deq_chains[w_in]
            qn = ch[0].input[0]
            inits[qn] = np.ascontiguousarray(inits[qn][:, 12:16, :, :])
            if len(ch) == 2:
                sn = ch[1].input[1] if ch[1].input[1] in inits else ch[1].input[0]
                sa = inits[sn]
                if sa.ndim >= 2 and sa.shape[1] == 16:
                    inits[sn] = np.ascontiguousarray(sa[:, 12:16])
                elif sa.ndim == 1 and sa.shape[0] == 16:
                    inits[sn] = np.ascontiguousarray(sa[12:16])

    # Re-synthesize exact orthonormal rfft / irfft matrices and shape constants for target_t
    tk = target_t // 2 + 1
    ni = np.arange(target_t, dtype=np.float64)[:, None]
    ki = np.arange(tk, dtype=np.float64)[None, :]
    ang = 2.0 * np.pi * ni * ki / float(target_t)
    sc = 1.0 / math.sqrt(float(target_t))
    inits["_7e"] = (np.cos(ang) * sc).astype(np.float32)
    inits["_7d"] = (-np.sin(ang) * sc).astype(np.float32)
    wi = np.full((tk, 1), 2.0, dtype=np.float64)
    wi[0, 0] = 1.0
    wi[-1, 0] = 1.0
    angi = 2.0 * np.pi * ki.T * ni.T / float(target_t)
    inits["_73"] = (np.cos(angi) * wi * sc).astype(np.float32)
    inits["_71"] = (-np.sin(angi) * wi * sc).astype(np.float32)
    for k, arr in list(inits.items()):
        if arr.dtype in (np.int64, np.int32) and arr.size <= 16 and (np.any(arr == 476) or np.any(arr == 239)):
            inits[k] = np.where(arr == 239, tk, np.where(arr == 476, target_t, arr))

    core = [n for idx, n in enumerate(m.graph.node) if idx not in deq_node_ids]
    for n in core:
        if (
            n.op_type == "Pow"
            and n.input[1] in inits
            and inits[n.input[1]].size == 1
            and float(inits[n.input[1]].reshape(-1)[0]) == 2.0
        ):
            n.op_type = "Mul"
            n.input[1] = n.input[0]

    cons = collections.defaultdict(list)
    for n in core:
        for inp in n.input:
            cons[inp].append(n)

    def rma(node: onnx.NodeProto):
        for a in node.attribute:
            if a.name == "axes":
                return list(a.ints)
        return None

    skip: set[int] = set()
    for i, n in enumerate(core):
        if n.op_type == "ReduceMean" and rma(n) == [2]:
            cs = cons[n.output[0]]
            if len(cs) == 1 and cs[0].op_type == "ReduceMean" and rma(cs[0]) == [1]:
                cs[0].input[0] = n.input[0]
                for a in cs[0].attribute:
                    if a.name == "axes":
                        del a.ints[:]
                        a.ints.extend([1, 2])
                skip.add(i)

    emitted: set[str] = set()
    fnodes: list[onnx.NodeProto] = []
    for i, n in enumerate(core):
        if i in skip:
            continue
        for inp in n.input:
            if inp in deq_chains and inp not in emitted:
                for dn in deq_chains[inp]:
                    cp = onnx.NodeProto()
                    cp.CopyFrom(dn)
                    fnodes.append(cp)
                emitted.add(inp)
        cp = onnx.NodeProto()
        cp.CopyFrom(n)
        fnodes.append(cp)

    del m.graph.node[:]
    m.graph.node.extend(fnodes)
    used = {inp for n in m.graph.node for inp in n.input}
    del m.graph.initializer[:]
    for k, v in inits.items():
        if k in used:
            m.graph.initializer.append(numpy_helper.from_array(v, k))

    m.graph.input[0].type.tensor_type.shape.dim[3].dim_value = target_t
    od = m.graph.output[0].type.tensor_type.shape.dim
    for i, val in enumerate([1, 4, 2049, target_t]):
        od[i].ClearField("dim_param")
        od[i].dim_value = val
    del m.graph.value_info[:]
    onnx.checker.check_model(m)
    return m


def _make_opt_session(model_path: Path, disable_opt: bool = False) -> ort.InferenceSession:
    so = ort.SessionOptions()
    so.intra_op_num_threads = 3
    so.inter_op_num_threads = 1
    so.enable_cpu_mem_arena = False
    so.enable_mem_pattern = False
    so.graph_optimization_level = (
        ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        if disable_opt
        else ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    )
    return ort.InferenceSession(str(model_path), sess_options=so, providers=["CPUExecutionProvider"])


def build_scnet_int8(pwa_dir: Path, cache_dir: Path, bfm) -> None:
    sc_src = bfm.ensure_cached(SCNET_INT8_URL, cache_dir / "scnet.int8.onnx")

    with tempfile.TemporaryDirectory(prefix="scnet_opt_") as td_str:
        td = Path(td_str)
        # 1. Verify lossless parity at T=476 (SNR >= 90 dB on vocal channels 12:16)
        p_t476 = td / "scnet_t476.onnx"
        onnx.save(optimize_scnet_vocal_t256(sc_src, target_t=476), str(p_t476))
        rng = np.random.default_rng(42)
        x476 = rng.standard_normal((1, 4, 2049, 476)).astype(np.float32) * 0.2
        s_orig = _make_opt_session(sc_src, disable_opt=True)
        y_orig = s_orig.run(None, {s_orig.get_inputs()[0].name: x476})[0][:, 12:16]
        del s_orig
        s_476 = _make_opt_session(p_t476, disable_opt=False)
        y_476 = s_476.run(None, {s_476.get_inputs()[0].name: x476})[0]
        del s_476
        parity_snr = bfm.snr_db(y_orig, y_476)
        print(f"[build-v3] scnet T=476 vocal-only lossless parity SNR: {parity_snr:.2f} dB", flush=True)
        if parity_snr < 90.0:
            raise RuntimeError(f"SCNet T=476 parity SNR too low: {parity_snr:.2f} dB")

        # 2. Build production T=256 vocal-only optimized SCNet
        p_t256 = td / "scnet_t256.onnx"
        onnx.save(optimize_scnet_vocal_t256(sc_src, target_t=256), str(p_t256))
        s_256 = _make_opt_session(p_t256, disable_opt=False)
        in_meta = s_256.get_inputs()[0]
        out_meta = s_256.get_outputs()[0]
        print(f"[build-v3] scnet: in={in_meta.name}{in_meta.shape}, out={out_meta.name}{out_meta.shape}", flush=True)
        x256 = rng.standard_normal((1, 4, 2049, 256)).astype(np.float32) * 0.2
        y256 = s_256.run(None, {in_meta.name: x256})[0]
        assert list(y256.shape) == [1, 4, 2049, 256] and np.all(np.isfinite(y256)), "SCNet T=256 invalid output"
        del s_256

        raw = p_t256.read_bytes()

    size_bytes = len(raw)
    assert size_bytes <= bfm.MAX_PART_BYTES, f"SCNet size {size_bytes} exceeds MAX_PART_BYTES"
    digest = hashlib.sha256(raw).hexdigest()

    out_dir = pwa_dir / "public" / "models" / "scnet"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "scnet.int8.onnx"
    out_path.write_bytes(raw)

    manifest_path = pwa_dir / "models.manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["models"]["scnet"] = {
        "id": "scnet",
        "variant": "scnet-int8",
        "displayLabel": "SCNet Vocal T256 (INT8)",
        "dir": "scnet",
        "file": "scnet.int8.onnx",
        "sha256": digest,
        "sizeBytes": size_bytes,
        "parts": 1,
        "bundled": True,
        "upstreamUrl": None,
        "buildCommand": "uv run --no-sync --with musdb python pwa/scripts/build-v3-local-models.py",
        "supportsWebGpu": True,
        "webGpuOnly": False,
        "graphOptimizationLevel": "all",
        "preferredWebGpuLayout": None,
        "enableWebGpuMemPattern": False,
        "windowSec": {"standard": 5.92, "lowRam": 5.92},
        "overlapSec": {"standard": 0.5, "lowRam": 0.5},
        "rtfEstimate": {
            "webgpu": {"slope": 0.16, "overhead": 1.5, "min": 3},
            "wasm": {"slope": 0.30, "overhead": 2.0, "min": 4},
        },
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[build-v3] scnet OK: {size_bytes/1048576:.2f} MiB, sha256={digest[:12]}...", flush=True)


def main() -> int:
    scripts_dir = Path(__file__).resolve().parent
    pwa_dir = scripts_dir.parent
    repo_root = pwa_dir.parent
    cache_dir = Path.home() / ".cache" / "ytclean" / "models"
    bfm = load_build_fast_helpers(scripts_dir)

    build_mdx_fp16_variant(
        model_id="vocft",
        variant="voc-ft",
        display_label="UVR MDX-Net Voc_FT (FP16)",
        src_url=VOC_FT_URL,
        src_filename="UVR-MDX-NET-Voc_FT.onnx",
        out_dir_name="vocft",
        out_filename="voc-ft.fp16.onnx",
        is_instrumental=False,
        pwa_dir=pwa_dir,
        repo_root=repo_root,
        cache_dir=cache_dir,
        bfm=bfm,
    )
    build_mdx_fp16_variant(
        model_id="insthq5",
        variant="inst-hq5",
        display_label="UVR MDX-Net Inst_HQ_5 (FP16)",
        src_url=INST_HQ5_URL,
        src_filename="UVR-MDX-NET-Inst_HQ_5.onnx",
        out_dir_name="insthq5",
        out_filename="inst-hq5.fp16.onnx",
        is_instrumental=True,
        pwa_dir=pwa_dir,
        repo_root=repo_root,
        cache_dir=cache_dir,
        bfm=bfm,
    )
    build_scnet_int8(pwa_dir, cache_dir, bfm)
    return 0


if __name__ == "__main__":
    sys.exit(main())
