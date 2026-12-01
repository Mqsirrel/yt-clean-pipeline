"""Build and verify Kim_Vocal_2 FP16 ONNX model split into <=14.5 MiB parts for Cloudflare Workers:
- Input: data/models/audio_separator/Kim_Vocal_2.onnx
- Output: pwa/public/models/kim/kim-vocal2.fp16.onnx.part0..N (<=14.5 MiB each)
- Metadata: pwa/src/workers/kimFastMeta.json
- Uses strict sequential single-session execution and low-RAM ONNX Runtime SessionOptions
  to avoid swap/OOM pressure on 8 GB hosts.
- Verifies BN-folding SNR >= 80 dB and FP16-vs-FP32 SNR >= 35 dB on 3 real MUSDB clips,
  falling back to split FP32 if FP16 fails the SNR threshold.
"""

from __future__ import annotations

import gc
import hashlib
import importlib.util
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort

KIM_N_FFT = 7680
KIM_HOP = 1024
KIM_DIM_F = 3072
KIM_DIM_T = 256
KIM_COMPENSATE = 1.009
MIN_REAL_CLIP_FP16_SNR_DB = 35.0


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


def make_kim_stft_tile(audio_2xn: np.ndarray) -> np.ndarray:
    """Build first [1, 4, 3072, 256] Kim STFT tile from stereo [2, N] audio."""
    n = KIM_N_FFT
    hop = KIM_HOP
    pad = n // 2
    win = (0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n) / n)).astype(np.float32)
    need_samples = (KIM_DIM_T - 1) * hop + 1
    tile = np.zeros((1, 4, KIM_DIM_F, KIM_DIM_T), dtype=np.float32)

    for ch in range(min(2, audio_2xn.shape[0])):
        x = audio_2xn[ch]
        if x.shape[0] < need_samples:
            x = np.pad(x, (0, need_samples - x.shape[0]))
        else:
            x = x[:need_samples]
        xp = np.pad(x, (pad, pad), mode="reflect")
        frames = np.lib.stride_tricks.sliding_window_view(xp, n)[::hop][:KIM_DIM_T] * win
        spec = np.fft.rfft(frames, axis=-1)[:, :KIM_DIM_F]
        tile[0, ch * 2] = spec.real.T.astype(np.float32)
        tile[0, ch * 2 + 1] = spec.imag.T.astype(np.float32)

    if audio_2xn.shape[0] == 1:
        tile[0, 2] = tile[0, 0]
        tile[0, 3] = tile[0, 1]
    return tile


def get_three_real_tiles(repo_root: Path) -> list[tuple[str, np.ndarray]]:
    try:
        import musdb
    except Exception as exc:
        raise RuntimeError(
            "musdb package is required to verify Kim FP16 SNR on 3 real clips "
            "(run with: uv run --no-sync --with musdb python pwa/scripts/build-kim-model.py)"
        ) from exc

    mdb_root = repo_root / "data" / "eval" / "musdb"
    mdb = musdb.DB(root=str(mdb_root), download=not mdb_root.exists(), subsets="test")
    tiles: list[tuple[str, np.ndarray]] = []
    for tr in mdb.tracks[:3]:
        audio = tr.audio.astype(np.float32).T
        tiles.append((tr.name, make_kim_stft_tile(audio)))
    return tiles


def main() -> int:
    scripts_dir = Path(__file__).resolve().parent
    pwa_dir = scripts_dir.parent
    repo_root = pwa_dir.parent
    bfm = load_build_fast_helpers(scripts_dir)

    src_path = repo_root / "data" / "models" / "audio_separator" / "Kim_Vocal_2.onnx"
    if not src_path.is_file():
        raise FileNotFoundError(f"Missing source model: {src_path}")

    with tempfile.TemporaryDirectory(prefix="kim_build_") as td_str:
        td = Path(td_str)
        folded_path = td / "kim_folded.onnx"
        fp16_path = td / "kim-vocal2.fp16.onnx"

        # 1) Convert sequentially, keeping only one ModelProto alive at a time
        orig_model = onnx.load(str(src_path))
        folded = bfm.make_dynamic_time_axis(bfm.fold_single_consumer_bn_fp32(orig_model))
        del orig_model
        gc.collect()
        onnx.save(folded, str(folded_path))

        m16 = bfm.convert_internal_fp32_to_fp16(folded)
        del folded
        gc.collect()
        onnx.checker.check_model(m16)
        onnx.save(m16, str(fp16_path))
        del m16
        gc.collect()

        # 2) Build 3 real tiles
        real_tiles = get_three_real_tiles(repo_root)

        # 3) Run original FP32 session alone -> release
        ref_outputs: list[np.ndarray] = []
        s_orig = make_low_ram_session(src_path)
        for _name, x in real_tiles:
            ref_outputs.append(s_orig.run(None, {"input": x})[0])
        del s_orig
        gc.collect()

        # 4) Run folded FP32 session alone -> release
        s_fold = make_low_ram_session(folded_path)
        fold_snrs: list[float] = []
        for (name, x), y_orig in zip(real_tiles, ref_outputs):
            y_fold = s_fold.run(None, {"input": x})[0]
            s_db = bfm.snr_db(y_orig, y_fold)
            fold_snrs.append(s_db)
            print(f"[build-kim] fold SNR ({name}): {s_db:.2f} dB", flush=True)
        del s_fold
        gc.collect()

        if min(fold_snrs) < 80.0:
            raise RuntimeError(f"Kim BN-folding SNR too low: {min(fold_snrs):.2f} dB < 80.0 dB")

        # 5) Run FP16 session alone (T=256 and T=128) -> release
        s16 = make_low_ram_session(fp16_path)
        fp16_snrs: list[float] = []
        for (name, x), y_orig in zip(real_tiles, ref_outputs):
            y16 = s16.run(None, {"input": x})[0]
            s_db = bfm.snr_db(y_orig, y16)
            fp16_snrs.append(s_db)
            print(f"[build-kim] FP16-vs-FP32 SNR ({name}, T=256): {s_db:.2f} dB", flush=True)

        # Also verify dynamic T=128 against folded FP32 T=128
        x128 = real_tiles[0][1][:, :, :, :128].copy()
        s_fold128 = make_low_ram_session(folded_path)
        y_fold128 = s_fold128.run(None, {"input": x128})[0]
        del s_fold128
        y16_128 = s16.run(None, {"input": x128})[0]
        if not np.all(np.isfinite(y16_128)):
            raise RuntimeError("Kim FP16 T=128 produced non-finite values")
        snr_128 = bfm.snr_db(y_fold128, y16_128)
        print(f"[build-kim] FP16-vs-FP32 SNR (T=128): {snr_128:.2f} dB", flush=True)
        if snr_128 < MIN_REAL_CLIP_FP16_SNR_DB:
            raise RuntimeError(f"Kim FP16 T=128 SNR too low: {snr_128:.2f} dB < {MIN_REAL_CLIP_FP16_SNR_DB:.1f} dB")

        del s16
        del ref_outputs
        del real_tiles
        gc.collect()

        use_fp16 = min(fp16_snrs) >= MIN_REAL_CLIP_FP16_SNR_DB
        if use_fp16:
            chosen_path = fp16_path
            out_filename = "kim-vocal2.fp16.onnx"
            print(
                f"[build-kim] Using FP16 (min SNR {min(fp16_snrs):.2f} dB >= "
                f"{MIN_REAL_CLIP_FP16_SNR_DB:.1f} dB)",
                flush=True,
            )
        else:
            print(
                f"[build-kim] WARNING: FP16 min SNR {min(fp16_snrs):.2f} dB < "
                f"{MIN_REAL_CLIP_FP16_SNR_DB:.1f} dB; shipping FP32 split instead",
                flush=True,
            )
            folded_reload = onnx.load(str(folded_path))
            del folded_reload.opset_import[:]
            folded_reload.opset_import.append(onnx.helper.make_opsetid("", 17))
            folded_reload.ir_version = 9
            onnx.checker.check_model(folded_reload)
            chosen_path = td / "kim-vocal2.fp32.onnx"
            onnx.save(folded_reload, str(chosen_path))
            del folded_reload
            gc.collect()
            out_filename = "kim-vocal2.fp32.onnx"

        raw = chosen_path.read_bytes()
        size_bytes = len(raw)
        digest = hashlib.sha256(raw).hexdigest()

        out_dir = pwa_dir / "public" / "models" / "kim"
        out_dir.mkdir(parents=True, exist_ok=True)
        for old in out_dir.glob("kim-vocal2*"):
            old.unlink()

        max_part = bfm.MAX_PART_BYTES
        parts_count = (size_bytes + max_part - 1) // max_part
        chunk_size = (size_bytes + parts_count - 1) // parts_count
        part_sizes: list[int] = []
        for i in range(parts_count):
            chunk = raw[i * chunk_size : (i + 1) * chunk_size]
            if len(chunk) > max_part:
                raise RuntimeError(f"Kim part{i} size {len(chunk)} > {max_part}")
            (out_dir / f"{out_filename}.part{i}").write_bytes(chunk)
            part_sizes.append(len(chunk))

        meta_path = pwa_dir / "src" / "workers" / "kimFastMeta.json"
        meta_path.write_text(
            json.dumps(
                {
                    "file": out_filename,
                    "sha256": digest,
                    "sizeBytes": size_bytes,
                    "parts": parts_count,
                    "nFft": KIM_N_FFT,
                    "hop": KIM_HOP,
                    "dimF": KIM_DIM_F,
                    "dimT": KIM_DIM_T,
                    "mobileDimT": 128,
                    "compensate": KIM_COMPENSATE,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        print(
            f"[build-kim] {out_filename} OK: {size_bytes/1048576:.2f} MiB, "
            f"parts={part_sizes}, min_fp16_snr={min(fp16_snrs):.2f} dB, sha256={digest[:12]}...",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
