"""Low-RAM objective separation benchmark comparing local speech_only candidates:
- A:   spleeter-wiener.fp16 (current balanced default)
- B:   mdx-9703.fp16 (current high WebGPU option)
- C:   Kim_Vocal_2 FP32 (first 10 MUSDB + 10 speech_0db clips)
- C16: kim-vocal2.fp16 (built split model)
- D:   C16 + denoise TTA ((f(x) - f(-x)) / 2)
- E:   spleeter(C16) cascade
- F:   spleeter(D) cascade

Run via:
  uv run --no-sync --with musdb --with fast_bss_eval --with soundfile --with datasets python pwa/scripts/eval-separation.py
"""

from __future__ import annotations

import datetime as dt
import gc
import io
import json
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import datasets
import fast_bss_eval
import musdb
import numpy as np
import onnxruntime as ort
from scipy.signal import resample_poly
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
PWA_DIR = REPO_ROOT / "pwa"
EVAL_DIR = REPO_ROOT / "data" / "eval"
TARGET_SR = 44100


def make_low_ram_session(model_path: Path | str) -> ort.InferenceSession:
    so = ort.SessionOptions()
    so.intra_op_num_threads = 3
    so.inter_op_num_threads = 1
    so.enable_cpu_mem_arena = False
    so.enable_mem_pattern = False
    return ort.InferenceSession(
        str(model_path), sess_options=so, providers=["CPUExecutionProvider"]
    )


def load_stitched_model(manifest_path: Path, model_id: str, model_dir: Path, tmp_dir: Path) -> Path:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    meta = manifest["models"][model_id]
    parts_count = int(meta.get("parts", 1))
    filename = meta["file"]
    if parts_count <= 1:
        return model_dir / filename
    out_path = tmp_dir / filename
    with out_path.open("wb") as fout:
        for i in range(parts_count):
            fout.write((model_dir / f"{filename}.part{i}").read_bytes())
    return out_path


def _hann_tables(n: int) -> tuple[np.ndarray, np.ndarray]:
    win = (0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n) / n)).astype(np.float32)
    return win, win * win


def _reflect_indices(length: int, pad: int, total_end: int) -> np.ndarray:
    idx = np.arange(-pad, total_end)
    period = max(1, 2 * (length - 1))
    idx_m = idx % period
    return np.where(idx_m < length, idx_m, period - idx_m)


def run_spleeter_np(
    audio_ch: np.ndarray,
    sess: ort.InferenceSession,
    hf_air_preserve: bool = True,
    mask_power: float = 1.15,
) -> np.ndarray:
    """Exact mirror of pwa/src/workers/spleeterFastEngine.ts for [2, N] audio."""
    n_fft = 4096
    hop = 1024
    bins_used = 1024
    hf_end_bin = 1488
    frame_mult = 64

    n_ch, n_samples = audio_ch.shape
    if n_samples == 0:
        return audio_ch.copy()

    t_frames = 1 + n_samples // hop
    t_pad = max(frame_mult, ((max(1, t_frames) + frame_mult - 1) // frame_mult) * frame_mult)
    pad = n_fft // 2
    full_bins = n_fft // 2 + 1
    win, win_sq = _hann_tables(n_fft)

    re_list: list[np.ndarray] = []
    im_list: list[np.ndarray] = []
    mag_tensor = np.zeros((1, 2, t_pad, bins_used), dtype=np.float32)

    idx_m = _reflect_indices(n_samples, pad, (t_frames - 1) * hop - pad + n_fft)
    for ch in range(2):
        src = audio_ch[min(ch, n_ch - 1)]
        xp = src[idx_m]
        frames = np.lib.stride_tricks.sliding_window_view(xp, n_fft)[::hop][:t_frames] * win
        spec = np.fft.rfft(frames, axis=-1)
        re = spec.real.astype(np.float32)
        im = spec.imag.astype(np.float32)
        re_list.append(re)
        im_list.append(im)
        mag_tensor[0, ch, :t_frames, :] = np.sqrt(
            re[:, :bins_used] ** 2 + im[:, :bins_used] ** 2
        )

    inp_name = sess.get_inputs()[0].name
    mask_out = sess.run(None, {inp_name: mag_tensor})[0][0]  # [2, t_pad, 1024]

    hf_span = hf_end_bin - bins_used
    out_channels: list[np.ndarray] = []
    for ch in range(n_ch):
        m = np.clip(mask_out[ch, :t_frames, :], 0.0, 1.0)
        if abs(mask_power - 1.0) > 0.01:
            m = np.power(m, mask_power)

        full_spec = np.zeros((t_frames, full_bins), dtype=np.complex64)
        full_spec[:, :bins_used] = (re_list[ch][:, :bins_used] + 1j * im_list[ch][:, :bins_used]) * m

        if hf_air_preserve:
            upper_mean = np.mean(m[:, 558:bins_used], axis=1, keepdims=True)
            hf_gate = np.clip((upper_mean - 0.22) / 0.55, 0.0, 1.0) * 0.5
            rolloff = 1.0 - (np.arange(bins_used, hf_end_bin) - bins_used) / hf_span
            m_hf = hf_gate * rolloff[None, :]
            full_spec[:, bins_used:hf_end_bin] = (
                re_list[ch][:, bins_used:hf_end_bin] + 1j * im_list[ch][:, bins_used:hf_end_bin]
            ) * m_hf

        frames_out = np.fft.irfft(full_spec, n=n_fft, axis=-1).astype(np.float32) * win
        out_len = (t_frames - 1) * hop + n_fft
        ola = np.zeros(out_len, dtype=np.float32)
        env = np.zeros(out_len, dtype=np.float32)
        for t in range(t_frames):
            pos = t * hop
            ola[pos : pos + n_fft] += frames_out[t]
            env[pos : pos + n_fft] += win_sq
        seg_ola = ola[pad : pad + n_samples]
        seg_env = env[pad : pad + n_samples]
        out_ch = np.where(seg_env > 1e-8, seg_ola / np.maximum(seg_env, 1e-8), 0.0)
        out_channels.append(out_ch.astype(np.float32))

    return np.stack(out_channels, axis=0)


def run_mdx_np(
    audio_ch: np.ndarray,
    sess: ort.InferenceSession,
    *,
    n_fft: int,
    hop: int,
    dim_f: int,
    dim_t: int,
    ov_frames: int = 32,
    compensate: float = 1.0,
    denoise_tta: bool = False,
    wiener_knee: float = 0.0,
    wiener_gamma: float = 1.2,
    wiener_floor: float = 0.03,
    hf_air_preserve: bool = False,
    hf_air_end_bin: int = 2438,
    pos_cache_out: list[np.ndarray] | None = None,
    cached_pos: list[np.ndarray] | None = None,
) -> np.ndarray:
    """Exact mirror of pwa/src/workers/mdxFastEngine.ts for [2, N] audio."""
    n_ch, n_samples = audio_ch.shape
    if n_samples == 0:
        return audio_ch.copy()

    t_frames = 1 + n_samples // hop
    pad = n_fft // 2
    full_bins = n_fft // 2 + 1
    win, win_sq = _hann_tables(n_fft)

    idx_m = _reflect_indices(n_samples, pad, (t_frames - 1) * hop - pad + n_fft)

    def stft_ch(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        xp = x[idx_m]
        frames = np.lib.stride_tricks.sliding_window_view(xp, n_fft)[::hop][:t_frames] * win
        spec = np.fft.rfft(frames, axis=-1)
        return spec[:, :dim_f].real.astype(np.float32), spec[:, :dim_f].imag.astype(np.float32), spec

    re_l, im_l, full_l = stft_ch(audio_ch[0])
    re_r, im_r, full_r = stft_ch(audio_ch[1]) if n_ch > 1 else (re_l, im_l, full_l)

    out_re_l = np.zeros((t_frames, dim_f), dtype=np.float32)
    out_im_l = np.zeros((t_frames, dim_f), dtype=np.float32)
    out_re_r = np.zeros((t_frames, dim_f), dtype=np.float32)
    out_im_r = np.zeros((t_frames, dim_f), dtype=np.float32)
    w_sum = np.zeros(t_frames, dtype=np.float32)

    step = max(1, dim_t - ov_frames)
    starts: list[int] = []
    s = 0
    while s < t_frames:
        starts.append(s)
        if s + dim_t >= t_frames:
            break
        s += step

    inp_name = sess.get_inputs()[0].name
    tile = np.zeros((1, 4, dim_f, dim_t), dtype=np.float32)

    for ti, st in enumerate(starts):
        vf = min(dim_t, t_frames - st)
        tile.fill(0.0)
        tile[0, 0, :, :vf] = re_l[st : st + vf].T
        tile[0, 1, :, :vf] = im_l[st : st + vf].T
        tile[0, 2, :, :vf] = re_r[st : st + vf].T
        tile[0, 3, :, :vf] = im_r[st : st + vf].T

        if cached_pos is not None:
            pred = cached_pos[ti]
        else:
            pred = sess.run(None, {inp_name: tile})[0][0]
            if pos_cache_out is not None:
                pos_cache_out.append(pred.copy())

        if denoise_tta:
            pred_neg = sess.run(None, {inp_name: -tile})[0][0]
            pred = 0.5 * (pred - pred_neg)

        w = np.ones(vf, dtype=np.float32)
        if ti > 0:
            fi = min(ov_frames, vf)
            w[:fi] = np.minimum(w[:fi], (np.arange(fi, dtype=np.float32) + 0.5) / fi)
        if ti < len(starts) - 1:
            fo = min(ov_frames, vf)
            w[-fo:] = np.minimum(
                w[-fo:], (np.arange(fo - 1, -1, -1, dtype=np.float32) + 0.5) / fo
            )

        w_sum[st : st + vf] += w
        w_col = w[:, None]
        out_re_l[st : st + vf] += pred[0, :, :vf].T * w_col
        out_im_l[st : st + vf] += pred[1, :, :vf].T * w_col
        out_re_r[st : st + vf] += pred[2, :, :vf].T * w_col
        out_im_r[st : st + vf] += pred[3, :, :vf].T * w_col

    inv = np.where(w_sum > 1e-8, float(compensate) / np.maximum(w_sum, 1e-8), 0.0)[:, None]
    out_re_l *= inv
    out_im_l *= inv
    out_re_r *= inv
    out_im_r *= inv

    hf_end = min(hf_air_end_bin, full_bins)
    hf_active = hf_air_preserve and hf_end > dim_f
    frame_upper_mean = np.zeros(t_frames, dtype=np.float32)

    if wiener_knee > 0 or hf_active:
        if n_ch == 1:
            vr = 0.5 * (out_re_l + out_re_r)
            vi = 0.5 * (out_im_l + out_im_r)
            mr = re_l - vr
            mi = im_l - vi
            vp = vr * vr + vi * vi
            mp = mr * mr + mi * mi
        else:
            ml_r, ml_i = re_l - out_re_l, im_l - out_im_l
            mr_r, mr_i = re_r - out_re_r, im_r - out_im_r
            vp = 0.5 * (out_re_l**2 + out_im_l**2 + out_re_r**2 + out_im_r**2)
            mp = 0.5 * (ml_r**2 + ml_i**2 + mr_r**2 + mr_i**2)
        p = vp / (vp + mp + 1e-10)
        ps = p.copy()
        if t_frames >= 3:
            ps[1:-1] = 0.2 * p[:-2] + 0.6 * p[1:-1] + 0.2 * p[2:]
        pf = ps.copy()
        if dim_f > 2:
            pf[:, 1:-1] = 0.15 * ps[:, :-2] + 0.7 * ps[:, 1:-1] + 0.15 * ps[:, 2:]
        upper_start = int(dim_f * 0.62)
        frame_upper_mean = np.mean(pf[:, upper_start:dim_f], axis=1)
        if wiener_knee > 0:
            ratio = np.clip(pf / wiener_knee, 0.0, 1.0)
            g = np.where(pf < wiener_knee, wiener_floor + (1.0 - wiener_floor) * np.power(ratio, wiener_gamma), 1.0).astype(np.float32)
            out_re_l *= g
            out_im_l *= g
            out_re_r *= g
            out_im_r *= g

    def istft_ch(r: np.ndarray, im: np.ndarray, full_orig: np.ndarray) -> np.ndarray:
        full = np.zeros((t_frames, full_bins), dtype=np.complex64)
        full[:, :dim_f] = r + 1j * im
        if hf_active:
            hf_span = hf_end - dim_f
            hf_gate = np.clip((frame_upper_mean - 0.25) / 0.5, 0.0, 1.0) * 0.45
            rolloff = 1.0 - np.arange(hf_span, dtype=np.float32) / hf_span
            full[:, dim_f:hf_end] = full_orig[:, dim_f:hf_end] * (hf_gate[:, None] * rolloff[None, :])
        frames_out = np.fft.irfft(full, n=n_fft, axis=-1).astype(np.float32) * win
        out_len = (t_frames - 1) * hop + n_fft
        ola = np.zeros(out_len, dtype=np.float32)
        env = np.zeros(out_len, dtype=np.float32)
        for t in range(t_frames):
            pos = t * hop
            ola[pos : pos + n_fft] += frames_out[t]
            env[pos : pos + n_fft] += win_sq
        seg_ola = ola[pad : pad + n_samples]
        seg_env = env[pad : pad + n_samples]
        sig = np.where(seg_env > 1e-8, seg_ola / np.maximum(seg_env, 1e-8), 0.0)
        return sig.astype(np.float32)

    if n_ch == 1:
        return istft_ch(0.5 * (out_re_l + out_re_r), 0.5 * (out_im_l + out_im_r), full_l)[None, :]
    return np.stack([istft_ch(out_re_l, out_im_l, full_l), istft_ch(out_re_r, out_im_r, full_r)], axis=0)


def verify_audio_separator_parity(musdb_tracks: list) -> dict[str, float]:
    """Run audio_separator in an isolated subprocess (reclaims PyTorch RAM on exit) on 2 clips
    and verify NumPy MDX reference parity > 40 dB SNR."""
    print("[eval] Running 2-clip audio_separator parity check (isolated subprocess)...", flush=True)
    with tempfile.TemporaryDirectory(prefix="kim_parity_") as td_str:
        td = Path(td_str)
        clip_paths: list[Path] = []
        clips_norm: list[np.ndarray] = []
        for idx in range(2):
            raw = musdb_tracks[idx].audio.astype(np.float32)
            peak = max(1e-8, float(np.abs(raw).max()))
            norm = (raw / peak).astype(np.float32)
            clips_norm.append(norm.T)  # [2, N]
            p = td / f"in_{idx}.wav"
            sf.write(p, norm, TARGET_SR, subtype="FLOAT")
            clip_paths.append(p)

        sub_code = """
import sys, pathlib
import soundfile as sf
import numpy as np
from audio_separator.separator import Separator

td = pathlib.Path(sys.argv[1])
model_dir = sys.argv[2]
sep = Separator(
    model_file_dir=model_dir,
    output_dir=str(td),
    output_format="WAV",
    normalization_threshold=1.0,
    output_single_stem="Vocals",
    mdx_params={"overlap": 0.25, "segment_size": 256, "hop_length": 1024, "enable_denoise": False},
)
sep.load_model("Kim_Vocal_2.onnx")
for idx in range(2):
    out_files = sep.separate(str(td / f"in_{idx}.wav"))
    voc_file = [f if f.startswith("/") else str(td / f) for f in out_files if "Vocals" in f][0]
    data, _ = sf.read(voc_file, dtype="float32")
    np.save(td / f"as_voc_{idx}.npy", data.T)
"""
        subprocess.run(
            [sys.executable, "-c", sub_code, str(td), str(REPO_ROOT / "data" / "models" / "audio_separator")],
            check=True,
        )

        # Verify time-chunk parity (> 40 dB) AND record mdxFastEngine reference difference
        so_sess = make_low_ram_session(REPO_ROOT / "data" / "models" / "audio_separator" / "Kim_Vocal_2.onnx")
        timechunk_snrs: list[float] = []
        mdxfast_sisnrs: list[float] = []

        n_fft, hop, dim_f, dim_t = 7680, 1024, 3072, 256
        pad = n_fft // 2
        win, win_sq = _hann_tables(n_fft)

        for idx in range(2):
            as_voc = np.load(td / f"as_voc_{idx}.npy")  # [2, N]
            clip = clips_norm[idx]
            n_samp = clip.shape[1]

            # 1) Time-domain chunk layout matching audio_separator
            trim = n_fft // 2
            chunk_size = hop * (dim_t - 1)
            gen_size = chunk_size - 2 * trim
            pad_len = gen_size + trim - (n_samp % gen_size)
            mixture = np.concatenate(
                [np.zeros((2, trim), np.float32), clip, np.zeros((2, pad_len), np.float32)], axis=1
            )
            step = int(0.75 * chunk_size)
            result = np.zeros_like(mixture)
            divider = np.zeros_like(mixture)
            inp_name = so_sess.get_inputs()[0].name
            for start in range(0, mixture.shape[1], step):
                end = min(start + chunk_size, mixture.shape[1])
                actual = end - start
                part = mixture[:, start:end]
                if end != start + chunk_size:
                    part = np.concatenate(
                        [part, np.zeros((2, start + chunk_size - end), np.float32)], axis=1
                    )
                specs = []
                for ch in range(2):
                    xp = np.pad(part[ch], (pad, pad), mode="reflect")
                    frames = np.lib.stride_tricks.sliding_window_view(xp, n_fft)[::hop][:dim_t] * win
                    sp = np.fft.rfft(frames, axis=-1)[:, :dim_f]
                    sp[:, :3] = 0
                    specs.append(sp.real.astype(np.float32).T)
                    specs.append(sp.imag.astype(np.float32).T)
                out = so_sess.run(None, {inp_name: np.stack(specs, axis=0)[None]})[0][0]
                rec = []
                for ch in range(2):
                    full = np.zeros((dim_t, n_fft // 2 + 1), dtype=np.complex64)
                    full[:, :dim_f] = out[ch * 2].T + 1j * out[ch * 2 + 1].T
                    fr = np.fft.irfft(full, n=n_fft, axis=-1).astype(np.float32) * win
                    ola = np.zeros((dim_t - 1) * hop + n_fft, np.float32)
                    env = np.zeros_like(ola)
                    for t in range(dim_t):
                        ola[t * hop : t * hop + n_fft] += fr[t]
                        env[t * hop : t * hop + n_fft] += win_sq
                    seg = np.where(
                        env[pad : pad + chunk_size] > 1e-8,
                        ola[pad : pad + chunk_size] / np.maximum(env[pad : pad + chunk_size], 1e-8),
                        0.0,
                    )
                    rec.append(seg[:actual])
                w_c = np.hanning(actual).astype(np.float32)[None, :]
                result[:, start:end] += np.stack(rec, axis=0) * w_c
                divider[:, start:end] += w_c
            tc_voc = (result / np.maximum(divider, 1e-12))[:, trim : trim + n_samp]
            tc_snr = 10.0 * math.log10(
                float(np.sum(as_voc**2) + 1e-12) / float(np.sum((as_voc - tc_voc) ** 2) + 1e-12)
            )
            timechunk_snrs.append(tc_snr)

            # 2) mdxFastEngine layout
            mf_voc = run_mdx_np(
                clip, so_sess, n_fft=7680, hop=1024, dim_f=3072, dim_t=256, ov_frames=32, compensate=1.0
            )
            mdxfast_sisnrs.append(compute_si_sdr(as_voc, mf_voc))

        del so_sess
        gc.collect()

        print(
            f"[eval] Parity vs audio_separator: timechunk SNR={[round(x, 2) for x in timechunk_snrs]} dB, "
            f"mdxFastEngine SI-SNR={[round(x, 2) for x in mdxfast_sisnrs]} dB",
            flush=True,
        )
        if min(timechunk_snrs) < 40.0:
            raise RuntimeError(f"NumPy MDX reference failed >40 dB check vs audio_separator: {timechunk_snrs}")

        return {
            "timechunk_min_snr_db": round(min(timechunk_snrs), 2),
            "mdxfast_min_sisnr_db": round(min(mdxfast_sisnrs), 2),
        }


def compute_si_sdr(ref: np.ndarray, est: np.ndarray) -> float:
    r = ref.reshape(-1).astype(np.float64)
    e = est.reshape(-1).astype(np.float64)
    r = r - np.mean(r)
    e = e - np.mean(e)
    denom = float(np.dot(r, r))
    if denom < 1e-12:
        return float("nan")
    proj = (float(np.dot(e, r)) / denom) * r
    noise = e - proj
    return float(10.0 * math.log10((float(np.dot(proj, proj)) + 1e-12) / (float(np.dot(noise, noise)) + 1e-12)))


def score_clip(mix: np.ndarray, ref_speech: np.ndarray, ref_music: np.ndarray, est_speech: np.ndarray) -> dict[str, float]:
    si_sdr = compute_si_sdr(ref_speech, est_speech)
    est_music = mix - est_speech
    # Check non-degenerate sources for BSS-eval
    if float(np.sum(ref_speech**2)) < 1e-9 or float(np.sum(ref_music**2)) < 1e-9:
        return {"sdr": float("nan"), "sir": float("nan"), "sar": float("nan"), "si_sdr": si_sdr}
    if float(np.sum(est_speech**2)) < 1e-10 or float(np.sum(est_music**2)) < 1e-10:
        return {"sdr": -30.0, "sir": -30.0, "sar": -30.0, "si_sdr": si_sdr}

    refs = np.stack([ref_speech, ref_music], axis=1)  # (2 audio_ch, 2 src, N)
    ests = np.stack([est_speech, est_music], axis=1)
    sdr, sir, sar = fast_bss_eval.bss_eval_sources(
        refs, ests, filter_length=512, use_cg_iter=20, compute_permutation=False
    )
    return {
        "sdr": float(np.mean(sdr[:, 0])),
        "sir": float(np.mean(sir[:, 0])),
        "sar": float(np.mean(sar[:, 0])),
        "si_sdr": si_sdr,
    }


def summarize_scores(rows: list[dict[str, float]]) -> dict[str, float]:
    out: dict[str, float] = {}
    for key in ("sdr", "sir", "sar", "si_sdr"):
        vals = [r[key] for r in rows if math.isfinite(r[key])]
        out[key] = round(float(np.median(vals)), 2) if vals else float("nan")
    return out


def build_datasets(mdb_tracks: list) -> dict[str, list[dict]]:
    print("[eval] Loading HF librispeech_asr_dummy and synthesizing 0 dB / +6 dB mixes...", flush=True)
    ds = datasets.load_dataset("hf-internal-testing/librispeech_asr_dummy", "clean", split="validation")
    ds_raw = ds.cast_column("audio", datasets.Audio(decode=False))

    musdb_clips: list[dict] = []
    acc_pool: list[np.ndarray] = []
    for idx in range(10):
        tr = mdb_tracks[idx]
        mix = tr.audio.astype(np.float32).T  # [2, N]
        voc = tr.targets["vocals"].audio.astype(np.float32).T
        acc = (mix - voc).astype(np.float32)
        acc_pool.append(acc)
        if float(np.sum(voc**2)) > 1e-4:
            musdb_clips.append(
                {
                    "id": f"musdb_{idx}",
                    "mix": mix,
                    "speech": voc,
                    "music": acc,
                    "dur": mix.shape[1] / TARGET_SR,
                }
            )

    speech_0db: list[dict] = []
    speech_6db: list[dict] = []
    used = 0
    for row_idx in range(len(ds_raw)):
        if used >= 10:
            break
        row = ds_raw[row_idx]
        wav, sr = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
        if wav.ndim > 1:
            wav = np.mean(wav, axis=1)
        if sr != TARGET_SR:
            g = math.gcd(sr, TARGET_SR)
            wav = resample_poly(wav, TARGET_SR // g, sr // g).astype(np.float32)
        if len(wav) < int(2.0 * TARGET_SR):
            continue
        acc = acc_pool[used % len(acc_pool)]
        n_samp = min(len(wav), acc.shape[1])
        sp_stereo = np.stack([wav[:n_samp], wav[:n_samp]], axis=0).astype(np.float32)
        bg = acc[:, :n_samp].astype(np.float32)

        sp_rms = float(np.sqrt(np.mean(sp_stereo**2))) + 1e-8
        bg_rms = float(np.sqrt(np.mean(bg**2))) + 1e-8
        if bg_rms < 1e-5:
            continue

        # Scale speech to moderate RMS ~0.08
        sp_norm = sp_stereo * (0.08 / sp_rms)
        for ratio_db, bucket in ((0.0, speech_0db), (6.0, speech_6db)):
            gain_bg = (0.08 / bg_rms) * (10.0 ** (ratio_db / 20.0))
            bg_scaled = bg * gain_bg
            mix = sp_norm + bg_scaled
            peak = float(np.abs(mix).max())
            if peak > 0.95:
                scale = 0.95 / peak
                mix *= scale
                sp_ref = sp_norm * scale
                bg_ref = bg_scaled * scale
            else:
                sp_ref = sp_norm
                bg_ref = bg_scaled
            bucket.append(
                {
                    "id": f"libri_{used}_{int(ratio_db)}db",
                    "mix": mix.astype(np.float32),
                    "speech": sp_ref.astype(np.float32),
                    "music": bg_ref.astype(np.float32),
                    "dur": n_samp / TARGET_SR,
                }
            )
        used += 1

    print(
        f"[eval] Prepared sets: musdb={len(musdb_clips)}, speech_0db={len(speech_0db)}, speech_6db={len(speech_6db)}",
        flush=True,
    )
    return {
        "musdb": musdb_clips,
        "speech_0db": speech_0db,
        "speech_6db": speech_6db,
    }


def eval_candidate(
    name: str,
    sets: dict[str, list[dict]],
    fn,
    total_audio_sec_override: float | None = None,
    extra_elapsed: float = 0.0,
) -> tuple[dict, dict[str, np.ndarray]]:
    t0 = time.perf_counter()
    outputs: dict[str, np.ndarray] = {}
    scores_by_set: dict[str, list[dict[str, float]]] = {}
    total_dur = 0.0

    for set_name, clips in sets.items():
        rows: list[dict[str, float]] = []
        for clip in clips:
            est = fn(clip)
            outputs[clip["id"]] = est
            total_dur += clip["dur"]
            rows.append(score_clip(clip["mix"], clip["speech"], clip["music"], est))
        scores_by_set[set_name] = rows

    elapsed = (time.perf_counter() - t0) + extra_elapsed
    dur_used = total_audio_sec_override if total_audio_sec_override is not None else total_dur
    rtf = round(elapsed / max(1e-6, dur_used), 3)

    summary = {k: summarize_scores(v) for k, v in scores_by_set.items()}
    if "speech_0db" in scores_by_set and "speech_6db" in scores_by_set:
        summary["speech_all"] = summarize_scores(
            scores_by_set["speech_0db"] + scores_by_set["speech_6db"]
        )
    summary["elapsed_sec"] = round(elapsed, 2)
    summary["audio_sec"] = round(dur_used, 2)
    summary["cpu_rtf"] = rtf

    print(
        f"[eval] {name:4s} | cpu_rtf={rtf:.3f} | "
        f"musdb SDR={summary.get('musdb', {}).get('sdr')} SIR={summary.get('musdb', {}).get('sir')} | "
        f"speech_all SDR={summary.get('speech_all', {}).get('sdr')} SIR={summary.get('speech_all', {}).get('sir')} "
        f"SI-SDR={summary.get('speech_all', {}).get('si_sdr')}",
        flush=True,
    )
    return summary, outputs


def main() -> int:
    mdb_root = EVAL_DIR / "musdb"
    mdb = musdb.DB(root=str(mdb_root), download=not mdb_root.exists(), subsets="test")
    mdb_tracks = mdb.tracks

    sets = build_datasets(mdb_tracks)
    results: dict[str, dict] = {}

    with tempfile.TemporaryDirectory(prefix="eval_models_") as td_str:
        td = Path(td_str)

        manifest_path = PWA_DIR / "models.manifest.json"
        manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))

        # Candidate A: spleeter-wiener.fp16
        spleeter_path = load_stitched_model(
            manifest_path,
            "spleeter",
            PWA_DIR / "public" / "models" / "spleeter",
            td,
        )
        sess = make_low_ram_session(spleeter_path)
        results["A_spleeter"], out_A = eval_candidate(
            "A", sets, lambda c: run_spleeter_np(c["mix"], sess)
        )
        del out_A, sess
        gc.collect()

        # Candidate B: mdx-9703.fp16 with old wrong n_fft=4096 (v2.0/v2.1 baseline)
        mdx_meta = manifest_data["models"]["mdx"]["mdx"]
        mdx_path = load_stitched_model(
            manifest_path,
            "mdx",
            PWA_DIR / "public" / "models" / "mdx",
            td,
        )
        sess = make_low_ram_session(mdx_path)
        results["B_mdx9703_old4096"], out_B = eval_candidate(
            "B",
            sets,
            lambda c: run_mdx_np(
                c["mix"], sess, n_fft=4096, hop=1024, dim_f=2048, dim_t=256, ov_frames=32, compensate=1.0
            ),
        )
        del out_B
        gc.collect()

        # Candidate B2: mdx-9703.fp16 with n_fft=6144, T=128, Knee-Shaped Wiener + HF air (v2.2 Fast default)
        results["B2_mdx9703_6144_T128_wiener"], out_B2 = eval_candidate(
            "B2",
            sets,
            lambda c: run_mdx_np(
                c["mix"],
                sess,
                n_fft=int(mdx_meta["nFft"]),
                hop=int(mdx_meta["hop"]),
                dim_f=int(mdx_meta["dimF"]),
                dim_t=int(mdx_meta["mobileDimT"]),
                ov_frames=16,
                compensate=float(mdx_meta["compensate"]),
                wiener_knee=0.40,
                wiener_gamma=1.2,
                wiener_floor=0.03,
                hf_air_preserve=True,
            ),
        )
        del out_B2, sess
        gc.collect()

        # Candidate C16: rebuilt kim-vocal2.fp16 T=128 + Knee Wiener (v2.2 Best default)
        kim_meta = manifest_data["models"]["kim"]["mdx"]
        kim_path = load_stitched_model(
            manifest_path,
            "kim",
            PWA_DIR / "public" / "models" / "kim",
            td,
        )
        sess = make_low_ram_session(kim_path)
        results["C16_kim_T128_wiener"], out_C16 = eval_candidate(
            "C16",
            sets,
            lambda c: run_mdx_np(
                c["mix"],
                sess,
                n_fft=int(kim_meta["nFft"]),
                hop=int(kim_meta["hop"]),
                dim_f=int(kim_meta["dimF"]),
                dim_t=int(kim_meta["mobileDimT"]),
                ov_frames=16,
                compensate=float(kim_meta["compensate"]),
                wiener_knee=0.40,
                wiener_gamma=1.2,
                wiener_floor=0.03,
                hf_air_preserve=False,
            ),
        )
        del out_C16, sess
        gc.collect()

    date_str = dt.datetime.now().strftime("%Y-%m-%d")
    out_json = REPO_ROOT / "benchmarks" / f"local_separation_{date_str}.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "generatedAt": dt.datetime.now(dt.timezone.utc).isoformat(),
        "datasetSizes": {k: len(v) for k, v in sets.items()},
        "results": results,
    }
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved benchmark JSON -> {out_json}", flush=True)

    print("\n| Candidate | MUSDB SDR | MUSDB SIR | Speech 0dB SDR | Speech 0dB SIR | Speech +6dB SDR | Speech +6dB SIR | Speech All SDR | Speech All SIR | Speech SI-SDR | CPU RTF |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for name, r in results.items():
        m = r.get("musdb", {})
        s0 = r.get("speech_0db", {})
        s6 = r.get("speech_6db", {})
        sa = r.get("speech_all", s0)
        print(
            f"| {name} | {m.get('sdr','-')} | {m.get('sir','-')} | "
            f"{s0.get('sdr','-')} | {s0.get('sir','-')} | "
            f"{s6.get('sdr','-')} | {s6.get('sir','-')} | "
            f"{sa.get('sdr','-')} | {sa.get('sir','-')} | {sa.get('si_sdr','-')} | {r.get('cpu_rtf','-')} |"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
