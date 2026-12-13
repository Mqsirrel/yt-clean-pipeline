"""Python reference runners mirroring PWA v3 TypeScript DSP & ONNX engines."""

from __future__ import annotations

import math
from typing import Callable

import numpy as np
import onnxruntime as ort
from scipy.signal import resample_poly


def make_fast_eval_session(model_path) -> ort.InferenceSession:
    """Fast CPU inference session utilizing memory arena and 6 intra-op threads."""
    so = ort.SessionOptions()
    so.intra_op_num_threads = 6
    so.inter_op_num_threads = 1
    so.enable_cpu_mem_arena = True
    so.enable_mem_pattern = True
    return ort.InferenceSession(str(model_path), sess_options=so, providers=["CPUExecutionProvider"])


def _hann(n: int) -> tuple[np.ndarray, np.ndarray]:
    w = (0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n, dtype=np.float32) / n)).astype(np.float32)
    return w, (w * w).astype(np.float32)


def _reflect_indices(length: int, pad: int, total_end: int) -> np.ndarray:
    period = max(1, 2 * (length - 1))
    i = np.arange(-pad, total_end, dtype=np.int64)
    if length <= 1:
        return np.zeros_like(i)
    m = np.mod(i, period)
    return np.where(m < length, m, period - m)


def _stft_2ch(audio_ch: np.ndarray, n_fft: int, hop: int, win: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    n_ch, n_samp = audio_ch.shape
    T = 1 + n_samp // hop
    pad = n_fft // 2
    idx_m = _reflect_indices(n_samp, pad, (T - 1) * hop - pad + n_fft)

    def _one(x: np.ndarray) -> np.ndarray:
        xp = x[idx_m]
        frames = np.lib.stride_tricks.sliding_window_view(xp, n_fft)[::hop][:T] * win
        return np.fft.rfft(frames, axis=-1).astype(np.complex64)

    s0 = _one(audio_ch[0])
    s1 = _one(audio_ch[1]) if n_ch > 1 else s0.copy()
    return s0, s1, T


def _istft_2ch(s0: np.ndarray, s1: np.ndarray | None, n_fft: int, hop: int, win: np.ndarray, win_sq: np.ndarray, n_samp: int) -> np.ndarray:
    T = s0.shape[0]
    pad = n_fft // 2
    out_len = (T - 1) * hop + n_fft

    def _one(spec: np.ndarray) -> np.ndarray:
        frames_out = np.fft.irfft(spec, n=n_fft, axis=-1).astype(np.float32) * win
        ola = np.zeros(out_len, dtype=np.float32)
        env = np.zeros(out_len, dtype=np.float32)
        for t in range(T):
            pos = t * hop
            ola[pos : pos + n_fft] += frames_out[t]
            env[pos : pos + n_fft] += win_sq
        seg_ola = ola[pad : pad + n_samp]
        seg_env = env[pad : pad + n_samp]
        return np.where(seg_env > 1e-8, seg_ola / np.maximum(seg_env, 1e-8), 0.0).astype(np.float32)

    if s1 is None:
        return _one(s0)[None, :]
    return np.stack([_one(s0), _one(s1)], axis=0)


def apply_multiband_wiener_v3(
    mix_re_l: np.ndarray,
    mix_im_l: np.ndarray,
    mix_re_r: np.ndarray,
    mix_im_r: np.ndarray,
    out_re_l: np.ndarray,
    out_im_l: np.ndarray,
    out_re_r: np.ndarray,
    out_im_r: np.ndarray,
    *,
    is_mono: bool,
    n_fft: int,
    sample_rate: int = 44100,
    wiener_knee: float = 0.42,
    wiener_gamma: float = 1.25,
    wiener_floor: float = 0.02,
    hpr_scrub: bool = True,
    mid_side_suppress: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact mirror of pwa/src/workers/spectralClean.ts v3."""
    T, dim_f = out_re_l.shape
    if is_mono:
        vr = 0.5 * (out_re_l + out_re_r)
        vi = 0.5 * (out_im_l + out_im_r)
        mr = mix_re_l - vr
        mi = mix_im_l - vi
        vp = vr * vr + vi * vi
        mp = mr * mr + mi * mi
    else:
        ml_r, ml_i = mix_re_l - out_re_l, mix_im_l - out_im_l
        mr_r, mr_i = mix_re_r - out_re_r, mix_im_r - out_im_r
        vp = 0.5 * (out_re_l**2 + out_im_l**2 + out_re_r**2 + out_im_r**2)
        mp = 0.5 * (ml_r**2 + ml_i**2 + mr_r**2 + mr_i**2)

    p = vp / (vp + mp + 1e-10)
    ps = p.copy()
    if T >= 3:
        ps[1:-1] = 0.2 * p[:-2] + 0.6 * p[1:-1] + 0.2 * p[2:]
    pf = ps.copy()
    if dim_f > 2:
        pf[:, 1:-1] = 0.15 * ps[:, :-2] + 0.7 * ps[:, 1:-1] + 0.15 * ps[:, 2:]

    upper_start = int(dim_f * 0.62)
    frame_upper_mean = np.mean(pf[:, upper_start:dim_f], axis=1)

    hz = (np.arange(dim_f, dtype=np.float32) * float(sample_rate)) / float(n_fft)
    knee = np.empty(dim_f, dtype=np.float32)
    gamma = np.empty(dim_f, dtype=np.float32)
    floor = np.empty(dim_f, dtype=np.float32)
    for f, freq in enumerate(hz):
        if freq < 95.0:
            knee[f] = max(wiener_knee, 0.62)
            gamma[f] = max(wiener_gamma, 1.55)
            floor[f] = min(wiener_floor, 0.004)
        elif freq < 3800.0:
            knee[f] = wiener_knee
            gamma[f] = wiener_gamma
            floor[f] = min(wiener_floor, 0.014)
        elif freq < 10000.0:
            knee[f] = min(0.6, wiener_knee * 1.25)
            gamma[f] = wiener_gamma * 1.2
            floor[f] = min(wiener_floor, 0.007)
        else:
            knee[f] = min(0.65, wiener_knee * 1.35)
            gamma[f] = wiener_gamma * 1.25
            floor[f] = min(wiener_floor, 0.005)

    if wiener_knee > 0:
        ratio = np.clip(pf / knee[None, :], 0.0, 1.0)
        g = np.where(
            pf < knee[None, :],
            floor[None, :] + (1.0 - floor[None, :]) * np.power(ratio, gamma[None, :]),
            1.0,
        ).astype(np.float32)
        if hpr_scrub and T >= 3 and dim_f >= 5:
            t_avg = 0.5 * (ps[:-2, 2:-2] + ps[2:, 2:-2])
            f_avg = 0.25 * (ps[1:-1, :-4] + ps[1:-1, 1:-3] + ps[1:-1, 3:-1] + ps[1:-1, 4:])
            aniso = np.abs(t_avg - f_avg)
            mask_sub = pf[1:-1, 2:-2]
            need_scrub = (mask_sub < knee[None, 2:-2]) & (mask_sub < 0.42) & (aniso > 0.08)
            scrub = np.where(need_scrub, np.maximum(0.45, 1.0 - aniso * 1.4), 1.0).astype(np.float32)
            g[1:-1, 2:-2] *= scrub
        out_re_l = out_re_l * g
        out_im_l = out_im_l * g
        out_re_r = out_re_r * g
        out_im_r = out_im_r * g

    if mid_side_suppress and not is_mono:
        active_f = (hz >= 160.0)[None, :] & (pf < 0.85)
        mid_re = 0.5 * (out_re_l + out_re_r)
        mid_im = 0.5 * (out_im_l + out_im_r)
        side_re = 0.5 * (out_re_l - out_re_r)
        side_im = 0.5 * (out_im_l - out_im_r)
        mid_pow = mid_re * mid_re + mid_im * mid_im
        side_pow = side_re * side_re + side_im * side_im
        ms_coh = mid_pow / (mid_pow + side_pow + 1e-10)
        side_gain = np.where(
            active_f,
            1.0 - (1.0 - np.maximum(0.0, pf) / 0.85) * (1.0 - ms_coh) * 0.72,
            1.0,
        ).astype(np.float32)
        side_re *= side_gain
        side_im *= side_gain
        out_re_l = mid_re + side_re
        out_im_l = mid_im + side_im
        out_re_r = mid_re - side_re
        out_im_r = mid_im - side_im

    return out_re_l, out_im_l, out_re_r, out_im_r, frame_upper_mean


def run_mdx_v3_np(
    audio_ch: np.ndarray,
    sess: ort.InferenceSession,
    *,
    n_fft: int,
    hop: int,
    dim_f: int,
    dim_t: int,
    ov_frames: int = 16,
    compensate: float = 1.0,
    denoise_tta: bool = False,
    wiener_knee: float = 0.42,
    wiener_gamma: float = 1.25,
    wiener_floor: float = 0.02,
    hpr_scrub: bool = True,
    mid_side_suppress: bool = True,
    hf_air_preserve: bool = True,
    hf_air_mid_only: bool = True,
    raw_cache: dict[str, tuple] | None = None,
    clip_id: str | None = None,
) -> np.ndarray:
    """Exact mirror of v3 mdxFastEngine + spectralClean."""
    n_ch, n_samples = audio_ch.shape
    if n_samples == 0:
        return audio_ch.copy()

    win, win_sq = _hann(n_fft)
    full_bins = n_fft // 2 + 1
    cached_entry = raw_cache.get(clip_id) if (raw_cache is not None and clip_id) else None
    if cached_entry is not None:
        re_l, im_l, re_r, im_r, c_re_l, c_im_l, c_re_r, c_im_r, full_l, full_r, t_frames = cached_entry
        out_re_l = c_re_l.copy()
        out_im_l = c_im_l.copy()
        out_re_r = c_re_r.copy()
        out_im_r = c_im_r.copy()
    else:
        full_l, full_r, t_frames = _stft_2ch(audio_ch, n_fft, hop, win)
        re_l = full_l[:, :dim_f].real.astype(np.float32)
        im_l = full_l[:, :dim_f].imag.astype(np.float32)
        re_r = full_r[:, :dim_f].real.astype(np.float32)
        im_r = full_r[:, :dim_f].imag.astype(np.float32)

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
            pred = sess.run(None, {inp_name: tile})[0][0]
            if denoise_tta:
                pred = 0.5 * (pred - sess.run(None, {inp_name: -tile})[0][0])

            w = np.ones(vf, dtype=np.float32)
            if ti > 0:
                fi = min(ov_frames, vf)
                w[:fi] = np.minimum(w[:fi], (np.arange(fi, dtype=np.float32) + 0.5) / fi)
            if ti < len(starts) - 1:
                fo = min(ov_frames, vf)
                w[-fo:] = np.minimum(w[-fo:], (np.arange(fo - 1, -1, -1, dtype=np.float32) + 0.5) / fo)

            w_sum[st : st + vf] += w
            wc = w[:, None]
            out_re_l[st : st + vf] += pred[0, :, :vf].T * wc
            out_im_l[st : st + vf] += pred[1, :, :vf].T * wc
            out_re_r[st : st + vf] += pred[2, :, :vf].T * wc
            out_im_r[st : st + vf] += pred[3, :, :vf].T * wc

        inv = np.where(w_sum > 1e-8, float(compensate) / np.maximum(w_sum, 1e-8), 0.0)[:, None]
        out_re_l *= inv
        out_im_l *= inv
        out_re_r *= inv
        out_im_r *= inv

        if raw_cache is not None and clip_id:
            raw_cache[clip_id] = (
                re_l, im_l, re_r, im_r,
                out_re_l.copy(), out_im_l.copy(), out_re_r.copy(), out_im_r.copy(),
                full_l, full_r, t_frames,
            )

    out_re_l, out_im_l, out_re_r, out_im_r, frame_upper_mean = apply_multiband_wiener_v3(
        re_l,
        im_l,
        re_r,
        im_r,
        out_re_l,
        out_im_l,
        out_re_r,
        out_im_r,
        is_mono=(n_ch == 1),
        n_fft=n_fft,
        wiener_knee=wiener_knee,
        wiener_gamma=wiener_gamma,
        wiener_floor=wiener_floor,
        hpr_scrub=hpr_scrub,
        mid_side_suppress=mid_side_suppress,
    )

    hf_end_bin = min(int(round((17600.0 / 44100.0) * n_fft)), full_bins)
    hf_active = hf_air_preserve and hf_end_bin > dim_f

    spec_l = np.zeros((t_frames, full_bins), dtype=np.complex64)
    spec_r = np.zeros((t_frames, full_bins), dtype=np.complex64)
    spec_l[:, :dim_f] = out_re_l + 1j * out_im_l
    spec_r[:, :dim_f] = out_re_r + 1j * out_im_r

    if hf_active:
        hf_span = hf_end_bin - dim_f
        hf_gate = np.clip((frame_upper_mean - 0.25) / 0.5, 0.0, 1.0) * 0.45
        rolloff = 1.0 - np.arange(hf_span, dtype=np.float32) / float(hf_span)
        w_hf = (hf_gate[:, None] * rolloff[None, :]).astype(np.float32)
        if hf_air_mid_only and n_ch > 1:
            mid_hf = 0.5 * (full_l[:, dim_f:hf_end_bin] + full_r[:, dim_f:hf_end_bin])
            side_hf = 0.5 * (full_l[:, dim_f:hf_end_bin] - full_r[:, dim_f:hf_end_bin]) * 0.125
            spec_l[:, dim_f:hf_end_bin] = (mid_hf + side_hf) * w_hf
            spec_r[:, dim_f:hf_end_bin] = (mid_hf - side_hf) * w_hf
        else:
            spec_l[:, dim_f:hf_end_bin] = full_l[:, dim_f:hf_end_bin] * w_hf
            spec_r[:, dim_f:hf_end_bin] = full_r[:, dim_f:hf_end_bin] * w_hf

    if n_ch == 1:
        return _istft_2ch(0.5 * (spec_l + spec_r), None, n_fft, hop, win, win_sq, n_samples)
    return _istft_2ch(spec_l, spec_r, n_fft, hop, win, win_sq, n_samples)


def run_dual_prior_np(
    mixture: np.ndarray,
    voc_sess: ort.InferenceSession,
    voc_meta: dict,
    inst_sess: ort.InferenceSession,
    inst_meta: dict,
    *,
    beta: float = 1.8,
    wiener_knee: float = 0.38,
    wiener_gamma: float = 1.25,
    wiener_floor: float = 0.012,
    voc_cache: dict[str, tuple] | None = None,
    inst_cache: dict[str, tuple] | None = None,
    clip_id: str | None = None,
) -> np.ndarray:
    """Exact mirror of upgraded 0.65*vA + 0.35*vB + 4-band Wiener in pwa/src/workers/dualPriorEngine.ts."""
    del beta
    voc_a = run_mdx_v3_np(
        mixture,
        voc_sess,
        n_fft=int(voc_meta["nFft"]),
        hop=int(voc_meta["hop"]),
        dim_f=int(voc_meta["dimF"]),
        dim_t=int(voc_meta["mobileDimT"]),
        ov_frames=16,
        compensate=float(voc_meta["compensate"]),
        wiener_knee=0.0,
        mid_side_suppress=False,
        hf_air_preserve=False,
        raw_cache=voc_cache,
        clip_id=clip_id,
    )
    inst_b = run_mdx_v3_np(
        mixture,
        inst_sess,
        n_fft=int(inst_meta["nFft"]),
        hop=int(inst_meta["hop"]),
        dim_f=int(inst_meta["dimF"]),
        dim_t=int(inst_meta["mobileDimT"]),
        ov_frames=16,
        compensate=float(inst_meta["compensate"]),
        wiener_knee=0.0,
        mid_side_suppress=False,
        hf_air_preserve=False,
        raw_cache=inst_cache,
        clip_id=clip_id,
    )
    voc_b = mixture - inst_b

    n_ch, n_samp = mixture.shape
    n_fft, hop = 4096, 1024
    win, win_sq = _hann(n_fft)
    mL, mR, _ = _stft_2ch(mixture, n_fft, hop, win)
    aL, aR, _ = _stft_2ch(voc_a, n_fft, hop, win)
    bL, bR, _ = _stft_2ch(voc_b, n_fft, hop, win)

    fL = (0.65 * aL + 0.35 * bL).astype(np.complex64)
    fR = (0.65 * aR + 0.35 * bR).astype(np.complex64)
    o_re_l, o_im_l, o_re_r, o_im_r, _ = apply_multiband_wiener_v3(
        mL.real,
        mL.imag,
        mR.real,
        mR.imag,
        fL.real.copy(),
        fL.imag.copy(),
        fR.real.copy(),
        fR.imag.copy(),
        is_mono=(n_ch == 1),
        n_fft=n_fft,
        wiener_knee=wiener_knee,
        wiener_gamma=wiener_gamma,
        wiener_floor=wiener_floor,
        hpr_scrub=True,
        mid_side_suppress=True,
    )
    outL = (o_re_l + 1j * o_im_l).astype(np.complex64)
    outR = (o_re_r + 1j * o_im_r).astype(np.complex64)
    if n_ch == 1:
        return _istft_2ch(outL, None, n_fft, hop, win, win_sq, n_samp)
    return _istft_2ch(outL, outR, n_fft, hop, win, win_sq, n_samp)


def run_gtcrn_in_place(
    channels: np.ndarray,
    sess: ort.InferenceSession,
    *,
    sample_rate: int = 44100,
    wet: float = 0.65,
    floor_gain: float = 0.05,
) -> np.ndarray:
    """Exact mirror of pwa/src/workers/gtcrnRestorer.ts."""
    out = channels.copy()
    n_ch, total_samp = out.shape
    if total_samp < 512:
        return out

    mono = np.mean(out, axis=0).astype(np.float32)
    g = math.gcd(sample_rate, 16000)
    mono16k = resample_poly(mono, 16000 // g, sample_rate // g).astype(np.float32)

    n_fft_gt, hop_gt, bins_gt = 512, 256, 257
    sqrt_hann = np.sqrt(np.maximum(0.0, 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n_fft_gt) / n_fft_gt))).astype(np.float32)
    num_frames = 1 + len(mono16k) // hop_gt
    masks = np.empty((num_frames, bins_gt), dtype=np.float32)

    conv_c = np.zeros((2, 1, 16, 16, 33), dtype=np.float32)
    tra_c = np.zeros((2, 3, 1, 1, 16), dtype=np.float32)
    inter_c = np.zeros((2, 1, 33, 16), dtype=np.float32)
    in_names = [i.name for i in sess.get_inputs()]
    pad16k = n_fft_gt // 2
    padded16k = np.pad(mono16k, (pad16k, n_fft_gt), mode="constant")

    for t in range(num_frames):
        off = t * hop_gt
        frame = padded16k[off : off + n_fft_gt] * sqrt_hann
        spec = np.fft.rfft(frame)
        mix_t = np.stack([spec.real.astype(np.float32), spec.imag.astype(np.float32)], axis=-1)[None, :, None, :]
        enh, conv_c, tra_c, inter_c = sess.run(
            None,
            {in_names[0]: mix_t, in_names[1]: conv_c, in_names[2]: tra_c, in_names[3]: inter_c},
        )
        in_mag = np.hypot(mix_t[0, :, 0, 0], mix_t[0, :, 0, 1])
        enh_mag = np.hypot(enh[0, :, 0, 0], enh[0, :, 0, 1])
        raw_ratio = np.where(in_mag > 1e-7, np.clip(enh_mag / np.maximum(in_mag, 1e-7), floor_gain, 1.0), floor_gain)
        masks[t] = 1.0 - wet * (1.0 - raw_ratio)

    n_fft = 2048 if sample_rate >= 40000 else 1024
    hop = n_fft // 4
    bins = n_fft // 2 + 1
    win, win_sq = _hann(n_fft)
    pad = n_fft // 2
    t_full = 1 + total_samp // hop
    nyq = sample_rate * 0.5
    hz = (np.arange(bins, dtype=np.float32) / float(bins - 1)) * nyq
    bin_map = np.where(hz <= 8000.0, np.minimum(bins_gt - 1, np.round((hz / 8000.0) * (bins_gt - 1)).astype(np.int32)), -1)
    upper_gain_frames = np.mean(masks[:, 128:], axis=1)
    gt_idx = np.minimum(num_frames - 1, np.round(((np.arange(t_full) * hop) / float(sample_rate)) * (16000.0 / hop_gt)).astype(np.int32) + 1)
    full_mask = np.where(bin_map[None, :] >= 0, masks[gt_idx[:, None], np.maximum(0, bin_map[None, :])], upper_gain_frames[gt_idx, None]).astype(np.float32)

    out_len = (t_full - 1) * hop + n_fft
    for ch in range(n_ch):
        xp = np.pad(out[ch], (pad, pad + n_fft), mode="constant")
        frames = np.lib.stride_tricks.sliding_window_view(xp, n_fft)[::hop][:t_full] * win
        spec = np.fft.rfft(frames, axis=-1) * full_mask
        ifr = np.fft.irfft(spec, n=n_fft, axis=-1).astype(np.float32) * win
        ola = np.zeros(out_len, dtype=np.float32)
        env = np.zeros(out_len, dtype=np.float32)
        for t in range(t_full):
            pos = t * hop
            ola[pos : pos + n_fft] += ifr[t]
            env[pos : pos + n_fft] += win_sq
        seg_ola = ola[pad : pad + total_samp]
        seg_env = env[pad : pad + total_samp]
        out[ch] = np.where(seg_env > 1e-8, seg_ola / np.maximum(seg_env, 1e-8), out[ch]).astype(np.float32)
    return out


def run_scnet_np(
    audio_ch: np.ndarray,
    sess: ort.InferenceSession,
    *,
    wiener_knee: float = 0.45,
    wiener_gamma: float = 1.5,
    wiener_floor: float = 0.01,
) -> np.ndarray:
    """Exact mirror of pwa/src/workers/scnetEngine.ts (supports both 4-ch vocal T=256 and legacy 16-ch T=476)."""
    n_ch, n_samp = audio_ch.shape
    if n_ch == 1:
        stereo = np.stack([audio_ch[0], audio_ch[0]], axis=0)
    else:
        stereo = audio_ch[:2]

    mean = float(np.mean(stereo))
    std = float(np.std(stereo)) + 1e-8
    norm = ((stereo - mean) / std).astype(np.float32)

    in_meta = sess.get_inputs()[0]
    dim_t = in_meta.shape[3] if len(in_meta.shape) >= 4 else 256
    T = int(dim_t) if isinstance(dim_t, int) and dim_t >= 32 else 256
    n_fft, hop = 4096, 1024
    L = (T - 1) * hop
    bins = n_fft // 2 + 1
    win = np.ones(n_fft, dtype=np.float32)
    win_sq = win * win
    scale = np.float32(1.0 / math.sqrt(n_fft))
    inp_name = in_meta.name

    step = max(hop, int(L * 0.75))
    fade = max(hop, min(int(L * 0.15), (L - step) // 2))
    border = min(L - step, int(L * 0.25))
    wide = border > 0 and n_samp > 2 * border
    if wide:
        idx_b = _reflect_indices(n_samp, border, n_samp + border)
        x = np.stack([norm[0][idx_b], norm[1][idx_b]], axis=0)
    else:
        x = norm
    M = x.shape[1]
    starts: list[int] = []
    s = 0
    while True:
        starts.append(s)
        if s + L >= M:
            break
        s += step
    if len(starts) >= 2 and starts[-1] + L > M and M >= L:
        starts[-1] = M - L

    out_count = 1 if n_ch == 1 else 2
    acc = np.zeros((out_count, M), dtype=np.float64)
    w_sum = np.zeros(M, dtype=np.float64)
    out_len = (T - 1) * hop + n_fft
    env = np.zeros(out_len, dtype=np.float32)
    for t in range(T):
        env[t * hop : t * hop + n_fft] += win_sq
    pad = n_fft // 2
    idx_c = _reflect_indices(L, pad, (T - 1) * hop - pad + n_fft)

    for k, st in enumerate(starts):
        ln = min(L, M - st)
        seg = np.zeros((2, L), dtype=np.float32)
        seg[:, :ln] = x[:, st : st + ln]
        if ln < L and ln > 1:
            tail = _reflect_indices(ln, 0, L)[ln:]
            seg[:, ln:] = seg[:, tail]
        spec_in = np.empty((1, 4, bins, T), dtype=np.float32)
        for ch in range(2):
            xp = seg[ch][idx_c]
            fr = np.lib.stride_tricks.sliding_window_view(xp, n_fft)[::hop][:T] * win
            sp = np.fft.rfft(fr, axis=-1)
            spec_in[0, ch * 2] = (sp.real.T * scale).astype(np.float32)
            spec_in[0, ch * 2 + 1] = (sp.imag.T * scale).astype(np.float32)

        out_t = sess.run(None, {inp_name: spec_in})[0][0]
        voc_base = 0 if out_t.shape[0] == 4 else 12
        voc_seg = np.empty((out_count, L), dtype=np.float32)
        for ch in range(out_count):
            re = out_t[voc_base + ch * 2].T / scale
            im = out_t[voc_base + ch * 2 + 1].T / scale
            ifr = np.fft.irfft(re + 1j * im, n=n_fft, axis=-1).astype(np.float32) * win
            ola = np.zeros(out_len, dtype=np.float32)
            for t in range(T):
                pos = t * hop
                ola[pos : pos + n_fft] += ifr[t]
            voc_seg[ch] = np.where(env[pad : pad + L] > 1e-8, ola[pad : pad + L] / np.maximum(env[pad : pad + L], 1e-8), 0.0)

        w = np.ones(ln, dtype=np.float64)
        if k > 0 and fade > 1:
            fi = min(fade, ln)
            w[:fi] = np.minimum(w[:fi], np.arange(fi, dtype=np.float64) / float(fade - 1))
        if k < len(starts) - 1 and fade > 1 and L - fade < ln:
            idx_hi = np.arange(L - fade, ln, dtype=np.float64)
            w[L - fade : ln] = np.minimum(w[L - fade : ln], (L - 1 - idx_hi) / float(fade - 1))
        w_sum[st : st + ln] += w
        acc[:, st : st + ln] += voc_seg[:, :ln] * w[None, :]

    off = border if wide else 0
    out_scaled = np.where(w_sum[off : off + n_samp] > 1e-8, acc[:, off : off + n_samp] / np.maximum(w_sum[off : off + n_samp], 1e-8), 0.0)
    out = (out_scaled * std).astype(np.float32)
    if wiener_knee > 0 and n_samp >= 4096:
        n_fft_w, hop_w = 4096, 1024
        w_h, w_sq = _hann(n_fft_w)
        mL, mR, _ = _stft_2ch(audio_ch, n_fft_w, hop_w, w_h)
        sL, sR, _ = _stft_2ch(out, n_fft_w, hop_w, w_h)
        o_rl, o_il, o_rr, o_ir, _ = apply_multiband_wiener_v3(
            mL.real, mL.imag, mR.real, mR.imag,
            sL.real.copy(), sL.imag.copy(), sR.real.copy(), sR.imag.copy(),
            is_mono=(n_ch == 1), n_fft=n_fft_w, wiener_knee=wiener_knee,
            wiener_gamma=wiener_gamma, wiener_floor=wiener_floor,
            hpr_scrub=True, mid_side_suppress=True,
        )
        oL = (o_rl + 1j * o_il).astype(np.complex64)
        oR = (o_rr + 1j * o_ir).astype(np.complex64)
        return _istft_2ch(oL, None if n_ch == 1 else oR, n_fft_w, hop_w, w_h, w_sq, n_samp)
    return out


def run_mrx_np(
    audio_ch: np.ndarray,
    sess: ort.InferenceSession,
    *,
    cross_wiener: bool = False,
    sample_rate: int = 44100,
) -> np.ndarray:
    """Exact mirror of pwa/src/workers/mrxFastEngine.ts + optional cross-stem Wiener."""
    n_ch, n_samp = audio_ch.shape
    if n_samp == 0:
        return audio_ch.copy()

    # MRX trains at -27 LUFS approx RMS normalization
    rms = float(np.sqrt(np.mean(audio_ch**2))) + 1e-8
    target_rms = 10.0 ** (-27.0 / 20.0)
    scale_in = target_rms / rms
    inv_scale = 1.0 / scale_in

    windows = (1024, 2048, 8192)
    hop = 256
    T = 1 + n_samp // hop
    in_names = [i.name for i in sess.get_inputs()]

    out = np.zeros_like(audio_ch, dtype=np.float32)
    music_est = np.zeros_like(audio_ch, dtype=np.float32)

    for ch in range(n_ch):
        x = (audio_ch[ch] * scale_in).astype(np.float32)
        stfts = {}
        mags = {}
        for w_sz in windows:
            win, _ = _hann(w_sz)
            pad = w_sz // 2
            idx_m = _reflect_indices(n_samp, pad, (T - 1) * hop - pad + w_sz)
            fr = np.lib.stride_tricks.sliding_window_view(x[idx_m], w_sz)[::hop][:T] * win
            sp = np.fft.rfft(fr, axis=-1).astype(np.complex64)
            stfts[w_sz] = sp
            mags[w_sz] = (np.abs(sp).T / math.sqrt(w_sz)).astype(np.float32)[None, :, :]

        masks = sess.run(
            None,
            {"mag_1024": mags[1024], "mag_2048": mags[2048], "mag_8192": mags[8192]},
        )
        # stem order: 0=music, 1=dialogue, 2=effects
        for r_idx, w_sz in enumerate(windows):
            win, win_sq = _hann(w_sz)
            m_res = masks[r_idx][0]  # [3, F, T]
            sp = stfts[w_sz]
            pad = w_sz // 2
            out_len = (T - 1) * hop + w_sz
            env = np.zeros(out_len, dtype=np.float32)
            for t in range(T):
                env[t * hop : t * hop + w_sz] += win_sq

            def _synth(mask_ft: np.ndarray) -> np.ndarray:
                masked = sp * mask_ft.T
                ifr = np.fft.irfft(masked, n=w_sz, axis=-1).astype(np.float32) * win
                ola = np.zeros(out_len, dtype=np.float32)
                for t in range(T):
                    pos = t * hop
                    ola[pos : pos + w_sz] += ifr[t]
                seg = np.where(env[pad : pad + n_samp] > 1e-8, ola[pad : pad + n_samp] / np.maximum(env[pad : pad + n_samp], 1e-8), 0.0)
                return (seg * inv_scale).astype(np.float32)

            if cross_wiener:
                # Cross-stem suppression in each MRX STFT resolution before iSTFT
                d_m = m_res[1]
                e_m = m_res[2]
                mus_m = m_res[0]
                fg_p = (d_m + e_m) ** 2
                bg_p = mus_m**2
                post = fg_p / (fg_p + bg_p + 1e-8)
                g_keep = np.where(post < 0.45, 0.005 + 0.995 * np.power(np.clip(post / 0.45, 0.0, 1.0), 2.0), 1.0).astype(np.float32)
                out[ch] += _synth((d_m + e_m) * g_keep)
            else:
                out[ch] += _synth(m_res[1] + m_res[2])
            music_est[ch] += _synth(m_res[0])

    return out


def decide_mad_action_np(
    audio_ch: np.ndarray,
    mad_sess: ort.InferenceSession,
    vad_sess: ort.InferenceSession | None = None,
    *,
    sample_rate: int = 44100,
    prev_had_music: bool = False,
) -> tuple[str, float, float]:
    """Exact mirror of musicActivityDetector.ts (VAD-verified mute + zero quiet-bed false bypass)."""
    mono = np.mean(audio_ch, axis=0).astype(np.float32)
    rms = float(np.sqrt(np.mean(mono**2)))
    if rms < 0.0018:
        return ("mute", 0.0, 0.0)

    g = math.gcd(sample_rate, 16000)
    m16 = resample_poly(mono, 16000 // g, sample_rate // g).astype(np.float32)
    cur_rms = float(np.sqrt(np.mean(m16**2))) + 1e-8
    if cur_rms < 0.03:
        m16 = np.clip(m16 * (0.04 / cur_rms), -0.98, 0.98).astype(np.float32)

    in_name = mad_sess.get_inputs()[0].name
    probs = mad_sess.run(None, {in_name: m16})[0]
    p_speech = float(np.max(probs[:, 0])) if len(probs) else 0.0
    p_music = float(np.max(probs[:, 1])) if len(probs) else 1.0
    p_music_mean = float(np.mean(probs[:, 1])) if len(probs) else 1.0

    # Any music evidence -> separate; only clearly clean chunks passthrough
    if p_music < 0.10 and p_music_mean < 0.04 and not prev_had_music:
        return ("passthrough", p_speech, p_music)

    # Pure music intro/outro detection requires Silero VAD confirmation (mirrors musicActivityDetector.ts)
    if p_music >= 0.45 and p_speech < 0.03 and vad_sess is not None:
        win_16 = 512
        ctx = 64
        num_frames = len(m16) // win_16
        if num_frames > 0:
            state = np.zeros((2, 1, 128), dtype=np.float32)
            sr_arr = np.array(16000, dtype=np.int64)
            context = np.zeros(ctx, dtype=np.float32)
            vad_names = [i.name for i in vad_sess.get_inputs()]
            vad_max = 0.0
            for f in range(num_frames):
                chunk = m16[f * win_16 : (f + 1) * win_16]
                inp = np.concatenate([context, chunk])[None, :]
                context = chunk[-ctx:].copy()
                p_out, state = vad_sess.run(None, {vad_names[0]: inp, vad_names[1]: state, vad_names[2]: sr_arr})
                vp = float(np.ravel(p_out)[0])
                if vp > vad_max:
                    vad_max = vp
            if vad_max < 0.12:
                return ("mute", p_speech, p_music)

    return ("separate", p_speech, p_music)


def run_silero_vad_gate_np(
    channels: np.ndarray,
    vad_sess: ort.InferenceSession,
    *,
    sample_rate: int = 44100,
    threshold: float = 0.35,
) -> np.ndarray:
    """Exact mirror of pwa/src/workers/vadGate.ts with adaptive -42..-52 dB comfort floor."""
    out = channels.copy()
    n_ch, n_samp = out.shape
    if n_samp == 0:
        return out

    mono = np.mean(out, axis=0).astype(np.float32)
    g = math.gcd(sample_rate, 16000)
    m16 = resample_poly(mono, 16000 // g, sample_rate // g).astype(np.float32)

    win_16 = 512
    ctx = 64
    num_frames = len(m16) // win_16
    if num_frames == 0:
        return out

    state = np.zeros((2, 1, 128), dtype=np.float32)
    sr_arr = np.array(16000, dtype=np.int64)
    context = np.zeros(ctx, dtype=np.float32)
    probs = np.empty(num_frames, dtype=np.float32)
    in_names = [i.name for i in vad_sess.get_inputs()]

    for f in range(num_frames):
        chunk = m16[f * win_16 : (f + 1) * win_16]
        inp = np.concatenate([context, chunk])[None, :]
        context = chunk[-ctx:].copy()
        prob_out, state = vad_sess.run(None, {in_names[0]: inp, in_names[1]: state, in_names[2]: sr_arr})
        probs[f] = float(np.ravel(prob_out)[0])

    # Adaptive comfort floor: -42 dB when any speech exists, -52 dB in pure-music segments
    max_speech = float(np.max(probs))
    floor_db = -52.0 if max_speech < 0.2 else -42.0
    floor_gain = 10.0 ** (floor_db / 20.0)
    hangover_frames = int(round((0.28 * 16000) / win_16))
    attack_coef = 1.0 - math.exp(-1.0 / max(1.0, (0.01 * sample_rate)))
    release_coef = 1.0 - math.exp(-1.0 / max(1.0, (0.15 * sample_rate)))

    frame_targets = np.empty(num_frames, dtype=np.float32)
    hang = 0
    for f in range(num_frames):
        if probs[f] >= threshold:
            hang = hangover_frames
            frame_targets[f] = 1.0
        elif hang > 0:
            hang -= 1
            frame_targets[f] = 1.0
        else:
            t_ratio = max(0.0, probs[f] / threshold)
            frame_targets[f] = floor_gain + (1.0 - floor_gain) * (t_ratio * t_ratio)

    ratio_out_per_16 = sample_rate / 16000.0
    gains = np.empty(n_samp, dtype=np.float32)
    env = 1.0
    for n in range(n_samp):
        f_idx = min(num_frames - 1, int(n / (win_16 * ratio_out_per_16)))
        tgt = float(frame_targets[f_idx])
        coef = attack_coef if tgt > env else release_coef
        env += (tgt - env) * coef
        gains[n] = env

    out *= gains[None, :]
    return out
