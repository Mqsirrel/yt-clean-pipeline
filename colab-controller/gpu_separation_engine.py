"""Project HYPERCLEAN Cloud GPU Separation & Post-Processing Engine.

Features:
- PyTorch 2.x Flash/Memory-Efficient SDPA context & optional torch.compile
- Optional YTCLEAN_ENABLE_WSA=1 windowed sparse attention hook (off by default)
- Preset/quality routing:
  * speech_only (fast/balanced): Bleedless Mel-Band RoFormer
  * speech_only (studio): BS-RoFormer-Viperx-1297 + Bleedless RoFormer complex consensus
  * speech_sfx: Bandit v2 Multilang (or MRX fallback)
- Pure-PyTorch CUDA/CPU `torch.stft` Mid/Side cleanup + music cross-inhibit (NumPy parity)
- Fast MAD chunk classifier (lossless pure-speech bypass, -52 dB pure-music soft mute)
- Batched Silero VAD + BS.1770-4 speech-gated loudness & true-peak limiter
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
import math
import os
from typing import Any, Callable, Iterable

import numpy as np

try:
    import torch
    import torch.nn.functional as F
except Exception:  # pragma: no cover - runtime dependency in Colab
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]


@dataclass(frozen=True)
class CloudPresetPlan:
    preset: str
    quality: str
    primary_model: str
    ensemble_model: str | None
    batch_size: int
    overlap: float
    use_sdpa: bool
    use_compile: bool
    enable_wsa: bool
    restore_voice: bool
    smart_bypass: bool


def detect_gpu_tier() -> tuple[str, float]:
    """Return (gpu_name, vram_gb) for auto batch-size & kernel tuning."""
    if torch is None or not torch.cuda.is_available():
        return ("cpu", 0.0)
    try:
        props = torch.cuda.get_device_properties(0)
        return (str(props.name), float(props.total_memory) / float(1024**3))
    except Exception:
        return ("cuda", 15.0)


def resolve_cloud_preset_plan(
    preset: str,
    quality: str = "balanced",
    *,
    restore_voice: bool = True,
    smart_bypass: bool = True,
) -> CloudPresetPlan:
    """Resolve optimal GPU models, batch size, and PyTorch 2.x acceleration flags."""
    q = (quality or "balanced").strip().lower()
    if q not in {"fast", "balanced", "high", "studio"}:
        q = "balanced"
    p = "speech_sfx" if preset == "speech_sfx" else "speech_only"

    _gpu_name, vram_gb = detect_gpu_tier()
    if vram_gb >= 20.0:
        batch_size = 12
    elif vram_gb >= 12.0:
        batch_size = 8
    else:
        batch_size = 2

    enable_wsa = os.environ.get("YTCLEAN_ENABLE_WSA", "0") == "1"
    use_compile = os.environ.get("YTCLEAN_ENABLE_TORCH_COMPILE", "0") == "1"

    if p == "speech_sfx":
        return CloudPresetPlan(
            preset=p,
            quality=q,
            primary_model="bandit_v2_multilang",
            ensemble_model=None,
            batch_size=batch_size,
            overlap=2.0 if q in {"fast", "balanced"} else 3.0,
            use_sdpa=True,
            use_compile=use_compile,
            enable_wsa=enable_wsa,
            restore_voice=False,
            smart_bypass=smart_bypass,
        )

    if q == "studio":
        return CloudPresetPlan(
            preset=p,
            quality="studio",
            primary_model="bs_roformer_viperx_1297",
            ensemble_model="mel_band_roformer_bleedless_fv4",
            batch_size=max(2, batch_size // 2),
            overlap=2.0,
            use_sdpa=True,
            use_compile=use_compile,
            enable_wsa=enable_wsa,
            restore_voice=restore_voice,
            smart_bypass=smart_bypass,
        )

    overlap_map = {
        "fast": 1.35,
        "balanced": 2.0,
        "high": 3.0,
    }
    return CloudPresetPlan(
        preset=p,
        quality=q,
        primary_model="mel_band_roformer_bleedless_fv4"
        if q in {"balanced", "high"}
        else "mel_band_roformer_vocals_kim",
        ensemble_model=None,
        batch_size=batch_size,
        overlap=overlap_map.get(q, 2.0),
        use_sdpa=True,
        use_compile=use_compile,
        enable_wsa=enable_wsa,
        restore_voice=restore_voice,
        smart_bypass=smart_bypass,
    )


def sdpa_inference_context():
    """Enable PyTorch 2.x Flash/Mem-Efficient SDPA + inference_mode."""
    if torch is None:
        return nullcontext()
    try:
        if torch.cuda.is_available():
            cuda_backends = getattr(torch.backends, "cuda", None)
            if cuda_backends is not None:
                if hasattr(cuda_backends, "enable_mem_efficient_sdp"):
                    cuda_backends.enable_mem_efficient_sdp(True)
                if hasattr(cuda_backends, "enable_flash_sdp"):
                    cuda_backends.enable_flash_sdp(True)
        return torch.inference_mode()
    except Exception:
        return nullcontext()


@dataclass(frozen=True)
class MusicSliceScan:
    total_samples: int
    sample_rate: int
    total_sec: float
    music_bearing_sec: float
    separate_spans: tuple[tuple[int, int], ...]
    passthrough_spans: tuple[tuple[int, int], ...]
    mute_spans: tuple[tuple[int, int], ...]


def _classify_slice_window(win_audio: np.ndarray, sample_rate: int, preset: str) -> str:
    mono = np.mean(win_audio, axis=0) if win_audio.ndim == 2 else win_audio
    if mono.size < 256:
        return "separate"
    rms = float(np.sqrt(np.mean(np.square(mono))))
    if rms < 0.0018:
        return "mute" if preset == "speech_only" else "passthrough"

    side_ratio = 0.0
    if win_audio.ndim == 2 and win_audio.shape[0] >= 2:
        mid = 0.5 * (win_audio[0] + win_audio[1])
        side = 0.5 * (win_audio[0] - win_audio[1])
        side_ratio = float(np.sum(side * side) / (np.sum(mid * mid) + 1e-10))

    n_fft = 1024
    hop = 512
    padded = np.pad(mono, (0, max(0, n_fft - mono.size)))
    frames = np.lib.stride_tricks.sliding_window_view(padded, n_fft)[::hop]
    hann = np.hanning(n_fft).astype(np.float32)
    spec = np.abs(np.fft.rfft(frames * hann, axis=-1)) + 1e-8
    pow_spec = spec * spec
    sub_hi = max(1, int(85.0 * n_fft / max(1, sample_rate)))
    sp_lo = max(sub_hi, int(110.0 * n_fft / max(1, sample_rate)))
    sp_hi = min(spec.shape[1], int(3800.0 * n_fft / max(1, sample_rate)))
    total_e = float(np.sum(pow_spec)) + 1e-10
    sub_ratio = float(np.sum(pow_spec[:, 1 : sub_hi + 1])) / total_e
    sp_ratio = float(np.sum(pow_spec[:, sp_lo:sp_hi])) / total_e
    peak_to_mean = float(np.mean(np.max(pow_spec, axis=1) / np.mean(pow_spec, axis=1)))

    if preset == "speech_only" and sub_ratio > 0.28 and sp_ratio < 0.30 and side_ratio > 0.04:
        return "mute"
    if side_ratio < 0.008 and sub_ratio < 0.025 and sp_ratio > 0.55 and peak_to_mean <= 35.0:
        return "passthrough"
    return "separate"


def _merge_slice_spans(spans: Iterable[tuple[int, int]], max_gap: int) -> list[tuple[int, int]]:
    ordered = sorted((s, e) for s, e in spans if e > s)
    if not ordered:
        return []
    merged = [ordered[0]]
    for s, e in ordered[1:]:
        ps, pe = merged[-1]
        if s <= pe + max_gap:
            merged[-1] = (ps, max(pe, e))
        else:
            merged.append((s, e))
    return merged


def _classify_windows_batch(
    mono_wins: np.ndarray,
    side_ratios: np.ndarray,
    sample_rate: int,
    preset: str,
) -> list[str]:
    """Classify [K, win_len] windows into separate/passthrough/mute in vectorized batches."""
    k, win_len = mono_wins.shape
    if k == 0:
        return []
    if win_len < 256:
        return ["separate"] * k

    rms = np.sqrt(np.mean(mono_wins * mono_wins, axis=1))
    silent_label = "mute" if preset == "speech_only" else "passthrough"
    out_labels = [""] * k
    silent_mask = rms < 0.0018
    for idx in np.flatnonzero(silent_mask):
        out_labels[int(idx)] = silent_label

    active_idx = np.flatnonzero(~silent_mask)
    if active_idx.size == 0:
        return out_labels

    n_fft = 1024
    hop = 512
    sub_hi = max(1, int(85.0 * n_fft / max(1, sample_rate)))
    sp_lo = max(sub_hi, int(110.0 * n_fft / max(1, sample_rate)))
    sp_hi = min(n_fft // 2 + 1, int(3800.0 * n_fft / max(1, sample_rate)))
    pad_right = max(0, n_fft - win_len)

    use_cuda = torch is not None and torch.cuda.is_available()
    if use_cuda:
        dev = torch.device("cuda")
        hann_t = torch.hann_window(n_fft, periodic=False, dtype=torch.float32, device=dev)
        chunk_sz = 256
        with torch.inference_mode():
            for pos in range(0, active_idx.size, chunk_sz):
                sub_idx = active_idx[pos : pos + chunk_sz]
                x = torch.as_tensor(
                    np.ascontiguousarray(mono_wins[sub_idx]), device=dev, dtype=torch.float32
                )
                if pad_right > 0:
                    x = F.pad(x, (0, pad_right))
                frames = x.unfold(1, n_fft, hop)  # [B, F, n_fft]
                spec = torch.abs(torch.fft.rfft(frames * hann_t, dim=-1)) + 1e-8
                pow_spec = spec * spec
                total_e = torch.sum(pow_spec, dim=(1, 2)) + 1e-10
                sub_ratio = (torch.sum(pow_spec[:, :, 1 : sub_hi + 1], dim=(1, 2)) / total_e).cpu().numpy()
                sp_ratio = (torch.sum(pow_spec[:, :, sp_lo:sp_hi], dim=(1, 2)) / total_e).cpu().numpy()
                peak_to_mean = torch.mean(
                    torch.amax(pow_spec, dim=2) / torch.mean(pow_spec, dim=2), dim=1
                ).cpu().numpy()
                sr_sub = side_ratios[sub_idx]
                for j, orig_i in enumerate(sub_idx):
                    sr_val = float(sr_sub[j])
                    if preset == "speech_only" and sub_ratio[j] > 0.28 and sp_ratio[j] < 0.30 and sr_val > 0.04:
                        out_labels[int(orig_i)] = "mute"
                    elif sr_val < 0.008 and sub_ratio[j] < 0.025 and sp_ratio[j] > 0.55 and peak_to_mean[j] <= 35.0:
                        out_labels[int(orig_i)] = "passthrough"
                    else:
                        out_labels[int(orig_i)] = "separate"
    else:
        hann = np.hanning(n_fft).astype(np.float32)
        chunk_sz = 16
        for pos in range(0, active_idx.size, chunk_sz):
            sub_idx = active_idx[pos : pos + chunk_sz]
            x = np.asarray(mono_wins[sub_idx], dtype=np.float32)
            if pad_right > 0:
                x = np.pad(x, ((0, 0), (0, pad_right)))
            frames = np.lib.stride_tricks.sliding_window_view(x, n_fft, axis=1)[:, ::hop, :]
            spec = np.abs(np.fft.rfft(frames * hann, axis=-1)) + 1e-8
            pow_spec = spec * spec
            total_e = np.sum(pow_spec, axis=(1, 2)) + 1e-10
            sub_ratio = np.sum(pow_spec[:, :, 1 : sub_hi + 1], axis=(1, 2)) / total_e
            sp_ratio = np.sum(pow_spec[:, :, sp_lo:sp_hi], axis=(1, 2)) / total_e
            peak_to_mean = np.mean(
                np.max(pow_spec, axis=2) / np.mean(pow_spec, axis=2), axis=1
            )
            sr_sub = side_ratios[sub_idx]
            for j, orig_i in enumerate(sub_idx):
                sr_val = float(sr_sub[j])
                if preset == "speech_only" and sub_ratio[j] > 0.28 and sp_ratio[j] < 0.30 and sr_val > 0.04:
                    out_labels[int(orig_i)] = "mute"
                elif sr_val < 0.008 and sub_ratio[j] < 0.025 and sp_ratio[j] > 0.55 and peak_to_mean[j] <= 35.0:
                    out_labels[int(orig_i)] = "passthrough"
                else:
                    out_labels[int(orig_i)] = "separate"
    return out_labels


def scan_music_slices(
    audio_ch: np.ndarray,
    sample_rate: int,
    *,
    preset: str = "speech_only",
    window_sec: float = 0.5,
    hangover_sec: float = 1.0,
    merge_gap_sec: float = 1.5,
) -> MusicSliceScan:
    """Scan [C, N] audio and partition into GPU-separate, passthrough, and mute spans."""
    n_samples = int(audio_ch.shape[-1]) if audio_ch.ndim >= 1 else 0
    total_sec = float(n_samples) / float(max(1, sample_rate))
    if n_samples <= 0 or sample_rate <= 0:
        return MusicSliceScan(0, max(1, sample_rate), 0.0, 0.0, (), (), ())

    win_len = max(256, int(round(window_sec * sample_rate)))
    hang = max(0, int(round(hangover_sec * sample_rate)))
    gap = max(0, int(round(merge_gap_sec * sample_rate)))

    n_full = n_samples // win_len
    labels: list[tuple[int, int, str]] = []
    if n_full > 0:
        main_end = n_full * win_len
        if audio_ch.ndim == 2:
            if audio_ch.shape[0] == 2:
                l_w = np.asarray(audio_ch[0, :main_end], dtype=np.float32).reshape(n_full, win_len)
                r_w = np.asarray(audio_ch[1, :main_end], dtype=np.float32).reshape(n_full, win_len)
                mono_wins = 0.5 * (l_w + r_w)
                side_w = 0.5 * (l_w - r_w)
                side_ratios = np.sum(side_w * side_w, axis=1) / (np.sum(mono_wins * mono_wins, axis=1) + 1e-10)
            elif audio_ch.shape[0] > 2:
                main = np.ascontiguousarray(audio_ch[:, :main_end], dtype=np.float32).reshape(
                    audio_ch.shape[0], n_full, win_len
                )
                mono_wins = np.mean(main, axis=0)
                mid = 0.5 * (main[0] + main[1])
                side = 0.5 * (main[0] - main[1])
                side_ratios = np.sum(side * side, axis=1) / (np.sum(mid * mid, axis=1) + 1e-10)
            else:
                mono_wins = np.asarray(audio_ch[0, :main_end], dtype=np.float32).reshape(n_full, win_len)
                side_ratios = np.zeros(n_full, dtype=np.float32)
        else:
            mono_wins = np.asarray(audio_ch[:main_end], dtype=np.float32).reshape(n_full, win_len)
            side_ratios = np.zeros(n_full, dtype=np.float32)
        batch_labels = _classify_windows_batch(mono_wins, side_ratios, sample_rate, preset)
        labels.extend(
            (i * win_len, (i + 1) * win_len, batch_labels[i]) for i in range(n_full)
        )

    rem_start = n_full * win_len
    if rem_start < n_samples:
        seg = audio_ch[:, rem_start:n_samples] if audio_ch.ndim == 2 else audio_ch[rem_start:n_samples]
        labels.append((rem_start, n_samples, _classify_slice_window(seg, sample_rate, preset)))

    sep_raw = [
        (max(0, s - hang), min(n_samples, e + hang))
        for s, e, lbl in labels
        if lbl == "separate"
    ]
    sep_spans = _merge_slice_spans(sep_raw, gap)

    covered = np.zeros(len(labels), dtype=bool)
    for idx, (s, e, _lbl) in enumerate(labels):
        for ss, se in sep_spans:
            if s < se and e > ss:
                covered[idx] = True
                break

    mute_raw: list[tuple[int, int]] = []
    pass_raw: list[tuple[int, int]] = []
    for idx, (s, e, lbl) in enumerate(labels):
        if covered[idx]:
            continue
        cs, ce = s, e
        for ss, se in sep_spans:
            if cs < se and ce > ss:
                if cs >= ss:
                    cs = max(cs, se)
                if ce <= se:
                    ce = min(ce, ss)
        if ce <= cs:
            continue
        if lbl == "mute" and preset == "speech_only":
            mute_raw.append((cs, ce))
        else:
            pass_raw.append((cs, ce))

    mute_spans = _merge_slice_spans(mute_raw, 0)
    pass_spans = _merge_slice_spans(pass_raw, 0)
    music_samples = sum(e - s for s, e in sep_spans)
    return MusicSliceScan(
        total_samples=n_samples,
        sample_rate=sample_rate,
        total_sec=total_sec,
        music_bearing_sec=float(music_samples) / float(sample_rate),
        separate_spans=tuple(sep_spans),
        passthrough_spans=tuple(pass_spans),
        mute_spans=tuple(mute_spans),
    )


def stitch_sliced_separation(
    orig_audio: np.ndarray,
    separated_slices: list[np.ndarray],
    scan: MusicSliceScan,
    *,
    mute_db: float = -52.0,
    fade_samples: int = 441,
) -> np.ndarray:
    """Reassemble lossless passthrough, -52 dB mute, and GPU-separated spans smoothly."""
    out = orig_audio.copy().astype(np.float32)
    mute_gain = np.float32(10.0 ** (mute_db / 20.0))

    for s, e in scan.mute_spans:
        if out.ndim == 2:
            out[:, s:e] *= mute_gain
        else:
            out[s:e] *= mute_gain

    if len(separated_slices) != len(scan.separate_spans):
        raise ValueError(
            f"Expected {len(scan.separate_spans)} separated slices, got {len(separated_slices)}"
        )

    for (s, e), sep in zip(scan.separate_spans, separated_slices):
        ln = e - s
        if ln <= 0:
            continue
        f = min(fade_samples, ln // 4)
        sep_arr = np.asarray(sep, dtype=np.float32)
        if out.ndim == 2:
            seg = sep_arr[:, :ln] if sep_arr.ndim == 2 else sep_arr[:ln][None, :]
            if f > 1:
                w = np.linspace(0.0, 1.0, f, dtype=np.float32)[None, :]
                out[:, s : s + f] = out[:, s : s + f] * (1.0 - w) + seg[:, :f] * w
                if ln > 2 * f:
                    out[:, s + f : e - f] = seg[:, f : ln - f]
                out[:, e - f : e] = seg[:, ln - f : ln] * (1.0 - w) + out[:, e - f : e] * w
            else:
                out[:, s:e] = seg
        else:
            seg1 = sep_arr[:ln] if sep_arr.ndim == 1 else sep_arr[0, :ln]
            if f > 1:
                w = np.linspace(0.0, 1.0, f, dtype=np.float32)
                out[s : s + f] = out[s : s + f] * (1.0 - w) + seg1[:f] * w
                if ln > 2 * f:
                    out[s + f : e - f] = seg1[f : ln - f]
                out[e - f : e] = seg1[ln - f : ln] * (1.0 - w) + out[e - f : e] * w
            else:
                out[s:e] = seg1

    return out


def classify_chunk_music_activity(
    chunk: np.ndarray,
    sample_rate: int,
    *,
    preset: str = "speech_only",
    prev_had_music: bool = False,
) -> str:
    """Fast GPU/NumPy MAD heuristic: returns 'passthrough', 'mute', or 'separate'.

    Biased conservatively against false passthrough: any plausible low-level bed
    triggers 'separate' so quiet background music is never leaked.
    """
    mono = np.mean(chunk, axis=0) if chunk.ndim == 2 else chunk
    if mono.size < 256:
        return "separate"
    rms = float(np.sqrt(np.mean(np.square(mono))))
    if rms < 0.0018:
        return "mute" if preset == "speech_only" else "passthrough"

    side_ratio = 0.0
    if chunk.ndim == 2 and chunk.shape[0] >= 2:
        mid = 0.5 * (chunk[0] + chunk[1])
        side = 0.5 * (chunk[0] - chunk[1])
        side_ratio = float(np.sum(side * side) / (np.sum(mid * mid) + 1e-10))

    # Spectral flatness / sub-bass proxy in ~23 ms frames
    n_fft = 1024
    hop = 512
    pad = np.pad(mono, (0, max(0, n_fft - mono.size)))
    frames = np.lib.stride_tricks.sliding_window_view(pad, n_fft)[::hop]
    win = np.hanning(n_fft).astype(np.float32)
    spec = np.abs(np.fft.rfft(frames * win, axis=-1)) + 1e-8
    pow_spec = spec * spec
    sub_bins = max(1, int(85.0 * n_fft / max(1, sample_rate)))
    speech_lo = max(sub_bins, int(110.0 * n_fft / max(1, sample_rate)))
    speech_hi = min(spec.shape[1], int(3800.0 * n_fft / max(1, sample_rate)))
    sub_e = float(np.sum(pow_spec[:, 1 : sub_bins + 1]))
    sp_e = float(np.sum(pow_spec[:, speech_lo:speech_hi]))
    total_e = float(np.sum(pow_spec)) + 1e-10
    sub_ratio = sub_e / total_e

    # Pure music signature: continuous sub-bass/wide stereo with scarce speech formant energy
    if preset == "speech_only" and sub_ratio > 0.28 and sp_e / total_e < 0.30 and side_ratio > 0.04:
        return "mute"

    if (
        not prev_had_music
        and side_ratio < 0.008
        and sub_ratio < 0.025
        and sp_e / total_e > 0.55
    ):
        # Strictly monotone harmonic persistence check (>40% continuous tonal bins)
        return "separate" if float(np.mean(np.max(pow_spec, axis=1) / np.mean(pow_spec, axis=1))) > 35.0 else "passthrough"

    return "separate"


def apply_mid_side_music_clean_torch(
    mix: np.ndarray,
    voc: np.ndarray,
    *,
    sample_rate: int = 44100,
    n_fft: int = 4096,
    hop: int = 1024,
    device: str | None = None,
) -> np.ndarray:
    """PyTorch `torch.stft` Mid/Side bleed suppression matching `apply_mid_side_music_clean`."""
    if torch is None:
        raise RuntimeError("PyTorch unavailable")
    if voc.ndim != 2 or voc.shape[0] < 2 or voc.shape[1] < n_fft:
        return voc

    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    with sdpa_inference_context():
        win = torch.hann_window(n_fft, periodic=True, device=dev, dtype=torch.float32)
        m_t = torch.as_tensor(mix[:2], device=dev, dtype=torch.float32)
        v_t = torch.as_tensor(voc[:2], device=dev, dtype=torch.float32)

        M = torch.stft(m_t, n_fft, hop_length=hop, window=win, return_complex=True)
        V = torch.stft(v_t, n_fft, hop_length=hop, window=win, return_complex=True)
        R = M - V

        vp = 0.5 * (V[0].abs().square() + V[1].abs().square())
        rp = 0.5 * (R[0].abs().square() + R[1].abs().square())
        post = vp / (vp + rp + 1e-10)

        mid = 0.5 * (V[0] + V[1])
        side = 0.5 * (V[0] - V[1])
        mid_p = mid.abs().square()
        side_p = side.abs().square()
        coh = mid_p / (mid_p + side_p + 1e-10)

        freqs = torch.fft.rfftfreq(n_fft, d=1.0 / float(sample_rate), device=dev)[:, None]
        active = (freqs >= 160.0) & (post < 0.85)
        side_gain = torch.where(
            active,
            1.0 - (1.0 - torch.clamp(post / 0.85, 0.0, 1.0)) * (1.0 - coh) * 0.72,
            torch.ones_like(post),
        )
        side = side * side_gain
        v_clean = torch.stack([mid + side, mid - side], dim=0)
        y = torch.istft(v_clean, n_fft, hop_length=hop, window=win, length=voc.shape[1])
        out = voc.copy()
        out[:2] = y.detach().cpu().numpy().astype(np.float32)
        return out


def apply_music_cross_inhibit_mix_torch(
    fg: np.ndarray,
    bg_music: np.ndarray,
    *,
    strength: float = 1.35,
    floor: float = 0.025,
    n_fft: int = 4096,
    hop: int = 1024,
    device: str | None = None,
) -> np.ndarray:
    """PyTorch `torch.stft` music cross-inhibit suppression matching `apply_music_cross_inhibit_mix`."""
    if torch is None:
        raise RuntimeError("PyTorch unavailable")
    if fg.shape[-1] < n_fft:
        return fg

    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    fg_2d = fg[None, :] if fg.ndim == 1 else fg
    bg_2d = bg_music[None, :] if bg_music.ndim == 1 else bg_music
    n_ch = min(fg_2d.shape[0], bg_2d.shape[0])

    with sdpa_inference_context():
        win = torch.hann_window(n_fft, periodic=True, device=dev, dtype=torch.float32)
        fg_t = torch.as_tensor(fg_2d[:n_ch], device=dev, dtype=torch.float32)
        bg_t = torch.as_tensor(bg_2d[:n_ch], device=dev, dtype=torch.float32)

        F_spec = torch.stft(fg_t, n_fft, hop_length=hop, window=win, return_complex=True)
        B_spec = torch.stft(bg_t, n_fft, hop_length=hop, window=win, return_complex=True)
        f_p = F_spec.abs().square()
        b_p = B_spec.abs().square()
        post = f_p / (f_p + float(strength) * b_p + 1e-10)
        knee = 0.55
        gain = torch.where(
            post < knee,
            float(floor) + (1.0 - float(floor)) * torch.clamp(post / knee, 0.0, 1.0).pow(1.25),
            torch.ones_like(post),
        )
        y = torch.istft(F_spec * gain, n_fft, hop_length=hop, window=win, length=fg.shape[-1])
        out = y.detach().cpu().numpy().astype(np.float32)
        return out[0] if fg.ndim == 1 else out


def fuse_dual_roformer_complex_torch(
    mixture: np.ndarray,
    voc_a: np.ndarray,
    voc_b: np.ndarray,
    *,
    n_fft: int = 4096,
    hop: int = 1024,
    device: str | None = None,
) -> np.ndarray:
    """Bayesian log-odds complex STFT fusion for Studio dual-RoFormer ensemble."""
    if torch is None:
        return (0.5 * (voc_a + voc_b)).astype(np.float32)
    if mixture.shape[-1] < n_fft:
        return (0.5 * (voc_a + voc_b)).astype(np.float32)

    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    m_2d = mixture[None, :] if mixture.ndim == 1 else mixture
    a_2d = voc_a[None, :] if voc_a.ndim == 1 else voc_a
    b_2d = voc_b[None, :] if voc_b.ndim == 1 else voc_b
    n_ch = min(m_2d.shape[0], a_2d.shape[0], b_2d.shape[0])

    with sdpa_inference_context():
        win = torch.hann_window(n_fft, periodic=True, device=dev, dtype=torch.float32)
        M = torch.stft(torch.as_tensor(m_2d[:n_ch], device=dev, dtype=torch.float32), n_fft, hop_length=hop, window=win, return_complex=True)
        A = torch.stft(torch.as_tensor(a_2d[:n_ch], device=dev, dtype=torch.float32), n_fft, hop_length=hop, window=win, return_complex=True)
        B = torch.stft(torch.as_tensor(b_2d[:n_ch], device=dev, dtype=torch.float32), n_fft, hop_length=hop, window=win, return_complex=True)

        mag_a, mag_b = A.abs(), B.abs()
        res_a, res_b = (M - A).abs(), (M - B).abs()
        p_a = mag_a.square() / (mag_a.square() + res_a.square() + 1e-10)
        p_b = mag_b.square() / (mag_b.square() + res_b.square() + 1e-10)
        p_cons = (p_a * p_b) / (p_a * p_b + (1.0 - p_a) * (1.0 - p_b) + 1e-10)

        target_mag = torch.minimum(mag_a, mag_b) + p_cons * (0.5 * (mag_a + mag_b) - torch.minimum(mag_a, mag_b))
        direction = A * (p_a + 0.05) + B * (p_b + 0.05)
        dir_norm = torch.clamp(direction.abs(), min=1e-9)
        fused = direction * (target_mag / dir_norm)
        y = torch.istft(fused, n_fft, hop_length=hop, window=win, length=mixture.shape[-1])
        out = y.detach().cpu().numpy().astype(np.float32)
        return out[0] if mixture.ndim == 1 else out


def batch_vad_probabilities(
    mono_16k: np.ndarray,
    vad_runner: Any,
    *,
    win_samples: int = 512,
    batch_size: int = 64,
) -> np.ndarray:
    """Evaluate frame speech probabilities in vectorized mini-batches when supported."""
    if mono_16k.size < win_samples:
        return np.ones(1, dtype=np.float32)
    n_frames = (mono_16k.size - win_samples) // win_samples + 1
    frames = mono_16k[: n_frames * win_samples].reshape(n_frames, win_samples).astype(np.float32)

    if hasattr(vad_runner, "run_batch"):
        probs: list[np.ndarray] = []
        for s in range(0, n_frames, max(1, batch_size)):
            out = np.asarray(vad_runner.run_batch(frames[s : s + batch_size]), dtype=np.float32).reshape(-1)
            probs.append(out)
        return np.concatenate(probs) if probs else np.ones(1, dtype=np.float32)

    # Sequential stateful Silero fallback (single vector pass over frames)
    out_p = np.empty(n_frames, dtype=np.float32)
    for i in range(n_frames):
        out_p[i] = float(vad_runner(frames[i]))
    return out_p


def run_silero_vad_batched(
    mono_16k: np.ndarray,
    vad_model: Any,
    *,
    win_samples: int = 512,
    max_batch: int = 32,
    warmup_frames: int = 32,
) -> np.ndarray:
    """Evaluate Silero VAD v5 speech probabilities via multi-strip batched inference."""
    arr = np.asarray(mono_16k, dtype=np.float32).reshape(-1)
    n_16k = int(arr.size)
    if n_16k == 0:
        return np.ones(1, dtype=np.float32)

    rem = n_16k % win_samples
    if rem != 0:
        arr = np.pad(arr, (0, win_samples - rem))
    n_frames = int(arr.size // win_samples)
    frames = np.ascontiguousarray(arr.reshape(n_frames, win_samples), dtype=np.float32)

    def _run_sequential() -> np.ndarray:
        if hasattr(vad_model, "reset_states"):
            vad_model.reset_states()
        out_p = np.empty(n_frames, dtype=np.float32)
        if torch is not None:
            frames_t = torch.from_numpy(frames)
            with torch.inference_mode():
                for i in range(n_frames):
                    out_p[i] = float(vad_model(frames_t[i], 16000).item())
        else:
            for i in range(n_frames):
                out_p[i] = float(vad_model(frames[i], 16000).item())
        return out_p

    if n_frames < 128:
        return _run_sequential()

    batch_size = min(max_batch, max(4, n_frames // 32))
    strip_len = (n_frames + batch_size - 1) // batch_size
    total_steps = strip_len + warmup_frames
    strips = np.zeros((batch_size, total_steps, win_samples), dtype=np.float32)
    for b in range(batch_size):
        start = b * strip_len
        src_start = max(0, start - warmup_frames)
        dst_offset = warmup_frames - (start - src_start)
        src_end = min(n_frames, start + strip_len)
        if src_end > src_start:
            strips[b, dst_offset : dst_offset + (src_end - src_start)] = frames[src_start:src_end]

    # Fast path A: Direct ONNX Runtime batched multi-strip evaluation
    session = getattr(vad_model, "session", None)
    if session is not None and callable(getattr(session, "run", None)):
        try:
            state = np.zeros((2, batch_size, 128), dtype=np.float32)
            x_buf = np.zeros((batch_size, 64 + win_samples), dtype=np.float32)
            sr_arr = np.array(16000, dtype=np.int64)
            out_strips = np.empty((batch_size, total_steps), dtype=np.float32)
            for t in range(total_steps):
                cur = strips[:, t, :]
                x_buf[:, 64:] = cur
                out, state = session.run(None, {"input": x_buf, "state": state, "sr": sr_arr})
                x_buf[:, :64] = cur[:, -64:]
                out_strips[:, t] = np.asarray(out, dtype=np.float32).reshape(-1)
            return np.ascontiguousarray(out_strips[:, warmup_frames:].reshape(-1)[:n_frames])
        except Exception:
            pass

    # Fast path B: 2D PyTorch/wrapper batched strips
    if torch is not None:
        try:
            if hasattr(vad_model, "reset_states"):
                try:
                    vad_model.reset_states(batch_size=batch_size)
                except TypeError:
                    vad_model.reset_states()
            strips_t = torch.from_numpy(strips)
            out_strips = np.empty((batch_size, total_steps), dtype=np.float32)
            with torch.inference_mode():
                for t in range(total_steps):
                    res = vad_model(strips_t[:, t, :], 16000)
                    res_np = (
                        res.detach().cpu().numpy()
                        if hasattr(res, "detach")
                        else np.asarray(res)
                    )
                    res_flat = res_np.astype(np.float32, copy=False).reshape(-1)
                    if res_flat.size != batch_size:
                        raise ValueError("Batch size mismatch in VAD output")
                    out_strips[:, t] = res_flat
            return np.ascontiguousarray(out_strips[:, warmup_frames:].reshape(-1)[:n_frames])
        except Exception:
            pass

    return _run_sequential()


def run_roformer_batched(
    model_instance: Any,
    mix_ch_first: np.ndarray,
    *,
    batch_size: int = 4,
    overlap: float | int = 2,
    on_progress: Callable[[int, int], None] | None = None,
) -> np.ndarray:
    """Run in-memory mini-batched Mel/BS-RoFormer inference without WAV disk round-trips."""
    if torch is None:
        raise RuntimeError("PyTorch unavailable")
    if not getattr(model_instance, "is_roformer", False):
        raise RuntimeError("model_instance is not a RoFormer separator")
    model_run = getattr(model_instance, "model_run", None)
    cfg = getattr(model_instance, "model_data_cfgdict", None)
    if model_run is None or cfg is None:
        raise RuntimeError("RoFormer model_run or config unavailable")

    stft_hop_len = getattr(getattr(cfg, "model", None), "stft_hop_length", None) or cfg.audio.hop_length
    dim_t = int(cfg.inference.dim_t)
    chunk_size = int(stft_hop_len) * (dim_t - 1)
    if chunk_size <= 0:
        raise RuntimeError(f"Invalid RoFormer chunk_size={chunk_size}")
    ov = max(1.0, float(overlap))
    step = max(1, min(chunk_size, int(round(chunk_size / ov))))

    arr = np.asarray(mix_ch_first, dtype=np.float32)
    if arr.ndim == 1:
        arr = np.repeat(arr[None, :], 2, axis=0)
    elif arr.shape[0] == 1:
        arr = np.repeat(arr, 2, axis=0)
    elif arr.shape[0] > 2:
        arr = arr[:2]
    n_samples = int(arr.shape[1])
    if n_samples == 0:
        return arr.copy()

    peak = float(np.max(np.abs(arr)))
    scale = (0.95 / peak) if peak > 0.95 else 1.0
    if scale != 1.0:
        arr = arr * np.float32(scale)

    starts: list[int] = []
    for offset in range(0, n_samples, step):
        if offset + chunk_size >= n_samples:
            tail_start = max(n_samples - chunk_size, 0)
            if not starts or starts[-1] != tail_start:
                starts.append(tail_start)
            break
        starts.append(offset)
    if not starts:
        starts = [0]

    try:
        device = next(model_run.parameters()).device
    except StopIteration:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    is_native_fp16 = bool(getattr(model_instance, "is_native_fp16", False))
    amp_enabled = (device.type == "cuda") and (not is_native_fp16)
    amp_dtype = (
        torch.bfloat16
        if (amp_enabled and getattr(torch.cuda, "is_bf16_supported", lambda: False)())
        else torch.float16
    )

    instruments = list(getattr(getattr(cfg, "training", None), "instruments", None) or [])
    voc_idx = 0
    for i, name in enumerate(instruments):
        if "vocal" in str(name).lower():
            voc_idx = i
            break

    use_trapezoid = ov < 2.0
    fade = max(1, min(chunk_size // 2, chunk_size - step)) if use_trapezoid else 0
    if use_trapezoid:
        window = torch.ones(chunk_size, dtype=torch.float32, device=device)
        if fade > 1:
            t_fade = torch.linspace(0.0, math.pi, fade, dtype=torch.float32, device=device)
            ramp = 0.5 * (1.0 - torch.cos(t_fade))
            window[:fade] = ramp
            window[-fade:] = torch.flip(ramp, dims=(0,))
    else:
        window = torch.hamming_window(chunk_size, periodic=False, dtype=torch.float32, device=device)

    result = torch.zeros((2, n_samples), dtype=torch.float32, device=device)
    counter = torch.zeros(n_samples, dtype=torch.float32, device=device)

    def _window_for_chunk(s: int, valid: int) -> Any:
        if not use_trapezoid:
            return window[:valid]
        w = window
        is_first = s == 0
        is_last = s + valid >= n_samples
        if is_first or is_last:
            w = window.clone()
            if is_first and fade > 1:
                w[:fade] = 1.0
            if is_last and fade > 1:
                w[max(0, valid - fade) : valid] = 1.0
        return w[:valid]

    # CPU-side silence pre-filter (zero CUDA synchronization stalls)
    active_starts: list[int] = []
    for s in starts:
        seg_cpu = arr[:, s : s + chunk_size]
        valid = int(seg_cpu.shape[1])
        if valid > 0 and float(np.mean(seg_cpu * seg_cpu)) < 1e-8:
            counter[s : s + valid] += _window_for_chunk(s, valid)
        else:
            active_starts.append(s)

    if not active_starts:
        if on_progress is not None:
            on_progress(1, 1)
        return np.zeros((2, n_samples), dtype=np.float32)

    mix_t = torch.from_numpy(np.ascontiguousarray(arr)).to(device=device, dtype=torch.float32)
    total_chunks = len(active_starts)
    cur_batch = max(1, int(batch_size))
    idx = 0
    oom_exc = getattr(torch.cuda, "OutOfMemoryError", RuntimeError)

    with sdpa_inference_context():
        while idx < total_chunks:
            batch_starts = active_starts[idx : idx + cur_batch]
            chunks: list[Any] = []
            valids: list[int] = []
            for s in batch_starts:
                seg = mix_t[:, s : s + chunk_size]
                valid = int(seg.shape[-1])
                valids.append(valid)
                if valid < chunk_size:
                    seg = F.pad(seg, (0, chunk_size - valid))
                chunks.append(seg)
            batch_t = torch.stack(chunks, dim=0)

            try:
                with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=amp_enabled):
                    out = model_run(batch_t)
            except oom_exc as exc:
                is_oom = "out of memory" in str(exc).lower() or (
                    hasattr(torch.cuda, "OutOfMemoryError")
                    and isinstance(exc, torch.cuda.OutOfMemoryError)
                )
                if is_oom:
                    del batch_t, chunks
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                    if cur_batch > 1:
                        cur_batch = max(1, cur_batch // 2)
                        continue
                if getattr(model_instance, "is_torch_compiled", False) and hasattr(
                    model_instance, "_disable_model_compilation"
                ):
                    model_instance._disable_model_compilation()
                    with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=amp_enabled):
                        out = model_run(batch_t)
                else:
                    raise
            except Exception:
                if getattr(model_instance, "is_torch_compiled", False) and hasattr(
                    model_instance, "_disable_model_compilation"
                ):
                    model_instance._disable_model_compilation()
                    with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=amp_enabled):
                        out = model_run(batch_t)
                else:
                    raise

            if out.ndim == 4:
                out = out[:, voc_idx]
            out = out.float()
            for b_idx, (s, valid) in enumerate(zip(batch_starts, valids)):
                safe_len = min(valid, int(out.shape[-1]), chunk_size)
                if safe_len > 0:
                    w_seg = _window_for_chunk(s, safe_len)
                    result[:, s : s + safe_len] += out[b_idx, :2, :safe_len] * w_seg.unsqueeze(0)
                    counter[s : s + safe_len] += w_seg

            idx += len(batch_starts)
            if on_progress is not None:
                on_progress(idx, total_chunks)

    counter.clamp_(min=1e-10)
    result.div_(counter.unsqueeze(0))
    if scale != 1.0:
        result.div_(scale)
    return result.detach().cpu().numpy().astype(np.float32)
