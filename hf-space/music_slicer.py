"""CPU Pre-GPU Music Slicing for HuggingFace ZeroGPU cost/duration optimization.

Scans decoded audio on CPU (free) before acquiring a ZeroGPU slice:
- Pure speech spans -> lossless original passthrough (0s GPU billed)
- Pure music spans (in `speech_only` mode) -> soft -52 dB comfort mute (0s GPU billed)
- Music-bearing / ambiguous spans (expanded by hangover margin) -> sent to GPU
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class MusicSliceScan:
    total_samples: int
    sample_rate: int
    total_sec: float
    music_bearing_sec: float
    separate_spans: tuple[tuple[int, int], ...]
    passthrough_spans: tuple[tuple[int, int], ...]
    mute_spans: tuple[tuple[int, int], ...]


def _classify_window(win_audio: np.ndarray, sample_rate: int, preset: str) -> str:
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


def _merge_spans(spans: Iterable[tuple[int, int]], max_gap: int) -> list[tuple[int, int]]:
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


def scan_music_slices(
    audio_ch: np.ndarray,
    sample_rate: int,
    *,
    preset: str = "speech_only",
    window_sec: float = 0.5,
    hangover_sec: float = 1.0,
    merge_gap_sec: float = 1.5,
) -> MusicSliceScan:
    """Scan [C, N] audio on CPU and partition into GPU-separate, passthrough, and mute spans."""
    n_samples = int(audio_ch.shape[-1]) if audio_ch.ndim >= 1 else 0
    total_sec = float(n_samples) / float(max(1, sample_rate))
    if n_samples <= 0 or sample_rate <= 0:
        return MusicSliceScan(0, max(1, sample_rate), 0.0, 0.0, (), (), ())

    win_len = max(256, int(round(window_sec * sample_rate)))
    hang = max(0, int(round(hangover_sec * sample_rate)))
    gap = max(0, int(round(merge_gap_sec * sample_rate)))

    labels: list[tuple[int, int, str]] = []
    for s in range(0, n_samples, win_len):
        e = min(n_samples, s + win_len)
        seg = audio_ch[:, s:e] if audio_ch.ndim == 2 else audio_ch[s:e]
        labels.append((s, e, _classify_window(seg, sample_rate, preset)))

    sep_raw = [
        (max(0, s - hang), min(n_samples, e + hang))
        for s, e, lbl in labels
        if lbl == "separate"
    ]
    sep_spans = _merge_spans(sep_raw, gap)

    # Subtract sep_spans from full [0, n_samples] range; classify uncovered windows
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
        # Clamp strictly outside any sep_span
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

    mute_spans = _merge_spans(mute_raw, 0)
    pass_spans = _merge_spans(pass_raw, 0)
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

    for (s, e), sep in zip(scan.separate_spans, separated_slices, strict=False):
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
