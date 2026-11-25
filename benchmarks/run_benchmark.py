"""Reproducible benchmark harness for YT Clean Pipeline (Local CPU vs Colab L4 GPU).

Measures:
  1. Stage-by-stage latency: ffmpeg extract, separation (cold & warm), ffmpeg -c:v copy remux
  2. Real-Time Factor (RTF = wall_sec / audio_sec) across 10s and 60s clips
  3. Peak RSS memory (MiB) for local CPU execution
  4. Objective signal metrics (music attenuation dB, target correlation/retention) on a
     controlled 3-stem synthetic mix (modulated speech formants + transient SFX + chord music)
  5. Colab L4 GPU cold vs warm speed, Google Drive cache effectiveness, and compute-unit delta

Usage:
    uv run python benchmarks/run_benchmark.py --output benchmarks/baseline.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import platform
import resource
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend import media
from backend.separators.audio_sep import AudioSeparatorBackend
from backend.separators.bandit_dnr import BanditDnrSeparator
from backend.separators.colab_gpu import ColabGPUSeparator


def make_ground_truth_mix(
    out_dir: Path, duration_sec: float, sr: int = 44100
) -> dict[str, Path]:
    """Generate a reproducible 3-stem ground-truth mix (speech-like, sfx-like, music-like) + MP4."""
    out_dir.mkdir(parents=True, exist_ok=True)
    n = int(round(duration_sec * sr))
    t = np.linspace(0.0, duration_sec, n, endpoint=False, dtype=np.float32)

    # 1) Speech-like formant-modulated bursts (fundamental ~165 Hz + formants 500/1500 Hz, 3.5 Hz syllable envelope)
    syl_env = np.clip(np.sin(2 * np.pi * 1.8 * t) + 0.3, 0.0, 1.0) * (
        0.5 + 0.5 * np.sin(2 * np.pi * 0.25 * t)
    )
    speech_mono = (
        0.22 * np.sin(2 * np.pi * 165.0 * t)
        + 0.14 * np.sin(2 * np.pi * 495.0 * t)
        + 0.08 * np.sin(2 * np.pi * 1485.0 * t)
    ) * syl_env
    speech = np.stack([speech_mono, speech_mono], axis=1).astype(np.float32)

    # 2) Percussive SFX transients (short clicks/impacts every 1.2s)
    rng = np.random.default_rng(42)
    sfx_mono = np.zeros(n, dtype=np.float32)
    step = int(1.2 * sr)
    burst_len = int(0.06 * sr)
    decay = np.exp(-np.linspace(0.0, 6.0, burst_len, dtype=np.float32))
    for start in range(int(0.4 * sr), n - burst_len, step):
        sfx_mono[start : start + burst_len] += 0.25 * rng.standard_normal(burst_len).astype(np.float32) * decay
    sfx = np.stack([sfx_mono, sfx_mono * 0.9], axis=1).astype(np.float32)

    # 3) Sustained harmonic background music (C-major triad + bass + slow vibrato)
    vib = 1.0 + 0.004 * np.sin(2 * np.pi * 5.0 * t)
    music_l = (
        0.14 * np.sin(2 * np.pi * 130.81 * t * vib)
        + 0.12 * np.sin(2 * np.pi * 261.63 * t * vib)
        + 0.10 * np.sin(2 * np.pi * 329.63 * t * vib)
        + 0.09 * np.sin(2 * np.pi * 392.00 * t * vib)
    )
    music_r = (
        0.14 * np.sin(2 * np.pi * 130.81 * t * vib + 0.3)
        + 0.12 * np.sin(2 * np.pi * 261.63 * t * vib + 0.5)
        + 0.10 * np.sin(2 * np.pi * 329.63 * t * vib + 0.2)
        + 0.09 * np.sin(2 * np.pi * 392.00 * t * vib + 0.7)
    )
    music = np.stack([music_l, music_r], axis=1).astype(np.float32)

    mix = np.clip(speech + sfx + music, -0.95, 0.95).astype(np.float32)

    paths = {
        "speech": out_dir / "gt_speech.flac",
        "sfx": out_dir / "gt_sfx.flac",
        "music": out_dir / "gt_music.flac",
        "mix_flac": out_dir / "mix.flac",
        "mix_mp4": out_dir / "mix.mp4",
    }
    sf.write(paths["speech"], speech, sr, format="FLAC", subtype="PCM_24")
    sf.write(paths["sfx"], sfx, sr, format="FLAC", subtype="PCM_24")
    sf.write(paths["music"], music, sr, format="FLAC", subtype="PCM_24")
    sf.write(paths["mix_flac"], mix, sr, format="FLAC", subtype="PCM_24")

    # Build a synthetic 720p H.264 MP4 muxed with this exact mix
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"testsrc2=duration={duration_sec}:size=1280x720:rate=30",
            "-i",
            str(paths["mix_flac"]),
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-shortest",
            str(paths["mix_mp4"]),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return paths


def compute_signal_metrics(
    est_path: Path, speech_path: Path, sfx_path: Path, music_path: Path
) -> dict[str, float]:
    """Compute RMS, target retention, and spectral music-band attenuation (dB)."""
    est, sr = sf.read(est_path, dtype="float32", always_2d=True)
    sp, _ = sf.read(speech_path, dtype="float32", always_2d=True)
    sx, _ = sf.read(sfx_path, dtype="float32", always_2d=True)
    mu, _ = sf.read(music_path, dtype="float32", always_2d=True)

    n = min(est.shape[0], sp.shape[0], sx.shape[0], mu.shape[0])
    est, sp, sx, mu = est[:n], sp[:n], sx[:n], mu[:n]
    mix = sp + sx + mu

    def _band_power(sig: np.ndarray, freq_hz: float, bw: float = 8.0) -> float:
        mono = sig.mean(axis=1)
        spec = np.abs(np.fft.rfft(mono)) ** 2
        freqs = np.fft.rfftfreq(len(mono), d=1.0 / sr)
        mask = np.abs(freqs - freq_hz) <= bw
        return float(spec[mask].sum() + 1e-12)

    # Measure attenuation at the pure music triad frequencies (130.8, 261.6, 329.6, 392.0 Hz)
    music_freqs = [130.81, 261.63, 329.63, 392.00]
    mix_music_p = sum(_band_power(mix, f) for f in music_freqs)
    est_music_p = sum(_band_power(est, f) for f in music_freqs)
    music_attenuation_db = float(10.0 * np.log10(mix_music_p / max(est_music_p, 1e-12)))

    # Measure retention at speech fundamental/formant (165, 495, 1485 Hz)
    speech_freqs = [165.0, 495.0, 1485.0]
    sp_p = sum(_band_power(sp, f) for f in speech_freqs)
    est_sp_p = sum(_band_power(est, f) for f in speech_freqs)
    speech_retention_db = float(10.0 * np.log10(max(est_sp_p, 1e-12) / max(sp_p, 1e-12)))

    rms_est = float(np.sqrt(np.mean(est**2)))
    rms_mix = float(np.sqrt(np.mean(mix**2)))
    return {
        "music_attenuation_db": round(music_attenuation_db, 2),
        "speech_retention_db": round(speech_retention_db, 2),
        "rms_ratio": round(rms_est / max(rms_mix, 1e-8), 3),
    }


def _peak_rss_mib() -> float:
    # Linux ru_maxrss is in KiB
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)


async def benchmark_ffmpeg_stages(paths: dict[str, Path], work_dir: Path, dur: float) -> dict:
    t0 = time.monotonic()
    ext_flac = work_dir / f"ext_{int(dur)}s.flac"
    await media.extract_audio_flac(paths["mix_mp4"], ext_flac, sample_rate=44100)
    extract_sec = round(time.monotonic() - t0, 3)

    t1 = time.monotonic()
    preview_m4a = work_dir / f"prev_{int(dur)}s.m4a"
    await media.prepare_browser_audio(ext_flac, preview_m4a)
    preview_sec = round(time.monotonic() - t1, 3)

    t2 = time.monotonic()
    out_mp4 = await media.normalize_and_remux(
        original_media=paths["mix_mp4"],
        clean_audio=ext_flac,
        output_path=work_dir / f"remux_{int(dur)}s",
        audio_only=False,
        loudnorm=True,
    )
    remux_loudnorm_sec = round(time.monotonic() - t2, 3)

    t3 = time.monotonic()
    await media.normalize_and_remux(
        original_media=paths["mix_mp4"],
        clean_audio=ext_flac,
        output_path=work_dir / f"remux_noln_{int(dur)}s",
        audio_only=False,
        loudnorm=False,
    )
    remux_direct_sec = round(time.monotonic() - t3, 3)

    return {
        "duration_sec": dur,
        "mp4_size_mb": round(paths["mix_mp4"].stat().st_size / (1024 * 1024), 2),
        "flac_size_mb": round(ext_flac.stat().st_size / (1024 * 1024), 2),
        "extract_flac_sec": extract_sec,
        "preview_m4a_sec": preview_sec,
        "remux_loudnorm_sec": remux_loudnorm_sec,
        "remux_direct_sec": remux_direct_sec,
        "output_mp4_size_mb": round(out_mp4.stat().st_size / (1024 * 1024), 2),
    }


def _parse_colab_balance(summary: str) -> float | None:
    import re

    m = re.search(r"balance:\s*([\d.]+)", summary, re.IGNORECASE)
    return float(m.group(1)) if m else None


def run_all(include_colab: bool = True) -> dict:
    report: dict = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "host": {
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "python": platform.python_version(),
        },
        "ffmpeg_stages": [],
        "local_cpu": [],
        "colab_l4_gpu": [],
        "colab_usage": {},
    }

    with tempfile.TemporaryDirectory(prefix="ytclean_bench_") as tmp_s:
        tmp = Path(tmp_s)
        clips: dict[int, dict[str, Path]] = {}
        for dur in (10, 60):
            print(f"[bench] Generating {dur}s synthetic ground-truth clip...", flush=True)
            clips[dur] = make_ground_truth_mix(tmp / f"clip_{dur}s", duration_sec=float(dur))
            ff_res = asyncio.run(
                benchmark_ffmpeg_stages(clips[dur], tmp / f"ff_{dur}s", dur=float(dur))
            )
            report["ffmpeg_stages"].append(ff_res)
            print(f"  ffmpeg {dur}s: {ff_res}", flush=True)

        # --- Local CPU Benchmarks (10s clip) ---
        print("[bench] Running Local CPU fast_local (Kim_Vocal_2.onnx) on 10s...", flush=True)
        audio_sep = AudioSeparatorBackend()
        t0 = time.monotonic()
        res_fast = audio_sep.separate(
            audio_flac=clips[10]["mix_flac"],
            preset="fast_local",
            work_dir=tmp / "local_fast_10s",
        )
        wall = round(time.monotonic() - t0, 2)
        metrics = compute_signal_metrics(
            res_fast.clean_audio,
            clips[10]["speech"],
            clips[10]["sfx"],
            clips[10]["music"],
        )
        row = {
            "preset": "fast_local",
            "model": res_fast.model_used,
            "duration_sec": 10,
            "wall_sec": wall,
            "rtf": round(wall / 10.0, 3),
            "peak_rss_mib": _peak_rss_mib(),
            "metrics": metrics,
        }
        report["local_cpu"].append(row)
        print(f"  local fast_local 10s: {row}", flush=True)

        print("[bench] Running Local CPU speech_sfx (BandIt Plus DnR) on 10s...", flush=True)
        bandit_sep = BanditDnrSeparator()
        t0 = time.monotonic()
        res_bandit = bandit_sep.separate(
            audio_flac=clips[10]["mix_flac"],
            preset="speech_sfx",
            work_dir=tmp / "local_bandit_10s",
        )
        wall = round(time.monotonic() - t0, 2)
        metrics = compute_signal_metrics(
            res_bandit.clean_audio,
            clips[10]["speech"],
            clips[10]["sfx"],
            clips[10]["music"],
        )
        row = {
            "preset": "speech_sfx",
            "model": res_bandit.model_used,
            "duration_sec": 10,
            "wall_sec": wall,
            "rtf": round(wall / 10.0, 3),
            "peak_rss_mib": _peak_rss_mib(),
            "metrics": metrics,
        }
        report["local_cpu"].append(row)
        print(f"  local speech_sfx 10s: {row}", flush=True)

        # --- Live Colab L4 GPU Benchmarks ---
        if include_colab:
            colab = ColabGPUSeparator(
                gpu_tier="L4",
                idle_timeout_sec=300,
                use_drive_cache=True,
                session_name="ytclean_bench",
            )
            try:
                st_before = colab.check_status(force=True)
                bal_before = _parse_colab_balance(st_before.usage_summary)
                report["colab_usage"]["before"] = st_before.usage_summary
                report["colab_usage"]["balance_before"] = bal_before

                if not st_before.authenticated:
                    print("[bench] Colab not authenticated; skipping live Colab runs.", flush=True)
                else:
                    # 1) Cold-start wake + Drive cache + BandIt Plus DnR (10s)
                    # 2) Warm BandIt Plus DnR (60s) -> measures steady-state L4 RTF!
                    # 3) Cold load Mel-Band RoFormer on same warm L4 VM (10s)
                    # 4) Warm Mel-Band RoFormer (60s) -> measures steady-state L4 RTF!
                    plan = [
                        ("speech_sfx", 10, "cold_vm_drive_cached"),
                        ("speech_sfx", 60, "warm_vram"),
                        ("speech_only", 10, "warm_vm_model_load"),
                        ("speech_only", 60, "warm_vram"),
                    ]
                    for preset, dur, phase in plan:
                        print(f"[bench] Colab L4 {preset} ({dur}s, {phase})...", flush=True)
                        stage_events: list[tuple[float, str]] = []
                        t_start = time.monotonic()

                        def _cb(pct: float, msg: str, _t0=t_start, _ev=stage_events) -> None:
                            _ev.append((round(time.monotonic() - _t0, 2), f"{pct:.0f}% {msg}"))

                        try:
                            res = colab.separate(
                                audio_flac=clips[dur]["mix_flac"],
                                preset=preset,
                                work_dir=tmp / f"colab_{preset}_{dur}s_{phase}",
                                speech_model="vocals_mel_band_roformer.ckpt",
                                progress_cb=_cb,
                            )
                            wall = round(time.monotonic() - t_start, 2)
                            metrics = compute_signal_metrics(
                                res.clean_audio,
                                clips[dur]["speech"],
                                clips[dur]["sfx"],
                                clips[dur]["music"],
                            )
                            entry = {
                                "preset": preset,
                                "phase": phase,
                                "model": res.model_used,
                                "duration_sec": dur,
                                "wall_sec": wall,
                                "gpu_exec_sec": res.elapsed_sec,
                                "overhead_sec": round(max(0.0, wall - res.elapsed_sec), 2),
                                "rtf_wall": round(wall / dur, 3),
                                "rtf_gpu": round(res.elapsed_sec / dur, 3),
                                "metrics": metrics,
                                "timeline": stage_events[-8:],
                            }
                            report["colab_l4_gpu"].append(entry)
                            print(
                                f"  DONE {preset} {dur}s ({phase}): wall={wall}s gpu={res.elapsed_sec}s "
                                f"rtf_gpu={entry['rtf_gpu']} music_atten={metrics['music_attenuation_db']}dB",
                                flush=True,
                            )
                        except Exception as exc:
                            report["colab_l4_gpu"].append(
                                {
                                    "preset": preset,
                                    "phase": phase,
                                    "duration_sec": dur,
                                    "error": str(exc),
                                }
                            )
                            print(f"  ERR {preset} {dur}s ({phase}): {exc}", flush=True)
            finally:
                print("[bench] Stopping benchmark Colab session...", flush=True)
                colab.stop_session()
                st_after = colab.check_status(force=True)
                bal_after = _parse_colab_balance(st_after.usage_summary)
                report["colab_usage"]["after"] = st_after.usage_summary
                report["colab_usage"]["balance_after"] = bal_after
                if bal_before is not None and bal_after is not None:
                    report["colab_usage"]["units_spent"] = round(bal_before - bal_after, 3)
                colab.shutdown()

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark YT Clean Pipeline")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "benchmarks" / "baseline.json",
        help="Path to write JSON benchmark report",
    )
    parser.add_argument(
        "--local-only",
        action="store_true",
        help="Skip live Colab GPU benchmarks",
    )
    args = parser.parse_args()

    result = run_all(include_colab=not args.local_only)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"[bench] Wrote benchmark results to {args.output}", flush=True)


if __name__ == "__main__":
    main()
