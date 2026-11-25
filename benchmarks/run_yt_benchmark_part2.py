"""Part 2 YouTube Colab L4 GPU benchmark using cached downloads in data/bench_cache/.

Runs:
  1. speech_only (Mel-Band RoFormer) 60s on Mustard (warm VM model load)
  2. speech_only (Mel-Band RoFormer) 60s on Mark Rober (warm VRAM steady-state)
  3. Full 13m 47s (827s) Fathom 1080p E2E with BandIt Plus DnR (speech_sfx)
Saves combined JSON to benchmarks/youtube_colab_l4_2026-11-24.json.
"""

from __future__ import annotations

import asyncio
import json
import re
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
from backend.separators.colab_gpu import ColabGPUSeparator

# Recorded from Part 1 (same 4 videos, BandIt Plus DnR 60s slices)
PART1_BANDIT_60S = [
    {
        "id": "fxeF3_1JCbc",
        "label": "Fathom — Brazil's Chernobyl",
        "profile": "Speech + quiet background music",
        "preset": "speech_sfx",
        "phase": "cold_vm_drive_cached",
        "duration_sec": 60,
        "wall_sec": 149.75,
        "gpu_exec_sec": 34.76,
        "transfer_overhead_sec": 114.99,
        "rtf_wall": 2.496,
        "rtf_gpu": 0.579,
        "model": "model_bandit_plus_dnr_sdr_11.47.chpt (NVIDIA L4)",
        "speech_rms_db": -21.98,
        "sfx_rms_db": -34.08,
        "removed_music_rms_db": -26.32,
    },
    {
        "id": "YCD1j4L7j3s",
        "label": "Mustard — This Jet Changed Everything",
        "profile": "Speech + loud background music",
        "preset": "speech_sfx",
        "phase": "warm_vram",
        "duration_sec": 60,
        "wall_sec": 113.71,
        "gpu_exec_sec": 6.63,
        "transfer_overhead_sec": 107.08,
        "rtf_wall": 1.895,
        "rtf_gpu": 0.111,
        "model": "model_bandit_plus_dnr_sdr_11.47.chpt (NVIDIA L4)",
        "speech_rms_db": -19.87,
        "sfx_rms_db": -31.83,
        "removed_music_rms_db": -20.49,
    },
    {
        "id": "pc8V5wxAXGk",
        "label": "Fern — The Biggest Nuke in History",
        "profile": "Speech + changing background music",
        "preset": "speech_sfx",
        "phase": "warm_vram",
        "duration_sec": 60,
        "wall_sec": 80.13,
        "gpu_exec_sec": 6.63,
        "transfer_overhead_sec": 73.50,
        "rtf_wall": 1.336,
        "rtf_gpu": 0.111,
        "model": "model_bandit_plus_dnr_sdr_11.47.chpt (NVIDIA L4)",
        "speech_rms_db": -19.50,
        "sfx_rms_db": -36.78,
        "removed_music_rms_db": -32.87,
    },
    {
        "id": "hFZFjoX2cGg",
        "label": "Mark Rober — Backyard Squirrel Maze 1.0",
        "profile": "Speech + music + environmental SFX",
        "preset": "speech_sfx",
        "phase": "warm_vram",
        "duration_sec": 60,
        "wall_sec": 55.93,
        "gpu_exec_sec": 6.63,
        "transfer_overhead_sec": 49.30,
        "rtf_wall": 0.932,
        "rtf_gpu": 0.111,
        "model": "model_bandit_plus_dnr_sdr_11.47.chpt (NVIDIA L4)",
        "speech_rms_db": -18.12,
        "sfx_rms_db": -36.64,
        "removed_music_rms_db": -27.94,
    },
]


def _parse_balance(summary: str) -> float | None:
    m = re.search(r"balance:\s*([\d.]+)", summary or "", re.IGNORECASE)
    return float(m.group(1)) if m else None


def _rms_db(path: Path) -> float:
    data, _ = sf.read(path, dtype="float32", always_2d=True)
    rms = float(np.sqrt(np.mean(data**2)) + 1e-12)
    return round(float(20.0 * np.log10(rms)), 2)


def _find_cached(cache_dir: Path, vid: str) -> Path:
    matches = [p for p in sorted(cache_dir.glob(f"{vid}_*")) if p.is_file() and not p.name.endswith(".part")]
    if not matches:
        raise FileNotFoundError(f"Missing cached file for {vid} in {cache_dir}")
    return matches[0]


def _extract_slice_flac(src: Path, dst: Path, start_sec: int, dur_sec: int = 60) -> Path:
    subprocess.run(
        [
            "ffmpeg", "-y", "-ss", str(start_sec), "-t", str(dur_sec),
            "-i", str(src), "-vn", "-ac", "2", "-ar", "44100",
            "-sample_fmt", "s32", "-c:a", "flac", str(dst),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return dst


def main() -> None:
    cache_dir = ROOT / "data" / "bench_cache"
    out_file = ROOT / "benchmarks" / "youtube_colab_l4_2026-11-24.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)

    fathom_mp4 = _find_cached(cache_dir, "fxeF3_1JCbc")
    mustard_aud = _find_cached(cache_dir, "YCD1j4L7j3s")
    rober_aud = _find_cached(cache_dir, "hFZFjoX2cGg")

    results: dict = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "part1_bandit_60s": PART1_BANDIT_60S,
        "roformer_60s": [],
        "full_video_e2e": {},
        "colab_usage": {},
    }

    with tempfile.TemporaryDirectory(prefix="ytclean_ytp2_") as tmp_s:
        tmp = Path(tmp_s)
        mustard_slice = _extract_slice_flac(mustard_aud, tmp / "mustard_60s.flac", 90)
        rober_slice = _extract_slice_flac(rober_aud, tmp / "rober_60s.flac", 90)

        t_ex = time.monotonic()
        fathom_full_flac = await_flac = tmp / "fathom_full.flac"
        asyncio.run(media.extract_audio_flac(fathom_mp4, fathom_full_flac, sample_rate=44100))
        extract_full_sec = round(time.monotonic() - t_ex, 2)
        fathom_info = asyncio.run(media.probe_media(fathom_mp4))
        full_flac_mb = round(fathom_full_flac.stat().st_size / (1024 * 1024), 2)
        mp4_mb = round(fathom_mp4.stat().st_size / (1024 * 1024), 2)
        print(f"[p2] Fathom full: {fathom_info.duration_sec:.1f}s | mp4={mp4_mb}MB | flac={full_flac_mb}MB | extract={extract_full_sec}s", flush=True)

        colab = ColabGPUSeparator(
            gpu_tier="L4",
            idle_timeout_sec=600,
            use_drive_cache=True,
            session_name="ytclean_ytbench2",
        )
        bal_before = None
        try:
            st_before = colab.check_status(force=True)
            bal_before = _parse_balance(st_before.usage_summary)
            results["colab_usage"]["before"] = st_before.usage_summary
            results["colab_usage"]["balance_before"] = bal_before
            if not st_before.authenticated:
                raise RuntimeError(f"Colab not authenticated: {st_before.message}")

            # 1 & 2) Mel-Band RoFormer 60s (Mustard + Mark Rober)
            for idx, (vid, label, sl_path, phase) in enumerate([
                ("YCD1j4L7j3s", "Mustard — This Jet Changed Everything", mustard_slice, "cold_vm_drive_cached"),
                ("hFZFjoX2cGg", "Mark Rober — Backyard Squirrel Maze 1.0", rober_slice, "warm_vram"),
            ]):
                print(f"[p2] L4 speech_only 60s ({phase}): {label}...", flush=True)
                t0 = time.monotonic()
                res = colab.separate(
                    audio_flac=sl_path,
                    preset="speech_only",
                    work_dir=tmp / f"vox_{vid}",
                    speech_model="vocals_mel_band_roformer.ckpt",
                    keep_stems=True,
                )
                wall = round(time.monotonic() - t0, 2)
                row = {
                    "id": vid,
                    "label": label,
                    "preset": "speech_only",
                    "phase": phase,
                    "duration_sec": 60,
                    "flac_mb": round(sl_path.stat().st_size / (1024 * 1024), 2),
                    "wall_sec": wall,
                    "gpu_exec_sec": res.elapsed_sec,
                    "transfer_overhead_sec": round(max(0.0, wall - res.elapsed_sec), 2),
                    "rtf_wall": round(wall / 60.0, 3),
                    "rtf_gpu": round(res.elapsed_sec / 60.0, 3),
                    "model": res.model_used,
                    "orig_rms_db": _rms_db(sl_path),
                    "clean_rms_db": _rms_db(res.clean_audio),
                    "removed_music_rms_db": _rms_db(res.stems["music"]) if "music" in res.stems else None,
                }
                results["roformer_60s"].append(row)
                print(
                    f"  DONE speech_only {vid}: wall={wall}s gpu={res.elapsed_sec}s "
                    f"rtf_gpu={row['rtf_gpu']} clean={row['clean_rms_db']}dBFS removed={row['removed_music_rms_db']}dBFS",
                    flush=True,
                )

            # 3) Full 13m 47s Fathom E2E (BandIt Plus DnR)
            print(f"[p2] FULL VIDEO E2E ({fathom_info.duration_sec:.0f}s, {full_flac_mb}MB FLAC)...", flush=True)
            t_sep = time.monotonic()
            try:
                res_full = colab.separate(
                    audio_flac=fathom_full_flac,
                    preset="speech_sfx",
                    work_dir=tmp / "full_fathom",
                    keep_stems=False,
                )
                sep_wall = round(time.monotonic() - t_sep, 2)
                t_remux = time.monotonic()
                out_mp4 = asyncio.run(
                    media.normalize_and_remux(
                        original_media=fathom_mp4,
                        clean_audio=res_full.clean_audio,
                        output_path=tmp / "fathom_cleaned",
                        audio_only=False,
                        loudnorm=True,
                    )
                )
                remux_sec = round(time.monotonic() - t_remux, 2)
                out_info = asyncio.run(media.probe_media(out_mp4))
                results["full_video_e2e"] = {
                    "id": "fxeF3_1JCbc",
                    "label": "Fathom — Brazil's Chernobyl",
                    "status": "done",
                    "duration_sec": round(fathom_info.duration_sec, 1),
                    "video_size_mb": mp4_mb,
                    "flac_size_mb": full_flac_mb,
                    "extract_flac_sec": extract_full_sec,
                    "colab_sep_wall_sec": sep_wall,
                    "colab_gpu_exec_sec": res_full.elapsed_sec,
                    "colab_transfer_sec": round(max(0.0, sep_wall - res_full.elapsed_sec), 2),
                    "remux_loudnorm_sec": remux_sec,
                    "gpu_rtf": round(res_full.elapsed_sec / fathom_info.duration_sec, 3),
                    "sep_wall_rtf": round(sep_wall / fathom_info.duration_sec, 3),
                    "output_codec_video": out_info.video_codec,
                    "output_codec_audio": out_info.audio_codec,
                    "output_size_mb": round(out_mp4.stat().st_size / (1024 * 1024), 2),
                    "model": res_full.model_used,
                }
                print(f"  FULL E2E DONE: {results['full_video_e2e']}", flush=True)
            except Exception as exc:
                results["full_video_e2e"] = {
                    "id": "fxeF3_1JCbc",
                    "status": "error",
                    "flac_size_mb": full_flac_mb,
                    "elapsed_before_error_sec": round(time.monotonic() - t_sep, 2),
                    "error": str(exc),
                }
                print(f"  FULL E2E ERR: {exc}", flush=True)
        finally:
            print("[p2] Stopping Colab L4 runtime...", flush=True)
            colab.stop_session()
            st_after = colab.check_status(force=True)
            bal_after = _parse_balance(st_after.usage_summary)
            results["colab_usage"]["after"] = st_after.usage_summary
            results["colab_usage"]["balance_after"] = bal_after
            if bal_before is not None and bal_after is not None:
                results["colab_usage"]["units_spent"] = round(bal_before - bal_after, 3)
            colab.shutdown()

    out_file.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[p2] Saved {out_file}", flush=True)


if __name__ == "__main__":
    main()
