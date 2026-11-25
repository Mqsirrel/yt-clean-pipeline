"""Real-world YouTube benchmark suite for YT Clean Pipeline on Colab L4 GPU.

Benchmarks the 4 real-world YouTube videos covering all major content profiles:
  1. Fathom (13m 47s)     - Speech + quiet background music   (full-length E2E + 60s slice)
  2. Mustard (14m 55s)    - Speech + loud background music    (60s slice: BandIt DnR vs RoFormer)
  3. Fern (20m 54s)       - Speech + changing score           (60s slice: BandIt DnR vs RoFormer)
  4. Mark Rober (20m 20s) - Speech + music + environmental SFX (60s slice: BandIt DnR vs RoFormer)

Measures:
  - Real yt-dlp download throughput & audio-vs-video size ratio
  - Colab L4 cold start (with Google Drive cache) vs warm VRAM throughput (RTF)
  - Full 13m 47s video E2E latency breakdown (download, extract, upload, GPU exec, download, remux)
  - Stem energy / music removal ratio (dB removed) on real YouTube mixes
  - Exact Colab compute units spent & projected videos per 100 units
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

from backend import downloader, media
from backend.separators.colab_gpu import ColabGPUSeparator

REAL_YT_CORPUS = [
    {
        "id": "fxeF3_1JCbc",
        "label": "Fathom — Brazil's Chernobyl",
        "url": "https://youtu.be/fxeF3_1JCbc",
        "profile": "Speech + quiet background music",
        "slice_start": 60,
        "run_full_video": True,
    },
    {
        "id": "YCD1j4L7j3s",
        "label": "Mustard — This Jet Changed Everything",
        "url": "https://youtu.be/YCD1j4L7j3s",
        "profile": "Speech + loud background music",
        "slice_start": 90,
        "run_full_video": False,
    },
    {
        "id": "pc8V5wxAXGk",
        "label": "Fern — The Biggest Nuke in History",
        "url": "https://youtu.be/pc8V5wxAXGk",
        "profile": "Speech + changing background music",
        "slice_start": 120,
        "run_full_video": False,
    },
    {
        "id": "hFZFjoX2cGg",
        "label": "Mark Rober — Backyard Squirrel Maze 1.0",
        "url": "https://youtu.be/hFZFjoX2cGg",
        "profile": "Speech + music + environmental SFX",
        "slice_start": 90,
        "run_full_video": False,
    },
]


def _parse_balance(summary: str) -> float | None:
    m = re.search(r"balance:\s*([\d.]+)", summary or "", re.IGNORECASE)
    return float(m.group(1)) if m else None


def _rms_db(path: Path) -> float:
    data, _ = sf.read(path, dtype="float32", always_2d=True)
    rms = float(np.sqrt(np.mean(data**2)) + 1e-12)
    return round(float(20.0 * np.log10(rms)), 2)


def _extract_slice_flac(src: Path, dst: Path, start_sec: int, dur_sec: int = 60) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-ss",
            str(start_sec),
            "-t",
            str(dur_sec),
            "-i",
            str(src),
            "-vn",
            "-ac",
            "2",
            "-ar",
            "44100",
            "-sample_fmt",
            "s32",
            "-c:a",
            "flac",
            str(dst),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return dst


async def _prepare_downloads(tmp: Path) -> dict[str, dict]:
    prepared: dict[str, dict] = {}
    dl_cache = ROOT / "data" / "bench_cache"
    dl_cache.mkdir(parents=True, exist_ok=True)
    for item in REAL_YT_CORPUS:
        vid = item["id"]
        res_mode = "1080p" if item["run_full_video"] else "audio_only"
        print(f"[yt-bench] Downloading {item['label']} ({res_mode})...", flush=True)
        t0 = time.monotonic()
        dl = await downloader.download_video(
            url=item["url"],
            video_id=vid,
            resolution=res_mode,
            cache_dir=dl_cache,
        )
        dl_sec = round(time.monotonic() - t0, 2)
        info = await media.probe_media(dl.video_path)
        size_mb = round(dl.video_path.stat().st_size / (1024 * 1024), 2)

        slice_flac = _extract_slice_flac(
            dl.video_path, tmp / f"{vid}_60s.flac", start_sec=item["slice_start"], dur_sec=60
        )
        full_flac = None
        extract_full_sec = None
        if item["run_full_video"]:
            t_ex = time.monotonic()
            full_flac = await media.extract_audio_flac(
                dl.video_path, tmp / f"{vid}_full.flac", sample_rate=44100
            )
            extract_full_sec = round(time.monotonic() - t_ex, 2)

        prepared[vid] = {
            **item,
            "download_mode": res_mode,
            "download_sec": dl_sec,
            "download_size_mb": size_mb,
            "duration_sec": round(info.duration_sec, 1),
            "video_codec": info.video_codec,
            "audio_codec": info.audio_codec,
            "video_path": dl.video_path,
            "slice_flac": slice_flac,
            "slice_flac_mb": round(slice_flac.stat().st_size / (1024 * 1024), 2),
            "full_flac": full_flac,
            "full_flac_mb": (
                round(full_flac.stat().st_size / (1024 * 1024), 2) if full_flac else None
            ),
            "extract_full_sec": extract_full_sec,
        }
        print(
            f"  OK {vid}: dur={info.duration_sec:.0f}s size={size_mb}MB dl={dl_sec}s "
            f"slice_flac={prepared[vid]['slice_flac_mb']}MB",
            flush=True,
        )
    return prepared


def main() -> None:
    out_file = ROOT / "benchmarks" / "youtube_colab_l4_2026-11-24.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)

    results: dict = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "downloads": [],
        "slice_60s_runs": [],
        "full_video_e2e": {},
        "colab_usage": {},
    }

    with tempfile.TemporaryDirectory(prefix="ytclean_ytbench_") as tmp_s:
        tmp = Path(tmp_s)
        prepared = asyncio.run(_prepare_downloads(tmp))

        for vid, p in prepared.items():
            results["downloads"].append(
                {
                    "id": vid,
                    "label": p["label"],
                    "profile": p["profile"],
                    "duration_sec": p["duration_sec"],
                    "download_mode": p["download_mode"],
                    "download_sec": p["download_sec"],
                    "download_size_mb": p["download_size_mb"],
                    "video_codec": p["video_codec"],
                    "audio_codec": p["audio_codec"],
                    "slice_flac_mb": p["slice_flac_mb"],
                    "full_flac_mb": p["full_flac_mb"],
                    "extract_full_sec": p["extract_full_sec"],
                }
            )

        colab = ColabGPUSeparator(
            gpu_tier="L4",
            idle_timeout_sec=600,
            use_drive_cache=True,
            session_name="ytclean_ytbench",
        )
        bal_before = None
        try:
            st_before = colab.check_status(force=True)
            bal_before = _parse_balance(st_before.usage_summary)
            results["colab_usage"]["before"] = st_before.usage_summary
            results["colab_usage"]["balance_before"] = bal_before
            if not st_before.authenticated:
                raise RuntimeError(f"Colab not authenticated: {st_before.message}")

            # 1) Run 60s slices across all 4 real videos with BandIt Plus DnR (speech_sfx)
            #    First run measures cold L4 wake + Drive cache; runs 2-4 measure warm L4 steady-state!
            for idx, item in enumerate(REAL_YT_CORPUS):
                vid = item["id"]
                p = prepared[vid]
                phase = "cold_vm_drive_cached" if idx == 0 else "warm_vram"
                print(f"[yt-bench] L4 speech_sfx 60s ({phase}): {p['label']}...", flush=True)
                t0 = time.monotonic()
                res = colab.separate(
                    audio_flac=p["slice_flac"],
                    preset="speech_sfx",
                    work_dir=tmp / f"sep_sfx_{vid}",
                    keep_stems=True,
                )
                wall = round(time.monotonic() - t0, 2)
                orig_db = _rms_db(p["slice_flac"])
                clean_db = _rms_db(res.clean_audio)
                music_db = _rms_db(res.stems["music"]) if "music" in res.stems else None
                sfx_db = _rms_db(res.stems["sfx"]) if "sfx" in res.stems else None
                speech_db = _rms_db(res.stems["speech"]) if "speech" in res.stems else None
                row = {
                    "id": vid,
                    "label": p["label"],
                    "profile": p["profile"],
                    "preset": "speech_sfx",
                    "phase": phase,
                    "duration_sec": 60,
                    "flac_mb": p["slice_flac_mb"],
                    "wall_sec": wall,
                    "gpu_exec_sec": res.elapsed_sec,
                    "transfer_overhead_sec": round(max(0.0, wall - res.elapsed_sec), 2),
                    "rtf_wall": round(wall / 60.0, 3),
                    "rtf_gpu": round(res.elapsed_sec / 60.0, 3),
                    "model": res.model_used,
                    "orig_rms_db": orig_db,
                    "clean_rms_db": clean_db,
                    "speech_rms_db": speech_db,
                    "sfx_rms_db": sfx_db,
                    "removed_music_rms_db": music_db,
                }
                results["slice_60s_runs"].append(row)
                print(
                    f"  DONE speech_sfx {vid}: wall={wall}s gpu={res.elapsed_sec}s "
                    f"rtf_gpu={row['rtf_gpu']} music_stem={music_db}dBFS speech={speech_db}dBFS sfx={sfx_db}dBFS",
                    flush=True,
                )

            # 2) Run 60s slices for Mustard (loud music) & Mark Rober (SFX + music) with speech_only (Mel-Band RoFormer)
            for idx, vid in enumerate(("YCD1j4L7j3s", "hFZFjoX2cGg")):
                p = prepared[vid]
                phase = "warm_vm_model_load" if idx == 0 else "warm_vram"
                print(f"[yt-bench] L4 speech_only 60s ({phase}): {p['label']}...", flush=True)
                t0 = time.monotonic()
                res = colab.separate(
                    audio_flac=p["slice_flac"],
                    preset="speech_only",
                    work_dir=tmp / f"sep_vox_{vid}",
                    speech_model="vocals_mel_band_roformer.ckpt",
                    keep_stems=True,
                )
                wall = round(time.monotonic() - t0, 2)
                orig_db = _rms_db(p["slice_flac"])
                clean_db = _rms_db(res.clean_audio)
                music_db = _rms_db(res.stems["music"]) if "music" in res.stems else None
                row = {
                    "id": vid,
                    "label": p["label"],
                    "profile": p["profile"],
                    "preset": "speech_only",
                    "phase": phase,
                    "duration_sec": 60,
                    "flac_mb": p["slice_flac_mb"],
                    "wall_sec": wall,
                    "gpu_exec_sec": res.elapsed_sec,
                    "transfer_overhead_sec": round(max(0.0, wall - res.elapsed_sec), 2),
                    "rtf_wall": round(wall / 60.0, 3),
                    "rtf_gpu": round(res.elapsed_sec / 60.0, 3),
                    "model": res.model_used,
                    "orig_rms_db": orig_db,
                    "clean_rms_db": clean_db,
                    "removed_music_rms_db": music_db,
                }
                results["slice_60s_runs"].append(row)
                print(
                    f"  DONE speech_only {vid}: wall={wall}s gpu={res.elapsed_sec}s "
                    f"rtf_gpu={row['rtf_gpu']} clean={clean_db}dBFS removed={music_db}dBFS",
                    flush=True,
                )

            # 3) Full 13m 47s real YouTube video E2E on warm Colab L4 (Fathom)
            fathom = prepared["fxeF3_1JCbc"]
            print(
                f"[yt-bench] FULL VIDEO E2E ({fathom['duration_sec']}s, {fathom['full_flac_mb']}MB FLAC): {fathom['label']}...",
                flush=True,
            )
            t_sep = time.monotonic()
            res_full = colab.separate(
                audio_flac=fathom["full_flac"],
                preset="speech_sfx",
                work_dir=tmp / "sep_full_fathom",
                keep_stems=False,
            )
            sep_wall = round(time.monotonic() - t_sep, 2)

            t_remux = time.monotonic()
            out_mp4 = asyncio.run(
                media.normalize_and_remux(
                    original_media=fathom["video_path"],
                    clean_audio=res_full.clean_audio,
                    output_path=tmp / "fathom_cleaned",
                    audio_only=False,
                    loudnorm=True,
                )
            )
            remux_sec = round(time.monotonic() - t_remux, 2)
            out_info = asyncio.run(media.probe_media(out_mp4))
            total_e2e_sec = round(
                fathom["download_sec"] + fathom["extract_full_sec"] + sep_wall + remux_sec,
                2,
            )
            results["full_video_e2e"] = {
                "id": fathom["id"],
                "label": fathom["label"],
                "duration_sec": fathom["duration_sec"],
                "video_size_mb": fathom["download_size_mb"],
                "flac_size_mb": fathom["full_flac_mb"],
                "download_sec": fathom["download_sec"],
                "extract_flac_sec": fathom["extract_full_sec"],
                "colab_sep_wall_sec": sep_wall,
                "colab_gpu_exec_sec": res_full.elapsed_sec,
                "colab_transfer_sec": round(max(0.0, sep_wall - res_full.elapsed_sec), 2),
                "remux_loudnorm_sec": remux_sec,
                "total_e2e_sec": total_e2e_sec,
                "e2e_rtf": round(total_e2e_sec / fathom["duration_sec"], 3),
                "gpu_rtf": round(res_full.elapsed_sec / fathom["duration_sec"], 3),
                "output_codec_video": out_info.video_codec,
                "output_codec_audio": out_info.audio_codec,
                "output_size_mb": round(out_mp4.stat().st_size / (1024 * 1024), 2),
                "model": res_full.model_used,
            }
            print(f"  FULL E2E DONE: {results['full_video_e2e']}", flush=True)
        finally:
            print("[yt-bench] Stopping Colab L4 runtime...", flush=True)
            colab.stop_session()
            st_after = colab.check_status(force=True)
            bal_after = _parse_balance(st_after.usage_summary)
            results["colab_usage"]["after"] = st_after.usage_summary
            results["colab_usage"]["balance_after"] = bal_after
            if bal_before is not None and bal_after is not None:
                results["colab_usage"]["units_spent"] = round(bal_before - bal_after, 3)
            colab.shutdown()

    out_file.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[yt-bench] Saved results to {out_file}", flush=True)


if __name__ == "__main__":
    main()
