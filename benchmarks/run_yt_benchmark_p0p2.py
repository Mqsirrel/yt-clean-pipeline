"""Verify P0 (320k Opus + chunked transfer) & P2 (L4 batch_size=8) live on Colab L4 GPU.

Tests:
  1. Full 13m 47s (827s) Fathom 1080p E2E (`speech_sfx`) - previously failed with HTTP 500
     at 100.23 MB FLAC; verifies Opus compression + remux + ffprobe integrity.
  2. Warm 60s Mark Rober slice (`speech_sfx` & `speech_only`) - compares Before vs After
     transfer overhead and GPU execution speed.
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

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend import downloader, media
from backend.separators.colab_gpu import ColabGPUSeparator


def _parse_balance(summary: str) -> float | None:
    m = re.search(r"balance:\s*([\d.]+)", summary or "", re.IGNORECASE)
    return float(m.group(1)) if m else None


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
    out_file = ROOT / "benchmarks" / "youtube_colab_l4_p0p2_2026-11-25.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    report: dict = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "full_video_e2e": {},
        "warm_60s_slices": [],
        "colab_usage": {},
    }

    with tempfile.TemporaryDirectory(prefix="ytclean_p0p2_") as tmp_s:
        tmp = Path(tmp_s)
        dl_cache = tmp / "dl"

        print("[p0p2] Downloading Fathom (13m47s 1080p) & Mark Rober (audio_only)...", flush=True)
        t_dl1 = time.monotonic()
        fathom_dl = asyncio.run(
            downloader.download_video(
                url="https://youtu.be/fxeF3_1JCbc",
                video_id="fxeF3_1JCbc",
                resolution="1080p",
                cache_dir=dl_cache,
            )
        )
        fathom_dl_sec = round(time.monotonic() - t_dl1, 2)

        rober_dl = asyncio.run(
            downloader.download_video(
                url="https://youtu.be/hFZFjoX2cGg",
                video_id="hFZFjoX2cGg",
                resolution="audio_only",
                cache_dir=dl_cache,
            )
        )

        t_ex = time.monotonic()
        fathom_flac = tmp / "fathom_full.flac"
        asyncio.run(media.extract_audio_flac(fathom_dl.video_path, fathom_flac, sample_rate=44100))
        extract_sec = round(time.monotonic() - t_ex, 2)
        fathom_info = asyncio.run(media.probe_media(fathom_dl.video_path))
        rober_60s_flac = _extract_slice_flac(rober_dl.video_path, tmp / "rober_60s.flac", 90, 60)

        colab = ColabGPUSeparator(
            gpu_tier="L4",
            idle_timeout_sec=600,
            use_drive_cache=True,
            session_name="ytclean_p0verify",
        )
        bal_before = None
        try:
            st_before = colab.check_status(force=True)
            bal_before = _parse_balance(st_before.usage_summary)
            report["colab_usage"]["before"] = st_before.usage_summary
            report["colab_usage"]["balance_before"] = bal_before
            if not st_before.authenticated:
                raise RuntimeError(f"Colab not authenticated: {st_before.message}")

            # 1) Full 13m 47s Fathom E2E (BandIt Plus DnR)
            print(f"[p0p2] Running FULL 13m47s Fathom E2E ({fathom_info.duration_sec:.1f}s)...", flush=True)
            t_sep = time.monotonic()
            res_full = colab.separate(
                audio_flac=fathom_flac,
                preset="speech_sfx",
                work_dir=tmp / "sep_fathom",
                keep_stems=False,
            )
            sep_wall = round(time.monotonic() - t_sep, 2)

            t_remux = time.monotonic()
            out_mp4 = asyncio.run(
                media.normalize_and_remux(
                    original_media=fathom_dl.video_path,
                    clean_audio=res_full.clean_audio,
                    output_path=tmp / "fathom_cleaned",
                    audio_only=False,
                    loudnorm=True,
                )
            )
            remux_sec = round(time.monotonic() - t_remux, 2)
            out_info = asyncio.run(media.probe_media(out_mp4))

            report["full_video_e2e"] = {
                "id": "fxeF3_1JCbc",
                "status": "done",
                "duration_sec": round(fathom_info.duration_sec, 1),
                "flac_size_mb": round(fathom_flac.stat().st_size / (1024 * 1024), 2),
                "opus_download_mb": round(res_full.clean_audio.stat().st_size / (1024 * 1024), 2),
                "download_sec": fathom_dl_sec,
                "extract_flac_sec": extract_sec,
                "colab_sep_wall_sec": sep_wall,
                "colab_gpu_exec_sec": res_full.elapsed_sec,
                "colab_transfer_sec": round(max(0.0, sep_wall - res_full.elapsed_sec), 2),
                "remux_loudnorm_sec": remux_sec,
                "total_e2e_sec": round(fathom_dl_sec + extract_sec + sep_wall + remux_sec, 2),
                "gpu_rtf": round(res_full.elapsed_sec / fathom_info.duration_sec, 3),
                "sep_wall_rtf": round(sep_wall / fathom_info.duration_sec, 3),
                "output_video_codec": out_info.video_codec,
                "output_audio_codec": out_info.audio_codec,
                "output_duration_sec": round(out_info.duration_sec, 2),
                "output_size_mb": round(out_mp4.stat().st_size / (1024 * 1024), 2),
                "model": res_full.model_used,
            }
            print("  FULL FATHOM DONE:", report["full_video_e2e"], flush=True)

            # 2) Warm 60s Mark Rober slices (speech_sfx & speech_only)
            for preset, speech_model in [
                ("speech_sfx", "vocals_mel_band_roformer.ckpt"),
                ("speech_only", "vocals_mel_band_roformer.ckpt"),
            ]:
                print(f"[p0p2] Warm 60s Mark Rober ({preset})...", flush=True)
                t0 = time.monotonic()
                res = colab.separate(
                    audio_flac=rober_60s_flac,
                    preset=preset,
                    work_dir=tmp / f"rober_{preset}",
                    speech_model=speech_model,
                    keep_stems=False,
                )
                wall = round(time.monotonic() - t0, 2)
                entry = {
                    "id": "hFZFjoX2cGg",
                    "preset": preset,
                    "duration_sec": 60,
                    "wall_sec": wall,
                    "gpu_exec_sec": res.elapsed_sec,
                    "transfer_overhead_sec": round(max(0.0, wall - res.elapsed_sec), 2),
                    "rtf_wall": round(wall / 60.0, 3),
                    "rtf_gpu": round(res.elapsed_sec / 60.0, 3),
                    "opus_clean_mb": round(res.clean_audio.stat().st_size / (1024 * 1024), 2),
                    "model": res.model_used,
                }
                report["warm_60s_slices"].append(entry)
                print("  WARM 60s DONE:", entry, flush=True)
        finally:
            print("[p0p2] Stopping Colab L4 runtime...", flush=True)
            colab.stop_session()
            st_after = colab.check_status(force=True)
            bal_after = _parse_balance(st_after.usage_summary)
            report["colab_usage"]["after"] = st_after.usage_summary
            report["colab_usage"]["balance_after"] = bal_after
            if bal_before is not None and bal_after is not None:
                report["colab_usage"]["units_spent"] = round(bal_before - bal_after, 3)
            colab.shutdown()

    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[p0p2] Saved {out_file}", flush=True)


if __name__ == "__main__":
    main()
