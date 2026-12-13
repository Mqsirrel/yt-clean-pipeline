"""Extended Objective Separation & Music Activity Benchmark Suite (Project HYPERCLEAN v3.0).

Evaluates local separation candidates across 5 buckets:
1. musdb: MUSDB18 singing vocals (10 tracks)
2. speech_0db / speech_6db / speech_minus6db: clean speech mixed with MUSDB accompaniment
3. speech_quiet_bed: clean speech + -15 dB subtle background music (MAD regression trap)
4. pure_speech: music-free speech (MAD passthrough rate & preservation check)
5. dnr_3stem: synthetic dialogue + percussive/ambient SFX + music mixes (speech_sfx evaluation)

Run via:
  uv run --no-sync --with musdb --with fast_bss_eval --with soundfile --with datasets python pwa/scripts/eval-suite-v3.py --quick
"""

from __future__ import annotations

import argparse
import datetime as dt
import gc
import importlib.util
import io
import json
import math
import os
import pickle
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

import datasets
import musdb
import numpy as np
import onnxruntime as ort
from scipy.signal import resample_poly
import soundfile as sf

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import eval_v3_runners as v3r  # noqa: E402
from eval_regression import check_baseline_regression  # noqa: E402

PWA_DIR = SCRIPTS_DIR.parent
REPO_ROOT = PWA_DIR.parent
EVAL_DIR = REPO_ROOT / "data" / "eval"
TARGET_SR = 44100


class _DiskCache(dict[str, tuple]):
    """Resumable per-clip STFT raw prediction cache stored atomically on disk."""

    def __init__(self, cache_dir: Path) -> None:
        super().__init__()
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        safe = re.sub(r"[^A-Za-z0-9._-]+", "_", key)
        return self.cache_dir / f"{safe}.pkl"

    def get(self, key: str, default: Any = None) -> Any:
        if key in self:
            return super().get(key)
        p = self._path(key)
        if p.is_file():
            with p.open("rb") as f:
                val = pickle.load(f)
            super().__setitem__(key, val)
            return val
        return default

    def __setitem__(self, key: str, value: tuple) -> None:
        super().__setitem__(key, value)
        p = self._path(key)
        if not p.is_file():
            tmp = self.cache_dir / f".tmp_{os.getpid()}_{p.name}"
            with tmp.open("wb") as f:
                pickle.dump(value, f, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(tmp, p)


def _load_eval_base():
    spec = importlib.util.spec_from_file_location(
        "eval_separation", SCRIPTS_DIR / "eval-separation.py"
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _synthesize_sfx(length: int, sr: int, rng: np.random.Generator) -> np.ndarray:
    """Create realistic percussive/ambient SFX transients (clicks, footsteps, whoosh)."""
    sfx = np.zeros((2, length), dtype=np.float32)
    num_events = max(2, int(length / (sr * 1.4)))
    for _ in range(num_events):
        pos = int(rng.integers(0, max(1, length - int(0.3 * sr))))
        dur = int(rng.uniform(0.06, 0.25) * sr)
        end = min(length, pos + dur)
        seg_len = end - pos
        if seg_len <= 8:
            continue
        t = np.arange(seg_len, dtype=np.float32) / sr
        env = np.exp(-t * rng.uniform(12.0, 35.0)).astype(np.float32)
        noise = rng.standard_normal(seg_len).astype(np.float32)
        # Band-pass shaped burst (200-4000 Hz feel)
        tone = np.sin(2.0 * np.pi * rng.uniform(180.0, 900.0) * t).astype(np.float32)
        burst = (0.65 * noise + 0.35 * tone) * env * 0.25
        pan = float(rng.uniform(0.25, 0.75))
        sfx[0, pos:end] += burst * pan
        sfx[1, pos:end] += burst * (1.0 - pan)
    return sfx


def build_v3_datasets(mdb_tracks: list, quick: bool = False) -> dict[str, list[dict[str, Any]]]:
    """Build all 5 evaluation buckets with deterministic synthetic + real MUSDB/LibriSpeech mixes."""
    n_musdb = 4 if quick else 10
    n_speech = 4 if quick else 10
    print(f"[eval-v3] Building datasets (quick={quick}, musdb={n_musdb}, speech={n_speech})...", flush=True)

    ds = datasets.load_dataset("hf-internal-testing/librispeech_asr_dummy", "clean", split="validation")
    ds_raw = ds.cast_column("audio", datasets.Audio(decode=False))

    musdb_clips: list[dict[str, Any]] = []
    acc_pool: list[np.ndarray] = []
    for idx in range(min(n_musdb, len(mdb_tracks))):
        tr = mdb_tracks[idx]
        mix = tr.audio.astype(np.float32).T
        voc = tr.targets["vocals"].audio.astype(np.float32).T
        acc = (mix - voc).astype(np.float32)
        acc_pool.append(acc)
        if float(np.sum(voc**2)) > 1e-4:
            musdb_clips.append({
                "id": f"musdb_{idx}",
                "mix": mix,
                "speech": voc,
                "music": acc,
                "dur": mix.shape[1] / TARGET_SR,
            })

    speech_0db: list[dict[str, Any]] = []
    speech_6db: list[dict[str, Any]] = []
    speech_minus6db: list[dict[str, Any]] = []
    speech_quiet_bed: list[dict[str, Any]] = []
    pure_speech: list[dict[str, Any]] = []
    dnr_3stem: list[dict[str, Any]] = []

    rng = np.random.default_rng(202612)
    used = 0
    for row_idx in range(len(ds_raw)):
        if used >= n_speech:
            break
        row = ds_raw[row_idx]
        wav, sr = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
        if wav.ndim > 1:
            wav = np.mean(wav, axis=1)
        if sr != TARGET_SR:
            g = math.gcd(sr, TARGET_SR)
            wav = resample_poly(wav, TARGET_SR // g, sr // g).astype(np.float32)
        if len(wav) < int(2.2 * TARGET_SR):
            continue

        acc = acc_pool[used % len(acc_pool)]
        n_samp = min(len(wav), acc.shape[1])
        sp_stereo = np.stack([wav[:n_samp], wav[:n_samp]], axis=0).astype(np.float32)
        bg = acc[:, :n_samp].astype(np.float32)

        sp_rms = float(np.sqrt(np.mean(sp_stereo**2))) + 1e-8
        bg_rms = float(np.sqrt(np.mean(bg**2))) + 1e-8
        if bg_rms < 1e-5:
            continue

        sp_norm = sp_stereo * (0.08 / sp_rms)
        pure_speech.append({
            "id": f"pure_speech_{used}",
            "mix": sp_norm.astype(np.float32),
            "speech": sp_norm.astype(np.float32),
            "music": np.zeros_like(sp_norm),
            "dur": n_samp / TARGET_SR,
        })

        for ratio_db, bucket in (
            (-6.0, speech_minus6db),
            (0.0, speech_0db),
            (6.0, speech_6db),
            (-15.0, speech_quiet_bed),
        ):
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
            bucket.append({
                "id": f"libri_{used}_{int(ratio_db)}db",
                "mix": mix.astype(np.float32),
                "speech": sp_ref.astype(np.float32),
                "music": bg_ref.astype(np.float32),
                "dur": n_samp / TARGET_SR,
            })

        sfx = _synthesize_sfx(n_samp, TARGET_SR, rng)
        sfx_rms = float(np.sqrt(np.mean(sfx**2))) + 1e-8
        sfx_scaled = sfx * (0.045 / sfx_rms)
        bg_dnr = bg * (0.08 / bg_rms)
        dnr_mix = sp_norm + sfx_scaled + bg_dnr
        dnr_target = sp_norm + sfx_scaled
        peak = float(np.abs(dnr_mix).max())
        if peak > 0.95:
            scale = 0.95 / peak
            dnr_mix *= scale
            dnr_target *= scale
            bg_dnr *= scale
        dnr_3stem.append({
            "id": f"dnr_{used}",
            "mix": dnr_mix.astype(np.float32),
            "speech": dnr_target.astype(np.float32),
            "music": bg_dnr.astype(np.float32),
            "dur": n_samp / TARGET_SR,
        })
        used += 1

    sets = {
        "musdb": musdb_clips,
        "speech_minus6db": speech_minus6db,
        "speech_0db": speech_0db,
        "speech_6db": speech_6db,
        "speech_quiet_bed": speech_quiet_bed,
        "pure_speech": pure_speech,
        "dnr_3stem": dnr_3stem,
    }
    print("[eval-v3] Dataset counts:", {k: len(v) for k, v in sets.items()}, flush=True)
    return sets


def eval_candidate_v3(
    base,
    name: str,
    sets: dict[str, list[dict[str, Any]]],
    fn: Callable[[dict[str, Any]], np.ndarray],
    *,
    bucket_filter: set[str] | None = None,
    baseline_sir_by_set: dict[str, float] | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    scores_by_set: dict[str, list[dict[str, float]]] = {}
    total_dur = 0.0

    for set_name, clips in sets.items():
        if bucket_filter and set_name not in bucket_filter:
            continue
        rows: list[dict[str, float]] = []
        for clip in clips:
            est = fn(clip)
            total_dur += clip["dur"]
            if set_name == "pure_speech":
                si = base.compute_si_sdr(clip["speech"], est)
                rows.append({"sdr": si, "sir": float("nan"), "sar": si, "si_sdr": si})
            else:
                rows.append(base.score_clip(clip["mix"], clip["speech"], clip["music"], est))
        scores_by_set[set_name] = rows

    elapsed = time.perf_counter() - t0
    rtf = round(elapsed / max(1e-6, total_dur), 3)
    summary: dict[str, Any] = {k: base.summarize_scores(v) for k, v in scores_by_set.items()}
    if all(k in scores_by_set for k in ("speech_minus6db", "speech_0db", "speech_6db")):
        summary["speech_all"] = base.summarize_scores(
            scores_by_set["speech_minus6db"]
            + scores_by_set["speech_0db"]
            + scores_by_set["speech_6db"]
        )
    if baseline_sir_by_set:
        bleed_x: dict[str, float] = {}
        for k, ref_sir in baseline_sir_by_set.items():
            cur_sir = summary.get(k, {}).get("sir")
            if isinstance(cur_sir, (int, float)) and math.isfinite(cur_sir) and math.isfinite(ref_sir):
                bleed_x[k] = round(10.0 ** ((cur_sir - ref_sir) / 10.0), 2)
        summary["bleed_reduction_x"] = bleed_x

    summary["elapsed_sec"] = round(elapsed, 2)
    summary["audio_sec"] = round(total_dur, 2)
    summary["cpu_rtf"] = rtf

    sa = summary.get("speech_all", {})
    qb = summary.get("speech_quiet_bed", {})
    print(
        f"[eval-v3] {name:24s} | rtf={rtf:.3f} | "
        f"speech_all SDR={sa.get('sdr','-')} SIR={sa.get('sir','-')} | "
        f"quiet_bed SIR={qb.get('sir','-')} | pure_speech SI-SDR={summary.get('pure_speech',{}).get('si_sdr','-')}",
        flush=True,
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Project HYPERCLEAN v3 objective separation benchmark")
    parser.add_argument("--models", default="spleeter,mdx,kim", help="Comma-separated candidate IDs")
    parser.add_argument("--buckets", default="", help="Optional comma-separated bucket filter")
    parser.add_argument("--quick", action="store_true", help="Run 4 clips/set for rapid iteration")
    parser.add_argument("--gtcrn-wet", type=float, default=0.48, help="GTCRN wet blend [0..1]")
    parser.add_argument("--merge", action="store_true", help="Merge into existing daily JSON report")
    parser.add_argument("--baseline", default="", help="Optional baseline v3_eval JSON to check for SDR regressions")
    parser.add_argument("--max-sdr-drop", type=float, default=0.5, help="Max allowed SDR drop in dB vs baseline")
    args = parser.parse_args()

    wanted = {m.strip().lower() for m in args.models.split(",") if m.strip()}
    bfilter = {b.strip() for b in args.buckets.split(",") if b.strip()} or None
    base = _load_eval_base()

    mdb_root = EVAL_DIR / "musdb"
    mdb = musdb.DB(root=str(mdb_root), download=not mdb_root.exists(), subsets="test")
    sets = build_v3_datasets(mdb.tracks, quick=args.quick)
    date_str = dt.datetime.now().strftime("%Y-%m-%d")
    out_json = REPO_ROOT / "benchmarks" / f"v3_eval_{date_str}.json"
    results: dict[str, Any] = {}
    if args.merge and out_json.is_file():
        results.update(json.loads(out_json.read_text(encoding="utf-8")).get("results", {}))

    manifest_path = PWA_DIR / "models.manifest.json"
    manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))

    with tempfile.TemporaryDirectory(prefix="eval_v3_") as td_str:
        td = Path(td_str)
        baseline_sir: dict[str, float] | None = (
            {
                k: v.get("sir", float("nan"))
                for k, v in results["mdx9703_baseline"].items()
                if isinstance(v, dict)
            }
            if isinstance(results.get("mdx9703_baseline"), dict)
            else None
        )
        vocal_filter = bfilter or {
            "musdb",
            "speech_minus6db",
            "speech_0db",
            "speech_6db",
            "speech_quiet_bed",
            "pure_speech",
        }
        mdx_cache: dict[str, tuple] = {}
        voc_cache: dict[str, tuple] = _DiskCache(EVAL_DIR / "raw_cache_v3" / "vocft")
        inst_cache: dict[str, tuple] = _DiskCache(EVAL_DIR / "raw_cache_v3" / "insthq5")
        vad_sess = v3r.make_fast_eval_session(PWA_DIR / "public" / "models" / "vad" / "silero_vad.onnx")
        gtcrn_sess = v3r.make_fast_eval_session(PWA_DIR / "public" / "models" / "restorer" / "gtcrn.onnx")
        mad_sess = v3r.make_fast_eval_session(PWA_DIR / "public" / "models" / "mad" / "music_detector.int8.onnx")

        if "spleeter" in wanted:
            sp_path = base.load_stitched_model(
                manifest_path, "spleeter", PWA_DIR / "public" / "models" / "spleeter", td
            )
            sess = v3r.make_fast_eval_session(sp_path)
            results["spleeter_wiener"] = eval_candidate_v3(
                base, "spleeter_wiener", sets, lambda c: base.run_spleeter_np(c["mix"], sess), bucket_filter=vocal_filter
            )
            del sess
            gc.collect()

        if wanted & {"mdx", "mdx_vad", "mdx_v3"}:
            mdx_meta = manifest_data["models"]["mdx"]["mdx"]
            mdx_path = base.load_stitched_model(
                manifest_path, "mdx", PWA_DIR / "public" / "models" / "mdx", td
            )
            sess = v3r.make_fast_eval_session(mdx_path)
            if "mdx" in wanted:
                results["mdx9703_baseline"] = eval_candidate_v3(
                    base,
                    "mdx9703_baseline",
                    sets,
                    lambda c: base.run_mdx_np(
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
                    bucket_filter=vocal_filter,
                )
                baseline_sir = {
                    k: v.get("sir", float("nan"))
                    for k, v in results["mdx9703_baseline"].items()
                    if isinstance(v, dict) and "sir" in v
                }
            if "mdx_vad" in wanted:
                results["mdx9703_baseline_vad"] = eval_candidate_v3(
                    base,
                    "mdx9703_baseline_vad",
                    sets,
                    lambda c: v3r.run_silero_vad_gate_np(
                        v3r.run_mdx_v3_np(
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
                            hpr_scrub=False,
                            mid_side_suppress=False,
                            hf_air_preserve=True,
                            hf_air_mid_only=False,
                            raw_cache=mdx_cache,
                            clip_id=c["id"],
                        ),
                        vad_sess,
                    ),
                    bucket_filter=vocal_filter,
                    baseline_sir_by_set=baseline_sir,
                )
            if "mdx_v3" in wanted:
                results["mdx9703_v3"] = eval_candidate_v3(
                    base,
                    "mdx9703_v3",
                    sets,
                    lambda c: v3r.run_mdx_v3_np(
                        c["mix"],
                        sess,
                        n_fft=int(mdx_meta["nFft"]),
                        hop=int(mdx_meta["hop"]),
                        dim_f=int(mdx_meta["dimF"]),
                        dim_t=int(mdx_meta["mobileDimT"]),
                        ov_frames=16,
                        compensate=float(mdx_meta["compensate"]),
                        raw_cache=mdx_cache,
                        clip_id=c["id"],
                    ),
                    bucket_filter=vocal_filter,
                    baseline_sir_by_set=baseline_sir,
                )
            del sess
            gc.collect()

        if "kim" in wanted:
            kim_meta = manifest_data["models"]["kim"]["mdx"]
            kim_path = base.load_stitched_model(
                manifest_path, "kim", PWA_DIR / "public" / "models" / "kim", td
            )
            sess = base.make_low_ram_session(kim_path)
            results["kim_vocal2_baseline"] = eval_candidate_v3(
                base,
                "kim_vocal2_baseline",
                sets,
                lambda c: base.run_mdx_np(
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
                bucket_filter=bfilter,
                baseline_sir_by_set=baseline_sir,
            )
            del sess
            gc.collect()

        vocft_path = None
        if wanted & {"voc_ft", "voc_ft_gtcrn", "voc_ft_full_v3", "dual_prior", "dual_prior_gtcrn", "dual_prior_full_v3", "mad_bypass"}:
            vocft_path = base.load_stitched_model(
                manifest_path, "vocft", PWA_DIR / "public" / "models" / "vocft", td
            )
        inst_path = None
        if wanted & {"dual_prior", "dual_prior_gtcrn", "dual_prior_full_v3"}:
            inst_path = base.load_stitched_model(
                manifest_path, "insthq5", PWA_DIR / "public" / "models" / "insthq5", td
            )

        if vocft_path or inst_path:
            voc_meta = manifest_data["models"]["vocft"]["mdx"]
            inst_meta = manifest_data["models"]["insthq5"]["mdx"]
            vsess = v3r.make_fast_eval_session(vocft_path) if vocft_path else None
            isess = v3r.make_fast_eval_session(inst_path) if inst_path else None

            if "voc_ft" in wanted and vsess:
                results["voc_ft"] = eval_candidate_v3(
                    base,
                    "voc_ft",
                    sets,
                    lambda c: v3r.run_mdx_v3_np(
                        c["mix"],
                        vsess,
                        n_fft=int(voc_meta["nFft"]),
                        hop=int(voc_meta["hop"]),
                        dim_f=int(voc_meta["dimF"]),
                        dim_t=int(voc_meta["mobileDimT"]),
                        ov_frames=16,
                        compensate=float(voc_meta["compensate"]),
                        hf_air_preserve=False,
                        raw_cache=voc_cache,
                        clip_id=c["id"],
                    ),
                    bucket_filter=vocal_filter,
                    baseline_sir_by_set=baseline_sir,
                )

            if "voc_ft_gtcrn" in wanted and vsess:
                results["voc_ft_gtcrn"] = eval_candidate_v3(
                    base,
                    "voc_ft_gtcrn",
                    sets,
                    lambda c: v3r.run_gtcrn_in_place(
                        v3r.run_mdx_v3_np(
                            c["mix"],
                            vsess,
                            n_fft=int(voc_meta["nFft"]),
                            hop=int(voc_meta["hop"]),
                            dim_f=int(voc_meta["dimF"]),
                            dim_t=int(voc_meta["mobileDimT"]),
                            ov_frames=16,
                            compensate=float(voc_meta["compensate"]),
                            hf_air_preserve=False,
                            raw_cache=voc_cache,
                            clip_id=c["id"],
                        ),
                        gtcrn_sess,
                        wet=args.gtcrn_wet,
                    ),
                    bucket_filter=vocal_filter,
                    baseline_sir_by_set=baseline_sir,
                )

            if "voc_ft_full_v3" in wanted and vsess:
                def _vocft_full(c: dict[str, Any]) -> np.ndarray:
                    action, _ps, _pm = v3r.decide_mad_action_np(c["mix"], mad_sess, vad_sess)
                    if action == "passthrough":
                        return c["mix"].copy()
                    if action == "mute":
                        return c["mix"] * (10.0 ** (-52.0 / 20.0))
                    voc = v3r.run_mdx_v3_np(
                        c["mix"],
                        vsess,
                        n_fft=int(voc_meta["nFft"]),
                        hop=int(voc_meta["hop"]),
                        dim_f=int(voc_meta["dimF"]),
                        dim_t=int(voc_meta["mobileDimT"]),
                        ov_frames=16,
                        compensate=float(voc_meta["compensate"]),
                        hf_air_preserve=False,
                        raw_cache=voc_cache,
                        clip_id=c["id"],
                    )
                    voc = v3r.run_gtcrn_in_place(voc, gtcrn_sess, wet=args.gtcrn_wet)
                    return v3r.run_silero_vad_gate_np(voc, vad_sess)

                results["voc_ft_full_v3"] = eval_candidate_v3(
                    base,
                    "voc_ft_full_v3",
                    sets,
                    _vocft_full,
                    bucket_filter=vocal_filter,
                    baseline_sir_by_set=baseline_sir,
                )

            if "dual_prior" in wanted and vsess and isess:
                results["dual_prior"] = eval_candidate_v3(
                    base,
                    "dual_prior",
                    sets,
                    lambda c: v3r.run_dual_prior_np(
                        c["mix"],
                        vsess,
                        voc_meta,
                        isess,
                        inst_meta,
                        voc_cache=voc_cache,
                        inst_cache=inst_cache,
                        clip_id=c["id"],
                    ),
                    bucket_filter=vocal_filter,
                    baseline_sir_by_set=baseline_sir,
                )

            if "dual_prior_gtcrn" in wanted and vsess and isess:
                results["dual_prior_gtcrn"] = eval_candidate_v3(
                    base,
                    "dual_prior_gtcrn",
                    sets,
                    lambda c: v3r.run_gtcrn_in_place(
                        v3r.run_dual_prior_np(
                            c["mix"],
                            vsess,
                            voc_meta,
                            isess,
                            inst_meta,
                            voc_cache=voc_cache,
                            inst_cache=inst_cache,
                            clip_id=c["id"],
                        ),
                        gtcrn_sess,
                        wet=args.gtcrn_wet,
                    ),
                    bucket_filter=vocal_filter,
                    baseline_sir_by_set=baseline_sir,
                )

            if "dual_prior_full_v3" in wanted and vsess and isess:
                def _dp_full(c: dict[str, Any]) -> np.ndarray:
                    action, _ps, _pm = v3r.decide_mad_action_np(c["mix"], mad_sess, vad_sess)
                    if action == "passthrough":
                        return c["mix"].copy()
                    if action == "mute":
                        return c["mix"] * (10.0 ** (-52.0 / 20.0))
                    dp = v3r.run_dual_prior_np(
                        c["mix"],
                        vsess,
                        voc_meta,
                        isess,
                        inst_meta,
                        voc_cache=voc_cache,
                        inst_cache=inst_cache,
                        clip_id=c["id"],
                    )
                    dp = v3r.run_gtcrn_in_place(dp, gtcrn_sess, wet=args.gtcrn_wet)
                    return v3r.run_silero_vad_gate_np(dp, vad_sess)

                results["dual_prior_full_v3"] = eval_candidate_v3(
                    base,
                    "dual_prior_full_v3",
                    sets,
                    _dp_full,
                    bucket_filter=vocal_filter,
                    baseline_sir_by_set=baseline_sir,
                )

            if "mad_bypass" in wanted and vsess:
                stats = {"quiet_bypass": 0, "quiet_total": 0, "pure_pass": 0, "pure_total": 0}

                def _mad_run(c: dict[str, Any]) -> np.ndarray:
                    action, _ps, _pm = v3r.decide_mad_action_np(c["mix"], mad_sess, vad_sess)
                    if c["id"].startswith("libri_") and c["id"].endswith("_-15db"):
                        stats["quiet_total"] += 1
                        if action == "passthrough":
                            stats["quiet_bypass"] += 1
                    elif c["id"].startswith("pure_speech_"):
                        stats["pure_total"] += 1
                        if action == "passthrough":
                            stats["pure_pass"] += 1
                    if action == "passthrough":
                        return c["mix"].copy()
                    if action == "mute":
                        return c["mix"] * (10.0 ** (-52.0 / 20.0))
                    return v3r.run_mdx_v3_np(
                        c["mix"],
                        vsess,
                        n_fft=int(voc_meta["nFft"]),
                        hop=int(voc_meta["hop"]),
                        dim_f=int(voc_meta["dimF"]),
                        dim_t=int(voc_meta["mobileDimT"]),
                        ov_frames=16,
                        compensate=float(voc_meta["compensate"]),
                        hf_air_preserve=False,
                        raw_cache=voc_cache,
                        clip_id=c["id"],
                    )

                mad_res = eval_candidate_v3(
                    base, "mad_bypass_vocft", sets, _mad_run, bucket_filter=vocal_filter, baseline_sir_by_set=baseline_sir
                )
                mad_res["quiet_bed_false_bypass_rate"] = stats["quiet_bypass"] / max(1, stats["quiet_total"])
                mad_res["pure_speech_passthrough_rate"] = stats["pure_pass"] / max(1, stats["pure_total"])
                print(
                    f"[eval-v3] MAD gates: quiet_bed_false_bypass={stats['quiet_bypass']}/{stats['quiet_total']}, "
                    f"pure_speech_passthrough={stats['pure_pass']}/{stats['pure_total']}",
                    flush=True,
                )
                results["mad_bypass_vocft"] = mad_res

            del vsess, isess
            gc.collect()

        if wanted & {"scnet", "scnet_v3"}:
            sc_sess = v3r.make_fast_eval_session(PWA_DIR / "public" / "models" / "scnet" / "scnet.int8.onnx")
            if "scnet" in wanted:
                results["scnet_int8"] = eval_candidate_v3(
                    base,
                    "scnet_int8",
                    sets,
                    lambda c: v3r.run_scnet_np(c["mix"], sc_sess, wiener_knee=0.0),
                    bucket_filter=vocal_filter,
                    baseline_sir_by_set=baseline_sir,
                )
            if "scnet_v3" in wanted:
                results["scnet_v3_wiener"] = eval_candidate_v3(
                    base,
                    "scnet_v3_wiener",
                    sets,
                    lambda c: v3r.run_scnet_np(c["mix"], sc_sess, wiener_knee=0.45),
                    bucket_filter=vocal_filter,
                    baseline_sir_by_set=baseline_sir,
                )
            del sc_sess
            gc.collect()

        if wanted & {"mrx", "mrx_v3"}:
            mrx_parts = sorted((PWA_DIR / "public" / "models" / "mrx").glob("mrx-dq.int8.onnx.part*"))
            if mrx_parts:
                mrx_path = td / "mrx-dq.int8.onnx"
                mrx_path.write_bytes(b"".join(p.read_bytes() for p in mrx_parts))
            else:
                mrx_path = base.load_stitched_model(
                    manifest_path, "mrx", PWA_DIR / "public" / "models" / "mrx", td
                )
            msess = v3r.make_fast_eval_session(mrx_path)
            dnr_only = bfilter or {"dnr_3stem", "speech_0db"}
            if "mrx" in wanted:
                results["mrx_baseline"] = eval_candidate_v3(
                    base,
                    "mrx_baseline",
                    sets,
                    lambda c: v3r.run_mrx_np(c["mix"], msess, cross_wiener=False),
                    bucket_filter=dnr_only,
                )
            if "mrx_v3" in wanted:
                results["mrx_v3_wiener"] = eval_candidate_v3(
                    base,
                    "mrx_v3_wiener",
                    sets,
                    lambda c: v3r.run_mrx_np(c["mix"], msess, cross_wiener=True),
                    bucket_filter=dnr_only,
                )
            del msess
            gc.collect()

    out_json.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "generatedAt": dt.datetime.now(dt.timezone.utc).isoformat(),
        "quick": args.quick,
        "datasetSizes": {k: len(v) for k, v in sets.items()},
        "results": results,
    }
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[eval-v3] Saved report -> {out_json}", flush=True)

    if args.baseline:
        base_path = Path(args.baseline)
        base_payload = json.loads(base_path.read_text(encoding="utf-8"))
        regressions = check_baseline_regression(
            results,
            base_payload.get("results", {}),
            max_sdr_drop=args.max_sdr_drop,
        )
        if regressions:
            for msg in regressions:
                print(f"[eval-v3] REGRESSION: {msg}", file=sys.stderr, flush=True)
            return 1
        print(f"[eval-v3] Baseline check PASSED vs {base_path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
