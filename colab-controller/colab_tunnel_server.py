"""Direct Google Colab FastAPI GPU inference server exposed over Cloudflare Tunnel.

Runs detached inside a Colab GPU runtime:
- Keeps DBS-TIGER-DnR (~30 MB, speech + sfx + music stems in one pass) warm in GPU VRAM.
- Decodes uploaded compressed audio via RAM-piped ffmpeg -> f32le and encodes clean output
  directly to faststart AAC (.m4a) via RAM-piped ffmpeg + single-pass peak-limited RMS norm.
- Serializes up to 1-5 concurrent users with a FIFO GPU semaphore + job queue.
- Injects Cross-Origin-Resource-Policy: cross-origin and strict CORS on every response so
  COEP: require-corp iOS Safari PWAs can fetch directly with zero CORS/CORP errors.
- Tracks activity across uploads/SSE/downloads and triggers /internal/idle-stop on the Azure
  Wake Controller after YTCLEAN_IDLE_TIMEOUT_SEC (default 720s = 12 min) of inactivity.
"""

from __future__ import annotations

import asyncio
import hmac
import inspect
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable

import httpx
from fastapi import FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse

logger = logging.getLogger("colab_tunnel_server")

DBS_TIGER_MODEL_ID = "JusperLee/DBS-TIGER-DnR"
ROFORMER_MODEL_NAME = "vocals_mel_band_roformer.ckpt"
CACHE_ROOT = Path(os.environ.get("YTCLEAN_CACHE_ROOT", "/content/yt-clean-cache"))
JOBS_ROOT = Path(os.environ.get("YTCLEAN_JOBS_ROOT", "/tmp/ytclean_jobs"))
JOB_RETENTION_SEC = int(os.environ.get("YTCLEAN_JOB_RETENTION_SEC", "900"))
MAX_UPLOAD_BYTES = int(os.environ.get("YTCLEAN_MAX_UPLOAD_BYTES", str(80 * 1024 * 1024)))

DEFAULT_ALLOWED_ORIGINS = [
    "https://yt-clean.mqrin.workers.dev",
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:4173",
]

_MODEL_STATE: dict[str, Any] = {}
_TIGER_LOCK = threading.Lock()
_ROFORMER_LOCK = threading.Lock()
_VAD_LOCK = threading.Lock()


@dataclass
class JobRecord:
    job_id: str
    status: str = "queued"  # queued | running | done | error
    pct: float = 5.0
    detail: str = "Queued for GPU..."
    preset: str = "speech_sfx"
    sfx_gain: float = 1.0
    loudnorm: bool = True
    vad_gate: bool = True
    quality: str = "fast"
    title: str = ""
    push_token: str | None = None
    push_origin: str | None = None
    input_path: Path | None = None
    output_path: Path | None = None
    work_dir: Path | None = None
    model_used: str = DBS_TIGER_MODEL_ID
    gpu_name: str = ""
    elapsed_sec: float = 0.0
    error: str = ""
    cancelled: bool = False
    started_at: float = 0.0
    created_at: float = field(default_factory=time.monotonic)
    finished_at: float = 0.0
    updated_event: asyncio.Event = field(default_factory=asyncio.Event)
    subscribers: list[asyncio.Event] = field(default_factory=list)


def _allow_insecure_dev() -> bool:
    return os.environ.get("YTCLEAN_ALLOW_INSECURE_DEV", "").strip() == "1"


def _notify_job_updated(rec: JobRecord) -> None:
    rec.updated_event.set()
    for sub in list(rec.subscribers):
        sub.set()


ProgressHook = Callable[[float, str], None]
SeparationHook = Callable[..., tuple[str, str]]


def _parse_allowed_origins() -> list[str]:
    raw = os.environ.get("YTCLEAN_ALLOWED_ORIGINS", "").strip()
    if not raw:
        return list(DEFAULT_ALLOWED_ORIGINS)
    return [item.strip() for item in raw.split(",") if item.strip()]


def _resolve_cors_origin(request_origin: str | None, allowed: list[str]) -> str:
    if "*" in allowed:
        return "*"
    if request_origin and request_origin in allowed:
        return request_origin
    return allowed[0] if allowed else "*"


def _stamp_cors_corp_headers(
    response: Response, request_origin: str | None, allowed: list[str]
) -> Response:
    allow_origin = _resolve_cors_origin(request_origin, allowed)
    response.headers["Access-Control-Allow-Origin"] = allow_origin
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, DELETE, OPTIONS"
    response.headers["Access-Control-Allow-Headers"] = (
        "Authorization, Content-Type, X-Session-Token"
    )
    response.headers["Access-Control-Expose-Headers"] = (
        "X-Model-Used, X-Gpu-Name, X-Elapsed-Sec, X-Queue-Position"
    )
    response.headers["Cross-Origin-Resource-Policy"] = "cross-origin"
    response.headers["Vary"] = "Origin"
    return response


def _configure_cuda_fast_math(torch_mod: Any) -> None:
    try:
        if torch_mod.cuda.is_available():
            torch_mod.backends.cuda.matmul.allow_tf32 = True
            torch_mod.backends.cudnn.allow_tf32 = True
            torch_mod.backends.cudnn.benchmark = True
    except Exception:
        pass


def _cuda_amp_dtype(torch_mod: Any) -> Any:
    try:
        if torch_mod.cuda.is_available() and getattr(
            torch_mod.cuda, "is_bf16_supported", lambda: False
        )():
            return torch_mod.bfloat16
    except Exception:
        pass
    return torch_mod.float16


def _get_gpu_name() -> str:
    if "gpu_name" in _MODEL_STATE:
        return str(_MODEL_STATE["gpu_name"])
    try:
        import torch  # type: ignore[import-not-found]

        name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
        _MODEL_STATE["gpu_name"] = name
        return name
    except Exception:
        return os.environ.get("YTCLEAN_GPU_TIER", "Colab GPU")


def _load_dbs_tiger_model() -> tuple[Any, Any, Any]:
    import torch  # type: ignore[import-not-found]
    from dbs.models import DBSTIGER  # type: ignore[import-not-found]

    _configure_cuda_fast_math(torch)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with _TIGER_LOCK:
        if "dbs_tiger_model" not in _MODEL_STATE:
            hf_cache = CACHE_ROOT / "hf"
            hf_cache.mkdir(parents=True, exist_ok=True)
            model = DBSTIGER.from_pretrained(DBS_TIGER_MODEL_ID, cache_dir=str(hf_cache))
            model.to(device).eval()
            _MODEL_STATE["dbs_tiger_model"] = model
            _MODEL_STATE["gpu_name"] = (
                torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
            )
        return _MODEL_STATE["dbs_tiger_model"], device, torch


def _decode_audio_f32le(input_path: Path, sample_rate: int = 44100) -> tuple[Any, int]:
    import numpy as np  # type: ignore[import-not-found]

    proc = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(input_path),
            "-vn",
            "-ac",
            "2",
            "-ar",
            str(sample_rate),
            "-f",
            "f32le",
            "pipe:1",
        ],
        capture_output=True,
    )
    if proc.returncode != 0 or not proc.stdout:
        stderr = proc.stderr.decode("utf-8", errors="replace")[-400:]
        raise RuntimeError(f"ffmpeg decode failed: {stderr}")

    raw = np.frombuffer(proc.stdout, dtype=np.float32)
    usable = (raw.size // 2) * 2
    if usable <= 0:
        raise RuntimeError("Decoded audio stream is empty.")
    stereo = raw[:usable].reshape(-1, 2).copy()  # [T, 2]
    return stereo, sample_rate


def _normalize_and_encode_m4a(
    stereo_ch_first: Any, sample_rate: int, dst_m4a: Path, loudnorm: bool
) -> None:
    """Single-pass in-memory RMS loudness targeting (-18 dBFS) + soft peak limit + AAC pipe."""
    import numpy as np  # type: ignore[import-not-found]

    audio = stereo_ch_first.astype(np.float32, copy=True)
    if loudnorm and audio.size > 0:
        rms = float(np.sqrt(np.mean(np.square(audio))))
        if rms > 1e-6:
            mean_db = 20.0 * float(np.log10(rms))
            if mean_db > -70.0:
                gain_db = max(-6.0, min(12.0, -18.0 - mean_db))
                audio *= float(10.0 ** (gain_db / 20.0))

    peak = float(np.max(np.abs(audio))) if audio.size > 0 else 0.0
    if peak > 0.95:
        audio = np.tanh(audio * (0.95 / peak)) * 0.95

    interleaved = np.clip(audio.T, -1.0, 1.0).astype(np.float32, copy=False)
    dst_m4a.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "f32le",
            "-ar",
            str(sample_rate),
            "-ac",
            "2",
            "-i",
            "pipe:0",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-movflags",
            "+faststart",
            str(dst_m4a),
        ],
        input=interleaved.tobytes(),
        capture_output=True,
    )
    if proc.returncode != 0 or not dst_m4a.is_file():
        stderr = proc.stderr.decode("utf-8", errors="replace")[-400:]
        raise RuntimeError(f"ffmpeg AAC encode failed: {stderr}")


def _separate_with_dbs_tiger(
    *,
    input_path: Path,
    output_path: Path,
    preset: str,
    sfx_gain: float,
    loudnorm: bool,
    vad_gate: bool = True,
    on_progress: ProgressHook | None = None,
) -> tuple[str, str]:
    import numpy as np  # type: ignore[import-not-found]

    if on_progress:
        on_progress(22.0, "Decoding audio on GPU node...")
    audio_np, sr = _decode_audio_f32le(input_path, sample_rate=44100)

    if on_progress:
        on_progress(28.0, "Loading warm DBS-TIGER-DnR model...")
    model, device, torch = _load_dbs_tiger_model()
    gpu_name = _get_gpu_name()

    is_mono_like = audio_np.shape[1] == 1 or bool(
        np.allclose(audio_np[:, 0], audio_np[:, 1], atol=0.015)
    )
    run_channels = 1 if is_mono_like else 2
    audio_work = audio_np[:, :1] if is_mono_like else audio_np

    mix = torch.from_numpy(audio_work.T.copy()).to(device)  # [C, T]
    length_init = mix.shape[-1]
    chunk_size = int(6.0 * sr)
    hop = int(3.5 * sr)
    fade_size = chunk_size // 10

    win_base = torch.ones(chunk_size, dtype=torch.float32, device=device)
    if fade_size > 0 and 2 * fade_size < chunk_size:
        win_base[:fade_size] = torch.linspace(0.0, 1.0, fade_size, device=device)
        win_base[-fade_size:] = torch.linspace(1.0, 0.0, fade_size, device=device)

    starts = list(range(0, max(1, length_init - chunk_size + 1), hop))
    tail = max(0, length_init - chunk_size)
    if not starts or (length_init > chunk_size and starts[-1] < tail):
        starts.append(tail)

    # Stem order in JusperLee/DBS-TIGER-DnR: 0=music, 1=sfx, 2=speech
    result = torch.zeros((3, run_channels, length_init), dtype=torch.float32, device=device)
    counter = torch.zeros(length_init, dtype=torch.float32, device=device)

    if device.type == "cuda":
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        batch_size = 16 if vram_gb >= 20.0 else 8
    else:
        batch_size = 2

    items: list[tuple[int, int, int, Any]] = []
    for ch in range(run_channels):
        for start in starts:
            end = min(length_init, start + chunk_size)
            valid = end - start
            piece = mix[ch, start:end]
            rms_sq = float(torch.mean(piece * piece)) if valid > 0 else 0.0
            if rms_sq < 1e-8:
                if ch == 0:
                    first = start == 0
                    last = start + valid >= length_init
                    win = win_base.clone() if (first or last) else win_base
                    if fade_size and first:
                        win[:fade_size] = 1.0
                    if fade_size and last:
                        win[-fade_size:] = 1.0
                    counter[start : start + valid] += win[:valid]
                continue
            if valid < chunk_size:
                piece = torch.nn.functional.pad(piece, (0, chunk_size - valid))
            items.append((ch, start, valid, piece))

    amp_dtype = _cuda_amp_dtype(torch)
    total_items = max(1, len(items))
    if on_progress:
        on_progress(32.0, "Separating music on Colab GPU...")

    with (
        torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")),
        torch.inference_mode(),
    ):
        for i in range(0, len(items), batch_size):
            batch = items[i : i + batch_size]
            arr = torch.stack([it[3] for it in batch], dim=0).unsqueeze(1)
            out = model(arr)
            if isinstance(out, (tuple, list)):
                out = out[0]
            out = out.float()
            for b_idx, (ch, start, valid, _) in enumerate(batch):
                first = start == 0
                last = start + valid >= length_init
                win = win_base.clone() if (first or last) else win_base
                if fade_size and first:
                    win[:fade_size] = 1.0
                if fade_size and last:
                    win[-fade_size:] = 1.0
                w_seg = win[:valid]
                result[:, ch, start : start + valid] += (
                    out[b_idx, :, :valid] * w_seg.unsqueeze(0)
                )
                if ch == 0:
                    counter[start : start + valid] += w_seg
            if on_progress:
                done = min(total_items, i + len(batch))
                on_progress(32.0 + (done / total_items) * 53.0, "Separating music on Colab GPU...")

    result /= torch.clamp(counter, min=1e-8).view(1, 1, -1)
    result_np = result.cpu().numpy()
    del mix, result, counter, items
    if device.type == "cuda":
        torch.cuda.empty_cache()

    speech_stem = result_np[2]
    sfx_stem = result_np[1]
    if run_channels == 1:
        speech_stem = np.repeat(speech_stem, 2, axis=0)
        sfx_stem = np.repeat(sfx_stem, 2, axis=0)

    if preset == "speech_only":
        mixed = apply_silero_vad_gate(speech_stem, sr) if vad_gate else speech_stem
    else:
        gain = max(0.0, min(1.5, float(sfx_gain)))
        mixed = speech_stem + sfx_stem * gain

    if on_progress:
        on_progress(87.0, "Encoding clean AAC audio...")
    _normalize_and_encode_m4a(mixed, sr, output_path, loudnorm=loudnorm)
    return DBS_TIGER_MODEL_ID, gpu_name


def compute_vad_gain_curve(
    probs: Any,
    *,
    num_samples: int,
    sample_rate: int,
    speech_threshold: float = 0.35,
    release_threshold: float = 0.20,
    pre_pad_frames: int = 3,
    hangover_frames: int = 6,
    min_silence_frames: int = 4,
    floor_db: float = -42.0,
    attack_ms: float = 15.0,
    release_ms: float = 40.0,
) -> Any:
    """Build a smooth per-sample gain envelope from 32 ms Silero VAD speech probabilities."""
    import numpy as np  # type: ignore[import-not-found]

    if num_samples <= 0 or sample_rate <= 0:
        return np.ones(0, dtype=np.float32)

    probs_arr = np.asarray(probs, dtype=np.float32).reshape(-1)
    n = int(probs_arr.size)
    if n == 0:
        return np.ones(num_samples, dtype=np.float32)

    active = np.zeros(n, dtype=bool)
    in_speech = False
    for i in range(n):
        p = float(probs_arr[i])
        if not in_speech:
            if p >= speech_threshold:
                in_speech = True
        elif p < release_threshold:
            in_speech = False
        active[i] = in_speech

    if min_silence_frames > 0:
        idx = 0
        while idx < n:
            if active[idx]:
                idx += 1
                continue
            gap_start = idx
            while idx < n and not active[idx]:
                idx += 1
            if gap_start > 0 and idx < n and (idx - gap_start) < min_silence_frames:
                active[gap_start:idx] = True

    padded = active.copy()
    for i in range(n):
        if not active[i]:
            continue
        if (i == 0 or not active[i - 1]) and pre_pad_frames > 0:
            padded[max(0, i - pre_pad_frames) : i] = True
        if (i == n - 1 or not active[i + 1]) and hangover_frames > 0:
            padded[i + 1 : min(n, i + 1 + hangover_frames)] = True

    floor_gain = float(10.0 ** (floor_db / 20.0))
    frame_gains = np.where(padded, 1.0, floor_gain).astype(np.float32)

    samples_per_frame = (512.0 * float(sample_rate)) / 16000.0
    frame_indices = np.minimum(
        n - 1, (np.arange(num_samples, dtype=np.float64) / samples_per_frame).astype(np.int64)
    )
    target_curve = frame_gains[frame_indices]

    attack_coeff = float(np.exp(-1.0 / (max(1.0, attack_ms) / 1000.0 * sample_rate)))
    release_coeff = float(np.exp(-1.0 / (max(1.0, release_ms) / 1000.0 * sample_rate)))
    envelope = np.empty(num_samples, dtype=np.float32)
    change_idx = np.flatnonzero(target_curve[1:] != target_curve[:-1]) + 1
    starts = np.concatenate((np.array([0], dtype=np.int64), change_idx))
    ends = np.concatenate((change_idx, np.array([num_samples], dtype=np.int64)))
    cur = float(target_curve[0])
    for s, e in zip(starts, ends):
        tgt = float(target_curve[s])
        if s == 0:
            envelope[0:e] = tgt
            cur = tgt
            continue
        seg_len = int(e - s)
        coeff = attack_coeff if tgt > cur else release_coeff
        k = np.arange(1, seg_len + 1, dtype=np.float64)
        seg = tgt + (cur - tgt) * (coeff ** k)
        envelope[s:e] = seg.astype(np.float32)
        cur = float(seg[-1])
    return envelope


def apply_silero_vad_gate(
    stereo_ch_first: Any, sample_rate: int, floor_db: float = -42.0
) -> Any:
    """Apply Silero VAD v5 post-separation speech gate on stereo [2, T] audio."""
    import numpy as np  # type: ignore[import-not-found]

    if stereo_ch_first.size == 0 or sample_rate <= 0:
        return stereo_ch_first

    try:
        import torch  # type: ignore[import-not-found]
        from silero_vad import load_silero_vad  # type: ignore[import-not-found]
    except Exception:
        logger.info("silero_vad not installed; skipping post-separation VAD gate.")
        return stereo_ch_first

    with _VAD_LOCK:
        vad_model = _MODEL_STATE.get("silero_vad")
        if vad_model is None:
            vad_model = load_silero_vad(onnx=True)
            _MODEL_STATE["silero_vad"] = vad_model

    mono = np.mean(stereo_ch_first, axis=0).astype(np.float32, copy=False)
    num_samples = int(mono.shape[0])
    if sample_rate == 16000:
        mono_16k = mono
    else:
        out_len = max(1, int(round(num_samples * 16000.0 / float(sample_rate))))
        ratio = float(sample_rate) / 16000.0
        cs = np.empty(num_samples + 1, dtype=np.float64)
        cs[0] = 0.0
        np.cumsum(mono, dtype=np.float64, out=cs[1:])
        idx = np.arange(out_len, dtype=np.float64)
        starts = (idx * ratio).astype(np.int64)
        ends = np.minimum(num_samples, np.maximum(starts + 1, ((idx + 1.0) * ratio).astype(np.int64)))
        mono_16k = ((cs[ends] - cs[starts]) / (ends - starts)).astype(np.float32)

    vad_model.reset_states()
    probs: list[float] = []
    for start in range(0, mono_16k.shape[0], 512):
        piece = mono_16k[start : start + 512]
        if piece.shape[0] < 512:
            piece = np.pad(piece, (0, 512 - piece.shape[0]))
        with torch.no_grad():
            p = float(vad_model(torch.from_numpy(piece), 16000).item())
        probs.append(p)

    envelope = compute_vad_gain_curve(
        probs, num_samples=num_samples, sample_rate=sample_rate, floor_db=floor_db
    )
    return stereo_ch_first * envelope[None, :]


def _load_roformer_separator(out_dir: Path) -> Any:
    import logging as py_logging
    import torch  # type: ignore[import-not-found]
    from audio_separator.separator import Separator  # type: ignore[import-not-found]

    _configure_cuda_fast_math(torch)
    as_dir = CACHE_ROOT / "models" / "audio_separator"
    as_dir.mkdir(parents=True, exist_ok=True)
    with _ROFORMER_LOCK:
        sep = _MODEL_STATE.get("roformer_sep")
        if sep is None:
            sep_kwargs: dict[str, Any] = {
                "log_level": py_logging.WARNING,
                "model_file_dir": str(as_dir),
                "output_dir": str(out_dir),
                "output_format": "WAV",
                "normalization_threshold": 0.95,
                "sample_rate": 44100,
                "use_autocast": torch.cuda.is_available(),
                "mdxc_params": {
                    "batch_size": 4,
                    "overlap": 2,
                    "segment_size": 256,
                    "override_model_segment_size": False,
                },
            }
            try:
                sep = Separator(**sep_kwargs)
            except TypeError:
                sep_kwargs.pop("mdxc_params", None)
                sep = Separator(**sep_kwargs)
            sep.load_model(model_filename=ROFORMER_MODEL_NAME)
            _MODEL_STATE["roformer_sep"] = sep
            _MODEL_STATE["gpu_name"] = (
                torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
            )
        else:
            sep.output_dir = str(out_dir)
            if getattr(sep, "model_instance", None) is not None:
                sep.model_instance.output_dir = str(out_dir)
        return sep


def _start_progress_ticker(
    on_progress: ProgressHook | None,
    *,
    start_pct: float,
    end_pct: float,
    label: str,
    interval_sec: float = 3.0,
) -> tuple[threading.Event, threading.Thread | None]:
    stop_ev = threading.Event()
    if on_progress is None:
        return stop_ev, None

    def _run() -> None:
        t0 = time.monotonic()
        pct = start_pct
        while not stop_ev.wait(interval_sec):
            elapsed = int(time.monotonic() - t0)
            pct = min(end_pct, pct + max(1.0, (end_pct - start_pct) / 14.0))
            try:
                on_progress(round(pct, 1), f"{label} ({elapsed}s)")
            except Exception:
                pass

    th = threading.Thread(target=_run, daemon=True)
    th.start()
    return stop_ev, th


def _separate_with_roformer(
    *,
    input_path: Path,
    output_path: Path,
    loudnorm: bool,
    vad_gate: bool = True,
    on_progress: ProgressHook | None = None,
) -> tuple[str, str]:
    import numpy as np  # type: ignore[import-not-found]
    import soundfile as sf  # type: ignore[import-not-found]

    if on_progress:
        on_progress(24.0, "Loading Mel-Band RoFormer on Colab GPU...")
    tmp_dir = Path(tempfile.mkdtemp(prefix="ytclean_rof_", dir=str(output_path.parent)))
    try:
        decoded_wav = tmp_dir / "input.wav"
        audio_np, sr = _decode_audio_f32le(input_path, sample_rate=44100)
        sf.write(decoded_wav, audio_np, sr, format="WAV", subtype="FLOAT")

        load_stop, load_th = _start_progress_ticker(
            on_progress,
            start_pct=24.0,
            end_pct=36.0,
            label="Loading Mel-Band RoFormer on Colab GPU",
        )
        try:
            sep = _load_roformer_separator(tmp_dir)
        finally:
            load_stop.set()
            if load_th is not None:
                load_th.join(timeout=0.5)

        gpu_name = _get_gpu_name()
        if on_progress:
            on_progress(38.0, "Separating vocals with Mel-Band RoFormer...")
        sep_stop, sep_th = _start_progress_ticker(
            on_progress,
            start_pct=38.0,
            end_pct=79.0,
            label="Separating vocals with Mel-Band RoFormer",
        )
        try:
            files = sep.separate(str(decoded_wav))
        finally:
            sep_stop.set()
            if sep_th is not None:
                sep_th.join(timeout=0.5)
        vocals_file: Path | None = None
        for f in files:
            p = Path(f) if Path(f).is_absolute() else tmp_dir / f
            if p.is_file() and ("(vocals)" in p.name.lower() or "_vocals_" in p.name.lower()):
                vocals_file = p
                break
        if vocals_file is None:
            for f in files:
                p = Path(f) if Path(f).is_absolute() else tmp_dir / f
                if p.is_file() and p != decoded_wav:
                    vocals_file = p
                    break
        if vocals_file is None:
            raise RuntimeError(f"audio-separator produced no vocals file: {files}")

        vocals_data, out_sr = sf.read(vocals_file, dtype="float32", always_2d=True)
        stereo_ch_first = vocals_data.T.astype(np.float32, copy=False)
        if stereo_ch_first.shape[0] == 1:
            stereo_ch_first = np.repeat(stereo_ch_first, 2, axis=0)
        elif stereo_ch_first.shape[0] > 2:
            stereo_ch_first = stereo_ch_first[:2]

        if vad_gate:
            if on_progress:
                on_progress(82.0, "Removing residual music between talks (Silero VAD)...")
            gated = apply_silero_vad_gate(stereo_ch_first, out_sr)
        else:
            gated = stereo_ch_first

        if on_progress:
            on_progress(89.0, "Encoding clean AAC audio...")
        _normalize_and_encode_m4a(gated, out_sr, output_path, loudnorm=loudnorm)
        return ROFORMER_MODEL_NAME, gpu_name
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def default_run_separation(
    *,
    input_path: Path,
    output_path: Path,
    preset: str,
    sfx_gain: float,
    loudnorm: bool,
    quality: str,
    vad_gate: bool = True,
    on_progress: ProgressHook | None = None,
) -> tuple[str, str]:
    """Run GPU separation: Mel-Band RoFormer + Silero VAD for speech_only; DBS-TIGER-DnR for speech_sfx."""
    if preset == "speech_only":
        try:
            return _separate_with_roformer(
                input_path=input_path,
                output_path=output_path,
                loudnorm=loudnorm,
                vad_gate=vad_gate,
                on_progress=on_progress,
            )
        except ImportError:
            logger.info("audio_separator not installed; using warm DBS-TIGER-DnR + Silero VAD.")
    return _separate_with_dbs_tiger(
        input_path=input_path,
        output_path=output_path,
        preset=preset,
        sfx_gain=sfx_gain,
        loudnorm=loudnorm,
        vad_gate=vad_gate,
        on_progress=on_progress,
    )


async def _send_web_push_notification(
    push_origin: str | None,
    push_token: str | None,
    title: str,
    elapsed_sec: float,
    allowed_origins: list[str] | None = None,
) -> None:
    if not push_origin or not push_token:
        return
    origin = push_origin.strip().rstrip("/")
    if not origin.startswith("https://"):
        return
    if allowed_origins is not None and "*" not in allowed_origins:
        allowed_set = {o.strip().rstrip("/") for o in allowed_origins if o.strip()}
        if origin not in allowed_set:
            logger.warning("Rejected disallowed push_origin: %s", origin)
            return
    try:
        async with httpx.AsyncClient(timeout=8.0) as client:
            await client.post(
                f"{origin}/api/push/notify",
                json={
                    "pushToken": push_token,
                    "title": title or "YT Clean",
                    "elapsedSec": elapsed_sec,
                },
            )
    except Exception as exc:
        logger.debug("Optional Web Push webhook failed: %s", exc)


async def _trigger_idle_stop(controller_url: str, internal_secret: str) -> None:
    url = controller_url.strip().rstrip("/")
    if url and internal_secret:
        stop_url = f"{url}/internal/idle-stop"
        for attempt in range(3):
            try:
                async with httpx.AsyncClient(timeout=18.0) as client:
                    r = await client.post(
                        stop_url, headers={"X-Internal-Secret": internal_secret}
                    )
                    if r.status_code < 400:
                        logger.info("Triggered Azure /internal/idle-stop successfully.")
                        break
            except Exception as exc:
                logger.warning("Idle-stop callback attempt %d failed: %s", attempt + 1, exc)
                await asyncio.sleep(2.0)

    # Failsafe self-unassign if inside real Colab runtime and controller couldn't stop us
    try:
        from google.colab import runtime as colab_runtime  # type: ignore[import-not-found]

        colab_runtime.unassign()
    except Exception:
        pass


def create_tunnel_app(
    *,
    session_token: str | None = None,
    allowed_origins: list[str] | None = None,
    idle_timeout_sec: int | None = None,
    controller_url: str | None = None,
    internal_secret: str | None = None,
    separation_fn: SeparationHook | None = None,
    enable_warmup: bool = True,
    idle_check_interval_sec: float = 30.0,
) -> FastAPI:
    token = (
        session_token
        if session_token is not None
        else os.environ.get("YTCLEAN_SESSION_TOKEN", "").strip()
    )
    origins = allowed_origins if allowed_origins is not None else _parse_allowed_origins()
    idle_sec_limit = (
        idle_timeout_sec
        if idle_timeout_sec is not None
        else max(60, int(os.environ.get("YTCLEAN_IDLE_TIMEOUT_SEC", "720")))
    )
    ctrl_url = (
        controller_url
        if controller_url is not None
        else os.environ.get("YTCLEAN_CONTROLLER_URL", "").strip()
    )
    int_secret = (
        internal_secret
        if internal_secret is not None
        else os.environ.get("YTCLEAN_INTERNAL_SECRET", "").strip()
    )
    sep_runner = separation_fn or default_run_separation

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        JOBS_ROOT.mkdir(parents=True, exist_ok=True)
        if enable_warmup:
            bg_tasks.add(asyncio.create_task(_warmup_background()))
        bg_tasks.add(asyncio.create_task(_idle_watchdog_loop()))
        try:
            yield
        finally:
            for t in list(bg_tasks):
                t.cancel()
            bg_tasks.clear()

    app = FastAPI(title="YT Clean Colab GPU Tunnel", version="2.0.0", lifespan=lifespan)
    boot_id = os.environ.get("YTCLEAN_BOOT_ID", "").strip() or uuid.uuid4().hex[:12]
    gpu_semaphore = asyncio.Semaphore(1)
    jobs: dict[str, JobRecord] = {}
    fifo_order: list[str] = []
    state_lock = asyncio.Lock()
    activity_state = {
        "last_activity_ts": time.monotonic(),
        "idle_stop_fired": False,
        "warmup_started": False,
    }
    bg_tasks: set[asyncio.Task[Any]] = set()

    def touch_activity() -> None:
        activity_state["last_activity_ts"] = time.monotonic()

    def count_active_jobs() -> int:
        return sum(1 for j in jobs.values() if j.status in ("queued", "running"))

    def queue_position_for(job_id: str) -> int:
        active_ids = [
            jid
            for jid in fifo_order
            if jid in jobs and jobs[jid].status in ("queued", "running")
        ]
        if job_id not in active_ids:
            return 0
        return active_ids.index(job_id)

    def require_session_token(request: Request) -> None:
        if not token:
            if _allow_insecure_dev():
                return
            raise HTTPException(status_code=503, detail="YTCLEAN_SESSION_TOKEN is not configured.")
        supplied = request.headers.get("x-session-token", "").strip()
        if not supplied:
            auth = request.headers.get("authorization", "").strip()
            if auth.lower().startswith("bearer "):
                supplied = auth[7:].strip()
        if not supplied or not hmac.compare_digest(supplied, token):
            raise HTTPException(status_code=401, detail="Invalid or expired Colab session token.")

    def prune_old_jobs() -> None:
        now = time.monotonic()
        expired = [
            jid
            for jid, rec in jobs.items()
            if rec.status in ("done", "error")
            and rec.finished_at > 0
            and (now - rec.finished_at) > JOB_RETENTION_SEC
        ]
        for jid in expired:
            rec = jobs.pop(jid, None)
            if rec and rec.work_dir and rec.work_dir.exists():
                shutil.rmtree(rec.work_dir, ignore_errors=True)
        if expired:
            fifo_order[:] = [jid for jid in fifo_order if jid in jobs]

    @app.middleware("http")
    async def cors_and_corp_middleware(request: Request, call_next: Any) -> Response:
        req_origin = request.headers.get("origin")
        if request.method == "OPTIONS":
            resp = Response(status_code=204)
            return _stamp_cors_corp_headers(resp, req_origin, origins)
        try:
            resp = await call_next(request)
        except Exception as exc:
            logger.exception("Unhandled tunnel error: %s", exc)
            resp = JSONResponse({"detail": "Internal GPU tunnel error"}, status_code=500)
        return _stamp_cors_corp_headers(resp, req_origin, origins)

    def _warmup_sync() -> None:
        # Warm Silero VAD + Mel-Band RoFormer first (default speech_only mode) without blocking DBS-TIGER
        try:
            from silero_vad import load_silero_vad  # type: ignore[import-not-found]

            with _VAD_LOCK:
                if "silero_vad" not in _MODEL_STATE:
                    _MODEL_STATE["silero_vad"] = load_silero_vad(onnx=True)
        except Exception as exc:
            logger.warning("VAD warmup skipped: %s", exc)
        try:
            warm_dir = CACHE_ROOT / "warmup"
            warm_dir.mkdir(parents=True, exist_ok=True)
            _load_roformer_separator(warm_dir)
        except Exception as exc:
            logger.warning("RoFormer warmup skipped; falling back to DBS-TIGER: %s", exc)
            _load_dbs_tiger_model()

    async def _warmup_background() -> None:
        if activity_state["warmup_started"]:
            return
        activity_state["warmup_started"] = True
        try:
            await asyncio.to_thread(_warmup_sync)
        except Exception as exc:
            logger.warning("Background warmup skipped: %s", exc)

    async def _idle_watchdog_loop() -> None:
        disable_idle = os.environ.get("YTCLEAN_DISABLE_IDLE_STOP", "").strip() == "1"
        while True:
            await asyncio.sleep(idle_check_interval_sec)
            prune_old_jobs()
            if disable_idle or activity_state["idle_stop_fired"]:
                continue
            if count_active_jobs() > 0:
                touch_activity()
                continue
            idle_elapsed = time.monotonic() - activity_state["last_activity_ts"]
            if idle_elapsed >= idle_sec_limit:
                activity_state["idle_stop_fired"] = True
                logger.info(
                    "Colab idle for %.0fs (>= %ds); triggering /internal/idle-stop.",
                    idle_elapsed,
                    idle_sec_limit,
                )
                await _trigger_idle_stop(ctrl_url, int_secret)

    async def _run_job_task(rec: JobRecord) -> None:
        loop = asyncio.get_running_loop()

        def notify_progress(pct: float, detail: str) -> None:
            rec.pct = float(pct)
            rec.detail = detail
            loop.call_soon_threadsafe(_notify_job_updated, rec)

        try:
            if rec.cancelled:
                return
            async with gpu_semaphore:
                if rec.cancelled:
                    return
                touch_activity()
                rec.status = "running"
                rec.started_at = time.monotonic()
                rec.pct = max(rec.pct, 18.0)
                rec.detail = "Separating music on Colab GPU..."
                _notify_job_updated(rec)
                logger.info("Job %s started (preset=%s, quality=%s)", rec.job_id, rec.preset, rec.quality)
                t0 = time.monotonic()
                assert rec.input_path is not None and rec.output_path is not None

                sep_kwargs: dict[str, Any] = {
                    "input_path": rec.input_path,
                    "output_path": rec.output_path,
                    "preset": rec.preset,
                    "sfx_gain": rec.sfx_gain,
                    "loudnorm": rec.loudnorm,
                    "quality": rec.quality,
                    "on_progress": notify_progress,
                }
                try:
                    sig = inspect.signature(sep_runner)
                    if "vad_gate" in sig.parameters or any(
                        p.kind == inspect.Parameter.VAR_KEYWORD
                        for p in sig.parameters.values()
                    ):
                        sep_kwargs["vad_gate"] = rec.vad_gate
                except (TypeError, ValueError):
                    pass

                model_used, gpu_name = await asyncio.to_thread(
                    sep_runner,
                    **sep_kwargs,
                )
                rec.model_used = model_used
                rec.gpu_name = gpu_name or _get_gpu_name()
                rec.elapsed_sec = round(time.monotonic() - t0, 2)
                rec.pct = 100.0
                rec.detail = "Done"
                rec.status = "done"
                rec.finished_at = time.monotonic()
                logger.info("Job %s done in %.2fs (%s)", rec.job_id, rec.elapsed_sec, rec.model_used)
                touch_activity()
                _notify_job_updated(rec)

                if rec.push_token and rec.push_origin:
                    await _send_web_push_notification(
                        rec.push_origin,
                        rec.push_token,
                        rec.title,
                        rec.elapsed_sec,
                        allowed_origins=origins,
                    )
        except Exception as exc:
            logger.exception("Job %s failed: %s", rec.job_id, exc)
            rec.status = "error"
            rec.error = str(exc) or "Separation failed on Colab GPU"
            rec.detail = rec.error
            rec.finished_at = time.monotonic()
            touch_activity()
            _notify_job_updated(rec)
        finally:
            if rec.input_path and rec.input_path.is_file():
                try:
                    rec.input_path.unlink()
                except OSError:
                    pass

    def _active_job_age_sec() -> int:
        now = time.monotonic()
        ages = [
            int(now - j.started_at)
            for j in jobs.values()
            if j.status == "running" and j.started_at > 0
        ]
        return max(ages) if ages else 0

    @app.get("/health")
    async def health() -> dict[str, Any]:
        active = count_active_jobs()
        queued = sum(1 for j in jobs.values() if j.status == "queued")
        idle_elapsed = max(0, int(time.monotonic() - activity_state["last_activity_ts"]))
        return {
            "ok": True,
            "bootId": boot_id,
            "pid": os.getpid(),
            "gpuName": _get_gpu_name(),
            "gpuTier": os.environ.get("YTCLEAN_GPU_TIER", ""),
            "modelReady": bool("roformer_sep" in _MODEL_STATE or "dbs_tiger_model" in _MODEL_STATE),
            "roformerReady": "roformer_sep" in _MODEL_STATE,
            "vadReady": "silero_vad" in _MODEL_STATE,
            "activeJobs": active,
            "activeJobAgeSec": _active_job_age_sec(),
            "queueDepth": queued,
            "idleSec": idle_elapsed,
            "idleTimeoutSec": idle_sec_limit,
        }

    @app.get("/auth")
    async def check_auth(request: Request) -> dict[str, Any]:
        require_session_token(request)
        touch_activity()
        active = count_active_jobs()
        queued = sum(1 for j in jobs.values() if j.status == "queued")
        return {
            "ok": True,
            "bootId": boot_id,
            "pid": os.getpid(),
            "gpuName": _get_gpu_name(),
            "modelReady": bool("roformer_sep" in _MODEL_STATE or "dbs_tiger_model" in _MODEL_STATE),
            "roformerReady": "roformer_sep" in _MODEL_STATE,
            "vadReady": "silero_vad" in _MODEL_STATE,
            "activeJobs": active,
            "activeJobAgeSec": _active_job_age_sec(),
            "queueDepth": queued,
        }

    @app.post("/jobs", status_code=202)
    async def submit_job(
        request: Request,
        file: UploadFile = File(...),
        preset: str = Form("speech_sfx"),
        sfx_gain: float = Form(1.0),
        loudnorm: bool = Form(True),
        vad_gate: bool = Form(True),
        quality: str = Form("fast"),
        push_token: str | None = Form(None),
        push_origin: str | None = Form(None),
        title: str | None = Form(None),
    ) -> dict[str, Any]:
        require_session_token(request)
        touch_activity()
        prune_old_jobs()

        job_id = uuid.uuid4().hex[:12]
        work_dir = JOBS_ROOT / job_id
        work_dir.mkdir(parents=True, exist_ok=True)
        suffix = Path(file.filename or "audio.m4a").suffix or ".m4a"
        in_path = work_dir / f"input{suffix}"
        out_path = work_dir / "clean.m4a"

        total_bytes = 0
        try:
            with in_path.open("wb") as dst:
                while True:
                    chunk = await file.read(1024 * 512)
                    if not chunk:
                        break
                    total_bytes += len(chunk)
                    if total_bytes > MAX_UPLOAD_BYTES:
                        raise HTTPException(
                            status_code=413, detail="Uploaded audio exceeds limit."
                        )
                    dst.write(chunk)
        except Exception:
            shutil.rmtree(work_dir, ignore_errors=True)
            raise

        if total_bytes == 0:
            shutil.rmtree(work_dir, ignore_errors=True)
            raise HTTPException(status_code=400, detail="Uploaded audio file is empty.")

        norm_preset = "speech_only" if preset == "speech_only" else "speech_sfx"
        norm_quality = "studio" if quality == "studio" else "fast"
        rec = JobRecord(
            job_id=job_id,
            preset=norm_preset,
            sfx_gain=max(0.0, min(1.5, float(sfx_gain))),
            loudnorm=bool(loudnorm),
            vad_gate=bool(vad_gate),
            quality=norm_quality,
            title=(title or file.filename or "Clean audio")[:120],
            push_token=push_token.strip() if push_token else None,
            push_origin=push_origin.strip() if push_origin else None,
            input_path=in_path,
            output_path=out_path,
            work_dir=work_dir,
            gpu_name=_get_gpu_name(),
        )
        async with state_lock:
            jobs[job_id] = rec
            fifo_order.append(job_id)
            q_pos = queue_position_for(job_id)
            rec.detail = (
                f"Queued (#{q_pos + 1} in GPU queue)..."
                if q_pos > 0
                else "Separating music on Colab GPU..."
            )

        task = asyncio.create_task(_run_job_task(rec))
        bg_tasks.add(task)
        task.add_done_callback(bg_tasks.discard)

        return {
            "jobId": job_id,
            "status": rec.status,
            "queuePosition": q_pos,
            "gpuName": rec.gpu_name,
        }

    def _serialize_job(rec: JobRecord) -> dict[str, Any]:
        return {
            "jobId": rec.job_id,
            "status": rec.status,
            "pct": round(rec.pct, 1),
            "detail": rec.detail,
            "queuePosition": queue_position_for(rec.job_id),
            "elapsedSec": rec.elapsed_sec,
            "modelUsed": rec.model_used,
            "gpuName": rec.gpu_name or _get_gpu_name(),
            "error": rec.error or None,
        }

    @app.get("/jobs/{job_id}")
    async def get_job_status(job_id: str, request: Request) -> dict[str, Any]:
        require_session_token(request)
        touch_activity()
        rec = jobs.get(job_id)
        if not rec:
            raise HTTPException(status_code=404, detail="Job not found or expired.")
        return _serialize_job(rec)

    @app.delete("/jobs/{job_id}")
    async def cancel_job(job_id: str, request: Request) -> dict[str, Any]:
        require_session_token(request)
        touch_activity()
        rec = jobs.get(job_id)
        if not rec:
            raise HTTPException(status_code=404, detail="Job not found or expired.")
        rec.cancelled = True
        if rec.status == "queued":
            rec.status = "error"
            rec.error = "Cancelled"
            rec.detail = "Cancelled"
            rec.finished_at = time.monotonic()
            _notify_job_updated(rec)
            if rec.input_path and rec.input_path.is_file():
                try:
                    rec.input_path.unlink()
                except OSError:
                    pass
        return {"ok": True, "jobId": job_id, "status": rec.status}

    @app.get("/jobs/{job_id}/events")
    async def stream_job_events(job_id: str, request: Request) -> StreamingResponse:
        require_session_token(request)
        touch_activity()
        rec = jobs.get(job_id)
        if not rec:
            raise HTTPException(status_code=404, detail="Job not found or expired.")

        async def event_stream():
            sub_ev = asyncio.Event()
            rec.subscribers.append(sub_ev)
            try:
                # 2 KB padding flushes Cloudflare / iOS WebKit SSE stream buffers immediately
                yield f": {' ' * 2048}\n\n"
                while True:
                    sub_ev.clear()
                    touch_activity()
                    payload = json.dumps(_serialize_job(rec))
                    evt_name = rec.status if rec.status in ("done", "error") else "progress"
                    yield f"event: {evt_name}\ndata: {payload}\n\n"
                    if rec.status in ("done", "error"):
                        break
                    try:
                        await asyncio.wait_for(sub_ev.wait(), timeout=8.0)
                    except asyncio.TimeoutError:
                        yield ": heartbeat\n\n"
            finally:
                if sub_ev in rec.subscribers:
                    rec.subscribers.remove(sub_ev)

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache, no-transform",
                "X-Accel-Buffering": "no",
                "Cross-Origin-Resource-Policy": "cross-origin",
            },
        )

    @app.get("/jobs/{job_id}/result.m4a")
    async def download_job_result(job_id: str, request: Request) -> FileResponse:
        require_session_token(request)
        touch_activity()
        rec = jobs.get(job_id)
        if not rec:
            raise HTTPException(status_code=404, detail="Job not found or expired.")
        if rec.status == "error":
            raise HTTPException(status_code=500, detail=rec.error or "Job failed.")
        if rec.status != "done" or not rec.output_path or not rec.output_path.is_file():
            raise HTTPException(status_code=409, detail="Job output is not ready yet.")
        return FileResponse(
            path=str(rec.output_path),
            media_type="audio/mp4",
            filename=f"{job_id}_clean.m4a",
            headers={
                "X-Model-Used": rec.model_used,
                "X-Gpu-Name": rec.gpu_name or _get_gpu_name(),
                "X-Elapsed-Sec": str(rec.elapsed_sec),
                "Cross-Origin-Resource-Policy": "cross-origin",
            },
        )

    return app


app = create_tunnel_app()
