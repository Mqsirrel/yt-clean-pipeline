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

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

try:
    from gpu_separation_engine import (
        apply_mid_side_music_clean_torch,
        apply_music_cross_inhibit_mix_torch,
        classify_chunk_music_activity,
        fuse_dual_roformer_complex_torch,
        resolve_cloud_preset_plan,
        run_roformer_batched,
        run_silero_vad_batched,
        scan_music_slices,
        sdpa_inference_context,
        stitch_sliced_separation,
    )
except Exception:  # pragma: no cover - optional fallback when loaded isolated
    apply_mid_side_music_clean_torch = None  # type: ignore[assignment]
    apply_music_cross_inhibit_mix_torch = None  # type: ignore[assignment]
    classify_chunk_music_activity = None  # type: ignore[assignment]
    fuse_dual_roformer_complex_torch = None  # type: ignore[assignment]
    resolve_cloud_preset_plan = None  # type: ignore[assignment]
    run_roformer_batched = None  # type: ignore[assignment]
    run_silero_vad_batched = None  # type: ignore[assignment]
    scan_music_slices = None  # type: ignore[assignment]
    sdpa_inference_context = None  # type: ignore[assignment]
    stitch_sliced_separation = None  # type: ignore[assignment]

DBS_TIGER_MODEL_ID = "JusperLee/DBS-TIGER-DnR"
ROFORMER_MODEL_NAME = "vocals_mel_band_roformer.ckpt"
VIPERX_BS_ROFORMER_NAME = "model_bs_roformer_ep_317_sdr_12.9755.ckpt"
BLEEDLESS_ROFORMER_NAME = "mel_band_roformer_bleedless_v4.ckpt"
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
    smart_bypass: bool = True
    restore_voice: bool = False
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


def _ensure_dbs_tiger_installed() -> None:
    dbs_spec = "git+https://github.com/JusperLee/Dynamic-Band-Splitting.git"
    uv_bin = shutil.which("uv")
    cmds = (
        [[uv_bin, "pip", "install", "--system", "--quiet", "--no-deps", dbs_spec]]
        if uv_bin
        else []
    ) + [[sys.executable, "-m", "pip", "install", "-q", "--no-deps", dbs_spec]]
    last_err = ""
    for cmd in cmds:
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode == 0:
            return
        last_err = proc.stderr[-400:]
    raise RuntimeError(f"Failed to install Dynamic-Band-Splitting: {last_err}")


def _load_dbs_tiger_model() -> tuple[Any, Any, Any]:
    import torch  # type: ignore[import-not-found]

    _configure_cuda_fast_math(torch)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with _TIGER_LOCK:
        try:
            from dbs.models import DBSTIGER  # type: ignore[import-not-found]
        except ImportError:
            _ensure_dbs_tiger_installed()
            from dbs.models import DBSTIGER  # type: ignore[import-not-found]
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
            "-threads",
            "0",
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


def compute_speech_gated_rms(
    audio: Any,
    sample_rate: int = 44100,
    gate_db: float = -45.0,
) -> float:
    """Measure RMS over 20 ms blocks above `gate_db`, falling back to ungated RMS."""
    import numpy as np  # type: ignore[import-not-found]

    arr = np.asarray(audio, dtype=np.float32)
    if arr.size == 0:
        return 0.0
    arr_2d = arr[None, :] if arr.ndim == 1 else arr
    n_ch, n_samples = arr_2d.shape
    if n_samples == 0:
        return 0.0

    block_len = max(1, int(round(max(8000, int(sample_rate)) * 0.02)))
    n_full = n_samples // block_len
    gate_pow = float(10.0 ** (gate_db / 10.0))

    gated_sum_sq = 0.0
    gated_count = 0
    total_sum_sq = 0.0
    total_count = n_ch * n_samples

    if n_full > 0:
        main = arr_2d[:, : n_full * block_len].reshape(n_ch, n_full, block_len)
        block_pow = np.mean(main * main, axis=(0, 2), dtype=np.float64)
        total_sum_sq += float(np.sum(block_pow)) * (n_ch * block_len)
        mask = block_pow >= gate_pow
        if np.any(mask):
            gated_sum_sq += float(np.sum(block_pow[mask])) * (n_ch * block_len)
            gated_count += int(np.sum(mask)) * (n_ch * block_len)

    rem = n_samples - n_full * block_len
    if rem > 0:
        tail = arr_2d[:, n_full * block_len :]
        tail_pow = float(np.mean(tail * tail, dtype=np.float64))
        total_sum_sq += tail_pow * (n_ch * rem)
        if tail_pow >= gate_pow:
            gated_sum_sq += tail_pow * (n_ch * rem)
            gated_count += n_ch * rem

    if gated_count > 0:
        return float(np.sqrt(gated_sum_sq / gated_count))
    if total_count > 0:
        return float(np.sqrt(total_sum_sq / total_count))
    return 0.0


def apply_transparent_limiter(
    audio: Any,
    ceiling: float = 0.95,
    knee: float = 0.85,
) -> Any:
    """Leave samples below `knee` 100% linear while smoothly limiting peaks below `ceiling`."""
    import numpy as np  # type: ignore[import-not-found]

    arr = np.asarray(audio, dtype=np.float32)
    if arr.size == 0:
        return arr
    peak = float(np.max(np.abs(arr)))
    if peak <= ceiling:
        return arr

    k = min(float(knee), float(ceiling) - 1e-4)
    headroom = max(1e-6, float(ceiling) - k)
    out = arr.copy()
    abs_arr = np.abs(out)
    over = abs_arr > k
    if np.any(over):
        compressed = k + headroom * np.tanh((abs_arr[over] - k) / headroom)
        out[over] = np.sign(out[over]) * compressed
    return out.astype(np.float32, copy=False)


def _stft_channel_np(x: Any, n_fft: int, hop: int, win: Any) -> Any:
    import numpy as np  # type: ignore[import-not-found]

    n = int(x.shape[0])
    pad = n_fft // 2
    t_frames = 1 + n // hop
    total_len = (t_frames - 1) * hop + n_fft
    pad_right = max(0, total_len - (n + pad))
    padded = np.pad(x, (pad, pad_right), mode="reflect" if n > 1 else "constant")
    frames = np.lib.stride_tricks.sliding_window_view(padded, n_fft)[::hop][:t_frames]
    return np.fft.rfft(frames * win, axis=-1)


def _istft_channel_np(
    spec: Any, n_samples: int, n_fft: int, hop: int, win: Any, win_sq: Any
) -> Any:
    import numpy as np  # type: ignore[import-not-found]

    t_frames = int(spec.shape[0])
    pad = n_fft // 2
    out_len = (t_frames - 1) * hop + n_fft
    frames_out = np.fft.irfft(spec, n=n_fft, axis=-1).astype(np.float32) * win
    ola = np.zeros(out_len, dtype=np.float32)
    env = np.zeros(out_len, dtype=np.float32)
    if n_fft % hop == 0:
        n_phases = n_fft // hop
        for p in range(n_phases):
            sub = frames_out[p::n_phases]
            k = int(sub.shape[0])
            if k == 0:
                continue
            start = p * hop
            end = start + k * n_fft
            ola_view = ola[start:end].reshape(k, n_fft)
            ola_view += sub
            env_view = env[start:end].reshape(k, n_fft)
            env_view += win_sq
    else:
        for t in range(t_frames):
            pos = t * hop
            ola[pos : pos + n_fft] += frames_out[t]
            env[pos : pos + n_fft] += win_sq
    seg_ola = ola[pad : pad + n_samples]
    seg_env = env[pad : pad + n_samples]
    return np.where(seg_env > 1e-8, seg_ola / np.maximum(seg_env, 1e-8), 0.0).astype(
        np.float32, copy=False
    )


def apply_music_cross_inhibit_mix(
    speech: Any,
    effects: Any,
    music: Any | None,
    sfx_gain: float = 1.0,
    inhibit: float = 1.5,
) -> Any:
    """Suppress music-correlated bleed inside `effects` using `music` stem power before mixing."""
    import numpy as np  # type: ignore[import-not-found]

    sp = np.asarray(speech, dtype=np.float32)
    gain = max(0.0, min(1.5, float(sfx_gain)))
    if gain <= 0.0:
        return sp.astype(np.float32, copy=False)

    fx = np.asarray(effects, dtype=np.float32)
    if music is None or inhibit <= 0.0 or sp.shape[-1] < 64:
        return (sp + fx * gain).astype(np.float32, copy=False)

    mu = np.asarray(music, dtype=np.float32)
    was_1d = sp.ndim == 1
    sp_2d = sp[None, :] if was_1d else sp
    fx_2d = fx[None, :] if fx.ndim == 1 else fx
    mu_2d = mu[None, :] if mu.ndim == 1 else mu

    n_ch, n_samples = sp_2d.shape
    n_fft = 2048
    hop = 512

    if n_samples >= n_fft:
        try:
            import torch  # type: ignore[import-not-found]

            if torch.cuda.is_available():
                dev = torch.device("cuda")
                with torch.inference_mode():
                    win_t = torch.hann_window(n_fft, periodic=True, device=dev, dtype=torch.float32)
                    fx_idx = [min(ch, fx_2d.shape[0] - 1) for ch in range(n_ch)]
                    mu_idx = [min(ch, mu_2d.shape[0] - 1) for ch in range(n_ch)]
                    fx_t = torch.as_tensor(np.ascontiguousarray(fx_2d[fx_idx]), device=dev, dtype=torch.float32)
                    mu_t = torch.as_tensor(np.ascontiguousarray(mu_2d[mu_idx]), device=dev, dtype=torch.float32)
                    e_spec = torch.stft(fx_t, n_fft, hop_length=hop, window=win_t, return_complex=True)
                    m_spec = torch.stft(mu_t, n_fft, hop_length=hop, window=win_t, return_complex=True)
                    e_pow = e_spec.real * e_spec.real + e_spec.imag * e_spec.imag
                    m_pow = m_spec.real * m_spec.real + m_spec.imag * m_spec.imag
                    mask = e_pow / (e_pow + float(inhibit) * m_pow + 1e-8)
                    cleaned_fx_t = torch.istft(e_spec * mask, n_fft, hop_length=hop, window=win_t, length=n_samples)
                    sp_t = torch.as_tensor(np.ascontiguousarray(sp_2d), device=dev, dtype=torch.float32)
                    mixed_np = (sp_t + cleaned_fx_t * gain).detach().cpu().numpy().astype(np.float32, copy=False)
                    return mixed_np[0] if was_1d else mixed_np
        except Exception:
            pass

    win = (0.5 - 0.5 * np.cos((2.0 * np.pi * np.arange(n_fft)) / n_fft)).astype(np.float32)
    win_sq = win * win

    cleaned_fx = np.empty_like(fx_2d, dtype=np.float32)
    for ch in range(n_ch):
        fx_ch = fx_2d[min(ch, fx_2d.shape[0] - 1)]
        mu_ch = mu_2d[min(ch, mu_2d.shape[0] - 1)]
        e_spec = _stft_channel_np(fx_ch, n_fft, hop, win)
        m_spec = _stft_channel_np(mu_ch, n_fft, hop, win)
        e_pow = e_spec.real * e_spec.real + e_spec.imag * e_spec.imag
        m_pow = m_spec.real * m_spec.real + m_spec.imag * m_spec.imag
        mask = e_pow / (e_pow + float(inhibit) * m_pow + 1e-8)
        cleaned_fx[ch] = _istft_channel_np(e_spec * mask, n_samples, n_fft, hop, win, win_sq)

    mixed = sp_2d + cleaned_fx * gain
    return (mixed[0] if was_1d else mixed).astype(np.float32, copy=False)


def apply_mid_side_music_clean(
    stereo: Any,
    sample_rate: int = 44100,
    hp_hz: float = 80.0,
    side_atten: float = 0.45,
) -> Any:
    """Apply 80 Hz sub-bass high-pass + >160 Hz Side attenuation when Mid dominates (> 6 dB)."""
    import numpy as np  # type: ignore[import-not-found]

    arr = np.asarray(stereo, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] != 2 or arr.shape[1] < 64:
        return arr.astype(np.float32, copy=False)

    n_samples = int(arr.shape[1])
    n_fft = 2048
    hop = 512

    if n_samples >= n_fft:
        try:
            import torch  # type: ignore[import-not-found]

            if torch.cuda.is_available():
                dev = torch.device("cuda")
                with torch.inference_mode():
                    win_t = torch.hann_window(n_fft, periodic=True, device=dev, dtype=torch.float32)
                    lr = torch.as_tensor(np.ascontiguousarray(arr), device=dev, dtype=torch.float32)
                    mid = 0.5 * (lr[0] + lr[1])
                    side = 0.5 * (lr[0] - lr[1])
                    ms_spec = torch.stft(
                        torch.stack([mid, side], dim=0), n_fft, hop_length=hop, window=win_t, return_complex=True
                    )
                    m_spec, s_spec = ms_spec[0], ms_spec[1]
                    freqs = torch.fft.rfftfreq(n_fft, d=1.0 / max(8000, int(sample_rate)), device=dev)
                    hp_mask = torch.zeros_like(freqs, dtype=torch.float32)
                    if hp_hz > 0:
                        hp_mask[1:] = 1.0 / torch.sqrt(1.0 + (float(hp_hz) / freqs[1:]) ** 4)
                    else:
                        hp_mask[:] = 1.0
                    m_pow = m_spec.real * m_spec.real + m_spec.imag * m_spec.imag
                    s_pow = s_spec.real * s_spec.real + s_spec.imag * s_spec.imag
                    hf_mask = (freqs >= 160.0)[:, None]
                    mid_dom = torch.where(
                        hf_mask & (m_pow > 4.0 * s_pow),
                        1.0 - float(side_atten),
                        1.0,
                    )
                    cleaned_ms = torch.stack(
                        [m_spec * hp_mask[:, None], s_spec * (hp_mask[:, None] * mid_dom)], dim=0
                    )
                    y_ms = torch.istft(cleaned_ms, n_fft, hop_length=hop, window=win_t, length=n_samples)
                    out_t = torch.stack([y_ms[0] + y_ms[1], y_ms[0] - y_ms[1]], dim=0)
                    return out_t.detach().cpu().numpy().astype(np.float32, copy=False)
        except Exception:
            pass

    win = (0.5 - 0.5 * np.cos((2.0 * np.pi * np.arange(n_fft)) / n_fft)).astype(np.float32)
    win_sq = win * win

    mid = 0.5 * (arr[0] + arr[1])
    side = 0.5 * (arr[0] - arr[1])
    m_spec = _stft_channel_np(mid, n_fft, hop, win)
    s_spec = _stft_channel_np(side, n_fft, hop, win)

    freqs = np.fft.rfftfreq(n_fft, d=1.0 / max(8000, int(sample_rate)))
    hp_mask = np.zeros_like(freqs, dtype=np.float32)
    if hp_hz > 0:
        hp_mask[1:] = 1.0 / np.sqrt(1.0 + (float(hp_hz) / freqs[1:]) ** 4)
    else:
        hp_mask[:] = 1.0

    m_pow = m_spec.real * m_spec.real + m_spec.imag * m_spec.imag
    s_pow = s_spec.real * s_spec.real + s_spec.imag * s_spec.imag
    hf_mask = (freqs >= 160.0)[None, :]
    mid_dom = np.where(hf_mask & (m_pow > 4.0 * s_pow), 1.0 - float(side_atten), 1.0).astype(
        np.float32
    )

    m_clean = _istft_channel_np(m_spec * hp_mask[None, :], n_samples, n_fft, hop, win, win_sq)
    s_clean = _istft_channel_np(
        s_spec * (hp_mask[None, :] * mid_dom), n_samples, n_fft, hop, win, win_sq
    )
    out = np.empty((2, n_samples), dtype=np.float32)
    out[0] = m_clean + s_clean
    out[1] = m_clean - s_clean
    return out


def _is_mono_like_ch_first(arr: Any, atol: float = 0.015) -> bool:
    import numpy as np  # type: ignore[import-not-found]

    if arr.ndim == 1 or arr.shape[0] <= 1:
        return True
    if arr.shape[1] > 32 and not np.allclose(arr[0, ::16], arr[1, ::16], atol=atol):
        return False
    return bool(np.allclose(arr[0], arr[1], atol=atol))


def resolve_output_aac_profile(
    stereo_ch_first: Any, *, preset: str, quality: str = "balanced"
) -> tuple[str, bool]:
    """Select compact AAC bitrate & channel layout (cut cloud download size without quality loss)."""
    import numpy as np  # type: ignore[import-not-found]

    q = (quality or "balanced").strip().lower()
    if preset == "speech_only":
        if q in {"high", "studio"}:
            return ("160k", False)
        arr = np.asarray(stereo_ch_first, dtype=np.float32)
        return ("96k", True) if _is_mono_like_ch_first(arr) else ("112k", False)
    if q in {"high", "studio"}:
        return ("192k", False)
    return ("128k", False)


def _normalize_and_encode_m4a(
    stereo_ch_first: Any,
    sample_rate: int,
    dst_m4a: Path,
    loudnorm: bool,
    *,
    bitrate: str = "192k",
    mono: bool = False,
) -> None:
    """Single-pass speech-gated RMS loudness targeting (-18 dBFS) + transparent limiter + AAC pipe."""
    import numpy as np  # type: ignore[import-not-found]

    audio = stereo_ch_first.astype(np.float32, copy=True)
    if loudnorm and audio.size > 0:
        rms = compute_speech_gated_rms(audio, sample_rate=sample_rate, gate_db=-45.0)
        if rms > 1e-6:
            mean_db = 20.0 * float(np.log10(rms))
            if mean_db > -70.0:
                gain_db = max(-6.0, min(12.0, -18.0 - mean_db))
                audio *= float(10.0 ** (gain_db / 20.0))

    audio = apply_transparent_limiter(audio, ceiling=0.95, knee=0.85)

    if mono and audio.ndim == 2 and audio.shape[0] >= 2:
        mono_arr = 0.5 * (audio[0] + audio[1])
        interleaved = np.clip(mono_arr, -1.0, 1.0).astype(np.float32, copy=False)
        ac_str = "1"
    elif audio.ndim == 1:
        interleaved = np.clip(audio, -1.0, 1.0).astype(np.float32, copy=False)
        ac_str = "1"
    else:
        interleaved = np.ascontiguousarray(
            np.clip(audio[:2].T, -1.0, 1.0), dtype=np.float32
        )
        ac_str = "2"
    interleaved = np.ascontiguousarray(interleaved, dtype=np.float32)
    dst_m4a.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-threads",
            "0",
            "-f",
            "f32le",
            "-ar",
            str(sample_rate),
            "-ac",
            ac_str,
            "-i",
            "pipe:0",
            "-c:a",
            "aac",
            "-b:a",
            bitrate,
            "-movflags",
            "+faststart",
            str(dst_m4a),
        ],
        input=memoryview(interleaved),
        capture_output=True,
    )
    if proc.returncode != 0 or not dst_m4a.is_file():
        stderr = proc.stderr.decode("utf-8", errors="replace")[-400:]
        raise RuntimeError(f"ffmpeg AAC encode failed: {stderr}")


def _transcode_m4a_to_opus(src_m4a: Path, dst_opus: Path) -> Path:
    """Transcode clean .m4a output to compact 96 kbps Ogg/Opus for fast mobile transfer."""
    dst_opus.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(src_m4a),
            "-c:a",
            "libopus",
            "-b:a",
            "96k",
            "-vbr",
            "on",
            str(dst_opus),
        ],
        capture_output=True,
    )
    if proc.returncode != 0 or not dst_opus.is_file():
        stderr = proc.stderr.decode("utf-8", errors="replace")[-400:]
        raise RuntimeError(f"ffmpeg Opus encode failed: {stderr}")
    return dst_opus


def _separate_with_dbs_tiger(
    *,
    input_path: Path,
    output_path: Path,
    preset: str,
    sfx_gain: float,
    loudnorm: bool,
    vad_gate: bool = True,
    smart_bypass: bool = True,
    on_progress: ProgressHook | None = None,
) -> tuple[str, str]:
    import numpy as np  # type: ignore[import-not-found]

    if on_progress:
        on_progress(22.0, "Decoding audio on GPU node...")
    audio_np, sr = _decode_audio_f32le(input_path, sample_rate=44100)
    mix_ch_first = audio_np.T.astype(np.float32, copy=False)

    slice_scan = None
    use_slicing = False
    work_ch_first = mix_ch_first
    if smart_bypass and scan_music_slices is not None and stitch_sliced_separation is not None:
        slice_scan = scan_music_slices(mix_ch_first, sr, preset=preset)
        if slice_scan.total_sec >= 2.0 and len(slice_scan.separate_spans) == 0:
            if on_progress:
                on_progress(89.0, "Pure speech detected; encoding lossless track...")
            stitched = stitch_sliced_separation(mix_ch_first, [], slice_scan, mute_db=-52.0)
            bitrate, is_mono = resolve_output_aac_profile(
                stitched, preset=preset, quality="balanced"
            )
            _normalize_and_encode_m4a(
                stitched, sr, output_path, loudnorm=loudnorm, bitrate=bitrate, mono=is_mono
            )
            return f"{DBS_TIGER_MODEL_ID}:mad_bypass", _get_gpu_name()
        if slice_scan.total_sec >= 2.0 and slice_scan.music_bearing_sec < slice_scan.total_sec * 0.88:
            work_ch_first = np.concatenate(
                [mix_ch_first[:, s:e] for s, e in slice_scan.separate_spans], axis=1
            ).astype(np.float32, copy=False)
            use_slicing = True

    if on_progress:
        on_progress(28.0, "Loading warm DBS-TIGER-DnR model...")
    model, device, torch = _load_dbs_tiger_model()
    gpu_name = _get_gpu_name()

    is_mono_like = _is_mono_like_ch_first(work_ch_first)
    run_channels = 1 if is_mono_like else 2
    audio_work_ch = work_ch_first[:1] if is_mono_like else work_ch_first[:2]

    length_init = int(audio_work_ch.shape[-1])
    chunk_size = int(6.0 * sr)
    hop = int(4.2 * sr)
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
        batch_size = 24 if vram_gb >= 20.0 else 16
    else:
        batch_size = 2

    # CPU-side silence filtering avoids per-chunk GPU->CPU synchronization stalls
    active_specs: list[tuple[int, int, int]] = []
    for ch in range(run_channels):
        for start in starts:
            end = min(length_init, start + chunk_size)
            valid = end - start
            seg_cpu = audio_work_ch[ch, start:end]
            rms_sq = float(np.mean(seg_cpu * seg_cpu)) if valid > 0 else 0.0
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
            active_specs.append((ch, start, valid))

    mix = torch.from_numpy(np.ascontiguousarray(audio_work_ch)).to(device)  # [C, T]
    amp_dtype = _cuda_amp_dtype(torch)
    total_items = max(1, len(active_specs))
    if on_progress:
        on_progress(32.0, "Separating music on Colab GPU...")

    oom_exc = getattr(torch.cuda, "OutOfMemoryError", RuntimeError)
    idx = 0
    cur_batch = max(1, batch_size)
    with (
        torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")),
        torch.inference_mode(),
    ):
        while idx < len(active_specs):
            batch = active_specs[idx : idx + cur_batch]
            pieces = []
            for ch, start, valid in batch:
                piece = mix[ch, start : start + valid]
                if valid < chunk_size:
                    piece = torch.nn.functional.pad(piece, (0, chunk_size - valid))
                pieces.append(piece)
            arr_t = torch.stack(pieces, dim=0).unsqueeze(1)
            try:
                out = model(arr_t)
            except oom_exc as exc:
                is_oom = "out of memory" in str(exc).lower() or (
                    hasattr(torch.cuda, "OutOfMemoryError")
                    and isinstance(exc, torch.cuda.OutOfMemoryError)
                )
                if is_oom and cur_batch > 1:
                    del arr_t, pieces
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                    cur_batch = max(1, cur_batch // 2)
                    continue
                raise
            if isinstance(out, (tuple, list)):
                out = out[0]
            out = out.float()
            for b_idx, (ch, start, valid) in enumerate(batch):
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
            idx += len(batch)
            if on_progress:
                done = min(total_items, idx)
                on_progress(32.0 + (done / total_items) * 53.0, "Separating music on Colab GPU...")

    result /= torch.clamp(counter, min=1e-8).view(1, 1, -1)
    result_np = result.cpu().numpy()
    del mix, result, counter, active_specs
    if device.type == "cuda":
        total_vram = torch.cuda.get_device_properties(0).total_memory
        if torch.cuda.memory_reserved(0) > 0.85 * total_vram:
            torch.cuda.empty_cache()

    music_stem = result_np[0]
    speech_stem = result_np[2]
    sfx_stem = result_np[1]
    if run_channels == 1:
        music_stem = np.repeat(music_stem, 2, axis=0)
        speech_stem = np.repeat(speech_stem, 2, axis=0)
        sfx_stem = np.repeat(sfx_stem, 2, axis=0)

    if preset == "speech_only":
        cleaned = apply_mid_side_music_clean(speech_stem, sr)
        mixed = apply_silero_vad_gate(cleaned, sr, floor_db=-52.0) if vad_gate else cleaned
    else:
        mixed = apply_music_cross_inhibit_mix(
            speech_stem, sfx_stem, music_stem, sfx_gain=sfx_gain, inhibit=1.5
        )

    if use_slicing and slice_scan is not None and stitch_sliced_separation is not None:
        slices_out: list[Any] = []
        cursor = 0
        for s, e in slice_scan.separate_spans:
            seg_len = e - s
            end_cur = min(int(mixed.shape[1]), cursor + seg_len)
            seg = mixed[:, cursor:end_cur]
            if seg.shape[1] < seg_len:
                seg = np.pad(seg, ((0, 0), (0, seg_len - seg.shape[1])))
            slices_out.append(seg)
            cursor += seg_len
        mixed = stitch_sliced_separation(mix_ch_first, slices_out, slice_scan, mute_db=-52.0)

    if on_progress:
        on_progress(87.0, "Encoding clean AAC audio...")
    bitrate, is_mono = resolve_output_aac_profile(mixed, preset=preset, quality="balanced")
    _normalize_and_encode_m4a(
        mixed, sr, output_path, loudnorm=loudnorm, bitrate=bitrate, mono=is_mono
    )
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
    stereo_ch_first: Any, sample_rate: int, floor_db: float = -52.0
) -> Any:
    """Apply Silero VAD v5 post-separation speech gate on stereo [2, T] audio."""
    import numpy as np  # type: ignore[import-not-found]

    if stereo_ch_first.size == 0 or sample_rate <= 0:
        return stereo_ch_first

    if float(np.max(np.abs(stereo_ch_first))) < 0.0018:
        return stereo_ch_first * float(10.0 ** (floor_db / 20.0))

    try:
        import torch  # type: ignore[import-not-found]
        from silero_vad import load_silero_vad  # type: ignore[import-not-found]
    except Exception:
        logger.info("silero_vad not installed; skipping post-separation VAD gate.")
        return stereo_ch_first

    with _VAD_LOCK:
        vad_model = _MODEL_STATE.get("silero_vad")
        if vad_model is None:
            try:
                vad_model = load_silero_vad(onnx=True)
            except Exception as exc:
                logger.warning(
                    "Silero VAD ONNX unavailable (%s); falling back to PyTorch JIT VAD.", exc
                )
                try:
                    vad_model = load_silero_vad(onnx=False)
                except Exception as jit_exc:
                    logger.warning("Silero VAD unavailable (%s); skipping VAD gate.", jit_exc)
                    return stereo_ch_first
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

    if run_silero_vad_batched is not None:
        probs = run_silero_vad_batched(mono_16k, vad_model)
    else:
        vad_model.reset_states()
        n_16k = int(mono_16k.shape[0])
        rem = n_16k % 512
        if rem != 0:
            mono_16k = np.pad(mono_16k, (0, 512 - rem))
        mono_t = torch.from_numpy(np.ascontiguousarray(mono_16k)).view(-1, 512)
        probs = []
        with torch.inference_mode():
            for frame in mono_t:
                p = float(vad_model(frame, 16000).item())
                probs.append(p)

    envelope = compute_vad_gain_curve(
        probs, num_samples=num_samples, sample_rate=sample_rate, floor_db=floor_db
    )
    return stereo_ch_first * envelope[None, :]


def _load_roformer_separator(
    out_dir: Path,
    model_filename: str = ROFORMER_MODEL_NAME,
    state_key: str = "roformer_sep",
    *,
    overlap: float | int = 2,
    batch_size: int | None = None,
) -> Any:
    import logging as py_logging
    import torch  # type: ignore[import-not-found]
    from audio_separator.separator import Separator  # type: ignore[import-not-found]

    _configure_cuda_fast_math(torch)
    as_dir = CACHE_ROOT / "models" / "audio_separator"
    as_dir.mkdir(parents=True, exist_ok=True)
    use_cuda = torch.cuda.is_available()
    if batch_size is not None and batch_size > 0:
        roformer_batch = int(batch_size)
    elif use_cuda:
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        roformer_batch = 12 if vram_gb >= 20.0 else 8
    else:
        roformer_batch = 2

    int_overlap = max(2, int(round(float(overlap))))
    want_compile = use_cuda and os.environ.get("YTCLEAN_ENABLE_TORCH_COMPILE", "0") == "1"

    with _ROFORMER_LOCK:
        sep = _MODEL_STATE.get(state_key)
        if sep is None:
            try:
                sig_params = set(inspect.signature(Separator.__init__).parameters)
            except (TypeError, ValueError):
                sig_params = set()

            use_native_fp16 = use_cuda and ("use_native_fp16" in sig_params)
            sep_kwargs: dict[str, Any] = {
                "log_level": py_logging.WARNING,
                "model_file_dir": str(as_dir),
                "output_dir": str(out_dir),
                "output_format": "WAV",
                "output_single_stem": "Vocals",
                "normalization_threshold": 0.95,
                "sample_rate": 44100,
                "use_autocast": bool(use_cuda and not use_native_fp16),
                "use_soundfile": True,
                "use_native_fp16": use_native_fp16,
                "use_torch_compile": want_compile,
                "mdxc_params": {
                    "batch_size": roformer_batch,
                    "overlap": int_overlap,
                    "segment_size": 256,
                    "override_model_segment_size": False,
                },
            }
            if sig_params:
                sep_kwargs = {k: v for k, v in sep_kwargs.items() if k in sig_params}

            for optional_key in (
                "use_torch_compile",
                "use_native_fp16",
                "use_soundfile",
                "output_single_stem",
                "mdxc_params",
            ):
                try:
                    sep = Separator(**sep_kwargs)
                    break
                except (TypeError, ValueError):
                    sep_kwargs.pop(optional_key, None)
            else:
                sep = Separator(**sep_kwargs)
            sep.load_model(model_filename=model_filename)
            _MODEL_STATE[state_key] = sep
            _MODEL_STATE["gpu_name"] = (
                torch.cuda.get_device_name(0) if use_cuda else "CPU"
            )
        else:
            sep.output_dir = str(out_dir)
            if getattr(sep, "model_instance", None) is not None:
                sep.model_instance.output_dir = str(out_dir)
                if hasattr(sep.model_instance, "overlap"):
                    sep.model_instance.overlap = int_overlap
        return sep


def _read_vocals_stereo(files: list[str], tmp_dir: Path, decoded_wav: Path) -> tuple[Any, int]:
    import numpy as np  # type: ignore[import-not-found]
    import soundfile as sf  # type: ignore[import-not-found]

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
    return stereo_ch_first, int(out_sr)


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
    quality: str = "balanced",
    smart_bypass: bool = True,
    on_progress: ProgressHook | None = None,
) -> tuple[str, str]:
    import numpy as np  # type: ignore[import-not-found]
    import soundfile as sf  # type: ignore[import-not-found]

    if on_progress:
        on_progress(24.0, "Loading Mel-Band RoFormer on Colab GPU...")
    shm_root = Path("/dev/shm")
    tmp_parent = output_path.parent
    try:
        if shm_root.is_dir() and shutil.disk_usage(shm_root).free >= 1024**3:
            tmp_parent = shm_root
    except OSError:
        tmp_parent = output_path.parent
    tmp_dir = Path(tempfile.mkdtemp(prefix="ytclean_rof_", dir=str(tmp_parent)))
    try:
        decoded_wav = tmp_dir / "input.wav"
        audio_np, sr = _decode_audio_f32le(input_path, sample_rate=44100)
        mix_ch_first = audio_np.T.astype(np.float32, copy=False)
        gpu_name = _get_gpu_name()

        plan = (
            resolve_cloud_preset_plan("speech_only", quality, smart_bypass=smart_bypass)
            if resolve_cloud_preset_plan is not None
            else None
        )
        plan_batch = int(plan.batch_size) if plan is not None else 8
        plan_overlap = (
            float(plan.overlap)
            if plan is not None
            else (1.35 if quality == "fast" else 3.0 if quality == "high" else 2.0)
        )

        slice_scan = None
        use_slicing = False
        gpu_mix = mix_ch_first
        if smart_bypass and scan_music_slices is not None and stitch_sliced_separation is not None:
            slice_scan = scan_music_slices(mix_ch_first, sr, preset="speech_only")
            if slice_scan.total_sec >= 2.0 and len(slice_scan.separate_spans) == 0:
                if on_progress:
                    on_progress(89.0, "Pure speech detected; encoding lossless track...")
                stitched = stitch_sliced_separation(mix_ch_first, [], slice_scan, mute_db=-52.0)
                bitrate, is_mono = resolve_output_aac_profile(
                    stitched, preset="speech_only", quality=quality
                )
                _normalize_and_encode_m4a(
                    stitched, sr, output_path, loudnorm=loudnorm, bitrate=bitrate, mono=is_mono
                )
                return f"{ROFORMER_MODEL_NAME}:mad_bypass", gpu_name
            if slice_scan.total_sec >= 2.0 and slice_scan.music_bearing_sec < slice_scan.total_sec * 0.88:
                gpu_mix = np.concatenate(
                    [mix_ch_first[:, s:e] for s, e in slice_scan.separate_spans], axis=1
                ).astype(np.float32, copy=False)
                use_slicing = True
        elif smart_bypass and classify_chunk_music_activity is not None:
            mad_act = classify_chunk_music_activity(mix_ch_first, sr, preset="speech_only")
            if mad_act == "passthrough":
                if on_progress:
                    on_progress(89.0, "Pure speech detected; encoding lossless track...")
                bitrate, is_mono = resolve_output_aac_profile(
                    mix_ch_first, preset="speech_only", quality=quality
                )
                _normalize_and_encode_m4a(
                    mix_ch_first, sr, output_path, loudnorm=loudnorm, bitrate=bitrate, mono=is_mono
                )
                return f"{ROFORMER_MODEL_NAME}:mad_bypass", gpu_name
            if mad_act == "mute":
                if on_progress:
                    on_progress(89.0, "Pure music detected; muting intro/outro...")
                muted = mix_ch_first * float(10.0 ** (-52.0 / 20.0))
                bitrate, is_mono = resolve_output_aac_profile(
                    muted, preset="speech_only", quality=quality
                )
                _normalize_and_encode_m4a(
                    muted, sr, output_path, loudnorm=False, bitrate=bitrate, mono=is_mono
                )
                return f"{ROFORMER_MODEL_NAME}:mad_mute", gpu_name

        load_stop, load_th = _start_progress_ticker(
            on_progress,
            start_pct=24.0,
            end_pct=36.0,
            label="Loading Mel-Band RoFormer on Colab GPU",
        )
        try:
            sep = _load_roformer_separator(
                tmp_dir, overlap=plan_overlap, batch_size=plan_batch
            )
        finally:
            load_stop.set()
            if load_th is not None:
                load_th.join(timeout=0.5)

        if on_progress:
            on_progress(38.0, "Separating vocals with Mel-Band RoFormer...")

        def _run_sep_model(sep_obj: Any, start_pct: float, end_pct: float, label: str) -> tuple[Any, int]:
            mi = getattr(sep_obj, "model_instance", None)
            if run_roformer_batched is not None and mi is not None:
                try:
                    voc = run_roformer_batched(
                        mi,
                        gpu_mix,
                        batch_size=plan_batch,
                        overlap=plan_overlap,
                        on_progress=(
                            lambda done, total: on_progress(
                                round(start_pct + (done / max(1, total)) * (end_pct - start_pct), 1),
                                f"{label} ({done}/{total})",
                            )
                        )
                        if on_progress
                        else None,
                    )
                    return voc, sr
                except Exception as batch_exc:
                    logger.info("In-memory batched RoFormer fallback to audio-separator (%s)", batch_exc)

            if not decoded_wav.is_file():
                sf.write(decoded_wav, gpu_mix.T, sr, format="WAV", subtype="FLOAT")
            sep_stop, sep_th = _start_progress_ticker(
                on_progress, start_pct=start_pct, end_pct=end_pct, label=label
            )
            try:
                ctx = sdpa_inference_context() if sdpa_inference_context is not None else None
                if ctx is not None:
                    with ctx:
                        files = sep_obj.separate(str(decoded_wav))
                else:
                    files = sep_obj.separate(str(decoded_wav))
            finally:
                sep_stop.set()
                if sep_th is not None:
                    sep_th.join(timeout=0.5)
            return _read_vocals_stereo(files, tmp_dir, decoded_wav)

        gpu_vocals, out_sr = _run_sep_model(
            sep, 38.0, 76.0, "Separating vocals with Mel-Band RoFormer"
        )
        used_model = ROFORMER_MODEL_NAME

        if quality == "studio" and fuse_dual_roformer_complex_torch is not None:
            try:
                if on_progress:
                    on_progress(72.0, "Studio Ensemble: fusing BS-RoFormer...")
                bs_sep = _load_roformer_separator(
                    tmp_dir,
                    model_filename=VIPERX_BS_ROFORMER_NAME,
                    state_key="bs_roformer_sep",
                    overlap=plan_overlap,
                    batch_size=max(2, plan_batch // 2),
                )
                bs_ch_first, _ = _run_sep_model(
                    bs_sep, 72.0, 81.0, "Studio Ensemble: fusing BS-RoFormer"
                )
                gpu_vocals = fuse_dual_roformer_complex_torch(gpu_mix, gpu_vocals, bs_ch_first)
                used_model = f"{ROFORMER_MODEL_NAME}+{VIPERX_BS_ROFORMER_NAME}"
            except Exception as exc:
                logger.warning(
                    "Studio BS-RoFormer ensemble unavailable (%s); using primary RoFormer.", exc
                )

        cleaned = (
            apply_mid_side_music_clean_torch(gpu_mix, gpu_vocals, sample_rate=out_sr)
            if apply_mid_side_music_clean_torch is not None
            else apply_mid_side_music_clean(gpu_vocals, out_sr)
        )
        if vad_gate:
            if on_progress:
                on_progress(82.0, "Removing residual music between talks (Silero VAD)...")
            gated = apply_silero_vad_gate(cleaned, out_sr, floor_db=-52.0)
        else:
            gated = cleaned

        if use_slicing and slice_scan is not None and stitch_sliced_separation is not None:
            slices_out: list[Any] = []
            cursor = 0
            for s, e in slice_scan.separate_spans:
                seg_len = e - s
                end_cur = min(int(gated.shape[1]), cursor + seg_len)
                seg = gated[:, cursor:end_cur]
                if seg.shape[1] < seg_len:
                    seg = np.pad(seg, ((0, 0), (0, seg_len - seg.shape[1])))
                slices_out.append(seg)
                cursor += seg_len
            final_audio = stitch_sliced_separation(
                mix_ch_first, slices_out, slice_scan, mute_db=-52.0
            )
        else:
            final_audio = gated

        if on_progress:
            on_progress(89.0, "Encoding clean AAC audio...")
        bitrate, is_mono = resolve_output_aac_profile(
            final_audio, preset="speech_only", quality=quality
        )
        _normalize_and_encode_m4a(
            final_audio, out_sr, output_path, loudnorm=loudnorm, bitrate=bitrate, mono=is_mono
        )
        return used_model, gpu_name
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
    smart_bypass: bool = True,
    restore_voice: bool = False,
    on_progress: ProgressHook | None = None,
) -> tuple[str, str]:
    """Run GPU separation: Mel-Band RoFormer (+Studio ensemble) for speech_only; DBS-TIGER/Bandit for speech_sfx."""
    if resolve_cloud_preset_plan is not None:
        _plan = resolve_cloud_preset_plan(
            preset, quality, restore_voice=restore_voice, smart_bypass=smart_bypass
        )
    if preset == "speech_only":
        has_audio_separator = True
        try:
            import audio_separator.separator  # type: ignore[import-not-found]  # noqa: F401
        except ImportError:
            has_audio_separator = False
            logger.info("audio_separator not installed; using warm DBS-TIGER-DnR + Silero VAD.")
        if has_audio_separator:
            return _separate_with_roformer(
                input_path=input_path,
                output_path=output_path,
                loudnorm=loudnorm,
                vad_gate=vad_gate,
                quality=quality,
                smart_bypass=smart_bypass,
                on_progress=on_progress,
            )
    return _separate_with_dbs_tiger(
        input_path=input_path,
        output_path=output_path,
        preset=preset,
        sfx_gain=sfx_gain,
        loudnorm=loudnorm,
        vad_gate=vad_gate,
        smart_bypass=smart_bypass,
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
        import concurrent.futures

        def _warm_vad() -> None:
            try:
                from silero_vad import load_silero_vad  # type: ignore[import-not-found]

                with _VAD_LOCK:
                    if "silero_vad" not in _MODEL_STATE:
                        try:
                            _MODEL_STATE["silero_vad"] = load_silero_vad(onnx=True)
                        except Exception:
                            _MODEL_STATE["silero_vad"] = load_silero_vad(onnx=False)
            except Exception as exc:
                logger.warning("VAD warmup skipped: %s", exc)

        def _warm_roformer() -> None:
            try:
                warm_dir = CACHE_ROOT / "warmup"
                warm_dir.mkdir(parents=True, exist_ok=True)
                sep = _load_roformer_separator(warm_dir)
                if (
                    os.environ.get("YTCLEAN_ENABLE_TORCH_COMPILE", "0") == "1"
                    and run_roformer_batched is not None
                ):
                    import numpy as np  # type: ignore[import-not-found]
                    import torch  # type: ignore[import-not-found]

                    mi = getattr(sep, "model_instance", None)
                    if torch.cuda.is_available() and mi is not None:
                        dummy = np.ones((2, 44100), dtype=np.float32) * 1e-4
                        run_roformer_batched(mi, dummy, batch_size=1, overlap=2.0)
            except Exception as exc:
                logger.warning("RoFormer warmup skipped: %s", exc)

        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            f_vad = pool.submit(_warm_vad)
            f_rof = pool.submit(_warm_roformer)
            f_vad.result()
            f_rof.result()

        if os.environ.get("YTCLEAN_WARMUP_TIGER", "0").strip() == "1":
            try:
                _load_dbs_tiger_model()
            except Exception as exc:
                logger.warning("DBS-TIGER warmup skipped: %s", exc)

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
                    has_var_kw = any(
                        p.kind == inspect.Parameter.VAR_KEYWORD
                        for p in sig.parameters.values()
                    )
                    if "vad_gate" in sig.parameters or has_var_kw:
                        sep_kwargs["vad_gate"] = rec.vad_gate
                    if "smart_bypass" in sig.parameters or has_var_kw:
                        sep_kwargs["smart_bypass"] = rec.smart_bypass
                    if "restore_voice" in sig.parameters or has_var_kw:
                        sep_kwargs["restore_voice"] = rec.restore_voice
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
        smart_bypass: bool = Form(True),
        restore_voice: bool = Form(False),
        quality: str = Form("balanced"),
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
        q_raw = (quality or "balanced").strip().lower()
        norm_quality = q_raw if q_raw in {"fast", "balanced", "high", "studio"} else "fast"
        rec = JobRecord(
            job_id=job_id,
            preset=norm_preset,
            sfx_gain=max(0.0, min(1.5, float(sfx_gain))),
            loudnorm=bool(loudnorm),
            vad_gate=bool(vad_gate),
            smart_bypass=bool(smart_bypass),
            restore_voice=bool(restore_voice),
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

    @app.get("/jobs/{job_id}/result.opus")
    async def download_job_result_opus(job_id: str, request: Request) -> FileResponse:
        require_session_token(request)
        touch_activity()
        rec = jobs.get(job_id)
        if not rec:
            raise HTTPException(status_code=404, detail="Job not found or expired.")
        if rec.status == "error":
            raise HTTPException(status_code=500, detail=rec.error or "Job failed.")
        if rec.status != "done" or not rec.output_path or not rec.output_path.is_file():
            raise HTTPException(status_code=409, detail="Job output is not ready yet.")
        opus_path = rec.output_path.with_suffix(".opus")
        if not opus_path.is_file():
            await asyncio.to_thread(_transcode_m4a_to_opus, rec.output_path, opus_path)
        return FileResponse(
            path=str(opus_path),
            media_type="audio/ogg",
            filename=f"{job_id}_clean.opus",
            headers={
                "X-Model-Used": rec.model_used,
                "X-Gpu-Name": rec.gpu_name or _get_gpu_name(),
                "X-Elapsed-Sec": str(rec.elapsed_sec),
                "Cross-Origin-Resource-Policy": "cross-origin",
            },
        )

    return app


app = create_tunnel_app()
