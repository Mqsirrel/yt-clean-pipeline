"""Free Hugging Face ZeroGPU Gradio 5 backend for YT Clean iPhone PWA.

Supports three presets:
- speech_sfx: BandIt Plus DnR (Speech + SFX, music removed)
- speech_sfx_turbo: DBS-TIGER-DnR (Ultra-fast Speech + SFX, music removed)
- speech_only: Mel-Band RoFormer (Speech only, max vocal clarity)

Returns loudness-normalized 192 kbps AAC (.m4a) ready for instant byte-for-byte
MP4 audio-track swapping inside the iPhone browser via Mediabunny.
"""

from __future__ import annotations

import gc
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import types
from pathlib import Path
from typing import Any

# ZeroGPU requires `import spaces` BEFORE importing gradio or torch.
try:
    import spaces  # type: ignore[import-not-found]
except ImportError:  # Allows importing and unit-testing locally without ZeroGPU SDK

    class _SpacesStub:
        @staticmethod
        def GPU(duration: Any = 60):
            def _decorator(fn):
                return fn

            return _decorator

    spaces = _SpacesStub()  # type: ignore[assignment]

import gradio as gr
import numpy as np

try:
    from music_slicer import scan_music_slices, stitch_sliced_separation
except ImportError:  # pragma: no cover - fallback when imported by path outside hf-space dir
    import sys as _sys

    _HF_DIR = str(Path(__file__).resolve().parent)
    if _HF_DIR not in _sys.path:
        _sys.path.insert(0, _HF_DIR)
    from music_slicer import scan_music_slices, stitch_sliced_separation


CACHE_ROOT = Path(os.environ.get("YTCLEAN_HF_CACHE", "/tmp/ytclean_cache"))
PUSH_RELAY_URL = os.environ.get(
    "YTCLEAN_PUSH_RELAY_URL", "https://yt-clean.mqrin.workers.dev/api/push/notify"
)
BANDIT_MODEL_NAME = "model_bandit_plus_dnr_sdr_11.47.chpt"
BANDIT_CKPT_URL = (
    "https://huggingface.co/Pragmaticl/music-source-separation-training-model/"
    "resolve/main/model_bandit_plus_dnr_sdr_11.47.chpt"
)
BANDIT_CFG_URL = (
    "https://huggingface.co/Eddycrack864/Music-Source-Separation-Training/"
    "resolve/main/config_dnr_bandit_bsrnn_multi_mus64.yaml"
)
ROFORMER_MODEL_NAME = "vocals_mel_band_roformer.ckpt"
DBS_TIGER_MODEL_ID = "JusperLee/DBS-TIGER-DnR"

_MODEL_STATE: dict[str, Any] = {}
_MODEL_LOCKS: dict[str, threading.Lock] = {
    "bandit": threading.Lock(),
    "dbs_tiger": threading.Lock(),
    "roformer": threading.Lock(),
    "clearvoice": threading.Lock(),
}


def cleanup_expired_work_dirs(
    max_age_sec: float = 1800.0,
    base_dir: Path | None = None,
) -> int:
    """Remove stale ytclean_hf_* temp directories so long-lived Spaces don't fill /tmp."""
    root = base_dir or Path(tempfile.gettempdir())
    cutoff = time.time() - max_age_sec
    removed = 0
    for entry in root.glob("ytclean_hf_*"):
        if not entry.is_dir():
            continue
        try:
            if entry.stat().st_mtime <= cutoff:
                shutil.rmtree(entry, ignore_errors=True)
                removed += 1
        except OSError:
            continue
    return removed


def estimate_gpu_duration(
    input_flac_str: str,
    out_flac_str: str = "",
    preset: str = "speech_sfx",
    sfx_gain: float = 1.0,
    restore_voice: bool = False,
) -> int:
    """Scale ZeroGPU lease tightly from actual clip duration, channels & warm cache.

    Hugging Face ZeroGPU deducts quota upfront from the declared duration with no refund
    for unused seconds. Keeping reservations tight (with CPU weight pre-staging outside
    @spaces.GPU) yields ~3x-4x more audio per daily quota.
    """
    del out_flac_str, sfx_gain
    dur_sec = 60.0
    channels = 2
    try:
        import soundfile as sf

        info = sf.info(input_flac_str)
        dur_sec = float(info.duration)
        channels = int(getattr(info, "channels", 2) or 2)
    except Exception:
        dur_sec = 60.0
        channels = 2

    spec = select_preset_spec(preset)
    mode = spec["mode"]
    state_key = {
        "dbs_tiger": "dbs_tiger_model",
        "roformer": "roformer_sep",
        "bandit": "bandit_model",
    }[mode]
    warm_pad = 6.0 if state_key in _MODEL_STATE else 12.0

    if mode == "dbs_tiger":
        rate = 0.025 if channels <= 1 else 0.04
        est = dur_sec * rate + warm_pad
        floor_sec = 10
    elif mode == "roformer":
        est = dur_sec * 0.08 + warm_pad
        floor_sec = 15
    else:
        est = dur_sec * 0.065 + warm_pad
        floor_sec = 14

    if restore_voice:
        est += 20.0

    return max(floor_sec, min(180, int(round(est))))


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


def _prepare_bandit_assets_on_cpu() -> tuple[Path, Path, Path]:
    """Download MSST repo, BandIt config, and checkpoint on CPU so ZeroGPU quota is never spent on I/O."""
    import httpx

    msst_root = _ensure_msst_repo(CACHE_ROOT)
    bandit_dir = CACHE_ROOT / "models" / "bandit_dnr"
    bandit_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = bandit_dir / "config_dnr_bandit_bsrnn_multi_mus64.yaml"
    ckpt_path = bandit_dir / BANDIT_MODEL_NAME

    if not cfg_path.is_file():
        vendor_cfg = msst_root / "configs" / "config_dnr_bandit_bsrnn_multi_mus64.yaml"
        if vendor_cfg.is_file():
            shutil.copy2(vendor_cfg, cfg_path)
        else:
            r = httpx.get(BANDIT_CFG_URL, follow_redirects=True, timeout=60.0)
            r.raise_for_status()
            cfg_path.write_bytes(r.content)

    if not ckpt_path.is_file() or ckpt_path.stat().st_size < 1_000_000:
        tmp = ckpt_path.with_suffix(".part")
        with httpx.Client(follow_redirects=True, timeout=600.0) as client:
            with client.stream("GET", BANDIT_CKPT_URL) as resp:
                resp.raise_for_status()
                with tmp.open("wb") as f:
                    for chunk in resp.iter_bytes(chunk_size=1024 * 512):
                        f.write(chunk)
        tmp.replace(ckpt_path)

    return msst_root, cfg_path, ckpt_path


def _prepare_preset_assets_on_cpu(preset: str, restore_voice: bool = False) -> None:
    """Pre-download required checkpoints on CPU before entering @spaces.GPU."""
    spec = select_preset_spec(preset)
    mode = spec["mode"]
    try:
        if mode == "bandit" and "bandit_model" not in _MODEL_STATE:
            _prepare_bandit_assets_on_cpu()
        elif mode == "dbs_tiger" and "dbs_tiger_model" not in _MODEL_STATE:
            hf_cache = CACHE_ROOT / "hf"
            hf_cache.mkdir(parents=True, exist_ok=True)
            try:
                from huggingface_hub import snapshot_download

                snapshot_download(repo_id=DBS_TIGER_MODEL_ID, cache_dir=str(hf_cache))
            except Exception:
                pass
        elif mode == "roformer" and "roformer_sep" not in _MODEL_STATE:
            as_dir = CACHE_ROOT / "models" / "audio_separator"
            as_dir.mkdir(parents=True, exist_ok=True)
            if not (as_dir / ROFORMER_MODEL_NAME).is_file():
                try:
                    import logging
                    from audio_separator.separator import Separator

                    sep = Separator(
                        log_level=logging.WARNING,
                        model_file_dir=str(as_dir),
                        output_dir=str(as_dir),
                    )
                    if hasattr(sep, "download_model_files"):
                        sep.download_model_files(ROFORMER_MODEL_NAME)
                except Exception:
                    pass
        if restore_voice and "clearvoice_se" not in _MODEL_STATE:
            try:
                from clearvoice import ClearVoice  # type: ignore[import-not-found]

                with _MODEL_LOCKS["clearvoice"]:
                    if "clearvoice_se" not in _MODEL_STATE:
                        _MODEL_STATE["clearvoice_se"] = ClearVoice(
                            task="speech_enhancement",
                            model_names=["MossFormer2_SE_48K"],
                        )
            except Exception:
                pass
    except Exception:
        # Never block inference if optional pre-staging encounters a transient error
        pass


def select_preset_spec(preset: str) -> dict[str, str]:
    """Normalize incoming preset string to backend engine and model descriptor."""
    norm = (preset or "speech_sfx").strip().lower()
    if norm == "speech_sfx_turbo":
        return {"mode": "dbs_tiger", "model": DBS_TIGER_MODEL_ID}
    if norm == "speech_only":
        return {"mode": "roformer", "model": ROFORMER_MODEL_NAME}
    return {"mode": "bandit", "model": BANDIT_MODEL_NAME}


def _stft_channel_np(x: np.ndarray, n_fft: int, hop: int, win: np.ndarray) -> np.ndarray:
    n = int(x.shape[0])
    pad = n_fft // 2
    t_frames = 1 + n // hop
    total_len = (t_frames - 1) * hop + n_fft
    pad_right = max(0, total_len - (n + pad))
    padded = np.pad(x, (pad, pad_right), mode="reflect" if n > 1 else "constant")
    frames = np.lib.stride_tricks.sliding_window_view(padded, n_fft)[::hop][:t_frames]
    return np.fft.rfft(frames * win, axis=-1)


def _istft_channel_np(
    spec: np.ndarray, n_samples: int, n_fft: int, hop: int, win: np.ndarray, win_sq: np.ndarray
) -> np.ndarray:
    t_frames = int(spec.shape[0])
    pad = n_fft // 2
    out_len = (t_frames - 1) * hop + n_fft
    frames_out = np.fft.irfft(spec, n=n_fft, axis=-1).astype(np.float32) * win
    ola = np.zeros(out_len, dtype=np.float32)
    env = np.zeros(out_len, dtype=np.float32)
    for t in range(t_frames):
        pos = t * hop
        ola[pos : pos + n_fft] += frames_out[t]
        env[pos : pos + n_fft] += win_sq
    seg_ola = ola[pad : pad + n_samples]
    seg_env = env[pad : pad + n_samples]
    return np.where(seg_env > 1e-8, seg_ola / np.maximum(seg_env, 1e-8), 0.0).astype(
        np.float32, copy=False
    )


def mix_stems(
    speech: np.ndarray,
    effects: np.ndarray,
    sfx_gain: float = 1.0,
    music: np.ndarray | None = None,
    music_inhibit: float = 0.0,
) -> np.ndarray:
    """Combine speech and SFX stems with optional music cross-inhibition and soft-knee limiting."""
    sp = speech.astype(np.float32, copy=False)
    gain = max(0.0, min(1.5, float(sfx_gain)))
    if gain <= 0.0:
        mixed = sp.copy()
    elif music is not None and music_inhibit > 0.0 and sp.shape[-1] >= 64:
        fx = effects.astype(np.float32, copy=False)
        mu = music.astype(np.float32, copy=False)
        was_1d = sp.ndim == 1
        sp_2d = sp[None, :] if was_1d else sp
        fx_2d = fx[None, :] if fx.ndim == 1 else fx
        mu_2d = mu[None, :] if mu.ndim == 1 else mu
        n_ch, n_samples = sp_2d.shape
        n_fft = 2048
        hop = 512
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
            mask = e_pow / (e_pow + float(music_inhibit) * m_pow + 1e-8)
            cleaned_fx[ch] = _istft_channel_np(e_spec * mask, n_samples, n_fft, hop, win, win_sq)
        mixed_2d = sp_2d + cleaned_fx * gain
        mixed = mixed_2d[0] if was_1d else mixed_2d
    else:
        mixed = sp + effects.astype(np.float32, copy=False) * gain

    peak = float(np.max(np.abs(mixed))) if mixed.size else 0.0
    if peak > 0.98:
        knee = 0.85
        headroom = 0.98 - knee
        out = mixed.astype(np.float32, copy=True)
        abs_arr = np.abs(out)
        over = abs_arr > knee
        if np.any(over):
            out[over] = np.sign(out[over]) * (
                knee + headroom * np.tanh((abs_arr[over] - knee) / headroom)
            )
        return out.astype(np.float32, copy=False)
    return mixed.astype(np.float32, copy=False)


def parse_mean_volume_db(ffmpeg_stderr: str) -> float | None:
    """Extract mean_volume in dB from ffmpeg volumedetect stderr output."""
    m = re.search(r"mean_volume:\s*(-?\d+(?:\.\d+)?)\s*dB", ffmpeg_stderr or "")
    return float(m.group(1)) if m else None


def compute_gain_db(wav_or_flac: Path, target_mean_db: float = -18.0) -> float:
    """Compute bounded linear loudness gain in dB via ffmpeg volumedetect."""
    proc = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-i",
            str(wav_or_flac),
            "-af",
            "volumedetect",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        return 0.0
    mean_db = parse_mean_volume_db(proc.stderr or "")
    if mean_db is None or mean_db <= -70.0:
        return 0.0
    return max(-6.0, min(12.0, target_mean_db - mean_db))


def decode_to_flac_44k(src: Path, dst_flac: Path) -> Path:
    """Decode any uploaded audio/video into 44.1 kHz stereo 24-bit FLAC."""
    dst_flac.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [
            "ffmpeg",
            "-y",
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
            str(dst_flac),
        ],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0 or not dst_flac.is_file():
        raise RuntimeError(f"ffmpeg decode failed: {proc.stderr[-400:]}")
    return dst_flac


def encode_m4a_192k(src_flac: Path, dst_m4a: Path, loudnorm: bool = True) -> Path:
    """Encode cleaned FLAC to faststart 192 kbps AAC (.m4a) with optional loudness norm."""
    dst_m4a.parent.mkdir(parents=True, exist_ok=True)
    af_args: list[str] = []
    if loudnorm:
        gain_db = compute_gain_db(src_flac)
        af_args = ["-af", f"volume={gain_db:.2f}dB,alimiter=limit=0.95:attack=5:release=50"]

    proc = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(src_flac),
            "-vn",
            *af_args,
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-movflags",
            "+faststart",
            str(dst_m4a),
        ],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0 or not dst_m4a.is_file():
        raise RuntimeError(f"ffmpeg M4A encode failed: {proc.stderr[-400:]}")
    return dst_m4a


def _ensure_msst_repo(cache_root: Path) -> Path:
    msst_dir = cache_root / "msst"
    bandit_check = msst_dir / "models" / "bandit" / "core" / "model" / "bsrnn" / "wrapper.py"
    if bandit_check.is_file():
        return msst_dir
    tmp = cache_root / "msst_tmp"
    if tmp.exists():
        shutil.rmtree(tmp, ignore_errors=True)
    proc = subprocess.run(
        [
            "git",
            "clone",
            "--depth",
            "1",
            "https://github.com/ZFTurbo/Music-Source-Separation-Training.git",
            str(tmp),
        ],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Failed to clone MSST repo: {proc.stderr[-400:]}")
    if msst_dir.exists():
        shutil.rmtree(msst_dir, ignore_errors=True)
    shutil.move(str(tmp), str(msst_dir))
    return msst_dir


def _setup_msst_imports(msst_root: Path) -> None:
    import torch

    if "models.bandit.core.model.bsrnn.wrapper" in sys.modules:
        return
    if "pytorch_lightning" not in sys.modules:
        pl_stub = types.ModuleType("pytorch_lightning")
        pl_stub.LightningModule = torch.nn.Module  # type: ignore[attr-defined]
        sys.modules["pytorch_lightning"] = pl_stub

    bandit_root = msst_root / "models" / "bandit"
    for mod_name, path in {
        "models": msst_root / "models",
        "models.bandit": bandit_root,
        "models.bandit.core": bandit_root / "core",
    }.items():
        if mod_name not in sys.modules:
            mod = types.ModuleType(mod_name)
            mod.__path__ = [str(path)]  # type: ignore[attr-defined]
            sys.modules[mod_name] = mod

    if str(msst_root) not in sys.path:
        sys.path.insert(0, str(msst_root))


def _restore_voice_stem(
    speech: np.ndarray,
    sr: int,
    work_dir: Path | None = None,
) -> tuple[np.ndarray, bool]:
    """Optionally polish speech stem with ClearerVoice (MossFormer2_SE_48K) before SFX remix.

    Expects `speech` shaped (channels, samples) or (samples,) float32. Returns
    `(restored_speech, did_restore)` and safely falls back to the input stem on error.
    """
    if speech.size == 0:
        return speech, False

    was_1d = speech.ndim == 1
    arr = np.atleast_2d(np.asarray(speech, dtype=np.float32))
    num_ch, orig_len = arr.shape

    try:
        import soundfile as sf
        import torch
        import torchaudio
        from clearvoice import ClearVoice  # type: ignore[import-not-found]
    except Exception:
        return speech, False

    tmp_dir = Path(tempfile.mkdtemp(prefix="ytclean_cv_", dir=str(work_dir) if work_dir else None))
    try:
        with _MODEL_LOCKS["clearvoice"]:
            if "clearvoice_se" not in _MODEL_STATE:
                _MODEL_STATE["clearvoice_se"] = ClearVoice(
                    task="speech_enhancement",
                    model_names=["MossFormer2_SE_48K"],
                )
            cv = _MODEL_STATE["clearvoice_se"]

            target_sr = 48000
            t_arr = torch.from_numpy(arr.copy())
            if sr != target_sr:
                t_48k = torchaudio.functional.resample(t_arr, sr, target_sr)
            else:
                t_48k = t_arr

            restored_channels: list[torch.Tensor] = []
            for ch in range(num_ch):
                in_wav = tmp_dir / f"speech_ch{ch}.wav"
                sf.write(in_wav, t_48k[ch].cpu().numpy(), target_sr, subtype="FLOAT")
                out_raw = cv(input_path=str(in_wav), online_write=False)
                out_np = np.asarray(out_raw, dtype=np.float32)
                if out_np.ndim > 1:
                    out_np = out_np.reshape(-1)
                t_out = torch.from_numpy(out_np).unsqueeze(0)
                if sr != target_sr:
                    t_out = torchaudio.functional.resample(t_out, target_sr, sr)
                restored_channels.append(t_out.squeeze(0))

            min_len = min(orig_len, *(c.shape[-1] for c in restored_channels))
            out_stack = np.zeros((num_ch, orig_len), dtype=np.float32)
            for ch, c in enumerate(restored_channels):
                out_stack[ch, :min_len] = c[:min_len].cpu().numpy()

            return (out_stack[0] if was_1d else out_stack), True
    except Exception:
        return speech, False
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _run_bandit_gpu(
    input_flac: Path,
    out_flac: Path,
    sfx_gain: float,
    restore_voice: bool = False,
) -> tuple[str, bool]:
    import soundfile as sf
    import torch
    import yaml
    from ml_collections import ConfigDict

    _configure_cuda_fast_math(torch)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with _MODEL_LOCKS["bandit"]:
        if "bandit_model" not in _MODEL_STATE:
            msst_root, cfg_path, ckpt_path = _prepare_bandit_assets_on_cpu()

            _setup_msst_imports(msst_root)
            from models.bandit.core.model import MultiMaskMultiSourceBandSplitRNNSimple

            with cfg_path.open("r", encoding="utf-8") as f:
                cfg = ConfigDict(yaml.load(f, Loader=yaml.FullLoader))
            model = MultiMaskMultiSourceBandSplitRNNSimple(**cfg.model)
            state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            if isinstance(state, dict) and "state_dict" in state:
                state = state["state_dict"]
            model.load_state_dict(state)
            model.to(device).eval()
            _MODEL_STATE["bandit_model"] = model
            _MODEL_STATE["bandit_cfg"] = cfg

        model = _MODEL_STATE["bandit_model"]
        cfg = _MODEL_STATE["bandit_cfg"]

        audio_np, sr = sf.read(input_flac, dtype="float32", always_2d=True)
        if audio_np.shape[1] == 1:
            audio_np = np.repeat(audio_np, 2, axis=1)
        elif audio_np.shape[1] > 2:
            audio_np = audio_np[:, :2]

        mix = torch.from_numpy(audio_np.T.copy()).to(device)
        length_init = mix.shape[-1]
        chunk_size = int(getattr(cfg.audio, "chunk_size", 264600))
        step = max(1, chunk_size // 2)  # overlap=2 for speed
        fade_size = chunk_size // 10
        border = chunk_size - step
        stems_order = list(cfg.model.stems)

        use_border = length_init > 2 * border and border > 0
        if use_border:
            mix = torch.nn.functional.pad(mix, (border, border), mode="reflect")
        padded_len = mix.shape[-1]

        win_base = torch.ones(chunk_size, dtype=torch.float32, device=device)
        if fade_size > 0 and 2 * fade_size < chunk_size:
            win_base[:fade_size] = torch.linspace(0.0, 1.0, fade_size, device=device)
            win_base[-fade_size:] = torch.linspace(1.0, 0.0, fade_size, device=device)

        result = torch.zeros((len(stems_order), 2, padded_len), dtype=torch.float32, device=device)
        counter = torch.zeros(padded_len, dtype=torch.float32, device=device)

        if device.type == "cuda":
            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            batch_size = 24 if vram_gb >= 20.0 else 12
        else:
            batch_size = 1

        amp_dtype = _cuda_amp_dtype(torch)
        batch_tensors = []
        batch_locs = []
        pos = 0
        with (
            torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")),
            torch.inference_mode(),
        ):
            while pos < padded_len:
                part = mix[:, pos : pos + chunk_size]
                clen = part.shape[-1]
                is_silent = float(part.abs().max()) < 1e-4 if clen > 0 else True
                if is_silent:
                    first = pos == 0
                    last = pos + step >= padded_len
                    win = win_base.clone() if (first or last) else win_base
                    if fade_size and first:
                        win[:fade_size] = 1.0
                    if fade_size and last:
                        win[-fade_size:] = 1.0
                    counter[pos : pos + clen] += win[:clen]
                    pos += step
                else:
                    if clen < chunk_size:
                        pad_mode = "reflect" if clen > chunk_size // 2 else "constant"
                        part = torch.nn.functional.pad(part, (0, chunk_size - clen), mode=pad_mode)
                    batch_tensors.append(part)
                    batch_locs.append((pos, clen))
                    pos += step

                if batch_tensors and (len(batch_tensors) >= batch_size or pos >= padded_len):
                    arr = torch.stack(batch_tensors, dim=0)
                    out = model(arr).float()
                    for b_idx, (s_pos, s_len) in enumerate(batch_locs):
                        first = s_pos == 0
                        last = s_pos + step >= padded_len
                        win = win_base.clone() if (first or last) else win_base
                        if fade_size and first:
                            win[:fade_size] = 1.0
                        if fade_size and last:
                            win[-fade_size:] = 1.0
                        result[:, :, s_pos : s_pos + s_len] += (
                            out[b_idx, :, :, :s_len] * win[:s_len].view(1, 1, -1)
                        )
                        counter[s_pos : s_pos + s_len] += win[:s_len]
                    batch_tensors.clear()
                    batch_locs.clear()

        result /= torch.clamp(counter, min=1e-8).view(1, 1, -1)
        if use_border:
            result = result[:, :, border:-border]
        result_np = result[:, :, :length_init].cpu().numpy()
        del mix, result, counter
        if device.type == "cuda":
            torch.cuda.empty_cache()

        stems = {name: result_np[idx] for idx, name in enumerate(stems_order)}
        speech_stem = stems["speech"]
        voice_restored = False
        if restore_voice:
            speech_stem, voice_restored = _restore_voice_stem(
                speech_stem, sr, work_dir=out_flac.parent
            )
        mixed = mix_stems(
            speech_stem,
            stems["effects"],
            sfx_gain=sfx_gain,
            music=stems.get("music"),
            music_inhibit=1.5,
        )
        sf.write(out_flac, mixed.T, sr, format="FLAC", subtype="PCM_24")
        gc.collect()
        return BANDIT_MODEL_NAME, voice_restored


def _run_dbs_tiger_gpu(
    input_flac: Path,
    out_flac: Path,
    sfx_gain: float,
    restore_voice: bool = False,
) -> tuple[str, bool]:
    import soundfile as sf
    import torch
    from dbs.models import DBSTIGER

    _configure_cuda_fast_math(torch)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with _MODEL_LOCKS["dbs_tiger"]:
        if "dbs_tiger_model" not in _MODEL_STATE:
            hf_cache = CACHE_ROOT / "hf"
            hf_cache.mkdir(parents=True, exist_ok=True)
            model = DBSTIGER.from_pretrained(DBS_TIGER_MODEL_ID, cache_dir=str(hf_cache))
            model.to(device).eval()
            _MODEL_STATE["dbs_tiger_model"] = model

        model = _MODEL_STATE["dbs_tiger_model"]
        audio_np, sr = sf.read(input_flac, dtype="float32", always_2d=True)
        if audio_np.shape[1] > 2:
            audio_np = audio_np[:, :2]
        is_mono_like = audio_np.shape[1] == 1 or bool(
            np.allclose(audio_np[:, 0], audio_np[:, 1], atol=1e-4)
        )
        run_channels = 1 if is_mono_like else 2
        audio_work = audio_np[:, :1] if is_mono_like else audio_np

        mix = torch.from_numpy(audio_work.T.copy()).to(device)
        length_init = mix.shape[-1]
        chunk_size = int(6.0 * sr)
        hop = int(3.0 * sr)
        fade_size = chunk_size // 10

        win_base = torch.ones(chunk_size, dtype=torch.float32, device=device)
        if fade_size > 0 and 2 * fade_size < chunk_size:
            win_base[:fade_size] = torch.linspace(0.0, 1.0, fade_size, device=device)
            win_base[-fade_size:] = torch.linspace(1.0, 0.0, fade_size, device=device)

        starts = list(range(0, max(1, length_init - chunk_size + 1), hop))
        tail = max(0, length_init - chunk_size)
        if not starts or (length_init > chunk_size and starts[-1] < tail):
            starts.append(tail)

        result = torch.zeros((3, run_channels, length_init), dtype=torch.float32, device=device)
        counter = torch.zeros(length_init, dtype=torch.float32, device=device)

        if device.type == "cuda":
            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            batch_size = 48 if vram_gb >= 20.0 else 24
        else:
            batch_size = 2

        items: list[tuple[int, int, int, torch.Tensor]] = []
        for ch in range(run_channels):
            for start in starts:
                end = min(length_init, start + chunk_size)
                valid = end - start
                piece = mix[ch, start:end]
                is_silent = float(piece.abs().max()) < 1e-4 if valid > 0 else True
                if is_silent:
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
                    result[:, ch, start : start + valid] += out[b_idx, :, :valid] * w_seg.unsqueeze(0)
                    if ch == 0:
                        counter[start : start + valid] += w_seg

        result /= torch.clamp(counter, min=1e-8).view(1, 1, -1)
        result_np = result.cpu().numpy()
        del mix, result, counter, items
        if device.type == "cuda":
            torch.cuda.empty_cache()

        music_stem = result_np[0]
        speech_stem = result_np[2]
        effects_stem = result_np[1]
        if run_channels == 1:
            music_stem = np.repeat(music_stem, 2, axis=0)
            speech_stem = np.repeat(speech_stem, 2, axis=0)
            effects_stem = np.repeat(effects_stem, 2, axis=0)
        voice_restored = False
        if restore_voice:
            speech_stem, voice_restored = _restore_voice_stem(
                speech_stem, sr, work_dir=out_flac.parent
            )
        mixed = mix_stems(
            speech_stem,
            effects_stem,
            sfx_gain=sfx_gain,
            music=music_stem,
            music_inhibit=1.5,
        )
        sf.write(out_flac, mixed.T, sr, format="FLAC", subtype="PCM_24")
        gc.collect()
        return "DBS-TIGER-DnR", voice_restored


def _run_roformer_gpu(
    input_flac: Path,
    out_flac: Path,
    restore_voice: bool = False,
) -> tuple[str, bool]:
    as_dir = CACHE_ROOT / "models" / "audio_separator"
    as_dir.mkdir(parents=True, exist_ok=True)

    with _MODEL_LOCKS["roformer"]:
        import logging
        import torch
        from audio_separator.separator import Separator

        _configure_cuda_fast_math(torch)
        if torch.cuda.is_available():
            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            roformer_batch = 16 if vram_gb >= 20.0 else 8
        else:
            roformer_batch = 2
        tmp_out = Path(tempfile.mkdtemp(prefix="as_tmp_", dir=str(out_flac.parent)))
        try:
            if "roformer_sep" not in _MODEL_STATE:
                sep_kwargs: dict[str, Any] = {
                    "log_level": logging.WARNING,
                    "model_file_dir": str(as_dir),
                    "output_dir": str(tmp_out),
                    "output_format": "FLAC",
                    "normalization_threshold": 0.95,
                    "sample_rate": 44100,
                    "use_autocast": torch.cuda.is_available(),
                    "mdxc_params": {
                        "batch_size": roformer_batch,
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
            else:
                sep = _MODEL_STATE["roformer_sep"]
                sep.output_dir = str(tmp_out)
                if getattr(sep, "model_instance", None) is not None:
                    sep.model_instance.output_dir = str(tmp_out)

            files = sep.separate(str(input_flac))
            vocals_file: Path | None = None
            for f in files:
                p = Path(f) if Path(f).is_absolute() else tmp_out / f
                if not p.is_file():
                    p = Path(f).resolve()
                if p.is_file() and ("(vocals)" in p.name.lower() or "_vocals_" in p.name.lower()):
                    vocals_file = p
                    break
            if vocals_file is None:
                for f in files:
                    p = Path(f) if Path(f).is_absolute() else tmp_out / f
                    if p.is_file():
                        vocals_file = p
                        break
            if vocals_file is None:
                raise RuntimeError(f"audio-separator produced no vocals file: {files}")
            voice_restored = False
            if restore_voice:
                import soundfile as sf

                data, sr = sf.read(vocals_file, dtype="float32", always_2d=True)
                restored, voice_restored = _restore_voice_stem(
                    data.T, sr, work_dir=out_flac.parent
                )
                if voice_restored:
                    sf.write(out_flac, np.atleast_2d(restored).T, sr, format="FLAC", subtype="PCM_24")
                else:
                    shutil.move(str(vocals_file), str(out_flac))
            else:
                shutil.move(str(vocals_file), str(out_flac))
            return ROFORMER_MODEL_NAME, voice_restored
        finally:
            shutil.rmtree(tmp_out, ignore_errors=True)


@spaces.GPU(duration=estimate_gpu_duration)
def _separate_on_gpu(
    input_flac_str: str,
    out_flac_str: str,
    preset: str,
    sfx_gain: float,
    restore_voice: bool = False,
) -> tuple[str, str, bool]:
    import torch

    spec = select_preset_spec(preset)
    input_flac = Path(input_flac_str)
    out_flac = Path(out_flac_str)
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"

    if spec["mode"] == "dbs_tiger":
        model_used, voice_restored = _run_dbs_tiger_gpu(
            input_flac, out_flac, sfx_gain, restore_voice=restore_voice
        )
    elif spec["mode"] == "roformer":
        model_used, voice_restored = _run_roformer_gpu(
            input_flac, out_flac, restore_voice=restore_voice
        )
    else:
        model_used, voice_restored = _run_bandit_gpu(
            input_flac, out_flac, sfx_gain, restore_voice=restore_voice
        )
    return model_used, gpu_name, voice_restored


def _notify_push_relay(push_token: str) -> bool:
    """Fire best-effort Web Push notification via Worker relay after separation finishes."""
    token = (push_token or "").strip()
    if not token or not PUSH_RELAY_URL:
        return False
    try:
        import httpx

        resp = httpx.post(
            PUSH_RELAY_URL,
            json={"pushToken": token},
            timeout=6.0,
        )
        return 200 <= resp.status_code < 300
    except Exception:
        return False


def separate(
    audio_file: str | None,
    preset: str = "speech_sfx",
    sfx_gain: float = 1.0,
    loudnorm: bool = True,
    restore_voice: bool = False,
    push_token: str = "",
    smart_bypass: bool = True,
) -> tuple[str, str]:
    """Separate music from speech/SFX and return (clean.m4a path, metadata JSON)."""
    if not audio_file or not Path(audio_file).is_file():
        raise gr.Error("Please upload an audio or video file.")

    cleanup_expired_work_dirs()
    t0 = time.monotonic()
    work_dir = Path(tempfile.mkdtemp(prefix="ytclean_hf_"))
    input_flac = work_dir / "input_44k.flac"
    clean_flac = work_dir / "clean.flac"
    clean_m4a = work_dir / "clean.m4a"
    gpu_in_flac = work_dir / "gpu_in_44k.flac"
    gpu_out_flac = work_dir / "gpu_out.flac"

    decode_to_flac_44k(Path(audio_file), input_flac)

    # CPU Pre-GPU Music Slicing: only lease ZeroGPU seconds for spans actually containing music.
    slice_scan = None
    orig_audio_ch = None
    orig_sr = 44100
    gpu_target_in = input_flac
    gpu_target_out = clean_flac
    bypassed_all_cpu = False

    if smart_bypass and input_flac.is_file():
        try:
            import soundfile as sf

            arr, orig_sr = sf.read(str(input_flac), dtype="float32", always_2d=True)
            orig_audio_ch = arr.T.astype(np.float32, copy=False)
            norm_preset = "speech_only" if preset == "speech_only" else "speech_sfx"
            slice_scan = scan_music_slices(orig_audio_ch, orig_sr, preset=norm_preset)
            if slice_scan.total_sec < 2.0:
                slice_scan = None
            elif len(slice_scan.separate_spans) == 0:
                stitched = stitch_sliced_separation(orig_audio_ch, [], slice_scan, mute_db=-52.0)
                sf.write(str(clean_flac), stitched.T, orig_sr, format="FLAC", subtype="PCM_24")
                bypassed_all_cpu = True
            elif slice_scan.music_bearing_sec < slice_scan.total_sec * 0.85:
                concat_segs = [orig_audio_ch[:, s:e] for s, e in slice_scan.separate_spans]
                gpu_concat = np.concatenate(concat_segs, axis=1)
                sf.write(str(gpu_in_flac), gpu_concat.T, orig_sr, format="FLAC", subtype="PCM_24")
                gpu_target_in = gpu_in_flac
                gpu_target_out = gpu_out_flac
        except Exception:
            slice_scan = None
            gpu_target_in = input_flac
            gpu_target_out = clean_flac

    if bypassed_all_cpu:
        spec = select_preset_spec(preset)
        model_used = f"{spec['model']}:mad_cpu_bypass"
        gpu_name = "CPU (MAD bypass)"
        voice_restored = False
        reserved_gpu_sec = 0
    else:
        _prepare_preset_assets_on_cpu(preset, restore_voice=bool(restore_voice))
        reserved_gpu_sec = estimate_gpu_duration(
            str(gpu_target_in), str(gpu_target_out), preset, float(sfx_gain), bool(restore_voice)
        )
        try:
            if restore_voice:
                res = _separate_on_gpu(
                    str(gpu_target_in), str(gpu_target_out), preset, float(sfx_gain), True
                )
            else:
                res = _separate_on_gpu(
                    str(gpu_target_in), str(gpu_target_out), preset, float(sfx_gain)
                )
        except gr.Error:
            raise
        except Exception as exc:
            raise gr.Error(f"ZeroGPU separation error: {exc}") from exc
        if len(res) == 3:
            model_used, gpu_name, voice_restored = res
        else:
            model_used, gpu_name = res  # Backward-compatible unpack for 2-tuple stubs
            voice_restored = False

        if gpu_target_out == gpu_out_flac and slice_scan is not None and orig_audio_ch is not None:
            import soundfile as sf

            sep_arr, _sep_sr = sf.read(str(gpu_out_flac), dtype="float32", always_2d=True)
            sep_ch = sep_arr.T.astype(np.float32, copy=False)
            slices_out: list[np.ndarray] = []
            cursor = 0
            for s, e in slice_scan.separate_spans:
                seg_len = e - s
                end_cur = min(sep_ch.shape[1], cursor + seg_len)
                chunk = sep_ch[:, cursor:end_cur]
                if chunk.shape[1] < seg_len:
                    chunk = np.pad(chunk, ((0, 0), (0, seg_len - chunk.shape[1])))
                slices_out.append(chunk)
                cursor += seg_len
            stitched = stitch_sliced_separation(orig_audio_ch, slices_out, slice_scan, mute_db=-52.0)
            sf.write(str(clean_flac), stitched.T, orig_sr, format="FLAC", subtype="PCM_24")

    encode_m4a_192k(clean_flac, clean_m4a, loudnorm=bool(loudnorm))
    input_flac.unlink(missing_ok=True)
    clean_flac.unlink(missing_ok=True)
    gpu_in_flac.unlink(missing_ok=True)
    gpu_out_flac.unlink(missing_ok=True)

    push_notified = _notify_push_relay(push_token)
    meta = {
        "model_used": model_used,
        "gpu_name": gpu_name,
        "preset": preset,
        "voice_restored": bool(voice_restored),
        "push_notified": bool(push_notified),
        "reserved_gpu_sec": int(reserved_gpu_sec),
        "elapsed_sec": round(time.monotonic() - t0, 2),
    }
    return str(clean_m4a), json.dumps(meta)


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="YT Clean ZeroGPU") as demo:
        gr.Markdown(
            "# YT Clean ZeroGPU\n"
            "Remove background music from speech & SFX using BandIt Plus DnR, DBS-TIGER-DnR, or Mel-Band RoFormer."
        )
        with gr.Row():
            audio_in = gr.File(label="Audio / Video Input", type="filepath")
            with gr.Column():
                preset_in = gr.Dropdown(
                    choices=["speech_sfx", "speech_sfx_turbo", "speech_only"],
                    value="speech_sfx",
                    label="Preset",
                )
                sfx_gain_in = gr.Slider(0.0, 1.5, value=1.0, step=0.05, label="SFX Gain")
                loudnorm_in = gr.Checkbox(value=True, label="Normalize Loudness (-18 dB)")
                restore_voice_in = gr.Checkbox(
                    value=False, label="Restore Voice Clarity (MossFormer2)"
                )
                push_token_in = gr.Textbox(value="", visible=False)
                run_btn = gr.Button("Remove Music", variant="primary")
        with gr.Row():
            audio_out = gr.Audio(label="Cleaned Audio (.m4a)", type="filepath")
            meta_out = gr.Textbox(label="Run Metadata (JSON)")

        run_btn.click(
            fn=separate,
            inputs=[audio_in, preset_in, sfx_gain_in, loudnorm_in, restore_voice_in, push_token_in],
            outputs=[audio_out, meta_out],
            api_name="separate",
        )
    return demo


demo = build_demo()

if __name__ == "__main__":
    demo.queue(default_concurrency_limit=1, max_size=16).launch(show_error=True)
