"""BandIt Plus (DnR) 3-stem (speech / music / effects) separator runner."""

from __future__ import annotations

import gc
import math
import shutil
import sys
import threading
import time
import types
from pathlib import Path

import httpx
import numpy as np
import soundfile as sf
import torch
import yaml
from ml_collections import ConfigDict

from backend.config import MODELS_DIR, VENDOR_MSST_DIR
from backend.media import mix_stems_flac
from backend.separators.base import (
    ProgressCallback,
    SeparationCancelled,
    SeparationResult,
)

BANDIT_MODEL_NAME = "model_bandit_plus_dnr_sdr_11.47.chpt"
BANDIT_CKPT_URL = (
    "https://huggingface.co/Pragmaticl/music-source-separation-training-model/"
    "resolve/main/model_bandit_plus_dnr_sdr_11.47.chpt"
)
BANDIT_CONFIG_URL = (
    "https://huggingface.co/Eddycrack864/Music-Source-Separation-Training/"
    "resolve/main/config_dnr_bandit_bsrnn_multi_mus64.yaml"
)


def _ensure_msst_bandit_imports(msst_root: Path) -> None:
    """
    Expose `models.bandit.core.model` from ZFTurbo's MSST repository without triggering
    heavy training-only dependencies (pytorch_lightning, asteroid, pedalboard, etc.).
    """
    if "models.bandit.core.model.bsrnn.wrapper" in sys.modules:
        return

    if "pytorch_lightning" not in sys.modules:
        pl_stub = types.ModuleType("pytorch_lightning")
        pl_stub.LightningModule = torch.nn.Module  # type: ignore[attr-defined]
        sys.modules["pytorch_lightning"] = pl_stub

    bandit_root = msst_root / "models" / "bandit"
    if not bandit_root.is_dir():
        raise FileNotFoundError(
            f"MSST BandIt sources not found at {bandit_root}. "
            "Clone https://github.com/ZFTurbo/Music-Source-Separation-Training.git into vendor/msst."
        )

    # Register namespace-style packages for models -> models.bandit -> models.bandit.core
    # so Python skips models/bandit/core/__init__.py's training imports.
    pkg_paths = {
        "models": msst_root / "models",
        "models.bandit": bandit_root,
        "models.bandit.core": bandit_root / "core",
    }
    for mod_name, path in pkg_paths.items():
        if mod_name not in sys.modules:
            mod = types.ModuleType(mod_name)
            mod.__path__ = [str(path)]  # type: ignore[attr-defined]
            sys.modules[mod_name] = mod

    if str(msst_root) not in sys.path:
        sys.path.insert(0, str(msst_root))


def ensure_bandit_weights(
    models_dir: Path,
    msst_root: Path = VENDOR_MSST_DIR,
    progress_cb: ProgressCallback | None = None,
) -> tuple[Path, Path]:
    """Ensure BandIt Plus DnR config YAML and checkpoint weights exist locally."""
    models_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = models_dir / BANDIT_MODEL_NAME
    cfg_path = models_dir / "config_dnr_bandit_bsrnn_multi_mus64.yaml"

    if not cfg_path.is_file():
        local_vendor_cfg = msst_root / "configs" / "config_dnr_bandit_bsrnn_multi_mus64.yaml"
        if local_vendor_cfg.is_file():
            shutil.copy2(local_vendor_cfg, cfg_path)
        else:
            if progress_cb:
                progress_cb(2.0, "Downloading BandIt Plus config...")
            with httpx.Client(follow_redirects=True, timeout=60.0) as client:
                r = client.get(BANDIT_CONFIG_URL)
                r.raise_for_status()
                cfg_path.write_bytes(r.content)

    if not ckpt_path.is_file() or ckpt_path.stat().st_size < 1_000_000:
        tmp_ckpt = ckpt_path.with_suffix(".chpt.part")
        if progress_cb:
            progress_cb(3.0, "Downloading BandIt Plus DnR model (~150 MB, one-time)...")
        with httpx.Client(follow_redirects=True, timeout=600.0) as client:
            with client.stream("GET", BANDIT_CKPT_URL) as resp:
                resp.raise_for_status()
                total = int(resp.headers.get("content-length") or 0)
                downloaded = 0
                with tmp_ckpt.open("wb") as f:
                    for chunk in resp.iter_bytes(chunk_size=1024 * 256):
                        f.write(chunk)
                        downloaded += len(chunk)
                        if total > 0 and progress_cb:
                            pct = 3.0 + (downloaded / total) * 12.0
                            mb = downloaded / (1024 * 1024)
                            tot_mb = total / (1024 * 1024)
                            progress_cb(
                                pct,
                                f"Downloading BandIt Plus DnR ({mb:.0f}/{tot_mb:.0f} MB)...",
                            )
        tmp_ckpt.replace(ckpt_path)

    return cfg_path, ckpt_path


def _windowing_array(window_size: int, fade_size: int) -> torch.Tensor:
    if fade_size <= 0 or 2 * fade_size >= window_size:
        return torch.ones(window_size, dtype=torch.float32)
    fadein = torch.linspace(0.0, 1.0, fade_size, dtype=torch.float32)
    fadeout = torch.linspace(1.0, 0.0, fade_size, dtype=torch.float32)
    win = torch.ones(window_size, dtype=torch.float32)
    win[:fade_size] = fadein
    win[-fade_size:] = fadeout
    return win


class BanditDnrSeparator:
    """Local (or CUDA) BandIt Plus DnR 3-stem separator."""

    def __init__(
        self,
        models_dir: Path | None = None,
        msst_root: Path | None = None,
        device: str | None = None,
    ) -> None:
        self.models_dir = models_dir or (MODELS_DIR / "bandit_dnr")
        self.msst_root = msst_root or VENDOR_MSST_DIR
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self._lock = threading.Lock()
        self._model = None
        self._config: ConfigDict | None = None

    def _load_model(
        self, progress_cb: ProgressCallback | None = None
    ) -> tuple[torch.nn.Module, ConfigDict]:
        with self._lock:
            if self._model is not None and self._config is not None:
                return self._model, self._config

            cfg_path, ckpt_path = ensure_bandit_weights(
                self.models_dir, self.msst_root, progress_cb=progress_cb
            )
            if progress_cb:
                progress_cb(16.0, "Loading BandIt Plus DnR weights...")

            _ensure_msst_bandit_imports(self.msst_root)
            from models.bandit.core.model import MultiMaskMultiSourceBandSplitRNNSimple

            with cfg_path.open("r", encoding="utf-8") as f:
                cfg = ConfigDict(yaml.load(f, Loader=yaml.FullLoader))

            model = MultiMaskMultiSourceBandSplitRNNSimple(**cfg.model)
            state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            if isinstance(state, dict) and "state_dict" in state:
                state = state["state_dict"]
            model.load_state_dict(state)
            model.to(self.device)
            model.eval()
            self._model = model
            self._config = cfg
            return model, cfg

    def separate(
        self,
        *,
        audio_flac: Path,
        preset: str = "speech_sfx",
        work_dir: Path,
        sfx_gain: float = 1.0,
        keep_stems: bool = False,
        speech_model: str = "",
        progress_cb: ProgressCallback | None = None,
        cancel_event: threading.Event | None = None,
    ) -> SeparationResult:
        t0 = time.monotonic()
        work_dir.mkdir(parents=True, exist_ok=True)

        if cancel_event and cancel_event.is_set():
            raise SeparationCancelled("Separation cancelled")

        model, cfg = self._load_model(progress_cb=progress_cb)

        info = sf.info(audio_flac)
        sr = int(info.samplerate)
        total_frames = int(info.frames)
        expected_sr = int(getattr(cfg.audio, "sample_rate", 44100))
        if sr != expected_sr:
            raise ValueError(
                f"BandIt Plus requires {expected_sr} Hz audio, got {sr} Hz"
            )

        chunk_size = int(getattr(cfg.audio, "chunk_size", 264600))  # 6.0 s @ 44.1kHz
        # Use num_overlap=2 on CPU for 2x throughput while keeping clean overlap-add; 4 on GPU
        num_overlap = (
            int(getattr(cfg.inference, "num_overlap", 4))
            if self.device.type == "cuda"
            else 2
        )
        step = max(1, chunk_size // num_overlap)
        fade_size = chunk_size // 10
        border = chunk_size - step
        stems_order: list[str] = list(cfg.model.stems)  # ['speech', 'music', 'effects']
        win_base = _windowing_array(chunk_size, fade_size)

        # Read audio in float32 (channels, frames) — 1 hr stereo float32 is ~1.2 GiB;
        # we only accumulate the 2 kept stems (or 3 if keep_stems) cleanly.
        audio_np, _ = sf.read(audio_flac, dtype="float32", always_2d=True)
        if audio_np.shape[1] == 1:
            audio_np = np.repeat(audio_np, 2, axis=1)
        elif audio_np.shape[1] > 2:
            audio_np = audio_np[:, :2]
        mix = torch.from_numpy(audio_np.T.copy())  # (2, T)
        del audio_np

        length_init = mix.shape[-1]
        use_border = length_init > 2 * border and border > 0
        if use_border:
            mix = torch.nn.functional.pad(mix, (border, border), mode="reflect")

        padded_len = mix.shape[-1]
        num_stems = len(stems_order)
        result = np.zeros((num_stems, 2, padded_len), dtype=np.float32)
        counter = np.zeros(padded_len, dtype=np.float32)
        win_np_base = win_base.numpy()

        total_windows = max(1, math.ceil(padded_len / step))
        use_amp = self.device.type == "cuda"
        batch_size = 4 if self.device.type == "cuda" else 1

        batch_tensors: list[torch.Tensor] = []
        batch_locs: list[tuple[int, int]] = []

        def _flush_batch(done_count: int) -> None:
            if not batch_tensors:
                return
            arr = torch.stack(batch_tensors, dim=0).to(self.device)
            with torch.amp.autocast(self.device.type, enabled=use_amp):
                with torch.no_grad():
                    out = model(arr).detach().cpu().numpy()  # (B, 3, 2, chunk_size)
            for idx_b, (start_pos, seg_len) in enumerate(batch_locs):
                first = start_pos == 0
                last = start_pos + step >= padded_len
                win = win_np_base.copy() if (first or last) else win_np_base
                if fade_size and first:
                    win[:fade_size] = 1.0
                if fade_size and last:
                    win[-fade_size:] = 1.0
                w_seg = win[:seg_len]
                result[:, :, start_pos : start_pos + seg_len] += (
                    out[idx_b, :, :, :seg_len] * w_seg[None, None, :]
                )
                counter[start_pos : start_pos + seg_len] += w_seg
            batch_tensors.clear()
            batch_locs.clear()
            del arr, out
            if progress_cb:
                pct = 18.0 + min(77.0, (done_count / total_windows) * 77.0)
                progress_cb(
                    pct,
                    f"Removing music (BandIt Plus {done_count}/{total_windows})...",
                )

        pos = 0
        win_idx = 0
        while pos < padded_len:
            if cancel_event and cancel_event.is_set():
                raise SeparationCancelled("Separation cancelled")
            part = mix[:, pos : pos + chunk_size]
            chunk_len = part.shape[-1]
            if chunk_len < chunk_size:
                pad_mode = "reflect" if chunk_len > chunk_size // 2 else "constant"
                part = torch.nn.functional.pad(
                    part, (0, chunk_size - chunk_len), mode=pad_mode
                )
            batch_tensors.append(part)
            batch_locs.append((pos, chunk_len))
            pos += step
            win_idx += 1

            if len(batch_tensors) >= batch_size or pos >= padded_len:
                _flush_batch(win_idx)
                if win_idx % 8 == 0:
                    gc.collect()

        del mix
        gc.collect()

        counter = np.maximum(counter, 1e-8)
        result /= counter[None, None, :]
        if use_border:
            result = result[:, :, border:-border]
        result = result[:, :, :total_frames]

        stem_arrays = {name: result[idx] for idx, name in enumerate(stems_order)}
        speech_path = work_dir / "speech.flac"
        sfx_path = work_dir / "sfx.flac"
        sf.write(
            speech_path,
            stem_arrays["speech"].T,
            expected_sr,
            format="FLAC",
            subtype="PCM_24",
        )
        sf.write(
            sfx_path,
            stem_arrays["effects"].T,
            expected_sr,
            format="FLAC",
            subtype="PCM_24",
        )

        stems_written: dict[str, Path] = {"speech": speech_path, "sfx": sfx_path}
        if keep_stems:
            music_path = work_dir / "music.flac"
            sf.write(
                music_path,
                stem_arrays["music"].T,
                expected_sr,
                format="FLAC",
                subtype="PCM_24",
            )
            stems_written["music"] = music_path

        del result, stem_arrays
        gc.collect()

        if progress_cb:
            progress_cb(96.0, "Mixing speech + SFX stems...")

        clean_path = work_dir / "clean.flac"
        mix_stems_flac([(speech_path, 1.0), (sfx_path, float(sfx_gain))], clean_path)

        if not keep_stems:
            speech_path.unlink(missing_ok=True)
            sfx_path.unlink(missing_ok=True)
            stems_written = {}

        if progress_cb:
            progress_cb(100.0, "Music removal complete")

        return SeparationResult(
            clean_audio=clean_path,
            stems=stems_written,
            engine_used="cuda" if self.device.type == "cuda" else "local",
            model_used=BANDIT_MODEL_NAME,
            elapsed_sec=round(time.monotonic() - t0, 2),
        )
