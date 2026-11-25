"""Modal Serverless NVIDIA L4 GPU worker for YT Clean Pipeline.

Deploy once with:
    uv run modal setup
    uv run modal deploy modal_worker.py
"""

from __future__ import annotations

import io
import os
import shutil
import sys
import tempfile
import time
import types
from pathlib import Path

import modal

APP_NAME = "yt-clean-pipeline-gpu"
VOLUME_NAME = "yt-clean-models"

app = modal.App(APP_NAME)
models_volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg", "git", "libsndfile1")
    .pip_install(
        "torch",
        "torchaudio",
        "torchvision",
        "audio-separator[gpu]",
        "audioread",
        "soundfile",
        "numpy",
        "scipy",
        "pyyaml",
        "ml-collections",
        "einops",
        "spafe>=0.3.2",
        "httpx",
    )
    .run_commands(
        "git clone --depth 1 https://github.com/ZFTurbo/Music-Source-Separation-Training.git /opt/msst"
    )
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


def _setup_msst_imports() -> None:
    import torch

    if "models.bandit.core.model.bsrnn.wrapper" in sys.modules:
        return
    if "pytorch_lightning" not in sys.modules:
        pl_stub = types.ModuleType("pytorch_lightning")
        pl_stub.LightningModule = torch.nn.Module  # type: ignore[attr-defined]
        sys.modules["pytorch_lightning"] = pl_stub

    msst_root = Path("/opt/msst")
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


@app.cls(
    image=image,
    gpu="L4",
    volumes={"/models": models_volume},
    scaledown_window=120,
    timeout=900,
)
class MusicRemoverWorker:
    """Keeps loaded RoFormer / BandIt Plus weights warm on an L4 GPU for 120s."""

    @modal.enter()
    def setup(self) -> None:
        self._as_sep = None
        self._as_model_name: str | None = None
        self._bandit_model = None
        self._bandit_cfg = None

    def _get_bandit(self):
        import httpx
        import torch
        import yaml
        from ml_collections import ConfigDict

        if self._bandit_model is not None and self._bandit_cfg is not None:
            return self._bandit_model, self._bandit_cfg

        models_volume.reload()
        bandit_dir = Path("/models/bandit_dnr")
        bandit_dir.mkdir(parents=True, exist_ok=True)
        cfg_path = bandit_dir / "config_dnr_bandit_bsrnn_multi_mus64.yaml"
        ckpt_path = bandit_dir / BANDIT_MODEL_NAME

        changed = False
        if not cfg_path.is_file():
            vendor_cfg = Path("/opt/msst/configs/config_dnr_bandit_bsrnn_multi_mus64.yaml")
            if vendor_cfg.is_file():
                shutil.copy2(vendor_cfg, cfg_path)
            else:
                r = httpx.get(BANDIT_CONFIG_URL, follow_redirects=True, timeout=60.0)
                r.raise_for_status()
                cfg_path.write_bytes(r.content)
            changed = True

        if not ckpt_path.is_file() or ckpt_path.stat().st_size < 1_000_000:
            tmp = ckpt_path.with_suffix(".part")
            with httpx.Client(follow_redirects=True, timeout=600.0) as client:
                with client.stream("GET", BANDIT_CKPT_URL) as resp:
                    resp.raise_for_status()
                    with tmp.open("wb") as f:
                        for chunk in resp.iter_bytes(chunk_size=1024 * 512):
                            f.write(chunk)
            tmp.replace(ckpt_path)
            changed = True

        if changed:
            models_volume.commit()

        _setup_msst_imports()
        from models.bandit.core.model import MultiMaskMultiSourceBandSplitRNNSimple

        with cfg_path.open("r", encoding="utf-8") as f:
            cfg = ConfigDict(yaml.load(f, Loader=yaml.FullLoader))
        model = MultiMaskMultiSourceBandSplitRNNSimple(**cfg.model)
        state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        model.load_state_dict(state)
        model.to("cuda").eval()
        self._bandit_model = model
        self._bandit_cfg = cfg
        return model, cfg

    def _run_bandit(
        self,
        in_flac: Path,
        work_dir: Path,
        sfx_gain: float,
        keep_stems: bool,
    ) -> dict[str, bytes]:
        import numpy as np
        import soundfile as sf
        import torch

        model, cfg = self._get_bandit()
        audio_np, sr = sf.read(in_flac, dtype="float32", always_2d=True)
        if audio_np.shape[1] == 1:
            audio_np = np.repeat(audio_np, 2, axis=1)
        elif audio_np.shape[1] > 2:
            audio_np = audio_np[:, :2]

        mix = torch.from_numpy(audio_np.T.copy()).to("cuda")
        length_init = mix.shape[-1]
        chunk_size = int(getattr(cfg.audio, "chunk_size", 264600))
        num_overlap = int(getattr(cfg.inference, "num_overlap", 4))
        step = max(1, chunk_size // num_overlap)
        fade_size = chunk_size // 10
        border = chunk_size - step
        stems_order: list[str] = list(cfg.model.stems)

        use_border = length_init > 2 * border and border > 0
        if use_border:
            mix = torch.nn.functional.pad(mix, (border, border), mode="reflect")
        padded_len = mix.shape[-1]

        win_base = torch.ones(chunk_size, dtype=torch.float32, device="cuda")
        if fade_size > 0 and 2 * fade_size < chunk_size:
            win_base[:fade_size] = torch.linspace(0.0, 1.0, fade_size, device="cuda")
            win_base[-fade_size:] = torch.linspace(1.0, 0.0, fade_size, device="cuda")

        result = torch.zeros((len(stems_order), 2, padded_len), dtype=torch.float32, device="cuda")
        counter = torch.zeros(padded_len, dtype=torch.float32, device="cuda")

        batch_size = 4
        batch_tensors = []
        batch_locs = []
        pos = 0
        with torch.amp.autocast("cuda", enabled=True), torch.no_grad():
            while pos < padded_len:
                part = mix[:, pos : pos + chunk_size]
                clen = part.shape[-1]
                if clen < chunk_size:
                    pad_mode = "reflect" if clen > chunk_size // 2 else "constant"
                    part = torch.nn.functional.pad(part, (0, chunk_size - clen), mode=pad_mode)
                batch_tensors.append(part)
                batch_locs.append((pos, clen))
                pos += step
                if len(batch_tensors) >= batch_size or pos >= padded_len:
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
        result = result[:, :, :length_init].cpu().numpy()

        stems = {name: result[idx] for idx, name in enumerate(stems_order)}
        mixed = stems["speech"] + stems["effects"] * float(sfx_gain)
        peak = float(np.max(np.abs(mixed)))
        if peak > 0.98:
            mixed = np.tanh(mixed * (0.95 / peak)) * 0.98

        buf = io.BytesIO()
        sf.write(buf, mixed.T, sr, format="FLAC", subtype="PCM_24")
        payload: dict[str, bytes] = {"clean_flac": buf.getvalue()}

        if keep_stems:
            for key, stem_key in [("speech_flac", "speech"), ("sfx_flac", "effects"), ("music_flac", "music")]:
                sbuf = io.BytesIO()
                sf.write(sbuf, stems[stem_key].T, sr, format="FLAC", subtype="PCM_24")
                payload[key] = sbuf.getvalue()
        return payload

    def _run_audio_separator(
        self,
        in_flac: Path,
        work_dir: Path,
        model_name: str,
        keep_stems: bool,
    ) -> dict[str, bytes]:
        import logging
        from audio_separator.separator import Separator

        models_volume.reload()
        as_dir = Path("/models/audio_separator")
        as_dir.mkdir(parents=True, exist_ok=True)
        out_dir = work_dir / "as_out"
        out_dir.mkdir(parents=True, exist_ok=True)

        if self._as_sep is None or self._as_model_name != model_name:
            sep = Separator(
                log_level=logging.WARNING,
                model_file_dir=str(as_dir),
                output_dir=str(out_dir),
                output_format="FLAC",
                normalization_threshold=0.95,
                sample_rate=44100,
                use_autocast=True,
            )
            sep.load_model(model_filename=model_name)
            models_volume.commit()
            self._as_sep = sep
            self._as_model_name = model_name
        else:
            self._as_sep.output_dir = str(out_dir)

        files = self._as_sep.separate(str(in_flac))
        vocals_file = None
        inst_file = None
        for f in files:
            p = Path(f) if Path(f).is_absolute() else out_dir / f
            if not p.is_file():
                continue
            low = p.name.lower()
            if "vocals" in low:
                vocals_file = p
            elif "instrumental" in low or "other" in low:
                inst_file = p

        if vocals_file is None:
            for f in files:
                p = Path(f) if Path(f).is_absolute() else out_dir / f
                if p.is_file() and p != inst_file:
                    vocals_file = p
                    break
        if vocals_file is None:
            raise RuntimeError(f"Missing vocals stem from audio-separator: {files}")

        payload: dict[str, bytes] = {"clean_flac": vocals_file.read_bytes()}
        if keep_stems and inst_file is not None:
            payload["music_flac"] = inst_file.read_bytes()
        return payload

    @modal.method()
    def health(self) -> dict:
        import torch

        return {
            "status": "ok",
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "app": APP_NAME,
        }

    @modal.method()
    def separate_audio(
        self,
        flac_bytes: bytes,
        preset: str = "speech_sfx",
        sfx_gain: float = 1.0,
        speech_model: str = "vocals_mel_band_roformer.ckpt",
        keep_stems: bool = False,
    ) -> dict:
        t0 = time.monotonic()
        with tempfile.TemporaryDirectory(prefix="ytclean_") as tmp:
            work_dir = Path(tmp)
            in_flac = work_dir / "input.flac"
            in_flac.write_bytes(flac_bytes)

            if preset == "speech_sfx":
                stems_bytes = self._run_bandit(in_flac, work_dir, sfx_gain, keep_stems)
                model_used = BANDIT_MODEL_NAME
            else:
                model_used = (
                    "Kim_Vocal_2.onnx" if preset == "fast_local" else speech_model
                )
                stems_bytes = self._run_audio_separator(
                    in_flac, work_dir, model_used, keep_stems
                )

            return {
                **stems_bytes,
                "model_used": model_used,
                "gpu_seconds": round(time.monotonic() - t0, 2),
            }
