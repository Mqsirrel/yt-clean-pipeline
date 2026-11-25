"""Persistent application configuration and project path constants."""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
CACHE_DIR = DATA_DIR / "cache"
WORK_DIR = DATA_DIR / "work"
MODELS_DIR = DATA_DIR / "models"
DEFAULT_FALLBACK_OUTPUT = PROJECT_ROOT / "output"
SETTINGS_PATH = DATA_DIR / "settings.json"
DB_PATH = DATA_DIR / "jobs.db"
FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"
VENDOR_MSST_DIR = PROJECT_ROOT / "vendor" / "msst"
CLOUD_MODE = os.environ.get("YTCLEAN_CLOUD_MODE", "0").strip() == "1"
YTDLP_COOKIES_FILE = os.environ.get("YTDLP_COOKIES_FILE", "").strip()

PresetType = Literal["speech_sfx", "speech_only", "fast_local"]
EngineType = Literal["auto", "colab", "local", "hf_zerogpu", "modal"]
ResolutionType = Literal["1080p", "best", "720p", "audio_only"]
ColabTierType = Literal["L4", "T4", "A100"]
SpeechSfxModelType = Literal["dbs_tiger", "bandit_plus"]

SPEECH_SFX_MODELS = [
    {"id": "bandit_plus", "label": "BandIt Plus DnR (Fastest GPU · Recommended)"},
    {"id": "dbs_tiger", "label": "DBS-TIGER-DnR (1.0M · Experimental)"},
]
SPEECH_ONLY_MODELS = [
    "vocals_mel_band_roformer.ckpt",
    "model_bs_roformer_ep_317_sdr_12.9755.ckpt",
    "mel_band_roformer_kim_ft2_bleedless_unwa.ckpt",
]
FAST_LOCAL_MODEL = "Kim_Vocal_2.onnx"


def _default_output_dir() -> str:
    preferred = Path.home() / "Videos" / "YT-Clean"
    try:
        preferred.mkdir(parents=True, exist_ok=True)
        if os.access(preferred, os.W_OK):
            return str(preferred)
    except OSError:
        pass
    DEFAULT_FALLBACK_OUTPUT.mkdir(parents=True, exist_ok=True)
    return str(DEFAULT_FALLBACK_OUTPUT)


class AppSettings(BaseModel):
    """User-configurable settings stored in data/settings.json."""

    output_dir: str = Field(default_factory=_default_output_dir)
    default_preset: PresetType = "speech_sfx"
    default_engine: EngineType = "auto"
    default_resolution: ResolutionType = "1080p"
    loudnorm: bool = True
    keep_source_cache: bool = Field(default_factory=lambda: not CLOUD_MODE)
    keep_stems: bool = False
    cookies_browser: str = ""
    sfx_gain: float = Field(default=1.0, ge=0.0, le=1.5)
    pin_code: str = Field(default_factory=lambda: os.environ.get("YTCLEAN_PIN_CODE", ""))
    colab_gpu_tier: ColabTierType = "L4"
    colab_idle_timeout_min: int = Field(default=4, ge=1, le=30)
    colab_use_drive_cache: bool = Field(default_factory=lambda: not CLOUD_MODE)
    colab_session_name: str = "ytclean"
    modal_app_name: str = "yt-clean-pipeline-gpu"
    hf_token: str = ""
    hf_sam_model: str = "sam-audio-base"
    hf_roformer_model: str = "BS-Roformer-Viperx-1297"
    public_url: str = ""
    speech_sfx_model: SpeechSfxModelType = "bandit_plus"
    speech_only_model: str = "vocals_mel_band_roformer.ckpt"


class SettingsManager:
    """Thread-safe atomic JSON persistence for AppSettings."""

    def __init__(self, path: Path = SETTINGS_PATH) -> None:
        self.path = path
        self._lock = threading.Lock()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._settings = self._load()

    def _load(self) -> AppSettings:
        if self.path.is_file():
            try:
                raw = json.loads(self.path.read_text(encoding="utf-8"))
                return AppSettings(**raw)
            except Exception:
                pass
        settings = AppSettings()
        self._save_unlocked(settings)
        return settings

    def _save_unlocked(self, settings: AppSettings) -> None:
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(settings.model_dump_json(indent=2), encoding="utf-8")
        tmp.replace(self.path)

    def get(self) -> AppSettings:
        with self._lock:
            return self._settings.model_copy()

    def update(self, patch: dict) -> AppSettings:
        with self._lock:
            merged = self._settings.model_dump()
            merged.update({k: v for k, v in patch.items() if v is not None})
            updated = AppSettings(**merged)
            # Ensure output directory exists and is writable
            out_dir = Path(updated.output_dir).expanduser()
            out_dir.mkdir(parents=True, exist_ok=True)
            updated.output_dir = str(out_dir)
            self._settings = updated
            self._save_unlocked(updated)
            return updated.model_copy()
