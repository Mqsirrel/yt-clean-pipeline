"""Remote CUDA separation script executed inside a Google Colab GPU kernel via `colab exec`.

Reads configuration from environment variables injected by `colab exec --env`:
  YTCLEAN_INPUT      - Remote input FLAC path (e.g. /content/ytclean_work/<id>/input.flac)
  YTCLEAN_OUT_DIR    - Remote output directory (e.g. /content/ytclean_work/<id>/out)
  YTCLEAN_PRESET     - speech_sfx | speech_only | fast_local
  YTCLEAN_SFX_GAIN   - float (default 1.0)
  YTCLEAN_KEEP_STEMS - "1" or "0"
  YTCLEAN_SPEECH_MODEL - audio-separator checkpoint filename
  YTCLEAN_USE_DRIVE  - "1" or "0"

Because Colab's Jupyter kernel persists across `colab exec` calls in the same session,
loaded PyTorch/RoFormer/BandIt models stay warm in GPU VRAM in `_YTCLEAN_KERNEL_STATE`.
"""

from __future__ import annotations

import gc
import importlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
import types
from pathlib import Path


def _emit_progress(pct: float, msg: str) -> None:
    print(f"YTCLEAN_PROGRESS:{pct:.1f}:{msg}", flush=True)


def _ensure_dependencies(cache_root: Path) -> None:
    needed = [
        ("audio_separator", "audio-separator[gpu]"),
        ("audioread", "audioread"),
        ("soundfile", "soundfile"),
        ("yaml", "pyyaml"),
        ("ml_collections", "ml-collections"),
        ("einops", "einops"),
        ("spafe", "spafe>=0.3.2"),
        ("httpx", "httpx"),
    ]
    missing_pkgs: list[str] = []
    for mod_name, pkg_spec in needed:
        try:
            importlib.import_module(mod_name)
        except Exception:
            missing_pkgs.append(pkg_spec)

    if not missing_pkgs:
        return

    _emit_progress(12.0, "Installing audio separation packages on Colab GPU (one-time per VM)...")
    env = os.environ.copy()
    pip_cache = cache_root / "pip_cache"
    pip_cache.mkdir(parents=True, exist_ok=True)
    env["PIP_CACHE_DIR"] = str(pip_cache)
    env["UV_CACHE_DIR"] = str(cache_root / "uv_cache")

    uv_bin = shutil.which("uv")
    if uv_bin:
        cmd = [uv_bin, "pip", "install", "--system", "--quiet", *missing_pkgs]
    else:
        cmd = [sys.executable, "-m", "pip", "install", "--quiet", *missing_pkgs]

    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        if uv_bin:
            proc2 = subprocess.run(
                [sys.executable, "-m", "pip", "install", "--quiet", *missing_pkgs],
                env=env,
                capture_output=True,
                text=True,
            )
            if proc2.returncode != 0:
                raise RuntimeError(f"Package install failed on Colab: {proc2.stderr[-800:]}")
        else:
            raise RuntimeError(f"Package install failed on Colab: {proc.stderr[-800:]}")


def _ensure_dbs_tiger_deps(cache_root: Path) -> None:
    try:
        importlib.import_module("dbs.models")
        importlib.import_module("soundfile")
        return
    except Exception:
        pass

    _emit_progress(12.0, "Installing fast DBS-TIGER packages on Colab GPU (one-time per VM)...")
    env = os.environ.copy()
    pip_cache = cache_root / "pip_cache"
    pip_cache.mkdir(parents=True, exist_ok=True)
    env["PIP_CACHE_DIR"] = str(pip_cache)
    env["UV_CACHE_DIR"] = str(cache_root / "uv_cache")

    cmds = [
        [sys.executable, "-m", "pip", "install", "--quiet", "rotary-embedding-torch", "soundfile", "huggingface_hub", "safetensors", "einops"],
        [sys.executable, "-m", "pip", "install", "--quiet", "--no-deps", "git+https://github.com/JusperLee/Dynamic-Band-Splitting.git"],
    ]
    uv_bin = shutil.which("uv")
    if uv_bin:
        cmds = [
            [uv_bin, "pip", "install", "--system", "--quiet", "rotary-embedding-torch", "soundfile", "huggingface_hub", "safetensors", "einops"],
            [uv_bin, "pip", "install", "--system", "--quiet", "--no-deps", "git+https://github.com/JusperLee/Dynamic-Band-Splitting.git"],
        ]
    for cmd in cmds:
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"DBS-TIGER install failed on Colab: {proc.stderr[-600:]}")


def _ensure_bandit_deps(cache_root: Path) -> None:
    needed = [
        ("soundfile", "soundfile"),
        ("yaml", "pyyaml"),
        ("ml_collections", "ml-collections"),
        ("einops", "einops"),
        ("spafe", "spafe>=0.3.2"),
        ("httpx", "httpx"),
    ]
    missing_pkgs: list[str] = []
    for mod_name, pkg_spec in needed:
        try:
            importlib.import_module(mod_name)
        except Exception:
            missing_pkgs.append(pkg_spec)

    if not missing_pkgs:
        return

    _emit_progress(12.0, "Installing BandIt Plus packages on Colab GPU (one-time per VM)...")
    env = os.environ.copy()
    pip_cache = cache_root / "pip_cache"
    pip_cache.mkdir(parents=True, exist_ok=True)
    env["PIP_CACHE_DIR"] = str(pip_cache)
    env["UV_CACHE_DIR"] = str(cache_root / "uv_cache")

    uv_bin = shutil.which("uv")
    cmd = (
        [uv_bin, "pip", "install", "--system", "--quiet", *missing_pkgs]
        if uv_bin
        else [sys.executable, "-m", "pip", "install", "--quiet", *missing_pkgs]
    )
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if proc.returncode != 0 and uv_bin:
        proc = subprocess.run(
            [sys.executable, "-m", "pip", "install", "--quiet", *missing_pkgs],
            env=env,
            capture_output=True,
            text=True,
        )
    if proc.returncode != 0:
        raise RuntimeError(f"BandIt dependency install failed on Colab: {proc.stderr[-600:]}")


def _ensure_msst_repo(cache_root: Path) -> Path:
    msst_dir = cache_root / "msst"
    bandit_check = msst_dir / "models" / "bandit" / "core" / "model" / "bsrnn" / "wrapper.py"
    if bandit_check.is_file():
        return msst_dir

    _emit_progress(16.0, "Caching BandIt Plus architecture...")
    local_tmp = Path("/content/msst_tmp")
    if local_tmp.exists():
        shutil.rmtree(local_tmp, ignore_errors=True)
    proc = subprocess.run(
        [
            "git",
            "clone",
            "--depth",
            "1",
            "https://github.com/ZFTurbo/Music-Source-Separation-Training.git",
            str(local_tmp),
        ],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Failed to clone MSST repo: {proc.stderr[-500:]}")

    if msst_dir.exists():
        shutil.rmtree(msst_dir, ignore_errors=True)
    shutil.copytree(local_tmp, msst_dir)
    shutil.rmtree(local_tmp, ignore_errors=True)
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


def _run_bandit(
    *,
    input_flac: Path,
    out_dir: Path,
    cache_root: Path,
    sfx_gain: float,
    keep_stems: bool,
    kernel_state: dict,
) -> str:
    import httpx
    import numpy as np
    import soundfile as sf
    import torch
    import yaml
    from ml_collections import ConfigDict

    model_name = "model_bandit_plus_dnr_sdr_11.47.chpt"
    ckpt_url = (
        "https://huggingface.co/Pragmaticl/music-source-separation-training-model/"
        "resolve/main/model_bandit_plus_dnr_sdr_11.47.chpt"
    )
    cfg_url = (
        "https://huggingface.co/Eddycrack864/Music-Source-Separation-Training/"
        "resolve/main/config_dnr_bandit_bsrnn_multi_mus64.yaml"
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if "bandit_model" not in kernel_state:
        msst_root = _ensure_msst_repo(cache_root)
        bandit_dir = cache_root / "models" / "bandit_dnr"
        bandit_dir.mkdir(parents=True, exist_ok=True)
        cfg_path = bandit_dir / "config_dnr_bandit_bsrnn_multi_mus64.yaml"
        ckpt_path = bandit_dir / model_name

        if not cfg_path.is_file():
            vendor_cfg = msst_root / "configs" / "config_dnr_bandit_bsrnn_multi_mus64.yaml"
            if vendor_cfg.is_file():
                shutil.copy2(vendor_cfg, cfg_path)
            else:
                r = httpx.get(cfg_url, follow_redirects=True, timeout=60.0)
                r.raise_for_status()
                cfg_path.write_bytes(r.content)

        if not ckpt_path.is_file() or ckpt_path.stat().st_size < 1_000_000:
            _emit_progress(20.0, "Downloading BandIt Plus DnR weights into cache...")
            tmp = ckpt_path.with_suffix(".part")
            with httpx.Client(follow_redirects=True, timeout=600.0) as client:
                with client.stream("GET", ckpt_url) as resp:
                    resp.raise_for_status()
                    with tmp.open("wb") as f:
                        for chunk in resp.iter_bytes(chunk_size=1024 * 512):
                            f.write(chunk)
            tmp.replace(ckpt_path)

        _emit_progress(26.0, "Loading BandIt Plus DnR onto Colab GPU...")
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
        kernel_state["bandit_model"] = model
        kernel_state["bandit_cfg"] = cfg

    model = kernel_state["bandit_model"]
    cfg = kernel_state["bandit_cfg"]

    audio_np, sr = sf.read(input_flac, dtype="float32", always_2d=True)
    if audio_np.shape[1] == 1:
        audio_np = np.repeat(audio_np, 2, axis=1)
    elif audio_np.shape[1] > 2:
        audio_np = audio_np[:, :2]

    mix = torch.from_numpy(audio_np.T.copy()).to(device)
    length_init = mix.shape[-1]
    chunk_size = int(getattr(cfg.audio, "chunk_size", 264600))
    num_overlap = max(1, int(os.environ.get("YTCLEAN_BANDIT_OVERLAP", "2")))
    step = max(1, chunk_size // num_overlap)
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
        batch_size = 8 if vram_gb >= 20.0 else 4
    else:
        batch_size = 1
    total_windows = max(1, math.ceil(padded_len / step))
    batch_tensors = []
    batch_locs = []
    pos = 0
    win_idx = 0

    _emit_progress(30.0, "Removing music on Colab GPU (BandIt Plus DnR)...")
    with torch.amp.autocast(device.type, enabled=(device.type == "cuda")), torch.no_grad():
        while pos < padded_len:
            part = mix[:, pos : pos + chunk_size]
            clen = part.shape[-1]
            if clen < chunk_size:
                pad_mode = "reflect" if clen > chunk_size // 2 else "constant"
                part = torch.nn.functional.pad(part, (0, chunk_size - clen), mode=pad_mode)
            batch_tensors.append(part)
            batch_locs.append((pos, clen))
            pos += step
            win_idx += 1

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
                pct = 30.0 + min(62.0, (win_idx / total_windows) * 62.0)
                _emit_progress(pct, f"Removing music on Colab GPU ({win_idx}/{total_windows})...")

    result /= torch.clamp(counter, min=1e-8).view(1, 1, -1)
    if use_border:
        result = result[:, :, border:-border]
    result_np = result[:, :, :length_init].cpu().numpy()
    del mix, result, counter
    if device.type == "cuda":
        torch.cuda.empty_cache()

    stems = {name: result_np[idx] for idx, name in enumerate(stems_order)}
    mixed = stems["speech"] + stems["effects"] * float(sfx_gain)
    peak = float(np.max(np.abs(mixed)))
    if peak > 0.98:
        mixed = np.tanh(mixed * (0.95 / peak)) * 0.98

    sf.write(out_dir / "clean.flac", mixed.T, sr, format="FLAC", subtype="PCM_24")
    if keep_stems:
        sf.write(out_dir / "speech.flac", stems["speech"].T, sr, format="FLAC", subtype="PCM_24")
        sf.write(out_dir / "sfx.flac", stems["effects"].T, sr, format="FLAC", subtype="PCM_24")
        sf.write(out_dir / "music.flac", stems["music"].T, sr, format="FLAC", subtype="PCM_24")

    gc.collect()
    return model_name


def _run_roformer(
    *,
    input_flac: Path,
    out_dir: Path,
    cache_root: Path,
    model_name: str,
    keep_stems: bool,
    kernel_state: dict,
) -> str:
    import logging
    import torch
    from audio_separator.separator import Separator

    as_models_dir = cache_root / "models" / "audio_separator"
    as_models_dir.mkdir(parents=True, exist_ok=True)
    tmp_out = out_dir / "as_tmp"
    tmp_out.mkdir(parents=True, exist_ok=True)

    cached_sep = kernel_state.get("as_sep")
    cached_name = kernel_state.get("as_model_name")

    if cached_sep is None or cached_name != model_name:
        _emit_progress(24.0, f"Loading {model_name} onto Colab GPU...")
        sep = Separator(
            log_level=logging.WARNING,
            model_file_dir=str(as_models_dir),
            output_dir=str(tmp_out),
            output_format="FLAC",
            normalization_threshold=0.95,
            sample_rate=44100,
            use_autocast=torch.cuda.is_available(),
        )
        sep.load_model(model_filename=model_name)
        kernel_state["as_sep"] = sep
        kernel_state["as_model_name"] = model_name
    else:
        sep = cached_sep
        sep.output_dir = str(tmp_out)
        if getattr(sep, "model_instance", None) is not None:
            sep.model_instance.output_dir = str(tmp_out)

    _emit_progress(40.0, f"Isolating vocals on Colab GPU ({model_name})...")
    files = sep.separate(str(input_flac))

    vocals_file = None
    inst_file = None
    resolved: list[Path] = []
    for f in files:
        p = Path(f) if Path(f).is_absolute() else tmp_out / f
        if p.is_file():
            resolved.append(p)
        else:
            # Fallback search in current working directory if separator ignored output_dir
            alt = Path(f).resolve()
            if alt.is_file():
                resolved.append(alt)

    for p in resolved:
        low = p.name.lower()
        if "(vocals)" in low or "_vocals_" in low:
            vocals_file = p
        elif "(instrumental)" in low or "(other)" in low or "_instrumental_" in low:
            inst_file = p
    if vocals_file is None:
        for p in resolved:
            if p != inst_file:
                vocals_file = p
                break
    if vocals_file is None:
        raise RuntimeError(f"audio-separator produced no vocals file: {files}")

    shutil.move(str(vocals_file), str(out_dir / "clean.flac"))
    if keep_stems and inst_file is not None and inst_file.is_file():
        shutil.move(str(inst_file), str(out_dir / "music.flac"))
    shutil.rmtree(tmp_out, ignore_errors=True)
    return model_name


def _prepare_input_flac(out_dir: Path) -> Path:
    parts_raw = os.environ.get("YTCLEAN_INPUT_PARTS", "").strip()
    input_ext = os.environ.get("YTCLEAN_INPUT_EXT", ".opus").strip() or ".opus"
    if not input_ext.startswith("."):
        input_ext = f".{input_ext}"
    work_parent = out_dir.parent
    work_parent.mkdir(parents=True, exist_ok=True)

    if parts_raw:
        parts = [Path(p) for p in json.loads(parts_raw)]
    else:
        parts = [Path(os.environ["YTCLEAN_INPUT"])]

    if len(parts) == 1:
        assembled = parts[0]
    else:
        suffix = input_ext if parts[0].name.endswith(".part000") else (parts[0].suffix or input_ext)
        assembled = work_parent / f"assembled_input{suffix}"
        with assembled.open("wb") as dst:
            for p in parts:
                with p.open("rb") as src:
                    shutil.copyfileobj(src, dst, length=1024 * 1024)

    if assembled.suffix.lower() == ".flac":
        return assembled

    _emit_progress(11.0, "Decoding audio on Colab VM...")
    decoded_flac = work_parent / "decoded_44k.flac"
    proc = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(assembled),
            "-vn",
            "-ac",
            "2",
            "-ar",
            "44100",
            "-sample_fmt",
            "s32",
            "-c:a",
            "flac",
            str(decoded_flac),
        ],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0 or not decoded_flac.is_file():
        raise RuntimeError(f"On-VM ffmpeg decode failed: {proc.stderr[-400:]}")
    return decoded_flac


def _run_dbs_tiger(
    *,
    input_flac: Path,
    out_dir: Path,
    cache_root: Path,
    sfx_gain: float,
    keep_stems: bool,
    kernel_state: dict,
) -> str:
    import numpy as np
    import soundfile as sf
    import torch
    from dbs.models import DBSTIGER

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_id = "JusperLee/DBS-TIGER-DnR"

    if "dbs_tiger_model" not in kernel_state:
        hf_cache = cache_root / "hf"
        hf_cache.mkdir(parents=True, exist_ok=True)
        _emit_progress(22.0, "Loading DBS-TIGER-DnR onto Colab GPU...")
        model = DBSTIGER.from_pretrained(model_id, cache_dir=str(hf_cache))
        model.to(device).eval()
        kernel_state["dbs_tiger_model"] = model

    model = kernel_state["dbs_tiger_model"]

    audio_np, sr = sf.read(input_flac, dtype="float32", always_2d=True)
    if audio_np.shape[1] == 1:
        audio_np = np.repeat(audio_np, 2, axis=1)
    elif audio_np.shape[1] > 2:
        audio_np = audio_np[:, :2]

    mix = torch.from_numpy(audio_np.T.copy()).to(device)  # [2, T]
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

    # Stems order per JusperLee/DBS-TIGER-DnR: 0=music, 1=sfx, 2=speech
    result = torch.zeros((3, 2, length_init), dtype=torch.float32, device=device)
    counter = torch.zeros(length_init, dtype=torch.float32, device=device)

    if device.type == "cuda":
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        batch_size = 16 if vram_gb >= 20.0 else 8
    else:
        batch_size = 2

    items: list[tuple[int, int, int, torch.Tensor]] = []
    for ch in range(2):
        for idx, start in enumerate(starts):
            end = min(length_init, start + chunk_size)
            valid = end - start
            piece = mix[ch, start:end]
            if valid < chunk_size:
                piece = torch.nn.functional.pad(piece, (0, chunk_size - valid))
            first = start == 0
            last = end >= length_init
            items.append((ch, start, valid, piece))

    total_items = max(1, len(items))
    _emit_progress(30.0, "Removing music on Colab GPU (DBS-TIGER-DnR)...")
    with torch.amp.autocast(device.type, enabled=(device.type == "cuda")), torch.inference_mode():
        for i in range(0, total_items, batch_size):
            batch = items[i : i + batch_size]
            arr = torch.stack([it[3] for it in batch], dim=0).unsqueeze(1)  # [B, 1, T]
            out = model(arr)
            if isinstance(out, (tuple, list)):
                out = out[0]
            out = out.float()  # [B, 3, T]
            if out.ndim != 3 or out.shape[1] != 3:
                raise RuntimeError(f"Unexpected DBS-TIGER output shape: {tuple(out.shape)}")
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
            done_items = min(total_items, i + len(batch))
            pct = 30.0 + (done_items / total_items) * 62.0
            _emit_progress(pct, f"Removing music on Colab GPU ({done_items}/{total_items})...")

    result /= torch.clamp(counter, min=1e-8).view(1, 1, -1)
    result_np = result.cpu().numpy()
    del mix, result, counter, items
    if device.type == "cuda":
        torch.cuda.empty_cache()

    music_st = result_np[0]
    sfx_st = result_np[1]
    speech_st = result_np[2]
    mixed = speech_st + sfx_st * float(sfx_gain)
    peak = float(np.max(np.abs(mixed)))
    if peak > 0.98:
        mixed = np.tanh(mixed * (0.95 / peak)) * 0.98

    sf.write(out_dir / "clean.flac", mixed.T, sr, format="FLAC", subtype="PCM_24")
    if keep_stems:
        sf.write(out_dir / "speech.flac", speech_st.T, sr, format="FLAC", subtype="PCM_24")
        sf.write(out_dir / "sfx.flac", sfx_st.T, sr, format="FLAC", subtype="PCM_24")
        sf.write(out_dir / "music.flac", music_st.T, sr, format="FLAC", subtype="PCM_24")

    gc.collect()
    return "DBS-TIGER-DnR"


def _encode_m4a(src_flac: Path, dst_m4a: Path, loudnorm: bool = True, bitrate: str = "192k") -> Path:
    import re

    af_args: list[str] = []
    if loudnorm:
        vproc = subprocess.run(
            ["ffmpeg", "-hide_banner", "-i", str(src_flac), "-af", "volumedetect", "-f", "null", "-"],
            capture_output=True,
            text=True,
        )
        m = re.search(r"mean_volume:\s*(-?\d+(?:\.\d+)?)\s*dB", vproc.stderr or "")
        gain_db = 0.0
        if m:
            mean_db = float(m.group(1))
            if mean_db > -70.0:
                gain_db = max(-6.0, min(12.0, -18.0 - mean_db))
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
            bitrate,
            "-movflags",
            "+faststart",
            str(dst_m4a),
        ],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0 or not dst_m4a.is_file():
        raise RuntimeError(f"On-VM M4A encode failed: {proc.stderr[-400:]}")
    return dst_m4a


def _encode_opus(src_flac: Path, dst_opus: Path, bitrate: str = "160k") -> Path:
    proc = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(src_flac),
            "-vn",
            "-ac",
            "2",
            "-c:a",
            "libopus",
            "-b:a",
            bitrate,
            "-vbr",
            "on",
            str(dst_opus),
        ],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0 or not dst_opus.is_file():
        raise RuntimeError(f"On-VM Opus encode failed: {proc.stderr[-400:]}")
    return dst_opus


def _split_if_large(file_path: Path, max_part_bytes: int = 30 * 1024 * 1024) -> list[str]:
    if file_path.stat().st_size <= max_part_bytes:
        return []
    parts: list[str] = []
    idx = 0
    with file_path.open("rb") as f:
        while True:
            chunk = f.read(max_part_bytes)
            if not chunk:
                break
            part_path = file_path.parent / f"{file_path.name}.part{idx:03d}"
            part_path.write_bytes(chunk)
            parts.append(part_path.name)
            idx += 1
    return parts


def _main() -> None:
    import threading

    t0 = time.monotonic()
    kernel_state = globals().setdefault("_YTCLEAN_KERNEL_STATE", {})

    stop_hb = threading.Event()

    def _heartbeat() -> None:
        while not stop_hb.wait(15.0):
            print("YTCLEAN_HEARTBEAT", flush=True)

    hb_thread = threading.Thread(target=_heartbeat, daemon=True)
    hb_thread.start()

    try:
        out_dir = Path(os.environ["YTCLEAN_OUT_DIR"])
        preset = os.environ.get("YTCLEAN_PRESET", "speech_sfx")
        sfx_gain = float(os.environ.get("YTCLEAN_SFX_GAIN", "1.0"))
        keep_stems = os.environ.get("YTCLEAN_KEEP_STEMS", "0") == "1"
        speech_model = os.environ.get("YTCLEAN_SPEECH_MODEL", "vocals_mel_band_roformer.ckpt")
        sfx_model = os.environ.get("YTCLEAN_SFX_MODEL", "bandit_plus")
        use_loudnorm = os.environ.get("YTCLEAN_LOUDNORM", "1") == "1"
        use_drive = os.environ.get("YTCLEAN_USE_DRIVE", "1") == "1"

        out_dir.mkdir(parents=True, exist_ok=True)
        input_flac = _prepare_input_flac(out_dir)

        drive_root = Path("/content/drive/MyDrive")
        drive_cached = use_drive and drive_root.is_dir()
        cache_root = (drive_root / "yt-clean-cache") if drive_cached else Path("/content/yt-clean-cache")
        cache_root.mkdir(parents=True, exist_ok=True)

        if preset == "speech_sfx":
            if sfx_model == "dbs_tiger":
                _ensure_dbs_tiger_deps(cache_root)
            else:
                _ensure_bandit_deps(cache_root)
        else:
            _ensure_dependencies(cache_root)

        import torch

        gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"

        if preset == "speech_sfx":
            if sfx_model == "dbs_tiger":
                model_used = _run_dbs_tiger(
                    input_flac=input_flac,
                    out_dir=out_dir,
                    cache_root=cache_root,
                    sfx_gain=sfx_gain,
                    keep_stems=keep_stems,
                    kernel_state=kernel_state,
                )
            else:
                model_used = _run_bandit(
                    input_flac=input_flac,
                    out_dir=out_dir,
                    cache_root=cache_root,
                    sfx_gain=sfx_gain,
                    keep_stems=keep_stems,
                    kernel_state=kernel_state,
                )
        else:
            target_model = "Kim_Vocal_2.onnx" if preset == "fast_local" else speech_model
            model_used = _run_roformer(
                input_flac=input_flac,
                out_dir=out_dir,
                cache_root=cache_root,
                model_name=target_model,
                keep_stems=keep_stems,
                kernel_state=kernel_state,
            )

        _emit_progress(93.0, "Encoding & normalizing cleaned AAC audio on Colab...")
        clean_flac = out_dir / "clean.flac"
        clean_m4a = out_dir / "clean.m4a"
        _encode_m4a(clean_flac, clean_m4a, loudnorm=use_loudnorm, bitrate="192k")
        clean_flac.unlink(missing_ok=True)
        download_parts = _split_if_large(clean_m4a)

        stem_files: list[str] = []
        if keep_stems:
            for name in ("speech", "sfx", "music"):
                sf_path = out_dir / f"{name}.flac"
                if sf_path.is_file():
                    so_path = out_dir / f"{name}.opus"
                    _encode_opus(sf_path, so_path, bitrate="160k")
                    sf_path.unlink(missing_ok=True)
                    stem_files.append(so_path.name)

        _emit_progress(95.0, "Finished GPU separation, downloading result...")
        payload = {
            "model_used": model_used,
            "gpu_name": gpu_name,
            "drive_cached": drive_cached,
            "elapsed_sec": round(time.monotonic() - t0, 2),
            "clean_filename": clean_m4a.name,
            "already_normalized": use_loudnorm,
            "download_parts": download_parts,
            "stems": stem_files,
        }
        print("YTCLEAN_DONE:" + json.dumps(payload), flush=True)
    finally:
        stop_hb.set()


_main()
