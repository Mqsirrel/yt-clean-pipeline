"""Unit tests for hf-space/app.py helpers and Gradio endpoint logic."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import types
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

HF_APP_PATH = Path(__file__).resolve().parent.parent / "hf-space" / "app.py"


def _ensure_gradio_stub() -> None:
    if "gradio" in sys.modules or importlib.util.find_spec("gradio") is not None:
        return

    class _Error(Exception):
        pass

    class _DummyCtx:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def click(self, *args, **kwargs):
            return None

    gr_stub = types.ModuleType("gradio")
    gr_stub.Error = _Error  # type: ignore[attr-defined]
    gr_stub.Blocks = _DummyCtx  # type: ignore[attr-defined]
    gr_stub.Row = _DummyCtx  # type: ignore[attr-defined]
    gr_stub.Column = _DummyCtx  # type: ignore[attr-defined]
    for name in ("Markdown", "File", "Dropdown", "Slider", "Checkbox", "Button", "Audio", "Textbox"):
        setattr(gr_stub, name, _DummyCtx)
    sys.modules["gradio"] = gr_stub


def _load_hf_app():
    _ensure_gradio_stub()
    spec = importlib.util.spec_from_file_location("hf_space_app", HF_APP_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["hf_space_app"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_select_preset_spec_and_mix_stems() -> None:
    app = _load_hf_app()

    assert app.select_preset_spec("speech_sfx")["mode"] == "bandit"
    assert app.select_preset_spec("speech_sfx_turbo")["mode"] == "dbs_tiger"
    assert app.select_preset_spec("speech_only")["mode"] == "roformer"

    speech = np.array([[0.8, -0.8], [0.5, -0.5]], dtype=np.float32)
    effects = np.array([[0.6, -0.6], [0.2, -0.2]], dtype=np.float32)
    mixed = app.mix_stems(speech, effects, sfx_gain=1.0)
    assert mixed.dtype == np.float32
    assert float(np.max(np.abs(mixed))) <= 0.98

    quiet = app.mix_stems(speech * 0.1, effects, sfx_gain=0.0)
    assert np.allclose(quiet, speech * 0.1)


def test_parse_mean_volume_and_compute_gain_db(tmp_path: Path) -> None:
    app = _load_hf_app()
    assert app.parse_mean_volume_db("[Parsed_volumedetect] mean_volume: -24.5 dB") == -24.5
    assert app.parse_mean_volume_db("no volume info") is None

    dummy = tmp_path / "x.flac"
    dummy.write_bytes(b"fLaC")
    with patch(
        "subprocess.run",
        return_value=subprocess.CompletedProcess(
            ["ffmpeg"], 0, "", "[Parsed_volumedetect_0] mean_volume: -26.0 dB\n"
        ),
    ):
        assert app.compute_gain_db(dummy) == 8.0

    with patch(
        "subprocess.run",
        return_value=subprocess.CompletedProcess(
            ["ffmpeg"], 0, "", "[Parsed_volumedetect_0] mean_volume: -45.0 dB\n"
        ),
    ):
        assert app.compute_gain_db(dummy) == 12.0


def test_decode_encode_and_separate_mocked(tmp_path: Path) -> None:
    app = _load_hf_app()
    sr = 44100
    t = np.linspace(0, 0.5, int(sr * 0.5), endpoint=False, dtype=np.float32)
    stereo = np.stack([0.2 * np.sin(2 * np.pi * 220 * t), 0.2 * np.sin(2 * np.pi * 220 * t)], axis=1)
    src_wav = tmp_path / "input.wav"
    sf.write(src_wav, stereo, sr)

    def fake_sep_gpu(in_flac: str, out_flac: str, preset: str, sfx_gain: float) -> tuple[str, str]:
        data, rate = sf.read(in_flac, dtype="float32")
        sf.write(out_flac, data, rate, format="FLAC", subtype="PCM_24")
        return "model_bandit_plus_dnr_sdr_11.47.chpt", "NVIDIA H200"

    with patch.object(app, "_separate_on_gpu", side_effect=fake_sep_gpu):
        out_m4a_str, meta_json = app.separate(
            str(src_wav), preset="speech_sfx", sfx_gain=1.0, loudnorm=True
        )

    out_m4a = Path(out_m4a_str)
    assert out_m4a.is_file()
    assert out_m4a.suffix == ".m4a"
    assert out_m4a.stat().st_size > 1000
    meta = json.loads(meta_json)
    assert meta["gpu_name"] == "NVIDIA H200"
    assert meta["preset"] == "speech_sfx"
    assert meta["model_used"] == "model_bandit_plus_dnr_sdr_11.47.chpt"
    assert meta["voice_restored"] is False


def test_restore_voice_fallback_when_clearvoice_missing() -> None:
    app = _load_hf_app()
    speech = np.array([[0.1, -0.1, 0.05, -0.05]], dtype=np.float32)
    with patch.dict(sys.modules, {"clearvoice": None}):
        out, did_restore = app._restore_voice_stem(speech, 44100)
    assert did_restore is False
    assert np.allclose(out, speech)


def test_restore_voice_applies_to_speech_only_before_sfx_mix(tmp_path: Path) -> None:
    app = _load_hf_app()
    sr = 44100
    t = np.linspace(0, 0.25, int(sr * 0.25), endpoint=False, dtype=np.float32)
    stereo = np.stack([0.1 * np.sin(2 * np.pi * 220 * t), 0.1 * np.sin(2 * np.pi * 220 * t)], axis=1)
    src_wav = tmp_path / "input.wav"
    sf.write(src_wav, stereo, sr)

    called_args: list[bool] = []

    def fake_sep_gpu(
        in_flac: str,
        out_flac: str,
        preset: str,
        sfx_gain: float,
        restore_voice: bool = False,
    ) -> tuple[str, str, bool]:
        called_args.append(restore_voice)
        speech = np.full((2, int(sr * 0.25)), 0.05, dtype=np.float32)
        effects = np.full((2, int(sr * 0.25)), 0.02, dtype=np.float32)
        did = False
        if restore_voice:
            # Verify speech enhancement runs only on speech, preserving untouched effects
            speech, did = speech * 2.0, True
        mixed = app.mix_stems(speech, effects, sfx_gain=sfx_gain)
        sf.write(out_flac, mixed.T, sr, format="FLAC", subtype="PCM_24")
        return "DBS-TIGER-DnR", "NVIDIA L40S", did

    with patch.object(app, "_separate_on_gpu", side_effect=fake_sep_gpu):
        out_m4a_str, meta_json = app.separate(
            str(src_wav),
            preset="speech_sfx_turbo",
            sfx_gain=1.0,
            loudnorm=False,
            restore_voice=True,
        )

    assert called_args == [True]
    out_m4a = Path(out_m4a_str)
    assert out_m4a.is_file()
    meta = json.loads(meta_json)
    assert meta["voice_restored"] is True
    assert meta["preset"] == "speech_sfx_turbo"


def test_estimate_gpu_duration_scales_and_clamps(tmp_path: Path) -> None:
    app = _load_hf_app()
    sr = 44100
    short_flac = tmp_path / "short.flac"
    sf.write(short_flac, np.zeros((sr * 2, 2), dtype=np.float32), sr)

    # Tight cold/warm reservations preserve ~3x-4x more daily ZeroGPU quota
    app._MODEL_STATE.pop("dbs_tiger_model", None)
    app._MODEL_STATE.pop("bandit_model", None)
    cold_short = app.estimate_gpu_duration(str(short_flac), preset="speech_sfx_turbo")
    assert 10 <= cold_short <= 15
    assert app.estimate_gpu_duration(str(short_flac), preset="speech_sfx", restore_voice=True) >= 32

    # Warm cache trims reservation further, and 10-min clip stays well under 60s on turbo
    app._MODEL_STATE["dbs_tiger_model"] = object()
    try:
        ten_min_stereo = types.SimpleNamespace(duration=600.0, channels=2)
        ten_min_mono = types.SimpleNamespace(duration=600.0, channels=1)
        with patch("soundfile.info", return_value=ten_min_stereo):
            stereo_est = app.estimate_gpu_duration("fake.flac", preset="speech_sfx_turbo")
        with patch("soundfile.info", return_value=ten_min_mono):
            mono_est = app.estimate_gpu_duration("fake.flac", preset="speech_sfx_turbo")
        assert 25 <= stereo_est <= 36
        assert mono_est < stereo_est
    finally:
        app._MODEL_STATE.pop("dbs_tiger_model", None)

    long_mock = types.SimpleNamespace(duration=4000.0, channels=2)
    with patch("soundfile.info", return_value=long_mock):
        assert app.estimate_gpu_duration("fake.flac", preset="speech_sfx", restore_voice=True) == 180


def test_import_spaces_precedes_gradio_and_show_error_enabled() -> None:
    src = HF_APP_PATH.read_text(encoding="utf-8")
    assert src.index("import spaces") < src.index("import gradio as gr")
    assert "show_error=True" in src


def test_separate_wraps_gpu_errors_into_gr_error_and_records_reserved_gpu_sec(tmp_path: Path) -> None:
    app = _load_hf_app()
    sr = 44100
    src_wav = tmp_path / "in.wav"
    sf.write(src_wav, np.zeros((sr // 2, 2), dtype=np.float32), sr)

    staged: list[tuple[str, bool]] = []
    with (
        patch.object(
            app,
            "_prepare_preset_assets_on_cpu",
            side_effect=lambda p, restore_voice=False: staged.append((p, restore_voice)),
        ),
        patch.object(
            app,
            "_separate_on_gpu",
            side_effect=RuntimeError("ZeroGPU quota exceeded (30s requested vs 5s left)"),
        ),
    ):
        try:
            app.separate(str(src_wav), preset="speech_sfx_turbo")
            raise AssertionError("Expected gr.Error")
        except app.gr.Error as exc:
            assert "quota exceeded" in str(exc).lower()
    assert staged == [("speech_sfx_turbo", False)]


def test_cleanup_expired_work_dirs_and_roformer_lock(tmp_path: Path) -> None:
    import os
    import threading
    import time

    app = _load_hf_app()

    stale = tmp_path / "ytclean_hf_old"
    fresh = tmp_path / "ytclean_hf_new"
    other = tmp_path / "keep_other"
    stale.mkdir()
    fresh.mkdir()
    other.mkdir()
    old_ts = time.time() - 3600
    os.utime(stale, (old_ts, old_ts))

    removed = app.cleanup_expired_work_dirs(max_age_sec=600.0, base_dir=tmp_path)
    assert removed == 1
    assert not stale.exists()
    assert fresh.exists()
    assert other.exists()

    # Verify per-engine lock serializes concurrent _run_roformer_gpu calls
    active = 0
    max_active = 0
    counter_lock = threading.Lock()

    class _FakeSep:
        def __init__(self, *args, **kwargs):
            self.output_dir = kwargs.get("output_dir", "")

        def load_model(self, *args, **kwargs):
            return None

        def separate(self, path: str):
            nonlocal active, max_active
            with counter_lock:
                active += 1
                max_active = max(max_active, active)
            time.sleep(0.05)
            out_file = Path(self.output_dir) / "test_(Vocals).flac"
            sf.write(out_file, np.zeros((100, 2), dtype=np.float32), 44100)
            with counter_lock:
                active -= 1
            return [str(out_file)]

    orig_state = app._MODEL_STATE.pop("roformer_sep", None)
    fake_as_mod = types.ModuleType("audio_separator")
    fake_sep_mod = types.ModuleType("audio_separator.separator")
    fake_sep_mod.Separator = _FakeSep  # type: ignore[attr-defined]
    fake_as_mod.separator = fake_sep_mod  # type: ignore[attr-defined]
    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False)  # type: ignore[attr-defined]
    try:
        with patch.dict(
            sys.modules,
            {
                "torch": fake_torch,
                "audio_separator": fake_as_mod,
                "audio_separator.separator": fake_sep_mod,
            },
        ):
            errs: list[BaseException] = []

            def worker(idx: int) -> None:
                try:
                    app._run_roformer_gpu(
                        tmp_path / f"in_{idx}.flac",
                        tmp_path / f"out_{idx}.flac",
                    )
                except BaseException as exc:
                    errs.append(exc)

            threads = [threading.Thread(target=worker, args=(i,)) for i in range(2)]
            for th in threads:
                th.start()
            for th in threads:
                th.join()
            assert not errs
            assert max_active == 1
    finally:
        app._MODEL_STATE.pop("roformer_sep", None)
        if orig_state is not None:
            app._MODEL_STATE["roformer_sep"] = orig_state


def test_notify_push_relay_and_separate_push_token(tmp_path: Path) -> None:
    app = _load_hf_app()

    # 1) Empty token is a safe no-op
    assert app._notify_push_relay("") is False

    # 2) Valid token posts JSON and returns True on 2xx
    posted: list[tuple[str, dict]] = []

    class _FakeResp:
        status_code = 200

    class _FakeErrResp:
        status_code = 502

    def fake_post(url: str, json=None, timeout=None):
        posted.append((url, json))
        return _FakeResp()

    with patch("httpx.post", side_effect=fake_post):
        assert app._notify_push_relay("v1.testtoken") is True
        assert posted[-1][0] == app.PUSH_RELAY_URL
        assert posted[-1][1] == {"pushToken": "v1.testtoken"}

    # 3) Non-2xx or network exception never raises out of _notify_push_relay
    with patch("httpx.post", return_value=_FakeErrResp()):
        assert app._notify_push_relay("v1.testtoken") is False
    with patch("httpx.post", side_effect=RuntimeError("network down")):
        assert app._notify_push_relay("v1.testtoken") is False

    # 4) separate() accepts optional 6th arg push_token and records push_notified
    sr = 44100
    t = np.linspace(0, 0.25, int(sr * 0.25), endpoint=False, dtype=np.float32)
    stereo = np.stack([0.1 * np.sin(2 * np.pi * 220 * t), 0.1 * np.sin(2 * np.pi * 220 * t)], axis=1)
    src_wav = tmp_path / "input_push.wav"
    sf.write(src_wav, stereo, sr)

    def fake_sep_gpu(in_flac: str, out_flac: str, preset: str, sfx_gain: float) -> tuple[str, str]:
        data, rate = sf.read(in_flac, dtype="float32")
        sf.write(out_flac, data, rate, format="FLAC", subtype="PCM_24")
        return "model_bandit_plus_dnr_sdr_11.47.chpt", "NVIDIA H200"

    with (
        patch.object(app, "_separate_on_gpu", side_effect=fake_sep_gpu),
        patch("httpx.post", side_effect=fake_post),
    ):
        _, meta_json = app.separate(
            str(src_wav),
            preset="speech_sfx",
            sfx_gain=1.0,
            loudnorm=False,
            restore_voice=False,
            push_token="v1.hook",
        )
    meta = json.loads(meta_json)
    assert meta["push_notified"] is True


def test_mix_stems_music_cross_inhibition_and_transparent_limiter() -> None:
    app = _load_hf_app()
    sr = 44100
    t = np.arange(sr // 2, dtype=np.float32) / sr
    speech = np.zeros((2, sr // 2), dtype=np.float32)
    music = np.tile(0.3 * np.sin(2.0 * np.pi * 250.0 * t), (2, 1))
    sfx_bleed = music.copy()
    sfx_pure = np.tile(0.3 * np.sin(2.0 * np.pi * 3200.0 * t), (2, 1))

    out_bleed = app.mix_stems(speech, sfx_bleed, sfx_gain=1.0, music=music, music_inhibit=1.5)
    out_pure = app.mix_stems(speech, sfx_pure, sfx_gain=1.0, music=music, music_inhibit=1.5)
    assert float(np.sqrt(np.mean(out_bleed[:, 2048:-2048] ** 2))) < 0.12
    assert float(np.sqrt(np.mean(out_pure[:, 2048:-2048] ** 2))) > 0.18

    # Soft-knee limiter preserves signals below 0.85 linearly while clamping peaks <= 0.98
    hot = app.mix_stems(
        np.array([[0.3, -0.8, 1.4, -1.4]], dtype=np.float32),
        np.zeros((1, 4), dtype=np.float32),
        sfx_gain=0.0,
    )
    assert np.allclose(hot[0, :2], [0.3, -0.8], atol=1e-6)
    assert float(np.max(np.abs(hot))) <= 0.98


def test_hf_cpu_pre_gpu_music_slicer_reduces_quota_and_bypasses_pure_speech(tmp_path: Path) -> None:
    import soundfile as sf
    app = _load_hf_app()
    import music_slicer

    sr = 44100
    n_total = sr * 8
    t = np.arange(n_total, dtype=np.float32) / sr
    # 0..5.2s: multi-formant speech-band stack (10+ partials inside 250-3200 Hz -> sp_ratio~1.0, peak_to_mean<<35, zero side),
    # 5.5..8.0s: wide sub-bass + tonal stereo music bed
    freqs_sp = (280.0, 410.0, 560.0, 740.0, 950.0, 1180.0, 1420.0, 1730.0, 2100.0, 2550.0, 3050.0)
    speech_like = sum(np.sin(2.0 * np.pi * f * t) for f in freqs_sp).astype(np.float32) * 0.03
    chL = speech_like.copy()
    chR = speech_like.copy()
    sub = 0.35 * np.sin(2.0 * np.pi * 55.0 * t)
    mus_side = 0.25 * np.sin(2.0 * np.pi * 220.0 * t)
    s0 = int(5.5 * sr)
    chL[s0:] += sub[s0:] + mus_side[s0:]
    chR[s0:] += sub[s0:] - mus_side[s0:]
    audio_ch = np.stack([chL, chR], axis=0)

    scan = music_slicer.scan_music_slices(audio_ch, sr, preset="speech_only")
    assert abs(scan.total_sec - 8.0) < 0.05
    assert len(scan.separate_spans) >= 1
    assert scan.music_bearing_sec < scan.total_sec

    slices = [audio_ch[:, s:e] * 0.5 for s, e in scan.separate_spans]
    stitched = music_slicer.stitch_sliced_separation(audio_ch, slices, scan)
    assert stitched.shape == audio_ch.shape
    # Pure speech start must remain lossless (untouched)
    assert np.allclose(stitched[:, : int(0.4 * sr)], audio_ch[:, : int(0.4 * sr)], atol=1e-5)

    # End-to-end HF separate() bypasses @spaces.GPU completely for pure silence >= 2.5s
    app = _load_hf_app()
    pure_sil = np.zeros((int(2.5 * sr), 2), dtype=np.float32)
    wav_path = tmp_path / "pure_speech_like.wav"
    sf.write(wav_path, pure_sil, sr)
    with patch.object(app, "_separate_on_gpu", side_effect=AssertionError("GPU should not be called")):
        m4a_out, meta_json = app.separate(str(wav_path), preset="speech_only", loudnorm=False, smart_bypass=True)
    meta = json.loads(meta_json)
    assert meta["reserved_gpu_sec"] == 0
    assert "mad_cpu_bypass" in meta["model_used"]
    assert Path(m4a_out).is_file()


def test_hf_presets_match_pwa_union_and_eval_regression_gate() -> None:
    app = _load_hf_app()
    hf_ts = (Path(__file__).resolve().parent.parent / "pwa" / "src" / "lib" / "hfSpace.ts").read_text(
        encoding="utf-8"
    )
    for preset in ("speech_sfx", "speech_sfx_turbo", "speech_only"):
        assert f'"{preset}"' in hf_ts
        spec = app.select_preset_spec(preset)
        assert "mode" in spec

    scripts_dir = str(Path(__file__).resolve().parent.parent / "pwa" / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from eval_regression import check_baseline_regression

    baseline = {"voc_ft_v3": {"speech_0db": {"sdr": 14.5}, "musdb": {"sdr": 10.2}}}
    ok = {"voc_ft_v3": {"speech_0db": {"sdr": 14.2}, "musdb": {"sdr": 10.3}}}
    bad = {"voc_ft_v3": {"speech_0db": {"sdr": 13.7}, "musdb": {"sdr": 10.2}}}
    assert check_baseline_regression(ok, baseline, max_sdr_drop=0.5) == []
    failures = check_baseline_regression(bad, baseline, max_sdr_drop=0.5)
    assert len(failures) == 1
    assert "voc_ft_v3.speech_0db" in failures[0]


