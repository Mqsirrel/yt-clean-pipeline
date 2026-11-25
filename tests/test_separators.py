"""Smoke tests for Modal client mock, BandIt Plus DnR, and audio-separator."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import soundfile as sf

from backend.separators.audio_sep import AudioSeparatorBackend
from backend.separators.bandit_dnr import BanditDnrSeparator
from backend.separators.colab_gpu import ColabGPUSeparator
from backend.separators.hf_zerogpu import HFZeroGPUSeparator
from backend.separators.modal_client import ModalSeparatorClient


def _write_synthetic_mix(path: Path, dur: float = 3.0, sr: int = 44100) -> Path:
    t = np.linspace(0.0, dur, int(sr * dur), endpoint=False, dtype=np.float32)
    # Speech-like modulated 220 Hz + 440 Hz harmonics + musical 130/261/330 Hz chord
    speech_like = 0.25 * np.sin(2 * np.pi * 220 * t) * (0.5 + 0.5 * np.sin(2 * np.pi * 3.0 * t))
    music_like = 0.25 * (np.sin(2 * np.pi * 130.8 * t) + np.sin(2 * np.pi * 329.6 * t))
    mix = np.stack([speech_like + music_like, speech_like + music_like], axis=1).astype(
        np.float32
    )
    sf.write(path, mix, sr, format="FLAC", subtype="PCM_24")
    return path


def test_modal_client_mocked(tmp_path: Path) -> None:
    in_flac = _write_synthetic_mix(tmp_path / "in.flac", dur=1.0)
    out_bytes = in_flac.read_bytes()

    mock_worker = MagicMock()
    mock_worker.separate_audio.remote.return_value = {
        "clean_flac": out_bytes,
        "model_used": "model_bandit_plus_dnr_sdr_11.47.chpt",
        "gpu_seconds": 1.2,
    }
    mock_cls = MagicMock(return_value=mock_worker)

    with patch("modal.Cls.from_name", return_value=mock_cls):
        client = ModalSeparatorClient("yt-clean-pipeline-gpu")
        res = client.separate(
            audio_flac=in_flac,
            preset="speech_sfx",
            work_dir=tmp_path / "work",
        )
    assert res.engine_used == "modal"
    assert res.clean_audio.is_file()
    assert res.model_used == "model_bandit_plus_dnr_sdr_11.47.chpt"


def test_fast_local_audio_separator_smoke(tmp_path: Path) -> None:
    in_flac = _write_synthetic_mix(tmp_path / "in.flac", dur=3.0)
    backend = AudioSeparatorBackend()
    res = backend.separate(
        audio_flac=in_flac,
        preset="fast_local",
        work_dir=tmp_path / "sep_fast",
    )
    assert res.clean_audio.is_file()
    data, sr = sf.read(res.clean_audio, dtype="float32")
    assert sr == 44100
    assert data.shape[0] > 44100


def test_bandit_dnr_smoke(tmp_path: Path) -> None:
    in_flac = _write_synthetic_mix(tmp_path / "in.flac", dur=3.0)
    backend = BanditDnrSeparator()
    res = backend.separate(
        audio_flac=in_flac,
        preset="speech_sfx",
        work_dir=tmp_path / "sep_bandit",
        sfx_gain=1.0,
    )
    assert res.clean_audio.is_file()
    data, sr = sf.read(res.clean_audio, dtype="float32")
    assert sr == 44100
    assert data.shape[0] > 44100
    assert not np.isnan(data).any()


def test_hf_zerogpu_mocked(tmp_path: Path) -> None:
    in_flac = _write_synthetic_mix(tmp_path / "in.flac", dur=1.0)
    music_stub = _write_synthetic_mix(tmp_path / "music_stub.flac", dur=1.0)
    clean_stub = _write_synthetic_mix(tmp_path / "clean_stub.flac", dur=1.0)

    # 1) speech_sfx uses SAM Audio residual (index 1)
    mock_client = MagicMock()
    mock_client.predict.return_value = (str(music_stub), str(clean_stub), "Done")
    with patch("gradio_client.Client", return_value=mock_client):
        sep = HFZeroGPUSeparator()
        res = sep.separate(
            audio_flac=in_flac,
            preset="speech_sfx",
            work_dir=tmp_path / "hf_sfx",
            keep_stems=True,
        )
    assert res.engine_used == "hf_zerogpu"
    assert res.clean_audio.is_file()
    assert "music" in res.stems and res.stems["music"].is_file()

    # 2) speech_only tries Leap primary and falls back to UVR5 if primary fails
    vocals_stub = _write_synthetic_mix(tmp_path / "vocals_stub.flac", dur=1.0)
    primary_client = MagicMock()
    primary_client.predict.side_effect = RuntimeError("ZeroGPU queue busy")
    backup_client = MagicMock()
    backup_client.predict.return_value = (str(vocals_stub), str(music_stub))

    with patch("gradio_client.Client", side_effect=[primary_client, backup_client]):
        sep = HFZeroGPUSeparator()
        res2 = sep.separate(
            audio_flac=in_flac,
            preset="speech_only",
            work_dir=tmp_path / "hf_vox",
        )
    assert res2.engine_used == "hf_zerogpu"
    assert res2.clean_audio.is_file()
    assert "UVR5_UI" in res2.model_used


def test_colab_gpu_separator_mocked(tmp_path: Path) -> None:
    import subprocess

    in_flac = _write_synthetic_mix(tmp_path / "in.flac", dur=1.0)
    colab = ColabGPUSeparator(gpu_tier="L4", idle_timeout_sec=120, use_drive_cache=True)

    # 1) Unauthenticated detection
    unauth_proc = subprocess.CompletedProcess(
        args=["colab", "whoami"],
        returncode=1,
        stdout="To authorize colab-cli, visit this URL:\nEnter the authorization code:",
        stderr="",
    )
    with (
        patch("backend.separators.colab_gpu.find_colab_bin", return_value="/usr/bin/colab"),
        patch("subprocess.run", return_value=unauth_proc),
    ):
        st = colab.check_status(force=True)
        assert st.installed is True
        assert st.authenticated is False
        assert "colab usage" in st.message

    # 2) Authenticated status + L4->T4 fallback + exec + download + stop
    calls: list[list[str]] = []

    def fake_encode(src: Path, dst: Path, **kwargs) -> Path:
        dst.write_bytes(b"OggS" + b"\x00" * 512)
        return dst

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        sub = cmd[1]
        if sub == "whoami":
            return subprocess.CompletedProcess(cmd, 0, "user@example.com\n", "")
        if sub == "usage":
            return subprocess.CompletedProcess(cmd, 0, "Balance: 200.0 units\n", "")
        if sub == "status":
            return subprocess.CompletedProcess(cmd, 1, "not found", "")
        if sub == "new":
            if "--gpu" in cmd and cmd[cmd.index("--gpu") + 1] == "L4":
                return subprocess.CompletedProcess(cmd, 1, "", "400 quota exceeded for L4")
            return subprocess.CompletedProcess(cmd, 0, "Created session ytclean\n", "")
        if sub == "drivemount":
            return subprocess.CompletedProcess(cmd, 0, "Mounted at /content/drive\n", "")
        if sub == "upload":
            return subprocess.CompletedProcess(cmd, 0, "Uploaded\n", "")
        if sub == "download":
            dst = Path(cmd[-1])
            dst.write_bytes(in_flac.read_bytes())
            return subprocess.CompletedProcess(cmd, 0, "Downloaded\n", "")
        if sub in ("rm", "stop"):
            return subprocess.CompletedProcess(cmd, 0, "OK\n", "")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    mock_popen = MagicMock()
    mock_popen.stdout = iter(
        [
            "YTCLEAN_PROGRESS:30.0:Removing music on Colab GPU...\n",
            'YTCLEAN_DONE:{"model_used":"model_bandit_plus_dnr_sdr_11.47.chpt","gpu_name":"Tesla T4","drive_cached":true,"elapsed_sec":2.1,"clean_filename":"clean.m4a","already_normalized":true,"download_parts":[],"stems":[]}\n',
        ]
    )
    mock_popen.wait.return_value = 0
    mock_popen.poll.return_value = 0

    with (
        patch("backend.separators.colab_gpu.find_colab_bin", return_value="/usr/bin/colab"),
        patch("backend.separators.colab_gpu._encode_opus", side_effect=fake_encode),
        patch("subprocess.run", side_effect=fake_run),
        patch("subprocess.Popen", return_value=mock_popen) as popen_mock,
    ):
        st_ok = colab.check_status(force=True)
        assert st_ok.authenticated is True
        assert st_ok.email == "user@example.com"
        assert "200.0" in st_ok.usage_summary

        res = colab.separate(
            audio_flac=in_flac,
            preset="speech_sfx",
            work_dir=tmp_path / "colab_work",
        )
        assert res.engine_used == "colab"
        assert "Tesla T4" in res.model_used
        assert res.clean_audio.is_file()
        assert res.clean_audio.name == "clean.m4a"
        assert res.already_normalized is True
        exec_cmd = popen_mock.call_args[0][0]
        assert "--timeout" in exec_cmd and "90" in exec_cmd
        assert "YTCLEAN_BANDIT_OVERLAP=2" in exec_cmd
        assert "YTCLEAN_SFX_MODEL=bandit_plus" in exec_cmd
        assert "YTCLEAN_LOUDNORM=1" in exec_cmd
        assert "YTCLEAN_INPUT_EXT=.opus" in exec_cmd

        ok_stop, _ = colab.stop_session()
        assert ok_stop is True
        assert any(c[1] == "stop" for c in calls)
    colab.shutdown()


def test_colab_native_passthrough_upload_mocked(tmp_path: Path) -> None:
    import subprocess

    native_m4a = tmp_path / "source_native.m4a"
    native_bytes = b"ftypM4A " + b"\x01\x02\x03\x04" * 128
    native_m4a.write_bytes(native_bytes)
    missing_flac = tmp_path / "does_not_exist.flac"

    colab = ColabGPUSeparator(gpu_tier="L4", idle_timeout_sec=120, use_drive_cache=False)
    uploaded: dict[str, bytes] = {}

    def fake_run(cmd, **kwargs):
        sub = cmd[1]
        if sub == "status":
            return subprocess.CompletedProcess(cmd, 0, "IDLE", "")
        if sub == "new":
            return subprocess.CompletedProcess(cmd, 0, "Created session ytclean\n", "")
        if sub == "upload":
            uploaded[cmd[-1]] = Path(cmd[-2]).read_bytes()
            return subprocess.CompletedProcess(cmd, 0, "Uploaded\n", "")
        if sub == "download":
            Path(cmd[-1]).write_bytes(b"OggS" + b"\x00" * 256)
            return subprocess.CompletedProcess(cmd, 0, "Downloaded\n", "")
        if sub in ("rm", "stop"):
            return subprocess.CompletedProcess(cmd, 0, "OK\n", "")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    mock_popen = MagicMock()
    mock_popen.stdout = iter(
        [
            'YTCLEAN_DONE:{"model_used":"model_bandit_plus_dnr_sdr_11.47.chpt","gpu_name":"Tesla T4","drive_cached":false,"elapsed_sec":1.0,"clean_filename":"clean.opus","download_parts":[],"stems":[]}\n'
        ]
    )
    mock_popen.wait.return_value = 0
    mock_popen.poll.return_value = 0

    with (
        patch("backend.separators.colab_gpu.find_colab_bin", return_value="/usr/bin/colab"),
        patch("backend.separators.colab_gpu._encode_opus", side_effect=AssertionError("should not encode")) as enc_mock,
        patch("subprocess.run", side_effect=fake_run),
        patch("subprocess.Popen", return_value=mock_popen) as popen_mock,
    ):
        res = colab.separate(
            audio_flac=missing_flac,
            native_audio=native_m4a,
            preset="speech_sfx",
            work_dir=tmp_path / "native_work",
        )
    enc_mock.assert_not_called()
    assert res.clean_audio.is_file()
    assert native_m4a.is_file()
    assert any(k.endswith(".m4a") and v == native_bytes for k, v in uploaded.items())
    exec_cmd = popen_mock.call_args[0][0]
    assert "YTCLEAN_INPUT_EXT=.m4a" in exec_cmd
    colab.shutdown()


def test_colab_chunked_upload_and_download_mocked(tmp_path: Path) -> None:
    import json
    import subprocess

    in_flac = _write_synthetic_mix(tmp_path / "in_chunk.flac", dur=1.5)
    colab = ColabGPUSeparator(gpu_tier="L4", idle_timeout_sec=120, use_drive_cache=False)

    uploaded_blobs: dict[str, bytes] = {}
    rm_targets: list[str] = []

    def fake_encode(src: Path, dst: Path, **kwargs) -> Path:
        # 5,000 bytes (>3 chunks of 1024 bytes)
        dst.write_bytes(bytes((i % 251 for i in range(5000))))
        return dst

    def fake_run(cmd, **kwargs):
        sub = cmd[1]
        if sub == "status":
            return subprocess.CompletedProcess(cmd, 0, "IDLE", "")
        if sub == "new":
            return subprocess.CompletedProcess(cmd, 0, "Created session ytclean\n", "")
        if sub == "upload":
            local_p, remote_p = Path(cmd[-2]), cmd[-1]
            uploaded_blobs[remote_p] = local_p.read_bytes()
            return subprocess.CompletedProcess(cmd, 0, "Uploaded\n", "")
        if sub == "download":
            remote_p, local_p = cmd[-2], Path(cmd[-1])
            part_name = Path(remote_p).name
            all_up = b"".join(uploaded_blobs[k] for k in sorted(uploaded_blobs))
            idx = int(part_name.split(".part")[-1])
            local_p.write_bytes(all_up[idx * 1024 : (idx + 1) * 1024])
            return subprocess.CompletedProcess(cmd, 0, "Downloaded\n", "")
        if sub in ("rm", "stop"):
            if sub == "rm":
                rm_targets.append(cmd[-1])
            return subprocess.CompletedProcess(cmd, 0, "OK\n", "")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    def fake_popen(cmd, **kwargs):
        parts_arg = next(a for a in cmd if a.startswith("YTCLEAN_INPUT_PARTS="))
        remote_parts = json.loads(parts_arg.split("=", 1)[1])
        assert len(remote_parts) == 5
        total_bytes = sum(len(uploaded_blobs[p]) for p in remote_parts)
        n_dl = (total_bytes + 1023) // 1024
        dl_parts = [f"clean.opus.part{i:03d}" for i in range(n_dl)]
        m = MagicMock()
        m.stdout = iter(
            [
                "YTCLEAN_PROGRESS:50.0:Separating...\n",
                "YTCLEAN_DONE:"
                + json.dumps(
                    {
                        "model_used": "model_bandit_plus_dnr_sdr_11.47.chpt",
                        "gpu_name": "NVIDIA L4",
                        "drive_cached": False,
                        "elapsed_sec": 1.5,
                        "clean_filename": "clean.opus",
                        "download_parts": dl_parts,
                        "stems": [],
                    }
                )
                + "\n",
            ]
        )
        m.wait.return_value = 0
        m.poll.return_value = 0
        return m

    with (
        patch("backend.separators.colab_gpu.find_colab_bin", return_value="/usr/bin/colab"),
        patch("backend.separators.colab_gpu._encode_opus", side_effect=fake_encode),
        patch("subprocess.run", side_effect=fake_run),
        patch("subprocess.Popen", side_effect=fake_popen),
    ):
        res = colab.separate(
            audio_flac=in_flac,
            preset="speech_sfx",
            work_dir=tmp_path / "chunk_work",
            max_part_bytes=1024,
        )
    reassembled_up = b"".join(uploaded_blobs[k] for k in sorted(uploaded_blobs))
    assert len(reassembled_up) == 5000
    assert res.clean_audio.read_bytes() == reassembled_up
    assert len(uploaded_blobs) == 5
    for remote_p in uploaded_blobs:
        assert remote_p in rm_targets
    colab.shutdown()
