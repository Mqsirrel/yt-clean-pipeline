"""Tests for colab-controller: Azure Wake Controller + Direct Colab GPU Tunnel Server."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
CTRL_DIR = ROOT / "colab-controller"
if str(CTRL_DIR) not in sys.path:
    sys.path.insert(0, str(CTRL_DIR))

from state_store import SessionState, SessionStateStore  # noqa: E402
from app import READY_SENTINEL, create_controller_app  # noqa: E402
from colab_tunnel_server import create_tunnel_app  # noqa: E402


def _make_cp(args: list[str], code: int = 0, stdout: str = "", stderr: str = ""):
    return subprocess.CompletedProcess(args=args, returncode=code, stdout=stdout, stderr=stderr)


def test_state_store_roundtrip_and_clear(tmp_path: Path) -> None:
    state_file = tmp_path / "session.json"
    store = SessionStateStore(local_path=state_file)
    assert store.backend_name == "local-file"
    assert store.load().state == "sleeping"

    store.save(
        SessionState(
            state="ready",
            tunnel_url="https://fast-demo.trycloudflare.com",
            session_token="tok-123",
            gpu_tier="L4",
            gpu_name="NVIDIA L4",
            started_at=100.0,
            last_activity_at=101.0,
            usage_summary="400 units",
        )
    )

    reloaded = SessionStateStore(local_path=state_file).load()
    assert reloaded.state == "ready"
    assert reloaded.tunnel_url == "https://fast-demo.trycloudflare.com"
    assert reloaded.session_token == "tok-123"
    assert reloaded.gpu_tier == "L4"

    store.clear(usage_summary="399 units")
    after_clear = SessionStateStore(local_path=state_file).load()
    assert after_clear.state == "sleeping"
    assert after_clear.tunnel_url == ""
    assert after_clear.usage_summary == "399 units"


def test_wake_single_flight_and_scale_to_zero_recovery(tmp_path: Path) -> None:
    calls: list[list[str]] = []

    def fake_colab(args: list[str], *, timeout: float = 60.0):
        calls.append(args)
        sub = args[0]
        if sub == "new":
            time.sleep(0.08)
            return _make_cp(args, stdout="allocated L4")
        if sub == "upload":
            return _make_cp(args, stdout="uploaded")
        if sub == "exec":
            payload = {"tunnel_url": "https://demo-l4.trycloudflare.com", "gpu_name": "NVIDIA L4", "model_ready": True}
            return _make_cp(args, stdout=f"{READY_SENTINEL}{json.dumps(payload)}\n")
        if sub == "usage":
            return _make_cp(args, stdout="Current balance: 250 compute units\n")
        return _make_cp(args, stdout="ok")

    healthy = {"on": False}

    async def fake_probe(url: str):
        if healthy["on"] and url == "https://demo-l4.trycloudflare.com":
            return {"ok": True, "gpuName": "NVIDIA L4", "modelReady": True, "activeJobs": 0, "queueDepth": 0, "idleSec": 5}
        return None

    store = SessionStateStore(local_path=tmp_path / "state.json")

    def make_app():
        return create_controller_app(
            state_store=store,
            run_colab_fn=lambda args, timeout=60.0: (
                healthy.__setitem__("on", True) if args[0] == "exec" else None,
                fake_colab(args, timeout=timeout),
            )[1],
            probe_health_fn=fake_probe,
            oauth_check_fn=lambda: (True, "OK"),
            app_access_key="secret-pass",
            internal_secret="int-secret",
        )

    async def run_concurrent_wakes():
        app1 = make_app()
        transport = httpx.ASGITransport(app=app1)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            resps = await asyncio.gather(
                *[
                    client.post(
                        "/wake",
                        headers={
                            "Authorization": "Bearer secret-pass",
                            "Origin": "https://yt-clean.mqrin.workers.dev",
                        },
                    )
                    for _ in range(5)
                ]
            )
            return resps

    responses = asyncio.run(run_concurrent_wakes())
    assert all(r.status_code == 200 for r in responses)
    tokens = {r.json()["sessionToken"] for r in responses}
    urls = {r.json()["tunnelUrl"] for r in responses}
    assert len(tokens) == 1
    assert urls == {"https://demo-l4.trycloudflare.com"}
    assert sum(1 for c in calls if c[0] == "new") == 1
    assert responses[0].headers["cross-origin-resource-policy"] == "cross-origin"
    assert responses[0].headers["access-control-allow-origin"] == "https://yt-clean.mqrin.workers.dev"

    # Simulate ACA scaling down to 0 and spinning up a brand new replica reading SessionStateStore
    calls.clear()
    app2 = make_app()
    client2 = TestClient(app2)
    r2 = client2.post("/wake", headers={"Authorization": "Bearer secret-pass"})
    assert r2.status_code == 200
    assert r2.json()["coldStart"] is False
    assert r2.json()["tunnelUrl"] == "https://demo-l4.trycloudflare.com"
    assert sum(1 for c in calls if c[0] == "new") == 0


def test_l4_to_t4_fallback_and_412_cleanup(tmp_path: Path) -> None:
    new_attempts: list[str] = []
    stops = 0

    def fake_colab(args: list[str], *, timeout: float = 60.0):
        nonlocal stops
        if args[0] == "stop":
            stops += 1
            return _make_cp(args, stdout="stopped")
        if args[0] == "new":
            tier = args[args.index("--gpu") + 1]
            new_attempts.append(tier)
            if tier == "L4":
                return _make_cp(args, code=1, stderr="412 TooManyAssignmentsError")
            return _make_cp(args, stdout="allocated T4")
        if args[0] == "upload":
            return _make_cp(args, stdout="ok")
        if args[0] == "exec":
            payload = {"tunnel_url": "https://demo-t4.trycloudflare.com", "gpu_name": "Tesla T4", "model_ready": True}
            return _make_cp(args, stdout=f"{READY_SENTINEL}{json.dumps(payload)}\n")
        return _make_cp(args, stdout="")

    async def fake_probe(url: str):
        if url == "https://demo-t4.trycloudflare.com":
            return {"ok": True, "gpuName": "Tesla T4", "modelReady": True, "activeJobs": 0, "queueDepth": 0, "idleSec": 1}
        return None

    store = SessionStateStore(local_path=tmp_path / "state_fb.json")
    app = create_controller_app(
        state_store=store,
        run_colab_fn=fake_colab,
        probe_health_fn=fake_probe,
        app_access_key="pass-1",
        internal_secret="int-1",
    )
    client = TestClient(app)

    # Unauthorized calls rejected cleanly with CORP headers
    bad = client.post("/wake", headers={"Origin": "https://yt-clean.mqrin.workers.dev"})
    assert bad.status_code == 401
    assert bad.headers["cross-origin-resource-policy"] == "cross-origin"

    ok = client.post("/wake", headers={"Authorization": "Bearer pass-1"})
    assert ok.status_code == 200
    assert ok.json()["gpuTier"] == "T4"
    assert new_attempts == ["L4", "L4", "T4"]
    assert stops >= 2

    # Status never wakes Colab and idle-stop clears state
    st = client.get("/status", headers={"Authorization": "Bearer pass-1"})
    assert st.status_code == 200
    assert st.json()["status"] == "ready"

    forbidden = client.post("/internal/idle-stop", headers={"X-Internal-Secret": "wrong"})
    assert forbidden.status_code == 403

    idle = client.post("/internal/idle-stop", headers={"X-Internal-Secret": "int-1"})
    assert idle.status_code == 200
    assert idle.json()["stopped"] is True
    assert store.load().state == "sleeping"


def test_colab_tunnel_fifo_queue_auth_and_headers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("YTCLEAN_JOBS_ROOT", str(tmp_path / "jobs"))
    import colab_tunnel_server as cts

    cts.JOBS_ROOT = tmp_path / "jobs"
    execution_order: list[str] = []

    def fake_sep(*, input_path: Path, output_path: Path, preset: str, sfx_gain: float, loudnorm: bool, quality: str, on_progress=None):
        if on_progress:
            on_progress(50.0, "Separating...")
        time.sleep(0.03)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(b"FAKE_M4A_" + preset.encode("utf-8"))
        execution_order.append(preset)
        return "JusperLee/DBS-TIGER-DnR", "NVIDIA L4"

    tunnel_app = create_tunnel_app(
        session_token="sess-xyz",
        allowed_origins=["https://yt-clean.mqrin.workers.dev"],
        idle_timeout_sec=120,
        separation_fn=fake_sep,
        enable_warmup=False,
        idle_check_interval_sec=60.0,
    )

    async def run_flow():
        transport = httpx.ASGITransport(app=tunnel_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://tunnel.test") as client:
            h = await client.get("/health", headers={"Origin": "https://yt-clean.mqrin.workers.dev"})
            assert h.status_code == 200
            assert h.json()["ok"] is True
            assert h.headers["cross-origin-resource-policy"] == "cross-origin"

            unauth = await client.post("/jobs", files={"file": ("a.m4a", b"1234", "audio/mp4")})
            assert unauth.status_code == 401
            assert unauth.headers["cross-origin-resource-policy"] == "cross-origin"

            r1 = await client.post(
                "/jobs",
                headers={"X-Session-Token": "sess-xyz", "Origin": "https://yt-clean.mqrin.workers.dev"},
                files={"file": ("clip.m4a", b"AUDIO_BYTES_1", "audio/mp4")},
                data={"preset": "speech_sfx", "sfx_gain": "1.0", "loudnorm": "true", "quality": "fast"},
            )
            r2 = await client.post(
                "/jobs",
                headers={"X-Session-Token": "sess-xyz"},
                files={"file": ("clip2.m4a", b"AUDIO_BYTES_2", "audio/mp4")},
                data={"preset": "speech_only", "sfx_gain": "0.0", "loudnorm": "false", "quality": "fast"},
            )
            assert r1.status_code == 202 and r2.status_code == 202
            j1 = r1.json()["jobId"]
            j2 = r2.json()["jobId"]

            # Poll asynchronously so FastAPI background tasks advance cleanly
            for jid in (j1, j2):
                snap = None
                for _ in range(80):
                    resp = await client.get(f"/jobs/{jid}", headers={"X-Session-Token": "sess-xyz"})
                    snap = resp.json()
                    if snap["status"] == "done":
                        break
                    await asyncio.sleep(0.02)
                assert snap is not None and snap["status"] == "done"

            assert execution_order == ["speech_sfx", "speech_only"]

            dl = await client.get(
                f"/jobs/{j1}/result.m4a",
                headers={"X-Session-Token": "sess-xyz", "Origin": "https://yt-clean.mqrin.workers.dev"},
            )
            assert dl.status_code == 200
            assert dl.content == b"FAKE_M4A_speech_sfx"
            assert dl.headers["cross-origin-resource-policy"] == "cross-origin"
            assert dl.headers["x-model-used"] == "JusperLee/DBS-TIGER-DnR"
            assert dl.headers["x-gpu-name"] == "NVIDIA L4"

    asyncio.run(run_flow())


def test_fail_closed_auth_and_push_origin_allowlist(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("YTCLEAN_ALLOW_INSECURE_DEV", raising=False)

    ctrl_app = create_controller_app(
        state_store=SessionStateStore(local_path=tmp_path / "fail_closed.json"),
        app_access_key="",
        internal_secret="",
    )
    ctrl_client = TestClient(ctrl_app)
    assert ctrl_client.post("/wake").status_code == 503
    assert ctrl_client.post("/internal/idle-stop").status_code == 503

    tunnel_app = create_tunnel_app(
        session_token="",
        allowed_origins=["https://yt-clean.mqrin.workers.dev"],
        enable_warmup=False,
        idle_check_interval_sec=60.0,
    )
    tunnel_client = TestClient(tunnel_app)
    resp = tunnel_client.post("/jobs", files={"file": ("a.m4a", b"1234", "audio/mp4")})
    assert resp.status_code == 503

    import colab_tunnel_server as cts

    posted_urls: list[str] = []

    class FakeAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url: str, **kwargs):
            posted_urls.append(url)
            return httpx.Response(200)

    monkeypatch.setattr(cts.httpx, "AsyncClient", FakeAsyncClient)

    asyncio.run(
        cts._send_web_push_notification(
            "https://evil.example",
            "tok-1",
            "Title",
            1.5,
            allowed_origins=["https://yt-clean.mqrin.workers.dev"],
        )
    )
    assert posted_urls == []

    asyncio.run(
        cts._send_web_push_notification(
            "https://yt-clean.mqrin.workers.dev/",
            "tok-1",
            "Title",
            1.5,
            allowed_origins=["https://yt-clean.mqrin.workers.dev"],
        )
    )
    assert posted_urls == ["https://yt-clean.mqrin.workers.dev/api/push/notify"]


def test_direct_auth_vad_envelope_and_notebook(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import numpy as np
    import colab_tunnel_server as cts

    tunnel_app = create_tunnel_app(
        session_token="direct-secret-99",
        allowed_origins=["https://yt-clean.mqrin.workers.dev"],
        enable_warmup=False,
        idle_check_interval_sec=60.0,
    )
    client = TestClient(tunnel_app)

    unauth = client.get("/auth", headers={"Origin": "https://yt-clean.mqrin.workers.dev"})
    assert unauth.status_code == 401
    assert unauth.headers["cross-origin-resource-policy"] == "cross-origin"

    ok = client.get(
        "/auth",
        headers={
            "Authorization": "Bearer direct-secret-99",
            "Origin": "https://yt-clean.mqrin.workers.dev",
        },
    )
    assert ok.status_code == 200
    assert ok.json()["ok"] is True
    assert ok.headers["cross-origin-resource-policy"] == "cross-origin"

    # Fail-closed when token is unset
    monkeypatch.delenv("YTCLEAN_ALLOW_INSECURE_DEV", raising=False)
    unset_client = TestClient(
        create_tunnel_app(session_token="", enable_warmup=False, idle_check_interval_sec=60.0)
    )
    assert unset_client.get("/auth").status_code == 503

    # Silero VAD gain envelope: speech preserved at 1.0, hangover preserved, gaps ~ -42 dB
    probs = [0.02] * 4 + [0.9, 0.95, 0.85, 0.5] + [0.01] * 17
    sr = 44100
    num_samples = int(round((25 * 512 * sr) / 16000.0))
    env = cts.compute_vad_gain_curve(probs, num_samples=num_samples, sample_rate=sr)
    assert env.shape == (num_samples,)
    samples_per_frame = (512.0 * sr) / 16000.0
    assert float(env[int(5.5 * samples_per_frame)]) > 0.99
    assert float(env[int(10.0 * samples_per_frame)]) > 0.99  # hangover
    gap_db = 20.0 * float(np.log10(max(1e-8, float(env[-1]))))
    assert -45.0 <= gap_db <= -40.0

    # 1-cell Colab notebook validity check (self-contained, no GitHub raw fetch, pairing + keep-awake)
    import ast
    import hashlib
    import hmac

    nb_path = CTRL_DIR / "YT_Clean_Colab_GPU.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
    assert len(code_cells) == 1
    src = "".join(code_cells[0]["source"])
    ast.parse(src)
    assert "colab_tunnel_server.py" in src
    assert "raw.githubusercontent.com" not in src
    assert "trycloudflare.com" in src
    assert "#token=" in src
    assert "silero-vad" in src
    assert "onnxruntime" in src
    assert "audio-separator" in src
    assert "PAIR_CODE" in src
    assert "KEEP_AWAKE" in src
    assert "YTCLEAN_PAIR_CODE" in src
    assert "YTCLEAN_BOOT_ID" in src
    assert "SIGKILL" in src
    assert "/api/colab/register" in src
    assert "hmac.new" in src

    tv = "ytclean-pair-test-vector-0001"
    assert hashlib.sha256(f"id:{tv}".encode()).hexdigest() == "9be89e3bcd470c549a5e4aec8d562cd083aa3be55a96db542237eb7595cc1ff5"
    assert hashlib.sha256(f"reg:{tv}".encode()).hexdigest() == "f10f38c0fd9283e99fbf944a02571b44b320cf70771e7919e6b0481e2b4cf41f"
    assert hmac.new(tv.encode(), b"session", hashlib.sha256).hexdigest() == "1ff7a220a4c06e46013d6f93e4e53facb879068caafdb3e16bf24e45bc66ee46"

    import base64
    import re
    import zlib

    m = re.search(r'SERVER_ZLIB_B64\s*=\s*"([^"]+)"', src)
    assert m is not None
    embedded = zlib.decompress(base64.b64decode(m.group(1)))
    assert embedded == (CTRL_DIR / "colab_tunnel_server.py").read_bytes()

    me = re.search(r'ENGINE_ZLIB_B64\s*=\s*"([^"]+)"', src)
    assert me is not None
    embedded_eng = zlib.decompress(base64.b64decode(me.group(1)))
    assert embedded_eng == (CTRL_DIR / "gpu_separation_engine.py").read_bytes()

    # Verify vad_gate form parameter propagates cleanly to separation_fn
    seen_vad: list[bool] = []

    def fake_sep_vad(
        *,
        input_path: Path,
        output_path: Path,
        preset: str,
        sfx_gain: float,
        loudnorm: bool,
        quality: str,
        vad_gate: bool = True,
        on_progress=None,
    ):
        seen_vad.append(vad_gate)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(b"OK")
        return "vocals_mel_band_roformer.ckpt", "Tesla T4"

    vad_app = create_tunnel_app(
        session_token="vad-tok",
        allowed_origins=["https://yt-clean.mqrin.workers.dev"],
        separation_fn=fake_sep_vad,
        enable_warmup=False,
        idle_check_interval_sec=60.0,
    )
    vad_client = TestClient(vad_app)
    r_off = vad_client.post(
        "/jobs",
        headers={"Authorization": "Bearer vad-tok"},
        files={"file": ("talk.m4a", b"AUDIO", "audio/mp4")},
        data={"preset": "speech_only", "vad_gate": "false", "loudnorm": "true", "quality": "studio"},
    )
    assert r_off.status_code == 202
    jid = r_off.json()["jobId"]
    for _ in range(40):
        st = vad_client.get(f"/jobs/{jid}", headers={"Authorization": "Bearer vad-tok"}).json()
        if st["status"] == "done":
            break
        time.sleep(0.02)
    assert seen_vad == [False]


def test_vectorized_vad_speed_equivalence_boot_id_and_cancel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import numpy as np
    import colab_tunnel_server as cts

    # 1. Exact equivalence vs reference scalar 1-pole smoother + speed (< 0.5s for 189s audio)
    probs = [0.02] * 25 + [0.92] * 35 + [0.01] * 40 + [0.88] * 30 + [0.02] * 20
    sr = 44100
    num_samples_short = int(round((len(probs) * 512 * sr) / 16000.0))
    vec_env = cts.compute_vad_gain_curve(probs, num_samples=num_samples_short, sample_rate=sr)

    # Scalar reference on same parameters
    n_frames = len(probs)
    floor_gain = float(10.0 ** (-42.0 / 20.0))
    # Build padded binary speech mask identical to compute_vad_gain_curve
    active = [False] * n_frames
    in_speech = False
    for idx_f, p in enumerate(probs):
        if not in_speech and p >= 0.35:
            in_speech = True
        elif in_speech and p < 0.20:
            in_speech = False
        active[idx_f] = in_speech
    padded = list(active)
    for idx_f in range(n_frames):
        if active[idx_f] and (idx_f == 0 or not active[idx_f - 1]):
            for j in range(max(0, idx_f - 3), idx_f):
                padded[j] = True
        if active[idx_f] and (idx_f == n_frames - 1 or not active[idx_f + 1]):
            for j in range(idx_f + 1, min(n_frames, idx_f + 1 + 6)):
                padded[j] = True
    frame_gains = np.where(np.asarray(padded), 1.0, floor_gain).astype(np.float32)
    samples_per_frame = (512.0 * float(sr)) / 16000.0
    frame_indices = np.minimum(
        n_frames - 1, (np.arange(num_samples_short, dtype=np.float64) / samples_per_frame).astype(np.int64)
    )
    target = frame_gains[frame_indices]
    a_c = float(np.exp(-1.0 / (0.015 * sr)))
    r_c = float(np.exp(-1.0 / (0.040 * sr)))
    scalar = np.empty(num_samples_short, dtype=np.float32)
    cur = float(target[0])
    for i in range(num_samples_short):
        tgt = float(target[i])
        c = a_c if tgt > cur else r_c
        cur = c * cur + (1.0 - c) * tgt
        scalar[i] = cur
    assert float(np.max(np.abs(vec_env - scalar))) < 1e-5

    # Benchmark 189s (8.33M samples)
    probs_189s = ([0.02] * 30 + [0.95] * 60) * 65
    t0 = time.monotonic()
    env_189s = cts.compute_vad_gain_curve(probs_189s, num_samples=8_334_900, sample_rate=44100)
    elapsed = time.monotonic() - t0
    assert env_189s.shape == (8_334_900,)
    assert elapsed < 0.5

    # 2. bootId in /health + DELETE /jobs/{job_id} cancels queued job cleanly
    monkeypatch.setenv("YTCLEAN_BOOT_ID", "boot-verify-42")
    monkeypatch.setenv("YTCLEAN_JOBS_ROOT", str(tmp_path / "jobs_cancel"))
    cts.JOBS_ROOT = tmp_path / "jobs_cancel"
    executed: list[str] = []

    def slow_sep(*, input_path: Path, output_path: Path, preset: str, sfx_gain: float, loudnorm: bool, quality: str, on_progress=None):
        executed.append(input_path.parent.name)
        time.sleep(0.25)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(b"OK")
        return "roformer", "Tesla T4"

    app = create_tunnel_app(
        session_token="tok-cancel",
        allowed_origins=["https://yt-clean.mqrin.workers.dev"],
        separation_fn=slow_sep,
        enable_warmup=False,
        idle_check_interval_sec=60.0,
    )

    async def verify_cancel():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://tunnel.test") as client:
            h = await client.get("/health")
            assert h.status_code == 200
            assert h.json()["bootId"] == "boot-verify-42"

            r1 = await client.post(
                "/jobs",
                headers={"Authorization": "Bearer tok-cancel"},
                files={"file": ("a.m4a", b"A", "audio/mp4")},
                data={"preset": "speech_only"},
            )
            r2 = await client.post(
                "/jobs",
                headers={"Authorization": "Bearer tok-cancel"},
                files={"file": ("b.m4a", b"B", "audio/mp4")},
                data={"preset": "speech_only"},
            )
            j1, j2 = r1.json()["jobId"], r2.json()["jobId"]
            d = await client.delete(f"/jobs/{j2}", headers={"Authorization": "Bearer tok-cancel"})
            assert d.status_code == 200
            assert d.json()["status"] == "error"

            for _ in range(40):
                st1 = (await client.get(f"/jobs/{j1}", headers={"Authorization": "Bearer tok-cancel"})).json()
                if st1["status"] == "done":
                    break
                await asyncio.sleep(0.02)
            assert st1["status"] == "done"
            await asyncio.sleep(0.05)
            assert executed == [j1]

    asyncio.run(verify_cancel())


def test_audio_post_helpers_gated_rms_limiter_inhibit_and_mid_side() -> None:
    import numpy as np
    import colab_tunnel_server as cts

    sr = 44100
    # 75% silence + 25% -18 dBFS speech -> gated RMS tracks active speech (~-18 dBFS)
    sparse = np.zeros((2, sr), dtype=np.float32)
    t = np.arange(sr // 4, dtype=np.float32) / sr
    amp = float(10.0 ** (-18.0 / 20.0) * np.sqrt(2.0))
    sparse[:, (3 * sr) // 4 :] = amp * np.sin(2.0 * np.pi * 300.0 * t)
    gated_rms = cts.compute_speech_gated_rms(sparse, sample_rate=sr, gate_db=-45.0)
    assert abs(20.0 * np.log10(gated_rms) - (-18.0)) < 0.8

    # Transparent limiter preserves samples <= 0.85 linearly and caps spikes <= 0.95
    lim_in = np.array([[0.3, -0.8, 0.84, 1.4, -1.4]], dtype=np.float32)
    lim_out = cts.apply_transparent_limiter(lim_in, ceiling=0.95, knee=0.85)
    assert np.allclose(lim_out[0, :3], lim_in[0, :3], atol=1e-6)
    assert float(np.max(np.abs(lim_out))) <= 0.95

    # Music cross-inhibition suppresses music-correlated SFX bleed while preserving uncorrelated SFX
    t_full = np.arange(sr // 2, dtype=np.float32) / sr
    speech = np.zeros((2, sr // 2), dtype=np.float32)
    music_bleed = np.tile(0.3 * np.sin(2.0 * np.pi * 250.0 * t_full), (2, 1))
    clean_sfx = np.tile(0.3 * np.sin(2.0 * np.pi * 2800.0 * t_full), (2, 1))
    mixed_bleed = cts.apply_music_cross_inhibit_mix(
        speech, music_bleed, music_bleed, sfx_gain=1.0, inhibit=1.5
    )
    mixed_clean = cts.apply_music_cross_inhibit_mix(
        speech, clean_sfx, music_bleed, sfx_gain=1.0, inhibit=1.5
    )
    assert float(np.sqrt(np.mean(mixed_bleed[:, 2048:-2048] ** 2))) < 0.12
    assert float(np.sqrt(np.mean(mixed_clean[:, 2048:-2048] ** 2))) > 0.18

    # Mid/Side clean removes <80 Hz rumble + attenuates >160 Hz Side when Mid dominates >6 dB
    mid_voice = 0.5 * np.sin(2.0 * np.pi * 500.0 * t_full)
    side_bleed = 0.08 * np.sin(2.0 * np.pi * 500.0 * t_full)
    rumble = 0.3 * np.sin(2.0 * np.pi * 35.0 * t_full)
    stereo = np.stack([mid_voice + side_bleed + rumble, mid_voice - side_bleed + rumble], axis=0).astype(
        np.float32
    )
    cleaned = cts.apply_mid_side_music_clean(stereo, sample_rate=sr)
    cleaned_side = 0.5 * (cleaned[0] - cleaned[1])
    orig_side_rms = float(np.sqrt(np.mean(side_bleed[2048:-2048] ** 2)))
    new_side_rms = float(np.sqrt(np.mean(cleaned_side[2048:-2048] ** 2)))
    assert new_side_rms < orig_side_rms * 0.65

    # Verify 80 Hz HPF suppresses 35 Hz rumble by >3x (-10+ dB) while preserving 500 Hz Mid voice
    rumble_only = np.stack([rumble, rumble], axis=0).astype(np.float32)
    cleaned_rumble = cts.apply_mid_side_music_clean(rumble_only, sample_rate=sr)
    orig_rumble_rms = float(np.sqrt(np.mean(rumble_only[:, 2048:-2048] ** 2)))
    assert float(np.sqrt(np.mean(cleaned_rumble[:, 2048:-2048] ** 2))) < orig_rumble_rms * 0.3


def test_gpu_separation_engine_and_opus_endpoint() -> None:
    import numpy as np
    import gpu_separation_engine as gse
    import colab_tunnel_server as cts

    plan_fast = gse.resolve_cloud_preset_plan("speech_only", "balanced")
    assert plan_fast.primary_model.startswith("mel_band_roformer")
    assert plan_fast.ensemble_model is None
    plan_studio = gse.resolve_cloud_preset_plan("speech_only", "studio")
    assert plan_studio.primary_model == "bs_roformer_viperx_1297"
    assert plan_studio.ensemble_model is not None

    sr = 44100
    t = np.arange(sr // 2, dtype=np.float32) / sr
    mid = 0.08 * np.sin(2.0 * np.pi * 450.0 * t)
    side = 0.25 * np.sin(2.0 * np.pi * 450.0 * t)
    # Wide residual music bin (low M/S coherence & posterior < 0.85) triggers strong side attenuation
    mix = np.stack([mid + side * 3.0, mid - side * 3.0], axis=0).astype(np.float32)
    voc = np.stack([mid + side, mid - side], axis=0).astype(np.float32)

    cleaned_torch = gse.apply_mid_side_music_clean_torch(mix, voc, sample_rate=sr, device="cpu")
    orig_side_rms = float(np.sqrt(np.mean(side[4096:-4096] ** 2)))
    new_side_rms = float(np.sqrt(np.mean((0.5 * (cleaned_torch[0] - cleaned_torch[1]))[4096:-4096] ** 2)))
    assert new_side_rms < orig_side_rms * 0.75

    fused = gse.fuse_dual_roformer_complex_torch(mix, voc, voc * 0.9, device="cpu")
    assert fused.shape == voc.shape
    assert np.all(np.isfinite(fused))

    # MAD chunk classifier classifies near-silence in speech_only as mute and loud wide music as mute
    assert gse.classify_chunk_music_activity(np.zeros((2, 4096), dtype=np.float32), sr, preset="speech_only") == "mute"

    # Batched VAD helper matches sequential callable
    class _FakeVad:
        def run_batch(self, x):
            return np.full((x.shape[0],), 0.75, dtype=np.float32)

    vad_p = gse.batch_vad_probabilities(np.zeros(4096, dtype=np.float32), _FakeVad(), batch_size=2)
    assert vad_p.shape[0] == 8
    assert np.allclose(vad_p, 0.75)

    # Colab server accepts smart_bypass/restore_voice/studio quality on POST /jobs
    app_srv = cts.create_tunnel_app(
        session_token="tok-v3",
        enable_warmup=False,
        idle_check_interval_sec=60.0,
        separation_fn=lambda **kw: ("bs_roformer_viperx_1297", "T4"),
    )
    client = TestClient(app_srv)
    assert client.post(
        "/jobs",
        headers={"Authorization": "Bearer tok-v3"},
        files={"file": ("t.m4a", b"DATA", "audio/mp4")},
        data={"preset": "speech_only", "quality": "studio", "smart_bypass": "true", "restore_voice": "true"},
    ).status_code == 202


def test_silero_vad_onnx_fallback_and_roformer_import_scope(tmp_path: Path, monkeypatch) -> None:
    import sys
    import types
    import numpy as np
    import colab_tunnel_server as cts

    seen_onnx_flags: list[bool] = []

    class _FakeVadModel:
        def reset_states(self) -> None:
            pass

        def __call__(self, chunk, sr: int):
            class _Val:
                def item(self) -> float:
                    return 0.9

            return _Val()

    def _fake_load_silero_vad(*, onnx: bool = False):
        seen_onnx_flags.append(onnx)
        if onnx:
            raise ModuleNotFoundError("No module named 'onnxruntime'")
        return _FakeVadModel()

    fake_silero_mod = types.ModuleType("silero_vad")
    fake_silero_mod.load_silero_vad = _fake_load_silero_vad  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "silero_vad", fake_silero_mod)

    cts._MODEL_STATE.pop("silero_vad", None)
    try:
        stereo = np.ones((2, 3200), dtype=np.float32) * 0.2
        out = cts.apply_silero_vad_gate(stereo, 16000)
        assert out.shape == stereo.shape
        assert seen_onnx_flags == [True, False]
    finally:
        cts._MODEL_STATE.pop("silero_vad", None)

    # default_run_separation must not swallow an inner ModuleNotFoundError as "audio_separator not installed"
    fake_as_pkg = types.ModuleType("audio_separator")
    fake_as_sep = types.ModuleType("audio_separator.separator")
    fake_as_sep.Separator = object  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "audio_separator", fake_as_pkg)
    monkeypatch.setitem(sys.modules, "audio_separator.separator", fake_as_sep)
    monkeypatch.setattr(
        cts,
        "_separate_with_roformer",
        lambda **kw: (_ for _ in ()).throw(ModuleNotFoundError("No module named 'onnxruntime'")),
    )
    try:
        cts.default_run_separation(
            input_path=tmp_path / "in.wav",
            output_path=tmp_path / "out.m4a",
            preset="speech_only",
            sfx_gain=1.0,
            loudnorm=False,
            quality="balanced",
        )
        raise AssertionError("Expected ModuleNotFoundError to propagate")
    except ModuleNotFoundError as exc:
        assert "onnxruntime" in str(exc)


def test_colab_slicing_batched_roformer_and_aac_profile(tmp_path: Path, monkeypatch) -> None:
    import types
    import numpy as np
    import torch
    import gpu_separation_engine as gse
    import colab_tunnel_server as cts

    sr = 44100
    # 1) Pre-GPU slicer: multi-formant speech-band stack bypasses GPU; mixed speech+music isolates music span
    t_sp = np.arange(sr * 3, dtype=np.float32) / sr
    freqs_sp = (280.0, 410.0, 560.0, 740.0, 950.0, 1180.0, 1420.0, 1730.0, 2100.0, 2550.0, 3050.0)
    pure_speech_1d = (sum(np.sin(2.0 * np.pi * f * t_sp) for f in freqs_sp) * 0.03).astype(np.float32)
    pure_speech = np.stack([pure_speech_1d, pure_speech_1d], axis=0)
    scan_sp = gse.scan_music_slices(pure_speech, sr, preset="speech_only")
    assert scan_sp.separate_spans == ()
    assert np.allclose(gse.stitch_sliced_separation(pure_speech, [], scan_sp), pure_speech)

    # Mix 2.5s pure speech + 1.5s wide sub-bass stereo music + 2.5s pure speech
    t_mus = np.arange(int(sr * 1.5), dtype=np.float32) / sr
    mus_l = 0.25 * np.sin(2.0 * np.pi * 55.0 * t_mus) + 0.1 * np.sin(2.0 * np.pi * 900.0 * t_mus)
    mus_r = -0.25 * np.sin(2.0 * np.pi * 55.0 * t_mus) + 0.1 * np.sin(2.0 * np.pi * 900.0 * t_mus)
    speech_seg = pure_speech[:, : int(sr * 2.5)]
    mixed = np.concatenate([speech_seg, np.stack([mus_l, mus_r], axis=0), speech_seg], axis=1)
    scan_mix = gse.scan_music_slices(mixed, sr, preset="speech_only")
    assert len(scan_mix.separate_spans) == 1
    assert scan_mix.music_bearing_sec < scan_mix.total_sec * 0.88
    sep_slices = [mixed[:, s:e] * 0.5 for s, e in scan_mix.separate_spans]
    stitched = gse.stitch_sliced_separation(mixed, sep_slices, scan_mix, mute_db=-52.0)
    assert stitched.shape == mixed.shape
    assert np.all(np.isfinite(stitched))

    # 2) In-memory batched RoFormer runner executes batch_size > 1 and reconstructs signal
    seen_batches: list[int] = []

    class _IdentityRoformer(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.dummy = torch.nn.Parameter(torch.zeros(1))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            seen_batches.append(int(x.shape[0]))
            return x * 0.5

    fake_cfg = types.SimpleNamespace(
        model=types.SimpleNamespace(stft_hop_length=128),
        audio=types.SimpleNamespace(hop_length=128),
        inference=types.SimpleNamespace(dim_t=33),  # chunk_size = 128 * 32 = 4096
        training=types.SimpleNamespace(instruments=["Other", "Vocals"]),
    )
    fake_mi = types.SimpleNamespace(
        is_roformer=True,
        model_run=_IdentityRoformer(),
        model_data_cfgdict=fake_cfg,
    )
    test_audio = np.random.default_rng(7).normal(0.0, 0.2, size=(2, 16000)).astype(np.float32)
    prog_calls: list[tuple[int, int]] = []
    out_voc = gse.run_roformer_batched(
        fake_mi,
        test_audio,
        batch_size=3,
        overlap=2,
        on_progress=lambda d, tot: prog_calls.append((d, tot)),
    )
    assert out_voc.shape == test_audio.shape
    assert any(b > 1 for b in seen_batches)
    assert prog_calls and prog_calls[-1][0] == prog_calls[-1][1]
    assert np.allclose(out_voc, test_audio * 0.5, atol=1e-4)

    # 3) Adaptive AAC bitrate/channel profile
    mono_ch = np.stack([pure_speech_1d, pure_speech_1d], axis=0)
    stereo_ch = np.stack([pure_speech_1d, -pure_speech_1d], axis=0)
    assert cts.resolve_output_aac_profile(mono_ch, preset="speech_only", quality="balanced") == ("96k", True)
    assert cts.resolve_output_aac_profile(stereo_ch, preset="speech_only", quality="balanced") == ("112k", False)
    assert cts.resolve_output_aac_profile(mono_ch, preset="speech_only", quality="studio") == ("160k", False)
    assert cts.resolve_output_aac_profile(stereo_ch, preset="speech_sfx", quality="balanced") == ("128k", False)
    assert cts.resolve_output_aac_profile(stereo_ch, preset="speech_sfx", quality="high") == ("192k", False)

    # 4) _separate_with_roformer bypasses GPU completely for pure speech and falls back cleanly on missing model_instance
    encoded_calls: list[tuple[str, bool]] = []
    monkeypatch.setattr(cts, "_decode_audio_f32le", lambda p, sample_rate=44100: (pure_speech.T, 44100))
    monkeypatch.setattr(
        cts,
        "_normalize_and_encode_m4a",
        lambda audio, sr_arg, dst, loudnorm, bitrate="192k", mono=False: encoded_calls.append((bitrate, mono)),
    )
    monkeypatch.setattr(
        cts,
        "_load_roformer_separator",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("GPU separator must not load on pure speech")),
    )
    used_m, _gpu = cts._separate_with_roformer(
        input_path=tmp_path / "speech.m4a",
        output_path=tmp_path / "out.m4a",
        loudnorm=True,
        quality="balanced",
        smart_bypass=True,
    )
    assert used_m.endswith(":mad_bypass")
    assert encoded_calls == [("96k", True)]

    # Now force GPU path without model_instance -> fallback to sep.separate()
    sep_called: list[str] = []

    class _FakeSep:
        model_instance = None

        def separate(self, wav_path: str) -> list[str]:
            sep_called.append(wav_path)
            return [wav_path]

    monkeypatch.setattr(cts, "_decode_audio_f32le", lambda p, sample_rate=44100: (mixed.T, 44100))
    monkeypatch.setattr(cts, "_load_roformer_separator", lambda *a, **kw: _FakeSep())

    def _fake_read_vocals(files, tmp_d, dec_wav):
        import soundfile as sf
        data, s_r = sf.read(dec_wav, dtype="float32", always_2d=True)
        return data.T.astype(np.float32), int(s_r)

    monkeypatch.setattr(cts, "_read_vocals_stereo", _fake_read_vocals)
    monkeypatch.setattr(cts, "apply_mid_side_music_clean_torch", lambda m, v, sample_rate=44100: v)
    monkeypatch.setattr(cts, "apply_silero_vad_gate", lambda audio, sr_arg, floor_db=-52.0: audio)
    encoded_calls.clear()
    used_m2, _ = cts._separate_with_roformer(
        input_path=tmp_path / "mix.m4a",
        output_path=tmp_path / "out2.m4a",
        loudnorm=True,
        quality="balanced",
        smart_bypass=True,
    )
    assert used_m2 == cts.ROFORMER_MODEL_NAME
    assert len(sep_called) == 1


def test_roformer_fp16_mutex_trapezoidal_vad_batch_and_notebook_fast_boot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import types
    import numpy as np
    import torch
    import gpu_separation_engine as gse
    import colab_tunnel_server as cts

    # 1) _load_roformer_separator never passes both use_autocast=True and use_native_fp16=True on CUDA
    captured_kwargs: list[dict] = []

    class _FakeSeparator:
        def __init__(
            self,
            log_level=None,
            model_file_dir=None,
            output_dir=None,
            output_format="WAV",
            output_single_stem=None,
            normalization_threshold=0.95,
            sample_rate=44100,
            use_autocast=False,
            use_soundfile=False,
            use_native_fp16=False,
            use_torch_compile=False,
            mdxc_params=None,
        ):
            if use_autocast and use_native_fp16:
                raise ValueError("use_autocast and use_native_fp16 are mutually exclusive")
            captured_kwargs.append(
                {"use_autocast": use_autocast, "use_native_fp16": use_native_fp16, "mdxc_params": mdxc_params}
            )
            self.model_instance = types.SimpleNamespace(output_dir=output_dir, overlap=2)

        def load_model(self, model_filename: str) -> None:
            self.loaded = model_filename

    fake_sep_pkg = types.ModuleType("audio_separator")
    fake_sep_mod = types.ModuleType("audio_separator.separator")
    fake_sep_mod.Separator = _FakeSeparator  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "audio_separator", fake_sep_pkg)
    monkeypatch.setitem(sys.modules, "audio_separator.separator", fake_sep_mod)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _i=0: "Tesla T4")
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _i=0: types.SimpleNamespace(total_memory=15 * (1024**3), name="Tesla T4"),
    )
    monkeypatch.setattr(cts, "CACHE_ROOT", tmp_path / "cache")
    cts._MODEL_STATE.pop("roformer_test_cuda", None)
    try:
        cts._load_roformer_separator(tmp_path, state_key="roformer_test_cuda", overlap=1.35)
        assert len(captured_kwargs) == 1
        assert captured_kwargs[0]["use_native_fp16"] is True
        assert captured_kwargs[0]["use_autocast"] is False
        assert captured_kwargs[0]["mdxc_params"]["overlap"] == 2
    finally:
        cts._MODEL_STATE.pop("roformer_test_cuda", None)

    # 2) run_roformer_batched with overlap=1.35 trapezoidal fade + silent chunk skip
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    seen_batches: list[int] = []

    class _IdentityMod(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.p = torch.nn.Parameter(torch.zeros(1))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            seen_batches.append(int(x.shape[0]))
            return x * 0.5

    cfg = types.SimpleNamespace(
        model=types.SimpleNamespace(stft_hop_length=128),
        audio=types.SimpleNamespace(hop_length=128),
        inference=types.SimpleNamespace(dim_t=33),  # chunk_size = 4096
        training=types.SimpleNamespace(instruments=["Other", "Vocals"]),
    )
    mi = types.SimpleNamespace(is_roformer=True, is_native_fp16=True, model_run=_IdentityMod(), model_data_cfgdict=cfg)
    audio_trap = np.zeros((2, 24000), dtype=np.float32)
    audio_trap[:, :12000] = np.random.default_rng(11).normal(0.0, 0.2, size=(2, 12000)).astype(np.float32)
    out_trap = gse.run_roformer_batched(mi, audio_trap, batch_size=4, overlap=1.35)
    assert out_trap.shape == audio_trap.shape
    assert np.allclose(out_trap, audio_trap * 0.5, atol=1e-4)
    assert sum(seen_batches) < 8  # trailing silent chunks skipped

    # 3) run_silero_vad_batched with mock ONNX session processes strips in << n_frames calls
    onnx_calls = 0

    class _FakeOnnxSession:
        def run(self, _out_names, feeds):
            nonlocal onnx_calls
            onnx_calls += 1
            bsz = feeds["input"].shape[0]
            return np.full((bsz, 1), 0.72, dtype=np.float32), feeds["state"]

    fake_vad = types.SimpleNamespace(session=_FakeOnnxSession())
    probs = gse.run_silero_vad_batched(np.ones(512 * 320, dtype=np.float32) * 0.1, fake_vad)
    assert probs.shape == (320,)
    assert onnx_calls < 100
    assert np.allclose(probs, 0.72)

    # 4) Vectorized scan_music_slices + phase-unrolled apply_mid_side_music_clean speed & accuracy
    sr = 44100
    t30 = np.arange(sr * 30, dtype=np.float32) / sr
    freqs_sp = (280.0, 410.0, 560.0, 740.0, 950.0, 1180.0, 1420.0, 1730.0, 2100.0, 2550.0, 3050.0)
    sp_stack = sum(np.sin(2.0 * np.pi * f * t30) for f in freqs_sp) * 0.03
    stereo_30 = np.stack([sp_stack, sp_stack], axis=0).astype(np.float32)
    t0 = time.monotonic()
    scan30 = gse.scan_music_slices(stereo_30, sr, preset="speech_only")
    ms30 = cts.apply_mid_side_music_clean(stereo_30, sr)
    assert (time.monotonic() - t0) < 0.8
    assert scan30.separate_spans == ()
    assert ms30.shape == stereo_30.shape

    # 5) Fast-boot notebook checks
    nb_src = "".join(
        c for cell in json.loads((CTRL_DIR / "YT_Clean_Colab_GPU.ipynb").read_text(encoding="utf-8"))["cells"]
        if cell.get("cell_type") == "code"
        for c in cell["source"]
    )
    for token in (
        "nvidia-smi",
        "find_spec",
        "ThreadPoolExecutor",
        "CACHE_ON_DRIVE = True",
        "ENABLE_TORCH_COMPILE = True",
        "TORCHINDUCTOR_CACHE_DIR",
        "uv",
    ):
        assert token in nb_src


def _assert_matches_json_schema(payload: dict, schema: dict) -> None:
    for req in schema.get("required", []):
        assert req in payload, f"Missing required contract key: {req}"
    for key, spec in schema.get("properties", {}).items():
        if key not in payload:
            continue
        val = payload[key]
        allowed = spec.get("type")
        types_list = allowed if isinstance(allowed, list) else ([allowed] if allowed else [])
        if types_list:
            if val is None:
                actual = "null"
            elif isinstance(val, bool):
                actual = "boolean"
            elif isinstance(val, int):
                actual = "integer"
            elif isinstance(val, float):
                actual = "number"
            elif isinstance(val, str):
                actual = "string"
            else:
                actual = type(val).__name__
            assert actual in types_list or ("number" in types_list and actual == "integer"), (
                f"{key}: expected {types_list}, got {actual}"
            )
        if "enum" in spec:
            assert val in spec["enum"], f"{key}: {val!r} not in {spec['enum']}"
        if isinstance(val, int | float) and not isinstance(val, bool):
            if "minimum" in spec:
                assert val >= spec["minimum"]
            if "maximum" in spec:
                assert val <= spec["maximum"]


def test_controller_and_tunnel_match_shared_contracts(tmp_path: Path) -> None:
    contracts = ROOT / "contracts"
    status_schema = json.loads((contracts / "colab-status.schema.json").read_text(encoding="utf-8"))
    tunnel_schema = json.loads((contracts / "colab-tunnel-job.schema.json").read_text(encoding="utf-8"))

    healthy = {"on": False}

    async def fake_probe(url: str):
        if healthy["on"] and url == "https://c.trycloudflare.com":
            return {"ok": True, "gpuName": "Tesla T4", "modelReady": True, "activeJobs": 0, "queueDepth": 0, "idleSec": 0}
        return None

    def fake_run_colab(args: list[str], timeout: float = 60.0):
        if args[0] == "exec":
            healthy["on"] = True
            return _make_cp(
                args,
                stdout=f"{READY_SENTINEL}{json.dumps({'tunnel_url': 'https://c.trycloudflare.com', 'gpu_name': 'Tesla T4', 'model_ready': True})}\n",
            )
        return _make_cp(args, stdout="ok")

    store = SessionStateStore(local_path=tmp_path / "state.json")
    ctrl_app = create_controller_app(
        state_store=store,
        run_colab_fn=fake_run_colab,
        probe_health_fn=fake_probe,
        oauth_check_fn=lambda: (True, "OK"),
        app_access_key="k",
        internal_secret="s",
    )
    with TestClient(ctrl_app) as client:
        sleeping = client.get("/status", headers={"Authorization": "Bearer k"})
        assert sleeping.status_code == 200
        _assert_matches_json_schema(sleeping.json(), status_schema)

        woke = client.post("/wake", headers={"Authorization": "Bearer k"})
        assert woke.status_code == 200
        _assert_matches_json_schema(woke.json(), status_schema)

    def fake_sep(*, output_path: Path, **_kw):
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(b"FAKE_M4A")
        return "DBS-TIGER-DnR", "Tesla T4"

    tunnel_app = create_tunnel_app(
        session_token="tok",
        idle_timeout_sec=720,
        enable_warmup=False,
        idle_check_interval_sec=60.0,
        separation_fn=fake_sep,
    )
    with TestClient(tunnel_app) as tclient:
        health = tclient.get("/health")
        assert health.status_code == 200
        _assert_matches_json_schema(health.json(), tunnel_schema["definitions"]["health"])

        created = tclient.post(
            "/jobs",
            headers={"X-Session-Token": "tok"},
            files={"file": ("clip.m4a", b"fake-audio-bytes", "audio/mp4")},
        )
        assert created.status_code == 202
        created_json = created.json()
        _assert_matches_json_schema(created_json, tunnel_schema["definitions"]["jobCreate"])

        job_stat = tclient.get(
            f"/jobs/{created_json['jobId']}",
            headers={"X-Session-Token": "tok"},
        )
        assert job_stat.status_code == 200
        _assert_matches_json_schema(job_stat.json(), tunnel_schema["definitions"]["jobStatus"])

