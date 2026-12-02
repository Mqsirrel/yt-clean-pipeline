"""Tests for colab-controller: Azure Wake Controller + Direct Colab GPU Tunnel Server."""

from __future__ import annotations

import asyncio
import importlib.util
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
