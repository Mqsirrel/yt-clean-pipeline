"""Lightweight FastAPI Wake Controller for Azure Container Apps (minReplicas=0, maxReplicas=1).

Responsible exclusively for lifecycle management of a single shared Google Colab GPU runtime
(for 1-5 users):
- Single-flight POST /wake -> ensures 1 Colab GPU session (L4 with T4 fallback), uploads
  colab_tunnel_server.py, runs bootstrap_colab.py, verifies public Cloudflare Tunnel /health,
  and persists state in SessionStateStore so ACA scale-to-zero never forgets the live tunnel.
- GET /status -> fast status check without ever waking Colab.
- POST /sleep -> manual stop of Colab VM when idle (409 if active job unless force=1).
- POST /internal/idle-stop -> triggered by Colab's 12-min idle watchdog to stop the VM cleanly.

Zero audio or video bytes ever pass through Azure.
"""

from __future__ import annotations

import asyncio
import hmac
import json
import logging
import os
import re
import secrets
import shutil
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from state_store import SessionState, SessionStateStore  # noqa: E402

logger = logging.getLogger("colab_wake_controller")

READY_SENTINEL = "YTCLEAN_TUNNEL_READY:"
DEFAULT_ALLOWED_ORIGINS = [
    "https://yt-clean.mqrin.workers.dev",
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:4173",
]


def _clean_ansi(text: str) -> str:
    cleaned = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", text or "")
    return re.sub(r"colab-runtime-proxy-token=[^&\s]+", "colab-runtime-proxy-token=***", cleaned)


def _find_colab_bin() -> str | None:
    found = shutil.which("colab")
    if found:
        return found
    for candidate in (
        Path.home() / ".local" / "bin" / "colab",
        Path("/root/.local/bin/colab"),
    ):
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    return None


def _default_run_colab(
    args: list[str], *, timeout: float = 60.0
) -> subprocess.CompletedProcess[str]:
    colab_bin = _find_colab_bin()
    if not colab_bin:
        raise RuntimeError("google-colab-cli is not installed in controller image.")
    env = os.environ.copy()
    local_bin = str(Path.home() / ".local" / "bin")
    if local_bin not in env.get("PATH", ""):
        env["PATH"] = f"{local_bin}:{env.get('PATH', '')}"
    env["NO_COLOR"] = "1"
    return subprocess.run(
        [colab_bin, *args],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=timeout,
        env=env,
    )


def _allow_insecure_dev() -> bool:
    return os.environ.get("YTCLEAN_ALLOW_INSECURE_DEV", "").strip() == "1"


def _parse_allowed_origins() -> list[str]:
    raw = os.environ.get("ALLOWED_ORIGINS", "").strip()
    if not raw:
        return list(DEFAULT_ALLOWED_ORIGINS)
    return [o.strip() for o in raw.split(",") if o.strip()]


def _stamp_cors_corp_headers(
    response: Response, request_origin: str | None, allowed: list[str]
) -> Response:
    if "*" in allowed:
        allow_origin = "*"
    elif request_origin and request_origin in allowed:
        allow_origin = request_origin
    else:
        allow_origin = allowed[0] if allowed else "*"
    response.headers["Access-Control-Allow-Origin"] = allow_origin
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    response.headers["Access-Control-Allow-Headers"] = (
        "Authorization, Content-Type, X-Access-Key, X-Internal-Secret"
    )
    response.headers["Cross-Origin-Resource-Policy"] = "cross-origin"
    response.headers["Vary"] = "Origin"
    return response


def _check_oauth_token_sync(token_path: Path | None = None) -> tuple[bool, str]:
    path = token_path or (Path.home() / ".config" / "colab-cli" / "ytclean_token.json")
    if not path.is_file():
        return False, "Colab token not seeded (set COLAB_TOKEN_B64)."
    try:
        tok = json.loads(path.read_text(encoding="utf-8"))
        refresh_token = str(tok.get("refresh_token") or "")
        client_id = str(tok.get("client_id") or "")
        client_secret = str(tok.get("client_secret") or "")
        token_uri = str(tok.get("token_uri") or "https://oauth2.googleapis.com/token")
        if not (refresh_token and client_id and client_secret):
            return False, "Colab token JSON missing refresh_token/client credentials."
        with httpx.Client(timeout=6.0) as client:
            r = client.post(
                token_uri,
                data={
                    "client_id": client_id,
                    "client_secret": client_secret,
                    "refresh_token": refresh_token,
                    "grant_type": "refresh_token",
                },
            )
            r.raise_for_status()
            if not r.json().get("access_token"):
                return False, "Google OAuth refresh returned no access_token."
        return True, "Google OAuth ready"
    except Exception as exc:
        return False, f"OAuth refresh error: {exc}"


ColabCmdRunner = Callable[..., subprocess.CompletedProcess[str]]
TunnelHealthProbe = Callable[[str], Any]


async def _default_probe_tunnel_health(tunnel_url: str, timeout: float = 2.5) -> dict | None:
    if not tunnel_url:
        return None
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            r = await client.get(f"{tunnel_url.rstrip('/')}/health")
            if r.status_code == 200:
                data = r.json()
                if isinstance(data, dict) and data.get("ok"):
                    return data
    except Exception:
        return None
    return None


def create_controller_app(
    *,
    state_store: SessionStateStore | None = None,
    run_colab_fn: ColabCmdRunner | None = None,
    probe_health_fn: Callable[[str], Any] | None = None,
    oauth_check_fn: Callable[[], tuple[bool, str]] | None = None,
    app_access_key: str | None = None,
    internal_secret: str | None = None,
    session_name: str | None = None,
    preferred_gpu: str | None = None,
    idle_timeout_sec: int | None = None,
    allowed_origins: list[str] | None = None,
    tunnel_server_path: Path | None = None,
    bootstrap_path: Path | None = None,
) -> FastAPI:
    store = state_store or SessionStateStore()
    run_colab = run_colab_fn or _default_run_colab
    probe_health = probe_health_fn or _default_probe_tunnel_health
    check_oauth = oauth_check_fn or _check_oauth_token_sync

    access_key = (
        app_access_key
        if app_access_key is not None
        else os.environ.get("APP_ACCESS_KEY", "").strip()
    )
    int_secret = (
        internal_secret
        if internal_secret is not None
        else os.environ.get("INTERNAL_SECRET", "").strip()
    )
    s_name = (
        session_name
        or os.environ.get("COLAB_SESSION_NAME", "ytclean").strip()
        or "ytclean"
    )
    gpu_pref = (
        preferred_gpu
        or os.environ.get("COLAB_GPU_TIER", "L4").strip().upper()
        or "L4"
    )
    idle_sec = (
        idle_timeout_sec
        if idle_timeout_sec is not None
        else max(60, int(os.environ.get("COLAB_IDLE_TIMEOUT_SEC", "720")))
    )
    origins = allowed_origins if allowed_origins is not None else _parse_allowed_origins()
    server_script = tunnel_server_path or (_HERE / "colab_tunnel_server.py")
    boot_script = bootstrap_path or (_HERE / "bootstrap_colab.py")

    app = FastAPI(title="YT Clean Colab Wake Controller", version="2.0.0")
    wake_lock = asyncio.Lock()
    inflight_state: dict[str, asyncio.Task[dict[str, Any]] | None] = {"wake_task": None}

    def require_user_auth(request: Request) -> None:
        if not access_key:
            if _allow_insecure_dev():
                return
            raise HTTPException(status_code=503, detail="APP_ACCESS_KEY is not configured.")
        supplied = request.headers.get("x-access-key", "").strip()
        if not supplied:
            auth = request.headers.get("authorization", "").strip()
            if auth.lower().startswith("bearer "):
                supplied = auth[7:].strip()
        if not supplied or not hmac.compare_digest(supplied, access_key):
            raise HTTPException(status_code=401, detail="Invalid Access Key.")

    def require_internal_secret(request: Request) -> None:
        if not int_secret:
            if _allow_insecure_dev():
                return
            raise HTTPException(status_code=503, detail="INTERNAL_SECRET is not configured.")
        supplied = request.headers.get("x-internal-secret", "").strip()
        if not supplied or not hmac.compare_digest(supplied, int_secret):
            raise HTTPException(status_code=403, detail="Forbidden internal caller.")

    def resolve_controller_public_url(request: Request) -> str:
        configured = os.environ.get("CONTROLLER_PUBLIC_URL", "").strip().rstrip("/")
        if configured:
            return configured
        proto = request.headers.get("x-forwarded-proto", "").strip() or request.url.scheme
        host = (
            request.headers.get("x-forwarded-host", "").strip()
            or request.headers.get("host", "").strip()
        )
        if host:
            return f"{proto}://{host}".rstrip("/")
        return str(request.base_url).rstrip("/")

    @app.middleware("http")
    async def cors_and_corp_middleware(request: Request, call_next: Any) -> Response:
        req_origin = request.headers.get("origin")
        if request.method == "OPTIONS":
            return _stamp_cors_corp_headers(Response(status_code=204), req_origin, origins)
        try:
            resp = await call_next(request)
        except Exception as exc:
            logger.exception("Unhandled wake controller error: %s", exc)
            resp = JSONResponse({"detail": "Wake controller error"}, status_code=500)
        return _stamp_cors_corp_headers(resp, req_origin, origins)

    async def _call_probe(url: str) -> dict | None:
        res = probe_health(url)
        if asyncio.iscoroutine(res):
            return await res
        return res

    async def _stop_colab_session() -> tuple[bool, str]:
        try:
            proc = await asyncio.to_thread(run_colab, ["stop", "-s", s_name], timeout=30.0)
            out = _clean_ansi(proc.stdout + "\n" + proc.stderr).strip()
            return proc.returncode == 0 or "not found" in out.lower(), out
        except Exception as exc:
            return False, str(exc)

    async def _fetch_usage_summary_best_effort() -> str:
        try:
            proc = await asyncio.to_thread(run_colab, ["usage"], timeout=10.0)
            if proc.returncode == 0:
                lines = [
                    ln.strip()
                    for ln in _clean_ansi(proc.stdout).splitlines()
                    if ln.strip()
                ]
                return " · ".join(lines[:2])[:160]
        except Exception:
            pass
        return ""

    async def _allocate_with_fallback() -> str:
        tiers = [gpu_pref]
        if gpu_pref != "T4":
            tiers.append("T4")

        last_err = ""
        for tier in tiers:
            timeout_sec = 25.0 if (tier != "T4" and len(tiers) > 1) else 70.0
            for attempt in range(2):
                try:
                    proc = await asyncio.to_thread(
                        run_colab, ["new", "-s", s_name, "--gpu", tier], timeout=timeout_sec
                    )
                except subprocess.TimeoutExpired:
                    last_err = f"Timed out allocating {tier} GPU"
                    await _stop_colab_session()
                    break

                out = _clean_ansi(proc.stdout + "\n" + proc.stderr).strip()
                if proc.returncode == 0:
                    return tier

                low = out.lower()
                if "not authenticated" in low or "authorization code" in low or "401" in low:
                    raise HTTPException(
                        status_code=502,
                        detail="Colab OAuth expired — refresh COLAB_TOKEN_B64 in Azure.",
                    )
                if ("412" in low or "already exists" in low or "too many" in low) and attempt == 0:
                    logger.warning("Colab `new --gpu %s` hit 412/conflict; stopping stale VM & retrying.", tier)
                    await _stop_colab_session()
                    continue

                last_err = out[-300:] or f"Failed to allocate {tier}"
                break

        raise HTTPException(
            status_code=503,
            detail=f"Could not allocate Colab GPU ({last_err})",
        )

    async def _perform_wake(force: bool, controller_url: str) -> dict[str, Any]:
        existing = await asyncio.to_thread(store.load)
        if not force and existing.tunnel_url and existing.session_token:
            health = await _call_probe(existing.tunnel_url)
            if health:
                return {
                    "status": "ready",
                    "tunnelUrl": existing.tunnel_url,
                    "sessionToken": existing.session_token,
                    "gpuTier": existing.gpu_tier or gpu_pref,
                    "gpuName": str(health.get("gpuName") or existing.gpu_name or ""),
                    "modelReady": bool(health.get("modelReady", False)),
                    "activeJobs": int(health.get("activeJobs", 0)),
                    "queueDepth": int(health.get("queueDepth", 0)),
                    "idleTimeoutSec": idle_sec,
                    "usageSummary": existing.usage_summary,
                    "coldStart": False,
                }

        # Clean any orphaned/stale session before creating a fresh one (prevents 412)
        await _stop_colab_session()

        waking_state = SessionState(
            state="waking",
            gpu_tier=gpu_pref,
            session_name=s_name,
            started_at=time.time(),
            usage_summary=existing.usage_summary,
        )
        await asyncio.to_thread(store.save, waking_state)

        try:
            allocated_tier = await _allocate_with_fallback()
            session_token = secrets.token_urlsafe(32)

            up = await asyncio.to_thread(
                run_colab,
                ["upload", "-s", s_name, str(server_script), "/content/colab_tunnel_server.py"],
                timeout=60.0,
            )
            if up.returncode != 0:
                raise RuntimeError(
                    f"Colab upload failed: {_clean_ansi(up.stdout + up.stderr)[-300:]}"
                )

            env_pairs = [
                f"YTCLEAN_SESSION_TOKEN={session_token}",
                f"YTCLEAN_ALLOWED_ORIGINS={','.join(origins)}",
                f"YTCLEAN_CONTROLLER_URL={controller_url}",
                f"YTCLEAN_INTERNAL_SECRET={int_secret}",
                f"YTCLEAN_IDLE_TIMEOUT_SEC={idle_sec}",
                f"YTCLEAN_GPU_TIER={allocated_tier}",
            ]
            cf_token = os.environ.get("CF_TUNNEL_TOKEN", "").strip()
            cf_host = os.environ.get("CF_TUNNEL_HOSTNAME", "").strip()
            if cf_token and cf_host:
                env_pairs.append(f"CF_TUNNEL_TOKEN={cf_token}")
                env_pairs.append(f"CF_TUNNEL_HOSTNAME={cf_host}")

            exec_args = ["exec", "-s", s_name]
            for kv in env_pairs:
                exec_args.extend(["--env", kv])
            exec_args.append(str(boot_script))

            boot = await asyncio.to_thread(run_colab, exec_args, timeout=110.0)
            boot_out = _clean_ansi(boot.stdout + "\n" + boot.stderr)
            if boot.returncode != 0:
                raise RuntimeError(f"Colab bootstrap failed: {boot_out[-400:]}")

            ready_info: dict[str, Any] | None = None
            for line in boot_out.splitlines():
                if READY_SENTINEL in line:
                    raw_json = line.split(READY_SENTINEL, 1)[1].strip()
                    ready_info = json.loads(raw_json)
                    break
            if not ready_info or not ready_info.get("tunnel_url"):
                raise RuntimeError(f"Bootstrap did not return tunnel URL: {boot_out[-300:]}")

            tunnel_url = str(ready_info["tunnel_url"]).rstrip("/")
            gpu_name = str(ready_info.get("gpu_name") or allocated_tier)

            # Give Cloudflare edge DNS/tunnel routing a few short retries to become globally reachable
            health: dict[str, Any] | None = None
            for _ in range(8):
                health = await _call_probe(tunnel_url)
                if health:
                    break
                await asyncio.sleep(1.0)
            if not health:
                raise RuntimeError(f"Tunnel {tunnel_url} did not pass /health check in time.")

            usage_summary = await _fetch_usage_summary_best_effort()
            now_ts = time.time()
            ready_state = SessionState(
                state="ready",
                tunnel_url=tunnel_url,
                session_token=session_token,
                gpu_tier=allocated_tier,
                gpu_name=str(health.get("gpuName") or gpu_name),
                session_name=s_name,
                started_at=now_ts,
                last_activity_at=now_ts,
                usage_summary=usage_summary or existing.usage_summary,
                last_error="",
            )
            await asyncio.to_thread(store.save, ready_state)

            return {
                "status": "ready",
                "tunnelUrl": tunnel_url,
                "sessionToken": session_token,
                "gpuTier": allocated_tier,
                "gpuName": ready_state.gpu_name,
                "modelReady": bool(health.get("modelReady", False)),
                "activeJobs": int(health.get("activeJobs", 0)),
                "queueDepth": int(health.get("queueDepth", 0)),
                "idleTimeoutSec": idle_sec,
                "usageSummary": ready_state.usage_summary,
                "coldStart": True,
            }
        except HTTPException as exc:
            await asyncio.to_thread(
                store.save,
                SessionState(state="error", session_name=s_name, last_error=str(exc.detail)),
            )
            raise
        except Exception as exc:
            await asyncio.to_thread(
                store.save,
                SessionState(state="error", session_name=s_name, last_error=str(exc)),
            )
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.get("/health")
    async def liveness() -> dict[str, Any]:
        return {"ok": True, "service": "ytclean-colab-controller"}

    @app.get("/status")
    async def status(request: Request) -> dict[str, Any]:
        require_user_auth(request)
        task = inflight_state["wake_task"]
        if task is not None and not task.done():
            return {
                "status": "waking",
                "gpuTier": gpu_pref,
                "gpuName": "",
                "modelReady": False,
                "activeJobs": 0,
                "queueDepth": 0,
                "idleRemainingSec": idle_sec,
                "usageSummary": "",
                "oauthOk": True,
                "oauthMessage": "Waking GPU runtime...",
            }

        saved = await asyncio.to_thread(store.load)
        if saved.tunnel_url and saved.session_token:
            health = await _call_probe(saved.tunnel_url)
            if health:
                idle_used = int(health.get("idleSec", 0))
                remaining = max(0, idle_sec - idle_used)
                return {
                    "status": "ready",
                    "tunnelUrl": saved.tunnel_url,
                    "sessionToken": saved.session_token,
                    "gpuTier": saved.gpu_tier or gpu_pref,
                    "gpuName": str(health.get("gpuName") or saved.gpu_name),
                    "modelReady": bool(health.get("modelReady", False)),
                    "activeJobs": int(health.get("activeJobs", 0)),
                    "queueDepth": int(health.get("queueDepth", 0)),
                    "idleRemainingSec": remaining,
                    "idleTimeoutSec": idle_sec,
                    "usageSummary": saved.usage_summary,
                    "oauthOk": True,
                    "oauthMessage": "Connected",
                }
            # Tunnel died cleanly without hitting /sleep — reset durable state
            await asyncio.to_thread(store.clear, saved.usage_summary)

        oauth_ok, oauth_msg = await asyncio.to_thread(check_oauth)
        return {
            "status": "sleeping",
            "gpuTier": gpu_pref,
            "gpuName": "",
            "modelReady": False,
            "activeJobs": 0,
            "queueDepth": 0,
            "idleRemainingSec": 0,
            "idleTimeoutSec": idle_sec,
            "usageSummary": saved.usage_summary,
            "oauthOk": oauth_ok,
            "oauthMessage": oauth_msg,
            "lastError": saved.last_error or None,
        }

    @app.post("/wake")
    async def wake(request: Request, force: int = 0) -> dict[str, Any]:
        require_user_auth(request)
        controller_url = resolve_controller_public_url(request)

        # Single-flight lock: all concurrent callers join the same wake task
        async with wake_lock:
            task = inflight_state["wake_task"]
            if task is None or task.done():
                task = asyncio.create_task(_perform_wake(bool(force), controller_url))
                inflight_state["wake_task"] = task

        try:
            return await asyncio.shield(task)
        finally:
            if task.done() and inflight_state["wake_task"] is task:
                inflight_state["wake_task"] = None

    @app.post("/sleep")
    async def sleep_gpu(request: Request, force: int = 0) -> dict[str, Any]:
        require_user_auth(request)
        saved = await asyncio.to_thread(store.load)
        if not force and saved.tunnel_url:
            health = await _call_probe(saved.tunnel_url)
            if health and int(health.get("activeJobs", 0)) > 0:
                raise HTTPException(
                    status_code=409, detail="Colab GPU is currently processing a job."
                )

        ok, msg = await _stop_colab_session()
        await asyncio.to_thread(store.clear, saved.usage_summary)
        return {"status": "sleeping", "stopped": ok, "message": msg}

    @app.post("/internal/idle-stop")
    async def internal_idle_stop(request: Request) -> dict[str, Any]:
        require_internal_secret(request)
        saved = await asyncio.to_thread(store.load)
        if saved.tunnel_url:
            health = await _call_probe(saved.tunnel_url)
            if health and int(health.get("activeJobs", 0)) > 0:
                return {"stopped": False, "reason": "active_jobs_present"}

        ok, msg = await _stop_colab_session()
        await asyncio.to_thread(store.clear, saved.usage_summary)
        return {"stopped": ok, "message": msg}

    return app


app = create_controller_app()
