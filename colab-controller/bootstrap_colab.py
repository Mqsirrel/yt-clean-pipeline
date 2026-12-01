"""Detached bootstrapper executed inside a freshly allocated Google Colab GPU VM.

Starts /content/colab_tunnel_server.py (FastAPI + uvicorn on 127.0.0.1:8787) and a
Cloudflare Tunnel (Named Tunnel when CF_TUNNEL_TOKEN + CF_TUNNEL_HOSTNAME are set,
otherwise zero-config cloudflared Quick Tunnel) in detached process groups, prints
YTCLEAN_TUNNEL_READY:<json>, and exits immediately so `colab exec` finishes cleanly.
"""

from __future__ import annotations

import concurrent.futures
import importlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

SERVER_PORT = int(os.environ.get("YTCLEAN_TUNNEL_PORT", "8787"))
SERVER_PID_FILE = Path("/tmp/ytclean_server.pid")
TUNNEL_PID_FILE = Path("/tmp/ytclean_tunnel.pid")
SERVER_LOG_FILE = Path("/tmp/ytclean_server.log")
TUNNEL_LOG_FILE = Path("/tmp/ytclean_tunnel.log")
CLOUDFLARED_BIN = Path("/tmp/cloudflared")
CLOUDFLARED_URL = (
    "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"
)
TRY_CF_RE = re.compile(r"https://[a-z0-9-]+\.trycloudflare\.com")


def _ensure_cloudflared() -> Path:
    if CLOUDFLARED_BIN.is_file() and os.access(CLOUDFLARED_BIN, os.X_OK):
        return CLOUDFLARED_BIN
    sys_cf = shutil.which("cloudflared")
    if sys_cf:
        return Path(sys_cf)

    tmp = CLOUDFLARED_BIN.with_suffix(".part")
    req = urllib.request.Request(CLOUDFLARED_URL, headers={"User-Agent": "ytclean-bootstrap/1.0"})
    with urllib.request.urlopen(req, timeout=45.0) as resp, tmp.open("wb") as f:
        shutil.copyfileobj(resp, f, length=1024 * 512)
    os.chmod(tmp, 0o755)
    tmp.replace(CLOUDFLARED_BIN)
    return CLOUDFLARED_BIN


def _ensure_minimal_deps() -> None:
    pkgs: list[str] = []
    for mod, pkg in (
        ("fastapi", "fastapi"),
        ("uvicorn", "uvicorn"),
        ("multipart", "python-multipart"),
        ("httpx", "httpx"),
        ("soundfile", "soundfile"),
        ("einops", "einops"),
        ("safetensors", "safetensors"),
        ("huggingface_hub", "huggingface_hub"),
        ("rotary_embedding_torch", "rotary-embedding-torch"),
    ):
        try:
            importlib.import_module(mod)
        except Exception:
            pkgs.append(pkg)

    has_dbs = False
    try:
        importlib.import_module("dbs.models")
        has_dbs = True
    except Exception:
        has_dbs = False

    if not pkgs and has_dbs:
        return

    uv_bin = shutil.which("uv")
    cmds: list[list[str]] = []
    if pkgs:
        if uv_bin:
            cmds.append([uv_bin, "pip", "install", "--system", "--quiet", *pkgs])
        else:
            cmds.append([sys.executable, "-m", "pip", "install", "--quiet", *pkgs])
    if not has_dbs:
        dbs_spec = "git+https://github.com/JusperLee/Dynamic-Band-Splitting.git"
        if uv_bin:
            cmds.append([uv_bin, "pip", "install", "--system", "--quiet", "--no-deps", dbs_spec])
        else:
            cmds.append([sys.executable, "-m", "pip", "install", "--quiet", "--no-deps", dbs_spec])

    for cmd in cmds:
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0 and uv_bin and cmd[0] == uv_bin:
            # Fallback to pip if uv refuses system site-packages
            fallback = [sys.executable, "-m", "pip", "install", "--quiet", *cmd[4:]]
            proc = subprocess.run(fallback, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"Minimal dependency install failed: {proc.stderr[-500:]}")


def _kill_pid_file(pid_file: Path) -> None:
    if not pid_file.is_file():
        return
    try:
        pid = int(pid_file.read_text(encoding="utf-8").strip())
        os.kill(pid, signal.SIGTERM)
        time.sleep(0.3)
    except Exception:
        pass
    try:
        pid_file.unlink()
    except OSError:
        pass


def _probe_local_health(timeout_sec: float = 35.0) -> dict:
    deadline = time.monotonic() + timeout_sec
    last_err = ""
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{SERVER_PORT}/health", timeout=2.0) as r:
                if r.status == 200:
                    return json.loads(r.read().decode("utf-8"))
        except Exception as exc:
            last_err = str(exc)
        time.sleep(0.4)
    server_tail = ""
    if SERVER_LOG_FILE.is_file():
        server_tail = SERVER_LOG_FILE.read_text(encoding="utf-8", errors="replace")[-600:]
    raise RuntimeError(f"Colab server /health timed out ({last_err}). Log: {server_tail}")


def _wait_quick_tunnel_url(timeout_sec: float = 35.0) -> str:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        if TUNNEL_LOG_FILE.is_file():
            text = TUNNEL_LOG_FILE.read_text(encoding="utf-8", errors="replace")
            m = TRY_CF_RE.search(text)
            if m:
                return m.group(0)
        time.sleep(0.35)
    log_tail = (
        TUNNEL_LOG_FILE.read_text(encoding="utf-8", errors="replace")[-600:]
        if TUNNEL_LOG_FILE.is_file()
        else ""
    )
    raise RuntimeError(f"cloudflared quick tunnel URL timed out. Log: {log_tail}")


def main() -> None:
    if not Path("/content/colab_tunnel_server.py").is_file():
        raise RuntimeError("Missing /content/colab_tunnel_server.py")

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        cf_future = pool.submit(_ensure_cloudflared)
        deps_future = pool.submit(_ensure_minimal_deps)
        cf_bin = cf_future.result()
        deps_future.result()

    _kill_pid_file(TUNNEL_PID_FILE)
    _kill_pid_file(SERVER_PID_FILE)

    server_log = SERVER_LOG_FILE.open("wb")
    server_proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "colab_tunnel_server:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(SERVER_PORT),
            "--app-dir",
            "/content",
            "--log-level",
            "warning",
        ],
        stdin=subprocess.DEVNULL,
        stdout=server_log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    SERVER_PID_FILE.write_text(str(server_proc.pid), encoding="utf-8")

    cf_token = os.environ.get("CF_TUNNEL_TOKEN", "").strip()
    cf_hostname = os.environ.get("CF_TUNNEL_HOSTNAME", "").strip()
    tunnel_log = TUNNEL_LOG_FILE.open("wb")

    if cf_token and cf_hostname:
        cf_cmd = [str(cf_bin), "tunnel", "--no-autoupdate", "run", "--token", cf_token]
        expected_url = f"https://{cf_hostname.removeprefix('https://').removeprefix('http://').rstrip('/')}"
    else:
        cf_cmd = [
            str(cf_bin),
            "tunnel",
            "--no-autoupdate",
            "--url",
            f"http://127.0.0.1:{SERVER_PORT}",
        ]
        expected_url = ""

    tunnel_proc = subprocess.Popen(
        cf_cmd,
        stdin=subprocess.DEVNULL,
        stdout=tunnel_log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    TUNNEL_PID_FILE.write_text(str(tunnel_proc.pid), encoding="utf-8")

    health_info = _probe_local_health(timeout_sec=35.0)
    tunnel_url = expected_url or _wait_quick_tunnel_url(timeout_sec=35.0)

    ready_payload = {
        "tunnel_url": tunnel_url,
        "gpu_name": health_info.get("gpuName", ""),
        "model_ready": bool(health_info.get("modelReady", False)),
    }
    print("YTCLEAN_TUNNEL_READY:" + json.dumps(ready_payload), flush=True)


if __name__ == "__main__":
    main()
