"""Zero-touch Google Colab GPU backend powered by official `google-colab-cli`.

Features:
- Auto-wakes a Colab GPU runtime (`L4` / `T4` / `A100`, with automatic `L4 -> T4` fallback)
  the moment a job arrives.
- Optionally mounts Google Drive (`colab drivemount`) to cache BandIt Plus DnR, RoFormer
  checkpoints, MSST sources, and pip wheels across sessions (falls back cleanly to VM cache
  if Drive hasn't been authorised yet).
- Keeps the Jupyter kernel & VRAM models warm across back-to-back videos.
- Automatically stops the Colab VM (`colab stop`) after `idle_timeout_sec` (default 4 min)
  so compute units are never wasted while idle.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

from backend.separators.base import (
    ProgressCallback,
    SeparationCancelled,
    SeparationResult,
)

logger = logging.getLogger(__name__)

REMOTE_RUNNER_SCRIPT = Path(__file__).resolve().parent / "colab_remote_runner.py"
MAX_COLAB_PART_BYTES = 30 * 1024 * 1024


def _is_cloud_mode() -> bool:
    return os.environ.get("YTCLEAN_CLOUD_MODE", "0").strip() == "1"


def _encode_opus(src_audio: Path, dst_opus: Path, bitrate: str = "160k") -> Path:
    """Transcode lossless audio to compact VBR Opus for fast Colab transfer."""
    dst_opus.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(src_audio),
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
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )
    if proc.returncode != 0 or not dst_opus.is_file():
        raise RuntimeError(f"ffmpeg Opus encode failed: {proc.stderr[-300:]}")
    return dst_opus


_encode_opus_320k = _encode_opus


@dataclass
class ColabStatus:
    installed: bool
    authenticated: bool
    session_running: bool
    email: str
    gpu_tier: str
    usage_summary: str
    message: str


def find_colab_bin() -> str | None:
    """Locate the `colab` CLI executable (including ~/.local/bin for systemd services)."""
    found = shutil.which("colab")
    if found:
        return found
    candidate = Path.home() / ".local" / "bin" / "colab"
    if candidate.is_file() and os.access(candidate, os.X_OK):
        return str(candidate)
    return None


def _clean_ansi(text: str) -> str:
    cleaned = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", text or "")
    return re.sub(r"colab-runtime-proxy-token=[^&\s]+", "colab-runtime-proxy-token=***", cleaned)


class ColabGPUSeparator:
    """Manages an auto-waking, auto-stopping Google Colab GPU session via `colab` CLI."""

    def __init__(
        self,
        *,
        gpu_tier: str = "L4",
        idle_timeout_sec: int = 240,
        use_drive_cache: bool = True,
        session_name: str = "ytclean",
    ) -> None:
        self.gpu_tier = (gpu_tier or "L4").upper()
        self.idle_timeout_sec = max(60, int(idle_timeout_sec))
        self.use_drive_cache = bool(use_drive_cache)
        self.session_name = session_name or "ytclean"

        self._lock = threading.RLock()
        self._active_jobs = 0
        self._last_activity_ts = 0.0
        self._session_active = False
        self._drive_attempted = False
        self._drive_auth_blocked = False
        self._active_gpu_tier = self.gpu_tier

        self._status_cache_ts = 0.0
        self._status_cache: ColabStatus | None = None

        self._stop_watchdog = threading.Event()
        self._watchdog_thread = threading.Thread(
            target=self._watchdog_loop, name="colab-idle-watchdog", daemon=True
        )
        self._watchdog_thread.start()

    def configure(
        self,
        *,
        gpu_tier: str | None = None,
        idle_timeout_sec: int | None = None,
        use_drive_cache: bool | None = None,
        session_name: str | None = None,
    ) -> None:
        with self._lock:
            if gpu_tier is not None and gpu_tier.strip():
                new_tier = gpu_tier.strip().upper()
                if new_tier in {"T4", "L4", "A100"}:
                    self.gpu_tier = new_tier
            if idle_timeout_sec is not None:
                self.idle_timeout_sec = max(60, int(idle_timeout_sec))
            if use_drive_cache is not None:
                self.use_drive_cache = bool(use_drive_cache)
            if session_name is not None and session_name.strip():
                self.session_name = session_name.strip()
            self._status_cache_ts = 0.0

    def _run_colab(
        self,
        args: list[str],
        *,
        timeout: float | None = 60.0,
        extra_env: dict[str, str] | None = None,
    ) -> subprocess.CompletedProcess[str]:
        colab_bin = find_colab_bin()
        if not colab_bin:
            raise RuntimeError(
                "google-colab-cli is not installed (run: uv tool install google-colab-cli)"
            )
        env = os.environ.copy()
        local_bin = str(Path.home() / ".local" / "bin")
        if local_bin not in env.get("PATH", ""):
            env["PATH"] = f"{local_bin}:{env.get('PATH', '')}"
        env["NO_COLOR"] = "1"
        if extra_env:
            env.update(extra_env)
        if timeout is not None and _is_cloud_mode():
            timeout = max(timeout, 65.0)
        return subprocess.run(
            [colab_bin, *args],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
        )

    def _is_auth_prompt(self, text: str) -> bool:
        low = text.lower()
        return (
            "enter the authorization code" in low
            or "to authorize colab-cli" in low
            or "eof when reading a line" in low
            or "eoferror" in low
            or "not authenticated" in low
            or "401" in low
        )

    def check_status(self, force: bool = False) -> ColabStatus:
        """Inspect Colab CLI installation, Google auth state, balance, and session status."""
        with self._lock:
            now = time.monotonic()
            if (
                not force
                and self._status_cache is not None
                and (now - self._status_cache_ts) < 45.0
            ):
                cached = self._status_cache
                return ColabStatus(
                    installed=cached.installed,
                    authenticated=cached.authenticated,
                    session_running=self._session_active or cached.session_running,
                    email=cached.email,
                    gpu_tier=self.gpu_tier,
                    usage_summary=cached.usage_summary,
                    message=cached.message,
                )

        if not find_colab_bin():
            st = ColabStatus(
                installed=False,
                authenticated=False,
                session_running=False,
                email="",
                gpu_tier=self.gpu_tier,
                usage_summary="",
                message="Install google-colab-cli: uv tool install google-colab-cli",
            )
            with self._lock:
                self._status_cache = st
                self._status_cache_ts = time.monotonic()
            return st

        email = ""
        usage_summary = ""
        session_running = False

        # In throttled cloud mode (e.g. Render 0.1 vCPU), fast health polls verify
        # OAuth directly via Google's token endpoint in <0.5s instead of paying ~30s per CLI boot.
        if not force and _is_cloud_mode():
            fast_st = self._fast_cloud_status()
            if fast_st is not None:
                with self._lock:
                    self._session_active = fast_st.session_running
                    self._status_cache = fast_st
                    self._status_cache_ts = time.monotonic()
                return fast_st

        # 1) Check auth via `colab whoami` (allow extra headroom on cloud 0.1 vCPU)
        try:
            res = self._run_colab(["whoami"], timeout=20.0)
            combined = _clean_ansi(res.stdout + "\n" + res.stderr)
            if res.returncode != 0 or self._is_auth_prompt(combined):
                st = ColabStatus(
                    installed=True,
                    authenticated=False,
                    session_running=False,
                    email="",
                    gpu_tier=self.gpu_tier,
                    usage_summary="",
                    message="Not signed in — run 'colab usage' once in terminal to sign in with Google",
                )
                with self._lock:
                    self._session_active = False
                    self._status_cache = st
                    self._status_cache_ts = time.monotonic()
                return st

            m_email = re.search(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}", combined)
            if m_email:
                email = m_email.group(0)
        except subprocess.TimeoutExpired:
            st = ColabStatus(
                installed=True,
                authenticated=False,
                session_running=False,
                email="",
                gpu_tier=self.gpu_tier,
                usage_summary="",
                message="Colab auth timed out — run 'colab usage' once in terminal",
            )
            with self._lock:
                self._status_cache = st
                self._status_cache_ts = time.monotonic()
            return st

        # 2) Fetch compute-unit balance via `colab usage`
        try:
            u_res = self._run_colab(["usage"], timeout=20.0)
            if u_res.returncode == 0:
                lines = [
                    ln.strip()
                    for ln in _clean_ansi(u_res.stdout).splitlines()
                    if ln.strip()
                ]
                usage_summary = " · ".join(lines[:3])[:160]
        except Exception:
            pass

        # 3) Check if our named session is currently running
        try:
            s_res = self._run_colab(["status", "-s", self.session_name], timeout=10.0)
            s_out = _clean_ansi(s_res.stdout + "\n" + s_res.stderr).lower()
            if s_res.returncode == 0 and ("idle" in s_out or "busy" in s_out or "running" in s_out):
                session_running = True
        except Exception:
            pass

        with self._lock:
            self._session_active = session_running
            state_txt = (
                f"Running ({self._active_gpu_tier} · auto-stops after {self.idle_timeout_sec // 60}m idle)"
                if session_running
                else f"Ready ({self.gpu_tier} auto-wake · 0 units/hr while sleeping)"
            )
            st = ColabStatus(
                installed=True,
                authenticated=True,
                session_running=session_running,
                email=email,
                gpu_tier=self.gpu_tier,
                usage_summary=usage_summary,
                message=state_txt,
            )
            self._status_cache = st
            self._status_cache_ts = time.monotonic()
            return st

    def _fast_cloud_status(self) -> ColabStatus | None:
        """Fast <0.5s OAuth check for low-CPU cloud containers during /api/health."""
        token_path = Path.home() / ".config" / "colab-cli" / "ytclean_token.json"
        if not token_path.is_file():
            return ColabStatus(
                installed=True,
                authenticated=False,
                session_running=False,
                email="",
                gpu_tier=self.gpu_tier,
                usage_summary="",
                message="Set COLAB_TOKEN_B64 in Render Environment to connect Colab GPU",
            )
        try:
            import httpx

            tok = json.loads(token_path.read_text(encoding="utf-8"))
            refresh_token = str(tok.get("refresh_token") or "")
            client_id = str(tok.get("client_id") or "")
            client_secret = str(tok.get("client_secret") or "")
            token_uri = str(tok.get("token_uri") or "https://oauth2.googleapis.com/token")
            if not (refresh_token and client_id and client_secret):
                raise ValueError("incomplete token JSON")

            with httpx.Client(timeout=8.0) as client:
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
                access_token = str(r.json().get("access_token") or "")
                if not access_token:
                    raise ValueError("no access_token returned")
                ti = client.get(
                    "https://oauth2.googleapis.com/tokeninfo",
                    params={"access_token": access_token},
                )
                email = str(ti.json().get("email") or "") if ti.status_code == 200 else ""

            sessions_file = Path.home() / ".config" / "colab-cli" / "sessions.json"
            session_running = self._session_active
            if sessions_file.is_file():
                try:
                    sdata = json.loads(sessions_file.read_text(encoding="utf-8"))
                    if isinstance(sdata, dict):
                        session_running = bool(sdata.get(self.session_name)) or session_running
                except Exception:
                    pass

            msg = (
                f"Running ({self._active_gpu_tier} · auto-stops after {self.idle_timeout_sec // 60}m idle)"
                if session_running
                else f"Ready ({self.gpu_tier} auto-wake · click Check Status & Usage for units)"
            )
            return ColabStatus(
                installed=True,
                authenticated=True,
                session_running=session_running,
                email=email,
                gpu_tier=self.gpu_tier,
                usage_summary="",
                message=msg,
            )
        except Exception as exc:
            logger.warning("Fast cloud OAuth check failed: %s", exc)
            return None

    def _is_session_alive(self) -> bool:
        try:
            res = self._run_colab(["status", "-s", self.session_name], timeout=12.0)
            out = _clean_ansi(res.stdout + "\n" + res.stderr).lower()
            return res.returncode == 0 and (
                "idle" in out or "busy" in out or "running" in out
            )
        except Exception:
            return False

    def _ensure_session_ready(
        self,
        progress_cb: ProgressCallback | None = None,
        cancel_event: threading.Event | None = None,
    ) -> str:
        """Ensure our Colab GPU session exists, waking a fresh GPU VM if needed."""
        if cancel_event and cancel_event.is_set():
            raise SeparationCancelled("Separation cancelled")

        if self._session_active and self._is_session_alive():
            return self._active_gpu_tier

        if progress_cb:
            progress_cb(4.0, f"Waking Google Colab {self.gpu_tier} GPU session...")

        tiers_to_try = [self.gpu_tier]
        if self.gpu_tier != "T4":
            tiers_to_try.append("T4")

        last_err = ""
        allocated_tier = ""
        for tier in tiers_to_try:
            if cancel_event and cancel_event.is_set():
                raise SeparationCancelled("Separation cancelled")
            new_timeout = (
                25.0
                if (tier != "T4" and len(tiers_to_try) > 1)
                else (95.0 if _is_cloud_mode() else 60.0)
            )
            try:
                res = self._run_colab(
                    ["new", "-s", self.session_name, "--gpu", tier],
                    timeout=new_timeout,
                )
            except subprocess.TimeoutExpired:
                last_err = f"Timed out waiting for {tier} GPU allocation"
                logger.warning(
                    "Colab `new --gpu %s` timed out after %.0fs; cleaning up and trying fallback...",
                    tier,
                    new_timeout,
                )
                try:
                    self._run_colab(["stop", "-s", self.session_name], timeout=15.0)
                except Exception:
                    pass
                continue
            out = _clean_ansi(res.stdout + "\n" + res.stderr)
            if res.returncode == 0:
                allocated_tier = tier
                break
            if self._is_auth_prompt(out):
                raise RuntimeError(
                    "Google Colab CLI is not signed in. Run 'colab usage' once in terminal to sign in."
                )
            last_err = out.strip()[-300:]
            logger.warning("Colab `new --gpu %s` failed: %s", tier, last_err)

        if not allocated_tier:
            raise RuntimeError(f"Could not allocate a Colab GPU session: {last_err}")

        with self._lock:
            self._session_active = True
            self._active_gpu_tier = allocated_tier
            self._drive_attempted = False
            self._last_activity_ts = time.monotonic()
            self._status_cache_ts = 0.0

        # Attempt headless Google Drive mount for fast weight/wheel caching
        if self.use_drive_cache and not self._drive_attempted and not self._drive_auth_blocked:
            self._drive_attempted = True
            if progress_cb:
                progress_cb(8.0, "Mounting Google Drive cache on Colab VM...")
            try:
                d_res = self._run_colab(
                    ["drivemount", "-s", self.session_name, "/content/drive"],
                    timeout=12.0,
                    extra_env={"DISPLAY": "", "WAYLAND_DISPLAY": "", "BROWSER": "/bin/true"},
                )
                d_out = _clean_ansi(d_res.stdout + "\n" + d_res.stderr)
                if d_res.returncode == 0 and "authorization needed" not in d_out.lower():
                    logger.info("Mounted Google Drive cache on Colab session %s", self.session_name)
                else:
                    self._drive_auth_blocked = True
                    logger.info(
                        "Google Drive mount needs one-time interactive auth; using fast VM-local cache instead."
                    )
            except subprocess.TimeoutExpired:
                self._drive_auth_blocked = True
                logger.info(
                    "Google Drive mount timed out (headless); skipping Drive mount for future sessions."
                )
            except Exception as exc:
                logger.warning("Drive mount skipped: %s", exc)

        return allocated_tier

    def stop_session(self) -> tuple[bool, str]:
        """Release the running Colab VM immediately so compute units stop burning."""
        with self._lock:
            was_active = self._session_active
            self._session_active = False
            self._drive_attempted = False
            self._status_cache_ts = 0.0

        if not find_colab_bin():
            return False, "colab CLI not found"
        try:
            res = self._run_colab(["stop", "-s", self.session_name], timeout=30.0)
            out = _clean_ansi(res.stdout + "\n" + res.stderr).strip()
            if res.returncode == 0:
                logger.info("Stopped Colab session '%s'", self.session_name)
                return True, f"Stopped Colab session '{self.session_name}'"
            if "not found" in out.lower() or not was_active:
                return True, "No active Colab session to stop"
            return False, out[-200:] or "Failed to stop session"
        except Exception as exc:
            return False, str(exc)

    def shutdown(self) -> None:
        """Called on server shutdown: stop watchdog and release any running Colab VM."""
        self._stop_watchdog.set()
        if self._session_active:
            self.stop_session()

    def _watchdog_loop(self) -> None:
        while not self._stop_watchdog.wait(15.0):
            should_stop = False
            with self._lock:
                if (
                    self._session_active
                    and self._active_jobs == 0
                    and self._last_activity_ts > 0.0
                    and (time.monotonic() - self._last_activity_ts) >= self.idle_timeout_sec
                ):
                    should_stop = True
            if should_stop:
                logger.info(
                    "Colab session '%s' idle for >=%ds — auto-stopping to save compute units.",
                    self.session_name,
                    self.idle_timeout_sec,
                )
                self.stop_session()

    def _upload_single_with_rewake(
        self,
        local_path: Path,
        remote_path: str,
        progress_cb: ProgressCallback | None,
        cancel_event: threading.Event | None,
    ) -> None:
        up = self._run_colab(
            ["upload", "-s", self.session_name, str(local_path), remote_path],
            timeout=180.0,
        )
        if up.returncode != 0:
            err_txt = _clean_ansi(up.stdout + "\n" + up.stderr)
            if any(k in err_txt.lower() for k in ("404", "not found", "401", "gone")):
                with self._lock:
                    self._session_active = False
                self._ensure_session_ready(
                    progress_cb=progress_cb, cancel_event=cancel_event
                )
                up = self._run_colab(
                    ["upload", "-s", self.session_name, str(local_path), remote_path],
                    timeout=180.0,
                )
            if up.returncode != 0:
                raise RuntimeError(
                    f"Colab upload failed: {_clean_ansi(up.stdout + up.stderr)[-300:]}"
                )

    def _upload_chunked(
        self,
        *,
        local_file: Path,
        remote_prefix: str,
        work_dir: Path,
        max_part_bytes: int = MAX_COLAB_PART_BYTES,
        progress_cb: ProgressCallback | None = None,
        cancel_event: threading.Event | None = None,
    ) -> list[str]:
        """Upload a file flat into /content, splitting >max_part_bytes into parts."""
        size = local_file.stat().st_size
        if size <= max_part_bytes:
            remote_path = f"{remote_prefix}{local_file.suffix}"
            self._upload_single_with_rewake(
                local_file, remote_path, progress_cb, cancel_event
            )
            return [remote_path]

        total_parts = (size + max_part_bytes - 1) // max_part_bytes
        remote_parts: list[str] = []
        with local_file.open("rb") as f:
            for idx in range(total_parts):
                if cancel_event and cancel_event.is_set():
                    raise SeparationCancelled("Separation cancelled")
                chunk = f.read(max_part_bytes)
                if not chunk:
                    break
                part_local = work_dir / f"_up_part{idx:03d}"
                part_local.write_bytes(chunk)
                remote_part = f"{remote_prefix}.part{idx:03d}"
                try:
                    if progress_cb:
                        progress_cb(
                            10.0 + (idx / total_parts) * 5.0,
                            f"Uploading audio part {idx + 1}/{total_parts}...",
                        )
                    self._upload_single_with_rewake(
                        part_local, remote_part, progress_cb, cancel_event
                    )
                    remote_parts.append(remote_part)
                finally:
                    part_local.unlink(missing_ok=True)
        return remote_parts

    def separate(
        self,
        *,
        audio_flac: Path,
        preset: str,
        work_dir: Path,
        sfx_gain: float = 1.0,
        keep_stems: bool = False,
        speech_model: str = "vocals_mel_band_roformer.ckpt",
        speech_sfx_model: str = "bandit_plus",
        loudnorm: bool = True,
        progress_cb: ProgressCallback | None = None,
        cancel_event: threading.Event | None = None,
        max_part_bytes: int = MAX_COLAB_PART_BYTES,
        native_audio: Path | None = None,
        bandit_overlap: int = 2,
    ) -> SeparationResult:
        if cancel_event and cancel_event.is_set():
            raise SeparationCancelled("Separation cancelled")

        t0 = time.monotonic()
        work_dir.mkdir(parents=True, exist_ok=True)
        run_id = uuid.uuid4().hex[:10]
        remote_dir = f"/content/ytclean_work/{run_id}"
        # Upload flat into /content (guaranteed to exist; Jupyter Contents API does not auto-mkdir parents)
        remote_prefix = f"/content/ytclean_{run_id}_input"
        remote_out_dir = f"{remote_dir}/out"

        with self._lock:
            self._active_jobs += 1
            self._last_activity_ts = time.monotonic()

        remote_parts: list[str] = []
        upload_opus: Path | None = None
        try:
            gpu_tier = self._ensure_session_ready(
                progress_cb=progress_cb, cancel_event=cancel_event
            )

            if cancel_event and cancel_event.is_set():
                raise SeparationCancelled("Separation cancelled")

            use_native = (
                native_audio is not None
                and native_audio.is_file()
                and native_audio.suffix.lower() in {".opus", ".m4a", ".ogg", ".webm", ".mp3"}
                and (not audio_flac.is_file() or native_audio.stat().st_size < audio_flac.stat().st_size)
            )
            if use_native:
                upload_file = native_audio
                assert upload_file is not None
            else:
                if progress_cb:
                    progress_cb(9.0, "Compressing audio (160k Opus) for fast upload...")
                upload_opus = work_dir / f"upload_{run_id}.opus"
                _encode_opus(audio_flac, upload_opus, bitrate="160k")
                upload_file = upload_opus

            input_ext = upload_file.suffix.lower() or ".opus"
            if progress_cb:
                mb = upload_file.stat().st_size / (1024 * 1024)
                progress_cb(10.0, f"Uploading {mb:.1f} MB audio to Colab {gpu_tier} GPU...")
            remote_parts = self._upload_chunked(
                local_file=upload_file,
                remote_prefix=remote_prefix,
                work_dir=work_dir,
                max_part_bytes=max_part_bytes,
                progress_cb=progress_cb,
                cancel_event=cancel_event,
            )

            if progress_cb:
                progress_cb(16.0, f"Running {preset} on Colab {gpu_tier} GPU...")

            if cancel_event and cancel_event.is_set():
                raise SeparationCancelled("Separation cancelled")

            colab_bin = find_colab_bin()
            assert colab_bin is not None
            env = os.environ.copy()
            local_bin = str(Path.home() / ".local" / "bin")
            if local_bin not in env.get("PATH", ""):
                env["PATH"] = f"{local_bin}:{env.get('PATH', '')}"
            env["NO_COLOR"] = "1"

            def _build_exec_cmd(r_parts: list[str]) -> list[str]:
                return [
                    colab_bin,
                    "exec",
                    "-s",
                    self.session_name,
                    "--timeout",
                    "90",
                    "-f",
                    str(REMOTE_RUNNER_SCRIPT),
                    "--env",
                    f"YTCLEAN_INPUT={r_parts[0]}",
                    "--env",
                    f"YTCLEAN_INPUT_PARTS={json.dumps(r_parts)}",
                    "--env",
                    f"YTCLEAN_INPUT_EXT={input_ext}",
                    "--env",
                    f"YTCLEAN_OUT_DIR={remote_out_dir}",
                    "--env",
                    f"YTCLEAN_PRESET={preset}",
                    "--env",
                    f"YTCLEAN_SFX_GAIN={float(sfx_gain)}",
                    "--env",
                    f"YTCLEAN_BANDIT_OVERLAP={max(1, int(bandit_overlap))}",
                    "--env",
                    f"YTCLEAN_KEEP_STEMS={'1' if keep_stems else '0'}",
                    "--env",
                    f"YTCLEAN_SPEECH_MODEL={speech_model}",
                    "--env",
                    f"YTCLEAN_SFX_MODEL={speech_sfx_model}",
                    "--env",
                    f"YTCLEAN_LOUDNORM={'1' if loudnorm else '0'}",
                    "--env",
                    f"YTCLEAN_USE_DRIVE={'1' if self.use_drive_cache else '0'}",
                ]

            cmd = _build_exec_cmd(remote_parts)

            done_meta: dict = {}
            tail_lines: list[str] = []
            rc = 1
            for attempt in range(2):
                done_meta = {}
                tail_lines = []
                proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                    env=env,
                )
                try:
                    assert proc.stdout is not None
                    for raw_line in proc.stdout:
                        if cancel_event and cancel_event.is_set():
                            proc.terminate()
                            raise SeparationCancelled("Separation cancelled")
                        line = _clean_ansi(raw_line).strip()
                        if not line or line == "YTCLEAN_HEARTBEAT":
                            continue
                        tail_lines.append(line)
                        if len(tail_lines) > 30:
                            tail_lines.pop(0)

                        if line.startswith("YTCLEAN_PROGRESS:"):
                            parts = line.split(":", 2)
                            if len(parts) == 3 and progress_cb:
                                try:
                                    progress_cb(float(parts[1]), parts[2])
                                except ValueError:
                                    pass
                        elif line.startswith("YTCLEAN_DONE:"):
                            try:
                                done_meta = json.loads(line.split("YTCLEAN_DONE:", 1)[1])
                            except json.JSONDecodeError:
                                pass
                    rc = proc.wait(timeout=30.0)
                finally:
                    if proc.poll() is None:
                        proc.kill()

                if rc == 0 and done_meta:
                    break
                if attempt == 0 and not (cancel_event and cancel_event.is_set()):
                    logger.warning(
                        "Colab exec attempt 1 failed (rc=%s); retrying once cleanly...", rc
                    )
                    err_joined = " ".join(tail_lines).lower()
                    if any(k in err_joined for k in ("not found", "404", "gone", "disconnected")):
                        with self._lock:
                            self._session_active = False
                        if progress_cb:
                            progress_cb(43.0, "Re-waking Colab GPU session for retry...")
                        gpu_tier = self._ensure_session_ready(
                            progress_cb=progress_cb, cancel_event=cancel_event
                        )
                        remote_parts = self._upload_chunked(
                            local_file=upload_file,
                            remote_prefix=remote_prefix,
                            work_dir=work_dir,
                            max_part_bytes=max_part_bytes,
                            progress_cb=progress_cb,
                            cancel_event=cancel_event,
                        )
                        cmd = _build_exec_cmd(remote_parts)
                    elif progress_cb:
                        progress_cb(44.0, "Reconnecting to Colab GPU kernel...")
                    time.sleep(2.0)

            if rc != 0 or not done_meta:
                snippet = " | ".join(tail_lines[-6:])
                raise RuntimeError(f"Colab GPU separation failed (rc={rc}): {snippet[-400:]}")

            if cancel_event and cancel_event.is_set():
                raise SeparationCancelled("Separation cancelled")

            if progress_cb:
                progress_cb(96.0, "Downloading cleaned audio from Colab GPU...")
            clean_filename = str(done_meta.get("clean_filename") or "clean.m4a")
            already_normalized = bool(done_meta.get("already_normalized", False))
            clean_path = work_dir / clean_filename
            dl_parts = list(done_meta.get("download_parts") or [])

            if dl_parts:
                with clean_path.open("wb") as out_f:
                    for idx, part_name in enumerate(dl_parts):
                        if cancel_event and cancel_event.is_set():
                            raise SeparationCancelled("Separation cancelled")
                        local_part = work_dir / f"_dl_part{idx:03d}"
                        dl = self._run_colab(
                            [
                                "download",
                                "-s",
                                self.session_name,
                                f"{remote_out_dir}/{part_name}",
                                str(local_part),
                            ],
                            timeout=180.0,
                        )
                        if dl.returncode != 0 or not local_part.is_file():
                            raise RuntimeError(
                                f"Colab chunk download failed: {_clean_ansi(dl.stdout + dl.stderr)[-300:]}"
                            )
                        out_f.write(local_part.read_bytes())
                        local_part.unlink(missing_ok=True)
            else:
                dl = self._run_colab(
                    [
                        "download",
                        "-s",
                        self.session_name,
                        f"{remote_out_dir}/{clean_filename}",
                        str(clean_path),
                    ],
                    timeout=180.0,
                )
                if dl.returncode != 0 or not clean_path.is_file():
                    raise RuntimeError(
                        f"Colab download failed: {_clean_ansi(dl.stdout + dl.stderr)[-300:]}"
                    )

            stems: dict[str, Path] = {}
            if keep_stems:
                for stem_entry in done_meta.get("stems") or []:
                    stem_file = str(stem_entry)
                    if "." not in stem_file:
                        stem_file = f"{stem_file}.flac"
                    stem_key = Path(stem_file).stem
                    local_stem = work_dir / stem_file
                    s_dl = self._run_colab(
                        [
                            "download",
                            "-s",
                            self.session_name,
                            f"{remote_out_dir}/{stem_file}",
                            str(local_stem),
                        ],
                        timeout=120.0,
                    )
                    if s_dl.returncode == 0 and local_stem.is_file():
                        stems[stem_key] = local_stem

            try:
                for rp in remote_parts:
                    self._run_colab(["rm", "-s", self.session_name, rp], timeout=15.0)
                self._run_colab(["rm", "-s", self.session_name, remote_dir], timeout=15.0)
            except Exception:
                pass

            if progress_cb:
                progress_cb(100.0, "Colab GPU separation complete")

            gpu_label = str(done_meta.get("gpu_name") or gpu_tier)
            model_used = f"{done_meta.get('model_used', preset)} ({gpu_label})"
            return SeparationResult(
                clean_audio=clean_path,
                stems=stems,
                engine_used="colab",
                model_used=model_used,
                elapsed_sec=round(
                    float(done_meta.get("elapsed_sec") or (time.monotonic() - t0)), 2
                ),
                already_normalized=already_normalized,
            )
        finally:
            if upload_opus is not None:
                upload_opus.unlink(missing_ok=True)
            with self._lock:
                self._active_jobs = max(0, self._active_jobs - 1)
                self._last_activity_ts = time.monotonic()
