"""FastAPI application: REST API, SSE job stream, Range media streaming, and PWA static host."""

from __future__ import annotations

import asyncio
import io
import json
import mimetypes
import os
import re
import shutil
import socket
import subprocess
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from urllib.parse import quote

import qrcode
from fastapi import (
    Depends,
    FastAPI,
    File,
    Form,
    HTTPException,
    Request,
    Response,
    UploadFile,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel

from backend import downloader, media
from backend.auth import PIN_COOKIE_NAME, is_request_authorized, verify_pin
from backend.config import (
    CLOUD_MODE,
    DB_PATH,
    FRONTEND_DIST,
    SETTINGS_PATH,
    SPEECH_ONLY_MODELS,
    SPEECH_SFX_MODELS,
    WORK_DIR,
    SettingsManager,
)
from backend.db import JobStore
from backend.separators.base import PRESETS
from backend.worker import PipelineWorker

APP_PORT = int(os.environ.get("PORT", "8765"))


def detect_lan_ip() -> str:
    """Detect local LAN IPv4 address without sending network traffic."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("1.1.1.1", 80))
            ip = s.getsockname()[0]
            if ip and not ip.startswith("127."):
                return ip
    except OSError:
        pass
    return "127.0.0.1"


def detect_tailscale_url(port: int = APP_PORT) -> str:
    """Detect active Tailscale HTTPS/HTTP hostname if tailscale CLI is present."""
    ts_bin = shutil.which("tailscale")
    if not ts_bin:
        return ""
    try:
        out = subprocess.check_output(
            [ts_bin, "status", "--json"],
            stderr=subprocess.DEVNULL,
            timeout=1.5,
            text=True,
        )
        data = json.loads(out)
        self_node = data.get("Self") or {}
        dns_name = str(self_node.get("DNSName") or "").rstrip(".")
        if dns_name:
            return f"http://{dns_name}:{port}"
        ips = self_node.get("TailscaleIPs") or []
        if ips:
            return f"http://{ips[0]}:{port}"
    except Exception:
        pass
    return ""


class ProbeRequest(BaseModel):
    raw_text: str


class JobItemInput(BaseModel):
    url: str
    video_id: str = ""
    title: str = ""
    channel: str = ""
    duration_sec: float = 0.0
    thumbnail_url: str = ""


class CreateJobsRequest(BaseModel):
    raw_text: str = ""
    items: list[JobItemInput] = []
    preset: str | None = None
    engine: str | None = None
    resolution: str | None = None


class RerunRequest(BaseModel):
    preset: str
    engine: str | None = None


class UnlockRequest(BaseModel):
    pin: str


class SettingsPatch(BaseModel):
    output_dir: str | None = None
    default_preset: str | None = None
    default_engine: str | None = None
    default_resolution: str | None = None
    loudnorm: bool | None = None
    keep_source_cache: bool | None = None
    keep_stems: bool | None = None
    cookies_browser: str | None = None
    sfx_gain: float | None = None
    pin_code: str | None = None
    colab_gpu_tier: str | None = None
    colab_idle_timeout_min: int | None = None
    colab_use_drive_cache: bool | None = None
    colab_session_name: str | None = None
    modal_app_name: str | None = None
    hf_token: str | None = None
    hf_sam_model: str | None = None
    hf_roformer_model: str | None = None
    public_url: str | None = None
    speech_sfx_model: str | None = None
    speech_only_model: str | None = None


def _stream_file_range(file_path: Path, request: Request, media_type: str) -> Response:
    """Serve a file with HTTP 206 Partial Content support for smooth mobile/browser seeking."""
    if not file_path.is_file():
        raise HTTPException(status_code=404, detail="Media file not found")

    file_size = file_path.stat().st_size
    range_header = request.headers.get("range")

    if not range_header:
        return FileResponse(
            file_path,
            media_type=media_type,
            headers={"Accept-Ranges": "bytes", "Content-Length": str(file_size)},
        )

    m = re.match(r"bytes=(\d*)-(\d*)", range_header.strip())
    if not m:
        raise HTTPException(status_code=416, detail="Invalid Range header")

    start_s, end_s = m.group(1), m.group(2)
    if start_s == "" and end_s == "":
        raise HTTPException(status_code=416, detail="Invalid Range bounds")

    if start_s == "":
        suffix_len = int(end_s)
        start = max(0, file_size - suffix_len)
        end = file_size - 1
    else:
        start = int(start_s)
        end = int(end_s) if end_s else file_size - 1

    if start >= file_size or end < start:
        raise HTTPException(
            status_code=416,
            headers={"Content-Range": f"bytes */{file_size}"},
            detail="Requested range not satisfiable",
        )
    end = min(end, file_size - 1)
    content_length = end - start + 1

    def _iter_chunks():
        chunk_size = 256 * 1024
        with file_path.open("rb") as f:
            f.seek(start)
            remaining = content_length
            while remaining > 0:
                data = f.read(min(chunk_size, remaining))
                if not data:
                    break
                remaining -= len(data)
                yield data

    headers = {
        "Content-Range": f"bytes {start}-{end}/{file_size}",
        "Accept-Ranges": "bytes",
        "Content-Length": str(content_length),
    }
    return StreamingResponse(
        _iter_chunks(),
        status_code=206,
        media_type=media_type,
        headers=headers,
    )


def create_app(
    *,
    db_path: Path = DB_PATH,
    settings_path: Path = SETTINGS_PATH,
    frontend_dist: Path = FRONTEND_DIST,
) -> FastAPI:
    settings_mgr = SettingsManager(settings_path)
    store = JobStore(db_path)
    worker = PipelineWorker(store, settings_mgr)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        await store.init_db()
        yield
        await worker.shutdown()

    app = FastAPI(title="YT Clean Pipeline", lifespan=lifespan)
    app.state.settings_mgr = settings_mgr
    app.state.store = store
    app.state.worker = worker

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def require_auth(request: Request) -> None:
        if not is_request_authorized(request, settings_mgr):
            raise HTTPException(status_code=401, detail="PIN required")

    @app.get("/api/health")
    async def health(request: Request) -> dict[str, Any]:
        s = settings_mgr.get()
        lan_ip = detect_lan_ip()
        ts_url = await asyncio.to_thread(detect_tailscale_url, APP_PORT)
        connect_url = s.public_url.strip() or f"http://{lan_ip}:{APP_PORT}"
        colab_st = await asyncio.to_thread(worker.colab_sep.check_status, False)
        return {
            "status": "ok",
            "lan_ip": lan_ip,
            "port": APP_PORT,
            "connect_url": connect_url,
            "tailscale_url": ts_url,
            "colab_installed": colab_st.installed,
            "colab_ready": colab_st.authenticated,
            "colab_session_running": colab_st.session_running,
            "colab_gpu_tier": colab_st.gpu_tier,
            "colab_email": colab_st.email,
            "colab_usage_summary": colab_st.usage_summary,
            "colab_message": colab_st.message,
            "colab_idle_timeout_min": s.colab_idle_timeout_min,
            "pin_required": bool(s.pin_code.strip()),
            "auth_ok": is_request_authorized(request, settings_mgr),
            "cloud_mode": CLOUD_MODE,
            "ytdl_cookies_loaded": bool(downloader._valid_cookie_file()),
            "presets": [
                {
                    "id": p.id,
                    "label": p.label,
                    "short_label": p.short_label,
                    "description": p.description,
                }
                for p in PRESETS.values()
            ],
            "speech_sfx_models": SPEECH_SFX_MODELS,
            "speech_only_models": SPEECH_ONLY_MODELS,
        }

    @app.post("/api/auth/unlock")
    async def unlock(body: UnlockRequest, response: Response) -> dict[str, Any]:
        expected = settings_mgr.get().pin_code.strip()
        if not verify_pin(body.pin, expected):
            raise HTTPException(status_code=401, detail="Incorrect PIN")
        resp = JSONResponse({"ok": True})
        resp.set_cookie(
            key=PIN_COOKIE_NAME,
            value=expected,
            httponly=True,
            samesite="lax",
            max_age=60 * 60 * 24 * 30,
        )
        return resp  # type: ignore[return-value]

    @app.get("/api/qr", dependencies=[Depends(require_auth)])
    async def qr_code() -> Response:
        s = settings_mgr.get()
        lan_ip = detect_lan_ip()
        target_url = s.public_url.strip() or f"http://{lan_ip}:{APP_PORT}"
        img = qrcode.make(target_url, box_size=8, border=2)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return Response(content=buf.getvalue(), media_type="image/png")

    @app.post("/api/probe", dependencies=[Depends(require_auth)])
    async def probe(body: ProbeRequest) -> dict[str, Any]:
        s = settings_mgr.get()
        try:
            entries = await downloader.probe_urls(
                body.raw_text, cookies_browser=s.cookies_browser
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

        return {
            "items": [
                {
                    "url": e.url,
                    "video_id": e.video_id,
                    "title": e.title,
                    "channel": e.channel,
                    "duration_sec": e.duration_sec,
                    "thumbnail_url": e.thumbnail_url,
                    "is_live": e.is_live,
                    "playlist_title": e.playlist_title,
                }
                for e in entries
            ]
        }

    @app.post("/api/jobs", dependencies=[Depends(require_auth)])
    async def create_jobs(body: CreateJobsRequest) -> dict[str, Any]:
        s = settings_mgr.get()
        preset = body.preset or s.default_preset
        engine = body.engine or s.default_engine
        resolution = body.resolution or s.default_resolution

        if preset not in PRESETS:
            raise HTTPException(status_code=400, detail=f"Invalid preset: {preset}")

        items = list(body.items)
        if not items and body.raw_text.strip():
            urls = downloader.extract_urls(body.raw_text)
            if not urls:
                raise HTTPException(
                    status_code=400, detail="No valid YouTube or video URLs found."
                )
            for u in urls:
                items.append(JobItemInput(url=u, title=u))

        if not items:
            raise HTTPException(status_code=400, detail="No URLs or items provided.")

        created: list[dict[str, Any]] = []
        for item in items:
            job = await store.create_job(
                source_type="youtube",
                url=item.url,
                video_id=item.video_id,
                title=item.title or item.url,
                channel=item.channel,
                thumbnail_url=item.thumbnail_url,
                duration_sec=item.duration_sec,
                preset=preset,
                engine_requested=engine,
                resolution=resolution,
                status="queued",
                stage_detail="Queued",
            )
            worker.events.publish({"type": "job_update", "job": job})
            worker.enqueue(job["id"])
            created.append(job)

        return {"jobs": created}

    @app.post("/api/jobs/upload", dependencies=[Depends(require_auth)])
    async def upload_job(
        file: UploadFile = File(...),
        preset: str = Form("speech_sfx"),
        engine: str = Form("auto"),
        resolution: str = Form("1080p"),
    ) -> dict[str, Any]:
        if preset not in PRESETS:
            raise HTTPException(status_code=400, detail=f"Invalid preset: {preset}")

        orig_name = file.filename or "uploaded_video.mp4"
        suffix = Path(orig_name).suffix or ".mp4"
        title = Path(orig_name).stem or "Uploaded Video"

        job = await store.create_job(
            source_type="upload",
            url="",
            video_id="",
            title=title,
            preset=preset,
            engine_requested=engine,
            resolution=resolution,
            status="queued",
            stage_detail="Saving upload...",
        )
        upload_dir = WORK_DIR / job["id"]
        upload_dir.mkdir(parents=True, exist_ok=True)
        dest = upload_dir / f"uploaded{suffix}"

        with dest.open("wb") as f:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                f.write(chunk)

        updated = await store.update_job(
            job["id"],
            source_video_path=str(dest),
            stage_detail="Queued",
        )
        worker.events.publish({"type": "job_update", "job": updated})
        worker.enqueue(job["id"])
        return {"job": updated}

    @app.get("/api/jobs", dependencies=[Depends(require_auth)])
    async def list_jobs() -> dict[str, Any]:
        return {"jobs": await store.list_jobs()}

    @app.get("/api/events", dependencies=[Depends(require_auth)])
    async def sse_events(request: Request) -> StreamingResponse:
        q = worker.events.subscribe()

        async def _gen():
            try:
                yield "event: connected\ndata: {}\n\n"
                while True:
                    if await request.is_disconnected():
                        break
                    try:
                        evt = await asyncio.wait_for(q.get(), timeout=15.0)
                        yield f"event: {evt['type']}\ndata: {json.dumps(evt)}\n\n"
                    except asyncio.TimeoutError:
                        yield ": ping\n\n"
            finally:
                worker.events.unsubscribe(q)

        return StreamingResponse(
            _gen(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.post("/api/jobs/{job_id}/cancel", dependencies=[Depends(require_auth)])
    async def cancel_job(job_id: str) -> dict[str, Any]:
        job = await worker.cancel_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        return {"job": job}

    @app.post("/api/jobs/{job_id}/retry", dependencies=[Depends(require_auth)])
    async def retry_job(job_id: str) -> dict[str, Any]:
        job = await worker.retry_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        return {"job": job}

    @app.post("/api/jobs/{job_id}/rerun", dependencies=[Depends(require_auth)])
    async def rerun_job(job_id: str, body: RerunRequest) -> dict[str, Any]:
        try:
            job = await worker.rerun_job(job_id, body.preset, body.engine)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        return {"job": job}

    @app.delete("/api/jobs/{job_id}", dependencies=[Depends(require_auth)])
    async def delete_job(job_id: str) -> dict[str, Any]:
        job = await store.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        await worker.cancel_job(job_id)
        shutil.rmtree(WORK_DIR / job_id, ignore_errors=True)
        await store.delete_job(job_id)
        worker.events.publish({"type": "job_deleted", "id": job_id})
        return {"ok": True}

    @app.post("/api/jobs/{job_id}/open-folder", dependencies=[Depends(require_auth)])
    async def open_folder(job_id: str) -> dict[str, Any]:
        job = await store.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        out_path = Path(job.get("output_path") or settings_mgr.get().output_dir)
        target_dir = out_path.parent if out_path.is_file() else Path(settings_mgr.get().output_dir)
        if not target_dir.exists():
            raise HTTPException(status_code=404, detail="Output folder does not exist")
        if shutil.which("xdg-open"):
            subprocess.Popen(
                ["xdg-open", str(target_dir)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        return {"ok": True, "path": str(target_dir)}

    @app.get("/api/jobs/{job_id}/media/{kind}", dependencies=[Depends(require_auth)])
    async def stream_media(job_id: str, kind: str, request: Request) -> Response:
        job = await store.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")

        mapping = {
            "output": job.get("output_path"),
            "original": job.get("source_video_path"),
            "clean_audio": job.get("clean_audio_path"),
            "original_audio": job.get("source_audio_path"),
        }
        if kind not in mapping:
            raise HTTPException(status_code=400, detail=f"Invalid media kind: {kind}")
        raw_path = mapping[kind]
        if not raw_path:
            raise HTTPException(status_code=404, detail="Media not available")
        file_path = Path(raw_path)
        guessed, _ = mimetypes.guess_type(str(file_path))
        if file_path.suffix == ".m4a":
            guessed = "audio/mp4"
        elif file_path.suffix == ".mkv":
            guessed = "video/x-matroska"
        return _stream_file_range(
            file_path, request, guessed or "application/octet-stream"
        )

    @app.get("/api/jobs/{job_id}/download", dependencies=[Depends(require_auth)])
    async def download_output(job_id: str) -> Response:
        job = await store.get_job(job_id)
        if not job or not job.get("output_path"):
            raise HTTPException(status_code=404, detail="Output file not ready")
        out_path = Path(job["output_path"])
        if not out_path.is_file():
            raise HTTPException(status_code=404, detail="Output file missing on disk")
        safe_ascii = media.sanitize_filename(out_path.stem) + out_path.suffix
        encoded = quote(out_path.name)
        headers = {
            "Content-Disposition": f"attachment; filename=\"{safe_ascii}\"; filename*=UTF-8''{encoded}"
        }
        return FileResponse(out_path, headers=headers)

    @app.get("/api/settings", dependencies=[Depends(require_auth)])
    async def get_settings() -> dict[str, Any]:
        return settings_mgr.get().model_dump()

    @app.patch("/api/settings", dependencies=[Depends(require_auth)])
    async def patch_settings(patch: SettingsPatch) -> dict[str, Any]:
        updated = settings_mgr.update(patch.model_dump(exclude_none=True))
        worker.refresh_remote_clients()
        return updated.model_dump()

    @app.post("/api/settings/test-colab", dependencies=[Depends(require_auth)])
    async def test_colab() -> dict[str, Any]:
        worker.refresh_remote_clients()
        st = await asyncio.to_thread(worker.colab_sep.check_status, True)
        return {
            "colab_installed": st.installed,
            "colab_ready": st.authenticated,
            "colab_session_running": st.session_running,
            "colab_gpu_tier": st.gpu_tier,
            "colab_email": st.email,
            "colab_usage_summary": st.usage_summary,
            "colab_message": st.message,
        }

    @app.post("/api/settings/colab-stop", dependencies=[Depends(require_auth)])
    async def stop_colab() -> dict[str, Any]:
        ok, msg = await asyncio.to_thread(worker.colab_sep.stop_session)
        return {"ok": ok, "message": msg}

    @app.post("/api/settings/test-hf", dependencies=[Depends(require_auth)])
    async def test_hf() -> dict[str, Any]:
        worker.refresh_remote_clients()
        ok, msg = await asyncio.to_thread(worker.hf_sep.check_status, True)
        return {"hf_ready": ok, "hf_message": msg}

    @app.post("/api/settings/test-modal", dependencies=[Depends(require_auth)])
    async def test_modal() -> dict[str, Any]:
        worker.refresh_modal_client()
        ok, msg = await asyncio.to_thread(worker.modal_client.check_status, True, True)
        return {"modal_ready": ok, "modal_message": msg}

    # Serve compiled PWA frontend when present
    @app.get("/{full_path:path}")
    async def serve_spa(full_path: str) -> Response:
        if full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="API route not found")
        if not frontend_dist.is_dir():
            return JSONResponse(
                {
                    "message": "Frontend not built yet. Run `cd frontend && npm run build`."
                },
                status_code=503,
            )

        rel = full_path.lstrip("/") or "index.html"
        target = (frontend_dist / rel).resolve()
        if str(target).startswith(str(frontend_dist.resolve())) and target.is_file():
            media_type = None
            if target.name == "manifest.webmanifest":
                media_type = "application/manifest+json"
            elif target.name == "sw.js":
                media_type = "application/javascript"
            return FileResponse(target, media_type=media_type)

        index_file = frontend_dist / "index.html"
        if index_file.is_file():
            return FileResponse(index_file)
        raise HTTPException(status_code=404, detail="index.html not found")

    return app


app = create_app()
