"""Async SQLite store for pipeline jobs."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import aiosqlite

ACTIVE_STATUSES = ("probing", "downloading", "extracting", "separating", "remuxing")


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


class JobStore:
    """Thread-safe async SQLite persistence for YT Clean Pipeline jobs."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

    async def init_db(self) -> None:
        """Create schema, indices, and mark interrupted jobs from prior runs."""
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute("PRAGMA journal_mode=WAL;")
            await db.execute(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY,
                    source_type TEXT NOT NULL,
                    url TEXT NOT NULL DEFAULT '',
                    video_id TEXT NOT NULL DEFAULT '',
                    title TEXT NOT NULL DEFAULT '',
                    channel TEXT NOT NULL DEFAULT '',
                    thumbnail_url TEXT NOT NULL DEFAULT '',
                    duration_sec REAL NOT NULL DEFAULT 0.0,
                    preset TEXT NOT NULL,
                    engine_requested TEXT NOT NULL,
                    engine_used TEXT NOT NULL DEFAULT '',
                    resolution TEXT NOT NULL,
                    status TEXT NOT NULL,
                    stage_detail TEXT NOT NULL DEFAULT '',
                    progress REAL NOT NULL DEFAULT 0.0,
                    error_message TEXT NOT NULL DEFAULT '',
                    source_video_path TEXT NOT NULL DEFAULT '',
                    source_audio_path TEXT NOT NULL DEFAULT '',
                    clean_audio_path TEXT NOT NULL DEFAULT '',
                    output_path TEXT NOT NULL DEFAULT '',
                    stems_dir TEXT NOT NULL DEFAULT '',
                    model_used TEXT NOT NULL DEFAULT '',
                    processing_sec REAL NOT NULL DEFAULT 0.0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    completed_at TEXT NOT NULL DEFAULT ''
                );
                """
            )
            await db.execute(
                "CREATE INDEX IF NOT EXISTS idx_jobs_video_id ON jobs(video_id);"
            )
            await db.execute(
                "CREATE INDEX IF NOT EXISTS idx_jobs_created_at ON jobs(created_at DESC);"
            )
            # Recover gracefully if the server restarted mid-job
            placeholders = ",".join("?" for _ in ACTIVE_STATUSES)
            await db.execute(
                f"""
                UPDATE jobs
                SET status = 'error',
                    stage_detail = 'Interrupted',
                    error_message = 'Interrupted by server restart — click Retry',
                    updated_at = ?
                WHERE status IN ({placeholders})
                """,
                (_utcnow(), *ACTIVE_STATUSES),
            )
            await db.commit()

    async def create_job(
        self,
        *,
        source_type: str,
        url: str = "",
        video_id: str = "",
        title: str = "",
        channel: str = "",
        thumbnail_url: str = "",
        duration_sec: float = 0.0,
        preset: str = "speech_sfx",
        engine_requested: str = "auto",
        resolution: str = "1080p",
        status: str = "queued",
        stage_detail: str = "Queued",
        source_video_path: str = "",
    ) -> dict[str, Any]:
        """Insert a new job row and return its dict representation."""
        now = _utcnow()
        job_id = str(uuid.uuid4())
        row = {
            "id": job_id,
            "source_type": source_type,
            "url": url,
            "video_id": video_id,
            "title": title or url or "Untitled",
            "channel": channel,
            "thumbnail_url": thumbnail_url,
            "duration_sec": float(duration_sec or 0.0),
            "preset": preset,
            "engine_requested": engine_requested,
            "engine_used": "",
            "resolution": resolution,
            "status": status,
            "stage_detail": stage_detail,
            "progress": 0.0,
            "error_message": "",
            "source_video_path": source_video_path,
            "source_audio_path": "",
            "clean_audio_path": "",
            "output_path": "",
            "stems_dir": "",
            "model_used": "",
            "processing_sec": 0.0,
            "created_at": now,
            "updated_at": now,
            "completed_at": "",
        }
        cols = ", ".join(row.keys())
        placeholders = ", ".join("?" for _ in row)
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                f"INSERT INTO jobs ({cols}) VALUES ({placeholders})",
                tuple(row.values()),
            )
            await db.commit()
        return row

    async def update_job(self, job_id: str, **fields: Any) -> dict[str, Any] | None:
        """Update specific columns of a job and return the updated row."""
        if not fields:
            return await self.get_job(job_id)
        fields["updated_at"] = _utcnow()
        assignments = ", ".join(f"{k} = ?" for k in fields)
        values = [*fields.values(), job_id]
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                f"UPDATE jobs SET {assignments} WHERE id = ?",
                tuple(values),
            )
            await db.commit()
        return await self.get_job(job_id)

    async def get_job(self, job_id: str) -> dict[str, Any] | None:
        """Fetch a single job by ID."""
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            async with db.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)) as cur:
                row = await cur.fetchone()
                return dict(row) if row is not None else None

    async def list_jobs(self, limit: int = 100) -> list[dict[str, Any]]:
        """List recent jobs ordered newest first."""
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            async with db.execute(
                "SELECT * FROM jobs ORDER BY created_at DESC LIMIT ?", (limit,)
            ) as cur:
                rows = await cur.fetchall()
                return [dict(r) for r in rows]

    async def delete_job(self, job_id: str) -> bool:
        """Delete a job row by ID."""
        async with aiosqlite.connect(self.db_path) as db:
            cur = await db.execute("DELETE FROM jobs WHERE id = ?", (job_id,))
            await db.commit()
            return cur.rowcount > 0

    async def find_cached_source(
        self, video_id: str, resolution: str
    ) -> dict[str, Any] | None:
        """Find a previously downloaded source video/audio for the same video_id and resolution."""
        if not video_id:
            return None
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            async with db.execute(
                """
                SELECT * FROM jobs
                WHERE video_id = ? AND resolution = ? AND source_video_path != ''
                ORDER BY updated_at DESC
                LIMIT 5
                """,
                (video_id, resolution),
            ) as cur:
                rows = await cur.fetchall()
                for row in rows:
                    data = dict(row)
                    if Path(data["source_video_path"]).is_file():
                        return data
        return None
