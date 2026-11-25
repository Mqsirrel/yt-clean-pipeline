"""API, PIN auth, QR, settings, job queue, and Range streaming tests."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from backend.main import create_app


def test_health_qr_settings_and_auth(tmp_path: Path) -> None:
    dist_dir = tmp_path / "dist"
    dist_dir.mkdir()
    (dist_dir / "index.html").write_text("<html><body>YT Clean</body></html>", encoding="utf-8")

    app = create_app(
        db_path=tmp_path / "jobs.db",
        settings_path=tmp_path / "settings.json",
        frontend_dist=dist_dir,
    )

    with TestClient(app) as client:
        h = client.get("/api/health")
        assert h.status_code == 200
        data = h.json()
        assert data["status"] == "ok"
        assert data["pin_required"] is False

        qr = client.get("/api/qr")
        assert qr.status_code == 200
        assert qr.content.startswith(b"\x89PNG")

        # Update settings + enable PIN
        p = client.patch("/api/settings", json={"pin_code": "1234", "loudnorm": False})
        assert p.status_code == 200
        assert p.json()["loudnorm"] is False

        # Requests without PIN should now be rejected
        unauth = client.get("/api/jobs")
        assert unauth.status_code == 401

        # Unlock sets cookie
        ul = client.post("/api/auth/unlock", json={"pin": "1234"})
        assert ul.status_code == 200
        assert client.get("/api/jobs").status_code == 200

        # Clear PIN and verify media Range 206 support
        client.patch("/api/settings", json={"pin_code": ""})
        sample_file = tmp_path / "video.mp4"
        sample_file.write_bytes(b"0123456789" * 300)  # 3000 bytes

        # Insert job directly via store to test Range + cancel/delete
        import asyncio

        job = asyncio.run(
            app.state.store.create_job(
                source_type="upload",
                title="Range Test",
                preset="speech_sfx",
                engine_requested="local",
                resolution="1080p",
                status="done",
            )
        )
        asyncio.run(app.state.store.update_job(job["id"], output_path=str(sample_file)))

        r = client.get(
            f"/api/jobs/{job['id']}/media/output",
            headers={"Range": "bytes=0-1023"},
        )
        assert r.status_code == 206
        assert r.headers["Content-Range"] == "bytes 0-1023/3000"
        assert len(r.content) == 1024

        dl = client.get(f"/api/jobs/{job['id']}/download")
        assert dl.status_code == 200
        assert "attachment" in dl.headers["Content-Disposition"]

        d = client.delete(f"/api/jobs/{job['id']}")
        assert d.status_code == 200
        assert client.get("/api/jobs").json()["jobs"] == []
