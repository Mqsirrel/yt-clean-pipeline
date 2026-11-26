"""Tests for yt-dlp cookie validation and cloud entrypoint cookie decoding."""

from __future__ import annotations

import base64
import os
import subprocess
from pathlib import Path

from backend import downloader

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_corrupt_cookiefile_is_ignored_cleanly(tmp_path: Path, monkeypatch) -> None:
    bad_cookie = tmp_path / "bad_cookies.txt"
    bad_cookie.write_bytes(b"\xd3corrupt-binary-bytes\n")
    monkeypatch.setenv("YTDLP_COOKIES_FILE", str(bad_cookie))

    ydl_opts: dict = {}
    downloader._apply_cookie_opts(ydl_opts, cookies_browser="")
    assert "cookiefile" not in ydl_opts


def test_valid_utf8_cookiefile_is_applied(tmp_path: Path, monkeypatch) -> None:
    good_cookie = tmp_path / "cookies.txt"
    good_cookie.write_text(
        "# Netscape HTTP Cookie File\n.youtube.com\tTRUE\t/\tTRUE\t2000000000\tPREF\tfoo=bar\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("YTDLP_COOKIES_FILE", str(good_cookie))

    ydl_opts: dict = {}
    downloader._apply_cookie_opts(ydl_opts, cookies_browser="")
    assert ydl_opts["cookiefile"] == str(good_cookie)


def test_entrypoint_rejects_corrupt_b64_and_accepts_valid_cookies(tmp_path: Path) -> None:
    """Verify the cookie decoding block in entrypoint-cloud.sh handles invalid and valid inputs."""
    script = (REPO_ROOT / "scripts" / "entrypoint-cloud.sh").read_text(encoding="utf-8")
    out_path = tmp_path / "yt_cookies.txt"
    py_block = (
        script.split("python3 - <<'PY'\n", 1)[1]
        .split("\nPY\n", 1)[0]
        .replace("/tmp/yt_cookies.txt", str(out_path))
    )
    for bad_val in ("0d3_not_base64!!", base64.b64encode(b"\xd3\xffbinary").decode(), "hello world"):
        out_path.unlink(missing_ok=True)
        env = dict(os.environ, YTDLP_COOKIES_B64=bad_val)
        res = subprocess.run(["python3", "-c", py_block], env=env, capture_output=True, text=True)
        assert res.returncode == 0
        assert not out_path.exists(), f"Should reject bad YTDLP_COOKIES_B64={bad_val!r}"

    valid_netscape = "# Netscape HTTP Cookie File\n.youtube.com\tTRUE\t/\tTRUE\t2000000000\tSID\tabc\n"
    for good_val in (
        base64.b64encode(valid_netscape.encode("utf-8")).decode(),
        base64.b64encode(valid_netscape.encode("utf-16")).decode(),
        valid_netscape,
    ):
        out_path.unlink(missing_ok=True)
        env = dict(os.environ, YTDLP_COOKIES_B64=good_val)
        res = subprocess.run(["python3", "-c", py_block], env=env, capture_output=True, text=True)
        assert res.returncode == 0
        assert out_path.read_text(encoding="utf-8").startswith("# Netscape")


def test_extract_youtube_video_id_and_oembed_probe(monkeypatch) -> None:
    assert downloader._extract_youtube_video_id("https://youtu.be/Nu8wLR4QqSE") == "Nu8wLR4QqSE"
    assert downloader._extract_youtube_video_id("https://www.youtube.com/watch?v=Nu8wLR4QqSE&t=5") == "Nu8wLR4QqSE"
    assert downloader._extract_youtube_video_id("https://youtube.com/shorts/abc123") == "abc123"
    assert downloader._extract_youtube_video_id("https://www.youtube.com/playlist?list=PL123") is None

    class FakeResp:
        def __init__(self, status_code: int, json_data=None, text: str = ""):
            self.status_code = status_code
            self._json = json_data
            self.text = text

        def json(self):
            return self._json

    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def get(self, url, **kwargs):
            if "oembed" in url:
                return FakeResp(
                    200,
                    {
                        "title": "Crazy Computer Science Concepts",
                        "author_name": "Lattice",
                        "thumbnail_url": "https://i.ytimg.com/vi/Nu8wLR4QqSE/hqdefault.jpg",
                    },
                )
            return FakeResp(200, text='{"lengthSeconds":"468"}')

    monkeypatch.setattr(downloader.httpx, "Client", FakeClient)
    monkeypatch.setattr(downloader, "CLOUD_MODE", True)

    entries = downloader._probe_urls_sync("https://youtu.be/Nu8wLR4QqSE")
    assert len(entries) == 1
    assert entries[0].video_id == "Nu8wLR4QqSE"
    assert entries[0].title == "Crazy Computer Science Concepts"
    assert entries[0].channel == "Lattice"
    assert entries[0].duration_sec == 468.0


def test_download_video_single_pass_and_cloud_error_details(tmp_path: Path, monkeypatch) -> None:
    import sys
    import types

    calls: list[dict] = []

    class FakeYDL:
        def __init__(self, opts):
            calls.append(opts)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def extract_info(self, url, download=False):
            assert download is True
            out = tmp_path / "Nu8wLR4QqSE_720p.mp4"
            out.write_bytes(b"mp4")
            return {
                "id": "Nu8wLR4QqSE",
                "title": "Test Title",
                "uploader": "Test Chan",
                "duration": 100.0,
                "requested_downloads": [{"filepath": str(out)}],
            }

    fake_yt_dlp = types.ModuleType("yt_dlp")
    fake_yt_dlp.YoutubeDL = FakeYDL
    monkeypatch.setitem(sys.modules, "yt_dlp", fake_yt_dlp)
    monkeypatch.setenv("YTDLP_PROXY", "http://127.0.0.1:8888")

    progress_events: list[tuple[float, str]] = []
    res = downloader._download_video_sync(
        url="https://youtu.be/Nu8wLR4QqSE",
        video_id="",
        resolution="720p",
        cache_dir=tmp_path,
        progress_cb=lambda p, d: progress_events.append((p, d)),
    )
    assert len(calls) == 1
    assert calls[0]["proxy"] == "http://127.0.0.1:8888"
    assert res.video_id == "Nu8wLR4QqSE"
    assert any("Resolving video streams" in d for _, d in progress_events)
