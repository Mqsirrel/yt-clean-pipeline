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
