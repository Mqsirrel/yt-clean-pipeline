#!/usr/bin/env python3
"""Export YouTube Netscape cookies as UTF-8 base64 for Render's YTDLP_COOKIES_B64 env var.

Usage:
  python3 scripts/export_yt_cookies.py --browser brave
  python3 scripts/export_yt_cookies.py --file /path/to/cookies.txt
"""

from __future__ import annotations

import argparse
import base64
import os
import sys
from pathlib import Path

YT_DOMAINS = ("youtube.com", "google.com", "googlevideo.com", "youtu.be")


def _find_project_python() -> str | None:
    venv_py = Path(__file__).resolve().parent.parent / ".venv" / "bin" / "python"
    return str(venv_py) if venv_py.is_file() else None


def _ensure_ytdlp_env() -> None:
    try:
        import yt_dlp  # noqa: F401
        return
    except ImportError:
        pass
    if os.environ.get("_YTCLEAN_COOKIES_REEXEC") == "1":
        return
    venv_py = _find_project_python()
    if venv_py and Path(venv_py).resolve() != Path(sys.executable).resolve():
        os.environ["_YTCLEAN_COOKIES_REEXEC"] = "1"
        os.execv(venv_py, [venv_py, str(Path(__file__).resolve()), *sys.argv[1:]])


def _read_cookie_file(path: Path) -> str:
    raw = path.read_bytes()
    text = raw.decode("utf-16") if raw.startswith((b"\xff\xfe", b"\xfe\xff")) else raw.decode("utf-8-sig")
    if "\x00" in text:
        raise ValueError(f"{path} appears to be binary (expected plain-text Netscape cookies.txt)")
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not any(ln.startswith(("# Netscape", "# HTTP Cookie File")) or len(ln.split("\t")) >= 7 for ln in lines):
        raise ValueError(f"{path} does not look like Netscape cookies.txt format")
    return "\n".join(text.splitlines()) + "\n"


def _candidate_profiles(browser: str, profile: str | None) -> list[str | None]:
    if profile:
        return [profile]
    candidates: list[str | None] = [None]
    home = Path.home()
    alt_roots: list[Path] = []
    if browser.lower() == "brave":
        alt_roots = [
            home / ".config" / "BraveSoftware" / "Brave-Origin",
            home / ".config" / "BraveSoftware" / "Brave-Browser-Beta",
            home / ".config" / "BraveSoftware" / "Brave-Browser-Nightly",
            home / ".var" / "app" / "com.brave.Browser" / "config" / "BraveSoftware" / "Brave-Browser",
            home / "snap" / "brave" / "current" / ".config" / "BraveSoftware" / "Brave-Browser",
        ]
    elif browser.lower() in ("chromium", "chrome"):
        alt_roots = [
            home / ".config" / "net.imput.helium",
            home / ".var" / "app" / "org.chromium.Chromium" / "config" / "chromium",
            home / ".var" / "app" / "com.google.Chrome" / "config" / "google-chrome",
        ]
    for root in alt_roots:
        default_dir = root / "Default"
        if (default_dir / "Cookies").is_file():
            candidates.append(str(default_dir))
        elif root.is_dir():
            for child in sorted(root.iterdir()):
                if child.is_dir() and (child / "Cookies").is_file():
                    candidates.append(str(child))
    return candidates


def _extract_from_browser(browser: str, profile: str | None = None) -> str:
    import yt_dlp.cookies  # type: ignore[import-untyped]

    jar = None
    last_exc: Exception | None = None
    for prof in _candidate_profiles(browser, profile):
        try:
            jar = yt_dlp.cookies.extract_cookies_from_browser(browser, profile=prof)
            if prof:
                print(f"Using browser profile: {prof}", file=sys.stderr)
            break
        except FileNotFoundError as exc:
            last_exc = exc
            continue
    if jar is None:
        assert last_exc is not None
        raise last_exc

    lines = ["# Netscape HTTP Cookie File"]
    kept = 0
    for cookie in jar:
        domain = (cookie.domain or "").lower()
        if not any(domain == d or domain.endswith("." + d) for d in YT_DOMAINS):
            continue
        include_subdomains = "TRUE" if domain.startswith(".") else "FALSE"
        secure = "TRUE" if cookie.secure else "FALSE"
        expires = str(int(cookie.expires or 0))
        lines.append(
            "\t".join(
                [
                    cookie.domain,
                    include_subdomains,
                    cookie.path or "/",
                    secure,
                    expires,
                    cookie.name,
                    cookie.value or "",
                ]
            )
        )
        kept += 1
    if kept == 0:
        raise RuntimeError(f"No YouTube/Google cookies found in {browser}")
    print(f"Exported {kept} YouTube/Google cookies from {browser}.", file=sys.stderr)
    return "\n".join(lines) + "\n"


def main() -> None:
    _ensure_ytdlp_env()

    parser = argparse.ArgumentParser(description="Export UTF-8 base64 YouTube cookies for Render YTDLP_COOKIES_B64.")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--file", type=Path, help="Path to an exported Netscape cookies.txt file.")
    src.add_argument("--browser", help="Extract YouTube cookies directly from browser (e.g. brave, firefox, chrome).")
    parser.add_argument("--profile", default=None, help="Optional browser profile name or directory path.")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify cookie extraction succeeds without printing the base64 secret.",
    )
    args = parser.parse_args()

    text = _read_cookie_file(args.file) if args.file else _extract_from_browser(args.browser, args.profile)
    if args.check:
        print("OK: valid UTF-8 YouTube cookies ready for YTDLP_COOKIES_B64.", file=sys.stderr)
        return
    b64 = base64.b64encode(text.encode("utf-8")).decode("ascii")
    print("Paste the line below into Render -> Environment -> YTDLP_COOKIES_B64:", file=sys.stderr)
    print(b64)


if __name__ == "__main__":
    main()
