"""yt-dlp wrapper for probing and downloading YouTube videos and playlists."""

from __future__ import annotations

import asyncio
import logging
import os
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable
from urllib.parse import parse_qs, urlparse

import httpx

from backend.config import CLOUD_MODE

logger = logging.getLogger(__name__)

URL_RE = re.compile(r"https?://[^\s<>\"']+", re.IGNORECASE)
_YT_HOSTS = {"youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com", "youtu.be"}


class DownloadCancelled(Exception):
    """Raised when a download is cancelled by the user."""


@dataclass
class ProbeEntry:
    url: str
    video_id: str
    title: str
    channel: str
    duration_sec: float
    thumbnail_url: str
    is_live: bool = False
    playlist_title: str = ""


@dataclass
class DownloadedMedia:
    video_path: Path
    video_id: str
    title: str
    channel: str
    duration_sec: float
    thumbnail_url: str


def extract_urls(raw_text: str) -> list[str]:
    """Extract unique HTTP(S) URLs from pasted text while preserving order."""
    seen: set[str] = set()
    urls: list[str] = []
    for match in URL_RE.findall(raw_text or ""):
        cleaned = match.rstrip(".,);]")
        if cleaned not in seen:
            seen.add(cleaned)
            urls.append(cleaned)
    return urls


def _format_selector(resolution: str) -> str:
    if resolution == "best":
        return "bestvideo+bestaudio/best"
    if resolution == "720p":
        return (
            "bestvideo[height<=720][ext=mp4]+bestaudio[ext=m4a]/"
            "bestvideo[height<=720]+bestaudio/best[height<=720]/best"
        )
    if resolution == "audio_only":
        return "bestaudio/best"
    # Default: 1080p
    return (
        "bestvideo[height<=1080][ext=mp4]+bestaudio[ext=m4a]/"
        "bestvideo[height<=1080]+bestaudio/best[height<=1080]/best"
    )


def _best_thumbnail(info: dict) -> str:
    if info.get("thumbnail"):
        return str(info["thumbnail"])
    thumbs = info.get("thumbnails") or []
    if thumbs:
        return str(thumbs[-1].get("url", ""))
    vid = info.get("id")
    if vid:
        return f"https://i.ytimg.com/vi/{vid}/hqdefault.jpg"
    return ""


def _valid_cookie_file() -> str | None:
    """Return YTDLP_COOKIES_FILE only when it exists and is readable non-empty UTF-8 text."""
    cookies_file = os.environ.get("YTDLP_COOKIES_FILE", "").strip()
    if not cookies_file:
        return None
    path = Path(cookies_file)
    if not path.is_file():
        return None
    try:
        content = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        logger.warning("Ignoring invalid/non-UTF-8 YTDLP_COOKIES_FILE %s: %s", cookies_file, exc)
        return None
    if not content.strip():
        return None
    return cookies_file


def _apply_cookie_opts(ydl_opts: dict, cookies_browser: str) -> None:
    if cookies_browser:
        ydl_opts["cookiesfrombrowser"] = (cookies_browser,)
        return
    cookies_file = _valid_cookie_file()
    if cookies_file:
        ydl_opts["cookiefile"] = cookies_file


def _friendly_yt_error(exc: Exception) -> str:
    msg = str(exc)
    lower = msg.lower()
    cookie_tag = f"cookies_file={'active' if _valid_cookie_file() else 'none'}"
    short_raw = msg.strip().splitlines()[-1][:480] if msg.strip() else ""
    if (
        "sign in to confirm you" in lower
        or "not a bot" in lower
        or "cookies" in lower
        or "age" in lower
        or "login required" in lower
        or "failed to extract any player response" in lower
    ):
        if CLOUD_MODE:
            return (
                f"YouTube blocked player extraction from the cloud IP or requested sign-in ({cookie_tag}). "
                "Run `python3 scripts/export_yt_cookies.py --browser brave`, paste into Render -> Environment -> YTDLP_COOKIES_B64, then Retry."
                + (f" [{short_raw}]" if short_raw else "")
            )
        return (
            "YouTube requested verification/sign-in. "
            "Open Settings and select your Browser Cookies (e.g. Firefox or Chrome), then click Retry."
        )
    if "private video" in lower or "video unavailable" in lower:
        return "This video is private or unavailable."
    return msg


def _extract_youtube_video_id(url: str) -> str | None:
    """Return bare YouTube video ID for single-video URLs (None for playlists or other sites)."""
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    if host not in _YT_HOSTS:
        return None
    qs = parse_qs(parsed.query)
    if "list" in qs:
        return None
    if host == "youtu.be":
        vid = parsed.path.strip("/").split("/")[0]
        return vid or None
    if parsed.path == "/watch":
        vids = qs.get("v") or []
        return vids[0] if vids else None
    for prefix in ("/shorts/", "/embed/", "/live/"):
        if parsed.path.startswith(prefix):
            vid = parsed.path[len(prefix) :].strip("/").split("/")[0]
            return vid or None
    return None


def _probe_youtube_oembed(url: str, video_id: str) -> ProbeEntry | None:
    """Fast <1.5s YouTube metadata lookup via oEmbed (avoids heavy Deno JS work on 0.1 vCPU)."""
    watch_url = f"https://www.youtube.com/watch?v={video_id}"
    try:
        with httpx.Client(timeout=8.0, follow_redirects=True) as client:
            resp = client.get(
                "https://www.youtube.com/oembed",
                params={"url": watch_url, "format": "json"},
            )
            if resp.status_code != 200:
                return None
            data = resp.json()
            duration_sec = 0.0
            try:
                html_resp = client.get(
                    watch_url,
                    headers={"Accept-Language": "en-US,en;q=0.9"},
                    timeout=3.5,
                )
                if html_resp.status_code == 200:
                    m = re.search(r'"lengthSeconds":"(\d+)"', html_resp.text)
                    if m:
                        duration_sec = float(m.group(1))
            except Exception:
                pass
            return ProbeEntry(
                url=watch_url,
                video_id=video_id,
                title=str(data.get("title") or url),
                channel=str(data.get("author_name") or ""),
                duration_sec=duration_sec,
                thumbnail_url=str(
                    data.get("thumbnail_url")
                    or f"https://i.ytimg.com/vi/{video_id}/hqdefault.jpg"
                ),
            )
    except Exception as exc:
        logger.debug("YouTube oEmbed probe skipped for %s: %s", video_id, exc)
        return None


def _probe_urls_sync(raw_text: str, cookies_browser: str = "") -> list[ProbeEntry]:
    urls = extract_urls(raw_text)
    if not urls:
        raise ValueError("No valid YouTube or video URLs found.")

    ydl_opts: dict = {
        "quiet": True,
        "no_warnings": True,
        "extract_flat": "in_playlist",
        "skip_download": True,
        "ignoreerrors": False,
    }
    _apply_cookie_opts(ydl_opts, cookies_browser)

    results: list[ProbeEntry] = []
    remaining_urls: list[str] = []
    if CLOUD_MODE and not cookies_browser:
        for url in urls:
            vid = _extract_youtube_video_id(url)
            if vid:
                entry = _probe_youtube_oembed(url, vid)
                if entry is not None:
                    results.append(entry)
                    continue
            remaining_urls.append(url)
    else:
        remaining_urls = urls

    if not remaining_urls:
        return results

    import yt_dlp

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        for url in remaining_urls:
            try:
                info = ydl.extract_info(url, download=False)
            except Exception as exc:
                raise RuntimeError(_friendly_yt_error(exc)) from exc
            if not info:
                continue
            if info.get("_type") == "playlist" or "entries" in info:
                pl_title = str(info.get("title") or "Playlist")
                for entry in info.get("entries") or []:
                    if not entry:
                        continue
                    vid = str(entry.get("id") or "")
                    entry_url = str(
                        entry.get("webpage_url")
                        or entry.get("url")
                        or (f"https://www.youtube.com/watch?v={vid}" if vid else url)
                    )
                    if entry_url and not entry_url.startswith("http") and vid:
                        entry_url = f"https://www.youtube.com/watch?v={vid}"
                    results.append(
                        ProbeEntry(
                            url=entry_url,
                            video_id=vid,
                            title=str(entry.get("title") or entry_url),
                            channel=str(
                                entry.get("uploader") or entry.get("channel") or ""
                            ),
                            duration_sec=float(entry.get("duration") or 0.0),
                            thumbnail_url=_best_thumbnail(entry),
                            is_live=bool(entry.get("is_live") or entry.get("live_status") == "is_live"),
                            playlist_title=pl_title,
                        )
                    )
            else:
                vid = str(info.get("id") or "")
                results.append(
                    ProbeEntry(
                        url=str(info.get("webpage_url") or url),
                        video_id=vid,
                        title=str(info.get("title") or url),
                        channel=str(info.get("uploader") or info.get("channel") or ""),
                        duration_sec=float(info.get("duration") or 0.0),
                        thumbnail_url=_best_thumbnail(info),
                        is_live=bool(info.get("is_live") or info.get("live_status") == "is_live"),
                    )
                )
    return results


async def probe_urls(raw_text: str, cookies_browser: str = "") -> list[ProbeEntry]:
    """Probe single URL, batch of URLs, or playlists without downloading media."""
    return await asyncio.to_thread(_probe_urls_sync, raw_text, cookies_browser)


def _find_cached_file(cache_dir: Path, video_id: str, resolution: str) -> Path | None:
    if not video_id:
        return None
    prefix = f"{video_id}_{resolution}."
    for candidate in sorted(cache_dir.glob(f"{video_id}_{resolution}.*")):
        if candidate.is_file() and not candidate.name.endswith((".part", ".ytdl", ".temp")):
            if candidate.name.startswith(prefix):
                return candidate
    return None


def _download_video_sync(
    *,
    url: str,
    video_id: str,
    resolution: str,
    cache_dir: Path,
    cookies_browser: str = "",
    progress_cb: Callable[[float, str], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> DownloadedMedia:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cached = _find_cached_file(cache_dir, video_id, resolution)
    if cached is not None:
        if progress_cb:
            progress_cb(100.0, "Using cached source video")
        return DownloadedMedia(
            video_path=cached,
            video_id=video_id,
            title="",
            channel="",
            duration_sec=0.0,
            thumbnail_url="",
        )

    def _check_cancel() -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise DownloadCancelled("Download cancelled")

    def _hook(d: dict) -> None:
        _check_cancel()
        status = d.get("status")
        if status == "downloading" and progress_cb:
            total = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
            downloaded = d.get("downloaded_bytes") or 0
            pct = (downloaded / total * 100.0) if total > 0 else 0.0
            speed = d.get("_speed_str") or ""
            eta = d.get("_eta_str") or ""
            detail = f"Downloading {pct:.0f}%"
            if speed.strip():
                detail += f" ({speed.strip()}"
                if eta.strip():
                    detail += f", ETA {eta.strip()}"
                detail += ")"
            progress_cb(min(99.0, pct), detail)
        elif status == "finished" and progress_cb:
            progress_cb(99.0, "Merging video & audio streams...")

    safe_id = re.sub(r"[^a-zA-Z0-9_-]", "_", video_id or _extract_youtube_video_id(url) or "video")
    if not video_id and safe_id != "video":
        cached_pre = _find_cached_file(cache_dir, safe_id, resolution)
        if cached_pre is not None:
            if progress_cb:
                progress_cb(100.0, "Using cached source video")
            return DownloadedMedia(
                video_path=cached_pre,
                video_id=safe_id,
                title="",
                channel="",
                duration_sec=0.0,
                thumbnail_url="",
            )

    outtmpl = str(cache_dir / f"{safe_id}_{resolution}.%(ext)s")

    _check_cancel()
    import yt_dlp

    def _reject_live(info: dict, *, incomplete: bool = False) -> None:
        if info.get("is_live") or info.get("live_status") == "is_live":
            raise RuntimeError("Active livestreams are not supported.")

    ydl_opts: dict = {
        "format": _format_selector(resolution),
        "outtmpl": outtmpl,
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "progress_hooks": [_hook],
        "match_filter": _reject_live,
        "concurrent_fragment_downloads": 4,
        "retries": 3,
        "fragment_retries": 3,
        "socket_timeout": 20,
        "writesubtitles": False,
        "embedsubtitles": False,
        "postprocessors": [],
    }
    if resolution != "audio_only":
        ydl_opts["merge_output_format"] = "mp4/mkv"
    proxy = os.environ.get("YTDLP_PROXY", "").strip()
    if proxy:
        ydl_opts["proxy"] = proxy
    if CLOUD_MODE:
        try:
            from yt_dlp.networking.impersonate import ImpersonateTarget

            ydl_opts["impersonate"] = ImpersonateTarget("chrome")
        except Exception:
            pass
    _apply_cookie_opts(ydl_opts, cookies_browser)

    try:
        if progress_cb:
            progress_cb(3.0, "Resolving video streams...")
        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(url, download=True)
        except Exception as primary_exc:
            if not CLOUD_MODE or isinstance(primary_exc, DownloadCancelled):
                raise
            lower_err = str(primary_exc).lower()
            if not (
                "failed to extract any player response" in lower_err
                or "the page needs to be reloaded" in lower_err
                or "requested format is not available" in lower_err
                or "sign in" in lower_err
                or "not a bot" in lower_err
            ):
                raise
            logger.warning("Primary cloud download attempt failed (%s); retrying with android_vr client", primary_exc)
            if progress_cb:
                progress_cb(5.0, "Retrying mobile stream extraction...")
            fallback_opts = {k: v for k, v in ydl_opts.items() if k not in ("cookiefile", "cookiesfrombrowser", "impersonate")}
            fallback_opts["extractor_args"] = {"youtube": {"player_client": ["android_vr"]}}
            try:
                with yt_dlp.YoutubeDL(fallback_opts) as ydl:
                    info = ydl.extract_info(url, download=True)
            except Exception as fallback_exc:
                raise RuntimeError(f"{primary_exc} | android_vr fallback: {fallback_exc}") from fallback_exc

        _check_cancel()
        if not info:
            raise RuntimeError("Could not retrieve video metadata.")

        real_id = re.sub(r"[^a-zA-Z0-9_-]", "_", str(info.get("id") or safe_id))
        filepath = None
        requested = info.get("requested_downloads") or []
        if requested and requested[0].get("filepath"):
            filepath = Path(requested[0]["filepath"])
        if filepath is None or not filepath.is_file():
            filepath = _find_cached_file(cache_dir, real_id, resolution)
        if filepath is None or not filepath.is_file():
            filepath = _find_cached_file(cache_dir, safe_id, resolution)
        if filepath is None or not filepath.is_file():
            raise RuntimeError("yt-dlp finished but output file was not found.")

        return DownloadedMedia(
            video_path=filepath,
            video_id=real_id,
            title=str(info.get("title") or ""),
            channel=str(info.get("uploader") or info.get("channel") or ""),
            duration_sec=float(info.get("duration") or 0.0),
            thumbnail_url=_best_thumbnail(info),
        )
    except DownloadCancelled:
        raise
    except Exception as exc:
        raise RuntimeError(_friendly_yt_error(exc)) from exc


async def download_video(
    *,
    url: str,
    video_id: str,
    resolution: str,
    cache_dir: Path,
    cookies_browser: str = "",
    progress_cb: Callable[[float, str], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> DownloadedMedia:
    """Download YouTube media asynchronously via yt-dlp."""
    return await asyncio.to_thread(
        _download_video_sync,
        url=url,
        video_id=video_id,
        resolution=resolution,
        cache_dir=cache_dir,
        cookies_browser=cookies_browser,
        progress_cb=progress_cb,
        cancel_event=cancel_event,
    )
