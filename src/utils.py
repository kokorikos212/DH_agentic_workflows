"""Shared URL and parsing utilities."""

from __future__ import annotations

from contextlib import suppress
from urllib.parse import urlparse, parse_qs


def find_node_runtime() -> str | None:
    """Locate the best Node binary for yt-dlp's JS runtime.

    yt-dlp 2026.x needs a JS runtime for YouTube's web client; without one
    it falls back to slower android/web_safari players (extra round-trips
    and SABR 403s on some formats) — and its Node provider requires
    Node >= 22. Node is usually nvm-managed and only on PATH inside
    interactive shells, so gather PATH + nvm candidates and pick the one
    with the highest reported version.
    """
    import re
    import shutil
    import subprocess
    from pathlib import Path

    candidates: list[str] = []
    found = shutil.which("node")
    if found:
        candidates.append(found)
    nvm_versions = Path.home() / ".nvm" / "versions" / "node"
    if nvm_versions.is_dir():
        candidates.extend(str(p) for p in nvm_versions.glob("*/bin/node"))

    def _version_of(path: str) -> tuple:
        try:
            out = subprocess.run(
                [path, "--version"], capture_output=True, text=True,
                timeout=10,
            ).stdout.strip()
            return tuple(int(x) for x in re.findall(r"\d+", out)) or (0,)
        except Exception:  # noqa: BLE001 — unreadable binary: rank last
            return (0,)

    return max(candidates, key=_version_of) if candidates else None


def get_youtube_video_link(video_id: str) -> str:
    """Build a YouTube watch URL from a video ID."""
    return f"https://www.youtube.com/watch?v={video_id}"


def get_youtube_playlist_link(playlist_id: str) -> str:
    """Build a YouTube playlist URL from a playlist ID."""
    return f"https://www.youtube.com/playlist?list={playlist_id}"


def get_yt_id(url: str, ignore_playlist: bool = False) -> str | None:
    """Extract a video or playlist ID from a YouTube URL.

    Handles youtu.be short links and youtube.com / music.youtube.com URLs in
    the /watch, /watch/, /embed/, /v/ forms. When `ignore_playlist` is False
    and the URL carries a `list` parameter, the PLAYLIST id is returned.

    Ported from the legacy `Extract_data_url.get_yt_id`.
    """
    query = urlparse(url)
    if query.hostname == "youtu.be":
        return query.path[1:] or None
    if query.hostname in {"www.youtube.com", "youtube.com", "music.youtube.com"}:
        if not ignore_playlist:
            with suppress(KeyError):
                return parse_qs(query.query)["list"][0]
        if query.path == "/watch":
            with suppress(KeyError):
                return parse_qs(query.query)["v"][0]
        if query.path.startswith("/watch/"):
            return query.path.split("/")[2]
        if query.path.startswith("/embed/"):
            return query.path.split("/")[2]
        if query.path.startswith("/v/"):
            return query.path.split("/")[2]
    return None
