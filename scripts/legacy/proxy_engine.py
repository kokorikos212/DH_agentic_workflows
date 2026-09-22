"""Auth-enabled proxy rotation and proxy-aware media fetching.

Ported from the legacy `data-gathering/policlass.py` ProxyRotator, hardened:
validation requests now carry a timeout, the broken api-key constant is gone,
and likes/dislikes fetching is delegated to the unified API engine.
"""

from __future__ import annotations

from itertools import cycle
import logging
from pathlib import Path
from typing import Optional

import requests

from core.utils import find_node_runtime

#: yt-dlp JS-runtime opts resolved once at import (see core.audio): without
#: a JS runtime YouTube extraction falls back to slower clients / SABR 403s.
_JS_RUNTIMES = None
_node_bin = find_node_runtime()
if _node_bin:
    _JS_RUNTIMES = {"node": {"path": _node_bin}}


class ProxyRotator:
    """Cycles through a pool of authenticated proxies, validating each."""

    def __init__(self, proxies: list[str], max_attempts: int = 10,
                 validation_url: str = "http://www.example.com",
                 timeout: int = 10):
        self.proxies = cycle(proxies)
        self.max_attempts = max_attempts
        self.validation_url = validation_url
        self.timeout = timeout
        self.logger = logging.getLogger(__name__)

    @staticmethod
    def extract_ip_port(proxy_string: str) -> tuple[str, str, str]:
        """Parse 'ip:port:username:password' into (ip_port, user, password)."""
        parts = proxy_string.split(":")
        if len(parts) != 4:
            raise ValueError(
                "Invalid proxy string format; expected 'ip:port:user:pass'."
            )
        return ":".join(parts[:2]), parts[2], parts[3]

    @staticmethod
    def add_proxy_auth(ip_port: str, username: str, password: str) -> dict:
        """Build a requests-style proxy dict with credentials."""
        return {
            "http": f"http://{username}:{password}@{ip_port}",
            "https": f"https://{username}:{password}@{ip_port}",
        }

    def _is_proxy_valid(self, proxy: str | dict) -> bool:
        if isinstance(proxy, dict):
            proxies_dict = proxy
        else:
            proxies_dict = {"http": f"http://{proxy}", "https": f"https://{proxy}"}
        try:
            response = requests.get(self.validation_url, proxies=proxies_dict,
                                    timeout=self.timeout)
            response.raise_for_status()
            return True
        except requests.RequestException as e:
            self.logger.debug("Proxy validation failed: %s", e)
            return False

    def get_next_proxy(self) -> dict:
        """Return the next working authenticated proxy dict.

        Raises
        ------
        ValueError
            If no valid proxy is found within `max_attempts` cycles.
        """
        attempts = 0
        while attempts < self.max_attempts:
            proxy_string = next(self.proxies)
            ip_port, username, password = self.extract_ip_port(proxy_string)
            proxy_with_auth = self.add_proxy_auth(ip_port, username, password)
            if self._is_proxy_valid(proxy_with_auth):
                return proxy_with_auth
            attempts += 1
        raise ValueError(
            f"Unable to find a valid proxy after {self.max_attempts} attempts."
        )


def load_proxies_from_file(path: Path | str) -> list[str]:
    """Load proxy strings from a file (one per line; # comments and blanks skipped)."""
    path = Path(path)
    proxies = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                proxies.append(line)
    return proxies


class ProxyYouTubeFetcher:
    """Fetches video/playlist metadata through rotating proxies using yt-dlp."""

    def __init__(self, proxy_rotator: Optional[ProxyRotator] = None,
                 api_client=None):
        self.proxy_rotator = proxy_rotator
        self.api_client = api_client
        self.logger = logging.getLogger(__name__)

    def _proxies(self) -> Optional[dict]:
        return self.proxy_rotator.get_next_proxy() if self.proxy_rotator else None

    def _proxy_url(self) -> Optional[str]:
        """Return a single proxy URL from the rotator (if configured)."""
        proxies = self._proxies()
        if not proxies:
            return None
        return proxies.get("http") or proxies.get("https")

    def fetch_video_data(self, url: str) -> Optional[dict]:
        """Fetch metadata for a single video URL via yt-dlp (proxy-aware).

        Returns a dict with title, author, views, length, likes, dislikes,
        publish_date, link — or None on failure.
        """
        import yt_dlp  # lazy import

        opts = {"quiet": True, "no_warnings": True}
        if _JS_RUNTIMES:
            opts["js_runtimes"] = _JS_RUNTIMES
        proxy_url = self._proxy_url()
        if proxy_url:
            opts["proxy"] = proxy_url
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                info = ydl.extract_info(url, download=False)
            likes, dislikes = self.get_likes_dislikes(url)
            upload_date = info.get("upload_date") or ""
            return {
                "title": info.get("title") or "unknown",
                "author": (info.get("uploader") or info.get("artist")
                           or info.get("channel") or "unknown"),
                "views": int(info.get("view_count") or 0),
                "length": int(info.get("duration") or 0),
                "likes": likes,
                "dislikes": dislikes,
                "publish_date": (
                    f"{upload_date[:4]}-{upload_date[4:6]}-{upload_date[6:]}"
                    if len(upload_date) == 8 else upload_date
                ),
                "link": url,
            }
        except Exception as e:  # noqa: BLE001 — yt-dlp raises DownloadError & friends
            self.logger.error("Failed to fetch video data for %s: %s",
                              url, e, exc_info=True)
            return None

    def get_likes_dislikes(self, url: str) -> tuple[Optional[int], Optional[int]]:
        """Likes/dislikes via the unified API engine.

        The YouTube Data API no longer serves dislikeCount; it is returned as
        None with a logged note when unavailable.
        """
        from core.utils import get_yt_id

        video_id = get_yt_id(url)
        if not video_id:
            self.logger.warning("Could not extract video ID from %s", url)
            return None, None

        if self.api_client is None:
            self.logger.warning("No API client configured; likes unavailable.")
            return None, None

        stats = self.api_client.get_video_stats(video_id)
        if not isinstance(stats, dict) or "error" in stats:
            self.logger.warning("Likes unavailable for %s: %s", url,
                                stats if stats else "no data")
            return None, None

        statistics = stats.get("statistics", {})
        likes = statistics.get("likeCount")
        dislikes = statistics.get("dislikeCount")
        if dislikes is None:
            self.logger.info("dislikeCount is no longer served by the API.")
        return (
            int(likes) if likes is not None else None,
            int(dislikes) if dislikes is not None else None,
        )

    def fetch_playlist(self, url: str) -> Optional[dict]:
        """Fetch playlist metadata (title + flat entries) via yt-dlp."""
        import yt_dlp  # lazy import

        opts = {"quiet": True, "no_warnings": True, "extract_flat": True}
        if _JS_RUNTIMES:
            opts["js_runtimes"] = _JS_RUNTIMES
        proxy_url = self._proxy_url()
        if proxy_url:
            opts["proxy"] = proxy_url
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                return ydl.extract_info(url, download=False)
        except Exception as e:  # noqa: BLE001
            self.logger.error("Failed to fetch playlist %s: %s",
                              url, e, exc_info=True)
            return None
