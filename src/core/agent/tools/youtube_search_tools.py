"""Keyless YouTube search and playlist inspection for the agent.

Searching YouTube normally means the Data API and its quota; the collection
engine uses yt-dlp's flat extraction instead (see
``talos_src.core.collections.youtube``), so these tools work with no extra
key. Flat extraction returns metadata only; nothing is downloaded here.
"""

from __future__ import annotations

import json
from typing import Any, Dict, Literal

from pydantic import BaseModel, Field

from ...collections.youtube import playlist_info, search_playlists, search_videos
from ..base_tool import BaseAgentTool


def _json(payload: Dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


class YouTubeSearchInput(BaseModel):
    query: str = Field(description="Search query, e.g. 'Ravel complete works'")
    kind: Literal["playlist", "video"] = Field(
        default="playlist",
        description="playlist (album-length playlists) or video (individual uploads)")
    max_results: int = Field(default=10, description="1–20 results (default 10)")


class YouTubeSearchTool(BaseAgentTool):
    name = "youtube_search"
    description = (
        "Search YouTube without an API key. kind='playlist' returns "
        "album-length playlists (the download candidates); kind='video' "
        "returns individual uploads. Each result has title, URL, channel and "
        "duration where available. Use youtube_playlist_info to inspect a "
        "playlist's tracks and total duration before planning a download.")
    args_schema = YouTubeSearchInput

    def run(self, user: str, project: str, query: str,
            kind: str = "playlist", max_results: int = 10) -> str:
        limit = max(1, min(int(max_results), 20))
        try:
            results = (search_videos(query.strip(), limit) if kind == "video"
                       else search_playlists(query.strip(), limit))
            return _json({"ok": True, "query": query, "kind": kind,
                          "results": results})
        except Exception as exc:
            return f"Error: youtube_search failed: {exc}"


class YouTubePlaylistInfoInput(BaseModel):
    url: str = Field(description="Playlist URL (youtube.com/playlist?list=…)")
    max_items: int = Field(default=40, description="Max tracks to return (1–100)")


class YouTubePlaylistInfoTool(BaseAgentTool):
    name = "youtube_playlist_info"
    description = (
        "Inspect a YouTube playlist without downloading: title, channel, "
        "track count, total duration and the first tracks with their "
        "durations. Use this to judge an album before including it in a "
        "collection plan.")
    args_schema = YouTubePlaylistInfoInput

    def run(self, user: str, project: str, url: str,
            max_items: int = 40) -> str:
        try:
            return _json(playlist_info(url.strip(),
                                       max_items=max(1, min(int(max_items), 100))))
        except Exception as exc:
            return f"Error: youtube_playlist_info failed: {exc}"
