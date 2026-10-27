"""Discovery must surface top-level YouTube failures instead of empty lists.

These are offline guardrails; ``scripts/e2e_live_collection.py`` also drives a
real HTTP 429 through yt-dlp against a local server so the failure path is
exercised end to end.
"""

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402 — binds engine roots + loads talos_src
from talos_src.core.collections import youtube  # noqa: E402


def test_flat_discovery_does_not_swallow_top_level_errors():
    assert youtube.ydl_options()["ignoreerrors"] is False


def test_search_album_candidates_records_a_rate_limit_warning(monkeypatch):
    def rate_limited(query, max_results):
        raise RuntimeError("HTTP Error 429: Too Many Requests")

    monkeypatch.setattr(youtube, "search_playlists", rate_limited)

    result = youtube.search_album_candidates("Maurice Ravel",
                                             max_candidates=2, max_enumerate=0)

    assert result["candidates"] == []
    assert len(result["warnings"]) == len(youtube.ALBUM_QUERIES)
    assert all("429" in warning for warning in result["warnings"])


def test_playlist_info_propagates_a_top_level_failure(monkeypatch):
    class FailingYDL:
        def __init__(self, opts):
            self.opts = opts

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def extract_info(self, url, download=False):
            raise RuntimeError("HTTP Error 429: Too Many Requests")

    import yt_dlp
    monkeypatch.setattr(yt_dlp, "YoutubeDL", FailingYDL)

    with pytest.raises(RuntimeError, match="429"):
        youtube.playlist_info("https://www.youtube.com/playlist?list=PLx")
