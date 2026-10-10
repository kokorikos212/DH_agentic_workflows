"""Shared offline fixtures for the media-pipeline test suite."""

import importlib.util
import os
import sys
from pathlib import Path

import pytest

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_DH_SRC = _PROJECT_ROOT / "engines" / "Digital_Humanities"
_YT_SRC = _PROJECT_ROOT / "engines" / "yt-media-pipeline"

# Bind the vendored engine roots so `core.*` and `src.*` resolve to
# yt-media-pipeline / Digital_Humanities respectively, and name this
# repository as the data owner before anything reads the config. This mirrors
# `bind_engine_paths()` in src/paths.py, which cannot be imported here — it
# lives in the package this file is about to claim the name `src` for.
# pytest prepends the repo root to sys.path AFTER conftest loads, so relying
# on sys.path order alone is unreliable — the Digital_Humanities `src`
# package is therefore claimed explicitly under its real name here (the app's
# own backend package is only ever imported as `talos_src`, so there is no
# collision).
os.environ.setdefault("TALOS_PROJECT_ROOT", str(_PROJECT_ROOT))
for _p in (_DH_SRC, _YT_SRC):
    _s = str(_p)
    if _s not in sys.path:
        sys.path.insert(0, _s)

if "src" not in sys.modules:
    _spec = importlib.util.spec_from_file_location(
        "src", _DH_SRC / "src" / "__init__.py",
        submodule_search_locations=[str(_DH_SRC / "src")],
    )
    _src = importlib.util.module_from_spec(_spec)
    sys.modules["src"] = _src
    _spec.loader.exec_module(_src)

from core.audio import AudioDownloader


class FakeYDL:
    """Minimal yt_dlp.YoutubeDL stand-in for offline download tests."""

    PLAYLIST = {
        "title": "Test Playlist",
        "id": "PLtest123",
        "uploader": "Playlist Channel",
        "entries": [
            {"url": "https://example.com/v1", "id": "vid1"},
            {"url": "https://example.com/v2", "id": "vid2"},
        ],
    }
    VIDEO_INFO = {
        "title": "Test Song",
        "uploader": "Test Artist",
        "view_count": 1000,
        "duration": 200,
        "upload_date": "20260101",
    }
    FAIL_URL = "https://example.com/fail"

    def __init__(self, opts):
        self.opts = opts

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def extract_info(self, url, download=False):
        if url == self.FAIL_URL:
            raise RuntimeError("video unavailable")
        if not download:
            return self.PLAYLIST
        return dict(self.VIDEO_INFO, url=url)

    def prepare_filename(self, info):
        # download_video checks that the postprocessed file exists on disk.
        fmt = self.opts.get("merge_output_format")
        if fmt is None:
            postprocessors = self.opts.get("postprocessors") or [{}]
            fmt = postprocessors[0].get("preferredcodec") or "mp3"
        base = (self.opts["outtmpl"]
                .replace("%(title)s", info["title"])
                .replace("%(ext)s", fmt))
        path = Path(base)
        path.write_bytes(b"dummy media file")
        return str(path)


@pytest.fixture
def fake_ytdl(monkeypatch):
    import yt_dlp
    monkeypatch.setattr(yt_dlp, "YoutubeDL", FakeYDL)
    # Keep persistence tests decoupled from mutagen ID3 behaviour.
    monkeypatch.setattr(AudioDownloader, "tag_metadata",
                        staticmethod(lambda *args, **kwargs: None))
