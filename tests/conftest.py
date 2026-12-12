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
# A developer's .env may select the bge-m3/Granite persona-memory collection;
# app.py exports TALOS_RAG_* from it with setdefault.  Pin the offline suite
# to MiniLM before any test imports app, so the suite neither depends on that
# file nor downloads a 2 GB multilingual checkpoint.  MiniLM's cosine floor is
# lower than bge-m3's cross-lingual floor, so pin 0.30 as well.
os.environ["TALOS_RAG_COLLECTION"] = "persona_memory"
os.environ["TALOS_RAG_EMBEDDING_MODEL"] = (
    "sentence-transformers/all-MiniLM-L6-v2")
os.environ["TALOS_RAG_MIN_SCORE"] = "0.30"
# The network-diffusion tuning sets TALOS_RAG_TOP_K=2 in a developer .env;
# pin the shipped default here too, so RagSettings tests see code defaults.
os.environ["TALOS_RAG_TOP_K"] = "4"
# Prompt/display language is auto by default.  Pin it so a developer .env
# that selects el for a cutoff root cannot flip every English fixture; the
# Greek-specific tests set it explicitly.
os.environ["TALOS_PROMPT_LANGUAGE"] = "auto"
# English stylometry must stay offline and deterministic in the suite.  The
# stanza tests inject a fake pipeline explicitly; everything else uses the
# zero-dependency fallback rather than downloading/loading an English model.
os.environ["TALOS_STANZA_ENABLED"] = "0"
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


@pytest.fixture(scope="session", autouse=True)
def isolated_user_data(tmp_path_factory):
    """Keep every test's user data out of the repository checkout.

    Registration, key settings and project sandboxes all resolve through
    ``config.project_root`` (and ``src.auth.USERS_DIR`` for accounts).
    Pointing both at a session temporary directory means a test run cannot
    create or modify ``data/users`` in the checkout, whether or not an
    individual test remembers to clean up after itself.

    ``TALOS_LOGS_DIR`` is redirected for the same reason: every FastAPI
    startup that a TestClient context enters creates a per-boot telemetry run,
    and the offline suite must not leave a dozen ``run_*`` folders in the
    checkout's ``logs/``.
    """
    from src import auth as dh_auth
    from src.config import config as dh_config

    root = tmp_path_factory.mktemp("talos-data")
    previous_root = dh_config.project_root
    previous_users = dh_auth.USERS_DIR
    previous_logs = os.environ.get("TALOS_LOGS_DIR")
    dh_config.project_root = root
    dh_auth.USERS_DIR = root / "data" / "users"
    os.environ["TALOS_LOGS_DIR"] = str(root / "logs")
    try:
        yield root
    finally:
        dh_config.project_root = previous_root
        dh_auth.USERS_DIR = previous_users
        if previous_logs is None:
            os.environ.pop("TALOS_LOGS_DIR", None)
        else:
            os.environ["TALOS_LOGS_DIR"] = previous_logs


class FakeYDL:
    """Minimal yt_dlp.YoutubeDL stand-in for offline download tests."""

    PLAYLIST = {
        "_type": "playlist",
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
        # The container yt-dlp downloads, before postprocessing rewrites it.
        "ext": "webm",
        "uploader": "Test Artist",
        "view_count": 1000,
        "duration": 200,
        "upload_date": "20260101",
    }
    FAIL_URL = "https://example.com/fail"
    #: A playlist-ONLY url. Real yt-dlp expands these even with
    #: `noplaylist: True`, because that flag only applies when the URL also
    #: names a video (`extractor/common.py::_yes_playlist` returns early when
    #: there is no video id), and it then hands back the *playlist* dict with
    #: every entry already downloaded.
    PLAYLIST_URL = "https://example.com/playlist-as-video"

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
        if url == self.PLAYLIST_URL:
            return self.PLAYLIST
        info = dict(self.VIDEO_INFO, url=url)
        self._simulate_postprocess(info)
        return info

    def _simulate_postprocess(self, info):
        """Leave on disk what a real run leaves.

        The stream lands as ``<outtmpl>``; the postprocessor then rewrites the
        container — ffmpeg's ``replace_extension()``, which swaps only the
        *source* extension, so a title ending in ".wmv" becomes
        "<title>.wmv.mp3" — and yt-dlp records the result in
        ``info['filepath']`` while deleting the source file.
        """
        source = Path(self.opts["outtmpl"]
                      .replace("%(title)s", info["title"])
                      .replace("%(ext)s", info["ext"]))
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_bytes(b"dummy media stream")

        postprocessors = self.opts.get("postprocessors") or [{}]
        codec = (postprocessors[0].get("preferredcodec")
                 or self.opts.get("merge_output_format"))
        if not codec:
            info["filepath"] = str(source)
            return
        final = source.with_suffix(f".{codec}")
        final.write_bytes(b"dummy media file")
        source.unlink()
        info["filepath"] = str(final)

    def prepare_filename(self, info):
        """Render the output template the way yt-dlp does.

        An absent field renders as the literal "NA" — which is what a
        playlist result does to ``%(ext)s`` (a playlist has no container), and
        what made the single-video path check look for
        "<playlist title>.NA".
        """
        return (self.opts["outtmpl"]
                .replace("%(title)s", info["title"])
                .replace("%(ext)s", info.get("ext") or "NA"))


@pytest.fixture
def fake_ytdl(monkeypatch):
    import yt_dlp
    monkeypatch.setattr(yt_dlp, "YoutubeDL", FakeYDL)
    # Keep persistence tests decoupled from mutagen ID3 behaviour.
    monkeypatch.setattr(AudioDownloader, "tag_metadata",
                        staticmethod(lambda *args, **kwargs: None))
