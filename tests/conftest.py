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
# Pin the shipped cross-encoder ceiling too: a developer .env may tune it
# for CPU latency (e.g. 96); the default-settings test expects the code
# default of 128 before the .env is exported by app.py.
os.environ.setdefault("TALOS_RAG_RERANK_MAX_LENGTH", "128")
# Prompt/display language is auto by default.  Pin it so a developer .env
# that selects el for a cutoff root cannot flip every English fixture; the
# Greek-specific tests set it explicitly.
os.environ["TALOS_PROMPT_LANGUAGE"] = "auto"
# English stylometry must stay offline and deterministic in the suite.  The
# stanza tests inject a fake pipeline explicitly; everything else uses the
# zero-dependency fallback rather than downloading/loading an English model.
os.environ["TALOS_STANZA_ENABLED"] = "0"
# Background embedding prewarm is on by default in production; keep the
# offline suite from starting a model load when a test enters app startup.
os.environ["TALOS_PREWARM_EMBEDDINGS"] = "0"
# A workstation .env configured for the public deployment sets
# TALOS_PUBLIC_MODE=true; app.py exports it with setdefault.  Pin the suite
# to local mode before app import so legacy fixtures keep using the test
# dependency override and do not inherit the deployment's auth/CORS posture.
# Public-mode tests opt in explicitly with monkeypatch.setenv or a subprocess
# environment.
os.environ["TALOS_PUBLIC_MODE"] = "false"
os.environ.pop("TALOS_ALLOW_REGISTRATION", None)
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
    previous_jobs = os.environ.get("TALOS_SYNTHESIS_JOBS_DIR")
    dh_config.project_root = root
    dh_auth.USERS_DIR = root / "data" / "users"
    os.environ["TALOS_LOGS_DIR"] = str(root / "logs")
    os.environ["TALOS_SYNTHESIS_JOBS_DIR"] = str(root / "synthesis_jobs")
    try:
        yield root
    finally:
        dh_config.project_root = previous_root
        dh_auth.USERS_DIR = previous_users
        if previous_logs is None:
            os.environ.pop("TALOS_LOGS_DIR", None)
        else:
            os.environ["TALOS_LOGS_DIR"] = previous_logs
        if previous_jobs is None:
            os.environ.pop("TALOS_SYNTHESIS_JOBS_DIR", None)
        else:
            os.environ["TALOS_SYNTHESIS_JOBS_DIR"] = previous_jobs


@pytest.fixture
def wait_for_synthesis():
    """Poll an async synthesis job until it reaches a terminal state."""
    import time

    def wait(client, job_id, timeout=10.0, user_id=""):
        from urllib.parse import quote

        path = f"/api/synthesis-status/{job_id}"
        if user_id:
            path += f"?user_id={quote(str(user_id))}"
        deadline = time.monotonic() + timeout
        last = None
        while time.monotonic() < deadline:
            response = client.get(path)
            assert response.status_code == 200, response.text
            last = response.json()
            if last.get("status") in {"completed", "failed"}:
                return last
            time.sleep(0.02)
        raise AssertionError(f"synthesis job {job_id} did not finish: {last}")

    return wait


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


# ── Legacy HTTP auth compatibility for pre-token fixtures ───────────────────
# Tests written before the public-split session tokens call the FastAPI routes
# with the historical ``user_id`` payload/query field instead of a Bearer
# header. Only those existing test modules get the legacy dependency
# override; new security tests (and any module not listed here) exercise the
# real ``current_user`` dependency.

_LEGACY_HTTP_TEST_FILES = frozenset({
    "test_adaptive_thinking_budget.py", "test_agent_artifacts.py",
    "test_agent_deepthought.py",
    "test_agent_endpoint.py", "test_agent_memory_integration.py",
    "test_agent_note_api.py", "test_agent_pause.py",
    "test_agent_prompt_save.py", "test_agent_telemetry.py",
    "test_audio_download.py", "test_canvas_agent_chat.py",
    "test_canvas_schema_endpoint.py", "test_chat_transcription.py",
    "test_corpus_search.py", "test_deepthought_and_conv_log.py",
    "test_deliberation_debate_runs.py", "test_deliberation_endpoint.py",
    "test_deliberation_live_http.py", "test_deliberation_workspace_api.py",
    "test_dialogue_experiment.py", "test_document_staging.py",
    "test_download_telemetry.py", "test_europarl_client.py",
    "test_experiment_creation_api.py", "test_experiment_endpoint.py",
    "test_experiment_reports_api.py", "test_genre_synthesis.py",
    "test_graph_persistence.py", "test_ingestion_asr.py", "test_jobs.py",
    "test_network_graph_endpoint.py", "test_nlp_analyzer.py",
    "test_obsidian_canvas_endpoint.py", "test_ocr_contract.py",
    "test_peer_memory.py", "test_persona_chat_memory.py",
    "test_persona_chat_rag.py", "test_persona_operator_mode.py",
    "test_rag_end_to_end.py", "test_router_keys.py",
    "test_sandbox_file_management.py", "test_sparql_assistant.py",
    "test_sparql_batch.py", "test_telemetry_logging.py",
    "test_terminal_ops.py", "test_user_files.py",
    "test_workflow_graph_endpoint.py",
})


@pytest.fixture(autouse=True)
def legacy_http_auth_override(request):
    """Resolve pre-token test requests from their legacy user_id field."""
    name = Path(str(request.fspath)).name
    if name not in _LEGACY_HTTP_TEST_FILES:
        yield
        return
    app_module = sys.modules.get("app")
    if app_module is None:
        yield
        return
    try:
        from fastapi import Request
        from talos_src.core import access
        from talos_src.core.agent.identity import AgentIdError
    except Exception:
        yield
        return

    async def _legacy_user(req: Request):
        if access.is_public_mode() or req.headers.get("authorization"):
            return await access.current_user(req)
        user = req.query_params.get("user_id", "")
        if not user:
            ctype = req.headers.get("content-type", "").lower()
            if "application/json" in ctype:
                try:
                    data = await req.json()
                except Exception:
                    data = None
                if isinstance(data, dict):
                    user = str(data.get("user_id") or "")
            elif "form-data" in ctype or "x-www-form-urlencoded" in ctype:
                try:
                    form = await req.form()
                    user = str(form.get("user_id") or "")
                except Exception:
                    pass
        req.state.legacy_auth = True
        if user:
            return user
        return "test_user"

    app_module.app.dependency_overrides[access.current_user] = _legacy_user
    try:
        yield
    finally:
        app_module.app.dependency_overrides.pop(access.current_user, None)
