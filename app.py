#!/usr/bin/env python3
"""Talos Discourse Studio — FastAPI bootstrap (thin presentation shell).

This module only: configures logging, binds the vendored engines under
``engines/`` (Digital_Humanities / yt-media-pipeline — see docs/VENDORED.md),
loads this repository's backend package (src/, under the ``talos_src`` alias —
see below), mounts the REST routers and serves static assets (/lib/*, dist/).

All business logic lives in src/routers/, src/services/ and src/agent/.
"""
from __future__ import annotations

import importlib.util
import logging
import os
import sys
import threading
import time
from pathlib import Path

# ── 0a. CPU thread budget (before torch / sentence-transformers import) ─────
# Native BLAS/OMP pools read these variables when torch is imported.  A
# developer .env override wins; otherwise keep the embedding and reranker
# pools at four threads so they cannot saturate the workstation.
_THREAD_ENV_KEYS = frozenset({
    "OMP_NUM_THREADS", "MKL_NUM_THREADS",
    "TORCH_NUM_THREADS", "TALOS_TORCH_THREADS",
})


def _bootstrap_cpu_thread_env() -> None:
    roots: list[Path] = []
    configured = os.environ.get("TALOS_PROJECT_ROOT", "").strip()
    if configured:
        roots.append(Path(configured).expanduser())
    roots.append(Path(__file__).resolve().parent)
    seen: set[Path] = set()
    for root in roots:
        if root in seen:
            continue
        seen.add(root)
        try:
            lines = (root / ".env").read_text(
                encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        for raw in lines:
            text = raw.strip()
            if not text or text.startswith("#") or "=" not in text:
                continue
            key, _, value = text.partition("=")
            key = key.strip()
            if key in _THREAD_ENV_KEYS:
                os.environ.setdefault(key, value.strip().strip("'\""))
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS",
                "TORCH_NUM_THREADS"):
        os.environ.setdefault(key, "4")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


_bootstrap_cpu_thread_env()

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

# ── 0. Logging: verbose stage traces for debugging long pipeline runs ────────
# App and engine loggers (talos.*, core.audio, src.*) go through the root
# handler at INFO, so every stage — download, SQL registration, ASR, LLM
# synthesis — prints a timestamped line to the server console. Noisy
# third-party loggers stay quiet; yt-dlp prints its own progress to stderr,
# so its logger is pinned to ERROR to avoid double lines.
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-7s [%(name)s] %(message)s",
)
for _noisy in ("httpx", "httpcore", "urllib3", "asyncio", "uvicorn.access"):
    logging.getLogger(_noisy).setLevel(logging.WARNING)
logging.getLogger("yt_dlp").setLevel(logging.ERROR)
logger = logging.getLogger("talos.app")

# yt-dlp writes "Deprecated Feature: Support for Python version 3.10 …"
# straight to stderr on EVERY YoutubeDL instantiation (YoutubeDL.__init__
# → deprecated_feature → to_stderr, so neither logger levels nor the
# no_warnings option can silence it). This venv is pinned to 3.10 by the
# system interpreter; drop only that notice and keep every other one.
import yt_dlp as _yt_dlp

_orig_deprecated_feature = _yt_dlp.YoutubeDL.deprecated_feature


def _deprecated_feature(self, message):  # noqa: E306 — patched method
    if "Support for Python version" not in message:
        _orig_deprecated_feature(self, message)


_yt_dlp.YoutubeDL.deprecated_feature = _deprecated_feature

PROJECT_ROOT = Path(__file__).resolve().parent

# ── 1. Backend package load (src/ under the talos_src alias) ─────────────────
# Loaded first, and by file path, because that needs nothing on sys.path. It
# has to come before the path binding below, not after: the name `src` on
# sys.path belongs to Digital_Humanities, so this repository's Python package
# is loaded under the alias `talos_src` rather than under its directory name.
# Inside the package, modules import each other relatively and reach the
# engines through their bound names (src.* / core.*).
_spec = importlib.util.spec_from_file_location(
    "talos_src", PROJECT_ROOT / "src" / "__init__.py",
    submodule_search_locations=[str(PROJECT_ROOT / "src")],
)
talos_src = importlib.util.module_from_spec(_spec)
sys.modules["talos_src"] = talos_src
_spec.loader.exec_module(talos_src)

# ── 2. Cross-repository path binding ─────────────────────────────────────────
# One definition, in talos_src.paths. Sibling roots to the front so the
# engines' absolute `from src.*` / `from core.*` imports resolve to
# themselves; project root to the back so `import app` works for the tests.
# Safe here because every engine import in the backend is function-local —
# nothing has been resolved yet at this point.
from talos_src import paths  # noqa: E402

paths.bind_engine_paths()

# ── 2b. Engine configuration ─────────────────────────────────────────────────
# The engines read LLM_API_KEY (with DEEPSEEK_KEY as its legacy alias),
# LLM_BASE_URL / LLM_MODEL and HF_TOKEN / YOUTUBE_API_KEY from
# <PROJECT_ROOT>/.env — load_env() resolves that against project_root, which
# bind_engine_paths() has just pinned to this repository. Without this call the
# studio only ever saw keys the launching shell happened to export.
# load_env() raises when the file is missing or carries no key; that must not
# stop the app from booting, so the failure is logged and the environment is
# left exactly as it was.
try:
    from src.config import config as engine_config  # noqa: E402

    engine_config.load_env()
    logger.info("engine configuration loaded from %s",
                engine_config.project_root / ".env")
except Exception as _exc:  # noqa: BLE001 — a missing .env is not fatal
    logger.info("engine .env not loaded (%s); relying on the environment", _exc)


# ── 2c. TALOS_* overrides from .env ──────────────────────────────────────────
# RagSettings and the ingestion ASR settings read TALOS_RAG_* / TALOS_WHISPER_*
# directly from os.environ, while the engine's load_env() parses .env by hand
# without exporting it.  Export only those keys here so the project .env can
# select the persona-memory collection, the Whisper checkpoint and the
# prompt/display language; an explicit value in the launching shell still wins
# (setdefault).
_EXPORTED_ENV_PREFIXES = (
    "TALOS_RAG_", "TALOS_PREWARM_EMBEDDINGS", "TALOS_WHISPER_",
    "TALOS_PROMPT_LANGUAGE", "TALOS_NDJSON_HEARTBEAT_SECONDS",
    "TALOS_PUBLIC_MODE", "TALOS_CORS_ORIGINS", "TALOS_SESSION_SECRET",
    "TALOS_ALLOW_REGISTRATION", "TALOS_SESSION_TTL_SECONDS",
    "TALOS_PUBLIC_SPA", "TALOS_SPA_DIST", "TALOS_PLURALS_",
    "PLURALS_VOTER_")


def _export_talos_env(env_file: Path) -> None:
    try:
        lines = env_file.read_text(encoding="utf-8").splitlines()
    except OSError:
        return
    for line in lines:
        line = line.strip()
        if not line.startswith(_EXPORTED_ENV_PREFIXES) or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip())


# An isolated studio root (TALOS_PROJECT_ROOT) carries its own .env.  Export
# that file first so a cutoff/trial root can select its language and RAG knobs
# without a wrapper process; the repository .env remains the fallback and
# setdefault keeps an explicit shell value authoritative.
if os.environ.get("TALOS_PROJECT_ROOT"):
    _project_env = Path(os.environ["TALOS_PROJECT_ROOT"]) / ".env"
    if _project_env.is_file():
        _export_talos_env(_project_env)

_export_talos_env(PROJECT_ROOT / ".env")

from talos_src.core.access import (  # noqa: E402
    PublicPathSanitizeMiddleware,
    StudioCORSMiddleware,
    allow_registration,
    cors_origins,
    is_public_mode,
    public_spa_enabled,
    validate_public_mode_env,
)

# Public-mode startup gate: fail closed before serving anything when the
# signing secret is missing or too short.
validate_public_mode_env()
_PUBLIC_MODE = is_public_mode()

from talos_src.routers import (  # noqa: E402
    agent as agent_router,
    auth as auth_router,
    deliberation as deliberation_router,
    discourse as discourse_router,
    experiment as experiment_router,
    ingest as ingest_router,
    rag as rag_router,
    search as search_router,
    telemetry as telemetry_router,
    terminal as terminal_router,
    verse as verse_router,
)
from subprojects.plurals_voter_alignment.api.router import router as voter_alignment_router  # noqa: E402

# ── 3. FastAPI app & routers ──────────────────────────────────────────────────
# Public mode removes the interactive API docs/schema surface entirely.
app = FastAPI(
    title="Talos Discourse Studio",
    docs_url=None if _PUBLIC_MODE else "/docs",
    redoc_url=None if _PUBLIC_MODE else "/redoc",
    openapi_url=None if _PUBLIC_MODE else "/openapi.json",
)

# Public-mode response sanitization (absolute host paths in JSON errors).
app.add_middleware(PublicPathSanitizeMiddleware)

# CORS for a separately hosted static SPA. Exact origins only; Bearer tokens
# travel in the Authorization header, so credentials/cookies are not enabled.
_cors_origins = cors_origins()
app.add_middleware(
    StudioCORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type", "Accept"],
    expose_headers=["Content-Disposition"],
    max_age=600,
)

app.include_router(auth_router.router)
app.include_router(ingest_router.router)
app.include_router(discourse_router.router)
app.include_router(terminal_router.router)
app.include_router(agent_router.router)
app.include_router(deliberation_router.router)
app.include_router(experiment_router.router)
app.include_router(search_router.router)
app.include_router(rag_router.router)
app.include_router(telemetry_router.router)
app.include_router(verse_router.router)
app.include_router(voter_alignment_router)

# Shutdown: cancel every live deliberation and join its worker on one budget.
app.add_event_handler(
    "shutdown", deliberation_router.shutdown_deliberation_runs)
# Shutdown: ask every live experiment to stop at its next boundary.
app.add_event_handler("shutdown", experiment_router.shutdown_experiment_runs)


# ── 3b. Per-boot telemetry: one split-stream run directory per server boot ──
def _telemetry_endpoints() -> list[str]:
    """Configured vLLM/OpenAI-compatible endpoints, comma-separated."""
    raw = (os.environ.get("TALOS_VLLM_ENDPOINTS")
           or os.environ.get("LLM_BASE_URL") or "")
    return [part.strip() for part in raw.split(",") if part.strip()]


def _telemetry_provider() -> tuple[str, list[str]]:
    """Resolve the model and endpoint the engine actually uses.

    ``.env`` is parsed by the vendored engine, not exported into this
    process.  Reading only ``os.environ`` therefore produced an empty
    ``active_model``/``vllm_endpoints`` in the boot manifest even when the
    engine had a fully configured profile.  Resolve through ``src.llm`` as a
    fallback, while keeping an explicit shell value authoritative.
    """
    model = (os.environ.get("TALOS_LLM_MODEL")
             or os.environ.get("LLM_MODEL") or "")
    endpoints = _telemetry_endpoints()
    if model and endpoints:
        return model, endpoints
    try:
        from src.llm import resolve_llm_target

        target = resolve_llm_target("")
        model = model or str(target.model or "")
        if target.base_url and target.base_url not in endpoints:
            endpoints.append(str(target.base_url))
    except Exception as exc:  # noqa: BLE001 — telemetry must not stop boot
        logger.debug("could not resolve telemetry provider: %s", exc)
    return model, endpoints


def _telemetry_startup() -> None:
    """Create this boot's log run and run the retention guard.

    The guard raising must never stop the server: the exception is recorded
    as a RETENTION_ALERT in pipeline.jsonl and surfaced by the Telemetry Dock
    as an actionable banner.  Deletion stays a confirmed user action.
    """
    from talos_src.core.telemetry import (
        LogRetentionThresholdExceeded,
        check_retention_policy,
        init_run_telemetry,
        log_pipeline,
    )

    model, endpoints = _telemetry_provider()
    manager = init_run_telemetry(
        active_model=model, vllm_endpoints=endpoints,
        force=True)
    log_pipeline("server_boot", {
        "pid": manager.manifest.pid,
        "project_root": str(PROJECT_ROOT),
        "active_model": model,
        "vllm_endpoints": endpoints,
        "python": sys.version.split()[0],
    })
    log_pipeline("visjs_initialized", {
        "engine": "Vis.js / PyVis",
        "mode": "in-memory RDF visualizer",
    })
    log_pipeline("sparql_initialized", {
        "engine": "rdflib in-memory SPARQL",
        "serialization": "text/turtle",
    })
    try:
        status = check_retention_policy()
    except LogRetentionThresholdExceeded as exc:
        log_pipeline("retention_alert", {
            "total_size_mb": exc.total_mb,
            "expired_runs": [run.run_id for run in exc.expired_runs],
            "message": exc.message,
        }, level="warn")
        app.state.retention_status = {
            "triggered": True,
            "total_size_mb": exc.total_mb,
            "expired_runs": [run.model_dump(mode="json")
                             for run in exc.expired_runs],
            "message": exc.message,
        }
    else:
        app.state.retention_status = status.model_dump(mode="json")
    logger.info("[telemetry] run directory: %s", manager.run_dir)


def _telemetry_shutdown() -> None:
    from talos_src.core.telemetry import shutdown_run_telemetry

    shutdown_run_telemetry()


# ── 3b. Optional embedding prewarm ───────────────────────────────────────────
# Loading BAAI/bge-m3 is seconds of disk and memory work.  Doing it on startup
# in a background thread keeps the first researcher's network run from paying
# that cost (and from contending for the GIL) while the NDJSON stream is open.
# Set TALOS_PREWARM_EMBEDDINGS=false to defer loading until the first query.
_PREWARM_LOCK = threading.Lock()
_PREWARM_THREAD: "threading.Thread | None" = None
#: Set on shutdown so the prewarm thread can exit at its next boundary; the
#: thread itself is a daemon, so a native model load cannot block process exit.
_PREWARM_STOP = threading.Event()


def _prewarm_embeddings_enabled() -> bool:
    raw = os.environ.get("TALOS_PREWARM_EMBEDDINGS")
    if raw is None or not raw.strip():
        return True
    value = raw.strip().lower()
    if value in {"0", "false", "no", "off"}:
        return False
    if value in {"1", "true", "yes", "on"}:
        return True
    logger.warning(
        "[prewarm] invalid TALOS_PREWARM_EMBEDDINGS=%r; using default true",
        raw)
    return True


def _prewarm_should_stop() -> bool:
    """True only for the background startup thread after shutdown signalled.

    A direct synchronous call (tests, scripts) is not the daemon warmup and
    must not be suppressed by a stop flag left over from an earlier app
    shutdown in the same process.
    """
    return (_PREWARM_STOP.is_set()
            and threading.current_thread() is _PREWARM_THREAD)


def _prewarm_embeddings() -> None:
    """Load the configured embedding checkpoint in the background."""
    started = time.monotonic()
    try:
        if _prewarm_should_stop():
            return
        from talos_src.core.rag.embeddings import get_embedding_model
        from talos_src.core.rag.settings import RagSettings

        settings = RagSettings.from_env()
        if not settings.enabled:
            logger.info("[prewarm] RAG disabled; skipping embedding warmup")
            return
        model = get_embedding_model(settings.embedding_model)
        if _prewarm_should_stop():
            return
        try:
            # Force tokenizer + weights + the first encode into the warm path.
            model.get_text_embedding("warmup")
        except Exception as exc:  # noqa: BLE001 — the load itself is the goal
            logger.warning(
                "[prewarm] embedding probe failed for %s: %s",
                settings.embedding_model, exc)
        logger.info(
            "[prewarm] embedding model %s ready in %.2fs",
            settings.embedding_model, time.monotonic() - started)
    except Exception as exc:  # noqa: BLE001 — warmup must not stop boot
        logger.warning("[prewarm] embedding warmup failed: %s", exc)


def _prewarm_embeddings_startup() -> None:
    """Spawn the non-blocking startup warmup once per process."""
    if not _prewarm_embeddings_enabled():
        logger.info("[prewarm] disabled by TALOS_PREWARM_EMBEDDINGS")
        return
    global _PREWARM_THREAD
    with _PREWARM_LOCK:
        if _PREWARM_THREAD is not None and _PREWARM_THREAD.is_alive():
            return
        _PREWARM_STOP.clear()
        thread = threading.Thread(
            target=_prewarm_embeddings,
            name="talos-embedding-prewarm",
            daemon=True,
        )
        _PREWARM_THREAD = thread
        thread.start()
    logger.info("[prewarm] started background embedding warmup")


def _prewarm_embeddings_shutdown() -> None:
    """Signal the daemon warmup to stop without waiting on a model load."""
    _PREWARM_STOP.set()


app.add_event_handler("startup", _telemetry_startup)
app.add_event_handler("startup", _prewarm_embeddings_startup)
app.add_event_handler("shutdown", _prewarm_embeddings_shutdown)
app.add_event_handler("shutdown", _telemetry_shutdown)

# One-time user-data migrations (idempotent). Per-user folder skeletons are
# deliberately not backfilled: accounts and projects start empty and the
# Studio's file explorer creates/deletes files and folders on demand.
auth_router.migrate_legacy_user_settings()
auth_router.migrate_legacy_key_names()


@app.get("/api/health")
def api_health():
    return {"ok": True,
            "backends": ["digital-humanities", "yt-media-pipeline"],
            "public_mode": is_public_mode(),
            "registration_allowed": allow_registration(),
            "time": time.time()}


# ── 4. Offline PyVis assets served from this repository's lib/ ───────────────
# In public mode the SPA and static assets are hosted elsewhere by default;
# TALOS_PUBLIC_SPA=true enables serving them from this process when a reverse
# proxy forwards the whole public path here. API guards stay in force.
lib_dir = (PROJECT_ROOT / "lib").resolve()
_serve_spa = (not _PUBLIC_MODE) or public_spa_enabled()

if _serve_spa:
    @app.get("/lib/{rel_path:path}")
    async def serve_lib(rel_path: str):
        target = (lib_dir / rel_path).resolve()
        if not target.is_relative_to(lib_dir) or not target.is_file():
            raise HTTPException(status_code=404, detail="asset not found")
        return FileResponse(str(target))


# ── 5. React SPA (dist/) at "/" ───────────────────────────────────────────────
# Local launchers may point at a separate same-origin build (for example
# dist-local/) so the deployment build in dist/ stays untouched.
_spa_dist = os.environ.get("TALOS_SPA_DIST", "").strip()
DIST_DIR = (
    Path(_spa_dist).expanduser()
    if _spa_dist
    else PROJECT_ROOT / "dist"
)
if not DIST_DIR.is_absolute():
    DIST_DIR = (PROJECT_ROOT / DIST_DIR).resolve()

if _serve_spa:
    if DIST_DIR.is_dir():
        # Mounted last, so the /api/* and /lib/* routes above take precedence.
        app.mount("/", StaticFiles(directory=str(DIST_DIR), html=True), name="spa")
    else:
        @app.get("/")
        async def spa_missing():
            return {
                "ok": False,
                "message": "React build missing — from the repository root run: "
                           "npm run build (requires Node 20+; it installs the "
                           "frontend/ workspace and emits dist/).",
            }


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=7860)
