#!/usr/bin/env python3
"""Talos Discourse Studio — FastAPI bootstrap (thin presentation shell).

This module only: configures logging, binds the sibling engine repos
(Digital_Humanities / yt-media-pipeline), loads this repository's backend
package (src/, under the ``talos_src`` alias — see below), mounts the REST
routers and serves static assets (/lib/*, dist/).

All business logic lives in src/routers/, src/services/ and src/agent/.
"""
from __future__ import annotations

import importlib.util
import logging
import sys
import time
from pathlib import Path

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

# ── 1. Cross-repository path binding ──────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent
WORKSPACE_ROOT = PROJECT_ROOT.parent

# Sibling roots first so Digital_Humanities' absolute `from src.*` imports
# always resolve to itself and never to this UI package's shadow modules.
for _p in (WORKSPACE_ROOT / "Digital_Humanities",
           WORKSPACE_ROOT / "yt-media-pipeline"):
    _s = str(_p)
    if _s not in sys.path:
        sys.path.insert(0, _s)
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

# ── 2. Backend package load (src/ under the talos_src alias) ─────────────────
# The name `src` on sys.path belongs to Digital_Humanities (step 1), so this
# repository's Python package in src/ is loaded under the alias `talos_src`.
# Inside the package, modules import each other relatively (from ..services
# import …) and reach the engines via their bound names (src.* / core.*).
_spec = importlib.util.spec_from_file_location(
    "talos_src", PROJECT_ROOT / "src" / "__init__.py",
    submodule_search_locations=[str(PROJECT_ROOT / "src")],
)
talos_src = importlib.util.module_from_spec(_spec)
sys.modules["talos_src"] = talos_src
_spec.loader.exec_module(talos_src)

from talos_src import paths  # noqa: E402
from talos_src.routers import (  # noqa: E402
    agent as agent_router,
    auth as auth_router,
    discourse as discourse_router,
    ingest as ingest_router,
    terminal as terminal_router,
)

# ── 3. FastAPI app & routers ──────────────────────────────────────────────────
app = FastAPI(title="Talos Discourse Studio")

app.include_router(auth_router.router)
app.include_router(ingest_router.router)
app.include_router(discourse_router.router)
app.include_router(terminal_router.router)
app.include_router(agent_router.router)

# One-time user-data migrations (idempotent).
auth_router.ensure_all_user_skeletons()
auth_router.migrate_legacy_user_settings()


@app.get("/api/health")
def api_health():
    return {"ok": True,
            "backends": ["digital-humanities", "yt-media-pipeline"],
            "time": time.time()}


# ── 4. Offline PyVis assets served from Digital_Humanities/lib ────────────────
lib_dir = (paths.DH_SRC / "lib").resolve()


@app.get("/lib/{rel_path:path}")
async def serve_lib(rel_path: str):
    target = (lib_dir / rel_path).resolve()
    if not str(target).startswith(str(lib_dir)) or not target.is_file():
        raise HTTPException(status_code=404, detail="asset not found")
    return FileResponse(str(target))


# ── 5. React SPA (dist/) at "/" ───────────────────────────────────────────────
DIST_DIR = PROJECT_ROOT / "dist"

if DIST_DIR.is_dir():
    # Mounted last, so the /api/* and /lib/* routes above take precedence.
    app.mount("/", StaticFiles(directory=str(DIST_DIR), html=True), name="spa")
else:
    @app.get("/")
    async def spa_missing():
        return {
            "ok": False,
            "message": "React build missing — run: npm --prefix config install "
                       "--legacy-peer-deps && npm --prefix config run build "
                       "(requires Node 20+).",
        }


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=7860)
