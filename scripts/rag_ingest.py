#!/usr/bin/env python3
"""Ingest persona stance chunks into a project's embedded Qdrant store.

Mirrors app.py's bootstrap (load ``src/`` as ``talos_src``, bind the engine
paths) without importing the FastAPI app or running user migrations — this
is a CLI, and it must stay usable while the server is stopped, because
embedded Qdrant takes an exclusive lock on its directory.

Usage:
    venv/bin/python scripts/rag_ingest.py --user alice \\
        --file tests/data/dummy_persona_stances.json --source bootstrap

    venv/bin/python scripts/rag_ingest.py --user alice --agent-id zoe \\
        --remove-source bootstrap
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

_spec = importlib.util.spec_from_file_location(
    "talos_src", PROJECT_ROOT / "src" / "__init__.py",
    submodule_search_locations=[str(PROJECT_ROOT / "src")],
)
talos_src = importlib.util.module_from_spec(_spec)
sys.modules["talos_src"] = talos_src
_spec.loader.exec_module(talos_src)

from talos_src import paths  # noqa: E402

paths.bind_engine_paths()

from talos_src.core.rag.ingest import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
