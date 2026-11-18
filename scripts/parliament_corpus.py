#!/usr/bin/env python
"""Harvest, clean and export Hellenic Parliament plenary transcripts.

This script loads ``src/`` under the ``talos_src`` alias by file path, the
same way ``app.py`` and the test bootstrap do, without starting the FastAPI
application or binding the vendored engines. The corpus pipeline only needs
the parliament clients, the RAG schema and the standard library.

Examples:
    # Discovery only: exact 2013+ counts and format coverage.
    python scripts/parliament_corpus.py discover --from-year 2013 --dry-run

    # Download, clean and export.
    python scripts/parliament_corpus.py download --from-year 2013 --resume
    python scripts/parliament_corpus.py clean --from-year 2013
    python scripts/parliament_corpus.py export --formats turns,authors,style,sft,rag

    # Progress and verification.
    python scripts/parliament_corpus.py status
    python scripts/parliament_corpus.py verify --deep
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
_module = importlib.util.module_from_spec(_spec)
sys.modules["talos_src"] = _module
_spec.loader.exec_module(_module)

from talos_src.core.parliament.corpus.cli import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main())
