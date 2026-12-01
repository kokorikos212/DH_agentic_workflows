#!/usr/bin/env python3
"""Build the Phase 1 parliamentary search catalogue (SQLite + FTS5).

Usage:
    venv/bin/python scripts/build_parliament_search_index.py
    venv/bin/python scripts/build_parliament_search_index.py --force
    venv/bin/python scripts/build_parliament_search_index.py \
        --chunks data/parliament_corpus/exports/rag/chunks.jsonl \
        --out data/parliament_corpus/search/catalog.sqlite

The build is offline and atomic. The API reads the catalogue read-only; it
does not need an embedding model in this phase.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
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

from talos_src.core.search.catalog import (  # noqa: E402
    DEFAULT_CORPUS_ROOT,
    DEFAULT_INDEX_PATH,
    DEFAULT_PARTY_PATH,
    build_catalog,
)
from talos_src.core.search.europarl import (  # noqa: E402
    DEFAULT_EUROPARL_SPEECHES_PATH,
)


def _progress(inserted: int, read: int, started: float) -> None:
    elapsed = max(0.001, time.perf_counter() - started)
    print(
        f"[search-index] read={read:,} inserted={inserted:,} "
        f"({inserted / elapsed:,.0f} rows/s)",
        flush=True,
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--chunks", type=Path,
        default=DEFAULT_CORPUS_ROOT / "exports" / "rag" / "chunks.jsonl")
    parser.add_argument(
        "--out", type=Path, default=DEFAULT_INDEX_PATH)
    parser.add_argument(
        "--party", type=Path, default=DEFAULT_PARTY_PATH,
        help="generated party-affiliation JSON; empty/missing leaves party data empty")
    parser.add_argument(
        "--europarl-speeches", type=Path,
        default=DEFAULT_EUROPARL_SPEECHES_PATH,
        help="durable full-speech EP export appended to the catalogue; "
             "missing leaves the catalogue Hellenic-only")
    parser.add_argument("--force", action="store_true",
                        help="replace an existing catalogue")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    try:
        result = build_catalog(
            args.chunks, args.out, force=args.force,
            party_path=args.party,
            extra_chunks_path=args.europarl_speeches,
            progress=_progress)
    except Exception as exc:  # noqa: BLE001 — CLI reports a clean failure
        payload = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        print(json.dumps(payload, ensure_ascii=False), file=sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
