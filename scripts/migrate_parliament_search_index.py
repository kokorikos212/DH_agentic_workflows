#!/usr/bin/env python3
"""Add chamber/source columns to an existing Screen-2 search catalogue.

The pre-EP catalogue was built before the chamber-aware schema.  This
migration is in-place, keeps the existing FTS rows and sets their chamber to
``Hellenic Parliament``.  New EP ingests call the same migration
automatically; run this once when deploying against an older catalogue.

    venv/bin/python scripts/migrate_parliament_search_index.py
"""

from __future__ import annotations

import argparse
import importlib.util
import json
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

from talos_src.core.search.catalog import DEFAULT_INDEX_PATH  # noqa: E402
from talos_src.core.search.europarl import migrate_catalog  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, default=DEFAULT_INDEX_PATH)
    args = parser.parse_args(argv)
    try:
        result = migrate_catalog(args.catalog)
    except Exception as exc:  # noqa: BLE001 — CLI reports cleanly
        print(json.dumps({"ok": False,
                          "error": f"{type(exc).__name__}: {exc}"}))
        return 2
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
