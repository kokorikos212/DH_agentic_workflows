#!/usr/bin/env python3
"""Backward-compatible alias for ``repair_rag_boundaries.py``.

Kept for existing runbooks that still call the Varoufakis-only name.  The
implementation, including ``--dry-run`` and lock safety, lives in the
generalized script and defaults to the Varoufakis baseline collection.
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from repair_rag_boundaries import DEFAULT_AGENT, main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main(default_agent=DEFAULT_AGENT))
