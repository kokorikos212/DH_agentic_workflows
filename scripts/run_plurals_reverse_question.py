#!/usr/bin/env python3
"""Compatibility wrapper for the answer_reframing_pipeline CLI.

Canonical invocation:

    venv/bin/python -m answer_reframing_pipeline.run --dry-run
    venv/bin/python -m answer_reframing_pipeline.run --live
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from answer_reframing_pipeline.run import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
