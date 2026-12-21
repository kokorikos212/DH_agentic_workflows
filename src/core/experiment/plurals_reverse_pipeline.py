"""Compatibility shim for ``answer_reframing_pipeline.pipeline``.

The canonical implementation lives in ``answer_reframing_pipeline/pipeline.py``.
"""

from __future__ import annotations

import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from answer_reframing_pipeline import pipeline as _impl  # noqa: E402
from answer_reframing_pipeline.pipeline import *  # noqa: E402,F401,F403

__all__ = [name for name in dir(_impl) if not name.startswith("_")]


def __getattr__(name: str):
    return getattr(_impl, name)


def __dir__():
    return sorted(set(globals()) | set(dir(_impl)))
