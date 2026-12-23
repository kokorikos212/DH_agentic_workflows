"""Isolated Plurals Voter Alignment sub-project.

The sub-project turns a Greek Parliament RAG speech chunk into a neutral,
closed-question questionnaire with the existing Plurals Reverse-Question
Framing pipeline, then compares a citizen's answers with the politician's
coded stances.
"""

from __future__ import annotations

import sys
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parents[1]
PIPELINE_NAME = "plurals_voter_alignment"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def ensure_talos_src() -> None:
    """Load the repository backend under its canonical ``talos_src`` alias."""

    if "talos_src" in sys.modules:
        return
    from answer_reframing_pipeline import ensure_talos_src as _ensure

    _ensure()


__all__ = [
    "PACKAGE_DIR",
    "PIPELINE_NAME",
    "PROJECT_ROOT",
    "ensure_talos_src",
]
