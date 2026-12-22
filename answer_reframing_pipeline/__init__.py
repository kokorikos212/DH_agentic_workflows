"""answer_reframing_pipeline — dedicated Plurals reverse-question subsystem.

The subsystem transcribes free-form political answers into atomic
reverse-question sub-axes with numeric stance scores, verbatim evidence and
deterministic fidelity checks.  It is intentionally self-contained under this
folder (pipeline modules, endpoint policy, fixtures, runs and documentation).

Package layout
--------------
``question.py``
    Pure schemas, role prompts, parsers, validation helpers, Greek text tools
    and deterministic metrics (no network or Talos runtime dependency).
``pipeline.py``
    Plurals multi-persona orchestration, retry/repair loop, dry-run backend,
    panel results and Markdown report rendering.
``endpoints.py``
    Local-only LLM endpoint allowlist and lab profile/backend resolution.
``run.py``
    Command-line entry point that executes a dry-run or live panel and writes
    reproducible artifacts under ``answer_reframing_pipeline/runs/``.
``fixtures/``
    Input answer fixtures (default: the 2023-05-10 Varoufakis excerpt).
``runs/``
    Reproducible run artifacts (manifest, JSON results, table, audit report).
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parent
PIPELINE_NAME = "answer_reframing_pipeline"


def ensure_talos_src() -> None:
    """Load the repository backend under its canonical ``talos_src`` alias.

    The repository's ``src`` directory must never be imported as ``src`` on
    ``sys.path`` because the vendored Digital_Humanities engine owns that name.
    This mirrors the bootstrap used by ``app.py``, ``tests/conftest.py`` and
    the scripts under ``scripts/``.
    """

    if "talos_src" in sys.modules:
        return
    init_file = PROJECT_ROOT / "src" / "__init__.py"
    spec = importlib.util.spec_from_file_location(
        "talos_src",
        init_file,
        submodule_search_locations=[str(PROJECT_ROOT / "src")],
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["talos_src"] = module
    spec.loader.exec_module(module)


ensure_talos_src()

from .question import (  # noqa: E402
    CLAIM_CATEGORIES,
    salience_summary,
    salience_weighted_stance_distance,
    salience_weighted_stance_similarity,
)

__all__ = [
    "CLAIM_CATEGORIES",
    "PACKAGE_DIR",
    "PIPELINE_NAME",
    "PROJECT_ROOT",
    "ensure_talos_src",
    "salience_summary",
    "salience_weighted_stance_distance",
    "salience_weighted_stance_similarity",
]
