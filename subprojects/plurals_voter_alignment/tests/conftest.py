"""Offline test bootstrap for the Plurals Voter Alignment sub-project."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Deterministic offline suite: keep the FORTH embedding token out of tests
# unless an individual test opts in with monkeypatch.
os.environ.pop("PANGAIA_EMBED_TOKEN", None)
os.environ.pop("PANGAIA_EMBED_AUTH_HEADER", None)
os.environ.setdefault("TALOS_PROJECT_ROOT", str(ROOT))


@pytest.fixture(scope="session")
def varoufakis_fixture() -> dict:
    import json

    path = (ROOT / "answer_reframing_pipeline" / "fixtures"
            / "varoufakis_2023_05_10.json")
    return json.loads(path.read_text(encoding="utf-8"))
