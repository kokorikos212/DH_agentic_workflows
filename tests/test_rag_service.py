"""The System-2 gate: when retrieval runs, and when it deliberately does not.

Order matters and is asserted here: disabled, empty query, no memory, low
token capital, relevance floor. The no-memory check must short-circuit
before the embedding model is loaded, and a broken store must surface as a
reported error — never as a failed chat turn.
"""

import sys
from dataclasses import replace
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402,F401 — binds talos_src

from src.config import config as dh_config  # noqa: E402
from talos_src.core.rag.ingest import ingest_file  # noqa: E402
from talos_src.core.rag.service import (  # noqa: E402
    consult,
    rag_store_path,
)
from talos_src.core.rag.settings import RagSettings  # noqa: E402
from talos_src.core.rag.vector_store import reset_stores  # noqa: E402

DATA = Path(__file__).parent / "data" / "dummy_persona_stances.json"


@pytest.fixture(autouse=True)
def _clean(tmp_path, monkeypatch):
    monkeypatch.setattr(dh_config, "project_root", tmp_path)
    yield
    reset_stores()


def test_no_store_returns_no_memory_without_loading_the_model(monkeypatch):
    def _model_loaded_anyway(name):
        raise AssertionError("the embedding model must not load")

    monkeypatch.setattr(
        "talos_src.core.rag.vector_store.get_embedding_model",
        _model_loaded_anyway)

    context = consult(user_id="alice", project_id="thesis",
                      agent_id="ghost", query="budget")

    assert context.used is False
    assert context.reason == "no-memory"


def test_low_token_capital_skips_a_persona_that_has_memory():
    ingest_file(user_id="alice", project_id="thesis", path=DATA)

    context = consult(user_id="alice", project_id="thesis",
                      agent_id="dr_eleanor_vance", query="education budget",
                      token_capital=10)

    assert context.used is False
    assert context.reason == "low-token-capital"


def test_relevance_floor_drops_weak_matches():
    ingest_file(user_id="alice", project_id="thesis", path=DATA)
    settings = replace(RagSettings.from_env(), min_score=0.99)

    context = consult(user_id="alice", project_id="thesis",
                      agent_id="dr_eleanor_vance", query="education budget",
                      settings=settings)

    assert context.used is False
    assert context.reason == "low-relevance"
    assert context.chunks  # the chunks existed; the floor rejected them


def test_consult_returns_ranked_chunks_for_the_named_agent():
    ingest_file(user_id="alice", project_id="thesis", path=DATA)

    context = consult(
        user_id="alice", project_id="thesis", agent_id="dr_eleanor_vance",
        query="How will you vote on the education budget?")

    assert context.used is True
    assert context.reason == "retrieved"
    assert context.chunks
    assert all(chunk.agent_id == "dr_eleanor_vance"
               for chunk in context.chunks)
    scores = [chunk.score for chunk in context.chunks]
    assert scores == sorted(scores, reverse=True)
    assert context.elapsed_ms >= 0


def test_a_broken_store_is_reported_not_raised():
    path = rag_store_path("alice", "thesis")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("not a directory", encoding="utf-8")

    context = consult(user_id="alice", project_id="thesis",
                      agent_id="dr_eleanor_vance", query="budget")

    assert context.used is False
    assert context.reason == "error"
    assert "rag" in context.error


def test_disabled_settings_skip_everything():
    ingest_file(user_id="alice", project_id="thesis", path=DATA)
    settings = replace(RagSettings.from_env(), enabled=False)

    context = consult(user_id="alice", project_id="thesis",
                      agent_id="dr_eleanor_vance", query="education budget",
                      settings=settings)

    assert context.used is False
    assert context.reason == "disabled"


def test_a_blank_query_is_not_sent_to_the_store():
    context = consult(user_id="alice", project_id="thesis",
                      agent_id="dr_eleanor_vance", query="   ")

    assert context.used is False
    assert context.reason == "no-query"
