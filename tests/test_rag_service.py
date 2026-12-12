"""The System-2 gate: when retrieval runs, and when it deliberately does not.

Order matters and is asserted here: disabled, empty query, no memory, low
token capital, relevance floor. The no-memory check must short-circuit
before the embedding model is loaded, and a broken store must surface as a
reported error — never as a failed chat turn. Every decision taken after the
count reports the count, so the UI can say what the agent could have drawn on.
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
    is_flow_control_command,
)
from talos_src.core.rag.settings import RagSettings  # noqa: E402
from talos_src.core.rag.vector_store import (  # noqa: E402
    agent_store_path,
    get_store,
    reset_stores,
)

DATA = Path(__file__).parent / "data" / "dummy_persona_stances.json"


@pytest.fixture(autouse=True)
def _clean(tmp_path, monkeypatch):
    monkeypatch.setattr(dh_config, "project_root", tmp_path)
    yield
    reset_stores()


def _seed():
    return ingest_file(user_id="alice", path=DATA)


def test_no_store_returns_no_memory_without_loading_the_model(monkeypatch):
    def _model_loaded_anyway(name):
        raise AssertionError("the embedding model must not load")

    monkeypatch.setattr(
        "talos_src.core.rag.vector_store.get_embedding_model",
        _model_loaded_anyway)

    context = consult(user_id="alice", agent_id="ghost", query="budget")

    assert context.used is False
    assert context.reason == "no-memory"
    assert context.memory_count == 0


def test_low_token_capital_skips_a_persona_that_has_memory():
    _seed()

    context = consult(user_id="alice", agent_id="dr_eleanor_vance",
                      query="education budget", token_capital=10)

    assert context.used is False
    assert context.reason == "low-token-capital"
    assert context.memory_count == 4


def test_relevance_floor_drops_weak_matches():
    _seed()
    settings = replace(RagSettings.from_env(), min_score=0.99)

    context = consult(user_id="alice", agent_id="dr_eleanor_vance",
                      query="education budget", settings=settings)

    assert context.used is False
    assert context.reason == "low-relevance"
    assert context.chunks  # the chunks existed; the floor rejected them
    assert context.memory_count == 4


def test_consult_returns_ranked_chunks_for_the_named_agent():
    _seed()

    context = consult(
        user_id="alice", agent_id="dr_eleanor_vance",
        query="How will you vote on the education budget?")

    assert context.used is True
    assert context.reason == "retrieved"
    assert context.chunks
    assert all(chunk.agent_id == "dr_eleanor_vance"
               for chunk in context.chunks)
    scores = [chunk.score for chunk in context.chunks]
    assert scores == sorted(scores, reverse=True)
    assert context.elapsed_ms >= 0
    assert context.memory_count == 4


def test_a_broken_store_is_reported_not_raised():
    path = agent_store_path("alice", "dr_eleanor_vance")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("not a directory", encoding="utf-8")

    context = consult(user_id="alice", agent_id="dr_eleanor_vance",
                      query="budget")

    assert context.used is False
    assert context.reason == "error"
    assert context.memory_count is None
    assert "rag" in context.error


def test_a_search_failure_after_the_count_still_reports_the_count(monkeypatch):
    """A readable archive whose search breaks is connected, not unknown."""
    _seed()
    store = get_store(agent_store_path("alice", "dr_eleanor_vance"))

    def broken(*args, **kwargs):
        raise RuntimeError("index corrupt")

    monkeypatch.setattr(store, "search", broken)

    context = consult(user_id="alice", agent_id="dr_eleanor_vance",
                      query="education budget")

    assert context.used is False
    assert context.reason == "error"
    assert context.memory_count == 4
    assert "index corrupt" in context.error


def test_disabled_settings_skip_everything():
    _seed()
    settings = replace(RagSettings.from_env(), enabled=False)

    context = consult(user_id="alice", agent_id="dr_eleanor_vance",
                      query="education budget", settings=settings)

    assert context.used is False
    assert context.reason == "disabled"
    assert context.memory_count is None


def test_a_blank_query_is_not_sent_to_the_store():
    context = consult(user_id="alice", agent_id="dr_eleanor_vance",
                      query="   ")

    assert context.used is False
    assert context.reason == "no-query"
    assert context.memory_count is None


def test_flow_control_detection_normalizes_case_accents_and_punctuation():
    assert is_flow_control_command("Continue.")
    assert is_flow_control_command("  ΣΥΝΕΧΙΣΕ! ")
    assert is_flow_control_command("go on, please")
    assert not is_flow_control_command("education budget")
    assert not is_flow_control_command("πανεπιστήμια;")
    assert not is_flow_control_command("   ")


@pytest.mark.parametrize("command", [
    "continue", "Continue.", "elaborate", " go on! ",
    "συνέχισε", "Συνέχισε…", "ανέπτυξέ το",
])
def test_flow_control_without_a_topic_skips_before_opening_the_store(
        monkeypatch, command):
    def _store_must_not_open(*args, **kwargs):
        raise AssertionError("flow control must not open the store")

    monkeypatch.setattr("talos_src.core.rag.service.get_store",
                        _store_must_not_open)

    context = consult(user_id="alice", agent_id="dr_eleanor_vance",
                      query=command)

    assert context.used is False
    assert context.reason == "flow-control-skip"
    assert context.query == command
    assert context.memory_count is None
    assert context.chunks == []


def test_flow_control_inherits_the_last_substantive_user_question(
        monkeypatch):
    _seed()
    store = get_store(agent_store_path("alice", "dr_eleanor_vance"))
    seen = {}
    real_search = store.search

    def spy(query, **kwargs):
        seen["query"] = query
        return real_search(query, **kwargs)

    monkeypatch.setattr(store, "search", spy)
    prior = "How will you vote on the education budget?"

    context = consult(
        user_id="alice", agent_id="dr_eleanor_vance", query="continue",
        history=[
            {"role": "user", "content": prior},
            {"role": "assistant", "content": "I voted for it."},
            {"role": "user", "content": "continue"},
        ])

    assert context.used is True
    assert context.reason == "retrieved"
    assert context.query == "continue"
    assert context.effective_query == prior
    assert context.query_inherited is True
    assert "education budget" in seen["query"]


def test_flow_control_inherits_the_scenario_topic_when_history_is_empty():
    _seed()

    context = consult(user_id="alice", agent_id="dr_eleanor_vance",
                      query="continue", topic="education budget")

    assert context.reason != "flow-control-skip"
    assert context.query == "continue"
    assert context.effective_query == "education budget"
    assert context.query_inherited is True
    assert context.retrieval_query
