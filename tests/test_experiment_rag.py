"""Experiments grounded in persona memory.

The runner talks to a real loopback OpenAI-compatible server, so the system
prompt asserted here is the one a provider actually received. Two personas
have memory and the rest do not; a broken store must not stop the lap.
"""

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402,F401 — binds talos_src

from src.config import config as dh_config  # noqa: E402
from talos_src.core.experiment.runner import (  # noqa: E402
    ActiveExperiments,
    ExperimentControl,
    run_experiment,
)
from talos_src.core.rag.schemas import MemoryChunk  # noqa: E402
from talos_src.core.rag.vector_store import (  # noqa: E402
    agent_store_path,
    get_store,
    reset_stores,
)
from tests.deliberation_stub import LoopbackServer  # noqa: E402
from tests.test_experiment_vault import _seed  # noqa: E402

PRIVATE_MARKER = "MODE: PRIVATE CONSIDERATION"


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(dh_config, "project_root", tmp_path)
    monkeypatch.setenv("LLM_PROVIDER", "deepseek")
    monkeypatch.delenv("DEEPSEEK_KEY", raising=False)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setattr(dh_config, "llm_provider", "deepseek")
    monkeypatch.setattr(dh_config, "llm_api_key", "")
    monkeypatch.setattr(dh_config, "llm_model", "deepseek-chat")

    with LoopbackServer() as stub:
        monkeypatch.setattr(dh_config, "llm_api_key", "loopback-key")
        monkeypatch.setattr(dh_config, "llm_base_url", stub.base_url)
        vault = (tmp_path / "data" / "users" / "alice" / "projects"
                 / "thesis" / "Verse" / "02.research_vault")
        _seed(vault)
        yield stub, vault
    reset_stores()


def _run(events_out, **overrides):
    kwargs = dict(
        user_id="alice", project_id="thesis", scenario="Harbour",
        schema="triad", run_id="run1", control=ExperimentControl(),
        active=ActiveExperiments(),
    )
    kwargs.update(overrides)
    for event in run_experiment(**kwargs):
        events_out.append(event)


def _seed_memory(agent_id="alpha",
                 text="Alpha defends the harbour levy as fair."):
    store = get_store(agent_store_path("alice", agent_id))
    return store.replace_agent(agent_id, [MemoryChunk(
        chunk_id=f"{agent_id}-01", agent_id=agent_id, topic="Harbour",
        stance="for", text=text,
        metadata={"political_party": "test", "sitting_date": "2026-03-12"})])


def _turn(events, phase, agent_id):
    return next(event for event in events
                if event["type"] == "turn" and event["phase"] == phase
                and event["agent_id"] == agent_id)


def _system_prompt(payloads, marker):
    for payload in payloads:
        messages = payload.get("messages") or []
        user = next((message.get("content") for message in reversed(messages)
                     if message.get("role") == "user"), "")
        if marker in (user or ""):
            return messages[0]["content"]
    raise AssertionError(f"no request carried {marker!r}")


def test_the_runner_injects_a_personas_memory_before_its_call(env):
    stub, _ = env
    first = []
    _run(first, run_id="run1")
    alpha = _turn(first, "consideration", "alpha")
    assert alpha["rag"]["used"] is False
    assert alpha["rag"]["reason"] == "no-memory"

    _seed_memory()
    before = len(stub.state.requests)
    second = []
    _run(second, run_id="run2")

    alpha = _turn(second, "consideration", "alpha")
    assert alpha["rag"]["used"] is True
    assert [chunk["chunk_id"] for chunk in alpha["rag"]["chunks"]] == [
        "alpha-01"]
    assert alpha["memory"] == [alpha["rag"]]
    system = _system_prompt(stub.state.requests[before:], PRIVATE_MARKER)
    assert "[SYSTEM CONTEXT - RETRIEVED PERSONA BELIEFS]:" in system
    assert "Alpha defends the harbour levy as fair." in system

    statement = _turn(second, "statement", "alpha")
    assert statement["rag"]["used"] is True


def test_a_turn_event_carries_full_chunk_records(env):
    _seed_memory()
    events = []
    _run(events)

    turn = _turn(events, "consideration", "alpha")
    chunk = turn["rag"]["chunks"][0]
    assert chunk["chunk_id"] == "alpha-01"
    assert "Alpha defends the harbour levy" in chunk["text"]
    assert turn["rag"]["memory_count"] == 1
    assert turn["memory"] == [turn["rag"]]


def test_a_statement_gate_sees_the_token_capital(env, monkeypatch):
    _seed_memory()
    monkeypatch.setenv("TALOS_RAG_MIN_TOKEN_CAPITAL", str(10 ** 9))

    events = []
    _run(events)

    statement = _turn(events, "statement", "alpha")
    assert statement["rag"]["reason"] == "low-token-capital"
    assert statement["memory"] == [statement["rag"]]
    assert statement["rag"]["chunks"] == []


def test_a_run_without_memory_uses_the_persona_notes_verbatim(env):
    stub, _ = env
    events = []
    _run(events)

    assert all(event["rag"]["used"] is False
               for event in events if event["type"] == "turn")
    for payload in stub.state.requests:
        assert "[SYSTEM CONTEXT" not in payload["messages"][0]["content"]


def test_a_retrieval_error_does_not_fail_the_run(env):
    stub, _ = env
    for agent_id in ("alpha", "beta", "gamma"):
        path = agent_store_path("alice", agent_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("not a directory", encoding="utf-8")

    events = []
    _run(events)

    final = next(event for event in events if event["type"] == "final")
    assert final["ok"] is True
    assert final["status"] == "complete"
    rag = [event["rag"] for event in events if event["type"] == "turn"]
    assert rag and all(item["reason"] == "error" for item in rag)
    assert all(item["error"] for item in rag)
    for payload in stub.state.requests:
        assert "[SYSTEM CONTEXT" not in payload["messages"][0]["content"]
