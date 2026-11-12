"""Branching turns carry the same memory trace the chat streams.

The report is the audit record for a counterfactual run, so a turn has to
say what retrieval did, with the full chunk records, not only a list of ids.
The agents block names the note a prompt editor would write and how much
memory each agent actually has.
"""

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402,F401 — binds talos_src

from src.config import config as dh_config  # noqa: E402
from talos_src.core.experiment.branching import (  # noqa: E402
    BRANCH_A,
    Completion,
    run_experiment,
)
from talos_src.core.rag.schemas import (  # noqa: E402
    MemoryChunk,
    RetrievalContext,
    RetrievedChunk,
)
from talos_src.core.rag.settings import RagSettings  # noqa: E402
from talos_src.core.rag.vector_store import (  # noqa: E402
    agent_store_path,
    get_store,
    reset_stores,
)
from talos_src.core.vault.agents import VaultAgent  # noqa: E402

NOTE = """---
type: agent-workflow-node
agent_id: {agent_id}
title: {agent_id}
model: test-model
temperature: 0.3
---

You are {agent_id}.
"""


def _agent(agent_id: str, prompt: str) -> VaultAgent:
    return VaultAgent(agent_id=agent_id, label=agent_id.upper(),
                      model="test-model", temperature=0.3,
                      system_prompt=prompt,
                      pipeline="dialogue_experiment")


class FakeProvider:
    def __init__(self) -> None:
        self.calls = []

    def complete_for(self, agent):
        def complete(system: str, user: str, temperature: float):
            self.calls.append({"agent": agent.agent_id, "system": system,
                               "user": user, "temperature": temperature})
            return Completion(text=f"reply-{agent.agent_id}-{len(self.calls)}",
                              prompt_tokens=10, completion_tokens=5)
        return complete


def _context(agent_id: str, *, used=True, chunks=("chunk-1",), count=5):
    return RetrievalContext(
        agent_id=agent_id, query="q", used=used,
        reason="retrieved" if used else "no-memory",
        memory_count=count,
        chunks=[RetrievedChunk(chunk_id=chunk_id, agent_id=agent_id,
                               topic="t", stance="s", text="belief",
                               score=0.9, metadata={})
                for chunk_id in chunks])


def _consult(contexts):
    queries = []

    def consult(**kwargs):
        queries.append(kwargs)
        return contexts.get(
            kwargs["agent_id"],
            RetrievalContext(agent_id=kwargs["agent_id"],
                             reason="no-memory"))

    consult.queries = queries
    return consult


def _run(provider, consult, **overrides):
    kwargs = dict(
        user_id="alice", project_id="thesis",
        topic="Public resource allocation",
        agents=[_agent("alpha", "You are Alpha."),
                _agent("beta", "You are Beta.")],
        turns_per_agent=1, branch_steps=1,
        event_a="EVENT-A: 15% cut to education.",
        event_b="EVENT-B: 50M grant for education.",
        temperature=0.0, settings=RagSettings(),
        complete_for=provider.complete_for, consult_memory=consult,
        embed=lambda text: [1.0, 0.0],
        clock=lambda: 0.0)
    kwargs.update(overrides)
    return run_experiment(**kwargs)


def test_each_branch_turn_records_its_trace_and_query():
    provider = FakeProvider()
    consult = _consult({"alpha": _context("alpha", chunks=("a-1",))})

    report = _run(provider, consult)

    record = report["branches"][BRANCH_A]["turns"][0]
    assert record["memory"]["via"] == "automatic"
    assert record["rag_query"]
    assert record["rag_used"] is True
    assert record["rag_used"] == record["memory"]["used"]
    assert record["memory_count"] == record["memory"]["memory_count"] == 5
    assert record["rag_chunks"][0]["chunk_id"] == "a-1"
    assert record["rag_chunks_retrieved"] == ["a-1"]
    # Every baseline turn carries the same shape, not only branch turns.
    baseline = report["baseline"]["turns"][0]
    assert baseline["memory"]["via"] == "automatic"


def test_report_agents_carry_note_and_count(tmp_path, monkeypatch):
    monkeypatch.setattr(dh_config, "project_root", tmp_path)
    library = tmp_path / "data" / "users" / "alice" / "agents"
    for agent_id in ("alpha", "beta"):
        folder = library / agent_id
        folder.mkdir(parents=True)
        (folder / "agent.md").write_text(
            NOTE.format(agent_id=agent_id), encoding="utf-8")
    get_store(agent_store_path("alice", "alpha")).replace_agent(
        "alpha", [MemoryChunk(chunk_id="alpha-01", agent_id="alpha",
                              topic="Harbour", stance="for",
                              text="Alpha defends the levy.",
                              metadata={})])
    try:
        provider = FakeProvider()
        report = _run(provider, _consult({}))

        for agent in report["agents"].values():
            assert agent["agent_id"]
            assert agent["note"].endswith(".md")
            assert agent["memory_count"] >= 0
        assert report["agents"]["alpha"]["memory_count"] == 1
        assert report["agents"]["beta"]["memory_count"] == 0
    finally:
        reset_stores()


def test_a_vault_only_agent_reports_the_note_its_prompt_came_from(
        tmp_path, monkeypatch):
    monkeypatch.setattr(dh_config, "project_root", tmp_path)
    vault = (tmp_path / "data" / "users" / "alice" / "projects" / "thesis"
             / "Verse" / "02.research_vault")
    vault.mkdir(parents=True)
    (vault / "alpha.md").write_text(NOTE.format(agent_id="alpha"),
                                    encoding="utf-8")
    try:
        report = _run(FakeProvider(), _consult({}))

        note = report["agents"]["alpha"]["note"]
        assert note.endswith("alpha.md")
        assert str(vault) in note
    finally:
        reset_stores()


def test_an_unreadable_store_reports_an_unknown_count(tmp_path, monkeypatch):
    monkeypatch.setattr(dh_config, "project_root", tmp_path)
    path = agent_store_path("alice", "alpha")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("not a directory", encoding="utf-8")
    try:
        provider = FakeProvider()
        report = _run(provider, _consult({}))

        assert report["agents"]["alpha"]["memory_count"] is None
        assert report["agents"]["alpha"]["note"] == ""
    finally:
        reset_stores()


def test_a_memory_error_is_a_trace_not_a_failed_run():
    provider = FakeProvider()

    def broken(**kwargs):
        raise RuntimeError("store locked")

    report = _run(provider, broken)

    record = report["baseline"]["turns"][0]
    assert record["memory"]["reason"] == "error"
    assert "store locked" in record["memory"]["error"]
    assert record["rag_used"] is False
    assert record["utterance_text"].startswith("reply-")
