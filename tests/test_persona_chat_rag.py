"""Persona chat with retrieved memory.

The endpoint runs the real vault loader, the real gate, the real store and
the real trace serializer; only the LLM is the scripted SDK stand-in (the
transport is streaming, which the loopback server does not serve). These
tests pin the behaviours that matter: a persona with memory gets its beliefs
in the system prompt and an automatic trace, a persona without memory is
told so and keeps its own prompt intact, and a broken store is reported in
the final envelope while the turn still answers.
"""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app import app  # noqa: E402

import src.auth_keys  # noqa: E402,F401 — the patched lookup target
import src.config  # noqa: E402,F401 — the patched project root

from talos_src.core.rag.ingest import ingest_file  # noqa: E402
from talos_src.core.rag.vector_store import (  # noqa: E402
    agent_store_path,
    reset_stores,
)

CLIENT = TestClient(app)
URL = "/api/discourse/canvas-agent-chat"
DATA = Path(__file__).parent / "data" / "dummy_persona_stances.json"

VANCE_PROMPT = """You are Dr. Eleanor Vance, an independent education
analyst. You argue from evidence and you defend public schooling."""

AGENT_B_PROMPT = """You are Test Agent B, a fiscal conservative.
You demand a revenue line before every new commitment."""

ND_PROMPT = """You are the New Democracy party analyst.
Argue from the centre-right profile in the parliamentary record."""


def _note(agent_id: str, title: str, prompt: str) -> str:
    return f"""---
type: agent-workflow-node
agent_id: {agent_id}
pipeline: parliamentary_deliberation
title: {title}
model: test-model
temperature: 0.3
---

{prompt}
"""


NOTES = {
    "dr_eleanor_vance": _note("dr_eleanor_vance", "Eleanor Vance",
                              VANCE_PROMPT),
    "test_agent_b": _note("test_agent_b", "Test Agent B", AGENT_B_PROMPT),
    "nd_party_agent": _note("nd_party_agent", "New Democracy", ND_PROMPT),
}


@pytest.fixture
def project_root(tmp_path, monkeypatch):
    from src.config import config as dh_config

    monkeypatch.setattr(dh_config, "project_root", tmp_path)
    yield tmp_path
    reset_stores()


@pytest.fixture
def vault(project_root):
    path = (project_root / "data" / "users" / "alice" / "projects" / "thesis"
            / "Verse" / "02.research_vault")
    path.mkdir(parents=True)
    for agent_id, text in NOTES.items():
        (path / f"{agent_id}.md").write_text(text, encoding="utf-8")
    return path


class _ScriptedStream:
    def __init__(self, deltas):
        self.chunks = [
            SimpleNamespace(choices=[SimpleNamespace(delta=delta)])
            for delta in deltas
        ]
        self.closed = False

    def __iter__(self):
        return iter(self.chunks)

    def close(self):
        self.closed = True


def _delta(text):
    return SimpleNamespace(content=text, tool_calls=None)


class FakeOpenAI:
    def __init__(self, script):
        self.script = list(script)
        self.requests = []
        outer = self

        class _Completions:
            def create(self, **kwargs):
                outer.requests.append(kwargs)
                item = outer.script.pop(0)
                if isinstance(item, Exception):
                    raise item
                return item

        self.chat = SimpleNamespace(completions=_Completions())


@pytest.fixture
def fake_llm(monkeypatch):
    def _install(script):
        fake = FakeOpenAI(script)
        monkeypatch.setattr("openai.OpenAI",
                            lambda api_key, base_url: fake)
        monkeypatch.setattr("src.auth_keys.resolve_api_key",
                            lambda *args, **kwargs: "test-key")
        monkeypatch.setattr("src.auth_keys.resolve_llm_provider",
                            lambda *args, **kwargs: "deepseek")
        return fake
    return _install


def _stream_text(text):
    return _ScriptedStream([_delta(text)])


def _post(user_message, agent_id, history=None):
    response = CLIENT.post(URL, json={
        "user_id": "alice",
        "project_id": "thesis",
        "agent_id": agent_id,
        "user_message": user_message,
        "history": list(history or []),
    })
    assert response.status_code == 200
    return [json.loads(line) for line in response.text.splitlines()
            if line.strip()]


def test_a_counterargument_turn_carries_the_personas_beliefs(
        vault, project_root, fake_llm):
    ingest_file(user_id="alice", path=DATA)
    fake = fake_llm([_stream_text("The budget restores per-pupil funding.")])

    lines = _post("The budget is reckless — defend your vote.",
                  agent_id="dr_eleanor_vance")

    system = fake.requests[0]["messages"][0]["content"]
    assert "[SYSTEM CONTEXT - RETRIEVED PERSONA BELIEFS]:" in system
    assert "restores per-pupil funding" in system
    assert system.startswith(VANCE_PROMPT)
    final = lines[-1]
    assert final["ok"] is True
    assert final["rag"]["used"] is True
    assert final["rag"]["reason"] == "retrieved"
    assert [chunk["chunk_id"] for chunk in final["rag"]["chunks"]]
    assert final["memory"][0] == final["rag"]


def test_a_persona_without_memory_is_told_it_has_none(
        vault, project_root, fake_llm):
    fake = fake_llm([_stream_text("Hello.")])

    lines = _post("Who are you?", agent_id="nd_party_agent")

    system = fake.requests[0]["messages"][0]["content"]
    assert system.startswith(ND_PROMPT)
    assert "[MEMORY STATUS]:" in system
    assert "No personal archive is connected to you" in system
    rag = lines[-1]["rag"]
    assert rag["used"] is False
    assert rag["reason"] == "no-memory"
    assert rag["chunks"] == []
    assert rag["error"] == ""


def test_a_broken_store_is_reported_and_the_turn_still_answers(
        vault, project_root, fake_llm):
    path = agent_store_path("alice", "dr_eleanor_vance")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("not a directory", encoding="utf-8")
    fake = fake_llm([_stream_text("Still answering.")])

    lines = _post("Defend the budget.", agent_id="dr_eleanor_vance")

    final = lines[-1]
    assert final["ok"] is True
    assert final["reply"] == "Still answering."
    assert final["rag"]["used"] is False
    assert final["rag"]["reason"] == "error"
    assert final["rag"]["error"]
    assert final["rag"]["memory_count"] is None
    system = fake.requests[0]["messages"][0]["content"]
    assert system.startswith(VANCE_PROMPT)
    assert "could not be checked" in system
    assert "[SYSTEM CONTEXT" not in system


def test_a_flow_control_turn_inherits_the_previous_question(
        vault, project_root, fake_llm):
    ingest_file(user_id="alice", path=DATA)
    fake = fake_llm([_stream_text("As I said, I defend the budget.")])
    prior = "The budget is reckless — defend your vote."

    lines = _post(
        "continue", agent_id="dr_eleanor_vance",
        history=[
            {"role": "user", "content": prior},
            {"role": "assistant",
             "content": "The budget creates teacher posts."},
        ])

    rag = lines[-1]["rag"]
    assert rag["used"] is True
    assert rag["reason"] == "retrieved"
    assert rag["query"] == "continue"
    assert rag["effective_query"] == prior
    assert rag["query_inherited"] is True
    system = fake.requests[0]["messages"][0]["content"]
    assert "[SYSTEM CONTEXT - RETRIEVED PERSONA BELIEFS]:" in system


def test_a_flow_control_turn_without_history_skips_retrieval(
        vault, project_root, fake_llm):
    ingest_file(user_id="alice", path=DATA)
    fake = fake_llm([_stream_text("There is nothing to continue yet.")])

    lines = _post("continue", agent_id="dr_eleanor_vance")

    rag = lines[-1]["rag"]
    assert rag["used"] is False
    assert rag["reason"] == "flow-control-skip"
    assert rag["chunks"] == []
    assert rag["query"] == "continue"
    assert rag["query_inherited"] is False
    system = fake.requests[0]["messages"][0]["content"]
    assert "[SYSTEM CONTEXT" not in system
    assert "no new archive search was needed" in system


def test_one_personas_memory_never_reaches_another(
        vault, project_root, fake_llm):
    ingest_file(user_id="alice", path=DATA)
    fake = fake_llm([_stream_text("I will abstain.")])

    lines = _post("Defend the education budget.",
                  agent_id="test_agent_b")

    final = lines[-1]
    assert final["rag"]["used"] is True
    assert all(chunk["chunk_id"].startswith("agentb-")
               for chunk in final["rag"]["chunks"])
    system = fake.requests[0]["messages"][0]["content"]
    assert "restores per-pupil funding" not in system
