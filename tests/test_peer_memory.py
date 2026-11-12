"""A peer answers from its own archive, and says so in the trace.

A consultation is still one persona turn: the peer's own gate runs against
the peer's own store, its status block tells it what its archive did, and
the caller's chat renders that trace on the ``received`` leg. The caller's
memory is never used for the peer's answer.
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

from talos_src.core.agent.peer_messages import PeerReply, peer_reply  # noqa: E402
from talos_src.core.rag.schemas import MemoryChunk  # noqa: E402
from talos_src.core.rag.vector_store import (  # noqa: E402
    agent_store_path,
    get_store,
    reset_stores,
)
from talos_src.core.vault.agents import load_agents  # noqa: E402

CLIENT = TestClient(app)
URL = "/api/discourse/canvas-agent-chat"

ZOE_PROMPT = "You are Zoe. Argue from the public record."
VANCE_PROMPT = "You are Dr. Eleanor Vance, an independent analyst."
PLAIN_PROMPT = "You are plain. Answer from the note only."


def _note(agent_id: str, title: str, prompt: str) -> str:
    return (f"---\ntype: agent-workflow-node\nagent_id: {agent_id}\n"
            f"title: {title}\nmodel: peer-model\ntemperature: 0.3\n---\n\n"
            f"{prompt}\n")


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


class _ScriptedStream:
    def __init__(self, deltas):
        self.chunks = [
            SimpleNamespace(choices=[SimpleNamespace(delta=delta)])
            for delta in deltas
        ]

    def __iter__(self):
        return iter(self.chunks)

    def close(self):
        pass


def _delta(text):
    return SimpleNamespace(content=text, tool_calls=None)


def _tool_delta(arguments, *, call_id="call_1"):
    return SimpleNamespace(
        content=None,
        tool_calls=[SimpleNamespace(
            index=0, id=call_id,
            function=SimpleNamespace(
                name="send_message_to_agent", arguments=arguments))],
    )


def _completion(text):
    return SimpleNamespace(choices=[SimpleNamespace(
        message=SimpleNamespace(content=text, tool_calls=None))])


@pytest.fixture
def env(tmp_path, monkeypatch):
    from src.config import config as dh_config

    monkeypatch.setattr(dh_config, "project_root", tmp_path)
    vault = (tmp_path / "data" / "users" / "alice" / "projects" / "thesis"
             / "Verse" / "02.research_vault")
    vault.mkdir(parents=True)
    (vault / "zoe.md").write_text(
        _note("zoe", "Zoe", ZOE_PROMPT), encoding="utf-8")
    (vault / "vance.md").write_text(
        _note("vance", "Vance", VANCE_PROMPT), encoding="utf-8")
    (vault / "plain.md").write_text(
        _note("plain", "Plain", PLAIN_PROMPT), encoding="utf-8")
    get_store(agent_store_path("alice", "zoe")).replace_agent("zoe", [
        MemoryChunk(chunk_id="zoe-edu-01", agent_id="zoe",
                    topic="Education", stance="for",
                    text="Education funding must be restored to 2019 levels.",
                    metadata={"source": "speech"}),
        MemoryChunk(chunk_id="zoe-tax-01", agent_id="zoe", topic="Tax",
                    stance="against",
                    text="The levy falls hardest on salaried workers.",
                    metadata={"source": "speech"}),
    ])
    agents = {agent.agent_id: agent
              for agent in load_agents(vault, user_id="alice")}
    yield {"agents": agents, "vault": vault}
    reset_stores()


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


def test_a_peer_with_memory_is_told_about_it(env, fake_llm):
    fake = fake_llm([_completion("  My record is clear.  ")])

    reply = peer_reply(
        fake, peer=env["agents"]["zoe"], model="peer-model",
        sender=env["agents"]["vance"],
        message="What is your position on education funding?",
        user_id="alice")

    system = fake.requests[0]["messages"][0]["content"]
    assert "personal archive" in system.lower()
    assert "education funding" in system.lower()
    assert isinstance(reply, PeerReply)
    assert reply.text == "My record is clear."
    assert reply.memory[0]["reason"] == "retrieved"
    assert reply.memory[0]["memory_count"] == 2


def test_a_peer_without_memory_is_told_it_has_none(env, fake_llm):
    fake = fake_llm([_completion("I answer from my note.")])

    reply = peer_reply(
        fake, peer=env["agents"]["plain"], model="peer-model",
        sender=env["agents"]["vance"],
        message="What is your position on education funding?",
        user_id="alice")

    assert "No personal archive is connected" in (
        fake.requests[0]["messages"][0]["content"])
    assert reply.memory[0]["reason"] == "no-memory"
    assert reply.memory[0]["memory_count"] == 0


def test_the_peer_query_includes_the_last_two_turns(env, fake_llm):
    fake = fake_llm([_completion("Reply.")])

    reply = peer_reply(
        fake, peer=env["agents"]["zoe"], model="peer-model",
        sender=env["agents"]["vance"], message="CURRENT",
        user_id="alice", history=[
            {"role": "user", "content": "ONE"},
            {"role": "assistant", "content": "TWO"},
            {"role": "user", "content": "THREE"},
        ])

    query = reply.memory[0]["query"]
    assert "CURRENT" in query
    assert "TWO" in query
    assert "ONE" not in query


def test_the_received_leg_carries_the_peers_trace(env, fake_llm):
    fake = fake_llm([
        _ScriptedStream([_tool_delta(json.dumps({
            "agent_id": "zoe",
            "message": "What is your position on education funding?"}))]),
        _completion("Education must be funded."),
        _ScriptedStream([_delta("I asked Zoe.")]),
    ])

    response = CLIENT.post(URL, json={
        "user_id": "alice", "project_id": "thesis", "agent_id": "vance",
        "user_message": "Ask Zoe about education.", "history": [],
    })
    assert response.status_code == 200
    lines = [json.loads(line) for line in response.text.splitlines()
             if line.strip()]
    messages = [line for line in lines if line["type"] == "agent_message"]
    sent, received = messages[0], messages[1]

    assert "memory" not in sent
    assert received["memory"][0]["via"] == "automatic"
    assert received["memory"][0]["reason"] == "retrieved"
    assert all("chunks" in trace for trace in received["memory"])
