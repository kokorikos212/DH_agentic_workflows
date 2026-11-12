"""Chat streams what memory did: the automatic trace and the bound tool.

The automatic search arrives after ``start`` and before the first token, so
the interrogation panel can show the agent consulting its archive while the
reply is being written. A model that wants more can call the bound tool; each
call emits its own trace before the tool result, and the budget is finite.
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

from talos_src.core.agent.tools.rag_tools import (  # noqa: E402
    MEMORY_TOOL_NAME,
)
from talos_src.core.rag.schemas import MemoryChunk  # noqa: E402
from talos_src.core.rag.vector_store import (  # noqa: E402
    agent_store_path,
    get_store,
    reset_stores,
)

CLIENT = TestClient(app)
URL = "/api/discourse/canvas-agent-chat"

ZOE_PROMPT = "You are Zoe. Argue from the public record."
PEER_PROMPT = "You are a peer. Offer a second view."


def _note(agent_id: str, title: str, prompt: str) -> str:
    return (f"---\ntype: agent-workflow-node\nagent_id: {agent_id}\n"
            f"title: {title}\nmodel: test-model\ntemperature: 0.2\n---\n\n"
            f"{prompt}\n")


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


class FakeOpenAI:
    def __init__(self, script):
        self.script = list(script)
        self.requests = []
        outer = self

        class _Completions:
            def create(self, **kwargs):
                outer.requests.append(kwargs)
                return outer.script.pop(0)

        self.chat = SimpleNamespace(completions=_Completions())


def _delta(text):
    return SimpleNamespace(content=text, tool_calls=None)


def _text_stream(text):
    return _ScriptedStream([_delta(text)])


def _tool_stream(arguments, *, call_id="call_mem", name=MEMORY_TOOL_NAME):
    return _ScriptedStream([SimpleNamespace(
        content=None,
        tool_calls=[SimpleNamespace(
            index=0, id=call_id,
            function=SimpleNamespace(name=name, arguments=arguments))],
    )])


@pytest.fixture
def env(tmp_path, monkeypatch):
    from src.config import config as dh_config

    monkeypatch.setattr(dh_config, "project_root", tmp_path)
    vault = (tmp_path / "data" / "users" / "alice" / "projects" / "thesis"
             / "Verse" / "02.research_vault")
    vault.mkdir(parents=True)
    (vault / "zoe.md").write_text(
        _note("zoe", "Zoe", ZOE_PROMPT), encoding="utf-8")
    (vault / "peer.md").write_text(
        _note("peer", "Peer", PEER_PROMPT), encoding="utf-8")

    get_store(agent_store_path("alice", "zoe")).replace_agent("zoe", [
        MemoryChunk(chunk_id="zoe-01", agent_id="zoe", topic="Education",
                    stance="for",
                    text="Education funding must be restored to 2019 levels.",
                    metadata={"source": "speech"}),
        MemoryChunk(chunk_id="zoe-02", agent_id="zoe", topic="Tax",
                    stance="against",
                    text="The levy falls hardest on salaried workers.",
                    metadata={"source": "speech"}),
    ])

    fake = FakeOpenAI([])
    monkeypatch.setattr("openai.OpenAI", lambda api_key, base_url: fake)
    monkeypatch.setattr("src.auth_keys.resolve_api_key",
                        lambda *args, **kwargs: "test-key")
    monkeypatch.setattr("src.auth_keys.resolve_llm_provider",
                        lambda *args, **kwargs: "deepseek")
    yield {"fake": fake, "vault": vault, "root": tmp_path}
    reset_stores()


def _stream(env, message, *, agent_id="zoe", script=()):
    env["fake"].script = list(script)
    response = CLIENT.post(URL, json={
        "user_id": "alice", "project_id": "thesis", "agent_id": agent_id,
        "user_message": message, "history": [],
    })
    assert response.status_code == 200
    return [json.loads(line) for line in response.text.splitlines()
            if line.strip()]


def test_the_automatic_trace_arrives_between_start_and_first_delta(env):
    events = _stream(env, "Do you have access to a database?",
                     script=[_text_stream("I do.")])

    types = [event["type"] for event in events]
    assert types.index("memory_search") < types.index("delta")
    trace = events[types.index("memory_search")]["trace"]
    assert trace["via"] == "automatic"
    assert trace["reason"] in {"low-relevance", "retrieved"}
    assert trace["memory_count"] == 2


def test_memory_search_envelopes_carry_the_run_id(env):
    """The dock groups traces by turn; the turn id is the run id."""
    events = _stream(
        env, "What is your record on education?",
        script=[_tool_stream(json.dumps({"query": "education"})),
                _text_stream("As the record shows.")])

    start = next(event for event in events if event["type"] == "start")
    searches = [event for event in events
                if event["type"] == "memory_search"]
    assert [event["trace"]["via"] for event in searches] == [
        "automatic", "tool"]
    assert [event["run_id"] for event in searches] == [start["run_id"]] * 2


def test_final_carries_rag_and_every_trace(env):
    final = _stream(env, "education", script=[_text_stream("Yes.")])[-1]

    assert final["rag"] == final["memory"][0]
    assert all("chunks" in trace for trace in final["memory"])


def test_disabled_prompt_is_unchanged_and_traced(monkeypatch, env):
    monkeypatch.setenv("TALOS_RAG_ENABLED", "false")

    events = _stream(env, "hello", script=[_text_stream("Hello.")])

    assert env["fake"].requests[0]["messages"][0]["content"] == ZOE_PROMPT
    assert events[1]["type"] == "memory_search"
    assert events[1]["trace"]["reason"] == "disabled"


def test_a_memory_tool_call_emits_a_tool_trace_and_result(env):
    events = _stream(
        env, "What is your record on education?",
        script=[_tool_stream(json.dumps({"query": "education"})),
                _text_stream("As the record shows.")])

    tool_traces = [event for event in events
                   if event.get("trace", {}).get("via") == "tool"]
    assert len(tool_traces) == 1
    assert tool_traces[0]["trace"]["chunks"]
    assert tool_traces[0]["trace"]["chunks"][0]["chunk_id"] == "zoe-01"
    assert any(message["role"] == "tool"
               for message in env["fake"].requests[1]["messages"])


def test_the_tool_budget_is_enforced(monkeypatch, env):
    monkeypatch.setenv("TALOS_RAG_MAX_TOOL_CALLS", "2")
    script = [_tool_stream(json.dumps({"query": f"education {index}"}),
                           call_id=f"call_{index}")
              for index in range(4)] + [_text_stream("Done.")]

    events = _stream(env, "Search again.", script=script)

    tool_traces = [event for event in events
                   if event.get("trace", {}).get("via") == "tool"]
    assert len(tool_traces) == 2
    final = events[-1]
    assert final["type"] == "final" and final["ok"] is True
    limit_results = [
        message for request in env["fake"].requests
        for message in request["messages"]
        if message.get("role") == "tool"
        and "limit reached" in message.get("content", "")]
    assert limit_results
