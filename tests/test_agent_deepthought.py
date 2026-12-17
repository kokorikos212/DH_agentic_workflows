"""DeepThinking on the Talos general agent endpoint (``/api/agent``).

The general agent (root supervisor Chat-Gini and its sub-agents) runs the
same slow System-2 protocol as persona chat: it defaults on, accepts the
shared ``deep_thought`` / ``thinking_tier`` / ``reasoning_depth`` fields,
sends ``enable_thinking`` (and ``reasoning_effort``) to the configured LLM
endpoint, keeps the private trace out of the reply, and returns the
``deep_thought`` envelope the SPA renders in the corner of the chat.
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

import src.auth_keys  # noqa: E402,F401 — patched lookup target
import src.config  # noqa: E402,F401 — patched project root

from talos_src.core.agent.deepthought import (  # noqa: E402
    DeepThoughtConfig,
    apply_protocol,
)
from talos_src.core.agent.persona_prompt_compiler import (  # noqa: E402
    resolve_thinking_policy,
)

CLIENT = TestClient(app)
URL = "/api/agent"


class _Delta:
    def __init__(self, *, content=None, reasoning=None, tool_calls=None):
        self.content = content
        self.reasoning_content = reasoning
        self.tool_calls = tool_calls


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


class FakeOpenAI:
    """Scripted streaming client recording every completion request."""

    def __init__(self, deltas):
        self.deltas = list(deltas)
        self.requests = []
        outer = self

        class _Completions:
            def create(self, **kwargs):
                outer.requests.append(kwargs)
                return _ScriptedStream(outer.deltas)

        self.chat = SimpleNamespace(completions=_Completions())


@pytest.fixture
def fake_llm(monkeypatch):
    def _install(deltas=None):
        fake = FakeOpenAI(deltas or [_Delta(content="Done.")])
        monkeypatch.setattr("openai.OpenAI",
                            lambda api_key, base_url: fake)
        monkeypatch.setattr("src.auth_keys.resolve_api_key",
                            lambda *args, **kwargs: "test-key")
        monkeypatch.setattr("src.auth_keys.resolve_llm_provider",
                            lambda *args, **kwargs: "deepseek")
        return fake
    return _install


def _post(message, **extra):
    response = CLIENT.post(URL, json={
        "message": message,
        "user_id": "u",
        "project_id": "p",
        **extra,
    })
    assert response.status_code == 200
    return response.json()


def _system_text(request):
    return "\n".join(
        str(message.get("content") or "")
        for message in request["messages"]
        if message.get("role") == "system"
    )


def test_the_general_agent_uses_deep_thinking_by_default(fake_llm):
    fake = fake_llm([
        _Delta(reasoning="List experiments, then report failures."),
        _Delta(content="No failed runs were found."),
    ])

    body = _post("Review my experiments and list failed runs")

    assert body["ok"] is True
    assert body["reply"] == "No failed runs were found."
    request = fake.requests[0]
    kwargs = request["extra_body"]["chat_template_kwargs"]
    assert kwargs["enable_thinking"] is True
    assert request["reasoning_effort"] == "high"
    system_prompt = _system_text(request)
    assert "DEEPTHOUGHT PROTOCOL" in system_prompt
    assert "ACTION PLAN" in system_prompt
    trace = body["deep_thought"]
    assert trace["enabled"] is True
    assert trace["tier"] == "standard"
    assert trace["thinking_budget"] == 1024
    assert "List experiments" in trace["reasoning_text"]
    assert trace["reasoning_tokens"] >= 1
    assert request["max_tokens"] >= trace["thinking_budget"] + 2048


def test_the_private_trace_never_leaks_into_the_agent_reply(fake_llm):
    fake_llm([
        _Delta(reasoning="private audit"),
        _Delta(content="<think>hidden draft</think>Visible reply."),
    ])

    body = _post("Inspect the project files")

    assert body["ok"] is True
    assert body["reply"] == "Visible reply."
    trace = body["deep_thought"]
    assert "private audit" in trace["reasoning_text"]
    assert "hidden draft" in trace["reasoning_text"]


def test_deep_thought_can_be_turned_off_per_request(fake_llm):
    fake = fake_llm([_Delta(content="Fast answer.")])

    body = _post("Inspect the project files", deep_thought=False)

    assert body["ok"] is True
    assert body["reply"] == "Fast answer."
    request = fake.requests[0]
    assert request["extra_body"]["chat_template_kwargs"][
        "enable_thinking"] is False
    assert "reasoning_effort" not in request
    assert "DEEPTHOUGHT PROTOCOL" not in _system_text(request)
    assert body["deep_thought"]["enabled"] is False


def test_an_explicit_thinking_tier_sets_the_agent_budget(fake_llm):
    fake = fake_llm([_Delta(content="Deep answer.")])

    body = _post("Compare the three scenarios and justify the trade-offs",
                 thinking_tier="deliberative")

    request = fake.requests[0]
    trace = body["deep_thought"]
    assert trace["tier"] == "deliberative"
    assert trace["thinking_budget"] == 4000
    assert request["max_tokens"] >= 4000 + 2048
    assert "B_think = 4000 tokens" in _system_text(request)


def test_flow_control_turns_downshift_to_trivial(fake_llm):
    fake = fake_llm([_Delta(content="Continuing.")])

    body = _post("continue")

    request = fake.requests[0]
    assert request["extra_body"]["chat_template_kwargs"][
        "enable_thinking"] is False
    assert body["deep_thought"]["tier"] == "trivial"
    assert body["deep_thought"]["enabled"] is False


def test_agent_stream_carries_the_deep_thought_envelope(fake_llm):
    fake_llm([
        _Delta(reasoning="streamed reasoning"),
        _Delta(content="Streamed answer."),
    ])

    response = CLIENT.post("/api/agent/stream", json={
        "message": "Summarize the active canvas",
        "user_id": "u",
        "project_id": "p",
    })
    assert response.status_code == 200
    lines = [json.loads(line) for line in response.text.splitlines()
             if line.strip()]
    final = lines[-1]
    assert final["type"] == "final"
    assert final["ok"] is True
    assert final["reply"] == "Streamed answer."
    assert final["deep_thought"]["enabled"] is True
    assert "streamed reasoning" in final["deep_thought"]["reasoning_text"]
    # The live cell reports the thought as a telemetry event too.
    thought_events = [
        line for line in lines
        if line.get("type") == "telemetry"
        and line["event"]["event_type"] == "thought"
        and line["event"]["label"] == "Model reasoning"
    ]
    assert thought_events
    assert "streamed reasoning" in (
        thought_events[0]["event"]["detail"] or {}).get("text", "")


def test_reasoning_policy_defaults_apply_to_other_chat_surfaces(monkeypatch):
    monkeypatch.delenv("LLM_DEEPTHOUGHT_ENABLED", raising=False)
    policy, use_deep = resolve_thinking_policy("Who won the budget debate?")
    assert use_deep is True
    assert policy.enabled is True
    # Agent-specific policy promotes short substantive commands to standard,
    # while flow control stays trivial.
    agent_policy, _ = resolve_thinking_policy(
        "list failed runs", promote_trivial=True)
    assert agent_policy.enabled is True
    assert agent_policy.tier == "standard"
    flow_policy, _ = resolve_thinking_policy(
        "continue", promote_trivial=True)
    assert flow_policy.enabled is False


def test_deepthought_from_env_defaults_enabled_and_has_agent_protocol(
        monkeypatch):
    monkeypatch.delenv("LLM_DEEPTHOUGHT_ENABLED", raising=False)
    config = DeepThoughtConfig.from_env()
    assert config.enabled is True
    prompt = apply_protocol("Agent charter.", language="en",
                            config=config, surface="agent")
    assert "DEEPTHOUGHT PROTOCOL" in prompt
    assert "ACTION PLAN" in prompt
    greek = apply_protocol("Οδηγίες πράκτορα.", language="el",
                           config=config, surface="agent")
    assert "ΠΡΩΤΟΚΟΛΛΟ DEEPTHOUGHT" in greek


def test_sparql_chat_accepts_the_shared_deepthought_options():
    """The SPARQL assistant chat runs slow System 2 by default and can opt out."""
    from talos_src.core.agent.sparql_assistant import ask_sparql_assistant

    requests = []

    class _Completions:
        def create(self, **kwargs):
            requests.append(kwargs)
            message = SimpleNamespace(
                content=json.dumps({
                    "query": ("PREFIX ibis: <http://purl.org/ibis#>\n"
                              "SELECT ?c WHERE { ?c a ibis:Position . }"),
                    "explanation": "Lists every position.",
                }),
                reasoning_content="private query plan",
            )
            return SimpleNamespace(
                choices=[SimpleNamespace(message=message)])

    client = SimpleNamespace(
        chat=SimpleNamespace(completions=_Completions()))
    ttl = (
        "@prefix ex: <http://example.org/ontology/> .\n"
        "@prefix ibis: <http://purl.org/ibis#> .\n"
        "ex:Claim a ibis:Position .\n"
    )

    payload = ask_sparql_assistant(
        "List every position on the graph", ttl=ttl,
        client=client, model="test-model", provider="deepseek")

    assert payload["ok"] is True
    assert payload["deep_thought"]["enabled"] is True
    assert "private query plan" in payload["deep_thought"]["reasoning_text"]
    first = requests[0]
    assert first["extra_body"]["chat_template_kwargs"][
        "enable_thinking"] is True
    assert first["reasoning_effort"] == "high"
    assert "DEEPTHOUGHT PROTOCOL" in first["messages"][0]["content"]

    # An explicit opt-out turns thinking off for the next call.
    payload = ask_sparql_assistant(
        "List every position", ttl=ttl, client=client,
        model="test-model", provider="deepseek", deep_thought=False)
    assert payload["ok"] is True
    assert requests[-1]["extra_body"]["chat_template_kwargs"][
        "enable_thinking"] is False
    assert "reasoning_effort" not in requests[-1]
