"""Operator gating: only chat-gini (or a system_operator role) gets MCP tools.

The LLM and the MCP bridge are scripted stand-ins; everything else — vault
loading, the library overlay, the persona-chat loop, tool dispatch, envelopes
and cleanup — runs through production code.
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

from talos_src.core.agent.mcp_bridge import (  # noqa: E402
    McpOperatorBridgeError,
)
from talos_src.core.agent.persona_chat import is_operator_agent  # noqa: E402

CLIENT = TestClient(app)
URL = "/api/discourse/canvas-agent-chat"

OPERATOR_PROMPT = (
    "You are Chat-Gini, the platform operator for the Talos studio.")
PEER_PROMPT = "You are the peer persona."
ND_PROMPT = "You are the New Democracy analyst."

CARD = (PROJECT_ROOT / "data" / "users" / "Panos" / "agents" / "chat_gini"
        / "agent.md")


def _note(agent_id: str, title: str, prompt: str, *, role: str = "",
          model: str = "test-model", temperature: str = "0.2") -> str:
    role_line = f"role: {role}\n" if role else ""
    return (
        f"---\ntype: agent-workflow-node\nagent_id: {agent_id}\n"
        f"title: {title}\nmodel: {model}\ntemperature: {temperature}\n"
        f"{role_line}---\n\n{prompt}\n")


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


def _text_stream(text):
    return _ScriptedStream([_delta(text)])


def _tool_stream(arguments, *, name="read_project_file", call_id="call_1"):
    return _ScriptedStream([SimpleNamespace(
        content=None,
        tool_calls=[SimpleNamespace(
            index=0, id=call_id,
            function=SimpleNamespace(name=name, arguments=arguments))],
    )])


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


class FakeOperatorBridge:
    """Scripted bridge: records construction, calls, and cleanup."""

    instances = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.calls = []
        self.opened = False
        self.closed = False
        self.health_text = (
            "server:\n  name: talos-operator\n"
            "studio:\n  port: 7860\n  reachable: true\n"
            "env:\n  file: .env\n")
        self._tools = [{
            "type": "function",
            "function": {
                "name": "read_project_file",
                "description": "Read a repository file.",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                },
            },
        }]
        FakeOperatorBridge.instances.append(self)

    def open(self):
        self.opened = True
        return self

    @property
    def tools(self):
        return list(self._tools)

    def handles(self, name):
        return name == "read_project_file"

    def call_tool(self, name, arguments):
        self.calls.append((name, arguments))
        if name != "read_project_file":
            raise McpOperatorBridgeError(f"unknown operator tool: {name}")
        payload = json.loads(arguments)
        return f"contents of {payload['path']}"

    def close(self):
        self.closed = True


class FailingOperatorBridge(FakeOperatorBridge):
    def open(self):
        raise McpOperatorBridgeError("boom")


@pytest.fixture
def fake_bridge(monkeypatch):
    from talos_src.core.agent import mcp_bridge

    FakeOperatorBridge.instances.clear()
    monkeypatch.setattr(mcp_bridge, "SyncMcpOperatorBridge",
                        FakeOperatorBridge)
    return FakeOperatorBridge


@pytest.fixture
def project_root(tmp_path, monkeypatch):
    from src.config import config as dh_config

    monkeypatch.setattr(dh_config, "project_root", tmp_path)
    return tmp_path


@pytest.fixture
def vault(project_root):
    path = (project_root / "data" / "users" / "alice" / "projects" / "thesis"
            / "Verse" / "02.research_vault")
    path.mkdir(parents=True)
    (path / "peer_agent.md").write_text(
        _note("peer_agent", "Peer", PEER_PROMPT), encoding="utf-8")
    (path / "nd_party_agent.md").write_text(
        _note("nd_party_agent", "New Democracy", ND_PROMPT),
        encoding="utf-8")
    return path


def _write_library_card(project_root, agent_id="chat_gini",
                        role="system_operator"):
    note = (project_root / "data" / "users" / "alice" / "agents"
            / agent_id / "agent.md")
    note.parent.mkdir(parents=True)
    note.write_text(
        _note(agent_id, "Chat-Gini", OPERATOR_PROMPT, role=role),
        encoding="utf-8")
    return note


def _post(agent_id="chat_gini", user_message="Read README.md"):
    response = CLIENT.post(URL, json={
        "user_id": "alice",
        "project_id": "thesis",
        "agent_id": agent_id,
        "user_message": user_message,
        "history": [],
    })
    assert response.status_code == 200
    return [json.loads(line) for line in response.text.splitlines()
            if line.strip()]


def _final(lines):
    assert lines and lines[-1]["type"] == "final"
    return lines[-1]


def _tool_names(request):
    return {tool["function"]["name"] for tool in request.get("tools") or []}


# ── Gating ──────────────────────────────────────────────────────────────────


def test_is_operator_agent_accepts_id_or_role():
    assert is_operator_agent(SimpleNamespace(agent_id="chat_gini", role=""))
    assert is_operator_agent(
        SimpleNamespace(agent_id="someone", role="system_operator"))
    assert is_operator_agent(
        SimpleNamespace(agent_id="someone", role=" System_Operator "))
    assert not is_operator_agent(
        SimpleNamespace(agent_id="nd_party_agent", role=""))
    assert not is_operator_agent(
        SimpleNamespace(agent_id="someone", role="parliamentarian"))


def test_regular_persona_never_opens_the_operator_bridge(
        fake_llm, project_root, vault, monkeypatch):
    from talos_src.core.agent import mcp_bridge

    class ExplodingBridge:
        def __init__(self, *args, **kwargs):
            raise AssertionError("the operator bridge must not be built")

    monkeypatch.setattr(mcp_bridge, "SyncMcpOperatorBridge", ExplodingBridge)
    fake = fake_llm([_text_stream("I am the New Democracy analyst.")])

    lines = _post(agent_id="nd_party_agent", user_message="Who are you?")

    assert _final(lines)["ok"] is True
    # The vault has a peer, so the standard peer tool is still there; no MCP
    # operator tool is ever added to a parliamentary persona.
    assert _tool_names(fake.requests[0]) == {"send_message_to_agent"}


# ── Operator turns ─────────────────────────────────────────────────────────


def test_chat_gini_gets_operator_tools_health_and_tool_results(
        fake_llm, project_root, vault, fake_bridge):
    _write_library_card(project_root)
    fake = fake_llm([
        _tool_stream(json.dumps({"path": "README.md"})),
        _text_stream("Read it."),
    ])

    lines = _post(agent_id="chat_gini", user_message="Read README.md")

    assert [line["type"] for line in lines] == [
        "start", "memory_search", "delta", "final",
    ]
    assert _final(lines)["ok"] is True
    assert _final(lines)["reply"] == "Read it."

    bridge = fake_bridge.instances[0]
    assert bridge.opened is True
    assert bridge.closed is True
    assert bridge.calls == [
        ("read_project_file", '{"path": "README.md"}')]

    first = fake.requests[0]
    assert _tool_names(first) == {
        "send_message_to_agent", "read_project_file"}
    system_prompt = first["messages"][0]["content"]
    assert OPERATOR_PROMPT in system_prompt
    assert "[OPERATOR ENVIRONMENT — live]" in system_prompt
    assert "name: talos-operator" in system_prompt

    tool_result = fake.requests[1]["messages"][-1]
    assert tool_result["role"] == "tool"
    payload = json.loads(tool_result["content"])
    assert payload == {
        "ok": True,
        "tool": "read_project_file",
        "output": "contents of README.md",
    }


def test_role_system_operator_alone_activates_the_bridge(
        fake_llm, project_root, vault, fake_bridge):
    _write_library_card(project_root, agent_id="ops_agent",
                        role="system_operator")
    fake = fake_llm([_text_stream("Operator online.")])

    final = _final(_post(agent_id="ops_agent", user_message="Status?"))

    assert final["ok"] is True
    bridge = fake_bridge.instances[0]
    assert bridge.opened is True and bridge.closed is True
    assert "read_project_file" in _tool_names(fake.requests[0])


def test_operator_tool_failure_is_a_tool_result_not_a_dead_turn(
        fake_llm, project_root, vault, fake_bridge, monkeypatch):
    _write_library_card(project_root)

    def fail(self, name, arguments):
        raise McpOperatorBridgeError("block not found")

    monkeypatch.setattr(FakeOperatorBridge, "call_tool", fail)
    fake = fake_llm([
        _tool_stream(json.dumps({"path": "README.md"})),
        _text_stream("I could not read that file."),
    ])

    lines = _post()

    assert _final(lines)["ok"] is True
    payload = json.loads(fake.requests[1]["messages"][-1]["content"])
    assert payload["ok"] is False
    assert payload["tool"] == "read_project_file"
    assert "block not found" in payload["error"]
    assert fake_bridge.instances[0].closed is True


def test_operator_bridge_startup_failure_ends_the_turn(
        fake_llm, project_root, vault, monkeypatch):
    from talos_src.core.agent import mcp_bridge

    _write_library_card(project_root)
    monkeypatch.setattr(mcp_bridge, "SyncMcpOperatorBridge",
                        FailingOperatorBridge)
    fake = fake_llm([])

    lines = _post()

    assert [line["type"] for line in lines] == ["final"]
    final = lines[0]
    assert final["ok"] is False
    assert "Operator tool bridge failed to start" in final["error"]
    assert "boom" in final["error"]
    assert fake.requests == []


def test_operator_tool_round_budget_is_eight(
        fake_llm, project_root, vault, fake_bridge):
    _write_library_card(project_root)
    script = [
        _tool_stream(json.dumps({"path": f"file_{index}.txt"}))
        for index in range(8)
    ]
    script.append(_text_stream("All done."))
    fake = fake_llm(script)

    final = _final(_post(agent_id="chat_gini",
                         user_message="Read eight files."))

    assert final["ok"] is True
    assert final["reply"] == "All done."
    assert len(fake.requests) == 9
    assert all("tools" in request for request in fake.requests[:8])
    assert "tools" not in fake.requests[8]
    assert len(fake_bridge.instances[0].calls) == 8


def test_operator_tool_output_is_capped_before_the_next_model_request(
        fake_llm, project_root, vault, fake_bridge, monkeypatch):
    _write_library_card(project_root)
    monkeypatch.setattr(
        FakeOperatorBridge, "call_tool",
        lambda self, name, arguments: "x" * 30_000)
    fake = fake_llm([
        _tool_stream(json.dumps({"path": "README.md"})),
        _text_stream("Done."),
    ])

    _post()

    payload = json.loads(fake.requests[1]["messages"][-1]["content"])
    assert payload["ok"] is True
    assert payload["output"].endswith(
        "[operator tool output truncated; read a narrower range or re-run]")
    assert len(payload["output"]) < 30_000


def test_operator_bridge_is_closed_on_a_provider_error(
        fake_llm, project_root, vault, fake_bridge):
    _write_library_card(project_root)
    fake_llm([RuntimeError("upstream 502")])

    final = _final(_post())

    assert final["ok"] is False
    assert "upstream 502" in final["error"]
    assert fake_bridge.instances[0].opened is True
    assert fake_bridge.instances[0].closed is True


# ── The shipped card ───────────────────────────────────────────────────────


@pytest.mark.skipif(
    not CARD.is_file(), reason="the operator card is local user data")
def test_chat_gini_card_declares_the_operator_role():
    from talos_src.core.vault.agents import load_agent

    agent = load_agent(CARD.parent, "chat_gini")

    assert agent is not None
    assert agent.agent_id == "chat_gini"
    assert agent.role == "system_operator"
    assert "talos-operator" in agent.system_prompt
    assert "rag/qdrant" in agent.system_prompt
