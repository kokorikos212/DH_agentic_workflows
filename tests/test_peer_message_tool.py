"""Private messaging is available to every platform chat agent.

The canvas persona chat already streams peer messages. These tests pin the
other chat surfaces: the root supervisor and every specialist dispatch
``send_message_to_agent`` through the same ToolRegistry, and a persona that
exists only in the canonical library (a freshly ingested agent) is
immediately addressable.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402,F401 — binds engine roots + loads talos_src

from talos_src.core.agent import context as agent_context  # noqa: E402
from talos_src.core.agent.registry import TOOL_REGISTRY  # noqa: E402
from talos_src.core.agent.subagent_registry import (  # noqa: E402
    SubagentSpec,
    allowed_tool_names,
    catalogue,
    register,
)

URL_TOOL = "send_message_to_agent"

NOTE = """---
type: agent-workflow-node
agent_id: {agent_id}
title: {title}
pipeline: dialogue_experiment
model: {model}
temperature: {temperature}
---

{prompt}
"""

ND_PROMPT = "You are the New Democracy party analyst."
SYRIZA_PROMPT = "You are the SYRIZA party analyst."


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _note(agent_id: str, title: str, prompt: str, *,
          model: str = "default", temperature: str = "0.4") -> str:
    return NOTE.format(agent_id=agent_id, title=title, prompt=prompt,
                       model=model, temperature=temperature)


@pytest.fixture
def project_root(tmp_path, monkeypatch):
    from src.config import config as dh_config

    monkeypatch.setattr(dh_config, "project_root", tmp_path)
    return tmp_path


@pytest.fixture
def party_vault(project_root):
    vault = (project_root / "data" / "users" / "alice" / "projects"
             / "thesis" / "Verse" / "02.research_vault")
    vault.mkdir(parents=True)
    _write(vault / "Workflows" / "nd.md",
           _note("nd_party_agent", "New Democracy", ND_PROMPT,
                 model="nd-model", temperature="0.3"))
    _write(vault / "Workflows" / "syriza.md",
           _note("syriza_party_agent", "SYRIZA", SYRIZA_PROMPT,
                 model="syriza-model", temperature="0.5"))
    return vault


class FakeOpenAI:
    """Record every completion call and return one scripted reply."""

    def __init__(self, text: str):
        self.requests = []
        outer = self

        class _Completions:
            def create(self, **kwargs):
                outer.requests.append(kwargs)
                return SimpleNamespace(choices=[SimpleNamespace(
                    message=SimpleNamespace(content=text, tool_calls=None))])

        self.chat = SimpleNamespace(completions=_Completions())


@pytest.fixture
def fake_llm(monkeypatch):
    fake = FakeOpenAI("  We oppose austerity.  ")
    monkeypatch.setattr("openai.OpenAI",
                        lambda api_key, base_url: fake)
    monkeypatch.setattr("src.auth_keys.resolve_api_key",
                        lambda *args, **kwargs: "test-key")
    monkeypatch.setattr("src.auth_keys.resolve_llm_provider",
                        lambda *args, **kwargs: "deepseek")
    return fake


def _dispatch(agent_id: str, message: str) -> dict:
    return json.loads(TOOL_REGISTRY.dispatch(
        URL_TOOL, "alice", "thesis",
        {"agent_id": agent_id, "message": message}))


# ── Every chat agent sees the tool ─────────────────────────────────────────

def test_the_registry_offers_private_messaging():
    assert URL_TOOL in TOOL_REGISTRY.names()


def test_every_registered_specialist_can_message_a_peer():
    for row in catalogue():
        assert URL_TOOL in allowed_tool_names(row["agent_id"]), row["agent_id"]


def test_a_future_specialist_gets_private_messaging_automatically():
    import talos_src.core.agent.subagent_registry as registry

    spec = SubagentSpec(
        agent_id="gini_test_newcomer",
        display_name="Newcomer",
        description="",
        system_prompt="You are a new specialist.",
        allowed_tools=frozenset({"platform_capabilities"}),
    )
    register(spec)
    try:
        assert URL_TOOL in allowed_tool_names("gini_test_newcomer")
    finally:
        registry._DEFINITIONS.pop("gini_test_newcomer", None)


# ── One private message, end to end through the registry ───────────────────

def test_the_tool_asks_a_vault_peer_and_returns_its_reply(
        fake_llm, party_vault):
    payload = _dispatch("syriza_party_agent",
                        "What is your position on the budget?")

    assert payload["ok"] is True
    assert payload["agent_id"] == "syriza_party_agent"
    assert payload["label"] == "SYRIZA"
    assert payload["reply"] == "We oppose austerity."

    assert len(fake_llm.requests) == 1
    request = fake_llm.requests[0]
    assert request["model"] == "syriza-model"
    assert request["temperature"] == 0.5
    assert request["stream"] is False
    assert "tools" not in request
    assert request["messages"][1]["role"] == "user"
    assert request["messages"][1]["content"].startswith(
        "Message from Chat-Gini (chat_gini), another agent in your workflow")
    assert "What is your position on the budget?" in (
        request["messages"][1]["content"])


def test_the_sender_identity_is_the_calling_specialist(fake_llm, party_vault):
    token = agent_context.set_agent_context(
        agent_id="gini_chat_analyst", agent_label="Gini Chat Analyst")
    try:
        payload = _dispatch("syriza_party_agent", "And on taxation?")
    finally:
        agent_context.reset_agent_context(token)

    assert payload["ok"] is True
    assert fake_llm.requests[0]["messages"][1]["content"].startswith(
        "Message from Gini Chat Analyst (gini_chat_analyst)")


# ── A newly created agent is available immediately ─────────────────────────

def test_a_library_only_agent_is_messageable_before_it_is_bound(
        fake_llm, party_vault, project_root):
    """Ingestion lands the card in the canonical library first.

    The private-message roster overlays that library, so the new agent can be
    messaged on the very next turn — no binding note or restart required.
    """
    library = project_root / "data" / "users" / "alice" / "agents" \
        / "new_mep_agent"
    _write(library / "agent.md",
           _note("new_mep_agent", "New MEP", "You are a new MEP.",
                 model="new-model"))

    payload = _dispatch("new_mep_agent", "Introduce yourself.")

    assert payload["ok"] is True
    assert payload["label"] == "New MEP"
    assert fake_llm.requests[0]["model"] == "new-model"


def test_ingestion_binds_the_new_agent_into_the_project_vault(
        party_vault, project_root):
    """The canvas chat roster is the project cast, so a new card is bound."""
    from talos_src.core.agent.tools.europarl_tools import _bind_to_project
    from talos_src.core.vault.agents import load_agents

    library = project_root / "data" / "users" / "alice" / "agents" \
        / "fresh_mep_agent"
    _write(library / "agent.md",
           _note("fresh_mep_agent", "Fresh MEP", "You are a fresh MEP."))

    result = {}
    _bind_to_project("alice", "thesis", "fresh_mep_agent", result)

    assert "vault_binding_error" not in result
    binding = Path(result["vault_binding"])
    assert binding.is_file()
    assert binding.read_text(encoding="utf-8").find(
        "fresh_mep_agent") != -1
    visible = {agent.agent_id for agent in
               load_agents(party_vault, user_id="alice")}
    assert "fresh_mep_agent" in visible


# ── Refusals are tool results, not crashed turns ───────────────────────────

def test_an_unknown_agent_is_a_tool_error(fake_llm, party_vault):
    payload = _dispatch("missing_agent", "Are you there?")
    assert payload["ok"] is False
    assert "Unknown agent 'missing_agent'" in payload["error"]
    assert fake_llm.requests == []


def test_an_agent_cannot_message_itself(fake_llm, party_vault):
    token = agent_context.set_agent_context(
        agent_id="nd_party_agent", agent_label="New Democracy")
    try:
        payload = _dispatch("nd_party_agent", "Talk to me.")
    finally:
        agent_context.reset_agent_context(token)

    assert payload["ok"] is False
    assert "cannot message itself" in payload["error"]
    assert fake_llm.requests == []


def test_the_roster_is_read_again_for_every_call(fake_llm, party_vault):
    _dispatch("syriza_party_agent", "First.")
    _write(party_vault / "Workflows" / "pasok.md",
           _note("pasok_party_agent", "PASOK", "You are PASOK."))

    payload = _dispatch("pasok_party_agent", "Second.")

    assert payload["ok"] is True
    assert payload["label"] == "PASOK"
