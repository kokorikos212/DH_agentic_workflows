"""AgentTurnBuilder: one memory-aware turn for delegation and observation.

The tests use a real embedded Qdrant store and the real local embedding
model. No provider is involved; the builder only shapes the prompt and the
trace.
"""

import hashlib
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402,F401 — binds talos_src

from src.config import config as dh_config  # noqa: E402
from talos_src.core.agent.turn_builder import (  # noqa: E402
    AgentTurnBuilder,
    TurnBuilderError,
)
from talos_src.core.rag.schemas import MemoryChunk  # noqa: E402
from talos_src.core.rag.vector_store import (  # noqa: E402
    agent_store_path,
    get_store,
    reset_stores,
)

SYSTEM = "You are a party persona.\n\nReturn JSON."


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(dh_config, "project_root", tmp_path)
    yield tmp_path
    reset_stores()


def _seed(agent_id: str = "nd_party_agent") -> None:
    get_store(agent_store_path("alice", agent_id)).replace_agent(
        agent_id, [MemoryChunk(
            chunk_id=f"{agent_id}-01", agent_id=agent_id,
            topic="Legitimacy", stance="support",
            text="My archived position: legitimacy requires communicative power.",
            metadata={})])


def test_enabled_builder_grounds_the_user_prompt(env):
    _seed()
    builder = AgentTurnBuilder(user_id="alice", memory_enabled=True)

    turn = builder.build(
        mode="deliberate", agent_id="nd_party_agent",
        system_prompt=SYSTEM, mode_prompt="MODE: ACTIVE SPEAKER\nTopic: Legitimacy",
        query="Legitimacy")

    assert turn.system_prompt == SYSTEM
    assert turn.user_prompt.startswith("MODE: ACTIVE SPEAKER")
    assert "[MEMORY STATUS]:" in turn.user_prompt
    assert "[nd_party_agent-01]" in turn.user_prompt
    assert "communicative power" in turn.user_prompt
    assert turn.trace["reason"] == "retrieved"
    assert turn.prompt_sha256 == hashlib.sha256(SYSTEM.encode()).hexdigest()
    assert turn.memory_enabled is True
    assert turn.mode == "deliberate"


def test_disabled_builder_is_byte_identical_and_opens_no_store(env, monkeypatch):
    def _must_not_load(name):
        raise AssertionError("the embedding model must not load")

    monkeypatch.setattr(
        "talos_src.core.rag.vector_store.get_embedding_model", _must_not_load)
    builder = AgentTurnBuilder(user_id="alice", memory_enabled=False)

    turn = builder.build(
        mode="observe", agent_id="nd_party_agent",
        system_prompt=SYSTEM, mode_prompt="MODE: OBSERVER",
        query="Legitimacy")

    assert turn.user_prompt == "MODE: OBSERVER"
    assert turn.trace["reason"] == "disabled"
    assert turn.trace["chunks"] == []
    assert not agent_store_path("alice", "nd_party_agent").exists()


def test_retrieval_failure_becomes_a_trace_not_an_exception(env):
    def broken(**kwargs):
        raise RuntimeError("embedding failed")

    builder = AgentTurnBuilder(
        user_id="alice", memory_enabled=True, consult_fn=broken)

    turn = builder.build(
        mode="deliberate", agent_id="nd_party_agent",
        system_prompt=SYSTEM, mode_prompt="MODE: ACTIVE", query="q")

    assert turn.user_prompt.startswith("MODE: ACTIVE")
    assert turn.trace["reason"] == "error"
    assert "embedding failed" in turn.trace["error"]
    assert "could not be checked" in turn.user_prompt


def test_persona_without_an_archive_gets_the_no_memory_status(env):
    builder = AgentTurnBuilder(user_id="alice", memory_enabled=True)

    turn = builder.build(
        mode="deliberate", agent_id="nd_party_agent",
        system_prompt=SYSTEM, mode_prompt="MODE: ACTIVE", query="q")

    assert turn.trace["reason"] == "no-memory"
    assert "No personal archive is connected to you" in turn.user_prompt


def test_low_token_capital_is_reported_not_raised(env):
    _seed()
    builder = AgentTurnBuilder(user_id="alice", memory_enabled=True)

    turn = builder.build(
        mode="deliberate", agent_id="nd_party_agent",
        system_prompt=SYSTEM, mode_prompt="MODE: ACTIVE", query="q",
        token_capital=0)

    assert turn.trace["reason"] == "low-token-capital"
    assert "no room to retrieve from your archive" in turn.user_prompt


def test_bad_rag_settings_still_warn_the_model(env, monkeypatch):
    monkeypatch.setenv("TALOS_RAG_TOP_K", "bogus")
    builder = AgentTurnBuilder(user_id="alice", memory_enabled=True)

    turn = builder.build(
        mode="deliberate", agent_id="nd_party_agent",
        system_prompt=SYSTEM, mode_prompt="MODE: ACTIVE", query="q")

    assert turn.user_prompt.startswith("MODE: ACTIVE")
    assert turn.trace["reason"] == "error"
    assert "could not be checked" in turn.user_prompt


def test_disabled_ignores_malformed_rag_settings(env, monkeypatch):
    monkeypatch.setenv("TALOS_RAG_TOP_K", "bogus")
    builder = AgentTurnBuilder(user_id="alice", memory_enabled=False)

    turn = builder.build(
        mode="observe", agent_id="nd_party_agent",
        system_prompt=SYSTEM, mode_prompt="MODE: OBSERVER", query="q")

    assert turn.trace["reason"] == "disabled"
    assert turn.user_prompt == "MODE: OBSERVER"


def test_history_reduces_the_token_capital(env):
    _seed()
    builder = AgentTurnBuilder(user_id="alice", memory_enabled=True)
    common = dict(
        mode="deliberate", agent_id="nd_party_agent",
        system_prompt=SYSTEM, mode_prompt="MODE: ACTIVE", query="q")

    short = builder.build(history=(), **common)
    long = builder.build(
        history=[{"role": "user", "content": "x" * 4000}], **common)

    assert long.trace["token_capital"] < short.trace["token_capital"]


def test_deliberation_turns_do_not_ask_for_prose_citations(env):
    _seed()

    turn = AgentTurnBuilder(user_id="alice", memory_enabled=True).build(
        mode="deliberate", agent_id="nd_party_agent",
        system_prompt=SYSTEM, mode_prompt="MODE: ACTIVE", query="Legitimacy")

    assert "[MEMORY STATUS]:" in turn.user_prompt
    assert "append its id in square brackets" not in turn.user_prompt


def test_unknown_mode_and_blank_agent_are_refused(env):
    builder = AgentTurnBuilder(user_id="alice")

    with pytest.raises(TurnBuilderError, match="mode"):
        builder.build(mode="chat", agent_id="a", system_prompt="S",
                      mode_prompt="M", query="q")
    with pytest.raises(TurnBuilderError, match="agent_id"):
        builder.build(mode="deliberate", agent_id=" ", system_prompt="S",
                      mode_prompt="M", query="q")
