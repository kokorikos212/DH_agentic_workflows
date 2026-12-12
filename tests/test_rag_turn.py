"""``prepare_turn``: one place that decides prompt, trace and tool access.

Chat, the experiment runner and branching all need the same answer: what
prompt the model receives, what retrieval did, and whether the memory tool
is worth offering. This module is that answer, composed from the gate, the
status block and the trace serializer.
"""

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402,F401 — binds talos_src

from src.config import config as dh_config  # noqa: E402
from talos_src.core.rag.schemas import MemoryChunk  # noqa: E402
from talos_src.core.rag.turn import prepare_turn  # noqa: E402
from talos_src.core.rag.vector_store import (  # noqa: E402
    agent_store_path,
    get_store,
    reset_stores,
)


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(dh_config, "project_root", tmp_path)
    yield tmp_path
    reset_stores()


def _seed(agent_id: str) -> None:
    get_store(agent_store_path("alice", agent_id)).replace_agent(
        agent_id, [MemoryChunk(
            chunk_id=f"{agent_id}-01", agent_id=agent_id, topic="Education",
            stance="for",
            text="Education funding must be restored to its 2019 level.",
            metadata={})])


def test_disabled_returns_the_prompt_byte_for_byte(monkeypatch, env):
    monkeypatch.setenv("TALOS_RAG_ENABLED", "false")

    turn = prepare_turn(user_id="alice", agent_id="zoe",
                        system_prompt="  PERSONA\n", query="q",
                        allow_tool=True)

    assert turn.prompt == "  PERSONA\n"
    assert turn.tool_available is False
    assert turn.trace["reason"] == "disabled"
    assert turn.trace["memory_count"] is None


def test_tool_is_available_only_when_records_exist(env):
    _seed("zoe")

    turn = prepare_turn(user_id="alice", agent_id="zoe",
                        system_prompt="P", query="education",
                        allow_tool=True)

    assert turn.tool_available is True
    assert "search_persona_memory" in turn.prompt
    assert turn.trace["memory_count"] == 1


def test_tool_is_not_offered_without_records(env):
    turn = prepare_turn(user_id="alice", agent_id="zoe",
                        system_prompt="P", query="education",
                        allow_tool=True)

    assert turn.tool_available is False
    assert turn.trace["reason"] == "no-memory"
    assert "search_persona_memory" not in turn.prompt


def test_flow_control_turn_inherits_the_previous_substantive_question(env):
    _seed("zoe")

    turn = prepare_turn(
        user_id="alice", agent_id="zoe", system_prompt="P",
        query="continue",
        history=[
            {"role": "user", "content": "education funding"},
            {"role": "assistant", "content": "It must be restored."},
        ])

    assert turn.trace["query"] == "continue"
    assert turn.trace["effective_query"] == "education funding"
    assert turn.trace["query_inherited"] is True
    assert turn.trace["reason"] != "flow-control-skip"


def test_flow_control_turn_without_history_skips_retrieval(env):
    _seed("zoe")

    turn = prepare_turn(user_id="alice", agent_id="zoe",
                        system_prompt="P", query="continue")

    assert turn.trace["reason"] == "flow-control-skip"
    assert turn.trace["used"] is False
    assert "[SYSTEM CONTEXT" not in turn.prompt


def test_gate_error_still_returns_a_composed_turn(env):
    def broken(**kwargs):
        raise RuntimeError("embedding failed")

    turn = prepare_turn(user_id="alice", agent_id="zoe",
                        system_prompt="P", query="q", allow_tool=False,
                        consult_fn=broken)

    assert turn.prompt.startswith("P")
    assert turn.trace["reason"] == "error"
    assert "embedding failed" in turn.trace["error"]
    assert "could not be checked" in turn.prompt


def test_a_count_failure_does_not_fail_the_turn(env, monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("store locked")

    monkeypatch.setattr("talos_src.core.rag.turn.memory_count_for", broken)

    turn = prepare_turn(user_id="alice", agent_id="zoe",
                        system_prompt="P", query="education", allow_tool=True)

    assert turn.tool_available is False
    assert turn.prompt.startswith("P")


def test_user_attachment_keeps_the_system_prompt_and_grounds_the_message(env):
    _seed("zoe")

    turn = prepare_turn(
        user_id="alice", agent_id="zoe", system_prompt="  PERSONA\n",
        query="education", message="MODE: ACTIVE SPEAKER",
        attach_to="user", message_prompt="MODE: ACTIVE SPEAKER",
        allow_tool=False)

    assert turn.prompt == "  PERSONA\n"
    assert turn.message_prompt.startswith("MODE: ACTIVE SPEAKER")
    assert "[MEMORY STATUS]:" in turn.message_prompt
    assert "[SYSTEM CONTEXT - RETRIEVED PERSONA BELIEFS]:" in turn.message_prompt
    assert "zoe-01" in turn.message_prompt
    assert "Education funding must be restored" in turn.message_prompt
    assert turn.trace["reason"] == "retrieved"


def test_user_attachment_disabled_is_byte_identical(monkeypatch, env):
    monkeypatch.setenv("TALOS_RAG_ENABLED", "false")

    turn = prepare_turn(
        user_id="alice", agent_id="zoe", system_prompt="  PERSONA\n",
        query="q", attach_to="user", message_prompt="MODE: ACTIVE")

    assert turn.prompt == "  PERSONA\n"
    assert turn.message_prompt == "MODE: ACTIVE"
    assert turn.trace["reason"] == "disabled"


def test_unknown_attachment_is_refused(env):
    with pytest.raises(ValueError, match="attach_to"):
        prepare_turn(user_id="alice", agent_id="zoe",
                     system_prompt="P", query="q", attach_to="sideways")


def test_citation_guidance_can_be_suppressed(env):
    _seed("zoe")

    turn = prepare_turn(
        user_id="alice", agent_id="zoe", system_prompt="P",
        query="education", attach_to="user", message_prompt="MODE",
        citation_guidance=False)

    assert "[MEMORY STATUS]:" in turn.message_prompt
    assert "append its id in square brackets" not in turn.message_prompt
    assert "zoe-01" in turn.message_prompt
