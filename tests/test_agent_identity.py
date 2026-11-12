"""Agent identity rules and the per-agent store layout.

Every path assertion points at a temporary ``config.project_root`` and
never at the checkout's ``data/users``.
"""

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402,F401 — binds talos_src

from talos_src.core.agent.identity import (  # noqa: E402
    AgentIdError,
    agent_library_dir,
    validate_agent_id,
    validate_user_id,
)
from talos_src.core.rag.schemas import MemoryChunk  # noqa: E402
from talos_src.core.rag.vector_store import (  # noqa: E402
    agent_stances_path,
    agent_store_path,
    get_store,
    memory_count_for,
    reset_stores,
)


@pytest.fixture(autouse=True)
def _fresh_stores():
    reset_stores()
    yield
    reset_stores()


@pytest.mark.parametrize("bad", ["", "   ", "..", ".", "a/b", "a\\b",
                                 "a\x00b", "x" * 81])
def test_invalid_agent_ids_are_refused(bad):
    with pytest.raises(AgentIdError):
        validate_agent_id(bad)


@pytest.mark.parametrize("bad", ["", "  ", "..", ".", "a/b", "a\\b"])
def test_invalid_user_ids_are_refused(bad):
    with pytest.raises(AgentIdError):
        validate_user_id(bad)


def test_valid_ids_are_returned_stripped():
    assert validate_agent_id("  zoe_agent ") == "zoe_agent"
    assert validate_user_id(" alice ") == "alice"


def test_agent_store_path_is_user_scoped_and_not_created(tmp_path,
                                                          monkeypatch):
    from src.config import config as dh_config
    monkeypatch.setattr(dh_config, "project_root", tmp_path)
    path = agent_store_path("alice", "zoe_agent")
    assert path == (tmp_path / "data/users/alice/agents/zoe_agent/rag/qdrant")
    assert not path.exists()


def test_stances_path_sits_beside_the_store(tmp_path, monkeypatch):
    from src.config import config as dh_config
    monkeypatch.setattr(dh_config, "project_root", tmp_path)
    assert agent_stances_path("alice", "zoe_agent") == (
        tmp_path / "data/users/alice/agents/zoe_agent/rag/stances")
    assert not agent_stances_path("alice", "zoe_agent").exists()


def test_library_dir_is_the_parent_of_every_agent(tmp_path, monkeypatch):
    from src.config import config as dh_config
    monkeypatch.setattr(dh_config, "project_root", tmp_path)
    assert agent_library_dir("alice") == (
        tmp_path / "data/users/alice/agents")


def test_agent_paths_refuse_traversal(tmp_path, monkeypatch):
    from src.config import config as dh_config
    monkeypatch.setattr(dh_config, "project_root", tmp_path)
    with pytest.raises(AgentIdError):
        agent_store_path("alice", "../other")
    with pytest.raises(AgentIdError):
        agent_store_path("alice/../other", "zoe")


def test_memory_count_for_a_missing_store_is_zero(tmp_path, monkeypatch):
    from src.config import config as dh_config
    monkeypatch.setattr(dh_config, "project_root", tmp_path)
    assert memory_count_for("alice", "nobody") == 0
    assert not agent_store_path("alice", "nobody").exists()


def _seed_same_text(user_id, agent_id):
    chunks = [MemoryChunk(chunk_id=f"{agent_id}-01", agent_id=agent_id,
                          topic="Shared", stance="for",
                          text="identical sentence")]
    get_store(agent_store_path(user_id, agent_id)).replace_agent(
        agent_id, chunks)


def test_identical_text_in_two_agent_stores_never_crosses(tmp_path,
                                                          monkeypatch):
    from src.config import config as dh_config
    monkeypatch.setattr(dh_config, "project_root", tmp_path)
    _seed_same_text("alice", "alpha")
    _seed_same_text("alice", "beta")

    chunks = get_store(agent_store_path("alice", "alpha")).search(
        "identical sentence", agent_id="alpha")

    assert chunks and all(chunk.agent_id == "alpha" for chunk in chunks)
    assert memory_count_for("alice", "alpha") == 1
    assert memory_count_for("alice", "beta") == 1
