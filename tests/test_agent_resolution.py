"""Canonical agent records, vault fallback and project binding notes.

The library is ``data/users/<user>/agents/<agent_id>/agent.md``; a project
vault may still hold the legacy note. Resolution is library-first, and a
binding note points a project at the canonical record without copying it.
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import frontmatter
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402,F401 — binds talos_src

from talos_src.core.agent.identity import (  # noqa: E402
    AgentIdError,
    agent_library_dir,
)
from talos_src.core.vault.agents import (  # noqa: E402
    ResolvedAgent,
    ensure_binding_note,
    load_agents,
    resolve_agent_note,
)
from talos_src.core.vault.prompt_writer import AgentPromptError  # noqa: E402


def _note(agent_id: str, label: str, prompt: str, *,
          model: str = "deepseek-chat",
          temperature: float = 0.0) -> str:
    return (
        "---\n"
        "type: agent-workflow-node\n"
        f"agent_id: {agent_id}\n"
        f"title: {label}\n"
        f"model: {model}\n"
        f"temperature: {temperature}\n"
        "pipeline: parliamentary_deliberation\n"
        "---\n"
        f"{prompt}\n"
    )


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


@pytest.fixture
def env(tmp_path, monkeypatch):
    from src.config import config as dh_config

    monkeypatch.setattr(dh_config, "project_root", tmp_path)
    vault = (tmp_path / "data" / "users" / "alice" / "projects" / "thesis"
             / "Verse" / "02.research_vault")
    vault.mkdir(parents=True)
    _write(vault / "04_Workflows" / "legacy.md",
           _note("legacy", "Legacy", "VAULT PROMPT"))
    library = agent_library_dir("alice")
    _write(library / "library_only" / "agent.md",
           _note("library_only", "Library Only", "LIBRARY PROMPT",
                 model="canonical-model", temperature=0.3))
    return SimpleNamespace(vault=vault, library=library, root=tmp_path)


def test_library_note_wins_over_a_vault_note(env):
    _write(env.library / "zoe" / "agent.md",
           _note("zoe", "Zoe", "CANONICAL PROMPT", model="canonical"))
    _write(env.vault / "zoe.md", _note("zoe", "Zoe", "VAULT PROMPT"))

    resolved = resolve_agent_note("alice", "zoe", env.vault)

    assert isinstance(resolved, ResolvedAgent)
    assert resolved.system_prompt == "CANONICAL PROMPT"
    assert resolved.model == "canonical"
    assert resolved.source == "library"
    assert resolved.note_path.name == "agent.md"


def test_vault_note_is_the_legacy_fallback(env):
    resolved = resolve_agent_note("alice", "legacy", env.vault)

    assert resolved.source == "vault"
    assert resolved.note_path.name == "legacy.md"
    assert resolved.system_prompt.strip() == "VAULT PROMPT"


def test_unknown_agent_names_both_paths(env):
    with pytest.raises(AgentPromptError) as exc:
        resolve_agent_note("alice", "missing", env.vault)

    assert "agents/missing/agent.md" in str(exc.value)
    assert "missing.md" in str(exc.value)


def test_resolution_refuses_a_traversal_id(env):
    with pytest.raises((AgentPromptError, AgentIdError)):
        resolve_agent_note("alice", "../other", env.vault)


def test_merged_listing_includes_a_library_only_agent(env):
    ids = [agent.agent_id for agent in load_agents(env.vault, user_id="alice")]

    assert "library_only" in ids and "legacy" in ids


def test_the_library_prompt_overwrites_the_vault_projection(env):
    _write(env.library / "legacy" / "agent.md",
           _note("legacy", "Legacy", "CANONICAL LEGACY"))

    agents = {agent.agent_id: agent
              for agent in load_agents(env.vault, user_id="alice")}

    assert agents["legacy"].system_prompt == "CANONICAL LEGACY"


def test_without_a_user_the_listing_is_vault_only(env):
    ids = [agent.agent_id for agent in load_agents(env.vault)]

    assert "library_only" not in ids and "legacy" in ids


def test_binding_note_is_idempotent(env):
    first = ensure_binding_note("alice", "thesis", "library_only")
    second = ensure_binding_note("alice", "thesis", "library_only")

    assert first == second
    assert first == env.vault / "04_Workflows" / "library_only.md"
    post = frontmatter.load(first)
    assert post.metadata["agent_id"] == "library_only"
    assert post.metadata["type"] == "agent-workflow-node"
    assert post.metadata["model"] == "canonical-model"
    assert post.content.strip() == (
        "Canonical record: agents/library_only/agent.md")


def test_binding_note_refuses_a_conflicting_note(env):
    _write(env.vault / "04_Workflows" / "library_only.md",
           _note("someone_else", "Other", "x"))

    with pytest.raises(AgentPromptError, match="different agent_id"):
        ensure_binding_note("alice", "thesis", "library_only")


def test_binding_note_can_target_an_explicit_path(env):
    target = env.vault / "EXPERIMENTS" / "Cast" / "library_only.md"

    written = ensure_binding_note("alice", "thesis", "library_only",
                                  note_path=target)

    assert written == target
    assert target.is_file()


def test_binding_an_unknown_agent_is_refused(env):
    with pytest.raises(AgentPromptError, match="nobody"):
        ensure_binding_note("alice", "thesis", "nobody")
