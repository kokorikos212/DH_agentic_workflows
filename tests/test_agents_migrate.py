"""The one-shot migration: project notes and stances become agent records.

Nothing is deleted. Notes are copied into the user's agent library, stance
files are archived per agent and merged by ``chunk_id``, and a difference
that the migration will not resolve on its own is reported as a conflict.
"""

import json
import sys
from pathlib import Path

import frontmatter
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402,F401 — binds talos_src

from talos_src.core.agent.identity import agent_library_dir  # noqa: E402
from talos_src.core.agent.migrate import migrate  # noqa: E402
from talos_src.core.rag.vector_store import (  # noqa: E402
    agent_store_path,
    get_store,
    reset_stores,
)


def _note(agent_id: str | None, prompt: str, *,
          model: str = "deepseek-chat") -> str:
    lines = ["---", "type: agent-workflow-node"]
    if agent_id:
        lines.append(f"agent_id: {agent_id}")
    lines += [f"model: {model}", "outputs:", '  - "[[other_agent]]"', "---"]
    return "\n".join(lines) + f"\n{prompt}\n"


def _chunk(chunk_id: str) -> dict:
    return {"chunk_id": chunk_id, "agent_id": "zoe", "topic": "Topic",
            "stance": "for", "text": f"text {chunk_id}",
            "metadata": {"source": "legacy.txt"}}


@pytest.fixture(autouse=True)
def _fresh_stores():
    reset_stores()
    yield
    reset_stores()


@pytest.fixture
def env(tmp_path, monkeypatch):
    from src.config import config as dh_config

    monkeypatch.setattr(dh_config, "project_root", tmp_path)
    project = (tmp_path / "data" / "users" / "alice" / "projects" / "thesis")
    vault = project / "Verse" / "02.research_vault"
    vault.mkdir(parents=True)
    (vault / "zoe.md").write_text(_note("zoe", "CANONICAL BODY"),
                                  encoding="utf-8")
    stances = project / "rag" / "stances"
    stances.mkdir(parents=True)
    (stances / "zoe.json").write_text(
        json.dumps([_chunk("zoe-01"), _chunk("zoe-02")]), encoding="utf-8")
    (project / "rag" / "qdrant").mkdir()
    (project / "rag" / "qdrant" / "marker").write_text("legacy", encoding="utf-8")
    return {"root": tmp_path, "project": project, "vault": vault,
            "stances": stances}


def test_migration_copies_the_note_and_merges_stance_files(env):
    result = migrate("alice", ["thesis"])

    assert result["ok"] is True
    canonical = agent_library_dir("alice") / "zoe" / "agent.md"
    assert canonical.is_file()
    assert frontmatter.load(canonical).metadata["agent_id"] == "zoe"
    assert frontmatter.load(canonical).content.strip() == "CANONICAL BODY"
    stance = (agent_library_dir("alice") / "zoe" / "rag" / "stances"
              / "thesis__zoe.json")
    assert stance.is_file()
    assert {chunk.chunk_id for chunk in
            get_store(agent_store_path("alice", "zoe")).list_chunks("zoe")} == {
                "zoe-01", "zoe-02"}
    assert "thesis" in result["legacy_stores_left_in_place"]
    assert result["chunks_ingested"] == {"zoe": 2}


def test_a_stem_named_note_gains_an_explicit_agent_id(env):
    (env["vault"] / "zoe.md").unlink()
    (env["vault"] / "vance.md").write_text(_note(None, "VANCE BODY"),
                                           encoding="utf-8")

    migrate("alice", ["thesis"])

    canonical = agent_library_dir("alice") / "vance" / "agent.md"
    assert frontmatter.load(canonical).metadata["agent_id"] == "vance"


def test_an_existing_different_canonical_record_is_a_conflict(env):
    canonical = agent_library_dir("alice") / "zoe" / "agent.md"
    canonical.parent.mkdir(parents=True)
    canonical.write_text(_note("zoe", "EXISTING"), encoding="utf-8")

    result = migrate("alice", ["thesis"])

    assert result["conflicts"]
    assert "EXISTING" in canonical.read_text(encoding="utf-8")
    assert result["notes_copied"] == []


def test_force_overwrites_the_conflicting_canonical_record(env):
    canonical = agent_library_dir("alice") / "zoe" / "agent.md"
    canonical.parent.mkdir(parents=True)
    canonical.write_text(_note("zoe", "EXISTING"), encoding="utf-8")

    result = migrate("alice", ["thesis"], force=True)

    assert result["conflicts"] == []
    assert frontmatter.load(canonical).content.strip() == "CANONICAL BODY"


def test_rewrite_bindings_preserves_frontmatter_and_points_at_the_record(env):
    note = env["vault"] / "zoe.md"
    before = frontmatter.load(note).metadata

    result = migrate("alice", ["thesis"], rewrite_bindings=True)

    post = frontmatter.load(note)
    assert post.content.strip() == "Canonical record: agents/zoe/agent.md"
    assert post.metadata == before
    assert str(note) in result["notes_rewritten"]


def test_a_stance_collision_is_not_overwritten(env):
    target = (agent_library_dir("alice") / "zoe" / "rag" / "stances"
              / "thesis__zoe.json")
    target.parent.mkdir(parents=True)
    target.write_text("[]", encoding="utf-8")

    result = migrate("alice", ["thesis"])

    assert any(conflict["kind"] == "stance" for conflict in result["conflicts"])
    assert target.read_text(encoding="utf-8") == "[]"
    # The records still migrate: the archive is the union, not the file.
    assert result["chunks_ingested"] == {"zoe": 2}


def test_a_second_run_is_idempotent(env):
    migrate("alice", ["thesis"])
    second = migrate("alice", ["thesis"])

    assert second["notes_copied"] == []
    assert second["chunks_ingested"] == {"zoe": 2}
    store = get_store(agent_store_path("alice", "zoe"))
    assert len(store.list_chunks("zoe")) == 2


def test_a_second_run_after_rewriting_bindings_is_clean(env):
    migrate("alice", ["thesis"], rewrite_bindings=True)
    second = migrate("alice", ["thesis"], rewrite_bindings=True)

    assert second["conflicts"] == []
    assert second["notes_rewritten"] == []
    assert second["notes_copied"] == []


def test_a_missing_project_is_reported_without_stopping_the_run(env):
    result = migrate("alice", ["thesis", "absent"])

    assert result["ok"] is True
    assert any(conflict.get("project") == "absent"
               for conflict in result["conflicts"])
    assert result["chunks_ingested"] == {"zoe": 2}
