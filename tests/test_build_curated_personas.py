"""Curated complete-persona registry: fail-closed criteria and outputs."""

import importlib.util
import json
import sqlite3
import sys
from pathlib import Path

import frontmatter

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

_SCRIPT = PROJECT_ROOT / "scripts" / "build_curated_personas.py"
_spec = importlib.util.spec_from_file_location(
    "build_curated_personas", _SCRIPT)
curated = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(curated)

VECTOR = {
    "combative_register": 3,
    "epistemic_grounding": 3,
    "figurative_concreteness": 3,
    "formality_syntax": 3,
    "emotional_temperature": 3,
    "deliberative_openness": 3,
}


def _note(vault: Path, agent_id: str, *, vector: dict | None = VECTOR,
          anchor: str = "Core lens: public services.",
          archive: bool = True) -> None:
    metadata = {
        "type": "agent-workflow-node",
        "agent_id": agent_id,
        "title": agent_id,
        "display_name": agent_id.replace("_", " ").title(),
        "persona_anchor": anchor,
    }
    if vector is not None:
        metadata["style_vector"] = vector
    body = f"You are **{metadata['display_name']}**, speaking.\n"
    if archive:
        body += (
            "\n---\n\n<details>\n"
            "<summary>Empirical Dossier (Archived)</summary>\n\n"
            "## IDENTITY AND EVIDENCE\n- evidence\n</details>\n")
    note = vault / agent_id / "agent.md"
    note.parent.mkdir(parents=True)
    note.write_text(frontmatter.dumps(frontmatter.Post(body, **metadata))
                    + "\n", encoding="utf-8")


def _payload(rag_root: Path, agent_id: str, chunks: int) -> None:
    rag_root.mkdir(parents=True, exist_ok=True)
    (rag_root / f"{agent_id}.json").write_text(json.dumps(
        [{"chunk_id": f"{agent_id}-{index}", "text": "text"}
         for index in range(chunks)]), encoding="utf-8")


def test_registry_keeps_only_complete_personas_and_splits_tiers(tmp_path):
    vault = tmp_path / "agents"
    rag_root = tmp_path / "rag"
    out = tmp_path / "curated"
    _note(vault, "rich_agent")
    _payload(rag_root, "rich_agent", 2)
    _note(vault, "fallback_agent",
          anchor="Role and lens: a member of parliament.")
    _payload(rag_root, "fallback_agent", 1)
    _note(vault, "no_vector_agent", vector=None)
    _payload(rag_root, "no_vector_agent", 1)
    _note(vault, "no_payload_agent")

    summary = curated.build(vault, rag_root, out)

    assert summary["counts"]["complete"] == 2
    assert summary["counts"]["curated"] == 1
    assert summary["counts"]["fallback"] == 1
    assert summary["counts"]["incomplete"] == 2
    assert summary["incomplete_reasons"] == {
        "no_rag_payload": 1, "no_style_vector": 1}

    rows = [json.loads(line) for line in
            (out / "complete_personas.jsonl").read_text().splitlines()]
    assert {row["agent_id"] for row in rows} == {
        "rich_agent", "fallback_agent"}
    assert {row["tier"] for row in rows} == {"curated", "fallback"}
    assert (out / "rag_agents.txt").read_text().split() == [
        "rich_agent", "fallback_agent"]
    assert (out / "rag_agents_curated.txt").read_text().split() == [
        "rich_agent"]

    connection = sqlite3.connect(out / "complete_personas.db")
    try:
        assert connection.execute(
            "select count(*) from personas").fetchone()[0] == 2
        assert connection.execute(
            "select tier from personas where agent_id='fallback_agent'"
        ).fetchone()[0] == "fallback"
        assert connection.execute(
            "select combative_register from personas "
            "where agent_id='rich_agent'").fetchone()[0] == 3
    finally:
        connection.close()


def test_missing_archive_is_incomplete(tmp_path):
    vault = tmp_path / "agents"
    rag_root = tmp_path / "rag"
    out = tmp_path / "curated"
    _note(vault, "no_archive_agent", archive=False)
    _payload(rag_root, "no_archive_agent", 1)

    summary = curated.build(vault, rag_root, out)

    assert summary["counts"]["complete"] == 0
    assert summary["incomplete_reasons"]["no_dossier_archive"] == 1


def test_dry_run_writes_nothing(tmp_path):
    vault = tmp_path / "agents"
    rag_root = tmp_path / "rag"
    out = tmp_path / "curated"
    _note(vault, "rich_agent")
    _payload(rag_root, "rich_agent", 1)

    summary = curated.build(vault, rag_root, out, dry_run=True)

    assert summary["counts"]["complete"] == 1
    assert not out.exists()
