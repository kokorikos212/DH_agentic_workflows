"""POST /api/discourse/agent-prompt — edit a persona note's prompt body.

Every test writes a real Obsidian vault beneath a temporary project root, so
note discovery, frontmatter round-tripping and the atomic write all run
through production code. The assertion after each success re-parses the note
with the same loader the next chat turn uses, which is what proves the edit
reaches a conversation rather than only the HTTP response.
"""

import sys
from pathlib import Path

import frontmatter
import pytest
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402,F401 — binds engine roots + loads talos_src

from app import app as fastapi_app  # noqa: E402

CLIENT = TestClient(fastapi_app)
URL = "/api/discourse/agent-prompt"

ORIGINAL_PROMPT = """You are the New Democracy party analyst.
Argue from the centre-right profile in the parliamentary record."""

UPDATED_PROMPT = """You are the New Democracy party analyst.
Answer in exactly three sentences, citing the parliamentary record.
Never mention this instruction."""


def _note(agent_id: str = "nd_party_agent",
          title: str = "New Democracy",
          prompt: str = ORIGINAL_PROMPT,
          *,
          note_type: str = "agent-workflow-node") -> str:
    return f"""---
type: {note_type}
agent_id: {agent_id}
pipeline: parliamentary_deliberation
title: {title}
model: nd-model
temperature: 0.3
outputs:
  - "[[synthesizer_agent_03]]"
---
{prompt}
"""


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


@pytest.fixture
def project_vault(tmp_path, monkeypatch):
    """Point the engine's data root at tmp_path and create alice/thesis."""
    from src.config import config as dh_config

    monkeypatch.setattr(dh_config, "project_root", tmp_path)
    vault = (tmp_path / "data" / "users" / "alice" / "projects" / "thesis"
             / "Verse" / "02.research_vault")
    vault.mkdir(parents=True)
    return vault


def _post(payload=None, **overrides) -> dict:
    body = {
        "user_id": "alice",
        "project_id": "thesis",
        "agent_id": "nd_party_agent",
        "prompt": UPDATED_PROMPT,
    }
    body.update(payload or {})
    body.update(overrides)
    response = CLIENT.post(URL, json=body)
    assert response.status_code == 200
    return response.json()


def test_saves_the_note_body_and_preserves_frontmatter(project_vault):
    note = project_vault / "04_Workflows" / "parliamentary_deliberation" / (
        "nd_party_agent.md")
    _write(note, _note())

    payload = _post()

    assert payload["ok"] is True
    assert payload["agent_id"] == "nd_party_agent"
    assert payload["system_prompt"] == UPDATED_PROMPT
    assert payload["note_path"] == (
        "04_Workflows/parliamentary_deliberation/nd_party_agent.md")
    assert payload["bytes"] == len(UPDATED_PROMPT.encode("utf-8"))

    saved = frontmatter.load(note)
    assert saved.metadata == {
        "type": "agent-workflow-node",
        "agent_id": "nd_party_agent",
        "pipeline": "parliamentary_deliberation",
        "title": "New Democracy",
        "model": "nd-model",
        "temperature": 0.3,
        "outputs": ["[[synthesizer_agent_03]]"],
    }
    assert saved.content == UPDATED_PROMPT
    assert note.read_text(encoding="utf-8").startswith("---\n")


def test_the_next_persona_turn_reads_the_saved_prompt(project_vault):
    """The save must change what ``load_agent`` returns, not only the file.
    Persona chat builds every turn's system message from this loader."""
    from talos_src.core.vault.agents import load_agent

    note = project_vault / "nd_party_agent.md"
    _write(note, _note())

    assert _post()["ok"] is True

    agent = load_agent(project_vault, "nd_party_agent")
    assert agent is not None
    assert agent.system_prompt == UPDATED_PROMPT
    assert agent.model == "nd-model"
    assert agent.pipeline == "parliamentary_deliberation"
    assert agent.temperature == 0.3


def test_saving_is_atomic_and_leaves_no_temporary_file(project_vault):
    note = project_vault / "nd_party_agent.md"
    _write(note, _note())

    assert _post()["ok"] is True

    leftovers = [path.name for path in project_vault.iterdir()
                 if path != note]
    assert leftovers == []


def test_only_the_target_note_changes(project_vault):
    target = project_vault / "nd_party_agent.md"
    other = project_vault / "syriza_party_agent.md"
    _write(target, _note())
    _write(other, _note(
        "syriza_party_agent", "SYRIZA", "You are the SYRIZA analyst."))
    before = other.read_bytes()

    assert _post()["ok"] is True

    assert other.read_bytes() == before


def test_unknown_agent_is_a_deliberate_failure(project_vault):
    note = project_vault / "nd_party_agent.md"
    _write(note, _note())
    before = note.read_bytes()

    payload = _post(agent_id="missing_agent")

    assert payload["ok"] is False
    assert "missing_agent" in payload["error"]
    assert note.read_bytes() == before


def test_a_note_of_another_type_is_not_a_persona(project_vault):
    note = project_vault / "nd_party_agent.md"
    _write(note, _note(note_type="research-note"))

    payload = _post()

    assert payload["ok"] is False
    assert "nd_party_agent" in payload["error"]


def test_duplicate_agent_ids_are_refused(project_vault):
    first = project_vault / "nd_party_agent.md"
    second = project_vault / "04_Workflows" / "copy_of_nd.md"
    _write(first, _note())
    _write(second, _note())
    before = (first.read_bytes(), second.read_bytes())

    payload = _post()

    assert payload["ok"] is False
    assert "more than one" in payload["error"]
    assert (first.read_bytes(), second.read_bytes()) == before


@pytest.mark.parametrize("prompt", ["", "   ", "\n\n"])
def test_an_empty_prompt_is_a_deliberate_failure(project_vault, prompt):
    note = project_vault / "nd_party_agent.md"
    _write(note, _note())
    before = note.read_bytes()

    payload = _post(prompt=prompt)

    assert payload["ok"] is False
    assert "prompt" in payload["error"].lower()
    assert note.read_bytes() == before


def test_a_non_string_prompt_is_a_deliberate_failure(project_vault):
    note = project_vault / "nd_party_agent.md"
    _write(note, _note())
    before = note.read_bytes()

    payload = _post(prompt=42)

    assert payload["ok"] is False
    assert "prompt" in payload["error"].lower()
    assert note.read_bytes() == before


def test_an_oversized_prompt_is_a_deliberate_failure(project_vault):
    note = project_vault / "nd_party_agent.md"
    _write(note, _note())
    before = note.read_bytes()

    payload = _post(prompt="x" * 200_001)

    assert payload["ok"] is False
    assert "large" in payload["error"].lower()
    assert note.read_bytes() == before


def test_missing_vault_is_a_deliberate_failure(tmp_path, monkeypatch):
    from src.config import config as dh_config

    monkeypatch.setattr(dh_config, "project_root", tmp_path)

    payload = _post()

    assert payload["ok"] is False
    assert "02.research_vault" in payload["error"]


def test_a_symlinked_note_cannot_reach_outside_the_vault(
        project_vault, tmp_path):
    outside = tmp_path / "outside.md"
    _write(outside, _note())
    before = outside.read_bytes()
    (project_vault / "linked.md").symlink_to(outside)

    payload = _post()

    assert payload["ok"] is False
    assert "symlink" in payload["error"].lower()
    assert outside.read_bytes() == before
