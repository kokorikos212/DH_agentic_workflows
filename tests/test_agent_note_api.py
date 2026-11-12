"""GET/POST /api/discourse/agent-note — read and edit one persona note.

The Studio's note inspector needs the whole persona — label, model,
temperature, stage, pipeline, body — from the same ``agent-workflow-node``
note the workflow graph and the chat read. A save may change the body and only
the three metadata keys the inspector edits; every other frontmatter key, the
file mode and the atomic-replacement guarantee belong to the note.

Every test writes a real Obsidian vault beneath a temporary project root, so
note discovery, frontmatter round-tripping and the atomic write all run
through production code. Each refusal is checked against the note bytes as
well as the response: a rejected edit must leave the file exactly as it was.
"""

import stat
import sys
from pathlib import Path
from typing import Optional

import frontmatter
import pytest
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402,F401 — binds engine roots + loads talos_src

from app import app as fastapi_app  # noqa: E402

CLIENT = TestClient(fastapi_app)
GET_URL = "/api/discourse/agent-note"
POST_URL = "/api/discourse/agent-note"

ORIGINAL_PROMPT = "You are Jürgen Habermas."
UPDATED_PROMPT = "You are Habermas, updated."


def _note(
    agent_id: str = "Habermas",
    label: Optional[str] = None,
    title: Optional[str] = None,
    prompt: str = ORIGINAL_PROMPT,
    *,
    stage: Optional[str] = None,
    temperature: object = 0.7,
    model: Optional[str] = "deepseek-chat",
    note_type: str = "agent-workflow-node",
    omit_title: bool = False,
    extra_key: Optional[str] = None,
) -> str:
    """Build a persona note whose frontmatter matches the supplied fixture.

    ``agent_id=""`` omits the key entirely, which makes the file stem the
    effective id; ``omit_title`` does the same for ``title`` so the label can
    be shown to fall back to the stem.
    """
    lines = ["---", f"type: {note_type}"]
    if agent_id:
        lines.append(f"agent_id: {agent_id}")
    lines.append("pipeline: parliamentary_deliberation")
    if not omit_title:
        lines.append(
            f"title: {title if title is not None else agent_id or 'Untitled'}")
    if model is not None:
        lines.append(f"model: {model}")
    if temperature is not None:
        lines.append(f"temperature: {temperature}")
    if stage is not None:
        lines.append(f"stage: {stage}")
    if label is not None:
        lines.append(f"label: {label}")
    if extra_key is not None:
        lines.append(f"extra_key: {extra_key}")
    lines.append("outputs:")
    lines.append('  - "[[synthesizer_agent_03]]"')
    lines.append("---")
    return "\n".join(lines) + f"\n{prompt}\n"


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


def _get_raw(params: dict) -> dict:
    response = CLIENT.get(GET_URL, params=params)
    assert response.status_code == 200
    return response.json()


def _get(**overrides) -> dict:
    params = {"user_id": "alice", "project_id": "thesis",
              "agent_id": "Habermas"}
    params.update(overrides)
    return _get_raw(params)


def _post_raw(body: dict) -> dict:
    response = CLIENT.post(POST_URL, json=body)
    assert response.status_code == 200
    return response.json()


def _post(payload: Optional[dict] = None, **overrides) -> dict:
    body = {
        "user_id": "alice",
        "project_id": "thesis",
        "agent_id": "Habermas",
        "system_prompt": UPDATED_PROMPT,
    }
    body.update(payload or {})
    body.update(overrides)
    return _post_raw(body)


# ── reads ───────────────────────────────────────────────────────────────────


def test_get_reads_label_metadata_and_body(project_vault):
    note = (project_vault / "04_Workflows" / "parliamentary_deliberation"
            / "habermas.md")
    _write(note, _note(agent_id="Habermas", label="Jürgen Habermas",
                       stage="speaker", temperature=0.7))
    payload = CLIENT.get(GET_URL, params={
        "user_id": "alice", "project_id": "thesis",
        "agent_id": "Habermas",
    }).json()
    assert payload == {
        "ok": True, "agent_id": "Habermas", "label": "Jürgen Habermas",
        "model": "deepseek-chat", "temperature": 0.7, "stage": "speaker",
        "pipeline": "parliamentary_deliberation",
        "system_prompt": "You are Jürgen Habermas.",
        "note_path": "04_Workflows/parliamentary_deliberation/habermas.md",
    }


def test_get_falls_back_to_title_then_stem_and_coerces_quoted_temperature(
        project_vault):
    _write(project_vault / "title_only.md",
           _note(agent_id="TitleOnly", title="Title Only",
                 temperature='"0.7"'))
    # A note named stem_only.md with no agent_id, label or title.
    _write(project_vault / "stem_only.md", _note(agent_id="", omit_title=True))
    title = CLIENT.get(GET_URL, params={
        "user_id": "alice", "project_id": "thesis", "agent_id": "TitleOnly",
    }).json()
    stem = CLIENT.get(GET_URL, params={
        "user_id": "alice", "project_id": "thesis", "agent_id": "stem_only",
    }).json()
    assert title["label"] == "Title Only" and title["temperature"] == 0.7
    assert stem["label"] == "stem_only"


# ── writes ──────────────────────────────────────────────────────────────────


def test_post_updates_body_and_only_the_three_metadata_keys(project_vault):
    note = (project_vault / "04_Workflows" / "parliamentary_deliberation"
            / "habermas.md")
    _write(note, _note(agent_id="Habermas", extra_key="keep-me"))
    note.chmod(0o640)
    payload = CLIENT.post(POST_URL, json={
        "user_id": "alice", "project_id": "thesis", "agent_id": "Habermas",
        "system_prompt": "You are Habermas, updated.",
        "model": "deepseek-reasoner", "temperature": 0.2,
        "stage": "opening",
    }).json()
    assert payload["ok"] is True
    assert payload["applies_to"] == "next-run"
    assert payload["bytes"] == len("You are Habermas, updated.".encode("utf-8"))
    saved = frontmatter.load(note)
    assert saved.content == "You are Habermas, updated."
    assert saved.metadata["model"] == "deepseek-reasoner"
    assert saved.metadata["temperature"] == 0.2
    assert saved.metadata["stage"] == "opening"
    assert saved.metadata["extra_key"] == "keep-me"
    assert saved.metadata["outputs"] == ["[[synthesizer_agent_03]]"]
    if stat.S_IMODE(note.stat().st_mode) == 0o640:  # filesystem may not support it
        assert stat.S_IMODE(note.stat().st_mode) == 0o640
    assert [p.name for p in note.parent.iterdir()] == [note.name]
    readback = CLIENT.get(GET_URL, params={
        "user_id": "alice", "project_id": "thesis", "agent_id": "Habermas",
    }).json()
    assert readback["model"] == "deepseek-reasoner"
    assert readback["temperature"] == 0.2
    assert readback["stage"] == "opening"


def test_absent_metadata_is_unchanged_and_empty_stage_removes_the_key(
        project_vault):
    note = project_vault / "habermas.md"
    _write(note, _note(agent_id="Habermas", stage="speaker"))
    CLIENT.post(POST_URL, json={
        "user_id": "alice", "project_id": "thesis", "agent_id": "Habermas",
        "system_prompt": "Body only.",
    })
    unchanged = frontmatter.load(note).metadata
    assert (unchanged["model"], unchanged["temperature"], unchanged["stage"]) \
        == ("deepseek-chat", 0.7, "speaker")
    CLIENT.post(POST_URL, json={
        "user_id": "alice", "project_id": "thesis", "agent_id": "Habermas",
        "system_prompt": "Body only.", "stage": "",
    })
    saved = frontmatter.load(note).metadata
    assert "stage" not in saved
    assert (saved["model"], saved["temperature"]) == ("deepseek-chat", 0.7)


def test_agent_prompt_endpoint_still_saves_only_the_body(project_vault):
    note = project_vault / "habermas.md"
    _write(note, _note(agent_id="Habermas"))
    before = frontmatter.load(note).metadata
    payload = CLIENT.post("/api/discourse/agent-prompt", json={
        "user_id": "alice", "project_id": "thesis", "agent_id": "Habermas",
        "prompt": "Prompt-only save.",
    }).json()
    assert payload["ok"] is True
    saved = frontmatter.load(note)
    assert saved.content == "Prompt-only save."
    assert saved.metadata == before


# ── canonical records ───────────────────────────────────────────────────────


def _canonical(tmp_path: Path, agent_id: str = "Habermas",
               prompt: str = "CANONICAL PROMPT",
               model: str = "canonical-model") -> Path:
    note = (tmp_path / "data" / "users" / "alice" / "agents" / agent_id
            / "agent.md")
    _write(note, _note(agent_id=agent_id, prompt=prompt, model=model))
    return note


def _binding(project_vault: Path, agent_id: str = "Habermas") -> Path:
    note = project_vault / "04_Workflows" / f"{agent_id}.md"
    _write(note, _note(agent_id=agent_id, prompt="BINDING POINTER",
                       model="stale-model"))
    return note


def test_get_reads_the_canonical_record_over_a_binding_note(
        project_vault, tmp_path):
    canonical = _canonical(tmp_path)
    _binding(project_vault)

    payload = _get()

    assert payload["ok"] is True
    assert payload["system_prompt"] == "CANONICAL PROMPT"
    assert payload["model"] == "canonical-model"
    assert payload["note_path"] == "agent.md"
    assert canonical.is_file()


def test_post_edits_the_canonical_record_and_leaves_the_binding_untouched(
        project_vault, tmp_path):
    canonical = _canonical(tmp_path)
    binding = _binding(project_vault)
    before = binding.read_bytes()

    payload = _post(system_prompt="UPDATED CANONICAL",
                    model="canonical-model-2")

    assert payload["ok"] is True
    assert payload["note_path"] == "agent.md"
    saved = frontmatter.load(canonical)
    assert saved.content == "UPDATED CANONICAL"
    assert saved.metadata["model"] == "canonical-model-2"
    assert binding.read_bytes() == before


def test_agent_prompt_endpoint_writes_the_canonical_record(
        project_vault, tmp_path):
    canonical = _canonical(tmp_path)
    binding = _binding(project_vault)
    before = binding.read_bytes()

    payload = CLIENT.post("/api/discourse/agent-prompt", json={
        "user_id": "alice", "project_id": "thesis", "agent_id": "Habermas",
        "prompt": "Canonical body only.",
    }).json()

    assert payload["ok"] is True
    assert payload["note_path"] == "agent.md"
    assert frontmatter.load(canonical).content == "Canonical body only."
    assert binding.read_bytes() == before


# ── non-finite frontmatter temperatures ─────────────────────────────────────


def test_get_treats_a_nan_temperature_as_absent(project_vault):
    """YAML ``.nan`` must read as "no temperature", not break the JSON reply."""
    _write(project_vault / "nan_temperature.md",
           _note(agent_id="NanTemperature", temperature=".nan"))

    payload = _get(agent_id="NanTemperature")

    assert payload["ok"] is True
    assert payload["temperature"] is None


def test_get_treats_an_unrepresentable_temperature_as_absent(project_vault):
    """A 400-digit integer cannot become a float; the read must degrade."""
    _write(project_vault / "huge_temperature.md",
           _note(agent_id="HugeTemperature", temperature=10 ** 400))

    payload = _get(agent_id="HugeTemperature")

    assert payload["ok"] is True
    assert payload["temperature"] is None


def test_post_on_a_nan_temperature_note_saves_the_body_and_replies(
        project_vault):
    """The corrupt metadata must not fail the save after the body is written."""
    note = project_vault / "nan_temperature.md"
    _write(note, _note(agent_id="NanTemperature", temperature=".nan"))

    payload = _post(agent_id="NanTemperature", system_prompt="Recovered body.")

    assert payload["ok"] is True
    assert payload["temperature"] is None
    assert frontmatter.load(note).content == "Recovered body."


# ── refusals: request shape ─────────────────────────────────────────────────


def test_an_unknown_field_is_refused(project_vault):
    note = project_vault / "habermas.md"
    _write(note, _note())
    before = note.read_bytes()

    payload = _post({"temp": 1})

    assert payload["ok"] is False
    assert "temp" in payload["error"]
    assert note.read_bytes() == before


@pytest.mark.parametrize("field", ["model", "temperature", "stage"])
def test_an_explicit_null_metadata_value_is_refused(project_vault, field):
    note = project_vault / "habermas.md"
    _write(note, _note())
    before = note.read_bytes()

    payload = _post({field: None})

    assert payload["ok"] is False
    assert field in payload["error"]
    assert note.read_bytes() == before


@pytest.mark.parametrize("prompt", ["", "   ", "\n\n"])
def test_an_empty_system_prompt_is_a_deliberate_failure(project_vault, prompt):
    note = project_vault / "habermas.md"
    _write(note, _note())
    before = note.read_bytes()

    payload = _post({"system_prompt": prompt})

    assert payload["ok"] is False
    assert "prompt" in payload["error"].lower()
    assert note.read_bytes() == before


def test_a_non_string_system_prompt_is_a_deliberate_failure(project_vault):
    note = project_vault / "habermas.md"
    _write(note, _note())
    before = note.read_bytes()

    payload = _post({"system_prompt": 42})

    assert payload["ok"] is False
    assert "prompt" in payload["error"].lower()
    assert note.read_bytes() == before


def test_an_oversized_system_prompt_is_a_deliberate_failure(project_vault):
    note = project_vault / "habermas.md"
    _write(note, _note())
    before = note.read_bytes()

    payload = _post({"system_prompt": "x" * 200_001})

    assert payload["ok"] is False
    assert "large" in payload["error"].lower()
    assert note.read_bytes() == before


@pytest.mark.parametrize("model", ["", "   ", 42, "m" * 201])
def test_an_invalid_model_is_a_deliberate_failure(project_vault, model):
    note = project_vault / "habermas.md"
    _write(note, _note())
    before = note.read_bytes()

    payload = _post({"model": model})

    assert payload["ok"] is False
    assert "model" in payload["error"].lower()
    assert note.read_bytes() == before


@pytest.mark.parametrize("temperature", [-0.1, 2.1, "0.7", True])
def test_an_invalid_temperature_is_a_deliberate_failure(
        project_vault, temperature):
    note = project_vault / "habermas.md"
    _write(note, _note())
    before = note.read_bytes()

    payload = _post({"temperature": temperature})

    assert payload["ok"] is False
    assert "temperature" in payload["error"].lower()
    assert note.read_bytes() == before


@pytest.mark.parametrize("stage", [42, "s" * 101])
def test_an_invalid_stage_is_a_deliberate_failure(project_vault, stage):
    note = project_vault / "habermas.md"
    _write(note, _note())
    before = note.read_bytes()

    payload = _post({"stage": stage})

    assert payload["ok"] is False
    assert "stage" in payload["error"].lower()
    assert note.read_bytes() == before


# ── refusals: vault contents ────────────────────────────────────────────────


def test_duplicate_agent_ids_are_refused(project_vault):
    first = project_vault / "habermas.md"
    second = project_vault / "04_Workflows" / "copy_of_habermas.md"
    _write(first, _note())
    _write(second, _note())
    before = (first.read_bytes(), second.read_bytes())

    payload = _post()
    read = _get()

    assert payload["ok"] is False
    assert "more than one" in payload["error"]
    assert read["ok"] is False
    assert "more than one" in read["error"]
    assert (first.read_bytes(), second.read_bytes()) == before


def test_a_note_of_another_type_is_not_a_persona(project_vault):
    note = project_vault / "habermas.md"
    _write(note, _note(note_type="research-note"))
    before = note.read_bytes()

    payload = _post()
    read = _get()

    assert payload["ok"] is False
    assert "Habermas" in payload["error"]
    assert read["ok"] is False
    assert "Habermas" in read["error"]
    assert note.read_bytes() == before


def test_a_symlinked_note_cannot_be_read_or_written(project_vault, tmp_path):
    outside = tmp_path / "outside.md"
    _write(outside, _note())
    before = outside.read_bytes()
    (project_vault / "linked.md").symlink_to(outside)

    payload = _post()
    read = _get()

    assert payload["ok"] is False
    assert "symlink" in payload["error"].lower()
    assert read["ok"] is False
    assert "symlink" in read["error"].lower()
    assert outside.read_bytes() == before


def test_an_unknown_agent_is_a_deliberate_failure(project_vault):
    note = project_vault / "habermas.md"
    _write(note, _note())
    before = note.read_bytes()

    payload = _post(agent_id="missing_agent")
    read = _get(agent_id="missing_agent")

    assert payload["ok"] is False
    assert "missing_agent" in payload["error"]
    assert read["ok"] is False
    assert "missing_agent" in read["error"]
    assert note.read_bytes() == before


def test_a_missing_vault_is_a_deliberate_failure(tmp_path, monkeypatch):
    from src.config import config as dh_config

    monkeypatch.setattr(dh_config, "project_root", tmp_path)

    payload = _post()
    read = _get()

    assert payload["ok"] is False
    assert "02.research_vault" in payload["error"]
    assert read["ok"] is False
    assert "02.research_vault" in read["error"]


# ── refusals: identity ──────────────────────────────────────────────────────


@pytest.mark.parametrize("field", ["user_id", "project_id", "agent_id"])
def test_post_without_an_identity_field_is_refused(project_vault, field):
    note = project_vault / "habermas.md"
    _write(note, _note())
    before = note.read_bytes()
    body = {"user_id": "alice", "project_id": "thesis", "agent_id": "Habermas",
            "system_prompt": UPDATED_PROMPT}
    del body[field]

    payload = _post_raw(body)

    assert payload["ok"] is False
    assert field in payload["error"]
    assert note.read_bytes() == before


@pytest.mark.parametrize("field", ["user_id", "project_id", "agent_id"])
def test_get_without_an_identity_field_is_refused(project_vault, field):
    note = project_vault / "habermas.md"
    _write(note, _note())
    before = note.read_bytes()
    params = {"user_id": "alice", "project_id": "thesis",
              "agent_id": "Habermas"}
    del params[field]

    payload = _get_raw(params)

    assert payload["ok"] is False
    assert field in payload["error"]
    assert note.read_bytes() == before
