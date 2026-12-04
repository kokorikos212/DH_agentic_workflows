"""Broad project write/delete tools with read-back verification."""

import json
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402,F401 — binds talos_src

from talos_src.core.agent.registry import TOOL_REGISTRY  # noqa: E402

SCHEMA = json.dumps({"nodes": [], "edges": []})


@pytest.fixture
def project_root(tmp_path, monkeypatch):
    from src.config import config as dh_config

    monkeypatch.setattr(dh_config, "project_root", tmp_path)
    return tmp_path / "data" / "users" / "alice" / "projects" / "thesis"


def _write(**arguments):
    raw = TOOL_REGISTRY.dispatch(
        "project_write", "alice", "thesis", arguments)
    return json.loads(raw)


def _delete(**arguments):
    raw = TOOL_REGISTRY.dispatch(
        "project_delete", "alice", "thesis", arguments)
    return json.loads(raw)


def test_create_writes_and_verifies_a_canvas(project_root):
    path = "Verse/02.research_vault/EXPERIMENTS/Schemas/fresh.canvas"

    result = _write(op="create", path=path, content=SCHEMA)

    assert result["ok"] is True
    assert result["verified"] is True
    written = project_root / path
    assert written.read_text(encoding="utf-8") == SCHEMA


def test_create_refuses_existing_and_replace_needs_confirmation(project_root):
    path = "notes/one.md"
    assert _write(op="create", path=path, content="one")["ok"] is True

    refused = _write(op="create", path=path, content="two")
    assert refused["ok"] is False
    assert "already exists" in refused["error"]

    unconfirmed = _write(op="replace", path=path, content="two")
    assert unconfirmed["ok"] is False
    assert "confirm=true" in unconfirmed["error"]

    replaced = _write(
        op="replace", path=path, content="two", confirm=True)
    assert replaced["ok"] is True
    assert (project_root / path).read_text(encoding="utf-8") == "two"


def test_invalid_json_and_append_to_json_are_refused(project_root):
    bad = _write(op="create", path="notes/bad.canvas", content="{not json")
    assert bad["ok"] is False
    assert "valid JSON" in bad["error"]

    path = "notes/data.json"
    assert _write(op="create", path=path, content='{"a":1}')["ok"] is True
    appended = _write(op="append", path=path, content='{"b":2}')
    assert appended["ok"] is False
    assert "append" in appended["error"]


def test_append_and_mkdir_verify(project_root):
    path = "notes/log.md"
    assert _write(op="create", path=path, content="a")["ok"] is True
    assert _write(op="append", path=path, content="b")["ok"] is True
    assert (project_root / path).read_text(encoding="utf-8") == "ab"

    made = _write(op="mkdir", path="notes/sub/deeper")
    assert made["ok"] is True
    assert (project_root / "notes/sub/deeper").is_dir()


def test_move_and_copy_verify_source_and_destination(project_root):
    source = "notes/source.md"
    moved = "notes/moved.md"
    copied = "notes/copied.md"
    assert _write(op="create", path=source, content="payload")["ok"] is True

    result = _write(op="move", path=source, destination=moved)
    assert result["ok"] is True
    assert not (project_root / source).exists()
    assert (project_root / moved).read_text(encoding="utf-8") == "payload"

    result = _write(op="copy", path=moved, destination=copied)
    assert result["ok"] is True
    assert (project_root / moved).read_text(encoding="utf-8") == "payload"
    assert (project_root / copied).read_text(encoding="utf-8") == "payload"


def test_delete_is_a_dry_run_then_moves_any_file_to_trash(project_root):
    path = "Verse/02.research_vault/EXPERIMENTS/Schemas/old.canvas"
    assert _write(op="create", path=path, content=SCHEMA)["ok"] is True

    dry = _delete(paths=[path])
    assert dry["ok"] is True and dry["dry_run"] is True
    assert (project_root / path).is_file()

    result = _delete(paths=[path], confirm=True, reason="redundant")
    assert result["ok"] is True
    assert result["verified"] is True
    assert not (project_root / path).exists()
    trash = project_root / result["trash_path"]
    assert (trash / path).is_file()
    assert (trash / "manifest.json").is_file()


def test_delete_a_directory_and_verify_its_fingerprint(project_root):
    folder = "EXPERIMENTS/Reports/old"
    assert _write(
        op="create", path=f"{folder}/a.md", content="a")["ok"] is True
    assert _write(
        op="create", path=f"{folder}/b.md", content="b")["ok"] is True

    result = _delete(paths=[folder], confirm=True)

    assert result["ok"] is True
    assert result["items"][0]["verified"] is True
    assert not (project_root / folder).exists()
    assert (project_root / result["trash_path"] / folder / "a.md").is_file()


def test_permanent_delete_is_only_allowed_inside_trash(project_root):
    path = "notes/old.md"
    assert _write(op="create", path=path, content="old")["ok"] is True

    refused = _delete(paths=[path], mode="permanent", confirm=True)
    assert refused["ok"] is False
    assert "not inside a trash" in refused["error"]

    trashed = _delete(paths=[path], confirm=True)
    archived = trashed["trash_path"] + "/" + path
    purged = _delete(paths=[archived], mode="permanent", confirm=True)
    assert purged["ok"] is True
    assert purged["verified"] is True
    assert not (project_root / archived).exists()


def test_delete_rejects_overlapping_paths_and_escapes(project_root):
    assert _write(op="mkdir", path="notes/folder")["ok"] is True
    assert _write(
        op="create", path="notes/folder/a.md", content="a")["ok"] is True

    overlap = _delete(paths=["notes/folder", "notes/folder/a.md"])
    assert overlap["ok"] is False
    assert "Overlapping" in overlap["error"]

    escape = _delete(paths=["../outside.md"])
    assert escape["ok"] is False
