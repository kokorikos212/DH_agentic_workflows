"""Verse safe core: path containment, quota, settings and repository discovery."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

import app  # noqa: F401 — binds engine roots and loads talos_src

from talos_src.core import verse_safe
from talos_src.core.vault.agents import is_agent_workflow_note

PERSONA = """---
type: agent-workflow-node
agent_id: analyst_agent_01
title: Analyst
model: test-model
---
Analyse the sources.
"""

NOT_PERSONA = """---
type: note
title: Journal
---
Just a note.
"""


@pytest.fixture
def data_root(tmp_path, monkeypatch):
    from src import auth as dh_auth
    from src.config import config as dh_config

    monkeypatch.setattr(dh_config, "project_root", tmp_path)
    monkeypatch.setattr(dh_auth, "USERS_DIR", tmp_path / "data" / "users")
    user_dir = tmp_path / "data" / "users" / "alice"
    user_dir.mkdir(parents=True)
    return tmp_path


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_safe_name_and_dir_do_not_create(data_root):
    assert verse_safe.safe_name("alice") == "alice_Verse"
    safe = verse_safe.safe_dir("alice")
    assert safe == data_root / "data" / "users" / "alice" / "alice_Verse"
    assert not safe.exists()


def test_ensure_safe_dir_creates_and_quota_default(monkeypatch):
    monkeypatch.delenv("TALOS_VERSE_SAFE_QUOTA_BYTES", raising=False)
    assert verse_safe.quota_bytes() == 5 * 1024 ** 3
    created = verse_safe.ensure_safe_dir("alice")
    assert created.is_dir()
    assert created == verse_safe.safe_dir("alice")


def test_quota_env_override_and_invalid_fallback(monkeypatch):
    monkeypatch.setenv("TALOS_VERSE_SAFE_QUOTA_BYTES", "12345")
    assert verse_safe.quota_bytes() == 12345
    monkeypatch.setenv("TALOS_VERSE_SAFE_QUOTA_BYTES", "not-a-number")
    assert verse_safe.quota_bytes() == 5 * 1024 ** 3
    monkeypatch.setenv("TALOS_VERSE_SAFE_QUOTA_BYTES", "-10")
    assert verse_safe.quota_bytes() == 5 * 1024 ** 3


def test_resolve_safe_path_accepts_nested_and_arbitrary_names(data_root):
    root = verse_safe.ensure_safe_dir("alice")
    for rel in (
        "folder/agents/analyst.md",
        ".env",
        "settings.json",
        ".credentials.json",
        "nested/data.bin",
    ):
        safe_root, target, relative = verse_safe.resolve_safe_path("alice", rel)
        assert safe_root == root
        assert target == root / rel
        assert relative == rel


@pytest.mark.parametrize("bad", [
    "../outside.md", "/etc/passwd", "a/../../b.md", "a\x00b.md",
    "a\\b.md",
])
def test_resolve_safe_path_rejects_escapes(data_root, bad):
    verse_safe.ensure_safe_dir("alice")
    with pytest.raises(verse_safe.VerseSafeError):
        verse_safe.resolve_safe_path("alice", bad)


def test_resolve_safe_path_rejects_symlink_component(data_root, tmp_path):
    root = verse_safe.ensure_safe_dir("alice")
    outside = tmp_path / "outside"
    outside.mkdir()
    (root / "link").symlink_to(outside, target_is_directory=True)
    with pytest.raises(verse_safe.VerseSafeError):
        verse_safe.resolve_safe_path("alice", "link/evil.md")


def test_resolve_safe_path_must_exist(data_root):
    verse_safe.ensure_safe_dir("alice")
    with pytest.raises(verse_safe.VerseSafeError):
        verse_safe.resolve_safe_path("alice", "missing.md", must_exist=True)
    file_path = verse_safe.safe_dir("alice") / "present.md"
    file_path.write_text("x", encoding="utf-8")
    _root, target, rel = verse_safe.resolve_safe_path(
        "alice", "present.md", must_exist=True)
    assert target == file_path
    assert rel == "present.md"


def test_used_bytes_sums_regular_files(data_root):
    root = verse_safe.ensure_safe_dir("alice")
    _write(root / "a.md", "12345")
    _write(root / "sub" / "b.bin", "abc")
    assert verse_safe.used_bytes("alice") == 8
    assert verse_safe.used_bytes("nobody") == 0


def test_active_repository_round_trip_preserves_settings(data_root):
    from src.auth_keys import get_user_settings_path

    verse_safe.ensure_safe_dir("alice")
    (verse_safe.safe_dir("alice") / "my_agents").mkdir()
    settings = get_user_settings_path("alice")
    settings.write_text(
        '{"api_keys": {"LLM_API_KEY": "k"}, "llm_provider": "hf"}',
        encoding="utf-8")

    saved = verse_safe.set_active_repository("alice", "my_agents")
    assert saved == "my_agents"
    assert verse_safe.get_active_repository("alice") == "my_agents"
    import json
    data = json.loads(settings.read_text(encoding="utf-8"))
    assert data["api_keys"] == {"LLM_API_KEY": "k"}
    assert data["llm_provider"] == "hf"
    assert data["agents_repository"] == "my_agents"

    assert verse_safe.set_active_repository("alice", None) is None
    assert verse_safe.get_active_repository("alice") is None
    data = json.loads(settings.read_text(encoding="utf-8"))
    assert data["api_keys"] == {"LLM_API_KEY": "k"}
    assert data["llm_provider"] == "hf"

    verse_safe.set_active_repository("alice", "my_agents")
    assert verse_safe.set_active_repository("alice", "") is None
    assert verse_safe.get_active_repository("alice") is None


def test_set_active_repository_validates_directory(data_root):
    verse_safe.ensure_safe_dir("alice")
    with pytest.raises(verse_safe.VerseSafeError):
        verse_safe.set_active_repository("alice", "missing")
    with pytest.raises(verse_safe.VerseSafeError):
        verse_safe.set_active_repository("alice", "../outside")
    file_path = verse_safe.safe_dir("alice") / "note.md"
    file_path.write_text("x", encoding="utf-8")
    with pytest.raises(verse_safe.VerseSafeError):
        verse_safe.set_active_repository("alice", "note.md")


def test_is_agent_workflow_note(data_root):
    root = verse_safe.ensure_safe_dir("alice")
    _write(root / "agent.md", PERSONA)
    _write(root / "note.md", NOT_PERSONA)
    assert is_agent_workflow_note(root / "agent.md") is True
    assert is_agent_workflow_note(root / "note.md") is False
    assert is_agent_workflow_note(root / "missing.md") is False


def test_discover_repositories_recursive_and_active(data_root):
    verse_safe.ensure_safe_dir("alice")
    root = verse_safe.safe_dir("alice")
    _write(root / "my_agents" / "top.md", PERSONA)
    _write(root / "my_agents" / "team" / "sub.md", PERSONA.replace(
        "analyst_agent_01", "analyst_agent_02"))
    _write(root / "my_agents" / "notes" / "journal.md", NOT_PERSONA)
    _write(root / "second" / "a.md", PERSONA.replace(
        "analyst_agent_01", "analyst_agent_03"))
    _write(root / ".hidden" / "secret.md", PERSONA)
    _write(root / "root_note.md", PERSONA)
    _write(root / "empty" / ".keep", "")
    verse_safe.set_active_repository("alice", "empty")

    rows = verse_safe.discover_repositories("alice")
    by_path = {row["path"]: row for row in rows}
    assert set(by_path) == {"my_agents", "second", "empty"}
    assert by_path["my_agents"]["persona_count"] == 2
    assert by_path["my_agents"]["is_active"] is False
    assert by_path["second"]["persona_count"] == 1
    assert by_path["empty"]["persona_count"] == 0
    assert by_path["empty"]["is_active"] is True
    assert by_path["my_agents"]["label"] == "my_agents"
    assert "my_agents/team" not in by_path
    assert ".hidden" not in by_path
