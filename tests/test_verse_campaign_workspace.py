"""Campaign workspace copy with an active safe Verse repository."""

from __future__ import annotations

import json

import pytest

import app  # noqa: F401 — binds engine roots and loads talos_src

from talos_src.core.experiment.campaign import (
    CampaignConfig,
    CampaignError,
    _copy_workspace,
)


def _config(output_dir):
    return CampaignConfig(
        user_id="alice",
        project_id="thesis",
        topic="Legitimacy?",
        schemes=("04_Workflows/scheme.md",),
        participant_rosters=(None,),
        models=(None,),
        temperatures=(None,),
        memory_enabled=(False,),
        repetitions=1,
        max_chars=100,
        output_dir=output_dir,
    )


def _write(path, text="x"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_copy_workspace_uses_active_safe_repository(tmp_path):
    user_root = tmp_path / "data" / "users" / "alice"
    safe_repo = user_root / "alice_Verse" / "my_agents"
    _write(safe_repo / "personas" / "analyst.md", "agent note")
    _write(user_root / "agents" / "lib_agent" / "agent.md", "library note")
    (user_root / "settings.json").write_text(json.dumps({
        "agents_repository": "my_agents",
        "api_keys": {"LLM_API_KEY": "secret"},
        "llm_provider": "hf",
    }), encoding="utf-8")
    output = tmp_path / "out"

    workspace, dest_vault = _copy_workspace(_config(output), tmp_path, output)

    assert dest_vault == (workspace / "data" / "users" / "alice"
                          / "alice_Verse" / "my_agents")
    assert (dest_vault / "personas" / "analyst.md").read_text() == "agent note"
    assert (workspace / "data" / "users" / "alice" / "agents" / "lib_agent"
            / "agent.md").is_file()
    settings = workspace / "data" / "users" / "alice" / "settings.json"
    assert json.loads(settings.read_text()) == {
        "agents_repository": "my_agents"}
    assert "secret" not in settings.read_text()
    assert not (user_root / "projects" / "thesis" / "Verse"
                / "02.research_vault").exists()

    from src.config import config as dh_config
    from talos_src.core.vault.repository import resolve_verse_root

    previous = dh_config.project_root
    try:
        dh_config.project_root = workspace
        assert resolve_verse_root("alice", "thesis") == dest_vault
    finally:
        dh_config.project_root = previous


def test_copy_workspace_keeps_legacy_project_vault_layout(tmp_path):
    user_root = tmp_path / "data" / "users" / "alice"
    project_vault = (user_root / "projects" / "thesis" / "Verse"
                     / "02.research_vault")
    _write(project_vault / "legacy.md", "legacy")
    output = tmp_path / "out"

    workspace, dest_vault = _copy_workspace(_config(output), tmp_path, output)

    assert dest_vault == (workspace / "data" / "users" / "alice" / "projects"
                          / "thesis" / "Verse" / "02.research_vault")
    assert (dest_vault / "legacy.md").read_text() == "legacy"
    settings = workspace / "data" / "users" / "alice" / "settings.json"
    assert not settings.exists()


def test_copy_workspace_rejects_output_inside_safe(tmp_path):
    user_root = tmp_path / "data" / "users" / "alice"
    safe_repo = user_root / "alice_Verse" / "my_agents"
    _write(safe_repo / "analyst.md", "agent note")
    (user_root / "settings.json").write_text(
        '{"agents_repository": "my_agents"}', encoding="utf-8")
    for output in (safe_repo / "out", user_root / "alice_Verse" / "other"):
        with pytest.raises(CampaignError):
            _copy_workspace(_config(output), tmp_path, output)


def test_copy_workspace_rejects_escaping_repository_setting(tmp_path):
    user_root = tmp_path / "data" / "users" / "alice"
    _write(user_root / "settings.json", json.dumps(
        {"agents_repository": "../outside"}))
    with pytest.raises(CampaignError):
        _copy_workspace(_config(tmp_path / "out"), tmp_path, tmp_path / "out")
