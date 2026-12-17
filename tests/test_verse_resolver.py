"""Dynamic Verse root resolution across Screen 4, experiments and agents."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

import app as app_module  # noqa: F401 — binds engine roots and loads talos_src

from talos_src.core import verse_safe
from talos_src.core.vault.repository import (
    VerseRepositoryError,
    resolve_verse_root,
)
from talos_src.core.vault.agents import resolve_persona_folder

CLIENT = TestClient(app_module.app)
SECRET = "s" * 40

PERSONA = """---
type: agent-workflow-node
agent_id: analyst_agent_01
pipeline: deliberative_triangulation
title: Source Analyst
model: test-model
---
Analyse the sources.
"""

SECOND_PERSONA = PERSONA.replace("analyst_agent_01", "analyst_agent_02")
SCENARIO = """---
type: experiment-topic
title: Test Scenario
---
## Experiment topic
Should the harbour levy pass?
"""


def _write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


@pytest.fixture
def env(tmp_path, monkeypatch):
    from src import auth as dh_auth
    from src.auth_keys import create_session_token
    from src.config import config as dh_config

    monkeypatch.setattr(dh_config, "project_root", tmp_path)
    monkeypatch.setattr(dh_auth, "USERS_DIR", tmp_path / "data" / "users")
    monkeypatch.setenv("TALOS_LOGS_DIR", str(tmp_path / "logs"))
    monkeypatch.setenv("TALOS_SESSION_SECRET", SECRET)
    monkeypatch.setenv("TALOS_PUBLIC_MODE", "false")
    (tmp_path / "data" / "users" / "alice" / "projects" / "thesis").mkdir(
        parents=True)
    headers = {"Authorization": f"Bearer {create_session_token('alice')}"}
    return tmp_path, headers


def test_resolver_falls_back_to_legacy_project_vault(env):
    root, _headers = env
    legacy = (root / "data" / "users" / "alice" / "projects" / "thesis"
              / "Verse" / "02.research_vault")
    assert resolve_verse_root("alice", "thesis") == legacy
    assert resolve_persona_folder("alice", "thesis") == legacy


def test_resolver_uses_active_safe_repository_and_prefix(env):
    root, _headers = env
    safe = verse_safe.ensure_safe_dir("alice")
    (safe / "my_agents" / "team").mkdir(parents=True)
    verse_safe.set_active_repository("alice", "my_agents")

    assert resolve_verse_root("alice", "thesis") == safe / "my_agents"
    assert resolve_verse_root("alice", "thesis", "verse:my_agents/team") == (
        safe / "my_agents" / "team")

    project_folder = (root / "data" / "users" / "alice" / "projects" /
                      "thesis" / "data" / "personas")
    project_folder.mkdir(parents=True)
    assert resolve_verse_root(
        "alice", "thesis", "data/personas") == project_folder


def test_resolver_errors_on_missing_active_or_explicit_repository(env):
    _root, _headers = env
    safe = verse_safe.ensure_safe_dir("alice")
    (safe / "gone" / "..").resolve()
    path = safe / "gone"
    path.mkdir()
    verse_safe.set_active_repository("alice", "gone")
    path.rmdir()

    with pytest.raises(VerseRepositoryError) as exc:
        resolve_verse_root("alice", "thesis")
    assert "gone" in str(exc.value)
    with pytest.raises(VerseRepositoryError):
        resolve_verse_root("alice", "thesis", "verse:missing")


def test_workflow_graph_reads_active_safe_repository(env):
    _root, headers = env
    safe = verse_safe.ensure_safe_dir("alice")
    _write(safe / "my_agents" / "analyst.md", PERSONA)
    _write(safe / "other" / "second.md", SECOND_PERSONA)
    verse_safe.set_active_repository("alice", "my_agents")

    default = CLIENT.get(
        "/api/discourse/workflow-graph",
        params={"project_id": "thesis"}, headers=headers).json()
    assert default["ok"] is True
    assert [node["id"] for node in default["nodes"]] == ["analyst_agent_01"]

    explicit = CLIENT.get(
        "/api/discourse/workflow-graph",
        params={"project_id": "thesis", "folder": "verse:other"},
        headers=headers).json()
    assert explicit["ok"] is True
    assert [node["id"] for node in explicit["nodes"]] == ["analyst_agent_02"]


def test_agent_note_reads_and_saves_in_active_safe_repository(env):
    _root, headers = env
    safe = verse_safe.ensure_safe_dir("alice")
    note = safe / "my_agents" / "analyst.md"
    _write(note, PERSONA)
    verse_safe.set_active_repository("alice", "my_agents")

    params = {"project_id": "thesis", "agent_id": "analyst_agent_01"}
    read = CLIENT.get(
        "/api/discourse/agent-note", params=params, headers=headers).json()
    assert read["ok"] is True
    assert "Analyse the sources." in read["system_prompt"]

    saved = CLIENT.post(
        "/api/discourse/agent-note", headers=headers,
        json={**params, "system_prompt": "Updated in the safe."}).json()
    assert saved["ok"] is True
    assert "Updated in the safe." in note.read_text(encoding="utf-8")


def test_experiment_vault_and_network_run_use_active_safe(env):
    from talos_src.core.experiment.vault import list_scenarios, vault_root

    _root, headers = env
    safe = verse_safe.ensure_safe_dir("alice")
    repo = safe / "my_agents"
    for index in range(8):
        _write(repo / "cast" / f"agent_{index:02d}.md",
               PERSONA.replace("analyst_agent_01", f"agent_{index:02d}"))
    _write(repo / "EXPERIMENTS" / "Senarios" / "harbour.md", SCENARIO)
    verse_safe.set_active_repository("alice", "my_agents")

    assert vault_root("alice", "thesis") == repo
    scenarios = list_scenarios(vault_root("alice", "thesis"))
    assert [row["path"] for row in scenarios] == [
        "EXPERIMENTS/Senarios/harbour.md"]

    response = CLIENT.post(
        "/api/discourse/experiments/network", headers=headers,
        json={
            "project_id": "thesis",
            "topology": "line",
            "num_agents": 8,
            "rounds": 8,
            "experiment_id": "safe-line",
        })
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["ok"] is True
    output = repo / "EXPERIMENTS" / "Networks" / "safe-line"
    assert (output / "Network.md").is_file()
    assert (repo / data["scenario_path"]).is_file()


def test_deliberation_peer_and_dialogue_resolve_active_safe(env):
    from talos_src.core.agent.dialogue_experiment import _vault_path
    from talos_src.core.agent.peer_messages import load_visible_agents
    from talos_src.routers.deliberation import _project_vault

    _root, _headers = env
    safe = verse_safe.ensure_safe_dir("alice")
    repo = safe / "my_agents"
    _write(repo / "analyst.md", PERSONA)
    verse_safe.set_active_repository("alice", "my_agents")

    assert _project_vault("alice", "thesis") == repo.resolve()
    assert _vault_path("alice", "thesis") == repo
    visible = load_visible_agents("alice", "thesis")
    assert {agent.agent_id for agent in visible} == {"analyst_agent_01"}


def test_branching_reports_follow_active_safe_verse(env):
    _root, headers = env
    safe = verse_safe.ensure_safe_dir("alice")
    report = {
        "schema": "branching_deliberation/v1",
        "run_id": "safe-run",
        "generated_at": "2026-03-01T00:00:00Z",
        "topic": "Harbour levy",
        "baseline": {"turns": [{"turn": 1}]},
        "branches": {},
        "divergence": {},
        "isolation": {},
    }
    _write(safe / "my_agents" / "EXPERIMENTS" / "branching" / "safe-run"
           / "report.json", json.dumps(report))
    verse_safe.set_active_repository("alice", "my_agents")

    listing = CLIENT.get(
        "/api/discourse/experiments/reports",
        params={"project_id": "thesis"}, headers=headers).json()
    assert listing["ok"] is True
    assert [row["run_id"] for row in listing["reports"]] == ["safe-run"]
    assert listing["reports"][0]["path"] == (
        "EXPERIMENTS/branching/safe-run/report.json")

    detail = CLIENT.get(
        "/api/discourse/experiments/report",
        params={"project_id": "thesis",
                "path": "EXPERIMENTS/branching/safe-run/report.json"},
        headers=headers).json()
    assert detail["ok"] is True
    assert detail["path"] == "EXPERIMENTS/branching/safe-run/report.json"
    assert detail["report"]["run_id"] == "safe-run"
