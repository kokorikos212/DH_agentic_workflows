"""Experiment-aware agent tools, against a real temporary project."""

import json
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402,F401 — binds talos_src
from talos_src.core.agent.registry import TOOL_REGISTRY  # noqa: E402
from tests.test_experiment_vault import _seed  # noqa: E402


@pytest.fixture
def vault(tmp_path, monkeypatch):
    from src.config import config as dh_config

    monkeypatch.setattr(dh_config, "project_root", tmp_path)
    root = (tmp_path / "data" / "users" / "alice" / "projects" / "thesis"
            / "Verse" / "02.research_vault")
    _seed(root)
    _seed_failed_network(root)
    return root


def _seed_failed_network(vault: Path) -> None:
    run = vault / "EXPERIMENTS" / "Networks" / "failed-1"
    (run / "Agents").mkdir(parents=True)
    (run / "Agents" / "alpha.md").write_text("# Alpha\n", encoding="utf-8")
    (run / "Agents" / "beta.md").write_text("# Beta\n", encoding="utf-8")
    (run / "Network.canvas").write_text(
        json.dumps({"nodes": [], "edges": []}), encoding="utf-8")
    (run / "manifest.json").write_text(json.dumps({
        "experiment_id": "failed-1",
        "generated_at": "2026-01-01T00:00:00Z",
        "topology": "scale_free",
        "scenario_path": "EXPERIMENTS/Senarios/Harbour.md",
        "scenario_title": "Harbour",
        "log_path": "EXPERIMENTS/Logs/log(failed-1).md",
        "metrics": {"num_nodes": 3, "num_edges": 2},
        "params": {"rounds": 1},
        "final": {"coverage": 1.0},
        "nodes": [],
        "edges": [],
    }), encoding="utf-8")
    logs = vault / "EXPERIMENTS" / "Logs"
    logs.mkdir(parents=True, exist_ok=True)
    (logs / "log(failed-1).md").write_text(
        "---\n"
        "type: experiment-log\n"
        "title: log(failed-1)\n"
        "scenario: '[[Harbour]]'\n"
        "schema: '[[triad.canvas]]'\n"
        "created: '2026-01-01'\n"
        "---\n\n"
        "# Deliberation log · Harbour × triad\n\n"
        "## Run · 2026-01-01T00:00:00Z · failed-1\n\n"
        "- **Cast:** alpha → beta\n\n"
        "<!-- run:end failed-1 · complete -->\n",
        encoding="utf-8")


def _call(name: str, **arguments):
    raw = TOOL_REGISTRY.dispatch(name, "alice", "thesis", arguments)
    return json.loads(raw)


def test_inventory_lists_experiments_and_network_health(vault):
    data = _call("experiment_inventory", limit=10, include_reports=True)

    assert data["ok"] is True
    assert data["counts"]["scenarios"] == 1
    assert data["counts"]["schemas"] == 1
    assert data["counts"]["network_runs"] == 1
    assert data["network_runs"][0]["experiment_id"] == "failed-1"
    assert data["network_runs"][0]["nodes"] == 3
    assert data["network_runs"][0]["has_manifest"] is True
    assert data["logs"][0]["last_status"] == "complete"
    assert data["counts"]["trash"] == 0


def test_schema_detail_and_preview_are_compact(vault):
    detail = _call("experiment_schema_detail", schema="triad")
    assert detail["ok"] is True
    assert [row["agent_id"] for row in detail["cast"]] == [
        "alpha", "beta", "gamma"]
    assert detail["closed_loop"] is True

    preview = _call(
        "experiment_preview", scenario="Harbour", schema="triad",
        max_chars=100)
    assert preview["ok"] is True
    assert preview["provider_calls"] == 6
    assert preview["closed_loop"] is True
    assert [turn["speaker"] for turn in preview["turns"]] == [
        "alpha", "beta", "gamma"]


def test_create_scenario_uses_the_schema_cast(vault):
    result = _call(
        "experiment_create_scenario",
        topic="A new harbour levy",
        schema="triad",
        max_chars=100,
    )

    assert result["ok"] is True
    assert result["cast"] == ["alpha", "beta", "gamma"]
    assert result["preview_ok"] is True
    assert (vault / result["path"]).is_file()


def test_delete_is_dry_run_then_moves_to_trash(vault):
    dry = _call("experiment_delete", experiment_id="failed-1")
    assert dry["ok"] is True and dry["dry_run"] is True
    assert (vault / "EXPERIMENTS" / "Networks" / "failed-1").is_dir()
    assert any("log(failed-1).md" in path for path in dry["paths"])

    result = _call(
        "experiment_delete", experiment_id="failed-1", confirm=True,
        reason="failed test")
    assert result["ok"] is True and result["deleted"] is True
    assert not (vault / "EXPERIMENTS" / "Networks" / "failed-1").exists()
    assert not (vault / "EXPERIMENTS" / "Logs" / "log(failed-1).md").exists()
    assert (vault / result["trash_path"]).is_dir()

    inventory = _call("experiment_inventory", limit=10)
    assert all(row["experiment_id"] != "failed-1"
               for row in inventory["network_runs"])
    assert inventory["counts"]["trash"] == 1
    assert inventory["trash"][0]["experiment_ids"] == ["failed-1"]


def test_open_view_returns_structured_actions(vault):
    action = _call(
        "open_view", kind="network_experiment", experiment_id="failed-1")
    assert action["ok"] is True
    assert action["ui_action"] == {
        "kind": "network_experiment", "experiment_id": "failed-1"}

    tab = _call("open_view", kind="experiment_tab", tab="reports")
    assert tab["ui_action"] == {
        "kind": "experiment_tab", "tab": "reports"}

    missing = _call(
        "open_view", kind="network_experiment", experiment_id="missing")
    assert missing["ok"] is False


def test_platform_capabilities_names_the_experiment_tools():
    data = _call("platform_capabilities")
    assert data["screens"]["4"].startswith("Agentic Workflow Studio")
    assert "experiment_create_scenario" in data["experiment_tools"]
    assert "open_view" in data["experiment_tools"]
