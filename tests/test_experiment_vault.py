# tests/test_experiment_vault.py
"""Scenario notes and canvas schemas: real temp vaults, no doubles."""

import json
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402,F401 — binds talos_src

from talos_src.core.experiment.types import ExperimentError  # noqa: E402
from talos_src.core.experiment.vault import (  # noqa: E402
    build_plan,
    list_scenarios,
    load_scenario,
    load_schema,
    prepare_plan,
)


def _agent_note(path: Path, agent_id: str, label: str, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "---\n"
        f"type: agent-workflow-node\nagent_id: {agent_id}\ntitle: {label}\n"
        "model: default\ntemperature: 0.3\n"
        "---\n\n"
        f"{body}\n",
        encoding="utf-8",
    )


def _canvas(path: Path, refs, edges) -> None:
    _canvas_json(
        path,
        [{"id": node_id, "type": "file", "file": ref, "x": 0, "y": 0,
          "width": 300, "height": 200} for node_id, ref in refs],
        edges,
    )


def _canvas_json(path: Path, nodes, edges) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "nodes": nodes,
        "edges": [
            {"id": f"e{index}", "fromNode": source, "toNode": target}
            for index, (source, target) in enumerate(edges, start=1)
        ],
    }), encoding="utf-8")


def _seed(vault: Path) -> None:
    cast = vault / "04_Workflows" / "cast"
    _agent_note(cast / "alpha.md", "alpha", "Alpha", "You are Alpha.")
    _agent_note(cast / "beta.md", "beta", "Beta", "You are Beta.")
    _agent_note(cast / "gamma.md", "gamma", "Gamma", "You are Gamma.")
    _canvas(
        vault / "EXPERIMENTS" / "Schemas" / "triad.canvas",
        [("n1", "04_Workflows/cast/alpha.md"),
         ("n2", "04_Workflows/cast/beta.md"),
         ("n3", "04_Workflows/cast/gamma.md")],
        [("n1", "n2"), ("n2", "n3"), ("n3", "n1")],
    )
    scenario_dir = vault / "EXPERIMENTS" / "Senarios"
    scenario_dir.mkdir(parents=True)
    (scenario_dir / "Harbour.md").write_text(
        "---\n"
        "type: experiment-topic\n"
        "title: Harbour\n"
        "---\n\n"
        "# Harbour\n\n"
        "## Experiment topic\n\n"
        "Decide the fate of the harbour.\n\n"
        "## Run notes\n\n"
        "Never send this line to an agent.\n",
        encoding="utf-8",
    )


@pytest.fixture
def vault(tmp_path):
    root = (tmp_path / "data" / "users" / "alice" / "projects" / "thesis"
            / "Verse" / "02.research_vault")
    _seed(root)
    return root


def test_list_scenarios_reads_topic_notes(vault):
    rows = list_scenarios(vault)
    assert rows == [{
        "title": "Harbour",
        "path": "EXPERIMENTS/Senarios/Harbour.md",
        "max_chars": 600,
    }]


def test_topic_uses_only_the_topic_section(vault):
    scenario = load_scenario(vault, "EXPERIMENTS/Senarios/Harbour.md")
    assert scenario.topic == "Decide the fate of the harbour."
    assert "Never send this line" not in scenario.topic


def test_plan_follows_the_schema_edges_and_closes_the_loop(vault):
    plan = build_plan(
        load_scenario(vault, "Harbour"),
        load_schema(vault, "EXPERIMENTS/Schemas/triad.canvas"),
    )
    assert [turn.speaker.agent_id for turn in plan.turns] == [
        "alpha", "beta", "gamma"]
    assert [turn.target.agent_id for turn in plan.turns] == [
        "beta", "gamma", "alpha"]
    assert plan.closed_loop is True
    assert plan.max_chars == 600


def test_scenario_frontmatter_cannot_pin_the_cast_or_schema(vault):
    (vault / "EXPERIMENTS" / "Senarios" / "Pinned.md").write_text(
        "---\n"
        "type: experiment-topic\n"
        "title: Pinned\n"
        "schema: EXPERIMENTS/Schemas/somewhere-else.canvas\n"
        "cast: [alpha]\n"
        "---\n\n"
        "## Experiment topic\n\n"
        "A topic that still works with any schema.\n",
        encoding="utf-8",
    )
    plan = build_plan(load_scenario(vault, "Pinned"),
                      load_schema(vault, "triad"))
    assert [turn.speaker.agent_id for turn in plan.turns] == [
        "alpha", "beta", "gamma"]


def test_plan_follows_edges_through_a_text_relay(vault):
    _canvas_json(
        vault / "EXPERIMENTS" / "Schemas" / "relay.canvas",
        [
            {"id": "a", "type": "file", "file": "04_Workflows/cast/alpha.md",
             "x": 0, "y": 0, "width": 300, "height": 200},
            {"id": "b", "type": "file", "file": "04_Workflows/cast/beta.md",
             "x": 400, "y": 0, "width": 300, "height": 200},
            {"id": "c", "type": "file", "file": "04_Workflows/cast/gamma.md",
             "x": 800, "y": 0, "width": 300, "height": 200},
            {"id": "relay", "type": "text", "text": "[[alpha]]",
             "x": 600, "y": 200, "width": 200, "height": 100},
        ],
        [("a", "b"), ("b", "c"), ("c", "relay"), ("relay", "a")],
    )
    plan = build_plan(load_scenario(vault, "Harbour"),
                      load_schema(vault, "EXPERIMENTS/Schemas/relay.canvas"))
    assert [turn.speaker.agent_id for turn in plan.turns] == [
        "alpha", "beta", "gamma"]
    assert plan.turns[-1].target.agent_id == "alpha"
    assert plan.closed_loop is True
    assert (plan.cast[1].x, plan.cast[1].y) == (400, 0)


def test_text_relay_with_two_outgoing_edges_is_refused(vault):
    _canvas_json(
        vault / "EXPERIMENTS" / "Schemas" / "branching.canvas",
        [
            {"id": "a", "type": "file", "file": "04_Workflows/cast/alpha.md"},
            {"id": "b", "type": "file", "file": "04_Workflows/cast/beta.md"},
            {"id": "c", "type": "file", "file": "04_Workflows/cast/gamma.md"},
            {"id": "relay", "type": "text", "text": "branch"},
        ],
        [("a", "b"), ("b", "c"), ("c", "relay"), ("relay", "a"),
         ("relay", "b")],
    )
    with pytest.raises(ExperimentError, match="relay"):
        load_schema(vault, "EXPERIMENTS/Schemas/branching.canvas")


def test_plan_rejects_a_missing_pass_edge(vault):
    _canvas(
        vault / "EXPERIMENTS" / "Schemas" / "open.canvas",
        [("n1", "04_Workflows/cast/alpha.md"),
         ("n2", "04_Workflows/cast/beta.md"),
         ("n3", "04_Workflows/cast/gamma.md")],
        [("n1", "n2")],
    )
    with pytest.raises(ExperimentError, match="does not connect: gamma"):
        build_plan(load_scenario(vault, "Harbour"),
                   load_schema(vault, "open"))


def test_plan_rejects_duplicate_agent_nodes(vault):
    _agent_note(vault / "05_Archive" / "AlphaAgain.md",
                "alpha", "Alpha Again", "A duplicate persona.")
    # A second canvas node pointing at the duplicate note resolves the same id.
    _canvas(
        vault / "EXPERIMENTS" / "Schemas" / "dup.canvas",
        [("n1", "04_Workflows/cast/alpha.md"),
         ("n2", "05_Archive/AlphaAgain.md"),
         ("n3", "04_Workflows/cast/beta.md")],
        [("n1", "n3")],
    )
    with pytest.raises(ExperimentError, match="alpha"):
        load_schema(vault, "EXPERIMENTS/Schemas/dup.canvas")


def test_plan_derives_the_cast_from_the_schema(vault):
    plan = build_plan(load_scenario(vault, "Harbour"),
                      load_schema(vault, "triad"))
    assert [agent.agent_id for agent in plan.cast] == [
        "alpha", "beta", "gamma"]


def _project_vault(tmp_path):
    vault = (tmp_path / "data" / "users" / "alice" / "projects" / "thesis"
             / "Verse" / "02.research_vault")
    vault.mkdir(parents=True)
    _seed(vault)
    return vault


def test_prepare_plan_resolves_the_project_vault(tmp_path, monkeypatch):
    from src.config import config as dh_config
    monkeypatch.setattr(dh_config, "project_root", tmp_path)
    _project_vault(tmp_path)
    plan = prepare_plan("alice", "thesis", "Harbour", schema="triad")
    assert plan.scenario.title == "Harbour"


def test_prepare_plan_requires_an_explicit_schema(tmp_path, monkeypatch):
    from src.config import config as dh_config
    monkeypatch.setattr(dh_config, "project_root", tmp_path)
    _project_vault(tmp_path)
    with pytest.raises(ExperimentError, match="schema is required"):
        prepare_plan("alice", "thesis", "Harbour")


def test_one_scenario_combines_with_a_different_schema(tmp_path, monkeypatch):
    from src.config import config as dh_config
    monkeypatch.setattr(dh_config, "project_root", tmp_path)
    vault = _project_vault(tmp_path)
    _canvas(
        vault / "EXPERIMENTS" / "Schemas" / "duo.canvas",
        [("n1", "04_Workflows/cast/alpha.md"),
         ("n2", "04_Workflows/cast/beta.md")],
        [("n1", "n2"), ("n2", "n1")],
    )
    plan = prepare_plan("alice", "thesis", "Harbour", schema="duo")
    assert [turn.speaker.agent_id for turn in plan.turns] == [
        "alpha", "beta"]
    assert plan.closed_loop is True


def test_scenario_path_outside_the_senarios_folder_is_refused(vault):
    outside = vault / "04_Workflows" / "cast" / "alpha.md"
    with pytest.raises(ExperimentError, match="not found"):
        load_scenario(vault, str(outside))


def test_scenario_symlink_outside_the_vault_is_refused(vault, tmp_path):
    outside = tmp_path / "outside.md"
    outside.write_text(
        "---\ntype: experiment-topic\ntitle: Escape\n"
        "schema: EXPERIMENTS/Schemas/triad.canvas\n---\n\n"
        "## Experiment topic\n\nThe vault is not a cage.\n",
        encoding="utf-8",
    )
    (vault / "EXPERIMENTS" / "Senarios" / "Escape.md").symlink_to(outside)
    with pytest.raises(ExperimentError, match="not found"):
        load_scenario(vault, "Escape")


def test_list_scenarios_skips_a_symlink_outside_the_vault(vault, tmp_path):
    outside = tmp_path / "outside.md"
    outside.write_text(
        "---\ntype: experiment-topic\ntitle: Escape\n---\n\n"
        "## Experiment topic\n\nThe vault is not a cage.\n",
        encoding="utf-8",
    )
    (vault / "EXPERIMENTS" / "Senarios" / "Escape.md").symlink_to(outside)
    rows = list_scenarios(vault)
    assert [row["path"] for row in rows] == [
        "EXPERIMENTS/Senarios/Harbour.md"]


def test_schema_symlink_outside_the_schemas_folder_is_refused(vault, tmp_path):
    outside = tmp_path / "escape.canvas"
    _canvas(
        outside,
        [("n1", "04_Workflows/cast/alpha.md"),
         ("n2", "04_Workflows/cast/beta.md"),
         ("n3", "04_Workflows/cast/gamma.md")],
        [("n1", "n2"), ("n2", "n3"), ("n3", "n1")],
    )
    (vault / "EXPERIMENTS" / "Schemas" / "escape.canvas").symlink_to(outside)
    with pytest.raises(ExperimentError, match="not found"):
        load_schema(vault, "escape")


def test_schema_node_with_a_missing_persona_note_is_refused(vault):
    _canvas(
        vault / "EXPERIMENTS" / "Schemas" / "ghost.canvas",
        [("n1", "04_Workflows/cast/alpha.md"),
         ("n2", "04_Workflows/cast/ghost.md"),
         ("n3", "04_Workflows/cast/beta.md")],
        [("n1", "n2"), ("n2", "n3")],
    )
    with pytest.raises(ExperimentError, match="ghost.md"):
        load_schema(vault, "EXPERIMENTS/Schemas/ghost.canvas")
