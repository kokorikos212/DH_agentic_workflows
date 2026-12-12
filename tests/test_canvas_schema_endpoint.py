"""POST /api/discourse/canvas-schema — drawn connections become a draft schema.

The endpoint is the bridge between the spatial canvas interaction and a real
Obsidian ``.canvas`` a deliberation can consume.  It keeps only agent file
cards, only agent-to-agent edges, and refuses to overwrite a user-authored
schema that happens to share the draft name.
"""

import json
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402,F401 — binds engine roots + loads talos_src

from fastapi.testclient import TestClient  # noqa: E402
from app import app as fastapi_app  # noqa: E402
from talos_src.core.experiment.vault import load_schema  # noqa: E402

CLIENT = TestClient(fastapi_app)
URL = "/api/discourse/canvas-schema"
SAVE_URL = "/api/discourse/canvas-schema/save"
AUTO_URL = "/api/discourse/canvas-schema/auto"

NOTE = """---
type: agent-workflow-node
agent_id: {agent_id}
title: {title}
pipeline: dialogue_experiment
model: default
---
You are {title}.
"""


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


@pytest.fixture
def project_vault(tmp_path, monkeypatch):
    from src.config import config as dh_config

    monkeypatch.setattr(dh_config, "project_root", tmp_path)
    vault = (tmp_path / "data" / "users" / "alice" / "projects" / "thesis"
             / "Verse" / "02.research_vault")
    vault.mkdir(parents=True)
    return vault


def _seed_canvas(vault: Path) -> Path:
    for agent_id, title in (("nd_party_agent", "ND"),
                            ("syriza_party_agent", "SYRIZA")):
        _write(vault / "Workflows" / f"{agent_id}.md",
               NOTE.format(agent_id=agent_id, title=title))
    canvas = vault / "Workflows" / "party.canvas"
    _write(canvas, json.dumps({
        "nodes": [
            {"id": "nd_node", "type": "file",
             "file": "Workflows/nd_party_agent.md",
             "x": -300, "y": 0, "width": 360, "height": 240},
            {"id": "syriza_node", "type": "file",
             "file": "Workflows/syriza_party_agent.md",
             "x": 300, "y": 0, "width": 360, "height": 240},
            {"id": "annotation", "type": "text", "text": "not an agent",
             "x": 0, "y": 300, "width": 200, "height": 80},
        ],
        "edges": [],
    }))
    return canvas


def _post(**overrides):
    body = {
        "user_id": "alice",
        "project_id": "thesis",
        "canvas": "Workflows/party.canvas",
        "edges": [{
            "fromNode": "nd_node", "fromSide": "right",
            "toNode": "syriza_node", "toSide": "left",
        }],
    }
    body.update(overrides)
    response = CLIENT.post(URL, json=body)
    assert response.status_code == 200, response.text
    return response.json()


def _save(draft, name="party-chain", **overrides):
    body = {
        "user_id": "alice",
        "project_id": "thesis",
        "draft": draft,
        "name": name,
    }
    body.update(overrides)
    response = CLIENT.post(SAVE_URL, json=body)
    assert response.status_code == 200, response.text
    return response.json()


def _add_isolated_agent(vault: Path) -> None:
    _write(vault / "Workflows" / "pasok_party_agent.md",
           NOTE.format(agent_id="pasok_party_agent", title="PASOK"))
    canvas = vault / "Workflows" / "party.canvas"
    document = json.loads(canvas.read_text(encoding="utf-8"))
    document["nodes"].append({
        "id": "pasok_node",
        "type": "file",
        "file": "Workflows/pasok_party_agent.md",
        "x": 900, "y": 0, "width": 360, "height": 240,
    })
    _write(canvas, json.dumps(document))


def test_drawn_connections_become_a_marked_draft_schema(project_vault):
    _seed_canvas(project_vault)

    payload = _post()

    assert payload["ok"] is True
    assert payload["path"] == "EXPERIMENTS/Schemas/draft-party.canvas"
    assert payload["nodes"] == 2
    assert payload["edges"] == 1

    draft = json.loads(
        (project_vault / payload["path"]).read_text(encoding="utf-8"))
    assert draft["talos"]["draft"] is True
    assert draft["talos"]["source"] == "Workflows/party.canvas"
    assert [node["id"] for node in draft["nodes"]] == [
        "nd_node", "syriza_node"]
    assert all(node["type"] == "file" for node in draft["nodes"])
    assert draft["edges"][0]["fromNode"] == "nd_node"
    assert draft["edges"][0]["toNode"] == "syriza_node"
    assert draft["edges"][0]["fromSide"] == "right"
    assert draft["edges"][0]["toSide"] == "left"
    assert draft["edges"][0]["label"] == "passesOutputTo"
    # The text card is not part of an agent schema.
    assert all(node["id"] != "annotation" for node in draft["nodes"])


def test_non_agent_and_duplicate_edges_are_dropped(project_vault):
    _seed_canvas(project_vault)

    payload = _post(edges=[
        {"fromNode": "nd_node", "toNode": "annotation"},
        {"fromNode": "nd_node", "toNode": "syriza_node"},
        {"fromNode": "nd_node", "toNode": "syriza_node"},
        {"fromNode": "missing", "toNode": "syriza_node"},
        {"fromNode": "syriza_node", "toNode": "syriza_node"},
    ])

    assert payload["ok"] is True and payload["edges"] == 1
    draft = json.loads(
        (project_vault / payload["path"]).read_text(encoding="utf-8"))
    assert len(draft["edges"]) == 1


def test_a_user_schema_with_the_draft_name_is_never_clobbered(project_vault):
    _seed_canvas(project_vault)
    target = project_vault / "EXPERIMENTS" / "Schemas" / "draft-party.canvas"
    _write(target, json.dumps({"nodes": [], "edges": []}))

    payload = _post()

    assert payload["ok"] is False
    assert "not a generated draft" in payload["error"]
    assert json.loads(target.read_text(encoding="utf-8")) == {
        "nodes": [], "edges": []}


def test_an_unknown_canvas_is_rejected(project_vault):
    _seed_canvas(project_vault)

    payload = _post(canvas="Workflows/nope.canvas")

    assert payload["ok"] is False
    assert "not found" in payload["error"].lower()


def _connect_isolated_agent(vault: Path) -> None:
    """Wire the PASOK card into the chain: nd → syriza → pasok."""
    canvas = vault / "Workflows" / "party.canvas"
    document = json.loads(canvas.read_text(encoding="utf-8"))
    document["edges"].append({
        "id": "syriza-pasok",
        "fromNode": "syriza_node",
        "toNode": "pasok_node",
    })
    _write(canvas, json.dumps(document))


def test_saving_refuses_an_agent_that_is_not_connected(project_vault):
    """The saved set must match the canvas; an omitted agent is an error.

    Silently dropping an isolated card ran a different experiment than the
    one the author drew, so the save names the agent instead.
    """
    _seed_canvas(project_vault)
    _add_isolated_agent(project_vault)
    draft = _post()
    assert draft["nodes"] == 3

    payload = _save(draft["path"])

    assert payload["ok"] is False
    assert "not connected" in payload["error"]
    assert "pasok_party_agent" in payload["error"]
    assert not (project_vault / "EXPERIMENTS" / "Schemas"
                / "party-chain.canvas").exists()


def test_saving_refuses_a_branching_topology(project_vault):
    _seed_canvas(project_vault)
    _add_isolated_agent(project_vault)
    draft = _post(edges=[
        {"fromNode": "nd_node", "toNode": "syriza_node"},
        {"fromNode": "nd_node", "toNode": "pasok_node"},
    ])
    assert draft["ok"] is True and draft["edges"] == 2

    payload = _save(draft["path"])

    assert payload["ok"] is False
    assert "branches at 'nd_party_agent'" in payload["error"]


def test_saving_keeps_every_canvas_agent(project_vault):
    _seed_canvas(project_vault)
    _add_isolated_agent(project_vault)
    draft = _post()
    assert draft["nodes"] == 3
    _connect_isolated_agent(project_vault)
    refreshed = _post(edges=[
        {"fromNode": "nd_node", "toNode": "syriza_node"},
        {"fromNode": "syriza_node", "toNode": "pasok_node"},
    ])
    assert refreshed["edges"] == 2

    payload = _save(draft["path"])

    assert payload["ok"] is True
    assert payload["path"] == "EXPERIMENTS/Schemas/party-chain.canvas"
    assert payload["nodes"] == 3
    assert payload["edges"] == 2
    assert payload["active_agents"] == 3
    assert payload["overwritten"] is False

    saved = json.loads((project_vault / payload["path"]).read_text(
        encoding="utf-8"))
    node_ids = [node["id"] for node in saved["nodes"]]
    assert node_ids == ["nd_node", "syriza_node", "pasok_node"]
    assert saved["talos"]["schema"] is True
    assert "draft" not in saved["talos"]
    assert saved["talos"]["active_agent_ids"] == [
        "nd_party_agent", "syriza_party_agent", "pasok_party_agent"]
    assert saved["talos"]["source_draft"] == draft["path"]
    assert saved["talos"]["source_canvas"] == "Workflows/party.canvas"

    # The promoted file is directly consumable by the experiment engine and
    # its cast is exactly the canvas cast.
    plan = load_schema(project_vault, payload["path"])
    assert [agent.agent_id for agent in plan.agents] == [
        "nd_party_agent", "syriza_party_agent", "pasok_party_agent"]
    assert plan.edges == (
        ("nd_party_agent", "syriza_party_agent"),
        ("syriza_party_agent", "pasok_party_agent"),
    )


def test_a_hand_authored_canvas_cannot_be_promoted(project_vault):
    _seed_canvas(project_vault)
    hand = project_vault / "EXPERIMENTS" / "Schemas" / "hand.canvas"
    _write(hand, json.dumps({"nodes": [], "edges": []}))

    payload = _save("EXPERIMENTS/Schemas/hand.canvas", name="chain")

    assert payload["ok"] is False
    assert "not a generated temporary schema" in payload["error"]


def test_saving_requires_at_least_one_connection(project_vault):
    _seed_canvas(project_vault)
    draft = _post(edges=[])
    assert draft["ok"] is True and draft["edges"] == 0

    payload = _save(draft["path"], name="chain")

    assert payload["ok"] is False
    assert "no connections" in payload["error"]


def test_a_hand_authored_target_is_never_overwritten(project_vault):
    _seed_canvas(project_vault)
    draft = _post()
    target = project_vault / "EXPERIMENTS" / "Schemas" / "party-chain.canvas"
    _write(target, json.dumps({"nodes": [], "edges": []}))

    payload = _save(draft["path"], overwrite=True)

    assert payload["ok"] is False
    assert "not generated by Talos" in payload["error"]
    assert json.loads(target.read_text(encoding="utf-8")) == {
        "nodes": [], "edges": []}


def test_a_generated_schema_can_be_replaced_only_with_confirmation(
        project_vault):
    _seed_canvas(project_vault)
    draft = _post()

    first = _save(draft["path"])
    assert first["ok"] is True and first["overwritten"] is False

    refused = _save(draft["path"])
    assert refused["ok"] is False
    assert "already exists" in refused["error"]

    replaced = _save(draft["path"], overwrite=True)
    assert replaced["ok"] is True and replaced["overwritten"] is True


def test_schema_names_keep_unicode_letters(project_vault):
    _seed_canvas(project_vault)
    draft = _post()

    payload = _save(draft["path"], name="Συνάντηση 2")

    assert payload["ok"] is True
    assert payload["path"] == "EXPERIMENTS/Schemas/Συνάντηση-2.canvas"


def test_temporary_drafts_are_hidden_from_the_experiment_picker(
        project_vault):
    _seed_canvas(project_vault)
    draft = _post()["path"]
    saved = _save(draft, name="party-chain")
    assert saved["ok"] is True

    response = CLIENT.get(
        "/api/discourse/experiments/options",
        params={"user_id": "alice", "project_id": "thesis"})
    assert response.status_code == 200, response.text
    paths = {row["path"] for row in response.json()["schemas"]}
    assert saved["path"] in paths
    assert draft not in paths


# ── Auto-save: drawing the topology creates the schema ─────────────────────

def _auto(**overrides):
    body = {
        "user_id": "alice",
        "project_id": "thesis",
        "canvas": "Workflows/party.canvas",
        "edges": [{
            "fromNode": "nd_node", "fromSide": "right",
            "toNode": "syriza_node", "toSide": "left",
        }],
    }
    body.update(overrides)
    response = CLIENT.post(AUTO_URL, json=body)
    assert response.status_code == 200, response.text
    return response.json()


def test_auto_save_turns_the_drawn_topology_into_a_schema(project_vault):
    _seed_canvas(project_vault)

    payload = _auto()

    assert payload["ok"] is True
    assert payload["path"] == "EXPERIMENTS/Schemas/party-schema.canvas"
    assert payload["draft_path"] == "EXPERIMENTS/Schemas/draft-party.canvas"
    assert payload["nodes"] == 2
    assert payload["edges"] == 1
    assert payload["active_agents"] == 2

    saved = json.loads((project_vault / payload["path"]).read_text(
        encoding="utf-8"))
    assert saved["talos"]["schema"] is True
    assert saved["talos"]["source_canvas"] == "Workflows/party.canvas"
    plan = load_schema(project_vault, payload["path"])
    assert [agent.agent_id for agent in plan.agents] == [
        "nd_party_agent", "syriza_party_agent"]

    # The console can read the cast immediately, without another save step.
    detail = CLIENT.get(
        "/api/discourse/experiments/schema",
        params={"user_id": "alice", "project_id": "thesis",
                "schema": payload["path"]})
    assert detail.status_code == 200, detail.text
    body = detail.json()
    assert body["ok"] is True
    assert [agent["agent_id"] for agent in body["agents"]] == [
        "nd_party_agent", "syriza_party_agent"]

    # The canvas listing carries the provenance the Studio reloads with.
    listing = CLIENT.get(
        "/api/discourse/obsidian-canvas",
        params={"user_id": "alice", "project_id": "thesis"}).json()
    row = next(item for item in listing["canvases"]
               if item["path"] == payload["path"])
    assert row["schema"] is True
    assert row["source_canvas"] == "Workflows/party.canvas"


def test_auto_save_updates_the_same_schema_as_the_cast_grows(project_vault):
    _seed_canvas(project_vault)
    first = _auto()
    assert first["ok"] is True

    _add_isolated_agent(project_vault)
    _connect_isolated_agent(project_vault)
    second = _auto(edges=[
        {"fromNode": "nd_node", "toNode": "syriza_node"},
        {"fromNode": "syriza_node", "toNode": "pasok_node"},
    ])

    assert second["ok"] is True
    assert second["path"] == first["path"]
    assert second["overwritten"] is True
    assert second["nodes"] == 3
    plan = load_schema(project_vault, second["path"])
    assert [agent.agent_id for agent in plan.agents] == [
        "nd_party_agent", "syriza_party_agent", "pasok_party_agent"]


def test_auto_save_keeps_the_draft_and_names_unconnected_agents(
        project_vault):
    _seed_canvas(project_vault)
    _add_isolated_agent(project_vault)

    payload = _auto()

    assert payload["ok"] is False
    assert "not connected" in payload["error"]
    assert "pasok_party_agent" in payload["error"]
    assert payload["draft_path"] == "EXPERIMENTS/Schemas/draft-party.canvas"
    assert (project_vault / payload["draft_path"]).is_file()
    assert not (project_vault / "EXPERIMENTS" / "Schemas"
                / "party-schema.canvas").exists()


def test_auto_save_never_clobbers_a_hand_authored_schema(project_vault):
    _seed_canvas(project_vault)
    hand = project_vault / "EXPERIMENTS" / "Schemas" / "party-schema.canvas"
    _write(hand, json.dumps({"nodes": [], "edges": []}))

    payload = _auto()

    assert payload["ok"] is False
    assert "was not generated by Talos" in payload["error"]
    assert payload["draft_path"] == "EXPERIMENTS/Schemas/draft-party.canvas"
    assert json.loads(hand.read_text(encoding="utf-8")) == {
        "nodes": [], "edges": []}


def test_editing_a_generated_schema_updates_it_in_place(project_vault):
    _seed_canvas(project_vault)
    first = _auto()
    assert first["ok"] is True

    # Open the saved schema as a canvas and add its third agent card.
    _add_isolated_agent(project_vault)
    schema_path = project_vault / first["path"]
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    schema["nodes"].append({
        "id": "pasok_node", "type": "file",
        "file": "Workflows/pasok_party_agent.md",
        "x": 900, "y": 0, "width": 360, "height": 240,
    })
    _write(schema_path, json.dumps(schema))
    edited = _auto(
        canvas=first["path"],
        edges=[
            {"fromNode": "nd_node", "toNode": "syriza_node"},
            {"fromNode": "syriza_node", "toNode": "pasok_node"},
        ],
    )

    assert edited["ok"] is True
    assert edited["path"] == first["path"]
    assert edited["overwritten"] is True
    assert edited["nodes"] == 3
    saved = json.loads((project_vault / edited["path"]).read_text(
        encoding="utf-8"))
    # The schema still names the authored canvas, not itself.
    assert saved["talos"]["source_canvas"] == "Workflows/party.canvas"


def test_auto_save_never_reuses_another_canvass_schema_name(project_vault):
    _seed_canvas(project_vault)
    other = project_vault / "EXPERIMENTS" / "Schemas" / "party-schema.canvas"
    _write(other, json.dumps({
        "nodes": [],
        "edges": [],
        "talos": {"schema": True, "name": "party-schema",
                  "source_canvas": "Elsewhere/party.canvas"},
    }))

    payload = _auto()

    assert payload["ok"] is False
    assert "was generated from 'Elsewhere/party.canvas'" in payload["error"]
    assert json.loads(other.read_text(encoding="utf-8"))["nodes"] == []


def test_an_auto_saved_schema_is_immediately_selectable(project_vault):
    _seed_canvas(project_vault)
    payload = _auto()
    assert payload["ok"] is True

    response = CLIENT.get(
        "/api/discourse/experiments/options",
        params={"user_id": "alice", "project_id": "thesis"})
    assert response.status_code == 200, response.text
    paths = {row["path"] for row in response.json()["schemas"]}
    assert payload["path"] in paths
    assert payload["draft_path"] not in paths
