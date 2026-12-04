"""GET /api/discourse/obsidian-canvas — listing and spatial payloads.

Each test points the engine's project root at a temporary directory and writes
real ``.canvas`` files and markdown notes beneath it. Vault resolution, canvas
parsing and payload shaping all run through production code; there are no
parser doubles.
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

CLIENT = TestClient(fastapi_app)
URL = "/api/discourse/obsidian-canvas"

ND_NOTE = """---
type: agent-workflow-node
agent_id: nd_party_agent
pipeline: parliamentary_deliberation
title: "Nea Demokratia (ND) — research persona"
model: default
---
You are a simulated research persona for ND.
"""

SYRIZA_NOTE = ND_NOTE.replace("nd_party_agent", "syriza_party_agent").replace(
    "Nea Demokratia", "SYRIZA")


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _write_canvas(path: Path, nodes, edges=None) -> None:
    _write(path, json.dumps(
        {"nodes": nodes, "edges": edges if edges is not None else []},
        ensure_ascii=False,
        indent=2,
    ))


@pytest.fixture
def project_vault(tmp_path, monkeypatch):
    """Point the engine's data root at tmp_path and create alice/thesis."""
    from src.config import config as dh_config

    monkeypatch.setattr(dh_config, "project_root", tmp_path)
    vault = (tmp_path / "data" / "users" / "alice" / "projects" / "thesis"
             / "Verse" / "02.research_vault")
    vault.mkdir(parents=True)
    return vault


def _get(**params) -> dict:
    response = CLIENT.get(URL, params={
        "user_id": "alice",
        "project_id": "thesis",
        **params,
    })
    assert response.status_code == 200
    return response.json()


def _seed_debate_canvas(vault: Path) -> Path:
    _write(
        vault / "04_Workflows" / "parliamentary_deliberation"
        / "nd_party_agent.md",
        ND_NOTE,
    )
    _write(
        vault / "04_Workflows" / "parliamentary_deliberation"
        / "syriza_party_agent.md",
        SYRIZA_NOTE,
    )
    canvas = vault / "04_Workflows" / "party_debate.canvas"
    _write_canvas(
        canvas,
        [
            {
                "id": "nd_node",
                "type": "file",
                "file": (
                    "04_Workflows/parliamentary_deliberation/"
                    "nd_party_agent.md"
                ),
                "x": -300,
                "y": -150,
                "width": 380,
                "height": 260,
            },
            {
                "id": "syriza_node",
                "type": "file",
                "file": (
                    "04_Workflows/parliamentary_deliberation/"
                    "syriza_party_agent.md"
                ),
                "x": 200,
                "y": -150,
                "width": 380,
                "height": 260,
            },
            {
                "id": "parliament",
                "type": "group",
                "label": "Parliamentary Deliberation Group",
                "x": -340,
                "y": -200,
                "width": 960,
                "height": 400,
            },
        ],
        [{
            "id": "edge_1",
            "fromNode": "nd_node",
            "fromSide": "right",
            "toNode": "syriza_node",
            "toSide": "left",
            "label": "passesOutputTo",
        }],
    )
    return canvas


def test_list_returns_canvases_with_counts(project_vault):
    _seed_debate_canvas(project_vault)
    _write_canvas(project_vault / "04_Workflows" / "other.canvas", [])

    payload = _get()

    assert payload["ok"] is True
    assert [summary["path"] for summary in payload["canvases"]] == [
        "04_Workflows/other.canvas",
        "04_Workflows/party_debate.canvas",
    ]
    debate = payload["canvases"][1]
    assert debate == {
        "name": "party_debate",
        "path": "04_Workflows/party_debate.canvas",
        "node_count": 3,
        "edge_count": 1,
    }


def test_serve_returns_positioned_agent_nodes(project_vault):
    _seed_debate_canvas(project_vault)

    payload = _get(canvas="04_Workflows/party_debate.canvas")

    assert payload["ok"] is True
    assert payload["canvas_name"] == "party_debate"
    assert payload["path"] == "04_Workflows/party_debate.canvas"
    nodes = {node["id"]: node for node in payload["nodes"]}
    assert nodes["nd_node"]["agent_id"] == "nd_party_agent"
    assert nodes["nd_node"]["x"] == -300
    assert nodes["nd_node"]["is_agent"] is True
    assert nodes["parliament"]["type"] == "group"
    assert payload["edges"][0]["label"] == "passesOutputTo"


def test_serve_accepts_a_lowercase_path(project_vault):
    _seed_debate_canvas(project_vault)

    payload = _get(canvas="04_workflows/party_debate.canvas")

    assert payload["ok"] is True
    assert payload["path"] == "04_Workflows/party_debate.canvas"


def test_serve_resolves_a_binding_note_to_its_canonical_prompt(
        project_vault, tmp_path):
    """A spatial card's inspector must show the card, not the pointer body."""
    _write(project_vault / "Workflows" / "personas" / "binding_agent.md", """---
type: agent-workflow-node
agent_id: binding_agent
title: Binding Agent
model: default
pipeline: dialogue_experiment
---

Canonical record: agents/binding_agent/agent.md
""")
    canonical = (tmp_path / "data" / "users" / "alice" / "agents"
                 / "binding_agent")
    _write(canonical / "agent.md", """---
type: agent-workflow-node
agent_id: binding_agent
title: Canonical Agent Label
model: canonical-model
pipeline: dialogue_experiment
---

REAL CANONICAL PROMPT.
""")
    _write_canvas(project_vault / "Workflows" / "personas" / "binding.canvas", [{
        "id": "binding_node",
        "type": "file",
        "file": "02.research_vault/Workflows/personas/binding_agent.md",
    }])

    payload = _get(canvas="Workflows/personas/binding.canvas")

    node = next(item for item in payload["nodes"]
                if item["id"] == "binding_node")
    assert node["systemPrompt"].strip() == "REAL CANONICAL PROMPT."
    assert node["label"] == "Canonical Agent Label"
    assert node["model"] == "canonical-model"


def test_serve_accepts_a_unique_canvas_name_without_the_suffix(project_vault):
    _seed_debate_canvas(project_vault)

    payload = _get(canvas="party_debate")

    assert payload["ok"] is True
    assert payload["canvas_name"] == "party_debate"


def test_serve_rejects_an_ambiguous_canvas_name(project_vault):
    _write_canvas(project_vault / "a" / "debate.canvas", [])
    _write_canvas(project_vault / "b" / "debate.canvas", [])

    payload = _get(canvas="debate")

    assert payload["ok"] is False
    assert "ambiguous" in payload["error"].lower()


def test_missing_vault_is_a_deliberate_failure(tmp_path, monkeypatch):
    from src.config import config as dh_config

    monkeypatch.setattr(dh_config, "project_root", tmp_path)

    payload = _get()

    assert payload["ok"] is False
    assert "02.research_vault" in payload["error"]


def test_existing_vault_with_no_canvases_returns_an_empty_list(project_vault):
    payload = _get()

    assert payload == {"ok": True, "canvases": []}


def test_unknown_canvas_is_a_deliberate_failure(project_vault):
    payload = _get(canvas="nope")

    assert payload["ok"] is False
    assert "not found" in payload["error"].lower()


@pytest.mark.parametrize("requested", [
    "../../../../secret.canvas",
    "/tmp/secret.canvas",
])
def test_canvas_paths_outside_the_vault_are_rejected(
        project_vault, tmp_path, requested):
    _write_canvas(tmp_path / "secret.canvas", [])

    payload = _get(canvas=requested)

    assert payload["ok"] is False


def test_malformed_canvas_is_reported_not_raised(project_vault):
    _write(project_vault / "broken.canvas", "{not json")

    payload = _get(canvas="broken.canvas")

    assert payload["ok"] is False
    assert "canvas" in payload["error"].lower()


def test_list_surfaces_a_broken_canvas_without_failing_the_request(project_vault):
    _write(project_vault / "broken.canvas", "{not json")

    payload = _get()

    assert payload["ok"] is True
    assert payload["canvases"][0]["error"].startswith("Invalid canvas")


def test_spatial_picker_hides_generated_network_canvases(project_vault):
    _write_canvas(project_vault / "Workflows" / "authored.canvas", [])
    _write_canvas(
        project_vault / "EXPERIMENTS" / "Networks" / "run-1"
        / "Network.canvas", [])

    payload = _get()

    paths = [summary["path"] for summary in payload["canvases"]]
    assert "Workflows/authored.canvas" in paths
    assert "EXPERIMENTS/Networks/run-1/Network.canvas" not in paths

    # The experiment console opens a run canvas by exact path, so the direct
    # serve route must keep working even though the generic picker omits it.
    served = _get(canvas="EXPERIMENTS/Networks/run-1/Network.canvas")
    assert served["ok"] is True
    assert served["path"] == "EXPERIMENTS/Networks/run-1/Network.canvas"


def test_canvases_are_scoped_to_the_requested_user_and_project(
        tmp_path, monkeypatch):
    from src.config import config as dh_config

    monkeypatch.setattr(dh_config, "project_root", tmp_path)
    alice = (tmp_path / "data" / "users" / "alice" / "projects" / "thesis"
             / "Verse" / "02.research_vault")
    bob = (tmp_path / "data" / "users" / "bob" / "projects" / "thesis"
           / "Verse" / "02.research_vault")
    _write_canvas(alice / "alice.canvas", [])
    _write_canvas(bob / "bob.canvas", [])

    payload = _get()

    assert [summary["name"] for summary in payload["canvases"]] == ["alice"]
