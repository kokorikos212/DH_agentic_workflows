"""GET /api/discourse/workflow-graph — Obsidian vault → Vis.js payload.

Each test redirects the engine config's project root at a temporary directory
and writes a real vault beneath it, so path resolution, markdown parsing and
payload shaping all run through production code. No parser doubles.
"""

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402,F401 — binds engine roots + loads talos_src

from fastapi.testclient import TestClient  # noqa: E402
from app import app as fastapi_app  # noqa: E402

CLIENT = TestClient(fastapi_app)
URL = "/api/discourse/workflow-graph"

ANALYST_NOTE = """---
type: agent-workflow-node
agent_id: analyst_agent_01
pipeline: deliberative_triangulation
title: Source Analyst
model: claude-3-5-sonnet
outputs:
  - "[[synthesizer_agent_03]]"
---
Analyse the source documents.
"""

SYNTHESIZER_BODY = """# Agent Profile & Mission
Adopt the stance derived from the analysts.

# System Prompt
```text
You are an adaptive behavioral agent.
```"""

SYNTHESIZER_NOTE = f"""---
type: agent-workflow-node
agent_id: synthesizer_agent_03
pipeline: deliberative_triangulation
title: Behavioral Stance Synthesizer
stage: 3
inputs:
  - "[[analyst_agent_01]]"
outputs:
  - "[[behavioral_polishing_agent]]"
model: claude-3-5-haiku
temperature: 0.2
---

{SYNTHESIZER_BODY}
"""

POLISHER_NOTE = """---
type: agent-workflow-node
agent_id: behavioral_polishing_agent
title: Behavioral Polisher
---
Polish the final stance.
"""


def _write(vault: Path, name: str, text: str) -> None:
    note = vault / name
    note.parent.mkdir(parents=True, exist_ok=True)
    note.write_text(text, encoding="utf-8")


@pytest.fixture
def project_vault(tmp_path, monkeypatch):
    """Point the engine's data root at tmp_path and create alice/thesis."""
    from src.config import config as dh_config

    monkeypatch.setattr(dh_config, "project_root", tmp_path)
    vault = (tmp_path / "data" / "users" / "alice" / "projects" / "thesis"
             / "Verse" / "02.research_vault")
    vault.mkdir(parents=True)
    return vault


def _get(user: str = "alice", project: str = "thesis") -> dict:
    response = CLIENT.get(URL, params={"user_id": user, "project_id": project})
    assert response.status_code == 200
    return response.json()


def test_endpoint_returns_agent_nodes_with_model_and_system_prompt(project_vault):
    _write(project_vault, "analyst_agent.md", ANALYST_NOTE)
    _write(project_vault, "synthesizer_agent.md", SYNTHESIZER_NOTE)
    _write(project_vault, "polisher.md", POLISHER_NOTE)

    payload = _get()

    assert payload["ok"] is True
    nodes = {node["id"]: node for node in payload["nodes"]}
    assert set(nodes) == {
        "analyst_agent_01",
        "synthesizer_agent_03",
        "behavioral_polishing_agent",
    }
    assert nodes["synthesizer_agent_03"] == {
        "id": "synthesizer_agent_03",
        "label": "Behavioral Stance Synthesizer",
        "group": "agent_node",
        "pipeline": "deliberative_triangulation",
        "model": "claude-3-5-haiku",
        "systemPrompt": SYNTHESIZER_BODY,
    }


def test_output_wikilinks_become_vis_directed_edges(project_vault):
    _write(project_vault, "analyst_agent.md", ANALYST_NOTE)
    _write(project_vault, "synthesizer_agent.md", SYNTHESIZER_NOTE)
    _write(project_vault, "polisher.md", POLISHER_NOTE)

    payload = _get()

    edges = [(edge["from"], edge["to"]) for edge in payload["edges"]]
    assert edges == [
        ("analyst_agent_01", "synthesizer_agent_03"),
        ("synthesizer_agent_03", "behavioral_polishing_agent"),
    ]
    assert all(edge["arrows"] == "to" for edge in payload["edges"])
    assert all(edge["label"] == "passesOutputTo" for edge in payload["edges"])


def test_missing_vault_is_a_deliberate_failure(tmp_path, monkeypatch):
    from src.config import config as dh_config

    monkeypatch.setattr(dh_config, "project_root", tmp_path)

    payload = _get()

    assert payload["ok"] is False
    assert "02.research_vault" in payload["error"]


def test_empty_vault_returns_ok_with_an_empty_graph(project_vault):
    payload = _get()

    assert payload["ok"] is True
    assert payload["nodes"] == []
    assert payload["edges"] == []


def test_graph_is_scoped_to_the_requested_user_and_project(tmp_path, monkeypatch):
    from src.config import config as dh_config

    monkeypatch.setattr(dh_config, "project_root", tmp_path)
    alice = (tmp_path / "data" / "users" / "alice" / "projects" / "thesis"
             / "Verse" / "02.research_vault")
    bob = (tmp_path / "data" / "users" / "bob" / "projects" / "thesis"
           / "Verse" / "02.research_vault")
    alice.mkdir(parents=True)
    bob.mkdir(parents=True)
    _write(alice, "only_alice.md", ANALYST_NOTE)
    _write(bob, "only_bob.md", POLISHER_NOTE)

    payload = _get(user="alice", project="thesis")

    assert [node["id"] for node in payload["nodes"]] == ["analyst_agent_01"]


def test_node_without_pipeline_declaration_defaults_to_default(project_vault):
    _write(project_vault, "polisher.md", POLISHER_NOTE)

    payload = _get()

    assert payload["nodes"][0]["pipeline"] == "default"


def test_node_with_no_body_returns_an_empty_prompt(project_vault):
    _write(project_vault, "empty.md", """---
type: agent-workflow-node
agent_id: empty_agent
---
""")

    payload = _get()

    assert payload["nodes"][0]["systemPrompt"] == ""


def test_binding_note_resolves_to_the_canonical_prompt(project_vault, tmp_path):
    """The graph inspector must show the canonical card, not the pointer body."""
    _write(project_vault, "binding_agent.md", """---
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
    _write(canonical, "agent.md", """---
type: agent-workflow-node
agent_id: binding_agent
title: Canonical Agent Label
model: canonical-model
pipeline: dialogue_experiment
temperature: 0.4
---

REAL CANONICAL PROMPT.
""")

    payload = _get()

    node = next(item for item in payload["nodes"]
                if item["id"] == "binding_agent")
    assert node["systemPrompt"].strip() == "REAL CANONICAL PROMPT."
    assert node["label"] == "Canonical Agent Label"
    assert node["model"] == "canonical-model"


def test_pipeline_is_per_node_when_several_recipes_share_a_vault(project_vault):
    _write(project_vault, "analyst.md", ANALYST_NOTE)
    _write(
        project_vault,
        "brief.md",
        ANALYST_NOTE.replace("deliberative_triangulation", "policy_brief")
        .replace("analyst_agent_01", "brief_agent"),
    )

    payload = _get()

    assert {node["pipeline"] for node in payload["nodes"]} == {
        "deliberative_triangulation",
        "policy_brief",
    }
