"""Small-world setup and RDF endpoints, through the real FastAPI app.

Each test points the engine's data root at a temporary project and writes a
real vault plus one real network run, so path resolution, manifest parsing and
payload shaping all run through production code.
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

from talos_src.core.experiment.network import (  # noqa: E402
    DiffusionParams,
    SmallWorldParams,
    create_experiment,
    enumerate_agents,
)
from tests.deliberation_stub import LoopbackServer  # noqa: E402

CLIENT = TestClient(fastapi_app)


def _agent_note(path: Path, agent_id: str, label: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "---\n"
        "type: agent-workflow-node\n"
        f"agent_id: {agent_id}\n"
        f"title: {label}\n"
        "---\n\n"
        f"You are {label}.\n",
        encoding="utf-8")


@pytest.fixture
def project_vault(tmp_path, monkeypatch):
    """A real alice/thesis vault with one eight-agent small-world run."""
    from src.config import config as dh_config

    monkeypatch.setattr(dh_config, "project_root", tmp_path)
    vault = (tmp_path / "data" / "users" / "alice" / "projects" / "thesis"
             / "Verse" / "02.research_vault")
    vault.mkdir(parents=True)
    for index in range(8):
        _agent_note(
            vault / "04_Workflows" / "cast" / f"agent_{index:02d}.md",
            f"agent_{index:02d}", f"Agent {index:02d}")

    agents, stats = enumerate_agents(vault=vault, project_root=PROJECT_ROOT)
    create_experiment(
        vault=vault,
        agents=agents,
        experiment_id="sw-api",
        params=SmallWorldParams(k=4, rewire_prob=0.2, seed=7),
        diffusion_params=DiffusionParams(
            rounds=2, send_prob=0.5, spy_degree=2, seed=7),
        seed_passage="The seed passage.",
        canary_phrase="the canary",
        source_stats=stats,
        project_root=PROJECT_ROOT,
    )
    return vault


@pytest.fixture
def live_project_vault(project_vault, monkeypatch):
    """The same vault, a recorded scheme note and a loopback provider."""
    from src.config import config as dh_config

    scheme = project_vault / "EXPERIMENTS" / "Schemas" / "duet_scheme.md"
    scheme.parent.mkdir(parents=True, exist_ok=True)
    scheme.write_text(
        "| Turn | Persona | Dialectical Move | Target Concept | "
        "Primary Ontology Link |\n"
        "| --- | --- | --- | --- | --- |\n"
        "| 1 | agent_00 | Opening | the proposal | ibis:Position |\n"
        "| 2 | agent_01 | Response | the cost | ibis:respondsTo |\n"
        "| 3 | agent_02 | Closing | the remedy | ibis:Position |\n",
        encoding="utf-8")
    monkeypatch.setenv("LLM_PROVIDER", "deepseek")
    monkeypatch.delenv("DEEPSEEK_KEY", raising=False)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setattr(dh_config, "llm_provider", "deepseek")
    monkeypatch.setattr(dh_config, "llm_model", "deepseek-chat")
    monkeypatch.setenv("TALOS_RAG_ENABLED", "false")
    with LoopbackServer() as stub:
        monkeypatch.setattr(dh_config, "llm_api_key", "loopback-key")
        monkeypatch.setattr(dh_config, "llm_base_url", stub.base_url)
        stub.state.active_delay = 0.01
        stub.state.active_reply = lambda prompt, n: (
            f"Endpoint passage {n}. the canary")
        yield stub, project_vault


def _get(url: str, **params):
    response = CLIENT.get(url, params={"user_id": "alice",
                                       "project_id": "thesis", **params})
    assert response.status_code == 200, response.text
    return response.json()


def test_options_and_networks_list_the_run(project_vault):
    options = _get("/api/discourse/experiments/options")
    assert options["ok"] is True
    assert [row["experiment_id"] for row in options["networks"]] == ["sw-api"]
    assert options["networks"][0]["canvas_path"] == (
        "EXPERIMENTS/Networks/sw-api/Network.canvas")

    networks = _get("/api/discourse/experiments/networks")
    assert networks["ok"] is True
    assert [row["experiment_id"] for row in networks["networks"]] == [
        "sw-api"]


def test_workflow_graph_serves_the_network_projection(project_vault):
    payload = _get("/api/discourse/workflow-graph", experiment="sw-api")

    assert payload["ok"] is True
    assert len(payload["nodes"]) == 9          # eight subjects + the spy
    assert all(edge["label"] == "linkedTo" for edge in payload["edges"])
    assert payload["network"]["experiment_id"] == "sw-api"
    assert payload["network"]["rounds"] == 2
    assert payload["network"]["canvas_path"] == (
        "EXPERIMENTS/Networks/sw-api/Network.canvas")
    assert payload["network"]["legend"]


def test_workflow_graph_unknown_experiment_is_ok_false(project_vault):
    payload = _get("/api/discourse/workflow-graph", experiment="missing")
    assert payload["ok"] is False
    assert "not found" in payload["error"]


def test_workflow_graph_refuses_a_traversing_experiment_id(project_vault):
    payload = _get("/api/discourse/workflow-graph", experiment="../outside")
    assert payload["ok"] is False
    assert "required" in payload["error"]


def test_topologies_and_options_list_the_demos(project_vault):
    topologies = _get("/api/discourse/experiments/topologies")
    assert topologies["ok"] is True
    assert [row["topology"] for row in topologies["topologies"]] == [
        "complete", "line", "small_world", "scale_free", "modular"]
    assert all(row["scenario_path"] for row in topologies["topologies"])

    options = _get("/api/discourse/experiments/options")
    assert [row["topology"] for row in options["topologies"]] == [
        "complete", "line", "small_world", "scale_free", "modular"]
    scenario_paths = {row["path"] for row in options["scenarios"]}
    assert {row["scenario_path"] for row in options["topologies"]} <= (
        scenario_paths)


def test_workflow_graph_serves_a_topology_preview(project_vault):
    payload = _get("/api/discourse/workflow-graph", topology="line")

    assert payload["ok"] is True
    assert payload["network"]["kind"] == "preview"
    assert payload["network"]["topology"] == "line"
    assert payload["network"]["defaults"]["topology"] == "line"
    assert payload["network"]["defaults"]["num_agents"] == 8
    assert payload["network"]["defaults"]["scheme"] == (
        "EXPERIMENTS/Schemas/duet_scheme.md")
    assert payload["network"]["scenario_path"]
    assert len(payload["nodes"]) == 9          # eight subjects + the spy
    assert all(edge["label"] == "linkedTo" for edge in payload["edges"])


def test_workflow_graph_unknown_topology_is_ok_false(project_vault):
    payload = _get("/api/discourse/workflow-graph", topology="nope")
    assert payload["ok"] is False
    assert "unknown topology" in payload["error"]


def test_create_network_experiment_writes_a_run(project_vault):
    response = CLIENT.post(
        "/api/discourse/experiments/network",
        json={
            "user_id": "alice",
            "project_id": "thesis",
            "topology": "line",
            "num_agents": 8,
            "rounds": 8,
            "experiment_id": "api-line",
        },
    )
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["ok"] is True
    assert data["experiment_id"] == "api-line"
    assert data["topology"] == "line"
    assert data["scenario_path"]
    assert data["summary"]["nodes"] == 8

    output = project_vault / "EXPERIMENTS" / "Networks" / "api-line"
    assert (output / "Network.md").is_file()
    assert (project_vault / data["scenario_path"]).is_file()

    # This form action is a graph preview: it writes the run and a preview
    # note, but no deliberative passages or scores. Start diffusion is the
    # scored path.
    assert data["log_path"]
    assert data["apopsis"]["scored_positions"] == 0
    assert data["apopsis"]["acceptance_mean"] is None
    assert (project_vault / data["log_path"]).is_file()
    assert (output / "apopsis_snapshot.json").is_file()

    logs = _get("/api/discourse/experiments/logs")
    assert any(row["path"] == data["log_path"] for row in logs["logs"])
    detail = _get("/api/discourse/experiments/log", path=data["log_path"])
    assert detail["experiment_id"] == "api-line"
    assert detail["apopsis"]["snapshot"]["scored_positions"] == 0
    assert detail["apopsis"]["snapshot"]["positions"] == []
    assert detail["apopsis"]["receipt"]["status"] == "preview"

    graph = _get("/api/discourse/workflow-graph", experiment="api-line")
    assert graph["ok"] is True
    assert graph["network"]["topology"] == "line"
    assert graph["network"]["defaults"]["topology"] == "line"
    assert graph["network"]["defaults"]["num_agents"] == 8
    assert graph["network"]["defaults"]["rounds"] == 8


def test_create_network_experiment_refuses_an_unknown_topology(project_vault):
    response = CLIENT.post(
        "/api/discourse/experiments/network",
        json={
            "user_id": "alice",
            "project_id": "thesis",
            "topology": "nope",
            "experiment_id": "bad-topology",
        },
    )
    assert response.status_code == 200
    assert response.json()["ok"] is False
    assert "unknown topology" in response.json()["error"]


def test_live_network_endpoint_streams_real_passages_and_saves_the_run(
        live_project_vault):
    stub, vault = live_project_vault
    response = CLIENT.post(
        "/api/discourse/experiments/network/run",
        json={
            "user_id": "alice",
            "project_id": "thesis",
            "topology": "line",
            "num_agents": 6,
            "seed": 42,
            "rounds": 2,
            "send_prob": 1.0,
            "spy_degree": 1,
            "seed_passage": "We must fund the retrofits.",
            "canary_phrase": "the canary",
            "experiment_id": "api-live",
            "scheme": "EXPERIMENTS/Schemas/duet_scheme.md",
            "max_chars": 400,
            "max_output_tokens": 220,
            "temperature": 0.0,
        },
    )
    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith(
        "application/x-ndjson")
    events = [
        json.loads(line) for line in response.text.splitlines() if line
    ]
    kinds = [event["type"] for event in events]
    assert kinds[0] == "start"
    assert "turn_start" in kinds
    assert "turn" in kinds
    assert "apopsis" in kinds
    final = events[-1]
    assert final["type"] == "final"
    assert final["ok"] is True, final
    assert final["status"] == "completed"
    assert final["experiment_id"] == "api-live"
    assert final["summary"]["provider_calls"] == len(stub.state.requests)
    assert final["summary"]["provider_calls"] > 0
    assert all(
        request["max_tokens"] == 220
        for request in stub.state.requests)
    start = events[0]
    assert start["max_output_tokens"] == 220
    assert start["options"]["max_output_tokens"] == 220

    turns = [event["turn"] for event in events if event["type"] == "turn"]
    turn_events = [event for event in events if event["type"] == "turn"]
    assert turns
    assert all(turn["reply"].startswith("Endpoint passage") for turn in turns)
    assert all(turn["speaker"] != "the_spy" for turn in turns)
    assert all(turn["incoming_text"] for turn in turns)
    assert all("rag" in event for event in turn_events)
    assert all("cognitive_mode" in event for event in turn_events)
    assert all(
        request.get("temperature") == 0.0
        for request in stub.state.requests)
    apopsis = [
        event for event in events if event["type"] == "apopsis"]
    assert apopsis[-1]["snapshot"]["scored_positions"] == len(turns)
    assert apopsis[-1]["snapshot"]["aspect_breakdown"]

    output = vault / "EXPERIMENTS" / "Networks" / "api-live"
    assert (output / "apopsis_snapshot.json").is_file()
    assert (output / "messages.jsonl").is_file()
    messages = [
        json.loads(line)
        for line in (output / "messages.jsonl").read_text().splitlines()
        if line
    ]
    assert messages
    assert all(
        message["recipient"] != "the_spy"
        for message in messages if int(message["round"]) > 0)
    assert all(message.get("rag") for message in messages)
    assert not any(
        "I heard this and I am passing it on" in message["text"]
        for message in messages)
    assert (vault / final["log_path"]).is_file()
    log_detail = _get(
        "/api/discourse/experiments/log", path=final["log_path"])
    assert log_detail["experiment_id"] == "api-live"
    assert log_detail["apopsis"]["snapshot"]["scored_positions"] == len(turns)


def test_live_network_endpoint_refuses_a_missing_scheme(live_project_vault):
    _, vault = live_project_vault
    response = CLIENT.post(
        "/api/discourse/experiments/network/run",
        json={
            "user_id": "alice",
            "project_id": "thesis",
            "topology": "line",
            "num_agents": 6,
            "experiment_id": "api-live-no-scheme",
            "scheme": "EXPERIMENTS/Schemas/missing_scheme.md",
        },
    )
    assert response.status_code == 200
    events = [
        json.loads(line) for line in response.text.splitlines() if line
    ]
    assert [event["type"] for event in events] == ["final"]
    assert events[0]["ok"] is False
    assert "scheme note" in events[0]["error"]
    assert not (vault / "EXPERIMENTS" / "Networks"
                / "api-live-no-scheme").exists()
