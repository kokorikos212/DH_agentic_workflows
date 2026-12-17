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
    snapshot = apopsis[-1]["snapshot"]
    assert snapshot["total_turns"] == len(turns)
    assert snapshot["voted_turns"] == snapshot["scored_positions"]
    assert 0 < snapshot["voted_turns"] <= len(turns)
    assert snapshot["acceptance_mean"] is not None
    assert snapshot["aspect_breakdown"]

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
    stored = log_detail["apopsis"]["snapshot"]
    assert stored["total_turns"] == len(turns)
    assert stored["voted_turns"] == snapshot["voted_turns"]
    assert stored["scored_positions"] == snapshot["scored_positions"]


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


def test_live_network_health_and_heartbeat_while_embedding_loads(
        live_project_vault, tmp_path, monkeypatch):
    """A cold embedding load must not freeze health or NDJSON heartbeats."""
    import socket
    import threading
    import time

    import httpx
    import uvicorn

    from talos_src.core.experiment import network_live
    from talos_src.core.rag import embeddings
    from talos_src.core.rag.vector_store import reset_stores
    from talos_src.routers import experiment as experiment_router

    _, _vault = live_project_vault
    monkeypatch.setenv("TALOS_RAG_ENABLED", "true")
    monkeypatch.setenv("TALOS_RAG_RERANK_ENABLED", "false")
    monkeypatch.setenv("TALOS_NDJSON_HEARTBEAT_SECONDS", "0.05")

    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    for index in range(8):
        agent_id = f"agent_{index:02d}"
        (corpus_dir / f"{agent_id}.json").write_text(json.dumps([{
            "chunk_id": f"{agent_id}-chunk-1",
            "agent_id": agent_id,
            "topic": "Budget",
            "stance": "for",
            "text": "A stored position used to exercise the cold-load path.",
            "metadata": {"political_party": "test",
                         "sitting_date": "2026-03-12"},
        }]), encoding="utf-8")
    monkeypatch.setattr(network_live, "_CORPUS_RAG_DIR", corpus_dir)

    load_started = threading.Event()
    release_load = threading.Event()
    load_threads = []

    def blocking_embedding_loader(name):
        load_threads.append(threading.current_thread().name)
        if not load_started.is_set():
            load_started.set()
            release_load.wait(timeout=20)
        raise embeddings.EmbeddingUnavailable(
            "simulated cold embedding load")

    embeddings.reset_embedding_models()
    monkeypatch.setattr(
        embeddings, "_load_embedding_model", blocking_embedding_loader)

    prepare_threads = []
    real_prepare = experiment_router.prepare_topology_experiment

    def recording_prepare(*args, **kwargs):
        prepare_threads.append(threading.current_thread().name)
        return real_prepare(*args, **kwargs)

    monkeypatch.setattr(
        experiment_router, "prepare_topology_experiment",
        recording_prepare)

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    config = uvicorn.Config(
        fastapi_app, host="127.0.0.1", port=port,
        log_level="warning", access_log=False, lifespan="off")
    server = uvicorn.Server(config)
    server_thread = threading.Thread(target=server.run, daemon=True)
    server_thread.start()
    base = f"http://127.0.0.1:{port}"

    events = []
    stream_errors = []

    def consume():
        try:
            with httpx.Client(timeout=30.0) as client:
                with client.stream(
                    "POST",
                    base + "/api/discourse/experiments/network/run",
                    json={
                        "user_id": "alice", "project_id": "thesis",
                        "topology": "line", "num_agents": 6, "seed": 42,
                        "rounds": 1, "send_prob": 1.0, "spy_degree": 1,
                        "seed_passage": "We must fund the retrofits.",
                        "canary_phrase": "the canary",
                        "experiment_id": "api-live-event-loop",
                        "scheme": "EXPERIMENTS/Schemas/duet_scheme.md",
                        "max_chars": 400, "max_output_tokens": 220,
                        "temperature": 0.0,
                    },
                ) as response:
                    assert response.status_code == 200, response.text
                    assert response.headers["content-type"].startswith(
                        "application/x-ndjson")
                    for line in response.iter_lines():
                        if line.strip():
                            events.append(json.loads(line))
        except Exception as exc:  # noqa: BLE001
            stream_errors.append(exc)

    try:
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            try:
                if httpx.get(
                        base + "/api/health",
                        timeout=0.5).status_code == 200:
                    break
            except Exception:
                time.sleep(0.05)
        else:
            raise AssertionError("live test server did not start")

        consumer = threading.Thread(target=consume, daemon=True)
        consumer.start()
        assert load_started.wait(timeout=20), "embedding loader never ran"

        # Prelude (library scan / Qdrant readiness) and the embedding load
        # itself both ran off the server's event-loop thread.
        assert prepare_threads
        assert prepare_threads[0] != server_thread.name
        assert load_threads
        assert load_threads[0].startswith("network-live-")

        # Health remains responsive while the embedding load is blocked.
        before = time.perf_counter()
        health = httpx.get(base + "/api/health", timeout=2.0)
        health_ms = (time.perf_counter() - before) * 1000.0
        assert health.status_code == 200
        assert health.json()["ok"] is True
        assert health_ms < 100.0, f"/api/health took {health_ms:.1f} ms"

        # The NDJSON stream emits heartbeats while the worker is occupied.
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            if any(event.get("type") == "heartbeat" for event in events):
                break
            time.sleep(0.02)
        assert any(event.get("type") == "heartbeat" for event in events)

        release_load.set()
        consumer.join(timeout=30)
        assert not consumer.is_alive()
        assert not stream_errors, stream_errors
        assert events[-1]["type"] == "final"
        assert events[-1]["ok"] is True, events[-1]
    finally:
        release_load.set()
        server.should_exit = True
        server_thread.join(timeout=10)
        reset_stores()
        embeddings.reset_embedding_models()
