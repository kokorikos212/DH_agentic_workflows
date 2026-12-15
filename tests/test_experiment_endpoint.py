# tests/test_experiment_endpoint.py
"""The experiment endpoints through the real FastAPI app."""

import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app import app  # noqa: E402
from tests.deliberation_stub import LoopbackServer  # noqa: E402
from tests.test_experiment_vault import _canvas_json, _seed  # noqa: E402

CLIENT = TestClient(app)


@pytest.fixture
def env(tmp_path, monkeypatch):
    # Mirrors tests/test_deliberation_endpoint.py::_configure_loopback.
    from src.config import config as dh_config

    monkeypatch.setattr(dh_config, "project_root", tmp_path)
    monkeypatch.setenv("LLM_PROVIDER", "deepseek")
    monkeypatch.delenv("DEEPSEEK_KEY", raising=False)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setattr(dh_config, "llm_provider", "deepseek")
    monkeypatch.setattr(dh_config, "llm_api_key", "")
    monkeypatch.setattr(dh_config, "llm_model", "deepseek-chat")

    with LoopbackServer() as stub:
        monkeypatch.setattr(dh_config, "llm_api_key", "loopback-key")
        monkeypatch.setattr(dh_config, "llm_base_url", stub.base_url)
        vault = (tmp_path / "data" / "users" / "alice" / "projects"
                 / "thesis" / "Verse" / "02.research_vault")
        _seed(vault)
        yield stub, vault


def _get(url, **params):
    response = CLIENT.get(url, params={"user_id": "alice",
                                       "project_id": "thesis", **params})
    assert response.status_code == 200, response.text
    assert response.headers["cache-control"] == "no-store"
    return response.json()


def _run(**overrides):
    body = {"user_id": "alice", "project_id": "thesis",
            "scenario": "Harbour", "schema": "triad"}
    body.update(overrides)
    response = CLIENT.post("/api/discourse/experiments/run", json=body)
    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith(
        "application/x-ndjson")
    assert response.headers["cache-control"] == "no-store, no-transform"
    assert response.headers["x-accel-buffering"] == "no"
    return [json.loads(line) for line in response.text.splitlines() if line]


def test_options_lists_scenarios_and_schemas(env):
    data = _get("/api/discourse/experiments/options")
    assert data["ok"] is True
    scenarios = {row["path"]: row for row in data["scenarios"]}
    assert scenarios["EXPERIMENTS/Senarios/Harbour.md"] == {
        "title": "Harbour",
        "path": "EXPERIMENTS/Senarios/Harbour.md",
        "max_chars": 600,
    }
    # The options endpoint also ensures and lists the five topology demos.
    assert {
        "EXPERIMENTS/Senarios/complete-assembly-floor.md",
        "EXPERIMENTS/Senarios/bureaucratic-briefing-chain.md",
        "EXPERIMENTS/Senarios/cross-party-committee-leak.md",
        "EXPERIMENTS/Senarios/hub-gated-tax-exemption.md",
        "EXPERIMENTS/Senarios/two-bloc-hospital-grant.md",
    } <= set(scenarios)
    assert len(data["topologies"]) == 5
    assert data["schemas"][0]["path"] == "EXPERIMENTS/Schemas/triad.canvas"


def test_schema_detail_returns_the_cast_without_a_scenario(env):
    data = _get("/api/discourse/experiments/schema", schema="triad")
    assert data["ok"] is True
    assert data["name"] == "triad"
    assert data["path"] == "EXPERIMENTS/Schemas/triad.canvas"
    assert [row["agent_id"] for row in data["agents"]] == [
        "alpha", "beta", "gamma"]
    assert [row["label"] for row in data["agents"]] == [
        "Alpha", "Beta", "Gamma"]
    assert data["edges"] == [
        ["alpha", "beta"], ["beta", "gamma"], ["gamma", "alpha"]]
    assert data["closed_loop"] is True


def test_schema_detail_accepts_a_lowercase_path(env):
    data = _get(
        "/api/discourse/experiments/schema",
        schema="experiments/schemas/triad.canvas")

    assert data["ok"] is True
    assert data["path"] == "EXPERIMENTS/Schemas/triad.canvas"
    assert [row["agent_id"] for row in data["agents"]] == [
        "alpha", "beta", "gamma"]


def test_schema_detail_reports_an_unknown_schema(env):
    data = _get("/api/discourse/experiments/schema", schema="missing")
    assert data["ok"] is False
    assert "not found" in data["error"]


def test_schema_detail_orders_the_cast_by_the_pass_chain(env):
    stub, vault = env
    # Canvas node order is deliberately not speaking order.
    _canvas_json(
        vault / "EXPERIMENTS" / "Schemas" / "open-triple.canvas",
        [
            {"id": "n1", "type": "file",
             "file": "04_Workflows/cast/alpha.md",
             "x": 0, "y": 0, "width": 300, "height": 200},
            {"id": "n3", "type": "file",
             "file": "04_Workflows/cast/gamma.md",
             "x": 680, "y": 0, "width": 300, "height": 200},
            {"id": "n2", "type": "file",
             "file": "04_Workflows/cast/beta.md",
             "x": 340, "y": 0, "width": 300, "height": 200},
        ],
        [("n1", "n2"), ("n2", "n3")],
    )

    data = _get("/api/discourse/experiments/schema", schema="open-triple")

    assert data["ok"] is True
    assert [row["agent_id"] for row in data["agents"]] == [
        "alpha", "beta", "gamma"]
    assert data["closed_loop"] is False


def test_preview_returns_the_chain(env):
    data = _get("/api/discourse/experiments/preview",
                scenario="Harbour", schema="triad")
    assert data["ok"] is True
    assert data["turns"][0]["speaker"] == "alpha"
    assert data["closed_loop"] is True


def test_preview_without_a_schema_is_ok_false(env):
    data = _get("/api/discourse/experiments/preview", scenario="Harbour")
    assert data["ok"] is False
    assert "schema is required" in data["error"]


def test_preview_refusal_is_ok_false_not_500(env):
    data = _get("/api/discourse/experiments/preview", scenario="Missing",
                schema="triad")
    assert data["ok"] is False
    assert "not found" in data["error"]


def test_overview_endpoint_writes_the_canvas(env):
    stub, vault = env
    response = CLIENT.post("/api/discourse/experiments/overview", json={
        "user_id": "alice", "project_id": "thesis", "scenario": "Harbour",
        "schema": "triad"})
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    data = response.json()
    assert data["ok"] is True
    assert data["path"] == (
        "EXPERIMENTS/Overviews/overview(harbour-triad).canvas")
    assert (vault / data["path"]).is_file()
    assert stub.state.requests == []       # derived from the vault only


def test_overview_refusal_is_ok_false(env):
    response = CLIENT.post("/api/discourse/experiments/overview", json={
        "user_id": "alice", "project_id": "thesis", "scenario": "Missing",
        "schema": "triad"})
    assert response.status_code == 200
    assert response.json()["ok"] is False
    assert "not found" in response.json()["error"]


def test_run_streams_and_the_log_reads_back(env):
    stub, vault = env
    stub.state.active_reply = lambda prompt, n: (
        f"PRIVATE-{n}" if "MODE: PRIVATE CONSIDERATION" in prompt
        else f"PUBLIC-{n}")
    events = _run()
    final = events[-1]
    assert final["type"] == "final" and final["ok"] is True
    assert final["status"] == "complete"
    log_file = vault / final["log_path"]
    assert log_file.is_file()

    logs = _get("/api/discourse/experiments/logs")
    assert logs["ok"] is True
    assert logs["logs"][0]["path"] == final["log_path"]
    assert logs["logs"][0]["last_status"] == "complete"

    detail = _get("/api/discourse/experiments/log", path=final["log_path"])
    assert detail["ok"] is True
    assert "Phase A" in detail["raw"]
    assert detail["runs"][0]["status"] == "complete"
    # Every consideration and statement lands in the sidecar, so the log
    # view can render the memory callout for each turn.
    assert detail["memory_available"] is True
    assert len(detail["memory"]) == 6
    assert detail["memory"][0]["phase"] == "consideration"
    assert detail["memory"][-1]["phase"] == "statement"


def test_a_full_lap_writes_callouts_and_a_readable_sidecar(env):
    """One real lap: loopback HTTP provider, real Qdrant store, real MiniLM.

    The sidecar gets one row per model call, the Markdown gets one callout
    per row, and the log endpoint serves the same rows — the audit trail a
    reader sees is the one on disk. Seeding ``alpha`` with a record that
    matches the topic proves the traces are live retrieval, not truthful
    empties.
    """
    from talos_src.core.experiment.logbook import read_memory_sidecar
    from talos_src.core.experiment.vault import (
        build_plan,
        load_scenario,
        load_schema,
    )
    from talos_src.core.rag.schemas import MemoryChunk
    from talos_src.core.rag.vector_store import (
        agent_store_path,
        get_store,
        reset_stores,
    )

    stub, vault = env
    try:
        get_store(agent_store_path("alice", "alpha")).replace_agent(
            "alpha",
            [MemoryChunk(
                chunk_id="alpha-harbour-01", agent_id="alpha",
                topic="Harbour", stance="for",
                text="Decide the fate of the harbour.",
                metadata={"sitting_date": "2026-03-12"})])

        events = _run()
        final = events[-1]
        assert final["type"] == "final" and final["ok"] is True
        log = vault / final["log_path"]
        assert log.is_file()
        sidecar = log.with_suffix(".memory.jsonl")
        assert sidecar.is_file()

        rows = read_memory_sidecar(log)
        plan = build_plan(load_scenario(vault, "Harbour"),
                          load_schema(vault, "triad"))
        assert len(rows) == len(plan.cast) + len(plan.turns)
        assert all("trace" in row for row in rows)
        assert any(row["trace"]["reason"] == "retrieved" for row in rows)

        raw = log.read_text(encoding="utf-8")
        assert raw.count("Memory · automatic") == len(rows)

        detail = _get("/api/discourse/experiments/log", path=final["log_path"])
        assert detail["memory_available"] is True
        assert len(detail["memory"]) == len(rows)
        assert any(entry["trace"]["used"] for entry in detail["memory"])
    finally:
        reset_stores()


def test_run_refusal_is_one_final_envelope(env):
    events = _run(scenario="Missing")
    assert len(events) == 1
    assert events[0]["type"] == "final"
    assert events[0]["ok"] is False
    assert "run_id" not in events[0]


def test_run_without_a_schema_is_one_final_envelope(env):
    events = _run(schema="")
    assert len(events) == 1
    assert events[0]["ok"] is False
    assert "schema is required" in events[0]["error"]


def test_log_read_refuses_traversal(env):
    data = _get("/api/discourse/experiments/log", path="../../etc/passwd")
    assert data["ok"] is False


def test_cancel_unknown_run_reports_not_running(env):
    response = CLIENT.post(
        "/api/discourse/experiments/nope/cancel", json={})
    assert response.status_code == 200
    assert response.json()["ok"] is False
    assert response.json()["status"] == "not-running"
