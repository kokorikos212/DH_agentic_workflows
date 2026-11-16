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
from tests.test_experiment_vault import _seed  # noqa: E402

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
    assert response.headers["cache-control"] == "no-store"
    assert response.headers["x-accel-buffering"] == "no"
    return [json.loads(line) for line in response.text.splitlines() if line]


def test_options_lists_scenarios_and_schemas(env):
    data = _get("/api/discourse/experiments/options")
    assert data["ok"] is True
    assert data["scenarios"] == [{
        "title": "Harbour",
        "path": "EXPERIMENTS/Senarios/Harbour.md",
        "max_chars": 600,
    }]
    assert data["schemas"][0]["path"] == "EXPERIMENTS/Schemas/triad.canvas"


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
