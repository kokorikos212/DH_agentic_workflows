# tests/test_experiment_reports_api.py
"""The branching report routes through the real FastAPI app.

Reports live outside the vault, under the project's EXPERIMENTS/branching
tree, so the route carries its own path guard and these tests aim at it.
"""

import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app import app  # noqa: E402

CLIENT = TestClient(app)

REPORTS_URL = "/api/discourse/experiments/reports"
REPORT_URL = "/api/discourse/experiments/report"


def _report(run_id, generated_at, topic="Harbour levy"):
    return {
        "schema": "branching_deliberation/v1",
        "run_id": run_id,
        "generated_at": generated_at,
        "topic": topic,
        "baseline": {"turns": [{"turn": 1}, {"turn": 2}]},
        "branches": {"a": {"turns": [{"turn": 1}]},
                     "b": {"turns": [{"turn": 1}, {"turn": 2}]}},
        "divergence": {"mean_divergence": 0.25, "steps": []},
        "isolation": {"isolation_verified": True},
    }


@pytest.fixture
def env(tmp_path, monkeypatch):
    from src.config import config as dh_config

    monkeypatch.setattr(dh_config, "project_root", tmp_path)
    project = tmp_path / "data" / "users" / "alice" / "projects" / "thesis"
    branching = project / "EXPERIMENTS" / "branching"
    for run_id, generated_at in (("old", "2026-01-01T00:00:00Z"),
                                 ("new", "2026-02-01T00:00:00Z")):
        folder = branching / run_id
        folder.mkdir(parents=True)
        (folder / "report.json").write_text(
            json.dumps(_report(run_id, generated_at)), encoding="utf-8")
    return project


def _get(url, **params):
    response = CLIENT.get(url, params={"user_id": "alice",
                                       "project_id": "thesis", **params})
    assert response.status_code == 200, response.text
    assert response.headers["cache-control"] == "no-store"
    return response.json()


def test_reports_lists_runs_newest_first(env):
    body = _get(REPORTS_URL)
    assert body["ok"] is True
    assert [row["run_id"] for row in body["reports"]] == ["new", "old"]
    newest = body["reports"][0]
    assert newest["path"] == "EXPERIMENTS/branching/new/report.json"
    assert newest["topic"] == "Harbour levy"
    assert newest["turns"] == 5
    assert newest["mean_divergence"] == 0.25


def test_report_route_returns_the_parsed_report(env):
    body = _get(REPORT_URL, path="EXPERIMENTS/branching/new/report.json")
    assert body["ok"] is True
    assert body["path"] == "EXPERIMENTS/branching/new/report.json"
    assert body["report"]["schema"] == "branching_deliberation/v1"
    assert body["report"]["run_id"] == "new"


@pytest.mark.parametrize("bad", [
    "../../etc/passwd",
    "/etc/passwd",
    "EXPERIMENTS/../../x.json",
    "EXPERIMENTS/branching/../log.md",
    "EXPERIMENTS/branching/new/report.txt",
    "EXPERIMENTS/branching/missing/report.json",
])
def test_report_route_refuses_paths_outside_the_tree(env, bad):
    body = _get(REPORT_URL, path=bad)
    assert body["ok"] is False


def test_report_route_refuses_a_symlinked_report(env):
    project = env
    outside = project / "outside.json"
    outside.write_text(
        json.dumps(_report("escape", "2026-03-01T00:00:00Z")),
        encoding="utf-8")
    escape = project / "EXPERIMENTS" / "branching" / "escape"
    escape.mkdir(parents=True)
    (escape / "report.json").symlink_to(outside)

    body = _get(REPORT_URL, path="EXPERIMENTS/branching/escape/report.json")
    assert body["ok"] is False
    listing = _get(REPORTS_URL)
    assert [row["run_id"] for row in listing["reports"]] == ["new", "old"]


def test_a_broken_report_is_an_error_row_not_a_failure(env):
    project = env
    broken = project / "EXPERIMENTS" / "branching" / "broken"
    broken.mkdir(parents=True)
    (broken / "report.json").write_text("{not json", encoding="utf-8")

    listing = _get(REPORTS_URL)
    assert listing["ok"] is True
    rows = {row["run_id"]: row for row in listing["reports"]}
    assert set(rows) == {"new", "old", "broken"}
    assert "error" in rows["broken"]
    assert rows["broken"]["path"] == (
        "EXPERIMENTS/branching/broken/report.json")


def test_reports_on_a_project_without_runs_is_empty(env):
    response = CLIENT.get(REPORTS_URL, params={"user_id": "alice",
                                               "project_id": "empty"})
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    assert response.json() == {"ok": True, "reports": []}
