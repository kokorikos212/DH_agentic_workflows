"""Wiring tests for the two collection agent tools.

The live job itself is verified by scripts/e2e_live_collection.py. These tests
guard the import/dispatch seam that a mocked ToolRegistry.dispatch would miss:
``StartCollectionDownloadTool`` must reach the real JobManager in talos_src
(not ``core.agent.ingestion``, a path that does not exist).
"""

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402 — binds engine roots + loads talos_src
from talos_src.core.agent.tools import collection_tools  # noqa: E402
from talos_src.core.collections import planner  # noqa: E402


def _plan():
    return {
        "plan_id": "tool-test",
        "composer": "Maurice Ravel",
        "created_at": "2026-01-01T00:00:00+00:00",
        "albums": [{"title": "Album", "url": "https://example.test/list",
                    "playlist_id": "PL1", "track_count": 4,
                    "duration_seconds": 240}],
        "works": [],
        "stats": {"albums": 1, "tracks": 4, "duration_human": "4:00",
                  "estimated_size_mb": 9.4},
        "warnings": [],
        "download_dir": "downloads/Maurice Ravel",
    }


def test_start_download_tool_reaches_the_real_job_manager(tmp_path, monkeypatch):
    planner.save_plan(tmp_path, _plan())
    monkeypatch.setattr(collection_tools, "_project_dir",
                        lambda user, project: tmp_path)

    submitted = {}
    from talos_src.core.ingestion.jobs import JOB_MANAGER
    monkeypatch.setattr(
        JOB_MANAGER, "submit",
        lambda kind, user, project, runner: submitted.update(
            kind=kind, user=user, project=project, runner=runner) or "job-test")

    raw = collection_tools.StartCollectionDownloadTool().run(
        user="u", project="p", plan_id="tool-test", safe_download=True)

    payload = json.loads(raw)
    assert payload["ok"] is True
    assert payload["job_id"] == "job-test"
    assert payload["safe_download"] is True
    assert payload["tracks"] == 4
    assert submitted["kind"] == "collection_download"
    assert submitted["user"] == "u"
    assert submitted["project"] == "p"
    assert callable(submitted["runner"])


def test_start_download_tool_rejects_a_plan_without_albums(tmp_path, monkeypatch):
    plan = _plan()
    plan["albums"] = []
    planner.save_plan(tmp_path, plan)
    monkeypatch.setattr(collection_tools, "_project_dir",
                        lambda user, project: tmp_path)

    raw = collection_tools.StartCollectionDownloadTool().run(
        user="u", project="p", plan_id="tool-test")

    assert raw.startswith("Error:")
    assert "no albums" in raw
