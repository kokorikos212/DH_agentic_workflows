"""The platform agent (gini-chat) can call the EP ingestion tools.

These tests exercise the ``ToolRegistry`` boundary that the generic
``/api/agent`` loop dispatches through. They stay offline: the EP client's
name resolver and the ingest service are monkeypatched.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402,F401 — binds talos_src
from talos_src.core.agent.registry import TOOL_REGISTRY  # noqa: E402
from talos_src.core.parliament import europarl_client  # noqa: E402
from talos_src.core.parliament import europarl_ingest  # noqa: E402


def _call(name: str, arguments: dict) -> dict:
    return json.loads(TOOL_REGISTRY.dispatch(
        name, "alice", "thesis", arguments))


def test_registry_exposes_the_europarl_tools():
    names = TOOL_REGISTRY.names()
    assert "search_europarl_meps" in names
    assert "ingest_europarl_speaker" in names
    assert "search_persona_memory" in names


def test_search_europarl_meps_tool(monkeypatch):
    def fake_resolve(self, query, *, limit=10, refresh=False):
        assert query == "Nikos Androulakis"
        assert limit == 3
        return [{
            "person_id": "125110",
            "label": "Nikos ANDROULAKIS",
            "family_name": "Androulakis",
        }]

    monkeypatch.setattr(
        europarl_client.EuroparlApiClient, "resolve_mep", fake_resolve)
    payload = _call("search_europarl_meps", {
        "name_query": "Nikos Androulakis", "limit": 3})
    assert payload["ok"] is True
    assert payload["candidates"][0]["person_id"] == "125110"
    assert payload["cache"] == "raw/europarl"


def test_ingest_europarl_speaker_tool_uses_the_agent_context(monkeypatch):
    captured = {}

    def fake_ingest(**kwargs):
        captured.update(kwargs)
        return {
            "ok": True,
            "agent_id": kwargs["agent_id"],
            "speeches": 13,
            "chunks": 34,
            "stored": 34,
            "staged": False,
        }

    monkeypatch.setattr(
        europarl_ingest, "ingest_europarl_speaker", fake_ingest)
    payload = _call("ingest_europarl_speaker", {
        "agent_id": "Αφροδίτη Λατινοπούλου",
        "person_id": "256954",
        "date_end": "2023-05-09",
        "prefer_language": "el",
        "display_name": "Αφροδίτη Λατινοπούλου",
        "index_for_search": True,
    })
    assert payload["ok"] is True
    assert captured["user_id"] == "alice"
    assert captured["project_dir"].name == "thesis"
    assert captured["agent_id"] == "Αφροδίτη Λατινοπούλου"
    assert captured["person_id"] == "256954"
    assert captured["date_end"] == "2023-05-09"
    assert captured["prefer_language"] == "el"
    assert captured["display_name"] == "Αφροδίτη Λατινοπούλου"
    assert captured["index_for_search"] is True
    assert payload["verification"]["tool"] == "search_persona_memory"


def test_ingest_staged_result_reports_the_next_command(monkeypatch):
    def fake_ingest(**kwargs):
        return {
            "ok": True,
            "agent_id": kwargs["agent_id"],
            "speeches": 1,
            "chunks": 2,
            "stored": 0,
            "staged": True,
            "next_command": "venv/bin/python scripts/ingest_europarl_staged.py",
        }

    monkeypatch.setattr(
        europarl_ingest, "ingest_europarl_speaker", fake_ingest)
    payload = _call("ingest_europarl_speaker", {
        "agent_id": "nikolaos_androulakis_agent",
        "person_id": "125110",
    })
    assert payload["staged"] is True
    assert "next_command" in payload
    assert "Stop the Studio" in payload["next_step"]


def test_platform_capabilities_names_the_europarl_tools():
    payload = _call("platform_capabilities", {})
    assert "search_europarl_meps" in payload["europarl_tools"]
    assert "ingest_europarl_speaker" in payload["europarl_tools"]
    assert "search_persona_memory" in payload["europarl"]["verify"]
    assert "raw/europarl" in payload["surfaces"]["europarl_raw"]
