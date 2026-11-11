"""``search_persona_memory`` through the real registry and a real store.

The tool is dispatch-validated like every other studio tool: a schema error
comes back as a string the model can read, a store error as ``ok: false``,
and a successful call never returns another persona's chunk.
"""

import json
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402,F401 — binds talos_src

from src.config import config as dh_config  # noqa: E402
from talos_src.core.agent.registry import TOOL_REGISTRY  # noqa: E402
from talos_src.core.rag.ingest import ingest_file  # noqa: E402
from talos_src.core.rag.service import rag_store_path  # noqa: E402
from talos_src.core.rag.vector_store import reset_stores  # noqa: E402

DATA = Path(__file__).parent / "data" / "dummy_persona_stances.json"


@pytest.fixture(autouse=True)
def _clean(tmp_path, monkeypatch):
    monkeypatch.setattr(dh_config, "project_root", tmp_path)
    yield
    reset_stores()


def _dispatch(**arguments):
    return TOOL_REGISTRY.dispatch("search_persona_memory", "alice", "thesis",
                                  arguments)


def test_tool_is_registered_with_required_query_and_agent_id():
    tool = TOOL_REGISTRY._tools["search_persona_memory"]
    spec = tool.to_openai_tool()

    assert spec["type"] == "function"
    assert spec["function"]["name"] == "search_persona_memory"
    assert spec["function"]["parameters"]["required"] == ["query", "agent_id"]


def test_dispatch_returns_real_chunks_for_that_agent():
    ingest_file(user_id="alice", project_id="thesis", path=DATA)

    payload = json.loads(_dispatch(query="education budget",
                                   agent_id="dr_eleanor_vance"))

    assert payload["ok"] is True
    assert payload["count"] >= 1
    assert {chunk["agent_id"] for chunk in payload["chunks"]} == {
        "dr_eleanor_vance"}
    for chunk in payload["chunks"]:
        assert {"chunk_id", "agent_id", "topic", "stance", "text",
                "score"} <= set(chunk)


def test_invalid_arguments_return_an_error_string_not_an_exception():
    raw = _dispatch(query="", agent_id="dr_eleanor_vance")

    assert raw.startswith("Error: invalid arguments")


def test_a_store_error_is_reported_as_json():
    path = rag_store_path("alice", "thesis")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("not a directory", encoding="utf-8")

    payload = json.loads(_dispatch(query="budget",
                                   agent_id="dr_eleanor_vance"))

    assert payload["ok"] is False
    assert payload["error"]
