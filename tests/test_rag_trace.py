"""Every retrieval decision serializes as one self-contained trace.

The trace is what the interrogation panel and the experiment log render, so
its shape is a contract: exact keys, full stored text (capped), and a
``memory_count`` that is ``None`` only when the gate never counted.
"""

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402,F401 — binds talos_src

from src.config import config as dh_config  # noqa: E402
from talos_src.core.rag.schemas import (  # noqa: E402
    RetrievalContext,
    RetrievedChunk,
)
from talos_src.core.rag.service import consult  # noqa: E402
from talos_src.core.rag.settings import RagSettings  # noqa: E402
from talos_src.core.rag.trace import trace_for  # noqa: E402
from talos_src.core.rag.vector_store import reset_stores  # noqa: E402

TRACE_KEYS = {"via", "query", "effective_query", "query_inherited",
              "query_coref_applied", "topic_anchor",
              "retrieval_query", "used", "reranked", "rerank_reason",
              "reason",
              "memory_count", "elapsed_ms", "token_capital", "error",
              "chunks"}
CHUNK_KEYS = {"chunk_id", "topic", "stance", "text", "score", "metadata"}


@pytest.fixture(autouse=True)
def _clean(tmp_path, monkeypatch):
    monkeypatch.setattr(dh_config, "project_root", tmp_path)
    yield
    reset_stores()


def test_trace_shape_carries_full_records_and_caps_text():
    context = RetrievalContext(
        agent_id="zoe", query="q", used=True, reason="retrieved",
        memory_count=48,
        chunks=[RetrievedChunk(
            chunk_id="zoe-01", agent_id="zoe", topic="Education",
            stance="for", text="x" * 9000, metadata={"source": "a"},
            score=0.61)])

    trace = trace_for(context, via="automatic", token_capital=5120,
                      settings=RagSettings(trace_max_chunk_chars=4000))

    assert trace["memory_count"] == 48
    assert trace["chunks"][0]["chunk_id"] == "zoe-01"
    assert len(trace["chunks"][0]["text"]) == 4000


def test_trace_keys_are_exact_and_query_defaults_to_the_context():
    context = RetrievalContext(
        agent_id="zoe", query="education", used=False, reason="low-relevance",
        chunks=[RetrievedChunk(
            chunk_id="zoe-02", agent_id="zoe", topic="Tax", stance="against",
            text="short", metadata={"sitting_date": "2025-03-07"},
            score=0.26)])

    trace = trace_for(context, via="tool")

    assert set(trace) == TRACE_KEYS
    assert set(trace["chunks"][0]) == CHUNK_KEYS
    assert trace["query"] == "education"
    assert trace["effective_query"] == "education"
    assert trace["query_inherited"] is False
    assert trace["retrieval_query"] == ""
    assert trace["via"] == "tool"
    assert trace["used"] is False
    assert trace["reranked"] is False
    assert trace["reason"] == "low-relevance"
    assert trace["token_capital"] is None
    assert trace["chunks"][0]["score"] == 0.26
    assert trace["chunks"][0]["metadata"] == {"sitting_date": "2025-03-07"}


def test_disabled_trace_has_no_memory_count(monkeypatch):
    monkeypatch.setenv("TALOS_RAG_ENABLED", "false")

    context = consult(user_id="alice", agent_id="zoe", query="q")
    trace = trace_for(context, via="automatic")

    assert (trace["reason"], trace["used"], trace["memory_count"]) == (
        "disabled", False, None)


def test_gate_sets_the_count_on_no_memory():
    context = consult(user_id="alice", agent_id="nobody", query="q")

    assert (context.reason, context.memory_count) == ("no-memory", 0)
