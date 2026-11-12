"""MemoryChunk and RetrievalContext: the shapes that cross the RAG boundary.

The chunk schema is the ingestion contract: a malformed stance must be
refused at validation time, and metadata may not shadow the routing fields
that the vector-store filters depend on.
"""

import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402,F401 — binds talos_src

from talos_src.core.rag.schemas import (  # noqa: E402
    MemoryChunk,
    RetrievalContext,
    RetrievedChunk,
)


def test_memory_chunk_accepts_the_phase_a_shape():
    chunk = MemoryChunk.model_validate({
        "chunk_id": "vance-edu-01", "agent_id": "dr_eleanor_vance",
        "topic": "Education Budget", "stance": "for",
        "text": "I will vote for the budget.",
        "metadata": {"political_party": "independent",
                     "sitting_date": "2026-03-12"},
    })
    assert chunk.metadata["political_party"] == "independent"
    assert chunk.chunk_id == "vance-edu-01"


def test_memory_chunk_refuses_reserved_metadata_keys():
    with pytest.raises(ValidationError, match="reserved"):
        MemoryChunk(chunk_id="c1", agent_id="a", topic="t", stance="for",
                    text="x", metadata={"agent_id": "someone-else"})


def test_memory_chunk_refuses_blank_fields():
    for field in ("chunk_id", "agent_id", "topic", "stance", "text"):
        payload = dict(chunk_id="c1", agent_id="a", topic="t",
                       stance="for", text="x")
        payload[field] = "   "
        with pytest.raises(ValidationError):
            MemoryChunk(**payload)


def test_memory_chunk_strips_surrounding_whitespace():
    chunk = MemoryChunk(chunk_id=" c1 ", agent_id=" a ", topic=" t ",
                        stance=" for ", text=" x ")
    assert (chunk.chunk_id, chunk.agent_id, chunk.topic, chunk.stance,
            chunk.text) == ("c1", "a", "t", "for", "x")


@pytest.mark.parametrize("bad", ["c", "", "a" * 81, "../x", "has space",
                                 "[brackets]", "a/b"])
def test_chunk_id_must_be_citable(bad):
    with pytest.raises(ValidationError, match="chunk_id"):
        MemoryChunk(chunk_id=bad, agent_id="a", topic="t", stance="for",
                    text="x")


def test_chunk_id_accepts_dots_colons_and_hyphens():
    chunk = MemoryChunk(chunk_id="zoe-07-04.v2:final", agent_id="a",
                        topic="t", stance="for", text="x")
    assert chunk.chunk_id == "zoe-07-04.v2:final"


def test_retrieved_chunk_carries_a_similarity_score():
    chunk = RetrievedChunk(chunk_id="c1", agent_id="a", topic="t",
                           stance="for", text="x", score=0.75)
    assert chunk.score == 0.75


def test_retrieval_context_defaults_to_unused():
    context = RetrievalContext(agent_id="a", query="q")
    assert context.used is False
    assert context.chunks == []
    assert context.reason == ""
    assert context.error == ""
    assert context.elapsed_ms == 0
