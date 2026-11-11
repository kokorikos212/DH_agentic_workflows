"""The persona-memory store: real embedded Qdrant, real local embeddings.

Nothing in this file is mocked. Each test writes to its own temporary
``path`` and queries the collection LlamaIndex builds, so what passes here
is what the running server will do — including the on-disk persistence and
the agent filter that keeps two identical stances from leaking between
personas.
"""

import json
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402,F401 — binds talos_src

from talos_src.core.rag.schemas import MemoryChunk  # noqa: E402
from talos_src.core.rag.vector_store import PersonaMemoryStore  # noqa: E402

DATA = Path(__file__).parent / "data" / "dummy_persona_stances.json"


def _chunks():
    return [MemoryChunk.model_validate(item)
            for item in json.loads(DATA.read_text(encoding="utf-8"))]


def test_replace_agent_writes_a_real_on_disk_collection(tmp_path):
    store = PersonaMemoryStore(tmp_path / "rag" / "qdrant")

    inserted = store.replace_agent(
        "dr_eleanor_vance",
        [c for c in _chunks() if c.agent_id == "dr_eleanor_vance"])

    assert inserted == 4
    assert store.count("dr_eleanor_vance") == 4
    stats = store.stats()
    assert stats["exists"] is True
    assert stats["size"] == 384
    assert stats["distance"] == "Cosine"
    path = store.path
    store.close()

    again = PersonaMemoryStore(path)  # proves the data is on disk
    assert again.count("dr_eleanor_vance") == 4
    again.close()


def test_identical_text_never_crosses_agents(tmp_path):
    store = PersonaMemoryStore(tmp_path / "rag" / "qdrant")
    for agent in ("dr_eleanor_vance", "test_agent_b"):
        store.replace_agent(agent, [c for c in _chunks()
                                    if c.agent_id == agent])

    query = ("Public funding must follow the evidence: the pilot districts "
             "that received the grant saw truancy fall by nine points.")
    hits = store.search(query, agent_id="dr_eleanor_vance", top_k=8)

    assert hits
    assert {hit.agent_id for hit in hits} == {"dr_eleanor_vance"}
    assert all(hit.chunk_id.startswith("vance-") for hit in hits)
    store.close()


def test_metadata_filters_combine_with_the_agent_filter(tmp_path):
    store = PersonaMemoryStore(tmp_path / "rag" / "qdrant")
    store.replace_agent("test_agent_b", [c for c in _chunks()
                                         if c.agent_id == "test_agent_b"])

    hits = store.search("public funding", agent_id="test_agent_b",
                        topic="Tax Policy", political_party="test_party",
                        top_k=5)

    assert hits
    assert {hit.topic for hit in hits} == {"Tax Policy"}
    store.close()


def test_reingest_replaces_instead_of_duplicating(tmp_path):
    store = PersonaMemoryStore(tmp_path / "rag" / "qdrant")
    chunks = [c for c in _chunks() if c.agent_id == "dr_eleanor_vance"]

    store.replace_agent("dr_eleanor_vance", chunks)
    store.replace_agent("dr_eleanor_vance", chunks)

    assert store.count("dr_eleanor_vance") == 4
    store.close()


def test_a_missing_store_reports_no_memory_and_creates_nothing(tmp_path):
    store = PersonaMemoryStore(tmp_path / "nobody" / "qdrant")

    assert store.has_memory("dr_eleanor_vance") is False
    assert not (tmp_path / "nobody").exists()
