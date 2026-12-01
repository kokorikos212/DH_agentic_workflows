"""The persona-memory store: real embedded Qdrant, real local embeddings.

Nothing in this file is mocked. Each test writes to its own temporary
``path`` and queries the collection LlamaIndex builds, so what passes here
is what the running server will do — including the on-disk persistence and
the agent filter that keeps two identical stances from leaking between
personas.
"""

import json
import sqlite3
import sys
from pathlib import Path
from typing import Optional

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402,F401 — binds talos_src

from talos_src.core.rag.schemas import MemoryChunk  # noqa: E402
from talos_src.core.rag.settings import RagSettings  # noqa: E402
from talos_src.core.rag.vector_store import (  # noqa: E402
    EmbeddingDimensionMismatch,
    PersonaMemoryStore,
)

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


# ── merge, source targeting and deterministic point ids ────────────────────


def _chunk(chunk_id: str, *, text: str = "x",
           source: Optional[str] = None,
           agent_id: str = "zoe") -> MemoryChunk:
    metadata = {} if source is None else {"source": source}
    return MemoryChunk(chunk_id=chunk_id, agent_id=agent_id, topic="Topic",
                       stance="for", text=text, metadata=metadata)


@pytest.fixture
def store(tmp_path):
    opened = PersonaMemoryStore(tmp_path / "rag" / "qdrant")
    yield opened
    opened.close()


def test_reingesting_one_source_preserves_another(store):
    store.merge_agent("zoe", [_chunk("zoe-01", source="a")])
    store.merge_agent("zoe", [_chunk("zoe-02", source="b")])
    store.merge_agent("zoe", [_chunk("zoe-01", text="updated", source="a")])

    ids = {item.chunk_id: item.text for item in store.list_chunks("zoe")}

    assert ids == {"zoe-01": "updated", "zoe-02": "x"}
    assert store.count("zoe") == 2


def test_list_chunks_is_sorted_and_keeps_metadata(store):
    store.merge_agent("zoe", [_chunk("zoe-02", source="b"),
                              _chunk("zoe-01", source="a")])

    chunks = store.list_chunks("zoe")

    assert [item.chunk_id for item in chunks] == ["zoe-01", "zoe-02"]
    assert [item.metadata["source"] for item in chunks] == ["a", "b"]


def test_remove_source_returns_the_count_and_never_raises(store):
    store.merge_agent("zoe", [_chunk("zoe-01", source="a")])

    assert store.remove_source("zoe", "missing") == 0
    assert store.remove_source("zoe", "a") == 1
    assert store.list_chunks("zoe") == []


def test_remove_chunk_targets_one_record(store):
    store.merge_agent("zoe", [_chunk("zoe-01", source="a"),
                              _chunk("zoe-02", source="a")])

    assert store.remove_chunk("zoe", "zoe-01") == 1
    assert store.remove_chunk("zoe", "zoe-01") == 0
    assert [item.chunk_id for item in store.list_chunks("zoe")] == ["zoe-02"]


def test_untargeted_count_counts_records_without_source(store):
    store.replace_agent("zoe", [_chunk("zoe-01")])

    assert store.untargeted_count("zoe") == 1


def test_merge_refuses_a_chunk_owned_by_another_agent(store):
    with pytest.raises(ValueError):
        store.merge_agent("zoe", [_chunk("zoe-01", agent_id="someone")])


def test_point_id_is_deterministic_per_agent_and_chunk():
    node = PersonaMemoryStore._to_node(_chunk("zoe-01"))
    again = PersonaMemoryStore._to_node(_chunk("zoe-01"))
    other_agent = PersonaMemoryStore._to_node(_chunk("zoe-01",
                                                     agent_id="vance"))

    assert node.node_id == again.node_id
    assert node.node_id != other_agent.node_id
    assert node.metadata["chunk_id"] == "zoe-01"


def test_collection_dimension_is_detected_from_the_model(tmp_path, monkeypatch):
    """A non-384 model must create a collection at its own dimension."""
    from llama_index.core.embeddings.mock_embed_model import MockEmbedding

    import talos_src.core.rag.vector_store as vector_store

    monkeypatch.setattr(
        vector_store, "get_embedding_model",
        lambda model_name: MockEmbedding(embed_dim=8))
    settings = RagSettings(
        embedding_model="fake/eight-dimensional",
        embedding_dim=8,
        collection="persona_memory",
    )
    store = PersonaMemoryStore(tmp_path / "rag" / "qdrant", settings=settings)
    store.replace_agent("zoe", [_chunk("zoe-01", text="public funding")])

    assert store.stats()["size"] == 8
    assert store.search("public funding", agent_id="zoe")[0].chunk_id == (
        "zoe-01")
    store.close()


def test_a_model_change_is_refused_instead_of_mixing_vector_sizes(
        tmp_path, monkeypatch):
    from llama_index.core.embeddings.mock_embed_model import MockEmbedding

    import talos_src.core.rag.vector_store as vector_store

    monkeypatch.setattr(
        vector_store, "get_embedding_model",
        lambda model_name: MockEmbedding(embed_dim=8))
    path = tmp_path / "rag" / "qdrant"
    first = PersonaMemoryStore(
        path, settings=RagSettings(
            embedding_model="fake/eight-dimensional", embedding_dim=8,
            collection="persona_memory"))
    first.replace_agent("zoe", [_chunk("zoe-01", text="public funding")])
    first.close()

    changed = PersonaMemoryStore(
        path, settings=RagSettings(
            embedding_model="BAAI/bge-m3", embedding_dim=1024,
            collection="persona_memory"))

    with pytest.raises(EmbeddingDimensionMismatch, match="1024-d"):
        changed.search("public funding", agent_id="zoe")
    changed.close()


def test_memory_count_hint_reads_sqlite_without_opening_qdrant(
        tmp_path, monkeypatch):
    import talos_src.core.rag.vector_store as vector_store

    store = tmp_path / "store"
    database = store / "collection" / "persona_memory" / "storage.sqlite"
    database.parent.mkdir(parents=True)
    connection = sqlite3.connect(database)
    try:
        connection.execute("CREATE TABLE points (id TEXT PRIMARY KEY, point BLOB)")
        connection.executemany(
            "INSERT INTO points (id, point) VALUES (?, ?)",
            [(f"p{index}", b"x") for index in range(3)])
        connection.commit()
    finally:
        connection.close()

    monkeypatch.setattr(
        vector_store, "agent_store_path", lambda user_id, agent_id: store)

    assert vector_store.memory_count_hint("Panos", "a") == 3
    monkeypatch.setattr(
        vector_store, "agent_store_path",
        lambda user_id, agent_id: tmp_path / "missing")
    assert vector_store.memory_count_hint("Panos", "a") == 0
