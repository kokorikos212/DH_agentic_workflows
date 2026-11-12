"""Embedded Qdrant store for persona memory, behind LlamaIndex.

One collection holds every persona's chunks; the ``agent_id`` payload field
is the isolation boundary and is always a mandatory filter, so a persona's
retrieval can never surface another persona's text even when the two chunks
are word-for-word identical.

Qdrant runs in local (embedded) mode at ``path``: no daemon, real on-disk
persistence, and an exclusive lock per directory. Opening the same path from
two client instances in one process is an error, which is why callers go
through ``get_store`` and tests close what they open.

Point IDs are LlamaIndex's generated node UUIDs, not ``chunk_id`` values:
Qdrant only accepts numeric or UUID point IDs. Re-ingestion is therefore
delete-then-insert, keyed on the ``agent_id`` metadata filter.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from ..agent.identity import agent_library_dir, validate_agent_id
from .embeddings import get_embedding_model
from .schemas import MemoryChunk, RetrievedChunk
from .settings import RagSettings

_ROUTING_KEYS = frozenset({"chunk_id", "agent_id", "topic", "stance"})
_INTERNAL_KEYS = frozenset(
    {"_node_content", "_node_type", "document_id", "doc_id", "ref_doc_id"})


def _is_internal(key: str) -> bool:
    return key in _INTERNAL_KEYS or key.startswith("_")


class PersonaMemoryStore:
    """A lazily opened view of one embedded Qdrant collection."""

    def __init__(self, path: Path | str,
                 settings: Optional[RagSettings] = None) -> None:
        self.path = Path(path)
        self.settings = settings or RagSettings.from_env()
        self._client: Any = None
        self._vector_store: Any = None
        self._index: Any = None
        self._lock = threading.RLock()

    # ── lazy plumbing ────────────────────────────────────────────────────

    def _ensure_open(self) -> Any:
        """Open the embedded client on first use; never before."""
        with self._lock:
            if self._client is None:
                from qdrant_client import QdrantClient
                from llama_index.vector_stores.qdrant import QdrantVectorStore

                self.path.mkdir(parents=True, exist_ok=True)
                self._client = QdrantClient(path=str(self.path))
                self._vector_store = QdrantVectorStore(
                    collection_name=self.settings.collection,
                    client=self._client,
                )
            return self._client

    def _collection_exists(self) -> bool:
        client = self._ensure_open()
        return bool(client.collection_exists(self.settings.collection))

    def _get_index(self) -> Any:
        with self._lock:
            if self._index is None:
                from llama_index.core import VectorStoreIndex

                self._ensure_open()
                embed_model = get_embedding_model(
                    self.settings.embedding_model)
                self._index = VectorStoreIndex.from_vector_store(
                    vector_store=self._vector_store,
                    embed_model=embed_model,
                )
            return self._index

    # ── write path ───────────────────────────────────────────────────────

    def replace_agent(self, agent_id: str,
                      chunks: Sequence[MemoryChunk]) -> int:
        """Replace every chunk stored for ``agent_id`` with ``chunks``."""
        agent_id = agent_id.strip()
        if not agent_id:
            raise ValueError("agent_id must not be blank")
        chunks = list(chunks)
        for chunk in chunks:
            if chunk.agent_id != agent_id:
                raise ValueError(
                    f"chunk {chunk.chunk_id!r} belongs to "
                    f"{chunk.agent_id!r}, not {agent_id!r}")

        with self._lock:
            from llama_index.core.vector_stores import (
                MetadataFilter,
                MetadataFilters,
            )

            self._ensure_open()
            if self._collection_exists():
                self._vector_store.delete_nodes(filters=MetadataFilters(
                    filters=[MetadataFilter(key="agent_id",
                                            value=agent_id)]))
            if not chunks:
                return 0
            index = self._get_index()
            index.insert_nodes([self._to_node(chunk) for chunk in chunks])
            self._index = index
            return len(chunks)

    @staticmethod
    def _to_node(chunk: MemoryChunk) -> Any:
        from llama_index.core.schema import TextNode

        metadata = {
            "chunk_id": chunk.chunk_id,
            "agent_id": chunk.agent_id,
            "topic": chunk.topic,
            "stance": chunk.stance,
            **chunk.metadata,
        }
        return TextNode(text=chunk.text, metadata=metadata)

    # ── read path ────────────────────────────────────────────────────────

    def count(self, agent_id: str = "") -> int:
        """Number of stored chunks, optionally for one agent only."""
        with self._lock:
            if not self.path.exists() or not self._collection_exists():
                return 0
            count_filter = None
            if agent_id.strip():
                from qdrant_client import models

                count_filter = models.Filter(must=[models.FieldCondition(
                    key="agent_id",
                    match=models.MatchValue(value=agent_id.strip()))])
            result = self._client.count(
                collection_name=self.settings.collection,
                count_filter=count_filter,
                exact=True,
            )
            return int(result.count)

    def has_memory(self, agent_id: str) -> bool:
        """True when ``agent_id`` has at least one chunk — cheap, no model."""
        if not agent_id.strip() or not self.path.exists():
            return False
        return self.count(agent_id=agent_id) > 0

    def search(self, query: str, *, agent_id: str,
               top_k: Optional[int] = None, topic: str = "",
               political_party: str = "",
               sitting_date: str = "") -> List[RetrievedChunk]:
        """Top-k chunks of ``agent_id`` matching ``query``, best first."""
        query = query.strip()
        agent_id = agent_id.strip()
        if not query or not agent_id:
            return []
        with self._lock:
            if not self.path.exists() or not self._collection_exists():
                return []
            from llama_index.core.vector_stores import (
                MetadataFilter,
                MetadataFilters,
            )

            filters = [MetadataFilter(key="agent_id", value=agent_id)]
            for key, value in (("topic", topic),
                               ("political_party", political_party),
                               ("sitting_date", sitting_date)):
                if value.strip():
                    filters.append(MetadataFilter(key=key,
                                                  value=value.strip()))
            retriever = self._get_index().as_retriever(
                similarity_top_k=top_k or self.settings.top_k,
                filters=MetadataFilters(filters=filters),
            )
            results = retriever.retrieve(query)

        chunks: List[RetrievedChunk] = []
        for result in results:
            metadata = dict(result.node.metadata or {})
            chunks.append(RetrievedChunk(
                chunk_id=str(metadata.get("chunk_id", result.node.node_id)),
                agent_id=str(metadata.get("agent_id", "")),
                topic=str(metadata.get("topic", "")),
                stance=str(metadata.get("stance", "")),
                text=result.node.get_content(),
                metadata={key: value for key, value in metadata.items()
                          if key not in _ROUTING_KEYS and not _is_internal(key)},
                score=float(result.score or 0.0),
            ))
        return chunks

    # ── introspection / lifecycle ────────────────────────────────────────

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            empty = {"exists": False, "size": None, "distance": None,
                     "count": 0}
            if not self.path.exists() or not self._collection_exists():
                return empty
            info = self._client.get_collection(self.settings.collection)
            vectors = info.config.params.vectors
            if isinstance(vectors, dict):
                vectors = next(iter(vectors.values()), None)
            if vectors is None:
                return empty
            distance = getattr(vectors.distance, "value", str(vectors.distance))
            return {
                "exists": True,
                "size": int(vectors.size),
                "distance": str(distance),
                "count": int(info.points_count or 0),
            }

    def close(self) -> None:
        with self._lock:
            client, self._client = self._client, None
            self._vector_store = None
            self._index = None
            if client is not None:
                client.close()


_STORES: Dict[str, PersonaMemoryStore] = {}
_STORES_LOCK = threading.Lock()


def agent_store_path(user_id: str, agent_id: str) -> Path:
    """The embedded store root for one agent, never created here."""
    return (agent_library_dir(user_id) / validate_agent_id(agent_id)
            / "rag" / "qdrant")


def agent_stances_path(user_id: str, agent_id: str) -> Path:
    """Where one agent's ingested stance files are archived, never created."""
    return (agent_library_dir(user_id) / validate_agent_id(agent_id)
            / "rag" / "stances")


def memory_count_for(user_id: str, agent_id: str) -> int:
    """How many records ``agent_id`` has, without creating a store."""
    path = agent_store_path(user_id, agent_id)
    if not path.exists():
        return 0
    return get_store(path).count(agent_id=validate_agent_id(agent_id))


def rag_store_path(user_id: str, project_id: str) -> Path:
    """Deprecated: the legacy project-scoped store root.

    Only the migration tool and its tests read this layout. New code derives
    the path from ``(user_id, agent_id)`` through ``agent_store_path``.

    Living under ``resolve_project_dir`` means every test that redirects
    ``config.project_root`` redirects the store too — a test can never
    touch the checkout's ``data/users``.
    """
    from src.config import resolve_project_dir

    return resolve_project_dir(user_id, project_id) / "rag" / "qdrant"


def get_store(path: Path | str) -> PersonaMemoryStore:
    """Process-wide store per resolved path (Qdrant local is single-writer)."""
    key = str(Path(path).resolve())
    with _STORES_LOCK:
        store = _STORES.get(key)
        if store is None:
            store = PersonaMemoryStore(key)
            _STORES[key] = store
        return store


def reset_stores() -> None:
    """Close and forget every cached store (tests, reconfiguration)."""
    with _STORES_LOCK:
        stores = list(_STORES.values())
        _STORES.clear()
    for store in stores:
        store.close()
