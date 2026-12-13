"""Embedded Qdrant store for persona memory, behind LlamaIndex.

One collection holds every persona's chunks; the ``agent_id`` payload field
is the isolation boundary and is always a mandatory filter, so a persona's
retrieval can never surface another persona's text even when the two chunks
are word-for-word identical.

Qdrant runs in local (embedded) mode at ``path``: no daemon, real on-disk
persistence, and an exclusive lock per directory. Opening the same path from
two client instances in one process is an error, which is why callers go
through ``get_store`` and tests close what they open.

Point IDs are deterministic UUIDv5 values derived from
``(agent_id, chunk_id)``: Qdrant only accepts numeric or UUID point IDs, and
a stable id is what makes merge ingestion an upsert rather than a duplicate.
``replace_agent`` still deletes by the ``agent_id`` filter first; the stable
ids also make source- and chunk-targeted removals exact.
"""

from __future__ import annotations

import json
import threading
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence

from ..agent.identity import agent_library_dir, validate_agent_id
from .embeddings import embedding_dimension, get_embedding_model
from .schemas import MemoryChunk, RetrievedChunk
from .settings import RagSettings

_ROUTING_KEYS = frozenset({"chunk_id", "agent_id", "topic", "stance"})
_INTERNAL_KEYS = frozenset(
    {"_node_content", "_node_type", "document_id", "doc_id", "ref_doc_id"})

# Stable namespace for point ids. The name is arbitrary but must never
# change: it is what turns (agent_id, chunk_id) into the same Qdrant point
# on every re-ingest, so a merge updates a record instead of duplicating it.
_POINT_NAMESPACE = uuid.UUID("6f1d7d9c-3c1e-5f6a-9a0b-2f0e4f9d8c71")


class EmbeddingDimensionMismatch(RuntimeError):
    """The configured model and the existing collection disagree on size."""


class StoreLockedError(RuntimeError):
    """An embedded Qdrant directory is already open in another process.

    Qdrant local mode takes an exclusive ``flock`` on ``<path>/.lock`` for
    the lifetime of a client.  A second process (the MCP operator server,
    a CLI ingest, a second Studio instance) must not try to open it; callers
    can catch this and either route the read through the Studio HTTP API or
    stage the writes for a later merge.
    """


def _log_store_event(event: str, path: Path | str, *,
                     level: str = "info", **data: Any) -> None:
    """Record Qdrant lock/open events without failing the store."""
    try:
        from ..telemetry import log_pipeline

        log_pipeline(event, {"path": str(path), **data}, level=level)
    except Exception:  # noqa: BLE001 — telemetry must not break retrieval
        pass


def _store_key(path: Path | str) -> str:
    """The canonical registry key for one embedded store directory."""
    return str(Path(path).resolve())


def _is_internal(key: str) -> bool:
    return key in _INTERNAL_KEYS or key.startswith("_")


def is_store_locked(path: Path | str) -> bool:
    """True when another process holds Qdrant's local ``.lock`` file.

    The probe is a non-blocking ``flock`` and never creates the directory or
    the lock file.  On platforms without ``fcntl`` it is optimistic; callers
    still handle :class:`StoreLockedError` from the real open.
    """
    lock_path = Path(path) / ".lock"
    if not lock_path.is_file():
        return False
    try:
        import fcntl
    except ImportError:  # pragma: no cover - Windows fallback
        return False
    try:
        with lock_path.open("r+", encoding="utf-8") as handle:
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                return True
            finally:
                try:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
                except OSError:
                    pass
    except OSError:
        return False
    return False


def _looks_like_lock_error(exc: BaseException) -> bool:
    message = str(exc).casefold()
    return any(marker in message for marker in (
        "already accessed",
        "storage folder",
        "already locked",
        "lock file",
        "resource temporarily unavailable",
    ))


#: One reentrant lock per embedded store directory.  The lock is shared by
#: every ``PersonaMemoryStore`` for that path and by ``get_store`` callers, so
#: a search, a count and an ingest in one process cannot interleave inside
#: the single Qdrant client.  The registry lock only guards the dictionary.
_STORE_LOCKS: Dict[str, threading.RLock] = {}
_REGISTRY_LOCK = threading.RLock()


def _path_lock(path: Path | str) -> threading.RLock:
    """The process-wide lock for one store directory."""
    key = _store_key(path)
    with _REGISTRY_LOCK:
        lock = _STORE_LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _STORE_LOCKS[key] = lock
        return lock


class PersonaMemoryStore:
    """A lazily opened view of one embedded Qdrant collection."""

    def __init__(self, path: Path | str,
                 settings: Optional[RagSettings] = None) -> None:
        self.path = Path(path)
        self.settings = settings or RagSettings.from_env()
        self._client: Any = None
        self._vector_store: Any = None
        self._index: Any = None
        # Adopt the process-wide lock for this directory.  A direct
        # constructor and ``get_store`` then serialise against each other,
        # which keeps a one-off ingest from racing a live Studio thread.
        self._lock = _path_lock(self.path)

    # ── lazy plumbing ────────────────────────────────────────────────────

    def _ensure_open(self) -> Any:
        """Open the embedded client on first use; never before.

        A directory held by another process is reported as
        :class:`StoreLockedError` before qdrant-client raises its own
        "storage folder is already accessed" error, so callers can route or
        stage instead of failing with an opaque message.
        """
        with self._lock:
            if self._client is None:
                from qdrant_client import QdrantClient, models
                from llama_index.vector_stores.qdrant import QdrantVectorStore

                if is_store_locked(self.path):
                    _log_store_event("qdrant_lock_warning", self.path,
                                     level="warn",
                                     reason="lock held by another process")
                    raise StoreLockedError(
                        f"embedded Qdrant store at {self.path} is open in "
                        "another process; route reads through the Studio "
                        "API on port 7860 or stop the process holding it")
                self.path.mkdir(parents=True, exist_ok=True)
                try:
                    self._client = QdrantClient(path=str(self.path))
                except Exception as exc:  # noqa: BLE001 — classify lock races
                    if _looks_like_lock_error(exc):
                        _log_store_event("qdrant_lock_warning", self.path,
                                         level="warn",
                                         reason=str(exc)[:200])
                        raise StoreLockedError(
                            f"embedded Qdrant store at {self.path} is open "
                            "in another process; route reads through the "
                            "Studio API on port 7860 or stop the process "
                            "holding it") from exc
                    raise
                _log_store_event("qdrant_store_opened", self.path)
                # Pass the dimension when we can resolve it from the model
                # table.  QdrantVectorStore would otherwise create the
                # collection from the first embedded vector; that is already
                # dynamic, but this makes the intended size explicit and
                # keeps a fresh collection from being built at a guessed 384.
                dimension = self._expected_dimension()
                dense_config = None
                if dimension is not None:
                    dense_config = models.VectorParams(
                        size=dimension, distance=models.Distance.COSINE)
                self._vector_store = QdrantVectorStore(
                    collection_name=self.settings.collection,
                    client=self._client,
                    dense_config=dense_config,
                )
            return self._client

    def _expected_dimension(self) -> Optional[int]:
        """The configured model's dimension when it is known without loading."""
        return embedding_dimension(
            self.settings.embedding_model,
            override=self.settings.embedding_dim)

    def _assert_dimension(self) -> None:
        """Refuse to read or write a collection built by a different model.

        A 384-d MiniLM collection cannot be searched with 1024-d bge-m3
        vectors; failing with an actionable message before Qdrant's opaque
        shape error is the difference between a five-second diagnosis and a
        corrupted-looking store.
        """
        expected = self._expected_dimension()
        if expected is None or not self.path.exists():
            return
        if not self._collection_exists():
            return
        stats = self.stats()
        actual = stats.get("size")
        if actual is not None and int(actual) != int(expected):
            raise EmbeddingDimensionMismatch(
                f"collection '{self.settings.collection}' at {self.path} has "
                f"{actual}-d vectors but model "
                f"'{self.settings.embedding_model}' produces {expected}-d; "
                "re-ingest into a fresh store (see docs/RAG.md §8)")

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

    def replace_agent(
        self, agent_id: str, chunks: Sequence[MemoryChunk], *,
        batch_size: int = 64,
        progress: Optional[Any] = None,
    ) -> int:
        """Replace every chunk stored for ``agent_id`` with ``chunks``.

        Insertion is batched so a 10k-chunk persona never hands the embedder
        one enormous list.  *progress* is called as ``progress(done, total)``
        after each batch; the rebuild CLI uses it for chunks/sec logging.
        """
        agent_id, chunks = self._validated(agent_id, chunks)

        with self._lock:
            from llama_index.core.vector_stores import (
                MetadataFilter,
                MetadataFilters,
            )

            self._ensure_open()
            self._assert_dimension()
            if self._collection_exists():
                self._vector_store.delete_nodes(filters=MetadataFilters(
                    filters=[MetadataFilter(key="agent_id",
                                            value=agent_id)]))
            if not chunks:
                return 0
            index = self._get_index()
            self._insert_batched(index, chunks, batch_size, progress)
            self._index = index
            return len(chunks)

    def merge_agent(
        self, agent_id: str, chunks: Sequence[MemoryChunk], *,
        batch_size: int = 64,
        progress: Optional[Any] = None,
    ) -> int:
        """Upsert ``chunks`` for ``agent_id`` and return how many were written.

        Point ids are derived from ``(agent_id, chunk_id)``, so re-ingesting
        a source updates its records in place and leaves every other source
        untouched. This is the default ingestion path.
        """
        agent_id, chunks = self._validated(agent_id, chunks)
        if not chunks:
            return 0
        with self._lock:
            self._ensure_open()
            self._assert_dimension()
            index = self._get_index()
            self._insert_batched(index, chunks, batch_size, progress)
            self._index = index
            return len(chunks)

    def dedupe_agent(self, agent_id: str) -> int:
        """Delete stale duplicate points for ``agent_id``.

        Legacy stores were built with point ids that did not follow the
        current stable ``uuid5(agent, chunk_id)`` scheme.  Upserting a
        repaired chunk with its stable id therefore adds a second point next
        to the legacy one instead of replacing it.  For every duplicated
        ``chunk_id`` this keeps the stable point (the one just written) and
        deletes the rest.  Returns the number of deleted points.
        """
        agent_id = agent_id.strip()
        if not agent_id:
            return 0
        with self._lock:
            from qdrant_client import models

            client = self._ensure_open()
            if not self._collection_exists():
                return 0
            points = []
            offset = None
            while True:
                page, offset = client.scroll(
                    collection_name=self.settings.collection,
                    scroll_filter=self._agent_filter(agent_id),
                    limit=1000,
                    offset=offset,
                    with_payload=["chunk_id"],
                    with_vectors=False,
                )
                points.extend(page)
                if offset is None or not page:
                    break

            by_chunk: Dict[str, List[Any]] = {}
            for point in points:
                payload = dict(point.payload or {})
                chunk_id = str(payload.get("chunk_id") or "")
                if chunk_id:
                    by_chunk.setdefault(chunk_id, []).append(point)

            stale: List[Any] = []
            for chunk_id, group in by_chunk.items():
                if len(group) < 2:
                    continue
                stable = str(uuid.uuid5(
                    _POINT_NAMESPACE, f"{agent_id}\x00{chunk_id}"))
                keep = next(
                    (point for point in group if str(point.id) == stable),
                    group[0])
                stale.extend(point.id for point in group
                             if str(point.id) != str(keep.id))
            if stale:
                client.delete(
                    collection_name=self.settings.collection,
                    points_selector=models.PointIdsList(points=stale))
            return len(stale)

    def _insert_batched(self, index: Any, chunks: Sequence[MemoryChunk],
                        batch_size: int, progress: Optional[Any]) -> None:
        size = max(1, int(batch_size))
        total = len(chunks)
        done = 0
        for offset in range(0, total, size):
            batch = chunks[offset:offset + size]
            nodes = [self._to_node(chunk) for chunk in batch]
            with self._bulk_persist():
                index.insert_nodes(nodes)
            done += len(batch)
            if progress is not None:
                progress(done, total)

    @contextmanager
    def _bulk_persist(self) -> Iterator[None]:
        """Batch Qdrant-local's per-point SQLite commits during one insert.

        qdrant-client's local collection calls ``storage.persist`` once per
        point, and each call commits its own SQLite transaction.  For a
        5,000-chunk persona that is 5,000 fsyncs and dominates ingestion time
        (measured ~0.5 chunks/s even though bge-m3 embeds at ~2/s).  Buffering
        those writes and applying them with one transaction is internal to
        qdrant-client, so any shape mismatch falls back to the original
        per-point writer rather than losing data.
        """
        storage = self._local_storage()
        if storage is None:
            yield
            return
        original = storage.persist
        buffer: List[Any] = []
        storage.persist = buffer.append  # type: ignore[method-assign]
        try:
            yield
        finally:
            storage.persist = original  # type: ignore[method-assign]
            if buffer:
                try:
                    self._persist_buffered(storage, buffer)
                except Exception:  # noqa: BLE001 — never lose an ingested batch
                    for point in buffer:
                        original(point)

    def _local_storage(self) -> Any:
        """The qdrant-client persistence object for the open local collection."""
        try:
            local = getattr(self._client, "_client", None)
            collections = getattr(local, "collections", None)
            collection = (collections.get(self.settings.collection)
                          if isinstance(collections, dict) else None)
            storage = getattr(collection, "storage", None)
            if storage is not None and hasattr(storage, "persist") \
                    and hasattr(storage, "storage"):
                return storage
        except Exception:  # noqa: BLE001 — optional optimization only
            return None
        return None

    @staticmethod
    def _persist_buffered(storage: Any, points: Sequence[Any]) -> None:
        """Write buffered points in one SQLite transaction.

        This mirrors ``CollectionPersistence.persist`` (the same key encoding
        and pickle payload) without its per-point ``with self.storage``
        commit.  If qdrant-client changes that row shape, the caller falls
        back to the original method.
        """
        import pickle
        import sqlite3

        from qdrant_client._pydantic_compat import construct
        from qdrant_client.http import models as qdrant_models
        from qdrant_client.local.utils import normalize_point_id

        rows = []
        for point in points:
            point_id = normalize_point_id(point.id)
            normalized = construct(
                qdrant_models.PointStruct, id=point_id,
                vector=point.vector, payload=point.payload)
            rows.append((
                storage.encode_key(point_id),
                sqlite3.Binary(pickle.dumps(normalized)),
            ))
        with storage.storage:
            storage.storage.executemany(
                "INSERT OR REPLACE INTO points VALUES (?, ?)", rows)

    @staticmethod
    def _validated(agent_id: str,
                   chunks: Sequence[MemoryChunk]) -> tuple[str, List[MemoryChunk]]:
        agent_id = agent_id.strip()
        if not agent_id:
            raise ValueError("agent_id must not be blank")
        chunks = list(chunks)
        for chunk in chunks:
            if chunk.agent_id != agent_id:
                raise ValueError(
                    f"chunk {chunk.chunk_id!r} belongs to "
                    f"{chunk.agent_id!r}, not {agent_id!r}")
        return agent_id, chunks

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
        point_id = uuid.uuid5(
            _POINT_NAMESPACE, f"{chunk.agent_id}\x00{chunk.chunk_id}")
        node = TextNode(text=chunk.text, metadata=metadata, id_=str(point_id))
        # LlamaIndex embeds ``node.get_content(MetadataMode.EMBED)``, which
        # otherwise appends every metadata key to the passage.  Parliamentary
        # metadata includes source paths, URLs and session titles; embedding
        # that noise made bge-m3 encode ~3x more tokens and diluted the
        # vector.  The payload still carries the full metadata for filtering.
        node.excluded_embed_metadata_keys = list(metadata)
        node.excluded_llm_metadata_keys = list(metadata)
        return node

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
            self._assert_dimension()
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

    # ── record-level management ─────────────────────────────────────────

    def list_chunks(self, agent_id: str) -> List[MemoryChunk]:
        """Every stored record of ``agent_id``, sorted by ``chunk_id``."""
        agent_id = agent_id.strip()
        if not agent_id:
            return []
        with self._lock:
            if not self.path.exists() or not self._collection_exists():
                return []
            points = []
            offset = None
            while True:
                page, offset = self._client.scroll(
                    collection_name=self.settings.collection,
                    scroll_filter=self._agent_filter(agent_id),
                    limit=1000,
                    offset=offset,
                    with_payload=True,
                    with_vectors=False,
                )
                points.extend(page)
                if offset is None or not page:
                    break

        chunks: List[MemoryChunk] = []
        for point in points:
            payload = dict(point.payload or {})
            node_data: Dict[str, Any] = {}
            try:
                node_data = json.loads(payload.get("_node_content") or "{}")
            except (TypeError, ValueError):
                node_data = {}
            chunks.append(MemoryChunk(
                chunk_id=str(payload.get("chunk_id", "")),
                agent_id=str(payload.get("agent_id", agent_id)),
                topic=str(payload.get("topic", "")),
                stance=str(payload.get("stance", "")),
                text=str(node_data.get("text") or ""),
                metadata={key: value for key, value in payload.items()
                          if key not in _ROUTING_KEYS and not _is_internal(key)},
            ))
        return sorted(chunks, key=lambda item: item.chunk_id)

    def remove_source(self, agent_id: str, source: str) -> int:
        """Delete every record of ``agent_id`` stamped with ``source``."""
        source = source.strip()
        if not source:
            return 0
        return self._remove_matching(self._source_filter(agent_id, source))

    def remove_chunk(self, agent_id: str, chunk_id: str) -> int:
        """Delete one record of ``agent_id`` by ``chunk_id``."""
        chunk_id = chunk_id.strip()
        if not chunk_id:
            return 0
        return self._remove_matching(self._chunk_filter(agent_id, chunk_id))

    def untargeted_count(self, agent_id: str) -> int:
        """Records of ``agent_id`` with no ``source`` (pre-stamp legacy)."""
        agent_id = agent_id.strip()
        if not agent_id:
            return 0
        with self._lock:
            if not self.path.exists() or not self._collection_exists():
                return 0
            from qdrant_client import models

            query_filter = models.Filter(must=[
                models.FieldCondition(
                    key="agent_id", match=models.MatchValue(value=agent_id)),
                models.IsEmptyCondition(
                    is_empty=models.PayloadField(key="source")),
            ])
            result = self._client.count(
                collection_name=self.settings.collection,
                count_filter=query_filter,
                exact=True,
            )
            return int(result.count)

    def _remove_matching(self, query_filter: Any) -> int:
        with self._lock:
            if not self.path.exists() or not self._collection_exists():
                return 0
            from qdrant_client import models

            result = self._client.count(
                collection_name=self.settings.collection,
                count_filter=query_filter,
                exact=True,
            )
            matched = int(result.count)
            if matched == 0:
                return 0
            self._client.delete(
                collection_name=self.settings.collection,
                points_selector=models.FilterSelector(filter=query_filter),
                wait=True,
            )
            return matched

    @staticmethod
    def _agent_filter(agent_id: str) -> Any:
        from qdrant_client import models

        return models.Filter(must=[models.FieldCondition(
            key="agent_id", match=models.MatchValue(value=agent_id))])

    @staticmethod
    def _source_filter(agent_id: str, source: str) -> Any:
        from qdrant_client import models

        return models.Filter(must=[
            models.FieldCondition(
                key="agent_id", match=models.MatchValue(value=agent_id)),
            models.FieldCondition(
                key="source", match=models.MatchValue(value=source)),
        ])

    @staticmethod
    def _chunk_filter(agent_id: str, chunk_id: str) -> Any:
        from qdrant_client import models

        return models.Filter(must=[
            models.FieldCondition(
                key="agent_id", match=models.MatchValue(value=agent_id)),
            models.FieldCondition(
                key="chunk_id", match=models.MatchValue(value=chunk_id)),
        ])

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


#: The process-wide open-store cache: one entry per embedded directory.
#: Qdrant local is single-writer, so every caller must share this instance;
#: opening a second client on the same path is what produced the
#: "storage folder is already accessed by another instance" failures.
_STORE_CACHE: Dict[str, PersonaMemoryStore] = {}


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


def memory_count_hint(user_id: str, agent_id: str) -> Optional[int]:
    """Count points without opening Qdrant or taking its directory lock.

    The roster picker calls this for every library agent.  Opening each
    embedded Qdrant store for a count locks hundreds of directories and made
    the options endpoint effectively hang.  Local Qdrant persists points in
    ``collection/*/storage.sqlite``; a read-only SQLite count is fast and
    does not interfere with a live store.  Returns ``None`` when a store is
    present but cannot be read, so the UI can say "unknown" instead of zero.
    """
    path = agent_store_path(user_id, agent_id)
    if not path.exists():
        return 0
    databases = sorted(path.glob("collection/*/storage.sqlite"))
    if not databases:
        return None
    total = 0
    import sqlite3

    for database in databases:
        try:
            with sqlite3.connect(
                    f"file:{database}?mode=ro", uri=True, timeout=1.0) as conn:
                row = conn.execute("select count(*) from points").fetchone()
        except (OSError, sqlite3.Error):
            return None
        total += int(row[0]) if row else 0
    return total


def agent_has_memory(user_id: str, agent_id: str) -> bool:
    """True when ``agent_id`` has at least one archived record.

    Ingestion writes a stance archive after the store commit, so a non-empty
    archive is a filesystem-only readiness marker. Stores created by a
    migration without one fall back to a count, which opens the store only in
    that case: a roster scan must never lock every persona's archive.
    """
    agent_id = validate_agent_id(agent_id)
    stance_dir = agent_stances_path(user_id, agent_id)
    if stance_dir.is_dir():
        for path in stance_dir.glob("*.json"):
            try:
                if path.is_file() and path.stat().st_size > 2:
                    return True
            except OSError:
                continue
    path = agent_store_path(user_id, agent_id)
    if not path.exists():
        return False
    return get_store(path).count(agent_id=agent_id) > 0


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
    """Process-wide store per resolved path (Qdrant local is single-writer).

    The registry lock guards only the cache lookup and insertion; the store's
    own per-path ``RLock`` covers every operation against the client.  Two
    concurrent first calls therefore get the same object, not two clients.
    """
    key = _store_key(path)
    with _REGISTRY_LOCK:
        store = _STORE_CACHE.get(key)
        if store is None:
            store = PersonaMemoryStore(key)
            _STORE_CACHE[key] = store
        return store


def reset_stores() -> None:
    """Close and forget every cached store (tests, reconfiguration).

    Closing happens under the registry lock so a concurrent ``get_store``
    cannot insert a fresh client for the same directory between the cache
    clear and the close (which would be a second writer in this process).
    Reset is an operator/test action, not a hot path.
    """
    with _REGISTRY_LOCK:
        stores = list(_STORE_CACHE.values())
        _STORE_CACHE.clear()
        for store in stores:
            store.close()
        _STORE_LOCKS.clear()
