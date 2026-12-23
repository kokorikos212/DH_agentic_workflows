"""Speaker-scoped search over the existing Talos Qdrant RAG client.

The client is a thin wrapper: speaker aliases/keys/corpus speaker ids resolve
through :mod:`..config.settings` (``leaders.yaml``) to the politician's
per-agent Qdrant store, and the existing ``PersonaMemoryStore.search`` /
``list_chunks`` methods do the retrieval.  Tests inject a fake store through
``store_factory``; no Qdrant or embedding model is touched in tests.
"""

from __future__ import annotations

import datetime as dt
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

from ..config.settings import (
    LeaderProfile,
    Settings,
    fold_text,
    load_leaders,
    resolve_leader,
)
from ..schemas.rag_chunk import SpeechChunk


class RagSearchError(RuntimeError):
    """The RAG search layer could not return a usable speech chunk."""


def _get_field(raw: Any, key: str, default: Any = None) -> Any:
    if isinstance(raw, Mapping):
        return raw.get(key, default)
    return getattr(raw, key, default)


def _collapse(value: Any) -> str:
    return " ".join(str(value if value is not None else "").split())


def _metadata(raw: Any) -> Mapping[str, Any]:
    metadata = _get_field(raw, "metadata", None)
    return metadata if isinstance(metadata, Mapping) else {}


def _raw_topic(raw: Any) -> str:
    metadata = _metadata(raw)
    return _collapse(metadata.get("topic") or _get_field(raw, "topic", ""))


class RagSearchClient:
    """Search one politician's speech chunks in the embedded Qdrant store."""

    def __init__(
        self,
        *,
        user_id: Optional[str] = None,
        settings: Optional[Settings] = None,
        leaders: Optional[Mapping[str, LeaderProfile]] = None,
        leaders_path: Optional[Any] = None,
        store_factory: Optional[Callable[[str], Any]] = None,
    ) -> None:
        self.settings = settings or Settings.from_env()
        resolved_user = _collapse(
            user_id if user_id is not None else self.settings.default_user_id)
        if not resolved_user:
            raise ValueError("user_id must not be blank")
        self.user_id = resolved_user
        if leaders is not None:
            self.leaders: Dict[str, LeaderProfile] = dict(leaders)
        else:
            self.leaders = load_leaders(leaders_path or self.settings.leaders_path)
        self._store_factory = store_factory
        self._stores: Dict[str, Any] = {}

    # ── speaker resolution ───────────────────────────────────────────────

    def resolve_speaker(self, speaker_id: str) -> Optional[LeaderProfile]:
        return resolve_leader(speaker_id, self.leaders)

    # ── store plumbing ──────────────────────────────────────────────────

    def _default_store(self, agent_id: str) -> Any:
        from .. import ensure_talos_src

        ensure_talos_src()
        from talos_src import paths

        paths.bind_engine_paths()
        if self.settings.rag_root is not None:
            from talos_src.core.rag.settings import RagSettings
            from talos_src.core.rag.vector_store import PersonaMemoryStore

            path = (self.settings.rag_root.expanduser()
                    / agent_id / "rag" / "qdrant")
            return PersonaMemoryStore(
                path, settings=RagSettings.from_env())
        from talos_src.core.rag.vector_store import (
            agent_store_path,
            get_store,
        )

        return get_store(agent_store_path(self.user_id, agent_id))

    def _store_for(self, agent_id: str) -> Any:
        if self._store_factory is not None:
            if callable(self._store_factory):
                return self._store_factory(agent_id)
            return self._store_factory
        store = self._stores.get(agent_id)
        if store is None:
            store = self._default_store(agent_id)
            self._stores[agent_id] = store
        return store

    # ── conversion ──────────────────────────────────────────────────────

    @staticmethod
    def _default_speaker_id(
        leader: Optional[LeaderProfile],
        exact_speaker: Optional[str],
        requested_speaker_id: str,
    ) -> str:
        if exact_speaker:
            return exact_speaker
        if leader is not None:
            if leader.speaker_ids:
                return leader.speaker_ids[0]
            return leader.key
        return requested_speaker_id

    @classmethod
    def _to_speech_chunk(
        cls,
        raw: Any,
        *,
        requested_speaker_id: str,
        leader: Optional[LeaderProfile],
        exact_speaker: Optional[str],
    ) -> SpeechChunk:
        metadata = _metadata(raw)
        chunk_id = _collapse(
            _get_field(raw, "chunk_id")
            or metadata.get("chunk_id")
            or _get_field(raw, "id"))
        metadata_speaker_id = _collapse(
            metadata.get("speaker_id") or _get_field(raw, "speaker_id"))
        speaker_id = metadata_speaker_id or cls._default_speaker_id(
            leader, exact_speaker, requested_speaker_id)
        speaker_name = _collapse(
            metadata.get("speaker_name")
            or metadata.get("display_name")
            or _get_field(raw, "speaker_name")
            or (leader.display_name if leader is not None else ""))
        session_id = _collapse(
            metadata.get("session_id")
            or metadata.get("sitting_id")
            or metadata.get("speech_id")
            or metadata.get("doc_id"))
        date_value = (
            metadata.get("session_date")
            or metadata.get("sitting_date")
            or metadata.get("date")
            or "")
        if isinstance(date_value, dt.datetime):
            date_text = date_value.date().isoformat()
        elif isinstance(date_value, dt.date):
            date_text = date_value.isoformat()
        else:
            date_text = _collapse(date_value)
        topic = _collapse(
            metadata.get("topic")
            or _get_field(raw, "topic")
            or metadata.get("session_title"))
        text = _get_field(raw, "text")
        if text is None:
            text = metadata.get("text", "")
        score = _get_field(raw, "score", 0.0)
        try:
            score_value = float(score if score is not None else 0.0)
        except (TypeError, ValueError):
            score_value = 0.0
        return SpeechChunk(
            chunk_id=chunk_id,
            speaker_id=speaker_id,
            speaker_name=speaker_name,
            text=str(text or ""),
            session_id=session_id,
            date=date_text,
            topic=topic,
            score=score_value,
        )

    # ── public search API ───────────────────────────────────────────────

    def search_speaker(
        self,
        speaker_id: str,
        *,
        query: str = "",
        topic: str = "",
        keyword: str = "",
        top_k: Optional[int] = None,
    ) -> List[SpeechChunk]:
        """Return up to ``top_k`` chunks for one politician.

        ``speaker_id`` may be a leaders.yaml key/alias, a RAG ``agent_id`` or
        an exact corpus ``speaker_id`` (for example ``grpar-...``/``ep-...``).
        ``query`` runs the existing semantic Qdrant search; ``keyword`` also
        filters results lexically (accent/case-insensitively) and becomes the
        semantic query when ``query`` is empty.  With neither query nor
        keyword, the store listing is filtered by ``topic``.
        """

        requested = _collapse(speaker_id)
        if not requested:
            raise ValueError("speaker_id must not be blank")
        limit = self.settings.rag_top_k if top_k is None else int(top_k)
        if not 1 <= limit <= 50:
            raise ValueError("top_k must be between 1 and 50")

        leader = self.resolve_speaker(requested)
        agent_id = leader.agent_id if leader is not None else requested
        exact_speaker: Optional[str] = None
        if leader is not None:
            folded_requested = fold_text(requested)
            for candidate in leader.speaker_ids:
                if fold_text(candidate) == folded_requested:
                    exact_speaker = candidate
                    break

        query_text = _collapse(query)
        keyword_text = _collapse(keyword)
        topic_text = _collapse(topic)

        store = self._store_for(agent_id)
        raw_chunks: List[Any]
        if query_text or keyword_text:
            search_query = query_text or keyword_text
            fetch_k = limit
            if keyword_text:
                fetch_k = min(max(limit * 4, 20), 100)
            raw_chunks = list(store.search(
                search_query,
                agent_id=agent_id,
                top_k=fetch_k,
                topic=topic_text,
            ))
        else:
            raw_chunks = list(store.list_chunks(agent_id))
            if topic_text:
                topic_folded = fold_text(topic_text)
                raw_chunks = [
                    chunk for chunk in raw_chunks
                    if topic_folded in fold_text(_raw_topic(chunk))
                ]

        had_metadata_speaker = any(
            bool(_collapse(_metadata(chunk).get("speaker_id")))
            for chunk in raw_chunks
        )
        chunks: List[SpeechChunk] = []
        for raw in raw_chunks:
            speech = self._to_speech_chunk(
                raw,
                requested_speaker_id=requested,
                leader=leader,
                exact_speaker=exact_speaker,
            )
            if exact_speaker is not None and had_metadata_speaker:
                if fold_text(speech.speaker_id) != fold_text(exact_speaker):
                    continue
            if keyword_text:
                needle = fold_text(keyword_text)
                haystack = " ".join((
                    fold_text(speech.text),
                    fold_text(speech.topic),
                    fold_text(speech.speaker_name),
                ))
                if needle not in haystack:
                    continue
            chunks.append(speech)
        return chunks[:limit]

    search = search_speaker


def search_speaker(speaker_id: str, **kwargs: Any) -> List[SpeechChunk]:
    """Convenience one-shot wrapper around :class:`RagSearchClient`."""

    return RagSearchClient().search_speaker(speaker_id, **kwargs)


__all__ = [
    "RagSearchClient",
    "RagSearchError",
    "search_speaker",
]
