"""The System-2 gate: decide whether a turn consults persona memory.

``consult`` is deliberately synchronous, cheap and failure-tolerant. The
gate order keeps the expensive step (embedding the query) at the end:

1. settings disabled            → ``disabled``
2. blank agent or query         → ``no-query``
3. the agent has no chunks      → ``no-memory``   (count only; no model load)
4. too little token capital     → ``low-token-capital``
5. nothing retrieved            → ``no-relevant-memory``
6. best score below the floor   → ``low-relevance``
7. otherwise                    → ``retrieved``

Any exception becomes ``reason="error"`` with the message in ``error``: a
persona turn must answer even when its memory is unreadable.
"""

from __future__ import annotations

import logging
import time
from typing import Any, List, Optional, Tuple

from .reranker import RerankerUnavailable, rerank_scores
from .schemas import RetrievalContext, RetrievedChunk
from .settings import (
    REASON_DISABLED,
    REASON_ERROR,
    REASON_LOW_RELEVANCE,
    REASON_LOW_TOKEN_CAPITAL,
    REASON_NO_MEMORY,
    REASON_NO_QUERY,
    REASON_NO_RELEVANT_MEMORY,
    REASON_RETRIEVED,
    RagSettings,
)
from .vector_store import (
    PersonaMemoryStore,
    agent_store_path,
    get_store,
    reset_stores,
)

logger = logging.getLogger("talos.rag")


def remaining_token_capital(*, system_prompt: str, message: str,
                            history: Optional[List[Any]],
                            settings: RagSettings,
                            reserve_chars: int = 0) -> int:
    """Rough token budget left after prompt, history and the new message.

    Four characters per token is the usual English approximation; the gate
    only needs a floor, not a tokenizer. ``reserve_chars`` is held back for
    the memory status block the caller is about to append.
    """
    chars = len(system_prompt or "") + len(message or "")
    for item in history or ():
        content = (item.get("content") if isinstance(item, dict)
                   else getattr(item, "content", ""))
        if isinstance(content, str):
            chars += len(content)
    chars += max(0, reserve_chars)
    return max(0, settings.token_capital - chars // 4)


def _elapsed_ms(started: float) -> int:
    return int((time.perf_counter() - started) * 1000)


def _retrieve_chunks(
    *, store: Any, agent_id: str, query: str, top_k: int,
    topic: str = "", political_party: str = "", sitting_date: str = "",
    settings: RagSettings,
) -> Tuple[List[RetrievedChunk], bool, float]:
    """Search, optionally rerank, and return ``(chunks, reranked, best)``.

    ``best`` is the highest calibrated embedding score among everything the
    search fetched, so the gate can decide relevance even when the
    cross-encoder's final slice happens to contain only lower-cosine hits.

    With reranking on, the embedding search is widened to
    ``max(top_k, rerank_candidate_k)``; the multilingual cross-encoder then
    rescores every candidate, the list is sorted by that relevance and
    sliced back to ``top_k``.  Each chunk keeps its embedding score in
    ``metadata["retrieval_score"]`` because the cross-encoder probability
    lives on a different scale: the gate's ``min_score`` floor stays on the
    cosine score.  A reranker that cannot load is a warning, not a failed
    turn: the embedding order is returned unchanged and ``reranked`` stays
    false, so a trace says exactly what happened.
    """
    limit = max(1, int(top_k))
    common = dict(agent_id=agent_id, topic=topic,
                  political_party=political_party, sitting_date=sitting_date)
    if not settings.rerank_enabled:
        chunks = store.search(query, top_k=limit, **common)
        best = max((chunk.score for chunk in chunks), default=0.0)
        return chunks, False, float(best)

    candidate_k = max(limit, int(settings.rerank_candidate_k))
    candidates = store.search(query, top_k=candidate_k, **common)
    if not candidates:
        return [], False, 0.0
    best = float(max(chunk.score for chunk in candidates))
    try:
        scores = rerank_scores(
            query, [chunk.text for chunk in candidates],
            model_name=settings.rerank_model)
    except RerankerUnavailable as exc:
        logger.warning("[rag] reranking unavailable for model=%s: %s",
                       settings.rerank_model, exc)
        return candidates[:limit], False, best
    if len(scores) != len(candidates):
        logger.warning("[rag] reranker returned %d scores for %d candidates; "
                       "keeping embedding order", len(scores), len(candidates))
        return candidates[:limit], False, best

    rescored = []
    for chunk, score in zip(candidates, scores):
        metadata = dict(chunk.metadata)
        # The cross-encoder probability is not on the cosine scale the
        # ``min_score`` floor was calibrated for (English->Greek pairs score
        # far lower), so keep the embedding score visible for the gate.
        metadata["retrieval_score"] = float(chunk.score)
        rescored.append(chunk.model_copy(
            update={"score": float(score), "metadata": metadata}))
    rescored.sort(key=lambda chunk: chunk.score, reverse=True)
    return rescored[:limit], True, best


def search_memory(*, user_id: str, agent_id: str,
                  query: str, top_k: int = 4, topic: str = "",
                  political_party: str = "", sitting_date: str = "",
                  settings: Optional[RagSettings] = None) -> RetrievalContext:
    """Raw retrieval for the ``search_persona_memory`` tool.

    Unlike ``consult`` this applies no relevance floor and no token gate:
    an explicit tool call gets what exists for that agent.  Reranking, when
    enabled, only changes the ordering, the reported ``score`` values
    (cross-encoder relevance in ``[0, 1]``) and adds
    ``metadata.retrieval_score``; the candidate list is still returned.
    Errors propagate so the tool can report them.
    ``memory_count`` is left ``None``: a tool call returns its own ``count``
    and never pretends to have counted.
    """
    settings = settings or RagSettings.from_env()
    started = time.perf_counter()
    store = get_store(agent_store_path(user_id, agent_id))
    chunks, reranked, _best = _retrieve_chunks(
        store=store, agent_id=agent_id, query=query, top_k=top_k,
        topic=topic, political_party=political_party,
        sitting_date=sitting_date, settings=settings)
    return RetrievalContext(
        agent_id=agent_id,
        query=query,
        chunks=chunks,
        used=bool(chunks),
        reranked=reranked,
        reason=REASON_RETRIEVED if chunks else REASON_NO_RELEVANT_MEMORY,
        elapsed_ms=_elapsed_ms(started),
    )


def consult(*, user_id: str, agent_id: str, query: str,
            token_capital: Optional[int] = None,
            settings: Optional[RagSettings] = None) -> RetrievalContext:
    """Run the gate; never raises. See the module docstring for the order."""
    settings = settings or RagSettings.from_env()
    started = time.perf_counter()

    def decision(used: bool, reason: str,
                 chunks: Optional[List[Any]] = None,
                 error: str = "",
                 memory_count: Optional[int] = None,
                 reranked: bool = False) -> RetrievalContext:
        return RetrievalContext(
            agent_id=agent_id or "",
            query=query or "",
            chunks=chunks or [],
            used=used,
            reranked=reranked,
            reason=reason,
            memory_count=memory_count,
            elapsed_ms=_elapsed_ms(started),
            error=error,
        )

    if not settings.enabled:
        return decision(False, REASON_DISABLED)
    if not (agent_id or "").strip() or not (query or "").strip():
        return decision(False, REASON_NO_QUERY)

    path = None
    count: Optional[int] = None
    try:
        path = agent_store_path(user_id, agent_id)
        store = get_store(path)
        # Count once, after opening the store and before the token gate, so
        # every decision from here on can say how much memory the agent has.
        count = store.count(agent_id=agent_id)
        if count == 0:
            return decision(False, REASON_NO_MEMORY, memory_count=0)
        if token_capital is not None and token_capital < settings.min_token_capital:
            return decision(False, REASON_LOW_TOKEN_CAPITAL,
                            memory_count=count)
        chunks, reranked, best = _retrieve_chunks(
            store=store, agent_id=agent_id, query=query,
            top_k=settings.top_k, settings=settings)
        if not chunks:
            return decision(False, REASON_NO_RELEVANT_MEMORY,
                            memory_count=count, reranked=reranked)
        # The floor stays on the embedding cosine, the signal it was tuned
        # for; reranking changes order but stores its probability separately.
        if best < settings.min_score:
            return decision(False, REASON_LOW_RELEVANCE, chunks=chunks,
                            memory_count=count, reranked=reranked)
        return decision(True, REASON_RETRIEVED, chunks=chunks,
                        memory_count=count, reranked=reranked)
    except Exception as exc:  # noqa: BLE001 — a turn must not die on memory
        logger.warning("[rag] retrieval failed for agent=%s path=%s: %s",
                       agent_id, path, exc)
        return decision(False, REASON_ERROR,
                        error=f"rag retrieval failed: {exc}",
                        memory_count=count)
