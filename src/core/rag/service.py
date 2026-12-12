"""The System-2 gate: decide whether a turn consults persona memory.

``consult`` is deliberately synchronous, cheap and failure-tolerant. The
gate order keeps the expensive step (embedding the query) at the end:

1. settings disabled            → ``disabled``
2. blank agent or query         → ``no-query``
3. flow-control command with no
   substantive query to inherit → ``flow-control-skip`` (no store opened)
4. the agent has no chunks      → ``no-memory``   (count only; no model load)
5. too little token capital     → ``low-token-capital``
6. nothing retrieved            → ``no-relevant-memory``
7. best score below the floor   → ``low-relevance``
8. otherwise                    → ``retrieved``

A flow-control command (``continue``, ``elaborate``, ``συνέχισε``…) is not
a topic: embedding it retrieves procedural noise.  When history holds an
earlier substantive user question (or the caller supplies a scenario
``topic``), that question is inherited and the trace says so; otherwise the
turn skips retrieval entirely.

Any exception becomes ``reason="error"`` with the message in ``error``: a
persona turn must answer even when its memory is unreadable.
"""

from __future__ import annotations

import logging
import os
import re
import threading
import time
import unicodedata
from typing import Any, List, Optional, Sequence, Tuple

from .reranker import RerankerUnavailable, rerank_scores
from .schemas import RetrievalContext, RetrievedChunk
from .settings import (
    REASON_DISABLED,
    REASON_ERROR,
    REASON_FLOW_CONTROL_SKIP,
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
from .query import distill_policy_query

logger = logging.getLogger("talos.rag")

#: Conversational steering, not a topic.  Embedding one of these retrieves
#: procedural noise that happens to sit near it in the vector space.
FLOW_CONTROL_COMMANDS = frozenset({
    # English
    "continue", "elaborate", "go on", "proceed", "more", "keep going",
    "expand", "next", "go ahead", "tell me more",
    # Greek
    "συνέχισε", "συνεχίστε", "ανέπτυξε", "ανέπτυξέ το", "ανάπτυξε",
    "ανάπτυξέ το", "προχώρα", "προχωρήστε", "παρακάτω", "περισσότερα",
})

#: Polite/conversational words that may accompany a command ("continue
#: please", "συνέχισε παρακαλώ") without making it a topic.
_FLOW_CONTROL_FILLERS = frozenset({
    "please", "ok", "okay", "yes", "yeah", "and", "then", "so", "now",
    "παρακαλώ", "εντάξει", "ναι", "λοιπόν", "και", "μετά", "τώρα",
})

#: A short prompt is flow control only when every token is filler, so a
#: terse but substantive question ("πανεπιστήμια;", "the budget?") still
#: searches.
_FLOW_CONTROL_MAX_FILLER_TOKENS = 3

_PUNCTUATION_RE = re.compile(r"[^\w\s]+", re.UNICODE)


def _normalize_command(text: str) -> str:
    """Case-, accent- and punctuation-insensitive form of *text*."""
    value = unicodedata.normalize("NFD", str(text or ""))
    value = "".join(char for char in value
                    if not unicodedata.combining(char))
    value = value.casefold().replace("ς", "σ")
    value = _PUNCTUATION_RE.sub(" ", value)
    return re.sub(r"\s+", " ", value).strip()


_COMMANDS_NORMALIZED = frozenset(
    _normalize_command(command) for command in FLOW_CONTROL_COMMANDS)
_COMMAND_WORDS = frozenset(
    word for command in _COMMANDS_NORMALIZED for word in command.split())
_FILLERS_NORMALIZED = frozenset(
    _normalize_command(word) for word in _FLOW_CONTROL_FILLERS
) | _COMMAND_WORDS


def is_flow_control_command(text: str) -> bool:
    """True when *text* steers the conversation instead of naming a topic.

    Exact commands match after lowercasing, accent folding and stripping
    punctuation, so ``"Continue."`` and ``"Συνέχισε!"`` both qualify.  A
    very short prompt made only of conversational fillers (``"go on
    please"``) is treated the same way; a terse substantive question is
    not, because at least one token is not a filler.
    """
    normalized = _normalize_command(text)
    if not normalized:
        return False
    if normalized in _COMMANDS_NORMALIZED:
        return True
    tokens = normalized.split()
    return (0 < len(tokens) <= _FLOW_CONTROL_MAX_FILLER_TOKENS
            and all(token in _FILLERS_NORMALIZED for token in tokens))


def substantive_query_from_history(history: Optional[Sequence[Any]]) -> str:
    """The last user turn that names a topic, skipping flow-control turns.

    History items may be chat-completion dicts or objects carrying ``role``
    and ``content``.  Only ``user`` turns count: an assistant's previous
    answer is not the question a continuation is continuing.
    """
    for item in reversed(list(history or ())):
        if isinstance(item, dict):
            role = item.get("role")
            content = item.get("content")
        else:
            role = getattr(item, "role", None)
            content = getattr(item, "content", "")
        if role != "user" or not isinstance(content, str):
            continue
        text = content.strip()
        if text and not is_flow_control_command(text):
            return text
    return ""


def _persist_retrieval(context: RetrievalContext, *, user_id: str,
                       source: str) -> None:
    """Write one compact RAG row without ever failing the turn."""
    try:
        from ..telemetry import log_rag_nlp

        chunks = list(context.chunks or [])
        log_rag_nlp("persona_memory_retrieval", {
            "source": source,
            "user_id": user_id,
            "agent_id": context.agent_id,
            "query": (context.query or "")[:200],
            "effective_query": (
                context.effective_query or context.query or "")[:200],
            "query_inherited": bool(context.query_inherited),
            "retrieval_query": (context.retrieval_query or "")[:200],
            "used": bool(context.used),
            "reason": context.reason,
            "reranked": bool(context.reranked),
            "memory_count": context.memory_count,
            "chunk_count": len(chunks),
            "chunk_ids": [str(getattr(chunk, "chunk_id", ""))
                          for chunk in chunks[:20]],
            "scores": [round(float(getattr(chunk, "score", 0.0)), 4)
                       for chunk in chunks[:20]],
            "elapsed_ms": context.elapsed_ms,
            "error": context.error,
        })
    except Exception:  # noqa: BLE001 — logging must not break retrieval
        logger.debug("could not persist RAG telemetry", exc_info=True)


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


_SEARCH_GATE_LOCK = threading.Lock()
_SEARCH_GATE: Optional[threading.BoundedSemaphore] = None
_DEFAULT_MAX_CONCURRENT_SEARCHES = 4


def _max_concurrent_searches() -> int:
    raw = os.environ.get("TALOS_RAG_MAX_CONCURRENCY", "")
    try:
        value = int(raw) if str(raw).strip() else _DEFAULT_MAX_CONCURRENT_SEARCHES
    except ValueError:
        value = _DEFAULT_MAX_CONCURRENT_SEARCHES
    return max(1, min(32, value))


def _search_gate() -> threading.BoundedSemaphore:
    """A process-wide cap on simultaneous embedding/reranking searches.

    Four concurrent researchers each running an embedding and a cross-encoder
    is the point where CPU context switching costs more than the parallelism
    buys.  Extra requests queue on the semaphore (their HTTP workers wait)
    instead of starting a fifth full-width inference.  The limit is read once,
    at first use, so a running process has a stable budget.
    """
    global _SEARCH_GATE
    with _SEARCH_GATE_LOCK:
        if _SEARCH_GATE is None:
            _SEARCH_GATE = threading.BoundedSemaphore(
                _max_concurrent_searches())
        return _SEARCH_GATE


def _retrieve_chunks(
    *, store: Any, agent_id: str, query: str, top_k: int,
    topic: str = "", political_party: str = "", sitting_date: str = "",
    settings: RagSettings,
) -> Tuple[List[RetrievedChunk], bool, float]:
    """Retrieve under the process-wide concurrency gate."""
    with _search_gate():
        return _retrieve_chunks_unlocked(
            store=store, agent_id=agent_id, query=query, top_k=top_k,
            topic=topic, political_party=political_party,
            sitting_date=sitting_date, settings=settings)


def _retrieve_chunks_unlocked(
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
    retrieval_query = (distill_policy_query(query)
                       if settings.query_distillation else query)
    chunks, reranked, _best = _retrieve_chunks(
        store=store, agent_id=agent_id, query=retrieval_query or query,
        top_k=top_k, topic=topic, political_party=political_party,
        sitting_date=sitting_date, settings=settings)
    context = RetrievalContext(
        agent_id=agent_id,
        query=query,
        retrieval_query=retrieval_query,
        chunks=chunks,
        used=bool(chunks),
        reranked=reranked,
        reason=REASON_RETRIEVED if chunks else REASON_NO_RELEVANT_MEMORY,
        elapsed_ms=_elapsed_ms(started),
    )
    _persist_retrieval(context, user_id=user_id, source="search_memory")
    return context


def consult(*, user_id: str, agent_id: str, query: str,
            token_capital: Optional[int] = None,
            settings: Optional[RagSettings] = None,
            history: Optional[Sequence[Any]] = None,
            topic: str = "") -> RetrievalContext:
    """Run the gate; never raises. See the module docstring for the order.

    ``history`` and ``topic`` let a flow-control query (``continue``,
    ``συνέχισε``…) inherit the last substantive question instead of being
    embedded as a search term.  Without them such a turn is skipped with
    ``reason="flow-control-skip"`` before any store is opened.
    """
    settings = settings or RagSettings.from_env()
    started = time.perf_counter()
    raw_query = query or ""
    effective_query = raw_query
    query_inherited = False
    retrieval_query = ""

    def decision(used: bool, reason: str,
                 chunks: Optional[List[Any]] = None,
                 error: str = "",
                 memory_count: Optional[int] = None,
                 reranked: bool = False) -> RetrievalContext:
        context = RetrievalContext(
            agent_id=agent_id or "",
            query=raw_query,
            effective_query=effective_query,
            query_inherited=query_inherited,
            retrieval_query=retrieval_query or "",
            chunks=chunks or [],
            used=used,
            reranked=reranked,
            reason=reason,
            memory_count=memory_count,
            elapsed_ms=_elapsed_ms(started),
            error=error,
        )
        _persist_retrieval(context, user_id=user_id, source="consult")
        return context

    if not settings.enabled:
        return decision(False, REASON_DISABLED)
    if not (agent_id or "").strip() or not raw_query.strip():
        return decision(False, REASON_NO_QUERY)

    # A steering word is not a topic.  Inherit the previous substantive
    # question (or the scenario topic) when one exists; otherwise return
    # before opening the store or loading an embedding, so no noise chunk
    # can leak into the prompt.
    if is_flow_control_command(raw_query):
        inherited_query = (substantive_query_from_history(history)
                           or str(topic or "").strip())
        if not inherited_query:
            return decision(False, REASON_FLOW_CONTROL_SKIP)
        effective_query = inherited_query
        query_inherited = True

    retrieval_query = (distill_policy_query(effective_query)
                       if settings.query_distillation else effective_query)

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
            store=store, agent_id=agent_id,
            query=retrieval_query or effective_query,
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
