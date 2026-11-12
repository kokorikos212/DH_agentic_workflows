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
from typing import Any, Dict, List, Optional

from .schemas import RetrievalContext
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


def search_memory(*, user_id: str, agent_id: str,
                  query: str, top_k: int = 4, topic: str = "",
                  political_party: str = "", sitting_date: str = "",
                  settings: Optional[RagSettings] = None) -> RetrievalContext:
    """Raw retrieval for the ``search_persona_memory`` tool.

    Unlike ``consult`` this applies no relevance floor and no token gate:
    an explicit tool call gets what exists for that agent. Errors propagate
    so the tool can report them. ``memory_count`` is left ``None``: a tool
    call returns its own ``count`` and never pretends to have counted.
    """
    settings = settings or RagSettings.from_env()
    started = time.perf_counter()
    store = get_store(agent_store_path(user_id, agent_id))
    chunks = store.search(query, agent_id=agent_id, top_k=top_k,
                          topic=topic, political_party=political_party,
                          sitting_date=sitting_date)
    return RetrievalContext(
        agent_id=agent_id,
        query=query,
        chunks=chunks,
        used=bool(chunks),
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
                 memory_count: Optional[int] = None) -> RetrievalContext:
        return RetrievalContext(
            agent_id=agent_id or "",
            query=query or "",
            chunks=chunks or [],
            used=used,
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
        chunks = store.search(query, agent_id=agent_id,
                              top_k=settings.top_k)
        if not chunks:
            return decision(False, REASON_NO_RELEVANT_MEMORY,
                            memory_count=count)
        if max(chunk.score for chunk in chunks) < settings.min_score:
            return decision(False, REASON_LOW_RELEVANCE, chunks=chunks,
                            memory_count=count)
        return decision(True, REASON_RETRIEVED, chunks=chunks,
                        memory_count=count)
    except Exception as exc:  # noqa: BLE001 — a turn must not die on memory
        logger.warning("[rag] retrieval failed for agent=%s path=%s: %s",
                       agent_id, path, exc)
        return decision(False, REASON_ERROR,
                        error=f"rag retrieval failed: {exc}",
                        memory_count=count)
