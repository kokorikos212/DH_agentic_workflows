"""Serialize one retrieval decision as a trace.

A trace is the durable, UI-ready record of what an agent searched, what the
gate decided, and the full stored text of every candidate. It is a snapshot:
re-ingesting a record later never rewrites an old log or report.

The cap here is ``trace_max_chunk_chars`` (4000 by default), deliberately
larger than the prompt's ``max_chunk_chars``: a popover shows the stored
record, not the truncated prompt excerpt.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from .schemas import RetrievalContext
from .settings import RagSettings


def trace_for(context: RetrievalContext, *, via: str, query: str = "",
              token_capital: Optional[int] = None,
              settings: Optional[RagSettings] = None) -> Dict[str, Any]:
    """Return the exact trace object chat, logs and reports embed."""
    settings = settings or RagSettings.from_env()
    cap = settings.trace_max_chunk_chars
    return {
        "via": via,
        "query": query or context.query,
        "effective_query": context.effective_query or context.query,
        "query_inherited": context.query_inherited,
        "query_coref_applied": context.query_coref_applied,
        "topic_anchor": context.topic_anchor,
        "retrieval_query": context.retrieval_query,
        "used": context.used,
        "reranked": context.reranked,
        "rerank_reason": context.rerank_reason,
        "reason": context.reason,
        "memory_count": context.memory_count,
        "elapsed_ms": context.elapsed_ms,
        "token_capital": token_capital,
        "error": context.error,
        "chunks": [
            {
                "chunk_id": chunk.chunk_id,
                "topic": chunk.topic,
                "stance": chunk.stance,
                "text": chunk.text[:cap],
                "score": chunk.score,
                "metadata": dict(chunk.metadata),
            }
            for chunk in context.chunks
        ],
    }
