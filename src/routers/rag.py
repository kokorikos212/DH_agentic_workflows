"""HTTP surface for the persona-memory retrieval path.

The Studio UI reaches persona memory through the agent turn, but the MCP
operator server and external research scripts also need a read-only query.
When the Studio process holds the embedded Qdrant directories, those other
processes cannot open them directly; this endpoint is the loopback route they
use instead.  The handler is deliberately thin: validation, one call into
``search_memory``, and a JSON body.
"""

from __future__ import annotations

from typing import Any, Dict

from fastapi import APIRouter, Body, Depends, HTTPException

from ..core.access import current_user

router = APIRouter()


def _required_text(payload: Dict[str, Any], key: str) -> str:
    value = payload.get(key)
    text = str(value or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail=f"{key} must not be blank")
    return text


def _bounded_int(payload: Dict[str, Any], key: str, default: int,
                 minimum: int, maximum: int) -> int:
    raw = payload.get(key, default)
    try:
        value = int(raw)
    except (TypeError, ValueError):
        raise HTTPException(
            status_code=400, detail=f"{key} must be an integer")
    if not minimum <= value <= maximum:
        raise HTTPException(
            status_code=400,
            detail=f"{key} must be between {minimum} and {maximum}")
    return value


@router.post("/api/rag/search")
def api_rag_search(payload: Dict[str, Any] = Body(...),
                   session_user: str = Depends(current_user)):
    """Search one persona's stored positions, never crossing ``agent_id``.

    Body: ``user_id``, ``agent_id``, ``query``, optional ``top_k`` (1-10),
    ``topic``, ``political_party`` and ``sitting_date``.  The response is the
    serialized ``RetrievalContext`` (``chunks``, ``used``, ``reranked``,
    ``reason``, ``memory_count`` and timing).

    A store held open by another process is a 503 with an actionable message;
    the MCP server treats that as "route through the Studio" (which is where
    the request already is) and other callers can retry after the holder
    exits.
    """
    from ..core.rag.service import search_memory
    from ..core.rag.vector_store import StoreLockedError

    user_id = session_user
    agent_id = _required_text(payload, "agent_id")
    query = _required_text(payload, "query")
    top_k = _bounded_int(payload, "top_k", 4, 1, 10)
    try:
        context = search_memory(
            user_id=user_id,
            agent_id=agent_id,
            query=query,
            top_k=top_k,
            topic=str(payload.get("topic") or "").strip(),
            political_party=str(payload.get("political_party") or "").strip(),
            sitting_date=str(payload.get("sitting_date") or "").strip(),
        )
    except StoreLockedError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"ok": True, **context.model_dump()}
