"""Agent-facing persona-memory retrieval (RAG, Phase A).

One tool, deliberately narrow: it searches a single persona's stored
positions and never crosses the ``agent_id`` boundary. The retrieval module
is imported inside ``run`` so registering the tool does not load torch,
LlamaIndex or Qdrant in the server process until a call actually arrives.
"""

from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel, Field

from ..base_tool import BaseAgentTool

#: The function name a bound chat agent sees. Unlike the registry tool it
#: carries no ``agent_id``: the caller's own archive is the only one reachable.
MEMORY_TOOL_NAME = "search_persona_memory"

_MEMORY_FIELDS = frozenset({"query", "top_k", "topic", "political_party",
                            "sitting_date"})


class MemoryToolError(ValueError):
    """A bound memory call that cannot be parsed or is out of bounds."""


class SearchPersonaMemoryArgs(BaseModel):
    query: str = Field(
        ..., min_length=1, max_length=2000,
        description="Argument, question or topic to match against the "
                    "persona's stored positions.")
    agent_id: str = Field(
        ..., min_length=1, max_length=200,
        description="Persona whose memory is searched; chunks never cross "
                    "this boundary.")
    top_k: int = Field(default=4, ge=1, le=10)
    topic: str = Field(
        default="",
        description="Optional topic filter, e.g. 'Tax Policy'.")
    political_party: str = Field(
        default="", description="Optional party filter.")
    sitting_date: str = Field(
        default="", description="Optional sitting-date filter (YYYY-MM-DD).")


def _compact_memory_result(context: Any, limit: int = 3800) -> str:
    """Serialize retrieval for the platform agent's 4,000-char tool cap.

    The full ``MemoryChunk`` dump carries a multi-kilobyte speech. Three
    chunks exceed the router's cap, which truncates the JSON mid-string and
    invites the model to invent the missing ids. Keep the evidence fields
    and a bounded text preview, and shed whole chunks rather than bytes when
    the result is still too large.
    """
    chunks = []
    for chunk in context.chunks:
        data = chunk.model_dump()
        data["text"] = str(data.get("text") or "")[:400]
        metadata = data.get("metadata") or {}
        data["metadata"] = {
            key: metadata.get(key)
            for key in ("chamber", "sitting_date", "party", "political_party",
                        "source", "source_url", "debate_title", "activity_id")
            if metadata.get(key) not in (None, "")
        }
        chunks.append(data)

    payload = {
        "ok": True,
        "agent_id": context.agent_id,
        "count": len(context.chunks),
        "chunks": chunks,
    }
    while len(json.dumps(payload, ensure_ascii=False,
                         separators=(",", ":"))) > limit and len(chunks) > 1:
        chunks.pop()
        payload["truncated"] = True
        payload["returned"] = len(chunks)
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


class SearchPersonaMemoryTool(BaseAgentTool):
    name = "search_persona_memory"
    description = (
        "Search one persona's stored debate positions in the local vector "
        "memory. Use it before contradicting, extending or fact-checking "
        "what a persona said in an earlier sitting. Returns matching chunks "
        "with topic, stance, provenance and similarity score; every result "
        "is filtered to the given agent_id."
    )
    args_schema = SearchPersonaMemoryArgs

    def run(self, user: str, project: str, **kwargs: Any) -> str:
        from ...rag.service import search_memory

        try:
            context = search_memory(
                user_id=user,
                agent_id=kwargs["agent_id"],
                query=kwargs["query"],
                top_k=kwargs.get("top_k", 4),
                topic=kwargs.get("topic", ""),
                political_party=kwargs.get("political_party", ""),
                sitting_date=kwargs.get("sitting_date", ""),
            )
        except Exception as exc:  # noqa: BLE001 — reported to the model
            return json.dumps({"ok": False, "error": str(exc)})
        return _compact_memory_result(context)


def build_bound_memory_tool() -> dict[str, Any]:
    """The function schema offered to an agent inside its own chat turn.

    The agent is already bound to its own archive, so the schema has no
    ``agent_id``: a model cannot search another persona even if it tries.
    """
    return {
        "type": "function",
        "function": {
            "name": MEMORY_TOOL_NAME,
            "description": (
                "Search your own stored archive of past positions, speeches "
                "and interventions. Use it when you are asked about your "
                "record or when a claim needs evidence. Returns matching "
                "records with their ids; cite those ids in square brackets."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "minLength": 1,
                        "maxLength": 2000,
                        "description": "The argument, question or topic to "
                                       "match against your stored record.",
                    },
                    "top_k": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 10,
                        "description": "How many records to return.",
                    },
                    "topic": {"type": "string",
                              "description": "Optional topic filter."},
                    "political_party": {
                        "type": "string",
                        "description": "Optional party filter."},
                    "sitting_date": {
                        "type": "string",
                        "description": "Optional sitting-date filter "
                                       "(YYYY-MM-DD)."},
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    }


def parse_memory_call(arguments: str) -> dict[str, Any]:
    """Validate one bound ``search_persona_memory`` argument string.

    Every failure is a :class:`MemoryToolError` that becomes an error tool
    result, so a malformed call never ends the turn. Unknown fields and a
    foreign ``agent_id`` are refused outright — the binding is not advisory.
    """
    try:
        payload = json.loads(arguments or "{}")
    except (TypeError, json.JSONDecodeError) as exc:
        raise MemoryToolError(
            f"The {MEMORY_TOOL_NAME} arguments were not valid JSON: {exc}"
        ) from exc
    if not isinstance(payload, dict):
        raise MemoryToolError(
            f"The {MEMORY_TOOL_NAME} arguments must be a JSON object.")

    unknown = sorted(set(payload) - _MEMORY_FIELDS)
    if unknown:
        raise MemoryToolError(
            f"Unknown {MEMORY_TOOL_NAME} field(s): {', '.join(unknown)}. "
            "The tool already searches your own archive; agent_id is not "
            "accepted.")

    query = payload.get("query")
    if not isinstance(query, str) or not query.strip():
        raise MemoryToolError("A non-empty 'query' is required.")
    query = query.strip()
    if len(query) > 2000:
        raise MemoryToolError("The query is too long; keep it under 2000 "
                              "characters.")

    top_k = payload.get("top_k", 4)
    if isinstance(top_k, bool) or not isinstance(top_k, int) \
            or not 1 <= top_k <= 10:
        raise MemoryToolError("'top_k' must be an integer between 1 and 10.")

    call: dict[str, Any] = {"query": query, "top_k": top_k}
    for field in ("topic", "political_party", "sitting_date"):
        value = payload.get(field, "")
        if value is None:
            value = ""
        if not isinstance(value, str):
            raise MemoryToolError(f"'{field}' must be a string.")
        call[field] = value.strip()
    return call
