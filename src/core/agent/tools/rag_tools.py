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
                project_id=project,
                agent_id=kwargs["agent_id"],
                query=kwargs["query"],
                top_k=kwargs.get("top_k", 4),
                topic=kwargs.get("topic", ""),
                political_party=kwargs.get("political_party", ""),
                sitting_date=kwargs.get("sitting_date", ""),
            )
        except Exception as exc:  # noqa: BLE001 — reported to the model
            return json.dumps({"ok": False, "error": str(exc)})
        return json.dumps({
            "ok": True,
            "agent_id": context.agent_id,
            "count": len(context.chunks),
            "chunks": [chunk.model_dump() for chunk in context.chunks],
        })
