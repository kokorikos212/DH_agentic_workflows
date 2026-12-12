"""Agent-facing parliamentary corpus search (the Screen-2 workbench engine).

Screen 2's Research Workbench retrieves full speeches from the local FTS
catalogue and, for persona scopes, the per-agent Qdrant memory.  It is more
detailed than a raw keyword lookup: concepts are expanded through the curated
Greek dictionary, every speech carries speaker/date/chamber/party provenance,
and ``mode`` selects an AND/OR concept intersection.

This tool exposes exactly that retrieval to Chat-Gini so a research question
("what has <politician> said about public debt?") can be answered from the
same ranked, filtered working set the analyst sees on screen.  The optional
NER/stylometry pass is deliberately left to ``inspect_speech_nlp``: the
returned ``speech_id`` values are its input, which keeps this result small
enough for the platform agent's 4,000-character tool cap.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Literal

from pydantic import BaseModel, Field

from ..base_tool import BaseAgentTool
from ..telemetry import emit_event

#: The router truncates every tool result at 4,000 chars; a truncated JSON
#: string invites the model to invent ids.  Keep a safety margin and shed
#: whole result rows instead of cutting bytes mid-string.
_RESULT_LIMIT = 3_700
_SNIPPET_CHARS = 280


def _compact_json(payload: Dict[str, Any], limit: int = _RESULT_LIMIT) -> str:
    """Serialize *payload*, shedding whole rows/fields until it fits."""

    def size() -> int:
        return len(json.dumps(payload, ensure_ascii=False,
                              separators=(",", ":")))

    results = payload.get("results")
    if isinstance(results, list):
        while size() > limit and len(results) > 1:
            results.pop()
            payload["truncated"] = True
            payload["returned"] = len(results)
        if size() > limit:
            for row in results:
                row["snippet"] = str(row.get("snippet") or "")[:120]
            while size() > limit and len(results) > 1:
                results.pop()
                payload["truncated"] = True
                payload["returned"] = len(results)
    if size() > limit and payload.get("matched_terms"):
        payload.pop("matched_terms", None)
        payload["truncated"] = True
    if size() > limit and payload.get("warnings"):
        payload["warnings"] = payload["warnings"][:2]
        payload["truncated"] = True
    if size() > limit:
        essential = {
            key: payload.get(key)
            for key in ("ok", "query", "scope", "speaker_filter", "agent_ids",
                        "count", "truncated", "error", "message", "hint")
            if key in payload
        }
        essential["results"] = []
        essential["truncated"] = True
        essential["message"] = (
            "The result set is too large for one tool result; narrow the "
            "speaker, date range or topic.")
        payload = essential
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def _error(message: str, **extra: Any) -> str:
    payload = {"ok": False, "error": str(message)}
    payload.update({key: value for key, value in extra.items()
                    if value not in (None, "", [], {})})
    return _compact_json(payload)


class SearchParliamentSpeechesInput(BaseModel):
    query: str = Field(
        default="",
        max_length=2000,
        description=(
            "Topic, argument, question or passage to search for, e.g. "
            "'public debt', 'education and inequality'. Separate concepts "
            "with commas or 'and'. Leave empty only with agent_ids to list a "
            "politician's most recent speeches (Screen-2 Agent scope)."),
    )
    agent_ids: List[str] = Field(
        default_factory=list,
        max_length=6,
        description=(
            "Optional politician/persona ids (the ids shown in the agent "
            "panels) whose stored memory is searched. Combine with a query "
            "for persona evidence, or leave the query empty to browse every "
            "recorded speech by those personas. In 'hybrid' scope the "
            "catalogue half stays corpus-wide; pass `speaker` as well to "
            "restrict a topic search to one politician."),
    )
    speaker: str = Field(
        default="",
        max_length=200,
        description=(
            "Optional catalogue speaker filter: an exact speaker id "
            "(e.g. 'grpar-…', 'ep-…') or a name fragment. Use this when the "
            "politician has no local persona id yet; matching is accent- and "
            "case-insensitive. This is the Screen-2 'Speaker id or name' "
            "filter."),
    )
    mode: Literal["all", "any"] = Field(
        default="any",
        description=(
            "Concept match mode: 'all' requires every concept in a speech; "
            "'any' is an OR search. Matches the Screen-2 Match control."),
    )
    scope: Literal["hybrid", "speech", "agent", "slice"] = Field(
        default="hybrid",
        description=(
            "Retrieval scope: 'hybrid' (FTS corpus plus agent memory), "
            "'speech' (corpus only), 'agent' (list a persona's speeches), "
            "'slice' (agent memory only). Defaults to 'agent' when the query "
            "is empty and agent_ids are supplied."),
    )
    date_from: str = Field(
        default="",
        description="Earliest sitting date, YYYY-MM-DD (inclusive).",
    )
    date_to: str = Field(
        default="",
        description="Latest sitting date, YYYY-MM-DD (inclusive).",
    )
    chamber: str = Field(
        default="",
        description=(
            "Optional chamber filter, e.g. 'Hellenic Parliament' or "
            "'European Parliament'."),
    )
    party: str = Field(
        default="",
        description=(
            "Optional party id filter, e.g. 'nd', 'syriza', 'pasok-kinal'."),
    )
    include_presiding: bool = Field(
        default=False,
        description=(
            "Include presiding/procedural turns. Off by default, matching "
            "the Screen-2 filter."),
    )
    limit: int = Field(
        default=10, ge=1, le=30,
        description="Maximum speeches to return (1-30).",
    )
    top_k: int = Field(
        default=6, ge=1, le=10,
        description=(
            "Maximum stored memory chunks retrieved per agent id when the "
            "scope includes persona memory (1-10)."),
    )


class SearchParliamentSpeechesTool(BaseAgentTool):
    name = "search_parliament_speeches"
    description = (
        "Search the local parliamentary corpus exactly like Screen 2's "
        "Research Workbench: concept-expanded full-text retrieval over full "
        "speeches, with speaker/date/chamber/party filters and all/any "
        "concept matching. Use `speaker` to restrict a topic search to one "
        "politician by name or id; use `agent_ids` for persona memory and "
        "for Agent scope (all recorded speeches by a persona). "
        "Returns ranked speech ids, speaker/party, sitting date, chamber, a "
        "matched snippet and source URL. Cite only what the result returns; "
        "pass the returned speech ids to inspect_speech_nlp when the user "
        "also asks for entities or stylometry. This searches the local "
        "catalogue and persona memory, not the live Hellenic Parliament "
        "archive (use parliament_search_* for that)."
    )
    args_schema = SearchParliamentSpeechesInput

    def run(self, user: str, project: str, query: str = "",
            agent_ids: List[str] | None = None, speaker: str = "",
            mode: Literal["all", "any"] = "any",
            scope: Literal["hybrid", "speech", "agent", "slice"] = "hybrid",
            date_from: str = "", date_to: str = "", chamber: str = "",
            party: str = "", include_presiding: bool = False,
            limit: int = 10, top_k: int = 6) -> str:
        text = str(query or "").strip()
        agents = [str(item).strip() for item in (agent_ids or [])
                  if str(item).strip()]
        speaker_value = str(speaker or "").strip()

        if not user:
            return _error(
                "Select a workspace (user) before searching the corpus.")
        if not text and not agents:
            return _error(
                "Provide a topic query, or agent_ids to browse a "
                "politician's speeches (Screen-2 Agent scope). If you only "
                "have a name, resolve the persona id with "
                "experiment_agent_search first, or pass a query plus the "
                "speaker name filter.")

        effective_scope = scope
        if not text:
            # A query is required for every scope except 'agent'; an
            # agent-only request is the Screen-2 "browse this persona" case.
            effective_scope = "agent"
        elif effective_scope == "agent" and not agents:
            return _error(
                "scope='agent' needs at least one agent_id; add a query and "
                "use scope='hybrid' for a topic search.")

        filters: Dict[str, Any] = {
            "date_from": str(date_from or "").strip(),
            "date_to": str(date_to or "").strip(),
            "speaker_id": speaker_value,
            "chamber": str(chamber or "").strip(),
            "party": str(party or "").strip(),
            "include_presiding": bool(include_presiding),
        }
        payload = {
            "user_id": user,
            "project_id": project or "default",
            "query": text,
            "scope": effective_scope,
            "mode": mode,
            "agent_ids": agents,
            "filters": filters,
            "limit": max(1, min(int(limit), 30)),
            "top_k": max(1, min(int(top_k), 10)),
            "analyze": False,
        }

        try:
            from ...parliament.workbench_service import (  # noqa: E402
                query_and_analyze,
            )

            result = query_and_analyze(payload)
        except Exception as exc:  # noqa: BLE001 — reported to the model
            return _error(f"{type(exc).__name__}: {exc}")

        if not result.get("ok"):
            message = str(result.get("error") or "Search failed.")
            warnings = list(result.get("warnings") or [])[:6]
            if "No speech or persona-memory slice matched" in message:
                return _compact_json({
                    "ok": True,
                    "query": text,
                    "scope": effective_scope,
                    "speaker_filter": speaker_value,
                    "agent_ids": agents,
                    "count": 0,
                    "results": [],
                    "warnings": warnings,
                    "message": (
                        "No speech matched this topic and filter set. Widen "
                        "the date range, switch mode to 'any', or remove a "
                        "filter."),
                })
            return _error(message, warnings=warnings)

        speeches = list((result.get("retrieval") or {}).get("speeches") or [])
        rows: List[Dict[str, Any]] = []
        for row in speeches:
            speaker_row = row.get("speaker") or {}
            session = row.get("session") or {}
            snippet = " ".join(str(row.get("snippet") or "").split())
            rows.append({
                "speech_id": str(row.get("speech_id") or ""),
                "speaker": {
                    "id": str(speaker_row.get("id") or ""),
                    "name": str(speaker_row.get("name") or ""),
                    "party": str(speaker_row.get("party") or ""),
                    "role": str(speaker_row.get("role") or ""),
                },
                "session": {
                    "date": str(session.get("date") or ""),
                    "title": str(session.get("title") or ""),
                },
                "chamber": str(row.get("chamber") or ""),
                "score": row.get("score"),
                "snippet": snippet[:_SNIPPET_CHARS],
                "source_url": str(row.get("source_url") or ""),
                "agent_id": str(row.get("agent_id") or ""),
                "sources": list(row.get("sources") or []),
            })

        matched_terms: List[str] = []
        for group in result.get("query_breakdown") or []:
            for term in group.get("terms") or []:
                value = str(term).strip()
                if value and value not in matched_terms:
                    matched_terms.append(value)

        emitted = {
            "ok": True,
            "query": text,
            "scope": effective_scope,
            "match_mode": mode,
            "speaker_filter": speaker_value,
            "agent_ids": agents,
            "filters": {
                key: value for key, value in filters.items()
                if value not in ("", None, False)
            },
            "count": len(rows),
            "returned": len(rows),
            "results": rows,
            "matched_terms": matched_terms[:20],
            "warnings": list(result.get("warnings") or [])[:6],
            "hint": (
                "Cite only these speech ids. Call inspect_speech_nlp with "
                "them for entities/stylometry, or hydrate the full speech "
                "through the UI."),
        }
        emit_event("metric", "Parliament corpus search", {
            "query": text[:160],
            "scope": effective_scope,
            "speaker": speaker_value,
            "agent_ids": agents,
            "count": len(rows),
        })
        return _compact_json(emitted)
