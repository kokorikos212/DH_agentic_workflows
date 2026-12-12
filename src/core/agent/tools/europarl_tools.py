"""Agent-facing European Parliament ingestion tools.

The ``talos-operator`` MCP server exposes the same capabilities to chat-gini's
operator persona, but the Studio's general agent (the platform assistant on
screen 4) dispatches through :class:`ToolRegistry`.  These two wrappers make
the EP pipeline callable there as well, using the caller's project as the raw
cache/staging location and the caller's user as the agent-library owner.

The tools are imported by the registry at app start.  Their heavy modules
(EP client, Qdrant embedding path) are imported inside ``run`` so a normal
Studio boot does not load torch or open a vector store.
"""

from __future__ import annotations

import json
from typing import Any, Dict

from pydantic import BaseModel, Field

from ..base_tool import BaseAgentTool

#: The agent loop truncates every tool result at 4 000 characters.
_MAX_RESULT_CHARS = 3800


def _project_dir(user: str, project: str):
    from src.config import resolve_project_dir  # Digital_Humanities

    if not user or not project:
        raise ValueError("select a workspace (user + project) first")
    return resolve_project_dir(user, project)


def _bind_to_project(user: str, project: str, agent_id: str,
                     result: Dict[str, Any]) -> None:
    """Make a newly ingested persona addressable from the project vault.

    Private peer messaging and the experiment form read the project cast. A
    canonical library card alone is invisible to them, so the same idempotent
    binding note the experiment form writes is written here. A project with
    no vault (a raw ingest workspace) is reported in the result instead of
    failing an ingestion that already succeeded.
    """
    target = str(agent_id or "").strip()
    if not target:
        return
    try:
        from ...vault.agents import ensure_binding_note

        note = ensure_binding_note(user, project, target)
    except Exception as exc:  # noqa: BLE001 — binding is an enhancement
        result["vault_binding_error"] = str(exc)
        return
    result["vault_binding"] = str(note)


def _json(payload: Dict[str, Any], limit: int = _MAX_RESULT_CHARS) -> str:
    """Compact JSON, shedding candidate rows before the router's cap."""
    for key in ("candidates", "warnings"):
        while True:
            text = json.dumps(payload, ensure_ascii=False,
                              separators=(",", ":"))
            rows = payload.get(key)
            if len(text) <= limit or not isinstance(rows, list) or not rows:
                break
            rows.pop()
            payload["truncated"] = True
            payload["returned"] = len(rows)
    text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    if len(text) <= limit:
        return text
    return text[:limit - 3] + "..."


class EuroparlSearchMepsInput(BaseModel):
    name_query: str = Field(
        ..., min_length=1, max_length=200,
        description="Full or partial MEP name, Latin or Greek, e.g. "
                    "'Nikos Androulakis' or 'Ανδρουλάκης'.")
    limit: int = Field(
        default=10, ge=1, le=25,
        description="Maximum candidate MEPs to return.")
    refresh: bool = Field(
        default=False,
        description="Ignore the 24-hour MEP-list cache and re-query the EP "
                    "Open Data API.")


class SearchEuroparlMepsTool(BaseAgentTool):
    name = "search_europarl_meps"
    description = (
        "Resolve a person's name to a European Parliament ``person_id``. "
        "Scans the EP Open Data MEP list with accent/case-insensitive Latin "
        "and Greek matching and returns candidates with labels and source "
        "URLs. Use this first for a new speaker; do not search the local "
        "agent roster first and do not abort when the person is absent. "
        "Never guess a person_id."
    )
    args_schema = EuroparlSearchMepsInput

    def run(self, user: str, project: str, name_query: str,
            limit: int = 10, refresh: bool = False) -> str:
        try:
            from ...parliament.europarl_client import EuroparlApiClient

            project_dir = _project_dir(user, project)
            cache_dir = project_dir / "raw" / "europarl"
            cache_dir.mkdir(parents=True, exist_ok=True)
            client = EuroparlApiClient(cache_dir=cache_dir)
            try:
                candidates = client.resolve_mep(
                    name_query, limit=max(1, min(int(limit), 25)),
                    refresh=bool(refresh))
            finally:
                client.close()
            payload: Dict[str, Any] = {
                "ok": True,
                "query": name_query,
                "count": len(candidates),
                "candidates": candidates,
                "cache": str(cache_dir.relative_to(project_dir)),
                "next": (
                    "Confirm the person_id, then call "
                    "ingest_europarl_speaker with an agent_id and dates."),
            }
            return _json(payload)
        except Exception as exc:  # noqa: BLE001 — reported to the model
            return _json({
                "ok": False,
                "query": name_query,
                "error": f"{type(exc).__name__}: {exc}",
            })


class EuroparlIngestInput(BaseModel):
    agent_id: str = Field(
        ..., min_length=1, max_length=128,
        description="Target persona id or human/Greek name. Spaces and Greek "
                    "characters are accepted and normalized automatically, "
                    "e.g. 'Αφροδίτη Λατινοπούλου'.")
    person_id: str = Field(
        ..., min_length=1, max_length=32,
        description="Numeric EP person id returned by search_europarl_meps.")
    date_start: str = Field(
        default="",
        description="Optional inclusive sitting-date start, YYYY-MM-DD.")
    date_end: str = Field(
        default="",
        description="Optional inclusive sitting-date end, YYYY-MM-DD.")
    original_language: str = Field(
        default="",
        description="Optional strict ISO 639-1 filter; leave blank for all "
                    "speeches.")
    prefer_language: str = Field(
        default="el",
        description="Preferred text language when available, default Greek; "
                    "does not filter out speeches delivered in other "
                    "languages.")
    display_name: str = Field(
        default="",
        description="Original human name to keep on the persona card, e.g. "
                    "'Αφροδίτη Λατινοπούλου'.")
    max_speeches: int = Field(
        default=0, ge=0, le=2000,
        description="Optional cap for a pilot (0 = all matching records).")
    refresh: bool = Field(
        default=False,
        description="Ignore the local speech cache and re-query the EP API.")
    index_for_search: bool = Field(
        default=True,
        description="Also append each full speech (before chunking) to the "
                    "Screen-2 SQLite/FTS corpus search catalogue.")


class IngestEuroparlSpeakerTool(BaseAgentTool):
    name = "ingest_europarl_speaker"
    description = (
        "Fetch one MEP's European Parliament speeches and make them "
        "searchable. Works for brand-new speakers: a Greek or human-readable "
        "agent_id is normalized automatically, project and canonical persona "
        "cards are created, the new persona is bound into the project vault "
        "(so chat peers can message it immediately), and records are indexed "
        "into both the project store and the per-agent store read by "
        "search_persona_memory. Do not call experiment_agent_search first and "
        "do not abort because the speaker is absent from the local roster. "
        "If the per-agent store is "
        "locked, the result is staged and includes next_command; report that "
        "instead of claiming success."
    )
    args_schema = EuroparlIngestInput

    def run(self, user: str, project: str, agent_id: str, person_id: str,
            date_start: str = "", date_end: str = "",
            original_language: str = "", prefer_language: str = "el",
            display_name: str = "", max_speeches: int = 0,
            refresh: bool = False, index_for_search: bool = True) -> str:
        try:
            from ...parliament.europarl_ingest import (
                ingest_europarl_speaker as run_ingest,
            )

            project_dir = _project_dir(user, project)
            result = run_ingest(
                agent_id=agent_id,
                person_id=person_id,
                project_dir=project_dir,
                user_id=user,
                date_start=date_start,
                date_end=date_end,
                original_language=original_language,
                prefer_language=prefer_language or "el",
                display_name=display_name,
                refresh=bool(refresh),
                max_speeches=max(0, min(int(max_speeches), 2000)),
                index_for_search=bool(index_for_search),
            )
            if result.get("ok"):
                # A new agent must be usable by every chat surface at once.
                _bind_to_project(
                    user, project, str(result.get("agent_id") or agent_id),
                    result)
            if result.get("staged"):
                result["next_step"] = (
                    "The target Qdrant store is open. Stop the Studio (or "
                    "close the chat holding it), run next_command, then "
                    "verify with search_persona_memory.")
            else:
                result["next_step"] = (
                    "Verify with search_persona_memory for a topic likely in "
                    "the new record; report the epar-* chunk ids and "
                    "sitting_date values.")
                result["verification"] = {
                    "tool": "search_persona_memory",
                    "agent_id": agent_id,
                    "suggested_query": "European Parliament",
                }
            return _json(result)
        except Exception as exc:  # noqa: BLE001 — reported to the model
            return _json({
                "ok": False,
                "agent_id": agent_id,
                "person_id": person_id,
                "error": f"{type(exc).__name__}: {exc}",
            })
