"""Agent-facing NER and stylometry tools for Screen 2 / gini_chat_analyst.

The tools share :mod:`src.core.parliament.nlp_analyzer` with the REST
endpoints and the MCP server, so a chat answer, the three-panel UI and a
direct MCP call always describe the same spans and baselines.

Results are compact JSON: the platform agent truncates each tool result at
4,000 characters, and a truncated JSON string invites the model to invent
ids or counts.  Whole rows are shed until the payload fits.
"""

from __future__ import annotations

import json
from typing import Any, List

from pydantic import AliasChoices, BaseModel, Field

from ..base_tool import BaseAgentTool
from ..telemetry import emit_event

#: The router truncates tool output at 4,000 chars.
_RESULT_LIMIT = 3_800


def _compact_bundle(bundle: Any, limit: int = _RESULT_LIMIT) -> str:
    payload: dict[str, Any] = {
        "ok": bool(bundle.ok),
        "scope": bundle.scope,
        "query": bundle.query,
        "agent_ids": bundle.agent_ids[:8],
        "speech_count": bundle.speech_count,
        "speech_ids": bundle.speech_ids[:12],
        "engine": bundle.engine,
        "warnings": bundle.warnings[:6],
        "generated_at": bundle.generated_at,
        "entities": [
            {
                "text": row.text,
                "label": row.label,
                "count": row.count,
                "speakers": row.speakers[:4],
            }
            for row in bundle.entity_table[:24]
        ],
        "stylometry": [
            {
                "metric": row.metric,
                "label": row.label,
                "unit": row.unit,
                "engine": row.engine,
                "values": [
                    {
                        "speaker": cell.display_name,
                        "speaker_id": cell.speaker_id,
                        "value": cell.value,
                        "baseline": cell.baseline,
                        "delta": cell.delta,
                    }
                    for cell in row.values[:6]
                ],
            }
            for row in bundle.stylometry[:14]
        ],
    }
    if not bundle.ok:
        payload["error"] = bundle.error

    def size() -> int:
        return len(json.dumps(payload, ensure_ascii=False,
                              separators=(",", ":")))

    while size() > limit and len(payload["entities"]) > 3:
        payload["entities"].pop()
        payload["truncated"] = True
    while size() > limit and len(payload["stylometry"]) > 4:
        payload["stylometry"].pop()
        payload["truncated"] = True
    # A multi-speaker comparison can still be large at four metrics.  Shed
    # speakers from the longest rows before dropping whole metrics, so both
    # the metric coverage and a valid JSON object survive.
    while size() > limit:
        widest = max(payload["stylometry"],
                     key=lambda row: len(row["values"]),
                     default=None)
        if not widest or len(widest["values"]) <= 1:
            break
        widest["values"].pop()
        payload["truncated"] = True
    if size() > limit:
        payload = {
            "ok": payload["ok"],
            "scope": payload["scope"],
            "query": payload.get("query", ""),
            "agent_ids": payload.get("agent_ids", []),
            "speech_count": payload.get("speech_count", 0),
            "speech_ids": payload.get("speech_ids", []),
            "engine": payload.get("engine", ""),
            "warnings": payload.get("warnings", []),
            "truncated": True,
            "message": (
                "The analysis is too large for one tool result; inspect "
                "fewer speech ids or ask for one metric group."),
        }
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


class InspectSpeechNlpInput(BaseModel):
    speech_ids: List[str] = Field(
        ...,
        min_length=1,
        max_length=16,
        validation_alias=AliasChoices("speech_ids", "chunk_ids"),
        description="Screen-2 speech ids (the ``<speech_id>-full`` row id "
                    "works too; ``chunk_ids`` is accepted as an alias). Use "
                    "ids returned by Parliament Search or by the analyst "
                    "context.")
    agent_id: str = Field(
        default="",
        description="Optional persona id whose mined style baseline should "
                    "be compared against the selected speeches.")


class InspectSpeechNlpTool(BaseAgentTool):
    name = "inspect_speech_nlp"
    description = (
        "Run deterministic entity recognition (PER/ORG/LOC/LAW/NUM) and "
        "stylometry over explicit Screen-2 speech ids. Returns an aggregated "
        "entity table, per-speaker stylometry with mined baselines, and the "
        "speech ids. Cite only ids the result actually returned."
    )
    args_schema = InspectSpeechNlpInput

    def run(self, user: str, project: str, speech_ids: List[str],
            agent_id: str = "") -> str:
        from ...parliament.nlp_analyzer import inspect_speech_nlp

        try:
            bundle = inspect_speech_nlp(
                speech_ids, user_id=user, project_id=project,
                agent_id=agent_id)
        except Exception as exc:  # noqa: BLE001 — reported to the model
            return json.dumps({
                "ok": False, "error": f"{type(exc).__name__}: {exc}"},
                ensure_ascii=False)
        emit_event(
            "metric", "NER/stylometry inspection",
            {"speech_count": bundle.speech_count,
             "entity_rows": len(bundle.entity_table),
             "engine": bundle.engine})
        return _compact_bundle(bundle)


class AnalyzeQuerySliceNlpInput(BaseModel):
    agent_id: str = Field(
        ..., min_length=1, max_length=200,
        description="Persona whose memory is searched and whose mined style "
                    "baseline is used.")
    query: str = Field(
        ..., min_length=1, max_length=2000,
        description="Topic, argument or question defining the slice.")
    top_k: int = Field(
        default=8, ge=1, le=10,
        description="Maximum memory chunks to retrieve for the slice.")


class AnalyzeQuerySliceNlpTool(BaseAgentTool):
    name = "analyze_query_slice_nlp"
    description = (
        "Retrieve one persona's topic slice from its searchable memory, then "
        "run NER, stylometry and baseline comparison. Use it when the "
        "researcher asks how a speaker talks about a topic rather than for "
        "one already-selected speech."
    )
    args_schema = AnalyzeQuerySliceNlpInput

    def run(self, user: str, project: str, agent_id: str, query: str,
            top_k: int = 8) -> str:
        from ...parliament.nlp_analyzer import analyze_query_slice_nlp

        try:
            bundle = analyze_query_slice_nlp(
                agent_id, query, user_id=user, project_id=project,
                top_k=top_k)
        except Exception as exc:  # noqa: BLE001 — reported to the model
            return json.dumps({
                "ok": False, "error": f"{type(exc).__name__}: {exc}"},
                ensure_ascii=False)
        emit_event(
            "metric", "NER/stylometry topic slice",
            {"agent_id": agent_id, "speech_count": bundle.speech_count,
             "entity_rows": len(bundle.entity_table),
             "engine": bundle.engine})
        return _compact_bundle(bundle)


class CompareSpeakersNlpInput(BaseModel):
    agent_ids: List[str] = Field(
        ...,
        min_length=2,
        max_length=6,
        description="Two or more persona ids to compare on the same topic.")
    topic_query: str = Field(
        ..., min_length=1, max_length=2000,
        description="Topic or question used to retrieve the comparable slice "
                    "from every speaker.")
    top_k: int = Field(
        default=6, ge=1, le=10,
        description="Maximum memory chunks retrieved per speaker.")


class CompareSpeakersNlpTool(BaseAgentTool):
    name = "compare_speakers_nlp"
    description = (
        "Retrieve the same topic slice for two or more speakers and compare "
        "their entity usage and stylometry against each speaker's mined "
        "baseline. Returns per-speaker values and deltas. Use only speaker "
        "ids supplied by the user or returned by another tool."
    )
    args_schema = CompareSpeakersNlpInput

    def run(self, user: str, project: str, agent_ids: List[str],
            topic_query: str, top_k: int = 6) -> str:
        from ...parliament.nlp_analyzer import compare_speakers_nlp

        try:
            bundle = compare_speakers_nlp(
                agent_ids, topic_query, user_id=user, project_id=project,
                top_k=top_k)
        except Exception as exc:  # noqa: BLE001 — reported to the model
            return json.dumps({
                "ok": False, "error": f"{type(exc).__name__}: {exc}"},
                ensure_ascii=False)
        emit_event(
            "metric", "NER/stylometry speaker comparison",
            {"agent_ids": agent_ids, "speech_count": bundle.speech_count,
             "entity_rows": len(bundle.entity_table),
             "engine": bundle.engine})
        return _compact_bundle(bundle)
