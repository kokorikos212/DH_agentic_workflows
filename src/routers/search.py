"""Parliamentary corpus search endpoints.

The frontend's Ingestion and Search screen talks to these routes. Phase 1
uses the SQLite/FTS5 catalogue; a future dense index can be added behind
the same contract.
"""

from __future__ import annotations

from typing import Any, Dict, List

from fastapi import APIRouter, Body, Depends, Query
from fastapi.responses import JSONResponse, Response

from ..core.access import current_user

from ..core.parliament.nlp_analyzer import (
    analyze_query_slice_nlp,
    bundle_summary,
    compare_speakers_nlp,
    inspect_speech_nlp,
)
from ..core.parliament.workbench_service import (
    export_speech_odt,
    get_template_workbench,
    hydrate_speech,
    query_and_analyze as run_query_and_analyze,
)
from ..core.search.service import (
    search_facets,
    search_speeches,
    search_status,
    similar_speeches,
    speech_detail,
)

router = APIRouter(dependencies=[Depends(current_user)])


@router.post("/api/search/speeches")
def api_search_speeches(payload: Dict[str, Any] = Body(...),
                           session_user: str = Depends(current_user)):
    payload = {**payload, "user_id": session_user}
    return search_speeches(payload)


@router.get("/api/search/speeches/{speech_id}")
def api_speech_detail(speech_id: str, user_id: str = Query(""),
                      project_id: str = Query(""),
                      terms: List[str] = Query(default=[])):
    return speech_detail(speech_id, terms)


@router.post("/api/search/similar")
def api_similar_speeches(payload: Dict[str, Any] = Body(...),
                            session_user: str = Depends(current_user)):
    payload = {**payload, "user_id": session_user}
    return similar_speeches(payload)


# ── Screen-2 NER / stylometry workbench ────────────────────────────────────


def _string_list(value: Any) -> List[str]:
    if not isinstance(value, list):
        return []
    return [str(item).strip() for item in value if str(item).strip()]


def _bounded_int(value: Any, default: int, minimum: int, maximum: int) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        parsed = default
    return max(minimum, min(maximum, parsed))


def _bundle_response(bundle: Any, payload: Dict[str, Any]):
    """Full annotated bundle for the UI, compact summary for MCP callers."""
    if payload.get("compact"):
        return {"ok": bundle.ok, "summary": bundle_summary(bundle)}
    return bundle.model_dump()


@router.get("/api/nlp/workbench/template")
def api_workbench_template():
    """Cached starter query served when the Research Workbench opens."""
    return get_template_workbench()


@router.post("/api/nlp/query-and-analyze")
def api_query_and_analyze(payload: Dict[str, Any] = Body(...),
                             session_user: str = Depends(current_user)):
    """Unified Screen-2 retrieval + NLP analysis in one round trip.

    ``scope`` is ``hybrid`` (default), ``slice``, ``speech`` or ``agent``.
    Every result returns a summary/entity counts/stylometry; the full
    annotated transcript is returned only for ``active_speech_id``.  Use
    ``/api/nlp/hydrate`` when the researcher switches speeches.
    """
    payload = {**payload, "user_id": session_user}
    return run_query_and_analyze(payload)


@router.post("/api/nlp/hydrate")
def api_hydrate_speech(payload: Dict[str, Any] = Body(...),
                          session_user: str = Depends(current_user)):
    """Hydrate one speech summary into its full annotated transcript."""
    payload = {**payload, "user_id": session_user}
    return hydrate_speech(payload)


@router.post("/api/nlp/export/odt")
def api_export_speech_odt(payload: Dict[str, Any] = Body(...),
                             session_user: str = Depends(current_user)):
    """Download the complete parliamentary record for one speech as ODT."""
    payload = {**payload, "user_id": session_user}
    result = export_speech_odt(payload)
    if not result.get("ok"):
        return JSONResponse(
            {"ok": False, "error": result.get("error") or "ODT export failed"},
            status_code=400,
        )
    return Response(
        content=result["content"],
        media_type=result["media_type"],
        headers={
            "Content-Disposition":
                f'attachment; filename="{result["filename"]}"',
        },
    )


@router.post("/api/search/nlp/inspect")
def api_inspect_speech_nlp(payload: Dict[str, Any] = Body(...),
                              session_user: str = Depends(current_user)):
    """NER and stylometry for explicit Screen-2 speech ids."""
    bundle = inspect_speech_nlp(
        _string_list(
            payload.get("speech_ids") or payload.get("chunk_ids")),
        user_id=session_user,
        project_id=str(payload.get("project_id") or ""),
        agent_id=str(payload.get("agent_id") or ""),
    )
    return _bundle_response(bundle, payload)


@router.post("/api/search/nlp/slice")
def api_analyze_query_slice_nlp(payload: Dict[str, Any] = Body(...),
                                   session_user: str = Depends(current_user)):
    """Analyse one persona's retrieved topic slice."""
    bundle = analyze_query_slice_nlp(
        str(payload.get("agent_id") or ""),
        str(payload.get("query") or ""),
        user_id=session_user,
        project_id=str(payload.get("project_id") or ""),
        top_k=_bounded_int(payload.get("top_k"), 8, 1, 10),
    )
    return _bundle_response(bundle, payload)


@router.post("/api/search/nlp/compare")
def api_compare_speakers_nlp(payload: Dict[str, Any] = Body(...),
                                session_user: str = Depends(current_user)):
    """Compare the same retrieved topic slice across speakers."""
    bundle = compare_speakers_nlp(
        _string_list(payload.get("agent_ids")),
        str(payload.get("topic_query") or payload.get("query") or ""),
        user_id=session_user,
        project_id=str(payload.get("project_id") or ""),
        top_k=_bounded_int(payload.get("top_k"), 6, 1, 10),
    )
    return _bundle_response(bundle, payload)


@router.get("/api/search/status")
def api_search_status():
    return search_status()


@router.get("/api/search/facets")
def api_search_facets(user_id: str = Query(""),
                      project_id: str = Query(""),
                      date_from: str = Query(""),
                      date_to: str = Query(""),
                      speaker_id: str = Query(""),
                      chamber: str = Query("")):
    return search_facets({
        "filters": {
            "date_from": date_from,
            "date_to": date_to,
            "speaker_id": speaker_id,
            "chamber": chamber,
        },
    })
