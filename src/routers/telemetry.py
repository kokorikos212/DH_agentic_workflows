"""Local telemetry workbench API: inspect, note, export, delete, compress.

All paths stay under ``TALOS_LOGS_DIR`` (default ``<repo>/logs``); run ids are
validated against the ``run_<timestamp>_<pid>`` shape and resolved inside the
root.  Nothing here reaches the network.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Optional, Tuple

from fastapi import APIRouter, Body, Depends, Query, Response

from ..core.access import host_only_user

from ..core.telemetry import (
    LogRetentionThresholdExceeded,
    TelemetryError,
    check_retention_policy,
    compress_runs,
    compute_retention_status,
    delete_runs,
    export_events_text,
    list_runs,
    log_pipeline,
    read_events,
    resolve_active_run,
    run_detail,
    write_user_note,
)

logger = logging.getLogger("talos.routers.telemetry")

router = APIRouter(dependencies=[Depends(host_only_user)])

#: The dock polls every few seconds; record one RETENTION_ALERT per signature
#: (or once an hour while the condition persists) instead of one per poll.
_LAST_ALERT_SIGNATURE: Optional[Tuple[float, Tuple[str, ...]]] = None
_LAST_ALERT_AT: float = 0.0
_ALERT_REPEAT_SECONDS = 3600.0


def _maybe_record_retention_alert(status: Any) -> None:
    global _LAST_ALERT_SIGNATURE, _LAST_ALERT_AT
    if not getattr(status, "triggered", False):
        return
    signature = (round(float(status.total_size_mb), 1),
                 tuple(run.run_id for run in status.expired_runs))
    now = time.time()
    if (signature == _LAST_ALERT_SIGNATURE
            and now - _LAST_ALERT_AT < _ALERT_REPEAT_SECONDS):
        return
    log_pipeline("retention_alert", {
        "total_size_mb": status.total_size_mb,
        "expired_runs": list(signature[1]),
        "message": status.message,
    }, level="warn")
    _LAST_ALERT_SIGNATURE = signature
    _LAST_ALERT_AT = now


@router.get("/api/telemetry/runs")
def api_telemetry_runs():
    """Every run directory, newest first, plus the retention verdict."""
    try:
        status = compute_retention_status()
        _maybe_record_retention_alert(status)
        runs = list_runs()
        return {
            "ok": True,
            "active_run_id": status.active_run_id,
            "runs": [run.model_dump(mode="json") for run in runs],
            "retention": status.model_dump(mode="json"),
        }
    except Exception as exc:  # noqa: BLE001 — the dock must render an error
        logger.warning("[telemetry] run listing failed: %s", exc)
        return {"ok": False, "error": str(exc), "runs": []}


@router.get("/api/telemetry/events")
def api_telemetry_events(run_id: str = Query("active"),
                         subsystem: str = Query("all"),
                         limit: int = Query(50),
                         query: str = Query("")):
    """Newest-first events, reading plain or gzip streams transparently."""
    try:
        events = read_events(run_id=run_id, subsystem=subsystem,
                             limit=limit, query=query)
        resolved = (resolve_active_run() if run_id in ("", "active")
                    else run_id)
        return {"ok": True, "run_id": resolved, "events": events}
    except TelemetryError as exc:
        return {"ok": False, "error": str(exc), "events": []}
    except Exception as exc:  # noqa: BLE001
        logger.warning("[telemetry] event read failed: %s", exc)
        return {"ok": False, "error": str(exc), "events": []}


@router.get("/api/telemetry/manifest")
def api_telemetry_manifest(run_id: str = Query("active")):
    try:
        return {"ok": True, "detail": run_detail(run_id)}
    except TelemetryError as exc:
        return {"ok": False, "error": str(exc)}


@router.post("/api/telemetry/notes")
def api_telemetry_note(payload: Dict[str, Any] = Body(...)):
    """Append a user note/tag row to the active run's research stream."""
    note = str(payload.get("note") or "").strip()
    tags = payload.get("tags") or []
    if isinstance(tags, str):
        tags = [tag.strip() for tag in tags.split(",") if tag.strip()]
    if not note:
        return {"ok": False, "error": "A research note cannot be empty."}
    try:
        record = write_user_note(
            note, [str(tag) for tag in tags],
            author=str(payload.get("author") or "user"))
        return {"ok": True, "record": record}
    except TelemetryError as exc:
        return {"ok": False, "error": str(exc)}
    except Exception as exc:  # noqa: BLE001
        logger.warning("[telemetry] note write failed: %s", exc)
        return {"ok": False, "error": str(exc)}


@router.post("/api/telemetry/delete")
def api_telemetry_delete(payload: Dict[str, Any] = Body(...)):
    """Delete explicitly named runs, or every expired run after confirmation."""
    run_ids: List[str] = [str(item) for item in payload.get("run_ids") or []]
    if payload.get("all_expired") or payload.get("expired"):
        status = compute_retention_status()
        run_ids = [run.run_id for run in status.expired_runs]
    if not run_ids:
        return {"ok": False, "error": "No telemetry runs were selected."}
    try:
        result = delete_runs(run_ids)
        log_pipeline("telemetry_runs_deleted", {
            "run_ids": result["deleted"],
            "freed_bytes": result["freed_bytes"],
            "errors": result["errors"],
        })
        return {"ok": not result["errors"], **result}
    except Exception as exc:  # noqa: BLE001
        logger.warning("[telemetry] delete failed: %s", exc)
        return {"ok": False, "error": str(exc), "deleted": [], "errors": {}}


@router.post("/api/telemetry/compress")
def api_telemetry_compress(payload: Dict[str, Any] = Body(...)):
    """Gzip closed runs (all older than *min_age_days* or the named ones)."""
    run_ids = payload.get("run_ids")
    if run_ids is not None:
        run_ids = [str(item) for item in run_ids]
    try:
        min_age = int(payload.get("min_age_days", 7))
    except (TypeError, ValueError):
        min_age = 7
    try:
        result = compress_runs(run_ids, min_age_days=max(0, min_age))
        log_pipeline("telemetry_runs_compressed", {
            "run_ids": result["compressed"],
            "saved_bytes": result["saved_bytes"],
            "errors": result["errors"],
        })
        return {"ok": not result["errors"], **result}
    except Exception as exc:  # noqa: BLE001
        logger.warning("[telemetry] compression failed: %s", exc)
        return {"ok": False, "error": str(exc), "compressed": [],
                "errors": {}, "saved_bytes": 0}


@router.get("/api/telemetry/retention")
def api_telemetry_retention():
    """Read-only policy check for the dock's meter and banner."""
    try:
        status = compute_retention_status()
        _maybe_record_retention_alert(status)
        return {"ok": True, "retention": status.model_dump(mode="json")}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": str(exc)}


@router.post("/api/telemetry/retention/check")
def api_telemetry_retention_check():
    """Run the policy check; record RETENTION_ALERT when it triggers."""
    try:
        status = check_retention_policy(raise_on_exceeded=False)
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": str(exc)}
    _maybe_record_retention_alert(status)
    return {"ok": True, "retention": status.model_dump(mode="json")}


@router.get("/api/telemetry/export")
def api_telemetry_export(run_id: str = Query("active"),
                         subsystem: str = Query("all")):
    """Download the selected run/stream as JSON Lines (plain text)."""
    try:
        text = export_events_text(run_id=run_id, subsystem=subsystem)
    except TelemetryError as exc:
        return Response(content=str(exc), status_code=404,
                        media_type="text/plain")
    safe_run = "".join(ch for ch in run_id if ch.isalnum() or ch in "_-") \
        or "active"
    safe_sub = "".join(ch for ch in subsystem if ch.isalnum() or ch == "_") \
        or "all"
    return Response(
        content=text,
        media_type="application/x-ndjson",
        headers={
            "Content-Disposition":
                f'attachment; filename="telemetry_{safe_run}_{safe_sub}.jsonl"'
        },
    )
