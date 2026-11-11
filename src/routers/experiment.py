"""Experiment console API: options, preview, overview, run, cancel, log reads.

The run endpoint streams NDJSON and keeps its work inside the response
generator, so closing the terminal closes the run. Everything else is a plain
JSON response with ``Cache-Control: no-store``: a scenario list or log read
must never be served from a stale browser cache.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Iterator, Optional, Tuple

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, StreamingResponse

from ..core.experiment.logbook import list_logs, parse_log, resolve_log_path
from ..core.experiment.overview import write_overview
from ..core.experiment.runner import (
    ActiveExperiments,
    ExperimentControl,
    preview_experiment,
    run_experiment,
)
from ..core.experiment.types import ExperimentError
from ..core.experiment.vault import list_scenarios, prepare_plan, vault_root
from ..core.vault.canvas_parser import CanvasParseError, list_canvases

router = APIRouter()

#: Live runs (for cancel) and one writer per log file.
ACTIVE = ActiveExperiments(limit=8)

_NDJSON_HEADERS = {"Cache-Control": "no-store", "X-Accel-Buffering": "no"}
_NO_STORE = {"Cache-Control": "no-store"}

_REQUEST_FIELDS = frozenset({
    "user_id", "project_id", "scenario", "schema", "max_chars"})


def _vault(user_id: str, project_id: str) -> Tuple[Optional[Path], str]:
    vault = vault_root(user_id, project_id)
    if not vault.is_dir():
        return None, f"Vault path '{vault}' not found."
    return vault, ""


def _error_response(error: str) -> JSONResponse:
    return JSONResponse({"ok": False, "error": error}, headers=_NO_STORE)


def _rejection(error: str) -> StreamingResponse:
    """A one-line NDJSON envelope for a request the runner never saw."""
    event = {
        "type": "final",
        "ok": False,
        "status": "failed",
        "error": error,
        "turns_completed": 0,
    }

    def _one_line() -> Iterator[str]:
        yield json.dumps(event, ensure_ascii=False) + "\n"

    return StreamingResponse(
        _one_line(), media_type="application/x-ndjson",
        headers=dict(_NDJSON_HEADERS))


def _parse_request(payload: Any) -> Tuple[Dict[str, Any], str]:
    if not isinstance(payload, dict):
        return {}, "request body must be a JSON object"
    unknown = sorted(set(payload) - _REQUEST_FIELDS)
    if unknown:
        return {}, "unknown field(s): " + ", ".join(unknown)

    user_id = str(payload.get("user_id") or "").strip()
    project_id = str(payload.get("project_id") or "").strip()
    scenario = str(payload.get("scenario") or "").strip()
    if not user_id or not project_id:
        return {}, "user_id and project_id are required"
    if not scenario:
        return {}, "scenario is required"

    schema = str(payload.get("schema") or "").strip()
    raw_max = payload.get("max_chars")
    max_chars: Optional[int] = None
    if raw_max not in (None, ""):
        try:
            max_chars = int(raw_max)
        except (TypeError, ValueError):
            return {}, "max_chars must be an integer"
    return {
        "user_id": user_id,
        "project_id": project_id,
        "scenario": scenario,
        "schema": schema,
        "max_chars": max_chars,
    }, ""


@router.get("/api/discourse/experiments/options")
def api_experiment_options(user_id: str = "", project_id: str = ""):
    """Scenarios and schema canvases the console can choose from."""
    vault, error = _vault(user_id, project_id)
    if vault is None:
        return _error_response(error)
    schemas = [canvas for canvas in list_canvases(vault)
               if str(canvas.get("path", "")).startswith(
                   "EXPERIMENTS/Schemas/")]
    return JSONResponse(
        {"ok": True, "scenarios": list_scenarios(vault), "schemas": schemas},
        headers=_NO_STORE)


@router.get("/api/discourse/experiments/preview")
def api_experiment_preview(user_id: str = "", project_id: str = "",
                           scenario: str = "", schema: str = "",
                           max_chars: int = 0):
    """Validate the pair and describe the chain without calling a model."""
    result = preview_experiment(
        user_id=user_id, project_id=project_id, scenario=scenario,
        schema=schema, max_chars=None if max_chars <= 0 else max_chars)
    return JSONResponse(result, headers=_NO_STORE)


@router.post("/api/discourse/experiments/overview")
async def api_experiment_overview(request: Request):
    """Write the derived overview canvas for the selected scenario/schema."""
    try:
        payload = await request.json()
    except ValueError:
        return _error_response("request body must be valid JSON")

    fields, error = _parse_request(payload)
    if error:
        return _error_response(error)

    try:
        vault, vault_error = _vault(fields["user_id"], fields["project_id"])
        if vault is None:
            raise ExperimentError(vault_error)
        plan = prepare_plan(fields["user_id"], fields["project_id"],
                            fields["scenario"], fields["schema"],
                            fields["max_chars"])
        path = write_overview(vault, plan)
    except (ExperimentError, CanvasParseError, FileNotFoundError, OSError,
            ValueError) as exc:
        return _error_response(str(exc))
    return JSONResponse(
        {"ok": True, "path": path.relative_to(vault).as_posix()},
        headers=_NO_STORE)


@router.post("/api/discourse/experiments/run")
async def api_run_experiment(request: Request):
    """Start one lap and stream start/phase/append/turn/final envelopes."""
    try:
        payload = await request.json()
    except ValueError:
        return _rejection("request body must be valid JSON")

    fields, error = _parse_request(payload)
    if error:
        return _rejection(error)

    run_id = uuid.uuid4().hex[:12]
    control = ExperimentControl()
    if not ACTIVE.register(run_id, control):
        return _rejection("too many live experiments")

    def generate() -> Iterator[str]:
        try:
            for event in run_experiment(
                    user_id=fields["user_id"],
                    project_id=fields["project_id"],
                    scenario=fields["scenario"],
                    schema=fields["schema"],
                    max_chars=fields["max_chars"],
                    run_id=run_id,
                    control=control,
                    active=ACTIVE):
                yield json.dumps(event, ensure_ascii=False) + "\n"
        finally:
            ACTIVE.release(run_id)

    return StreamingResponse(
        generate(), media_type="application/x-ndjson",
        headers=dict(_NDJSON_HEADERS))


@router.post("/api/discourse/experiments/{run_id}/cancel")
def api_cancel_experiment(run_id: str) -> Dict[str, Any]:
    """Set one live run's cancel event; a finished run is not running."""
    if ACTIVE.cancel(run_id):
        return {"ok": True, "run_id": run_id, "status": "stopping"}
    return {"ok": False, "run_id": run_id, "status": "not-running"}


@router.get("/api/discourse/experiments/logs")
def api_experiment_logs(user_id: str = "", project_id: str = ""):
    """Every experiment log, newest run first."""
    vault, error = _vault(user_id, project_id)
    if vault is None:
        return _error_response(error)
    return JSONResponse(
        {"ok": True, "logs": [asdict(row) for row in list_logs(vault)]},
        headers=_NO_STORE)


@router.get("/api/discourse/experiments/log")
def api_experiment_log(user_id: str = "", project_id: str = "",
                       path: str = ""):
    """One log's raw Markdown plus its parsed runs."""
    vault, error = _vault(user_id, project_id)
    if vault is None:
        return _error_response(error)
    try:
        log_file = resolve_log_path(vault, path)
        raw = log_file.read_text(encoding="utf-8")
        summary = parse_log(log_file, vault)
    except (ExperimentError, OSError, ValueError) as exc:
        return _error_response(str(exc))
    return JSONResponse(
        {"ok": True, "path": summary.path, "raw": raw,
         "runs": [asdict(run) for run in summary.runs]},
        headers=_NO_STORE)


def shutdown_experiment_runs() -> None:
    """Ask every live experiment to stop (the app's shutdown hook)."""
    ACTIVE.cancel_all()
