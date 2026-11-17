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

from ..core.experiment.logbook import (
    list_logs,
    parse_log,
    read_memory_sidecar,
    resolve_log_path,
)
from ..core.experiment.overview import write_overview
from ..core.experiment.runner import (
    ActiveExperiments,
    ExperimentControl,
    preview_experiment,
    run_experiment,
)
from ..core.experiment.types import DEFAULT_STATEMENT_CHARS, ExperimentError
from ..core.experiment.vault import (
    create_scenario_note,
    list_scenarios,
    load_schema,
    prepare_plan,
    schema_note_targets,
    vault_root,
)
from ..core.rag.vector_store import memory_count_for
from ..core.vault.agents import (
    ensure_binding_note,
    load_agents,
    resolve_agent_note,
)
from ..core.vault.canvas_parser import CanvasParseError, list_canvases
from ..core.vault.prompt_writer import AgentPromptError, find_agent_note

router = APIRouter()

#: Live runs (for cancel) and one writer per log file.
ACTIVE = ActiveExperiments(limit=8)

_NDJSON_HEADERS = {"Cache-Control": "no-store", "X-Accel-Buffering": "no"}
_NO_STORE = {"Cache-Control": "no-store"}

_REQUEST_FIELDS = frozenset({
    "user_id", "project_id", "scenario", "schema", "max_chars"})
_SCENARIO_FIELDS = frozenset({
    "user_id", "project_id", "topic", "schema", "cast", "max_chars"})
_BIND_FIELDS = frozenset({"user_id", "project_id", "agent_id", "schema"})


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
    if not schema:
        return {}, "schema is required"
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


def _agent_rows(user_id: str, vault: Path) -> list:
    """Every persona the form can cast, with its memory footprint.

    ``source`` says whether the persona lives in the user's library or only
    in this vault; a library-only agent reports ``in_vault: false`` so the
    form knows the schema needs a binding note written before it can run.
    A broken library entry or store must not hide the other agents, so each
    row is built fail-soft.
    """
    try:
        agents = load_agents(vault, user_id=user_id)
    except Exception:  # noqa: BLE001 — the picker still lists scenarios
        return []

    rows = []
    for agent in agents:
        try:
            resolved = resolve_agent_note(user_id, agent.agent_id, vault)
            source = resolved.source
            note_path = resolved.note_path
            try:
                shown = note_path.resolve().relative_to(
                    vault.resolve()).as_posix()
            except (OSError, ValueError):
                shown = note_path.as_posix()
        except AgentPromptError:
            source, shown = "vault", ""
        try:
            count: Optional[int] = memory_count_for(user_id, agent.agent_id)
        except Exception:  # noqa: BLE001 — one broken store, not one lost agent
            count = None
        try:
            in_vault = find_agent_note(vault, agent.agent_id) is not None
        except AgentPromptError:
            # A duplicate id or a symlinked note still means a vault note
            # exists; the run path refuses it where the ambiguity matters.
            in_vault = True
        rows.append({
            "agent_id": agent.agent_id,
            "label": agent.label,
            "model": agent.model,
            "memory_count": count,
            "source": source,
            "note_path": shown,
            "in_vault": in_vault,
        })
    return rows


def _parse_scenario_request(payload: Any) -> Tuple[Dict[str, Any], str]:
    """The creation form's three inputs plus the statement cap."""
    if not isinstance(payload, dict):
        return {}, "request body must be a JSON object"
    unknown = sorted(set(payload) - _SCENARIO_FIELDS)
    if unknown:
        return {}, "unknown field(s): " + ", ".join(unknown)

    user_id = str(payload.get("user_id") or "").strip()
    project_id = str(payload.get("project_id") or "").strip()
    topic = str(payload.get("topic") or "").strip()
    schema = str(payload.get("schema") or "").strip()
    if not user_id or not project_id:
        return {}, "user_id and project_id are required"
    if not topic:
        return {}, "topic is required"
    if not schema:
        return {}, "schema is required"

    raw_cast = payload.get("cast")
    if not isinstance(raw_cast, list):
        return {}, "cast must be a list of agent ids"
    cast = []
    for item in raw_cast:
        if not isinstance(item, str):
            return {}, "cast must be a list of agent ids"
        value = item.strip()
        if value:
            cast.append(value)
    if not cast:
        return {}, "cast is required"
    if len(cast) != len(set(cast)):
        return {}, "cast lists an agent twice"

    raw_max = payload.get("max_chars")
    max_chars = DEFAULT_STATEMENT_CHARS
    if raw_max not in (None, ""):
        try:
            max_chars = int(raw_max)
        except (TypeError, ValueError):
            return {}, "max_chars must be an integer"
    return {
        "user_id": user_id,
        "project_id": project_id,
        "topic": topic,
        "schema": schema,
        "cast": cast,
        "max_chars": max_chars,
    }, ""


@router.get("/api/discourse/experiments/options")
def api_experiment_options(user_id: str = "", project_id: str = ""):
    """Scenarios, schema canvases and castable agents for the console."""
    vault, error = _vault(user_id, project_id)
    if vault is None:
        return _error_response(error)
    schemas = [canvas for canvas in list_canvases(vault)
               if str(canvas.get("path", "")).startswith(
                   "EXPERIMENTS/Schemas/")]
    return JSONResponse(
        {"ok": True, "scenarios": list_scenarios(vault), "schemas": schemas,
         "agents": _agent_rows(user_id, vault)},
        headers=_NO_STORE)


@router.post("/api/discourse/experiments/scenario")
async def api_create_experiment_scenario(request: Request):
    """Write the ad-hoc topic note for the form's three inputs.

    Binding notes for library-only agents are written before validation, at
    the spot the schema canvas points to, so the schema can resolve them;
    the scenario note itself is written only after the cast matches.
    """
    try:
        payload = await request.json()
    except ValueError:
        return _error_response("request body must be valid JSON")

    fields, error = _parse_scenario_request(payload)
    if error:
        return _error_response(error)

    vault, vault_error = _vault(fields["user_id"], fields["project_id"])
    if vault is None:
        return _error_response(vault_error)

    try:
        targets = schema_note_targets(vault, fields["schema"])
        for agent_id in fields["cast"]:
            existing = find_agent_note(vault, agent_id)
            target = targets.get(agent_id)
            if existing is not None:
                if target is not None and not target.exists():
                    raise ExperimentError(
                        f"agent '{agent_id}' is bound at "
                        f"'{existing.relative_to(vault).as_posix()}' but the "
                        f"schema expects '{target.relative_to(vault).as_posix()}'; "
                        "move or remove the binding note, or point the "
                        "canvas node at the note")
                continue
            ensure_binding_note(fields["user_id"], fields["project_id"],
                                agent_id, note_path=target)
        schema = load_schema(vault, fields["schema"],
                             user_id=fields["user_id"])
        schema_ids = {agent.agent_id for agent in schema.agents}
        selected = set(fields["cast"])
        if selected != schema_ids:
            missing = sorted(schema_ids - selected)
            extra = sorted(selected - schema_ids)
            return _error_response(
                "every schema agent must be selected and every deliberator "
                "must be in the schema "
                f"(missing: {missing or 'none'}, "
                f"not in schema: {extra or 'none'})")
        path = create_scenario_note(
            vault, topic=fields["topic"], schema=fields["schema"],
            cast=fields["cast"], max_chars=fields["max_chars"])
    except (ExperimentError, AgentPromptError, CanvasParseError,
            FileNotFoundError, OSError, ValueError) as exc:
        return _error_response(str(exc))
    return JSONResponse({"ok": True, "path": path}, headers=_NO_STORE)


@router.post("/api/discourse/experiments/agents/bind")
async def api_bind_experiment_agent(request: Request):
    """Write the vault binding note for one library-only agent."""
    try:
        payload = await request.json()
    except ValueError:
        return _error_response("request body must be valid JSON")
    if not isinstance(payload, dict):
        return _error_response("request body must be a JSON object")
    unknown = sorted(set(payload) - _BIND_FIELDS)
    if unknown:
        return _error_response("unknown field(s): " + ", ".join(unknown))

    user_id = str(payload.get("user_id") or "").strip()
    project_id = str(payload.get("project_id") or "").strip()
    agent_id = str(payload.get("agent_id") or "").strip()
    schema = str(payload.get("schema") or "").strip()
    if not user_id or not project_id:
        return _error_response("user_id and project_id are required")
    if not agent_id:
        return _error_response("agent_id is required")

    vault, vault_error = _vault(user_id, project_id)
    if vault is None:
        return _error_response(vault_error)
    try:
        targets = schema_note_targets(vault, schema) if schema else {}
        path = ensure_binding_note(user_id, project_id, agent_id,
                                   note_path=targets.get(agent_id))
        relative = path.resolve().relative_to(vault.resolve()).as_posix()
    except (AgentPromptError, OSError, ValueError) as exc:
        return _error_response(str(exc))
    return JSONResponse({"ok": True, "path": relative}, headers=_NO_STORE)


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
        memory = read_memory_sidecar(log_file)
    except (ExperimentError, OSError, ValueError) as exc:
        return _error_response(str(exc))
    return JSONResponse(
        {"ok": True, "path": summary.path, "raw": raw,
         "runs": [asdict(run) for run in summary.runs],
         "memory": memory, "memory_available": bool(memory)},
        headers=_NO_STORE)


def _project_dir(user_id: str, project_id: str) -> Path:
    from src.config import resolve_project_dir  # Digital_Humanities

    return resolve_project_dir(user_id, project_id)


def resolve_report_path(project_dir: Path, requested: str) -> Path:
    """One report file, and only inside this project's branching tree.

    Branching reports live outside the vault; the route carries its own
    containment guard so a traversal, an absolute path or a symlink can
    never read a file beyond ``EXPERIMENTS/branching``.
    """
    project = Path(project_dir).resolve()
    root = (project / "EXPERIMENTS" / "branching").resolve()
    raw = str(requested or "").strip()
    not_found = ExperimentError(
        f"Report '{raw}' not found under EXPERIMENTS/branching.")
    if not raw or Path(raw).is_absolute():
        raise not_found
    try:
        resolved = (project / raw).resolve()
    except (OSError, ValueError) as exc:
        raise not_found from exc
    if (not resolved.is_relative_to(root)
            or resolved.suffix.lower() != ".json"
            or not resolved.is_file()):
        raise not_found
    return resolved


def _turn_count(section: Any) -> int:
    turns = section.get("turns") if isinstance(section, dict) else None
    return len(turns) if isinstance(turns, list) else 0


def _report_row(path: Path, project: Path) -> Dict[str, Any]:
    """One listing row; an unreadable report is a row carrying ``error``."""
    row: Dict[str, Any] = {
        "run_id": path.parent.name,
        "topic": "",
        "generated_at": "",
        "path": path.relative_to(project).as_posix(),
        "turns": 0,
        "mean_divergence": None,
    }
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(report, dict):
            raise ValueError("report is not a JSON object")
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        row["error"] = str(exc)
        return row

    branches = report.get("branches")
    divergence = report.get("divergence")
    turns = _turn_count(report.get("baseline"))
    if isinstance(branches, dict):
        turns += sum(_turn_count(branch) for branch in branches.values())
    row.update({
        "run_id": str(report.get("run_id") or row["run_id"]),
        "topic": str(report.get("topic") or ""),
        "generated_at": str(report.get("generated_at") or ""),
        "turns": turns,
        "mean_divergence": (divergence.get("mean_divergence")
                            if isinstance(divergence, dict) else None),
    })
    return row


@router.get("/api/discourse/experiments/reports")
def api_experiment_reports(user_id: str = "", project_id: str = ""):
    """Every branching report under this project, newest first."""
    if not str(user_id).strip() or not str(project_id).strip():
        return _error_response("user_id and project_id are required")
    try:
        project = _project_dir(user_id, project_id).resolve()
    except (OSError, ValueError) as exc:
        return _error_response(str(exc))

    root = project / "EXPERIMENTS" / "branching"
    root_resolved = root.resolve()
    rows: List[Dict[str, Any]] = []
    if root.is_dir():
        for path in sorted(root.glob("*/report.json")):
            try:
                resolved = path.resolve()
            except (OSError, ValueError):
                continue
            if (not resolved.is_relative_to(root_resolved)
                    or not resolved.is_file()):
                continue
            rows.append(_report_row(resolved, project))
    rows.sort(key=lambda row: (row["generated_at"], row["run_id"]),
              reverse=True)
    return JSONResponse({"ok": True, "reports": rows}, headers=_NO_STORE)


@router.get("/api/discourse/experiments/report")
def api_experiment_report(user_id: str = "", project_id: str = "",
                          path: str = ""):
    """One branching report's parsed JSON."""
    if not str(user_id).strip() or not str(project_id).strip():
        return _error_response("user_id and project_id are required")
    try:
        project = _project_dir(user_id, project_id).resolve()
        report_file = resolve_report_path(project, path)
        report = json.loads(report_file.read_text(encoding="utf-8"))
        if not isinstance(report, dict):
            raise ExperimentError(f"Report '{path}' is not a JSON object.")
    except (ExperimentError, OSError, ValueError) as exc:
        return _error_response(str(exc))
    return JSONResponse(
        {"ok": True, "path": report_file.relative_to(project).as_posix(),
         "report": report},
        headers=_NO_STORE)


def shutdown_experiment_runs() -> None:
    """Ask every live experiment to stop (the app's shutdown hook)."""
    ACTIVE.cancel_all()
