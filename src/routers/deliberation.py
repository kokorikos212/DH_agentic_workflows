"""Deliberation run stream, workspace reads, cancellation and shutdown.

``POST /api/discourse/deliberation/run`` streams the engine's §11.1 events as
newline-delimited JSON. The worker thread owns the generator, so a slow or
departed reader never blocks the run: it pushes into a queue the response
drains, and the stream answers a disconnect per the run's ``on_disconnect``
policy. Every rejection before a run exists is a single ``final`` envelope on
the same stream — the browser has one parser for progress and refusal, and a
misspelled field is never a pre-stream 422.

``POST /api/discourse/deliberation/preview`` resolves the same roster and turn
plan without creating a run directory or constructing a provider client, so
the workspace can show persona tabs before the user has an API key or a topic.

``GET /api/discourse/deliberation/personal-log`` reads one agent's §10.4
private log back through the production parser. The run folder and the log
path both come from inputs the workspace controls, so each is contained under
the research vault and the manifest's own roster row, never derived from an
agent id, and every response is uncached.

``POST /api/discourse/deliberation/{run_id}/cancel`` sets only that run's
cancel event; the engine emits its ``stopped`` final at the next checkpoint
while the client is still reading. ``shutdown_deliberation_runs`` is the app's
shutdown hook: it cancels every live run and joins their workers on one shared
grace budget.
"""

from __future__ import annotations

import asyncio
import json
import logging
import queue
import threading
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, AsyncIterator, Dict, Iterator, Optional, Tuple

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse, StreamingResponse

from ..core.streaming import ndjson_rejection, ndjson_response
from ..core.access import authorize_owner, current_user
from ..core.deliberation.artifacts import (
    MANIFEST_NAME,
    parse_personal_log,
)
from ..core.deliberation.control import RunRegistry, RunReservation
from ..core.deliberation.debate_runs import (
    iter_run_folders,
    list_debate_runs,
    read_debate_run,
)
from ..core.deliberation.engine import (
    preview_deliberation,
    run_deliberation,
)
from ..core.deliberation.types import (
    DEFAULT_MAX_CHARS,
    MAX_MAX_CHARS,
    MIN_MAX_CHARS,
    DeliberationError,
    DeliberationOptions,
    PersonalLogParseError,
    RegistryFull,
    RunControl,
    validate_options,
)

logger = logging.getLogger("talos.routers.deliberation")

router = APIRouter()

#: Live runs share one bounded registry; a ninth request is refused on-stream.
REGISTRY = RunRegistry(limit=8)

#: The only keys the start endpoint accepts. A misspelling is rejected by name.
_REQUEST_FIELDS = frozenset({
    "user_id", "project_id", "topic", "scheme", "max_chars",
    "observer_roster", "on_disconnect", "token_accounting",
    "memory_enabled", "apopsis_live", "folder",
})

_NDJSON_HEADERS = {
    "Cache-Control": "no-store",
    "X-Accel-Buffering": "no",
}

#: How often the stream looks for a disconnect when no event is queued.
_POLL_SECONDS = 0.05

#: Synthetic error when a worker stops producing without a terminal envelope.
_NO_FINAL_ERROR = "the deliberation stream ended without a final envelope"

#: The personal-log response is never cached, on success or refusal alike.
_NO_STORE_HEADERS = {"Cache-Control": "no-store"}


@dataclass(frozen=True)
class _RunRequest:
    """One validated run request, ready for the engine."""

    user_id: str
    project_id: str
    topic: str
    scheme: str
    max_chars: int
    options: DeliberationOptions
    folder: str = ""


class _RunBridge:
    """The worker-to-stream queue and its detach switch.

    ``detach`` makes ``push`` a no-op, so a run whose reader is gone finishes
    without accumulating events nobody will ever read.
    """

    def __init__(self) -> None:
        self._events: "queue.Queue[Any]" = queue.Queue()
        self._detached = threading.Event()

    def push(self, event: Dict[str, Any]) -> None:
        if not self._detached.is_set():
            self._events.put(event)

    def finish(self) -> None:
        # One sentinel, even when detached: a consumer that is still reading
        # must learn that the worker will not push anything else.
        self._events.put(_END)

    def detach(self) -> None:
        self._detached.set()

    def get_nowait(self) -> Any:
        return self._events.get_nowait()


class _StreamEnded:
    """The one sentinel the bridge queues after the worker's final push."""

    def __repr__(self) -> str:  # pragma: no cover — debugging aid only
        return "<deliberation stream ended>"


_END = _StreamEnded()

# ── request validation ──────────────────────────────────────────────────────

def _required_text(name: str, value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value.strip()


def _parse_run_fields(
        payload: Any, *, require_topic: bool,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Validate a run/preview body into normalized fields or one error line.

    Both endpoints accept §8.4's exact field set. The preview permits an empty
    topic because it writes nothing; a non-string topic is still refused.
    Everything the engine would reject for the same reason is rejected here,
    with the same wording, so the run endpoint keeps its stream contract.
    """
    try:
        return _validated_run_fields(payload, require_topic=require_topic), None
    except ValueError as exc:
        return None, str(exc)


def _validated_run_fields(
        payload: Any, *, require_topic: bool) -> Dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("request body must be a JSON object")
    unknown = sorted(set(payload) - _REQUEST_FIELDS)
    if unknown:
        raise ValueError(f"unknown request field: {unknown[0]!r}")

    user_id = _required_text("user_id", payload.get("user_id"))
    project_id = _required_text("project_id", payload.get("project_id"))

    if require_topic:
        topic = _required_text("topic", payload.get("topic"))
    else:
        raw_topic = payload.get("topic", "")
        if not isinstance(raw_topic, str):
            raise ValueError("topic must be a string")
        topic = raw_topic.strip()

    scheme = payload.get("scheme", "")
    if not isinstance(scheme, str):
        raise ValueError("scheme must be a string")

    max_chars = payload.get("max_chars", DEFAULT_MAX_CHARS)
    # ``bool`` is an ``int`` subclass; ``True`` is not a character ceiling.
    if isinstance(max_chars, bool) or not isinstance(max_chars, int):
        raise ValueError(f"max_chars must be an integer (got {max_chars!r})")
    # The engine enforces the same range in its own preflight; refusing it
    # here means an out-of-range integer never reserves a registry slot.
    if not MIN_MAX_CHARS <= max_chars <= MAX_MAX_CHARS:
        raise ValueError(
            f"max_chars must be between {MIN_MAX_CHARS} and {MAX_MAX_CHARS} "
            f"(got {max_chars})")

    defaults = DeliberationOptions()
    memory_enabled = payload.get("memory_enabled", defaults.memory_enabled)
    if not isinstance(memory_enabled, bool):
        raise ValueError("memory_enabled must be a bool")
    apopsis_live = payload.get("apopsis_live", defaults.apopsis_live)
    if not isinstance(apopsis_live, bool):
        raise ValueError("apopsis_live must be a bool")
    options = DeliberationOptions(
        observer_roster=payload.get(
            "observer_roster", defaults.observer_roster),
        on_disconnect=payload.get(
            "on_disconnect", defaults.on_disconnect),
        token_accounting=payload.get(
            "token_accounting", defaults.token_accounting),
        memory_enabled=memory_enabled,
        apopsis_live=apopsis_live,
    )
    validate_options(options)
    return {
        "user_id": user_id,
        "project_id": project_id,
        "topic": topic,
        "scheme": scheme,
        "max_chars": max_chars,
        "options": options,
        "folder": str(payload.get("folder") or payload.get("persona_folder") or "").strip(),
    }


def _parse_request(payload: Any) -> _RunRequest:
    """Validate a run body; raise ``ValueError`` before any run exists."""
    fields, error = _parse_run_fields(payload, require_topic=True)
    if error is not None:
        raise ValueError(error)
    return _RunRequest(**fields)


def _rejection(error: str) -> StreamingResponse:
    """A one-line stream envelope for a request the engine never saw."""
    event = {
        "type": "final",
        "ok": False,
        "status": "failed",
        "error": error,
        "turns_completed": 0,
        "warnings": [],
    }

    return ndjson_rejection(event)


# ── worker ──────────────────────────────────────────────────────────────────

def _synthetic_final(
        run_id: Optional[str], turns_completed: int) -> Dict[str, Any]:
    event: Dict[str, Any] = {
        "type": "final",
        "ok": False,
        "status": "failed",
        "error": _NO_FINAL_ERROR,
        "turns_completed": turns_completed,
        "warnings": [],
    }
    if run_id is not None:
        event["run_id"] = run_id
    return event


def _run_worker(
        parsed: _RunRequest,
        reservation: RunReservation,
        bridge: _RunBridge) -> None:
    """Drain one engine run into the bridge; release the slot in finally."""
    run_id: Optional[str] = None
    turns_completed = 0
    saw_final = False
    live = None
    try:
        if parsed.options.apopsis_live:
            try:
                from ..core.apopsis_bridge.live import LiveApopsisSession
                live = LiveApopsisSession(user_id=parsed.user_id)
            except Exception:  # noqa: BLE001 — live is optional; run continues
                logger.exception("[deliberation] live Apopsis is unavailable")
        events = run_deliberation(
            user_id=parsed.user_id,
            project_id=parsed.project_id,
            topic=parsed.topic,
            scheme=parsed.scheme,
            max_chars=parsed.max_chars,
            options=parsed.options,
            control=reservation.control,
            live_apopsis=live,
            folder=parsed.folder,
        )
        for event in events:
            if not isinstance(event, dict):
                continue
            kind = event.get("type")
            if kind == "start":
                candidate = event.get("run_id")
                if isinstance(candidate, str) and candidate:
                    run_id = candidate
                    try:
                        REGISTRY.bind(reservation, run_id)
                    except ValueError:
                        # A run id is server-generated and unique; failing to
                        # bind would only disable /cancel for this stream, so
                        # report it and keep forwarding the events.
                        logger.warning(
                            "[deliberation] cannot bind run %s to its "
                            "reservation", run_id)
            elif kind == "turn":
                turns_completed += 1
            elif kind == "final":
                saw_final = True
            bridge.push(event)
    except Exception:  # noqa: BLE001 — a worker crash must still end the stream
        logger.exception("[deliberation] streamed run failed")
    finally:
        if live is not None:
            try:
                live.close()
            except Exception:  # noqa: BLE001 — the slot still releases
                logger.exception("[deliberation] live Apopsis close failed")
        if not saw_final:
            bridge.push(_synthetic_final(run_id, turns_completed))
        bridge.finish()
        REGISTRY.release(reservation)


# ── the stream ──────────────────────────────────────────────────────────────

def _settle(
        bridge: _RunBridge,
        control: RunControl,
        on_disconnect: str) -> None:
    """Apply the run's disconnect policy exactly once for one stream."""
    control.client_disconnected.set()
    if on_disconnect == "stop" or control.cancel_event.is_set():
        control.cancel_event.set()
    bridge.detach()


async def _stream_events(
        request: Request,
        bridge: _RunBridge,
        control: RunControl,
        on_disconnect: str) -> AsyncIterator[str]:
    """Yield the worker's events as NDJSON until final or disconnect."""
    settled = False

    def _settle_once() -> None:
        nonlocal settled
        if settled:
            return
        settled = True
        _settle(bridge, control, on_disconnect)

    try:
        while True:
            try:
                event = bridge.get_nowait()
            except queue.Empty:
                if await request.is_disconnected():
                    _settle_once()
                    return
                await asyncio.sleep(_POLL_SECONDS)
                continue
            if event is _END:
                return
            yield json.dumps(event, ensure_ascii=False) + "\n"
            if isinstance(event, dict) and event.get("type") == "final":
                return
    except (GeneratorExit, asyncio.CancelledError):
        # Starlette closes the generator when the tab goes away; the policy
        # is the same one an observed disconnect applies. An already-set
        # cancel event marks an explicit Stop rather than a mere transport
        # disconnect.
        _settle_once()
        raise
    finally:
        bridge.detach()


@router.post("/api/discourse/deliberation/run")
async def api_run_deliberation(request: Request,
                               session_user: str = Depends(current_user)):
    """Start one deliberation and stream its events as NDJSON."""
    try:
        payload = await request.json()
    except ValueError:
        return _rejection("request body must be valid JSON")
    if isinstance(payload, dict):
        payload = {**payload, "user_id": session_user}

    try:
        parsed = _parse_request(payload)
    except ValueError as exc:
        return _rejection(str(exc))

    try:
        reservation = REGISTRY.reserve(RunControl(), owner=session_user)
    except RegistryFull as exc:
        return _rejection(str(exc))

    bridge = _RunBridge()
    worker = threading.Thread(
        target=_run_worker,
        args=(parsed, reservation, bridge),
        name=f"deliberation-{reservation.token[:8]}",
        daemon=True,
    )
    try:
        REGISTRY.set_worker(reservation, worker)
        worker.start()
    except Exception:  # noqa: BLE001 — never leak an admitted slot
        REGISTRY.release(reservation)
        raise

    return ndjson_response(
        _stream_events(
            request, bridge, reservation.control,
            parsed.options.on_disconnect)
    )


# ── workspace reads: preview and the private log ───────────────────────────

def _project_vault(user_id: str, project_id: str,
                   folder: str = "") -> Path:
    """Return one project's resolved research vault (or selected persona folder).

    The refusal names the project, not its absolute path: an error string is
    part of the response body, and the browser never needs a filesystem path.
    """
    from ..core.vault.agents import resolve_persona_folder

    try:
        vault_root = resolve_persona_folder(user_id, project_id, folder)
    except (OSError, ValueError) as exc:
        raise ValueError("the project has no research vault") from exc
    if not vault_root.is_dir():
        raise ValueError("the project has no research vault")
    return vault_root.resolve()


def _contained_path(base: Path, relative: str) -> Path:
    """Resolve *relative* under *base*, refusing anything that may escape it.

    Refused: an empty value, an absolute path, a ``..`` part, a backslash, a
    symlink at any component from *base* downward, and a resolved path outside
    *base*. The final component need not exist — a running run's log may not
    have been written yet — and every message avoids the value it refused, so
    an absolute path from a client never comes back in the response.
    """
    if not isinstance(relative, str) or not relative.strip():
        raise ValueError("path must be a non-empty string")
    if "\\" in relative:
        raise ValueError("path must not contain a backslash")
    candidate = Path(relative)
    if candidate.is_absolute():
        raise ValueError("path must be relative")
    if ".." in candidate.parts:
        raise ValueError("path must not contain '..'")

    base_resolved = Path(base).resolve()
    current = base_resolved
    for part in candidate.parts:
        current = current / part
        if current.is_symlink():
            raise ValueError("path must not traverse a symlink")
    try:
        resolved = current.resolve()
    except OSError as exc:
        reason = exc.strerror or "invalid path"
        raise ValueError(f"path cannot be resolved: {reason}") from exc
    if resolved != base_resolved and base_resolved not in resolved.parents:
        raise ValueError("path must stay inside the base folder")
    return resolved


def _resolve_run_folder(vault_root: Path, run_dir: str) -> Path:
    """Contain *run_dir* under the vault and require an existing directory."""
    folder = _contained_path(vault_root, run_dir)
    if not folder.is_dir():
        raise ValueError("run folder does not exist")
    return folder


@router.post("/api/discourse/deliberation/preview")
async def api_deliberation_preview(
        request: Request,
        session_user: str = Depends(current_user)) -> Dict[str, Any]:
    """Resolve the roster and turn plan without a key or a run directory."""
    try:
        payload = await request.json()
    except ValueError:
        return {"ok": False, "error": "request body must be valid JSON"}
    if isinstance(payload, dict):
        payload = {**payload, "user_id": session_user}

    fields, error = _parse_run_fields(payload, require_topic=False)
    if error is not None:
        return {"ok": False, "error": error}

    try:
        preview = preview_deliberation(
            user_id=fields["user_id"],
            project_id=fields["project_id"],
            topic=fields["topic"],
            scheme=fields["scheme"],
            max_chars=fields["max_chars"],
            options=fields["options"],
            folder=fields.get("folder", ""),
        )
    except DeliberationError as exc:
        return {"ok": False, "error": str(exc)}
    return {"ok": True, **preview}


@router.get("/api/discourse/deliberation/personal-log")
def api_personal_log(
    user_id: str = "",
    project_id: str = "",
    run_dir: str = "",
    agent_id: str = "",
    folder: str = "",
    session_user: str = Depends(current_user),
) -> JSONResponse:
    """Read one agent's private log for a completed or running run."""
    headers = dict(_NO_STORE_HEADERS)

    def _fail(error: str) -> JSONResponse:
        return JSONResponse({"ok": False, "error": error}, headers=headers)

    user_id = session_user
    project_id = project_id.strip()
    agent_id = agent_id.strip()
    if not user_id:
        return _fail("user_id must be a non-empty string")
    if not project_id:
        return _fail("project_id must be a non-empty string")
    if not run_dir.strip():
        return _fail("run_dir must be a non-empty string")
    if not agent_id:
        return _fail("agent_id must be a non-empty string")

    def _pending(run_id: str, label: str, role: str,
                 log_path: str) -> JSONResponse:
        return JSONResponse({
            "ok": True,
            "run_id": run_id,
            "agent_id": agent_id,
            "label": label,
            "role": role,
            "log_path": log_path,
            "turns_observed": 0,
            "pending": True,
            "entries": [],
            "rdf": "",
        }, headers=headers)

    try:
        vault_root = _project_vault(user_id, project_id, folder)
    except ValueError as exc:
        return _fail(str(exc))

    try:
        run_folder = _resolve_run_folder(vault_root, run_dir)
    except ValueError as exc:
        return _fail(f"run_dir: {exc}")

    try:
        manifest_file = _contained_path(run_folder, MANIFEST_NAME)
    except ValueError as exc:
        return _fail(f"run.json: {exc}")
    try:
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    except OSError:
        return _fail("run_dir has no readable run.json")
    except ValueError as exc:  # JSONDecodeError is a ValueError
        return _fail(f"run.json is not valid JSON: {exc}")
    if not isinstance(manifest, dict):
        return _fail("run.json must be a JSON object")

    run_id = manifest.get("run_id")
    if not isinstance(run_id, str) or not run_id.strip():
        return _fail("run.json has no run_id")

    # The manifest's own roster row is the only source of a log path; an
    # agent id never becomes a path component here.
    roster = manifest.get("roster")
    rows = roster.get("agents") if isinstance(roster, dict) else None
    if not isinstance(rows, list):
        return _fail("run.json has no roster.agents list")
    row = next(
        (item for item in rows
         if isinstance(item, dict) and item.get("agent_id") == agent_id),
        None)
    if row is None:
        return _fail(f"agent_id {agent_id!r} is not in this run's roster")

    label = row.get("label")
    if not isinstance(label, str) or not label:
        label = agent_id
    role = row.get("role")
    if not isinstance(role, str):
        role = ""

    log_path = row.get("log_path")
    if not isinstance(log_path, str) or not log_path.strip():
        return _fail(f"agent_id {agent_id!r} has no log_path in run.json")
    # Containment runs before any message echoes the value, so a manifest
    # carrying an absolute path never reflects it back.
    try:
        log_file = _contained_path(run_folder, log_path)
    except ValueError as exc:
        return _fail(f"log_path: {exc}")

    status = manifest.get("status")
    if not log_file.is_file():
        if status == "running":
            return _pending(run_id, label, role, log_path)
        return _fail(f"log_path {log_path!r} does not exist")

    try:
        markdown = log_file.read_text(encoding="utf-8")
    except OSError:
        return _fail(f"log_path {log_path!r} is unreadable")
    except UnicodeDecodeError:
        return _fail(f"log_path {log_path!r} is not UTF-8")

    try:
        view = parse_personal_log(markdown)
    except PersonalLogParseError as exc:
        return _fail(f"log_path {log_path!r}: {exc}")

    if status == "running" and not view.entries:
        return _pending(run_id, label, role, log_path)

    return JSONResponse({
        "ok": True,
        "run_id": run_id,
        "agent_id": agent_id,
        "label": label,
        "role": role,
        "log_path": log_path,
        "turns_observed": view.turns_observed,
        "updated": view.updated,
        "pending": False,
        "entries": [asdict(entry) for entry in view.entries],
        "rdf": view.rdf,
    }, headers=headers)


@router.get("/api/discourse/deliberation/runs")
def api_deliberation_runs(
    user_id: str = "",
    project_id: str = "",
    agent_id: str = "",
    folder: str = "",
    session_user: str = Depends(current_user),
) -> JSONResponse:
    """List the runs whose roster includes *agent_id*, newest first.

    The workspace's Private Log dashboard needs a run folder before it can
    call the personal-log read. Runs live under ``<scheme parent>/runs/<id>``
    inside the research vault, so this walks the vault without following
    symlinks and accepts only a regular ``run.json`` whose own
    ``roster.agents`` row names the agent. Every path in the response is
    vault-relative; a malformed or unreachable run is skipped, not raised.
    """
    headers = dict(_NO_STORE_HEADERS)

    def _fail(error: str) -> JSONResponse:
        return JSONResponse({"ok": False, "error": error}, headers=headers)

    user_id = session_user
    project_id = project_id.strip()
    agent_id = agent_id.strip()
    if not user_id:
        return _fail("user_id must be a non-empty string")
    if not project_id:
        return _fail("project_id must be a non-empty string")
    if not agent_id:
        return _fail("agent_id must be a non-empty string")

    try:
        vault_root = _project_vault(user_id, project_id, folder)
    except ValueError as exc:
        return _fail(str(exc))

    runs: list[Dict[str, Any]] = []
    for run_folder, manifest in iter_run_folders(vault_root):
        run_id = manifest.get("run_id")
        if not isinstance(run_id, str) or not run_id.strip():
            continue
        roster = manifest.get("roster")
        rows = roster.get("agents") if isinstance(roster, dict) else None
        if not isinstance(rows, list):
            continue
        row = next(
            (item for item in rows
             if isinstance(item, dict) and item.get("agent_id") == agent_id),
            None)
        if row is None:
            continue

        label = row.get("label")
        if not isinstance(label, str) or not label:
            label = agent_id
        log_path = row.get("log_path")
        if not isinstance(log_path, str) or not log_path.strip():
            log_path = None
        artifacts = manifest.get("artifacts")
        canvas_path = (
            artifacts.get("canvas") if isinstance(artifacts, dict) else None)
        if not isinstance(canvas_path, str) or not canvas_path.strip():
            canvas_path = None
        started_at = manifest.get("started_at")
        status = manifest.get("status")
        topic = manifest.get("topic")
        runs.append({
            "run_dir": run_folder.relative_to(vault_root).as_posix(),
            "run_id": run_id,
            "status": status if isinstance(status, str) else "",
            "started_at": started_at if isinstance(started_at, str) else "",
            "topic": topic if isinstance(topic, str) else "",
            "canvas_path": canvas_path,
            "label": label,
            "log_path": log_path,
        })

    runs.sort(
        key=lambda row: (row["started_at"], row["run_id"]), reverse=True)
    return JSONResponse({"ok": True, "runs": runs}, headers=headers)


@router.get("/api/discourse/deliberation/debate-runs")
def api_deliberation_debate_runs(
    user_id: str = "",
    project_id: str = "",
    folder: str = "",
    session_user: str = Depends(current_user),
) -> JSONResponse:
    """Every saved deliberation run in the project, newest first.

    Unlike ``/runs`` this is not scoped to one agent: the logs browser needs
    the whole project so a finished debate can be reopened without knowing
    which persona observed it.
    """
    headers = dict(_NO_STORE_HEADERS)

    def _fail(error: str) -> JSONResponse:
        return JSONResponse({"ok": False, "error": error}, headers=headers)

    user_id = session_user
    project_id = project_id.strip()
    if not user_id:
        return _fail("user_id must be a non-empty string")
    if not project_id:
        return _fail("project_id must be a non-empty string")
    try:
        vault_root = _project_vault(user_id, project_id, folder)
        runs = list_debate_runs(vault_root)
    except (OSError, ValueError) as exc:
        return _fail(str(exc))
    return JSONResponse({"ok": True, "runs": runs}, headers=headers)


@router.get("/api/discourse/deliberation/debate-run")
def api_deliberation_debate_run(
    user_id: str = "",
    project_id: str = "",
    run_dir: str = "",
    folder: str = "",
    session_user: str = Depends(current_user),
) -> JSONResponse:
    """One saved run in the experiment-log detail shape.

    The snapshot is read from the run folder; a run whose live scoring was off
    or that predates snapshot persistence gets a local snapshot built from its
    saved payload and analysis on first read. Transcripts, receipts and scores
    never leave the vault containment helper.
    """
    headers = dict(_NO_STORE_HEADERS)

    def _fail(error: str) -> JSONResponse:
        return JSONResponse({"ok": False, "error": error}, headers=headers)

    user_id = session_user
    project_id = project_id.strip()
    if not user_id:
        return _fail("user_id must be a non-empty string")
    if not project_id:
        return _fail("project_id must be a non-empty string")
    if not isinstance(run_dir, str) or not run_dir.strip():
        return _fail("run_dir must be a non-empty string")
    try:
        vault_root = _project_vault(user_id, project_id, folder)
        run_folder = _resolve_run_folder(vault_root, run_dir)
        if run_folder.parent.name != "runs":
            raise ValueError("run folder is not under a runs directory")
        payload = read_debate_run(vault_root, run_folder, user_id=user_id)
    except (OSError, ValueError) as exc:
        return _fail(str(exc))
    return JSONResponse(payload, headers=headers)


@router.post("/api/discourse/deliberation/{run_id}/cancel")
def api_cancel_deliberation(run_id: str, request: Request,
                            session_user: str = Depends(current_user)
                            ) -> Dict[str, Any]:
    """Set one live run's cancel event; a finished run is not running."""
    owner = REGISTRY.owner_of(run_id)
    if owner:
        authorize_owner(request, owner, session_user)
    if REGISTRY.cancel(run_id):
        return {"ok": True, "run_id": run_id, "status": "cancelling"}
    return {"ok": False, "run_id": run_id, "status": "not-running"}


def shutdown_deliberation_runs() -> None:
    """Cancel every live run and join its worker (the app's shutdown hook)."""
    REGISTRY.shutdown()
