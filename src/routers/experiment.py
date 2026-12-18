"""Experiment console API: options, preview, overview, run, cancel, log reads.

The run endpoint streams NDJSON and keeps its work inside the response
generator, so closing the terminal closes the run. Everything else is a plain
JSON response with ``Cache-Control: no-store``: a scenario list or log read
must never be served from a stale browser cache.
"""

from __future__ import annotations

import asyncio
import json
import queue
import threading
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Any, AsyncIterator, Callable, Dict, Iterator, Optional, Tuple

import frontmatter
from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse, StreamingResponse

from ..core.access import authorize_owner, current_user

from ..core.streaming import ndjson_rejection, ndjson_response
from ..core.experiment.logbook import (
    list_logs,
    parse_log,
    read_memory_sidecar,
    resolve_log_path,
)
from ..core.experiment.network import (
    GraphTopologyParams,
    NetworkExperimentError,
    create_topology_experiment,
    list_network_experiments,
    list_topology_demos,
    network_apopsis_summary,
    network_log_relative_path,
    prepare_topology_experiment,
    slugify_experiment_id,
    topology_demo,
)
from ..core.experiment.network_live import (
    DEFAULT_NETWORK_SCHEME,
    ensure_network_scheme,
    memory_ready_agent_ids,
    run_live_network,
)
from ..core.experiment.attitude import LikertAxis
from ..core.experiment.config import ExperimentConfig
from ..core.experiment.overview import write_overview
from ..core.experiment.runner import (
    ActiveExperiments,
    ExperimentControl,
    preview_experiment,
    run_experiment,
)
from ..core.experiment.types import DEFAULT_STATEMENT_CHARS, ExperimentError
from ..core.experiment.service import create_experiment_scenario
from ..core.experiment.vault import (
    derive_cast,
    list_scenarios,
    load_schema,
    prepare_plan,
    schema_note_targets,
    vault_root,
)
from ..core.rag.vector_store import memory_count_hint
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
    "user_id", "project_id", "scenario", "schema", "max_chars",
    "deep_thought", "reasoning_depth", "thinking_tier",
    "allow_system1_fatigue", "measure_attitudes", "attitude_axes",
    "folder"})
_SCENARIO_FIELDS = frozenset({
    "user_id", "project_id", "topic", "schema", "cast", "max_chars",
    "folder"})
_BIND_FIELDS = frozenset({
    "user_id", "project_id", "agent_id", "schema", "folder"})
_NETWORK_FIELDS = frozenset({
    "user_id", "project_id", "topology", "num_agents", "seed", "rounds",
    "send_prob", "spy_degree", "seed_passage", "canary_phrase",
    "experiment_id", "k", "rewire_prob", "m_edges", "num_clusters",
    "intra_cluster_prob", "inter_cluster_prob", "antipodal_seeding",
    "source_seed_ids", "target_seed_ids", "target_seed_passage", "folder",
})
_NETWORK_LIVE_FIELDS = _NETWORK_FIELDS | {
    "scheme", "max_chars", "max_output_tokens", "apopsis_live",
    "memory_enabled", "temperature", "deep_thought", "reasoning_depth",
    "thinking_tier", "allow_system1_fatigue", "measure_attitudes",
    "attitude_axes",
}
_NETWORK_STREAM_END = object()
_NETWORK_LIVE_MAX_CHARS = 2000
_NETWORK_LIVE_MIN_CHARS = 20
_NETWORK_LIVE_MAX_TOKENS = 8192
_NETWORK_LIVE_MIN_TOKENS = 32


def _folder_of(payload: Dict[str, Any]) -> str:
    return str(payload.get("folder") or payload.get("persona_folder") or "").strip()


def _vault(user_id: str, project_id: str,
           folder: str = "") -> Tuple[Optional[Path], str]:
    try:
        vault = vault_root(user_id, project_id, folder)
    except (OSError, ValueError) as exc:
        return None, str(exc)
    if not vault.is_dir():
        label = "Persona folder" if str(folder or "").strip() else "Vault path"
        return None, f"{label} '{vault}' not found."
    return vault, ""


def _error_response(error: str) -> JSONResponse:
    return JSONResponse({"ok": False, "error": error}, headers=_NO_STORE)


def _vault_json(vault: Path, relative: str) -> Optional[Any]:
    """Read one vault-relative JSON file, refusing escapes and bad JSON."""
    raw = str(relative or "").strip()
    if not raw or Path(raw).is_absolute():
        return None
    base = Path(vault).resolve()
    try:
        path = (base / raw).resolve()
    except (OSError, ValueError):
        return None
    if not path.is_relative_to(base) or not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _run_in_daemon_thread(
        fn: Callable[[], Any], *, name: str) -> "asyncio.Future[Any]":
    """Run blocking *fn* in a daemon thread and return an awaitable Future.

    ``asyncio.to_thread`` uses the loop's default ThreadPoolExecutor, whose
    non-daemon workers keep the interpreter alive after uvicorn has closed
    the socket when a model load or Qdrant scan is still running.  A one-shot
    daemon thread cannot block shutdown; if the event loop is gone the result
    is simply dropped.
    """
    loop = asyncio.get_running_loop()
    future: "asyncio.Future[Any]" = loop.create_future()

    def runner() -> None:
        try:
            result = fn()
        except BaseException as exc:  # noqa: BLE001 — forwarded to the route
            def fail() -> None:
                if not future.done():
                    future.set_exception(exc)

            try:
                loop.call_soon_threadsafe(fail)
            except RuntimeError:
                pass
        else:
            def succeed() -> None:
                if not future.done():
                    future.set_result(result)

            try:
                loop.call_soon_threadsafe(succeed)
            except RuntimeError:
                pass

    threading.Thread(target=runner, name=name, daemon=True).start()
    return future


def _rejection(error: str) -> StreamingResponse:
    """A one-line NDJSON envelope for a request the runner never saw."""
    event = {
        "type": "final",
        "ok": False,
        "status": "failed",
        "error": error,
        "turns_completed": 0,
    }

    return ndjson_rejection(event)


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
    deep_thought = payload.get("deep_thought")
    if deep_thought is not None and not isinstance(deep_thought, bool):
        return {}, "deep_thought must be a boolean"
    measure_attitudes = payload.get("measure_attitudes", False)
    if not isinstance(measure_attitudes, bool):
        return {}, "measure_attitudes must be a boolean"
    attitude_axes = None
    raw_axes = payload.get("attitude_axes")
    if raw_axes is not None:
        if not isinstance(raw_axes, list):
            return {}, "attitude_axes must be a list"
        try:
            attitude_axes = [LikertAxis.model_validate(item)
                             for item in raw_axes]
        except (TypeError, ValueError) as exc:
            return {}, f"attitude_axes is unusable: {exc}"
    return {
        "user_id": user_id,
        "project_id": project_id,
        "scenario": scenario,
        "schema": schema,
        "max_chars": max_chars,
        "deep_thought": deep_thought,
        "reasoning_depth": str(
            payload.get("reasoning_depth") or "").strip() or None,
        "thinking_tier": str(
            payload.get("thinking_tier") or "").strip() or None,
        "allow_system1_fatigue": bool(
            payload.get("allow_system1_fatigue", False)),
        "measure_attitudes": measure_attitudes,
        "attitude_axes": attitude_axes,
        "folder": _folder_of(payload),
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
            count: Optional[int] = memory_count_hint(user_id, agent.agent_id)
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


def _number_field(payload: Dict[str, Any], key: str, default: Any,
                  *, cast: Any = float) -> Any:
    raw = payload.get(key)
    if raw in (None, ""):
        return default
    try:
        return cast(raw)
    except (TypeError, ValueError) as exc:
        raise NetworkExperimentError(f"{key} must be a number") from exc


def _string_list_field(payload: Dict[str, Any], key: str) -> Tuple[str, ...]:
    raw = payload.get(key)
    if raw in (None, ""):
        return ()
    if isinstance(raw, str):
        raw = [part.strip() for part in raw.split(",") if part.strip()]
    if not isinstance(raw, (list, tuple)):
        raise NetworkExperimentError(f"{key} must be a list of agent ids")
    values = tuple(str(value).strip() for value in raw
                   if str(value).strip())
    if len(set(values)) != len(values):
        raise NetworkExperimentError(f"{key} must be unique")
    return values


@router.post("/api/discourse/experiments/network")
async def api_create_network_experiment(
        request: Request,
        session_user: str = Depends(current_user)):
    """Build and write one topology run from the setup form.

    The default parameters come from the demo specification; a field in the
    request overrides its default. The run is written under
    ``EXPERIMENTS/Networks`` and the demo's scenario note is created if it is
    missing. No model is called.
    """
    try:
        payload = await request.json()
    except ValueError:
        return _error_response("request body must be valid JSON")
    if not isinstance(payload, dict):
        return _error_response("request body must be a JSON object")
    payload = {**payload, "user_id": session_user}
    unknown = sorted(set(payload) - _NETWORK_FIELDS)
    if unknown:
        return _error_response("unknown field(s): " + ", ".join(unknown))

    user_id = str(payload.get("user_id") or "").strip()
    project_id = str(payload.get("project_id") or "").strip()
    if not user_id or not project_id:
        return _error_response("user_id and project_id are required")
    vault, error = _vault(user_id, project_id, _folder_of(payload))
    if vault is None:
        return _error_response(error)

    topology = str(payload.get("topology") or "small_world").strip()
    try:
        demo = topology_demo(topology)
        demo_params = demo.get("params") or {}
        num_agents = _number_field(
            payload, "num_agents", demo["num_agents"], cast=int)
        seed = _number_field(payload, "seed", demo["seed"], cast=int)
        rounds = _number_field(payload, "rounds", demo["rounds"], cast=int)
        send_prob = _number_field(
            payload, "send_prob", demo["send_prob"])
        spy_degree = _number_field(
            payload, "spy_degree", demo["spy_degree"], cast=int)
        k = _number_field(
            payload, "k", demo_params.get("k", 4), cast=int)
        rewire_prob = _number_field(
            payload, "rewire_prob", demo_params.get("rewire_prob", 0.15))
        m_edges = _number_field(
            payload, "m_edges", demo_params.get("m_edges", 2), cast=int)
        num_clusters = _number_field(
            payload, "num_clusters",
            demo_params.get("num_clusters", 2), cast=int)
        intra_cluster_prob = _number_field(
            payload, "intra_cluster_prob",
            demo_params.get("intra_cluster_prob", 0.75))
        inter_cluster_prob = _number_field(
            payload, "inter_cluster_prob",
            demo_params.get("inter_cluster_prob", 0.05))
        antipodal_seeding = payload.get("antipodal_seeding", False)
        if not isinstance(antipodal_seeding, bool):
            raise NetworkExperimentError(
                "antipodal_seeding must be a boolean")
        source_seed_ids = _string_list_field(payload, "source_seed_ids")
        target_seed_ids = _string_list_field(payload, "target_seed_ids")
        target_seed_passage = str(
            payload.get("target_seed_passage") or "").strip()
        seed_passage = str(
            payload.get("seed_passage") or demo["seed_passage"]).strip()
        canary_phrase = str(
            payload.get("canary_phrase") or demo["canary_phrase"]).strip()
        if not seed_passage:
            raise NetworkExperimentError("the seed passage is empty")
        if not canary_phrase:
            raise NetworkExperimentError("the canary phrase is empty")
        experiment_id = slugify_experiment_id(
            str(payload.get("experiment_id")
                or f"{topology}-{uuid.uuid4().hex[:8]}"))
        params = GraphTopologyParams(
            topology=topology,
            seed=seed,
            k=k,
            rewire_prob=rewire_prob,
            m_edges=m_edges,
            num_clusters=num_clusters,
            intra_cluster_prob=intra_cluster_prob,
            inter_cluster_prob=inter_cluster_prob,
        )
        def _build() -> Any:
            from src.config import config as dh_config
            from ..core.agent.identity import agent_library_dir

            return create_topology_experiment(
                vault=vault,
                topology=topology,
                num_agents=num_agents,
                seed=seed,
                rounds=rounds,
                send_prob=send_prob,
                spy_degree=spy_degree,
                seed_passage=seed_passage,
                canary_phrase=canary_phrase,
                experiment_id=experiment_id,
                params=params,
                library_dir=agent_library_dir(user_id),
                project_root=Path(dh_config.project_root),
                eligible_agent_ids=memory_ready_agent_ids(user_id),
                antipodal_seeding=antipodal_seeding,
                source_seed_ids=source_seed_ids,
                target_seed_ids=target_seed_ids,
                target_seed_passage=target_seed_passage,
            )

        # ``memory_ready_agent_ids`` scans the library and may open embedded
        # Qdrant stores; keep that work off the event loop in a daemon
        # thread so it can never block uvicorn's shutdown.
        experiment = await _run_in_daemon_thread(
            _build, name="network-create")
    except (NetworkExperimentError, FileExistsError, OSError,
            ValueError) as exc:
        return _error_response(str(exc))

    return JSONResponse({
        "ok": True,
        "experiment_id": experiment.experiment_id,
        "path": f"EXPERIMENTS/Networks/{experiment.experiment_id}",
        "canvas_path": (
            f"EXPERIMENTS/Networks/{experiment.experiment_id}/Network.canvas"),
        "scenario_path": experiment.scenario_path,
        "topology": experiment.params.get("topology"),
        "log_path": network_log_relative_path(experiment),
        "apopsis": network_apopsis_summary(experiment),
        "summary": {
            "nodes": experiment.metrics["num_nodes"],
            "edges": experiment.metrics["num_edges"],
            "shortcuts": experiment.metrics["shortcuts"],
            "clustering": experiment.metrics["clustering"],
            "rounds": experiment.params["rounds"],
            "final_coverage": experiment.diffusion.final_coverage,
        },
    }, headers=_NO_STORE)


def _live_network_request(
    payload: Any,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Validate the live run body into the fields the topology runner needs."""
    if not isinstance(payload, dict):
        return None, "request body must be a JSON object"
    unknown = sorted(set(payload) - _NETWORK_LIVE_FIELDS)
    if unknown:
        return None, "unknown field(s): " + ", ".join(unknown)

    user_id = str(payload.get("user_id") or "").strip()
    project_id = str(payload.get("project_id") or "").strip()
    if not user_id or not project_id:
        return None, "user_id and project_id are required"
    folder = _folder_of(payload)
    vault, error = _vault(user_id, project_id, folder)
    if vault is None:
        return None, error

    topology = str(payload.get("topology") or "small_world").strip()
    try:
        demo = topology_demo(topology)
        demo_params = demo.get("params") or {}
        num_agents = _number_field(
            payload, "num_agents", demo["num_agents"], cast=int)
        seed = _number_field(payload, "seed", demo["seed"], cast=int)
        rounds = _number_field(payload, "rounds", demo["rounds"], cast=int)
        send_prob = _number_field(
            payload, "send_prob", demo["send_prob"])
        spy_degree = _number_field(
            payload, "spy_degree", demo["spy_degree"], cast=int)
        k = _number_field(payload, "k", demo_params.get("k", 4), cast=int)
        rewire_prob = _number_field(
            payload, "rewire_prob", demo_params.get("rewire_prob", 0.15))
        m_edges = _number_field(
            payload, "m_edges", demo_params.get("m_edges", 2), cast=int)
        num_clusters = _number_field(
            payload, "num_clusters",
            demo_params.get("num_clusters", 2), cast=int)
        intra_cluster_prob = _number_field(
            payload, "intra_cluster_prob",
            demo_params.get("intra_cluster_prob", 0.75))
        inter_cluster_prob = _number_field(
            payload, "inter_cluster_prob",
            demo_params.get("inter_cluster_prob", 0.05))
        antipodal_seeding = payload.get("antipodal_seeding", False)
        if not isinstance(antipodal_seeding, bool):
            raise NetworkExperimentError(
                "antipodal_seeding must be a boolean")
        source_seed_ids = _string_list_field(payload, "source_seed_ids")
        target_seed_ids = _string_list_field(payload, "target_seed_ids")
        target_seed_passage = str(
            payload.get("target_seed_passage") or "").strip()
        seed_passage = str(
            payload.get("seed_passage") or demo["seed_passage"]).strip()
        canary_phrase = str(
            payload.get("canary_phrase") or demo["canary_phrase"]).strip()
        if not seed_passage:
            raise NetworkExperimentError("the seed passage is empty")
        if not canary_phrase:
            raise NetworkExperimentError("the canary phrase is empty")

        raw_max_chars = payload.get("max_chars", 600)
        if isinstance(raw_max_chars, bool):
            raise NetworkExperimentError("max_chars must be an integer")
        try:
            max_chars = int(raw_max_chars)
        except (TypeError, ValueError) as exc:
            raise NetworkExperimentError(
                "max_chars must be an integer") from exc
        if not _NETWORK_LIVE_MIN_CHARS <= max_chars <= _NETWORK_LIVE_MAX_CHARS:
            raise NetworkExperimentError(
                f"max_chars must be between {_NETWORK_LIVE_MIN_CHARS} and "
                f"{_NETWORK_LIVE_MAX_CHARS}")

        raw_max_tokens = payload.get("max_output_tokens")
        max_output_tokens: Optional[int] = None
        if raw_max_tokens not in (None, ""):
            if isinstance(raw_max_tokens, bool):
                raise NetworkExperimentError(
                    "max_output_tokens must be an integer")
            try:
                max_output_tokens = int(raw_max_tokens)
            except (TypeError, ValueError) as exc:
                raise NetworkExperimentError(
                    "max_output_tokens must be an integer") from exc
            if not (_NETWORK_LIVE_MIN_TOKENS <= max_output_tokens
                    <= _NETWORK_LIVE_MAX_TOKENS):
                raise NetworkExperimentError(
                    "max_output_tokens must be between "
                    f"{_NETWORK_LIVE_MIN_TOKENS} and "
                    f"{_NETWORK_LIVE_MAX_TOKENS}")
        apopsis_live = payload.get("apopsis_live", True)
        if not isinstance(apopsis_live, bool):
            raise NetworkExperimentError("apopsis_live must be a bool")
        memory_enabled = payload.get("memory_enabled", True)
        if not isinstance(memory_enabled, bool):
            raise NetworkExperimentError("memory_enabled must be a bool")
        raw_temperature = payload.get("temperature")
        if raw_temperature in (None, ""):
            # Network diffusion benefits from a little controlled variation:
            # at 0.0 the receiver copied the previous turn's syntax.  An
            # explicit value (including 0.0) still wins.
            temperature = 0.35
        elif isinstance(raw_temperature, bool):
            raise NetworkExperimentError("temperature must be a number")
        else:
            try:
                temperature = float(raw_temperature)
            except (TypeError, ValueError) as exc:
                raise NetworkExperimentError(
                    "temperature must be a number") from exc
            if not 0.0 <= temperature <= 2.0:
                raise NetworkExperimentError(
                    "temperature must be between 0 and 2")
        scheme = str(
            payload.get("scheme") or DEFAULT_NETWORK_SCHEME).strip()
        experiment_id = slugify_experiment_id(
            str(payload.get("experiment_id")
                or f"{topology}-{uuid.uuid4().hex[:8]}"))
        deep_thought = payload.get("deep_thought")
        if deep_thought is not None and not isinstance(deep_thought, bool):
            raise NetworkExperimentError("deep_thought must be a boolean")
        thinking_tier = str(
            payload.get("thinking_tier") or "auto").strip().lower()
        if thinking_tier not in {
                "auto", "trivial", "standard", "deliberative"}:
            raise NetworkExperimentError(
                "thinking_tier must be auto, trivial, standard or "
                "deliberative")
        allow_system1_fatigue = payload.get(
            "allow_system1_fatigue", False)
        if not isinstance(allow_system1_fatigue, bool):
            raise NetworkExperimentError(
                "allow_system1_fatigue must be a boolean")
        measure_attitudes = payload.get("measure_attitudes", False)
        if not isinstance(measure_attitudes, bool):
            raise NetworkExperimentError(
                "measure_attitudes must be a boolean")
        attitude_axes = None
        raw_axes = payload.get("attitude_axes")
        if raw_axes is not None:
            if not isinstance(raw_axes, list):
                raise NetworkExperimentError(
                    "attitude_axes must be a list")
            try:
                attitude_axes = [LikertAxis.model_validate(item)
                                 for item in raw_axes]
            except (TypeError, ValueError) as exc:
                raise NetworkExperimentError(
                    f"attitude_axes is unusable: {exc}") from exc
        params = GraphTopologyParams(
            topology=topology,
            seed=seed,
            k=k,
            rewire_prob=rewire_prob,
            m_edges=m_edges,
            num_clusters=num_clusters,
            intra_cluster_prob=intra_cluster_prob,
            inter_cluster_prob=inter_cluster_prob,
        )
    except (NetworkExperimentError, ValueError) as exc:
        return None, str(exc)

    return {
        "user_id": user_id,
        "project_id": project_id,
        "folder": folder,
        "vault": vault,
        "topology": topology,
        "num_agents": num_agents,
        "seed": seed,
        "rounds": rounds,
        "send_prob": send_prob,
        "spy_degree": spy_degree,
        "seed_passage": seed_passage,
        "canary_phrase": canary_phrase,
        "antipodal_seeding": antipodal_seeding,
        "source_seed_ids": source_seed_ids,
        "target_seed_ids": target_seed_ids,
        "target_seed_passage": target_seed_passage,
        "experiment_id": experiment_id,
        "params": params,
        "scheme": scheme,
        "max_chars": max_chars,
        "max_output_tokens": max_output_tokens,
        "apopsis_live": apopsis_live,
        "memory_enabled": memory_enabled,
        "temperature": temperature,
        "deep_thought": deep_thought,
        "reasoning_depth": str(
            payload.get("reasoning_depth") or "").strip() or None,
        "thinking_tier": thinking_tier,
        "allow_system1_fatigue": allow_system1_fatigue,
        "measure_attitudes": measure_attitudes,
        "attitude_axes": attitude_axes,
    }, None


@router.post("/api/discourse/experiments/network/run")
async def api_run_live_network(
        request: Request,
        session_user: str = Depends(current_user)):
    """Run one live diffusion and stream passages plus Apopsis snapshots.

    Unlike the synchronous ``/network`` builder, every sending agent makes a
    provider call. The stream has the same envelope vocabulary as the
    multi-agent deliberation panel (``status``, ``start``, ``turn_start``,
    ``turn``, ``apopsis``, ``final``), so the panel can render both kinds of
    run. Preparation runs in the daemon worker thread after an immediate
    ``status`` envelope: a cold embedding load or a large archive ingest can
    take minutes without freezing the stream or the event loop.
    """
    try:
        payload = await request.json()
    except ValueError:
        return _rejection("request body must be valid JSON")
    if isinstance(payload, dict):
        payload = {**payload, "user_id": session_user}

    fields, error = _live_network_request(payload)
    if fields is None:
        return _rejection(error or "invalid request")

    run_id = fields["experiment_id"]
    control = ExperimentControl()
    if not ACTIVE.register(run_id, control, owner=session_user):
        return _rejection("too many live experiments")

    events: "queue.Queue[Any]" = queue.Queue()
    detached = threading.Event()

    # Announce memory initialization immediately when retrieval is active.
    # The stream is returned before any library scan, Qdrant open, or
    # embedding-model load, so the UI renders a live status instead of an
    # apparently frozen request.
    memory_status_sent = False
    if fields["memory_enabled"]:
        try:
            from ..core.rag.settings import RagSettings

            if RagSettings.from_env().enabled:
                events.put({"type": "status", "phase": "initializing_memory"})
                memory_status_sent = True
        except Exception:  # noqa: BLE001 — status is advisory
            pass

    def worker() -> None:
        final: Dict[str, Any] = {
            "type": "final",
            "ok": False,
            "status": "failed",
            "run_id": run_id,
            "turns_completed": 0,
            "error": "the live diffusion worker ended unexpectedly",
            "warnings": [],
        }
        conversation = None

        def push(event: Dict[str, Any]) -> None:
            if conversation is not None and event.get("type") == "turn":
                turn = event.get("turn") or {}
                rag = event.get("rag") or {}
                try:
                    conversation.add_turn(
                        role="assistant",
                        text=str(turn.get("reply") or ""),
                        agent_id=str(turn.get("agent_id") or ""),
                        label=str(turn.get("label") or ""),
                        deep_thought=event.get("deep_thought"),
                        rag={"reason": rag.get("reason", ""),
                             "query": rag.get("query", ""),
                             "effective_query": rag.get(
                                 "effective_query", ""),
                             "chunk_ids": list(
                                 rag.get("chunk_ids") or [])})
                except Exception:  # noqa: BLE001 — never stop the stream
                    pass
            if not detached.is_set():
                events.put(event)

        try:
            if control.cancel_event.is_set():
                final = {
                    "type": "final", "ok": True, "status": "stopped",
                    "run_id": run_id, "turns_completed": 0,
                    "warnings": ["stopped before preparing the run"],
                }
                return

            def _prepare_live() -> Tuple[Any, Any, str]:
                from src.config import config as dh_config
                from ..core.agent.identity import agent_library_dir

                prepared = prepare_topology_experiment(
                    vault=fields["vault"],
                    topology=fields["topology"],
                    num_agents=fields["num_agents"],
                    seed=fields["seed"],
                    rounds=fields["rounds"],
                    send_prob=fields["send_prob"],
                    spy_degree=fields["spy_degree"],
                    seed_passage=fields["seed_passage"],
                    canary_phrase=fields["canary_phrase"],
                    experiment_id=fields["experiment_id"],
                    params=fields["params"],
                    library_dir=agent_library_dir(fields["user_id"]),
                    project_root=Path(dh_config.project_root),
                    live_passages=True,
                    eligible_agent_ids=memory_ready_agent_ids(
                        fields["user_id"]),
                    antipodal_seeding=fields["antipodal_seeding"],
                    source_seed_ids=fields["source_seed_ids"],
                    target_seed_ids=fields["target_seed_ids"],
                    target_seed_passage=fields["target_seed_passage"],
                )
                resolved_scheme, resolved_path = ensure_network_scheme(
                    fields["vault"], fields["scheme"])
                return prepared, resolved_scheme, resolved_path

            try:
                prepared, scheme, scheme_path = _prepare_live()
            except (NetworkExperimentError, FileExistsError, OSError,
                    ValueError) as exc:
                final = {
                    "type": "final", "ok": False, "status": "failed",
                    "run_id": run_id, "turns_completed": 0,
                    "error": str(exc), "warnings": [],
                }
                return
            if control.cancel_event.is_set():
                final = {
                    "type": "final", "ok": True, "status": "stopped",
                    "run_id": run_id, "turns_completed": 0,
                    "warnings": ["stopped before the first turn"],
                }
                return

            # The diffusion transcript mirrors the standard deliberation log:
            # one JSON + Obsidian Markdown pair under Verse/conversations_log,
            # flushed after every completed turn.
            try:
                from ..core.telemetry.conversation_store import ConversationLog

                conversation = ConversationLog(
                    user_id=fields["user_id"],
                    project_id=fields["project_id"],
                    conversation_id=run_id, kind="network_diffusion",
                    title=f"{fields['topology']} diffusion · {run_id}",
                    cognitive_mode="SYSTEM_2",
                    deep_thought_enabled=bool(
                        fields.get("deep_thought", True)),
                    metadata={"topology": fields["topology"],
                              "scheme": fields["scheme"],
                              "experiment_config":
                                  ExperimentConfig.for_run(
                                      deep_thought=fields.get(
                                          "deep_thought"),
                                      reasoning_depth=fields.get(
                                          "reasoning_depth"),
                                      thinking_tier=fields.get(
                                          "thinking_tier"),
                                      allow_system1_fatigue=fields.get(
                                          "allow_system1_fatigue", False),
                                      measure_attitudes=fields.get(
                                          "measure_attitudes", False),
                                      attitude_axes=fields.get(
                                          "attitude_axes")).to_dict()},
                )
            except Exception:  # noqa: BLE001 — transcript logging is not the run
                conversation = None

            final = run_live_network(
                prepared=prepared,
                user_id=fields["user_id"],
                scheme=scheme,
                scheme_path=scheme_path,
                max_chars=fields["max_chars"],
                max_output_tokens=fields["max_output_tokens"],
                live_apopsis=fields["apopsis_live"],
                memory_enabled=fields["memory_enabled"],
                temperature=fields["temperature"],
                push=push,
                cancel_event=control.cancel_event,
                announce_status=not memory_status_sent,
                experiment_config=ExperimentConfig.for_run(
                    deep_thought=fields.get("deep_thought"),
                    reasoning_depth=fields.get("reasoning_depth"),
                    thinking_tier=fields.get("thinking_tier"),
                    allow_system1_fatigue=fields.get(
                        "allow_system1_fatigue", False),
                    measure_attitudes=fields.get(
                        "measure_attitudes", False),
                    attitude_axes=fields.get("attitude_axes")),
            )
        except Exception as exc:  # noqa: BLE001 — always answer the stream
            final = {
                "type": "final",
                "ok": False,
                "status": "failed",
                "run_id": run_id,
                "turns_completed": 0,
                "error": str(exc),
                "warnings": [],
            }
        finally:
            if conversation is not None:
                try:
                    conversation.metadata["status"] = str(
                        final.get("status") or "complete")
                    conversation.metadata["turns_completed"] = int(
                        final.get("turns_completed") or 0)
                    final["conversation"] = conversation.save()
                except Exception:  # noqa: BLE001 — transcript is not the run
                    pass
            try:
                push(final)
            finally:
                events.put(_NETWORK_STREAM_END)
                ACTIVE.release(run_id)

    threading.Thread(
        target=worker, name=f"network-live-{run_id[:24]}", daemon=True,
    ).start()

    async def stream() -> AsyncIterator[str]:
        try:
            while True:
                try:
                    event = events.get_nowait()
                except queue.Empty:
                    if await request.is_disconnected():
                        detached.set()
                        control.cancel()
                        return
                    await asyncio.sleep(0.05)
                    continue
                if event is _NETWORK_STREAM_END:
                    return
                yield json.dumps(event, ensure_ascii=False) + "\n"
                if isinstance(event, dict) and event.get("type") == "final":
                    detached.set()
                    return
        except (GeneratorExit, asyncio.CancelledError):
            detached.set()
            control.cancel()
            raise

    return ndjson_response(stream())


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
        "folder": _folder_of(payload),
    }, ""


@router.get("/api/discourse/experiments/options")
def api_experiment_options(user_id: str = "", project_id: str = "",
                           folder: str = "",
                           session_user: str = Depends(current_user)):
    """Scenarios, schema canvases, small-world runs and castable agents."""
    user_id = session_user
    vault, error = _vault(user_id, project_id, folder)
    if vault is None:
        return _error_response(error)
    schemas = [canvas for canvas in list_canvases(vault)
               if str(canvas.get("path", "")).startswith(
                   "EXPERIMENTS/Schemas/")
               and not canvas.get("draft")]
    # Ensures the four demo scenario notes before the scenario list is read,
    # so a freshly opened console can select them in the same response.
    topologies = list_topology_demos(vault)
    return JSONResponse(
        {"ok": True, "scenarios": list_scenarios(vault), "schemas": schemas,
         "networks": list_network_experiments(vault),
         "topologies": topologies,
         "agents": _agent_rows(user_id, vault)},
        headers=_NO_STORE)


@router.get("/api/discourse/experiments/schema")
def api_experiment_schema(user_id: str = "", project_id: str = "",
                          schema: str = "", folder: str = "",
                          session_user: str = Depends(current_user)):
    """The cast and pass chain of one schema canvas, without a scenario.

    The console uses this to show the exact cast a drawn schema implies and
    to prefill the "New experiment" form.  It is a read-only counterpart to
    preview: it never needs a topic note and never calls a model.
    """
    user_id = session_user
    vault, error = _vault(user_id, project_id, folder)
    if vault is None:
        return _error_response(error)
    if not str(schema or "").strip():
        return _error_response("schema is required")
    try:
        plan = load_schema(vault, schema, user_id=user_id)
        cast = derive_cast(plan)
    except (ExperimentError, CanvasParseError, FileNotFoundError,
            OSError, ValueError) as exc:
        return _error_response(str(exc))
    closed_loop = (cast[-1].agent_id, cast[0].agent_id) in plan.edges
    return JSONResponse(
        {
            "ok": True,
            "name": plan.name,
            "path": plan.path,
            "sha256": plan.sha256,
            "agents": [
                {
                    "agent_id": agent.agent_id,
                    "label": agent.label,
                    "note_path": agent.note_path,
                    "model": agent.model,
                    "temperature": agent.temperature,
                }
                for agent in cast
            ],
            "edges": [list(edge) for edge in plan.edges],
            "closed_loop": closed_loop,
        },
        headers=_NO_STORE)


@router.get("/api/discourse/experiments/topologies")
def api_topology_demos(user_id: str = "", project_id: str = "",
                       folder: str = "",
                       session_user: str = Depends(current_user)):
    """The four demonstration topologies and their default scenarios."""
    user_id = session_user
    vault, error = _vault(user_id, project_id, folder)
    if vault is None:
        return _error_response(error)
    return JSONResponse(
        {"ok": True, "topologies": list_topology_demos(vault)},
        headers=_NO_STORE)


@router.get("/api/discourse/experiments/networks")
def api_network_experiments(user_id: str = "", project_id: str = "",
                            folder: str = "",
                            session_user: str = Depends(current_user)):
    """The vault's small-world runs, newest first, for the setup table."""
    user_id = session_user
    vault, error = _vault(user_id, project_id, folder)
    if vault is None:
        return _error_response(error)
    return JSONResponse(
        {"ok": True, "networks": list_network_experiments(vault)},
        headers=_NO_STORE)


@router.post("/api/discourse/experiments/scenario")
async def api_create_experiment_scenario(
        request: Request,
        session_user: str = Depends(current_user)):
    """Write the ad-hoc topic note for the form's three inputs.

    Binding notes for library-only agents are written before validation, at
    the spot the schema canvas points to, so the schema can resolve them;
    the scenario note itself is written only after the cast matches.
    """
    try:
        payload = await request.json()
    except ValueError:
        return _error_response("request body must be valid JSON")
    if isinstance(payload, dict):
        payload = {**payload, "user_id": session_user}

    fields, error = _parse_scenario_request(payload)
    if error:
        return _error_response(error)

    vault, vault_error = _vault(
        fields["user_id"], fields["project_id"], fields.get("folder", ""))
    if vault is None:
        return _error_response(vault_error)

    try:
        created = create_experiment_scenario(
            fields["user_id"],
            fields["project_id"],
            topic=fields["topic"],
            schema=fields["schema"],
            cast=fields["cast"],
            max_chars=fields["max_chars"],
            folder=fields.get("folder", ""),
        )
    except (ExperimentError, AgentPromptError, CanvasParseError,
            FileNotFoundError, OSError, ValueError) as exc:
        return _error_response(str(exc))
    return JSONResponse(
        {"ok": True, "path": created["path"]}, headers=_NO_STORE)


@router.post("/api/discourse/experiments/agents/bind")
async def api_bind_experiment_agent(
        request: Request,
        session_user: str = Depends(current_user)):
    """Write the vault binding note for one library-only agent."""
    try:
        payload = await request.json()
    except ValueError:
        return _error_response("request body must be valid JSON")
    if not isinstance(payload, dict):
        return _error_response("request body must be a JSON object")
    payload = {**payload, "user_id": session_user}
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

    folder = _folder_of(payload)
    vault, vault_error = _vault(user_id, project_id, folder)
    if vault is None:
        return _error_response(vault_error)
    try:
        targets = schema_note_targets(vault, schema) if schema else {}
        path = ensure_binding_note(user_id, project_id, agent_id,
                                   note_path=targets.get(agent_id),
                                   folder=folder)
        relative = path.resolve().relative_to(vault.resolve()).as_posix()
    except (AgentPromptError, OSError, ValueError) as exc:
        return _error_response(str(exc))
    return JSONResponse({"ok": True, "path": relative}, headers=_NO_STORE)


@router.get("/api/discourse/experiments/preview")
def api_experiment_preview(user_id: str = "", project_id: str = "",
                           scenario: str = "", schema: str = "",
                           max_chars: int = 0, folder: str = "",
                           session_user: str = Depends(current_user)):
    """Validate the pair and describe the chain without calling a model."""
    user_id = session_user
    result = preview_experiment(
        user_id=user_id, project_id=project_id, scenario=scenario,
        schema=schema, max_chars=None if max_chars <= 0 else max_chars,
        folder=folder)
    return JSONResponse(result, headers=_NO_STORE)


@router.post("/api/discourse/experiments/overview")
async def api_experiment_overview(
        request: Request,
        session_user: str = Depends(current_user)):
    """Write the derived overview canvas for the selected scenario/schema."""
    try:
        payload = await request.json()
    except ValueError:
        return _error_response("request body must be valid JSON")
    if isinstance(payload, dict):
        payload = {**payload, "user_id": session_user}

    fields, error = _parse_request(payload)
    if error:
        return _error_response(error)

    try:
        vault, vault_error = _vault(
            fields["user_id"], fields["project_id"], fields.get("folder", ""))
        if vault is None:
            raise ExperimentError(vault_error)
        plan = prepare_plan(fields["user_id"], fields["project_id"],
                            fields["scenario"], fields["schema"],
                            fields["max_chars"],
                            folder=fields.get("folder", ""))
        path = write_overview(vault, plan)
    except (ExperimentError, CanvasParseError, FileNotFoundError, OSError,
            ValueError) as exc:
        return _error_response(str(exc))
    return JSONResponse(
        {"ok": True, "path": path.relative_to(vault).as_posix()},
        headers=_NO_STORE)


@router.post("/api/discourse/experiments/run")
async def api_run_experiment(
        request: Request,
        session_user: str = Depends(current_user)):
    """Start one lap and stream start/phase/append/turn/final envelopes."""
    try:
        payload = await request.json()
    except ValueError:
        return _rejection("request body must be valid JSON")
    if isinstance(payload, dict):
        payload = {**payload, "user_id": session_user}

    fields, error = _parse_request(payload)
    if error:
        return _rejection(error)

    run_id = uuid.uuid4().hex[:12]
    control = ExperimentControl()
    if not ACTIVE.register(run_id, control, owner=session_user):
        return _rejection("too many live experiments")

    config = ExperimentConfig.for_run(
        deep_thought=fields.get("deep_thought"),
        reasoning_depth=fields.get("reasoning_depth"),
        thinking_tier=fields.get("thinking_tier"),
        allow_system1_fatigue=fields.get("allow_system1_fatigue", False),
        measure_attitudes=fields.get("measure_attitudes", False),
        attitude_axes=fields.get("attitude_axes"))

    def generate() -> Iterator[str]:
        try:
            for event in run_experiment(
                    user_id=fields["user_id"],
                    project_id=fields["project_id"],
                    scenario=fields["scenario"],
                    schema=fields["schema"],
                    max_chars=fields["max_chars"],
                    folder=fields.get("folder", ""),
                    run_id=run_id,
                    control=control,
                    active=ACTIVE,
                    experiment_config=config):
                yield json.dumps(event, ensure_ascii=False) + "\n"
        finally:
            ACTIVE.release(run_id)

    return ndjson_response(generate())


@router.post("/api/discourse/experiments/{run_id}/cancel")
def api_cancel_experiment(run_id: str, request: Request,
                          session_user: str = Depends(current_user)
                          ) -> Dict[str, Any]:
    """Set one live run's cancel event; a finished run is not running."""
    owner = ACTIVE.owner_of(run_id)
    if owner:
        authorize_owner(request, owner, session_user)
    if ACTIVE.cancel(run_id):
        return {"ok": True, "run_id": run_id, "status": "stopping"}
    return {"ok": False, "run_id": run_id, "status": "not-running"}


@router.get("/api/discourse/experiments/logs")
def api_experiment_logs(user_id: str = "", project_id: str = "",
                        folder: str = "",
                        session_user: str = Depends(current_user)):
    """Every experiment log, newest run first."""
    user_id = session_user
    vault, error = _vault(user_id, project_id, folder)
    if vault is None:
        return _error_response(error)
    return JSONResponse(
        {"ok": True, "logs": [asdict(row) for row in list_logs(vault)]},
        headers=_NO_STORE)


@router.get("/api/discourse/experiments/log")
def api_experiment_log(user_id: str = "", project_id: str = "",
                       path: str = "", folder: str = "",
                       session_user: str = Depends(current_user)):
    """One log's raw Markdown plus its parsed runs."""
    user_id = session_user
    vault, error = _vault(user_id, project_id, folder)
    if vault is None:
        return _error_response(error)
    try:
        log_file = resolve_log_path(vault, path)
        raw = log_file.read_text(encoding="utf-8")
        summary = parse_log(log_file, vault)
        memory = read_memory_sidecar(log_file)
    except (ExperimentError, OSError, ValueError) as exc:
        return _error_response(str(exc))

    try:
        metadata = frontmatter.load(log_file).metadata or {}
    except Exception:  # noqa: BLE001 — the raw log is still readable
        metadata = {}
    experiment_id = str(metadata.get("experiment_id") or "").strip()
    snapshot = _vault_json(
        vault, str(metadata.get("apopsis_snapshot") or ""))
    apopsis = None
    if isinstance(snapshot, dict):
        apopsis = {
            "snapshot": snapshot,
            "receipt": _vault_json(
                vault, str(metadata.get("apopsis_receipt") or "")),
            "scores": _vault_json(
                vault, str(metadata.get("apopsis_scores") or "")),
        }
    return JSONResponse(
        {"ok": True, "path": summary.path, "raw": raw,
         "runs": [asdict(run) for run in summary.runs],
         "memory": memory, "memory_available": bool(memory),
         "experiment_id": experiment_id or None,
         "apopsis": apopsis},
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
def api_experiment_reports(user_id: str = "", project_id: str = "",
                           session_user: str = Depends(current_user)):
    """Every branching report under this project, newest first."""
    user_id = session_user
    if not str(user_id).strip() or not str(project_id).strip():
        return _error_response("user_id and project_id are required")
    from ..core.vault.repository import resolve_reports_base

    try:
        base, root = resolve_reports_base(user_id, project_id)
        root_resolved = root.resolve()
    except (OSError, ValueError) as exc:
        return _error_response(str(exc))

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
            rows.append(_report_row(resolved, base))
    rows.sort(key=lambda row: (row["generated_at"], row["run_id"]),
              reverse=True)
    return JSONResponse({"ok": True, "reports": rows}, headers=_NO_STORE)


@router.get("/api/discourse/experiments/report")
def api_experiment_report(user_id: str = "", project_id: str = "",
                          path: str = "",
                          session_user: str = Depends(current_user)):
    """One branching report's parsed JSON."""
    user_id = session_user
    if not str(user_id).strip() or not str(project_id).strip():
        return _error_response("user_id and project_id are required")
    from ..core.vault.repository import resolve_reports_base

    try:
        base, _root = resolve_reports_base(user_id, project_id)
        report_file = resolve_report_path(base, path)
        report = json.loads(report_file.read_text(encoding="utf-8"))
        if not isinstance(report, dict):
            raise ExperimentError(f"Report '{path}' is not a JSON object.")
    except (ExperimentError, OSError, ValueError) as exc:
        return _error_response(str(exc))
    return JSONResponse(
        {"ok": True, "path": report_file.relative_to(base).as_posix(),
         "report": report},
        headers=_NO_STORE)


def shutdown_experiment_runs() -> None:
    """Ask every live experiment to stop (the app's shutdown hook)."""
    ACTIVE.cancel_all()
