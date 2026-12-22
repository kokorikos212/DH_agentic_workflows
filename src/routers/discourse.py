"""Discourse analytics endpoints: synthesis, SPARQL, divergence, health."""

import json
import logging
import os
import re
import tempfile
import time
import uuid
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Body, Depends, File, Form, Request, Response
from fastapi import UploadFile
from fastapi.responses import (
    FileResponse,
    JSONResponse,
    StreamingResponse,
)
from rdflib.namespace import RDF

from ..core.discourse_graph import (
    PRESET_QUERIES,
    build_discourse_graph,
    coerce_genre,
    detect_discourse_genre,
    evaluate_presets,
    execute_query,
    health_fields,
    reveal_user_graph,
    save_user_graph,
    ttl_to_graph_json,
)
from ..core.discourse_graph.plurals_integration import build_screen_graph
from ..core.streaming import ndjson_response
from ..core.telemetry import log_pipeline
from ..core.access import (
    authorize_owner,
    current_user,
    host_only_user,
)
from ..core.agent.sparql_assistant import (
    SPARQL_TOOLBASE,
    ask_sparql_assistant,
)
from ..core.agent.identity import agent_library_dir
from ..core.experiment.network import (
    NetworkExperimentError,
    demo_graph_payload,
    load_network_graph,
)
from ..core.experiment.network_live import memory_ready_agent_ids
from ..core.vault.canvas_parser import (
    CanvasParseError,
    ObsidianCanvasParser,
    list_canvases,
    resolve_canvas_file,
)
from ..core.vault.parser import TALOS_WF, ObsidianWorkflowParser

logger = logging.getLogger("talos.routers.discourse")

router = APIRouter()

_NO_STORE = {"Cache-Control": "no-store"}


def _overlay_canonical_prompts(vault_path: Path, user_id: str,
                               nodes: Any, *, id_key: str) -> None:
    """Resolve binding notes to their canonical prompt for the inspector.

    A project vault holds binding notes whose body names the canonical record
    (``agents/<id>/agent.md``).  The chat path resolves that pointer; the
    graph and canvas payloads must resolve it too, or the prompt inspector
    shows the pointer sentence instead of the real system prompt.

    ``resolve_agent_note`` is the same lookup the chat and prompt editor use,
    so a canonical card wins over a same-id vault note here exactly as it
    does for a run.  Invalid ids and unreadable cards are skipped; the node
    keeps the value the parser produced.
    """
    if not str(user_id or "").strip() or not isinstance(nodes, list):
        return
    from ..core.vault.agents import AgentPromptError, resolve_agent_note

    cache: Dict[str, Any] = {}
    for node in nodes:
        if not isinstance(node, dict):
            continue
        agent_id = str(node.get(id_key) or "").strip()
        if not agent_id:
            continue
        if agent_id not in cache:
            try:
                cache[agent_id] = resolve_agent_note(
                    user_id, agent_id, vault_path)
            except (AgentPromptError, OSError):
                cache[agent_id] = None
        resolved = cache[agent_id]
        if resolved is None:
            continue
        node["label"] = resolved.label
        node["model"] = resolved.model
        node["pipeline"] = resolved.pipeline
        node["systemPrompt"] = resolved.system_prompt


@router.post("/api/triage")
def api_triage(payload: Dict[str, Any] = Body(...),
               session_user: str = Depends(current_user)):
    """Classify a corpus before synthesis. Deterministic; no model call."""
    text = payload.get("text", "")
    if not isinstance(text, str) or not text.strip():
        return {"ok": False, "error": "A non-empty 'text' string is required."}
    return {"ok": True, "genre": detect_discourse_genre(text).value}


def _synthesize_log(event: str, audit_id: str,
                    data: Optional[Dict[str, Any]] = None,
                    *, level: str = "info") -> None:
    """Emit one Screen 3 synthesis audit row to the telemetry log dock."""

    row: Dict[str, Any] = {"audit_id": audit_id}
    if data:
        row.update(data)
    try:
        log_pipeline(event, row, level=level)
    except Exception:  # noqa: BLE001 - telemetry must not break synthesis
        logger.debug("synthesis telemetry emit failed", exc_info=True)


@router.post("/api/synthesize_graph")
def api_synthesize(payload: Dict[str, Any] = Body(...),
                   session_user: str = Depends(current_user)):
    """Queue one graph-synthesis job and return its id immediately (HTTP 202).

    The pipeline can run for many minutes on a slow model endpoint.  A
    synchronous request used to be aborted by the browser's two-minute timeout
    while the worker kept running; jobs now persist their progress and final
    TTL/HTML to disk and are polled via ``GET /api/synthesis-status/{job_id}``.
    """
    from ..core.synthesis_jobs import (
        enqueue_synthesis_job,
        submit_synthesis_job,
    )

    started = time.perf_counter()
    audit_id = f"pg_{uuid.uuid4().hex[:12]}"
    raw_genre = payload.get("genre")
    genre = coerce_genre(raw_genre)
    text_value = payload.get("text", "")
    text = text_value if isinstance(text_value, str) else ""
    raw_engine = payload.get("engine") or "legacy"
    engine = str(raw_engine).strip().lower()
    project_id = str(payload.get("project_id", "assembly_deliberation"))
    metadata = (payload.get("metadata")
                if isinstance(payload.get("metadata"), dict) else None)
    resolved_genre = (genre if genre is not None
                      else detect_discourse_genre(text))
    request_log: Dict[str, Any] = {
        "engine": engine,
        "raw_engine": str(raw_engine),
        "requested_genre": str(raw_genre) if raw_genre is not None else "",
        "detected_genre": resolved_genre.value,
        "text_chars": len(text),
        "has_metadata": bool(metadata),
        "metadata_keys": sorted(str(key) for key in (metadata or {}).keys()),
        "requested_model": str(payload.get("model") or ""),
        "user_id": session_user,
        "project_id": project_id,
    }

    if raw_genre is not None and genre is None:
        error = (f"Unknown genre: {raw_genre!r}. Expected one of "
                 "resolution, deliberation, statement.")
        _synthesize_log("plurals_graph_screen_request", audit_id, request_log)
        _synthesize_log("plurals_graph_screen_failed", audit_id, {
            "phase": "genre_validation",
            "error_type": "ValueError",
            "error": error,
            "elapsed_ms": round((time.perf_counter() - started) * 1000, 1),
        }, level="warn")
        return {"ok": False, "error": error}
    if engine not in {"legacy", "plurals"}:
        error = (f"Unknown synthesis engine: {raw_engine!r}. "
                 "Expected 'plurals' or 'legacy'.")
        _synthesize_log("plurals_graph_screen_request", audit_id, request_log)
        _synthesize_log("plurals_graph_screen_failed", audit_id, {
            "phase": "engine_validation",
            "error_type": "ValueError",
            "error": error,
            "elapsed_ms": round((time.perf_counter() - started) * 1000, 1),
        }, level="warn")
        return {"ok": False, "error": error}
    if not text.strip():
        error = "A non-empty 'text' string is required."
        _synthesize_log("plurals_graph_screen_request", audit_id, request_log)
        _synthesize_log("plurals_graph_screen_failed", audit_id, {
            "phase": "text_validation",
            "error_type": "ValueError",
            "error": error,
            "elapsed_ms": round((time.perf_counter() - started) * 1000, 1),
        }, level="warn")
        return {"ok": False, "error": error}

    job = submit_synthesis_job(
        user_id=session_user,
        project_id=project_id,
        text=text,
        genre=resolved_genre.value,
        engine=engine,
        requested_model=str(payload.get("model") or ""),
        metadata=metadata,
        audit_id=audit_id,
        enqueue=False,
    )
    job_id = str(job["job_id"])
    _synthesize_log("plurals_graph_screen_request", job_id, {
        **request_log,
        "job_id": job_id,
        "deduplicated": bool(job.get("deduplicated")),
    })
    if not job.get("deduplicated"):
        enqueue_synthesis_job(job_id)
    return JSONResponse(status_code=202, content={
        "ok": True,
        "job_id": job_id,
        "audit_id": job_id,
        "status": job.get("status", "pending"),
        "progress_step": job.get("progress_step", "queued"),
        "progress_label": job.get("progress_label", ""),
        "deduplicated": bool(job.get("deduplicated")),
        "status_url": f"/api/synthesis-status/{job_id}",
    })


@router.get("/api/synthesis-status/{job_id}")
def api_synthesis_status(job_id: str,
                         session_user: str = Depends(current_user)):
    """Return progress and, once finished, the persisted graph result."""
    from ..core.synthesis_jobs import synthesis_job_status

    status = synthesis_job_status(job_id, user_id=session_user)
    if status is None:
        return JSONResponse(
            status_code=404,
            content={
                "ok": False,
                "error": (
                    "Synthesis job not found. Only jobs created after "
                    "asynchronous persistence have stored TTL/HTML; earlier "
                    "audit ids were log-only and must be re-run."),
            })
    return JSONResponse(content=status, headers=_NO_STORE)


@router.get("/api/synthesis-jobs")
def api_synthesis_jobs(status: str = "",
                       project_id: str = "",
                       limit: int = 25,
                       session_user: str = Depends(current_user)):
    """List this user's persisted synthesis jobs (newest first)."""
    from ..core.synthesis_jobs import list_synthesis_jobs

    jobs = list_synthesis_jobs(
        user_id=session_user, project_id=project_id,
        status=status, limit=limit)
    return JSONResponse(content={"ok": True, "jobs": jobs},
                        headers=_NO_STORE)


@router.post("/api/graphs/save")
def api_save_graph(payload: Dict[str, Any] = Body(...),
                   session_user: str = Depends(current_user)):
    """Persist the canvas's Turtle document into the user's ``graphs/`` folder.

    The Studio's export button downloads a copy; this one keeps the reviewed
    graph inside Talos under ``data/users/<user_id>/graphs/``. Filenames carry
    the project and a timestamp, so repeated reviews never overwrite one
    another.
    """
    return save_user_graph(
        session_user,
        payload.get("project_id", ""),
        payload.get("ttl", ""),
    )


@router.post("/api/graphs/reveal")
def api_reveal_graph(payload: Dict[str, Any] = Body(...),
                     session_user: str = Depends(host_only_user)):
    """Show the folder that holds a just-saved Turtle graph.

    A browser cannot navigate an ``http`` page to ``file://``, so the Studio
    asks the backend — which runs on the user's own machine — to open the
    directory with the desktop's file manager. Only a file directly inside
    the caller's ``graphs/`` folder is accepted; the path is re-resolved and
    containment-checked before the opener is spawned.
    """
    return reveal_user_graph(
        session_user,
        payload.get("rel_path", ""),
    )


@router.post("/api/sparql")
def api_sparql(payload: Dict[str, Any] = Body(...),
               session_user: str = Depends(current_user)):
    ttl = payload.get("ttl", "")
    query = payload.get("query", "")
    try:
        df = execute_query(ttl, query)
        return {"ok": True, "columns": list(df.columns),
                "rows": df.fillna("").values.tolist()}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


@router.post("/api/sparql/batch")
def api_sparql_batch(payload: Dict[str, Any] = Body(...),
                     session_user: str = Depends(current_user)):
    """Every preset, plus the health panel, in one round trip.

    The caller gets one response instead of six, which is what lets the UI
    show the metrics as a set rather than as six independent panels that can
    silently disagree about which graph they describe.

    ``user_id`` and ``project_id`` are accepted for the payload shape the
    frontend already sends and recorded for audit; they do not reach the
    queries, which read the document and nothing else.
    """
    ttl = payload.get("ttl", "")
    if not isinstance(ttl, str) or not ttl.strip():
        return {"ok": False, "error": "A non-empty 'ttl' string is required."}
    logger.info("[batch] preset evaluation for user=%s project=%s",
                session_user, payload.get("project_id"))
    return evaluate_presets(ttl, genre=payload.get("genre"))


@router.get("/api/presets")
def api_presets(session_user: str = Depends(current_user)):
    """The deliberative-quality metrics this deployment defines.

    Served from this repository's own registry rather than the engine's: the
    frontend currently ships its own copy of the queries client-side, so this
    endpoint is the server-side record of what the metrics *are* — see
    ``docs/EXPLAINABILITY_GRAPH.md``.
    """
    return {"ok": True, "presets": list(PRESET_QUERIES.keys())}


@router.get("/api/sparql/assistant/examples")
def api_sparql_assistant_examples(
        session_user: str = Depends(current_user)):
    """The sub-agent's public toolbase, as chips for the chat panel.

    Six of the entries are the canonical deliberative-quality metrics; the
    rest are the everyday graph questions. Each carries example phrasings so
    the panel can offer a starting point without the user knowing SPARQL.
    """
    return {"ok": True,
            "examples": [example.to_dict() for example in SPARQL_TOOLBASE]}


@router.post("/api/sparql/assistant")
def api_sparql_assistant(payload: Dict[str, Any] = Body(...),
                         session_user: str = Depends(current_user)):
    """Turn a natural-language question into a query for the editor.

    The response always carries ``ok`` and ``query``; on success the Studio
    drops ``query`` straight into ``#talos-sparql-editor``. ``fallback`` says
    the model was unavailable and a worked example was loaded instead, so
    the panel can label it rather than pass it off as generated.
    """
    message = payload.get("message", "")
    if not isinstance(message, str) or not message.strip():
        return {"ok": False, "query": "",
                "error": "A non-empty 'message' string is required."}
    ttl = payload.get("ttl", "")
    if not isinstance(ttl, str):
        ttl = ""
    history = payload.get("history")
    if not isinstance(history, list):
        history = []
    raw_deep_thought = payload.get("deep_thought")
    deep_thought = (raw_deep_thought
                    if isinstance(raw_deep_thought, bool) else None)
    logger.info("[sparql-assistant] question=%r user=%s project=%s graph=%d chars",
                message[:160], session_user,
                payload.get("project_id"), len(ttl))
    return ask_sparql_assistant(
        message,
        user_id=session_user,
        project_id=str(payload.get("project_id") or ""),
        ttl=ttl[:2_000_000],
        history=history,
        deep_thought=deep_thought,
        thinking_tier=(str(payload.get("thinking_tier") or "").strip()
                       or None),
        reasoning_depth=(str(payload.get("reasoning_depth") or "").strip()
                         or None),
    )


@router.get("/api/discourse/workflow-graph")
def api_workflow_graph(user_id: str = "researcher_alpha",
                       project_id: str = "assembly_deliberation",
                       experiment: str = "",
                       topology: str = "",
                       folder: str = "",
                       session_user: str = Depends(current_user)):
    """Vis.js payload for the workflow vault, a network run or a demo graph.

    By default notes under ``<project>/Verse/02.research_vault`` typed
    ``agent-workflow-node`` become agent nodes carrying their pipeline, model
    and system prompt; their ``outputs`` wikilinks become directed data-flow
    edges. The optional ``folder`` selects another project-relative folder
    containing persona notes (for projects that keep personas outside the
    legacy vault layout). A missing folder is reported as a failure rather
    than as an empty canvas.

    With ``experiment``, the payload is the subject graph of one run under
    ``EXPERIMENTS/Networks/<experiment>``. With ``topology``, it is a
    read-only preview of one demo graph (``line``, ``small_world``,
    ``scale_free`` or ``modular``); the preview carries the demo defaults the
    setup form prefills.
    """
    from src.config import resolve_project_dir  # Digital_Humanities
    from ..core.ingestion.service import SandboxPathError
    from ..core.vault.agents import resolve_persona_folder

    user_id = session_user
    project_root = resolve_project_dir(user_id, project_id)
    selected_folder = str(folder or "").strip()
    try:
        graph_root = resolve_persona_folder(
            user_id, project_id, selected_folder)
    except (SandboxPathError, ValueError, OSError) as exc:
        return {"ok": False, "error": str(exc)}
    if not graph_root.is_dir():
        label = "Persona folder" if selected_folder else "Vault path"
        return {"ok": False, "error": f"{label} '{graph_root}' not found."}

    if experiment.strip():
        try:
            return load_network_graph(graph_root, experiment)
        except (NetworkExperimentError, OSError, ValueError) as exc:
            return {"ok": False, "error": str(exc)}

    if topology.strip():
        try:
            library = None
            try:
                library = agent_library_dir(user_id)
            except Exception:  # noqa: BLE001 — the vault roster still works
                library = None
            try:
                eligible = memory_ready_agent_ids(user_id)
            except Exception:  # noqa: BLE001 — fall back to the full roster
                eligible = None
            return demo_graph_payload(
                graph_root, topology, library_dir=library,
                eligible_agent_ids=eligible)
        except (NetworkExperimentError, OSError, ValueError) as exc:
            return {"ok": False, "error": str(exc)}

    graph = ObsidianWorkflowParser(graph_root).parse_workflow_graph()

    nodes = []
    for subject in graph.subjects(RDF.type, TALOS_WF.AgentNode):
        agent_id = str(subject).rsplit("#", 1)[-1]
        nodes.append({
            "id": agent_id,
            "label": str(graph.value(subject, TALOS_WF.label) or agent_id),
            "group": "agent_node",
            "pipeline": str(graph.value(subject, TALOS_WF.pipeline) or "default"),
            "model": str(graph.value(subject, TALOS_WF.model) or "default"),
            "systemPrompt": str(
                graph.value(subject, TALOS_WF.systemPrompt) or ""),
        })

    edges = []
    for subject, _, target in graph.triples(
            (None, TALOS_WF.passesOutputTo, None)):
        edges.append({
            "from": str(subject).rsplit("#", 1)[-1],
            "to": str(target).rsplit("#", 1)[-1],
            "arrows": "to",
            "label": "passesOutputTo",
        })

    _overlay_canonical_prompts(graph_root, user_id, nodes, id_key="id")

    # Deterministic payloads keep the canvas and the tests stable across runs.
    nodes.sort(key=lambda node: node["id"])
    edges.sort(key=lambda edge: (edge["from"], edge["to"]))
    try:
        used_folder = graph_root.resolve().relative_to(
            project_root.resolve()).as_posix()
    except (OSError, ValueError):
        used_folder = selected_folder or "Verse/02.research_vault"
    return {
        "ok": True,
        "nodes": nodes,
        "edges": edges,
        "folder": used_folder,
    }


def _discover_persona_folders(project_root: Path) -> List[Dict[str, Any]]:
    """Project-relative folders that directly contain persona notes."""
    from ..core.vault.agents import discover_persona_folders

    return discover_persona_folders(project_root)


@router.get("/api/discourse/persona-folders")
def api_persona_folders(user_id: str = "", project_id: str = "",
                        session_user: str = Depends(current_user)):
    """Candidate persona folders inside the caller's project sandbox."""
    from src.config import resolve_project_dir

    user_id = session_user
    project_id = str(project_id or "").strip()
    if not project_id:
        return JSONResponse(
            {"ok": False, "error": "project_id is required.",
             "folders": [], "default_folder": "Verse/02.research_vault"},
            headers=_NO_STORE)
    try:
        project_root = resolve_project_dir(user_id, project_id)
    except (ValueError, OSError) as exc:
        return JSONResponse(
            {"ok": False, "error": str(exc),
             "folders": [], "default_folder": "Verse/02.research_vault"},
            headers=_NO_STORE)
    if not project_root.is_dir():
        return JSONResponse(
            {"ok": False, "error": f"Project folder '{project_root}' not found.",
             "folders": [], "default_folder": "Verse/02.research_vault"},
            headers=_NO_STORE)
    return JSONResponse(
        {
            "ok": True,
            "folders": _discover_persona_folders(project_root.resolve()),
            "default_folder": "Verse/02.research_vault",
        },
        headers=_NO_STORE)


@router.get("/api/discourse/obsidian-canvas")
def api_obsidian_canvas(response: Response,
                        user_id: str = "researcher_alpha",
                        project_id: str = "assembly_deliberation",
                        canvas: str = "",
                        folder: str = "",
                        persona_folder: str = "",
                        session_user: str = Depends(current_user)):
    """List the chosen persona folder's ``.canvas`` layouts, or serve one.

    Without ``canvas`` the response is a picker: name, vault-relative path
    and node/edge counts for every canvas under the selected persona folder
    (empty selects the legacy vault or the richest discovered folder). A
    malformed canvas is one entry carrying ``error`` instead of failing the
    whole listing.

    With ``canvas`` the response is the parsed layout: positions, groups,
    edges, and — for file nodes whose note is typed ``agent-workflow-node`` —
    the same persona metadata the RDF workflow view exposes. A missing
    folder, an unknown canvas, invalid JSON and a path outside the folder
    are reported as ``ok: false`` rather than raised as 500s.

    The response is uncached: an Obsidian user can save a canvas while the
    Studio is open, and the next view switch must see the new layout.
    """
    user_id = session_user
    response.headers["Cache-Control"] = "no-store"
    requested_folder = str(folder or persona_folder or "").strip()
    vault_path, folder_error = _resolved_persona_folder(
        user_id, project_id, requested_folder)
    if vault_path is None:
        return {"ok": False, "error": folder_error}

    if not canvas.strip():
        # Generated network-run canvases are all called Network.canvas. They
        # are opened from the experiment console (which passes the exact
        # path), not from the generic spatial layout picker, so listing them
        # here produces a column of indistinguishable "Network" entries.
        canvases = [
            row for row in list_canvases(vault_path)
            if not str(row.get("path", "")).startswith(
                "EXPERIMENTS/Networks/")
        ]
        return {"ok": True, "canvases": canvases}

    try:
        canvas_path = resolve_canvas_file(vault_path, canvas)
        parsed = ObsidianCanvasParser(canvas_path, vault_path).parse_canvas()
        _overlay_canonical_prompts(
            vault_path, user_id, parsed.get("nodes"), id_key="agent_id")
        return parsed
    except (CanvasParseError, FileNotFoundError) as exc:
        return {"ok": False, "error": str(exc)}


class _SchemaWriteError(ValueError):
    """A canvas that cannot become a draft or an experiment schema."""


def _canvas_marker(path: Path) -> Dict[str, Any]:
    """The ``talos`` marker of a canvas file, or ``{}`` when it has none."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return {}
    marker = raw.get("talos") if isinstance(raw, dict) else None
    return marker if isinstance(marker, dict) else {}


def _write_canvas_atomic(path: Path, document: Dict[str, Any]) -> None:
    """Write one canvas via a unique sibling temp file.

    Auto-save can be called from more than one browser tab at once; a shared
    ``.canvas.tmp`` name would let one request consume the other's temp file.
    A failure leaves the previous canvas untouched.
    """
    temp_path: Optional[Path] = None
    try:
        handle, temp_name = tempfile.mkstemp(
            dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
        temp_path = Path(temp_name)
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            stream.write(
                json.dumps(document, ensure_ascii=False, indent="\t") + "\n")
        os.replace(temp_path, path)
    except OSError as exc:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
        raise _SchemaWriteError(
            f"Could not write '{path.name}': {exc}") from exc


def _draft_nodes_and_edges(
        parsed: Dict[str, Any], raw_edges: Any,
) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Keep only agent file cards and edges between them.

    A drawn edge must win over an authored edge for the same ordered pair
    (the Studio's in-memory merge says so), so the last occurrence supplies
    the sides/label while first-seen order is preserved.
    """
    nodes = []
    for node in parsed.get("nodes") or []:
        if not node.get("is_agent") or not isinstance(node.get("file"), str):
            continue
        nodes.append({
            "id": node["id"],
            "type": "file",
            "file": node["file"],
            "x": node.get("x", 0),
            "y": node.get("y", 0),
            "width": node.get("width", 300),
            "height": node.get("height", 200),
        })
    node_ids = {node["id"] for node in nodes}
    if len(nodes) < 2:
        raise _SchemaWriteError(
            "the canvas needs at least two agent cards.")

    sides = {"top", "right", "bottom", "left"}
    by_pair: Dict[tuple[str, str], Dict[str, Any]] = {}
    order: List[tuple[str, str]] = []
    for index, raw_edge in enumerate(raw_edges):
        if not isinstance(raw_edge, dict):
            continue
        from_node = str(raw_edge.get("fromNode") or "").strip()
        to_node = str(raw_edge.get("toNode") or "").strip()
        if (from_node not in node_ids or to_node not in node_ids
                or from_node == to_node):
            continue
        pair = (from_node, to_node)
        if pair not in by_pair:
            order.append(pair)
        edge = {
            "id": str(raw_edge.get("id")
                      or f"draft-edge-{index + 1}"),
            "fromNode": from_node,
            "toNode": to_node,
            "label": str(raw_edge.get("label") or "passesOutputTo"),
        }
        from_side = str(raw_edge.get("fromSide") or "").strip()
        to_side = str(raw_edge.get("toSide") or "").strip()
        if from_side in sides:
            edge["fromSide"] = from_side
        if to_side in sides:
            edge["toSide"] = to_side
        by_pair[pair] = edge
    return nodes, [by_pair[pair] for pair in order]


def _materialize_draft(vault_path: Path, source_path: Path,
                       parsed: Dict[str, Any],
                       raw_edges: Any) -> Dict[str, Any]:
    """Write the temporary schema for the current edge set and report it."""
    nodes, edges = _draft_nodes_and_edges(parsed, raw_edges)

    schemas_dir = vault_path / "EXPERIMENTS" / "Schemas"
    schemas_dir.mkdir(parents=True, exist_ok=True)
    # Preserve Unicode (Greek canvas names included) so two differently
    # named canvases cannot collapse onto the same draft file.
    stem = _schema_stem(source_path.stem) or "canvas"
    if (source_path.parent == schemas_dir
            and source_path.stem.startswith("draft-")):
        # Editing a generated draft updates it in place instead of nesting
        # draft-draft-… files.
        target = source_path
    else:
        target = schemas_dir / f"draft-{stem}.canvas"
    try:
        target.resolve().relative_to(vault_path.resolve())
    except (OSError, ValueError) as exc:
        raise _SchemaWriteError("draft path escapes the vault.") from exc

    source_ref = str(
        parsed.get("path")
        or source_path.relative_to(vault_path).as_posix())
    source_marker = _canvas_marker(source_path)
    if source_marker.get("schema") is True:
        # Editing a generated schema keeps naming the canvas it came from,
        # so its updated draft still belongs to the same experiment.
        origin = source_marker.get("source_canvas")
        if isinstance(origin, str) and origin.strip():
            source_ref = origin
    if target.exists():
        marker = _canvas_marker(target)
        if marker.get("draft") is not True:
            raise _SchemaWriteError(
                f"'{target.name}' already exists and is not a generated "
                "draft; rename it or choose another canvas.")
        # Editing a draft keeps pointing at the canvas it originally came
        # from, even though this write now goes through the draft.
        if isinstance(marker.get("source"), str) and marker["source"].strip():
            source_ref = marker["source"]

    document = {
        "nodes": nodes,
        "edges": edges,
        "talos": {
            "draft": True,
            "source": source_ref,
            "generated_at": datetime.now(timezone.utc).strftime(
                "%Y-%m-%dT%H:%M:%SZ"),
        },
    }
    _write_canvas_atomic(target, document)
    logger.info("[canvas-schema] wrote %s (%d nodes, %d edges)",
                target, len(nodes), len(edges))
    return {
        "ok": True,
        "path": target.relative_to(vault_path).as_posix(),
        "nodes": len(nodes),
        "edges": len(edges),
        "target": target,
        "document": document,
    }


def _schema_stem(raw_name: str) -> str:
    """A safe, human-readable file stem for a saved experiment schema.

    Spaces become hyphens (matching the vault's authoring convention), the
    optional ``.canvas`` suffix is accepted but not doubled, and everything
    that could make a path ambiguous is collapsed to a hyphen.
    """
    name = str(raw_name or "").strip()
    if name.lower().endswith(".canvas"):
        name = name[:-len(".canvas")]
    name = re.sub(r"\s+", "-", name)
    # Keep Unicode letters (Greek schema names included); only path
    # separators and characters with no place in a filename collapse.
    name = "".join(
        char if char.isalnum() or char in "._-" else "-"
        for char in name
    )
    name = re.sub(r"-{2,}", "-", name)
    return name.strip(".-_")


def _auto_schema_name(source_path: Path, marker: Dict[str, Any]) -> str:
    """The stable experiment-schema name for the canvas being edited.

    A generated schema keeps its own name, so editing it updates the same
    experiment schema. A draft is named after the canvas it came from. Any
    other canvas becomes ``<stem>-schema``, the same default the Studio's
    Save dialog shows.
    """
    if marker.get("schema") is True:
        raw = source_path.stem
    else:
        origin = str(marker.get("source") or "").strip()
        stem = (Path(origin.replace("\\", "/")).stem
                if origin else source_path.stem)
        stem = stem.removeprefix("draft-")
        raw = f"{stem}-schema"
    return _schema_stem(raw) or "schema"


def _schema_chain_error(agent_edges: List[tuple[str, str]],
                        agent_ids: List[str]) -> str:
    """Refuse an edge set that is not one continuous pass chain.

    This mirrors :func:`derive_cast` before the file exists, so a schema is
    never saved that the experiment planner would reject a moment later.
    """
    outgoing: Dict[str, List[str]] = {}
    incoming: Dict[str, List[str]] = {}
    for source, target in agent_edges:
        outgoing.setdefault(source, []).append(target)
        incoming.setdefault(target, []).append(source)
    for agent_id, targets in outgoing.items():
        if len(targets) > 1:
            return (f"the schema branches at '{agent_id}'; each agent may "
                    "pass to only one next agent.")
    starts = [agent for agent in agent_ids if not incoming.get(agent)]
    current = starts[0] if starts else agent_ids[0]
    order: List[str] = []
    while current not in order:
        order.append(current)
        targets = outgoing.get(current, [])
        if not targets:
            break
        current = targets[0]
    missing = [agent for agent in agent_ids if agent not in order]
    if missing:
        return ("the schema does not connect every agent into one pass "
                "chain; unconnected: " + ", ".join(missing) + ".")
    return ""


def _read_draft(vault_path: Path, draft_ref: str) \
        -> tuple[Path, Dict[str, Any], Dict[str, Any]]:
    """Resolve and validate one generated temporary schema canvas."""
    schemas_dir = vault_path / "EXPERIMENTS" / "Schemas"
    try:
        draft_path = resolve_canvas_file(vault_path, draft_ref)
        draft_path.resolve().relative_to(schemas_dir.resolve())
    except (CanvasParseError, FileNotFoundError, OSError, ValueError) as exc:
        raise _SchemaWriteError(
            f"Temporary schema not found under EXPERIMENTS/Schemas: "
            f"{exc}") from exc

    try:
        document = json.loads(draft_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise _SchemaWriteError(
            f"Could not read the temporary schema: {exc}") from exc
    marker = document.get("talos") if isinstance(document, dict) else None
    if not (isinstance(marker, dict) and marker.get("draft") is True):
        raise _SchemaWriteError(
            f"'{draft_path.name}' is not a generated temporary schema; "
            "draw connections on a canvas first.")
    return draft_path, document, marker


def _promote_draft(vault_path: Path, draft_path: Path,
                   document: Dict[str, Any], marker: Dict[str, Any],
                   name: str, overwrite: bool) -> Dict[str, Any]:
    """Promote a draft into a durable schema that mirrors the canvas cast.

    Every agent card in the temporary schema is written — the saved set is
    exactly the canvas's set, never a silently reduced "active" subset. To
    keep that schema directly testable, the edge set must form one pass
    chain covering every agent; a missing connection is refused by name.
    """
    try:
        parsed = ObsidianCanvasParser(draft_path, vault_path).parse_canvas()
    except (CanvasParseError, FileNotFoundError, OSError) as exc:
        raise _SchemaWriteError(
            f"Could not parse the temporary schema: {exc}") from exc

    nodes = []
    agent_ids_by_node: Dict[str, str] = {}
    for node in parsed.get("nodes") or []:
        if not node.get("is_agent") or not isinstance(node.get("file"), str):
            continue
        nodes.append({
            "id": node["id"],
            "type": "file",
            "file": node["file"],
            "x": node.get("x", 0),
            "y": node.get("y", 0),
            "width": node.get("width", 300),
            "height": node.get("height", 200),
        })
        agent_ids_by_node[node["id"]] = str(
            node.get("agent_id") or node["id"])
    node_ids = set(agent_ids_by_node)
    if len(nodes) < 2:
        raise _SchemaWriteError(
            "the temporary schema needs at least two agent cards.")

    # A note that disappeared between materializing and promoting would
    # silently shrink the schema cast. Refuse instead of saving a subset.
    expected_ids: set[str] = set()
    raw_nodes = document.get("nodes") if isinstance(document, dict) else None
    if isinstance(raw_nodes, list):
        for node in raw_nodes:
            if isinstance(node, dict):
                node_id = str(node.get("id") or "").strip()
                if node_id:
                    expected_ids.add(node_id)
    missing = sorted(expected_ids - node_ids)
    if missing:
        raise _SchemaWriteError(
            "the temporary schema references agent card(s) that are no "
            "longer readable: " + ", ".join(missing) + ".")

    sides = {"top", "right", "bottom", "left"}
    by_pair: Dict[tuple[str, str], Dict[str, Any]] = {}
    order: List[tuple[str, str]] = []
    for index, raw_edge in enumerate(parsed.get("edges") or []):
        if not isinstance(raw_edge, dict):
            continue
        from_node = str(raw_edge.get("fromNode") or "").strip()
        to_node = str(raw_edge.get("toNode") or "").strip()
        if (from_node not in node_ids or to_node not in node_ids
                or from_node == to_node):
            continue
        pair = (from_node, to_node)
        if pair not in by_pair:
            order.append(pair)
        edge = {
            "id": str(raw_edge.get("id")
                      or f"schema-edge-{index + 1}"),
            "fromNode": from_node,
            "toNode": to_node,
            "label": str(raw_edge.get("label") or "passesOutputTo"),
        }
        from_side = str(raw_edge.get("fromSide") or "").strip()
        to_side = str(raw_edge.get("toSide") or "").strip()
        if from_side in sides:
            edge["fromSide"] = from_side
        if to_side in sides:
            edge["toSide"] = to_side
        by_pair[pair] = edge
    edges = [by_pair[pair] for pair in order]

    if not edges:
        raise _SchemaWriteError(
            "the temporary schema has no connections; connect at least two "
            "agents before saving it as an experiment schema.")

    agent_ids = [agent_ids_by_node[node["id"]] for node in nodes]
    if len(agent_ids) != len(set(agent_ids)):
        raise _SchemaWriteError(
            "an agent appears more than once among the cards; remove the "
            "duplicate before saving the schema.")

    active_ids = {edge["fromNode"] for edge in edges}
    active_ids.update(edge["toNode"] for edge in edges)
    isolated = [agent_ids_by_node[node["id"]] for node in nodes
                if node["id"] not in active_ids]
    if isolated:
        raise _SchemaWriteError(
            "every agent in the canvas must be connected to the pass chain; "
            "not connected: " + ", ".join(isolated) + ".")
    chain_error = _schema_chain_error(
        [(agent_ids_by_node[edge["fromNode"]],
          agent_ids_by_node[edge["toNode"]]) for edge in edges],
        agent_ids)
    if chain_error:
        raise _SchemaWriteError(chain_error)

    stem = _schema_stem(name)
    if not stem:
        raise _SchemaWriteError("A schema name is required.")
    if len(stem) > 80:
        raise _SchemaWriteError(
            "The schema name is too long (80 characters max).")

    schemas_dir = vault_path / "EXPERIMENTS" / "Schemas"
    target = schemas_dir / f"{stem}.canvas"
    try:
        target.resolve().relative_to(vault_path.resolve())
    except (OSError, ValueError) as exc:
        raise _SchemaWriteError("schema path escapes the vault.") from exc
    if target.resolve() == draft_path.resolve():
        raise _SchemaWriteError(
            "Choose a name that differs from the temporary draft's name.")

    existed = target.exists()
    if existed:
        existing_marker = _canvas_marker(target)
        if existing_marker.get("schema") is not True:
            raise _SchemaWriteError(
                f"Schema '{target.name}' already exists and was not generated "
                "by Talos; choose another name.")
        if not overwrite:
            raise _SchemaWriteError(
                f"Schema '{target.name}' already exists; choose another name "
                "or confirm overwrite.")
        # Two canvases with the same file stem in different folders would
        # otherwise overwrite each other's schema silently.
        existing_source = existing_marker.get("source_canvas")
        incoming_source = marker.get("source")
        if (isinstance(existing_source, str) and existing_source.strip()
                and isinstance(incoming_source, str)
                and incoming_source.strip()
                and existing_source != incoming_source):
            raise _SchemaWriteError(
                f"Schema '{target.name}' was generated from "
                f"'{existing_source}', not this canvas; choose another "
                "name.")

    document = {
        "nodes": nodes,
        "edges": edges,
        "talos": {
            "schema": True,
            "name": stem,
            "created_at": datetime.now(timezone.utc).strftime(
                "%Y-%m-%dT%H:%M:%SZ"),
            "source_draft": draft_path.relative_to(vault_path).as_posix(),
            "source_canvas": marker.get("source"),
            "active_agent_ids": agent_ids,
        },
    }
    _write_canvas_atomic(target, document)
    logger.info("[canvas-schema] saved %s (%d agents, %d edges)",
                target, len(nodes), len(edges))
    return {
        "ok": True,
        "path": target.relative_to(vault_path).as_posix(),
        "nodes": len(nodes),
        "edges": len(edges),
        "active_agents": len(nodes),
        "overwritten": existed,
    }


@router.post("/api/discourse/canvas-schema")
def api_save_canvas_schema(response: Response,
                           payload: Dict[str, Any] = Body(...),
                           session_user: str = Depends(current_user)):
    """Materialize drawn agent connections as a temporary schema canvas.

    The browser owns the interaction (drag from a card side to another agent);
    this endpoint turns the current edge set into a real ``.canvas`` a
    deliberation can use.  Only agent file cards are kept, only edges between
    them are written, and the file is a marked draft so it is safe to
    overwrite.  A user-authored schema with the same name is never clobbered.
    """
    from ..core.vault.repository import resolve_verse_root

    response.headers["Cache-Control"] = "no-store"
    user_id = session_user
    project_id = str(payload.get("project_id") or "").strip()
    canvas = str(payload.get("canvas") or "").strip()
    raw_edges = payload.get("edges") or []
    if not user_id or not project_id or not canvas:
        return {"ok": False,
                "error": "user_id, project_id and canvas are required."}
    if not isinstance(raw_edges, list):
        return {"ok": False, "error": "edges must be a list."}

    requested_folder = str(
        payload.get("persona_folder") or payload.get("folder") or "").strip()
    vault_path, folder_error = _resolved_persona_folder(
        user_id, project_id, requested_folder)
    if vault_path is None:
        return {"ok": False, "error": folder_error}
    try:
        source_path = resolve_canvas_file(vault_path, canvas)
        parsed = ObsidianCanvasParser(source_path, vault_path).parse_canvas()
        result = _materialize_draft(
            vault_path, source_path, parsed, raw_edges)
    except (CanvasParseError, FileNotFoundError, OSError,
            _SchemaWriteError) as exc:
        return {"ok": False, "error": str(exc)}

    return {
        "ok": True,
        "path": result["path"],
        "nodes": result["nodes"],
        "edges": result["edges"],
    }


@router.post("/api/discourse/canvas-schema/save")
def api_save_experiment_schema(response: Response,
                               payload: Dict[str, Any] = Body(...),
                               session_user: str = Depends(current_user)):
    """Promote a temporary draft into a durable experiment schema.

    The saved canvas keeps exactly the canvas's agent set: every agent card
    in the temporary schema.  Isolated cards are refused by name rather than
    silently dropped, because a schema that omits an author's agent would
    run a different experiment than the one drawn.  A generated schema can
    be replaced after confirmation; a hand-authored canvas with the same name
    is never overwritten.
    """
    from ..core.vault.repository import resolve_verse_root

    response.headers["Cache-Control"] = "no-store"
    user_id = session_user
    project_id = str(payload.get("project_id") or "").strip()
    draft_ref = str(payload.get("draft") or "").strip()
    name = str(payload.get("name") or "").strip()
    overwrite = payload.get("overwrite") is True
    if not user_id or not project_id or not draft_ref:
        return {"ok": False,
                "error": "user_id, project_id and draft are required."}

    requested_folder = str(
        payload.get("persona_folder") or payload.get("folder") or "").strip()
    vault_path, folder_error = _resolved_persona_folder(
        user_id, project_id, requested_folder)
    if vault_path is None:
        return {"ok": False, "error": folder_error}

    try:
        draft_path, document, marker = _read_draft(vault_path, draft_ref)
        return _promote_draft(
            vault_path, draft_path, document, marker, name, overwrite)
    except (CanvasParseError, FileNotFoundError, OSError,
            _SchemaWriteError) as exc:
        return {"ok": False, "error": str(exc)}


@router.post("/api/discourse/canvas-schema/auto")
def api_auto_save_experiment_schema(response: Response,
                                    payload: Dict[str, Any] = Body(...),
                                    session_user: str = Depends(current_user)):
    """Save the drawn topology as an experiment schema in one request.

    The Studio calls this after every connection change, so creating a
    topology *is* creating the schema: the file lands under
    ``EXPERIMENTS/Schemas`` and is immediately selectable by the experiment
    console.  The temporary draft is still written first, so a topology that
    cannot yet be saved (an agent is not connected, or a hand-authored file
    owns the name) leaves the author something to inspect and fix.
    """
    from ..core.vault.repository import resolve_verse_root

    response.headers["Cache-Control"] = "no-store"
    user_id = session_user
    project_id = str(payload.get("project_id") or "").strip()
    canvas = str(payload.get("canvas") or "").strip()
    raw_edges = payload.get("edges") or []
    requested_name = str(payload.get("name") or "").strip()
    if not user_id or not project_id or not canvas:
        return {"ok": False,
                "error": "user_id, project_id and canvas are required."}
    if not isinstance(raw_edges, list):
        return {"ok": False, "error": "edges must be a list."}

    requested_folder = str(
        payload.get("persona_folder") or payload.get("folder") or "").strip()
    vault_path, folder_error = _resolved_persona_folder(
        user_id, project_id, requested_folder)
    if vault_path is None:
        return {"ok": False, "error": folder_error}

    draft_target: Optional[Path] = None
    try:
        source_path = resolve_canvas_file(vault_path, canvas)
        # Read the source marker before materializing: editing a draft
        # rewrites its marker, and the original canvas name is the one the
        # durable schema should carry.
        source_marker = _canvas_marker(source_path)
        parsed = ObsidianCanvasParser(source_path, vault_path).parse_canvas()
        materialized = _materialize_draft(
            vault_path, source_path, parsed, raw_edges)
        draft_target = materialized["target"]
        name = requested_name or _auto_schema_name(
            source_path, source_marker)
        result = _promote_draft(
            vault_path, draft_target, materialized["document"],
            materialized["document"]["talos"], name, overwrite=True)
    except (CanvasParseError, FileNotFoundError, OSError,
            _SchemaWriteError) as exc:
        failure: Dict[str, Any] = {"ok": False, "error": str(exc)}
        if draft_target is not None:
            failure["draft_path"] = draft_target.relative_to(
                vault_path).as_posix()
        return failure

    result["draft_path"] = materialized["path"]
    return result


def _resolved_persona_folder(
        user_id: str, project_id: str, folder: str = ""
) -> tuple[Optional[Path], str]:
    """Resolve an optional project-relative persona folder."""
    from ..core.ingestion.service import SandboxPathError
    from ..core.vault.agents import resolve_persona_folder

    try:
        path = resolve_persona_folder(user_id, project_id, folder)
    except (SandboxPathError, ValueError, OSError) as exc:
        return None, str(exc)
    if not path.is_dir():
        label = "Persona folder" if str(folder or "").strip() else "Vault path"
        return None, f"{label} '{path}' not found."
    return path, ""


def _prompt_target(vault_path: Path, user_id: str, agent_id: str) -> Path:
    """Where a persona read or save must land: canonical first, else vault.

    The canonical record lives at ``data/users/<user>/agents/<id>/agent.md``
    and is shared by every project; a legacy project note is the fallback.
    """
    from ..core.agent.identity import agent_library_dir
    from ..core.vault.agents import resolve_agent_note

    resolved = resolve_agent_note(user_id, agent_id, vault_path)
    if resolved.source == "library":
        return agent_library_dir(user_id) / resolved.agent_id
    return vault_path


@router.post("/api/discourse/agent-prompt")
def api_agent_prompt(payload: Dict[str, Any] = Body(...),
                     session_user: str = Depends(current_user)):
    """Replace one vault agent's prompt body without touching its metadata.

    The chat lets the user edit the persona they are talking to. The note is
    the source of truth, so the save goes back to the note: the next turn's
    server-side prompt read sees it immediately, and the change survives a
    browser reload. Only a regular ``agent-workflow-node`` note inside this
    project's research vault is writable; ambiguity and symlinks are refused.
    """
    from src.config import resolve_project_dir  # Digital_Humanities

    from ..core.vault.prompt_writer import (
        AgentPromptError,
        save_agent_prompt,
    )

    user_id = session_user
    project_id = str(payload.get("project_id", "")).strip()
    if not user_id or not project_id:
        return {"ok": False, "error": "user_id and project_id are required."}

    persona_folder = str(payload.get("persona_folder") or "").strip()
    vault_path, folder_error = _resolved_persona_folder(
        user_id, project_id, persona_folder)
    if vault_path is None:
        return {"ok": False, "error": folder_error}

    try:
        target = _prompt_target(vault_path, user_id, payload.get("agent_id"))
        saved = save_agent_prompt(
            target,
            payload.get("agent_id"),
            payload.get("prompt"),
        )
    except AgentPromptError as exc:
        return {"ok": False, "error": str(exc)}
    except OSError as exc:
        logger.warning("[agent-prompt] write failed: %s", exc)
        return {"ok": False, "error": f"Could not save the prompt: {exc}"}

    logger.info("[agent-prompt] user=%s project=%s agent=%s bytes=%d note=%s",
                user_id, project_id, saved.agent_id, saved.byte_count,
                saved.note_path)
    return {
        "ok": True,
        "agent_id": saved.agent_id,
        "system_prompt": saved.system_prompt,
        "note_path": saved.note_path,
        "bytes": saved.byte_count,
    }


_AGENT_NOTE_FIELDS = frozenset({
    "user_id", "project_id", "agent_id", "system_prompt",
    "model", "temperature", "stage", "persona_folder",
})


@router.get("/api/discourse/agent-note")
def api_get_agent_note(user_id: str = "", project_id: str = "",
                       agent_id: str = "", persona_folder: str = "",
                       session_user: str = Depends(current_user)):
    """Read one persona note: metadata plus the editable prompt body.

    The note inspector shows the same fields a run will use. The lookup is
    the prompt writer's, so the note read here is exactly the note a save
    would edit. A missing vault, an unknown agent, a non-persona note, a
    duplicate id and a symlink are all reported as ``ok: false`` rather than
    raised.
    """
    from src.config import resolve_project_dir  # Digital_Humanities

    from ..core.vault.prompt_writer import AgentPromptError, load_agent_note

    user_id = session_user
    project_id = str(project_id).strip()
    agent_id = str(agent_id).strip()
    if not user_id or not project_id or not agent_id:
        return {"ok": False,
                "error": "user_id, project_id and agent_id are required."}

    vault_path, folder_error = _resolved_persona_folder(
        user_id, project_id, persona_folder)
    if vault_path is None:
        return {"ok": False, "error": folder_error}

    try:
        target = _prompt_target(vault_path, user_id, agent_id)
        note = load_agent_note(target, agent_id)
    except AgentPromptError as exc:
        return {"ok": False, "error": str(exc)}
    except OSError as exc:
        logger.warning("[agent-note] read failed: %s", exc)
        return {"ok": False, "error": f"Could not read the note: {exc}"}

    logger.info("[agent-note] read user=%s project=%s agent=%s note=%s",
                user_id, project_id, note.agent_id, note.note_path)
    return {"ok": True, **asdict(note)}


@router.post("/api/discourse/agent-note")
def api_save_agent_note(payload: Dict[str, Any] = Body(...),
                        session_user: str = Depends(current_user)):
    """Edit a persona note's body and the three metadata keys the inspector owns.

    ``system_prompt`` is required. ``model``, ``temperature`` and ``stage``
    are optional: omitting one leaves the frontmatter key unchanged, an empty
    ``stage`` removes it, and an explicit JSON ``null`` is refused (a present
    field is always a string or a number). Unknown fields are refused too, so
    a misspelled key cannot silently keep the old value. Every other
    frontmatter key is preserved and the replacement is atomic.
    """
    from src.config import resolve_project_dir  # Digital_Humanities

    from ..core.vault.prompt_writer import AgentPromptError, save_agent_note

    unknown = sorted(set(payload) - _AGENT_NOTE_FIELDS)
    if unknown:
        return {"ok": False,
                "error": f"Unknown field(s): {', '.join(unknown)}."}

    for field in ("model", "temperature", "stage"):
        if field in payload and payload[field] is None:
            return {"ok": False,
                    "error": f"'{field}' may not be null; omit it to leave "
                             "the current value unchanged."}

    user_id = session_user
    project_id = str(payload.get("project_id") or "").strip()
    agent_id = str(payload.get("agent_id") or "").strip()
    if not user_id or not project_id or not agent_id:
        return {"ok": False,
                "error": "user_id, project_id and agent_id are required."}

    persona_folder = str(payload.get("persona_folder") or "").strip()
    vault_path, folder_error = _resolved_persona_folder(
        user_id, project_id, persona_folder)
    if vault_path is None:
        return {"ok": False, "error": folder_error}

    metadata_fields = {
        field: payload[field]
        for field in ("model", "temperature", "stage")
        if field in payload
    }
    try:
        target = _prompt_target(vault_path, user_id, agent_id)
        note = save_agent_note(
            target,
            agent_id,
            system_prompt=payload.get("system_prompt"),
            **metadata_fields,
        )
    except AgentPromptError as exc:
        return {"ok": False, "error": str(exc)}
    except OSError as exc:
        logger.warning("[agent-note] write failed: %s", exc)
        return {"ok": False, "error": f"Could not save the note: {exc}"}

    byte_count = len(note.system_prompt.encode("utf-8"))
    logger.info(
        "[agent-note] save user=%s project=%s agent=%s model=%s "
        "temperature=%s stage=%s bytes=%d note=%s",
        user_id, project_id, note.agent_id, note.model, note.temperature,
        note.stage, byte_count, note.note_path)
    return {
        "ok": True,
        "agent_id": note.agent_id,
        "label": note.label,
        "model": note.model,
        "temperature": note.temperature,
        "stage": note.stage,
        "pipeline": note.pipeline,
        "system_prompt": note.system_prompt,
        "note_path": note.note_path,
        "bytes": byte_count,
        "applies_to": "next-run",
    }


@router.post("/api/discourse/canvas-agent-chat")
def api_canvas_agent_chat(payload: Dict[str, Any] = Body(...),
                          session_user: str = Depends(current_user)):
    """Hold a conversation with one agent from the project's workflow vault.

    The agent's persona is its note body, re-read from
    ``Verse/02.research_vault`` on every message. The stream is
    newline-delimited JSON (``start``, ``delta``…, ``final``), matching the
    agent subsystem's existing transport; a rejected request is a single
    ``final`` envelope with ``ok: false``, so failures travel over the same
    parser as replies. ``history`` is the browser's per-agent transcript and
    is optional.
    """
    from ..core.agent.persona_chat import stream_canvas_agent_response

    history = payload.get("history")
    deep_thought = payload.get("deep_thought")
    raw_max_tokens = payload.get("max_tokens")
    try:
        max_tokens_override = (int(raw_max_tokens)
                               if raw_max_tokens not in (None, "") else None)
    except (TypeError, ValueError):
        max_tokens_override = None
    raw_temperature = payload.get("temperature")
    try:
        temperature_override = (float(raw_temperature)
                                if raw_temperature not in (None, "")
                                else None)
    except (TypeError, ValueError):
        temperature_override = None
    raw_repetition = payload.get("repetition_penalty")
    try:
        repetition_penalty = (float(raw_repetition)
                              if raw_repetition not in (None, "")
                              else None)
    except (TypeError, ValueError):
        repetition_penalty = None
    system_prompt_override = str(
        payload.get("system_prompt_override") or "").strip()[:200_000]
    return ndjson_response(
        stream_canvas_agent_response(
            user_id=session_user,
            project_id=str(payload.get("project_id") or "").strip(),
            agent_id=str(payload.get("agent_id", "")),
            user_message=str(payload.get("user_message", "")),
            history=history if isinstance(history, list) else [],
            deep_thought=(deep_thought if isinstance(deep_thought, bool)
                          else None),
            reasoning_depth=str(
                payload.get("reasoning_depth") or "").strip() or None,
            thinking_tier=str(
                payload.get("thinking_tier") or "").strip() or None,
            max_tokens_override=max_tokens_override,
            temperature_override=temperature_override,
            repetition_penalty=repetition_penalty,
            system_prompt_override=system_prompt_override,
            rag_query=str(payload.get("rag_query") or "").strip(),
            session_id=str(payload.get("session_id") or "").strip(),
            title=str(payload.get("title") or "").strip(),
            persona_folder=str(payload.get("persona_folder") or "").strip(),
        )
    )


@router.get("/api/discourse/conversations")
def api_list_conversations(user_id: str = "", project_id: str = "",
                           session_user: str = Depends(current_user)):
    """Saved chat/deliberation transcripts under ``Verse/conversations_log``."""
    from ..core.telemetry.conversation_store import (
        conversations_dir,
        list_conversations,
    )

    user_id = session_user
    if not user_id.strip() or not project_id.strip():
        return JSONResponse({"ok": False, "error": (
            "user_id and project_id are required")}, headers=_NO_STORE)
    try:
        directory = conversations_dir(user_id, project_id)
        rows = list_conversations(user_id, project_id)
    except Exception as exc:  # noqa: BLE001 — a listing must answer
        logger.warning("[conversations] list failed: %s", exc)
        return JSONResponse({"ok": False, "error": str(exc)},
                            headers=_NO_STORE)
    return JSONResponse(
        {"ok": True, "directory": str(directory), "conversations": rows},
        headers=_NO_STORE)


@router.get("/api/discourse/conversations/file")
def api_conversation_file(user_id: str = "", project_id: str = "",
                          name: str = "",
                          session_user: str = Depends(current_user)):
    """Download one saved ``.json`` or ``.md`` transcript."""
    from ..core.telemetry.conversation_store import (
        ConversationLogError,
        load_conversation,
        render_markdown,
        resolve_conversation_file,
    )

    user_id = session_user
    try:
        path = resolve_conversation_file(user_id, project_id, name)
    except (ConversationLogError, OSError, ValueError) as exc:
        return JSONResponse({"ok": False, "error": str(exc)},
                            headers=_NO_STORE)
    if path.suffix == ".md":
        # Render from the JSON source so a download of an older record gets
        # today's Markdown formatter and the repaired DeepThought trace,
        # not the raw file written by the old exporter.
        try:
            record = load_conversation(user_id, project_id, path.name)
        except (ConversationLogError, OSError, ValueError) as exc:
            return JSONResponse({"ok": False, "error": str(exc)},
                                headers=_NO_STORE)
        return Response(
            content=render_markdown(record),
            media_type="text/markdown",
            headers={"Content-Disposition":
                     f'attachment; filename="{path.name}"'},
        )
    return FileResponse(path, media_type="application/json",
                        filename=path.name)


@router.post("/api/discourse/conversations/save")
def api_save_conversation(payload: Dict[str, Any] = Body(...),
                          session_user: str = Depends(current_user)):
    """Manual snapshot of the browser's transcript for one chat session."""
    from ..core.telemetry.conversation_store import (
        ConversationLogError,
        save_transcript,
    )

    user_id = session_user
    project_id = str(payload.get("project_id") or "").strip()
    conversation_id = str(payload.get("session_id")
                          or payload.get("conversation_id") or "").strip()
    turns = payload.get("turns")
    if not user_id or not project_id:
        return JSONResponse({"ok": False, "error": (
            "user_id and project_id are required")}, headers=_NO_STORE)
    if not conversation_id:
        return JSONResponse({"ok": False, "error": (
            "session_id is required")}, headers=_NO_STORE)
    if not isinstance(turns, list) or not turns:
        return JSONResponse({"ok": False, "error": (
            "turns must be a non-empty array")}, headers=_NO_STORE)
    try:
        result = save_transcript(
            user_id=user_id, project_id=project_id,
            conversation_id=conversation_id, turns=turns,
            kind=str(payload.get("kind") or "chat"),
            title=str(payload.get("title") or ""),
            cognitive_mode=str(payload.get("cognitive_mode") or "SYSTEM_2"),
            deep_thought_enabled=bool(
                payload.get("deep_thought_enabled", True)),
            metadata={"manual": True})
    except (ConversationLogError, OSError, ValueError) as exc:
        return JSONResponse({"ok": False, "error": str(exc)},
                            headers=_NO_STORE)
    return JSONResponse({"ok": True, **result}, headers=_NO_STORE)


@router.post("/api/discourse/canvas-agent-chat/{run_id}/pause")
def api_canvas_agent_chat_pause(run_id: str, request: Request,
                                session_user: str = Depends(current_user)):
    """Hold one persona stream at its next provider chunk.

    The browser names the run by the ``run_id`` from the stream's ``start``
    envelope. The stream acknowledges with a ``paused`` envelope only when it
    has actually stopped, which keeps "pause pending" from being mistaken for
    "paused". An unknown id — the reply finished before the click — is
    reported, not raised, so the chat cell can settle on its final envelope.
    """
    from ..core.agent.persona_chat import pause_run, run_owner

    owner = run_owner(run_id.strip())
    if owner:
        authorize_owner(request, owner, session_user)
    accepted = pause_run(run_id.strip())
    return {
        "ok": accepted,
        "run_id": run_id.strip(),
        "status": "pause-pending" if accepted else "not-running",
    }


@router.post("/api/discourse/canvas-agent-chat/{run_id}/continue")
def api_canvas_agent_chat_continue(run_id: str, request: Request,
                                   session_user: str = Depends(current_user)):
    """Release a paused persona stream from where it stopped.

    Continue resumes the same provider stream, not a new turn: the reply is
    the one already in progress. The ``resumed`` envelope confirms the
    release, mirroring the pause acknowledgement.
    """
    from ..core.agent.persona_chat import continue_run, run_owner

    owner = run_owner(run_id.strip())
    if owner:
        authorize_owner(request, owner, session_user)
    accepted = continue_run(run_id.strip())
    return {
        "ok": accepted,
        "run_id": run_id.strip(),
        "status": "running" if accepted else "not-running",
    }


@router.post("/api/discourse/canvas-agent-chat/{run_id}/cancel")
def api_canvas_agent_chat_cancel(run_id: str, request: Request,
                                 session_user: str = Depends(current_user)):
    """End a persona stream the browser is abandoning.

    Aborting the fetch closes a streaming generator only once it next
    touches the socket; a generator held at a pause checkpoint is blocked
    and cannot notice. Cancel wakes it so the worker and the provider stream
    are released at once.
    """
    from ..core.agent.persona_chat import cancel_run, run_owner

    owner = run_owner(run_id.strip())
    if owner:
        authorize_owner(request, owner, session_user)
    accepted = cancel_run(run_id.strip())
    return {
        "ok": accepted,
        "run_id": run_id.strip(),
        "status": "cancelled" if accepted else "not-running",
    }


@router.post("/api/discourse/canvas-agent-chat/transcribe")
def api_canvas_agent_chat_transcribe(
    audio: UploadFile = File(...),
    language: Optional[str] = Form(None),
    session_user: str = Depends(current_user),
):
    """Transcribe one microphone recording for the agent-chat composer.

    The browser records a short webm/Opus (or mp4/AAC) clip and posts it as
    the multipart ``audio`` field; the text comes back here and the composer
    inserts it as a draft. Nothing is sent to the agent: the user still
    reviews and sends the message themselves.

    The model is a Hugging Face Whisper checkpoint executed locally (see
    ``core.agent.transcription``), so success is a 200 with the transcript
    and every expected failure carries its own status: 400 for an empty,
    undecodable or silent clip, 413 for an oversized upload, 503 when the
    transformers/ffmpeg stack or the model is missing, 500 when the model
    itself fails.
    """
    from ..core.agent.transcription import (
        MAX_AUDIO_BYTES,
        AudioDecodeError,
        AudioTooLarge,
        EmptyAudio,
        NoSpeechDetected,
        TranscriptionFailed,
        TranscriptionUnavailable,
        model_name,
        transcribe_audio_bytes,
    )

    lang = (language or "").strip().lower() or None
    if lang is not None and not re.fullmatch(r"[a-z]{2,3}", lang):
        return JSONResponse(status_code=400, content={
            "ok": False,
            "error": "language must be an ISO code such as 'en' or 'el'.",
        })

    raw = audio.file.read(MAX_AUDIO_BYTES + 1)
    if not raw:
        return JSONResponse(status_code=400, content={
            "ok": False,
            "error": "The recording was empty — hold the mic button and speak.",
        })
    if len(raw) > MAX_AUDIO_BYTES:
        return JSONResponse(status_code=413, content={
            "ok": False,
            "error": "The recording is too large; keep dictation clips under 25 MB.",
        })

    try:
        text = transcribe_audio_bytes(raw, language=lang).strip()
    except (EmptyAudio, AudioDecodeError, NoSpeechDetected) as exc:
        return JSONResponse(status_code=400, content={
            "ok": False, "error": str(exc),
        })
    except AudioTooLarge as exc:
        return JSONResponse(status_code=413, content={
            "ok": False, "error": str(exc),
        })
    except TranscriptionUnavailable as exc:
        logger.warning("[transcribe] ASR unavailable: %s", exc)
        return JSONResponse(status_code=503, content={
            "ok": False, "error": str(exc),
        })
    except TranscriptionFailed as exc:
        logger.warning("[transcribe] ASR failed: %s", exc)
        return JSONResponse(status_code=500, content={
            "ok": False, "error": str(exc),
        })
    except Exception as exc:  # noqa: BLE001 — keep the stream of requests alive
        logger.exception("[transcribe] unexpected ASR failure")
        return JSONResponse(status_code=500, content={
            "ok": False, "error": f"Unexpected transcription failure: {exc}",
        })

    if not text:
        return JSONResponse(status_code=400, content={
            "ok": False,
            "error": "No speech detected — try again closer to the microphone.",
        })

    logger.info("[transcribe] %d bytes → %d chars with %s",
                len(raw), len(text), model_name())
    return {"ok": True, "text": text, "model": model_name()}


@router.post("/api/divergence")
def api_divergence(payload: Dict[str, Any] = Body(...),
                   session_user: str = Depends(current_user)):
    from src.tools.statistics import (  # Digital_Humanities
        compute_corpus_divergence,
        compute_log_odds_ratio,
    )

    text_a = payload.get("text_a", "")
    text_b = payload.get("text_b", "")
    if not text_a.strip() or not text_b.strip():
        return {"ok": False, "error": "Both corpora are required."}
    try:
        stats = compute_corpus_divergence(text_a, text_b)
        logodds_df = compute_log_odds_ratio(text_a, text_b, top_n=15)
        return {"ok": True,
                "divergence": {k: (float(v) if isinstance(v, (int, float)) else v)
                               for k, v in stats.items()},
                "log_odds": {"columns": list(logodds_df.columns),
                             "rows": logodds_df.fillna("").values.tolist()}}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


@router.post("/api/health_report")
def api_health_report(payload: Dict[str, Any] = Body(...),
                      session_user: str = Depends(current_user)):
    """Ontology invariant verification (I–V) against a TTL graph."""
    ttl = payload.get("ttl", "")
    if not ttl.strip():
        return {"ok": False, "error": "Empty TTL."}
    health = health_fields(ttl, genre=payload.get("genre"))
    if "error" in health:
        return {"ok": False, "error": health["error"]}
    return {"ok": True, "health": health}
