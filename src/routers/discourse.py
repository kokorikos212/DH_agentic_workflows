"""Discourse analytics endpoints: synthesis, SPARQL, divergence, health."""

import json
import logging
import os
import re
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import APIRouter, Body, File, Form, Response, UploadFile
from fastapi.responses import JSONResponse, StreamingResponse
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
def api_triage(payload: Dict[str, Any] = Body(...)):
    """Classify a corpus before synthesis. Deterministic; no model call."""
    text = payload.get("text", "")
    if not isinstance(text, str) or not text.strip():
        return {"ok": False, "error": "A non-empty 'text' string is required."}
    return {"ok": True, "genre": detect_discourse_genre(text).value}


@router.post("/api/synthesize_graph")
def api_synthesize(payload: Dict[str, Any] = Body(...)):
    raw_genre = payload.get("genre")
    genre = coerce_genre(raw_genre)
    if raw_genre is not None and genre is None:
        return {"ok": False,
                "error": f"Unknown genre: {raw_genre!r}. Expected one of "
                         "resolution, deliberation, statement."}
    text = payload.get("text", "")
    if genre is None:
        genre = detect_discourse_genre(text)
    ttl, html_doc, note = build_discourse_graph(
        text,
        payload.get("user_id", "researcher_alpha"),
        payload.get("project_id", "assembly_deliberation"),
        genre=genre,
    )
    try:
        graph_json = ttl_to_graph_json(ttl)
    except Exception:
        graph_json = {"nodes": [], "edges": []}
    return {"ok": bool(ttl), "ttl": ttl, "html": html_doc, "note": note,
            "genre": genre.value,
            "nodes": graph_json["nodes"], "edges": graph_json["edges"],
            "health": health_fields(ttl, genre=genre)}


@router.post("/api/graphs/save")
def api_save_graph(payload: Dict[str, Any] = Body(...)):
    """Persist the canvas's Turtle document into the user's ``graphs/`` folder.

    The Studio's export button downloads a copy; this one keeps the reviewed
    graph inside Talos under ``data/users/<user_id>/graphs/``. Filenames carry
    the project and a timestamp, so repeated reviews never overwrite one
    another.
    """
    return save_user_graph(
        payload.get("user_id", ""),
        payload.get("project_id", ""),
        payload.get("ttl", ""),
    )


@router.post("/api/graphs/reveal")
def api_reveal_graph(payload: Dict[str, Any] = Body(...)):
    """Show the folder that holds a just-saved Turtle graph.

    A browser cannot navigate an ``http`` page to ``file://``, so the Studio
    asks the backend — which runs on the user's own machine — to open the
    directory with the desktop's file manager. Only a file directly inside
    the caller's ``graphs/`` folder is accepted; the path is re-resolved and
    containment-checked before the opener is spawned.
    """
    return reveal_user_graph(
        payload.get("user_id", ""),
        payload.get("rel_path", ""),
    )


@router.post("/api/sparql")
def api_sparql(payload: Dict[str, Any] = Body(...)):
    ttl = payload.get("ttl", "")
    query = payload.get("query", "")
    try:
        df = execute_query(ttl, query)
        return {"ok": True, "columns": list(df.columns),
                "rows": df.fillna("").values.tolist()}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


@router.post("/api/sparql/batch")
def api_sparql_batch(payload: Dict[str, Any] = Body(...)):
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
                payload.get("user_id"), payload.get("project_id"))
    return evaluate_presets(ttl, genre=payload.get("genre"))


@router.get("/api/presets")
def api_presets():
    """The deliberative-quality metrics this deployment defines.

    Served from this repository's own registry rather than the engine's: the
    frontend currently ships its own copy of the queries client-side, so this
    endpoint is the server-side record of what the metrics *are* — see
    ``docs/EXPLAINABILITY_GRAPH.md``.
    """
    return {"ok": True, "presets": list(PRESET_QUERIES.keys())}


@router.get("/api/sparql/assistant/examples")
def api_sparql_assistant_examples():
    """The sub-agent's public toolbase, as chips for the chat panel.

    Six of the entries are the canonical deliberative-quality metrics; the
    rest are the everyday graph questions. Each carries example phrasings so
    the panel can offer a starting point without the user knowing SPARQL.
    """
    return {"ok": True,
            "examples": [example.to_dict() for example in SPARQL_TOOLBASE]}


@router.post("/api/sparql/assistant")
def api_sparql_assistant(payload: Dict[str, Any] = Body(...)):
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
    logger.info("[sparql-assistant] question=%r user=%s project=%s graph=%d chars",
                message[:160], payload.get("user_id"),
                payload.get("project_id"), len(ttl))
    return ask_sparql_assistant(
        message,
        user_id=str(payload.get("user_id") or ""),
        project_id=str(payload.get("project_id") or ""),
        ttl=ttl[:2_000_000],
        history=history,
    )


@router.get("/api/discourse/workflow-graph")
def api_workflow_graph(user_id: str = "researcher_alpha",
                       project_id: str = "assembly_deliberation",
                       experiment: str = "",
                       topology: str = ""):
    """Vis.js payload for the workflow vault, a network run or a demo graph.

    Notes under ``<project>/Verse/02.research_vault`` typed
    ``agent-workflow-node`` become agent nodes carrying their pipeline, model
    and system prompt; their ``outputs`` wikilinks become directed data-flow
    edges. A missing vault is reported as a failure rather than as an empty
    canvas, which would look like a vault with no workflows in it.

    With ``experiment``, the payload is the subject graph of one run under
    ``EXPERIMENTS/Networks/<experiment>``. With ``topology``, it is a
    read-only preview of one demo graph (``line``, ``small_world``,
    ``scale_free`` or ``modular``); the preview carries the demo defaults the
    setup form prefills.
    """
    from src.config import resolve_project_dir  # Digital_Humanities

    vault_path = (resolve_project_dir(user_id, project_id)
                  / "Verse" / "02.research_vault")
    if not vault_path.is_dir():
        return {"ok": False, "error": f"Vault path '{vault_path}' not found."}

    if experiment.strip():
        try:
            return load_network_graph(vault_path, experiment)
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
                vault_path, topology, library_dir=library,
                eligible_agent_ids=eligible)
        except (NetworkExperimentError, OSError, ValueError) as exc:
            return {"ok": False, "error": str(exc)}

    graph = ObsidianWorkflowParser(vault_path).parse_workflow_graph()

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

    _overlay_canonical_prompts(vault_path, user_id, nodes, id_key="id")

    # Deterministic payloads keep the canvas and the tests stable across runs.
    nodes.sort(key=lambda node: node["id"])
    edges.sort(key=lambda edge: (edge["from"], edge["to"]))
    return {"ok": True, "nodes": nodes, "edges": edges}


@router.get("/api/discourse/obsidian-canvas")
def api_obsidian_canvas(response: Response,
                        user_id: str = "researcher_alpha",
                        project_id: str = "assembly_deliberation",
                        canvas: str = ""):
    """List the vault's ``.canvas`` layouts, or serve one spatial payload.

    Without ``canvas`` the response is a picker: name, vault-relative path
    and node/edge counts for every canvas under
    ``<project>/Verse/02.research_vault``. A malformed canvas is one entry
    carrying ``error`` instead of failing the whole listing.

    With ``canvas`` the response is the parsed layout: positions, groups,
    edges, and — for file nodes whose note is typed ``agent-workflow-node`` —
    the same persona metadata the RDF workflow view exposes. A missing vault,
    an unknown canvas, invalid JSON and a path outside the vault are reported
    as ``ok: false`` rather than raised as 500s.

    The response is uncached: an Obsidian user can save a canvas while the
    Studio is open, and the next view switch must see the new layout.
    """
    from src.config import resolve_project_dir  # Digital_Humanities

    response.headers["Cache-Control"] = "no-store"
    vault_path = (resolve_project_dir(user_id, project_id)
                  / "Verse" / "02.research_vault")
    if not vault_path.is_dir():
        return {"ok": False, "error": f"Vault path '{vault_path}' not found."}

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


@router.post("/api/discourse/canvas-schema")
def api_save_canvas_schema(response: Response,
                           payload: Dict[str, Any] = Body(...)):
    """Materialize drawn agent connections as a temporary schema canvas.

    The browser owns the interaction (drag from a card side to another agent);
    this endpoint turns the current edge set into a real ``.canvas`` a
    deliberation can use.  Only agent file cards are kept, only edges between
    them are written, and the file is a marked draft so it is safe to
    overwrite.  A user-authored schema with the same name is never clobbered.
    """
    from src.config import resolve_project_dir  # Digital_Humanities

    response.headers["Cache-Control"] = "no-store"
    user_id = str(payload.get("user_id") or "").strip()
    project_id = str(payload.get("project_id") or "").strip()
    canvas = str(payload.get("canvas") or "").strip()
    raw_edges = payload.get("edges") or []
    if not user_id or not project_id or not canvas:
        return {"ok": False,
                "error": "user_id, project_id and canvas are required."}
    if not isinstance(raw_edges, list):
        return {"ok": False, "error": "edges must be a list."}

    vault_path = (resolve_project_dir(user_id, project_id)
                  / "Verse" / "02.research_vault")
    if not vault_path.is_dir():
        return {"ok": False, "error": f"Vault path '{vault_path}' not found."}
    try:
        source_path = resolve_canvas_file(vault_path, canvas)
        parsed = ObsidianCanvasParser(source_path, vault_path).parse_canvas()
    except (CanvasParseError, FileNotFoundError, OSError) as exc:
        return {"ok": False, "error": str(exc)}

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
        return {"ok": False,
                "error": "the canvas needs at least two agent cards."}

    sides = {"top", "right", "bottom", "left"}
    edges = []
    seen_pairs = set()
    for index, raw_edge in enumerate(raw_edges):
        if not isinstance(raw_edge, dict):
            continue
        from_node = str(raw_edge.get("fromNode") or "").strip()
        to_node = str(raw_edge.get("toNode") or "").strip()
        if (from_node not in node_ids or to_node not in node_ids
                or from_node == to_node):
            continue
        pair = (from_node, to_node)
        if pair in seen_pairs:
            continue
        seen_pairs.add(pair)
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
        edges.append(edge)

    schemas_dir = vault_path / "EXPERIMENTS" / "Schemas"
    schemas_dir.mkdir(parents=True, exist_ok=True)
    stem = re.sub(r"[^A-Za-z0-9._-]+", "-", source_path.stem).strip("-")
    stem = stem or "canvas"
    if (source_path.parent == schemas_dir
            and source_path.stem.startswith("draft-")):
        # Editing a generated draft updates it in place instead of nesting
        # draft-draft-… files.
        target = source_path
    else:
        target = schemas_dir / f"draft-{stem}.canvas"
    try:
        target.resolve().relative_to(vault_path.resolve())
    except (OSError, ValueError):
        return {"ok": False, "error": "draft path escapes the vault."}

    if target.exists():
        try:
            existing = json.loads(target.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            existing = None
        marker = existing.get("talos") if isinstance(existing, dict) else None
        if not (isinstance(marker, dict) and marker.get("draft") is True):
            return {"ok": False, "error": (
                f"'{target.name}' already exists and is not a generated "
                "draft; rename it or choose another canvas.")}

    document = {
        "nodes": nodes,
        "edges": edges,
        "talos": {
            "draft": True,
            "source": parsed.get("path")
            or source_path.relative_to(vault_path).as_posix(),
            "generated_at": datetime.now(timezone.utc).strftime(
                "%Y-%m-%dT%H:%M:%SZ"),
        },
    }
    temp_path = target.with_suffix(".canvas.tmp")
    try:
        temp_path.write_text(
            json.dumps(document, ensure_ascii=False, indent="\t") + "\n",
            encoding="utf-8")
        os.replace(temp_path, target)
    except OSError as exc:
        temp_path.unlink(missing_ok=True)
        logger.warning("[canvas-schema] write failed: %s", exc)
        return {"ok": False,
                "error": f"Could not write the draft schema: {exc}"}

    logger.info("[canvas-schema] wrote %s (%d nodes, %d edges)",
                target, len(nodes), len(edges))
    return {
        "ok": True,
        "path": target.relative_to(vault_path).as_posix(),
        "nodes": len(nodes),
        "edges": len(edges),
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


@router.post("/api/discourse/canvas-schema/save")
def api_save_experiment_schema(response: Response,
                               payload: Dict[str, Any] = Body(...)):
    """Promote a temporary draft into a durable experiment schema.

    The saved canvas keeps only the *active* cast: agent cards incident to at
    least one connection.  Isolated cards remain available in the temporary
    draft but never enter an experiment by accident.  A generated schema can
    be replaced after confirmation; a hand-authored canvas with the same name
    is never overwritten.
    """
    from src.config import resolve_project_dir  # Digital_Humanities

    response.headers["Cache-Control"] = "no-store"
    user_id = str(payload.get("user_id") or "").strip()
    project_id = str(payload.get("project_id") or "").strip()
    draft_ref = str(payload.get("draft") or "").strip()
    name = str(payload.get("name") or "").strip()
    overwrite = payload.get("overwrite") is True
    if not user_id or not project_id or not draft_ref:
        return {"ok": False,
                "error": "user_id, project_id and draft are required."}

    vault_path = (resolve_project_dir(user_id, project_id)
                  / "Verse" / "02.research_vault")
    if not vault_path.is_dir():
        return {"ok": False, "error": f"Vault path '{vault_path}' not found."}

    schemas_dir = vault_path / "EXPERIMENTS" / "Schemas"
    try:
        draft_path = resolve_canvas_file(vault_path, draft_ref)
        draft_path.resolve().relative_to(schemas_dir.resolve())
    except (CanvasParseError, FileNotFoundError, OSError, ValueError) as exc:
        return {"ok": False,
                "error": f"Temporary schema not found under "
                         f"EXPERIMENTS/Schemas: {exc}"}

    try:
        draft_document = json.loads(draft_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return {"ok": False,
                "error": f"Could not read the temporary schema: {exc}"}
    marker = draft_document.get("talos") if isinstance(
        draft_document, dict) else None
    if not (isinstance(marker, dict) and marker.get("draft") is True):
        return {"ok": False, "error": (
            f"'{draft_path.name}' is not a generated temporary schema; "
            "draw connections on a canvas first.")}

    try:
        parsed = ObsidianCanvasParser(draft_path, vault_path).parse_canvas()
    except (CanvasParseError, FileNotFoundError, OSError) as exc:
        return {"ok": False,
                "error": f"Could not parse the temporary schema: {exc}"}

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
    node_ids = {node["id"] for node in nodes}
    if len(nodes) < 2:
        return {"ok": False,
                "error": "the temporary schema needs at least two agent cards."}

    sides = {"top", "right", "bottom", "left"}
    edges = []
    seen_pairs = set()
    for index, raw_edge in enumerate(parsed.get("edges") or []):
        if not isinstance(raw_edge, dict):
            continue
        from_node = str(raw_edge.get("fromNode") or "").strip()
        to_node = str(raw_edge.get("toNode") or "").strip()
        if (from_node not in node_ids or to_node not in node_ids
                or from_node == to_node):
            continue
        pair = (from_node, to_node)
        if pair in seen_pairs:
            continue
        seen_pairs.add(pair)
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
        edges.append(edge)

    if not edges:
        return {"ok": False, "error": (
            "the temporary schema has no connections; connect at least two "
            "agents before saving it as an experiment schema.")}

    active_ids = {edge["fromNode"] for edge in edges}
    active_ids.update(edge["toNode"] for edge in edges)
    active_nodes = [node for node in nodes if node["id"] in active_ids]
    if len(active_nodes) < 2:
        return {"ok": False, "error": (
            "the temporary schema needs a connection between at least two "
            "agents.")}
    active_agent_ids = [agent_ids_by_node[node["id"]]
                        for node in active_nodes]
    if len(active_agent_ids) != len(set(active_agent_ids)):
        return {"ok": False, "error": (
            "an agent appears more than once among the connected cards; "
            "remove the duplicate before saving the schema.")}

    stem = _schema_stem(name)
    if not stem:
        return {"ok": False, "error": "A schema name is required."}
    if len(stem) > 80:
        return {"ok": False,
                "error": "The schema name is too long (80 characters max)."}

    target = schemas_dir / f"{stem}.canvas"
    try:
        target.resolve().relative_to(vault_path.resolve())
    except (OSError, ValueError):
        return {"ok": False, "error": "schema path escapes the vault."}
    if target.resolve() == draft_path.resolve():
        return {"ok": False, "error": (
            "Choose a name that differs from the temporary draft's name.")}

    existed = target.exists()
    if existed:
        try:
            existing = json.loads(target.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            existing = None
        existing_marker = existing.get("talos") if isinstance(
            existing, dict) else None
        generated = (isinstance(existing_marker, dict)
                     and existing_marker.get("schema") is True)
        if not generated:
            return {"ok": False, "error": (
                f"Schema '{target.name}' already exists and was not generated "
                "by Talos; choose another name.")}
        if not overwrite:
            return {"ok": False, "error": (
                f"Schema '{target.name}' already exists; choose another name "
                "or confirm overwrite.")}

    document = {
        "nodes": active_nodes,
        "edges": edges,
        "talos": {
            "schema": True,
            "name": stem,
            "created_at": datetime.now(timezone.utc).strftime(
                "%Y-%m-%dT%H:%M:%SZ"),
            "source_draft": draft_path.relative_to(vault_path).as_posix(),
            "source_canvas": marker.get("source"),
            "active_agent_ids": active_agent_ids,
        },
    }
    temp_path = target.with_suffix(".canvas.tmp")
    try:
        temp_path.write_text(
            json.dumps(document, ensure_ascii=False, indent="\t") + "\n",
            encoding="utf-8")
        os.replace(temp_path, target)
    except OSError as exc:
        temp_path.unlink(missing_ok=True)
        logger.warning("[canvas-schema] save failed: %s", exc)
        return {"ok": False,
                "error": f"Could not write the experiment schema: {exc}"}

    logger.info("[canvas-schema] saved %s (%d active agents, %d edges)",
                target, len(active_nodes), len(edges))
    return {
        "ok": True,
        "path": target.relative_to(vault_path).as_posix(),
        "nodes": len(active_nodes),
        "edges": len(edges),
        "active_agents": len(active_nodes),
        "overwritten": existed,
    }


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
def api_agent_prompt(payload: Dict[str, Any] = Body(...)):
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

    user_id = str(payload.get("user_id", "")).strip()
    project_id = str(payload.get("project_id", "")).strip()
    if not user_id or not project_id:
        return {"ok": False, "error": "user_id and project_id are required."}

    vault_path = (resolve_project_dir(user_id, project_id)
                  / "Verse" / "02.research_vault")
    if not vault_path.is_dir():
        return {"ok": False, "error": f"Vault path '{vault_path}' not found."}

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
    "model", "temperature", "stage",
})


@router.get("/api/discourse/agent-note")
def api_get_agent_note(user_id: str = "", project_id: str = "",
                       agent_id: str = ""):
    """Read one persona note: metadata plus the editable prompt body.

    The note inspector shows the same fields a run will use. The lookup is
    the prompt writer's, so the note read here is exactly the note a save
    would edit. A missing vault, an unknown agent, a non-persona note, a
    duplicate id and a symlink are all reported as ``ok: false`` rather than
    raised.
    """
    from src.config import resolve_project_dir  # Digital_Humanities

    from ..core.vault.prompt_writer import AgentPromptError, load_agent_note

    user_id = str(user_id).strip()
    project_id = str(project_id).strip()
    agent_id = str(agent_id).strip()
    if not user_id or not project_id or not agent_id:
        return {"ok": False,
                "error": "user_id, project_id and agent_id are required."}

    vault_path = (resolve_project_dir(user_id, project_id)
                  / "Verse" / "02.research_vault")
    if not vault_path.is_dir():
        return {"ok": False, "error": f"Vault path '{vault_path}' not found."}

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
def api_save_agent_note(payload: Dict[str, Any] = Body(...)):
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

    user_id = str(payload.get("user_id") or "").strip()
    project_id = str(payload.get("project_id") or "").strip()
    agent_id = str(payload.get("agent_id") or "").strip()
    if not user_id or not project_id or not agent_id:
        return {"ok": False,
                "error": "user_id, project_id and agent_id are required."}

    vault_path = (resolve_project_dir(user_id, project_id)
                  / "Verse" / "02.research_vault")
    if not vault_path.is_dir():
        return {"ok": False, "error": f"Vault path '{vault_path}' not found."}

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
def api_canvas_agent_chat(payload: Dict[str, Any] = Body(...)):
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
    return StreamingResponse(
        stream_canvas_agent_response(
            user_id=str(payload.get("user_id", "")).strip(),
            project_id=str(payload.get("project_id", "")).strip(),
            agent_id=str(payload.get("agent_id", "")),
            user_message=str(payload.get("user_message", "")),
            history=history if isinstance(history, list) else [],
        ),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
    )


@router.post("/api/discourse/canvas-agent-chat/{run_id}/pause")
def api_canvas_agent_chat_pause(run_id: str):
    """Hold one persona stream at its next provider chunk.

    The browser names the run by the ``run_id`` from the stream's ``start``
    envelope. The stream acknowledges with a ``paused`` envelope only when it
    has actually stopped, which keeps "pause pending" from being mistaken for
    "paused". An unknown id — the reply finished before the click — is
    reported, not raised, so the chat cell can settle on its final envelope.
    """
    from ..core.agent.persona_chat import pause_run

    accepted = pause_run(run_id.strip())
    return {
        "ok": accepted,
        "run_id": run_id.strip(),
        "status": "pause-pending" if accepted else "not-running",
    }


@router.post("/api/discourse/canvas-agent-chat/{run_id}/continue")
def api_canvas_agent_chat_continue(run_id: str):
    """Release a paused persona stream from where it stopped.

    Continue resumes the same provider stream, not a new turn: the reply is
    the one already in progress. The ``resumed`` envelope confirms the
    release, mirroring the pause acknowledgement.
    """
    from ..core.agent.persona_chat import continue_run

    accepted = continue_run(run_id.strip())
    return {
        "ok": accepted,
        "run_id": run_id.strip(),
        "status": "running" if accepted else "not-running",
    }


@router.post("/api/discourse/canvas-agent-chat/{run_id}/cancel")
def api_canvas_agent_chat_cancel(run_id: str):
    """End a persona stream the browser is abandoning.

    Aborting the fetch closes a streaming generator only once it next
    touches the socket; a generator held at a pause checkpoint is blocked
    and cannot notice. Cancel wakes it so the worker and the provider stream
    are released at once.
    """
    from ..core.agent.persona_chat import cancel_run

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
def api_divergence(payload: Dict[str, Any] = Body(...)):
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
def api_health_report(payload: Dict[str, Any] = Body(...)):
    """Ontology invariant verification (I–V) against a TTL graph."""
    ttl = payload.get("ttl", "")
    if not ttl.strip():
        return {"ok": False, "error": "Empty TTL."}
    health = health_fields(ttl, genre=payload.get("genre"))
    if "error" in health:
        return {"ok": False, "error": health["error"]}
    return {"ok": True, "health": health}
