"""Discourse analytics endpoints: synthesis, SPARQL, divergence, health."""

import logging
from typing import Any, Dict

from fastapi import APIRouter, Body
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
from ..core.vault.parser import TALOS_WF, ObsidianWorkflowParser

logger = logging.getLogger("talos.routers.discourse")

router = APIRouter()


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


@router.get("/api/discourse/workflow-graph")
def api_workflow_graph(user_id: str = "researcher_alpha",
                       project_id: str = "assembly_deliberation"):
    """Vis.js payload for one project's Obsidian workflow vault.

    Notes under ``<project>/Verse/02.research_vault`` typed
    ``agent-workflow-node`` become agent nodes carrying their model and
    system prompt; their ``outputs`` wikilinks become directed data-flow
    edges. A missing vault is reported as a failure rather than as an empty
    canvas, which would look like a vault with no workflows in it.
    """
    from src.config import resolve_project_dir  # Digital_Humanities

    vault_path = (resolve_project_dir(user_id, project_id)
                  / "Verse" / "02.research_vault")
    if not vault_path.is_dir():
        return {"ok": False, "error": f"Vault path '{vault_path}' not found."}

    graph = ObsidianWorkflowParser(vault_path).parse_workflow_graph()

    nodes = []
    for subject in graph.subjects(RDF.type, TALOS_WF.AgentNode):
        agent_id = str(subject).rsplit("#", 1)[-1]
        nodes.append({
            "id": agent_id,
            "label": str(graph.value(subject, TALOS_WF.label) or agent_id),
            "group": "agent_node",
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

    # Deterministic payloads keep the canvas and the tests stable across runs.
    nodes.sort(key=lambda node: node["id"])
    edges.sort(key=lambda edge: (edge["from"], edge["to"]))
    return {"ok": True, "nodes": nodes, "edges": edges}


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
