#!/usr/bin/env python3
"""
Talos Discourse Studio — FastAPI backend for the React SPA.

Serves the built React app (dist/) at "/", the REST layer under /api/*,
and offline PyVis assets under /lib/*. No Gradio.

Backend engines:
  • Digital_Humanities/src  — auth enclave, key vault, sandboxed ingestion,
    agentic pipeline (Invariants I–V), Authentic Talos PyVis visualizer,
    in-memory SPARQL engine, deliberative health diagnostics, corpus
    divergence statistics.
  • yt-media-pipeline/core  — AudioDownloader stream harvester and Whisper
    ASR (transcribe_audio, 16 kHz mono normalization).

REST layer:
    POST /api/auth             login | register
    GET  /api/projects         sandboxed projects for a user
    GET  /api/files            project sandbox file listing
    POST /api/ingest           stream harvest + ASR + document OCR
    POST /api/synthesize_graph corpus → TTL → rendered graph HTML
    POST /api/sparql           TTL + query → result matrix
    GET  /api/health
    GET  /lib/{path}           local vis-network/tom-select assets (offline render)
    GET  /                     built React SPA (dist/)
"""
from __future__ import annotations

import html as _html
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import logging
import pandas as pd
import uvicorn

# yt-dlp 2026.x prints a Python 3.10 deprecation notice at import; it is
# purely cosmetic — keep the log clean.
logging.getLogger("yt_dlp").setLevel(logging.ERROR)
from fastapi import Body, FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

# ── 0. Cross-repository path binding ─────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent
WORKSPACE_ROOT = PROJECT_ROOT.parent
DH_SRC = WORKSPACE_ROOT / "Digital_Humanities"
YT_SRC = WORKSPACE_ROOT / "yt-media-pipeline"

# Sibling roots first so Digital_Humanities' absolute `from src.*` imports
# always resolve to itself and never to this UI package's shadow modules.
for _p in (DH_SRC, YT_SRC):
    _s = str(_p)
    if _s not in sys.path:
        sys.path.insert(0, _s)
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

# ── 1. Verified backend imports ──────────────────────────────────────────────
from src.auth import (  # noqa: E402
    authenticate_user,
    register_user,
    list_user_projects,
    create_project,
)
from src.config import resolve_project_dir  # noqa: E402
from src.config import config  # noqa: E402
from src.auth_keys import (  # noqa: E402
    load_user_keys,
    save_user_keys,
    resolve_api_key,
    resolve_llm_provider,
    save_llm_provider,
    mask_key,
)
from src.ingestion import (  # noqa: E402
    create_batch_workspace,
    save_transcribed_document,
)
from src.pipeline import run_pipeline  # noqa: E402
from src.pipeline import _build_tool_map  # noqa: E402
from src.tools import ALL_TOOL_DEFINITIONS, filter_tool_definitions  # noqa: E402
from src.visualizer import render_rdf_graph, execute_sparql_query  # noqa: E402
from src.queries import PRESET_SPARQL_QUERIES, execute_sparql  # noqa: E402
from src.analytics.health_diagnostics import graph_health_report  # noqa: E402
from src.tools.statistics import (  # noqa: E402
    compute_log_odds_ratio,
    compute_corpus_divergence,
)
from src.tools.file_manager import list_project_directory  # noqa: E402
from src.tools.transcription import transcribe_document_image  # noqa: E402
from src.tools.terminal import execute_project_bash  # noqa: E402

# yt-media-pipeline — multimodal ingestion & harvesting
from core.audio import AudioDownloader, transcribe_audio  # noqa: E402

# ── 2. Canonical benchmark TTL (fallback for graph synthesis) ────────────────
CANONICAL_BUDGET_TTL = """@prefix ex: <http://example.org/ontology/> .
@prefix ibis: <http://purl.org/ibis#> .
@prefix aif: <http://www.arg.tech/aif#> .
@prefix schema: <https://schema.org/> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .

ex:Issue_Budget a ibis:Issue ;
    rdfs:label "Surplus Budget Allocation" .

ex:Claim_LabFunding a ibis:Position, aif:I-node ;
    rdfs:label "Allocate surplus to computing labs" ;
    aif:claimText "We must prioritize lab equipment. Modernizing our computing labs directly impacts academic output." ;
    ex:justificationWeight "0.82"^^xsd:float ;
    ibis:respondsTo ex:Issue_Budget ;
    ibis:rebuts ex:Claim_HousingSubsidies .

ex:Claim_HousingSubsidies a ibis:Position, aif:I-node ;
    rdfs:label "Prioritize student housing subsidies" ;
    aif:claimText "Computing labs are functional, but 40% of our student body faces acute housing insecurity." ;
    ex:justificationWeight "0.95"^^xsd:float ;
    ibis:respondsTo ex:Issue_Budget ;
    ibis:rebuts ex:Claim_LabFunding .

ex:Speaker_Alex a schema:Person ;
    rdfs:label "Representative Alex" ;
    ibis:asserts ex:Claim_LabFunding .

ex:Speaker_Maria a schema:Person ;
    rdfs:label "Representative Maria" ;
    ibis:asserts ex:Claim_HousingSubsidies .
"""

_LANG_MAP = {"Greek": "el", "English": "en", "Czech": "cs", "Auto-Detect": None}
_YT_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")


def _project_db_dir(user_id: str, project_id: str) -> Path:
    """The user project's `databases` folder (created on demand)."""
    db_dir = resolve_project_dir(user_id, project_id) / "databases"
    db_dir.mkdir(parents=True, exist_ok=True)
    return db_dir


def _normalize_yt_input(link: str) -> str:
    """Accept a bare YouTube video ID and expand it to a watch URL, stripping
    playlist/index query parameters so single-video flows never touch a mix."""
    link = link.strip()
    if _YT_ID_RE.match(link):
        return f"https://www.youtube.com/watch?v={link}"
    if "watch?v=" in link:
        vid = link.split("watch?v=")[1].split("&")[0]
        if _YT_ID_RE.match(vid):
            return f"https://www.youtube.com/watch?v={vid}"
    return link


def _register_yt_download(url: str, info: Dict[str, Any],
                          user_id: str = "", project_id: str = "") -> bool:
    """Register a harvested video in the user project's SQL DB
    (``<project>/databases/youtube_channels.db``, the yt-media-pipeline
    political schema). Mirrors ``core/persistence.py`` Database / Vids.
    """
    try:
        from core.persistence import Database
        db_dir = _project_db_dir(user_id, project_id) if user_id else YT_SRC / "db"
        db = Database(str(db_dir / "youtube_channels.db"))
        upload_date = info.get("upload_date") or ""
        publish = (f"{upload_date[:4]}-{upload_date[4:6]}-{upload_date[6:]}"
                   if len(upload_date) == 8 else upload_date)
        video_youtube_id = info.get("id") or url.rsplit("v=", 1)[-1]
        db.execute(
            "INSERT INTO Vids (title, viewCount, video_length, likeCount, "
            "commentCount, publish_date, video_youtube_id, video_youtube_link) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (info.get("title") or "",
             int(info.get("view_count") or 0),
             int(info.get("duration") or 0),
             int(info.get("like_count") or 0),
             int(info.get("comment_count") or 0),
             publish, video_youtube_id, url),
        )
        db.commit()
        db.close()
        return True
    except Exception:
        return False


def _ensure_all_user_skeletons() -> None:
    """Idempotent backfill of the canonical per-user folder structure."""
    try:
        from src.auth import USERS_DIR, ensure_user_skeleton
        for child in USERS_DIR.iterdir():
            if child.is_dir() and not child.name.startswith("."):
                ensure_user_skeleton(child)
    except Exception:
        pass


def _migrate_legacy_user_settings() -> None:
    """Move settings.json files written by the old CWD-relative key path."""
    legacy_dir = PROJECT_ROOT / "data" / "users"
    if not legacy_dir.is_dir():
        return
    try:
        from src.auth_keys import get_user_settings_path
        for child in legacy_dir.iterdir():
            src_file = child / "settings.json"
            if child.is_dir() and src_file.is_file():
                dst = get_user_settings_path(child.name)
                if not dst.exists():
                    dst.write_text(src_file.read_text(encoding="utf-8"),
                                   encoding="utf-8")
    except Exception:
        pass

# ── 3. Offline-capable Talos canvas embedding ────────────────────────────────
_CDN_RE = re.compile(r'https?://[^"\']*vis-network[^"\']*')


def _localize_pyvis_assets(html_doc: str) -> str:
    """Swap PyVis CDN asset URLs for locally-served copies (Digital_Humanities/lib)."""
    def _sub(m: "re.Match[str]") -> str:
        return "/lib/vis-9.1.2/vis-network.css" if ".css" in m.group(0) \
            else "/lib/vis-9.1.2/vis-network.min.js"
    return _CDN_RE.sub(_sub, html_doc)


def _build_embedded_graph_html(ttl_content: str) -> str:
    """Route TTL through the Authentic Talos PyVis generator and embed the
    canvas (physics freeze, wildcard search, live deletion) in a sandboxed iframe."""
    try:
        raw_html = render_rdf_graph(ttl_content)
        raw_html = _localize_pyvis_assets(raw_html)
    except Exception as exc:  # surface render failures inside the canvas itself
        raw_html = (
            f"<div style='padding:2rem;color:#EF4444;font-family:monospace'>"
            f"RDF render failed: {_html.escape(str(exc))}</div>"
        )
    escaped_doc = _html.escape(raw_html)
    return (
        f'<iframe id="talos-graph-frame" srcdoc="{escaped_doc}" '
        f'width="100%" height="600px" '
        f'style="border: 1px solid #1E293B; border-radius: 12px; background: #0B0F19;" '
        f'sandbox="allow-scripts allow-same-origin"></iframe>'
    )


# ── 4. Engine helpers (shared by the REST layer) ─────────────────────────────
def _synthesize_graph(text: str, user_id: str, project_id: str) -> Tuple[str, str, str]:
    """Corpus → agentic pipeline (Invariants I–V) → TTL → rendered canvas.

    Returns (ttl, html_doc, note).
    """
    if not text.strip():
        return "", "", "Error: empty corpus."
    ttl, note = "", ""
    try:
        result = run_pipeline(
            user_prompt=text,
            system_prompt=(
                "Extract the deliberation into an IBIS/AIF/SKOS knowledge graph. "
                "Invariants: 100% single-component connectivity; rdfs:label 3-7 words; "
                "verbatim aif:claimText. Return a JSON object whose 'ttl' field "
                "holds the Turtle RDF document."
            ),
            max_iterations=12,
            user_id=user_id,
        )
        if isinstance(result, str) and "@prefix" in result:
            ttl = result
        elif isinstance(result, str) and result.strip().startswith("{"):
            # DeepSeek json_object mode returns JSON; pull the TTL field out.
            try:
                parsed = json.loads(result)
                if isinstance(parsed, dict):
                    for key in ("ttl", "turtle", "rdf"):
                        if isinstance(parsed.get(key), str) and "@prefix" in parsed[key]:
                            ttl = parsed[key]
                            break
                    if not ttl:
                        note = "Pipeline returned JSON without a TTL field."
            except json.JSONDecodeError:
                note = "Pipeline returned malformed JSON."
        else:
            # The writer tool may have persisted the graph in the sandbox.
            proj = resolve_project_dir(user_id, project_id)
            candidates = sorted(
                (p for p in proj.rglob("*.ttl") if p.is_file()),
                key=lambda p: p.stat().st_mtime, reverse=True,
            )
            if candidates:
                ttl = candidates[0].read_text(encoding="utf-8")
                note = "Loaded graph persisted by the pipeline writer tool."
            elif isinstance(result, str):
                note = f"Pipeline returned: {result[:160]}"
            else:
                note = "Pipeline finished without inline TTL or a persisted graph."
    except Exception as exc:
        note = f"Pipeline execution failed: {exc}"
    if not ttl:
        ttl = CANONICAL_BUDGET_TTL
        note = (note + " " if note else "") + "Falling back to canonical benchmark TTL."
    else:
        # LLM output varies between runs: verify the TTL actually parses,
        # clean markdown fences, and fall back instead of breaking the canvas.
        ttl = _clean_ttl(ttl)
        if not _ttl_parses(ttl):
            repaired = _repair_ttl(ttl, user_id)
            if repaired and _ttl_parses(repaired):
                ttl = repaired
                note = (note + " " if note else "") + "LLM TTL repaired and validated."
            else:
                ttl = CANONICAL_BUDGET_TTL
                note = (note + " " if note else "") + "LLM TTL unparseable — falling back to canonical benchmark TTL."
    html_doc = _build_embedded_graph_html(ttl)
    return ttl, html_doc, note


def _ingest_stream(url: str, fmt: str, user_id: str, project_id: str) -> Dict[str, Any]:
    """Harvest a video/audio stream via yt-media-pipeline AudioDownloader."""
    if not url.strip():
        return {"ok": False, "error": "Empty stream URL."}
    out_dir = resolve_project_dir(user_id, project_id) / "input" / "audio"
    try:
        dl = AudioDownloader(output_directory=str(out_dir))
        path = dl.download_video(url, fmt=fmt)
        if not path:
            return {"ok": False, "error": "Downloader returned no path (video unavailable?)."}
        return {"ok": True, "file_path": str(path), "message": f"Harvested {url}"}
    except Exception as exc:
        return {"ok": False, "error": f"Stream harvest failed: {exc}"}


def _transcribe_local_audio(file_path: str, language: str) -> Dict[str, Any]:
    """Whisper ASR via yt-media-pipeline/core/audio.py:transcribe_audio."""
    if not file_path:
        return {"ok": False, "error": "No audio file provided."}
    lang = _LANG_MAP.get(language, "el")
    try:
        text = transcribe_audio(file_path, model_name="base", language=lang)
        return {"ok": True, "text": text, "engine": "whisper (yt-media-pipeline/core/audio.py)"}
    except ImportError as exc:
        return {"ok": False, "error": f"Whisper not installed ({exc}). Install openai-whisper to enable ASR."}
    except Exception as exc:
        return {"ok": False, "error": f"ASR failed: {exc}"}


def _run_ocr(image_path: str, ocr_mode: str, user_id: str) -> str:
    """Document OCR via Digital_Humanities/src/tools/transcription.py (HF VLM)."""
    if not image_path:
        return "Please upload a scan or PDF first."
    api_key = resolve_api_key(user_id, "hf")
    return transcribe_document_image(image_path, target_language=ocr_mode,
                                     user_id=user_id, api_key=api_key or None)


def _safe_list_dir(user_id: str, project_id: str) -> pd.DataFrame:
    try:
        return list_project_directory(user_id, project_id)
    except Exception:
        return pd.DataFrame(columns=["Name", "Type", "Size", "Relative Path"])


def _health_fields(ttl: str) -> Dict[str, Any]:
    try:
        rep = graph_health_report(ttl)
        siloing = rep.get("siloing", {})
        return {
            "connectivity_ratio": rep.get("connectivity_ratio", "—"),
            "fragmentation_index": rep.get("fragmentation_index", "—"),
            "siloed_components": siloing.get("siloed_components", "—"),
            "procedural_equality": rep.get("procedural_equality", "—"),
            "is_healthy": bool(siloing.get("is_healthy", False)),
            "health_verdict": str(rep.get("health_verdict", "—")),
        }
    except Exception as exc:
        return {"error": f"Diagnostics failed: {exc}"}


# ── 4b. TTL → {nodes, edges} for the React canvas ────────────────────────────
# The SPA renders its own Vis.js canvas from JSON; this mirrors the shape of
# GraphNodeData / GraphEdgeData in src/App.tsx.
_EDGE_TYPE_MAP = {
    "http://purl.org/ibis#rebuts": "ibis:rebuts",
    "http://purl.org/ibis#respondsTo": "ibis:respondsTo",
    "http://purl.org/ibis#asserts": "ibis:asserts",
    "https://schema.org/about": "schema:about",
    "http://www.arg.tech/aif#conflicts": "aif:conflicts",
    "https://schema.org/isBasedOn": "schema:isBasedOn",
}


def _clean_ttl(ttl_text: str) -> str:
    """Strip markdown code fences and common LLM formatting around Turtle."""
    text = ttl_text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text


def _repair_ttl(ttl_text: str, user_id: str) -> str:
    """One-shot LLM repair pass: fix the syntax of a broken Turtle document
    and return the corrected text ('' on failure)."""
    try:
        provider = resolve_llm_provider(user_id) or "deepseek"
        active_key = (
            resolve_api_key(user_id, "HF_TOKEN") or config.llm_api_key
            if provider == "hf"
            else resolve_api_key(user_id, "DEEPSEEK_KEY") or config.llm_api_key
        )
        if not active_key:
            return ""
        import openai
        client = openai.OpenAI(
            api_key=active_key,
            base_url=config.llm_base_url
            or ("https://api-inference.huggingface.co/v1" if provider == "hf"
                else "https://api.deepseek.com"),
        )
        response = client.chat.completions.create(
            model=config.llm_model or "deepseek-chat",
            messages=[
                {"role": "system",
                 "content": "You repair Turtle RDF documents. Return a JSON "
                            "object with a single 'ttl' string field holding "
                            "the corrected, strictly valid Turtle. No markdown "
                            "fences, no commentary."},
                {"role": "user", "content": ttl_text[:6000]},
            ],
            response_format={"type": "json_object"},
        )
        content = response.choices[0].message.content or ""
        parsed = json.loads(content)
        candidate = parsed.get("ttl") if isinstance(parsed, dict) else ""
        return _clean_ttl(candidate) if isinstance(candidate, str) else ""
    except Exception:
        return ""


def _ttl_parses(ttl_text: str) -> bool:
    """True when the (cleaned) text is valid Turtle."""
    import rdflib
    try:
        g = rdflib.Graph()
        g.parse(data=_clean_ttl(ttl_text), format="turtle")
        return len(g) >= 0
    except Exception:
        return False


def _ttl_to_graph_json(ttl: str) -> Dict[str, List[Dict[str, Any]]]:
    """Parse Turtle into {nodes, edges} JSON consumable by the React canvas.
    Malformed input yields an empty graph instead of raising."""
    import rdflib
    from rdflib.namespace import RDF, RDFS

    g = rdflib.Graph()
    g.parse(data=_clean_ttl(ttl), format="turtle")
    IBIS, AIF, SCHEMA, SKOS, PROV = (
        rdflib.Namespace("http://purl.org/ibis#"),
        rdflib.Namespace("http://www.arg.tech/aif#"),
        rdflib.Namespace("https://schema.org/"),
        rdflib.Namespace("http://www.w3.org/2004/02/skos/core#"),
        rdflib.Namespace("http://www.w3.org/ns/prov#"),
    )

    def _short(uri) -> str:
        return str(uri).split("/")[-1].split("#")[-1]

    def _classify(uri) -> str:
        types = set(g.objects(uri, RDF.type))
        if IBIS.Issue in types:
            return "ibis:Issue"
        if IBIS.Position in types or AIF["I-node"] in types:
            return "ibis:Position"
        if SCHEMA.Person in types:
            return "schema:Person"
        if PROV.Activity in types:
            return "prov:Activity"
        return "skos:Concept"

    # Collect every URI that appears as subject or object
    uris = set()
    for s, _p, o in g:
        if isinstance(s, rdflib.URIRef):
            uris.add(s)
        if isinstance(o, rdflib.URIRef):
            uris.add(o)

    labels: Dict[rdflib.URIRef, str] = {}
    nodes: List[Dict[str, Any]] = []
    for uri in uris:
        label_val = g.value(uri, RDFS.label)
        label = str(label_val) if label_val else _short(uri)
        claim = g.value(uri, AIF.claimText)
        weight = None
        for o in g.objects(uri, None):
            if isinstance(o, rdflib.Literal) and isinstance(o.value, float):
                weight = o.value
                break
        labels[uri] = label
        nodes.append({
            "id": str(uri),
            "label": label,
            "type": _classify(uri),
            **({"claimText": str(claim)} if claim else {}),
            **({"weight": weight} if weight is not None else {}),
        })

    # Speaker attribution: person --ibis:asserts--> position
    speakers: Dict[str, str] = {}
    for s, p, o in g:
        if str(p) == str(IBIS.asserts):
            speakers[str(o)] = labels.get(s, _short(s))

    edges: List[Dict[str, Any]] = []
    for s, p, o in g:
        if not (isinstance(s, rdflib.URIRef) and isinstance(o, rdflib.URIRef)):
            continue
        p_str = str(p)
        edges.append({
            "source": str(s),
            "target": str(o),
            "label": _short(p),
            "type": _EDGE_TYPE_MAP.get(p_str, "schema:about"),
        })

    for node in nodes:
        if node["id"] in speakers:
            node["speaker"] = speakers[node["id"]]

    return {"nodes": nodes, "edges": edges}


# ── 5. FastAPI app & REST layer ──────────────────────────────────────────────
app = FastAPI(title="Talos Discourse Studio")
_ensure_all_user_skeletons()
_migrate_legacy_user_settings()


@app.post("/api/auth")
async def api_auth(payload: Dict[str, Any] = Body(...)):
    action = payload.get("action", "login")
    username = payload.get("username", "")
    password = payload.get("password", "")
    if action == "register":
        ok, msg = register_user(username, password)
        return {"ok": ok, "message": msg}
    ok, msg = authenticate_user(username, password)
    if ok:
        return {"ok": True, "message": msg, "projects": list_user_projects(username)}
    return {"ok": False, "message": msg}


@app.post("/api/projects")
async def api_projects(payload: Dict[str, Any] = Body(...)):
    user_id = payload.get("user_id", "")
    action = payload.get("action", "list")
    if action == "create":
        ok, msg = create_project(user_id, payload.get("project_name", ""))
        return {"ok": ok, "message": msg, "projects": list_user_projects(user_id)}
    return {"ok": True, "projects": list_user_projects(user_id)}


@app.get("/api/files")
async def api_files(user_id: str = Query(""), project_id: str = Query("")):
    df = _safe_list_dir(user_id, project_id)
    return {"ok": True, "columns": list(df.columns), "rows": df.fillna("").values.tolist()}


@app.post("/api/ingest")
async def api_ingest(payload: Dict[str, Any] = Body(...)):
    mode = payload.get("mode", "audio")
    user_id = payload.get("user_id", "researcher_alpha")
    project_id = payload.get("project_id", "assembly_deliberation")
    if mode == "stream":
        # Full ingestion pipeline: harvest (URL or bare YT ID) → SQL
        # registration → Whisper ASR → transcript persisted with provenance
        # → knowledge graph synthesis (Invariants I–V).
        link = _normalize_yt_input(payload.get("url", ""))
        if not link.strip():
            return {"ok": False, "error": "Empty URL or video ID."}
        res = _ingest_stream(link, payload.get("format", "mp3"), user_id, project_id)
        if not res.get("ok"):
            return res
        file_path = res["file_path"]

        # SQL registration (yt-media-pipeline political schema)
        info: Dict[str, Any] = {}
        try:
            import yt_dlp
            with yt_dlp.YoutubeDL({"quiet": True, "skip_download": True}) as ydl:
                info = ydl.extract_info(link, download=False) or {}
        except Exception:
            info = {}
        db_ok = _register_yt_download(link, info, user_id, project_id)

        asr = _transcribe_local_audio(file_path, payload.get("language", "Auto-Detect"))
        if not asr.get("ok"):
            return {**res, "asr_error": asr.get("error"), "db_registered": db_ok,
                    "video_id": info.get("id")}
        transcript = asr["text"]
        save_transcribed_document(user_id, project_id, Path(file_path).stem,
                                  transcript)
        ttl, _html_doc, note = _synthesize_graph(transcript[:6000], user_id, project_id)
        try:
            graph_json = _ttl_to_graph_json(ttl)
        except Exception:
            graph_json = {"nodes": [], "edges": []}
        return {"ok": True, "file_path": file_path, "text": transcript,
                "transcript": transcript, "ttl": ttl,
                "nodes": graph_json["nodes"], "edges": graph_json["edges"],
                "note": note, "db_registered": db_ok,
                "video_id": info.get("id"), "engine": asr.get("engine")}
    if mode == "audio":
        return _transcribe_local_audio(payload.get("file_path", ""),
                                       payload.get("language", "Auto-Detect"))
    if mode == "ocr":
        try:
            return {"ok": True, "text": _run_ocr(payload.get("file_path", ""),
                                                 payload.get("ocr_mode", "Original"), user_id)}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}
    return {"ok": False, "error": f"Unknown ingest mode {mode!r}"}


@app.post("/api/synthesize_graph")
async def api_synthesize(payload: Dict[str, Any] = Body(...)):
    ttl, html_doc, note = _synthesize_graph(
        payload.get("text", ""),
        payload.get("user_id", "researcher_alpha"),
        payload.get("project_id", "assembly_deliberation"),
    )
    try:
        graph_json = _ttl_to_graph_json(ttl)
    except Exception:
        graph_json = {"nodes": [], "edges": []}
    return {"ok": bool(ttl), "ttl": ttl, "html": html_doc, "note": note,
            "nodes": graph_json["nodes"], "edges": graph_json["edges"],
            "health": _health_fields(ttl)}


@app.post("/api/ingest/upload")
async def api_ingest_upload(
    file: UploadFile = File(...),
    mode: str = Form("audio"),
    language: str = Form("Auto-Detect"),
    ocr_mode: str = Form("Original"),
    user_id: str = Form("researcher_alpha"),
    project_id: str = Form("assembly_deliberation"),
):
    proj = resolve_project_dir(user_id, project_id)
    target = proj / "input" / (file.filename or "upload.bin")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(await file.read())
    if mode == "scan":
        try:
            return {"ok": True, "text": _run_ocr(str(target), ocr_mode, user_id)}
        except Exception as exc:
            return {"ok": False, "error": f"OCR failed: {exc}"}
    if mode == "text":
        try:
            return {"ok": True, "text": target.read_text(encoding="utf-8", errors="replace")}
        except Exception as exc:
            return {"ok": False, "error": f"Could not read text file: {exc}"}
    if mode == "ttl":
        # Upload a Turtle graph for direct display in the visualization panel
        try:
            ttl_text = target.read_text(encoding="utf-8", errors="replace")
            graph_json = _ttl_to_graph_json(ttl_text)
            return {"ok": True, "ttl": ttl_text,
                    "nodes": graph_json["nodes"], "edges": graph_json["edges"],
                    "health": _health_fields(ttl_text)}
        except Exception as exc:
            return {"ok": False, "error": f"TTL parse failed: {exc}"}
    return _transcribe_local_audio(str(target), language)


# The pipeline/agent resolve "DEEPSEEK_KEY" / "HF_TOKEN"; the UI vault uses
# friendly names, so map them before persisting.
_KEY_NAME_MAP = {"deepseek": "DEEPSEEK_KEY", "hf": "HF_TOKEN"}


@app.post("/api/keys")
async def api_save_keys(payload: Dict[str, Any] = Body(...)):
    user_id = payload.get("user_id", "")
    keys = {_KEY_NAME_MAP.get(str(k), str(k)): str(v)
            for k, v in payload.get("keys", {}).items() if v}
    msgs = []
    if keys:
        msgs.append(save_user_keys(user_id, keys))
    provider = payload.get("provider", "deepseek")
    msgs.append(save_llm_provider(user_id, provider))
    return {"ok": True, "message": " | ".join(msgs)}


@app.get("/api/keys")
async def api_get_keys(user_id: str = Query("")):
    return {"ok": True,
            "keys": {k: mask_key(v) for k, v in load_user_keys(user_id).items()},
            "provider": resolve_llm_provider(user_id)}


@app.post("/api/sparql")
async def api_sparql(payload: Dict[str, Any] = Body(...)):
    ttl = payload.get("ttl", "")
    query = payload.get("query", "")
    try:
        df = execute_sparql(ttl, query)
        return {"ok": True, "columns": list(df.columns),
                "rows": df.fillna("").values.tolist()}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


@app.get("/api/presets")
async def api_presets():
    return {"ok": True, "presets": list(PRESET_SPARQL_QUERIES.keys())}


@app.post("/api/divergence")
async def api_divergence(payload: Dict[str, Any] = Body(...)):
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


HELP_TEXT = """================================================================================
🏛️  TALOS: AGENTIC DISCOURSE EXTRACTION & DEMOCRATIC DELIBERATION ENGINE
================================================================================
Author:     Panos Mavroudis (Department of Applied Mathematics)
Supervisor: TALOS Project (AI4SSH) — https://talos-ai4ssh.uoc.gr/
Host Lab:   TALOS Artificial Intelligence for Social Sciences and Humanities
            University of Crete, Greece
================================================================================

OVERVIEW & RESEARCH MISSION:
--------------------------------------------------------------------------------
Talos is an interdisciplinary computational social science framework designed to
evaluate democratic deliberation and political discourse within institutional and
civic bodies (such as student union assemblies and parliamentary sessions).

The original research question investigates whether rival political factions produce
substantive policy divergence on concrete issues, or if practical differences are
minimal—leading to escalated rhetorical framing, ideological posturing, and emotional
intensity to capture collective attention. By translating unstructured
debate records into computable semantic graphs and statistical divergence models,
Talos operationalizes Habermasian communicative action and computational social
choice metrics.

CORE SYSTEM CAPABILITIES & FUNCTIONS:
--------------------------------------------------------------------------------
1. Multi-Tenant Sandboxed Workspaces & Batch Retrieval
   • Structured user authentication, session isolation, and project spaces.
   • Unique execution batch architecture (BATCH_{UUID}) with manifest.json logging
     to process, track, and package bulk multimodal runs via a single ID.

2. Multimodal Ingestion Deck
   • Media stream and YouTube harvesting via yt-dlp to 16kHz mono audio.
   • Multilingual speech-to-text transcription via Whisper (el, en, cs).
   • Vision-Language OCR for printed manifests, scanned flyers, and council acts.

3. Micro-Ontology Knowledge Graph Synthesis
   • Extracts natural language arguments into W3C-compliant RDF Turtle (.ttl):
     - IBIS (http://purl.org/ibis#): Friction, issues, positions, rebuttals.
     - AIF (http://www.arg.tech/aif#): Formal claim reification and support edges.
     - SKOS (http://www.w3.org/2004/02/skos/core#): Institutional concept hubs and MTs.
     - PROV-O (http://www.w3.org/ns/prov#): Reified speech acts and speaker attribution.
     - Schema.org: Civic agents, organizations, and aboutness relations.

4. Deterministic Pipeline Invariants (I–V)
   • 100% Graph Connectivity: Automatically binds isolated degree-0 nodes.
   • Speech-Act Noise Filter: Strips phatic chatter and administrative overhead.
   • Typed Edge Directionality: Rigorously structures rebuts/supports vectors.
   • Concise Label Abstraction: Enforces 3–7 word rdfs:label limits.
   • Canonical URI Normalization: Deduplicates coreferences across speaker turns.

5. Discourse Statistics & Vocabulary Divergence Engine
   • Computes Monroe et al. Weighted Log-Odds ratios with uninformative Dirichlet
     priors to isolate discriminative faction vocabularies.
   • Quantifies distributional distance via Jensen-Shannon Divergence (JSD),
     Pearson's Chi-Square (χ²) independence tests, and Vector Cosine Similarity.

6. Interactive Visualization & SPARQL Analytics
   • Talos RDF Viewer: PyVis/Vis.js interactive network with physics freeze,
     node filtering, wildcard searches, and live node deletion.
   • Thesis SPARQL Suite: Executes queries for Node Divergence (D_nd), Hub-Node
     Centrality (W_hub), and Discourse Quality Index (DQI) benchmarks.
   • Obsidian PKM Vault Exporter: Generates atomic MindPixel notes with YAML frontmatter
     and wikilinks for personal knowledge management.

CLI USAGE EXAMPLES:
--------------------------------------------------------------------------------
• Process a conversation or transcript into an RDF graph:
  $ python run_pipeline.py --input data/assembly.txt --output-dir output/

• Run batch vocabulary divergence across two faction corpora:
  $ python -m src.cli.analyze_factions \\
      --dir-a data/projects/demo/faction_a/ \\
      --dir-b data/projects/demo/faction_b/ \\
      --out-dir analysis_results/

• Launch the complete web studio locally:
  $ python3 app.py (Default: http://localhost:7860)

For project documentation and research updates, visit: https://talos-ai4ssh.uoc.gr/
================================================================================

AVAILABLE UNIX NAVIGATION COMMANDS:
--------------------------------------------------------------------------------
  cd <project>      Switch active project (e.g., cd parliament_debate_2026)
  cd ..             Move up to /workspaces root directory
  ls [-la]          List directory contents (projects at root, files in project)
  pwd               Print current working directory path
  mkdir <name>      Create a new project workspace directory
  touch <filename>  Create a new file in the current project
  cat <filename>    Display file contents or summary
  rm <target>       Remove a file (or "rm -r <project>" to remove project)
  whoami            Print current authenticated identity
  status            Display gateway and active project telemetry
  clear             Clear the terminal window buffer
  history           Show command execution history
================================================================================"""


# Whitelisted command palette only — no arbitrary shell, no pipes/redirects.
# execute_project_bash additionally confines paths to the project sandbox and
# blocks dangerous commands (its own BLOCKED_COMMANDS guardrail).
TERMINAL_ALLOWED_COMMANDS = {"ls", "pwd", "cd", "cat", "mkdir", "rm", "touch", "tree", "head"}


@app.post("/api/terminal")
async def api_terminal(payload: Dict[str, Any] = Body(...)):
    user_id = payload.get("user_id", "")
    project_id = payload.get("project_id", "")
    command = payload.get("command", "").strip()
    cwd = payload.get("cwd", "")
    head = command.split()[0].lower() if command else ""

    # Virtual commands answered server-side without touching the shell
    if head == "help":
        return {"ok": True, "output": HELP_TEXT, "cwd": cwd}
    if head == "whoami":
        return {"ok": True, "cwd": cwd,
                "output": f"Authenticated identity: {user_id or 'anonymous'}"}
    if head == "status":
        proj = resolve_project_dir(user_id, project_id)
        try:
            n_files = sum(1 for f in proj.rglob("*") if f.is_file()) if proj.exists() else 0
        except Exception:
            n_files = 0
        return {"ok": True, "cwd": cwd, "output": (
            "TALOS GATEWAY TELEMETRY\n"
            f"  user      : {user_id or 'anonymous'}\n"
            f"  project   : {project_id}\n"
            f"  sandbox   : {proj}\n"
            f"  files     : {n_files}\n"
            f"  provider  : {resolve_llm_provider(user_id)}\n"
            f"  health    : {'ok' if proj.exists() else 'project not initialized'}"
        )}

    if head not in TERMINAL_ALLOWED_COMMANDS:
        return {"ok": False, "cwd": cwd,
                "error": (f"Command '{head or '(empty)'}' not allowed. Available: "
                          + ", ".join(sorted(TERMINAL_ALLOWED_COMMANDS)))}
    if any(ch in command for ch in ("|", ";", "&&", ">", "<", "$(", "`")):
        return {"ok": False, "cwd": cwd,
                "error": "Shell metacharacters (pipes, redirects, substitutions) are not allowed."}
    try:
        output, new_cwd = execute_project_bash(user_id, project_id, command, cwd)
        return {"ok": True, "output": output, "cwd": new_cwd}
    except Exception as exc:
        return {"ok": False, "error": str(exc), "cwd": cwd}


@app.post("/api/health_report")
async def api_health_report(payload: Dict[str, Any] = Body(...)):
    """Ontology invariant verification (I–V) against a TTL graph."""
    ttl = payload.get("ttl", "")
    if not ttl.strip():
        return {"ok": False, "error": "Empty TTL."}
    health = _health_fields(ttl)
    if "error" in health:
        return {"ok": False, "error": health["error"]}
    return {"ok": True, "health": health}


def _extract_yt_agent_prompt() -> str:
    """Pull the YT-Media-Pipeline agent charter + skills catalogue as text
    (read from source, no package import side effects)."""
    try:
        import ast
        module_text = (YT_SRC / "agent" / "prompt.py").read_text(encoding="utf-8")
        tree = ast.parse(module_text)
        parts: List[str] = []
        for node in tree.body:
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id == "SYSTEM_PROMPT":
                        parts.append(ast.literal_eval(node.value))
        skills = YT_SRC / "skills.md"
        if skills.is_file():
            parts.append("## Skills\n" + skills.read_text(encoding="utf-8").strip())
        return "\n".join(part for part in parts if part)
    except Exception:
        return ""


def _build_agent_system_prompt() -> str:
    """Compose the studio agent prompt from the two project charters:
    Digital_Humanities (ontologist pipeline prompt) and yt-media-pipeline
    (agent charter + skills), plus the live tool manifest."""
    blocks = [
        "You are the Talos Discourse Studio agent, a conversational assistant "
        "for a computational social science workbench that turns deliberative "
        "discourse into RDF knowledge graphs (IBIS/AIF/SKOS/PROV-O), SPARQL "
        "analytics and corpus statistics. Reply in natural language and match "
        "the user's tone; use the callable tools below when the request maps "
        "to one of them, and never claim to have run a tool you did not call.",
    ]
    try:
        from src.prompts import SYSTEM_PROMPT as _DH_PROMPT
        blocks.append("## Digital Humanities pipeline instructions\n" + _DH_PROMPT)
    except Exception:
        pass
    yt_prompt = _extract_yt_agent_prompt()
    if yt_prompt:
        blocks.append("## YT-Media-Pipeline agent charter (capabilities & skills)\n"
                      + yt_prompt[:6000])
    def _fmt_tools(defs) -> str:
        return "\n".join(
            f"- **{t.get('function', {}).get('name')}**: "
            f"{t.get('function', {}).get('description', '').strip()}"
            for t in defs)

    blocks.append("## Callable tools\n"
                  + _fmt_tools(ALL_TOOL_DEFINITIONS)
                  + "\n\n## YT-Media-Pipeline tools\n"
                  + _fmt_tools(YT_AGENT_TOOL_DEFS))
    return "\n\n".join(blocks)


# NOTE: AGENT_SYSTEM_PROMPT is built after YT_AGENT_TOOL_DEFS below,
# because the manifest block references that definition.

# ── YT-Media-Pipeline tools, callable by the studio agent ───────────────────
YT_AGENT_TOOL_DEFS = [
    {"type": "function", "function": {
        "name": "query_database",
        "description": "Execute a READ-ONLY SQL SELECT query against the user "
                       "project's SQL database (Channels/Playlists/Vids/video_comments "
                       "schema). db_path: 'political' (default) or 'player'.",
        "parameters": {"type": "object", "properties": {
            "sql": {"type": "string", "description": "SELECT query to run"},
            "db_path": {"type": "string",
                        "description": "'political' (default) or 'player'"},
        }, "required": ["sql"]}}},
    {"type": "function", "function": {
        "name": "list_directory",
        "description": "List files and directories inside the user's project "
                       "sandbox. Inspection only.",
        "parameters": {"type": "object", "properties": {
            "relative_path": {"type": "string",
                              "description": "Path relative to the project "
                                             "sandbox (default '.')"},
        }, "required": []}}},
    {"type": "function", "function": {
        "name": "download_video",
        "description": "Download a single YouTube video (URL or 11-char ID) as "
                       "mp3/m4a/wav/mp4 into the project sandbox and register "
                       "it in the project SQL database.",
        "parameters": {"type": "object", "properties": {
            "url": {"type": "string", "description": "YouTube URL or video ID"},
            "fmt": {"type": "string", "description": "mp3 (default), m4a, wav, mp4"},
        }, "required": ["url"]}}},
    {"type": "function", "function": {
        "name": "video_comments",
        "description": "Fetch the comments (top-level + replies) of a single "
                       "YouTube video. use_mock=True serves canned comments "
                       "without API credentials.",
        "parameters": {"type": "object", "properties": {
            "video_id_or_url": {"type": "string"},
            "top_n": {"type": "integer"},
            "use_mock": {"type": "boolean"},
        }, "required": ["video_id_or_url"]}}},
    {"type": "function", "function": {
        "name": "harvest",
        "description": "Harvest YouTube channel metadata, video stats and "
                       "comments into the pipeline database. use_mock=True "
                       "runs offline against canned data.",
        "parameters": {"type": "object", "properties": {
            "channel_ids": {"type": "array", "items": {"type": "string"}},
            "with_comments": {"type": "boolean"},
            "max_videos_per_channel": {"type": "integer"},
            "use_mock": {"type": "boolean"},
        }, "required": []}}},
]


def _yt_agent_tool(name: str, user_id: str, project_id: str, **args: Any) -> str:
    """Dispatch a YT pipeline tool with sandbox-scoped paths."""
    import agent.tools as yt_tools
    if name == "query_database":
        db_dir = _project_db_dir(user_id, project_id)
        db_path = args.get("db_path")
        if not db_path or db_path in ("political", "youtube", "youtube_channels"):
            db_path = str(db_dir / "youtube_channels.db")
        elif db_path == "player":
            db_path = str(db_dir / "player.db")
        elif db_path == "duckdb":
            db_path = str(db_dir / "analytics.duckdb")
        else:
            given = Path(str(db_path))
            db_path = str(given if given.is_absolute() else db_dir / given)
        return yt_tools.query_database(
            args.get("sql", ""), db_path=db_path,
            filter_blank_text=bool(args.get("filter_blank_text", True)))
    if name == "list_directory":
        sandbox = resolve_project_dir(user_id, project_id).resolve()
        rel = args.get("relative_path", ".") or "."
        target = (sandbox / rel).resolve()
        if not str(target).startswith(str(sandbox)):
            return "Error: path escapes the project sandbox."
        if not target.exists():
            return f"Path not found: {rel}"
        lines = []
        for child in sorted(target.iterdir()):
            kind = "DIR " if child.is_dir() else "FILE"
            lines.append(f"{kind}  {child.name}")
        return "\n".join(lines) if lines else "(empty directory)"
    if name == "download_video":
        out = str(resolve_project_dir(user_id, project_id) / "input" / "audio")
        result = yt_tools.download_video(
            args.get("url", ""), fmt=args.get("fmt", "mp3"), output_dir=out,
            save_name=args.get("save_name"))
        url = args.get("url", "")
        vid = (url.split("v=")[-1].split("&")[0] if "v=" in url
               else url if len(url) == 11 else "")
        _register_yt_download(url, {"id": vid}, user_id, project_id)
        return result
    if name == "video_comments":
        return yt_tools.video_comments(
            args.get("video_id_or_url", ""),
            top_n=args.get("top_n"),
            use_mock=bool(args.get("use_mock", False)))
    if name == "harvest":
        return yt_tools.harvest(
            channel_ids=args.get("channel_ids"),
            with_comments=bool(args.get("with_comments", True)),
            max_videos_per_channel=int(args.get("max_videos_per_channel", 0) or 0),
            use_mock=bool(args.get("use_mock", False)))
    return f"Error: unknown YT tool '{name}'."


YT_AGENT_TOOL_NAMES = {t["function"]["name"] for t in YT_AGENT_TOOL_DEFS}

AGENT_SYSTEM_PROMPT = _build_agent_system_prompt()


@app.get("/api/agent/tools")
async def api_agent_tools():
    """Tool descriptions drawn from the Digital_Humanities pipeline."""
    return {"ok": True, "tools": [
        {"name": t.get("function", {}).get("name", ""),
         "description": t.get("function", {}).get("description", ""),
         "parameters": t.get("function", {}).get("parameters", {}).get("properties", {})}
        for t in (ALL_TOOL_DEFINITIONS + YT_AGENT_TOOL_DEFS)
    ]}


@app.post("/api/agent")
async def api_agent(payload: Dict[str, Any] = Body(...)):
    """Conversational agent backed by the real DeepSeek API, with tool-calling
    over the Digital_Humanities pipeline tool map (the same tools the
    agentic synthesis loop uses)."""
    message = payload.get("message", "").strip()
    if not message:
        return {"ok": False, "error": "Empty message."}
    user_id = payload.get("user_id", "")
    history = payload.get("history", []) or []

    provider = resolve_llm_provider(user_id) or config.llm_provider or "deepseek"
    model = config.llm_model or "deepseek-chat"
    if provider == "hf" and model == "deepseek-chat":
        model = "Qwen/Qwen2.5-72B-Instruct"
    active_key = (
        resolve_api_key(user_id, "HF_TOKEN") or config.llm_api_key
        if provider == "hf"
        else resolve_api_key(user_id, "DEEPSEEK_KEY") or config.llm_api_key
    )
    if not active_key:
        return {"ok": False,
                "error": "No API key configured for the agent. Save a DeepSeek "
                         "key in the Client Key Enclave (Screen 1) first."}

    import openai
    client = openai.OpenAI(
        api_key=active_key,
        base_url=config.llm_base_url
        or ("https://api-inference.huggingface.co/v1" if provider == "hf"
            else "https://api.deepseek.com"),
    )

    tool_defs = (filter_tool_definitions(set()) or ALL_TOOL_DEFINITIONS) \
        + YT_AGENT_TOOL_DEFS
    tool_map = _build_tool_map(set())

    messages = [{"role": "system", "content": AGENT_SYSTEM_PROMPT}]
    for item in history[-8:]:
        role = item.get("role")
        if role in ("user", "assistant") and item.get("content"):
            messages.append({"role": role, "content": str(item["content"])[:2000]})
    messages.append({"role": "user", "content": message})

    tool_log: List[Dict[str, Any]] = []
    for _iteration in range(1, 7):
        kwargs: dict = {
            "model": model,
            "messages": messages,
            "tools": tool_defs,
            "tool_choice": "auto",
        }
        try:
            response = client.chat.completions.create(**kwargs)
        except Exception as exc:
            return {"ok": False, "error": f"LLM request failed: {exc}",
                    "tool_calls": tool_log}
        response_message = response.choices[0].message
        tool_calls = response_message.tool_calls
        if not tool_calls:
            return {"ok": True, "reply": response_message.content or "",
                    "tool_calls": tool_log}
        messages.append(response_message)
        for tool_call in tool_calls:
            name = tool_call.function.name
            try:
                args = json.loads(tool_call.function.arguments or "{}")
            except json.JSONDecodeError:
                result, status = "Error: could not parse tool arguments.", "error"
            else:
                handler = tool_map.get(name)
                if handler is None and name in YT_AGENT_TOOL_NAMES:
                    _project_id = payload.get("project_id", "")

                    def _call_yt_tool(**kwargs):
                        return _yt_agent_tool(name, user_id, _project_id, **kwargs)

                    handler = _call_yt_tool
                if handler is None:
                    result, status = f"Unknown tool '{name}'.", "error"
                else:
                    try:
                        result = str(handler(**args))[:4000]
                        status = "done"
                    except Exception as exc:
                        result, status = f"Tool error: {exc}", "error"
            tool_log.append({"tool": name, "details": str(args)[:200], "status": status})
            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": result,
            })
    return {"ok": True, "reply": "(stopped after max tool iterations)",
            "tool_calls": tool_log}


@app.post("/api/ingest/channel")
async def api_ingest_channel(payload: Dict[str, Any] = Body(...)):
    """Register a whole YouTube channel in the SQL DB (channel + every video
    row, yt-media-pipeline persistence schema) and optionally run the full
    ingestion pipeline for the first few videos."""
    channel = payload.get("channel", "").strip()
    user_id = payload.get("user_id", "")
    project_id = payload.get("project_id", "")
    process = bool(payload.get("process", False))
    max_videos = max(1, min(int(payload.get("max_videos", 3) or 3), 10))

    if not channel:
        return {"ok": False, "error": "Empty channel URL / ID / handle."}
    if channel.startswith("@"):
        link = f"https://www.youtube.com/{channel}"
    elif channel.startswith("UC") and len(channel) == 24:
        link = f"https://www.youtube.com/channel/{channel}"
    else:
        link = channel

    # Listing a channel root returns only tab pseudo-entries; point at the
    # videos tab to get the actual video catalogue.
    listing_link = link
    if "/videos" not in link and "/shorts" not in link and "/streams" not in link \
            and "/playlist" not in link:
        listing_link = link.rstrip("/") + "/videos"
    try:
        import yt_dlp
        with yt_dlp.YoutubeDL({"quiet": True, "extract_flat": True,
                               "skip_download": True}) as ydl:
            info = ydl.extract_info(listing_link, download=False) or {}
        entries = [e for e in (info.get("entries") or []) if e]
    except Exception as exc:
        return {"ok": False, "error": f"Channel extraction failed: {exc}"}

    channel_id = info.get("channel_id") or info.get("uploader_id") or ""
    channel_title = info.get("channel") or info.get("uploader") or channel

    try:
        from core.persistence import Database
        db_dir = _project_db_dir(user_id, project_id)
        db = Database(str(db_dir / "youtube_channels.db"))
        if channel_id:
            existing = db.execute(
                "SELECT relational_channel_id FROM Channels WHERE channel_id = ?",
                (channel_id,))
            if not existing:
                db.execute(
                    "INSERT INTO Channels (channel_id, title, video_count) "
                    "VALUES (?, ?, ?)",
                    (channel_id, channel_title, len(entries)))
                db.conn.commit()
            rel_id = existing[0][0] if existing else db.execute(
                "SELECT relational_channel_id FROM Channels WHERE channel_id = ?",
                (channel_id,))[0][0]
        else:
            rel_id = None
        known_ids = {row[0] for row in db.execute(
            "SELECT video_youtube_id FROM Vids WHERE video_youtube_id IS NOT NULL")}
        registered = 0
        videos: List[Dict[str, Any]] = []
        for e in entries:
            vid = e.get("id")
            # Skip channel-tab pseudo-entries (their id equals the channel id)
            if not vid or vid in known_ids or vid == channel_id:
                continue
            upload_date = e.get("upload_date") or ""
            publish = (f"{upload_date[:4]}-{upload_date[4:6]}-{upload_date[6:]}"
                       if len(upload_date) == 8 else "")
            db.execute(
                "INSERT INTO Vids (title, video_length, viewCount, "
                "publish_date, video_youtube_id, video_youtube_link, "
                "related_channel_id) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (e.get("title") or vid, int(e.get("duration") or 0),
                 int(e.get("view_count") or 0), publish, vid,
                 f"https://www.youtube.com/watch?v={vid}", rel_id))
            videos.append({"id": vid, "title": e.get("title") or vid})
            registered += 1
        db.commit()
        db.close()
    except Exception as exc:
        return {"ok": False, "error": f"SQL registration failed: {exc}"}

    # Optional: run the full ingestion pipeline (harvest -> ASR -> transcript
    # -> synthesis) for the first few videos of the channel.
    processed: List[Dict[str, Any]] = []
    if process:
        for v in videos[:max_videos]:
            try:
                res = _ingest_stream(f"https://www.youtube.com/watch?v={v['id']}",
                                     "mp3", user_id, project_id)
                if not res.get("ok"):
                    continue
                asr = _transcribe_local_audio(res["file_path"], "Auto-Detect")
                if not asr.get("ok"):
                    continue
                save_transcribed_document(user_id, project_id, v["id"],
                                          asr["text"])
                processed.append({"id": v["id"], "title": v["title"],
                                  "transcript_chars": len(asr["text"])})
            except Exception:
                continue

    return {"ok": True, "channel_id": channel_id, "channel_title": channel_title,
            "videos_registered": registered, "videos": videos[:50],
            "processed": processed}


@app.get("/api/health")
async def api_health():
    return {"ok": True,
            "backends": ["digital-humanities", "yt-media-pipeline"],
            "time": time.time()}


# Offline PyVis assets served from Digital_Humanities/lib
lib_dir = (DH_SRC / "lib").resolve()


@app.get("/lib/{rel_path:path}")
async def serve_lib(rel_path: str):
    target = (lib_dir / rel_path).resolve()
    if not str(target).startswith(str(lib_dir)) or not target.is_file():
        raise HTTPException(status_code=404, detail="asset not found")
    return FileResponse(str(target))


# ── 6. React SPA (dist/) at "/" ──────────────────────────────────────────────
DIST_DIR = PROJECT_ROOT / "dist"

if DIST_DIR.is_dir():
    # Mounted last, so the /api/* and /lib/* routes above take precedence.
    app.mount("/", StaticFiles(directory=str(DIST_DIR), html=True), name="spa")
else:
    @app.get("/")
    async def spa_missing():
        return {
            "ok": False,
            "message": "React build missing — run: npm install --legacy-peer-deps "
                       "&& npm run build (requires Node 20+).",
        }


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=7860)
