#!/usr/bin/env python3
"""
Talos Unified Full-Stack Integration Script (app.py)

Wires the Gradio presentation layer to the verified backend engines:

  • Digital_Humanities/src  — auth enclave, key vault, sandboxed ingestion,
    agentic pipeline (Invariants I–V), Authentic Talos PyVis visualizer,
    in-memory SPARQL engine, deliberative health diagnostics, corpus
    divergence statistics.
  • yt-media-pipeline/core  — AudioDownloader stream harvester and Whisper
    ASR (transcribe_audio, 16 kHz mono normalization).

Also mounts a REST layer on the underlying FastAPI app:
    POST /api/auth             login | register
    POST /api/ingest           stream harvest + ASR + document OCR
    POST /api/synthesize_graph corpus → TTL → rendered graph HTML
    POST /api/sparql           TTL + query → result matrix
    GET  /api/health
    GET  /lib/{path}           local vis-network/tom-select assets (offline render)
"""
from __future__ import annotations

import html as _html
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import gradio as gr
import pandas as pd
import uvicorn
from fastapi import Body, FastAPI, HTTPException
from fastapi.responses import FileResponse

# gradio_client 1.3.0 (bundled with gradio 4.44.1) crashes when a component's
# API schema carries a boolean `additionalProperties: True` — the "/" route
# dies in get_api_info(). Defensive shim: treat boolean schemas as "bool".
import gradio_client.utils as _gcu  # noqa: E402
_orig_gcu_get_type = _gcu.get_type
_orig_gcu_j2p = _gcu._json_schema_to_python_type


def _patched_gcu_get_type(schema):
    if isinstance(schema, bool):
        return "bool"
    return _orig_gcu_get_type(schema)


def _patched_gcu_j2p(schema, defs=None):
    if isinstance(schema, bool):
        return "bool"
    return _orig_gcu_j2p(schema, defs)


_gcu.get_type = _patched_gcu_get_type
_gcu._json_schema_to_python_type = _patched_gcu_j2p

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
# Digital_Humanities — ontology & deliberative analytics core
from src.auth import (  # noqa: E402
    authenticate_user,
    register_user,
    list_user_projects,
    create_project,
)
from src.config import resolve_project_dir  # noqa: E402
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
from src.visualizer import render_rdf_graph, execute_sparql_query  # noqa: E402
from src.queries import PRESET_SPARQL_QUERIES, execute_sparql  # noqa: E402
from src.analytics.health_diagnostics import graph_health_report  # noqa: E402
from src.tools.statistics import (  # noqa: E402
    compute_log_odds_ratio,
    compute_corpus_divergence,
)
from src.tools.file_manager import list_project_directory  # noqa: E402
from src.tools.transcription import transcribe_document_image  # noqa: E402

# yt-media-pipeline — multimodal ingestion & harvesting
from core.audio import AudioDownloader, transcribe_audio  # noqa: E402

# ── 2. Canonical benchmark TTL (demo fallback) ───────────────────────────────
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
_PROVIDER_MAP = {"DeepSeek Chat (V3)": "deepseek", "Hugging Face Qwen 2.5-72B": "hf"}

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


# ── 4. Shared engine helpers (Gradio handlers + REST both call these) ────────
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
                "verbatim aif:claimText. Return the Turtle RDF document."
            ),
            max_iterations=12,
            user_id=user_id,
        )
        if isinstance(result, str) and "@prefix" in result:
            ttl = result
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


def _health_fields(ttl: str) -> Tuple[str, str, str, str]:
    try:
        rep = graph_health_report(ttl)
        siloing = rep.get("siloing", {})
        return (
            f"{rep.get('connectivity_ratio', '—')}",
            f"{rep.get('fragmentation_index', '—')}",
            f"{siloing.get('siloed_components', '—')} Silos Detected",
            str(rep.get("health_verdict", "—")),
        )
    except Exception as exc:
        return "error", "error", "error", f"Diagnostics failed: {exc}"


# ── 5. Gradio layout ─────────────────────────────────────────────────────────
CUSTOM_CSS = """
body, .gradio-container {
  background-color: #090D16 !important;
  color: #F8FAFC !important;
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif !important;
}
.tabitem, .tab-nav {
  background: transparent !important;
}
#talos-graph-viewport {
  border-radius: 12px;
  overflow: hidden;
  background: #0B0F19;
}
#talos-sparql-table, #talos-sparql-table .table-wrap, #talos-sparql-table > div, .sparql-results-scroll {
  max-height: 200px !important;
  overflow-y: auto !important;
}
"""


def build_app() -> gr.Blocks:
    with gr.Blocks(theme=gr.themes.Base(), css=CUSTOM_CSS, title="Talos Discourse Studio") as demo:
        # State management
        active_user = gr.State(value="researcher_alpha")
        active_project = gr.State(value="assembly_deliberation")
        active_ttl = gr.State(value=CANONICAL_BUDGET_TTL)

        gr.Markdown(
            """
            # 🏛️ Talos Discourse Graph Studio & SPARQL Runner
            *Authentic PyVis Deliberative Multi-Graph Viewer & In-Memory SPARQL Engine — wired to Digital_Humanities + yt-media-pipeline*
            """
        )

        with gr.Tabs():

            # ── SCREEN 1: Workspace Gateway & API Vault ───────────────────
            with gr.TabItem("1️⃣ Workspace Gateway & API Vault"):
                with gr.Row():
                    with gr.Column(scale=1):
                        gr.Markdown("### 🔐 User Authentication & Projects")
                        login_user_in = gr.Textbox(label="Username", value="researcher_alpha")
                        login_pass_in = gr.Textbox(label="Password", type="password", placeholder="password")
                        with gr.Row():
                            btn_login = gr.Button("Sign In", variant="primary")
                            btn_reg = gr.Button("Register")
                        auth_status = gr.Markdown("⚪ Sign in with a sandboxed user (Digital_Humanities/data/users)")

                        gr.Markdown("---")
                        project_select = gr.Dropdown(
                            label="Sandboxed Project",
                            choices=list_user_projects("researcher_alpha") or ["assembly_deliberation"],
                            value="assembly_deliberation"
                        )
                        new_proj_in = gr.Textbox(label="Create Project", placeholder="parliament_2026")
                        btn_create_proj = gr.Button("Create Project")

                    with gr.Column(scale=1):
                        gr.Markdown("### 🔑 Client Key Enclave (src.auth_keys)")
                        ds_key_in = gr.Textbox(label="DeepSeek Key", type="password", placeholder="sk-...")
                        hf_token_in = gr.Textbox(label="Hugging Face Token", type="password", placeholder="hf_...")
                        provider_in = gr.Dropdown(
                            label="LLM Provider",
                            choices=["DeepSeek Chat (V3)", "Hugging Face Qwen 2.5-72B"],
                            value="DeepSeek Chat (V3)"
                        )
                        btn_save_keys = gr.Button("💾 Save Keys to Vault", variant="primary")
                        key_status = gr.Markdown("🔒 Enclave encrypted")

                        gr.Markdown("---")
                        gr.Markdown("### 🗄️ Project Files (src.tools.file_manager)")
                        files_table = gr.Dataframe(
                            value=_safe_list_dir("researcher_alpha", "assembly_deliberation"),
                            interactive=False
                        )

            # ── SCREEN 2: Multimodal Ingestion Deck ───────────────────────
            with gr.TabItem("2️⃣ Multimodal Ingestion Deck"):
                gr.Markdown("### 📡 Ingestion Modes: Video, Audio, Scanned Documents")
                ingest_mode_sel = gr.Radio(
                    choices=["📺 Video / Stream Feed", "🎙️ Audio Speech", "📷 Document / PDF Scan"],
                    value="📺 Video / Stream Feed",
                    label="Ingestion Mode"
                )

                with gr.Group(visible=True) as grp_video:
                    with gr.Row():
                        url_in = gr.Textbox(label="Stream URL", placeholder="https://www.youtube.com/watch?v=...", scale=3)
                        fmt_in = gr.Dropdown(choices=["mp3", "wav", "mp4"], value="mp3", label="Format", scale=1)
                        btn_ingest_url = gr.Button("⚡ Ingest Stream", variant="primary", scale=1)

                with gr.Group(visible=False) as grp_audio:
                    with gr.Row():
                        audio_upload_in = gr.Audio(sources=["upload", "microphone"], type="filepath", label="Audio File")
                        with gr.Column():
                            audio_lang_in = gr.Dropdown(choices=["Greek", "English", "Czech", "Auto-Detect"], value="Greek", label="Language")
                            audio_task_in = gr.Radio(choices=["transcribe", "translate"], value="transcribe", label="Task")
                            btn_transcribe_audio = gr.Button("🎙️ Transcribe Whisper ASR", variant="primary")

                with gr.Group(visible=False) as grp_scan:
                    with gr.Row():
                        scan_upload_in = gr.File(label="Upload Scan / PDF")
                        with gr.Column():
                            scan_lang_in = gr.Dropdown(choices=["Original", "Translate to English", "Translate to Greek"], value="Original", label="OCR Mode")
                            btn_run_scan = gr.Button("📷 Run Document OCR", variant="primary")

                ingest_output = gr.Textbox(
                    label="Ingested Transcript Buffer",
                    lines=6,
                    value="Alex: We must prioritize lab equipment. Maria: Housing insecurity is paramount, subsidies must come first."
                )

                with gr.Row():
                    btn_push_analysis = gr.Button("🚀 Push to Analysis Buffer (Screen 3)", variant="primary", size="lg")
                    btn_save_doc = gr.Button("💾 Save Document (.md)")

            # ── SCREEN 3: Authentic Discourse Graph Studio & Analytics ────
            with gr.TabItem("3️⃣ Discourse Graph Studio & Analytics"):
                with gr.Row():
                    with gr.Column(scale=3):
                        corpus_buffer = gr.Textbox(
                            label="Active Deliberation Corpus",
                            lines=2,
                            value="Alex: We must prioritize lab equipment. Maria: Housing insecurity is paramount, subsidies must come first."
                        )
                    with gr.Column(scale=1):
                        btn_synthesize = gr.Button("⚡ Run Graph Synthesis", variant="primary", size="lg")
                        synth_status = gr.Markdown("")

                # Split View: 70% Canvas, 30% Analytical Inspector
                with gr.Row():
                    # 70% Graph Viewport (Authentic Talos PyVis engine)
                    with gr.Column(scale=7):
                        gr.Markdown("### 🕸️ Authentic Talos RDF Network Canvas (PyVis)")
                        graph_html = gr.HTML(
                            value=_build_embedded_graph_html(CANONICAL_BUDGET_TTL),
                            elem_id="talos-graph-viewport"
                        )

                    # 30% Tabbed Analytical Inspector
                    with gr.Column(scale=3):
                        with gr.Tabs():
                            # Tab 1: Authentic In-Memory SPARQL Runner
                            with gr.TabItem("🔍 SPARQL Lab"):
                                _preset_keys = list(PRESET_SPARQL_QUERIES.keys())
                                _default_preset = next(
                                    (k for k in _preset_keys if "Explore All" in k),
                                    _preset_keys[0],
                                )
                                sparql_preset = gr.Dropdown(
                                    label="Benchmark Preset Queries",
                                    choices=_preset_keys,
                                    value=_default_preset
                                )
                                sparql_code = gr.Code(
                                    label="SPARQL Query (rdflib In-Memory)",
                                    value=PRESET_SPARQL_QUERIES[_default_preset],
                                    language="sql",
                                    lines=8
                                )
                                btn_run_sparql = gr.Button("▶️ Execute SPARQL (rdflib)", variant="primary")
                                sparql_table = gr.Dataframe(
                                    value=execute_sparql_query(CANONICAL_BUDGET_TTL, PRESET_SPARQL_QUERIES[_default_preset]),
                                    interactive=False,
                                    label="SPARQL Result Set",
                                    elem_id="talos-sparql-table",
                                    elem_classes=["sparql-results-scroll", "max-h-[200px]", "overflow-y-auto"]
                                )

                            # Tab 2: Health Diagnostics
                            with gr.TabItem("🩺 Diagnostics"):
                                gr.Markdown("#### Habermasian Public Sphere Integrity")
                                with gr.Row():
                                    diag_conn = gr.Textbox(label="Connectivity Ratio", value="—", interactive=False)
                                    diag_frag = gr.Textbox(label="Fragmentation F", value="—", interactive=False)
                                with gr.Row():
                                    diag_silos = gr.Textbox(label="Echo Silos", value="—", interactive=False)
                                    diag_verdict = gr.Textbox(label="Health Verdict", value="—", interactive=False)
                                btn_run_diag = gr.Button("🩺 Run Diagnostics on Active TTL")

                            # Tab 3: Vocabulary Divergence (Dual Corpus)
                            with gr.TabItem("📊 Vocab"):
                                gr.Markdown("#### Dual Corpus Divergence Engine (src.tools.statistics)")
                                corpus_b = gr.Textbox(label="Corpus B", lines=3, value="Housing insecurity among doctoral students demands emergency subsidies.")
                                btn_logodds = gr.Button("Monroe Weighted Log-Odds ($z$)", variant="primary")
                                vocab_table = gr.Dataframe(
                                    value=compute_log_odds_ratio("lab equipment computing", "housing subsidies welfare"),
                                    interactive=False,
                                    label="Top Divergent Vocabulary"
                                )
                                btn_divergence = gr.Button("JSD + Chi-Square Divergence")
                                # NOTE: gr.JSON with a None value makes gradio 4.44's
                                # api_info crash (bool 'additionalProperties' schema),
                                # so the result is rendered as pretty-printed JSON text.
                                divergence_json = gr.Textbox(
                                    label="Corpus Divergence (JSD, χ² p-value)",
                                    lines=6, interactive=False, value="Run to compute"
                                )

        # ── Reactive Wiring & Event Handlers ──────────────────────────

        # Screen 2 switcher
        ingest_mode_sel.change(
            fn=lambda m: (gr.update(visible="Video" in m), gr.update(visible="Audio" in m), gr.update(visible="Document" in m)),
            inputs=[ingest_mode_sel],
            outputs=[grp_video, grp_audio, grp_scan]
        )

        # ── Auth, keys & projects (Digital_Humanities/src/auth.py) ──
        def _on_login(u, p, current_user):
            ok, msg = authenticate_user(u, p)
            status = ("🟢 " if ok else "🔴 ") + msg
            if ok:
                projects = list_user_projects(u)
                return status, u, gr.update(choices=projects or [msg],
                                            value=(projects[0] if projects else None))
            return status, current_user, gr.update()

        btn_login.click(
            fn=_on_login,
            inputs=[login_user_in, login_pass_in, active_user],
            outputs=[auth_status, active_user, project_select]
        )

        def _on_register(u, p):
            ok, msg = register_user(u, p)
            if not ok:
                return f"🔴 {msg}", gr.update()
            projects = list_user_projects(u)
            return f"🟢 {msg}", gr.update(choices=projects or [u], value=(projects[0] if projects else None))

        btn_reg.click(
            fn=_on_register,
            inputs=[login_user_in, login_pass_in],
            outputs=[auth_status, project_select]
        )

        def _on_create_project(user, name):
            ok, msg = create_project(user, name)
            projects = list_user_projects(user)
            proj = name.strip().replace(" ", "_").lower() if ok else None
            return f"{'🟢' if ok else '🔴'} {msg}", gr.update(choices=projects, value=proj)

        btn_create_proj.click(
            fn=_on_create_project,
            inputs=[active_user, new_proj_in],
            outputs=[auth_status, project_select]
        )

        def _on_save_keys(user, ds_key, hf_token, provider):
            keys = {}
            if ds_key:
                keys["deepseek"] = ds_key
            if hf_token:
                keys["hf"] = hf_token
            msgs = []
            if keys:
                msgs.append(save_user_keys(user, keys))
            msgs.append(save_llm_provider(user, _PROVIDER_MAP.get(provider, "deepseek")))
            return "🔒 " + " | ".join(msgs)

        btn_save_keys.click(
            fn=_on_save_keys,
            inputs=[active_user, ds_key_in, hf_token_in, provider_in],
            outputs=[key_status]
        )

        def _on_project_change(user, project):
            return _safe_list_dir(user, project)

        project_select.change(
            fn=_on_project_change,
            inputs=[active_user, project_select],
            outputs=[files_table]
        )

        # ── Ingestion deck (yt-media-pipeline + Digital_Humanities) ──
        def _on_ingest_url(url, fmt, user, project):
            res = _ingest_stream(url, fmt, user, project)
            if not res.get("ok"):
                return f"❌ {res.get('error')}"
            # Pipe the harvest straight into Whisper ASR
            asr = _transcribe_local_audio(res["file_path"], "Auto-Detect")
            if asr.get("ok"):
                return asr["text"]
            return f"✅ {res.get('message')}\n⚠️ ASR skipped: {asr.get('error')}"

        btn_ingest_url.click(
            fn=_on_ingest_url,
            inputs=[url_in, fmt_in, active_user, active_project],
            outputs=[ingest_output]
        )

        def _on_transcribe(audio_path, lang, task, user, project):
            if task == "translate":
                note = "(translate task not supported by the yt-pipeline ASR — transcribing in source language)\n"
            else:
                note = ""
            asr = _transcribe_local_audio(audio_path, lang)
            if asr.get("ok"):
                return note + asr["text"]
            return f"❌ {asr.get('error')}"

        btn_transcribe_audio.click(
            fn=_on_transcribe,
            inputs=[audio_upload_in, audio_lang_in, audio_task_in, active_user, active_project],
            outputs=[ingest_output]
        )

        def _on_scan(image_path, ocr_mode, user):
            try:
                return _run_ocr(image_path, ocr_mode, user)
            except Exception as exc:
                return f"❌ OCR failed: {exc}"

        btn_run_scan.click(
            fn=_on_scan,
            inputs=[scan_upload_in, scan_lang_in, active_user],
            outputs=[ingest_output]
        )

        def _on_save_doc(user, project, content):
            if not content.strip():
                return "⚠️ Transcript buffer is empty."
            filename = f"transcript_{time.strftime('%Y%m%d_%H%M%S')}"
            return "💾 " + save_transcribed_document(user, project, filename, content)

        btn_save_doc.click(
            fn=_on_save_doc,
            inputs=[active_user, active_project, ingest_output],
            outputs=[ingest_output]
        )

        # Push to analysis
        btn_push_analysis.click(
            fn=lambda txt: txt,
            inputs=[ingest_output],
            outputs=[corpus_buffer]
        )

        # ── Discourse studio (Digital_Humanities/src/pipeline.py) ──
        def _on_synthesis(text, user, project):
            ttl, html_vis, note = _synthesize_graph(text, user, project)
            h = _health_fields(ttl)
            status = f"🧪 {note}" if note else "🧪 Synthesis complete."
            return html_vis, ttl, status, *h

        btn_synthesize.click(
            fn=_on_synthesis,
            inputs=[corpus_buffer, active_user, active_project],
            outputs=[graph_html, active_ttl, synth_status, diag_conn, diag_frag, diag_silos, diag_verdict]
        )

        # SPARQL preset selection updates code editor
        sparql_preset.change(
            fn=lambda k: PRESET_SPARQL_QUERIES.get(k, ""),
            inputs=[sparql_preset],
            outputs=[sparql_code]
        )

        # SPARQL execution wired to the in-memory rdflib engine
        btn_run_sparql.click(
            fn=execute_sparql_query,
            inputs=[active_ttl, sparql_code],
            outputs=[sparql_table]
        )

        btn_run_diag.click(
            fn=lambda ttl: _health_fields(ttl),
            inputs=[active_ttl],
            outputs=[diag_conn, diag_frag, diag_silos, diag_verdict]
        )

        # Dual-corpus divergence engine
        def _on_logodds(corpus_a, corpus_b):
            try:
                return compute_log_odds_ratio(corpus_a, corpus_b)
            except Exception as exc:
                return pd.DataFrame([{"error": str(exc)}])

        btn_logodds.click(
            fn=_on_logodds,
            inputs=[corpus_buffer, corpus_b],
            outputs=[vocab_table]
        )

        def _on_divergence(corpus_a, corpus_b):
            try:
                return json.dumps(compute_corpus_divergence(corpus_a, corpus_b),
                                  indent=2, ensure_ascii=False, default=str)
            except Exception as exc:
                return json.dumps({"error": str(exc)}, indent=2)

        btn_divergence.click(
            fn=_on_divergence,
            inputs=[corpus_buffer, corpus_b],
            outputs=[divergence_json]
        )

    return demo


# ── 6. REST layer: FastAPI first, Gradio mounted at "/" ─────────────────────
# Routes are registered on the FastAPI app BEFORE mounting Gradio, so the
# literal /api/* and /lib/* routes take precedence over Gradio's internal
# catch-all routes. (Blocks.launch() rebuilds its own FastAPI app and would
# silently drop any routes attached to demo.app — hence uvicorn below.)
def _register_api_routes(fastapi_app: FastAPI) -> None:

    @fastapi_app.post("/api/auth")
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

    @fastapi_app.post("/api/ingest")
    async def api_ingest(payload: Dict[str, Any] = Body(...)):
        mode = payload.get("mode", "audio")
        user_id = payload.get("user_id", "researcher_alpha")
        project_id = payload.get("project_id", "assembly_deliberation")
        if mode == "stream":
            res = _ingest_stream(payload.get("url", ""), payload.get("format", "mp3"),
                                 user_id, project_id)
            if res.get("ok"):
                return {**res, **_transcribe_local_audio(res["file_path"],
                                                         payload.get("language", "Auto-Detect"))}
            return res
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

    @fastapi_app.post("/api/synthesize_graph")
    async def api_synthesize(payload: Dict[str, Any] = Body(...)):
        ttl, html_doc, note = _synthesize_graph(
            payload.get("text", ""),
            payload.get("user_id", "researcher_alpha"),
            payload.get("project_id", "assembly_deliberation"),
        )
        return {"ok": bool(ttl), "ttl": ttl, "html": html_doc, "note": note}

    @fastapi_app.post("/api/sparql")
    async def api_sparql(payload: Dict[str, Any] = Body(...)):
        ttl = payload.get("ttl", "")
        query = payload.get("query", "")
        try:
            df = execute_sparql(ttl, query)
            return {"ok": True, "columns": list(df.columns),
                    "rows": df.fillna("").values.tolist()}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    @fastapi_app.get("/api/health")
    async def api_health():
        return {"ok": True,
                "backends": ["digital-humanities", "yt-media-pipeline"],
                "time": time.time()}

    # Offline PyVis assets served from Digital_Humanities/lib
    lib_dir = (DH_SRC / "lib").resolve()

    @fastapi_app.get("/lib/{rel_path:path}")
    async def serve_lib(rel_path: str):
        target = (lib_dir / rel_path).resolve()
        if not str(target).startswith(str(lib_dir)) or not target.is_file():
            raise HTTPException(status_code=404, detail="asset not found")
        return FileResponse(str(target))


def create_app() -> FastAPI:
    fastapi_app = FastAPI(title="Talos Discourse Studio")
    _register_api_routes(fastapi_app)
    demo = build_app()
    return gr.mount_gradio_app(fastapi_app, demo, path="/")


app = create_app()
demo = app  # backwards-compatible alias for scripts that expect a gradio demo

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=7860)
