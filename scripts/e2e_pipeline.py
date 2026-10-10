#!/usr/bin/env python3
"""Phase 3 — End-to-End verification: audio → ASR → graph → Talos canvas → SPARQL.

Pipeline under test:
  1. Ingest a real audio file from this repository's downloads/
  2. Whisper ASR via yt-media-pipeline/core/audio/transcriber.py
  3. Persist the transcript into a sandboxed Digital_Humanities batch workspace
  4. Graph extraction via Digital_Humanities/src/pipeline.py:run_pipeline
  5. Rendering via Digital_Humanities/src/visualizer.py:render_rdf_graph
  6. SPARQL execution against the synthesized TTL (in-memory rdflib)

Env overrides:
  E2E_WHISPER_MODEL  Whisper model size (default "tiny" — fast CPU E2E)
  E2E_USER           Sandbox user (default "e2e_verification")
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent  # repo root
ENGINES_ROOT = PROJECT_ROOT / "engines"
DH_SRC = ENGINES_ROOT / "Digital_Humanities"
YT_SRC = ENGINES_ROOT / "yt-media-pipeline"

os.environ.setdefault("TALOS_PROJECT_ROOT", str(PROJECT_ROOT))
for p in (DH_SRC, YT_SRC):
    s = str(p)
    if s not in sys.path:
        sys.path.insert(0, s)

from core.audio import transcribe_audio  # noqa: E402
from src.ingestion import (  # noqa: E402
    create_batch_workspace,
    save_transcribed_document,
)
from src.pipeline import run_pipeline  # noqa: E402
from src.queries import execute_sparql  # noqa: E402  # Digital_Humanities
from src.visualizer import render_rdf_graph  # noqa: E402

WHISPER_MODEL = os.environ.get("E2E_WHISPER_MODEL", "tiny")
USER_ID = os.environ.get("E2E_USER", "e2e_verification")
PROJECT_ID = "e2e_run"

CANONICAL_TTL = """@prefix ex: <http://example.org/ontology/> .
@prefix ibis: <http://purl.org/ibis#> .
@prefix aif: <http://www.arg.tech/aif#> .
@prefix schema: <https://schema.org/> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .

ex:Issue_Budget a ibis:Issue ;
    rdfs:label "Surplus Budget Allocation" .
ex:Claim_LabFunding a ibis:Position, aif:I-node ;
    rdfs:label "Allocate surplus to computing labs" ;
    aif:claimText "We must prioritize lab equipment." ;
    ibis:respondsTo ex:Issue_Budget ;
    ibis:rebuts ex:Claim_HousingSubsidies .
ex:Claim_HousingSubsidies a ibis:Position, aif:I-node ;
    rdfs:label "Prioritize student housing subsidies" ;
    aif:claimText "Housing insecurity is paramount." ;
    ibis:respondsTo ex:Issue_Budget ;
    ibis:rebuts ex:Claim_LabFunding .
ex:Speaker_Alex a schema:Person ; rdfs:label "Representative Alex" ;
    ibis:asserts ex:Claim_LabFunding .
ex:Speaker_Maria a schema:Person ; rdfs:label "Representative Maria" ;
    ibis:asserts ex:Claim_HousingSubsidies .
"""

RESULTS: list = []


def step(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append((name, ok, detail))
    print(f"  {'✅' if ok else '❌'} {name}" + (f" — {detail}" if detail else ""))


print("══ Phase 3: End-to-End Integration Verification ══")

# ── 1. Audio harvest: a real file from this repository's downloads/ ────────
# Prefer speech recordings (debates/talk) over music; smallest speech file wins.
speech_first = lambda p: 0 if "debate" in p.name.lower() or "affirmation" in p.name.lower() else 1  # noqa: E731
downloads = sorted(
    (p for p in (PROJECT_ROOT / "downloads").glob("*.mp3") if p.is_file()),
    key=lambda p: (speech_first(p), p.stat().st_size),
)
if not downloads:
    step("audio file available in downloads/", False, "no .mp3 files")
    sys.exit(1)
audio = downloads[0]
size_mb = audio.stat().st_size / 1e6
step("audio file available", True, f"{audio.name} ({size_mb:.1f} MB)")

# ── 2. Whisper ASR (yt-media-pipeline) ──────────────────────────────────────
transcript = ""
try:
    transcript = transcribe_audio(audio, model_name=WHISPER_MODEL, language="el")
    step("whisper ASR transcription", True,
         f"{WHISPER_MODEL} model, {len(transcript)} chars")
except ImportError as exc:
    step("whisper ASR transcription", False, f"openai-whisper missing: {exc}")
except Exception as exc:
    step("whisper ASR transcription", False, str(exc))

if not transcript.strip():
    # Honest degrade: reuse a canonical deliberation corpus so downstream
    # graph-synthesis verification can still run without ASR output.
    note = DH_SRC / "assets" / "precomputed" / "case1_budget_debate" / "note.md"
    if note.is_file():
        transcript = note.read_text(encoding="utf-8")
        step("ASR fallback corpus", True, f"loaded {note}")
    else:
        transcript = "Alex: We must prioritize lab equipment. Maria: Housing insecurity is paramount, subsidies must come first."
        step("ASR fallback corpus", False, "no precomputed note.md — using inline corpus")

# ── 3. Sandboxed persistence (Digital_Humanities/src/ingestion.py) ──────────
try:
    batch_id, batch_dir = create_batch_workspace(USER_ID, PROJECT_ID, batch_prefix="E2E")
    step("batch workspace created", True, f"{batch_id} → {batch_dir}")
except Exception as exc:
    batch_id = ""
    step("batch workspace created", False, str(exc))

try:
    msg = save_transcribed_document(USER_ID, PROJECT_ID, f"{audio.stem}_e2e",
                                    transcript)
    step("transcript persisted with provenance", True, msg)
except Exception as exc:
    step("transcript persisted with provenance", False, str(exc))

# ── 4. Graph extraction (Digital_Humanities/src/pipeline.py) ────────────────
ttl = ""
pipeline_note = ""
try:
    result = run_pipeline(
        user_prompt=transcript[:6000],
        system_prompt=(
            "Extract the deliberation into an IBIS/AIF/SKOS knowledge graph. "
            "Invariants: 100% single-component connectivity; rdfs:label 3-7 words; "
            "verbatim aif:claimText. Return the Turtle RDF document."
        ),
        max_iterations=12,
        user_id=USER_ID,
    )
    if isinstance(result, str) and "@prefix" in result:
        ttl = result
        step("pipeline graph synthesis", True, "inline TTL returned")
    else:
        pipeline_note = (f"pipeline returned: {str(result)[:140]}"
                         if isinstance(result, str) else "pipeline returned no inline TTL")
        step("pipeline graph synthesis", False, pipeline_note)
except Exception as exc:
    pipeline_note = str(exc)
    step("pipeline graph synthesis", False, pipeline_note)

if not ttl:
    # Canonical fallback, same one the UI uses
    # (talos_src.core.discourse_graph.builder.CANONICAL_BUDGET_TTL). Inlined
    # here because `import app` would collide with yt-media-pipeline's own
    # app/ package, which sits first on sys.path above.
    ttl = CANONICAL_TTL
    step("TTL fallback", True, "canonical benchmark TTL (as the UI does)")

# ── 5. Authentic Talos PyVis rendering ──────────────────────────────────────
out_dir = PROJECT_ROOT / "output"
out_dir.mkdir(exist_ok=True)
try:
    html = render_rdf_graph(ttl)
    (out_dir / "talos_e2e_graph.html").write_text(html, encoding="utf-8")
    checks = {
        "canvas div": "mynetwork" in html,
        "physics freeze toggle": ("Freeze" in html or "freeze" in html),
        "wildcard search": "search" in html.lower(),
        "node deletion": ("Delete" in html or "delete" in html.lower()),
    }
    bad = [k for k, v in checks.items() if not v]
    step("talos canvas rendered", not bad,
         "all controls present" if not bad else f"missing: {bad}")
except Exception as exc:
    step("talos canvas rendered", False, str(exc))

# ── 6. SPARQL execution on the synthesized TTL ──────────────────────────────
# The presets are the studio's (talos_src.core.discourse_graph.sparql), loaded
# here by file path rather than by import: `import app` would bind
# yt-media-pipeline's `app/` package (it sits first on sys.path above), and
# sparql.py has no relative imports, so it loads cleanly on its own.
# Digital_Humanities' PRESET_SPARQL_QUERIES is an empty dict — it is populated
# per-case at runtime — so it cannot drive this stage.
def _studio_presets() -> dict:
    import importlib.util

    module_path = (PROJECT_ROOT / "src" / "core" / "discourse_graph"
                   / "sparql.py")
    spec = importlib.util.spec_from_file_location("_talos_presets", module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.PRESET_QUERIES


try:
    presets = _studio_presets()
    preset_key = next((k for k in presets if "DQI" in k), list(presets)[0])
    df = execute_sparql(ttl, presets[preset_key])
    if "Error" in getattr(df, "columns", []):
        step("sparql execution", False, df.to_dict("records")[:1])
    else:
        step("sparql execution", True, f"{preset_key!r} → {len(df)} rows")
except Exception as exc:
    step("sparql execution", False, str(exc))

# ── Summary ─────────────────────────────────────────────────────────────────
print("\n══ E2E Summary ══")
failed = [r for r in RESULTS if not r[1]]
for name, ok, detail in RESULTS:
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
print(f"\n{len(RESULTS) - len(failed)}/{len(RESULTS)} steps passed")
if pipeline_note:
    print(f"note: {pipeline_note}")
sys.exit(1 if failed else 0)
