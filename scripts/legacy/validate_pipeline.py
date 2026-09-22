#!/usr/bin/env python3
"""Full pipeline validation: YouTube harvest -> Whisper ASR -> transcript
persistence -> LLM graph synthesis -> TTL -> graph JSON.

.. deprecated::
   **Broken — do not run.** Every private helper it calls was removed when the
   backend moved from Flask to FastAPI; it dies on the first stage. Superseded
   by ``tests/test_backend_smoke.py``, ``tests/test_document_staging.py`` and
   ``tests/test_jobs.py``. See ``scripts/legacy/README.md`` for the full
   mapping of old call to new home.

Runs exactly the same code path as POST /api/ingest (mode=stream).
Usage:
    venv/bin/python validate_pipeline.py [youtube_url_or_id]
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

# app.py lives at the repo root; this script now lives in scripts/legacy/.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import app

USER_ID = "Panos"
PROJECT_ID = "assembly_deliberation"
URL = sys.argv[1] if len(sys.argv) > 1 else \
    "https://www.youtube.com/watch?v=KtJZAJEtfmk&list=RDlnB75up4h50&index=2"

t0 = time.time()


def stage(name: str, ok: bool, detail: str = "") -> bool:
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
    return ok


print("══ Pipeline validation ══")
print(f"user={USER_ID} project={PROJECT_ID}")
print(f"url={URL}")

all_ok = True

# ── 1. URL normalization ─────────────────────────────────────────────────────
link = app._normalize_yt_input(URL)
print(f"normalized: {link}")
all_ok &= stage("URL normalization", "youtube.com" in link or len(link) == 11, link)

# ── 2. Harvest (yt-dlp download + mutagen tagging) ───────────────────────────
res = app._ingest_stream(link, "mp3", USER_ID, PROJECT_ID)
if not res.get("ok"):
    stage("Harvest (AudioDownloader)", False, res.get("error"))
    sys.exit(1)
file_path = res["file_path"]
all_ok &= stage("Harvest (AudioDownloader)", True, file_path)

# ── 3. SQL registration (project databases folder) ──────────────────────────
import yt_dlp
with yt_dlp.YoutubeDL({"quiet": True, "skip_download": True}) as ydl:
    info = ydl.extract_info(link, download=False) or {}
db_ok = app._register_yt_download(link, info, USER_ID, PROJECT_ID)
all_ok &= stage("SQL registration", db_ok,
                f"video_id={info.get('id')} title={info.get('title')}")

# ── 4. Whisper ASR (audio -> text) ───────────────────────────────────────────
asr = app._transcribe_local_audio(file_path, "Auto-Detect")
if not asr.get("ok"):
    stage("Whisper ASR", False, asr.get("error"))
    sys.exit(1)
transcript = asr["text"]
all_ok &= stage("Whisper ASR", True,
                f"{len(transcript)} chars, engine={asr.get('engine')}")
print("  transcript head:", transcript[:200].replace("\n", " | "))

# ── 5. Transcript persistence (sandbox documents/) ───────────────────────────
msg = app.save_transcribed_document(USER_ID, PROJECT_ID,
                                    info.get("id") or "validated", transcript)
all_ok &= stage("Transcript persistence", "Successfully" in msg, msg)

# ── 6. Graph synthesis (DeepSeek pipeline, Invariants I–V) ───────────────────
ttl, _html, note = app._synthesize_graph(transcript[:6000], USER_ID, PROJECT_ID)
is_fallback = "fallback" in note.lower() or "Falling back" in note
all_ok &= stage("Graph synthesis", not is_fallback, note[:200])

# ── 7. TTL → graph JSON + health ─────────────────────────────────────────────
graph_json = app._ttl_to_graph_json(ttl)
health = app._health_fields(ttl)
all_ok &= stage("TTL → nodes/edges", len(graph_json["nodes"]) > 0,
                f"{len(graph_json['nodes'])} nodes, {len(graph_json['edges'])} edges")
all_ok &= stage("Health report", "error" not in health,
                f"verdict={health.get('health_verdict')} "
                f"silos={health.get('siloed_components')}")

print(f"\n{'══ ALL STAGES PASSED' if all_ok else '══ SOME STAGES FAILED'} "
      f"({time.time() - t0:.0f}s) ══")
sys.exit(0 if all_ok else 1)
