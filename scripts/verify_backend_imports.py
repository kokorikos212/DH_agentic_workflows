#!/usr/bin/env python3
"""Phase 1 — Path & Dependency Check.

Verifies clean imports from the vendored Digital_Humanities/src and
yt-media-pipeline/core engines, then runs a synthetic 5-node RDF parse
through Digital_Humanities' PyVis generator (render_rdf_graph) to confirm
rendering without missing local assets.

Usage:
    ./venv/bin/python scripts/verify_backend_imports.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

# ── Cross-repository path binding (same protocol as app.py) ───────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent  # repo root
ENGINES_ROOT = PROJECT_ROOT / "engines"
DH_SRC = ENGINES_ROOT / "Digital_Humanities"
YT_SRC = ENGINES_ROOT / "yt-media-pipeline"

os.environ.setdefault("TALOS_PROJECT_ROOT", str(PROJECT_ROOT))
for p in (DH_SRC, YT_SRC):
    s = str(p)
    if s not in sys.path:
        sys.path.insert(0, s)

CHECKS: list = []


def check(name: str, fn) -> None:
    try:
        fn()
        CHECKS.append((name, True, ""))
        print(f"  PASS  {name}")
    except Exception as exc:  # noqa: BLE001 — report every failure mode
        CHECKS.append((name, False, str(exc)))
        print(f"  FAIL  {name}: {exc}")


# ── Synthetic 5-node deliberative RDF (Issue + 2 Positions + 2 Speakers) ──
SYNTHETIC_TTL = """@prefix ex: <http://example.org/synthetic/> .
@prefix ibis: <http://purl.org/ibis#> .
@prefix aif: <http://www.arg.tech/aif#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .

ex:Issue_1 a ibis:Issue ;
    rdfs:label "Budget allocation issue" .

ex:Pos_A a ibis:Position, aif:I-node ;
    rdfs:label "Fund student housing" ;
    aif:claimText "Housing insecurity is the top priority." ;
    ibis:respondsTo ex:Issue_1 .

ex:Pos_B a ibis:Position, aif:I-node ;
    rdfs:label "Upgrade computing labs" ;
    aif:claimText "Research infrastructure drives prestige." ;
    ibis:respondsTo ex:Issue_1 ;
    ibis:rebuts ex:Pos_A .

ex:Speaker_Maya a ex:Person ;
    rdfs:label "Maya" ;
    ibis:asserts ex:Pos_A .

ex:Speaker_Alex a ex:Person ;
    rdfs:label "Alex" ;
    ibis:asserts ex:Pos_B .
"""


def _import_dh():
    from src.auth import (  # noqa: F401
        authenticate_user,
        register_user,
        list_user_projects,
        create_project,
    )
    from src.config import resolve_project_dir  # noqa: F401
    from src.auth_keys import (  # noqa: F401
        load_user_keys,
        save_user_keys,
        resolve_api_key,
    )
    from src.ingestion import (  # noqa: F401
        create_batch_workspace,
        save_transcribed_document,
    )
    from src.pipeline import run_pipeline  # noqa: F401
    from src.visualizer import (  # noqa: F401
        render_rdf_graph,
        execute_sparql_query,
    )
    from src.queries import PRESET_SPARQL_QUERIES, execute_sparql  # noqa: F401
    from src.analytics.health_diagnostics import graph_health_report  # noqa: F401
    from src.tools.statistics import (  # noqa: F401
        compute_log_odds_ratio,
        compute_corpus_divergence,
    )
    from src.tools.file_manager import list_project_directory  # noqa: F401
    return locals()


def _import_yt():
    from core.audio import AudioDownloader, transcribe_audio  # noqa: F401
    return locals()


def _check_render(dh) -> None:
    html = dh["render_rdf_graph"](SYNTHETIC_TTL)
    assert isinstance(html, str) and html.strip(), "render returned empty HTML"
    assert "mynetwork" in html, "vis-network canvas div missing"
    assert "vis-network" in html, "vis-network script/CSS reference missing"
    # Control panel: physics freeze toggle + wildcard search + delete controls
    assert ("Freeze" in html or "freeze" in html), "physics freeze toggle missing"
    assert "search" in html.lower(), "node search control missing"
    # Local asset parity: this repository's lib/ copies, which app.py serves
    # at /lib/* and which can replace the CDN bundle.
    for asset in (
        PROJECT_ROOT / "lib" / "vis-9.1.2" / "vis-network.min.js",
        PROJECT_ROOT / "lib" / "vis-9.1.2" / "vis-network.css",
        PROJECT_ROOT / "lib" / "tom-select" / "tom-select.complete.min.js",
    ):
        assert asset.is_file(), f"local asset missing: {asset}"


print("── Digital_Humanities/src engine imports")
dh = None
try:
    dh = _import_dh()
    print("  PASS  Digital_Humanities/src package imports")
    CHECKS.append(("Digital_Humanities/src imports", True, ""))
except Exception as exc:
    print(f"  FAIL  Digital_Humanities/src package imports: {exc}")
    CHECKS.append(("Digital_Humanities/src imports", False, str(exc)))

print("── yt-media-pipeline/core engine imports")
yt = None
try:
    yt = _import_yt()
    print("  PASS  yt-media-pipeline/core package imports")
    CHECKS.append(("yt-media-pipeline/core imports", True, ""))
except Exception as exc:
    print(f"  FAIL  yt-media-pipeline/core package imports: {exc}")
    CHECKS.append(("yt-media-pipeline/core imports", False, str(exc)))

print("── Synthetic 5-node RDF → render_rdf_graph() (PyVis)")
if dh:
    check("render_rdf_graph returns HTML document", lambda: _check_render(dh))

    def _sparql_smoke():
        df = dh["execute_sparql"](
            SYNTHETIC_TTL,
            "PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#> "
            "PREFIX ibis: <http://purl.org/ibis#> "
            "SELECT ?label WHERE { ?p ibis:respondsTo ?i ; rdfs:label ?label }",
        )
        assert df is not None and len(df) >= 2, f"expected ≥2 rows, got {df}"

    check("execute_sparql resolves positions on synthetic TTL", _sparql_smoke)

    def _auth_smoke():
        ok, msg = dh["authenticate_user"]("no_such_user_99", "wrong-password")
        assert ok is False, f"unknown user must not authenticate (got {msg!r})"

    check("authenticate_user rejects unknown sandbox user", _auth_smoke)


print("── Summary")
failed = [c for c in CHECKS if not c[1]]
for name, ok, err in CHECKS:
    marker = "PASS" if ok else "FAIL"
    print(f"  [{marker}] {name}" + (f" — {err}" if err else ""))
if failed:
    print(f"\n{len(failed)} check(s) FAILED")
    sys.exit(1)
print("\nAll checks passed — the vendored engines are importable and PyVis renders.")
