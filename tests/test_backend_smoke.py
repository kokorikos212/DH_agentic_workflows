"""Backend smoke tests — engine imports, RDF rendering, ingest helpers.

Ports the checks from ``src/verify_backend_imports.py`` (the Phase-1 path &
dependency check) and the offline stages of ``src/validate_pipeline.py`` into
the suite, so a broken engine path or a PyVis regression fails a test run
instead of only being caught by running the scripts by hand. Both scripts stay
in place as runnable entry points; these are the same assertions with
per-check reporting.

Deliberately not ported: the network/LLM legs of ``validate_pipeline.py``
(YouTube harvest → Whisper ASR → DeepSeek synthesis). They need live network,
a paid API key and a real sandbox mutation, so they stay a manual script —
see the note in ``docs/README.md``.
"""

from __future__ import annotations

from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DH_SRC = PROJECT_ROOT / "engines" / "Digital_Humanities"

# ── Synthetic 5-node deliberative RDF (Issue + 2 Positions + 2 Speakers) ─────
# Same fixture graph as src/verify_backend_imports.py — 2 positions responding
# to 1 issue, asserted by 2 speakers, one rebutting the other.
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

SPARQL_POSITION_LABELS = (
    "PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#> "
    "PREFIX ibis: <http://purl.org/ibis#> "
    "SELECT ?label WHERE { ?p ibis:respondsTo ?i ; rdfs:label ?label }"
)


# ═══════════════════════════════════════════════════════════════════════════════
# Sibling repository imports — the `core.*` / `src.*` sys.path binding
# ═══════════════════════════════════════════════════════════════════════════════


class TestSiblingImports:
    """The cross-repository path binding that app.py sets up must hold here too.

    These are the imports whose absence produced the original Phase-1 check:
    each one fails loudly with ImportError rather than degrading silently.
    """

    def test_digital_humanities_engine_imports(self):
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

    def test_digital_humanities_analysis_imports(self):
        from src.queries import PRESET_SPARQL_QUERIES, execute_sparql  # noqa: F401
        from src.analytics.health_diagnostics import graph_health_report  # noqa: F401
        from src.tools.statistics import (  # noqa: F401
            compute_log_odds_ratio,
            compute_corpus_divergence,
        )
        from src.tools.file_manager import list_project_directory  # noqa: F401

    def test_yt_media_pipeline_core_imports(self):
        from core.audio import AudioDownloader, transcribe_audio  # noqa: F401

    def test_studio_package_resolves_under_talos_src(self):
        """The studio's own backend is importable as `talos_src`, never `src`."""
        import app  # noqa: F401  — loads src/ under the talos_src alias

        from talos_src.core.discourse_graph import ttl_to_graph_json  # noqa: F401
        from talos_src.core.ingestion.service import normalize_yt_input  # noqa: F401


# ═══════════════════════════════════════════════════════════════════════════════
# PyVis rendering — synthetic RDF through Digital_Humanities' generator
# ═══════════════════════════════════════════════════════════════════════════════


@pytest.fixture(scope="module")
def html() -> str:
    """The synthetic graph rendered once through PyVis, shared by the class."""
    from src.visualizer import render_rdf_graph

    return render_rdf_graph(SYNTHETIC_TTL)


class TestRdfRendering:
    """render_rdf_graph must emit a self-contained vis-network canvas."""

    def test_returns_non_empty_html_document(self, html):
        assert isinstance(html, str)
        assert html.strip(), "render returned empty HTML"

    def test_embeds_vis_network_canvas(self, html):
        assert "mynetwork" in html, "vis-network canvas div missing"
        assert "vis-network" in html, "vis-network script/CSS reference missing"

    def test_exposes_control_panel(self, html):
        assert "freeze" in html.lower(), "physics freeze toggle missing"
        assert "search" in html.lower(), "node search control missing"

    @pytest.mark.parametrize(
        "relpath",
        [
            "lib/vis-9.1.2/vis-network.min.js",
            "lib/vis-9.1.2/vis-network.css",
            "lib/tom-select/tom-select.complete.min.js",
        ],
    )
    def test_local_asset_copies_present(self, relpath):
        """The bundled lib/ copies that can replace the CDN bundle."""
        asset = PROJECT_ROOT / relpath
        assert asset.is_file(), f"local asset missing: {asset}"


# ═══════════════════════════════════════════════════════════════════════════════
# SPARQL + auth smoke
# ═══════════════════════════════════════════════════════════════════════════════


class TestSparqlAndAuthSmoke:
    def test_execute_sparql_resolves_positions(self):
        from src.queries import execute_sparql

        df = execute_sparql(SYNTHETIC_TTL, SPARQL_POSITION_LABELS)
        assert df is not None and len(df) >= 2, f"expected >=2 rows, got {df}"

    def test_sparql_query_helper_importable(self):
        from src.visualizer import execute_sparql_query  # noqa: F401

    def test_authenticate_user_rejects_unknown_sandbox_user(self):
        from src.auth import authenticate_user

        ok, msg = authenticate_user("no_such_user_99", "wrong-password")
        assert ok is False, f"unknown user must not authenticate (got {msg!r})"


# ═══════════════════════════════════════════════════════════════════════════════
# Ingest helpers — the offline stages of validate_pipeline.py
# ═══════════════════════════════════════════════════════════════════════════════


class TestNormalizeYtInput:
    """Stage 1 of validate_pipeline.py, now against the service that owns it."""

    @pytest.fixture(autouse=True)
    def _service(self):
        import app  # noqa: F401  — binds talos_src
        from talos_src.core.ingestion.service import normalize_yt_input

        self.normalize = normalize_yt_input

    def test_expands_bare_video_id(self):
        assert self.normalize("KtJZAJEtfmk") == (
            "https://www.youtube.com/watch?v=KtJZAJEtfmk"
        )

    def test_strips_playlist_and_index_params(self):
        """A single-video flow must never drag a mix/playlist along."""
        got = self.normalize(
            "https://www.youtube.com/watch?v=KtJZAJEtfmk&list=RDlnB75up4h50&index=2"
        )
        assert got == "https://www.youtube.com/watch?v=KtJZAJEtfmk"
        assert "list=" not in got and "index=" not in got

    def test_passes_through_unrecognized_input(self):
        assert self.normalize("  https://example.org/nope  ") == (
            "https://example.org/nope"
        )


class TestGraphHelpers:
    """Stage 7 of validate_pipeline.py: TTL → canvas JSON + health fields."""

    @pytest.fixture(autouse=True)
    def _service(self):
        import app  # noqa: F401  — binds talos_src
        from talos_src.core.discourse_graph import health_fields, ttl_to_graph_json

        self.ttl_to_graph_json = ttl_to_graph_json
        self.health_fields = health_fields

    def test_builds_nodes_and_edges(self):
        graph = self.ttl_to_graph_json(SYNTHETIC_TTL)
        assert len(graph["nodes"]) > 0, "synthetic TTL produced no nodes"
        assert len(graph["edges"]) > 0, "synthetic TTL produced no edges"

    def test_malformed_input_raises_rather_than_returning_empty_graph(self):
        """Pins the real contract, which differs from the docstring.

        ``ttl_to_graph_json`` calls rdflib's ``parse()`` unguarded, so it
        raises on malformed Turtle. Its docstring ("Malformed input yields an
        empty graph instead of raising") describes what the *callers* do —
        routers/discourse.py, routers/ingest.py and core/ingestion/service.py
        each wrap the call in try/except and fall back to ``{"nodes": [],
        "edges": []}``. Kept explicit so the mismatch stays visible and nobody
        removes a caller's guard on the strength of that docstring.
        """
        from rdflib.plugins.parsers.notation3 import BadSyntax

        with pytest.raises(BadSyntax):
            self.ttl_to_graph_json("this is not turtle @@@")

    def test_health_fields_reports_no_error_on_valid_ttl(self):
        health = self.health_fields(SYNTHETIC_TTL)
        assert "error" not in health, f"unexpected health error: {health}"
        assert "health_verdict" in health
        assert "siloed_components" in health
