"""The discourse graph subsystem — corpus in, deliberative metrics out.

Everything that turns a transcript into RDF, checks the RDF against the five
invariants, renders it, and measures it lives here. The modules are stages of
one pipeline, and the exports below are the pipeline in order:

======================  =====================================================
Module                  Stage
======================  =====================================================
:mod:`.ontology`        The vocabulary every other module joins over —
                        IBIS, AIF, SKOS, PROV-O and Schema.org namespaces,
                        plus prefix binding, canonical-URI normalization and
                        node typing.
:mod:`.builder`         ``build_discourse_graph`` — the seven-stage synthesis
                        from corpus text to ``(turtle, html, note)``.
:mod:`.repair`          ``clean_ttl`` / ``ttl_parses`` / ``repair_ttl`` — the
                        escalating cleanup an LLM-authored document needs
                        before it can be trusted.
:mod:`.invariants`      ``verify_invariants`` — Invariants I–VII, including
                        the turn-exhaustiveness audit (VI) when the corpus
                        is supplied and node completeness (VII), plus
                        ``health_fields``, the adapter to the frontend's
                        health panel.
:mod:`.visualizer`      ``ttl_to_graph_json`` / ``render_pyvis_html`` — the
                        three serializations the canvas consumes.
:mod:`.sparql`          ``PRESET_QUERIES`` — the deliberative-quality metrics
                        (DQI, Jc, R, W_hub, D_nd, floor time) as SPARQL, and
                        ``execute_query`` to run them.
:mod:`.storage`         ``save_user_graph`` — persist a reviewed Turtle
                        document into the user's sandbox ``graphs/`` folder,
                        and ``reveal_user_graph`` — show that folder in the
                        desktop file manager.
======================  =====================================================

:data:`__all__` is the subsystem's public API. Callers import from here —
``from ..core.discourse_graph import build_discourse_graph`` — rather than
reaching into ``.builder`` directly, so module layout stays an implementation
detail of this package.

.. warning::
   This package is ``talos_src.core.discourse_graph`` at runtime, never
   ``core.discourse_graph``. The two vendored engines on ``sys.path`` already
   own the names ``src`` and ``core``; see :mod:`talos_src.core` for the full
   explanation. Import it relatively or under the ``talos_src`` alias.
"""

from .builder import build_discourse_graph
from .invariants import health_fields, verify_invariants
from .ontology import (
    AIF,
    EX,
    IBIS,
    PREFIXES,
    PROV,
    SCHEMA,
    SKOS,
    bind_prefixes,
    node_type,
    normalize_namespace,
    short_name,
)
from .repair import clean_ttl, repair_ttl, ttl_parses
from .sparql import PRESET_QUERIES, evaluate_presets, execute_query
from .storage import reveal_user_graph, save_user_graph
from .triage import DiscourseGenre, coerce_genre, detect_discourse_genre
from .visualizer import (
    build_embedded_graph_html,
    localize_pyvis_assets,
    render_pyvis_html,
    ttl_to_graph_json,
)

__all__ = [
    "DiscourseGenre",
    "build_discourse_graph",
    "clean_ttl",
    "coerce_genre",
    "detect_discourse_genre",
    "repair_ttl",
    "reveal_user_graph",
    "save_user_graph",
    "ttl_parses",
    "ttl_to_graph_json",
    "render_pyvis_html",
    "verify_invariants",
    "evaluate_presets",
    "execute_query",
    "PRESET_QUERIES",
]
