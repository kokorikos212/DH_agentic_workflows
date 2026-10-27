"""Explainable domain engines for the Talos studio.

Four subsystems, each one folder, each with a single public entry point:

``discourse_graph``
    RDF knowledge-graph construction and invariant enforcement — ontology,
    LLM synthesis, TTL repair, visualization, SPARQL benchmark metrics.
    Everything that turns a transcript into triples lives here.

``ingestion``
    Multimodal ingestion: harvest/ASR/OCR services, background job
    orchestration, and the per-project SQL persistence helpers.

``agent``
    The tool-calling subsystem: a Pydantic-schema'd tool base class, the
    registry the routers dispatch through, and one module per capability.

``vault``
    Obsidian research-vault ingestion: workflow notes (YAML frontmatter,
    system prompts, ``[[wikilinks]]``) parsed into an RDF workflow graph.

Import note — the ``talos_src`` alias
-------------------------------------
This package is ``DH_agentic_workflows/src/core``. On ``sys.path`` the name
``core`` belongs to **yt-media-pipeline** (whose ``core.audio`` /
``core.persistence`` modules the ingestion layer calls), and the name ``src``
belongs to **Digital_Humanities**. This repository's own package is loaded
under the alias ``talos_src`` (see ``app.py``).

So ``talos_src.core`` and ``core`` are different modules and must never be
confused. Inside this package, always reach it relatively
(``from ..core.discourse_graph import …`` or ``from .agent.registry import …``)
and never write a bare ``from core.discourse_graph import …`` — that would
resolve to yt-media-pipeline's ``core`` package and fail.
"""
