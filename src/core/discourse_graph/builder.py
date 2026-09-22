"""Corpus → RDF knowledge graph: the synthesis pipeline.

:func:`build_discourse_graph` is the whole story of how a transcript becomes
triples, and it is deliberately the only place that story is told. The stages,
in order:

1. **Guard** — an empty corpus is refused before any API call is paid for.
2. **Extract** — Digital_Humanities' agentic pipeline (``src.pipeline``) is
   driven with a system prompt stating the ontology, the invariants, and the
   required ``{"ttl": …}`` JSON envelope. It runs up to 12 iterations,
   calling tools, and may either return the document inline or persist it into
   the user's sandbox as a ``.ttl`` file.
3. **Recover** — the response is accepted in whichever of three shapes it
   arrives: inline Turtle, JSON carrying a TTL field, or nothing at all (in
   which case the newest ``.ttl`` in the project sandbox is adopted, since the
   writer tool may have saved the graph instead of returning it).
4. **Validate** — :func:`~talos_src.core.discourse_graph.repair.ttl_parses`
   decides whether the result is usable Turtle. This gate is why an LLM that
   answers with prose cannot break the canvas.
5. **Repair** — if validation failed, one paid LLM round-trip
   (:func:`~talos_src.core.discourse_graph.repair.repair_ttl`) attempts to fix
   the syntax before the canonical fallback is used.
6. **Verify** — :func:`~talos_src.core.discourse_graph.invariants.verify_invariants`
   checks Invariants I–V and the verdicts are logged and folded into the note.
   The graph is *reported* on, never rejected: a violation is information
   about the extraction, and the canvas still renders.
7. **Render** — the validated document is handed to
   :func:`~talos_src.core.discourse_graph.visualizer.build_embedded_graph_html`.

Failure is always survivable. Every stage that can fail has a defined
degradation, ending at :data:`CANONICAL_BUDGET_TTL` — a hand-written benchmark
graph — so ``POST /api/synthesize_graph`` answers with a renderable document
even when the LLM, the network or the key vault are unavailable. The ``note``
returned alongside says which of these happened; it is the honest record of
how much of the response is the user's corpus and how much is scaffolding.
"""

from __future__ import annotations

import json
import logging
import time
from typing import Tuple

from .invariants import summarize, verify_invariants
from .repair import clean_ttl, repair_ttl, ttl_parses
from .visualizer import build_embedded_graph_html

logger = logging.getLogger("talos.core.discourse_graph.builder")

#: Hand-written IBIS/AIF graph used whenever synthesis produces nothing
#: usable. It is a real, valid, invariant-satisfying document — the university
#: budget debate — so the canvas, the SPARQL lab and the health panel all have
#: something coherent to work on while the note explains the substitution.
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

#: Sent to the pipeline on every synthesis. It carries the ontology, the five
#: invariants and the output envelope, because the extraction model is the one
#: component of this system that cannot read the code.
SYSTEM_PROMPT = (
    "Extract the deliberation into an IBIS/AIF/SKOS knowledge graph. "
    "Invariants: 100% single-component connectivity; rdfs:label 3-7 words; "
    "verbatim aif:claimText. Return a JSON object whose 'ttl' field "
    "holds the Turtle RDF document."
)


def _note(existing: str, addition: str) -> str:
    """Append to a note, keeping the single-space join the callers expect."""
    return (existing + " " if existing else "") + addition


def _ttl_from_json(result: str) -> Tuple[str, str]:
    """Pull Turtle out of a ``{"ttl": …}`` envelope. Returns ``(ttl, note)``."""
    try:
        parsed = json.loads(result)
    except json.JSONDecodeError:
        return "", "Pipeline returned malformed JSON."
    if not isinstance(parsed, dict):
        return "", "Pipeline returned JSON that was not an object."
    for key in ("ttl", "turtle", "rdf"):
        if isinstance(parsed.get(key), str) and "@prefix" in parsed[key]:
            return parsed[key], ""
    return "", "Pipeline returned JSON without a TTL field."


def _ttl_from_sandbox(user_id: str, project_id: str) -> Tuple[str, str]:
    """Adopt the most recently written ``.ttl`` in the project sandbox.

    The pipeline's writer tool persists graphs to disk rather than returning
    them, so "the result is not a string" is not a failure — it usually means
    the document is already saved.
    """
    from src.config import resolve_project_dir  # Digital_Humanities

    try:
        project = resolve_project_dir(user_id, project_id)
        candidates = sorted(
            (path for path in project.rglob("*.ttl") if path.is_file()),
            key=lambda path: path.stat().st_mtime, reverse=True,
        )
    except Exception as exc:
        logger.warning("[synthesize] sandbox scan failed: %s", exc)
        return "", ""
    if candidates:
        return candidates[0].read_text(encoding="utf-8"), \
            "Loaded graph persisted by the pipeline writer tool."
    return "", ""


def build_discourse_graph(text: str, user_id: str,
                          project_id: str) -> Tuple[str, str, str]:
    """Turn a corpus into ``(turtle, embedded_html, note)``.

    The return shape is what ``routers/discourse.py`` unpacks directly into
    the ``/api/synthesize_graph`` response, so ``turtle`` is always a valid,
    parseable document — the fallback guarantees it — and ``note`` always says
    how it was obtained.
    """
    from src.pipeline import run_pipeline  # Digital_Humanities

    if not text.strip():
        return "", "", "Error: empty corpus."

    ttl, note = "", ""
    logger.info("[synthesize] corpus=%d chars user=%s project=%s — running agentic "
                "pipeline (max 12 iterations)", len(text), user_id, project_id)

    try:
        started = time.monotonic()
        result = run_pipeline(
            user_prompt=text,
            system_prompt=SYSTEM_PROMPT,
            max_iterations=12,
            user_id=user_id,
        )
        logger.info("[synthesize] pipeline finished in %.1fs → %s",
                    time.monotonic() - started,
                    "inline TTL" if isinstance(result, str) and "@prefix" in result
                    else "JSON result" if isinstance(result, str) and result.strip().startswith("{")
                    else f"result type {type(result).__name__}")

        if isinstance(result, str) and "@prefix" in result:
            ttl = result
        elif isinstance(result, str) and result.strip().startswith("{"):
            ttl, note = _ttl_from_json(result)
        else:
            ttl, note = _ttl_from_sandbox(user_id, project_id)
            if not ttl:
                note = (f"Pipeline returned: {result[:160]}"
                        if isinstance(result, str)
                        else "Pipeline finished without inline TTL or a persisted graph.")
    except Exception as exc:
        note = f"Pipeline execution failed: {exc}"
        logger.warning("[synthesize] pipeline raised: %s", exc)

    if not ttl:
        ttl = CANONICAL_BUDGET_TTL
        note = _note(note, "Falling back to canonical benchmark TTL.")
        logger.warning("[synthesize] no TTL produced → canonical benchmark fallback")
    else:
        # LLM output varies between runs: verify the TTL actually parses,
        # clean markdown fences, and fall back instead of breaking the canvas.
        ttl = clean_ttl(ttl)
        if ttl_parses(ttl):
            logger.info("[synthesize] TTL parses cleanly")
        else:
            logger.warning("[synthesize] LLM TTL does not parse — requesting one-shot repair")
            repaired = repair_ttl(ttl, user_id)
            if repaired and ttl_parses(repaired):
                ttl = repaired
                note = _note(note, "LLM TTL repaired and validated.")
                logger.info("[synthesize] repair succeeded")
            else:
                ttl = CANONICAL_BUDGET_TTL
                note = _note(note, "LLM TTL unparseable — falling back to canonical benchmark TTL.")
                logger.warning("[synthesize] repair failed → canonical benchmark fallback")

    # Invariant enforcement: I–V are checked on whatever document survived the
    # steps above, and the verdicts are recorded rather than acted on. A graph
    # that violates them still renders; the note is where a reader finds out.
    report = verify_invariants(ttl)
    logger.info("[synthesize] %s", summarize(report))
    if report.get("failed"):
        note = _note(note, f"Invariant violations: {', '.join(report['failed'])}.")

    html_doc = build_embedded_graph_html(ttl)
    logger.info("[synthesize] done — ttl=%d chars, html=%d chars", len(ttl), len(html_doc))
    return ttl, html_doc, note
