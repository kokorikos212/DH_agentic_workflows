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
from typing import Dict, Tuple

from .constraints import enforce_genre_constraints
from .invariants import summarize, verify_invariants
from .ontology import (  # noqa: F401 — PREFIXES is used by _NAMESPACE_BLOCK
    ASSERTION_PREDICATES,
    CONCEPT_CLASS,
    DURATION_SECONDS,
    EVIDENCE_PREDICATES,
    JUSTIFICATION_WEIGHT,
    PREFIXES,
    REBUTTAL_PREDICATES,
    RESPONSE_PREDICATES,
    SPEAKER_PREDICATE,
    SPEECH_ACT_CLASS,
    abbreviate,
)
from .repair import clean_ttl, repair_ttl, ttl_parses
from .triage import DiscourseGenre, coerce_genre, detect_discourse_genre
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

#: The vocabulary block, generated from :data:`~.ontology.PREFIXES` rather than
#: typed out. The extraction model is the one component of this system that
#: cannot read the code, so the prompt has to *state* the namespaces — and a
#: hand-written copy is a second source of truth that drifts. It already did: a
#: live synthesis run emitted ``@prefix aif:
#: <https://www.arg.dundee.ac.uk/aif#>`` and typed 20 claim nodes with it,
#: because the prompt named no namespaces at all and the model fell back on the
#: AIF URI that dominates its training data.
_NAMESPACE_BLOCK = "\n".join(
    f"  @prefix {prefix}: <{namespace}> ."
    for prefix, namespace in PREFIXES.items()
)

#: The property block, generated from the metric vocabulary for the same reason
#: as the namespace block above. Every one of these is read by a preset, and a
#: prompt that stops naming one does not break loudly — the metric reports zero
#: rows over a graph that simply never used the predicate.
_PREDICATE_LINES = (
    (ASSERTION_PREDICATES[0], "Person -> the Position it puts forward"),
    (RESPONSE_PREDICATES[0], "Position -> the Issue it answers"),
    (REBUTTAL_PREDICATES[0], "Position -> the Position it attacks, directed"),
    (JUSTIFICATION_WEIGHT, "xsd:float in [0,1] on every Position and Evidence"),
    (SPEECH_ACT_CLASS, "one utterance by one speaker (xsd:float seconds via "
                       f"{abbreviate(DURATION_SECONDS)})"),
    (SPEAKER_PREDICATE, "ex:SpeechAct -> the schema:Person who spoke"),
    (EVIDENCE_PREDICATES[0], "Position -> the Evidence node supporting it"),
    (CONCEPT_CLASS, "a topic, linked with skos:related so it has neighbours"),
)

_PREDICATE_BLOCK = "\n".join(
    f"  {abbreviate(iri):22s} {description}"
    for iri, description in _PREDICATE_LINES
)

#: Namespace rules shared by every genre profile. They are load-bearing: the
#: SPARQL presets, the canvas and the analytics match on these IRIs, so a
#: drifted spelling is a different node.
_NAMESPACE_RULES = (
    "Use exactly these namespace declarations. They are load-bearing: the\n"
    "SPARQL presets, the canvas and the analytics all match on them, so any\n"
    "other spelling of the same vocabulary is a different node.\n"
    f"{_NAMESPACE_BLOCK}\n"
    "\n"
    "In particular aif: is <http://www.arg.tech/aif#>, never the\n"
    "arg.dundee.ac.uk host, and schema: is https, never http.\n"
)

#: Invariants and the output envelope, shared by every profile.
_COMMON_FOOTER = (
    "\n"
    "Evidence grounding, for every profile:\n"
    "  - An ex:Evidence node is valid only when the corpus explicitly cites a\n"
    "    study, audit, metric or document. Attach the verbatim reference with\n"
    "    nif:anchorOf. If nothing is cited, emit no ex:Evidence node; a\n"
    "    standalone Position is completely valid.\n"
    "  - Never invent audits, surveys, dossiers or figures to satisfy a schema\n"
    "    path. A placeholder ex:Evidence shell with no verbatim anchor is a\n"
    "    hallucination: omit it and leave the Position supported by its text\n"
    "    premise alone.\n"
    "  - Never invent a speaker, officer or organization the corpus does not\n"
    "    name.\n"
    "  - Direction: evidence supports the claim, never the reverse. Emit\n"
    "    ex:Evidence aif:supports ex:Position and ex:Position\n"
    "    schema:isBasedOn ex:Evidence. NEVER emit ex:Position aif:supports\n"
    "    ex:Evidence; a Position never supports its own evidence.\n"
    "\n"
    "Invariants, all of which must hold:\n"
    "  I.   Every node is reachable from every other — one connected\n"
    "       component, no orphans.\n"
    "  II.  No phatic noise (greetings, thanks, filler) as nodes.\n"
    "  III. Rebuttals are directed: ibis:rebuts/aif:conflicts point from the\n"
    "       disagreeing position to the one it attacks, never both ways.\n"
    "  IV.  rdfs:label is 3-7 words on every node; a 3-word floor applies to\n"
    "       ibis:Issue and ibis:Position only. aif:claimText holds the\n"
    "       verbatim wording, unsummarized.\n"
    "  V.   Every IRI lives in a namespace above, with a non-empty local name\n"
    "       and no whitespace in it.\n"
    "\n"
    "Return a JSON object whose 'ttl' field holds the Turtle RDF document."
)

#: The multi-speaker deliberation profile — the historical default, extended
#: with the explicit-agreement rule the inversion benchmark exposed.
_DELIBERATION_BODY = (
    "\n"
    "Type every node with the classes below. Do not invent local classes\n"
    "such as ex:Argument — an argument IS an ibis:Position, and a node typed\n"
    "any other way is invisible to the conflict metrics and the canvas.\n"
    "  ibis:Issue           the question under deliberation\n"
    "  ibis:Position        a claim or argument (also type it aif:I-node)\n"
    "  skos:Concept         a topic a claim is about\n"
    "  schema:Person        a speaker\n"
    "  ex:Evidence          a document, audit or datum a claim rests on\n"
    "  ex:SpeechAct         one utterance by one speaker — also type it\n"
    "                       prov:Activity, the superclass the analytics read\n"
    "\n"
    "Link the graph with these properties. Every one is read by a metric, so a\n"
    "graph that omits one does not fail loudly — the metric reports zero:\n"
    f"{_PREDICATE_BLOCK}\n"
    "\n"
    "Requirements the metrics above depend on:\n"
    "  - Reify the speech, do not just attribute the claim. Every utterance\n"
    "    becomes its own ex:SpeechAct node with a schema:speaker and an\n"
    "    ex:durationSeconds, because floor time is measured per turn, not\n"
    "    per speaker.\n"
    "  - Every schema:Person MUST carry ibis:asserts to the Position they put\n"
    "    forward; a speaker node with no assertion edge is invisible to the\n"
    "    reciprocity metric.\n"
    "  - Every schema:Person gets at least one ex:SpeechAct and every\n"
    "    ibis:Position is asserted by exactly one speaker.\n"
    "  - Every reified ex:SpeechAct carries schema:speaker, ibis:asserts and\n"
    "    ex:durationSeconds: the floor-time query joins all three.\n"
    "  - Weigh every Position and every Evidence with an\n"
    "    ex:justificationWeight as an xsd:float between 0 and 1. A claim\n"
    "    without a weight scores zero rather than being dropped.\n"
    "  - Bind evidence with schema:isBasedOn from the Position to the\n"
    "    supporting ex:Evidence node. Evidence carries its own weight.\n"
    "  - Every ibis:Position is anchored to at least one reified ex:SpeechAct\n"
    "    whose schema:speaker uttered it; a Position no turn asserts is a\n"
    "    hallucination.\n"
    "  - Link every Position to the Issue it answers with ibis:respondsTo;\n"
    "    an unlinked Position is invisible to node divergence.\n"
    "  - Link claims to their skos:Concept topics with skos:related so the\n"
    "    concept has neighbours; an unlinked concept has zero centrality.\n"
    "\n"
    "TURN COMPLETENESS: The text contains multiple speaking turns. You MUST\n"
    "extract every speaker and their respective claims, including the final\n"
    "turn. Do not stop after the first turn, and never merge two speakers\n"
    "into one. A later turn that disagrees becomes ibis:rebuts or\n"
    "aif:conflicts between the two Positions; a later turn that agrees\n"
    "becomes ibis:endorses or aif:supports.\n"
    "\n"
    "EXPLICIT AGREEMENT: when a speaker says they agree, support, or endorse a\n"
    "position (for example \"συμφωνώ απόλυτα\" or \"I fully agree\"), reify that\n"
    "utterance as an ex:SpeechAct a prov:Activity with schema:speaker and\n"
    "ex:durationSeconds, then link it to the existing proposition with\n"
    "ibis:endorses or aif:supports. You MUST NOT generate a new competing\n"
    "ibis:Position that rebuts the agreed motion; agreement endorses the\n"
    "existing proposition, it never attacks it.\n"
    "\n"
    "PHATIC NOISE: administrative and departure chatter (\"let's vote so we\n"
    "can leave\", greetings, thanks) must not become a node.\n"
)

#: One collective actor, consensus, no turn-taking and no intra-document
#: opposition: the shape of a board resolution or joint statement.
_RESOLUTION_BODY = (
    "\n"
    "The document is issued by one collective actor and states a consensus.\n"
    "\n"
    "Allowed classes: schema:Organization, schema:Person (mentioned only),\n"
    "ibis:Issue, ibis:Position (also type it aif:I-node), skos:Concept,\n"
    "ex:Evidence.\n"
    "Allowed predicates: ibis:asserts, aif:supports, schema:isBasedOn,\n"
    "ibis:respondsTo, skos:related, schema:about, schema:mentions,\n"
    "nif:anchorOf.\n"
    "FORBIDDEN PREDICATES: ibis:rebuts, aif:conflicts\n"
    "FORBIDDEN CLASSES: ex:SpeechAct\n"
    "\n"
    "AUTHORING AGENCY: only the issuing schema:Organization carries\n"
    "ibis:asserts. A schema:Person named in the text is a mentioned third\n"
    "party (patient, target or officer), never the author: link it with\n"
    "schema:about or schema:mentions, never with ibis:asserts. The\n"
    "grammatical subject of an incident is not its speaker.\n"
    "\n"
    "COLLECTIVE AGENT: the issuing body acts as one schema:Organization. Bind\n"
    "every ibis:Position to it with ibis:asserts (ex:Org ibis:asserts\n"
    "ex:Position). Do not invent individual officers such as a President,\n"
    "Secretary or Member unless the corpus names that person; a fabricated\n"
    "office-holder is a hallucination. A spokesperson, press office or\n"
    "unnamed representative is not a schema:Person: this covers a\n"
    "press release with no named signatory, where the authoring body is the\n"
    "only speaker. Type that body as schema:Organization and attach it with\n"
    "ibis:asserts.\n"
    "\n"
    "All internal propositions issued by the same organization MUST connect\n"
    "with aif:supports or schema:isBasedOn. There is no speaker turn-taking\n"
    "and no intra-document opposition in this genre.\n"
    "Type the issuing body as schema:Organization and attach it to the Issue\n"
    "with schema:about or ibis:respondsTo. Every Position links to its Issue\n"
    "with ibis:respondsTo. Weigh every Position and Evidence with an\n"
    "ex:justificationWeight as an xsd:float between 0 and 1.\n"
)

#: One spokesperson, one position, no invented critic.
_STATEMENT_BODY = (
    "\n"
    "The document has one spokesperson and one position.\n"
    "\n"
    "Allowed classes: schema:Person, schema:Organization, ibis:Issue,\n"
    "ibis:Position (also type it aif:I-node), skos:Concept, ex:Evidence.\n"
    "Allowed predicates: ibis:asserts, ibis:respondsTo, aif:supports,\n"
    "schema:isBasedOn, skos:related, schema:about, nif:anchorOf.\n"
    "FORBIDDEN PREDICATES: ibis:rebuts, aif:conflicts\n"
    "\n"
    "SYNTHETIC OPPOSITION: do not invent a counter-claim, critic or opposing\n"
    "position to force a debate graph. Emit exactly single schema:Person and\n"
    "single ibis:Position unless the text itself contains a supporting\n"
    "sub-claim, in which case connect it with aif:supports.\n"
    "COLLECTIVE AUTHOR: if the text is a press release, or is signed by an\n"
    "organization or an unnamed spokesperson rather than a named individual,\n"
    "type the author as schema:Organization and link it to the Position with\n"
    "ibis:asserts. Do not invent a schema:Person for a spokesperson the text\n"
    "does not name.\n"
    "Every Position links to the Issue with ibis:respondsTo, and the speaker\n"
    "is linked to the Position with ibis:asserts. Weigh every Position and\n"
    "Evidence with an ex:justificationWeight as an xsd:float between 0 and 1.\n"
)

#: Genre → prompt. The namespace rules and the invariant/envelope footer are
#: shared; only the middle of each profile differs.
SYSTEM_PROMPTS: Dict[DiscourseGenre, str] = {
    DiscourseGenre.MULTI_SPEAKER_DELIBERATION: (
        "Extract the deliberation into an IBIS/AIF/SKOS knowledge graph.\n"
        + _NAMESPACE_RULES + _DELIBERATION_BODY + _COMMON_FOOTER
    ),
    DiscourseGenre.SINGLE_INSTITUTIONAL_RESOLUTION: (
        "Extract the institutional resolution into an IBIS/AIF/SKOS "
        "knowledge graph.\n"
        + _NAMESPACE_RULES + _RESOLUTION_BODY + _COMMON_FOOTER
    ),
    DiscourseGenre.SINGLE_POSITION_STATEMENT: (
        "Extract the single-source position statement into an IBIS/AIF/SKOS "
        "graph.\n"
        + _NAMESPACE_RULES + _STATEMENT_BODY + _COMMON_FOOTER
    ),
}

#: The default profile. Existing prompt-contract tests and the unparameterized
#: synthesis path keep using this exact document.
SYSTEM_PROMPT = SYSTEM_PROMPTS[DiscourseGenre.MULTI_SPEAKER_DELIBERATION]


def system_prompt_for(genre: DiscourseGenre) -> str:
    """Return the prompt profile for ``genre`` (deliberation if unknown)."""
    return SYSTEM_PROMPTS.get(genre, SYSTEM_PROMPT)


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
    from ..sandbox_files import newest_sandbox_file

    found = newest_sandbox_file(user_id, project_id, "*.ttl")
    if found is None:
        return "", ""
    return found[1], "Loaded graph persisted by the pipeline writer tool."


def build_discourse_graph(text: str, user_id: str,
                          project_id: str,
                          genre: DiscourseGenre | str | None = None
                          ) -> Tuple[str, str, str]:
    """Turn a corpus into ``(turtle, embedded_html, note)``.

    The return shape is what ``routers/discourse.py`` unpacks directly into
    the ``/api/synthesize_graph`` response, so ``turtle`` is always a valid,
    parseable document — the fallback guarantees it — and ``note`` always says
    how it was obtained. ``genre`` selects the extraction profile and the
    deterministic post-processing rules; when omitted it is detected from the
    corpus by :func:`~.triage.detect_discourse_genre`.
    """
    from src.pipeline import run_pipeline  # Digital_Humanities

    if not text.strip():
        return "", "", "Error: empty corpus."

    resolved_genre = coerce_genre(genre) or detect_discourse_genre(text)
    logger.info("[synthesize] genre=%s", resolved_genre.value)

    ttl, note = "", ""
    used_fallback = False
    logger.info("[synthesize] corpus=%d chars user=%s project=%s — running agentic "
                "pipeline (max 12 iterations)", len(text), user_id, project_id)

    try:
        started = time.monotonic()
        result = run_pipeline(
            user_prompt=text,
            system_prompt=system_prompt_for(resolved_genre),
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
        used_fallback = True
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
                used_fallback = True
                note = _note(note, "LLM TTL unparseable — falling back to canonical benchmark TTL.")
                logger.warning("[synthesize] repair failed → canonical benchmark fallback")

    # The canonical benchmark is a fixed debate document. Rewriting it under a
    # resolution profile would misrepresent both the fallback and the genre.
    if not used_fallback:
        ttl, post_notes = enforce_genre_constraints(
            ttl, resolved_genre, source_text=text)
        for post_note in post_notes:
            note = _note(note, post_note)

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
