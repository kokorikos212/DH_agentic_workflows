"""Turtle cleanup, syntax repair and post-extraction graph sanitization.

Two layers, in the order the pipeline uses them:

Syntax repair for LLM-authored RDF — three escalating steps:

1. :func:`clean_ttl` — strip the markdown fences and prose an LLM wraps
   around its Turtle. Pure string work, no parsing, cannot fail.
2. :func:`ttl_parses` — the gate. Ask rdflib whether the result is valid
   Turtle. Everything downstream depends on this returning ``True``.
3. :func:`repair_ttl` — one **paid** LLM round-trip asking the model to fix
   its own syntax. Only worth spending when step 2 said no; returns ``""``
   rather than raising, so the caller falls back to the canonical benchmark
   graph instead of failing the request.

The ordering is the point: cleaning is free, validation is cheap and local,
and repair costs money. :func:`~talos_src.core.discourse_graph.builder.build_discourse_graph`
calls them in exactly that sequence.

Structural sanitization for the parsed graph — the third stage of the
triage -> extraction -> sanitization pipeline, run by
:func:`~talos_src.core.discourse_graph.constraints.enforce_genre_constraints`:

* evidence supports the Position that cites it — an inverted
  ``ex:Position aif:supports ex:Evidence`` edge is flipped and the Position
  gains ``schema:isBasedOn``;
* ``ex:Evidence`` without a verbatim ``nif:anchorOf`` span in the corpus is
  removed, so a phantom audit cannot survive;
* a single-source document cannot oppose itself: resolution rebuttals become
  ``aif:supports`` and statement rebuttals are dropped, while deliberation
  keeps its genuine conflicts;
* a rebuttal contradicted by the same subject's endorsement is dropped.

Every sanitizer rewrites triples only; none invents a node and none raises
on a graph the caller already parsed.
"""

from __future__ import annotations

import json
import logging
import re
import unicodedata
from typing import List

from rdflib import Graph, RDF, URIRef

from .ontology import (
    AIF,
    EVIDENCE_CLASS,
    EVIDENCE_GROUNDING_PREDICATE,
    IBIS,
    REBUTTAL_PREDICATES,
    SCHEMA,
)
from .triage import DiscourseGenre

logger = logging.getLogger("talos.core.discourse_graph.repair")


def clean_ttl(ttl_text: str) -> str:
    """Strip markdown code fences and surrounding whitespace from Turtle.

    Models trained on chat data habitually answer with ```` ```turtle ````
    fences. rdflib rejects the fence as syntax, so this runs before every
    parse — it is the cheapest possible fix and the most common one needed.
    """
    text = ttl_text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text


def ttl_parses(ttl_text: str) -> bool:
    """True when the cleaned text is valid Turtle.

    The single gate between an LLM response and the canvas: an unparseable
    document would raise inside rdflib during visualization, so it is
    rejected here and replaced by the canonical benchmark graph.
    """
    import rdflib

    try:
        graph = rdflib.Graph()
        graph.parse(data=clean_ttl(ttl_text), format="turtle")
        return True
    except Exception:
        return False


def repair_ttl(ttl_text: str, user_id: str) -> str:
    """One-shot LLM repair pass. Returns the corrected Turtle, or ``""``.

    Sends the broken document back to the model with a repair-only system
    prompt and asks for a JSON object holding a single ``ttl`` string. The
    document is truncated to 6000 characters — a graph that does not fit is
    outside what a repair pass can meaningfully fix anyway.

    Never raises. Every failure mode (no key, network error, malformed JSON,
    a model that answers with prose) collapses to ``""`` so the caller's
    fallback path is a single branch.
    """
    from src.llm import build_chat_client, resolve_llm_target  # DH

    try:
        target = resolve_llm_target(user_id)
        if not target.configured:
            logger.info("[repair] no %s for user=%s — skipping repair",
                        target.key_label, user_id)
            return ""
        client = build_chat_client(target)
        response = client.chat.completions.create(
            model=target.model,
            messages=[
                {"role": "system",
                 "content": "You repair Turtle RDF documents. Return a JSON "
                            "object with a single 'ttl' string field holding "
                            "the corrected, strictly valid Turtle. No markdown "
                            "fences, no commentary."},
                {"role": "user", "content": ttl_text[:6000]},
            ],
            response_format={"type": "json_object"},
            # Structured JSON repair stays deterministic and fast.
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        content = response.choices[0].message.content or ""
        parsed = json.loads(content)
        candidate = parsed.get("ttl") if isinstance(parsed, dict) else ""
        return clean_ttl(candidate) if isinstance(candidate, str) else ""
    except Exception as exc:
        logger.warning("[repair] repair pass failed: %s", exc)
        return ""


# ── Structural sanitization ────────────────────────────────────────────────


def position_nodes(graph: Graph) -> set:
    """Every node typed ``ibis:Position`` or ``aif:I-node``, never an Issue.

    Some generators dual-type the root Issue as an ``aif:I-node``. Treating
    it as a Position would let statement pruning delete the document's
    central question as an "ungrounded counter-claim", so the Issue typing
    wins, mirroring :func:`~.ontology.node_type`'s Issue-before-Position
    order.
    """
    candidates = (set(graph.subjects(RDF.type, IBIS.Position))
                  | set(graph.subjects(RDF.type, AIF["I-node"])))
    return candidates - set(graph.subjects(RDF.type, IBIS.Issue))


def remove_node(graph: Graph, node: URIRef) -> None:
    """Remove a node and every triple it takes part in."""
    incident = list(graph.triples((node, None, None)))
    incident += list(graph.triples((None, None, node)))
    for triple in incident:
        graph.remove(triple)


def normalize_for_grounding(text: str) -> str:
    """Case-, accent- and whitespace-insensitive form for substring checks."""
    decomposed = unicodedata.normalize("NFD", text.casefold())
    stripped = "".join(ch for ch in decomposed
                       if not unicodedata.combining(ch))
    return " ".join(stripped.split())


def prune_ungrounded_evidence(graph: Graph,
                              source_text: str) -> List[str]:
    """Drop ``ex:Evidence`` whose anchor is not quoted by the corpus.

    An evidence node is grounded only by a ``nif:anchorOf`` string that
    appears verbatim (modulo case, accents and whitespace) in the source.
    Empty shells and invented audits fail that test by construction. Without
    a corpus there is nothing to check against, so nothing is removed.
    """
    normalized_source = normalize_for_grounding(source_text)
    if not normalized_source:
        return []
    removed = 0
    evidence_nodes = sorted(
        set(graph.subjects(RDF.type, EVIDENCE_CLASS)), key=str)
    for node in evidence_nodes:
        anchors = [str(value) for value in
                   graph.objects(node, EVIDENCE_GROUNDING_PREDICATE)]
        grounded = any(
            anchor.strip()
            and normalize_for_grounding(anchor) in normalized_source
            for anchor in anchors
        )
        if not grounded:
            remove_node(graph, node)
            removed += 1
    if not removed:
        return []
    return ["Post-processing: removed "
            f"{removed} ex:Evidence node(s) with no verbatim anchor in the "
            "corpus."]


def repair_evidence_direction(graph: Graph) -> List[str]:
    """Make evidence ground the claim, never the other way round.

    A model occasionally emits ``ex:Position aif:supports ex:Evidence``.
    Support flows from a premise to the claim it grounds, so the edge is
    reversed and the grounding relation the metrics read
    (``schema:isBasedOn``) is added. Evidence that already supports a
    Position only gains the missing grounding edge. The rewrite is
    idempotent: a second pass finds nothing to change.
    """
    positions = position_nodes(graph)
    evidence = set(graph.subjects(RDF.type, EVIDENCE_CLASS))
    inverted = linked = 0
    for position in sorted(positions, key=str):
        for obj in list(graph.objects(position, AIF.supports)):
            if obj not in evidence:
                continue
            graph.remove((position, AIF.supports, obj))
            graph.add((obj, AIF.supports, position))
            inverted += 1
            if (position, SCHEMA.isBasedOn, obj) not in graph:
                graph.add((position, SCHEMA.isBasedOn, obj))
                linked += 1
    for node in sorted(evidence, key=str):
        for supported in list(graph.objects(node, AIF.supports)):
            if supported in positions and (
                    supported, SCHEMA.isBasedOn, node) not in graph:
                graph.add((supported, SCHEMA.isBasedOn, node))
                linked += 1
    notes = []
    if inverted:
        notes.append("Post-processing: inverted "
                     f"{inverted} support edge(s) so evidence grounds the "
                     "Position it is cited for.")
    if linked:
        notes.append("Post-processing: linked "
                     f"{linked} Position(s) to supporting evidence with "
                     "schema:isBasedOn.")
    return notes


def repair_is_based_on_hygiene(graph: Graph) -> List[str]:
    """Drop ``schema:isBasedOn`` edges outside Position -> Evidence.

    Models drift by emitting ``schema:isBasedOn`` from a Position to a
    ``skos:Concept`` or an ``ex:SpeechAct``, or between sub-claims.  The
    predicate is reserved for grounding a Position in an ``ex:Evidence``
    node; invalid edges are removed rather than left to inflate predicate
    counts and ``J_c`` justification joins.
    """
    positions = position_nodes(graph)
    evidence = set(graph.subjects(RDF.type, EVIDENCE_CLASS))
    removed = 0
    for subject, predicate, obj in list(
            graph.triples((None, SCHEMA.isBasedOn, None))):
        if subject in positions and obj in evidence:
            continue
        graph.remove((subject, predicate, obj))
        removed += 1
    if not removed:
        return []
    return ["Post-processing: removed "
            f"{removed} schema:isBasedOn edge(s) outside "
            "Position -> ex:Evidence."]


def repair_intra_source_rebuttals(graph: Graph,
                                  genre: DiscourseGenre) -> List[str]:
    """Neutralise opposition inside a document that cannot express it.

    A resolution is issued by one body, so internal rebuttals are really
    support; a statement has one spokesperson, so they are synthetic and
    dropped. Deliberation is genuinely multi-speaker and is left alone.
    """
    notes: List[str] = []
    if genre is DiscourseGenre.SINGLE_INSTITUTIONAL_RESOLUTION:
        rewritten = dropped = 0
        for predicate in REBUTTAL_PREDICATES:
            for subject, _predicate, obj in list(
                    graph.triples((None, predicate, None))):
                graph.remove((subject, predicate, obj))
                if subject == obj:
                    dropped += 1
                else:
                    graph.add((subject, AIF.supports, obj))
                    rewritten += 1
        if rewritten:
            notes.append(
                "Post-processing (resolution): rewrote "
                f"{rewritten} intra-document rebuttal(s) as aif:supports.")
        if dropped:
            notes.append(
                "Post-processing (resolution): dropped "
                f"{dropped} self-referential rebuttal(s).")
    elif genre is DiscourseGenre.SINGLE_POSITION_STATEMENT:
        dropped = 0
        for predicate in REBUTTAL_PREDICATES:
            for triple in list(graph.triples((None, predicate, None))):
                graph.remove(triple)
                dropped += 1
        if dropped:
            notes.append(
                "Post-processing (statement): dropped "
                f"{dropped} rebuttal edge(s).")
    return notes


def drop_contradicted_rebuttals(graph: Graph) -> List[str]:
    """A subject that endorses/supports a target cannot also rebut it."""
    dropped = 0
    for predicate in REBUTTAL_PREDICATES:
        for subject, _predicate, obj in list(
                graph.triples((None, predicate, None))):
            supported = any(
                (subject, support, obj) in graph
                for support in (IBIS.endorses, AIF.supports)
            )
            if supported:
                graph.remove((subject, predicate, obj))
                dropped += 1
    if not dropped:
        return []
    return ["Post-processing: dropped "
            f"{dropped} rebuttal edge(s) contradicted by an endorsement of "
            "the same target."]


def sanitize_graph(graph: Graph,
                   genre: DiscourseGenre,
                   source_text: str = "") -> List[str]:
    """Run every genre-independent and single-source repair, in order.

    Grounding runs first: a fabricated audit is not evidence a later rule
    should spend effort preserving. Direction is fixed before the
    contradiction check so a repaired support edge is not mistaken for a
    rebuttal. Returns one note per change.
    """
    notes: List[str] = []
    if source_text:
        notes.extend(prune_ungrounded_evidence(graph, source_text))
    notes.extend(repair_is_based_on_hygiene(graph))
    notes.extend(repair_evidence_direction(graph))
    notes.extend(repair_intra_source_rebuttals(graph, genre))
    notes.extend(drop_contradicted_rebuttals(graph))
    return notes
