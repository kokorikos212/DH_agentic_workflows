"""Deterministic post-extraction enforcement of genre constraints.

The prompt tells the model what a genre permits; this module makes the
promise true. It parses the returned Turtle, rewrites or removes only the
triples the genre forbids, binds isolated nodes to the root Issue, and
returns a note for every change. It never invents a node and never raises on
an unparseable document — the caller has already validated the Turtle.

Rules (see ``docs/superpowers/specs/2026-10-18-genre-adaptive-extraction-design.md``):

* resolution — rebuttals become ``aif:supports``; self-loops are dropped;
  ``schema:Person`` and ``ex:SpeechAct`` nodes are removed; the remaining
  collective ``schema:Organization`` is made to ``ibis:asserts`` every
  Position so no claim is left unattributed.
* statement — ungrounded Positions (no ``ibis:respondsTo`` and no positive
  relational edge) are removed as synthetic counter-claims, except that a
  document whose only Position is ungrounded keeps it (that is the real
  claim, not an invented critic); all remaining rebuttals are dropped; only
  the speaker asserting the most surviving Positions is kept.
* deliberation — no structural rewriting, but a rebuttal contradicted by
  the same subject's ``ibis:endorses``/``aif:supports`` edge is dropped.
* every genre — a Position without ``ibis:respondsTo`` is anchored to the
  root ``ibis:Issue``; isolated URI nodes bind the same way; and when the
  caller supplies the corpus, ``ex:Evidence`` nodes whose ``nif:anchorOf``
  is not a verbatim substring of it are pruned.
"""

from __future__ import annotations

import unicodedata
from typing import List, Tuple

from rdflib import Graph, RDF, URIRef

from .ontology import (
    AIF,
    EVIDENCE_CLASS,
    EVIDENCE_GROUNDING_PREDICATE,
    EX,
    IBIS,
    ORGANIZATION_CLASS,
    POSITIVE_RELATIONAL_PREDICATES,
    REBUTTAL_PREDICATES,
    SCHEMA,
    bind_prefixes,
)
from .triage import DiscourseGenre


def _position_nodes(graph: Graph) -> set:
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


def _remove_node(graph: Graph, node: URIRef) -> None:
    """Remove a node and every triple it takes part in."""
    incident = list(graph.triples((node, None, None)))
    incident += list(graph.triples((None, None, node)))
    for triple in incident:
        graph.remove(triple)


def _normalize_for_grounding(text: str) -> str:
    """Case-, accent- and whitespace-insensitive form for substring checks."""
    decomposed = unicodedata.normalize("NFD", text.casefold())
    stripped = "".join(ch for ch in decomposed
                       if not unicodedata.combining(ch))
    return " ".join(stripped.split())


def _prune_ungrounded_evidence(graph: Graph,
                               source_text: str) -> List[str]:
    """Drop ``ex:Evidence`` whose anchor is not quoted by the corpus.

    An evidence node is grounded only by a ``nif:anchorOf`` string that
    appears verbatim (modulo case, accents and whitespace) in the source.
    Empty shells and invented audits fail that test by construction. Without
    a corpus there is nothing to check against, so nothing is removed.
    """
    normalized_source = _normalize_for_grounding(source_text)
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
            and _normalize_for_grounding(anchor) in normalized_source
            for anchor in anchors
        )
        if not grounded:
            _remove_node(graph, node)
            removed += 1
    if not removed:
        return []
    return ["Post-processing: removed "
            f"{removed} ex:Evidence node(s) with no verbatim anchor in the "
            "corpus."]


def _drop_contradicted_rebuttals(graph: Graph) -> List[str]:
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


def _resolution_rules(graph: Graph) -> List[str]:
    """Turn intra-document opposition into support; drop turn-taking."""
    notes: List[str] = []
    rewritten = dropped = 0
    for predicate in REBUTTAL_PREDICATES:
        for subject, _predicate, obj in list(graph.triples((None, predicate, None))):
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

    persons = sorted(set(graph.subjects(RDF.type, SCHEMA.Person)), key=str)
    speech_acts = sorted(set(graph.subjects(RDF.type, EX.SpeechAct)), key=str)
    for node in persons + speech_acts:
        _remove_node(graph, node)
    if persons or speech_acts:
        notes.append(
            "Post-processing (resolution): removed "
            f"{len(persons)} schema:Person and {len(speech_acts)} "
            "ex:SpeechAct node(s).")

    # With the officers gone the claims would float unattributed. The
    # issuing body is the only legitimate speaker this genre has.
    organizations = sorted(
        set(graph.subjects(RDF.type, ORGANIZATION_CLASS)), key=str)
    positions = sorted(_position_nodes(graph), key=str)
    if organizations and positions:
        issuer = organizations[0]
        unattributed = [
            position for position in positions
            if not list(graph.triples((None, IBIS.asserts, position)))
        ]
        for position in unattributed:
            graph.add((issuer, IBIS.asserts, position))
        if unattributed:
            notes.append(
                "Post-processing (resolution): the organization asserts "
                f"{len(unattributed)} Position(s) left without a speaker.")
    return notes


def _is_grounded(graph: Graph, position: URIRef) -> bool:
    """A Position is grounded by responsiveness or a positive relation."""
    if list(graph.triples((position, IBIS.respondsTo, None))):
        return True
    for predicate in POSITIVE_RELATIONAL_PREDICATES:
        if (list(graph.triples((position, predicate, None)))
                or list(graph.triples((None, predicate, position)))):
            return True
    return False


def _statement_rules(graph: Graph) -> List[str]:
    """Prune synthetic opposition and collapse to one speaker."""
    notes: List[str] = []

    ungrounded = sorted(
        (position for position in _position_nodes(graph)
         if not _is_grounded(graph, position)),
        key=str,
    )
    positions = _position_nodes(graph)
    kept: set = set()
    if ungrounded and len(ungrounded) == len(positions):
        # Nothing is grounded, so this is not the invented-critic shape:
        # the document's only Position is the speaker's real claim. Keep
        # the best attested one and let the binding pass anchor it.
        def rank(position: URIRef):
            asserted = sum(1 for _ in graph.subjects(IBIS.asserts, position))
            weight = next(graph.objects(position, EX.justificationWeight), None)
            try:
                numeric = float(weight)
            except (TypeError, ValueError):
                numeric = 0.0
            return (asserted, numeric, str(position))

        kept = {max(ungrounded, key=rank)}
    removed = [position for position in ungrounded if position not in kept]
    for position in removed:
        _remove_node(graph, position)
    if removed:
        notes.append(
            "Post-processing (statement): removed "
            f"{len(removed)} ungrounded Position(s) as synthetic "
            "counter-claims.")

    rebuttals = 0
    for predicate in REBUTTAL_PREDICATES:
        for subject, _predicate, obj in list(graph.triples((None, predicate, None))):
            graph.remove((subject, predicate, obj))
            rebuttals += 1
    if rebuttals:
        notes.append(
            "Post-processing (statement): dropped "
            f"{rebuttals} rebuttal edge(s).")

    persons = sorted(set(graph.subjects(RDF.type, SCHEMA.Person)), key=str)
    if len(persons) > 1:
        positions = _position_nodes(graph)

        def asserted(person: URIRef) -> int:
            return sum(1 for obj in graph.objects(person, IBIS.asserts)
                       if obj in positions)

        ranked = sorted(persons, key=lambda person: (-asserted(person), str(person)))
        for person in ranked[1:]:
            _remove_node(graph, person)
        notes.append(
            "Post-processing (statement): removed "
            f"{len(ranked) - 1} extra schema:Person node(s).")
    return notes


def bind_isolated_nodes(graph: Graph) -> List[str]:
    """Attach every isolated node to the first root ``ibis:Issue``.

    A Position gets ``ibis:respondsTo``; any other node is attached from the
    root with ``schema:about``. No root means no binding — the graph is never
    given an invented Issue. Returns one note when anything changed.
    """
    roots = sorted(
        (node for node in graph.subjects(RDF.type, IBIS.Issue)
         if isinstance(node, URIRef)),
        key=str,
    )
    linked = set()
    for subject, predicate, obj in graph:
        if predicate == RDF.type:
            continue
        if isinstance(subject, URIRef) and isinstance(obj, URIRef):
            linked.add(subject)
            linked.add(obj)

    nodes = {subject for subject in graph.subjects()
             if isinstance(subject, URIRef)}
    candidates = sorted(
        (node for node in nodes if node not in roots and node not in linked),
        key=str,
    )

    if not roots:
        if not candidates:
            return []
        return ["Post-processing: no root ibis:Issue; isolation binding "
                "skipped."]

    root = roots[0]
    positions = _position_nodes(graph)
    bound = 0
    for node in candidates:
        if node in roots or IBIS.Issue in set(graph.objects(node, RDF.type)):
            continue
        if node in positions:
            graph.add((node, IBIS.respondsTo, root))
        else:
            graph.add((root, SCHEMA.about, node))
        bound += 1
    if not bound:
        return []
    return [f"Post-processing: bound {bound} isolated node(s) to the root "
            "issue."]


def bind_unresponsive_positions(graph: Graph) -> List[str]:
    """Give every Position an ``ibis:respondsTo`` edge to the root Issue.

    A Position may be well connected to other claims and still never answer
    the document's question — Invariant I does not catch that, but node
    divergence cannot see the claim. The binding is deterministic: the
    first root Issue in IRI order. No root means no edge is invented.
    """
    roots = sorted(
        (node for node in graph.subjects(RDF.type, IBIS.Issue)
         if isinstance(node, URIRef)),
        key=str,
    )
    if not roots:
        return []
    root = roots[0]
    bound = 0
    for position in sorted(_position_nodes(graph), key=str):
        if not list(graph.triples((position, IBIS.respondsTo, None))):
            graph.add((position, IBIS.respondsTo, root))
            bound += 1
    if not bound:
        return []
    return [f"Post-processing: attached {bound} unresponsive Position(s) "
            "to the root issue."]


def enforce_genre_constraints(
        ttl: str,
        genre: DiscourseGenre,
        source_text: str = "") -> Tuple[str, List[str]]:
    """Return ``(rewritten_ttl, notes)``. Notes are empty when nothing changed."""
    graph = Graph()
    try:
        graph.parse(data=ttl, format="turtle")
    except Exception:
        return ttl, []

    notes: List[str] = []
    # Evidence grounding runs first: a fabricated audit is not evidence a
    # later rule should spend effort preserving.
    if source_text:
        notes.extend(_prune_ungrounded_evidence(graph, source_text))
    notes.extend(_drop_contradicted_rebuttals(graph))
    if genre is DiscourseGenre.SINGLE_INSTITUTIONAL_RESOLUTION:
        notes.extend(_resolution_rules(graph))
    elif genre is DiscourseGenre.SINGLE_POSITION_STATEMENT:
        notes.extend(_statement_rules(graph))

    notes.extend(bind_unresponsive_positions(graph))
    notes.extend(bind_isolated_nodes(graph))
    if not notes or not list(graph):
        return ttl, notes
    bind_prefixes(graph)
    return graph.serialize(format="turtle"), notes
