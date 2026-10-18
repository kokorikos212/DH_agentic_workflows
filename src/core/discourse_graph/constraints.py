"""Deterministic post-extraction enforcement of genre constraints.

The prompt tells the model what a genre permits; this module makes the
promise true. It parses the returned Turtle, rewrites or removes only the
triples the genre forbids, binds isolated nodes to the root Issue, and
returns a note for every change. It never invents a node and never raises on
an unparseable document — the caller has already validated the Turtle.

Rules (see ``docs/superpowers/specs/2026-10-18-genre-adaptive-extraction-design.md``):

* resolution — rebuttals become ``aif:supports``; self-loops are dropped;
  ``schema:Person`` and ``ex:SpeechAct`` nodes are removed.
* statement — ungrounded Positions (no ``ibis:respondsTo`` and no positive
  relational edge) are removed as synthetic counter-claims; all remaining
  rebuttals are dropped; only the speaker asserting the most surviving
  Positions is kept.
* deliberation — no structural rewriting.
* every genre — isolated URI nodes bind to the first root ``ibis:Issue``.
"""

from __future__ import annotations

from typing import List, Tuple

from rdflib import Graph, RDF, URIRef

from .ontology import (
    AIF,
    EX,
    IBIS,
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
    for position in ungrounded:
        _remove_node(graph, position)
    if ungrounded:
        notes.append(
            "Post-processing (statement): removed "
            f"{len(ungrounded)} ungrounded Position(s) as synthetic "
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


def enforce_genre_constraints(ttl: str,
                              genre: DiscourseGenre) -> Tuple[str, List[str]]:
    """Return ``(rewritten_ttl, notes)``. Notes are empty when nothing changed."""
    graph = Graph()
    try:
        graph.parse(data=ttl, format="turtle")
    except Exception:
        return ttl, []

    notes: List[str] = []
    if genre is DiscourseGenre.SINGLE_INSTITUTIONAL_RESOLUTION:
        notes.extend(_resolution_rules(graph))
    elif genre is DiscourseGenre.SINGLE_POSITION_STATEMENT:
        notes.extend(_statement_rules(graph))

    notes.extend(bind_isolated_nodes(graph))
    if not notes or not list(graph):
        return ttl, notes
    bind_prefixes(graph)
    return graph.serialize(format="turtle"), notes
