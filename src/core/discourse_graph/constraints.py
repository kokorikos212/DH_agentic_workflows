"""Deterministic post-extraction enforcement of genre constraints.

The prompt tells the model what a genre permits; this module makes the
promise true. It parses the returned Turtle, rewrites or removes only the
triples the genre forbids, binds isolated nodes to the root Issue, and
returns a note for every change. It never invents a node and never raises on
an unparseable document — the caller has already validated the Turtle.

Rules (see ``docs/superpowers/specs/2026-10-18-genre-adaptive-extraction-design.md``):

* resolution — rebuttals become ``aif:supports``; self-loops are dropped;
  an unnamed collective speaker is retyped as the ``schema:Organization``
  that issued the document; remaining ``schema:Person`` and ``ex:SpeechAct``
  nodes are removed; the collective ``schema:Organization`` is made to
  ``ibis:asserts`` every Position so no claim is left unattributed.
* statement — an unnamed collective speaker is retyped as its
  ``schema:Organization``; ungrounded Positions (no ``ibis:respondsTo`` and
  no positive relational edge) are removed as synthetic counter-claims,
  except that a document whose only Position is ungrounded keeps it (that is
  the real claim, not an invented critic); all remaining rebuttals are
  dropped; only the speaker asserting the most surviving Positions is kept.
* deliberation — no structural rewriting, but a rebuttal contradicted by
  the same subject's ``ibis:endorses``/``aif:supports`` edge is dropped, and
  every extracted speaker is reified as an ``ex:SpeechAct`` turn carrying
  ``schema:speaker``, ``ibis:asserts`` and an estimated
  ``ex:durationSeconds`` so floor-time analytics do not fall back.
* every genre — speakers are bound to their Positions with ``ibis:asserts``
  (from a SpeechAct or a name match) and never to the Issue with
  ``schema:about``; a Position without ``ibis:respondsTo`` is anchored to the
  root ``ibis:Issue``; isolated URI nodes bind the same way; and when the
  caller supplies the corpus, ``ex:Evidence`` nodes whose ``nif:anchorOf``
  is not a verbatim substring of it are pruned; support always flows from
  evidence to the Position it grounds, so an inverted edge is rewritten.
"""

from __future__ import annotations

import re
import unicodedata
from typing import List, Tuple

from rdflib import Graph, Literal, RDF, URIRef
from rdflib.namespace import RDFS, XSD

from .ontology import (
    AIF,
    DURATION_SECONDS,
    EVIDENCE_CLASS,
    EVIDENCE_GROUNDING_PREDICATE,
    EX,
    IBIS,
    ORGANIZATION_CLASS,
    POSITIVE_RELATIONAL_PREDICATES,
    PROV,
    REBUTTAL_PREDICATES,
    SCHEMA,
    SPEAKER_PREDICATE,
    SPEECH_ACT_CLASS,
    bind_prefixes,
)
from .triage import DiscourseGenre, parse_speaking_turns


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


def _fix_evidence_direction(graph: Graph) -> List[str]:
    """Make evidence ground the claim, never the other way round.

    A model occasionally emits ``ex:Position aif:supports ex:Evidence``.
    Support flows from a premise to the claim it grounds, so the edge is
    reversed and the grounding relation the metrics read
    (``schema:isBasedOn``) is added. Evidence that already supports a
    Position only gains the missing grounding edge. The rewrite is
    idempotent: a second pass finds nothing to change.
    """
    positions = _position_nodes(graph)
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


# ── Speaker attribution and floor time ─────────────────────────────────────

#: Tokens that name a node's role rather than a person, removed before two
#: nodes are compared by name.
_GENERIC_NAME_TOKENS = frozenset({
    "person", "speaker", "rep", "representative", "mr", "mrs", "ms", "dr",
    "pos", "position", "claim", "argument", "turn", "utterance",
})

#: ``PersonKostas`` and ``PosKostasMeals`` are written without separators;
#: split them into words before tokenizing.
_CAMEL_BOUNDARY_RE = re.compile(r"(?<=[a-z])(?=[A-Z])")

#: Ordinary speaking rate used when the corpus supplies no timing. Gini is
#: scale-free, so only relative turn lengths matter to the metric.
_WORDS_PER_SECOND = 2.5
_MIN_TURN_SECONDS = 1.0


def _name_tokens(value: str) -> set:
    """Accent-insensitive name tokens, with role words removed."""
    decomposed = unicodedata.normalize("NFD", value.casefold())
    stripped = "".join(ch for ch in decomposed
                       if not unicodedata.combining(ch))
    return {
        token for token in re.findall(r"\w+", stripped)
        if len(token) > 1 and token not in _GENERIC_NAME_TOKENS
    }


def _node_name_tokens(graph: Graph, node: URIRef) -> set:
    """Tokens from a node's IRI local name and every ``rdfs:label``."""
    local = str(node).rsplit("#", 1)[-1].rsplit("/", 1)[-1]
    values = [_CAMEL_BOUNDARY_RE.sub(" ", local)]
    values.extend(str(label) for label in graph.objects(node, RDFS.label))
    tokens: set = set()
    for value in values:
        tokens |= _name_tokens(value)
    return tokens


def _match_person(graph: Graph, label: str,
                  persons: set | None = None):
    """Return the unique Person whose name matches ``label``, else None.

    Ambiguity is not resolved by guessing: two matching speakers means the
    turn cannot be attributed deterministically.
    """
    wanted = _name_tokens(label)
    if not wanted:
        return None
    candidates = sorted(
        persons if persons is not None
        else set(graph.subjects(RDF.type, SCHEMA.Person)),
        key=str,
    )
    matches = [
        person for person in candidates
        if (tokens := _node_name_tokens(graph, person))
        and (wanted <= tokens or tokens <= wanted)
    ]
    return matches[0] if len(matches) == 1 else None


def bind_speakers_to_positions(graph: Graph) -> List[str]:
    """Give every speaker an ``ibis:asserts`` edge to their own Position.

    Two deterministic sources of truth, in order:

    1. A reified SpeechAct naming its speaker and carrying ``ibis:asserts``
       states the attribution outright.
    2. The person's name appears in the Position's label or IRI
       (``ex:PersonKostas`` / ``ex:PosKostasMeals``). An ambiguous match
       binds nothing rather than the wrong claim.

    A graph with a single speaker attributes every unattributed Position to
    that speaker; a multi-speaker graph never guesses. Isolated speakers are
    left unbound — ``root schema:about person`` is not an attribution and
    was the bug this replaces.
    """
    added = 0
    for act in sorted(set(graph.subjects(RDF.type, SPEECH_ACT_CLASS)),
                      key=str):
        speakers = [node for node in graph.objects(act, SPEAKER_PREDICATE)
                    if isinstance(node, URIRef)]
        positions = [node for node in graph.objects(act, IBIS.asserts)
                     if isinstance(node, URIRef)]
        for person in speakers:
            for position in positions:
                if (person, IBIS.asserts, position) not in graph:
                    graph.add((person, IBIS.asserts, position))
                    added += 1

    persons = sorted(set(graph.subjects(RDF.type, SCHEMA.Person)), key=str)
    positions = _position_nodes(graph)
    attributed = {
        obj for person in persons
        for obj in graph.objects(person, IBIS.asserts)
    }
    unbound = [person for person in persons
               if not list(graph.triples((person, IBIS.asserts, None)))]
    unattributed = [position for position in sorted(positions, key=str)
                    if position not in attributed]

    for position in list(unattributed):
        matches = [
            person for person in unbound
            if _node_name_tokens(graph, person)
            & _node_name_tokens(graph, position)
        ]
        if len(matches) != 1:
            continue
        person = matches[0]
        graph.add((person, IBIS.asserts, position))
        added += 1
        unbound.remove(person)
        unattributed.remove(position)

    if len(persons) == 1 and unattributed:
        person = persons[0]
        for position in unattributed:
            graph.add((person, IBIS.asserts, position))
            added += 1

    if not added:
        return []
    return ["Post-processing: speaker binding added "
            f"{added} ibis:asserts edge(s)."]


def _estimate_duration(text: str) -> Literal:
    """Estimated floor time for one turn, as ``xsd:float`` seconds."""
    words = re.findall(r"\w+", text, flags=re.UNICODE)
    seconds = max(_MIN_TURN_SECONDS, len(words) / _WORDS_PER_SECOND)
    return Literal(round(seconds, 1), datatype=XSD.float)


def restore_speech_acts(graph: Graph, source_text: str) -> List[str]:
    """Reify a turn for every extracted speaker the model left un-reified.

    The DQI floor-time query reads ``ex:SpeechAct`` nodes carrying
    ``schema:speaker`` and ``ex:durationSeconds``; without them procedural
    equality silently falls back to 1.0. The corpus supplies the turns, the
    graph supplies the speakers, and duration is estimated from the turn's
    word count. A turn whose speaker has no extracted Position is phatic (or
    was never extracted) and is skipped — no speaker is invented.
    """
    turns = parse_speaking_turns(source_text)
    if not turns:
        return []
    positions_in_graph = _position_nodes(graph)
    created = enriched = 0
    for turn in turns:
        person = _match_person(graph, turn.speaker)
        if person is None:
            continue
        positions = sorted(
            (position for position in graph.objects(person, IBIS.asserts)
             if position in positions_in_graph),
            key=str,
        )
        if not positions:
            continue
        act = EX[f"Turn_{turn.number}"]
        if (act, RDF.type, SPEECH_ACT_CLASS) in graph:
            changed = False
            if (act, RDF.type, PROV.Activity) not in graph:
                graph.add((act, RDF.type, PROV.Activity))
                changed = True
            if not list(graph.triples((act, SPEAKER_PREDICATE, None))):
                graph.add((act, SPEAKER_PREDICATE, person))
                changed = True
            if not list(graph.triples((act, DURATION_SECONDS, None))):
                graph.add((act, DURATION_SECONDS,
                           _estimate_duration(turn.text)))
                changed = True
            if not list(graph.triples((act, IBIS.asserts, None))):
                for position in positions:
                    graph.add((act, IBIS.asserts, position))
                changed = True
            enriched += int(changed)
            continue
        if list(graph.triples((None, SPEAKER_PREDICATE, person))):
            # The speaker's speech is already reified under another IRI;
            # a second act would double-count floor time.
            continue
        graph.add((act, RDF.type, SPEECH_ACT_CLASS))
        graph.add((act, RDF.type, PROV.Activity))
        graph.add((act, SPEAKER_PREDICATE, person))
        graph.add((act, DURATION_SECONDS, _estimate_duration(turn.text)))
        for position in positions:
            graph.add((act, IBIS.asserts, position))
        created += 1

    notes = []
    if created:
        notes.append("Post-processing: restored "
                     f"{created} speech act turn(s) with estimated floor "
                     "time.")
    if enriched:
        notes.append("Post-processing: completed "
                     f"{enriched} existing ex:SpeechAct node(s).")
    return notes


# ── Collective authorship ──────────────────────────────────────────────────

#: Words that mark a speaker as the voice of a body rather than a named
#: individual. A model that invents "ΕΑΑΚ spokesperson" has named the body,
#: not a person, so the node is an Organization wearing the wrong type.
_COLLECTIVE_ROLE_TOKENS = frozenset({
    "spokesperson", "spokesman", "spokeswoman", "spokespeople", "spokes",
    "press", "secretary", "office", "media", "communications",
    "εκπροσωπος", "εκπροσωπου", "εκπροσωποι", "εκπροσωπων",
    "γραφειο", "γραφειου", "γραφεια", "τυπου",
})


#: Nouns that name a body rather than a person. After a role word such as
#: "spokesperson" is removed, one of these (or an all-caps acronym such as
#: ΕΑΑΚ) distinguishes "the organization's voice" from "Press Secretary
#: Maria", a named individual the corpus is allowed to quote.
_ORGANIZATION_NOUN_TOKENS = frozenset({
    "association", "union", "party", "committee", "council", "organization",
    "organisation", "group", "coalition", "movement", "front", "club",
    "society", "federation", "network", "collective", "institute",
    "συλλογος", "ενωση", "κομμα", "επιτροπη", "συμβουλιο", "οργανωση",
    "κινημα", "μετωπο", "παραταξη", "σωματειο", "ομοσπονδια", "δικτυο",
    "συλλογικοτητα", "ιδρυμα",
})


def _folded_words(value: str) -> List[str]:
    """Word tokens, accent- and case-insensitive, separators excluded."""
    decomposed = unicodedata.normalize("NFD", value.casefold())
    stripped = "".join(ch for ch in decomposed
                       if not unicodedata.combining(ch))
    return re.findall(r"[^\W_]+", stripped, flags=re.UNICODE)


def _author_label_values(graph: Graph, node: URIRef) -> List[str]:
    local = str(node).rsplit("#", 1)[-1].rsplit("/", 1)[-1]
    values = [_CAMEL_BOUNDARY_RE.sub(" ", local)]
    values.extend(str(label) for label in graph.objects(node, RDFS.label))
    return values


def _looks_like_organization(words: List[str]) -> bool:
    """True for an acronym or a body noun; false for a personal name."""
    if any(len(word) > 1 and word.isupper() for word in words):
        return True
    return any(
        token in _ORGANIZATION_NOUN_TOKENS
        for word in words
        for token in _folded_words(word)
    )


def _is_collective_author(graph: Graph, node: URIRef) -> bool:
    """True when a node names a body, not a named individual."""
    for value in _author_label_values(graph, node):
        words = re.findall(r"[^\W_]+", value, flags=re.UNICODE)
        folded = _folded_words(value)
        if not any(token in _COLLECTIVE_ROLE_TOKENS for token in folded):
            continue
        body = [word for word, token in zip(words, folded)
                if token not in _COLLECTIVE_ROLE_TOKENS
                and token not in _GENERIC_NAME_TOKENS]
        if not body or _looks_like_organization(body):
            return True
    return False


def _collective_body_label(graph: Graph, node: URIRef) -> str:
    """The label with role words removed (``ΕΑΑΚ spokesperson`` → ``ΕΑΑΚ``)."""
    for label in graph.objects(node, RDFS.label):
        words = re.findall(r"[^\W_]+", str(label), flags=re.UNICODE)
        folded = _folded_words(str(label))
        kept = [word for word, token in zip(words, folded)
                if token not in _COLLECTIVE_ROLE_TOKENS]
        if kept:
            return " ".join(kept)
    return ""


def promote_collective_authors(graph: Graph) -> List[str]:
    """Retype an unnamed spokesperson as the ``schema:Organization`` it is.

    Resolutions and press releases are issued by a body. When the model has
    typed that body as a ``schema:Person`` (``ex:Person_EAAK_Spokesperson``)
    and no Organization exists yet, the node is retyped in place — the same
    IRI keeps its ``ibis:asserts`` edges — and its label is cleaned of the
    role word. A named individual, a graph that already has an Organization,
    and a label without a collective marker are left untouched; no
    organization is ever invented.
    """
    if list(graph.subjects(RDF.type, ORGANIZATION_CLASS)):
        return []
    persons = sorted(set(graph.subjects(RDF.type, SCHEMA.Person)), key=str)
    candidates = [person for person in persons
                  if _is_collective_author(graph, person)]
    if not candidates:
        return []

    def asserted(person: URIRef) -> int:
        return sum(1 for _ in graph.objects(person, IBIS.asserts))

    issuer = sorted(candidates,
                    key=lambda person: (-asserted(person), str(person)))[0]
    graph.remove((issuer, RDF.type, SCHEMA.Person))
    graph.add((issuer, RDF.type, ORGANIZATION_CLASS))
    body = _collective_body_label(graph, issuer)
    if body:
        for label in list(graph.objects(issuer, RDFS.label)):
            graph.remove((issuer, RDFS.label, label))
        graph.add((issuer, RDFS.label, Literal(body)))
    return ["Post-processing: retyped an unnamed collective speaker as "
            "schema:Organization instead of a schema:Person."]


def _resolution_rules(graph: Graph) -> List[str]:
    """Turn intra-document opposition into support; drop turn-taking."""
    notes: List[str] = []
    notes.extend(promote_collective_authors(graph))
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
    notes.extend(promote_collective_authors(graph))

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
    persons = set(graph.subjects(RDF.type, SCHEMA.Person))
    bound = skipped_persons = 0
    for node in candidates:
        if node in roots or IBIS.Issue in set(graph.objects(node, RDF.type)):
            continue
        if node in persons:
            # A Person belongs to a Position through ibis:asserts. Saying the
            # Issue is "about" the speaker is not an attribution, and it hid
            # the missing assertion from every consumer.
            skipped_persons += 1
            continue
        if node in positions:
            graph.add((node, IBIS.respondsTo, root))
        else:
            graph.add((root, SCHEMA.about, node))
        bound += 1
    notes = []
    if bound:
        notes.append(f"Post-processing: bound {bound} isolated node(s) to "
                     "the root issue.")
    if skipped_persons:
        notes.append("Post-processing: left "
                     f"{skipped_persons} schema:Person node(s) unbound; a "
                     "speaker is never attached to the issue with "
                     "schema:about.")
    return notes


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
    notes.extend(_fix_evidence_direction(graph))
    notes.extend(_drop_contradicted_rebuttals(graph))
    # Attribution runs before the statement ranking: a speaker who asserts
    # claims on paper must outrank one who merely appears in the graph.
    notes.extend(bind_speakers_to_positions(graph))
    if genre is DiscourseGenre.SINGLE_INSTITUTIONAL_RESOLUTION:
        notes.extend(_resolution_rules(graph))
    elif genre is DiscourseGenre.SINGLE_POSITION_STATEMENT:
        notes.extend(_statement_rules(graph))
    elif genre is DiscourseGenre.MULTI_SPEAKER_DELIBERATION and source_text:
        notes.extend(restore_speech_acts(graph, source_text))

    notes.extend(bind_unresponsive_positions(graph))
    notes.extend(bind_isolated_nodes(graph))
    if not notes or not list(graph):
        return ttl, notes
    bind_prefixes(graph)
    return graph.serialize(format="turtle"), notes
