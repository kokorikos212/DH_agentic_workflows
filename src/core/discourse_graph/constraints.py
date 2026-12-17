"""Deterministic post-extraction enforcement of genre constraints.

This is the genre-rule half of the sanitization stage. :mod:`.repair` has
already fixed evidence direction, pruned evidence with no verbatim anchor,
and neutralised rebuttals inside a single-source document; this module
enforces the structural promises that remain. It parses the returned Turtle,
rewrites or removes only the triples the genre forbids (or the transcript
contradicts), binds isolated nodes to the root Issue, and returns a note for
every change. The only node it creates is a missing ``ex:SpeechAct`` for a
turn the transcript contains. It never raises on an unparseable document —
the caller has already validated the Turtle.

Rules (see ``docs/superpowers/specs/2026-10-18-genre-adaptive-extraction-design.md``):

* resolution — an unnamed collective speaker is retyped as the
  ``schema:Organization`` that issued the document; only that Organization
  may ``ibis:asserts`` a Position, so an assertion extracted from a
  mentioned person (patient, beneficiary, target, officer) is re-routed to
  the issuing body and the person is demoted to a contextual entity linked
  from the Issue with ``schema:about``; ``ex:SpeechAct`` nodes are removed
  because this genre has no turn-taking, and the collective
  ``schema:Organization`` is made to ``ibis:asserts`` every Position so no
  claim is left unattributed.
* statement — an unnamed collective speaker is retyped as its
  ``schema:Organization``; ungrounded Positions (no ``ibis:respondsTo`` and
  no positive relational edge) are removed as synthetic counter-claims,
  except that a document whose only Position is ungrounded keeps it (that is
  the real claim, not an invented critic); only the speaker asserting the
  most surviving Positions is kept.
* deliberation — every detected speaking turn gets exactly one
  ``ex:SpeechAct`` carrying ``schema:speaker``, one ``ibis:asserts`` and an
  estimated ``ex:durationSeconds`` so floor-time analytics do not fall back;
  missing turns are created, surplus acts and bundled claims are repaired,
  and competing Positions are bound to a shared parent Issue so node
  divergence can see the disagreement.
* every genre — speakers are bound to their Positions with ``ibis:asserts``
  (from a SpeechAct or a name match) and never to the Issue with
  ``schema:about``; a Position without ``ibis:respondsTo`` is anchored to the
  root ``ibis:Issue``; isolated URI nodes bind the same way.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from typing import List, Tuple

from rdflib import Graph, Literal, RDF, URIRef
from rdflib.namespace import RDFS, XSD

from .invariants import map_acts_to_turns, referenced_node_roles
from .ontology import (
    AIF,
    DURATION_SECONDS,
    EVIDENCE_CLASS,
    EVIDENCE_GROUNDING_PREDICATE,
    EX,
    HAS_PART,
    IBIS,
    ORGANIZATION_CLASS,
    POSITIVE_RELATIONAL_PREDICATES,
    PROV,
    SCHEMA,
    SPEAKER_PREDICATE,
    SPEECH_ACT_CLASS,
    bind_prefixes,
)
from .repair import position_nodes, remove_node, sanitize_graph
from .triage import DiscourseGenre, parse_speaking_turns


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
    """Accent-insensitive name tokens, with role words removed.

    Underscores separate IRI words (``Person_Maria``) just as CamelCase
    boundaries do (``PersonMaria``); without the split the whole local name
    became one token no Position could match.
    """
    decomposed = unicodedata.normalize("NFD", value.casefold())
    stripped = "".join(ch for ch in decomposed
                       if not unicodedata.combining(ch))
    return {
        token for token in re.findall(r"[^\W_]+", stripped, flags=re.UNICODE)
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
    positions = position_nodes(graph)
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


# ── Deterministic node completion ─────────────────────────────────────────

#: Role prefixes the extraction puts in front of an IRI local name. They are
#: naming noise, not part of the claim.
_ROLE_PREFIX_RE = re.compile(
    r"^(pos|position|evid|evidence|issue|person|speaker|turn|claim|arg|"
    r"argument|speechact|act)[_-]+", re.IGNORECASE)

#: Sentence boundaries used to recover a verbatim anchor for evidence.
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+|\n+")

#: Minimum share of a node's name tokens a sentence must contain to be its
#: anchor. Below this the match is coincidental, so the evidence is left
#: unanchored for the pruner to remove.
_MIN_TEXT_OVERLAP = 0.6


def _humanize_local(value: str) -> str:
    """``Pos_ChomskyInnateCapacity`` → ``Chomsky Innate Capacity``."""
    local = str(value).rsplit("#", 1)[-1].rsplit("/", 1)[-1]
    local = _ROLE_PREFIX_RE.sub("", local)
    local = _CAMEL_BOUNDARY_RE.sub(" ", local)
    words = ["".join(char for char in word if char.isalnum())
             for word in re.split(r"[_\W]+", local, flags=re.UNICODE)]
    return " ".join(word for word in words if word)


def _text_tokens(value: str) -> set:
    """Accent- and case-insensitive word tokens for text-similarity scoring."""
    decomposed = unicodedata.normalize("NFD", value.casefold())
    stripped = "".join(char for char in decomposed
                       if not unicodedata.combining(char))
    return {token for token in re.findall(r"[^\W_]+", stripped, flags=re.UNICODE)
            if len(token) > 1}


def _overlap_score(wanted: set, haystack: set) -> float:
    """Share of ``wanted`` present in ``haystack``, with 5-char stems equal.

    ``acquisition`` and ``acquire`` are the same claim in two morphological
    forms; an exact token test would drop the anchor.
    """
    if not wanted:
        return 0.0
    hits = 0
    for token in wanted:
        if token in haystack or any(
                token[:5] == other[:5] and min(len(token), len(other)) >= 5
                for other in haystack):
            hits += 1
    return hits / len(wanted)


def _corpus_sentences(source_text: str) -> List[str]:
    """Utterance-sized verbatim spans from the corpus, speaker prefix removed."""
    turns = parse_speaking_turns(source_text)
    chunks = [turn.text for turn in turns] if turns else [source_text]
    sentences: List[str] = []
    for chunk in chunks:
        sentences.extend(part.strip()
                         for part in _SENTENCE_RE.split(chunk) if part.strip())
    return sentences


def _literal_values(graph: Graph, node: URIRef, *predicates) -> List[Literal]:
    return [value for predicate in predicates
            for value in graph.objects(node, predicate)
            if isinstance(value, Literal)]


def _act_turn_number(act) -> int | None:
    local = str(act).rsplit("#", 1)[-1].rsplit("/", 1)[-1]
    match = re.fullmatch(r"turn[_-]?(\d+)", local, flags=re.IGNORECASE)
    return int(match.group(1)) if match else None


def _act_turn(graph: Graph, act, turns):
    """The detected turn an act belongs to, by IRI number or speaker order.

    Speaker matching is positional, not identity-only: a speaker with three
    turns has three acts, and ``Turn_Chomsky2`` is the *second* Chomsky turn,
    not the first. Reusing :func:`map_acts_to_turns` keeps this identical to
    the audit's own idea of which act belongs to which turn.
    """
    number = _act_turn_number(act)
    for turn in turns:
        if turn.number == number:
            return turn
    acts = sorted(graph.subjects(RDF.type, SPEECH_ACT_CLASS), key=str)
    for mapped_number, mapped_act in map_acts_to_turns(graph, turns,
                                                       acts).items():
        if mapped_act != act:
            continue
        for turn in turns:
            if turn.number == mapped_number:
                return turn
    return None


def _turn_for_position(graph: Graph, position: URIRef, turns):
    """The turn whose speech act asserts ``position``, if any."""
    for act in sorted(graph.subjects(IBIS.asserts, position), key=str):
        turn = _act_turn(graph, act, turns)
        if turn is not None:
            return turn
    return None


def _node_text(graph: Graph, node: URIRef) -> str:
    labels = [str(value) for value in graph.objects(node, RDFS.label)]
    return " ".join(labels) or _humanize_local(node)


def _claim_text_for(graph: Graph, node: URIRef, turns) -> str:
    """Verbatim text for a Position: its turn, else the closest turn, else label."""
    turn = _turn_for_position(graph, node, turns)
    if turn is not None:
        return turn.text
    candidate = _node_text(graph, node)
    wanted = _text_tokens(candidate)
    best, best_score = None, 0.0
    for possible in turns:
        score = _overlap_score(wanted, _text_tokens(possible.text))
        if score > best_score:
            best, best_score = possible, score
    if best is not None and best_score >= _MIN_TEXT_OVERLAP:
        return best.text
    return candidate.strip()


def _anchor_for(graph: Graph, node: URIRef, source_text: str) -> str:
    """A verbatim corpus sentence matching the node's name, or ``""``."""
    wanted = _text_tokens(_node_text(graph, node))
    best, best_score = "", 0.0
    for sentence in _corpus_sentences(source_text):
        score = _overlap_score(wanted, _text_tokens(sentence))
        if score > best_score:
            best, best_score = sentence, score
    return best if best_score >= _MIN_TEXT_OVERLAP else ""


def _label_for(graph: Graph, node: URIRef, roles: set, turns) -> str:
    """A 1–7 word label: turn wording for claims, the name for everything else."""
    if roles & {"position", "issue"}:
        words = _claim_text_for(graph, node, turns).split()
        while len(words) < 3:
            words.append("claim")
        return " ".join(words[:7])
    words = _humanize_local(node).split()
    return " ".join(words[:7]) or "Unnamed node"


def complete_referenced_nodes(graph: Graph,
                              source_text: str) -> List[str]:
    """Complete every URI named by a structural predicate before repair.

    Three passes, all deterministic:

    1. A URI used as ``aif:claimText`` or ``nif:anchorOf`` is not text. The
       value is replaced by a literal: the claim URI's own wording for
       ``aif:claimText`` (trusting the act map here would copy a neighbouring
       turn's text), the matching corpus sentence for an anchor, or dropped
       so the evidence pruner can remove the ungrounded node.
    2. An undeclared node is typed by the role the predicate graph gives it.
       A subject of ``aif:supports`` with a corpus-matching name is Evidence;
       otherwise it is a Position.
    3. Every referenced node gets the label and literal text its role needs.

    Only nodes the structural predicates name are touched; an isolated node
    the extraction wrote is left to the isolation binder.
    """
    turns = parse_speaking_turns(source_text)
    if not turns:
        return []
    notes: List[str] = []

    text_fixed = 0
    for predicate in (AIF.claimText, EVIDENCE_GROUNDING_PREDICATE):
        for node, _predicate, value in list(
                graph.triples((None, predicate, None))):
            if isinstance(value, Literal):
                continue
            graph.remove((node, predicate, value))
            text_fixed += 1
            if predicate == AIF.claimText:
                # The URI encodes the wording the model chose for *this*
                # claim; trusting the act-to-turn map here would copy a
                # neighbouring turn's text onto the wrong Position.
                text = _humanize_local(value)
            else:
                text = _anchor_for(graph, node, source_text)
            if text:
                graph.add((node, predicate, Literal(text)))
    if text_fixed:
        notes.append("Post-processing: replaced "
                     f"{text_fixed} URI-valued text value(s) with literals.")

    roles = referenced_node_roles(graph)
    for node, node_roles in list(roles.items()):
        if node_roles != {"claim"}:
            continue
        roles[node] = ({"evidence"} if _anchor_for(graph, node, source_text)
                       else {"position"})

    typed = labelled = claimed = anchored = 0
    for node in sorted(roles, key=str):
        node_roles = roles[node]
        if not list(graph.objects(node, RDF.type)):
            if "act" in node_roles:
                graph.add((node, RDF.type, SPEECH_ACT_CLASS))
                graph.add((node, RDF.type, PROV.Activity))
            elif "evidence" in node_roles:
                graph.add((node, RDF.type, EVIDENCE_CLASS))
                graph.add((node, RDF.type, AIF["L-node"]))
            elif "position" in node_roles:
                graph.add((node, RDF.type, IBIS.Position))
                graph.add((node, RDF.type, AIF["I-node"]))
            elif "issue" in node_roles:
                graph.add((node, RDF.type, IBIS.Issue))
            elif "agent" in node_roles:
                graph.add((node, RDF.type, SCHEMA.Person))
            else:
                graph.add((node, RDF.type, IBIS.Position))
                graph.add((node, RDF.type, AIF["I-node"]))
            typed += 1

        if not _literal_values(graph, node, RDFS.label, SCHEMA.name):
            graph.add((node, RDFS.label,
                       Literal(_label_for(graph, node, node_roles, turns))))
            labelled += 1

        if "position" in node_roles and not _literal_values(
                graph, node, AIF.claimText):
            graph.add((node, AIF.claimText,
                       Literal(_claim_text_for(graph, node, turns))))
            claimed += 1

        if "evidence" in node_roles and not _literal_values(
                graph, node, EVIDENCE_GROUNDING_PREDICATE):
            anchor = _anchor_for(graph, node, source_text)
            if anchor:
                graph.add((node, EVIDENCE_GROUNDING_PREDICATE,
                           Literal(anchor)))
                anchored += 1

    if typed:
        notes.append(f"Post-processing: typed {typed} undeclared "
                     "referenced node(s).")
    if labelled:
        notes.append(f"Post-processing: labelled {labelled} unlabelled "
                     "referenced node(s).")
    if claimed:
        notes.append(f"Post-processing: supplied literal claim text for "
                     f"{claimed} Position(s).")
    if anchored:
        notes.append(f"Post-processing: re-anchored {anchored} Evidence "
                     "node(s) to the corpus.")
    return notes


# ── Turn-to-claim restoration ──────────────────────────────────────────────

def _candidate_claims(graph: Graph, person, act, positions: set,
                      turn) -> set:
    """Every Position that could belong to ``turn``, from all three signals."""
    claims = set()
    if person is not None:
        claims |= {position for position in graph.objects(person, IBIS.asserts)
                   if position in positions}
    if act is not None:
        claims |= {position for position in graph.objects(act, IBIS.asserts)
                   if position in positions}
    tokens = (_node_name_tokens(graph, person) if person is not None
              else _name_tokens(turn.speaker))
    for position in positions:
        if tokens and tokens & _node_name_tokens(graph, position):
            claims.add(position)
    return claims


def _choose_claim(graph: Graph, turn, candidates: set, claimed: set,
                  current: set):
    """One claim per turn, preferring unclaimed text that matches the turn."""
    pool = set(candidates)
    if not pool:
        return None
    unclaimed = pool - claimed
    if unclaimed:
        pool = unclaimed
    elif current:
        pool = current & pool or pool

    def rank(position):
        if position in current:
            bonus = 1
        else:
            bonus = 0
        score = _overlap_score(_text_tokens(turn.text),
                               _text_tokens(_node_text(graph, position)))
        return (-score, -bonus, str(position))

    return min(pool, key=rank)


def restore_speech_acts(graph: Graph, source_text: str) -> List[str]:
    """Bind every detected turn to exactly one SpeechAct and one claim.

    The extraction may stop early, bundle several turns' claims onto one act,
    or name its acts ``Turn_Chomsky1`` instead of ``Turn_<n>``. This pass
    repairs all three deterministically:

    * acts are mapped to turns by IRI number first, then by speaker name
      (``Noam Chomsky`` matches the corpus label ``chomsky``);
    * each turn keeps exactly one Position — the one whose text best matches
      that turn — so no act bundles a later turn's claim;
    * a missing turn gets ``ex:Turn_<n>`` with an estimated duration and is
      marked ``ex:restoredByPostProcessing`` so the audit can still tell a
      repair from an extraction.

    A phatic act stays a pure speech act: attaching the speaker's claims to
    it would manufacture an argument the turn never made. A turn whose
    speaker has no candidate claim is skipped; no speaker is invented.
    """
    turns = parse_speaking_turns(source_text)
    if not turns:
        return []
    positions_in_graph = position_nodes(graph)
    acts = sorted(graph.subjects(RDF.type, SPEECH_ACT_CLASS), key=str)
    child_acts = {
        child for act in acts for child in graph.objects(act, HAS_PART)
    }
    mapped = map_acts_to_turns(graph, turns, acts)
    # A corpus with N turns has N utterances. An act beyond that count is
    # over-generation: it double-counts floor time and can duplicate a
    # claim. The Position survives through its asserting Person.
    # Sub-claim SpeechActs (`ex:Claim_<n>_<k>`) are parts of their parent
    # turn, not surplus utterances; never delete them here.
    mapped_acts = set(mapped.values()) | child_acts
    surplus = [act for act in acts if act not in mapped_acts]
    for act in surplus:
        remove_node(graph, act)
    claimed: set = set()
    created = rewritten = enriched = 0

    for turn in turns:
        person = _match_person(graph, turn.speaker)
        act = mapped.get(turn.number)
        if act is None:
            expected = EX[f"Turn_{turn.number}"]
            if list(graph.triples((expected, None, None))):
                act = expected
        if act is None and person is None:
            continue

        if act is not None and list(graph.triples((act, EX.phatic, None))):
            for position in list(graph.objects(act, IBIS.asserts)):
                graph.remove((act, IBIS.asserts, position))
            if person is not None and not list(
                    graph.triples((act, SPEAKER_PREDICATE, None))):
                graph.add((act, SPEAKER_PREDICATE, person))
            continue

        if act is not None and list(graph.objects(act, HAS_PART)):
            # A decomposed turn keeps its sub-claim SpeechActs: the parent
            # deliberately carries no ibis:asserts. Record their Positions as
            # claimed so no other turn claims them, then leave the structure
            # intact.
            if person is not None and not list(
                    graph.triples((act, SPEAKER_PREDICATE, None))):
                graph.add((act, SPEAKER_PREDICATE, person))
            for child in graph.objects(act, HAS_PART):
                for position in graph.objects(child, IBIS.asserts):
                    if position in positions_in_graph:
                        claimed.add(position)
                if person is not None and not list(
                        graph.triples((child, SPEAKER_PREDICATE, None))):
                    graph.add((child, SPEAKER_PREDICATE, person))
            continue

        current = {position for position in (
            graph.objects(act, IBIS.asserts) if act is not None else ())
            if position in positions_in_graph}
        candidates = _candidate_claims(
            graph, person, act, positions_in_graph, turn)
        chosen = _choose_claim(graph, turn, candidates, claimed, current)
        if chosen is None:
            continue
        claimed.add(chosen)

        if act is not None:
            changed = False
            for position in list(graph.objects(act, IBIS.asserts)):
                if position != chosen:
                    graph.remove((act, IBIS.asserts, position))
                    changed = True
            if (act, IBIS.asserts, chosen) not in graph:
                graph.add((act, IBIS.asserts, chosen))
                changed = True
            if (act, RDF.type, PROV.Activity) not in graph:
                graph.add((act, RDF.type, PROV.Activity))
                changed = True
            if person is not None and not list(
                    graph.triples((act, SPEAKER_PREDICATE, None))):
                graph.add((act, SPEAKER_PREDICATE, person))
                changed = True
            if not list(graph.triples((act, DURATION_SECONDS, None))):
                graph.add((act, DURATION_SECONDS,
                           _estimate_duration(turn.text)))
                changed = True
            enriched += int(changed)
            if changed and len(current) > 1:
                rewritten += 1
            continue

        if person is None:
            continue
        act = EX[f"Turn_{turn.number}"]
        graph.add((act, RDF.type, SPEECH_ACT_CLASS))
        graph.add((act, RDF.type, PROV.Activity))
        graph.add((act, SPEAKER_PREDICATE, person))
        graph.add((act, DURATION_SECONDS, _estimate_duration(turn.text)))
        graph.add((act, EX.restoredByPostProcessing, Literal(True)))
        graph.add((act, IBIS.asserts, chosen))
        created += 1

    notes = []
    if surplus:
        notes.append("Post-processing: removed "
                     f"{len(surplus)} surplus speech act(s) with no "
                     "corresponding transcript turn.")
    if created:
        notes.append("Post-processing: restored "
                     f"{created} speech act turn(s) with estimated floor "
                     "time.")
    if rewritten:
        notes.append("Post-processing: split "
                     f"{rewritten} bundled speech act(s) into one claim per "
                     "turn.")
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
    """Only the issuing organization may author a Position.

    A resolution speaks with one institutional voice. Extraction often
    mistakes the grammatical subject of the *incident* for the author of
    the *document*: the student who was attacked, the officer named, or a
    historical figure becomes the origin of an ``ibis:asserts`` edge. Such
    edges are re-routed to the issuing organization, and the person is kept
    as a mentioned third party linked from the Issue with ``schema:about``
    rather than deleted — losing the patient would erase the incident the
    resolution is about.
    """
    notes: List[str] = []
    notes.extend(promote_collective_authors(graph))

    organizations = sorted(
        set(graph.subjects(RDF.type, ORGANIZATION_CLASS)), key=str)
    issuer = organizations[0] if organizations else None

    # Whatever the extraction attributed, only an Organization may assert.
    rerouted = 0
    for subject, _predicate, position in list(
            graph.triples((None, IBIS.asserts, None))):
        if subject in organizations:
            continue
        graph.remove((subject, IBIS.asserts, position))
        rerouted += 1
        if issuer is not None and (
                issuer, IBIS.asserts, position) not in graph:
            graph.add((issuer, IBIS.asserts, position))

    persons = sorted(set(graph.subjects(RDF.type, SCHEMA.Person)), key=str)
    roots = sorted(
        (node for node in graph.subjects(RDF.type, IBIS.Issue)
         if isinstance(node, URIRef)),
        key=str,
    )
    for person in persons:
        # Demotion: a contextual entity, never an authoring agent.
        for triple in list(graph.triples((person, IBIS.asserts, None))):
            graph.remove(triple)
        if roots:
            graph.add((roots[0], SCHEMA.about, person))
    if rerouted:
        notes.append(
            "Post-processing (resolution): re-routed "
            f"{rerouted} ibis:asserts edge(s) from non-organizational "
            "subjects to the issuing organization.")
    if persons:
        notes.append(
            "Post-processing (resolution): demoted "
            f"{len(persons)} schema:Person node(s) to mentioned entities; "
            "only the organization asserts.")

    speech_acts = sorted(set(graph.subjects(RDF.type, EX.SpeechAct)), key=str)
    for node in speech_acts:
        remove_node(graph, node)
    if speech_acts:
        notes.append(
            "Post-processing (resolution): removed "
            f"{len(speech_acts)} ex:SpeechAct node(s).")

    # With every authoring turn gone the claims could float unattributed.
    # The issuing body is the only legitimate speaker this genre has.
    positions = sorted(position_nodes(graph), key=str)
    if issuer is not None:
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
        (position for position in position_nodes(graph)
         if not _is_grounded(graph, position)),
        key=str,
    )
    positions = position_nodes(graph)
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
        remove_node(graph, position)
    if removed:
        notes.append(
            "Post-processing (statement): removed "
            f"{len(removed)} ungrounded Position(s) as synthetic "
            "counter-claims.")

    persons = sorted(set(graph.subjects(RDF.type, SCHEMA.Person)), key=str)
    # An explicitly addressed host/journalist is a distinct Person node, not
    # an extra synthetic speaker.  Keep every Person named as an addressee
    # when collapsing the statement to its one author.
    addressees = set(graph.objects(None, EX.addressedTo))
    speakers = [person for person in persons if person not in addressees]
    if len(speakers) > 1:
        positions = position_nodes(graph)

        def asserted(person: URIRef) -> int:
            return sum(1 for obj in graph.objects(person, IBIS.asserts)
                       if obj in positions)

        ranked = sorted(speakers, key=lambda person: (-asserted(person), str(person)))
        for person in ranked[1:]:
            remove_node(graph, person)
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
    positions = position_nodes(graph)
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


def bind_conflicts_to_shared_issue(graph: Graph) -> List[str]:
    """Make two conflicting Positions answer the same parent Issue.

    Node divergence (D_nd) joins both ends of a rebuttal through one
    ``ibis:respondsTo`` object. When extraction files each claim under a
    different Issue, a real disagreement becomes invisible to the metric.

    The canonical Issue is the one most Positions already answer (ties broken
    by IRI order), so the repair follows the graph's own majority rather than
    inventing a question. Positions that already share an Issue are left
    untouched; no Issue is created.
    """
    positions = position_nodes(graph)
    pairs = []
    for predicate in (IBIS.rebuts, AIF.conflicts):
        for subject, _predicate, obj in graph.triples((None, predicate, None)):
            if (subject in positions and obj in positions
                    and subject != obj):
                pairs.append((subject, obj))
    if not pairs:
        return []

    frequency = Counter(
        issue for position in positions
        for issue in graph.objects(position, IBIS.respondsTo)
    )
    changed = 0
    for subject, obj in pairs:
        subject_parents = set(graph.objects(subject, IBIS.respondsTo))
        object_parents = set(graph.objects(obj, IBIS.respondsTo))
        if subject_parents & object_parents:
            continue
        candidates = subject_parents | object_parents
        if not candidates:
            # Both are unresponsive; the root binder gives them one Issue.
            continue
        chosen = sorted(candidates,
                        key=lambda issue: (-frequency[issue], str(issue)))[0]
        for position in (subject, obj):
            if (position, IBIS.respondsTo, chosen) not in graph:
                graph.add((position, IBIS.respondsTo, chosen))
                changed += 1

    if not changed:
        return []
    return ["Post-processing: bound "
            f"{changed} conflicting Position(s) to a shared parent Issue "
            "so node divergence can see the disagreement."]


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
    for position in sorted(position_nodes(graph), key=str):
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
    # Completion runs first: the pruner and the direction repair can only
    # reason about nodes that carry the types and literal text they read.
    if source_text:
        notes.extend(complete_referenced_nodes(graph, source_text))
    # Stage 3: repair evidence grounding and direction, and neutralise
    # opposition inside a single-source document.
    notes.extend(sanitize_graph(graph, genre, source_text))
    # Turn repair runs before attribution: rewriting a bundled act's claims
    # first stops it from scattering one turn's claims across every speaker.
    if genre is DiscourseGenre.MULTI_SPEAKER_DELIBERATION and source_text:
        notes.extend(restore_speech_acts(graph, source_text))
    # Attribution runs before the statement ranking: a speaker who asserts
    # claims on paper must outrank one who merely appears in the graph.
    notes.extend(bind_speakers_to_positions(graph))
    if genre is DiscourseGenre.SINGLE_INSTITUTIONAL_RESOLUTION:
        notes.extend(_resolution_rules(graph))
    elif genre is DiscourseGenre.SINGLE_POSITION_STATEMENT:
        notes.extend(_statement_rules(graph))
    if genre is DiscourseGenre.MULTI_SPEAKER_DELIBERATION:
        notes.extend(bind_conflicts_to_shared_issue(graph))

    notes.extend(bind_unresponsive_positions(graph))
    notes.extend(bind_isolated_nodes(graph))
    if not notes or not list(graph):
        return ttl, notes
    bind_prefixes(graph)
    return graph.serialize(format="turtle"), notes
