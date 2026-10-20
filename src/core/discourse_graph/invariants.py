"""Invariants I–VI — the structural contract every Talos graph must satisfy.

These are the rules the synthesis prompt asks the LLM to respect, restated as
checks that can be run against the resulting Turtle. They are *verified*, not
merely requested: :func:`verify_invariants` parses the document and reports
per-invariant verdicts, and
:func:`~talos_src.core.discourse_graph.builder.build_discourse_graph` runs it
on every synthesis so a malformed graph is visible in the logs and in the
response rather than silently shipped to the canvas.

===========================  ==================================================
Invariant                    What it protects
===========================  ==================================================
I — Connectivity             One debate, not a pile of islands. A graph that
                             fragments into components means the extraction
                             failed to relate claims to the issue.
II — Phatic noise purge      Backchannels ("Okay.", "Yeah.") are turn-taking,
                             not deliberation. They must never become nodes.
III — Directed rebuttals     ``rebuts``/``conflicts`` link two *distinct*
                             typed Positions. A self-loop or an untyped
                             endpoint silently corrupts every conflict metric.
IV — Concise labels          3–7 word summaries keep the canvas readable and
                             hold verbatim wording in ``aif:claimText``.
V — Canonical URIs           One namespace per concept. A drifted IRI is a
                             different node to rdflib, so it fractures the
                             graph without any error being raised.
VI — Turn exhaustiveness     Every speaking turn in a dialogue is represented
                             by an extracted speech act, and every Position
                             carries an asserting Person and a response edge.
                             Checked only when the caller supplies the corpus.
===========================  ==================================================

Nothing here raises on a violating graph — a verifier that throws is useless
for reporting. The only failure mode is an unparseable document, which is
reported as a top-level ``error``.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, List

from rdflib import Graph, URIRef

from .ontology import (
    AIF,
    EX,
    IBIS,
    RDF,
    RDFS,
    SCHEMA,
    node_type,
    normalize_namespace,
    short_name,
)
from .triage import DiscourseGenre, coerce_genre, parse_speaking_turns

logger = logging.getLogger("talos.core.discourse_graph.invariants")

#: Backchannel tokens. Lower-cased and stripped of trailing punctuation before
#: comparison, so "Okay." and "okay" are the same violation. These are the
#: turn-taking noises a transcription produces that carry no propositional
#: content — a node labelled with one of them adds a vertex and no meaning.
PHATIC_TOKENS = frozenset({
    "okay", "ok", "yeah", "yep", "yes", "no", "nope", "mm-hmm", "mmhmm", "hmm",
    "uh-huh", "uhuh", "right", "sure", "thanks", "thank you", "hello", "hi",
    "hey", "good morning", "good afternoon", "well", "so", "i mean",
    "you know", "like", "exactly", "absolutely", "agreed", "correct", "true",
    "interesting", "wow", "oh", "ah", "um", "uh", "er", "huh", "cool", "nice",
})

#: Invariant IV applies its 3-word floor only to the nodes whose labels are
#: LLM-abstracted summaries. A ``schema:Person`` label is a proper name —
#: "Representative Alex" is two words and correct — so those nodes are held to
#: the ceiling only. The ceiling is the bound the canvas actually enforces
#: (``visualizer.GraphBuilder.abstract_label`` truncates past it).
_MIN_WORDS_SUMMARY_NODE = 3
_MAX_WORDS_ANY_LABEL = 7

#: Node types whose ``rdfs:label`` is a generated summary rather than a name.
_SUMMARY_NODE_TYPES = frozenset({"ibis:Issue", "ibis:Position"})


def _clean_label(value: str) -> str:
    return value.strip().strip(".!?,;:").strip().lower()


def _uris(graph: Graph) -> List[URIRef]:
    """Every URI that appears as a subject or an object of some triple."""
    found: List[URIRef] = []
    seen = set()
    for subject, _predicate, obj in graph:
        for term in (subject, obj):
            if isinstance(term, URIRef) and term not in seen:
                seen.add(term)
                found.append(term)
    return found


# ── I — single-component connectivity ───────────────────────────────────────

def check_connectivity(graph: Graph) -> Dict[str, Any]:
    """Invariant I: every node must reach every other through some path.

    Components are computed over URI→URI links only. A node attached solely
    by a literal (a label, a claim text) is therefore counted as an orphan,
    which is the intent: a claim that relates to nothing is extraction noise
    even though it carries a label.

    Passes on an empty graph — there is nothing to fragment.
    """
    uris = _uris(graph)
    if not uris:
        return {"passed": True, "detail": "empty graph", "violations": []}

    parent = {uri: uri for uri in uris}

    def find(node: URIRef) -> URIRef:
        while parent[node] != node:
            parent[node] = parent[parent[node]]  # path compression
            node = parent[node]
        return node

    linked = set()
    for subject, _predicate, obj in graph:
        if isinstance(subject, URIRef) and isinstance(obj, URIRef):
            linked.add(subject)
            linked.add(obj)
            root_a, root_b = find(subject), find(obj)
            if root_a != root_b:
                parent[root_b] = root_a

    components: Dict[URIRef, List[URIRef]] = {}
    for uri in uris:
        components.setdefault(find(uri), []).append(uri)

    orphans = [uri for uri in uris if uri not in linked]
    # Orphans are their own singleton components, so they are already counted
    # in len(components); listing them separately says *why* it fragmented.
    if len(components) == 1:
        detail = f"1 component over {len(uris)} nodes"
    else:
        detail = (f"{len(components)} components over {len(uris)} nodes "
                  f"({len(orphans)} orphaned)")
    return {
        "passed": len(components) == 1,
        "detail": detail,
        "violations": [short_name(uri) for uri in orphans][:20],
    }


# ── II — phatic noise purge ─────────────────────────────────────────────────

def check_phatic_noise(graph: Graph) -> Dict[str, Any]:
    """Invariant II: no node may be labelled with a backchannel token.

    A label counts as phatic when *every* word in it is a phatic token, so
    "Okay, so" and "Yeah right" are violations while "So the budget" is not.
    """
    violations: List[str] = []
    # Scanned by label, not by rdf:type — a backchannel that made it into the
    # graph is usually an untyped node, which is exactly the case this
    # invariant exists to catch.
    for subject, _predicate, label in graph.triples((None, RDFS.label, None)):
        cleaned = _clean_label(str(label))
        if not cleaned:
            continue
        words = [word.strip(",.!?") for word in cleaned.replace("-", " ").split()]
        if words and all(word in PHATIC_TOKENS for word in words):
            violations.append(f"{short_name(subject)}: {str(label)!r}")
    return {
        "passed": not violations,
        "detail": (f"{len(violations)} phatic node(s)" if violations
                   else "no phatic nodes"),
        "violations": violations[:20],
    }


# ── III — directed rebuttals ────────────────────────────────────────────────

def check_directed_rebuttals(graph: Graph) -> Dict[str, Any]:
    """Invariant III: a rebuttal links two distinct, typed Positions.

    Three ways a rebuttal edge can be meaningless, all checked here:

    * a **self-loop** (``A rebuts A``) — a claim cannot conflict with itself;
    * a **literal object** — there is no position at the other end;
    * an **untyped endpoint** — a node that is not a ``ibis:Position`` or
      ``aif:I-node`` is not a claim, so the conflict metrics that join
      through ``ibis:asserts`` will not see it.
    """
    violations: List[str] = []
    rebuttals = 0
    for subject, predicate, obj in graph:
        if predicate not in (IBIS.rebuts, AIF.conflicts):
            continue
        rebuttals += 1
        edge = f"{short_name(subject)} --{short_name(predicate)}--> {short_name(obj)}"
        if not isinstance(obj, URIRef):
            violations.append(f"{edge} (object is not a resource)")
            continue
        if subject == obj:
            violations.append(f"{edge} (self-loop)")
            continue
        for endpoint in (subject, obj):
            if node_type(graph, endpoint) not in _SUMMARY_NODE_TYPES:
                violations.append(f"{edge} ({short_name(endpoint)} is not a typed Position)")
                break
    return {
        "passed": not violations,
        "detail": (f"{len(violations)} malformed of {rebuttals} rebuttal(s)"
                   if violations else f"{rebuttals} directed rebuttal(s)"),
        "violations": violations[:20],
    }


# ── IV — concise labels ─────────────────────────────────────────────────────

def check_label_bounds(graph: Graph) -> Dict[str, Any]:
    """Invariant IV: labels are 3–7 words (see the module note on the floor)."""
    violations: List[str] = []
    labelled = 0
    for subject, _predicate, label in graph.triples((None, RDFS.label, None)):
        if not isinstance(subject, URIRef):
            continue
        labelled += 1
        words = str(label).split()
        kind = node_type(graph, subject)
        floor = _MIN_WORDS_SUMMARY_NODE if kind in _SUMMARY_NODE_TYPES else 1
        if len(words) > _MAX_WORDS_ANY_LABEL:
            violations.append(f"{short_name(subject)}: {len(words)} words (max "
                              f"{_MAX_WORDS_ANY_LABEL}) — {str(label)[:60]!r}")
        elif len(words) < floor:
            violations.append(f"{short_name(subject)}: {len(words)} word(s) "
                              f"(min {floor} for {kind}) — {str(label)[:60]!r}")
    return {
        "passed": not violations,
        "detail": (f"{len(violations)} of {labelled} label(s) out of bounds"
                   if violations else f"{labelled} label(s) within bounds"),
        "violations": violations[:20],
    }


# ── V — canonical URI normalization ─────────────────────────────────────────

def check_uri_canonicalization(graph: Graph) -> Dict[str, Any]:
    """Invariant V: every IRI lives in a canonical namespace and is well-formed.

    Flags three defects, none of which rdflib reports on its own:

    * a **drifted namespace** (``http://schema.org/`` instead of ``https://``)
      — a different node, silently splitting the graph in two;
    * an **empty local name** (``http://purl.org/ibis#``) — a node nothing can
      refer to;
    * a **local name containing whitespace** — the signature of an LLM
      interpolating a sentence into an IRI.
    """
    violations: List[str] = []
    for uri in _uris(graph):
        text = str(uri)
        canonical = normalize_namespace(uri)
        if canonical is not None:
            violations.append(f"drifted namespace: {text} → {canonical}")
            continue
        local = short_name(uri)
        if not local:
            violations.append(f"empty local name: {text}")
        elif any(char.isspace() for char in local):
            violations.append(f"whitespace in IRI: {text}")
    return {
        "passed": not violations,
        "detail": (f"{len(violations)} non-canonical IRI(s)" if violations
                   else "all IRIs canonical"),
        "violations": violations[:20],
    }


# ── VI — turn exhaustiveness ────────────────────────────────────────────────

#: A transcript may legitimately lose a turn or two to phatic noise or an
#: unattributable marker; below three quarters the extraction is truncated.
TURN_COVERAGE_FLOOR = 0.75


def _normalise_name(value: str) -> str:
    """Case- and punctuation-insensitive key for a speaker name."""
    return "".join(char for char in value.casefold() if char.isalnum())


def _act_speaker_name(graph: Graph, act) -> str:
    """The speaker's human name for a reified act, or ``""``."""
    for speaker in graph.objects(act, SCHEMA.speaker):
        if not isinstance(speaker, URIRef):
            return str(speaker)
        for predicate in (SCHEMA.name, RDFS.label):
            name = next(iter(graph.objects(speaker, predicate)), None)
            if name is not None:
                return str(name)
        return short_name(speaker)
    return ""


def _act_turn_number(act) -> int | None:
    """``ex:Turn_7`` → ``7``; any other IRI → ``None``."""
    match = re.fullmatch(r"turn[_-]?(\d+)", short_name(act), flags=re.IGNORECASE)
    return int(match.group(1)) if match else None


def _map_acts_to_turns(graph: Graph, turns, acts) -> Dict[int, Any]:
    """Deterministically bind extracted speech acts to detected turns.

    The prompt asks for ``ex:Turn_<n>`` IRIs, so the direct mapping runs
    first. Acts the model named otherwise are assigned by speaker, in turn
    order, so a non-conforming but complete extraction is still counted.
    """
    numbers = {turn.number for turn in turns}
    mapped: Dict[int, Any] = {}
    used = set()
    for act in acts:
        number = _act_turn_number(act)
        if number in numbers and number not in mapped:
            mapped[number] = act
            used.add(act)

    by_speaker: Dict[str, list] = {}
    for act in acts:
        if act in used:
            continue
        name = _act_speaker_name(graph, act)
        if name:
            by_speaker.setdefault(_normalise_name(name), []).append(act)
    for turn in turns:
        if turn.number in mapped:
            continue
        candidates = by_speaker.get(_normalise_name(turn.speaker))
        if candidates:
            mapped[turn.number] = candidates.pop(0)
    return mapped


def audit_turn_coverage(graph: Graph, corpus_text: str) -> Dict[str, Any]:
    """Invariant VI: every conversational turn is represented in the graph.

    Counts only speech acts the extraction itself produced. Acts created by
    :func:`~.constraints.restore_speech_acts` carry
    ``ex:restoredByPostProcessing`` and are repairs, not evidence that the
    model processed the turn — counting them would hide exactly the
    truncation this audit exists to catch.
    """
    turns = parse_speaking_turns(corpus_text)
    if not turns:
        return {"applicable": False, "ok": True, "detected_turns": 0,
                "extracted_acts": 0, "coverage": 1.0,
                "position_coverage": 1.0, "missing_turns": [],
                "phatic_turns": [], "dangling_positions": [],
                "positions_not_linked_to_primary": []}

    restored = set()
    for act in graph.subjects(RDF.type, EX.SpeechAct):
        if list(graph.triples((act, EX.restoredByPostProcessing, None))):
            restored.add(act)
    extracted = sorted(
        (act for act in graph.subjects(RDF.type, EX.SpeechAct)
         if act not in restored),
        key=str,
    )
    mapped = _map_acts_to_turns(graph, turns, extracted)

    phatic = {
        number for number, act in mapped.items()
        if list(graph.triples((act, EX.phatic, None)))
    }
    positionable = [turn.number for turn in turns
                    if turn.number in mapped and turn.number not in phatic]
    with_position = [
        number for number in positionable
        if list(graph.objects(mapped[number], IBIS.asserts))
    ]

    positions = (
        set(graph.subjects(RDF.type, IBIS.Position))
        | set(graph.subjects(RDF.type, AIF["I-node"]))
    ) - set(graph.subjects(RDF.type, IBIS.Issue))
    dangling = []
    for position in positions:
        asserted = any(
            (person, RDF.type, SCHEMA.Person) in graph
            for person in graph.subjects(IBIS.asserts, position)
        )
        responsive = bool(list(graph.objects(position, IBIS.respondsTo)))
        if not asserted or not responsive:
            dangling.append(position)

    issues = sorted(set(graph.subjects(RDF.type, IBIS.Issue)), key=str)
    primary = issues[0] if issues else None
    unlinked_primary = [
        position for position in positions
        if primary is not None
        and (position, IBIS.respondsTo, primary) not in graph
    ]

    detected = len(turns)
    coverage = len(mapped) / detected
    position_coverage = (len(with_position) / len(positionable)
                         if positionable else 1.0)
    missing = sorted(turn.number for turn in turns
                     if turn.number not in mapped)
    return {
        "applicable": True,
        "detected_turns": detected,
        "extracted_acts": len(mapped),
        "coverage": round(coverage, 4),
        "position_coverage": round(position_coverage, 4),
        "missing_turns": missing,
        "phatic_turns": sorted(phatic),
        "dangling_positions": sorted(str(node) for node in dangling),
        "primary_issue": str(primary) if primary is not None else None,
        "positions_not_linked_to_primary": sorted(
            str(node) for node in unlinked_primary),
        "ok": (coverage >= TURN_COVERAGE_FLOOR
               and position_coverage >= TURN_COVERAGE_FLOOR
               and not dangling),
    }


#: The five checks in order, with the id and name used in reports and docs.
CHECKS = (
    ("I", "Single-component connectivity", check_connectivity),
    ("II", "Phatic noise purge", check_phatic_noise),
    ("III", "Directed rebuttals", check_directed_rebuttals),
    ("IV", "Concise labels (3–7 words)", check_label_bounds),
    ("V", "Canonical URI normalization", check_uri_canonicalization),
)


def verify_invariants(ttl: str, source_text: str = "") -> Dict[str, Any]:
    """Run the five invariant checks over a Turtle document.

    When ``source_text`` is supplied and it parses as dialogue, Invariant VI
    additionally audits turn exhaustiveness: every detected turn must be
    represented by an extracted speech act, and every Position must carry an
    asserting Person and a ``ibis:respondsTo`` edge.

    Returns ``{"ok", "triples", "invariants": [...], "failed": [...]}``, or
    ``{"ok": False, "error": ...}`` when the document does not parse — an
    unparseable graph has no structure to check, and saying so is more useful
    than five meaningless verdicts.
    """
    import rdflib

    graph = rdflib.Graph()
    try:
        graph.parse(data=ttl, format="turtle")
    except Exception as exc:
        return {"ok": False, "error": f"Turtle did not parse: {exc}"}

    results = []
    for invariant_id, name, check in CHECKS:
        verdict = check(graph)
        results.append({"id": invariant_id, "name": name, **verdict})

    turn_audit = None
    if source_text:
        turn_audit = audit_turn_coverage(graph, source_text)
        if turn_audit["applicable"]:
            violations = []
            if turn_audit["coverage"] < TURN_COVERAGE_FLOOR:
                violations.append(
                    f"only {turn_audit['extracted_acts']} of "
                    f"{turn_audit['detected_turns']} turns have an extracted "
                    f"speech act (floor {TURN_COVERAGE_FLOOR:.0%})")
            if turn_audit["position_coverage"] < TURN_COVERAGE_FLOOR:
                violations.append(
                    "substance-bearing turns without an asserted Position: "
                    f"{turn_audit['position_coverage']:.0%} coverage")
            for uri in turn_audit["dangling_positions"]:
                violations.append(f"dangling Position: {uri}")
            results.append({
                "id": "VI",
                "name": "Turn exhaustiveness",
                "passed": not violations,
                "detail": (f"{turn_audit['extracted_acts']}/"
                           f"{turn_audit['detected_turns']} turns represented"
                           if not violations else
                           f"{len(violations)} turn-coverage defect(s)"),
                "violations": violations[:20],
            })

    failed = [r["id"] for r in results if not r["passed"]]
    report = {
        "ok": not failed,
        "triples": len(graph),
        "invariants": results,
        "failed": failed,
    }
    if turn_audit is not None:
        report["turn_audit"] = turn_audit
    return report


def summarize(report: Dict[str, Any]) -> str:
    """One line for a log or a synthesis note. Never raises."""
    if "error" in report:
        return f"invariant check skipped ({report['error']})"
    if report.get("ok"):
        ids = [item["id"] for item in report.get("invariants", [])]
        span = "I–VI" if "VI" in ids else "I–V"
        return f"invariants {span} hold ({report.get('triples', 0)} triples)"
    return "invariant violations: " + ", ".join(report.get("failed", []))


# ── Invariant verification as the UI consumes it ────────────────────────────

def health_fields(ttl: str, graph: Graph | None = None,
                  genre: DiscourseGenre | str | None = None) -> Dict[str, Any]:
    """Invariant summary in the shape the Studio's health panel expects.

    Distinct from :func:`verify_invariants` on purpose. ``verify_invariants``
    is this repository's *own* structural reading of the five invariants and
    runs with nothing but rdflib. ``health_fields`` is the **presentation
    adapter**: it asks Digital_Humanities' analytics engine
    (``src.analytics.health_diagnostics``) for the deliberative-health numbers
    the frontend renders — connectivity ratio, fragmentation index,
    procedural equality — and reshapes them to the ``HealthReport`` interface
    in ``frontend/src/api.ts``.

    The two are complementary, not duplicates: the invariants say whether the
    *document* is well-formed; the health report says whether the *debate* it
    describes is healthy. Failures are reported as ``{"error": ...}`` so a
    diagnostics outage degrades the panel instead of failing the request.

    ``graph`` is the document already parsed by a caller that needs a graph
    anyway — :func:`~talos_src.core.discourse_graph.evaluate_presets` — so the
    batch path does not parse the same Turtle twice. Callers holding only a
    string may omit it.

    ``procedural_equality`` is the exception to "reshapes them":
    ``graph_health_report`` does not return it, so it is computed here from
    the same engine's :func:`compute_procedural_equality`. It was reported as
    an em dash for as long as the panel has existed. If the engine ever starts
    returning the key itself, the ``"—"`` check below retires this fallback
    without a code change. A graph the Gini cannot be taken over still reports
    the em dash, and the two documented ``1.0`` defaults (no speech acts at
    all; a single speaker) pass through as the numbers they are.

    ``genre`` relaxes the one metric that does not apply to a single-voice
    document. A resolution or a statement has no speaker turn-taking, so floor
    time cannot be unequal by construction: those genres report the numeric
    ``1.0`` directly instead of invoking the engine and logging that it found
    no speech acts. The keyword is optional and validated by
    :func:`~.triage.coerce_genre`; an unknown value falls back to the normal
    computation.
    """
    try:
        from src.analytics.health_diagnostics import (  # Digital_Humanities
            compute_procedural_equality,
            graph_health_report,
        )

        rep = graph_health_report(ttl)
        siloing = rep.get("siloing", {})
        fields = {
            "connectivity_ratio": rep.get("connectivity_ratio", "—"),
            "fragmentation_index": rep.get("fragmentation_index", "—"),
            "siloed_components": siloing.get("siloed_components", "—"),
            "procedural_equality": rep.get("procedural_equality", "—"),
            "is_healthy": bool(siloing.get("is_healthy", False)),
            "health_verdict": str(rep.get("health_verdict", "—")),
        }
        resolved_genre = coerce_genre(genre)
        single_source = resolved_genre in (
            DiscourseGenre.SINGLE_INSTITUTIONAL_RESOLUTION,
            DiscourseGenre.SINGLE_POSITION_STATEMENT,
        )
        if single_source:
            fields["procedural_equality"] = 1.0
        elif fields["procedural_equality"] == "—":
            fields["procedural_equality"] = _procedural_equality(
                ttl, graph, compute_procedural_equality)
        return fields
    except Exception as exc:
        logger.warning("[health] diagnostics failed: %s", exc)
        return {"error": f"Diagnostics failed: {exc}"}


def _procedural_equality(ttl: str, graph: Graph | None, compute) -> Any:
    """``1 − Gini`` of floor time, or the em dash when it cannot be taken.

    The engine's function takes a parsed :class:`rdflib.Graph`, not a Turtle
    string. A caller that already parsed one passes it in; a caller holding
    only a string gets it parsed here. A document that will not parse leaves
    the field at its em dash rather than failing the whole panel: the other
    five numbers are still worth showing, and this one is the newest arrival.
    """
    if graph is None:
        try:
            graph = Graph()
            graph.parse(data=ttl, format="turtle")
        except Exception as exc:
            logger.warning("[health] procedural equality skipped: %s", exc)
            return "—"

    try:
        reported = compute(graph)
    except Exception as exc:
        logger.warning("[health] procedural equality failed: %s", exc)
        return "—"

    if not isinstance(reported, dict) or "procedural_equality" not in reported:
        return "—"
    return reported["procedural_equality"]
