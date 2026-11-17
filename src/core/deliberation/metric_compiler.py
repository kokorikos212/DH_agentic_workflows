"""Compile a completed deliberation run into its metric-bearing Turtle graph.

The engine's ``conversation.ttl`` is an IBIS/AIF graph of the debate: an
Issue, one Position per turn, the ``schema:Person`` who asserted it and the
turn's reply. The six preset queries in
:mod:`~talos_src.core.discourse_graph.sparql` read more than that:

* ``Ti`` joins reified ``ex:SpeechAct`` turns carrying ``schema:speaker`` and
  ``ex:durationSeconds``; the conversation graph has no speech acts at all.
* ``W_hub`` ranks ``skos:Concept`` hubs; the conversation graph records the
  target concept as a literal on each turn.
* ``D_nd`` requires every competing position to respond to the root Issue;
  the conversation graph records each turn's own ``respondsTo`` target, which
  is often another turn rather than the Issue.

This module reads the run folder's ``conversation.ttl``, ``timings.json`` and
``run.json`` and writes ``conversation_metrics.ttl``: the conversation graph
plus exactly the triples the presets need, with the source graph preserved.
It never invents a quality score — in particular it does not write a default
``ex:justificationWeight`` for positions whose supporting evidence (the
``schema:isBasedOn`` edges of Increment 2) does not exist yet. A missing
weight is a fact the metrics report as absent; ``0`` would be a fabricated
judgement.

Duration policy
---------------
``ex:durationSeconds`` is derived from the turn's ``turn_total_ms`` in
``timings.json`` (seconds = ms / 1000). ``turn_total_ms`` is the engine's
measured wall time for the whole turn and is the quantity the run's own
Turtle already publishes as ``talos:turnDurationMs``. It is a turn-duration
proxy, not a transcript annotation. A turn with no timing report still gets
its SpeechAct, carrying ``0`` seconds: the speaker did speak, and the missing
measurement is not grounds for dropping the turn from ``Ti``.

The compiler is deliberately read-only with respect to every other artifact;
it writes one file and returns its path.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Optional
from urllib.parse import quote

from rdflib import Graph, Literal, Namespace, URIRef
from rdflib.namespace import RDF, RDFS, XSD

from ..discourse_graph.ontology import (
    CONCEPT_CLASS,
    DURATION_SECONDS,
    IBIS,
    PROV,
    SCHEMA,
    SPEAKER_PREDICATE,
    SPEECH_ACT_CLASS,
    bind_prefixes,
)

__all__ = ["METRICS_NAME", "MetricCompileError", "compile_run_metrics"]

GRAPH_NAME = "conversation.ttl"
TIMINGS_NAME = "timings.json"
RUN_NAME = "run.json"
METRICS_NAME = "conversation_metrics.ttl"

#: The engine's run-scoped namespace. ``conversation.ttl`` binds it as
#: ``run:``.
RUN_BASE = "https://talos.local/run/"
TALOS = Namespace("http://talos.ai/ontology/deliberation#")

_MS_PER_SECOND = 1000.0


class MetricCompileError(Exception):
    """The run folder cannot be compiled into a metric graph."""


def compile_run_metrics(run_dir: Path) -> Path:
    """Write ``conversation_metrics.ttl`` beside the run's artifacts."""
    run_dir = Path(run_dir)
    conversation_ttl = (run_dir / GRAPH_NAME).read_text(encoding="utf-8")
    timings = _read_json(run_dir / TIMINGS_NAME)
    run = _read_json(run_dir / RUN_NAME)

    graph = _parse_conversation(conversation_ttl)
    run_namespace = _run_namespace(run)
    graph.bind("run", run_namespace)
    graph.bind("talos", TALOS)
    timings_by_turn = _timing_by_turn(timings)
    _add_speech_acts(graph, run_namespace, timings_by_turn)
    _add_concepts(graph, run_namespace)
    _add_universal_responses(graph, run_namespace)
    bind_prefixes(graph)

    output = run_dir / METRICS_NAME
    output.write_text(graph.serialize(format="turtle"), encoding="utf-8")
    return output


# ── vocabulary helpers ───────────────────────────────────────────────────────

def _run_namespace(run: Mapping[str, Any]) -> Namespace:
    run_id = str(run.get("run_id") or "").strip()
    if not run_id:
        raise MetricCompileError(f"{RUN_NAME} is missing run_id")
    return Namespace(f"{RUN_BASE}{quote(run_id, safe='')}/")


def _timing_by_turn(timings: Mapping[str, Any]) -> dict:
    """Index ``timings.json``'s per-turn reports by turn number."""
    by_turn: dict = {}
    for entry in timings.get("turns") or ():
        if not isinstance(entry, Mapping) or "turn" not in entry:
            continue
        try:
            by_turn[int(entry["turn"])] = entry
        except (TypeError, ValueError):
            continue
    return by_turn


def _turn_index(graph: Graph, turn: URIRef) -> Optional[int]:
    """The turn number the engine stamped, if the graph carries one."""
    value = next(graph.objects(turn, TALOS.turnNumber), None)
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _turn_positions(graph: Graph) -> list:
    """Every Position or numbered turn, ordered by turn number."""
    positions = set(graph.subjects(RDF.type, IBIS.Position))
    positions.update(graph.subjects(TALOS.turnNumber, None))
    return sorted(
        positions,
        key=lambda node: (
            _turn_index(graph, node) is None,
            _turn_index(graph, node) or 0,
            str(node)))


def _existing_speech_act(graph: Graph, turn: URIRef) -> Optional[URIRef]:
    acts = sorted(
        (act for act in graph.subjects(IBIS.asserts, turn)
         if (act, RDF.type, SPEECH_ACT_CLASS) in graph),
        key=str)
    return acts[0] if acts else None


def _speaker(graph: Graph, turn: URIRef) -> Optional[URIRef]:
    """The ``schema:Person`` who asserted the turn, without inventing one."""
    people = sorted(
        (person for person in graph.subjects(IBIS.asserts, turn)
         if (person, RDF.type, SCHEMA.Person) in graph),
        key=str)
    return people[0] if people else None


def _duration_seconds(timing: Optional[Mapping[str, Any]]) -> float:
    """``turn_total_ms`` in seconds; a missing report contributes zero."""
    if not timing:
        return 0.0
    try:
        return max(0.0, float(timing.get("turn_total_ms")) / _MS_PER_SECOND)
    except (TypeError, ValueError):
        return 0.0


def _seconds_literal(seconds: float) -> Literal:
    text = f"{seconds:.3f}".rstrip("0").rstrip(".")
    return Literal(text or "0", datatype=XSD.float)


def _add_speech_acts(graph: Graph, run: Namespace,
                     timings_by_turn: Mapping[int, Mapping[str, Any]]) -> None:
    """Give every measured turn the ``ex:SpeechAct`` node Ti joins over."""
    for turn in _turn_positions(graph):
        index = _turn_index(graph, turn)
        timing = timings_by_turn.get(index) if index is not None else None
        speaker = _speaker(graph, turn)
        if speaker is None:
            continue
        act = _existing_speech_act(graph, turn)
        if act is None:
            if index is None:
                # No turn number means no place in the run's turn sequence.
                continue
            act = run[f"speech_act_{index:03d}"]
        graph.add((act, RDF.type, SPEECH_ACT_CLASS))
        graph.add((act, RDF.type, PROV.Activity))
        graph.add((act, IBIS.asserts, turn))
        if not list(graph.objects(act, SPEAKER_PREDICATE)):
            graph.add((act, SPEAKER_PREDICATE, speaker))
        if not list(graph.objects(act, DURATION_SECONDS)):
            graph.add((act, DURATION_SECONDS,
                       _seconds_literal(_duration_seconds(timing))))


# ── target concepts: W_hub ──────────────────────────────────────────────────

def _target_concepts(graph: Graph, turn: URIRef) -> list:
    """The turn's target-concept literals."""
    return sorted({
        str(value).strip()
        for value in graph.objects(turn, TALOS.targetConcept)
        if str(value).strip()
    })


def _concept_for(graph: Graph, run: Namespace, label: str) -> URIRef:
    """Reuse a labelled Concept, else mint one scoped to this run."""
    for concept in sorted(graph.subjects(RDF.type, CONCEPT_CLASS), key=str):
        if Literal(label) in graph.objects(concept, RDFS.label):
            return concept
    concept = run[quote(f"concept_{label}", safe="")]
    graph.add((concept, RDF.type, CONCEPT_CLASS))
    graph.add((concept, RDFS.label, Literal(label)))
    return concept


def _add_concepts(graph: Graph, run: Namespace) -> None:
    """Turn the target-concept literal into the hub node W_hub ranks."""
    for turn in _turn_positions(graph):
        for label in _target_concepts(graph, turn):
            graph.add((turn, SCHEMA.about, _concept_for(graph, run, label)))


# ── universal response edges: D_nd ──────────────────────────────────────────

def _root_issue(graph: Graph, run: Namespace) -> URIRef:
    """The run's Issue: ``run:topic`` when present, else the graph's Issue."""
    candidates = sorted(set(graph.subjects(RDF.type, IBIS.Issue)), key=str)
    preferred = URIRef(str(run["topic"]))
    if preferred in candidates:
        return preferred
    return candidates[0] if candidates else preferred


def _add_universal_responses(graph: Graph, run: Namespace) -> None:
    """Every Position responds to the root Issue, not only to its own target.

    The conversation graph writes each turn's chosen ``relation`` to the turn
    or ``topic`` it answers. ``D_nd`` compares competing positions that *both*
    respond to the Issue, so a turn answering another turn disappears unless
    the Issue edge is added.
    """
    issue = _root_issue(graph, run)
    for turn in _turn_positions(graph):
        if (turn, RDF.type, IBIS.Position) in graph:
            graph.add((turn, IBIS.respondsTo, issue))


def _parse_conversation(text: str) -> Graph:
    graph = Graph()
    try:
        graph.parse(data=text, format="turtle")
    except Exception as exc:  # rdflib parser errors are not one class
        raise MetricCompileError(
            f"{GRAPH_NAME} is not valid Turtle: {exc}") from exc
    return graph


def _read_json(path: Path) -> Mapping[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise MetricCompileError(
            f"{path.name} is not valid JSON: {exc}") from exc
    if not isinstance(data, Mapping):
        raise MetricCompileError(f"{path.name} must contain a JSON object")
    return data
