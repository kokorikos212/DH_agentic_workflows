"""Render every deliberation artifact, parse the private log and store a run.

Four deterministic renderers produce the public Obsidian canvas, the Markdown
transcript, the run-scoped Turtle graph and each persona's private log. They
are pure functions of their arguments: the only timestamp ever written is the
explicit ``updated`` value, so two calls with the same inputs return identical
bytes. Private notes and agent system prompts never reach a public artifact.

:func:`create_run_directory` and :class:`ArtifactStore` own the run folder.
Every write goes through a sibling temporary file, ``fsync`` and
``os.replace``, so Obsidian never reads a half-written note. Only the
``timings.json`` report tolerates a write failure (a warning); every other
failure raises :class:`ArtifactWriteError`.
"""

from __future__ import annotations

import datetime as _datetime
import hashlib
import json
import os
import re
import secrets
import tempfile
from dataclasses import asdict, dataclass
from decimal import Decimal
from pathlib import Path
from typing import (
    Any,
    Callable,
    Dict,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
)
from urllib.parse import quote

import frontmatter
import yaml
from rdflib import Graph, Literal, Namespace, URIRef
from rdflib.namespace import RDF, RDFS, XSD

from .prompts import system_prompt_sha256
from .timing import CallTiming, RunTiming, TurnTiming
from .types import (
    EVIDENCE_LINK_WEIGHT,
    AgentProfile,
    ArtifactWriteError,
    DeliberationOptions,
    DeliberationScheme,
    PersonalEntry,
    PersonalLogParseError,
    RosterResolution,
    TurnRecord,
)

__all__ = [
    "ArtifactStore",
    "PersonalLogEntry",
    "PersonalLogView",
    "create_run_directory",
    "generate_run_id",
    "parse_personal_log",
    "render_canvas",
    "render_personal_log",
    "render_transcript",
    "render_turtle",
]

IBIS = Namespace("http://purl.org/ibis#")
AIF = Namespace("http://www.arg.tech/aif#")
SCHEMA = Namespace("https://schema.org/")
SKOS = Namespace("http://www.w3.org/2004/02/skos/core#")
EX = Namespace("http://example.org/ontology/")
TALOS = Namespace("http://talos.ai/ontology/deliberation#")

RUN_BASE = "https://talos.local/run/"
EVIDENCE_BASE = "https://talos.local/evidence/"

#: §10.1 layout: three columns 620 px apart, rows 600 px apart.
_COLUMNS = 3
_COLUMN_STEP = 620
_ROW_STEP = 600
_TURN_ORIGIN = (-100, -100)
_TOPIC_POSITION = (520, -440)
_TURN_SIZE = (420, 300)
_TOPIC_SIZE = (460, 220)

_PERSONAL_LOG_TYPE = "personal-deliberation-log"
_PERSONAL_FIELDS = (
    "Public claim", "Relation", "Targets", "My stance", "Fallback",
    "Private note",
)
_FIELD_RE = re.compile(
    r"^\*\*(Public claim|Relation|Targets|My stance|Aspect|Fallback|"
    r"Private note):\*\*\s?(.*)$")
_TURN_HEADING_RE = re.compile(r"^## Turn (\d{3}) — (.+)$", re.MULTILINE)
_TURN_HEADING_LINE_RE = re.compile(r"## Turn (\d{3}) — (.+)$")
_RDF_HEADING_RE = re.compile(r"^## RDF snapshot\s*$", re.MULTILINE)
# Both fences are anchored to line starts: a private note may contain a
# backtick fence inline inside a serialized Turtle literal.
_TURTLE_FENCE_RE = re.compile(
    r"^[ \t]*```turtle[ \t]*\r?\n(.*?)^[ \t]*```[ \t]*\r?$",
    re.DOTALL | re.MULTILINE)
_BACKTICK_RE = re.compile(r"`([^`]+)`")
_RELATION_PREFIXES = {"ibis": IBIS, "aif": AIF, "schema": SCHEMA}
_REQUIRED_METADATA = (
    "type", "run_id", "agent_id", "label", "topic", "turns_observed",
    "updated",
)


# ── shared formatting ────────────────────────────────────────────────────────

def _normalize(value: Any) -> str:
    """Collapse every whitespace run to one space, so a field stays one line."""
    return " ".join(str(value).split())


def _metadata_text(value: Any) -> str:
    """Read a frontmatter scalar as text.

    PyYAML resolves an unquoted ISO timestamp (the §10.4 spelling) to a
    ``datetime``; the §11.6 response wants the original ``...Z`` text.
    """
    if isinstance(value, _datetime.datetime):
        if value.tzinfo is None:
            value = value.replace(tzinfo=_datetime.timezone.utc)
        return value.astimezone(
            _datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    if isinstance(value, _datetime.date):
        return value.isoformat()
    return str(value)


def _line(label: str, value: str) -> str:
    return f"{label} {value}".rstrip()


def _flag(value: bool) -> str:
    return "yes" if value else "no"


def _human_ms(value: Any) -> str:
    """Canvas/transcript durations: one decimal, whole numbers left bare."""
    number = round(float(value), 1)
    if number == int(number):
        return str(int(number))
    return f"{number:.1f}"


def _dec_ms(value: Any) -> Literal:
    return Literal(Decimal(str(round(float(value), 1))))


def _dec_rate(value: Any) -> Literal:
    return Literal(Decimal(str(round(float(value), 2))))


def _turn_id(index: int) -> str:
    return f"turn_{int(index):03d}"


def _run_namespace(run_id: str) -> Namespace:
    return Namespace(f"{RUN_BASE}{quote(str(run_id), safe='')}/")


def _agent_uri(run: Namespace, agent_id: str):
    return run[f"agent_{quote(str(agent_id), safe='')}"]


def _turn_uri(run: Namespace, index: int):
    return run[_turn_id(index)]


def _target_uri(run: Namespace, target: str):
    return run[quote(str(target), safe="")]


def evidence_uri(chunk_id: str) -> URIRef:
    """The deterministic, run-independent URI for one verified record."""
    return URIRef(EVIDENCE_BASE + quote(str(chunk_id), safe=""))


def _weight_literal(value: float) -> Literal:
    return Literal(str(float(value)), datatype=XSD.float)


def _relation_uri(relation: str):
    prefix, separator, local = str(relation).partition(":")
    namespace = _RELATION_PREFIXES.get(prefix)
    if not separator or not local or namespace is None:
        raise ValueError(f"unsupported deliberation relation: {relation!r}")
    return namespace[local]


def _target_label(target: str, labels: Mapping[str, str]) -> str:
    """§10.1 target wording: ``topic`` → Topic, ``turn_NNN`` → Turn NNN — label."""
    if target == "topic":
        return "Topic"
    match = re.fullmatch(r"turn_(\d{3})", str(target))
    if match is None:
        return str(target)
    label = labels.get(str(target))
    return (f"Turn {match.group(1)} — {label}" if label
            else f"Turn {match.group(1)}")


def _timing_map(timings: Sequence[TurnTiming]) -> Dict[int, TurnTiming]:
    return {timing.turn: timing for timing in timings}


def _timing_for(timings: Mapping[int, TurnTiming], index: int) -> TurnTiming:
    """Timings are keyed by ``TurnTiming.turn``; a missing one renders zeros."""
    timing = timings.get(index)
    if timing is not None:
        return timing
    return TurnTiming(
        turn=index,
        agent_id="",
        active_ms=0.0,
        validation_ms=0.0,
        commit_ms=0.0,
        self_observation_ms=0.0,
        observer_wall_ms=0.0,
        turn_total_ms=0.0,
        unaccounted_ms=0.0,
        reply_chars=0,
        active_attempts=(),
        observer_calls=(),
    )


def _reply_block(text: str) -> str:
    return "\n".join(
        f"> {line}" if line else ">" for line in str(text).splitlines()
    ) or ">"


def _usage_reported(call: CallTiming) -> bool:
    return (call.prompt_tokens is not None
            and call.completion_tokens is not None
            and call.total_tokens is not None)


def _run_tokens(timings: Sequence[TurnTiming],
                token_accounting: str) -> Dict[str, Any]:
    """The §10.3 run token block, with Task 6's strict/partial rules.

    ``summary`` carries no prompt/completion sums, so they are rebuilt from
    every ``CallTiming`` here. Strict publishes only a complete triple;
    partial publishes the reported-call sums and stays visibly incomplete.
    """
    calls = [
        call
        for timing in timings
        for call in timing.active_attempts + timing.observer_calls
    ]
    reported = [call for call in calls if _usage_reported(call)]
    missing = len(calls) - len(reported)
    complete = bool(calls) and missing == 0
    if token_accounting == "partial":
        publish = bool(reported)
    else:
        publish = bool(calls) and missing == 0
    if publish:
        prompt = sum(call.prompt_tokens for call in reported)
        completion = sum(call.completion_tokens for call in reported)
        total = sum(call.total_tokens for call in reported)
    else:
        prompt = completion = total = None
    return {
        "prompt": prompt,
        "completion": completion,
        "total": total,
        "complete": complete,
        "reported_calls": len(reported),
        "missing_calls": missing,
    }


def _turn_tokens(timing: TurnTiming) -> Tuple[int, int]:
    """Per-turn ``(provider_calls, total_tokens)``; totals are strict-only."""
    calls = timing.active_attempts + timing.observer_calls
    if calls and all(_usage_reported(call) for call in calls):
        total = sum(call.total_tokens for call in calls)
    else:
        total = None
    return len(calls), total


# ── canvas ───────────────────────────────────────────────────────────────────

def _canvas_topic_text(topic: str, scheme_rel_path: str,
                       turn_count: int) -> str:
    return "\n".join([
        "# Deliberation Topic",
        "",
        topic,
        "",
        f"**Scheme:** `{scheme_rel_path}`",
        f"**Committed turns:** {turn_count}",
    ])


def _canvas_turn_text(record: TurnRecord, timing: TurnTiming,
                      labels: Mapping[str, str], max_chars: int) -> str:
    limit = record.max_chars or max_chars
    responds_to = ", ".join(
        _target_label(target, labels)
        for target in dict.fromkeys(record.responds_to))
    return "\n".join([
        f"### [Turn {record.index:03d}] {record.label}",
        "",
        f"**Speaker:** {record.label}",
        f"**Move:** {record.move}",
        f"**Target Concept:** {record.target_concept}",
        f"**Primary Ontology:** {record.ontology_hint}",
        _line("**Responds To:**", responds_to),
        f"**Relation:** `{record.relation}`",
        *([_line("**Aspect:**", record.aspect)] if record.aspect else []),
        f"Characters: {record.char_count} / {limit}",
        "",
        "**Idea Description:**",
        "",
        record.reply,
        "",
        "---",
        f"*Active {_human_ms(timing.active_ms)} ms · "
        f"Observers {_human_ms(timing.observer_wall_ms)} ms · "
        f"Total {_human_ms(timing.turn_total_ms)} ms*",
    ])


def render_canvas(*, run_id: str, topic: str, scheme_rel_path: str,
                  records: Sequence[TurnRecord],
                  timings: Sequence[TurnTiming],
                  max_chars: int) -> Dict[str, Any]:
    """The §10.1 ``conversation.canvas`` document.

    ``run_id`` is part of the stable renderer interface (the store is
    run-scoped); the topic card itself carries the topic, scheme path and
    committed turn count instead of repeating the run id.
    """
    labels = {_turn_id(record.index): record.label for record in records}
    timings_by_turn = _timing_map(timings)

    nodes = [{
        "id": "topic",
        "type": "text",
        "text": _canvas_topic_text(topic, scheme_rel_path, len(records)),
        "x": _TOPIC_POSITION[0],
        "y": _TOPIC_POSITION[1],
        "width": _TOPIC_SIZE[0],
        "height": _TOPIC_SIZE[1],
    }]
    for record in records:
        node_id = _turn_id(record.index)
        position = int(record.index) - 1
        nodes.append({
            "id": node_id,
            "type": "text",
            "text": _canvas_turn_text(
                record, _timing_for(timings_by_turn, record.index), labels,
                max_chars),
            "x": _TURN_ORIGIN[0] + _COLUMN_STEP * (position % _COLUMNS),
            "y": _TURN_ORIGIN[1] + _ROW_STEP * (position // _COLUMNS),
            "width": _TURN_SIZE[0],
            "height": _TURN_SIZE[1],
        })

    edges = []
    for record in records:
        from_node = _turn_id(record.index)
        for target in dict.fromkeys(record.responds_to):
            edges.append({
                "id": f"edge_{from_node}_{target}",
                "fromNode": from_node,
                "toNode": target,
                "label": record.relation,
            })

    return {"nodes": nodes, "edges": edges}


# ── transcript ───────────────────────────────────────────────────────────────

def _token_line(summary: Mapping[str, Any]) -> str:
    reported = summary["token_reported_calls"]
    calls = summary["provider_calls"]
    missing = summary["token_missing_calls"]
    total = summary["total_tokens"]
    counts = f"{reported} reported of {calls} calls, {missing} missing"
    if total is not None and summary["tokens_complete"]:
        return f"- Tokens: complete — {total} total ({counts})"
    if total is not None:
        return f"- Tokens: partial — {total} total ({counts})"
    return f"- Tokens: not reported ({counts})"


def render_transcript(*, run_id: str, topic: str, scheme_rel_path: str,
                      max_chars: int, options: DeliberationOptions,
                      records: Sequence[TurnRecord],
                      timings: Sequence[TurnTiming],
                      summary: Mapping[str, Any]) -> str:
    """The §10.2 human-readable transcript, private stances excluded."""
    timings_by_turn = _timing_map(timings)
    lines = [
        f"# Deliberation — {topic}",
        f"- Run: {run_id}",
        f"- Scheme: {scheme_rel_path}",
        f"- Max response length: {max_chars} characters",
        f"- Observer roster: {options.observer_roster}",
        f"- On disconnect: {options.on_disconnect}",
        f"- Token accounting: {options.token_accounting}",
    ]

    for record in records:
        timing = _timing_for(timings_by_turn, record.index)
        limit = record.max_chars or max_chars
        ontology = ", ".join(
            f"`{term.strip()}`" for term in record.ontology_hint.split(",")
            if term.strip())
        lines.extend([
            "",
            f"## Turn {record.index:03d} — {record.label}",
            f"- Move: {record.move}",
            f"- Target concept: {record.target_concept}",
            _line("- Primary ontology hint:", ontology),
            "- Responds to: "
            + ", ".join(dict.fromkeys(record.responds_to)),
            f"- Relation: `{record.relation}`",
            *([f"- Aspect: {record.aspect}"] if record.aspect else []),
            f"- Characters: {record.char_count} / {limit}",
            f"- Truncated: {_flag(record.truncated)}",
            f"- Active: {_human_ms(timing.active_ms)} ms · "
            f"Observers: {_human_ms(timing.observer_wall_ms)} ms · "
            f"Turn total: {_human_ms(timing.turn_total_ms)} ms",
            "",
            _reply_block(record.reply),
        ])

    lines.extend([
        "",
        "## Timing",
        "",
        f"- Duration: {_human_ms(summary['duration_ms'])} ms",
        f"- Setup: {_human_ms(summary['setup_ms'])} ms",
        f"- Turns: {_human_ms(summary['turns_ms'])} ms",
        f"- Teardown: {_human_ms(summary['teardown_ms'])} ms",
        f"- Active model time: {_human_ms(summary['active_ms'])} ms",
        f"- Observer wall time: {_human_ms(summary['observer_wall_ms'])} ms",
        "- Observer compute time: "
        f"{_human_ms(summary['observer_compute_ms'])} ms",
        f"- Provider calls: {summary['provider_calls']}",
        f"- Retries: {summary['retries']}",
        _token_line(summary),
        "",
        "| Turn | Speaker | Active ms | Observer wall ms | Total ms |",
        "| --- | --- | --- | --- | --- |",
    ])
    for record in records:
        timing = _timing_for(timings_by_turn, record.index)
        lines.append(
            f"| {_turn_id(record.index)} | {record.label} "
            f"| {_human_ms(timing.active_ms)} "
            f"| {_human_ms(timing.observer_wall_ms)} "
            f"| {_human_ms(timing.turn_total_ms)} |")

    return "\n".join(lines) + "\n"


# ── Turtle ───────────────────────────────────────────────────────────────────

def _turtle_graph(run: Namespace) -> Graph:
    graph = Graph()
    graph.bind("ibis", IBIS)
    graph.bind("aif", AIF)
    graph.bind("schema", SCHEMA)
    graph.bind("skos", SKOS)
    graph.bind("ex", EX)
    graph.bind("evidence", Namespace(EVIDENCE_BASE))
    graph.bind("talos", TALOS)
    graph.bind("rdfs", RDFS)
    graph.bind("run", run)
    return graph


def render_turtle(*, run_id: str, topic: str,
                  profiles: Sequence[AgentProfile],
                  records: Sequence[TurnRecord],
                  timings: Sequence[TurnTiming],
                  summary: Mapping[str, Any],
                  options: DeliberationOptions) -> str:
    """The §10.3 run-scoped graph: topic, agents, turns and run timing."""
    run = _run_namespace(run_id)
    graph = _turtle_graph(run)
    timings_by_turn = _timing_map(timings)

    graph.add((run.topic, RDF.type, IBIS.Issue))
    graph.add((run.topic, RDFS.label, Literal(topic)))

    for profile in profiles:
        agent = _agent_uri(run, profile.agent_id)
        graph.add((agent, RDF.type, SCHEMA.Person))
        graph.add((agent, RDFS.label, Literal(profile.label)))
        graph.add((agent, TALOS.agentId, Literal(profile.agent_id)))

    for record in records:
        timing = _timing_for(timings_by_turn, record.index)
        turn = _turn_uri(run, record.index)
        agent = _agent_uri(run, record.agent_id)
        provider_calls, total_tokens = _turn_tokens(timing)

        graph.add((turn, RDF.type, IBIS.Position))
        graph.add((turn, RDF.type, AIF["I-node"]))
        graph.add((turn, RDFS.label,
                   Literal(f"Turn {record.index:03d} — {record.label}")))
        graph.add((turn, AIF.claimText, Literal(record.reply)))
        graph.add((turn, TALOS.turnNumber, Literal(int(record.index))))
        graph.add((turn, TALOS.dialecticalMove, Literal(record.move)))
        graph.add((turn, TALOS.targetConcept,
                   Literal(record.target_concept)))
        graph.add((turn, TALOS.primaryOntology,
                   Literal(record.ontology_hint)))
        graph.add((turn, TALOS.characterCount,
                   Literal(int(record.char_count))))
        graph.add((turn, TALOS.truncated, Literal(bool(record.truncated))))
        if record.aspect:
            graph.add((turn, TALOS.aspect, Literal(record.aspect)))
        graph.add((turn, TALOS.activeMs, _dec_ms(timing.active_ms)))
        graph.add((turn, TALOS.observerWallMs,
                   _dec_ms(timing.observer_wall_ms)))
        graph.add((turn, TALOS.turnDurationMs,
                   _dec_ms(timing.turn_total_ms)))
        graph.add((turn, TALOS.providerCalls, Literal(provider_calls)))
        if total_tokens is not None:
            graph.add((turn, TALOS.totalTokens, Literal(total_tokens)))
        for target in dict.fromkeys(record.responds_to):
            graph.add((turn, _relation_uri(record.relation),
                       _target_uri(run, target)))
        verified = tuple(dict.fromkeys(
            str(chunk_id).strip() for chunk_id in record.evidence_ids
            if str(chunk_id).strip()))
        for chunk_id in verified:
            evidence = evidence_uri(chunk_id)
            graph.add((evidence, RDF.type, EX.Evidence))
            graph.add((evidence, RDFS.label, Literal(chunk_id)))
            graph.add((evidence, TALOS.chunkId, Literal(chunk_id)))
            graph.add((evidence, EX.justificationWeight,
                       _weight_literal(EVIDENCE_LINK_WEIGHT)))
            graph.add((turn, SCHEMA.isBasedOn, evidence))
        if verified:
            graph.add((turn, EX.justificationWeight,
                       _weight_literal(min(
                           1.0, EVIDENCE_LINK_WEIGHT * len(verified)))))
        graph.add((agent, IBIS.asserts, turn))

    tokens = _run_tokens(timings, options.token_accounting)
    run_node = run.deliberation
    graph.add((run_node, RDF.type, TALOS.DeliberationRun))
    graph.add((run_node, RDFS.label, Literal(f"Deliberation — {topic}")))
    graph.add((run_node, TALOS.runDurationMs,
               _dec_ms(summary["duration_ms"])))
    graph.add((run_node, TALOS.setupMs, _dec_ms(summary["setup_ms"])))
    graph.add((run_node, TALOS.turnsMs, _dec_ms(summary["turns_ms"])))
    graph.add((run_node, TALOS.teardownMs, _dec_ms(summary["teardown_ms"])))
    graph.add((run_node, TALOS.activeMs, _dec_ms(summary["active_ms"])))
    graph.add((run_node, TALOS.observerWallMs,
               _dec_ms(summary["observer_wall_ms"])))
    graph.add((run_node, TALOS.observerComputeMs,
               _dec_ms(summary["observer_compute_ms"])))
    if summary.get("turns_per_minute") is not None:
        graph.add((run_node, TALOS.turnsPerMinute,
                   _dec_rate(summary["turns_per_minute"])))
    graph.add((run_node, TALOS.tokenAccounting,
               Literal(options.token_accounting)))
    graph.add((run_node, TALOS.tokensComplete, Literal(tokens["complete"])))
    graph.add((run_node, TALOS.tokensReportedCalls,
               Literal(tokens["reported_calls"])))
    graph.add((run_node, TALOS.tokensMissingCalls,
               Literal(tokens["missing_calls"])))
    if tokens["total"] is not None:
        graph.add((run_node, TALOS.promptTokens, Literal(tokens["prompt"])))
        graph.add((run_node, TALOS.completionTokens,
                   Literal(tokens["completion"])))
        graph.add((run_node, TALOS.totalTokens, Literal(tokens["total"])))

    return graph.serialize(format="turtle")


# ── personal log ─────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class PersonalLogEntry:
    """One parsed ``## Turn NNN`` section of a private log."""

    turn: int
    speaker_label: str
    public_claim: str
    relation: str
    targets: Tuple[str, ...]
    stance: str
    note: str
    fallback: bool
    aspect: Optional[str] = None


@dataclass(frozen=True)
class PersonalLogView:
    """The §11.6 read model: frontmatter fields, entries and Turtle snapshot."""

    run_id: str
    agent_id: str
    label: str
    turns_observed: int
    updated: str
    entries: Tuple[PersonalLogEntry, ...]
    rdf: str


def _targets_text(targets: Sequence[str]) -> str:
    return ", ".join(f"`{target}`" for target in targets)


def _relation_line(entry: PersonalEntry) -> str:
    value = f"`{entry.relation}`"
    if entry.targets:
        value = f"{value} -> {_targets_text(entry.targets)}"
    return _line("**Relation:**", value)


def _personal_graph(run: Namespace, profile: AgentProfile,
                    entries: Sequence[PersonalEntry]) -> Graph:
    graph = _turtle_graph(run)
    agent = _agent_uri(run, profile.agent_id)
    for entry in entries:
        turn = _turn_uri(run, entry.turn)
        graph.add((turn, RDF.type, IBIS.Position))
        graph.add((turn, RDFS.label,
                   Literal(f"Turn {entry.turn:03d} — {entry.speaker_label}")))
        graph.add((turn, TALOS.observedBy, agent))
        graph.add((turn, TALOS.publicClaim,
                   Literal(_normalize(entry.public_claim))))
        graph.add((turn, TALOS.relation, Literal(entry.relation)))
        for target in entry.targets:
            graph.add((turn, TALOS.targets, Literal(target)))
        graph.add((turn, TALOS.stance, Literal(entry.stance)))
        if entry.aspect:
            graph.add((turn, TALOS.aspect, Literal(entry.aspect)))
        graph.add((turn, TALOS.privateNote, Literal(_normalize(entry.note))))
        graph.add((turn, TALOS.fallback, Literal(bool(entry.fallback))))
    return graph


def render_personal_log(*, run_id: str, topic: str,
                        profile: AgentProfile,
                        entries: Sequence[PersonalEntry],
                        updated: str) -> str:
    """The §10.4 private log; the same entries back both body and Turtle."""
    entries = tuple(entries)
    run = _run_namespace(run_id)
    metadata = {
        "type": _PERSONAL_LOG_TYPE,
        "run_id": run_id,
        "agent_id": profile.agent_id,
        "label": profile.label,
        "topic": topic,
        "turns_observed": len(entries),
        "updated": updated,
    }
    header = yaml.safe_dump(
        metadata, allow_unicode=True, sort_keys=False,
        default_flow_style=False).rstrip("\n")

    lines = [
        "---",
        header,
        "---",
        "",
        f"# Personal deliberation log — {profile.label}",
        "",
        f"**Run:** {run_id}",
        f"**Topic:** {topic}",
    ]
    for entry in entries:
        lines.extend([
            "",
            f"## Turn {entry.turn:03d} — {entry.speaker_label}",
            _line("**Public claim:**", _normalize(entry.public_claim)),
            _relation_line(entry),
            _line("**Targets:**", _targets_text(entry.targets)),
            _line("**My stance:**", _normalize(entry.stance)),
            *([_line("**Aspect:**", entry.aspect)] if entry.aspect else []),
            f"**Fallback:** {_flag(entry.fallback)}",
            _line("**Private note:**", _normalize(entry.note)),
        ])

    snapshot = _personal_graph(run, profile, entries).serialize(
        format="turtle").rstrip("\n")
    lines.extend([
        "",
        "## RDF snapshot",
        "",
        "```turtle",
        snapshot,
        "```",
    ])
    return "\n".join(lines) + "\n"


# ── personal log parser (§11.6 inverse) ─────────────────────────────────────

def parse_personal_log(markdown: str) -> PersonalLogView:
    """Parse a private log back into a view or raise ``PersonalLogParseError``.

    Every section must carry all six field lines; a malformed file is an
    error rather than an invented entry. ``topic`` is validated but is not
    part of the read model, matching the §11.6 response shape.
    """
    try:
        post = frontmatter.loads(markdown)
    except Exception as exc:  # noqa: BLE001 — any YAML failure is a parse error
        raise PersonalLogParseError(f"invalid frontmatter: {exc}") from None

    metadata = post.metadata or {}
    missing = [key for key in _REQUIRED_METADATA if key not in metadata]
    if missing:
        raise PersonalLogParseError(
            "missing frontmatter key(s): " + ", ".join(missing))
    if _metadata_text(metadata["type"]) != _PERSONAL_LOG_TYPE:
        raise PersonalLogParseError(
            f"unexpected log type: {metadata['type']!r}")
    if not _metadata_text(metadata["topic"]).strip():
        raise PersonalLogParseError("empty topic")

    turns_observed = metadata["turns_observed"]
    if isinstance(turns_observed, bool) or not isinstance(
            turns_observed, int) or turns_observed < 0:
        raise PersonalLogParseError(
            f"turns_observed must be a non-negative integer, "
            f"got {turns_observed!r}")

    content = post.content
    for raw_line in content.splitlines():
        line = raw_line.strip()
        if line.startswith("## Turn") and _TURN_HEADING_LINE_RE.match(
                line) is None:
            raise PersonalLogParseError(
                f"malformed turn heading: {line!r}")

    headings = list(_TURN_HEADING_RE.finditer(content))
    entries = []
    for position, heading in enumerate(headings):
        end = (headings[position + 1].start()
               if position + 1 < len(headings) else len(content))
        entries.append(_parse_personal_section(
            content[heading.end():end],
            int(heading.group(1)),
            heading.group(2).strip()))

    if len(entries) != turns_observed:
        raise PersonalLogParseError(
            f"turns_observed is {turns_observed} but "
            f"{len(entries)} turn section(s) were parsed")

    rdf_heading = _RDF_HEADING_RE.search(content)
    if rdf_heading is None:
        raise PersonalLogParseError("missing '## RDF snapshot' section")
    fence = _TURTLE_FENCE_RE.search(content[rdf_heading.end():])
    if fence is None:
        raise PersonalLogParseError(
            "missing turtle fence after '## RDF snapshot'")

    return PersonalLogView(
        run_id=_metadata_text(metadata["run_id"]),
        agent_id=_metadata_text(metadata["agent_id"]),
        label=_metadata_text(metadata["label"]),
        turns_observed=turns_observed,
        updated=_metadata_text(metadata["updated"]),
        entries=tuple(entries),
        rdf=fence.group(1).strip(),
    )


def _parse_personal_section(section: str, turn: int,
                            speaker_label: str) -> PersonalLogEntry:
    values: Dict[str, list] = {}
    current = None
    for raw_line in section.splitlines():
        line = raw_line.strip()
        if line.startswith("## "):
            break
        match = _FIELD_RE.match(line)
        if match is not None:
            current = match.group(1)
            values.setdefault(current, []).append(match.group(2))
            continue
        if current is not None and line:
            values[current].append(line)

    normalized = {name: _normalize(" ".join(parts))
                  for name, parts in values.items()}
    for field in _PERSONAL_FIELDS:
        if field not in normalized:
            raise PersonalLogParseError(
                f"turn {turn:03d}: missing '{field}'")

    fallback = normalized["Fallback"].casefold()
    if fallback not in ("yes", "no"):
        raise PersonalLogParseError(
            f"turn {turn:03d}: fallback must be yes or no, "
            f"got {normalized['Fallback']!r}")

    return PersonalLogEntry(
        turn=turn,
        speaker_label=speaker_label,
        public_claim=normalized["Public claim"],
        relation=_parse_relation(normalized["Relation"]),
        targets=tuple(_BACKTICK_RE.findall(normalized["Targets"])),
        stance=normalized["My stance"],
        note=normalized["Private note"],
        fallback=fallback == "yes",
        aspect=normalized.get("Aspect") or None,
    )


def _parse_relation(value: str) -> str:
    """First backticked id, else the leading text before space or an arrow."""
    match = _BACKTICK_RE.search(value)
    if match is not None:
        return match.group(1).strip()
    return re.split(r"\s|->|→", value.strip(), maxsplit=1)[0]


# ── run folder, atomic writes and the artifact store ────────────────────────

CANVAS_NAME = "conversation.canvas"
TRANSCRIPT_NAME = "conversation.md"
GRAPH_NAME = "conversation.ttl"
MANIFEST_NAME = "run.json"
TIMINGS_NAME = "timings.json"
AGENTS_DIR = "agents"
PERSONAL_LOG_NAME = "personal_obsidian_logs.md"
TERMINAL_STATUSES = ("completed", "stopped", "failed")
_MAX_RUN_ID_ATTEMPTS = 5
_SLUG_RE = re.compile(r"[^A-Za-z0-9_-]")


def _utc_now() -> str:
    """Local copy of the timing module's wall-clock spelling."""
    return _datetime.datetime.now(
        _datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def generate_run_id(now: Optional[_datetime.datetime] = None) -> str:
    """UTC ``YYYYMMDD-HHMMSS-<6 hex>``; every call draws a fresh suffix."""
    moment = (now if now is not None
              else _datetime.datetime.now(_datetime.timezone.utc))
    if moment.tzinfo is not None:
        moment = moment.astimezone(_datetime.timezone.utc)
    return f"{moment:%Y%m%d-%H%M%S}-{secrets.token_hex(3)}"


def _contained_path(path: Path, vault_root: Path, what: str) -> Path:
    """Resolve *path*, refusing literal ``..`` parts or a vault escape.

    Comparison happens on ``resolve()``d paths, so a symlink pointing outside
    the vault is refused even when its spelling looks local.
    """
    literal = Path(path)
    if ".." in literal.parts:
        raise ArtifactWriteError(f"{what} must not contain '..'")
    try:
        root = Path(vault_root).resolve()
        resolved = literal.resolve()
    except OSError as exc:
        raise ArtifactWriteError(f"{what} cannot be resolved: {exc}") from exc
    if resolved != root and root not in resolved.parents:
        raise ArtifactWriteError(f"{what} escapes the vault")
    return resolved


def create_run_directory(*, scheme_path: Path, vault_root: Path,
                         run_id: Optional[str] = None) -> Tuple[Path, str]:
    """Create ``<scheme parent>/runs/<run_id>`` and return ``(dir, id)``.

    The scheme must exist and resolve inside the vault, as must the ``runs``
    parent. Generated ids retry a collision up to five attempts; an explicit
    id is used once and a collision raises :class:`ArtifactWriteError`.
    """
    literal_scheme = Path(scheme_path)
    runs_parent = _contained_path(
        literal_scheme.parent / "runs", vault_root, "runs directory")
    scheme_resolved = _contained_path(
        literal_scheme, vault_root, "scheme path")
    if not scheme_resolved.is_file():
        raise ArtifactWriteError(
            f"scheme file does not exist: {literal_scheme.name}")

    try:
        runs_parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise ArtifactWriteError(
            f"cannot create runs directory: {exc}") from exc

    if run_id is not None:
        name = str(run_id)
        if not name or Path(name).name != name or name in (".", ".."):
            raise ArtifactWriteError(f"invalid run id: {run_id!r}")
        run_dir = runs_parent / name
        try:
            run_dir.mkdir(exist_ok=False)
        except FileExistsError as exc:
            raise ArtifactWriteError(
                f"run directory already exists: {name}") from exc
        except OSError as exc:
            raise ArtifactWriteError(
                f"cannot create run directory: {exc}") from exc
        return run_dir, name

    for _attempt in range(_MAX_RUN_ID_ATTEMPTS):
        candidate = generate_run_id()
        run_dir = runs_parent / candidate
        try:
            run_dir.mkdir(exist_ok=False)
        except FileExistsError:
            continue
        except OSError as exc:
            raise ArtifactWriteError(
                f"cannot create run directory: {exc}") from exc
        return run_dir, candidate
    raise ArtifactWriteError(
        "could not create a unique run directory after five attempts")


def _atomic_write_text(path: Path, text: str) -> None:
    """Write through a sibling temp file, ``fsync`` and ``os.replace``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=str(path.parent), delete=False,
        prefix=f".{path.name}.", suffix=".tmp")
    temp_name: Optional[str] = None
    try:
        temp_name = handle.name
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
        handle.close()
        os.replace(temp_name, path)
        temp_name = None
    finally:
        if not handle.closed:
            handle.close()
        if temp_name is not None:
            try:
                os.unlink(temp_name)
            except OSError:
                pass


def _slug_for(agent_id: str) -> str:
    """An agent folder name: ``[A-Za-z0-9_-]`` only, ``agent`` when empty."""
    return _SLUG_RE.sub("", str(agent_id)) or "agent"


def _slug_map(agents: Sequence[AgentProfile]) -> Dict[str, str]:
    """Assign one unique folder slug per agent, in roster order.

    The first claimant keeps the sanitized base; later collisions get a short
    stable suffix from ``sha256(agent_id)`` instead of sharing a folder.
    """
    used = set()
    slugs: Dict[str, str] = {}
    for profile in agents:
        agent_id = profile.agent_id
        base = _slug_for(agent_id)
        slug = base
        if slug in used:
            suffix = hashlib.sha256(
                str(agent_id).encode("utf-8")).hexdigest()[:8]
            slug = f"{base}-{suffix}"
            while slug in used:
                slug = f"{slug}-{suffix}"
        used.add(slug)
        slugs[agent_id] = slug
    return slugs


def _retrieval_sort_key(item: Mapping[str, Any]) -> Tuple[Any, ...]:
    """A stable ordering for the memory digest, independent of arrival order."""
    turn = item.get("turn")
    turn_value = (int(turn) if isinstance(turn, int)
                  and not isinstance(turn, bool) else 0)
    ids = item.get("retrieved_chunk_ids") or ()
    return (
        turn_value,
        str(item.get("role") or ""),
        str(item.get("agent_id") or ""),
        str(item.get("query") or ""),
        str(item.get("reason") or ""),
        tuple(str(value) for value in ids),
    )


class ArtifactStore:
    """Own one run folder and rewrite its artifacts atomically.

    The store retains the latest records and timing, so :meth:`write_terminal`
    can rewrite the public files and the manifest without being handed the
    records again. The timing report is the only write whose failure is
    tolerated: it appends a warning instead of failing the run.
    """

    def __init__(self, *, run_dir: Path, vault_root: Path, run_id: str,
                 topic: str, max_chars: int,
                 options: DeliberationOptions, scheme: DeliberationScheme,
                 scheme_rel_path: str, roster: RosterResolution,
                 profiles: Sequence[AgentProfile], started_at: str,
                 warnings: List[str],
                 wall_clock: Callable[[], str] = _utc_now) -> None:
        self.run_dir = _contained_path(run_dir, vault_root, "run directory")
        if not self.run_dir.is_dir():
            raise ArtifactWriteError(
                f"run directory must be an existing directory: {run_dir}")
        self._vault_root = Path(vault_root).resolve()
        self._run_id = run_id
        self._topic = topic
        self._max_chars = int(max_chars)
        self._options = options
        self._scheme = scheme
        self._scheme_rel_path = scheme_rel_path
        self._roster = roster
        self._profiles = tuple(profiles)
        self._started_at = started_at
        self._warnings: List[str] = warnings
        self._wall_clock = wall_clock
        self._agents = tuple(roster.agents)
        self._profiles_by_id = {
            profile.agent_id: profile for profile in self._agents}
        self._slugs = _slug_map(self._agents)
        self._records: Tuple[TurnRecord, ...] = ()
        self._memory: Tuple[Dict[str, Any], ...] = ()
        self._evidence: Tuple[Dict[str, Any], ...] = ()
        self._timing: Optional[RunTiming] = None
        self._status = "running"
        self._error: Optional[str] = None

    # ── paths and roster ────────────────────────────────────────────────────

    def _run_relative(self) -> str:
        relative = self.run_dir.relative_to(self._vault_root).as_posix()
        return "" if relative == "." else relative

    def artifact_paths(self, *, vault_relative: bool) -> Dict[str, str]:
        """The stream's five artifact paths, run- or vault-relative POSIX."""
        run_relative = {
            "canvas": CANVAS_NAME,
            "transcript": TRANSCRIPT_NAME,
            "graph": GRAPH_NAME,
            "timings": TIMINGS_NAME,
            "agents": AGENTS_DIR,
        }
        if not vault_relative:
            return run_relative
        prefix = self._run_relative()
        return {
            key: f"{prefix}/{value}" if prefix else value
            for key, value in run_relative.items()}

    def _personal_log_path(self, agent_id: str) -> Path:
        return self.run_dir / AGENTS_DIR / self._slugs[agent_id] / (
            PERSONAL_LOG_NAME)

    def roster_agents(self) -> List[Dict[str, Any]]:
        """Tab-ready rows in roster order, the single source of log paths."""
        participant_ids = {
            profile.agent_id for profile in self._roster.participants}
        rows: List[Dict[str, Any]] = []
        for profile in self._agents:
            rows.append({
                "agent_id": profile.agent_id,
                "label": profile.label,
                "role": ("speaker" if profile.agent_id in participant_ids
                         else "observer"),
                "note_path": profile.note_path,
                "model": profile.model,
                "temperature": profile.temperature,
                "stage": profile.stage,
                "prompt_sha256": system_prompt_sha256(
                    profile.system_prompt, self._max_chars),
                "top_p": profile.top_p,
                "seed": profile.seed,
                "max_tokens": profile.max_tokens,
                "log_path": self._run_relative_log_path(profile.agent_id),
            })
        return rows

    def _run_relative_log_path(self, agent_id: str) -> str:
        return (f"{AGENTS_DIR}/{self._slugs[agent_id]}"
                f"/{PERSONAL_LOG_NAME}")

    # ── writes ──────────────────────────────────────────────────────────────

    def _write_text(self, path: Path, text: str) -> None:
        try:
            _atomic_write_text(path, text)
        except OSError as exc:
            # ``str(exc)`` renders errno-based failures with absolute
            # filenames; ``strerror`` keeps the reason and never the path.
            reason = exc.strerror or str(exc)
            raise ArtifactWriteError(
                f"cannot write {Path(path).name}: {reason}") from exc

    def _write_json(self, path: Path, data: Any) -> None:
        """Every JSON artifact goes through this seam, keyed by path."""
        text = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
        self._write_text(path, text)

    def _write_timing_report(self, timing: RunTiming) -> None:
        try:
            self._write_json(
                self.run_dir / TIMINGS_NAME, timing.report(self._options))
        except (OSError, ArtifactWriteError) as exc:
            # Only the write is tolerated; a serializer bug still surfaces.
            self._warnings.append(f"timings.json write failed: {exc}")

    def _write_public_files(self, records: Sequence[TurnRecord],
                            timing: RunTiming) -> None:
        summary = timing.summary(self._options.token_accounting)
        self._write_json(
            self.run_dir / CANVAS_NAME,
            render_canvas(
                run_id=self._run_id, topic=self._topic,
                scheme_rel_path=self._scheme_rel_path, records=records,
                timings=timing.turns, max_chars=self._max_chars))
        self._write_text(
            self.run_dir / TRANSCRIPT_NAME,
            render_transcript(
                run_id=self._run_id, topic=self._topic,
                scheme_rel_path=self._scheme_rel_path,
                max_chars=self._max_chars, options=self._options,
                records=records, timings=timing.turns, summary=summary))
        self._write_text(
            self.run_dir / GRAPH_NAME,
            render_turtle(
                run_id=self._run_id, topic=self._topic,
                profiles=self._profiles, records=records,
                timings=timing.turns, summary=summary,
                options=self._options))

    def _manifest(self, timing: RunTiming) -> Dict[str, Any]:
        paths = self.artifact_paths(vault_relative=False)
        manifest: Dict[str, Any] = {
            "run_id": self._run_id,
            "status": self._status,
            "topic": self._topic,
            "max_chars": self._max_chars,
            "options": asdict(self._options),
            "memory": self._memory_manifest(),
            "evidence": self._evidence_manifest(),
            "roster": {
                "participants": [
                    profile.agent_id
                    for profile in self._roster.participants],
                "observers": [
                    profile.agent_id for profile in self._roster.observers],
                "agents": self.roster_agents(),
                "skipped": [dict(item) for item in self._roster.skipped],
            },
            "scheme": {
                "path": self._scheme_rel_path,
                "sha256": self._scheme.source_sha256,
                "turns": [
                    {
                        "index": turn.index,
                        "speaker": turn.speaker,
                        "move": turn.move,
                        "target_concept": turn.target_concept,
                        "ontology_hint": turn.ontology_hint,
                    }
                    for turn in self._scheme.turns
                ],
            },
            "artifacts": {
                key: value for key, value in paths.items()
                if key != "agents"},
            "started_at": self._started_at,
            "finished_at": (timing.finished_at
                            if self._status in TERMINAL_STATUSES else None),
            "turns_completed": len(self._records),
            "timing": timing.summary(self._options.token_accounting),
            "warnings": list(self._warnings),
        }
        if self._error is not None:
            manifest["error"] = self._error
        return manifest

    def _write_manifest(self, timing: RunTiming) -> None:
        self._write_json(
            self.run_dir / MANIFEST_NAME, self._manifest(timing))

    def _memory_manifest(self) -> Dict[str, Any]:
        """The frozen retrieval record and its deterministic digest."""
        retrievals = [dict(item) for item in self._memory]
        retrievals.sort(key=_retrieval_sort_key)
        enabled = bool(self._options.memory_enabled)
        payload = {"enabled": enabled, "retrievals": retrievals}
        encoded = json.dumps(
            payload, sort_keys=True, separators=(",", ":"),
            ensure_ascii=False)
        return {
            "enabled": enabled,
            "snapshot_digest": hashlib.sha256(
                encoded.encode("utf-8")).hexdigest(),
            "retrievals": retrievals,
        }

    def _evidence_manifest(self) -> Dict[str, Any]:
        """The validated evidence audit, ordered by turn and agent."""
        records = [dict(item) for item in self._evidence]
        records.sort(key=lambda item: (
            int(item.get("turn", 0))
            if isinstance(item.get("turn"), int)
            and not isinstance(item.get("turn"), bool) else 0,
            str(item.get("agent_id") or ""),
        ))
        return {"turns": records}

    def _write_empty_personal_logs(self) -> None:
        updated = self._wall_clock()
        for profile in self._agents:
            markdown = render_personal_log(
                run_id=self._run_id, topic=self._topic, profile=profile,
                entries=(), updated=updated)
            self._write_text(
                self._personal_log_path(profile.agent_id), markdown)

    # ── lifecycle ───────────────────────────────────────────────────────────

    def write_initial(self, timing: RunTiming) -> List[str]:
        """Write the empty run: public files, empty logs, report, manifest."""
        self._timing = timing
        self._status = "running"
        self._error = None
        self._write_public_files(self._records, timing)
        self._write_empty_personal_logs()
        self._write_timing_report(timing)
        self._write_manifest(timing)
        return self._warnings

    def write_turn(self, records: Sequence[TurnRecord], timing: RunTiming,
                   *, status: str = "running",
                   memory: Optional[Sequence[Mapping[str, Any]]] = None,
                   evidence: Optional[Sequence[Mapping[str, Any]]] = None,
                   ) -> List[str]:
        """Retain the latest records and rewrite every public artifact."""
        self._records = tuple(records)
        if memory is not None:
            self._memory = tuple(dict(item) for item in memory)
        if evidence is not None:
            self._evidence = tuple(dict(item) for item in evidence)
        self._timing = timing
        self._status = status
        self._write_public_files(self._records, timing)
        self._write_timing_report(timing)
        self._write_manifest(timing)
        return self._warnings

    def write_memory(
            self, memory: Sequence[Mapping[str, Any]]) -> None:
        """Retain retrieval records and rewrite only the manifest."""
        self._memory = tuple(dict(item) for item in memory)
        if self._timing is not None:
            self._write_manifest(self._timing)

    def write_evidence(
            self, evidence: Sequence[Mapping[str, Any]]) -> None:
        """Retain the evidence audit and rewrite only the manifest."""
        self._evidence = tuple(dict(item) for item in evidence)
        if self._timing is not None:
            self._write_manifest(self._timing)

    def write_personal_logs(
            self,
            entries_by_agent: Mapping[str, Sequence[PersonalEntry]]) -> None:
        """Rewrite each named agent's private log with one shared timestamp."""
        unknown = sorted(
            agent_id for agent_id in entries_by_agent
            if agent_id not in self._slugs)
        if unknown:
            raise ArtifactWriteError(
                "unknown agent id(s): "
                + ", ".join(repr(agent_id) for agent_id in unknown))
        updated = self._wall_clock()
        for agent_id in sorted(entries_by_agent):
            markdown = render_personal_log(
                run_id=self._run_id, topic=self._topic,
                profile=self._profiles_by_id[agent_id],
                entries=entries_by_agent[agent_id], updated=updated)
            self._write_text(self._personal_log_path(agent_id), markdown)

    def write_terminal(self, *, status: str, timing: RunTiming,
                       error: Optional[str] = None,
                       memory: Optional[Sequence[Mapping[str, Any]]] = None,
                       evidence: Optional[Sequence[Mapping[str, Any]]] = None,
                       ) -> List[str]:
        """Rewrite the public files and manifest for a terminal status."""
        if status not in TERMINAL_STATUSES:
            raise ValueError(
                f"terminal status must be one of {TERMINAL_STATUSES}")
        if memory is not None:
            self._memory = tuple(dict(item) for item in memory)
        if evidence is not None:
            self._evidence = tuple(dict(item) for item in evidence)
        self._timing = timing
        self._status = status
        self._error = error
        self._write_public_files(self._records, timing)
        self._write_timing_report(timing)
        self._write_manifest(timing)
        return self._warnings
