"""Public and private artifact renderers: canvas, transcript, Turtle and logs.

These tests pin the §10 formats on real ``TurnRecord``/``PersonalEntry`` data
and read the rendered Turtle back with rdflib — no string mocks stand in for
the graph. The private log is rendered and then parsed by its documented
inverse, so any drift between the two surfaces fails here.
"""

import dataclasses
import hashlib
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import frontmatter
import pytest
from rdflib import Graph, Literal, Namespace, URIRef
from rdflib.namespace import RDF, RDFS

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402,F401 — binds talos_src and the engine roots

from talos_src.core.deliberation.artifacts import (  # noqa: E402
    ArtifactStore,
    PersonalLogEntry,
    PersonalLogView,
    create_run_directory,
    generate_run_id,
    parse_personal_log,
    render_canvas,
    render_personal_log,
    render_transcript,
    render_turtle,
)
from talos_src.core.deliberation.prompts import (  # noqa: E402
    build_system_prompt,
)
from talos_src.core.deliberation.timing import (  # noqa: E402
    CallTiming,
    RunTiming,
    TurnTiming,
)
from talos_src.core.deliberation.types import (  # noqa: E402
    AgentProfile,
    ArtifactWriteError,
    DeliberationOptions,
    DeliberationScheme,
    PersonalEntry,
    PersonalLogParseError,
    RosterResolution,
    SchemeTurn,
    TurnRecord,
)

RUN_ID = "20261028-153000-a1b2c3"
TOPIC = "Legitimacy?"
SCHEME_PATH = "04_Workflows/parliamentary_deliberation/scheme.md"
UPDATED = "2026-10-28T15:31:04Z"
PRIVATE_NOTE = "I distrust the procedural framing; keep this between us."
SYSTEM_PROMPT = "TOP-SECRET SYSTEM PROMPT: never publish this."

IBIS = Namespace("http://purl.org/ibis#")
AIF = Namespace("http://www.arg.tech/aif#")
SCHEMA = Namespace("https://schema.org/")
EX = Namespace("http://example.org/ontology/")
TALOS = Namespace("http://talos.ai/ontology/deliberation#")
RUN = Namespace(f"https://talos.local/run/{RUN_ID}/")


# ── fixtures ─────────────────────────────────────────────────────────────────

def _profile(agent_id, label):
    return AgentProfile(
        agent_id=agent_id,
        label=label,
        note_path=f"04_Workflows/parliamentary_deliberation/agents/{agent_id}.md",
        model="deepseek-chat",
        temperature=0.7,
        stage="speaker",
        system_prompt=SYSTEM_PROMPT,
    )


PROFILES = (
    _profile("Habermas", "Jürgen Habermas"),
    _profile("Wittgenstein", "Ludwig Wittgenstein"),
    _profile("Newton", "Isaac Newton"),
)


def _record(index, speaker, label, move, target_concept, ontology_hint,
            reply, responds_to, relation, *, truncated=False):
    return TurnRecord(
        index=index,
        id=f"turn_{index:03d}",
        speaker=speaker,
        agent_id=speaker,
        label=label,
        move=move,
        target_concept=target_concept,
        ontology_hint=ontology_hint,
        reply=reply,
        responds_to=responds_to,
        relation=relation,
        char_count=len(reply),
        max_chars=100,
        truncated=truncated,
    )


THREE_RECORDS = (
    _record(
        1, "Habermas", "Jürgen Habermas", "Initial Stance",
        "Communicative Action & Validity Claims",
        "ibis:Position, ex:justificationWeight",
        "Communicative action presupposes validity claims that power "
        "cannot replace.",
        ("topic",), "ibis:respondsTo"),
    _record(
        2, "Wittgenstein", "Ludwig Wittgenstein", "Reframing",
        "Language Game", "ibis:reframes",
        "The word 'legitimacy' only means what a language game lets it mean.",
        ("turn_001",), "ibis:reframes"),
    _record(
        3, "Newton", "Isaac Newton", "Rebuttal", "Consent",
        "aif:conflicts",
        "A consent extracted by force is not a validity claim.",
        ("turn_002",), "aif:conflicts", truncated=True),
)

FOURTH_RECORD = _record(
    4, "Habermas", "Jürgen Habermas", "Synthesis",
    "Discourse", "ibis:endorses",
    "Discourse can still test the claim without force.",
    ("turn_003",), "ibis:endorses")


def _call(agent_id, role, turn, tokens, ms=100.0):
    if tokens is None:
        prompt = completion = total = None
    else:
        prompt, completion, total = tokens
    return CallTiming(
        agent_id=agent_id,
        role=role,
        turn=turn,
        attempt=1,
        model="deepseek-chat",
        ok=True,
        ms=ms,
        prompt_chars=2400,
        reply_chars=90,
        prompt_tokens=prompt,
        completion_tokens=completion,
        total_tokens=total,
    )


def _turn(turn, agent_id, *, active=(), observers=(), active_ms=1000.0,
          observer_wall_ms=0.0, total_ms=1200.0, reply_chars=90):
    return TurnTiming(
        turn=turn,
        agent_id=agent_id,
        active_ms=active_ms,
        validation_ms=1.0,
        commit_ms=8.0,
        self_observation_ms=0.4,
        observer_wall_ms=observer_wall_ms,
        turn_total_ms=total_ms,
        unaccounted_ms=0.0,
        reply_chars=reply_chars,
        active_attempts=tuple(active),
        observer_calls=tuple(observers),
    )


#: One observer call in turn 2 omitted its usage report, so the run is
#: incomplete under strict while turn 1 and turn 3 are strict-complete.
THREE_TIMINGS = (
    _turn(
        1, "Habermas",
        active=(_call("Habermas", "active", 1, (620, 45, 665), 1234.0),),
        observers=(
            _call("Wittgenstein", "observer", 1, (540, 20, 560), 860.0),
            _call("Newton", "observer", 1, (500, 10, 510), 850.0),
        ),
        active_ms=1234.0, observer_wall_ms=900.0, total_ms=2143.4,
        reply_chars=77),
    _turn(
        2, "Wittgenstein",
        active=(_call("Wittgenstein", "active", 2, (700, 50, 750), 1100.0),),
        observers=(_call("Habermas", "observer", 2, None, 800.0),),
        active_ms=1100.0, observer_wall_ms=780.0, total_ms=1900.0),
    _turn(
        3, "Newton",
        active=(_call("Newton", "active", 3, (800, 60, 860), 900.0),),
        active_ms=900.0, total_ms=950.0),
)

#: Every call in the run reported all three usage fields.
COMPLETE_TIMINGS = (
    THREE_TIMINGS[0],
    _turn(
        2, "Wittgenstein",
        active=(_call("Wittgenstein", "active", 2, (700, 50, 750), 1100.0),),
        observers=(_call("Habermas", "observer", 2, (400, 10, 410), 800.0),),
        active_ms=1100.0, observer_wall_ms=780.0, total_ms=1900.0),
    THREE_TIMINGS[2],
)

#: No call reported usage: four provider calls, zero reported.
NO_TOKEN_TIMINGS = (
    _turn(1, "Habermas",
          active=(_call("Habermas", "active", 1, None),)),
    _turn(2, "Wittgenstein",
          active=(_call("Wittgenstein", "active", 2, None),),
          observers=(_call("Habermas", "observer", 2, None),)),
    _turn(3, "Newton",
          active=(_call("Newton", "active", 3, None),)),
)

PERSONAL_ENTRIES = (
    PersonalEntry(
        turn=1, speaker="Habermas", speaker_label="Jürgen Habermas",
        public_claim="Communicative action presupposes validity claims.",
        relation="ibis:respondsTo", targets=(), stance="self",
        note="I made this claim.", fallback=False),
    PersonalEntry(
        turn=2, speaker="Wittgenstein", speaker_label="Ludwig Wittgenstein",
        public_claim="Meaning is use in a language game.",
        relation="ibis:reframes", targets=("turn_001",), stance="conflict",
        note=PRIVATE_NOTE, fallback=False),
    PersonalEntry(
        turn=3, speaker="Newton", speaker_label="Isaac Newton",
        public_claim="Consent under\nforce is not consent.",
        relation="aif:conflicts", targets=("turn_001", "turn_002"),
        stance="support", note="line one\nline two", fallback=True),
)


def _run_timing(timings):
    return RunTiming(
        run_id=RUN_ID,
        started_at="2026-10-28T15:30:00Z",
        finished_at="2026-10-28T15:30:12Z",
        duration_ms=12345.0,
        setup_ms=120.0,
        turns_ms=sum(timing.turn_total_ms for timing in timings),
        teardown_ms=30.0,
        unaccounted_ms=0.0,
        turns=tuple(timings),
    )


def _summary(timings, token_accounting):
    return _run_timing(timings).summary(token_accounting)


def _canvas(records=THREE_RECORDS, timings=THREE_TIMINGS):
    return render_canvas(
        run_id=RUN_ID, topic=TOPIC, scheme_rel_path=SCHEME_PATH,
        records=records, timings=timings, max_chars=100)


def _transcript(timings, token_accounting, records=THREE_RECORDS):
    return render_transcript(
        run_id=RUN_ID, topic=TOPIC, scheme_rel_path=SCHEME_PATH,
        max_chars=100,
        options=DeliberationOptions(token_accounting=token_accounting),
        records=records, timings=timings,
        summary=_summary(timings, token_accounting))


def _turtle(timings, summary, *, records=THREE_RECORDS, profiles=PROFILES,
            options=None):
    return render_turtle(
        run_id=RUN_ID, topic=TOPIC, profiles=profiles, records=records,
        timings=timings, summary=summary,
        options=options or DeliberationOptions())


def _personal_log(entries=PERSONAL_ENTRIES, profile=PROFILES[0]):
    return render_personal_log(
        run_id=RUN_ID, topic=TOPIC, profile=profile, entries=entries,
        updated=UPDATED)


def _parse_graph(turtle):
    graph = Graph()
    graph.parse(data=turtle, format="turtle")
    return graph


def _run_node(graph):
    subjects = list(graph.subjects(RDF.type, TALOS.DeliberationRun))
    assert len(subjects) == 1
    return subjects[0]


def _extract_fence(text):
    match = re.search(
        r"^[ \t]*```turtle[ \t]*\r?\n(.*?)^[ \t]*```[ \t]*\r?$",
        text, re.DOTALL | re.MULTILINE)
    assert match is not None
    return match.group(1).strip()


def _ms_text(value):
    number = round(float(value), 1)
    if number == int(number):
        return str(int(number))
    return f"{number:.1f}"


def _token_total(timings, field):
    return sum(
        getattr(call, field)
        for turn in timings
        for call in turn.active_attempts + turn.observer_calls
        if call.total_tokens is not None)


# ── canvas ───────────────────────────────────────────────────────────────────

def test_canvas_has_topic_three_turns_and_edges():
    canvas = render_canvas(
        run_id="20261028-153000-a1b2c3", topic="Legitimacy?",
        scheme_rel_path="04_Workflows/parliamentary_deliberation/scheme.md",
        records=THREE_RECORDS, timings=THREE_TIMINGS, max_chars=100)
    ids = [node["id"] for node in canvas["nodes"]]
    assert ids == ["topic", "turn_001", "turn_002", "turn_003"]
    topic_node = canvas["nodes"][0]
    assert (topic_node["id"], topic_node["type"]) == ("topic", "text")
    assert "Legitimacy?" in topic_node["text"]
    assert (topic_node["x"], topic_node["y"]) == (520, -440)
    assert (topic_node["width"], topic_node["height"]) == (460, 220)
    assert canvas["nodes"][1]["x"] == -100
    assert canvas["nodes"][2]["x"] == 520
    assert canvas["nodes"][3]["x"] == 1140
    assert {(e["fromNode"], e["toNode"], e["label"]) for e in canvas["edges"]} == {
        ("turn_001", "topic", "ibis:respondsTo"),
        ("turn_002", "turn_001", "ibis:reframes"),
        ("turn_003", "turn_002", "aif:conflicts"),
    }


def test_canvas_turn_cards_contain_every_field_and_the_reply():
    canvas = _canvas()
    for node, record in zip(canvas["nodes"][1:], THREE_RECORDS):
        text = node["text"]
        assert (node["id"], node["type"]) == (record.id, "text")
        for label in ("Speaker", "Move", "Target Concept", "Primary Ontology",
                      "Responds To", "Relation", "Idea Description"):
            assert label in text
        assert f"Characters: {record.char_count} / {record.max_chars}" in text
        assert record.label in text
        assert record.move in text
        assert record.target_concept in text
        assert record.ontology_hint in text
        assert record.relation in text
        assert record.reply in text

    assert "**Responds To:** Topic" in canvas["nodes"][1]["text"]
    assert ("**Responds To:** Turn 001 — Jürgen Habermas"
            in canvas["nodes"][2]["text"])
    assert ("**Responds To:** Turn 002 — Ludwig Wittgenstein"
            in canvas["nodes"][3]["text"])


def test_canvas_layout_wraps_rows_and_topic_counts_committed_turns():
    canvas = _canvas(records=THREE_RECORDS + (FOURTH_RECORD,))
    assert [(node["x"], node["y"]) for node in canvas["nodes"][1:]] == [
        (-100, -100), (520, -100), (1140, -100), (-100, 500)]
    assert all(
        (node["width"], node["height"]) == (420, 300)
        for node in canvas["nodes"][1:])
    topic_text = canvas["nodes"][0]["text"]
    assert "# Deliberation Topic" in topic_text
    assert TOPIC in topic_text
    assert SCHEME_PATH in topic_text
    assert "Committed turns:** 4" in topic_text


def test_canvas_edges_have_stable_ids():
    canvas = _canvas()
    assert [edge["id"] for edge in canvas["edges"]] == [
        "edge_turn_001_topic", "edge_turn_002_turn_001",
        "edge_turn_003_turn_002"]
    for edge in canvas["edges"]:
        assert edge["id"] == f"edge_{edge['fromNode']}_{edge['toNode']}"


def test_canvas_uses_zero_padded_turn_ids_from_the_index():
    canvas = _canvas()
    assert [node["id"] for node in canvas["nodes"][1:]] == [
        "turn_001", "turn_002", "turn_003"]
    assert canvas["nodes"][1]["text"].startswith("### [Turn 001]")


# ── transcript ──────────────────────────────────────────────────────────────

def test_transcript_header_turn_sections_and_timing_rows():
    text = _transcript(THREE_TIMINGS, "strict")
    for line in (
        "# Deliberation — Legitimacy?",
        f"- Run: {RUN_ID}",
        f"- Scheme: {SCHEME_PATH}",
        "- Max response length: 100 characters",
        "- Observer roster: scheme",
        "- On disconnect: stop",
        "- Token accounting: strict",
    ):
        assert line in text

    for record in THREE_RECORDS:
        assert f"## Turn {record.index:03d} — {record.label}" in text
        assert f"- Move: {record.move}" in text
        assert f"- Target concept: {record.target_concept}" in text
        expected_hint = ", ".join(
            f"`{term.strip()}`" for term in record.ontology_hint.split(",")
            if term.strip())
        assert f"- Primary ontology hint: {expected_hint}" in text
        assert f"- Responds to: {', '.join(record.responds_to)}" in text
        assert f"- Relation: `{record.relation}`" in text
        assert (f"- Characters: {record.char_count} / {record.max_chars}"
                in text)
        assert f"- Truncated: {'yes' if record.truncated else 'no'}" in text
        timing = THREE_TIMINGS[record.index - 1]
        assert (f"- Active: {_ms_text(timing.active_ms)} ms · "
                f"Observers: {_ms_text(timing.observer_wall_ms)} ms · "
                f"Turn total: {_ms_text(timing.turn_total_ms)} ms") in text
        assert record.reply in text

    assert ("- Primary ontology hint: `ibis:Position`, "
            "`ex:justificationWeight`") in text
    assert "- Responds to: topic" in text
    assert "- Responds to: turn_001" in text
    assert ("- Active: 1234 ms · Observers: 900 ms · Turn total: 2143.4 ms"
            in text)

    timing_section = text.split("## Timing", 1)[1]
    rows = [line for line in timing_section.splitlines()
            if line.startswith("| turn_")]
    assert len(rows) == len(THREE_RECORDS)
    assert "| turn_001 | Jürgen Habermas |" in timing_section
    assert "| turn_003 | Isaac Newton |" in timing_section


def test_transcript_timing_token_line_distinguishes_complete_partial_and_missing():
    complete = _transcript(COMPLETE_TIMINGS, "strict")
    complete_total = _token_total(COMPLETE_TIMINGS, "total_tokens")
    assert (f"- Tokens: complete — {complete_total} total "
            f"(6 reported of 6 calls, 0 missing)") in complete

    partial = _transcript(THREE_TIMINGS, "partial")
    partial_total = _token_total(THREE_TIMINGS, "total_tokens")
    assert (f"- Tokens: partial — {partial_total} total "
            f"(5 reported of 6 calls, 1 missing)") in partial

    not_reported = _transcript(NO_TOKEN_TIMINGS, "strict")
    assert ("- Tokens: not reported (0 reported of 4 calls, 4 missing)"
            in not_reported)


# ── Turtle ──────────────────────────────────────────────────────────────────

def test_turtle_parses_one_row_per_turn_with_types_and_edges():
    turtle = _turtle(THREE_TIMINGS, _summary(THREE_TIMINGS, "strict"))
    graph = _parse_graph(turtle)

    rows = list(graph.query(
        "SELECT ?turn ?number WHERE {"
        "  ?turn a ibis:Position ; talos:turnNumber ?number ."
        "} ORDER BY ?number",
        initNs={"ibis": IBIS, "talos": TALOS}))
    assert len(rows) == len(THREE_RECORDS)
    assert [int(row.number) for row in rows] == [1, 2, 3]

    assert (RUN.topic, RDF.type, IBIS.Issue) in graph
    assert graph.value(RUN.topic, RDFS.label) == Literal(TOPIC)

    for record in THREE_RECORDS:
        turn = RUN[f"turn_{record.index:03d}"]
        assert (turn, RDF.type, IBIS.Position) in graph
        assert (turn, RDF.type, AIF["I-node"]) in graph
        assert (graph.value(turn, RDFS.label)
                == Literal(f"Turn {record.index:03d} — {record.label}"))
        assert (graph.value(turn, TALOS.agentId) is None)
        assert graph.value(turn, TALOS.dialecticalMove) == Literal(record.move)
        assert (graph.value(turn, TALOS.targetConcept)
                == Literal(record.target_concept))
        assert (graph.value(turn, TALOS.primaryOntology)
                == Literal(record.ontology_hint))
        assert graph.value(turn, TALOS.turnNumber).toPython() == record.index
        assert (graph.value(turn, TALOS.characterCount).toPython()
                == record.char_count)
        assert (graph.value(turn, TALOS.truncated).toPython()
                is record.truncated)
        assert (float(graph.value(turn, TALOS.activeMs).toPython())
                == round(THREE_TIMINGS[record.index - 1].active_ms, 1))
        assert (float(graph.value(turn, TALOS.observerWallMs).toPython())
                == round(THREE_TIMINGS[record.index - 1].observer_wall_ms, 1))
        assert (float(graph.value(turn, TALOS.turnDurationMs).toPython())
                == round(THREE_TIMINGS[record.index - 1].turn_total_ms, 1))

    assert (RUN.turn_001, IBIS.respondsTo, RUN.topic) in graph
    assert (RUN.turn_002, IBIS.reframes, RUN.turn_001) in graph
    assert (RUN.turn_003, AIF.conflicts, RUN.turn_002) in graph


def test_turtle_identifies_agents_and_asserts_turns():
    turtle = _turtle(THREE_TIMINGS, _summary(THREE_TIMINGS, "strict"))
    graph = _parse_graph(turtle)
    for profile, record in zip(PROFILES, THREE_RECORDS):
        agent = RUN[f"agent_{profile.agent_id}"]
        assert (agent, RDF.type, SCHEMA.Person) in graph
        assert graph.value(agent, RDFS.label) == Literal(profile.label)
        assert graph.value(agent, TALOS.agentId) == Literal(profile.agent_id)
        assert (agent, IBIS.asserts, RUN[f"turn_{record.index:03d}"]) in graph


def test_turtle_quotes_agent_ids_into_uri_local_names():
    profile = _profile("Jürgen/H.", "Jürgen Habermas")
    turtle = render_turtle(
        run_id=RUN_ID, topic=TOPIC, profiles=(profile,), records=(),
        timings=(), summary=_summary((), "strict"),
        options=DeliberationOptions())
    assert "agent_J%C3%BCrgen%2FH." in turtle
    graph = _parse_graph(turtle)
    assert (RUN["agent_J%C3%BCrgen%2FH."], RDF.type, SCHEMA.Person) in graph


def test_turtle_run_node_reports_strict_complete_tokens():
    summary = _summary(COMPLETE_TIMINGS, "strict")
    graph = _parse_graph(_turtle(COMPLETE_TIMINGS, summary))
    run = _run_node(graph)
    assert graph.value(run, RDF.type) == TALOS.DeliberationRun
    assert graph.value(run, RDFS.label) == Literal(f"Deliberation — {TOPIC}")
    assert (graph.value(run, TALOS.tokenAccounting).toPython() == "strict")
    assert graph.value(run, TALOS.tokensComplete).toPython() is True
    assert graph.value(run, TALOS.tokensReportedCalls).toPython() == 6
    assert graph.value(run, TALOS.tokensMissingCalls).toPython() == 0
    assert (graph.value(run, TALOS.promptTokens).toPython()
            == _token_total(COMPLETE_TIMINGS, "prompt_tokens"))
    assert (graph.value(run, TALOS.completionTokens).toPython()
            == _token_total(COMPLETE_TIMINGS, "completion_tokens"))
    assert (graph.value(run, TALOS.totalTokens).toPython()
            == _token_total(COMPLETE_TIMINGS, "total_tokens"))
    assert (float(graph.value(run, TALOS.runDurationMs).toPython())
            == summary["duration_ms"])


def test_turtle_run_node_omits_strict_incomplete_totals():
    summary = _summary(THREE_TIMINGS, "strict")
    assert summary["total_tokens"] is None
    graph = _parse_graph(_turtle(THREE_TIMINGS, summary))
    run = _run_node(graph)
    assert graph.value(run, TALOS.tokenAccounting).toPython() == "strict"
    assert graph.value(run, TALOS.tokensComplete).toPython() is False
    assert graph.value(run, TALOS.tokensReportedCalls).toPython() == 5
    assert graph.value(run, TALOS.tokensMissingCalls).toPython() == 1
    assert graph.value(run, TALOS.promptTokens) is None
    assert graph.value(run, TALOS.completionTokens) is None
    assert graph.value(run, TALOS.totalTokens) is None


def test_turtle_run_node_writes_partial_sums_with_complete_false():
    summary = _summary(THREE_TIMINGS, "partial")
    graph = _parse_graph(_turtle(
        THREE_TIMINGS, summary,
        options=DeliberationOptions(token_accounting="partial")))
    run = _run_node(graph)
    assert graph.value(run, TALOS.tokenAccounting).toPython() == "partial"
    assert graph.value(run, TALOS.tokensComplete).toPython() is False
    assert graph.value(run, TALOS.tokensReportedCalls).toPython() == 5
    assert graph.value(run, TALOS.tokensMissingCalls).toPython() == 1
    assert (graph.value(run, TALOS.promptTokens).toPython()
            == _token_total(THREE_TIMINGS, "prompt_tokens"))
    assert (graph.value(run, TALOS.completionTokens).toPython()
            == _token_total(THREE_TIMINGS, "completion_tokens"))
    assert (graph.value(run, TALOS.totalTokens).toPython()
            == _token_total(THREE_TIMINGS, "total_tokens"))


def test_turtle_run_node_omits_partial_totals_when_nothing_reported():
    summary = _summary(NO_TOKEN_TIMINGS, "partial")
    graph = _parse_graph(_turtle(
        NO_TOKEN_TIMINGS, summary, records=THREE_RECORDS,
        options=DeliberationOptions(token_accounting="partial")))
    run = _run_node(graph)
    assert graph.value(run, TALOS.tokensComplete).toPython() is False
    assert graph.value(run, TALOS.tokensReportedCalls).toPython() == 0
    assert graph.value(run, TALOS.tokensMissingCalls).toPython() == 4
    assert graph.value(run, TALOS.promptTokens) is None
    assert graph.value(run, TALOS.completionTokens) is None
    assert graph.value(run, TALOS.totalTokens) is None


def test_turtle_run_node_with_no_calls_is_not_complete():
    summary = _summary((), "strict")
    assert summary["provider_calls"] == 0
    graph = _parse_graph(_turtle((), summary, records=(), profiles=()))
    run = _run_node(graph)
    assert graph.value(run, TALOS.tokensComplete).toPython() is False
    assert graph.value(run, TALOS.tokensReportedCalls).toPython() == 0
    assert graph.value(run, TALOS.tokensMissingCalls).toPython() == 0
    assert graph.value(run, TALOS.totalTokens) is None


def test_turtle_turn_totals_are_strict_and_count_observer_calls():
    graph = _parse_graph(_turtle(
        THREE_TIMINGS, _summary(THREE_TIMINGS, "strict")))
    assert graph.value(RUN.turn_001, TALOS.providerCalls).toPython() == 3
    assert graph.value(RUN.turn_001, TALOS.totalTokens).toPython() == 1735
    assert graph.value(RUN.turn_002, TALOS.providerCalls).toPython() == 2
    assert graph.value(RUN.turn_002, TALOS.totalTokens) is None
    assert graph.value(RUN.turn_003, TALOS.providerCalls).toPython() == 1
    assert graph.value(RUN.turn_003, TALOS.totalTokens).toPython() == 860

    # A partial run policy never publishes a partial per-turn sum either.
    partial = _parse_graph(_turtle(
        THREE_TIMINGS, _summary(THREE_TIMINGS, "partial"),
        options=DeliberationOptions(token_accounting="partial")))
    assert partial.value(RUN.turn_002, TALOS.totalTokens) is None


def test_turtle_turn_total_requires_all_three_usage_fields():
    timings = (
        _turn(
            1, "Habermas",
            active=(
                _call("Habermas", "active", 1, (620, 45, None), 1000.0),),
            observers=(
                _call("Wittgenstein", "observer", 1, (300, 20, 320), 500.0),),
            reply_chars=77),
    )
    graph = _parse_graph(_turtle(
        timings, _summary(timings, "strict"), records=(THREE_RECORDS[0],)))
    assert graph.value(RUN.turn_001, TALOS.providerCalls).toPython() == 2
    assert graph.value(RUN.turn_001, TALOS.totalTokens) is None


# ── personal log ────────────────────────────────────────────────────────────

def test_personal_log_frontmatter_sections_and_standalone_turtle():
    text = _personal_log()
    post = frontmatter.loads(text)
    assert post.metadata["type"] == "personal-deliberation-log"
    assert post.metadata["run_id"] == RUN_ID
    assert post.metadata["agent_id"] == "Habermas"
    assert post.metadata["label"] == "Jürgen Habermas"
    assert post.metadata["topic"] == TOPIC
    assert post.metadata["turns_observed"] == len(PERSONAL_ENTRIES)
    assert str(post.metadata["updated"]) == UPDATED

    assert text.count("## Turn ") == len(PERSONAL_ENTRIES)
    for entry in PERSONAL_ENTRIES:
        assert f"## Turn {entry.turn:03d} — {entry.speaker_label}" in text

    for label in ("Public claim", "Relation", "Targets", "My stance",
                  "Fallback", "Private note"):
        assert text.count(f"**{label}:**") == len(PERSONAL_ENTRIES)

    assert "**Public claim:** Meaning is use in a language game." in text
    assert "**My stance:** self" in text
    assert "**My stance:** conflict" in text
    assert "**My stance:** support" in text
    assert "**Fallback:** yes" in text
    assert "**Fallback:** no" in text
    assert f"**Private note:** {PRIVATE_NOTE}" in text
    assert "**Private note:** line one line two" in text

    fence = _extract_fence(text)
    graph = Graph()
    graph.parse(data=fence, format="turtle")
    observed = graph.value(RUN.turn_002, TALOS.privateNote)
    assert observed == Literal(PRIVATE_NOTE)


def test_personal_log_relation_and_targets_lines():
    text = _personal_log()
    assert "**Relation:** `ibis:respondsTo`\n" in text
    assert "**Relation:** `ibis:reframes` -> `turn_001`\n" in text
    assert ("**Relation:** `aif:conflicts` -> `turn_001`, `turn_002`\n"
            in text)
    # The first entry has no targets: the line carries no arrow and no ids.
    assert "\n**Targets:**\n" in text
    assert "\n**Targets:** `turn_001`\n" in text
    assert "\n**Targets:** `turn_001`, `turn_002`\n" in text


def test_personal_log_turtle_snapshot_carries_stance_and_observed_by():
    graph = Graph()
    graph.parse(data=_extract_fence(_personal_log()), format="turtle")
    agent = RUN["agent_Habermas"]
    first = RUN.turn_001
    assert graph.value(first, TALOS.observedBy) == agent
    assert graph.value(first, TALOS.stance) == Literal("self")
    assert graph.value(first, TALOS.fallback).toPython() is False
    assert graph.value(RUN.turn_003, TALOS.fallback).toPython() is True


def test_private_text_is_only_in_the_personal_log():
    log = _personal_log()
    canvas_text = json.dumps(_canvas(), ensure_ascii=False)
    transcript_text = _transcript(THREE_TIMINGS, "strict")
    turtle_text = _turtle(THREE_TIMINGS, _summary(THREE_TIMINGS, "strict"))
    for artifact in (canvas_text, transcript_text, turtle_text):
        assert PRIVATE_NOTE not in artifact
        assert SYSTEM_PROMPT not in artifact
    assert PRIVATE_NOTE in log
    assert SYSTEM_PROMPT not in log


def test_parse_personal_log_round_trips_every_field():
    text = _personal_log()
    view = parse_personal_log(text)
    assert isinstance(view, PersonalLogView)
    assert view.run_id == RUN_ID
    assert view.agent_id == "Habermas"
    assert view.label == "Jürgen Habermas"
    assert view.turns_observed == len(PERSONAL_ENTRIES)
    assert view.updated == UPDATED
    assert view.rdf == _extract_fence(text)
    assert len(view.entries) == len(PERSONAL_ENTRIES)
    for parsed, source in zip(view.entries, PERSONAL_ENTRIES):
        assert isinstance(parsed, PersonalLogEntry)
        assert parsed.turn == source.turn
        assert parsed.speaker_label == source.speaker_label
        assert parsed.public_claim == " ".join(source.public_claim.split())
        assert parsed.relation == source.relation
        assert parsed.targets == source.targets
        assert parsed.stance == source.stance
        assert parsed.note == " ".join(source.note.split())
        assert parsed.fallback == source.fallback


def test_parse_personal_log_requires_my_stance():
    text = _personal_log()
    broken = re.sub(r"^\*\*My stance:\*\*.*\n", "", text, count=1,
                    flags=re.MULTILINE)
    assert broken != text
    with pytest.raises(PersonalLogParseError):
        parse_personal_log(broken)


def test_parse_personal_log_requires_frontmatter_keys():
    text = _personal_log()
    broken = re.sub(r"^run_id:.*\n", "", text, count=1, flags=re.MULTILINE)
    assert broken != text
    with pytest.raises(PersonalLogParseError):
        parse_personal_log(broken)

    wrong_type = text.replace("type: personal-deliberation-log",
                              "type: something-else", 1)
    with pytest.raises(PersonalLogParseError):
        parse_personal_log(wrong_type)


def test_parse_personal_log_requires_the_rdf_snapshot():
    text = _personal_log()
    broken = text.split("## RDF snapshot", 1)[0]
    with pytest.raises(PersonalLogParseError):
        parse_personal_log(broken)


def test_parse_personal_log_accepts_the_spec_style_unquoted_timestamp():
    sealed = "updated: '2026-10-28T15:31:04Z'"
    assert sealed in _personal_log()
    view = parse_personal_log(
        _personal_log().replace(sealed, "updated: 2026-10-28T15:31:04Z"))
    assert view.updated == UPDATED


def test_parse_personal_log_keeps_the_snapshot_when_a_note_contains_a_fence():
    note = "a ``` marker inside the note"
    entries = (PersonalEntry(
        turn=1, speaker="Habermas", speaker_label="Jürgen Habermas",
        public_claim="A claim.", relation="ibis:respondsTo", targets=(),
        stance="self", note=note, fallback=False),)
    text = _personal_log(entries=entries)
    view = parse_personal_log(text)
    assert view.rdf == _extract_fence(text)
    graph = Graph()
    graph.parse(data=view.rdf, format="turtle")
    assert graph.value(RUN.turn_001, TALOS.privateNote) == Literal(note)


def test_parse_personal_log_rejects_a_turn_count_mismatch():
    text = _personal_log().replace(
        "turns_observed: 3", "turns_observed: 2", 1)
    assert "turns_observed: 2" in text
    with pytest.raises(PersonalLogParseError, match="turns_observed"):
        parse_personal_log(text)


def test_parse_personal_log_rejects_a_malformed_turn_heading():
    text = _personal_log().replace(
        "## Turn 002 — Ludwig Wittgenstein",
        "## Turn 2 — Ludwig Wittgenstein", 1)
    assert "## Turn 2 —" in text
    with pytest.raises(PersonalLogParseError, match="malformed turn heading"):
        parse_personal_log(text)


def test_empty_personal_log_round_trips_with_no_entries():
    text = _personal_log(entries=())
    view = parse_personal_log(text)
    assert view.entries == ()
    assert view.turns_observed == 0
    Graph().parse(data=view.rdf, format="turtle")


# ── determinism ─────────────────────────────────────────────────────────────

def test_renderers_are_byte_identical_on_repeat():
    summary = _summary(THREE_TIMINGS, "strict")
    first = _canvas()
    second = _canvas()
    assert json.dumps(first, ensure_ascii=False) == json.dumps(
        second, ensure_ascii=False)
    assert first == second

    assert _transcript(THREE_TIMINGS, "strict") == _transcript(
        THREE_TIMINGS, "strict")
    assert _turtle(THREE_TIMINGS, summary) == _turtle(THREE_TIMINGS, summary)
    assert _personal_log() == _personal_log()


# ── run folder, atomic writes and the artifact store ────────────────────────

STARTED_AT = "2026-10-28T15:30:00Z"
RUNS_REL = "04_Workflows/parliamentary_deliberation/runs"
SCHEME_SHA256 = "ab" * 32


def _scheme():
    return DeliberationScheme(
        source_path=Path(SCHEME_PATH),
        source_sha256=SCHEME_SHA256,
        turns=(
            SchemeTurn(1, "Habermas", "Initial Stance", "Validity",
                       "ibis:Position"),
            SchemeTurn(2, "Wittgenstein", "Reframing", "Language Game",
                       "ibis:reframes"),
            SchemeTurn(3, "Newton", "Rebuttal", "Consent", "aif:conflicts"),
        ),
    )


def _roster(participants=PROFILES, observers=None):
    return RosterResolution(
        participants=tuple(participants),
        observers=tuple(PROFILES if observers is None else observers),
        skipped=({"agent_id": "Ghost", "reason": "missing note"},),
        warnings=(),
    )


def _make_vault(tmp_path):
    vault = tmp_path / "vault"
    scheme_path = vault / SCHEME_PATH
    scheme_path.parent.mkdir(parents=True)
    scheme_path.write_text("# Deliberation scheme\n", encoding="utf-8")
    return vault, scheme_path


def _build_store(*, run_dir, vault_root, **overrides):
    params = {
        "run_dir": run_dir,
        "vault_root": vault_root,
        "run_id": RUN_ID,
        "topic": TOPIC,
        "max_chars": 100,
        "options": DeliberationOptions(),
        "scheme": _scheme(),
        "scheme_rel_path": SCHEME_PATH,
        "roster": _roster(),
        "profiles": PROFILES,
        "started_at": STARTED_AT,
        "warnings": [],
        "wall_clock": lambda: UPDATED,
    }
    params.update(overrides)
    return ArtifactStore(**params)


def _make_store(tmp_path, *, roster=None, profiles=None, run_id=RUN_ID,
                wall_clock=lambda: UPDATED, warnings=None):
    vault, scheme_path = _make_vault(tmp_path)
    run_dir, created_id = create_run_directory(
        scheme_path=scheme_path, vault_root=vault, run_id=run_id)
    store = _build_store(
        run_dir=run_dir, vault_root=vault, run_id=created_id,
        roster=_roster() if roster is None else roster,
        profiles=PROFILES if profiles is None else profiles,
        wall_clock=wall_clock,
        warnings=[] if warnings is None else warnings)
    return store, vault, scheme_path


def _initial_timing():
    return RunTiming(
        run_id=RUN_ID,
        started_at=STARTED_AT,
        finished_at=None,
        duration_ms=120.0,
        setup_ms=120.0,
        turns_ms=0.0,
        teardown_ms=0.0,
        unaccounted_ms=0.0,
        turns=(),
    )


def _snapshot_timing(timings):
    return dataclasses.replace(_run_timing(timings), finished_at=None)


def _store_with_three_turns(tmp_path, *, profiles=None):
    if profiles is None:
        store, _, _ = _make_store(tmp_path)
    else:
        roster = RosterResolution(
            participants=tuple(profiles), observers=tuple(profiles),
            skipped=(), warnings=())
        store, _, _ = _make_store(
            tmp_path, roster=roster, profiles=profiles)
    store.write_initial(_initial_timing())
    return store, _run_timing(THREE_TIMINGS)


def test_store_writes_a_real_run_folder_and_atomic_artifacts(tmp_path):
    store, timing = _store_with_three_turns(tmp_path)
    warnings = store.write_turn(THREE_RECORDS, timing)
    run_dir = store.run_dir
    assert (run_dir / "conversation.canvas").is_file()
    assert (run_dir / "conversation.md").is_file()
    assert (run_dir / "conversation.ttl").is_file()
    assert (run_dir / "run.json").is_file()
    assert (run_dir / "timings.json").is_file()
    assert (run_dir / "agents" / "Habermas"
            / "personal_obsidian_logs.md").is_file()
    manifest = json.loads((run_dir / "run.json").read_text())
    assert manifest["options"] == {
        "observer_roster": "scheme", "on_disconnect": "stop",
        "token_accounting": "strict", "memory_enabled": True,
        "apopsis_live": True}
    assert manifest["turns_completed"] == 3
    assert manifest["artifacts"]["canvas"] == "conversation.canvas"
    agents = manifest["roster"]["agents"]
    assert [a["agent_id"] for a in agents] == [
        "Habermas", "Wittgenstein", "Newton"]
    assert agents[0]["role"] == "speaker"
    assert agents[0]["log_path"] == "agents/Habermas/personal_obsidian_logs.md"
    assert warnings == []


def test_manifest_freezes_prompt_hashes_and_generation_params(tmp_path):
    profiles = tuple(
        dataclasses.replace(profile, seed=11, top_p=0.8, max_tokens=300)
        for profile in PROFILES)
    store, _ = _store_with_three_turns(tmp_path, profiles=profiles)
    store.write_initial(_initial_timing())

    manifest = json.loads((store.run_dir / "run.json").read_text())
    for row, profile in zip(manifest["roster"]["agents"], profiles):
        expected = hashlib.sha256(
            build_system_prompt(profile.system_prompt, store._max_chars)
            .encode("utf-8")).hexdigest()
        assert row["prompt_sha256"] == expected
        assert (row["seed"], row["top_p"], row["max_tokens"]) == (
            11, 0.8, 300)


def test_manifest_memory_block_and_digest_are_deterministic(tmp_path):
    store, timing = _store_with_three_turns(tmp_path)
    retrievals = [
        {"turn": 1, "role": "active", "agent_id": "Habermas",
         "query": "Legitimacy?", "reason": "retrieved",
         "retrieved_chunk_ids": ["hv-001", "hv-002"]},
        {"turn": 1, "role": "observer", "agent_id": "Wittgenstein",
         "query": "Legitimacy?", "reason": "no-memory",
         "retrieved_chunk_ids": []},
    ]

    store.write_turn(THREE_RECORDS, timing, memory=retrievals)
    first = json.loads((store.run_dir / "run.json").read_text())["memory"]

    assert first["enabled"] is True
    assert first["retrievals"] == retrievals
    payload = json.dumps(
        {"enabled": True, "retrievals": retrievals},
        sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    assert first["snapshot_digest"] == hashlib.sha256(
        payload.encode("utf-8")).hexdigest()

    store.write_turn(THREE_RECORDS, timing, memory=list(reversed(retrievals)))
    second = json.loads((store.run_dir / "run.json").read_text())["memory"]
    assert second["snapshot_digest"] == first["snapshot_digest"]


def test_write_memory_rewrites_only_the_manifest(tmp_path):
    store, timing = _store_with_three_turns(tmp_path)
    store.write_turn(THREE_RECORDS, timing)
    watched = [store.run_dir / name for name in (
        "conversation.canvas", "conversation.md", "conversation.ttl",
        "timings.json")]
    before = {path: path.read_bytes() for path in watched}

    store.write_memory([{
        "turn": 1, "role": "active", "agent_id": "Habermas",
        "query": "q", "reason": "retrieved", "retrieved_chunk_ids": ["a"]}])

    assert {path: path.read_bytes() for path in watched} == before
    manifest = json.loads((store.run_dir / "run.json").read_text())
    assert manifest["memory"]["retrievals"][0]["retrieved_chunk_ids"] == ["a"]


def test_memory_block_does_not_copy_chunk_text(tmp_path):
    store, timing = _store_with_three_turns(tmp_path)
    store.write_turn(THREE_RECORDS, timing, memory=[{
        "turn": 1, "role": "active", "agent_id": "Habermas",
        "query": "q", "reason": "retrieved",
        "retrieved_chunk_ids": ["a"]}])

    text = (store.run_dir / "run.json").read_text()
    assert "chunk_text" not in text
    assert "SECRET STORED RECORD" not in text


def test_grounded_turn_emits_evidence_nodes_and_weights(tmp_path):
    record = dataclasses.replace(
        THREE_RECORDS[0], evidence_ids=("hv-1", "hv-2"))
    store, timing = _store_with_three_turns(tmp_path)
    store.write_turn((record,), timing)

    graph = Graph().parse(store.run_dir / "conversation.ttl",
                          format="turtle")
    turn = RUN[record.id]
    evidence = {str(obj) for obj in graph.objects(turn, SCHEMA.isBasedOn)}
    assert evidence == {
        "https://talos.local/evidence/hv-1",
        "https://talos.local/evidence/hv-2",
    }
    for uri in evidence:
        node = URIRef(uri)
        assert (node, RDF.type, EX.Evidence) in graph
        assert float(next(graph.objects(node, EX.justificationWeight))) == (
            pytest.approx(1 / 3))
    assert float(next(graph.objects(turn, EX.justificationWeight))) == (
        pytest.approx(2 / 3))


def test_ungrounded_turn_emits_no_weight_or_edge(tmp_path):
    store, timing = _store_with_three_turns(tmp_path)
    store.write_turn(THREE_RECORDS, timing)

    graph = Graph().parse(store.run_dir / "conversation.ttl",
                          format="turtle")
    turn = RUN[THREE_RECORDS[0].id]
    assert not list(graph.objects(turn, EX.justificationWeight))
    assert not list(graph.objects(turn, SCHEMA.isBasedOn))


def test_duplicate_evidence_ids_collapse_and_weight_is_capped(tmp_path):
    record = dataclasses.replace(
        THREE_RECORDS[0], evidence_ids=("a", "a", "b", "c", "d"))
    store, timing = _store_with_three_turns(tmp_path)
    store.write_turn((record,), timing)
    graph = Graph().parse(store.run_dir / "conversation.ttl",
                          format="turtle")
    turn = RUN[record.id]
    assert len(list(graph.objects(turn, SCHEMA.isBasedOn))) == 4
    assert float(next(graph.objects(turn, EX.justificationWeight))) == 1.0


def test_manifest_evidence_block_is_deterministic(tmp_path):
    store, timing = _store_with_three_turns(tmp_path)
    records = [
        {"turn": 2, "agent_id": "Wittgenstein", "evidence_ids": [],
         "rejected_evidence_ids": ["ghost"]},
        {"turn": 1, "agent_id": "Habermas", "evidence_ids": ["hv-1"],
         "rejected_evidence_ids": []},
    ]
    store.write_turn(THREE_RECORDS, timing, evidence=records)
    first = json.loads((store.run_dir / "run.json").read_text())["evidence"]
    assert first["turns"] == [records[1], records[0]]

    store.write_turn(THREE_RECORDS, timing, evidence=list(reversed(records)))
    second = json.loads((store.run_dir / "run.json").read_text())["evidence"]
    assert second == first


def test_generate_run_id_is_a_utc_timestamp_with_six_hex(tmp_path):
    fixed = datetime(2026, 10, 28, 15, 30, 0, tzinfo=timezone.utc)
    run_id = generate_run_id(fixed)
    assert re.fullmatch(r"20261028-153000-[0-9a-f]{6}", run_id)
    assert generate_run_id(fixed) != generate_run_id(fixed)
    assert re.fullmatch(
        r"\d{8}-\d{6}-[0-9a-f]{6}", generate_run_id())


def test_create_run_directory_creates_runs_beside_the_scheme(tmp_path):
    vault, scheme_path = _make_vault(tmp_path)
    run_dir, run_id = create_run_directory(
        scheme_path=scheme_path, vault_root=vault)
    assert re.fullmatch(r"\d{8}-\d{6}-[0-9a-f]{6}", run_id)
    assert run_dir == scheme_path.parent / "runs" / run_id
    assert run_dir.is_dir()
    assert run_dir.resolve().is_relative_to(vault.resolve())


def test_create_run_directory_requires_an_existing_scheme_file(tmp_path):
    vault, scheme_path = _make_vault(tmp_path)
    with pytest.raises(ArtifactWriteError, match="does not exist"):
        create_run_directory(
            scheme_path=scheme_path.with_name("missing.md"),
            vault_root=vault)
    assert not (scheme_path.parent / "runs").exists()


def test_create_run_directory_uses_exist_ok_false_and_retries_on_collision(
        tmp_path, monkeypatch):
    vault, scheme_path = _make_vault(tmp_path)
    runs = scheme_path.parent / "runs"
    runs.mkdir(parents=True)
    (runs / "taken-id").mkdir()
    calls = []

    def fake_id(now=None):
        calls.append(now)
        return "taken-id" if len(calls) == 1 else "fresh-id"

    monkeypatch.setattr(
        "talos_src.core.deliberation.artifacts.generate_run_id", fake_id)
    run_dir, run_id = create_run_directory(
        scheme_path=scheme_path, vault_root=vault)
    assert (run_id, run_dir) == ("fresh-id", runs / "fresh-id")
    assert run_dir.is_dir()
    assert (runs / "taken-id").is_dir()
    assert len(calls) == 2


def test_create_run_directory_gives_up_after_five_generated_collisions(
        tmp_path, monkeypatch):
    vault, scheme_path = _make_vault(tmp_path)
    runs = scheme_path.parent / "runs"
    runs.mkdir(parents=True)
    (runs / "stuck").mkdir()
    calls = []

    def stuck_id(now=None):
        calls.append(now)
        return "stuck"

    monkeypatch.setattr(
        "talos_src.core.deliberation.artifacts.generate_run_id", stuck_id)
    with pytest.raises(ArtifactWriteError, match="five"):
        create_run_directory(scheme_path=scheme_path, vault_root=vault)
    assert len(calls) == 5
    assert list(runs.iterdir()) == [runs / "stuck"]


def test_create_run_directory_refuses_a_colliding_explicit_run_id(tmp_path):
    vault, scheme_path = _make_vault(tmp_path)
    runs = scheme_path.parent / "runs"
    (runs / "explicit").mkdir(parents=True)
    with pytest.raises(ArtifactWriteError, match="already exists"):
        create_run_directory(
            scheme_path=scheme_path, vault_root=vault, run_id="explicit")
    assert [path.name for path in runs.iterdir()] == ["explicit"]


def test_create_run_directory_refuses_a_scheme_path_with_dotdot(tmp_path):
    vault, scheme_path = _make_vault(tmp_path)
    sneaky = (scheme_path.parent / ".." / scheme_path.parent.name
              / scheme_path.name)
    assert ".." in sneaky.parts
    with pytest.raises(ArtifactWriteError, match=r"'\.\.'"):
        create_run_directory(scheme_path=sneaky, vault_root=vault)


def test_create_run_directory_refuses_a_scheme_symlink_escaping_the_vault(
        tmp_path):
    vault, _ = _make_vault(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    target = outside / "scheme.md"
    target.write_text("# outside scheme\n", encoding="utf-8")
    link = vault / "scheme.md"
    os.symlink(target, link)
    with pytest.raises(ArtifactWriteError, match="escapes the vault"):
        create_run_directory(scheme_path=link, vault_root=vault)


def test_create_run_directory_refuses_a_runs_parent_symlink_escaping_the_vault(
        tmp_path):
    vault, scheme_path = _make_vault(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    os.symlink(outside, scheme_path.parent / "runs")
    with pytest.raises(ArtifactWriteError, match="escapes the vault"):
        create_run_directory(scheme_path=scheme_path, vault_root=vault)


@pytest.mark.skipif(os.geteuid() == 0, reason="root bypasses permissions")
def test_create_run_directory_wraps_an_unwritable_run_parent(tmp_path):
    vault, scheme_path = _make_vault(tmp_path)
    runs = scheme_path.parent / "runs"
    runs.mkdir()
    runs.chmod(0o555)
    try:
        with pytest.raises(ArtifactWriteError):
            create_run_directory(scheme_path=scheme_path, vault_root=vault)
        assert list(runs.iterdir()) == []
    finally:
        runs.chmod(0o755)


def test_store_requires_an_existing_run_directory_inside_the_vault(tmp_path):
    vault, _ = _make_vault(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    with pytest.raises(ArtifactWriteError, match="vault"):
        _build_store(run_dir=outside, vault_root=vault)

    link = vault / "linked-run"
    os.symlink(outside, link)
    with pytest.raises(ArtifactWriteError, match="vault"):
        _build_store(run_dir=link, vault_root=vault)

    with pytest.raises(ArtifactWriteError, match="directory"):
        _build_store(run_dir=vault / "missing", vault_root=vault)

    scratch = vault / "scratch"
    scratch.mkdir()
    with pytest.raises(ArtifactWriteError, match=r"'\.\.'"):
        _build_store(
            run_dir=vault / "scratch" / ".." / "scratch", vault_root=vault)


def test_artifact_paths_switch_between_run_and_vault_relative(tmp_path):
    store, _, _ = _make_store(tmp_path)
    run_relative = store.artifact_paths(vault_relative=False)
    assert run_relative == {
        "canvas": "conversation.canvas",
        "transcript": "conversation.md",
        "graph": "conversation.ttl",
        "timings": "timings.json",
        "agents": "agents",
    }
    vault_relative = store.artifact_paths(vault_relative=True)
    prefix = f"{RUNS_REL}/{RUN_ID}"
    assert vault_relative == {
        key: f"{prefix}/{value}" for key, value in run_relative.items()}
    assert all("\\" not in value for value in vault_relative.values())


def test_roster_agents_rows_are_tab_ready_and_ordered(tmp_path):
    observer_only = _profile("Arendt", "Hannah Arendt")
    roster = RosterResolution(
        participants=PROFILES,
        observers=PROFILES + (observer_only,),
        skipped=(),
        warnings=(),
    )
    store, _, _ = _make_store(
        tmp_path, roster=roster, profiles=PROFILES + (observer_only,))
    rows = store.roster_agents()
    assert [row["agent_id"] for row in rows] == [
        "Habermas", "Wittgenstein", "Newton", "Arendt"]
    assert rows[0] == {
        "agent_id": "Habermas",
        "label": "Jürgen Habermas",
        "role": "speaker",
        "note_path": "04_Workflows/parliamentary_deliberation/agents/"
                     "Habermas.md",
        "model": "deepseek-chat",
        "temperature": 0.7,
        "stage": "speaker",
        "prompt_sha256": hashlib.sha256(
            build_system_prompt(SYSTEM_PROMPT, 100)
            .encode("utf-8")).hexdigest(),
        "top_p": None,
        "seed": None,
        "max_tokens": None,
        "log_path": "agents/Habermas/personal_obsidian_logs.md",
    }
    assert [row["role"] for row in rows] == [
        "speaker", "speaker", "speaker", "observer"]


def test_agent_directory_slugs_are_sanitized_and_collisions_disambiguated(
        tmp_path):
    slash = _profile("a/b", "A/B")
    question = _profile("a?b", "A?B")
    punctuation = _profile("???", "???")
    profiles = (slash, question, punctuation)
    roster = RosterResolution(
        participants=profiles, observers=profiles, skipped=(), warnings=())
    store, _, _ = _make_store(tmp_path, roster=roster, profiles=profiles)
    store.write_initial(_initial_timing())

    hashed = "ab-" + hashlib.sha256("a?b".encode("utf-8")).hexdigest()[:8]
    log_paths = [row["log_path"] for row in store.roster_agents()]
    assert log_paths == [
        "agents/ab/personal_obsidian_logs.md",
        f"agents/{hashed}/personal_obsidian_logs.md",
        "agents/agent/personal_obsidian_logs.md",
    ]
    for row in store.roster_agents():
        slug = row["log_path"].split("/")[1]
        assert re.fullmatch(r"[A-Za-z0-9_-]+", slug)
        assert (store.run_dir / row["log_path"]).is_file()
    dirs = sorted(path.name for path in (store.run_dir / "agents").iterdir())
    assert len(dirs) == len(set(dirs)) == 3


def test_write_initial_creates_empty_logs_for_every_roster_agent(tmp_path):
    observer_only = _profile("Arendt", "Hannah Arendt")
    roster = RosterResolution(
        participants=PROFILES,
        observers=PROFILES + (observer_only,),
        skipped=({"agent_id": "Ghost", "reason": "missing note"},),
        warnings=(),
    )
    store, _, _ = _make_store(
        tmp_path, roster=roster, profiles=PROFILES + (observer_only,))
    store.write_initial(_initial_timing())

    for agent_id in ("Habermas", "Wittgenstein", "Newton", "Arendt"):
        log_path = (store.run_dir / "agents" / agent_id
                    / "personal_obsidian_logs.md")
        assert log_path.is_file()
        view = parse_personal_log(log_path.read_text())
        assert view.agent_id == agent_id
        assert view.entries == ()
        assert view.turns_observed == 0
        assert view.updated == UPDATED

    manifest = json.loads((store.run_dir / "run.json").read_text())
    assert manifest["status"] == "running"
    assert manifest["turns_completed"] == 0
    assert manifest["finished_at"] is None
    assert manifest["started_at"] == STARTED_AT
    assert manifest["timing"]["total_tokens"] is None
    assert manifest["timing"]["tokens_complete"] is False
    assert manifest["timing"]["token_reported_calls"] == 0
    assert manifest["timing"]["token_missing_calls"] == 0
    assert manifest["roster"]["participants"] == [
        "Habermas", "Wittgenstein", "Newton"]
    assert manifest["roster"]["observers"] == [
        "Habermas", "Wittgenstein", "Newton", "Arendt"]
    assert [row["role"] for row in manifest["roster"]["agents"]] == [
        "speaker", "speaker", "speaker", "observer"]
    assert manifest["roster"]["skipped"] == [
        {"agent_id": "Ghost", "reason": "missing note"}]
    assert manifest["scheme"]["path"] == SCHEME_PATH
    assert manifest["scheme"]["sha256"] == SCHEME_SHA256
    assert [turn["index"] for turn in manifest["scheme"]["turns"]] == [1, 2, 3]
    assert set(manifest["artifacts"]) == {
        "canvas", "transcript", "graph", "timings"}
    assert manifest["artifacts"]["timings"] == "timings.json"


@pytest.mark.parametrize("status", ["completed", "stopped", "failed"])
def test_write_terminal_records_status_finished_at_and_error(tmp_path, status):
    store, _ = _store_with_three_turns(tmp_path)
    store.write_turn(THREE_RECORDS, _snapshot_timing(THREE_TIMINGS))
    finished = _run_timing(THREE_TIMINGS)
    error = "provider exploded" if status == "failed" else None
    store.write_terminal(status=status, timing=finished, error=error)

    manifest = json.loads((store.run_dir / "run.json").read_text())
    assert manifest["status"] == status
    assert manifest["finished_at"] == finished.finished_at
    assert manifest["turns_completed"] == len(THREE_RECORDS)
    if error is None:
        assert "error" not in manifest
    else:
        assert manifest["error"] == error


def test_write_terminal_rejects_an_unknown_status(tmp_path):
    store, timing = _store_with_three_turns(tmp_path)
    with pytest.raises(ValueError):
        store.write_terminal(status="running", timing=timing)


def test_only_the_timing_report_write_failure_is_tolerated(tmp_path,
                                                           monkeypatch):
    store, timing = _store_with_three_turns(tmp_path)
    (store.run_dir / "timings.json").unlink()
    original = store._write_json

    def failing(path, data):
        if Path(path).name == "timings.json":
            raise OSError("disk full")
        return original(path, data)

    monkeypatch.setattr(store, "_write_json", failing)
    warnings = store.write_turn(THREE_RECORDS, timing)
    assert warnings
    assert "timings.json" in warnings[0]
    assert "disk full" in warnings[0]
    assert not (store.run_dir / "timings.json").exists()
    for name in ("conversation.canvas", "conversation.md",
                 "conversation.ttl", "run.json"):
        assert (store.run_dir / name).is_file()
    manifest = json.loads((store.run_dir / "run.json").read_text())
    assert manifest["turns_completed"] == len(THREE_RECORDS)
    assert warnings == manifest["warnings"]


def test_timing_report_failure_leaks_no_absolute_path_into_the_manifest(
        tmp_path):
    store, timing = _store_with_three_turns(tmp_path)
    report_path = store.run_dir / "timings.json"
    report_path.unlink()
    report_path.mkdir()

    warnings = store.write_turn(THREE_RECORDS, timing)

    assert warnings
    assert any("timings.json" in warning for warning in warnings)
    for name in ("conversation.canvas", "conversation.md",
                 "conversation.ttl"):
        assert (store.run_dir / name).is_file()

    manifest = json.loads((store.run_dir / "run.json").read_text())
    assert manifest["turns_completed"] == len(THREE_RECORDS)
    serialized = json.dumps(manifest)
    assert str(tmp_path) not in serialized
    assert str(store.run_dir) not in serialized
    assert str(tmp_path) not in json.dumps(manifest["warnings"])
    for value in re.findall(r'"((?:[^"\\]|\\.)*)"', serialized):
        assert not value.startswith("/"), value


def test_a_public_artifact_write_failure_raises_artifact_write_error(tmp_path):
    store, timing = _store_with_three_turns(tmp_path)
    (store.run_dir / "run.json").unlink()
    (store.run_dir / "run.json").mkdir()
    with pytest.raises(ArtifactWriteError):
        store.write_turn(THREE_RECORDS, timing)


def test_write_personal_logs_uses_one_wall_clock_value_per_invocation(tmp_path):
    calls = []

    def clock():
        calls.append(1)
        return UPDATED

    store, _, _ = _make_store(tmp_path, wall_clock=clock)
    store.write_initial(_initial_timing())
    calls.clear()
    store.write_personal_logs({
        "Newton": PERSONAL_ENTRIES,
        "Habermas": PERSONAL_ENTRIES[:1],
    })
    assert len(calls) == 1
    for agent_id in ("Habermas", "Newton"):
        view = parse_personal_log(
            (store.run_dir / "agents" / agent_id
             / "personal_obsidian_logs.md").read_text())
        assert view.updated == UPDATED
    assert parse_personal_log(
        (store.run_dir / "agents" / "Newton"
         / "personal_obsidian_logs.md").read_text()).turns_observed == 3


def test_write_personal_logs_rejects_an_agent_outside_the_roster(tmp_path):
    store, _ = _store_with_three_turns(tmp_path)
    with pytest.raises(ArtifactWriteError, match="Ghost"):
        store.write_personal_logs({"Ghost": PERSONAL_ENTRIES})


def test_rewriting_the_same_records_is_byte_identical(tmp_path):
    store, _ = _store_with_three_turns(tmp_path)
    timing = _snapshot_timing(THREE_TIMINGS)
    entries = {
        "Habermas": PERSONAL_ENTRIES,
        "Wittgenstein": PERSONAL_ENTRIES[:1],
        "Newton": (),
    }
    watched = [
        store.run_dir / name for name in (
            "conversation.canvas", "conversation.md", "conversation.ttl",
            "run.json", "timings.json")
    ] + [
        store.run_dir / "agents" / agent_id / "personal_obsidian_logs.md"
        for agent_id in ("Habermas", "Wittgenstein", "Newton")
    ]

    store.write_turn(THREE_RECORDS, timing)
    store.write_personal_logs(entries)
    first = {path: path.read_bytes() for path in watched}

    store.write_turn(THREE_RECORDS, timing)
    store.write_personal_logs(entries)
    second = {path: path.read_bytes() for path in watched}
    assert first == second


def test_manifest_contains_no_prompts_keys_or_absolute_paths(tmp_path):
    store, timing = _store_with_three_turns(tmp_path)
    store.write_turn(THREE_RECORDS, timing)
    text = (store.run_dir / "run.json").read_text()
    manifest = json.loads(text)

    assert SYSTEM_PROMPT not in text
    assert PRIVATE_NOTE not in text
    assert "system_prompt" not in text
    assert "api_key" not in text.casefold()
    assert "sk-" not in text
    assert str(tmp_path) not in text
    assert str(store.run_dir) not in text
    for row in manifest["roster"]["agents"]:
        assert not Path(row["note_path"]).is_absolute()
        assert not Path(row["log_path"]).is_absolute()
    assert not Path(manifest["scheme"]["path"]).is_absolute()
    assert not any(
        Path(value).is_absolute() for value in manifest["artifacts"].values())
