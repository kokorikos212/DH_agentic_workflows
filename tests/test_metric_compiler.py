"""Metric-TTL compiler: a completed run folder in, an auditable graph out.

Every test builds its input with the production renderers — ``render_turtle``
writes ``conversation.ttl``, ``RunTiming.report`` writes ``timings.json`` and
``ArtifactStore`` writes ``run.json`` — then reads the compiler's output back
with rdflib and runs the six canonical presets against it. Nothing is mocked:
the artifacts on disk are byte-for-byte what an engine run leaves behind.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from rdflib import Graph, Literal, Namespace
from rdflib.namespace import RDF, RDFS, XSD

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402,F401 — binds talos_src and the engine roots

from talos_src.core.deliberation.artifacts import (  # noqa: E402
    ArtifactStore,
    create_run_directory,
)
from talos_src.core.deliberation.metric_compiler import (  # noqa: E402
    METRICS_NAME,
    MetricCompileError,
    compile_run_metrics,
)
from talos_src.core.deliberation.timing import (  # noqa: E402
    CallTiming,
    RunTiming,
    TurnTiming,
)
from talos_src.core.deliberation.types import (  # noqa: E402
    AgentProfile,
    DeliberationOptions,
    DeliberationScheme,
    RosterResolution,
    SchemeTurn,
    TurnRecord,
)
from talos_src.core.discourse_graph.ontology import (  # noqa: E402
    EX,
    JUSTIFICATION_WEIGHT,
)
from talos_src.core.discourse_graph.sparql import (  # noqa: E402
    PRESET_QUERIES,
    evaluate_presets,
    execute_query,
)

RUN_ID = "20261117-120000-a1b2c3"
TOPIC = "Should the city fund public labs?"
STARTED_AT = "2026-11-17T12:00:00Z"
FINISHED_AT = "2026-11-17T12:00:05Z"
SCHEME_REL = "04_Workflows/parliamentary_deliberation/scheme.md"
RUN = Namespace(f"https://talos.local/run/{RUN_ID}/")

IBIS = Namespace("http://purl.org/ibis#")
SKOS = Namespace("http://www.w3.org/2004/02/skos/core#")
SCHEMA = Namespace("https://schema.org/")
PROV = Namespace("http://www.w3.org/ns/prov#")
TALOS = Namespace("http://talos.ai/ontology/deliberation#")

OPTIONS = DeliberationOptions()


def _profile(agent_id, label):
    return AgentProfile(
        agent_id=agent_id,
        label=label,
        note_path=f"04_Workflows/parliamentary_deliberation/{agent_id}.md",
        model="deepseek-chat",
        temperature=0.7,
        stage="speaker",
        system_prompt=f"You are {label}.",
    )


PROFILES = (
    _profile("Habermas", "Jürgen Habermas"),
    _profile("Wittgenstein", "Ludwig Wittgenstein"),
    _profile("Newton", "Isaac Newton"),
)


def _record(index, agent_id, label, move, target_concept, ontology_hint,
            reply, responds_to, relation):
    return TurnRecord(
        index=index,
        id=f"turn_{index:03d}",
        speaker=agent_id,
        agent_id=agent_id,
        label=label,
        move=move,
        target_concept=target_concept,
        ontology_hint=ontology_hint,
        reply=reply,
        responds_to=responds_to,
        relation=relation,
        char_count=len(reply),
        max_chars=200,
        truncated=False,
    )


RECORDS = (
    _record(
        1, "Habermas", "Jürgen Habermas", "Initial Stance", "Legitimacy",
        "ibis:Position",
        "Legitimate procedure requires that every affected party can "
        "contest the terms of the debate.",
        ("topic",), "ibis:respondsTo"),
    _record(
        2, "Wittgenstein", "Ludwig Wittgenstein", "Rebutal", "Rule Following",
        "ibis:rebuts",
        "Legitimacy is only as stable as the shared rule-following practice "
        "that the room already takes for granted.",
        ("turn_001",), "ibis:rebuts"),
    _record(
        3, "Newton", "Isaac Newton", "Synthesis", "Force | Mass",
        "aif:supports",
        "A synthesis can measure the institutional mass each claim carries "
        "without pretending the two vocabularies are identical.",
        ("turn_002",), "aif:supports"),
)

#: turn_total_ms is what the compiler converts to ex:durationSeconds.
TURN_TOTALS_MS = {1: 1000.0, 2: 2500.0, 3: 500.0}
TURN_ACTIVE_MS = {1: 700.0, 2: 1800.0, 3: 350.0}


def _timing(index, agent_id, reply_chars):
    active_ms = TURN_ACTIVE_MS[index]
    observer_wall_ms = 200.0
    return TurnTiming(
        turn=index,
        agent_id=agent_id,
        active_ms=active_ms,
        validation_ms=50.0,
        commit_ms=50.0,
        self_observation_ms=50.0,
        observer_wall_ms=observer_wall_ms,
        turn_total_ms=TURN_TOTALS_MS[index],
        unaccounted_ms=max(
            0.0,
            TURN_TOTALS_MS[index] - active_ms - observer_wall_ms - 150.0),
        reply_chars=reply_chars,
        active_attempts=(
            CallTiming(
                agent_id=agent_id, role="active", turn=index, attempt=1,
                model="deepseek-chat", ok=True, ms=active_ms,
                prompt_chars=900, reply_chars=reply_chars,
                prompt_tokens=700, completion_tokens=80, total_tokens=780),
        ),
        observer_calls=(),
    )


TURN_TIMINGS = tuple(
    _timing(record.index, record.agent_id, record.char_count)
    for record in RECORDS)

SUMMARY = {
    "duration_ms": 5000.0,
    "setup_ms": 100.0,
    "turns_ms": 4000.0,
    "teardown_ms": 50.0,
    "active_ms": 2850.0,
    "observer_wall_ms": 600.0,
    "observer_compute_ms": 600.0,
    "turns_per_minute": 36.0,
}

RUN_TIMING = RunTiming(
    run_id=RUN_ID,
    started_at=STARTED_AT,
    finished_at=FINISHED_AT,
    duration_ms=SUMMARY["duration_ms"],
    setup_ms=SUMMARY["setup_ms"],
    turns_ms=SUMMARY["turns_ms"],
    teardown_ms=SUMMARY["teardown_ms"],
    unaccounted_ms=0.0,
    turns=TURN_TIMINGS,
)

SCHEME_TURNS = tuple(
    SchemeTurn(
        index=record.index,
        speaker=record.agent_id,
        move=record.move,
        target_concept=record.target_concept,
        ontology_hint=record.ontology_hint,
    )
    for record in RECORDS)


def _write_run_folder(tmp_path: Path) -> Path:
    """A real completed run: conversation.ttl, timings.json and run.json."""
    vault = tmp_path / "vault"
    scheme_path = vault / SCHEME_REL
    scheme_path.parent.mkdir(parents=True)
    scheme_path.write_text("# deliberation scheme\n", encoding="utf-8")
    run_dir, created_id = create_run_directory(
        scheme_path=scheme_path, vault_root=vault, run_id=RUN_ID)
    assert created_id == RUN_ID

    store = ArtifactStore(
        run_dir=run_dir,
        vault_root=vault,
        run_id=RUN_ID,
        topic=TOPIC,
        max_chars=200,
        options=OPTIONS,
        scheme=DeliberationScheme(
            source_path=scheme_path,
            source_sha256="0" * 64,
            turns=SCHEME_TURNS),
        scheme_rel_path=SCHEME_REL,
        roster=RosterResolution(
            participants=PROFILES, observers=PROFILES,
            skipped=(), warnings=()),
        profiles=PROFILES,
        started_at=STARTED_AT,
        warnings=[],
        wall_clock=lambda: FINISHED_AT,
    )
    store.write_initial(RUN_TIMING)
    store.write_turn(RECORDS, RUN_TIMING)
    store.write_terminal(status="completed", timing=RUN_TIMING)

    assert (run_dir / "conversation.ttl").is_file()
    assert (run_dir / "timings.json").is_file()
    assert (run_dir / "run.json").is_file()
    return run_dir


@pytest.fixture
def run_dir(tmp_path):
    return _write_run_folder(tmp_path)


def _compiled_graph(run_dir: Path) -> Graph:
    output = compile_run_metrics(run_dir)
    return Graph().parse(output, format="turtle")


# ── the compiled document ────────────────────────────────────────────────────

class TestCompiledDocument:
    def test_compiles_the_run_folder_into_a_parseable_metrics_graph(self, run_dir):
        output = compile_run_metrics(run_dir)

        assert output == run_dir / METRICS_NAME
        assert output.is_file()
        graph = Graph().parse(output, format="turtle")
        assert (RUN.topic, RDF.type, IBIS.Issue) in graph
        assert len(set(graph.subjects(RDF.type, IBIS.Position))) == 3
        assert (RUN.agent_Habermas, RDF.type, SCHEMA.Person) in graph

    def test_recompiling_the_same_run_returns_identical_bytes(self, run_dir):
        first = compile_run_metrics(run_dir).read_bytes()
        second = compile_run_metrics(run_dir).read_bytes()

        assert first == second


# ── reified turns: Ti ────────────────────────────────────────────────────────

def _acts_for(graph: Graph, turn) -> list:
    return [
        act for act in graph.subjects(IBIS.asserts, turn)
        if (act, RDF.type, EX.SpeechAct) in graph
    ]


class TestSpeechActs:
    def test_reifies_one_speech_act_per_turn_with_speaker_and_duration(
            self, run_dir):
        graph = _compiled_graph(run_dir)
        assert len(set(graph.subjects(RDF.type, EX.SpeechAct))) == 3

        for record in RECORDS:
            acts = _acts_for(graph, RUN[record.id])
            assert len(acts) == 1, record.id
            act = acts[0]
            assert (act, RDF.type, EX.SpeechAct) in graph
            assert (act, RDF.type, PROV.Activity) in graph
            assert (act, SCHEMA.speaker,
                    RUN[f"agent_{record.agent_id}"]) in graph
            duration = next(graph.objects(act, EX.durationSeconds))
            assert float(duration) == pytest.approx(
                TURN_TOTALS_MS[record.index] / 1000.0)

    def test_duration_is_the_published_turn_total_in_seconds(self, run_dir):
        graph = _compiled_graph(run_dir)
        published = {
            row["turn"]: row["turn_total_ms"]
            for row in json.loads(
                (run_dir / "timings.json").read_text(encoding="utf-8"))["turns"]
        }
        for index, turn in enumerate(sorted(
                set(graph.subjects(RDF.type, IBIS.Position)),
                key=lambda node: int(next(graph.objects(
                    node, TALOS.turnNumber)))), start=1):
            act = _acts_for(graph, turn)[0]
            seconds = float(next(graph.objects(act, EX.durationSeconds)))
            assert seconds == pytest.approx(published[index] / 1000.0)

    def test_ti_reports_floor_seconds_per_speaker(self, run_dir):
        output = compile_run_metrics(run_dir)
        frame = execute_query(
            output.read_text(encoding="utf-8"),
            PRESET_QUERIES["Procedural Floor Time Distribution (Ti)"])

        assert "Error" not in frame.columns
        rows = {row["speakerName"]: row for row in frame.to_dict("records")}
        assert set(rows) == {profile.label for profile in PROFILES}
        assert float(rows["Jürgen Habermas"]["totalFloorTimeSeconds"]) == (
            pytest.approx(TURN_TOTALS_MS[1] / 1000.0))
        assert float(rows["Ludwig Wittgenstein"]["totalFloorTimeSeconds"]) == (
            pytest.approx(TURN_TOTALS_MS[2] / 1000.0))
        assert float(rows["Isaac Newton"]["totalFloorTimeSeconds"]) == (
            pytest.approx(TURN_TOTALS_MS[3] / 1000.0))
        assert all(int(row["turnCount"]) == 1 for row in rows.values())

    def test_reuses_an_existing_speech_act_instead_of_doubling_the_turn(
            self, run_dir):
        conversation = run_dir / "conversation.ttl"
        graph = Graph().parse(conversation, format="turtle")
        existing = RUN.existing_act
        graph.add((existing, RDF.type, EX.SpeechAct))
        graph.add((existing, SCHEMA.speaker, RUN.agent_Newton))
        graph.add((existing, IBIS.asserts, RUN.turn_003))
        conversation.write_text(
            graph.serialize(format="turtle"), encoding="utf-8")

        compiled = _compiled_graph(run_dir)

        acts = _acts_for(compiled, RUN.turn_003)
        assert set(acts) == {existing}
        duration = next(compiled.objects(existing, EX.durationSeconds))
        assert float(duration) == pytest.approx(
            TURN_TOTALS_MS[3] / 1000.0)


# ── target concepts: W_hub ──────────────────────────────────────────────────

class TestConcepts:
    def test_mints_a_concept_per_target_literal_and_links_the_turn(
            self, run_dir):
        graph = _compiled_graph(run_dir)
        concepts = set(graph.subjects(RDF.type, SKOS.Concept))
        assert {str(next(graph.objects(concept, RDFS.label)))
                for concept in concepts} == {
                    record.target_concept for record in RECORDS}

        for record in RECORDS:
            linked = [
                concept for concept in graph.objects(
                    RUN[record.id], SCHEMA.about)
                if (concept, RDF.type, SKOS.Concept) in graph
            ]
            assert len(linked) == 1
            assert (linked[0], RDFS.label,
                    Literal(record.target_concept)) in graph
            assert str(linked[0]).startswith(str(RUN))

    def test_hub_centrality_returns_each_concept_with_its_degree(self, run_dir):
        output = compile_run_metrics(run_dir)
        frame = execute_query(
            output.read_text(encoding="utf-8"),
            PRESET_QUERIES["Hub Centrality (W_hub)"])

        assert "Error" not in frame.columns
        rows = {
            row["conceptLabel"]: float(row["degreeCentrality"])
            for row in frame.to_dict("records")
        }
        assert rows == {
            record.target_concept: 1.0 for record in RECORDS}

    def test_a_repeated_target_literal_reuses_one_concept_hub(self, run_dir):
        conversation = run_dir / "conversation.ttl"
        graph = Graph().parse(conversation, format="turtle")
        graph.remove((RUN.turn_002, TALOS.targetConcept,
                      Literal("Rule Following")))
        graph.add((RUN.turn_002, TALOS.targetConcept, Literal("Legitimacy")))
        conversation.write_text(
            graph.serialize(format="turtle"), encoding="utf-8")

        output = compile_run_metrics(run_dir)
        compiled = Graph().parse(output, format="turtle")
        hubs = [
            concept for concept in compiled.subjects(RDF.type, SKOS.Concept)
            if (concept, RDFS.label, Literal("Legitimacy")) in compiled
        ]
        assert len(hubs) == 1
        assert hubs[0] in set(compiled.objects(RUN.turn_001, SCHEMA.about))
        assert hubs[0] in set(compiled.objects(RUN.turn_002, SCHEMA.about))

        frame = execute_query(
            output.read_text(encoding="utf-8"),
            PRESET_QUERIES["Hub Centrality (W_hub)"])
        rows = {
            row["conceptLabel"]: float(row["degreeCentrality"])
            for row in frame.to_dict("records")
        }
        assert rows == {"Legitimacy": 2.0, "Force | Mass": 1.0}


# ── universal response edges: D_nd ──────────────────────────────────────────

class TestResponseEdges:
    def test_every_position_responds_to_the_root_issue(self, run_dir):
        graph = _compiled_graph(run_dir)
        assert (RUN.topic, RDF.type, IBIS.Issue) in graph
        for record in RECORDS:
            assert (RUN[record.id], IBIS.respondsTo, RUN.topic) in graph

    def test_dnd_returns_the_cross_turn_rebuttal(self, run_dir):
        output = compile_run_metrics(run_dir)
        frame = execute_query(
            output.read_text(encoding="utf-8"),
            PRESET_QUERIES["Node Divergence (D_nd)"])

        assert "Error" not in frame.columns
        rows = frame.to_dict("records")
        assert len(rows) == 1
        assert rows[0]["issueLabel"] == TOPIC
        assert rows[0]["pos1Label"] == "Turn 002 — Ludwig Wittgenstein"
        assert rows[0]["pos2Label"] == "Turn 001 — Jürgen Habermas"


# ── no fabricated quality scores ────────────────────────────────────────────

class TestJustificationWeights:
    def test_no_weight_is_invented_without_evidence_edges(self, run_dir):
        source = Graph().parse(
            run_dir / "conversation.ttl", format="turtle")
        assert not list(source.triples((None, JUSTIFICATION_WEIGHT, None)))
        assert not list(source.triples((None, SCHEMA.isBasedOn, None)))

        graph = _compiled_graph(run_dir)

        assert not list(graph.triples((None, JUSTIFICATION_WEIGHT, None)))
        for record in RECORDS:
            assert not list(graph.objects(
                RUN[record.id], JUSTIFICATION_WEIGHT))

    def test_a_weight_already_in_the_conversation_graph_is_preserved(
            self, run_dir):
        conversation = run_dir / "conversation.ttl"
        source = Graph().parse(conversation, format="turtle")
        source.add((RUN.turn_001, JUSTIFICATION_WEIGHT,
                    Literal("0.8", datatype=XSD.float)))
        conversation.write_text(
            source.serialize(format="turtle"), encoding="utf-8")

        graph = _compiled_graph(run_dir)

        weights = list(graph.objects(RUN.turn_001, JUSTIFICATION_WEIGHT))
        assert len(weights) == 1
        assert float(weights[0]) == pytest.approx(0.8)


# ── the six presets the compiler exists to satisfy ─────────────────────────

class TestSixPresets:
    def test_every_preset_executes_and_returns_rows(self, run_dir):
        output = compile_run_metrics(run_dir)
        report = evaluate_presets(output.read_text(encoding="utf-8"))

        assert set(report["results"]) == set(PRESET_QUERIES)
        for name, result in report["results"].items():
            assert result["ok"], (name, result)
            assert result["rows"], f"{name} returned no rows"


# ── deliberate failure paths ────────────────────────────────────────────────

class TestFailureModes:
    def test_missing_conversation_ttl_fails_without_writing_output(self, run_dir):
        (run_dir / "conversation.ttl").unlink()

        with pytest.raises(FileNotFoundError):
            compile_run_metrics(run_dir)

        assert not (run_dir / METRICS_NAME).exists()

    def test_malformed_conversation_ttl_names_the_file(self, run_dir):
        (run_dir / "conversation.ttl").write_text(
            "this is not turtle", encoding="utf-8")

        with pytest.raises(MetricCompileError, match="conversation.ttl"):
            compile_run_metrics(run_dir)

        assert not (run_dir / METRICS_NAME).exists()

    def test_malformed_timings_json_names_the_file(self, run_dir):
        (run_dir / "timings.json").write_text("{not json", encoding="utf-8")

        with pytest.raises(MetricCompileError, match="timings.json"):
            compile_run_metrics(run_dir)

        assert not (run_dir / METRICS_NAME).exists()

    def test_malformed_run_json_names_the_file(self, run_dir):
        (run_dir / "run.json").write_text("[1, 2]", encoding="utf-8")

        with pytest.raises(MetricCompileError, match="run.json"):
            compile_run_metrics(run_dir)

        assert not (run_dir / METRICS_NAME).exists()

    def test_missing_run_id_is_reported(self, run_dir):
        path = run_dir / "run.json"
        manifest = json.loads(path.read_text(encoding="utf-8"))
        del manifest["run_id"]
        path.write_text(json.dumps(manifest), encoding="utf-8")

        with pytest.raises(MetricCompileError, match="run_id"):
            compile_run_metrics(run_dir)

        assert not (run_dir / METRICS_NAME).exists()

    def test_turn_missing_from_timings_is_counted_with_zero_seconds(
            self, run_dir):
        path = run_dir / "timings.json"
        report = json.loads(path.read_text(encoding="utf-8"))
        report["turns"] = [
            turn for turn in report["turns"] if turn["turn"] != 3]
        path.write_text(json.dumps(report), encoding="utf-8")

        graph = _compiled_graph(run_dir)
        act = _acts_for(graph, RUN.turn_003)[0]
        assert float(next(graph.objects(act, EX.durationSeconds))) == 0.0

        frame = execute_query(
            (run_dir / METRICS_NAME).read_text(encoding="utf-8"),
            PRESET_QUERIES["Procedural Floor Time Distribution (Ti)"])
        rows = {row["speakerName"]: row for row in frame.to_dict("records")}
        assert float(rows["Isaac Newton"]["totalFloorTimeSeconds"]) == 0.0
        assert int(rows["Isaac Newton"]["turnCount"]) == 1

    def test_never_invents_a_speaker_for_an_unattributed_turn(self, run_dir):
        conversation = run_dir / "conversation.ttl"
        graph = Graph().parse(conversation, format="turtle")
        graph.remove((RUN.agent_Newton, IBIS.asserts, RUN.turn_003))
        graph.remove((RUN.agent_Newton, TALOS.agentId, Literal("Newton")))
        conversation.write_text(
            graph.serialize(format="turtle"), encoding="utf-8")

        timings_path = run_dir / "timings.json"
        report = json.loads(timings_path.read_text(encoding="utf-8"))
        for turn in report["turns"]:
            if turn["turn"] == 3:
                turn["agent_id"] = ""
        timings_path.write_text(json.dumps(report), encoding="utf-8")

        compiled = _compiled_graph(run_dir)
        assert _acts_for(compiled, RUN.turn_003) == []
        assert len(set(compiled.subjects(RDF.type, EX.SpeechAct))) == 2

    def test_a_conversation_without_an_issue_still_compiles(self, run_dir):
        conversation = run_dir / "conversation.ttl"
        graph = Graph().parse(conversation, format="turtle")
        graph.remove((RUN.topic, RDF.type, IBIS.Issue))
        graph.remove((RUN.topic, RDFS.label, Literal(TOPIC)))
        conversation.write_text(
            graph.serialize(format="turtle"), encoding="utf-8")

        output = compile_run_metrics(run_dir)

        assert output.is_file()
        frame = execute_query(
            output.read_text(encoding="utf-8"),
            PRESET_QUERIES["Node Divergence (D_nd)"])
        assert "Error" not in frame.columns
        assert frame.to_dict("records") == []
