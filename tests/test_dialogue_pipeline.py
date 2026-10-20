"""Turn-exhaustive dialogue extraction and multi-pass scaling.

The failure this covers: one prompt over the whole transcript let the model
stop after the first few turns, so later speakers never reached the graph and
the floor-time metric silently fell back. These tests pin the three-part fix:
a turn-accounting contract in the prompt, a deterministic two-pass extraction
merged into one graph, and a post-extraction audit that counts turns.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402 — binds engine roots + loads talos_src
from app import talos_src  # noqa: E402,F401

from rdflib import Graph, Literal, Namespace  # noqa: E402

import src.pipeline  # noqa: E402

from talos_src.core.discourse_graph import builder as builder_module  # noqa: E402
from talos_src.core.discourse_graph.invariants import (  # noqa: E402
    audit_turn_coverage,
    verify_invariants,
)
from talos_src.core.discourse_graph.triage import (  # noqa: E402
    DiscourseGenre,
)

EX = Namespace("http://example.org/ontology/")
IBIS = Namespace("http://purl.org/ibis#")
SCHEMA = Namespace("https://schema.org/")
RDF = Namespace("http://www.w3.org/1999/02/22-rdf-syntax-ns#")

PASS1_MARKER = "PASS 1 OF 2"
PASS2_MARKER = "PASS 2 OF 2"
CONTINUATION_MARKER = "CONTINUATION PASS"

PREFIXES = """\
@prefix ex: <http://example.org/ontology/> .
@prefix ibis: <http://purl.org/ibis#> .
@prefix aif: <http://www.arg.tech/aif#> .
@prefix schema: <https://schema.org/> .
@prefix prov: <http://www.w3.org/ns/prov#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
"""

TURN_SPEAKERS = ["Maria", "Nikos", "Sofia", "Maria",
                 "Nikos", "Sofia", "Nikos", "Maria"]
TURN_BODIES = [
    "The plan reduces congestion and should be funded.",
    "The cost is too high for this year.",
    "The review clause protects the budget.",
    "The state grant covers most of the cost.",
    "The grant is not guaranteed beyond next year.",
    "The review clause triggers after one year.",
    "I still oppose the funding level.",
    "I endorse the review clause and the plan.",
]
TURN_LABELS = [
    "Fund the transit plan",
    "Transit cost too high",
    "Review clause protects budget",
    "State grant covers costs",
    "Grant not guaranteed later",
    "Review triggers after one year",
    "Oppose the funding level",
    "Endorse review and plan",
]
TURN_DURATIONS = [10.0, 12.0, 8.0, 15.0, 11.0, 9.0, 13.0, 14.0]


def _debate_corpus(count: int = 8) -> str:
    return "\n".join(
        f"Turn {number}: {TURN_SPEAKERS[number - 1]}: "
        f"{TURN_BODIES[number - 1]}"
        for number in range(1, count + 1)
    )


def _issue_ttl(label: str = "Should transit be funded") -> str:
    return f'ex:Issue_1 a ibis:Issue ;\n    rdfs:label "{label}" .\n'


def _person_ttl(uri: str, name: str, positions: tuple[int, ...] = ()) -> str:
    body = f'ex:{uri} a schema:Person ;\n    schema:name "{name}"'
    if positions:
        body += " ;\n    ibis:asserts " + ", ".join(
            f"ex:P_{number}" for number in positions)
    return body + " .\n"


def _turn_ttl(number: int, speaker_uri: str | None = None,
              phatic: bool = False) -> str:
    speaker_uri = speaker_uri or f"ex:{TURN_SPEAKERS[number - 1]}"
    act = (
        f"ex:Turn_{number} a ex:SpeechAct, prov:Activity ;\n"
        f"    schema:speaker {speaker_uri} ;\n"
        f'    ex:durationSeconds "{TURN_DURATIONS[number - 1]}"^^xsd:float'
    )
    if phatic:
        return act + " ;\n    ex:phatic true .\n"
    position = (
        f"ex:P_{number} a ibis:Position, aif:I-node ;\n"
        f'    rdfs:label "{TURN_LABELS[number - 1]}" ;\n'
        f'    aif:claimText "{TURN_BODIES[number - 1]}" ;\n'
        f'    ex:justificationWeight "0.8"^^xsd:float ;\n'
        f"    ibis:respondsTo ex:Issue_1 .\n"
    )
    return position + act + f" ;\n    ibis:asserts ex:P_{number} .\n"


def _ttl(numbers, people: tuple[tuple[str, str, tuple[int, ...]], ...],
         phatic: tuple[int, ...] = (), rebuttal: tuple[int, int] | None = None,
         issue: bool = True,
         speaker_uris: dict[int, str] | None = None) -> str:
    speaker_uris = speaker_uris or {}
    parts = [PREFIXES]
    if issue:
        parts.append(_issue_ttl())
    parts.extend(_person_ttl(*person) for person in people)
    parts.extend(_turn_ttl(number, speaker_uris.get(number), number in phatic)
                 for number in numbers)
    if rebuttal:
        parts.append(f"ex:P_{rebuttal[0]} ibis:rebuts ex:P_{rebuttal[1]} .\n")
    return "\n".join(parts)


def _pass1_ttl() -> str:
    return _ttl(
        range(1, 5),
        people=(("Maria", "Maria", (1, 4)), ("Nikos", "Nikos", (2,))),
    )


def _pass2_ttl(maria_uri: str = "Maria") -> str:
    people = [("Sofia", "Sofia", (6,))]
    if maria_uri == "Maria":
        people.append(("Maria", "Maria", (8,)))
    else:
        people.append((maria_uri, "Maria", (8,)))
    return _ttl(range(5, 9), people=tuple(people),
                rebuttal=(7, 4),
                speaker_uris={8: f"ex:{maria_uri}"} if maria_uri != "Maria" else None)


def _partial_pass2_ttl() -> str:
    """Pass 2 stops after its first turn — the defect the audit must catch."""
    return _ttl(range(5, 6), people=(("Nikos", "Nikos", (5,)),))


def _continuation_ttl() -> str:
    return _ttl(range(6, 9), people=(("Sofia", "Sofia", (6,)),
                                     ("Nikos", "Nikos", (7,)),
                                     ("Maria", "Maria", (8,))),
                issue=False)


def _full_ttl() -> str:
    return _ttl(
        range(1, 9),
        people=(("Maria", "Maria", (1, 4, 8)),
                ("Nikos", "Nikos", (2, 5, 7)),
                ("Sofia", "Sofia", (3, 6))),
        rebuttal=(7, 4),
    )


def _four_turn_ttl() -> str:
    return _ttl(
        range(1, 5),
        people=(("Maria", "Maria", (1, 4)), ("Nikos", "Nikos", (2,))),
    )


def _resolution_ttl() -> str:
    return PREFIXES + """
ex:Issue_1 a ibis:Issue ; rdfs:label "Adopt the resolution" .
ex:Board a schema:Organization ; rdfs:label "The Board" ;
    ibis:asserts ex:P_1 .
ex:P_1 a ibis:Position, aif:I-node ;
    rdfs:label "Adopt clause four" ;
    aif:claimText "The board adopts clause four." ;
    ex:justificationWeight "0.9"^^xsd:float ;
    ibis:respondsTo ex:Issue_1 .
"""


class FakePipeline:
    def __init__(self, replay):
        self.calls: list[str] = []
        self._replay = replay

    def __call__(self, user_prompt, system_prompt, max_iterations, user_id):
        self.calls.append(user_prompt)
        return self._replay(user_prompt, len(self.calls))


def _install(monkeypatch, replay) -> FakePipeline:
    fake = FakePipeline(replay)
    monkeypatch.setattr(src.pipeline, "run_pipeline", fake)
    monkeypatch.setattr(builder_module, "build_embedded_graph_html",
                        lambda ttl: "<html/>")
    return fake


def _graph(ttl: str) -> Graph:
    graph = Graph()
    graph.parse(data=ttl, format="turtle")
    return graph


def _deliberation_replay(user_prompt, call):
    if PASS1_MARKER in user_prompt:
        return _pass1_ttl()
    if PASS2_MARKER in user_prompt:
        return _pass2_ttl()
    raise AssertionError(f"unexpected extraction call: {user_prompt[:120]}")


class TestMultiPassExtraction:
    def test_eight_turn_debate_uses_two_passes_and_covers_every_turn(
            self, monkeypatch, caplog):
        fake = _install(monkeypatch, _deliberation_replay)
        corpus = _debate_corpus()

        ttl, _html, note = builder_module.build_discourse_graph(
            corpus, "dialogue-user", "dialogue-project",
            DiscourseGenre.MULTI_SPEAKER_DELIBERATION)

        assert len(fake.calls) == 2
        assert PASS2_MARKER not in fake.calls[0]
        assert PASS1_MARKER in fake.calls[0]
        assert PASS2_MARKER in fake.calls[1]
        assert "ex:Issue_1" in fake.calls[1]
        assert "ex:Maria" in fake.calls[1]
        assert "pass" in note.lower()

        graph = _graph(ttl)
        assert set(graph.subjects(RDF.type, EX.SpeechAct)) == {
            EX[f"Turn_{number}"] for number in range(1, 9)}
        assert (EX.P_7, IBIS.rebuts, EX.P_4) in graph
        for person in graph.subjects(RDF.type, SCHEMA.Person):
            assert list(graph.objects(person, IBIS.asserts)), person

        report = verify_invariants(ttl, source_text=corpus)
        audit = report["turn_audit"]
        assert audit["detected_turns"] == 8
        assert audit["extracted_acts"] == 8
        assert audit["coverage"] == 1.0
        assert audit["missing_turns"] == []
        assert audit["dangling_positions"] == []
        verdict = next(i for i in report["invariants"] if i["id"] == "VI")
        assert verdict["passed"], verdict

        from src.analytics.health_diagnostics import (
            compute_procedural_equality,
        )
        with caplog.at_level(logging.WARNING):
            floor = compute_procedural_equality(graph)
        assert floor["total_turns"] == 8
        assert isinstance(floor["procedural_equality"], float)
        assert 0.0 <= floor["procedural_equality"] <= 1.0
        assert "No ex:SpeechAct floor times found" not in caplog.text

    def test_short_debate_stays_single_pass(self, monkeypatch):
        fake = _install(monkeypatch, lambda prompt, call: _four_turn_ttl())

        ttl, _html, _note = builder_module.build_discourse_graph(
            _debate_corpus(4), "dialogue-user", "dialogue-project",
            DiscourseGenre.MULTI_SPEAKER_DELIBERATION)

        assert len(fake.calls) == 1
        assert set(_graph(ttl).subjects(RDF.type, EX.SpeechAct)) == {
            EX[f"Turn_{number}"] for number in range(1, 5)}

    def test_truncated_pass_triggers_one_continuation(self, monkeypatch):
        def replay(user_prompt, call):
            if PASS1_MARKER in user_prompt:
                return _pass1_ttl()
            if PASS2_MARKER in user_prompt:
                return _partial_pass2_ttl()
            if CONTINUATION_MARKER in user_prompt:
                return _continuation_ttl()
            raise AssertionError(f"unexpected call: {user_prompt[:120]}")

        fake = _install(monkeypatch, replay)
        corpus = _debate_corpus()

        ttl, _html, note = builder_module.build_discourse_graph(
            corpus, "dialogue-user", "dialogue-project",
            DiscourseGenre.MULTI_SPEAKER_DELIBERATION)

        assert len(fake.calls) == 3
        assert CONTINUATION_MARKER in fake.calls[2]
        assert "Turn 6" in fake.calls[2]
        report = verify_invariants(ttl, source_text=corpus)
        assert report["turn_audit"]["coverage"] >= 0.75
        assert report["turn_audit"]["missing_turns"] == []
        assert "continuation" in note.lower()

    def test_merge_dedupes_a_re_minted_speaker(self, monkeypatch):
        def replay(user_prompt, call):
            if PASS1_MARKER in user_prompt:
                return _pass1_ttl()
            if PASS2_MARKER in user_prompt:
                return _pass2_ttl(maria_uri="Maria_2")
            raise AssertionError(f"unexpected call: {user_prompt[:120]}")

        _install(monkeypatch, replay)
        ttl, _html, _note = builder_module.build_discourse_graph(
            _debate_corpus(), "dialogue-user", "dialogue-project",
            DiscourseGenre.MULTI_SPEAKER_DELIBERATION)

        graph = _graph(ttl)
        maria_nodes = list(graph.subjects(SCHEMA.name, Literal("Maria")))
        assert len(maria_nodes) == 1
        assert EX.Maria_2 not in set(graph.subjects())
        assert (EX.Turn_8, SCHEMA.speaker, EX.Maria) in graph
        assert list(graph.objects(EX.Maria, IBIS.asserts))


class TestNoiseIsolation:
    def test_phatic_turns_are_speech_acts_without_positions(self, monkeypatch):
        def replay(user_prompt, call):
            if PASS1_MARKER in user_prompt:
                return _ttl(
                    range(1, 5),
                    people=(("Maria", "Maria", (4,)), ("Nikos", "Nikos", (3,))),
                    phatic=(1, 2))
            if PASS2_MARKER in user_prompt:
                return _ttl(
                    range(5, 9),
                    people=(("Sofia", "Sofia", (6,)),
                            ("Maria", "Maria", (8,)),
                            ("Nikos", "Nikos", (5, 7))),
                    rebuttal=(7, 4))
            raise AssertionError(f"unexpected call: {user_prompt[:120]}")

        _install(monkeypatch, replay)
        corpus = _debate_corpus()

        ttl, _html, _note = builder_module.build_discourse_graph(
            corpus, "dialogue-user", "dialogue-project",
            DiscourseGenre.MULTI_SPEAKER_DELIBERATION)

        graph = _graph(ttl)
        assert (EX.Turn_1, RDF.type, EX.SpeechAct) in graph
        assert (EX.Turn_2, RDF.type, EX.SpeechAct) in graph
        assert (EX.Turn_1, EX.phatic, Literal(True)) in graph
        assert list(graph.objects(EX.Turn_1, IBIS.asserts)) == []
        assert list(graph.objects(EX.Turn_2, IBIS.asserts)) == []
        assert EX.P_1 not in set(graph.subjects())
        assert EX.P_2 not in set(graph.subjects())

        report = verify_invariants(ttl, source_text=corpus)
        audit = report["turn_audit"]
        assert audit["extracted_acts"] == 8
        assert audit["position_coverage"] == 1.0
        verdict = next(i for i in report["invariants"] if i["id"] == "VI")
        assert verdict["passed"], verdict


class TestTurnAudit:
    def test_coverage_below_threshold_fails_invariant_vi(self):
        corpus = _debate_corpus()
        ttl = _pass1_ttl()

        report = verify_invariants(ttl, source_text=corpus)

        audit = report["turn_audit"]
        assert audit["detected_turns"] == 8
        assert audit["extracted_acts"] == 4
        assert audit["coverage"] == 0.5
        assert audit["missing_turns"] == [5, 6, 7, 8]
        verdict = next(i for i in report["invariants"] if i["id"] == "VI")
        assert verdict["passed"] is False
        assert "VI" in report["failed"]

    def test_dangling_position_is_reported(self):
        corpus = _debate_corpus(4)
        ttl = _four_turn_ttl() + (
            'ex:P_Orphan a ibis:Position, aif:I-node ;\n'
            '    rdfs:label "Unowned orphan claim" .\n')

        report = verify_invariants(ttl, source_text=corpus)

        audit = report["turn_audit"]
        assert str(EX.P_Orphan) in audit["dangling_positions"]
        verdict = next(i for i in report["invariants"] if i["id"] == "VI")
        assert verdict["passed"] is False

    def test_audit_is_inert_without_source_text(self):
        report = verify_invariants(_four_turn_ttl())

        assert "turn_audit" not in report
        assert [item["id"] for item in report["invariants"]] == [
            "I", "II", "III", "IV", "V"]

    def test_forced_resolution_is_not_turn_audited(self, monkeypatch):
        """A resolution forbids ex:SpeechAct even when its minutes quote people."""
        _install(monkeypatch, lambda prompt, call: _resolution_ttl())
        corpus = (
            "RESOLUTION 2026-17\n\n"
            "Moderator: The board now votes.\n"
            "Maria: I disagree with clause four.\n"
        )

        _ttl_text, _html, note = builder_module.build_discourse_graph(
            corpus, "dialogue-user", "dialogue-project",
            DiscourseGenre.SINGLE_INSTITUTIONAL_RESOLUTION)

        assert "VI" not in note

    def test_audit_reports_no_turns_for_a_statement(self):
        audit = audit_turn_coverage(_graph(_four_turn_ttl()),
                                    "The ministry should fund transit.")

        assert audit["applicable"] is False
