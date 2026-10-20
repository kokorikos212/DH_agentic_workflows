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
from talos_src.core.discourse_graph.constraints import (  # noqa: E402
    enforce_genre_constraints,
)
from talos_src.core.discourse_graph.invariants import (  # noqa: E402
    audit_turn_coverage,
    verify_invariants,
)
from talos_src.core.discourse_graph.sparql import (  # noqa: E402
    PRESET_QUERIES,
    execute_query,
)
from talos_src.core.discourse_graph.triage import (  # noqa: E402
    DiscourseGenre,
    parse_speaking_turns,
)

EX = Namespace("http://example.org/ontology/")
IBIS = Namespace("http://purl.org/ibis#")
AIF = Namespace("http://www.arg.tech/aif#")
NIF = Namespace(
    "http://persistence.uni-leipzig.org/nlp2rdf/ontologies/nif-core#")
PROV = Namespace("http://www.w3.org/ns/prov#")
SCHEMA = Namespace("https://schema.org/")
RDF = Namespace("http://www.w3.org/1999/02/22-rdf-syntax-ns#")
RDFS = Namespace("http://www.w3.org/2000/01/rdf-schema#")

PASS1_MARKER = "PASS 1 OF 2"
PASS2_MARKER = "PASS 2 OF 2"
CONTINUATION_MARKER = "CONTINUATION PASS"

PREFIXES = """\
@prefix ex: <http://example.org/ontology/> .
@prefix ibis: <http://purl.org/ibis#> .
@prefix aif: <http://www.arg.tech/aif#> .
@prefix schema: <https://schema.org/> .
@prefix prov: <http://www.w3.org/ns/prov#> .
@prefix nif: <http://persistence.uni-leipzig.org/nlp2rdf/ontologies/nif-core#> .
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
    body = (f'ex:{uri} a schema:Person ;\n    rdfs:label "{name}" ;\n'
            f'    schema:name "{name}"')
    if positions:
        body += " ;\n    ibis:asserts " + ", ".join(
            f"ex:P_{number}" for number in positions)
    return body + " .\n"


def _turn_ttl(number: int, speaker_uri: str | None = None,
              phatic: bool = False) -> str:
    speaker_uri = speaker_uri or f"ex:{TURN_SPEAKERS[number - 1]}"
    act = (
        f"ex:Turn_{number} a ex:SpeechAct, prov:Activity ;\n"
        f'    rdfs:label "Turn {number} statement" ;\n'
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
            "I", "II", "III", "IV", "V", "VII"]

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


STUB_CORPUS = (
    "Turn 1: chomsky: If human beings didn't possess an innate, biologically "
    "grounded capacity for creative, rule-governed expression, they would be "
    "infinitely malleable.\n"
    "Turn 2: rorty: The difference isn't found in linguistics; it is found in "
    "ethics and politics, in which tools we choose to pick up.\n"
    "Turn 3: saussure: Language is inherently conservative because it is "
    "collective.\n"
    "Turn 4: chomsky: A child can acquire a rich, intricate language from "
    "impoverished data; Edward Bernays coined the phrase regiment the public "
    "mind.\n"
)

STUB_TTL = PREFIXES + """
ex:Issue_LanguageNatureAndFunction a ibis:Issue ;
    rdfs:label "Language nature and function" .

ex:Person_Chomsky a schema:Person ;
    rdfs:label "Noam Chomsky" ;
    schema:name "Noam Chomsky" ;
    ibis:asserts ex:Pos_ChomskyConcisionFilter .
ex:Person_Rorty a schema:Person ;
    rdfs:label "Richard Rorty" ;
    schema:name "Richard Rorty" .
ex:Person_Saussure a schema:Person ;
    rdfs:label "Ferdinand de Saussure" ;
    schema:name "Ferdinand de Saussure" .

ex:Turn_1 a ex:SpeechAct, prov:Activity ;
    rdfs:label "Chomsky innate capacity" ;
    schema:speaker ex:Person_Chomsky ;
    ex:durationSeconds "55.0"^^xsd:float ;
    ibis:asserts ex:Pos_ChomskyInnateCapacity .
ex:Turn_2 a ex:SpeechAct, prov:Activity ;
    rdfs:label "Rorty ethics and politics" ;
    schema:speaker ex:Person_Rorty ;
    ex:durationSeconds "61.0"^^xsd:float ;
    ibis:asserts ex:Pos_RortyEthicsPolitics .
ex:Turn_3 a ex:SpeechAct, prov:Activity ;
    rdfs:label "Saussure collective inertia" ;
    schema:speaker ex:Person_Saussure ;
    ex:durationSeconds "50.0"^^xsd:float ;
    ibis:asserts ex:Pos_SaussureInertia .
ex:Turn_4 a ex:SpeechAct, prov:Activity ;
    rdfs:label "Chomsky concision filter" ;
    schema:speaker ex:Person_Chomsky ;
    ex:durationSeconds "57.0"^^xsd:float ;
    ibis:asserts ex:Pos_ChomskyConcisionFilter .

ex:Pos_ChomskyInnateCapacity
    ibis:rebuts ex:Pos_RortyEthicsPolitics ;
    schema:isBasedOn ex:Evid_ChildLanguageAcquisition .
ex:Pos_RortyEthicsPolitics
    ibis:rebuts ex:Pos_SaussureInertia .
ex:Pos_SaussureInertia
    aif:supports ex:Pos_ChomskyInnateCapacity .
ex:Evid_BernaysPhrase
    aif:supports ex:Pos_ChomskyConcisionFilter .
"""

BUNDLE_CORPUS = (
    "Turn 1: Maria: The plan reduces congestion and should be funded.\n"
    "Turn 2: Maria: The state grant covers most of the cost.\n"
    "Turn 3: Nikos: The cost is too high for this year.\n"
    "Turn 4: Nikos: The review clause protects the budget.\n"
)

BUNDLE_TTL = PREFIXES + """
ex:Issue_1 a ibis:Issue ; rdfs:label "Should transit be funded" .
ex:Maria a schema:Person ;
    rdfs:label "Maria" ;
    schema:name "Maria" ;
    ibis:asserts ex:P_1, ex:P_2 .
ex:Nikos a schema:Person ;
    rdfs:label "Nikos" ;
    schema:name "Nikos" ;
    ibis:asserts ex:P_3, ex:P_4 .
ex:P_1 a ibis:Position, aif:I-node ;
    rdfs:label "Fund the transit plan" ;
    aif:claimText "The plan reduces congestion and should be funded." ;
    ibis:respondsTo ex:Issue_1 .
ex:P_2 a ibis:Position, aif:I-node ;
    rdfs:label "State grant covers costs" ;
    aif:claimText "The state grant covers most of the cost." ;
    ibis:respondsTo ex:Issue_1 .
ex:P_3 a ibis:Position, aif:I-node ;
    rdfs:label "Transit cost too high" ;
    aif:claimText "The cost is too high for this year." ;
    ibis:respondsTo ex:Issue_1 .
ex:P_4 a ibis:Position, aif:I-node ;
    rdfs:label "Review clause protects budget" ;
    aif:claimText "The review clause protects the budget." ;
    ibis:respondsTo ex:Issue_1 .
ex:Turn_2 a ex:SpeechAct, prov:Activity ;
    rdfs:label "Maria bundles two claims" ;
    schema:speaker ex:Maria ;
    ex:durationSeconds "12.0"^^xsd:float ;
    ibis:asserts ex:P_1, ex:P_2 .
ex:Turn_4 a ex:SpeechAct, prov:Activity ;
    rdfs:label "Nikos bundles two claims" ;
    schema:speaker ex:Nikos ;
    ex:durationSeconds "14.0"^^xsd:float ;
    ibis:asserts ex:P_3, ex:P_4 .
"""

SPEAKER_CORPUS = (
    "chomsky: If human beings didn't possess an innate capacity, they would "
    "be infinitely malleable.\n"
    "rorty: Language is not a mirror of nature; it is a tool.\n"
)

SPEAKER_TTL = PREFIXES + """
ex:Issue_1 a ibis:Issue ; rdfs:label "What is language" .
ex:Person_Chomsky a schema:Person ;
    rdfs:label "Noam Chomsky" ;
    schema:name "Noam Chomsky" ;
    ibis:asserts ex:Pos_Chomsky .
ex:Person_Rorty a schema:Person ;
    rdfs:label "Richard Rorty" ;
    schema:name "Richard Rorty" ;
    ibis:asserts ex:Pos_Rorty .
ex:Pos_Chomsky a ibis:Position, aif:I-node ;
    rdfs:label "Innate capacity resists control" ;
    aif:claimText "If human beings didn't possess an innate capacity, they would be infinitely malleable." ;
    ibis:respondsTo ex:Issue_1 .
ex:Pos_Rorty a ibis:Position, aif:I-node ;
    rdfs:label "Language is a pragmatic tool" ;
    aif:claimText "Language is not a mirror of nature; it is a tool." ;
    ibis:respondsTo ex:Issue_1 .
ex:Turn_Chomsky1 a ex:SpeechAct, prov:Activity ;
    rdfs:label "Chomsky innate capacity" ;
    schema:speaker ex:Person_Chomsky ;
    ex:durationSeconds "30.0"^^xsd:float ;
    ibis:asserts ex:Pos_Chomsky .
ex:Turn_Rorty1 a ex:SpeechAct, prov:Activity ;
    rdfs:label "Rorty tool remark" ;
    schema:speaker ex:Person_Rorty ;
    ex:durationSeconds "28.0"^^xsd:float ;
    ibis:asserts ex:Pos_Rorty .
"""

MULTI_TURN_CORPUS = (
    "Turn 1: chomsky: Language is optimized for internal thought.\n"
    "Turn 2: rorty: Language is a tool.\n"
    "Turn 3: chomsky: Language is conservative because collective.\n"
)

MULTI_TURN_TTL = PREFIXES + """
ex:Issue_1 a ibis:Issue ; rdfs:label "What is language" .
ex:Person_Chomsky a schema:Person ;
    rdfs:label "Noam Chomsky" ;
    schema:name "Noam Chomsky" ;
    ibis:asserts ex:Pos_InternalThought, ex:Pos_Inertia .
ex:Person_Rorty a schema:Person ;
    rdfs:label "Richard Rorty" ;
    schema:name "Richard Rorty" ;
    ibis:asserts ex:Pos_RortyTool .
ex:Pos_InternalThought a ibis:Position, aif:I-node ;
    rdfs:label "Language is optimized for internal thought" ;
    aif:claimText "Language is optimized for internal thought." ;
    ibis:respondsTo ex:Issue_1 .
ex:Pos_RortyTool a ibis:Position, aif:I-node ;
    rdfs:label "Language is a pragmatic tool" ;
    aif:claimText "Language is a tool." ;
    ibis:respondsTo ex:Issue_1 .
ex:Pos_Inertia a ibis:Position, aif:I-node ;
    rdfs:label "Language is conservative because collective" ;
    ibis:respondsTo ex:Issue_1 .
ex:Turn_Chomsky1 a ex:SpeechAct, prov:Activity ;
    rdfs:label "Chomsky internal thought" ;
    schema:speaker ex:Person_Chomsky ;
    ex:durationSeconds "20.0"^^xsd:float ;
    ibis:asserts ex:Pos_InternalThought .
ex:Turn_Rorty1 a ex:SpeechAct, prov:Activity ;
    rdfs:label "Rorty tool remark" ;
    schema:speaker ex:Person_Rorty ;
    ex:durationSeconds "10.0"^^xsd:float ;
    ibis:asserts ex:Pos_RortyTool .
ex:Turn_Chomsky2 a ex:SpeechAct, prov:Activity ;
    rdfs:label "Chomsky collective inertia" ;
    schema:speaker ex:Person_Chomsky ;
    ex:durationSeconds "20.0"^^xsd:float ;
    ibis:asserts ex:Pos_Inertia .
"""

SURPLUS_CORPUS = (
    "Turn 1: Maria: The plan reduces congestion and should be funded.\n"
)

SURPLUS_TTL = PREFIXES + """
ex:Issue_1 a ibis:Issue ; rdfs:label "Should transit be funded" .
ex:Maria a schema:Person ;
    rdfs:label "Maria" ;
    schema:name "Maria" ;
    ibis:asserts ex:P_1, ex:P_2 .
ex:P_1 a ibis:Position, aif:I-node ;
    rdfs:label "Fund the transit plan" ;
    aif:claimText "The plan reduces congestion and should be funded." ;
    ibis:respondsTo ex:Issue_1 .
ex:P_2 a ibis:Position, aif:I-node ;
    rdfs:label "State grant covers costs" ;
    aif:claimText "The state grant covers most of the cost." ;
    ibis:respondsTo ex:Issue_1 .
ex:Turn_1 a ex:SpeechAct, prov:Activity ;
    rdfs:label "Maria first turn" ;
    schema:speaker ex:Maria ;
    ex:durationSeconds "12.0"^^xsd:float ;
    ibis:asserts ex:P_1 .
ex:Turn_Maria2 a ex:SpeechAct, prov:Activity ;
    rdfs:label "Maria surplus act" ;
    schema:speaker ex:Maria ;
    ex:durationSeconds "11.0"^^xsd:float ;
    ibis:asserts ex:P_2 .
"""

DILEMMA_TTL = PREFIXES + """
ex:Issue_LanguageFunction a ibis:Issue ;
    rdfs:label "What is language for" .
ex:Issue_ToolOrFaculty a ibis:Issue ;
    rdfs:label "Is language tool or faculty" .
ex:Pos_A a ibis:Position, aif:I-node ;
    rdfs:label "Language is a pragmatic tool" ;
    aif:claimText "Language is a tool we cobble together." ;
    ibis:respondsTo ex:Issue_ToolOrFaculty ;
    ibis:rebuts ex:Pos_B .
ex:Pos_B a ibis:Position, aif:I-node ;
    rdfs:label "Language is a social fact" ;
    aif:claimText "Language is a collective social contract." ;
    ibis:respondsTo ex:Issue_LanguageFunction .
ex:Person_A a schema:Person ;
    rdfs:label "Rorty" ;
    schema:name "Rorty" ;
    ibis:asserts ex:Pos_A .
ex:Person_B a schema:Person ;
    rdfs:label "Saussure" ;
    schema:name "Saussure" ;
    ibis:asserts ex:Pos_B .
"""


class TestStubNodeCompletion:
    def test_vii_flags_undefined_referenced_nodes(self):
        report = verify_invariants(STUB_TTL)

        verdict = next(item for item in report["invariants"]
                       if item["id"] == "VII")
        assert verdict["passed"] is False
        blob = " ".join(verdict["violations"])
        for name in (
            "Pos_ChomskyInnateCapacity",
            "Pos_RortyEthicsPolitics",
            "Pos_SaussureInertia",
            "Evid_ChildLanguageAcquisition",
            "Evid_BernaysPhrase",
        ):
            assert name in blob, name

    def test_enforcement_completes_stubs_from_the_corpus(self):
        ttl, _notes = enforce_genre_constraints(
            STUB_TTL, DiscourseGenre.MULTI_SPEAKER_DELIBERATION,
            source_text=STUB_CORPUS)

        graph = _graph(ttl)
        turns = {turn.number: turn.text
                 for turn in parse_speaking_turns(STUB_CORPUS)}
        for name, number in (
            ("Pos_ChomskyInnateCapacity", 1),
            ("Pos_RortyEthicsPolitics", 2),
            ("Pos_SaussureInertia", 3),
            ("Pos_ChomskyConcisionFilter", 4),
        ):
            node = EX[name]
            assert (node, RDF.type, IBIS.Position) in graph
            assert isinstance(graph.value(node, RDFS.label), Literal)
            assert str(graph.value(node, AIF.claimText)) == turns[number]
        assert all(isinstance(value, Literal)
                   for value in graph.objects(None, AIF.claimText))

        for name in ("Evid_ChildLanguageAcquisition", "Evid_BernaysPhrase"):
            node = EX[name]
            assert (node, RDF.type, EX.Evidence) in graph
            anchor = graph.value(node, NIF.anchorOf)
            assert isinstance(anchor, Literal)
            assert str(anchor) in STUB_CORPUS

        report = verify_invariants(ttl, source_text=STUB_CORPUS)
        verdict = next(item for item in report["invariants"]
                       if item["id"] == "VII")
        assert verdict["passed"], verdict["violations"]


class TestTurnToClaimMapping:
    def test_bundled_claims_are_split_before_repair(self):
        audit = audit_turn_coverage(_graph(BUNDLE_TTL), BUNDLE_CORPUS)
        assert audit["bundled_turns"] == [2, 4]
        assert audit["coverage"] == 0.5

        ttl, _notes = enforce_genre_constraints(
            BUNDLE_TTL, DiscourseGenre.MULTI_SPEAKER_DELIBERATION,
            source_text=BUNDLE_CORPUS)

        graph = _graph(ttl)
        assert (EX.Turn_1, RDF.type, EX.SpeechAct) in graph
        assert (EX.Turn_3, RDF.type, EX.SpeechAct) in graph
        expected = {1: EX.P_1, 2: EX.P_2, 3: EX.P_3, 4: EX.P_4}
        for number, claim in expected.items():
            assert set(graph.objects(EX[f"Turn_{number}"], IBIS.asserts)) == {
                claim}, number

        report = verify_invariants(ttl, source_text=BUNDLE_CORPUS)
        audit = report["turn_audit"]
        assert audit["bundled_turns"] == []
        assert audit["act_coverage"] == 1.0
        assert audit["acts_missing"] == []
        verdict = next(item for item in report["invariants"]
                       if item["id"] == "VI")
        assert verdict["passed"], verdict["violations"]

    def test_short_speaker_labels_still_map_to_turns(self):
        audit = audit_turn_coverage(_graph(SPEAKER_TTL), SPEAKER_CORPUS)

        assert audit["detected_turns"] == 2
        assert audit["extracted_acts"] == 2
        assert audit["coverage"] == 1.0
        assert audit["missing_turns"] == []

        ttl, _notes = enforce_genre_constraints(
            SPEAKER_TTL, DiscourseGenre.MULTI_SPEAKER_DELIBERATION,
            source_text=SPEAKER_CORPUS)

        graph = _graph(ttl)
        assert set(graph.subjects(RDF.type, EX.SpeechAct)) == {
            EX.Turn_Chomsky1, EX.Turn_Rorty1}
        assert set(graph.objects(EX.Turn_Chomsky1, IBIS.asserts)) == {
            EX.Pos_Chomsky}
        assert set(graph.objects(EX.Turn_Rorty1, IBIS.asserts)) == {
            EX.Pos_Rorty}

    def test_a_speakers_second_act_maps_to_their_second_turn(self):
        ttl, _notes = enforce_genre_constraints(
            MULTI_TURN_TTL, DiscourseGenre.MULTI_SPEAKER_DELIBERATION,
            source_text=MULTI_TURN_CORPUS)

        graph = _graph(ttl)
        turns = {turn.number: turn.text
                 for turn in parse_speaking_turns(MULTI_TURN_CORPUS)}
        assert str(graph.value(EX.Pos_Inertia, AIF.claimText)) == turns[3]
        assert str(graph.value(EX.Pos_InternalThought, AIF.claimText)) == \
            turns[1]
        assert set(graph.objects(EX.Turn_Chomsky2, IBIS.asserts)) == {
            EX.Pos_Inertia}

    def test_surplus_speech_acts_are_removed(self):
        ttl, notes = enforce_genre_constraints(
            SURPLUS_TTL, DiscourseGenre.MULTI_SPEAKER_DELIBERATION,
            source_text=SURPLUS_CORPUS)

        graph = _graph(ttl)
        assert set(graph.subjects(RDF.type, EX.SpeechAct)) == {EX.Turn_1}
        assert set(graph.objects(EX.Turn_1, IBIS.asserts)) == {EX.P_1}
        assert (EX.Maria, IBIS.asserts, EX.P_2) in graph
        assert any("surplus" in note.lower() for note in notes)


class TestTurnParsing:
    def test_plain_speaker_lines_exclude_the_label_from_the_text(self):
        turns = parse_speaking_turns(
            "Maria: The plan should be funded.\n"
            "Nikos: The cost is too high.\n")

        assert [turn.text for turn in turns] == [
            "The plan should be funded.",
            "The cost is too high.",
        ]


class TestSharedDilemma:
    def test_conflicting_positions_are_bound_to_one_issue(self):
        query = PRESET_QUERIES["Node Divergence (D_nd)"]
        assert len(execute_query(DILEMMA_TTL, query)) == 0

        ttl, _notes = enforce_genre_constraints(
            DILEMMA_TTL, DiscourseGenre.MULTI_SPEAKER_DELIBERATION)

        graph = _graph(ttl)
        parents_a = set(graph.objects(EX.Pos_A, IBIS.respondsTo))
        parents_b = set(graph.objects(EX.Pos_B, IBIS.respondsTo))
        assert parents_a & parents_b
        assert (EX.Pos_A, IBIS.rebuts, EX.Pos_B) in graph
        assert len(execute_query(ttl, query)) >= 1


class TestPromptContract:
    def test_deliberation_prompt_states_the_node_and_turn_contract(self):
        prompt = builder_module.system_prompt_for(
            DiscourseGenre.MULTI_SPEAKER_DELIBERATION)

        assert "NODE COMPLETENESS" in prompt
        assert "never bundle" in prompt
        assert "same parent ibis:Issue" in prompt
        assert "string literal" in prompt
