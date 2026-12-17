"""Offline checks for the single-speaker Plurals annotation refinements.

Covers the four requested fixes on the Kosioni inflation answer from the
2023 leaders' debate dataset: metadata-first speaker identity and addressee
extraction, quantitative/evidence/instrument preservation, sub-claim
SpeechActs, strict schema:isBasedOn domain/range, and the post-generation
audit gates.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest
from rdflib import Graph, Literal

_ROOT = Path(__file__).resolve().parents[1]


def _bootstrap_talos():
    if "talos_src" not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            "talos_src", _ROOT / "src" / "__init__.py",
            submodule_search_locations=[str(_ROOT / "src")])
        module = importlib.util.module_from_spec(spec)
        sys.modules["talos_src"] = module
        spec.loader.exec_module(module)


_bootstrap_talos()

from talos_src.core.discourse_graph import plurals_graph as pg  # noqa: E402
from talos_src.core.discourse_graph.invariants import verify_invariants  # noqa: E402
from talos_src.core.discourse_graph.ontology import (  # noqa: E402
    ADDRESSED_TO,
    AIF,
    EX,
    HAS_PART,
    IBIS,
    IS_BASED_ON,
    NIF,
    RDF,
    RDFS,
    SCHEMA,
    SPEECH_ACT_CLASS,
    TARGET_VALUE,
    FUNDING_SOURCE,
    XSD,
)
from talos_src.core.plurals_runtime import BaseBackend, CompletionResult  # noqa: E402

FIXTURE = json.loads(
    (_ROOT / "tests" / "fixtures" / "kosioni_inflation_speech.json")
    .read_text(encoding="utf-8"))
TEXT = FIXTURE["text"]
METADATA = {key: value for key, value in FIXTURE.items()
            if key not in {"text", "source"}}


def _slice(start_phrase: str, end_phrase: str | None = None) -> str:
    start = TEXT.index(start_phrase)
    if end_phrase is None:
        return TEXT[start:].strip()
    end = TEXT.index(end_phrase, start) + len(end_phrase)
    return TEXT[start:end].strip()


CLAIM_ONE_TEXT = _slice("Σωστά επισημάνατε", "στο σούπερ μάρκετ.")
CLAIM_TWO_TEXT = _slice("Δεύτερον", "διυλιστηρίων")
CLAIM_THREE_TEXT = _slice("μόνιμες αυξήσεις")
MARKET_PASS_ANCHOR = _slice("Θυμίζω ότι το Market Pass", "μηνιαίων δαπανών τους.")

ISSUE_BRIEF = {
    "genre": "statement",
    "root_issue": {
        "id": "Issue_InflationResponse",
        "label": "Inflation and Household Support",
        "question_text": "Food inflation and cost of living",
    },
    "actors": [
        {"id": "Person_KyriakosMitsotakis",
         "label": "Κυριάκος Μητσοτάκης"},
    ],
    "addressees": [
        {
            "id": "Person_SiaKosioni",
            "label": "Σία Κοσιώνη",
            "addressee_of": "Person_KyriakosMitsotakis",
        }
    ],
    "concepts": [
        {"id": "Concept_FoodInflation", "label": "Food Inflation"},
        {"id": "Concept_HouseholdSupport", "label": "Household Support"},
        {"id": "Concept_Wages", "label": "Wages and Employment"},
        {"id": "Concept_Taxation", "label": "Tax Policy"},
    ],
}

CLAIM_BUNDLE = {
    "claims": [
        {
            "turn": 1,
            "actor_id": "Person_KyriakosMitsotakis",
            "position_id": "Pos_PriceTransparency",
            "label": "Price transparency and household basket",
            "claim_text": CLAIM_ONE_TEXT,
            "justification_weight": 0.78,
            "concept_ids": ["Concept_FoodInflation", "Concept_HouseholdSupport"],
            "target_values": ["5th lowest inflation in Europe"],
            "funding_sources": [],
            "evidence": [],
            "policy_instruments": [
                {
                    "id": "Instrument_HouseholdBasket",
                    "label": "Household Basket",
                    "mechanism_text": "καλάθι του νοικοκυριού",
                }
            ],
        },
        {
            "turn": 1,
            "actor_id": "Person_KyriakosMitsotakis",
            "position_id": "Pos_MarketPassSupport",
            "label": "Market Pass and refinery funding",
            "claim_text": CLAIM_TWO_TEXT,
            "justification_weight": 0.86,
            "concept_ids": ["Concept_HouseholdSupport", "Concept_Taxation"],
            "target_values": [],
            "funding_sources": ["taxation of refinery super profits"],
            "evidence": [
                {
                    "id": "Evidence_MarketPass",
                    "label": "Market Pass support mechanism",
                    "anchor_text": MARKET_PASS_ANCHOR,
                    "comment": (
                        "Market Pass — support of about 10% of monthly "
                        "household expenses"),
                }
            ],
            "policy_instruments": [],
        },
        {
            "turn": 1,
            "actor_id": "Person_KyriakosMitsotakis",
            "position_id": "Pos_WageCommitments",
            "label": "Wage increases and tax reductions",
            "claim_text": CLAIM_THREE_TEXT,
            "justification_weight": 0.9,
            "concept_ids": ["Concept_Wages", "Concept_Taxation"],
            "target_values": [
                "€950 minimum wage",
                "€1,500 average wage",
            ],
            "funding_sources": [],
            "evidence": [],
            "policy_instruments": [
                {
                    "id": "Instrument_TaxReduction",
                    "label": "Tax Reduction Policy",
                    "mechanism_text": (
                        "συνέχιση της πολιτικής μείωσης των φόρων"),
                },
                {
                    "id": "Instrument_InvestmentEmployment",
                    "label": "Investment and Employment Programme",
                    "mechanism_text": (
                        "περισσότερες επενδύσεις, αποκλίση της ανεργίας"),
                },
            ],
        },
    ]
}

RELATION_PLAN = {"relations": []}

_RESPONSES = {
    "issue_architect": ISSUE_BRIEF,
    "claim_extractor": CLAIM_BUNDLE,
    "relation_mapper": RELATION_PLAN,
}


class ScriptedBackend(BaseBackend):
    def __init__(self):
        self.model = "scripted-annotation-model"
        self.calls: list[str] = []
        self.requests: list[dict] = []

    def complete(self, *, model=None, messages=None, **params):
        system = "\n".join(
            m["content"] for m in messages if m["role"] == "system")
        user = "\n".join(
            m["content"] for m in messages if m["role"] == "user")
        role = next(
            (name for name in _RESPONSES
             if f"<!-- role: {name} -->" in system),
            None)
        if role is None:
            raise pg.GraphCreationError("unrecognized agent role")
        self.calls.append(role)
        self.requests.append({"role": role, "system": system, "user": user})
        return CompletionResult(
            content=json.dumps(_RESPONSES[role], ensure_ascii=False),
            finish_reason="stop",
        )


def test_instruction_artifacts_encode_all_four_refinements():
    prompts = {
        artifact.role: artifact.prompt
        for artifact in pg.list_instruction_artifacts()
    }
    shared = prompts["issue_architect"]
    assert "speaker_id" in shared and "display_name" in shared
    assert "Unidentified Speaker" in shared
    assert "ex:addressedTo" in shared
    assert "ex:PolicyInstrument" in shared
    assert "ex:targetValue" in shared
    assert "ex:fundingSource" in shared
    assert "schema:isBasedOn" in shared
    assert "ex:hasPart" in shared
    assert "Claim_<turn>_<part>" in shared or "Claim_<n>_<k>" in shared
    assert "metadata" in prompts["issue_architect"].lower()
    assert "target_values" in prompts["claim_extractor"]
    assert "policy_instruments" in prompts["claim_extractor"]
    assert "single-speaker" in prompts["relation_mapper"].lower()


def test_metadata_speaker_addressee_and_refined_graph_from_kosioni_speech():
    backend = ScriptedBackend()
    result = pg.create_graph_from_text(
        TEXT,
        model="scripted-annotation-model",
        backend=backend,
        metadata=METADATA,
        seed=20261217,
    )
    assert backend.calls == [
        "issue_architect", "claim_extractor", "relation_mapper"]
    assert any("Κυριάκος Μητσοτάκης" in request["user"]
               for request in backend.requests if request["role"] == "issue_architect")
    assert '"speaker_id": "kyriakos_mitsotakis"' in backend.requests[0]["user"]
    assert result.issue_brief.genre == "statement"
    assert result.report["ok"] is True, result.report
    assert result.report["failed"] == []
    audit = result.report["annotation_audit"]
    assert audit["connectivity"]["passed"] is True
    assert audit["is_based_on"]["passed"] is True
    assert audit["conflict_hygiene"]["passed"] is True
    assert audit["numeric_target_recall"]["warning"] is False
    assert audit["speech_act_assertions"]["passed"] is True

    graph = Graph()
    graph.parse(data=result.ttl, format="turtle")

    # 1. Metadata speaker and vocative addressee are distinct Persons.
    speaker = next(graph.subjects(RDFS.label, Literal("Κυριάκος Μητσοτάκης")))
    addressee = next(graph.subjects(RDFS.label, Literal("Σία Κοσιώνη")))
    assert speaker != addressee
    assert (speaker, RDF.type, SCHEMA.Person) in graph
    assert (addressee, RDF.type, SCHEMA.Person) in graph
    assert (speaker, ADDRESSED_TO, addressee) in graph
    assert not list(graph.subjects(RDFS.label, Literal("Unidentified Speaker")))

    # 2. Fine-grained SpeechAct decomposition: parent Turn_1 has parts, no
    # bundled assertions; one child act per Position.
    parent = EX.Turn_1
    assert (parent, RDF.type, SPEECH_ACT_CLASS) in graph
    assert (parent, SCHEMA.speaker, speaker) in graph
    assert not list(graph.objects(parent, IBIS.asserts))
    parts = sorted(graph.objects(parent, HAS_PART), key=str)
    assert len(parts) == 3
    assert [str(part).rsplit("/", 1)[-1] for part in parts] == [
        "Claim_1_1", "Claim_1_2", "Claim_1_3"]
    positions = set(graph.subjects(RDF.type, IBIS.Position))
    assert len(positions) == 3
    for part in parts:
        asserted = [
            obj for obj in graph.objects(part, IBIS.asserts)
            if obj in positions
        ]
        assert len(asserted) == 1
        assert (part, RDF.type, SPEECH_ACT_CLASS) in graph
        assert (part, SCHEMA.speaker, speaker) in graph
    for position in positions:
        assert (position, IBIS.respondsTo, EX.Issue_InflationResponse) in graph
        assert (speaker, IBIS.asserts, position) in graph
        weights = list(graph.objects(position, EX.justificationWeight))
        assert len(weights) == 1 and weights[0].datatype == XSD.float

    # 3. Quantitative anchors, funding, evidence, and policy instruments.
    labels = {str(obj) for obj in graph.objects(None, TARGET_VALUE)}
    assert any("5th lowest inflation" in value for value in labels)
    assert any("950" in value for value in labels)
    assert any("1,500" in value for value in labels)
    funding = {str(obj) for obj in graph.objects(None, FUNDING_SOURCE)}
    assert any("refinery super profits" in value for value in funding)

    evidence = EX.Evidence_MarketPass
    assert (evidence, RDF.type, EX.Evidence) in graph
    assert MARKET_PASS_ANCHOR.split() == str(
        next(graph.objects(evidence, NIF.anchorOf))).split()
    comment = str(next(graph.objects(evidence, RDFS.comment)))
    assert "Market Pass" in comment and "10%" in comment
    assert (EX.Pos_MarketPassSupport, IS_BASED_ON, evidence) in graph
    assert (evidence, AIF.supports, EX.Pos_MarketPassSupport) in graph

    is_based_on_pairs = list(graph.triples((None, IS_BASED_ON, None)))
    assert len(is_based_on_pairs) == 1
    for _subject, _predicate, obj in is_based_on_pairs:
        assert (obj, RDF.type, EX.Evidence) in graph

    instruments = set(graph.subjects(RDF.type, EX.PolicyInstrument))
    assert EX.Instrument_HouseholdBasket in instruments
    assert (EX.Pos_PriceTransparency, SCHEMA.mentions,
            EX.Instrument_HouseholdBasket) in graph
    assert "καλάθι του νοικοκυριού" in str(next(graph.objects(
        EX.Instrument_HouseholdBasket, RDFS.comment)))

    # 4. Conflict hygiene and verification.
    assert not list(graph.triples((None, IBIS.rebuts, None)))
    assert not list(graph.triples((None, AIF.conflicts, None)))
    assert verify_invariants(result.ttl)["ok"] is True


def test_screen3_integration_accepts_single_speaker_statement(monkeypatch):
    from talos_src.core.discourse_graph import plurals_integration as pi

    monkeypatch.setattr(pi, "build_embedded_graph_html", lambda ttl: "<html/>")
    result = pi.build_screen_graph(
        TEXT, "screen3-user", "screen3-project",
        genre="statement", engine="plurals",
        backend=ScriptedBackend(),
        backend_info={"model": "scripted-annotation-model"},
        metadata=METADATA,
    )
    assert result.engine == "plurals"
    assert result.engine_info["annotation_audit"]["ok"] is True
    assert result.html == "<html/>"


def test_is_based_on_audit_rejects_positions_linked_to_concepts():
    bad_ttl = """@prefix ex: <http://example.org/ontology/> .
@prefix ibis: <http://purl.org/ibis#> .
@prefix skos: <http://www.w3.org/2004/02/skos/core#> .
@prefix schema: <https://schema.org/> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .

ex:Issue_X a ibis:Issue ; rdfs:label "Test issue label" .
ex:Pos_X a ibis:Position ; rdfs:label "Test position label" ;
    ibis:respondsTo ex:Issue_X .
ex:Concept_X a skos:Concept ; rdfs:label "Test concept" .
ex:Pos_X schema:isBasedOn ex:Concept_X .
"""
    audit = pg.audit_annotation_graph(bad_ttl, "No numbers here.")
    assert audit["is_based_on"]["passed"] is False
    violations = audit["is_based_on"]["violations"]
    assert violations
    assert any("not an ex:Evidence" in item["reason"] for item in violations)


def test_numeric_recall_warns_when_source_has_numbers_but_graph_has_none():
    bare_ttl = """@prefix ex: <http://example.org/ontology/> .
@prefix ibis: <http://purl.org/ibis#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .

ex:Issue_X a ibis:Issue ; rdfs:label "Test issue label" .
ex:Pos_X a ibis:Position ; rdfs:label "Test position label" ;
    ibis:respondsTo ex:Issue_X .
"""
    source = "We will cut costs by 10% and raise pay to €850."
    audit = pg.audit_annotation_graph(bare_ttl, source)
    assert audit["numeric_target_recall"]["warning"] is True
    assert audit["numeric_target_recall"]["source_tokens"]
    assert audit["numeric_target_recall"]["matched_tokens"] == []


def test_metadata_identified_speaker_cannot_fall_back_to_unidentified():
    backend = ScriptedBackend()
    wrong = dict(ISSUE_BRIEF)
    wrong["actors"] = [{"id": "Person_Unknown",
                        "label": "Unidentified Speaker"}]
    wrong["addressees"] = []
    _RESPONSES["issue_architect"] = wrong
    try:
        with pytest.raises(pg.GraphCreationError):
            pg.create_graph_from_text(
                TEXT, model="scripted-annotation-model", backend=backend,
                metadata=METADATA, max_attempts=1)
    finally:
        _RESPONSES["issue_architect"] = ISSUE_BRIEF