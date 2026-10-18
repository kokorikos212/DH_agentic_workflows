"""Regression cover for genre-adaptive synthesis.

The synthesis pipeline used to apply one deliberation prompt to every corpus,
which produced false rebuttals inside institutional resolutions, inverted
explicit agreement, fabricated officers and evidence, and synthetic opposition
in single-source statements. These tests pin the three-part fix: deterministic
triage before extraction, a genre-specific prompt profile, and deterministic
post-extraction enforcement so the structural promises hold offline.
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

from talos_src.core.discourse_graph.triage import (  # noqa: E402
    DiscourseGenre,
    coerce_genre,
    detect_discourse_genre,
)


class TestTriage:
    def test_english_speaker_turns_are_deliberation(self):
        text = (
            "Moderator: Should the council fund the transit plan?\n\n"
            "Rep. Alex: Yes, the plan reduces congestion.\n\n"
            "Rep. Maria: I fully agree with Rep. Alex.\n"
        )
        assert detect_discourse_genre(text) is DiscourseGenre.MULTI_SPEAKER_DELIBERATION

    def test_greek_speaker_turns_are_deliberation(self):
        text = (
            "Πρόεδρος: Το θέμα είναι η έγκριση του προϋπολογισμού.\n\n"
            "Κ. Παπαδόπουλος: Συμφωνώ απόλυτα με την εισήγηση.\n\n"
            "Κ. Ιωάννου: Διαφωνώ με το ύψος της χρηματοδότησης.\n"
        )
        assert detect_discourse_genre(text) is DiscourseGenre.MULTI_SPEAKER_DELIBERATION

    def test_numbered_turns_are_deliberation(self):
        text = "Turn 1: We should adopt the motion.\nTurn 2: I object to clause four."
        assert detect_discourse_genre(text) is DiscourseGenre.MULTI_SPEAKER_DELIBERATION

    def test_greek_institutional_header_is_resolution(self):
        text = (
            "ΑΠΟΦΑΣΗ ΔΣ 142/2026\n\n"
            "Το Διοικητικό Συμβούλιο αποφασίζει ομόφωνα την έγκριση του "
            "προϋπολογισμού."
        )
        assert detect_discourse_genre(text) is \
            DiscourseGenre.SINGLE_INSTITUTIONAL_RESOLUTION

    def test_english_institutional_header_is_resolution(self):
        text = "RESOLUTION 2026-17\n\nThe Board of Directors adopts the joint statement."
        assert detect_discourse_genre(text) is \
            DiscourseGenre.SINGLE_INSTITUTIONAL_RESOLUTION

    def test_single_position_statement_is_statement(self):
        text = "I believe the ministry should fund the transit expansion without delay."
        assert detect_discourse_genre(text) is DiscourseGenre.SINGLE_POSITION_STATEMENT

    def test_empty_text_defaults_to_statement(self):
        assert detect_discourse_genre("   \n\t ") is \
            DiscourseGenre.SINGLE_POSITION_STATEMENT

    def test_clock_times_are_not_speaker_labels(self):
        text = "14:30 Registration\n15:00 Opening remarks\n16:00 Vote"
        assert detect_discourse_genre(text) is DiscourseGenre.SINGLE_POSITION_STATEMENT

    def test_turn_markers_outrank_a_resolution_header(self):
        """Minutes headed like a resolution but containing real turns are a debate."""
        text = (
            "ΑΠΟΦΑΣΗ ΔΣ 142/2026\n\n"
            "Πρόεδρος: Ξεκινάμε την ψηφοφορία.\n"
            "Κ. Παπαδόπουλος: Διαφωνώ με το άρθρο 3.\n"
        )
        assert detect_discourse_genre(text) is \
            DiscourseGenre.MULTI_SPEAKER_DELIBERATION

    def test_coerce_genre_accepts_enum_value_member_name_and_none(self):
        assert coerce_genre(None) is None
        assert coerce_genre("") is None
        assert coerce_genre(DiscourseGenre.SINGLE_POSITION_STATEMENT) is \
            DiscourseGenre.SINGLE_POSITION_STATEMENT
        assert coerce_genre("resolution") is \
            DiscourseGenre.SINGLE_INSTITUTIONAL_RESOLUTION
        assert coerce_genre("SINGLE_INSTITUTIONAL_RESOLUTION") is \
            DiscourseGenre.SINGLE_INSTITUTIONAL_RESOLUTION

    def test_coerce_genre_rejects_unknown_values(self):
        assert coerce_genre("monologue") is None


from rdflib import Graph, RDF  # noqa: E402

from talos_src.core.discourse_graph.ontology import (  # noqa: E402
    AIF,
    ENDORSEMENT_PREDICATES,
    EVIDENCE_GROUNDING_PREDICATE,
    EX,
    IBIS,
    NIF,
    ORGANIZATION_CLASS,
    POSITIVE_RELATIONAL_PREDICATES,
    POSITIVE_SUPPORT_PREDICATES,
    SCHEMA,
    abbreviate,
    node_type,
)


class TestOntologyVocabulary:
    def test_positive_relational_terms_are_first_class(self):
        assert POSITIVE_SUPPORT_PREDICATES == (AIF.supports,)
        assert ENDORSEMENT_PREDICATES == (IBIS.endorses,)
        assert POSITIVE_RELATIONAL_PREDICATES == (
            AIF.supports, IBIS.endorses, SCHEMA.isBasedOn)
        assert ORGANIZATION_CLASS == SCHEMA.Organization
        assert EVIDENCE_GROUNDING_PREDICATE == NIF.anchorOf

    def test_abbreviate_renders_the_new_vocabulary(self):
        assert abbreviate(IBIS.endorses) == "ibis:endorses"
        assert abbreviate(AIF.supports) == "aif:supports"
        assert abbreviate(SCHEMA.isBasedOn) == "schema:isBasedOn"
        assert abbreviate(NIF.anchorOf) == "nif:anchorOf"

    def test_organization_is_a_canvas_node_type(self):
        graph = Graph()
        graph.add((EX.Org_Senate, RDF.type, SCHEMA.Organization))
        assert node_type(graph, EX.Org_Senate) == "schema:Organization"

    def test_conflict_predicates_are_unchanged(self):
        from talos_src.core.discourse_graph.ontology import REBUTTAL_PREDICATES
        assert REBUTTAL_PREDICATES == (IBIS.rebuts, AIF.conflicts)


from talos_src.core.discourse_graph.visualizer import (  # noqa: E402
    TALOS_TYPE_COLORS,
    ttl_to_graph_json,
)


class TestCanvasVocabulary:
    def test_resolution_graph_serializes_organization_and_support(self):
        ttl = """\
@prefix ex: <http://example.org/ontology/> .
@prefix ibis: <http://purl.org/ibis#> .
@prefix aif: <http://www.arg.tech/aif#> .
@prefix schema: <https://schema.org/> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .

ex:Org a schema:Organization ; rdfs:label "University Senate" .
ex:Issue a ibis:Issue ; rdfs:label "Adopt the resolution" .
ex:P1 a ibis:Position, aif:I-node ; rdfs:label "Fund the plan" ;
    ibis:respondsTo ex:Issue ; aif:supports ex:P2 .
ex:P2 a ibis:Position, aif:I-node ; rdfs:label "Adopt the motion" ;
    ibis:respondsTo ex:Issue .
"""
        payload = ttl_to_graph_json(ttl)
        nodes = {node["id"]: node for node in payload["nodes"]}
        assert nodes[str(EX.Org)]["type"] == "schema:Organization"
        assert any(edge["type"] == "aif:supports" for edge in payload["edges"])

    def test_endorsement_edges_serialize(self):
        ttl = """\
@prefix ex: <http://example.org/ontology/> .
@prefix ibis: <http://purl.org/ibis#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .

ex:A a ibis:Position ; rdfs:label "Fund transit" .
ex:B a ibis:Position ; rdfs:label "Support the plan" ; ibis:endorses ex:A .
"""
        payload = ttl_to_graph_json(ttl)
        assert any(edge["type"] == "ibis:endorses" for edge in payload["edges"])

    def test_organization_has_a_canvas_colour(self):
        assert TALOS_TYPE_COLORS["schema:Organization"] == "#14B8A6"


from talos_src.core.discourse_graph.builder import (  # noqa: E402
    SYSTEM_PROMPT,
    SYSTEM_PROMPTS,
    system_prompt_for,
)


class TestPromptProfiles:
    def test_default_prompt_is_the_deliberation_profile(self):
        assert SYSTEM_PROMPT == SYSTEM_PROMPTS[DiscourseGenre.MULTI_SPEAKER_DELIBERATION]
        assert system_prompt_for(DiscourseGenre.MULTI_SPEAKER_DELIBERATION) == \
            SYSTEM_PROMPT

    def test_resolution_profile_has_the_positive_vocabulary(self):
        prompt = SYSTEM_PROMPTS[DiscourseGenre.SINGLE_INSTITUTIONAL_RESOLUTION]
        for token in ("schema:Organization", "aif:supports", "schema:isBasedOn",
                      "ibis:respondsTo", "skos:related", "nif:anchorOf"):
            assert token in prompt, token

    def test_resolution_profile_bans_conflict_and_individuals(self):
        prompt = SYSTEM_PROMPTS[DiscourseGenre.SINGLE_INSTITUTIONAL_RESOLUTION]
        assert "FORBIDDEN PREDICATES: ibis:rebuts, aif:conflicts" in prompt
        assert "FORBIDDEN CLASSES: schema:Person, ex:SpeechAct" in prompt

    def test_statement_profile_bans_synthetic_opposition(self):
        prompt = SYSTEM_PROMPTS[DiscourseGenre.SINGLE_POSITION_STATEMENT]
        assert "SYNTHETIC OPPOSITION" in prompt
        assert "FORBIDDEN PREDICATES: ibis:rebuts, aif:conflicts" in prompt
        assert "single schema:Person" in prompt
        assert "single ibis:Position" in prompt

    def test_deliberation_profile_has_the_explicit_agreement_rule(self):
        prompt = SYSTEM_PROMPTS[DiscourseGenre.MULTI_SPEAKER_DELIBERATION]
        assert "EXPLICIT AGREEMENT" in prompt
        assert "ibis:endorses" in prompt
        assert "aif:supports" in prompt

    def test_deliberation_profile_rejects_phatic_chatter(self):
        prompt = SYSTEM_PROMPTS[DiscourseGenre.MULTI_SPEAKER_DELIBERATION]
        assert "PHATIC NOISE" in prompt

    @pytest.mark.parametrize("genre", list(DiscourseGenre))
    def test_every_profile_requires_evidence_grounding(self, genre):
        prompt = SYSTEM_PROMPTS[genre]
        assert "nif:anchorOf" in prompt
        assert "Return a JSON object" in prompt
        assert "ibis:Issue" in prompt
