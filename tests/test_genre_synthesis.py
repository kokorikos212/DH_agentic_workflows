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

    def test_uppercase_greek_headers_are_not_speaker_labels(self):
        """Uppercase Greek drops accents; ΘΕΜΑ/ΑΠΟΦΑΣΗ are sections, not people."""
        text = (
            "ΘΕΜΑ: Έγκριση προϋπολογισμού 2027\n"
            "ΑΠΟΦΑΣΗ: Εγκρίνεται ομόφωνα το σχέδιο.\n"
        )
        assert detect_discourse_genre(text) is \
            DiscourseGenre.SINGLE_INSTITUTIONAL_RESOLUTION

    def test_bracketed_turn_markers_are_deliberation(self):
        """`[Turn 012] Speaker: …` is the common transcript shape."""
        text = (
            "[Turn 012] Maria: Fund emergency rent subsidies.\n"
            "[Turn 013] Nikos: Fund 24-hour study labs instead.\n"
        )
        assert detect_discourse_genre(text) is \
            DiscourseGenre.MULTI_SPEAKER_DELIBERATION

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
from rdflib.namespace import RDFS  # noqa: E402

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
    PROV,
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

    def test_type_triples_do_not_become_canvas_nodes_or_edges(self):
        ttl = """\
@prefix ex: <http://example.org/ontology/> .
@prefix ibis: <http://purl.org/ibis#> .
@prefix aif: <http://www.arg.tech/aif#> .
@prefix schema: <https://schema.org/> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .

ex:P1 a ibis:Position, aif:I-node ; rdfs:label "Fund the plan" .
ex:P2 a ibis:Position, aif:I-node ; rdfs:label "Adopt the motion" ;
    ibis:respondsTo ex:P1 .
"""
        payload = ttl_to_graph_json(ttl)
        ids = {node["id"] for node in payload["nodes"]}
        assert str(IBIS.Position) not in ids
        assert str(AIF["I-node"]) not in ids
        assert all(edge["label"] != "type" for edge in payload["edges"])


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

    def test_resolution_profile_bans_conflict_and_turn_taking(self):
        prompt = SYSTEM_PROMPTS[DiscourseGenre.SINGLE_INSTITUTIONAL_RESOLUTION]
        assert "FORBIDDEN PREDICATES: ibis:rebuts, aif:conflicts" in prompt
        assert "FORBIDDEN CLASSES: ex:SpeechAct" in prompt
        assert "FORBIDDEN CLASSES: schema:Person" not in prompt

    def test_resolution_profile_forbids_person_assertions(self):
        prompt = SYSTEM_PROMPTS[DiscourseGenre.SINGLE_INSTITUTIONAL_RESOLUTION]
        assert "AUTHORING AGENCY" in prompt
        assert "mentioned third" in prompt
        assert "never with ibis:asserts" in prompt
        assert "grammatical subject" in prompt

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

    def test_deliberation_profile_demands_every_turn(self):
        """A model that stops after the first speaker cannot be repaired."""
        prompt = SYSTEM_PROMPTS[DiscourseGenre.MULTI_SPEAKER_DELIBERATION]
        assert "TURN COMPLETENESS" in prompt
        assert "every speaker" in prompt
        assert "Do not stop after the first" in prompt

    @pytest.mark.parametrize("genre", list(DiscourseGenre))
    def test_every_profile_requires_evidence_grounding(self, genre):
        prompt = SYSTEM_PROMPTS[genre]
        assert "nif:anchorOf" in prompt
        assert "Return a JSON object" in prompt
        assert "ibis:Issue" in prompt

    @pytest.mark.parametrize("genre", list(DiscourseGenre))
    def test_every_profile_bans_invented_evidence(self, genre):
        prompt = SYSTEM_PROMPTS[genre]
        assert "Never invent audits, surveys" in prompt
        assert "placeholder" in prompt.lower()

    def test_resolution_profile_binds_claims_to_the_collective_actor(self):
        prompt = SYSTEM_PROMPTS[
            DiscourseGenre.SINGLE_INSTITUTIONAL_RESOLUTION]
        assert "COLLECTIVE AGENT" in prompt
        assert "ibis:asserts" in prompt
        assert "Do not invent individual officers" in prompt

    def test_deliberation_agreement_requires_a_reified_speech_act(self):
        prompt = SYSTEM_PROMPTS[DiscourseGenre.MULTI_SPEAKER_DELIBERATION]
        assert "MUST NOT generate a new competing" in prompt
        assert "schema:speaker" in prompt
        assert "ex:durationSeconds" in prompt

    def test_deliberation_anchors_positions_to_reified_turns(self):
        prompt = SYSTEM_PROMPTS[DiscourseGenre.MULTI_SPEAKER_DELIBERATION]
        assert "anchored to at least one reified ex:SpeechAct" in prompt

    def test_deliberation_binds_speaker_turn_and_claim(self):
        prompt = SYSTEM_PROMPTS[DiscourseGenre.MULTI_SPEAKER_DELIBERATION]
        assert "Every schema:Person MUST carry ibis:asserts" in prompt
        assert ("Every reified ex:SpeechAct carries schema:speaker, "
                "ibis:asserts and") in prompt

    @pytest.mark.parametrize("genre", list(DiscourseGenre))
    def test_every_profile_states_the_evidence_direction(self, genre):
        prompt = SYSTEM_PROMPTS[genre]
        assert "evidence supports the claim, never the reverse" in prompt
        assert "ex:Evidence aif:supports ex:Position" in prompt

    def test_resolution_profile_bans_anonymous_personas(self):
        prompt = SYSTEM_PROMPTS[DiscourseGenre.SINGLE_INSTITUTIONAL_RESOLUTION]
        assert "press release" in prompt.lower()
        assert "spokesperson" in prompt.lower()

    def test_statement_profile_allows_a_collective_author(self):
        prompt = SYSTEM_PROMPTS[DiscourseGenre.SINGLE_POSITION_STATEMENT]
        assert "schema:Organization" in prompt
        assert "unnamed spokesperson" in prompt.lower()


from talos_src.core.discourse_graph.constraints import (  # noqa: E402
    bind_isolated_nodes,
    enforce_genre_constraints,
)
from talos_src.core.discourse_graph.invariants import verify_invariants  # noqa: E402


RESOLUTION_TTL = """\
@prefix ex: <http://example.org/ontology/> .
@prefix ibis: <http://purl.org/ibis#> .
@prefix aif: <http://www.arg.tech/aif#> .
@prefix skos: <http://www.w3.org/2004/02/skos/core#> .
@prefix schema: <https://schema.org/> .
@prefix prov: <http://www.w3.org/ns/prov#> .
@prefix nif: <http://persistence.uni-leipzig.org/nlp2rdf/ontologies/nif-core#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .

ex:Org_Senate a schema:Organization ;
    rdfs:label "University Senate" ;
    schema:about ex:Concept_Budget .
ex:Concept_Budget a skos:Concept ;
    rdfs:label "University budget allocation" ;
    skos:related ex:Concept_Housing .
ex:Concept_Housing a skos:Concept ;
    rdfs:label "Student housing insecurity" ;
    skos:related ex:Concept_Budget .
ex:Issue_Budget a ibis:Issue ;
    rdfs:label "Adopt the joint budget resolution" ;
    schema:about ex:Concept_Budget .
ex:Prop_Labs a ibis:Position, aif:I-node ;
    rdfs:label "Modernize computing labs" ;
    ibis:respondsTo ex:Issue_Budget ;
    aif:supports ex:Prop_Motion ;
    ex:justificationWeight "0.80"^^xsd:float .
ex:Prop_Housing a ibis:Position, aif:I-node ;
    rdfs:label "Fund student housing subsidies" ;
    ibis:respondsTo ex:Issue_Budget ;
    ibis:rebuts ex:Prop_Labs ;
    schema:isBasedOn ex:Evidence_Audit ;
    ex:justificationWeight "0.92"^^xsd:float .
ex:Prop_Motion a ibis:Position, aif:I-node ;
    rdfs:label "Adopt the joint resolution" ;
    ibis:respondsTo ex:Issue_Budget ;
    ex:justificationWeight "0.95"^^xsd:float .
ex:Evidence_Audit a ex:Evidence ;
    rdfs:label "Housing insecurity audit" ;
    nif:anchorOf "40% of our student body faces acute housing insecurity." ;
    ex:justificationWeight "0.90"^^xsd:float .
ex:Person_President a schema:Person ;
    rdfs:label "University President" ;
    ibis:asserts ex:Prop_Motion .
ex:Turn_1 a ex:SpeechAct, prov:Activity ;
    schema:speaker ex:Person_President ;
    ex:durationSeconds "42"^^xsd:float .
"""

STATEMENT_TTL = """\
@prefix ex: <http://example.org/ontology/> .
@prefix ibis: <http://purl.org/ibis#> .
@prefix aif: <http://www.arg.tech/aif#> .
@prefix schema: <https://schema.org/> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .

ex:Issue_Transit a ibis:Issue ;
    rdfs:label "Mayor transit funding position" .
ex:Pos_Mayor a ibis:Position, aif:I-node ;
    rdfs:label "Fund the transit expansion" ;
    ibis:respondsTo ex:Issue_Transit ;
    ex:justificationWeight "0.88"^^xsd:float .
ex:Pos_SubClaim a ibis:Position, aif:I-node ;
    rdfs:label "Transit cuts congestion" ;
    ibis:respondsTo ex:Issue_Transit ;
    aif:supports ex:Pos_Mayor ;
    ex:justificationWeight "0.70"^^xsd:float .
ex:Pos_Ghost a ibis:Position, aif:I-node ;
    rdfs:label "Oppose the transit expansion" ;
    ibis:rebuts ex:Pos_Mayor ;
    ex:justificationWeight "0.40"^^xsd:float .
ex:Person_Mayor a schema:Person ;
    rdfs:label "Mayor" ;
    ibis:asserts ex:Pos_Mayor .
ex:Person_Critic a schema:Person ;
    rdfs:label "Anonymous critic" ;
    ibis:asserts ex:Pos_Ghost .
"""

DELIBERATION_TTL = """\
@prefix ex: <http://example.org/ontology/> .
@prefix ibis: <http://purl.org/ibis#> .
@prefix aif: <http://www.arg.tech/aif#> .
@prefix schema: <https://schema.org/> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .

ex:Issue_Debate a ibis:Issue ; rdfs:label "Budget debate question" .
ex:Pos_A a ibis:Position, aif:I-node ; rdfs:label "Fund the labs" ;
    ibis:respondsTo ex:Issue_Debate ; ibis:rebuts ex:Pos_B .
ex:Pos_B a ibis:Position, aif:I-node ; rdfs:label "Fund the housing" ;
    ibis:respondsTo ex:Issue_Debate ; aif:supports ex:Pos_C .
ex:Pos_C a ibis:Position, aif:I-node ; rdfs:label "Protect student welfare" ;
    ibis:respondsTo ex:Issue_Debate .
ex:Person_A a schema:Person ; rdfs:label "Rep Alex" ; ibis:asserts ex:Pos_A .
ex:Person_B a schema:Person ; rdfs:label "Rep Maria" ; ibis:asserts ex:Pos_B .
ex:Person_C a schema:Person ; rdfs:label "Rep Chen" ; ibis:asserts ex:Pos_C ;
    ibis:endorses ex:Pos_A .
"""

STATEMENT_UNANCHORED_TTL = """\
@prefix ex: <http://example.org/ontology/> .
@prefix ibis: <http://purl.org/ibis#> .
@prefix aif: <http://www.arg.tech/aif#> .
@prefix schema: <https://schema.org/> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .

ex:Issue_Transit a ibis:Issue ;
    rdfs:label "Mayor transit funding position" .
ex:Pos_Mayor a ibis:Position, aif:I-node ;
    rdfs:label "Fund the transit expansion" ;
    ex:justificationWeight "0.88"^^<http://www.w3.org/2001/XMLSchema#float> .
ex:Person_Mayor a schema:Person ;
    rdfs:label "Mayor" ;
    ibis:asserts ex:Pos_Mayor .
"""

EVIDENCE_TTL = """\
@prefix ex: <http://example.org/ontology/> .
@prefix ibis: <http://purl.org/ibis#> .
@prefix schema: <https://schema.org/> .
@prefix nif: <http://persistence.uni-leipzig.org/nlp2rdf/ontologies/nif-core#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .

ex:Issue_Housing a ibis:Issue ; rdfs:label "Student housing question" .
ex:Pos_Housing a ibis:Position ; rdfs:label "Fund housing subsidies" ;
    ibis:respondsTo ex:Issue_Housing ;
    schema:isBasedOn ex:Ev_Cited, ex:Ev_Invented, ex:Ev_Shell .
ex:Ev_Cited a ex:Evidence ; rdfs:label "Housing insecurity survey" ;
    nif:anchorOf "40% of students report housing insecurity" .
ex:Ev_Invented a ex:Evidence ; rdfs:label "Room capacity audit" ;
    nif:anchorOf "RoomCapacityAudit 2025 found the library overcrowded" .
ex:Ev_Shell a ex:Evidence ; rdfs:label "Exam stress survey" .
"""

EVIDENCE_SOURCE = (
    "A recent survey found that 40% of students report housing insecurity."
)

INVERTED_EVIDENCE_TTL = """\
@prefix ex: <http://example.org/ontology/> .
@prefix ibis: <http://purl.org/ibis#> .
@prefix aif: <http://www.arg.tech/aif#> .
@prefix schema: <https://schema.org/> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .

ex:Issue_Labs a ibis:Issue ; rdfs:label "Lab funding question" .
ex:Pos_Labs a ibis:Position, aif:I-node ; rdfs:label "Fund the labs" ;
    ibis:respondsTo ex:Issue_Labs ;
    aif:supports ex:Ev_Usage .
ex:Ev_Usage a ex:Evidence ; rdfs:label "Lab usage figures" .
"""

CORRECT_EVIDENCE_TTL = """\
@prefix ex: <http://example.org/ontology/> .
@prefix ibis: <http://purl.org/ibis#> .
@prefix aif: <http://www.arg.tech/aif#> .
@prefix schema: <https://schema.org/> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .

ex:Issue_Labs a ibis:Issue ; rdfs:label "Lab funding question" .
ex:Pos_Labs a ibis:Position, aif:I-node ; rdfs:label "Fund the labs" ;
    ibis:respondsTo ex:Issue_Labs .
ex:Ev_Usage a ex:Evidence ; rdfs:label "Lab usage figures" ;
    aif:supports ex:Pos_Labs .
"""

COLLECTIVE_AUTHOR_TTL = """\
@prefix ex: <http://example.org/ontology/> .
@prefix ibis: <http://purl.org/ibis#> .
@prefix aif: <http://www.arg.tech/aif#> .
@prefix schema: <https://schema.org/> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .

ex:Issue_PADA a ibis:Issue ; rdfs:label "PADA attack response" .
ex:Pos_PADA a ibis:Position, aif:I-node ;
    rdfs:label "Condemn the campus attack" ;
    ibis:respondsTo ex:Issue_PADA .
ex:Person_EAAK_Spokesperson a schema:Person ;
    rdfs:label "ΕΑΑΚ spokesperson" ;
    ibis:asserts ex:Pos_PADA .
"""


def _graph(ttl: str) -> Graph:
    graph = Graph()
    graph.parse(data=ttl, format="turtle")
    return graph


def _types(graph: Graph, cls) -> set:
    return set(graph.subjects(RDF.type, cls))


class TestResolutionPostProcessing:
    def test_false_rebuttal_is_rewritten_to_support(self):
        ttl, notes = enforce_genre_constraints(
            RESOLUTION_TTL, DiscourseGenre.SINGLE_INSTITUTIONAL_RESOLUTION)
        graph = _graph(ttl)
        assert list(graph.triples((None, IBIS.rebuts, None))) == []
        assert list(graph.triples((None, AIF.conflicts, None))) == []
        assert (EX.Prop_Housing, AIF.supports, EX.Prop_Labs) in graph
        assert any("rewrote" in note for note in notes)

    def test_individual_officers_are_demoted_and_speech_acts_removed(self):
        ttl, notes = enforce_genre_constraints(
            RESOLUTION_TTL, DiscourseGenre.SINGLE_INSTITUTIONAL_RESOLUTION)
        graph = _graph(ttl)
        # Demotion keeps the officer as a mentioned entity; deletion would
        # erase a participant the resolution is about.
        assert _types(graph, SCHEMA.Person) == {EX.Person_President}
        assert list(graph.triples(
            (EX.Person_President, IBIS.asserts, None))) == []
        assert (EX.Issue_Budget, SCHEMA.about, EX.Person_President) in graph
        assert _types(graph, EX.SpeechAct) == set()
        assert (EX.Org_Senate, RDF.type, SCHEMA.Organization) in graph
        assert (EX.Org_Senate, IBIS.asserts, EX.Prop_Motion) in graph
        assert any("demoted" in note.lower() for note in notes)

    def test_collective_evidence_and_grounding_survive(self):
        ttl, _ = enforce_genre_constraints(
            RESOLUTION_TTL, DiscourseGenre.SINGLE_INSTITUTIONAL_RESOLUTION)
        graph = _graph(ttl)
        assert (EX.Prop_Housing, SCHEMA.isBasedOn, EX.Evidence_Audit) in graph
        assert (EX.Evidence_Audit, NIF.anchorOf, None) in graph

    def test_self_loop_is_dropped_not_converted(self):
        ttl_with_loop = RESOLUTION_TTL + (
            '\nex:Prop_Motion ibis:rebuts ex:Prop_Motion .\n')
        ttl, notes = enforce_genre_constraints(
            ttl_with_loop, DiscourseGenre.SINGLE_INSTITUTIONAL_RESOLUTION)
        graph = _graph(ttl)
        assert (EX.Prop_Motion, AIF.supports, EX.Prop_Motion) not in graph
        assert any("self" in note.lower() for note in notes)

    def test_invariant_i_holds_after_rewriting(self):
        ttl, _ = enforce_genre_constraints(
            RESOLUTION_TTL, DiscourseGenre.SINGLE_INSTITUTIONAL_RESOLUTION)
        report = verify_invariants(ttl)
        invariant_i = next(i for i in report["invariants"] if i["id"] == "I")
        assert invariant_i["passed"] is True, invariant_i

    def test_issuing_organization_asserts_every_position(self):
        """Removing officers must not leave the claims unattributed."""
        ttl, notes = enforce_genre_constraints(
            RESOLUTION_TTL, DiscourseGenre.SINGLE_INSTITUTIONAL_RESOLUTION)
        graph = _graph(ttl)
        for position in (EX.Prop_Labs, EX.Prop_Housing, EX.Prop_Motion):
            assert (EX.Org_Senate, IBIS.asserts, position) in graph
        assert any("organization asserts" in note.lower() for note in notes)


class TestStatementPostProcessing:
    def test_ghost_position_and_extra_speaker_disappear(self):
        ttl, notes = enforce_genre_constraints(
            STATEMENT_TTL, DiscourseGenre.SINGLE_POSITION_STATEMENT)
        graph = _graph(ttl)
        assert list(graph.triples((None, IBIS.rebuts, None))) == []
        assert EX.Pos_Ghost not in set(graph.subjects())
        assert EX.Person_Mayor in _types(graph, SCHEMA.Person)
        assert EX.Person_Critic not in _types(graph, SCHEMA.Person)
        assert any("grounded" in note.lower() for note in notes)

    def test_grounded_supporting_subclaim_survives(self):
        ttl, _ = enforce_genre_constraints(
            STATEMENT_TTL, DiscourseGenre.SINGLE_POSITION_STATEMENT)
        graph = _graph(ttl)
        assert (EX.Pos_SubClaim, RDF.type, IBIS.Position) in graph
        assert (EX.Pos_SubClaim, AIF.supports, EX.Pos_Mayor) in graph

    def test_invariant_i_holds_after_pruning(self):
        ttl, _ = enforce_genre_constraints(
            STATEMENT_TTL, DiscourseGenre.SINGLE_POSITION_STATEMENT)
        report = verify_invariants(ttl)
        invariant_i = next(i for i in report["invariants"] if i["id"] == "I")
        assert invariant_i["passed"] is True, invariant_i

    def test_dual_typed_root_issue_survives_statement_pruning(self):
        """A root Issue that also carries aif:I-node is not a synthetic Position."""
        ttl = """\
@prefix ex: <http://example.org/ontology/> .
@prefix ibis: <http://purl.org/ibis#> .
@prefix aif: <http://www.arg.tech/aif#> .
@prefix schema: <https://schema.org/> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .

ex:Issue_Root a ibis:Issue, aif:I-node ;
    rdfs:label "Transit funding question" .
ex:Pos_Claim a ibis:Position, aif:I-node ;
    rdfs:label "Fund the transit expansion" ;
    ibis:respondsTo ex:Issue_Root .
ex:Person_Speaker a schema:Person ;
    rdfs:label "Mayor" ;
    ibis:asserts ex:Pos_Claim .
"""
        out, _ = enforce_genre_constraints(
            ttl, DiscourseGenre.SINGLE_POSITION_STATEMENT)
        graph = _graph(out)
        assert (EX.Issue_Root, RDF.type, IBIS.Issue) in graph
        assert (EX.Pos_Claim, IBIS.respondsTo, EX.Issue_Root) in graph

    def test_lone_unanchored_position_survives_and_binds_to_root(self):
        """The only real position must not be pruned as a ghost for a
        missing edge; it is anchored to the Issue instead."""
        ttl, notes = enforce_genre_constraints(
            STATEMENT_UNANCHORED_TTL,
            DiscourseGenre.SINGLE_POSITION_STATEMENT)
        graph = _graph(ttl)
        assert (EX.Pos_Mayor, RDF.type, IBIS.Position) in graph
        assert (EX.Pos_Mayor, IBIS.respondsTo, EX.Issue_Transit) in graph
        report = verify_invariants(ttl)
        invariant_i = next(i for i in report["invariants"] if i["id"] == "I")
        assert invariant_i["passed"] is True, invariant_i


class TestDeliberationPostProcessing:
    def test_rebuttals_and_speakers_are_preserved(self):
        ttl, notes = enforce_genre_constraints(
            DELIBERATION_TTL, DiscourseGenre.MULTI_SPEAKER_DELIBERATION)
        graph = _graph(ttl)
        assert (EX.Pos_A, IBIS.rebuts, EX.Pos_B) in graph
        assert EX.Person_A in _types(graph, SCHEMA.Person)
        assert notes == []

    def test_endorsement_is_preserved(self):
        ttl, _ = enforce_genre_constraints(
            DELIBERATION_TTL, DiscourseGenre.MULTI_SPEAKER_DELIBERATION)
        graph = _graph(ttl)
        assert (EX.Person_C, IBIS.endorses, EX.Pos_A) in graph

    def test_explicit_endorsement_beats_a_contradictory_rebuttal(self):
        """A speaker who endorses a claim cannot also rebut it."""
        ttl, notes = enforce_genre_constraints(
            DELIBERATION_TTL + "\nex:Person_C ibis:rebuts ex:Pos_A .\n",
            DiscourseGenre.MULTI_SPEAKER_DELIBERATION)
        graph = _graph(ttl)
        assert (EX.Person_C, IBIS.endorses, EX.Pos_A) in graph
        assert (EX.Person_C, IBIS.rebuts, EX.Pos_A) not in graph
        assert any("contradicted" in note.lower() for note in notes)

    def test_unresponsive_position_binds_to_the_root_issue(self):
        """A sub-claim with no respondsTo is invisible to divergence; anchor it."""
        ttl, notes = enforce_genre_constraints(
            DELIBERATION_TTL + (
                "\nex:Pos_D a ibis:Position, aif:I-node ; "
                'rdfs:label "Extend library hours" ; '
                "aif:supports ex:Pos_C .\n"),
            DiscourseGenre.MULTI_SPEAKER_DELIBERATION)
        graph = _graph(ttl)
        assert (EX.Pos_D, IBIS.respondsTo, EX.Issue_Debate) in graph
        assert any("unresponsive" in note.lower() for note in notes)


ASSEMBLY_TTL = """\
@prefix ex: <http://example.org/ontology/> .
@prefix ibis: <http://purl.org/ibis#> .
@prefix aif: <http://www.arg.tech/aif#> .
@prefix schema: <https://schema.org/> .
@prefix prov: <http://www.w3.org/ns/prov#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .

ex:Issue_Meals a ibis:Issue ;
    rdfs:label "Fund free student meals" .
ex:PersonKostas a schema:Person ;
    rdfs:label "Kostas" .
ex:PosKostasMeals a ibis:Position, aif:I-node ;
    rdfs:label "Kostas free meals motion" ;
    ibis:respondsTo ex:Issue_Meals ;
    aif:claimText "We should fund free meals for every student." .
ex:PersonMaria a schema:Person ;
    rdfs:label "Maria" .
ex:PosMariaHousing a ibis:Position, aif:I-node ;
    rdfs:label "Maria housing subsidy motion" ;
    ibis:respondsTo ex:Issue_Meals ;
    aif:claimText "Housing subsidies matter more than meals." .
ex:PersonDimitris a schema:Person ;
    rdfs:label "Dimitris" .
ex:PosDimitrisBudget a ibis:Position, aif:I-node ;
    rdfs:label "Dimitris balanced budget motion" ;
    ibis:respondsTo ex:Issue_Meals ;
    aif:claimText "The budget can cover a smaller housing pilot." .
ex:PersonEleni a schema:Person ;
    rdfs:label "Eleni" .
ex:PosEleniTimeline a ibis:Position, aif:I-node ;
    rdfs:label "Eleni autumn timeline motion" ;
    ibis:respondsTo ex:Issue_Meals ;
    aif:claimText "The meals program should start in the autumn semester." .
"""

ASSEMBLY_CORPUS = """\
[Turn 1] Kostas: We should fund free meals for every student in the assembly
hall, because many students come to class hungry and cannot concentrate on
their studies.
[Turn 2] Maria: Housing subsidies matter more than meals, since rents near the
campus have risen sharply this year and several students sleep in their cars.
[Turn 3] Dimitris: I agree with Kostas that meals are urgent, but the budget
can also cover a smaller housing pilot this term after we review the cost data
carefully with the finance office.
[Turn 4] Eleni: The meals program should start in the autumn semester, and the
housing pilot can follow next year once the finance office publishes its report.
[Turn 5] Clerk: Let us vote so we can all leave, and thanks for staying late.
"""


class TestSpeakerBindingAndSpeechActs:
    def test_every_person_asserts_their_named_position(self):
        ttl, notes = enforce_genre_constraints(
            ASSEMBLY_TTL, DiscourseGenre.MULTI_SPEAKER_DELIBERATION,
            source_text=ASSEMBLY_CORPUS)
        graph = _graph(ttl)
        expected = {
            EX.PersonKostas: EX.PosKostasMeals,
            EX.PersonMaria: EX.PosMariaHousing,
            EX.PersonDimitris: EX.PosDimitrisBudget,
            EX.PersonEleni: EX.PosEleniTimeline,
        }
        for person, position in expected.items():
            assert (person, IBIS.asserts, position) in graph
        assert any("speaker" in note.lower() for note in notes)

    def test_isolated_person_is_not_attached_with_schema_about(self):
        graph = Graph()
        graph.parse(data="""\
@prefix ex: <http://example.org/ontology/> .
@prefix ibis: <http://purl.org/ibis#> .
@prefix schema: <https://schema.org/> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
ex:Issue a ibis:Issue ; rdfs:label "Root question" .
ex:Person_Nobody a schema:Person ; rdfs:label "Unmatched Speaker" .
""", format="turtle")
        notes = bind_isolated_nodes(graph)
        assert (EX.Issue, SCHEMA.about, EX.Person_Nobody) not in graph
        assert any("person" in note.lower() for note in notes)

    def test_speech_acts_restore_floor_time_for_active_turns(self):
        ttl, notes = enforce_genre_constraints(
            ASSEMBLY_TTL, DiscourseGenre.MULTI_SPEAKER_DELIBERATION,
            source_text=ASSEMBLY_CORPUS)
        graph = _graph(ttl)
        acts = sorted(_types(graph, EX.SpeechAct), key=str)
        assert acts == [EX.Turn_1, EX.Turn_2, EX.Turn_3, EX.Turn_4]
        for act in acts:
            assert (act, RDF.type, PROV.Activity) in graph
            assert list(graph.objects(act, SCHEMA.speaker))
            assert list(graph.objects(act, IBIS.asserts))
            duration = next(graph.objects(act, EX.durationSeconds))
            assert float(duration) > 0
        assert (EX.Turn_5, RDF.type, EX.SpeechAct) not in graph
        assert any("speech act" in note.lower() for note in notes)

    def test_procedural_equality_no_longer_falls_back(self):
        ttl, _ = enforce_genre_constraints(
            ASSEMBLY_TTL, DiscourseGenre.MULTI_SPEAKER_DELIBERATION,
            source_text=ASSEMBLY_CORPUS)
        from src.analytics.health_diagnostics import compute_procedural_equality
        result = compute_procedural_equality(_graph(ttl))
        assert result["total_turns"] == 4
        assert len(result["speaker_floor_times"]) == 4
        assert result["procedural_equality"] < 1.0

    def test_existing_turn_is_enriched_not_duplicated(self):
        ttl_with_turn = ASSEMBLY_TTL + (
            "\nex:Turn_1 a ex:SpeechAct, prov:Activity ;\n"
            "    schema:speaker ex:PersonKostas .\n")
        ttl, _ = enforce_genre_constraints(
            ttl_with_turn, DiscourseGenre.MULTI_SPEAKER_DELIBERATION,
            source_text=ASSEMBLY_CORPUS)
        graph = _graph(ttl)
        assert len(set(graph.subjects(RDF.type, EX.SpeechAct))) == 4
        assert list(graph.objects(EX.Turn_1, EX.durationSeconds))
        assert (EX.Turn_1, IBIS.asserts, EX.PosKostasMeals) in graph

    def test_speech_act_speaker_implies_the_person_assertion(self):
        ttl = """\
@prefix ex: <http://example.org/ontology/> .
@prefix ibis: <http://purl.org/ibis#> .
@prefix aif: <http://www.arg.tech/aif#> .
@prefix prov: <http://www.w3.org/ns/prov#> .
@prefix schema: <https://schema.org/> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .

ex:Issue a ibis:Issue ; rdfs:label "Budget question" .
ex:Pos a ibis:Position, aif:I-node ; rdfs:label "Fund the labs" ;
    ibis:respondsTo ex:Issue .
ex:Person_A a schema:Person ; rdfs:label "Rep Alex" .
ex:Turn_1 a ex:SpeechAct, prov:Activity ;
    schema:speaker ex:Person_A ;
    ibis:asserts ex:Pos .
"""
        out, notes = enforce_genre_constraints(
            ttl, DiscourseGenre.MULTI_SPEAKER_DELIBERATION)
        graph = _graph(out)
        assert (EX.Person_A, IBIS.asserts, EX.Pos) in graph
        assert any("speaker" in note.lower() for note in notes)


class TestEvidenceGrounding:
    def test_cited_evidence_survives(self):
        ttl, _ = enforce_genre_constraints(
            EVIDENCE_TTL, DiscourseGenre.MULTI_SPEAKER_DELIBERATION,
            source_text=EVIDENCE_SOURCE)
        graph = _graph(ttl)
        assert (EX.Ev_Cited, RDF.type, EX.Evidence) in graph
        assert (EX.Pos_Housing, SCHEMA.isBasedOn, EX.Ev_Cited) in graph

    def test_invented_and_unanchored_evidence_is_pruned(self):
        ttl, notes = enforce_genre_constraints(
            EVIDENCE_TTL, DiscourseGenre.MULTI_SPEAKER_DELIBERATION,
            source_text=EVIDENCE_SOURCE)
        graph = _graph(ttl)
        assert EX.Ev_Invented not in set(graph.subjects())
        assert EX.Ev_Shell not in set(graph.subjects())
        assert any("evidence" in note.lower() for note in notes)

    def test_without_source_text_evidence_is_left_alone(self):
        ttl, _ = enforce_genre_constraints(
            EVIDENCE_TTL, DiscourseGenre.MULTI_SPEAKER_DELIBERATION)
        graph = _graph(ttl)
        assert (EX.Ev_Invented, RDF.type, EX.Evidence) in graph


class TestEvidenceDirection:
    def test_position_supporting_evidence_is_inverted(self):
        ttl, notes = enforce_genre_constraints(
            INVERTED_EVIDENCE_TTL,
            DiscourseGenre.MULTI_SPEAKER_DELIBERATION)
        graph = _graph(ttl)
        assert (EX.Ev_Usage, AIF.supports, EX.Pos_Labs) in graph
        assert (EX.Pos_Labs, AIF.supports, EX.Ev_Usage) not in graph
        assert (EX.Pos_Labs, SCHEMA.isBasedOn, EX.Ev_Usage) in graph
        assert any("evidence" in note.lower() for note in notes)

    def test_correct_evidence_support_gains_is_based_on(self):
        ttl, notes = enforce_genre_constraints(
            CORRECT_EVIDENCE_TTL,
            DiscourseGenre.MULTI_SPEAKER_DELIBERATION)
        graph = _graph(ttl)
        assert (EX.Ev_Usage, AIF.supports, EX.Pos_Labs) in graph
        assert (EX.Pos_Labs, SCHEMA.isBasedOn, EX.Ev_Usage) in graph
        assert any("isBasedOn" in note for note in notes)

    def test_second_pass_changes_nothing(self):
        once, _ = enforce_genre_constraints(
            INVERTED_EVIDENCE_TTL,
            DiscourseGenre.MULTI_SPEAKER_DELIBERATION)
        twice, notes = enforce_genre_constraints(
            once, DiscourseGenre.MULTI_SPEAKER_DELIBERATION)
        assert set(_graph(once)) == set(_graph(twice))
        assert not any("isBasedOn" in note for note in notes)


class TestCollectiveAuthor:
    def test_unnamed_spokesperson_becomes_the_organization(self):
        ttl, notes = enforce_genre_constraints(
            COLLECTIVE_AUTHOR_TTL,
            DiscourseGenre.SINGLE_INSTITUTIONAL_RESOLUTION)
        graph = _graph(ttl)
        assert _types(graph, SCHEMA.Person) == set()
        organizations = _types(graph, SCHEMA.Organization)
        assert organizations == {EX.Person_EAAK_Spokesperson}
        org = next(iter(organizations))
        assert (org, IBIS.asserts, EX.Pos_PADA) in graph
        labels = [str(label) for label in graph.objects(org, RDFS.label)]
        assert labels == ["ΕΑΑΚ"]
        assert any("organization" in note.lower() for note in notes)

    def test_named_officer_is_demoted_not_promoted(self):
        named = COLLECTIVE_AUTHOR_TTL.replace(
            "ex:Person_EAAK_Spokesperson",
            "ex:Person_Giannis").replace(
            'rdfs:label "ΕΑΑΚ spokesperson"',
            'rdfs:label "Γιάννης Παπαδόπουλος"')
        ttl, _ = enforce_genre_constraints(
            named, DiscourseGenre.SINGLE_INSTITUTIONAL_RESOLUTION)
        graph = _graph(ttl)
        # A named individual is not a collective author, but stays visible as
        # a mentioned third party with no assertion edge.
        assert _types(graph, SCHEMA.Person) == {EX.Person_Giannis}
        assert list(graph.triples(
            (EX.Person_Giannis, IBIS.asserts, None))) == []
        assert _types(graph, SCHEMA.Organization) == set()

    def test_named_press_secretary_is_not_promoted(self):
        named = COLLECTIVE_AUTHOR_TTL.replace(
            "ex:Person_EAAK_Spokesperson",
            "ex:Person_Maria").replace(
            'rdfs:label "ΕΑΑΚ spokesperson"',
            'rdfs:label "Press Secretary Maria Papadopoulou"')
        ttl, _ = enforce_genre_constraints(
            named, DiscourseGenre.SINGLE_INSTITUTIONAL_RESOLUTION)
        graph = _graph(ttl)
        assert _types(graph, SCHEMA.Organization) == set()

    def test_press_release_spokesperson_is_an_organization(self):
        ttl, _ = enforce_genre_constraints(
            COLLECTIVE_AUTHOR_TTL,
            DiscourseGenre.SINGLE_POSITION_STATEMENT)
        graph = _graph(ttl)
        assert _types(graph, SCHEMA.Person) == set()
        assert _types(graph, SCHEMA.Organization) == {
            EX.Person_EAAK_Spokesperson}
        assert (EX.Person_EAAK_Spokesperson, IBIS.asserts,
                EX.Pos_PADA) in graph


class TestIsolatedBinding:
    def test_isolated_position_binds_to_root_issue(self):
        graph = Graph()
        graph.parse(data="""\
@prefix ex: <http://example.org/ontology/> .
@prefix ibis: <http://purl.org/ibis#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
ex:Issue a ibis:Issue ; rdfs:label "Root question" .
ex:Pos a ibis:Position ; rdfs:label "Lonely claim" .
""", format="turtle")
        notes = bind_isolated_nodes(graph)
        assert (EX.Pos, IBIS.respondsTo, EX.Issue) in graph
        assert any("bound" in note.lower() for note in notes)

    def test_no_root_issue_is_a_no_op(self):
        graph = Graph()
        graph.parse(data="""\
@prefix ex: <http://example.org/ontology/> .
@prefix ibis: <http://purl.org/ibis#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
ex:A a ibis:Position ; rdfs:label "First claim" .
ex:B a ibis:Position ; rdfs:label "Second claim" .
""", format="turtle")
        before = set(graph)
        notes = bind_isolated_nodes(graph)
        assert set(graph) == before
        assert any("no root" in note.lower() for note in notes)

    def test_isolated_organization_binds_with_schema_about(self):
        graph = Graph()
        graph.parse(data="""\
@prefix ex: <http://example.org/ontology/> .
@prefix ibis: <http://purl.org/ibis#> .
@prefix schema: <https://schema.org/> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
ex:Issue a ibis:Issue ; rdfs:label "Root question" .
ex:Org a schema:Organization ; rdfs:label "The Senate" .
""", format="turtle")
        bind_isolated_nodes(graph)
        assert (EX.Issue, SCHEMA.about, EX.Org) in graph


from talos_src.core.discourse_graph import builder as builder_module  # noqa: E402
import src.pipeline  # noqa: E402


def _install_pipeline(monkeypatch, ttl: str, captured: dict | None = None):
    captured = captured if captured is not None else {}

    def fake_run_pipeline(user_prompt, system_prompt, max_iterations, user_id):
        captured["system_prompt"] = system_prompt
        captured["user_prompt"] = user_prompt
        return ttl

    monkeypatch.setattr(src.pipeline, "run_pipeline", fake_run_pipeline)
    monkeypatch.setattr(builder_module, "build_embedded_graph_html",
                        lambda ttl: "<html/>")
    return captured


class TestBuilderWiring:
    def test_explicit_resolution_genre_uses_its_prompt_and_scrubs(self, monkeypatch):
        captured = _install_pipeline(monkeypatch, RESOLUTION_TTL)
        ttl, _html, note = builder_module.build_discourse_graph(
            "ΑΠΟΦΑΣΗ ΔΣ 142/2026\nΤο Διοικητικό Συμβούλιο εγκρίνει.",
            "genre-test-user", "genre-test-project",
            DiscourseGenre.SINGLE_INSTITUTIONAL_RESOLUTION)
        assert captured["system_prompt"] == SYSTEM_PROMPTS[
            DiscourseGenre.SINGLE_INSTITUTIONAL_RESOLUTION]
        graph = _graph(ttl)
        assert list(graph.triples((None, IBIS.rebuts, None))) == []
        assert "Post-processing" in note

    def test_missing_genre_is_detected_from_the_corpus(self, monkeypatch):
        captured = _install_pipeline(monkeypatch, RESOLUTION_TTL)
        ttl, _html, _note = builder_module.build_discourse_graph(
            "RESOLUTION 2026-17\nThe Board of Directors adopts the resolution.",
            "genre-test-user", "genre-test-project")
        assert captured["system_prompt"] == SYSTEM_PROMPTS[
            DiscourseGenre.SINGLE_INSTITUTIONAL_RESOLUTION]
        assert list(_graph(ttl).triples((None, IBIS.rebuts, None))) == []

    def test_deliberation_keeps_its_rebuttals(self, monkeypatch):
        captured = _install_pipeline(monkeypatch, DELIBERATION_TTL)
        ttl, _html, note = builder_module.build_discourse_graph(
            "Moderator: Should we fund the labs?\nRep Alex: Yes.\n"
            "Rep Maria: I disagree.",
            "genre-test-user", "genre-test-project")
        assert captured["system_prompt"] == SYSTEM_PROMPT
        assert (EX.Pos_A, IBIS.rebuts, EX.Pos_B) in _graph(ttl)
        # Deliberation now reifies its turns, but no repair rule may touch
        # the conflict itself.
        assert "rebuttal" not in note.lower()

    def test_builder_grounds_evidence_against_the_corpus(self, monkeypatch):
        """The corpus is what evidence must quote; invented audits go."""
        _install_pipeline(monkeypatch, EVIDENCE_TTL)
        ttl, _html, _note = builder_module.build_discourse_graph(
            EVIDENCE_SOURCE, "genre-test-user", "genre-test-project")
        graph = _graph(ttl)
        assert (EX.Ev_Cited, RDF.type, EX.Evidence) in graph
        assert EX.Ev_Invented not in set(graph.subjects())

    def test_canonical_fallback_is_not_genre_rewritten(self, monkeypatch):
        _install_pipeline(monkeypatch, "not turtle")
        ttl, _html, note = builder_module.build_discourse_graph(
            "RESOLUTION 2026-17\nThe Board adopts the resolution.",
            "genre-test-user", "genre-test-project")
        assert ttl == builder_module.CANONICAL_BUDGET_TTL
        assert "rebuts" in ttl
        assert "canonical benchmark" in note.lower()


from talos_src.core.discourse_graph.invariants import health_fields  # noqa: E402
from talos_src.core.discourse_graph.sparql import evaluate_presets  # noqa: E402


UNEQUAL_FLOOR_TTL = """\
@prefix ex: <http://example.org/ontology/> .
@prefix ibis: <http://purl.org/ibis#> .
@prefix schema: <https://schema.org/> .
@prefix prov: <http://www.w3.org/ns/prov#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .

ex:Issue a ibis:Issue ; rdfs:label "Floor time question" .
ex:Turn_A a ex:SpeechAct, prov:Activity ;
    schema:speaker ex:Speaker_A ; ex:durationSeconds "10"^^xsd:float .
ex:Turn_B a ex:SpeechAct, prov:Activity ;
    schema:speaker ex:Speaker_B ; ex:durationSeconds "90"^^xsd:float .
ex:Speaker_A a schema:Person ; rdfs:label "Speaker A" .
ex:Speaker_B a schema:Person ; rdfs:label "Speaker B" .
"""


class TestHealthRelaxation:
    def test_single_source_reports_numeric_one(self):
        for genre in (DiscourseGenre.SINGLE_INSTITUTIONAL_RESOLUTION,
                      DiscourseGenre.SINGLE_POSITION_STATEMENT):
            health = health_fields(UNEQUAL_FLOOR_TTL, genre=genre)
            assert health["procedural_equality"] == 1.0
            assert isinstance(health["procedural_equality"], float)

    def test_deliberation_still_computes_floor_time(self):
        health = health_fields(
            UNEQUAL_FLOOR_TTL, genre=DiscourseGenre.MULTI_SPEAKER_DELIBERATION)
        assert health["procedural_equality"] == pytest.approx(0.6)

    def test_single_source_does_not_log_the_missing_speech_act_warning(self, caplog):
        with caplog.at_level(logging.WARNING):
            health_fields(UNEQUAL_FLOOR_TTL,
                          genre=DiscourseGenre.SINGLE_POSITION_STATEMENT)
        assert "No ex:SpeechAct floor times found" not in caplog.text

    def test_batch_presets_thread_the_genre(self):
        report = evaluate_presets(
            UNEQUAL_FLOOR_TTL,
            genre=DiscourseGenre.SINGLE_INSTITUTIONAL_RESOLUTION)
        assert report["health"]["procedural_equality"] == 1.0

    def test_unknown_genre_does_not_raise(self):
        health = health_fields(UNEQUAL_FLOOR_TTL, genre="monologue")
        assert "error" not in health


class TestTriageEndpoint:
    def test_resolution_text_is_classified(self):
        from fastapi.testclient import TestClient

        import app as studio
        client = TestClient(studio.app)
        response = client.post("/api/triage", json={
            "text": "ΑΠΟΦΑΣΗ ΔΣ 142/2026\nΤο Διοικητικό Συμβούλιο εγκρίνει."})
        assert response.status_code == 200
        assert response.json() == {"ok": True, "genre": "resolution"}

    def test_debate_text_is_classified(self):
        from fastapi.testclient import TestClient

        import app as studio
        client = TestClient(studio.app)
        response = client.post("/api/triage", json={
            "text": "Moderator: Question?\nRep Alex: Yes.\nRep Maria: No."})
        assert response.json()["genre"] == "deliberation"

    def test_empty_text_is_rejected_without_a_400(self):
        from fastapi.testclient import TestClient

        import app as studio
        client = TestClient(studio.app)
        response = client.post("/api/triage", json={"text": "   "})
        assert response.status_code == 200
        assert response.json()["ok"] is False
        assert response.json()["error"]


class TestSynthesizeEndpointGenre:
    def test_detected_genre_is_reported_and_scrubbed(
            self, monkeypatch, wait_for_synthesis):
        from fastapi.testclient import TestClient

        import app as studio
        _install_pipeline(monkeypatch, RESOLUTION_TTL)
        client = TestClient(studio.app)
        response = client.post("/api/synthesize_graph", json={
            "text": "RESOLUTION 2026-17\nThe Board adopts the resolution.",
            "user_id": "genre-test-user", "project_id": "genre-test-project"})
        assert response.status_code == 202
        body = wait_for_synthesis(
            client, response.json()["job_id"], user_id="genre-test-user")
        assert body["ok"] is True
        assert body["genre"] == "resolution"
        assert not any(edge["type"] in ("ibis:rebuts", "aif:conflicts")
                       for edge in body["edges"])
        assert "Post-processing" in body["note"]

    def test_explicit_genre_overrides_detection(
            self, monkeypatch, wait_for_synthesis):
        from fastapi.testclient import TestClient

        import app as studio
        _install_pipeline(monkeypatch, DELIBERATION_TTL)
        client = TestClient(studio.app)
        response = client.post("/api/synthesize_graph", json={
            "text": "RESOLUTION 2026-17\n...",
            "user_id": "genre-test-user", "project_id": "genre-test-project",
            "genre": "deliberation"})
        assert response.status_code == 202
        body = wait_for_synthesis(
            client, response.json()["job_id"], user_id="genre-test-user")
        assert body["genre"] == "deliberation"
        assert any(edge["type"] == "ibis:rebuts" for edge in body["edges"])

    def test_pipeline_resolves_a_tool_capable_target(
            self, monkeypatch, wait_for_synthesis):
        """Synthesis sends tools, so _extract_ttl must request tool support."""
        from types import SimpleNamespace

        from fastapi.testclient import TestClient

        import app as studio
        import src.llm as src_llm

        resolved = []

        def fake_resolve(user_id="", requested_model="", provider="",
                         require_tools=False):
            resolved.append({
                "user_id": user_id,
                "requested_model": requested_model,
                "require_tools": require_tools,
            })
            return SimpleNamespace(
                profile="gemma",
                provider="deepseek",
                base_url="https://pangaia.ics.forth.gr/llm/gemma/v1",
                model="RedHatAI/gemma-4-26B-A4B-it-FP8-Dynamic",
                api_key="test-key",
                configured=True,
                key_label="LLM API key",
            )

        class FakeCompletions:
            def create(self, **kwargs):
                message = SimpleNamespace(content=RESOLUTION_TTL,
                                          tool_calls=None)
                return SimpleNamespace(
                    choices=[SimpleNamespace(message=message)])

        class FakeClient:
            chat = SimpleNamespace(completions=FakeCompletions())

        monkeypatch.setattr(src_llm, "resolve_llm_target", fake_resolve)
        monkeypatch.setattr(
            src_llm, "build_chat_client",
            lambda target, **kwargs: FakeClient())
        monkeypatch.setattr(builder_module, "build_embedded_graph_html",
                            lambda ttl: "<html/>")

        client = TestClient(studio.app)
        response = client.post("/api/synthesize_graph", json={
            "text": "RESOLUTION 2026-17\nThe Board adopts the resolution.",
            "user_id": "genre-test-user",
            "project_id": "genre-test-project",
        })
        assert response.status_code == 202
        body = wait_for_synthesis(
            client, response.json()["job_id"], user_id="genre-test-user")
        assert body["ok"] is True
        assert body["genre"] == "resolution"
        assert resolved
        assert all(call["require_tools"] is True for call in resolved)

    def test_invalid_genre_fails_before_the_pipeline_runs(self, monkeypatch):
        from fastapi.testclient import TestClient

        import app as studio

        def must_not_run(**kwargs):
            raise AssertionError("pipeline must not run for an invalid genre")

        monkeypatch.setattr(src.pipeline, "run_pipeline", must_not_run)
        client = TestClient(studio.app)
        response = client.post("/api/synthesize_graph", json={
            "text": "some text", "genre": "monologue"})
        assert response.status_code == 200
        assert response.json()["ok"] is False
        assert "genre" in response.json()["error"].lower()
