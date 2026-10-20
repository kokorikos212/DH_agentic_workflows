"""Three-stage pipeline cover: triage -> extraction -> repair.

No model is called. Triage sees real text, "extraction" is a deliberately
dirty Turtle document, and repair runs deterministically, so an inverted
evidence edge, a phantom audit or a false intra-document rebuttal cannot
survive a refactor unnoticed.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402 — binds engine roots + loads talos_src
from app import talos_src  # noqa: E402,F401

from rdflib import Graph, RDF  # noqa: E402

from talos_src.core.discourse_graph.constraints import (  # noqa: E402
    enforce_genre_constraints,
)
from talos_src.core.discourse_graph.ontology import (  # noqa: E402
    AIF,
    DURATION_SECONDS,
    EX,
    IBIS,
    PROV,
    SCHEMA,
    SPEAKER_PREDICATE,
)
from talos_src.core.discourse_graph.triage import (  # noqa: E402
    DiscourseGenre,
    detect_discourse_genre,
)


def _graph(ttl: str) -> Graph:
    graph = Graph()
    graph.parse(data=ttl, format="turtle")
    return graph


def _types(graph: Graph, cls) -> set:
    return set(graph.subjects(RDF.type, cls))


RESOLUTION_TEXT = """\
Απόφαση ΔΣ 142/2026
Το Διοικητικό Συμβούλιο ενέκρινε την πρόταση.
Η έκθεση ελέγχου: the audit found gaps.
"""

#: What stage 2 returned: one collective body, one officer, an inverted
#: evidence edge, a false intra-document rebuttal and a phantom audit.
RESOLUTION_EXTRACTION = """\
@prefix ex: <http://example.org/ontology/> .
@prefix ibis: <http://purl.org/ibis#> .
@prefix aif: <http://www.arg.tech/aif#> .
@prefix schema: <https://schema.org/> .
@prefix nif: <http://persistence.uni-leipzig.org/nlp2rdf/ontologies/nif-core#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .

ex:Issue_Security a ibis:Issue ; rdfs:label "Campus security question" .
ex:Pos_Guard a ibis:Position, aif:I-node ;
    rdfs:label "Hire campus guards" ;
    ibis:respondsTo ex:Issue_Security ;
    aif:supports ex:Ev_Audit ;
    ibis:rebuts ex:Pos_Budget .
ex:Pos_Budget a ibis:Position, aif:I-node ;
    rdfs:label "Reallocate the budget" ;
    ibis:respondsTo ex:Issue_Security .
ex:Ev_Audit a ex:Evidence ; rdfs:label "Security audit finding" ;
    nif:anchorOf "the audit found gaps" .
ex:Ev_Phantom a ex:Evidence ; rdfs:label "Invented survey" .
ex:Org_Senate a schema:Organization ; rdfs:label "The Senate" .
ex:Person_President a schema:Person ; rdfs:label "University President" ;
    ibis:asserts ex:Pos_Guard .
"""

#: A resolution about an incident: the student is the patient, the officer a
#: third party, and only the Senate is the authoring body.
THIRD_PARTY_TEXT = """\
Απόφαση ΔΣ 88/2026
Το Διοικητικό Συμβούλιο καταδικάζει την επίθεση σε βάρος φοιτητή.
"""

#: What stage 2 returned: both third parties were mistaken for authors because
#: they are grammatical subjects of the incident, not of the resolution.
THIRD_PARTY_EXTRACTION = """\
@prefix ex: <http://example.org/ontology/> .
@prefix ibis: <http://purl.org/ibis#> .
@prefix aif: <http://www.arg.tech/aif#> .
@prefix schema: <https://schema.org/> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .

ex:Issue_Attack a ibis:Issue ; rdfs:label "Attack outside the faculty" .
ex:Pos_Condemn a ibis:Position, aif:I-node ;
    rdfs:label "Condemn the attack" ;
    ibis:respondsTo ex:Issue_Attack .
ex:Pos_Protect a ibis:Position, aif:I-node ;
    rdfs:label "Protect the student" ;
    ibis:respondsTo ex:Issue_Attack .
ex:Org_Senate a schema:Organization ; rdfs:label "The Senate" .
ex:Person_Student a schema:Person ; rdfs:label "Γιάννης" ;
    ibis:asserts ex:Pos_Condemn .
ex:Person_Officer a schema:Person ; rdfs:label "Security officer" ;
    ibis:asserts ex:Pos_Protect .
"""

DELIBERATION_TEXT = """\
Maria: I support extending the library hours.
Nikos: I disagree because the cost is too high.
"""

DELIBERATION_EXTRACTION = """\
@prefix ex: <http://example.org/ontology/> .
@prefix ibis: <http://purl.org/ibis#> .
@prefix aif: <http://www.arg.tech/aif#> .
@prefix schema: <https://schema.org/> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .

ex:Issue_Hours a ibis:Issue ; rdfs:label "Library hours question" .
ex:Pos_Maria a ibis:Position, aif:I-node ;
    rdfs:label "Extend the library hours" ;
    ibis:respondsTo ex:Issue_Hours .
ex:Pos_Nikos a ibis:Position, aif:I-node ;
    rdfs:label "Keep the current hours" ;
    ibis:respondsTo ex:Issue_Hours ;
    ibis:rebuts ex:Pos_Maria .
ex:Person_Maria a schema:Person ; rdfs:label "Maria" .
ex:Person_Nikos a schema:Person ; rdfs:label "Nikos" .
"""

INVERTED_EVIDENCE_TTL = """\
@prefix ex: <http://example.org/ontology/> .
@prefix ibis: <http://purl.org/ibis#> .
@prefix aif: <http://www.arg.tech/aif#> .
@prefix schema: <https://schema.org/> .

ex:Issue a ibis:Issue .
ex:Pos a ibis:Position ; ibis:respondsTo ex:Issue ;
    aif:supports ex:Ev .
ex:Ev a ex:Evidence .
"""


@pytest.mark.parametrize("header", [
    "Απόφαση ΔΣ 142/2026",
    "Καταγγελία κατά της διοίκησης",
    "Ανακοίνωση του Συλλόγου",
])
def test_collective_headers_route_to_resolution(header):
    assert detect_discourse_genre(
        f"{header}\nΤο κείμενο συνεχίζει.") is (
            DiscourseGenre.SINGLE_INSTITUTIONAL_RESOLUTION)


def test_dialogue_routes_to_deliberation():
    assert detect_discourse_genre(DELIBERATION_TEXT) is (
        DiscourseGenre.MULTI_SPEAKER_DELIBERATION)


def test_repair_stage_inverts_evidence_direction():
    from talos_src.core.discourse_graph.repair import sanitize_graph

    graph = _graph(INVERTED_EVIDENCE_TTL)
    sanitize_graph(graph, DiscourseGenre.MULTI_SPEAKER_DELIBERATION)
    assert (EX.Ev, AIF.supports, EX.Pos) in graph
    assert (EX.Pos, AIF.supports, EX.Ev) not in graph
    assert (EX.Pos, SCHEMA.isBasedOn, EX.Ev) in graph


def test_resolution_emits_one_organization_without_rebuttals():
    genre = detect_discourse_genre(RESOLUTION_TEXT)
    assert genre is DiscourseGenre.SINGLE_INSTITUTIONAL_RESOLUTION
    ttl, _notes = enforce_genre_constraints(
        RESOLUTION_EXTRACTION, genre, source_text=RESOLUTION_TEXT)
    graph = _graph(ttl)

    organizations = _types(graph, SCHEMA.Organization)
    assert organizations == {EX.Org_Senate}
    # The officer is demoted to a mentioned entity, not deleted, but never
    # authors a Position.
    assert _types(graph, SCHEMA.Person) == {EX.Person_President}
    assert list(graph.triples((EX.Person_President, IBIS.asserts, None))) == []
    assert (EX.Issue_Security, SCHEMA.about, EX.Person_President) in graph
    assert (EX.Org_Senate, IBIS.asserts, EX.Pos_Guard) in graph
    assert (EX.Org_Senate, IBIS.asserts, EX.Pos_Budget) in graph

    assert list(graph.triples((None, IBIS.rebuts, None))) == []
    assert list(graph.triples((None, AIF.conflicts, None))) == []

    # The evidence edge now points at the claim it grounds.
    assert (EX.Ev_Audit, AIF.supports, EX.Pos_Guard) in graph
    assert (EX.Pos_Guard, AIF.supports, EX.Ev_Audit) not in graph
    assert (EX.Pos_Guard, SCHEMA.isBasedOn, EX.Ev_Audit) in graph
    # The phantom audit lost its only reason to exist.
    assert EX.Ev_Phantom not in set(graph.subjects())


def test_resolution_reroutes_person_assertions_to_the_organization():
    """Third parties mentioned in the incident never become the author.

    The extraction bound both the student (patient) and the officer (third
    party) to Positions with ``ibis:asserts``. In resolution mode only the
    issuing Organization may assert a claim; the persons survive as
    contextual entities linked from the Issue with ``schema:about``.
    """
    genre = detect_discourse_genre(THIRD_PARTY_TEXT)
    assert genre is DiscourseGenre.SINGLE_INSTITUTIONAL_RESOLUTION
    ttl, notes = enforce_genre_constraints(
        THIRD_PARTY_EXTRACTION, genre, source_text=THIRD_PARTY_TEXT)
    graph = _graph(ttl)

    positions = {EX.Pos_Condemn, EX.Pos_Protect}
    assert positions == set(graph.subjects(RDF.type, IBIS.Position))
    # Target (i): every Position is asserted by the Organization.
    for position in positions:
        assert set(graph.subjects(IBIS.asserts, position)) == {
            EX.Org_Senate}, position
    # Target (ii): no assertion edge has a Person at its origin.
    assert set(graph.subjects(IBIS.asserts)) == {EX.Org_Senate}
    assert list(graph.triples((EX.Person_Student, IBIS.asserts, None))) == []
    assert list(graph.triples((EX.Person_Officer, IBIS.asserts, None))) == []

    # Demotion, not deletion: the patient and the officer stay in the graph.
    assert _types(graph, SCHEMA.Person) == {
        EX.Person_Student, EX.Person_Officer}
    assert (EX.Issue_Attack, SCHEMA.about, EX.Person_Student) in graph
    assert (EX.Issue_Attack, SCHEMA.about, EX.Person_Officer) in graph
    assert any("demoted" in note.lower() for note in notes)


def test_dialogue_keeps_speakers_speech_acts_and_conflicts():
    genre = detect_discourse_genre(DELIBERATION_TEXT)
    assert genre is DiscourseGenre.MULTI_SPEAKER_DELIBERATION
    ttl, _notes = enforce_genre_constraints(
        DELIBERATION_EXTRACTION, genre, source_text=DELIBERATION_TEXT)
    graph = _graph(ttl)

    assert _types(graph, SCHEMA.Person) == {
        EX.Person_Maria, EX.Person_Nikos}
    assert (EX.Pos_Nikos, IBIS.rebuts, EX.Pos_Maria) in graph

    for turn, person in ((EX.Turn_1, EX.Person_Maria),
                         (EX.Turn_2, EX.Person_Nikos)):
        assert (turn, RDF.type, EX.SpeechAct) in graph
        assert (turn, RDF.type, PROV.Activity) in graph
        assert (turn, SPEAKER_PREDICATE, person) in graph
        assert list(graph.objects(turn, DURATION_SECONDS))
