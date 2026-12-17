"""Regression checks for metadata partitioning and evidence predicate hygiene."""

from __future__ import annotations

import importlib.util
import sys
from collections import Counter
from pathlib import Path

from rdflib import Graph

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

from talos_src.core.discourse_graph.constraints import (  # noqa: E402
    enforce_genre_constraints,
)
from talos_src.core.discourse_graph.ontology import (  # noqa: E402
    EX,
    IBIS,
    SCHEMA,
    node_type,
)
from talos_src.core.discourse_graph.sparql import PRESET_QUERIES  # noqa: E402
from talos_src.core.discourse_graph.triage import DiscourseGenre  # noqa: E402
from talos_src.core.discourse_graph.visualizer import (  # noqa: E402
    ttl_to_graph_json,
)

_PREFIXES = """\
@prefix ex: <http://example.org/ontology/> .
@prefix ibis: <http://purl.org/ibis#> .
@prefix aif: <http://www.arg.tech/aif#> .
@prefix skos: <http://www.w3.org/2004/02/skos/core#> .
@prefix prov: <http://www.w3.org/ns/prov#> .
@prefix schema: <https://schema.org/> .
@prefix nif: <http://persistence.uni-leipzig.org/nlp2rdf/ontologies/nif-core#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
"""


def test_exact_node_types_partition_all_graph_nodes():
    ttl = _PREFIXES + """
ex:Issue a ibis:Issue, aif:I-node ; rdfs:label "Vision question" .
ex:Pos a ibis:Position, aif:I-node ; rdfs:label "A position claim" ;
    ibis:respondsTo ex:Issue ;
    schema:isBasedOn ex:Evidence_Report ;
    skos:related ex:Concept_One .
ex:Evidence_Report a ex:Evidence ; rdfs:label "Audit report" ;
    nif:anchorOf "the audit report" .
ex:Turn_1 a ex:SpeechAct, prov:Activity ; rdfs:label "Turn 1 Speech Act" ;
    ibis:asserts ex:Pos .
ex:Concept_One a skos:Concept ; rdfs:label "Topic One" .
ex:Policy a ex:PolicyInstrument ; rdfs:label "Policy Instrument" .
"""
    graph = Graph()
    graph.parse(data=ttl, format="turtle")
    assert node_type(graph, EX.Pos) == "ibis:Position"
    assert node_type(graph, EX.Evidence_Report) == "ex:Evidence"
    assert node_type(graph, EX.Turn_1) == "ex:SpeechAct"
    assert node_type(graph, EX.Concept_One) == "skos:Concept"
    assert node_type(graph, EX.Policy) == "ex:PolicyInstrument"

    payload = ttl_to_graph_json(ttl)
    counts = Counter(node["type"] for node in payload["nodes"])
    assert counts["ibis:Issue"] == 1
    assert counts["ibis:Position"] == 1
    assert counts["ex:Evidence"] == 1
    assert counts["ex:SpeechAct"] == 1
    assert counts["skos:Concept"] == 1
    assert counts["ex:PolicyInstrument"] == 1
    # Every node in the live payload is partitioned into exactly one badge.
    assert sum(counts.values()) == len(payload["nodes"])
    # Evidence is never merged into skos:Concept.
    assert counts.get("skos:Concept", 0) == 1
    is_based_on = [
        edge for edge in payload["edges"]
        if edge["type"] == "schema:isBasedOn"
    ]
    assert len(is_based_on) == 1
    assert (is_based_on[0]["source"], is_based_on[0]["target"]) == (
        str(EX.Pos), str(EX.Evidence_Report))


def test_invalid_schema_is_based_on_edges_are_removed():
    ttl = _PREFIXES + """
ex:Issue a ibis:Issue ; rdfs:label "Vision question" .
ex:Pos a ibis:Position ; rdfs:label "A position claim" ;
    ibis:respondsTo ex:Issue ;
    schema:isBasedOn ex:Evidence_Real ;
    schema:isBasedOn ex:Concept_Topic ;
    schema:isBasedOn ex:Turn_1 .
ex:Evidence_Real a ex:Evidence ; rdfs:label "Real evidence" .
ex:Concept_Topic a skos:Concept ; rdfs:label "A topic" .
ex:Turn_1 a ex:SpeechAct, prov:Activity ; rdfs:label "Turn 1 Speech Act" ;
    schema:isBasedOn ex:Evidence_Real .
"""
    out, notes = enforce_genre_constraints(
        ttl, DiscourseGenre.MULTI_SPEAKER_DELIBERATION)
    graph = Graph()
    graph.parse(data=out, format="turtle")
    remaining = set(graph.triples((None, SCHEMA.isBasedOn, None)))
    assert remaining == {
        (EX.Pos, SCHEMA.isBasedOn, EX.Evidence_Real)}
    assert any("schema:isBasedOn" in note for note in notes)


def test_jc_query_counts_distinct_evidence():
    query = PRESET_QUERIES["Claim Justification Score (Jc)"]
    assert "COUNT(DISTINCT ?ev)" in query
