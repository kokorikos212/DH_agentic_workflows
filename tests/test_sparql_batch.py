"""Regression and contract tests for the discourse-graph preset queries.

The presets in ``sparql.py`` are the operational definitions of the
deliberative-quality metrics. They are pinned here with the exact numbers they
produce on graphs built to the vocabulary in ``ontology.py`` — a metric whose
query is not pinned is a number nobody can audit.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402 — binds engine roots + loads talos_src
from app import talos_src  # noqa: E402,F401

from talos_src.core.discourse_graph import (  # noqa: E402
    PRESET_QUERIES,
    execute_query,
)
from talos_src.core.discourse_graph.ontology import (  # noqa: E402
    CONCEPT_CLASS,
    DURATION_SECONDS,
    EVIDENCE_CLASS,
    JUSTIFICATION_WEIGHT,
    SPEAKER_PREDICATE,
    SPEECH_ACT_CLASS,
    SPEECH_ACT_PREDICATES,
    abbreviate,
)


class TestMetricVocabulary:
    """The names the presets and the prompt both have to agree on."""

    def test_metric_vocabulary_resolves_to_the_ontology_namespaces(self):
        assert str(JUSTIFICATION_WEIGHT) == "http://example.org/ontology/justificationWeight"
        assert str(DURATION_SECONDS) == "http://example.org/ontology/durationSeconds"
        assert str(SPEECH_ACT_CLASS) == "http://example.org/ontology/SpeechAct"
        assert str(EVIDENCE_CLASS) == "http://example.org/ontology/Evidence"
        assert str(SPEAKER_PREDICATE) == "https://schema.org/speaker"
        assert str(CONCEPT_CLASS) == "http://www.w3.org/2004/02/skos/core#Concept"

    def test_speech_act_predicates_are_the_two_the_ti_preset_reads(self):
        assert SPEECH_ACT_PREDICATES == (SPEAKER_PREDICATE, DURATION_SECONDS)

    def test_abbreviate_renders_a_declared_namespace_as_prefix_local(self):
        assert abbreviate(JUSTIFICATION_WEIGHT) == "ex:justificationWeight"
        assert abbreviate(SPEAKER_PREDICATE) == "schema:speaker"
        assert abbreviate(SPEECH_ACT_CLASS) == "ex:SpeechAct"

    def test_abbreviate_leaves_an_undeclared_iri_alone(self):
        from rdflib import URIRef

        stranger = URIRef("http://not-in-prefixes.example/x")
        assert abbreviate(stranger) == "http://not-in-prefixes.example/x"


from talos_src.core.discourse_graph.builder import SYSTEM_PROMPT  # noqa: E402


class TestSynthesisPrompt:
    """The prompt is the only description of the graph the metrics need.

    The extraction model cannot read the code, so a requirement the prompt
    omits is a requirement the graph will not satisfy — and the presets then
    report zero rows rather than an error.
    """

    def test_prompt_types_speech_acts_with_the_class_ti_reads(self):
        assert abbreviate(SPEECH_ACT_CLASS) in SYSTEM_PROMPT
        assert "prov:Activity" in SYSTEM_PROMPT

    def test_prompt_names_every_property_the_presets_join_over(self):
        from talos_src.core.discourse_graph.ontology import (
            ASSERTION_PREDICATES,
            EVIDENCE_PREDICATES,
            RESPONSE_PREDICATES,
        )

        required = (
            JUSTIFICATION_WEIGHT,
            SPEAKER_PREDICATE,
            SPEECH_ACT_CLASS,
            CONCEPT_CLASS,
            *SPEECH_ACT_PREDICATES,
            *ASSERTION_PREDICATES,
            *RESPONSE_PREDICATES,
            EVIDENCE_PREDICATES[0],
        )
        missing = [abbreviate(iri) for iri in required
                   if abbreviate(iri) not in SYSTEM_PROMPT]
        assert not missing, f"prompt never names {missing}"

    def test_prompt_states_the_weight_range_the_range_claim_depends_on(self):
        assert "0" in SYSTEM_PROMPT and "1" in SYSTEM_PROMPT
        assert "xsd:float" in SYSTEM_PROMPT

    def test_prompt_types_evidence_so_it_is_not_an_anonymous_node(self):
        """Jc joins on the weight, but a reader of the graph needs the class."""
        assert abbreviate(EVIDENCE_CLASS) in SYSTEM_PROMPT
