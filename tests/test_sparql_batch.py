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


# ── fixtures ─────────────────────────────────────────────────────────────────
_TURTLE_PREFIX = """@prefix ex: <http://example.org/ontology/> .
@prefix ibis: <http://purl.org/ibis#> .
@prefix aif: <http://www.arg.tech/aif#> .
@prefix skos: <http://www.w3.org/2004/02/skos/core#> .
@prefix schema: <https://schema.org/> .
@prefix prov: <http://www.w3.org/ns/prov#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
"""

#: A complete deliberation: one issue, three speakers with one turn each, three
#: claims of which two rebut each other, one piece of evidence, two concepts.
DELIBERATION_TTL = _TURTLE_PREFIX + """
ex:Issue_Surplus a ibis:Issue ; rdfs:label "Surplus Budget Allocation" .

ex:Speaker_Alex a schema:Person ; rdfs:label "Representative Alex" .
ex:Speaker_Maria a schema:Person ; rdfs:label "Representative Maria" .
ex:Speaker_Tom a schema:Person ; rdfs:label "Representative Tom" .

ex:Claim_Labs a ibis:Position ; rdfs:label "Fund the labs" ;
    ex:justificationWeight "0.8"^^xsd:float ;
    ibis:respondsTo ex:Issue_Surplus ;
    ibis:rebuts ex:Claim_Housing ;
    schema:isBasedOn ex:Evidence_CostAudit .

ex:Evidence_CostAudit a ex:Evidence ; rdfs:label "Cost audit" ;
    ex:justificationWeight "0.7"^^xsd:float .

ex:Claim_Housing a ibis:Position ; rdfs:label "Housing subsidies" ;
    ex:justificationWeight "0.6"^^xsd:float ;
    ibis:respondsTo ex:Issue_Surplus ;
    ibis:rebuts ex:Claim_Labs .

ex:Claim_Transit a ibis:Position ; rdfs:label "Transit expansion" ;
    ex:justificationWeight "0.5"^^xsd:float ;
    ibis:respondsTo ex:Issue_Surplus .

ex:Speaker_Alex ibis:asserts ex:Claim_Labs .
ex:Speaker_Maria ibis:asserts ex:Claim_Housing .
ex:Speaker_Tom ibis:asserts ex:Claim_Transit .

ex:Turn_Maria a ex:SpeechAct ; schema:speaker ex:Speaker_Maria ;
    ex:durationSeconds "90"^^xsd:float .
ex:Turn_Alex a ex:SpeechAct ; schema:speaker ex:Speaker_Alex ;
    ex:durationSeconds "60"^^xsd:float .
ex:Turn_Tom a ex:SpeechAct ; schema:speaker ex:Speaker_Tom ;
    ex:durationSeconds "30"^^xsd:float .

ex:Concept_Housing a skos:Concept ; rdfs:label "Housing" ;
    skos:related ex:Concept_Labs, ex:Concept_Transit .
ex:Concept_Labs a skos:Concept ; rdfs:label "Labs" .
"""

#: One speaker, one claim carrying TWO weights and TWO rebuttals, plus a second
#: claim. Every per-claim aggregate over the raw join is doubled here.
FANOUT_TTL = _TURTLE_PREFIX + """
ex:S1 a schema:Person ; rdfs:label "Speaker One" ; ibis:asserts ex:C1, ex:C2 .
ex:C1 a ibis:Position ;
    ex:justificationWeight "0.4"^^xsd:float, "0.8"^^xsd:float ;
    ibis:rebuts ex:X1, ex:X2 .
ex:C2 a ibis:Position ; ex:justificationWeight "0.3"^^xsd:float .
ex:X1 a ibis:Position ; ibis:rebuts ex:X0 .
ex:X2 a ibis:Position ; ibis:rebuts ex:X0 .
ex:X0 a ibis:Position .
"""

#: One speaker with TWO labels and two turns. The label join doubles both the
#: turn count and the floor time if it is not collapsed to one row per turn.
MULTI_LABEL_TTL = _TURTLE_PREFIX + """
ex:S1 a schema:Person ; rdfs:label "Speaker One" ; rdfs:label "S. One" .
ex:T1 a ex:SpeechAct ; schema:speaker ex:S1 ; ex:durationSeconds "45"^^xsd:integer .
ex:T2 a ex:SpeechAct ; schema:speaker ex:S1 ; ex:durationSeconds "60"^^xsd:integer .
"""

#: A non-numeric weight and a non-numeric duration on an otherwise real graph.
NON_NUMERIC_TTL = _TURTLE_PREFIX + """
ex:S1 a schema:Person ; rdfs:label "Speaker One" ; ibis:asserts ex:C1 .
ex:C1 a ibis:Position ; rdfs:label "One" ; ex:justificationWeight "not-a-number" .
ex:T1 a ex:SpeechAct ; schema:speaker ex:S1 ; ex:durationSeconds "oops" .
"""

#: No claims, no turns, no concepts — the shape a failed extraction leaves.
BARE_TTL = _TURTLE_PREFIX + "\nex:Nothing a ibis:Issue .\n"

#: A speaker and nothing else. Every aggregate's row source is empty.
PERSON_ONLY_TTL = _TURTLE_PREFIX + '''
ex:S1 a schema:Person ; rdfs:label "Speaker One" .
'''


def _rows(preset: str, ttl: str) -> list:
    """Run one preset and return its rows as dicts, failing on an Error row.

    The engine reports failures as an ``Error`` + ``Phase`` row rather than
    raising, so a test that ignored that would read a crash as zero rows.
    """
    df = execute_query(ttl, PRESET_QUERIES[preset])
    assert "Error" not in df.columns, (
        f"{preset} errored on {ttl[:40]!r}: {df.iloc[0].to_dict()}")
    return df.fillna("").to_dict("records")


def _by_local(rows: list, column: str) -> dict:
    """Index rows by the local name of a URI-valued column."""
    return {str(row[column]).rsplit("/", 1)[-1]: row for row in rows}


DQI = "Discourse Quality Index (DQI)"


class TestDiscourseQualityIndex:
    def test_dqi_reports_justification_and_engagement_per_speaker(self):
        rows = _by_local(_rows(DQI, DELIBERATION_TTL), "speaker")
        assert set(rows) == {"Speaker_Alex", "Speaker_Maria", "Speaker_Tom"}

        alex = rows["Speaker_Alex"]
        assert int(alex["totalClaims"]) == 1
        assert float(alex["meanJustification"]) == pytest.approx(0.8)
        assert int(alex["rebuttalCount"]) == 1
        assert int(alex["rebuttingClaims"]) == 1
        assert float(alex["compositeDQI"]) == pytest.approx(0.9)

        tom = rows["Speaker_Tom"]
        assert int(tom["rebuttalCount"]) == 0
        assert int(tom["rebuttingClaims"]) == 0
        assert float(tom["compositeDQI"]) == pytest.approx(0.25)

    def test_dqi_does_not_multiply_a_claim_by_its_weights_and_rebuttals(self):
        rows = _rows(DQI, FANOUT_TTL)
        assert len(rows) == 1
        row = rows[0]
        assert int(row["totalClaims"]) == 2
        assert float(row["meanJustification"]) == pytest.approx(0.55)
        assert int(row["rebuttalCount"]) == 2
        assert int(row["rebuttingClaims"]) == 1
        assert float(row["compositeDQI"]) == pytest.approx(0.525)

    def test_dqi_stays_within_its_documented_range(self):
        for ttl in (DELIBERATION_TTL, FANOUT_TTL, MULTI_LABEL_TTL,
                    NON_NUMERIC_TTL, PERSON_ONLY_TTL):
            for row in _rows(DQI, ttl):
                assert 0.0 <= float(row["compositeDQI"]) <= 1.0

    def test_dqi_treats_a_non_numeric_weight_as_zero_without_dropping_the_claim(self):
        rows = _rows(DQI, NON_NUMERIC_TTL)
        assert len(rows) == 1
        assert int(rows[0]["totalClaims"]) == 1
        assert float(rows[0]["meanJustification"]) == pytest.approx(0.0)
        assert float(rows[0]["compositeDQI"]) == pytest.approx(0.0)

    def test_dqi_returns_no_rows_rather_than_raising_on_an_empty_graph(self):
        assert _rows(DQI, BARE_TTL) == []
        assert _rows(DQI, PERSON_ONLY_TTL) == []


JC = "Claim Justification Score (Jc)"


class TestClaimJustificationScore:
    def test_jc_uses_evidence_weights_when_a_claim_has_evidence(self):
        rows = _by_local(_rows(JC, DELIBERATION_TTL), "claim")
        labs = rows["Claim_Labs"]
        assert int(labs["evidenceCount"]) == 1
        assert float(labs["directWeight"]) == pytest.approx(0.8)
        assert float(labs["evidenceWeight"]) == pytest.approx(0.7)
        assert float(labs["rawJustification"]) == pytest.approx(0.7)
        assert float(labs["boundedJustificationScore"]) == pytest.approx(0.7)

    def test_jc_falls_back_to_the_claims_own_weight_without_evidence(self):
        rows = _by_local(_rows(JC, DELIBERATION_TTL), "claim")
        housing = rows["Claim_Housing"]
        assert int(housing["evidenceCount"]) == 0
        assert float(housing["evidenceWeight"]) == pytest.approx(0.0)
        assert float(housing["directWeight"]) == pytest.approx(0.6)
        assert float(housing["boundedJustificationScore"]) == pytest.approx(0.6)
        assert float(rows["Claim_Transit"]["boundedJustificationScore"]) == pytest.approx(0.5)

    def test_jc_bounds_an_over_justified_claim_at_one(self):
        ttl = _TURTLE_PREFIX + """
        ex:C1 a ibis:Position ; rdfs:label "One" ;
            ex:justificationWeight "0.9"^^xsd:float ;
            schema:isBasedOn ex:E1, ex:E2 .
        ex:E1 a ex:Evidence ; ex:justificationWeight "0.9"^^xsd:float .
        ex:E2 a ex:Evidence ; ex:justificationWeight "0.9"^^xsd:float .
        """
        row = _rows(JC, ttl)[0]
        assert float(row["rawJustification"]) == pytest.approx(1.8)
        assert float(row["boundedJustificationScore"]) == pytest.approx(1.0)

    def test_jc_returns_no_rows_rather_than_raising_on_an_empty_graph(self):
        assert _rows(JC, BARE_TTL) == []
        assert _rows(JC, PERSON_ONLY_TTL) == []

    def test_jc_degrades_a_non_numeric_weight_to_zero(self):
        row = _rows(JC, NON_NUMERIC_TTL)[0]
        assert float(row["directWeight"]) == pytest.approx(0.0)
        assert float(row["boundedJustificationScore"]) == pytest.approx(0.0)

    def test_jc_falls_back_when_evidence_carries_no_weight(self):
        """An unweighted evidence node is not evidence for scoring purposes.

        The evidence subquery joins on `ex:justificationWeight`, so a node
        without one contributes no row at all — the claim falls back to its
        own weight rather than to zero, which is the third branch of the
        policy the spec fixes.
        """
        ttl = _TURTLE_PREFIX + """
        ex:C1 a ibis:Position ; rdfs:label "One" ;
            ex:justificationWeight "0.4"^^xsd:float ;
            schema:isBasedOn ex:E1 .
        ex:E1 a ex:Evidence ; rdfs:label "An unweighted document" .
        """
        row = _rows(JC, ttl)[0]
        assert int(row["evidenceCount"]) == 0
        assert float(row["directWeight"]) == pytest.approx(0.4)
        assert float(row["boundedJustificationScore"]) == pytest.approx(0.4)

    def test_jc_counts_an_evidence_node_once_however_many_predicates_link_it(self):
        """One document linked two ways is one document's worth of support.

        `COUNT(DISTINCT ?evidence)` gets the count right on its own, but a
        `SUM` over the same join rows adds the node once per path to it.
        """
        ttl = _TURTLE_PREFIX + """
        ex:C1 a ibis:Position ; rdfs:label "One" ;
            ex:justificationWeight "0.2"^^xsd:float ;
            schema:isBasedOn ex:E1 ;
            schema:mentions ex:E1 .
        ex:E1 a ex:Evidence ; ex:justificationWeight "0.6"^^xsd:float .
        """
        row = _rows(JC, ttl)[0]
        assert int(row["evidenceCount"]) == 1
        assert float(row["evidenceWeight"]) == pytest.approx(0.6)
        assert float(row["boundedJustificationScore"]) == pytest.approx(0.6)


HUB = "Hub Centrality (W_hub)"


class TestHubCentrality:
    def test_hub_counts_neighbours_not_the_type_and_label_triples(self):
        rows = _by_local(_rows(HUB, DELIBERATION_TTL), "concept")
        assert float(rows["Concept_Housing"]["degreeCentrality"]) == 2.0
        assert float(rows["Concept_Labs"]["degreeCentrality"]) == 1.0

    def test_hub_counts_a_neighbour_once_however_many_predicates_link_it(self):
        """`skos:related ex:C2, ex:C2` is one triple; `skos:broader` adds a second."""
        ttl = _TURTLE_PREFIX + """
        ex:C1 a skos:Concept ; rdfs:label "One" ;
            skos:related ex:C2, ex:C2 ; skos:broader ex:C2 .
        ex:C2 a skos:Concept ; rdfs:label "Two" .
        """
        rows = _by_local(_rows(HUB, ttl), "concept")
        assert set(rows) == {"C1", "C2"}
        assert float(rows["C1"]["degreeCentrality"]) == 1.0
        assert float(rows["C2"]["degreeCentrality"]) == 1.0

    def test_hub_returns_no_rows_on_a_graph_without_concepts(self):
        for ttl in (BARE_TTL, PERSON_ONLY_TTL, NON_NUMERIC_TTL):
            assert _rows(HUB, ttl) == []
        assert _rows(HUB, DELIBERATION_TTL)

    def test_hub_does_not_count_a_literal_as_a_neighbour(self):
        """`skos:prefLabel` is a property of the concept, not a topic it orbits."""
        ttl = _TURTLE_PREFIX + """
        ex:C1 a skos:Concept ; rdfs:label "One" ;
            skos:prefLabel "Uno" ; skos:related ex:C2 .
        ex:C2 a skos:Concept ; rdfs:label "Two" .
        """
        rows = _by_local(_rows(HUB, ttl), "concept")
        assert set(rows) == {"C1", "C2"}
        assert float(rows["C1"]["degreeCentrality"]) == 1.0
        assert float(rows["C2"]["degreeCentrality"]) == 1.0

    def test_hub_emits_one_row_per_concept_however_many_labels_it_carries(self):
        """Counted on the raw frames: `_by_local` would hide the duplicates."""
        ttl = _TURTLE_PREFIX + """
        ex:C1 a skos:Concept ; rdfs:label "One", "Un" ; skos:related ex:C2 .
        ex:C2 a skos:Concept ; rdfs:label "Two" .
        """
        assert len(_rows(HUB, ttl)) == 2
        rows = _by_local(_rows(HUB, ttl), "concept")
        assert set(rows) == {"C1", "C2"}
        assert float(rows["C1"]["degreeCentrality"]) == 1.0
        assert rows["C1"]["conceptLabel"] in {"One", "Un"}


TI = "Procedural Floor Time Distribution (Ti)"


class TestProceduralFloorTime:
    def test_ti_sums_each_speakers_turn_seconds(self):
        rows = _by_local(_rows(TI, DELIBERATION_TTL), "speaker")
        assert set(rows) == {"Speaker_Alex", "Speaker_Maria", "Speaker_Tom"}
        assert float(rows["Speaker_Maria"]["totalFloorTimeSeconds"]) == pytest.approx(90.0)
        assert float(rows["Speaker_Alex"]["totalFloorTimeSeconds"]) == pytest.approx(60.0)
        assert float(rows["Speaker_Tom"]["totalFloorTimeSeconds"]) == pytest.approx(30.0)
        assert int(rows["Speaker_Maria"]["turnCount"]) == 1
        assert rows["Speaker_Maria"]["speakerName"] == "Representative Maria"

    def test_ti_does_not_multiply_turns_by_the_speakers_labels(self):
        rows = _rows(TI, MULTI_LABEL_TTL)
        assert len(rows) == 1
        assert float(rows[0]["totalFloorTimeSeconds"]) == pytest.approx(105.0)
        assert int(rows[0]["turnCount"]) == 2
        assert rows[0]["speakerName"] in {"Speaker One", "S. One"}

    def test_ti_counts_a_turn_with_an_unusable_duration_but_adds_no_time(self):
        rows = _rows(TI, NON_NUMERIC_TTL)
        assert len(rows) == 1
        assert float(rows[0]["totalFloorTimeSeconds"]) == pytest.approx(0.0)
        assert int(rows[0]["turnCount"]) == 1

    def test_ti_returns_no_rows_rather_than_raising_without_turns(self):
        assert _rows(TI, BARE_TTL) == []
        assert _rows(TI, PERSON_ONLY_TTL) == []


DND = "Node Divergence (D_nd)"


class TestNodeDivergence:
    def test_dnd_returns_each_directed_rebuttal_between_positions_on_an_issue(self):
        rows = _rows(DND, DELIBERATION_TTL)
        assert len(rows) == 2
        pairs = {(r["pos1Label"], r["pos2Label"]) for r in rows}
        assert pairs == {("Fund the labs", "Housing subsidies"),
                         ("Housing subsidies", "Fund the labs")}
        assert all(r["issueLabel"] == "Surplus Budget Allocation" for r in rows)

    def test_dnd_projects_no_column_it_never_binds(self):
        df = execute_query(DELIBERATION_TTL, PRESET_QUERIES[DND])
        assert list(df.columns) == ["issueLabel", "pos1Label", "pos2Label"]

    def test_dnd_returns_no_rows_on_a_graph_without_issues(self):
        assert _rows(DND, BARE_TTL) == []
        assert _rows(DND, PERSON_ONLY_TTL) == []


def _declared_prefixes(query: str) -> set:
    import re

    return {m.group(1).lower()
            for m in re.finditer(r"(?im)^\s*PREFIX\s+([A-Za-z][\w-]*)\s*:", query)}


def _used_prefixes(query: str) -> set:
    import re

    body = re.sub(r"(?im)^\s*PREFIX\s+[A-Za-z][\w-]*\s*:", "", query)
    return {m.group(1).lower()
            for m in re.finditer(r"(?<![\w:/#])([A-Za-z][\w-]*):(?![/])", body)}


class TestEveryPreset:
    """Properties that have to hold for all six at once, not one at a time."""

    ALL_FIXTURES = (DELIBERATION_TTL, FANOUT_TTL, MULTI_LABEL_TTL,
                    NON_NUMERIC_TTL, BARE_TTL, PERSON_ONLY_TTL)

    def test_every_preset_declares_every_prefix_it_uses(self):
        for name, query in PRESET_QUERIES.items():
            missing = _used_prefixes(query) - _declared_prefixes(query)
            assert not missing, f"{name} uses undeclared prefix(es): {sorted(missing)}"

    def test_no_preset_errors_on_any_fixture(self):
        for ttl in self.ALL_FIXTURES:
            for name in PRESET_QUERIES:
                df = execute_query(ttl, PRESET_QUERIES[name])
                assert "Error" not in df.columns, (
                    f"{name} errored: {df.iloc[0].to_dict()}")

    def test_every_preset_produces_rows_on_a_complete_deliberation(self):
        for name in PRESET_QUERIES:
            assert _rows(name, DELIBERATION_TTL), f"{name} returned no rows"

    def test_every_projected_column_is_bound_on_every_row(self):
        """No preset may project a column its own patterns cannot bind."""
        for name in PRESET_QUERIES:
            for row in _rows(name, DELIBERATION_TTL):
                blank = [column for column, value in row.items() if value == ""]
                assert not blank, f"{name} left {blank} blank on {row}"

    def test_the_benchmark_graph_scores_as_it_did_before_the_rewrite(self):
        """Behaviour preservation where the old queries were already correct.

        These are the values the pre-change DQI returned on
        ``CANONICAL_BUDGET_TTL``, recorded here before the rewrite: each is a
        per-speaker ``(meanJustification, compositeDQI)``. The new query adds
        ``rebuttingClaims`` and reports the means without decimal noise, but
        must not move a number the old query already computed.
        """
        from talos_src.core.discourse_graph.builder import CANONICAL_BUDGET_TTL

        rows = _by_local(_rows(DQI, CANONICAL_BUDGET_TTL), "speaker")
        before = {
            "Speaker_Maria": (0.9499999999999999555910790150, 0.975),
            "Speaker_Alex": (0.8199999999999999511501869165, 0.9099999999999999),
        }
        assert set(rows) == set(before)
        for speaker, (mean, composite) in before.items():
            assert float(rows[speaker]["meanJustification"]) == pytest.approx(mean)
            assert float(rows[speaker]["compositeDQI"]) == pytest.approx(composite)
            assert int(rows[speaker]["rebuttalCount"]) == 1

        # Ti is unchanged in behaviour on this graph: the benchmark reifies no
        # turns, so there is no floor time to report and there never was.
        assert _rows(TI, CANONICAL_BUDGET_TTL) == []


from talos_src.core.discourse_graph import health_fields  # noqa: E402


class TestHealthFields:
    def test_procedural_equality_is_computed_rather_than_a_placeholder(self):
        health = health_fields(DELIBERATION_TTL)
        assert health["procedural_equality"] == pytest.approx(0.778)

    def test_procedural_equality_passes_through_the_documented_default(self):
        """No speech acts is a defined 1.0, not a missing value."""
        assert health_fields(BARE_TTL)["procedural_equality"] == pytest.approx(1.0)

    def test_health_fields_keeps_its_panel_contract(self):
        health = health_fields(DELIBERATION_TTL)
        assert set(health) == {
            "connectivity_ratio", "fragmentation_index", "siloed_components",
            "procedural_equality", "is_healthy", "health_verdict",
        }
        assert health["health_verdict"] == "siloed"
        assert health["is_healthy"] is False

    def test_health_fields_reports_a_diagnostics_outage_instead_of_raising(self):
        assert "error" in health_fields("this is not turtle at all")

    def test_procedural_equality_prefers_a_parsed_graph_over_the_string(self):
        """The batch path parses once; health must consume that graph, not re-parse.

        The TTL here is deliberately unusable, so a `0.778` proves the number
        came from the graph argument rather than from re-reading the string.
        """
        import rdflib

        from talos_src.core.discourse_graph.invariants import _procedural_equality
        from src.analytics.health_diagnostics import compute_procedural_equality

        graph = rdflib.Graph()
        graph.parse(data=DELIBERATION_TTL, format="turtle")
        assert _procedural_equality("not turtle", graph,
                                    compute_procedural_equality) == pytest.approx(0.778)


from talos_src.core.discourse_graph import evaluate_presets  # noqa: E402


class TestEvaluatePresets:
    def test_every_preset_is_reported_under_its_full_name(self):
        report = evaluate_presets(DELIBERATION_TTL)
        assert set(report["results"]) == set(PRESET_QUERIES)
        for name, result in report["results"].items():
            assert result["ok"] is True, f"{name}: {result}"
            assert result["columns"]
            assert result["rows"], f"{name} returned no rows"

    def test_a_successful_report_is_marked_ok(self):
        assert evaluate_presets(DELIBERATION_TTL)["ok"] is True

    def test_no_rows_is_a_finding_and_not_a_failure(self):
        """Spec §5: 'returned no rows' and 'failed to run' must stay distinct.

        The benchmark-preset R returns one row even on an empty document, so
        the per-preset flags — not the call-level `ok` — are what carry this.
        """
        report = evaluate_presets(BARE_TTL)
        assert report["results"][DQI]["rows"] == []
        assert report["results"][DQI]["ok"] is True  # the query ran fine
        assert "error" not in report["results"][DQI]

    def test_an_unparseable_document_fails_the_whole_call(self):
        """Spec §5: no `results` — there are no per-preset outcomes to report."""
        report = evaluate_presets("this is not turtle")
        assert report["ok"] is False
        assert report["phase"] == "parse"
        assert report["error"]
        assert "results" not in report

    def test_the_benchmark_fallback_graph_is_labelled(self):
        from talos_src.core.discourse_graph.builder import CANONICAL_BUDGET_TTL

        assert evaluate_presets(CANONICAL_BUDGET_TTL)["is_fallback"] is True
        assert evaluate_presets(DELIBERATION_TTL)["is_fallback"] is False

    def test_the_report_carries_the_health_panel(self):
        report = evaluate_presets(DELIBERATION_TTL)
        assert report["health"]["procedural_equality"] == pytest.approx(0.778)
        assert report["health"]["health_verdict"] == "siloed"

    def test_one_failing_preset_does_not_take_the_others_with_it(self):
        """A preset whose query is broken reports that and nothing else does."""
        import talos_src.core.discourse_graph.sparql as sparql

        broken = dict(PRESET_QUERIES)
        broken["Hub Centrality (W_hub)"] = "SELECT ?x WHERE { ?x a ?y "
        original = sparql.PRESET_QUERIES
        sparql.PRESET_QUERIES = broken
        try:
            report = evaluate_presets(DELIBERATION_TTL)
        finally:
            sparql.PRESET_QUERIES = original

        assert report["results"]["Hub Centrality (W_hub)"]["ok"] is False
        assert report["results"]["Hub Centrality (W_hub)"]["phase"] == "query"
        assert report["results"][DQI]["ok"] is True
        assert report["results"][DQI]["rows"]


class TestBatchEndpoint:
    def test_the_route_returns_every_preset_and_the_health_panel(self):
        from fastapi.testclient import TestClient

        import app as studio

        client = TestClient(studio.app)
        response = client.post("/api/sparql/batch",
                               json={"ttl": DELIBERATION_TTL,
                                     "user_id": "researcher_alpha",
                                     "project_id": "assembly_deliberation"})
        assert response.status_code == 200
        body = response.json()
        assert body["ok"] is True
        assert body["is_fallback"] is False
        assert set(body["results"]) == set(PRESET_QUERIES)
        assert body["results"][DQI]["rows"]
        assert body["health"]["procedural_equality"] == pytest.approx(0.778)

    def test_a_missing_ttl_is_rejected_without_a_400(self):
        """This router reports failures as ok:False at 200, never as an HTTP error."""
        from fastapi.testclient import TestClient

        import app as studio

        client = TestClient(studio.app)
        for payload in ({}, {"ttl": ""}, {"ttl": "   "}, {"ttl": 42}):
            response = client.post("/api/sparql/batch", json=payload)
            assert response.status_code == 200
            assert response.json()["ok"] is False
            assert response.json()["error"]

    def test_the_batch_route_does_not_shadow_the_single_query_route(self):
        from fastapi.testclient import TestClient

        import app as studio

        client = TestClient(studio.app)
        response = client.post("/api/sparql",
                               json={"ttl": DELIBERATION_TTL,
                                     "query": PRESET_QUERIES[DQI]})
        assert response.status_code == 200
        assert response.json()["ok"] is True


class TestDocumentationMatchesTheQueries:
    """The dictionary is the only place a reader learns what a metric means."""

    def _doc(self) -> str:
        return (PROJECT_ROOT / "docs" / "EXPLAINABILITY_GRAPH.md").read_text()

    def test_the_batch_endpoint_is_documented_as_the_route_to_the_ui(self):
        doc = self._doc()
        assert "/api/sparql/batch" in doc

    def test_jc_documents_its_fallback_rather_than_a_zero(self):
        doc = self._doc()
        jc = doc.split("### `Jc` — Claim Justification Score")[1].split("### ")[0]
        assert "directWeight" in jc
        assert "evidenceWeight" in jc
        assert "Jc = 0.0" not in jc

    def test_jc_is_no_longer_described_as_a_term_in_dqi(self):
        """DQI reads the claim's own weight, not the weight of its evidence.

        Matched against whitespace-collapsed prose: the phrase this pins sits
        across a line wrap in the document, so a raw substring search finds
        nothing whether or not the claim is still there.
        """
        jc = self._doc().split("### `Jc` — Claim Justification Score")[1].split("### ")[0]
        assert "usable as a term in" not in " ".join(jc.split())

    def test_the_dqi_formula_matches_the_query(self):
        doc = self._doc()
        dqi = doc.split("### `DQI` — Discourse Quality Index")[1].split("### ")[0]
        assert "rebuttingClaims" in dqi
        assert "Σ Jc" not in dqi

    def test_hub_centrality_documents_its_distinct_neighbours(self):
        doc = self._doc()
        hub = doc.split("### `W_hub` — Hub Centrality")[1].split("### ")[0]
        assert "rdf:type" in hub and "rdfs:label" in hub
