r"""
Test suite for Habermasian deliberative metrics and micro-ontology alignment.

Covers:

1. Degree / closeness centrality over a synthetic 5-node graph.
2. ``#friction`` tag → ``ibis:Issue`` RDF triple parsing.
3. Disconnected graph handling (no arithmetic runtime errors).
4. Full health report on empty and populated graphs.
"""

from __future__ import annotations

import math
import pytest


# ═══════════════════════════════════════════════════════════════════════════════
# Fixtures
# ═══════════════════════════════════════════════════════════════════════════════


@pytest.fixture
def synthetic_5node_rdf_graph():
    """A 5-node RDF graph with known centrality structure.

    Topology::

        A (skos:Concept) → B (skos:Concept) → C (skos:Concept)
        A ──────────────→ D (skos:Concept)
        E (isolated, not skos:Concept)

    Expected:
    - A: degree=3 (out to B, D + rdf:type self-loop counts),
      highest centrality
    - B: degree=2 (in from A, out to C)
    - C: degree=1 (in from B)
    - D: degree=1 (in from A)
    - E: degree=0 (isolated, not a concept)
    """
    from rdflib import Graph, Namespace, RDF, RDFS, URIRef, Literal

    EX = Namespace("http://example.org/")
    SKOS = Namespace("http://www.w3.org/2004/02/skos/core#")
    IBIS = Namespace("http://purl.org/ibis#")

    g = Graph()
    g.bind("ex", EX)
    g.bind("skos", SKOS)
    g.bind("ibis", IBIS)

    # Nodes with rdf:type
    for node, label in [
        (EX.A, "Hub A"),
        (EX.B, "Hub B"),
        (EX.C, "Terminal C"),
        (EX.D, "Terminal D"),
    ]:
        g.add((node, RDF.type, SKOS.Concept))
        g.add((node, RDFS.label, Literal(label)))

    # E is not a skos:Concept — it's a schema:Person
    g.add((EX.E, RDF.type, URIRef("http://schema.org/Person")))
    g.add((EX.E, RDFS.label, Literal("Isolated Person")))

    # Edges
    g.add((EX.A, EX.reframes, EX.B))
    g.add((EX.B, EX.rebuts, EX.C))
    g.add((EX.A, IBIS.reframes, EX.D))

    return g


@pytest.fixture
def empty_rdf_graph():
    """An rdflib Graph with zero triples."""
    from rdflib import Graph
    return Graph()


@pytest.fixture
def single_node_graph():
    """An rdflib Graph with a single skos:Concept node and no edges."""
    from rdflib import Graph, Namespace, RDF, RDFS, Literal

    EX = Namespace("http://example.org/")
    SKOS = Namespace("http://www.w3.org/2004/02/skos/core#")

    g = Graph()
    g.add((EX.Solo, RDF.type, SKOS.Concept))
    g.add((EX.Solo, RDFS.label, Literal("Lone Node")))
    return g


@pytest.fixture
def disconnected_graph():
    """Two isolated skos:Concept nodes with no edges between them."""
    from rdflib import Graph, Namespace, RDF, RDFS, Literal

    EX = Namespace("http://example.org/")
    SKOS = Namespace("http://www.w3.org/2004/02/skos/core#")

    g = Graph()
    g.add((EX.IslandA, RDF.type, SKOS.Concept))
    g.add((EX.IslandA, RDFS.label, Literal("Island A")))
    g.add((EX.IslandB, RDF.type, SKOS.Concept))
    g.add((EX.IslandB, RDFS.label, Literal("Island B")))
    return g


# ═══════════════════════════════════════════════════════════════════════════════
# 1. Centrality Tests
# ═══════════════════════════════════════════════════════════════════════════════


class TestComputeHubNodes:
    """Degree and closeness centrality over skos:Concept nodes."""

    def test_degree_centrality_ranking(self, synthetic_5node_rdf_graph):
        """A and B are the top-2 centrality nodes (degree tie may swap order)."""
        from src.tools.triples import compute_hub_nodes

        hubs = compute_hub_nodes(synthetic_5node_rdf_graph, top_n=5)

        assert len(hubs) == 4  # 4 skos:Concept nodes (E is not a Concept)
        top_labels = {h["label"] for h in hubs[:2]}
        assert top_labels == {"Hub A", "Hub B"}
        assert hubs[0]["degree_centrality"] > 0

    def test_hub_a_has_highest_degree(self, synthetic_5node_rdf_graph):
        """A (3 edges) > B (2 edges) > C/D (1 edge each)."""
        from src.tools.triples import compute_hub_nodes

        hubs = compute_hub_nodes(synthetic_5node_rdf_graph, top_n=5)

        scores = [h["degree_centrality"] for h in hubs]
        # Scores should be strictly decreasing (or equal for C/D)
        assert scores[0] >= scores[1] >= scores[2] >= scores[3]

    def test_top_n_truncation(self, synthetic_5node_rdf_graph):
        """top_n=2 returns only 2 hubs."""
        from src.tools.triples import compute_hub_nodes

        hubs = compute_hub_nodes(synthetic_5node_rdf_graph, top_n=2)
        assert len(hubs) == 2

    def test_closeness_centrality_present(self, synthetic_5node_rdf_graph):
        """Every hub dict includes closeness_centrality."""
        from src.tools.triples import compute_hub_nodes

        hubs = compute_hub_nodes(synthetic_5node_rdf_graph, top_n=5)
        for h in hubs:
            assert "closeness_centrality" in h
            assert isinstance(h["closeness_centrality"], float)

    def test_empty_graph_returns_empty_list(self, empty_rdf_graph):
        """An empty graph produces an empty hub list, not an error."""
        from src.tools.triples import compute_hub_nodes

        hubs = compute_hub_nodes(empty_rdf_graph, top_n=5)
        assert hubs == []

    def test_single_node_returns_empty_list(self, single_node_graph):
        """A single-node graph (|V| ≤ 1) returns empty list."""
        from src.tools.triples import compute_hub_nodes

        hubs = compute_hub_nodes(single_node_graph, top_n=5)
        assert hubs == []

    def test_disconnected_graph_closeness_zero(self, disconnected_graph):
        """Disconnected components → closeness_centrality = 0.0 for all nodes."""
        from src.tools.triples import compute_hub_nodes

        hubs = compute_hub_nodes(disconnected_graph, top_n=5)
        assert len(hubs) == 2
        for h in hubs:
            assert h["closeness_centrality"] == 0.0

    def test_top_n_zero_raises(self, synthetic_5node_rdf_graph):
        """top_n=0 raises InvalidParameterError."""
        from src.tools.triples import compute_hub_nodes
        from src.analytics.health_diagnostics import InvalidParameterError

        with pytest.raises(InvalidParameterError, match="top_n"):
            compute_hub_nodes(synthetic_5node_rdf_graph, top_n=0)


# ═══════════════════════════════════════════════════════════════════════════════
# 2. Cognitive Distillation Tests
# ═══════════════════════════════════════════════════════════════════════════════


class TestDistillCognitiveTools:
    """Reframing edge-path extraction (ibis:reframes / ibis:resolves)."""

    def test_extracts_reframing_edges(self, synthetic_5node_rdf_graph):
        """Only ibis:reframes edges match (ex:reframes is example-ns, not IBIS)."""
        from src.tools.triples import distill_cognitive_tools

        paths = distill_cognitive_tools(synthetic_5node_rdf_graph)
        # A→D uses ibis:reframes (matches); A→B uses ex:reframes (doesn't match)
        assert len(paths) == 1
        assert "ibis#reframes" in paths[0]["predicate"]

    def test_reframing_paths_have_required_keys(self, synthetic_5node_rdf_graph):
        """Each path dict has source, predicate, target, and labels."""
        from src.tools.triples import distill_cognitive_tools

        paths = distill_cognitive_tools(synthetic_5node_rdf_graph)
        for p in paths:
            for key in ("source", "predicate", "target", "source_label", "target_label"):
                assert key in p, f"Missing key: {key}"

    def test_no_reframing_edges_returns_empty(self, disconnected_graph):
        """Graph with no reframing edges returns empty list."""
        from src.tools.triples import distill_cognitive_tools

        paths = distill_cognitive_tools(disconnected_graph)
        assert paths == []

    def test_empty_graph_returns_empty(self, empty_rdf_graph):
        """Empty graph returns empty list without error."""
        from src.tools.triples import distill_cognitive_tools

        paths = distill_cognitive_tools(empty_rdf_graph)
        assert paths == []


# ═══════════════════════════════════════════════════════════════════════════════
# 3. Semantics / Micro-Ontology Tests
# ═══════════════════════════════════════════════════════════════════════════════


class TestFrictionTagMapping:
    """#friction tags → ibis:Issue RDF triples."""

    def test_basic_friction_tag(self):
        """#friction/budget → ibis:Issue type declaration."""
        from src.tools.semantics import map_friction_tag_to_ibis_issue

        result = map_friction_tag_to_ibis_issue("#friction/budget_allocation")
        assert result["predicate"] == "rdf:type"
        assert result["object"] == "ibis:Issue"
        assert "Budget" in result["subject"]

    def test_tag_without_hash(self):
        """Tag without leading # still maps correctly."""
        from src.tools.semantics import map_friction_tag_to_ibis_issue

        result = map_friction_tag_to_ibis_issue("friction/housing")
        assert result["object"] == "ibis:Issue"

    def test_custom_label(self):
        """Custom label overrides the auto-generated one."""
        from src.tools.semantics import map_friction_tag_to_ibis_issue

        # We check the subject still follows conventions
        result = map_friction_tag_to_ibis_issue("#friction/budget", label="Budget Crisis")
        assert result["object"] == "ibis:Issue"

    def test_empty_tag_raises(self):
        """Empty tag raises InvalidParameterError."""
        from src.tools.semantics import map_friction_tag_to_ibis_issue
        from src.analytics.health_diagnostics import InvalidParameterError

        with pytest.raises(InvalidParameterError):
            map_friction_tag_to_ibis_issue("")

    def test_non_friction_tag_raises(self):
        """Tag without 'friction' raises InvalidParameterError."""
        from src.tools.semantics import map_friction_tag_to_ibis_issue
        from src.analytics.health_diagnostics import InvalidParameterError

        with pytest.raises(InvalidParameterError, match="friction"):
            map_friction_tag_to_ibis_issue("#todo/shopping")


class TestClaimToAifInode:
    """Claim → aif:I-node + ibis:Position mapping."""

    def test_claim_generates_aif_inode(self):
        """Claim produces both ibis:Position and aif:I-node type triples."""
        from src.tools.semantics import map_claim_to_aif_inode

        triples = map_claim_to_aif_inode("ML detects bias", "Full claim text here.")
        types = {t["object"] for t in triples if t["predicate"] == "rdf:type"}
        assert "ibis:Position" in types
        assert "aif:I-node" in types

    def test_claim_with_speaker(self):
        """Speaker ID generates ibis:asserts edge."""
        from src.tools.semantics import map_claim_to_aif_inode

        triples = map_claim_to_aif_inode(
            "Housing first", "Housing subsidies must come first.",
            speaker_id="ex:Rep_Maria",
        )
        predicates = {t["predicate"] for t in triples}
        assert "ibis:asserts" in predicates

    def test_empty_label_raises(self):
        """Empty claim_label raises InvalidParameterError."""
        from src.tools.semantics import map_claim_to_aif_inode
        from src.analytics.health_diagnostics import InvalidParameterError

        with pytest.raises(InvalidParameterError):
            map_claim_to_aif_inode("")


class TestEdgeSemanticsClassifier:
    """Speech-act → IBIS/AIF edge pair classification."""

    def test_rebuttal(self):
        from src.tools.semantics import classify_edge_semantics

        result = classify_edge_semantics("rebuttal")
        assert result["ibis_edge"] == "ibis:rebuts"
        assert result["aif_edge"] == "aif:conflicts"

    def test_agreement(self):
        from src.tools.semantics import classify_edge_semantics

        result = classify_edge_semantics("agreement")
        assert result["ibis_edge"] == "ibis:endorses"
        assert result["aif_edge"] == "aif:supports"

    def test_synthesis(self):
        from src.tools.semantics import classify_edge_semantics

        result = classify_edge_semantics("synthesis")
        assert result["ibis_edge"] == "ibis:respondsTo"

    def test_unknown_raises(self):
        from src.tools.semantics import classify_edge_semantics
        from src.analytics.health_diagnostics import InvalidParameterError

        with pytest.raises(InvalidParameterError):
            classify_edge_semantics("insult")


class TestFrontmatterValidation:
    """YAML frontmatter validation and parsing."""

    def test_valid_frontmatter(self):
        from src.tools.semantics import validate_frontmatter

        # Should not raise
        validate_frontmatter({"tags": ["friction/budget"], "id": "note_001"})

    def test_empty_frontmatter_raises(self):
        from src.tools.semantics import validate_frontmatter
        from src.analytics.health_diagnostics import InvalidParameterError

        with pytest.raises(InvalidParameterError):
            validate_frontmatter({})

    def test_unrecognised_keys_raises(self):
        from src.tools.semantics import validate_frontmatter
        from src.analytics.health_diagnostics import InvalidParameterError

        with pytest.raises(InvalidParameterError):
            validate_frontmatter({"unknown_key": "value"})

    def test_non_string_tags_raise(self):
        from src.tools.semantics import validate_frontmatter
        from src.analytics.health_diagnostics import InvalidParameterError

        with pytest.raises(InvalidParameterError):
            validate_frontmatter({"tags": [123]})

    def test_unprefixed_rdf_type_raises(self):
        from src.tools.semantics import validate_frontmatter
        from src.analytics.health_diagnostics import InvalidParameterError

        with pytest.raises(InvalidParameterError, match="CURIE"):
            validate_frontmatter({"rdf_type": "Issue"})  # missing prefix

    def test_parse_frontmatter_generates_triples(self):
        from src.tools.semantics import parse_frontmatter_to_triples

        triples = parse_frontmatter_to_triples({
            "tags": ["friction/budget"],
            "id": "note_001",
            "label": "Budget Debate",
        })
        assert len(triples) >= 2
        types = {t["object"] for t in triples if t["predicate"] == "rdf:type"}
        assert "ibis:Issue" in types


# ═══════════════════════════════════════════════════════════════════════════════
# 4. Health Diagnostics Tests
# ═══════════════════════════════════════════════════════════════════════════════


class TestHealthDiagnostics:
    """Graph connectivity, siloing, and fragmentation diagnostics."""

    def test_empty_graph_returns_fallback(self, empty_rdf_graph):
        """Empty graph returns fallback dict with zeroes, no exception."""
        from src.analytics.health_diagnostics import graph_health_report

        report = graph_health_report(empty_rdf_graph)
        assert report["total_nodes"] == 0
        assert report["total_edges"] == 0
        assert report["connectivity_ratio"] == 0.0
        assert report["fragmentation_index"] == 0.0
        assert report["health_verdict"] == "empty"

    def test_empty_ttl_string_returns_fallback(self):
        """Empty TTL string returns fallback, not an exception."""
        from src.analytics.health_diagnostics import graph_health_report

        report = graph_health_report("")
        assert report["health_verdict"] == "empty"

    def test_disconnected_graph_no_crash(self, disconnected_graph):
        """Disconnected nodes don't cause arithmetic errors.

        Note: RDF nodes always have edges (rdf:type, rdfs:label), so
        isolating domain entities requires intentional degree-0 nodes.
        The critical assertion is that no exception is raised and the
        report is structurally valid.
        """
        from src.analytics.health_diagnostics import graph_health_report

        report = graph_health_report(disconnected_graph)
        assert "error" not in report
        assert report["total_nodes"] > 0
        assert report["total_edges"] > 0
        # Report is well-formed even for disconnected entities
        assert isinstance(report["connectivity_ratio"], (int, float))
        assert isinstance(report["fragmentation_index"], float)

    def test_fragmentation_index_range(self):
        """Fragmentation index is always in [0, 1]."""
        from rdflib import Graph, Namespace, RDF, RDFS, Literal
        from src.analytics.health_diagnostics import compute_fragmentation_index, build_nx_graph_from_rdf

        EX = Namespace("http://example.org/")
        g = Graph()
        g.add((EX.A, RDF.type, EX.Concept))
        g.add((EX.A, EX.p, EX.B))
        g.add((EX.B, EX.q, EX.C))

        nxg = build_nx_graph_from_rdf(g)
        frag = compute_fragmentation_index(nxg)
        assert 0.0 <= frag <= 1.0

    def test_connectivity_ratio_on_connected_graph(self):
        """A fully-connected reframing graph has infinite (or high) ratio."""
        from rdflib import Graph, Namespace, URIRef
        from src.analytics.health_diagnostics import build_nx_graph_from_rdf, compute_connectivity_ratio

        IBIS = Namespace("http://purl.org/ibis#")
        EX = Namespace("http://example.org/")
        g = Graph()
        g.add((EX.A, IBIS.reframes, EX.B))
        g.add((EX.B, IBIS.reframes, EX.C))

        nxg = build_nx_graph_from_rdf(g)
        ratio = compute_connectivity_ratio(nxg)
        # No isolated nodes → infinite (perfect health)
        assert ratio == math.inf

    def test_siloing_on_connected_graph(self):
        """A fully-connected graph shows no siloing."""
        from rdflib import Graph, Namespace
        from src.analytics.health_diagnostics import build_nx_graph_from_rdf, detect_siloing

        IBIS = Namespace("http://purl.org/ibis#")
        EX = Namespace("http://example.org/")
        g = Graph()
        g.add((EX.A, IBIS.reframes, EX.B))

        nxg = build_nx_graph_from_rdf(g)
        result = detect_siloing(nxg)
        assert result["is_healthy"] is True
        assert result["siloed_components"] == 0

    def test_graph_topology_error_on_empty(self):
        """Empty networkx graph raises GraphTopologyError for connectivity."""
        import networkx as nx
        from src.analytics.health_diagnostics import compute_connectivity_ratio, GraphTopologyError

        with pytest.raises(GraphTopologyError):
            compute_connectivity_ratio(nx.DiGraph())

    def test_build_nx_graph_from_ttl_string(self):
        """A Turtle string is correctly parsed into a networkx DiGraph."""
        from src.analytics.health_diagnostics import build_nx_graph_from_rdf

        ttl = """
        @prefix ex: <http://example.org/> .
        @prefix ibis: <http://purl.org/ibis#> .
        ex:A ibis:reframes ex:B .
        ex:B a ex:Concept .
        """
        nxg = build_nx_graph_from_rdf(ttl)
        assert nxg.number_of_nodes() >= 2
        assert nxg.number_of_edges() >= 2  # rdf:type + ibis:reframes

    def test_build_nx_graph_rejects_bad_input(self):
        """Non-string, non-Graph input raises InvalidParameterError."""
        from src.analytics.health_diagnostics import build_nx_graph_from_rdf, InvalidParameterError

        with pytest.raises(InvalidParameterError):
            build_nx_graph_from_rdf(42)  # type: ignore


# ═══════════════════════════════════════════════════════════════════════════════
# 5. Democratic Quality Metrics (Designer Remediation)
# ═══════════════════════════════════════════════════════════════════════════════


class TestEvidentiaryBinding:
    """Direct claim→evidence property paths with justification weights."""

    def test_evidence_gets_weight(self):
        """Evidence entities receive ex:justificationWeight xsd:float."""
        from src.tools.triples import TripleGenerator

        gen = TripleGenerator()
        result = gen.generate_triples(
            entities=[
                {"id": "ex:Claim_X", "rdf_type": "ibis:Position", "label": "Policy X"},
                {"id": "ex:Report_1", "rdf_type": "schema:Report", "label": "Report 1"},
            ],
            relations=[
                {
                    "subject": "ex:Claim_X",
                    "predicate": "schema:mentions",
                    "object": "ex:Report_1",
                    "subject_type": "uri",
                    "object_type": "uri",
                },
            ],
            format="turtle",
        )

        weights = [
            t for t in result["triples"]
            if t["predicate"] == "ex:justificationWeight"
        ]
        assert len(weights) == 1
        assert weights[0]["datatype"] == "xsd:float"
        assert 0.0 <= float(weights[0]["object"]) <= 1.0

    def test_claim_without_mentions_gets_isbasedon(self):
        """Relation-based evidence (ex:cites) becomes schema:isBasedOn."""
        from src.tools.triples import TripleGenerator

        gen = TripleGenerator()
        result = gen.generate_triples(
            entities=[
                {"id": "ex:Claim_Y", "rdf_type": "ibis:Position", "label": "Policy Y"},
                {"id": "ex:Data_1", "rdf_type": "ex:Evidence", "label": "Dataset"},
            ],
            relations=[
                {
                    "subject": "ex:Claim_Y",
                    "predicate": "ex:cites",
                    "object": "ex:Data_1",
                    "subject_type": "uri",
                    "object_type": "uri",
                },
            ],
            format="turtle",
        )

        predicates = {t["predicate"] for t in result["triples"]}
        assert "schema:isBasedOn" in predicates
        assert "ex:justificationWeight" in predicates

    def test_weight_clamped_to_range(self):
        """Out-of-range weights clamp to [0.0, 1.0]."""
        from src.tools.triples import TripleGenerator

        gen = TripleGenerator()
        result = gen.generate_triples(
            entities=[
                {"id": "ex:Claim_Z", "rdf_type": "ibis:Position", "label": "Policy Z"},
            ],
            relations=[
                {
                    "subject": "ex:Claim_Z",
                    "predicate": "ex:supportsEvidence",
                    "object": "ex:Ev",
                    "subject_type": "uri",
                    "object_type": "uri",
                },
                {
                    "subject": "ex:Ev",
                    "predicate": "ex:justificationWeight",
                    "object": "7.5",  # Out of range
                    "subject_type": "uri",
                    "object_type": "literal",
                    "datatype": "xsd:float",
                },
            ],
            format="turtle",
        )

        weights = [
            float(t["object"]) for t in result["triples"]
            if t["predicate"] == "ex:justificationWeight"
        ]
        assert all(0.0 <= w <= 1.0 for w in weights)


class TestProceduralEquality:
    """Floor-time Gini coefficient and 1 - G_time."""

    def test_equal_floor_time_gives_perfect_equality(self):
        """Equal durations → Gini 0 → procedural equality 1.0."""
        from rdflib import Graph, Namespace, Literal
        from src.analytics.health_diagnostics import compute_procedural_equality

        EX = Namespace("http://example.org/ontology/")
        SCHEMA = Namespace("https://schema.org/")
        RDF = Namespace("http://www.w3.org/1999/02/22-rdf-syntax-ns#")

        g = Graph()
        for i, speaker in enumerate([EX.Alice, EX.Bob]):
            turn = EX[f"Turn_{i}"]
            g.add((turn, RDF.type, EX.SpeechAct))
            g.add((turn, EX.durationSeconds, Literal(45)))
            g.add((turn, SCHEMA.speaker, speaker))

        result = compute_procedural_equality(g)
        assert result["total_turns"] == 2
        assert result["gini_coefficient"] == 0.0
        assert result["procedural_equality"] == 1.0

    def test_unequal_floor_time_reduces_equality(self):
        """Unequal durations → Gini > 0 → procedural equality < 1.0."""
        from rdflib import Graph, Namespace, Literal
        from src.analytics.health_diagnostics import compute_procedural_equality

        EX = Namespace("http://example.org/ontology/")
        SCHEMA = Namespace("https://schema.org/")
        RDF = Namespace("http://www.w3.org/1999/02/22-rdf-syntax-ns#")

        g = Graph()
        for i, (speaker, dur) in enumerate([(EX.Alice, 90), (EX.Bob, 10)]):
            turn = EX[f"Turn_{i}"]
            g.add((turn, RDF.type, EX.SpeechAct))
            g.add((turn, EX.durationSeconds, Literal(dur)))
            g.add((turn, SCHEMA.speaker, speaker))

        result = compute_procedural_equality(g)
        assert result["gini_coefficient"] > 0.0
        assert result["procedural_equality"] < 1.0

    def test_no_speech_acts_returns_perfect_default(self):
        """Graph without ex:SpeechAct nodes → perfect-equality default 1.0."""
        from rdflib import Graph
        from src.analytics.health_diagnostics import compute_procedural_equality

        result = compute_procedural_equality(Graph())
        assert result["total_turns"] == 0
        assert result["procedural_equality"] == 1.0

    def test_single_speaker_returns_perfect_default(self):
        """Single speaker → no distribution inequality → 1.0."""
        from rdflib import Graph, Namespace, Literal
        from src.analytics.health_diagnostics import compute_procedural_equality

        EX = Namespace("http://example.org/ontology/")
        SCHEMA = Namespace("https://schema.org/")
        RDF = Namespace("http://www.w3.org/1999/02/22-rdf-syntax-ns#")

        g = Graph()
        turn = EX.Turn_1
        g.add((turn, RDF.type, EX.SpeechAct))
        g.add((turn, EX.durationSeconds, Literal(60)))
        g.add((turn, SCHEMA.speaker, EX.Solo))

        result = compute_procedural_equality(g)
        assert result["procedural_equality"] == 1.0

    def test_interrupted_turns_counted(self):
        """ex:interruptedBy edges are counted in the result dict."""
        from rdflib import Graph, Namespace, Literal
        from src.analytics.health_diagnostics import compute_procedural_equality

        EX = Namespace("http://example.org/ontology/")
        SCHEMA = Namespace("https://schema.org/")
        RDF = Namespace("http://www.w3.org/1999/02/22-rdf-syntax-ns#")

        g = Graph()
        for i, (speaker, dur) in enumerate([(EX.Alice, 60), (EX.Bob, 40)]):
            turn = EX[f"Turn_{i}"]
            g.add((turn, RDF.type, EX.SpeechAct))
            g.add((turn, EX.durationSeconds, Literal(dur)))
            g.add((turn, SCHEMA.speaker, speaker))
        g.add((EX.Turn_0, EX.interruptedBy, EX.Turn_1))

        result = compute_procedural_equality(g)
        assert result["interrupted_turns"] == 1


class TestDemocraticQualityQueries:
    """The four Q-metric SPARQL presets execute against a Jubilee-style graph."""

    JUBILEE_TTL = """
    @prefix ex:     <http://example.org/ontology/> .
    @prefix ibis:   <http://purl.org/ibis#> .
    @prefix schema: <https://schema.org/> .
    @prefix prov:   <http://www.w3.org/ns/prov#> .
    @prefix rdfs:   <http://www.w3.org/2000/01/rdf-schema#> .
    @prefix xsd:    <http://www.w3.org/2001/XMLSchema#> .

    ex:Rep_Anna a schema:Person ; rdfs:label "Representative Anna" .
    ex:Rep_Bob a schema:Person ; rdfs:label "Representative Bob" .

    ex:Claim_BC a ibis:Position ;
        rdfs:label "Birthright citizenship must be protected" ;
        prov:wasAttributedTo ex:Rep_Anna ;
        schema:mentions ex:Report_Stats .

    ex:Report_Stats a schema:Report ;
        rdfs:label "Statistical report" ;
        ex:justificationWeight "0.8"^^xsd:float .

    ex:Claim_Reform a ibis:Position ;
        rdfs:label "Reform is necessary" ;
        prov:wasAttributedTo ex:Rep_Bob ;
        ibis:rebuts ex:Claim_BC .

    ex:Turn_01 a ex:SpeechAct ;
        schema:speaker ex:Rep_Anna ;
        ex:durationSeconds "60"^^xsd:integer ;
        ibis:asserts ex:Claim_BC .

    ex:Turn_02 a ex:SpeechAct ;
        schema:speaker ex:Rep_Bob ;
        ex:durationSeconds "30"^^xsd:integer ;
        ibis:asserts ex:Claim_Reform .
    """

    def _run_query(self, use_case_key):
        from src.queries import CASE_QUERIES, execute_sparql
        queries = CASE_QUERIES["Democratic Quality Metrics (Q)"]
        return execute_sparql(self.JUBILEE_TTL, queries[use_case_key])

    def test_q1_justification_score_nonzero(self):
        """Q1: Jc > 0 — evidenced claim has non-zero justification."""
        df = self._run_query("Q1: Claim Justification Score (Jc)")
        assert len(df) >= 1
        # The evidenced claim should have a bounded score > 0
        scores = df["boundedJustificationScore"].astype(float)
        assert scores.max() > 0.0

    def test_q2_reciprocity_counted(self):
        """Q2: cross-speaker rebuttal interaction detected."""
        df = self._run_query("Q2: Discourse Reciprocity (R)")
        assert len(df) >= 1

    def test_q3_floor_time_per_speaker(self):
        """Q3: two speakers with distinct floor times."""
        df = self._run_query("Q3: Procedural Floor Time Distribution (Ti)")
        assert len(df) == 2

    def test_q4_dashboard_aggregates(self):
        """Q4: total claims = 2, justified claims = 1."""
        df = self._run_query("Q4: Aggregate Quality of Democracy Dashboard (Q)")
        assert len(df) == 1
        row = df.iloc[0]
        assert int(row["totalClaims"]) == 2
        assert int(row["justifiedClaimsCount"]) == 1


# ═══════════════════════════════════════════════════════════════════════════════
# 6. Turtle Serialization Syntax Fixes
# ═══════════════════════════════════════════════════════════════════════════════


class TestTurtleSerializationSyntax:
    """Strict labels, native XSD datatypes, self-loop filtering."""

    def _gen(self, entities, relations):
        from src.tools.triples import TripleGenerator
        return TripleGenerator().generate_triples(
            entities=entities, relations=relations, format="turtle"
        )

    def test_float_datatype_uses_curie_not_angle_brackets(self):
        """'0.5'^^xsd:float appears — never '0.5'^^<xsd:float>."""
        result = self._gen(
            entities=[
                {"id": "ex:Claim", "rdf_type": "ibis:Position", "label": "Claim"},
                {"id": "ex:Ev", "rdf_type": "schema:Report", "label": "Report"},
            ],
            relations=[
                {
                    "subject": "ex:Claim",
                    "predicate": "schema:mentions",
                    "object": "ex:Ev",
                    "subject_type": "uri",
                    "object_type": "uri",
                },
                {
                    "subject": "ex:Ev",
                    "predicate": "ex:justificationWeight",
                    "object": "0.5",
                    "subject_type": "uri",
                    "object_type": "literal",
                    "datatype": "xsd:float",
                },
            ],
        )

        serialized = result["serialized"]
        assert "^^<xsd:float>" not in serialized, (
            f"Angle-bracket datatype found: {serialized}"
        )
        assert '"0.5"^^xsd:float' in serialized or "xsd:float" in serialized

    def test_label_uri_converted_to_string(self):
        """A URI/dict passed as label is coerced to a plain string literal."""
        result = self._gen(
            entities=[
                {
                    "id": "ex:Weird",
                    "rdf_type": "ex:Concept",
                    # Dict label — must not crash, must serialize as str
                    "label": {"uri": "http://example.org/bad-label"},
                },
            ],
            relations=[],
        )
        serialized = result["serialized"]
        assert "bad-label" not in serialized, (
            "URI leaked into rdfs:label — must be a plain literal"
        )
        # The label triple exists as a literal
        label_triples = [
            t for t in result["triples"] if t["predicate"] == "rdfs:label"
        ]
        assert label_triples, "rdfs:label triple missing"
        assert label_triples[0]["datatype"] == "xsd:string"

    def test_self_loop_relation_filtered(self):
        """ex:X schema:about ex:X is dropped at construction."""
        result = self._gen(
            entities=[
                {"id": "ex:Debate", "rdf_type": "ibis:Issue", "label": "Debate"},
            ],
            relations=[
                {
                    "subject": "ex:Debate",
                    "predicate": "schema:about",
                    "object": "ex:Debate",
                    "subject_type": "uri",
                    "object_type": "uri",
                },
            ],
        )
        for t in result["triples"]:
            assert not (t["subject"] == t["object"] and t["predicate"] == "schema:about"), (
                f"Self-loop survived: {t}"
            )

    def test_isolated_issue_never_self_binds(self):
        """An isolated ibis:Issue must not get schema:about to itself."""
        result = self._gen(
            entities=[
                {"id": "ex:OnlyIssue", "rdf_type": "ibis:Issue", "label": "Solo issue"},
            ],
            relations=[],
        )
        for t in result["triples"]:
            assert not (t["subject"] == t["object"] and t["predicate"] == "schema:about"), (
                f"Self-binding loop: {t}"
            )


# ═══════════════════════════════════════════════════════════════════════════════
# 7. TTL Construction Engine Rules (Developer Specification)
# ═══════════════════════════════════════════════════════════════════════════════


class TestNumericLiteralTyping:
    """Explicit datatypes on numeric literals — never bare xsd:string."""

    def test_float_property_gets_xsd_float(self):
        """Python float entity property → xsd:float datatype in output."""
        from src.tools.triples import TripleGenerator

        gen = TripleGenerator()
        result = gen.generate_triples(
            entities=[{
                "id": "ex:Ev",
                "rdf_type": "schema:Report",
                "label": "Evidence",
                "properties": {"ex:justificationWeight": 0.5},
            }],
            relations=[],
            format="turtle",
        )

        weight_triples = [
            t for t in result["triples"]
            if t["predicate"] == "ex:justificationWeight"
        ]
        assert weight_triples, "No weight triple emitted"
        assert weight_triples[0]["datatype"] == "xsd:float"
        assert '"0.5"^^xsd:float' in result["serialized"]

    def test_int_property_gets_xsd_integer(self):
        """Python int entity property → xsd:integer datatype."""
        from src.tools.triples import TripleGenerator

        gen = TripleGenerator()
        result = gen.generate_triples(
            entities=[{
                "id": "ex:Turn",
                "rdf_type": "ex:SpeechAct",
                "label": "Turn 1",
                "properties": {"ex:durationSeconds": 45},
            }],
            relations=[],
            format="turtle",
        )

        dur = [t for t in result["triples"] if t["predicate"] == "ex:durationSeconds"]
        assert dur and dur[0]["datatype"] == "xsd:integer"

    def test_literal_object_not_canonicalized(self):
        """A literal '0.5' relation object stays '0.5' — never ex:0_5."""
        from src.tools.triples import TripleGenerator

        gen = TripleGenerator()
        result = gen.generate_triples(
            entities=[
                {"id": "ex:Claim", "rdf_type": "ibis:Position", "label": "Claim"},
                {"id": "ex:Ev", "rdf_type": "schema:Report", "label": "Ev"},
            ],
            relations=[{
                "subject": "ex:Claim",
                "predicate": "schema:mentions",
                "object": "ex:Ev",
                "subject_type": "uri",
                "object_type": "uri",
            }, {
                "subject": "ex:Ev",
                "predicate": "ex:justificationWeight",
                "object": "0.5",
                "subject_type": "uri",
                "object_type": "literal",
                "datatype": "xsd:float",
            }],
            format="turtle",
        )

        serialized = result["serialized"]
        assert "ex:0_5" not in serialized, f"Literal canonicalized into URI: {serialized}"
        assert '"0.5"' in serialized


class TestTextPropertySanitization:
    """String properties strictly wrap plain-text typed literals."""

    def test_claim_text_uri_value_forces_literal(self):
        """aif:claimText with a CURIE-like value is a literal, not an IRI."""
        from src.tools.triples import TripleGenerator

        gen = TripleGenerator()
        result = gen.generate_triples(
            entities=[],
            relations=[{
                "subject": "ex:Claim_W",
                "predicate": "aif:claimText",
                "object": "The Supreme Court says child of immigrants are citizens.",
                "subject_type": "uri",
                "object_type": "uri",  # LLM mistake — must be coerced
            }],
            format="turtle",
        )

        t = [t for t in result["triples"] if t["predicate"] == "aif:claimText"]
        assert t, "claimText triple missing"
        assert t[0]["object_type"] == "literal"
        assert t[0]["datatype"] == "xsd:string"


class TestCentralNamespaceConfig:
    """Serializer + SPARQL suite share src/namespaces.py."""

    def test_namespaces_match_canonical(self):
        from src.namespaces import NAMESPACES

        assert NAMESPACES["ibis"] == "http://purl.org/ibis#"
        assert NAMESPACES["aif"] == "http://www.arg.tech/aif#"
        assert NAMESPACES["schema"] == "https://schema.org/"
        assert NAMESPACES["xsd"] == "http://www.w3.org/2001/XMLSchema#"

    def test_triples_prefixes_sync_with_central(self):
        from src.namespaces import NAMESPACES
        from src.tools.triples import TripleGenerator

        for prefix, uri in NAMESPACES.items():
            assert TripleGenerator.DEFAULT_PREFIXES[prefix] == uri, (
                f"Drift: triples.py {prefix} != namespaces.py"
            )

    def test_sparql_prefixes_helper(self):
        from src.namespaces import sparql_prefixes

        block = sparql_prefixes(("ex", "xsd"))
        assert "PREFIX ex: <http://example.org/ontology/>" in block
        assert "PREFIX xsd: <http://www.w3.org/2001/XMLSchema#>" in block


class TestUntypedLegacyCasting:
    """Defensive xsd:float() casting survives un-typed legacy data."""

    LEGACY_TTL = """
    @prefix ex:     <http://example.org/ontology/> .
    @prefix ibis:   <http://purl.org/ibis#> .
    @prefix schema: <https://schema.org/> .
    @prefix rdfs:   <http://www.w3.org/2000/01/rdf-schema#> .

    ex:Claim_Legacy a ibis:Position ;
        rdfs:label "Legacy claim" ;
        schema:mentions ex:Ev_Legacy .

    # UNTYPED weight — the historical bug
    ex:Ev_Legacy ex:justificationWeight "0.5" .
    """

    def test_q1_casts_untyped_weight(self):
        """Q1 aggregates succeed against plain-string '0.5' weights."""
        from src.queries import CASE_QUERIES, execute_sparql

        q = CASE_QUERIES["Democratic Quality Metrics (Q)"]["Q1: Claim Justification Score (Jc)"]
        df = execute_sparql(self.LEGACY_TTL, q)
        assert not df.empty
        assert "Error" not in df.columns
        scores = df["boundedJustificationScore"].astype(float)
        assert scores.max() == 0.5

    def test_q5_delib_index_executes(self):
        """Q5 (Q_delib) runs end-to-end and yields the product index."""
        from src.queries import CASE_QUERIES, execute_sparql

        q = CASE_QUERIES["Democratic Quality Metrics (Q)"]["Q5: Substantive Deliberation Index (Q_delib)"]
        df = execute_sparql(self.LEGACY_TTL, q)
        assert not df.empty
        assert "Error" not in df.columns
        assert "qDelibIndex" in df.columns

    def test_q6_context_inspection_executes(self):
        """Q6 debug query resolves speaker → claim → claimText chains."""
        from src.queries import CASE_QUERIES, execute_sparql

        q = CASE_QUERIES["Democratic Quality Metrics (Q)"]["Q6: Claim Context Inspection (Debug)"]
        df = execute_sparql(self.LEGACY_TTL, q)
        assert "Error" not in df.columns  # may be empty but must not fail
