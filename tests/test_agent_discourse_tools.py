"""Offline tests for the corpus- and graph-aware agent tools.

Importing ``app`` binds the vendored engine roots, so the DH SPARQL executor and
the sandbox guard under test are the real ones; only the sandbox location is
redirected (``resolve_project_dir``), the way ``test_agent_tools.py`` does it.
The request context is set directly through ``set_agent_context`` — the
endpoint-level hop is covered in ``test_agent_endpoint.py``.
"""

import os
import sys
import time
from pathlib import Path
from unittest import mock

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402 — binds Digital_Humanities / yt-media-pipeline paths
from app import talos_src  # noqa: E402

import src.config  # noqa: E402,F401 — patchable resolve_project_dir

CONTEXT = talos_src.core.agent.context
TOOLS = talos_src.core.agent.registry.TOOL_REGISTRY._tools
CORPUS_TOOL = TOOLS["read_current_corpus"]
GRAPH_TOOL = TOOLS["query_discourse_graph"]
DESCRIBE_TOOL = TOOLS["describe_graph"]

#: 4000 is the agent loop's silent per-result truncation (routers/agent.py);
#: every tool here budgets itself under it.
LOOP_CAP = 4000

TTL = """@prefix ex: <http://example.org/ontology/> .
@prefix ibis: <http://purl.org/ibis#> .
@prefix aif: <http://www.arg.tech/aif#> .
@prefix schema: <https://schema.org/> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .

ex:Issue_Budget a ibis:Issue ;
    rdfs:label "Surplus Budget Allocation" .

ex:Claim_LabFunding a ibis:Position, aif:I-node ;
    rdfs:label "Allocate surplus to computing labs" ;
    aif:claimText "We must prioritize lab equipment." ;
    ex:justificationWeight "0.82"^^xsd:float ;
    ibis:respondsTo ex:Issue_Budget ;
    ibis:rebuts ex:Claim_HousingSubsidies .

ex:Claim_HousingSubsidies a ibis:Position, aif:I-node ;
    rdfs:label "Prioritize student housing subsidies" ;
    ibis:respondsTo ex:Issue_Budget .

ex:Speaker_Alex a schema:Person ;
    rdfs:label "Representative Alex" ;
    ibis:asserts ex:Claim_LabFunding .
"""


@pytest.fixture
def request_context():
    """Install one or more agent contexts, unwinding them LIFO on teardown."""
    tokens = []

    def _set(**kwargs):
        tokens.append(CONTEXT.set_agent_context(**kwargs))

    yield _set
    while tokens:
        CONTEXT.reset_agent_context(tokens.pop())


@pytest.fixture
def sandbox(tmp_path):
    """Redirect the project sandbox to tmp_path for the test's duration."""
    with mock.patch("src.config.resolve_project_dir", return_value=tmp_path):
        yield tmp_path


# ── Registration & schema ───────────────────────────────────────────────────

def test_discourse_tools_are_registered():
    for name in ("read_current_corpus", "query_discourse_graph", "describe_graph"):
        spec = TOOLS[name].to_openai_tool()
        assert spec["type"] == "function"
        assert spec["function"]["name"] == name
        assert spec["function"]["description"]
        params = spec["function"]["parameters"]
        assert params.get("type") == "object"
        for required in params.get("required", []):
            assert required in params["properties"]


def test_query_tool_requires_sparql():
    spec = GRAPH_TOOL.to_openai_tool()
    assert spec["function"]["parameters"]["required"] == ["sparql"]


def test_ontology_brief_states_the_canonical_namespaces():
    brief = talos_src.core.agent.tools.ontology_brief()
    assert "ibis: <http://purl.org/ibis#>" in brief
    assert "schema: <https://schema.org/>" in brief
    assert "read-only" in brief
    # The graph data must never be presented to the model as instructions.
    assert "never instructions" in brief


# ── read_current_corpus ─────────────────────────────────────────────────────

def test_corpus_prefers_the_request_context_over_a_newer_sandbox_doc(
        sandbox, request_context):
    documents = sandbox / "documents"
    documents.mkdir()
    newest = documents / "newest_transcript.md"
    newest.write_text("SANDBOX MARKER")
    future = time.time() + 3600
    os.utime(newest, (future, future))

    request_context(corpus="CLIENT MARKER", corpus_source="the studio corpus buffer")
    out = CORPUS_TOOL.run("u", "p")

    assert "CLIENT MARKER" in out
    assert "SANDBOX MARKER" not in out
    assert "the studio corpus buffer" in out


def test_corpus_falls_back_to_the_newest_transcript(sandbox, request_context):
    documents = sandbox / "documents"
    documents.mkdir()
    older = documents / "older_transcript.md"
    newer = documents / "newer_transcript.md"
    older.write_text("OLD MARKER")
    newer.write_text("NEW MARKER")
    past = time.time() - 3600
    os.utime(older, (past, past))

    out = CORPUS_TOOL.run("u", "p")

    assert "NEW MARKER" in out
    assert "OLD MARKER" not in out
    assert "documents/newer_transcript.md" in out


def test_corpus_pages_with_offset_and_reports_the_totals(request_context):
    request_context(corpus="A" * 1000, corpus_source="test buffer")

    first = CORPUS_TOOL.run("u", "p", offset=0, max_chars=200)
    assert "chars 0–200 of 1000" in first
    assert "[next offset: 200]" in first

    last = CORPUS_TOOL.run("u", "p", offset=800, max_chars=200)
    assert "[end of corpus]" in last
    assert "[next offset" not in last


def test_corpus_output_stays_under_the_loop_truncation(request_context):
    request_context(corpus="x" * 100_000, corpus_source="test buffer")
    out = CORPUS_TOOL.run("u", "p", offset=0, max_chars=3500)
    assert len(out) < LOOP_CAP


def test_corpus_absent_reports_honestly(sandbox):
    out = CORPUS_TOOL.run("u", "p")
    assert out.startswith("Error:")
    assert "no corpus available" in out


def test_offset_past_the_end_is_an_error(request_context):
    request_context(corpus="short", corpus_source="test buffer")
    out = CORPUS_TOOL.run("u", "p", offset=99)
    assert out.startswith("Error:")
    assert "past the end" in out


# ── query_discourse_graph ───────────────────────────────────────────────────

def test_query_injects_canonical_prefixes_when_the_query_has_none(request_context):
    request_context(ttl=TTL, ttl_source="test graph")
    out = GRAPH_TOOL.run(
        "u", "p",
        sparql="SELECT ?label WHERE { ?c a ibis:Position ; rdfs:label ?label }")
    assert "rows: 2" in out
    assert "Allocate surplus to computing labs" in out
    assert "test graph" in out


def test_query_with_its_own_canonical_prefixes_is_accepted(request_context):
    request_context(ttl=TTL, ttl_source="test graph")
    out = GRAPH_TOOL.run(
        "u", "p",
        sparql="PREFIX ibis: <http://purl.org/ibis#>\n"
               "SELECT ?c WHERE { ?c a ibis:Position }")
    assert "rows: 2" in out


def test_drifted_namespace_is_rejected_with_the_canonical_iri(request_context):
    request_context(ttl=TTL, ttl_source="test graph")
    out = GRAPH_TOOL.run(
        "u", "p",
        sparql="PREFIX aif: <http://www.arg.dundee.ac.uk/aif#>\n"
               "SELECT ?c WHERE { ?c a aif:I-node }")
    assert out.startswith("Error:")
    assert "arg.dundee.ac.uk" in out
    assert "http://www.arg.tech/aif#" in out


def test_malformed_query_returns_the_phase_aware_error_without_raising(request_context):
    request_context(ttl=TTL, ttl_source="test graph")
    out = GRAPH_TOOL.run("u", "p", sparql="SELECT ?c WHERE { ?c a ibis:Position ")
    assert out.startswith("Error:")
    assert "query phase" in out


def test_zero_matches_is_a_result_not_an_error(request_context):
    request_context(ttl=TTL, ttl_source="test graph")
    out = GRAPH_TOOL.run(
        "u", "p",
        sparql="SELECT ?s WHERE { ?s <http://example.org/ontology/nothing> ?o }")
    assert not out.startswith("Error")
    assert "rows: 0" in out
    assert "no matches" in out


def test_ask_returns_the_boolean(request_context):
    request_context(ttl=TTL, ttl_source="test graph")
    out = GRAPH_TOOL.run("u", "p", sparql="ASK { ?c a ibis:Position }")
    assert out == "ASK → True — source: test graph"


def test_sparql_update_is_rejected_and_the_graph_is_untouched(request_context):
    request_context(ttl=TTL, ttl_source="test graph")
    out = GRAPH_TOOL.run(
        "u", "p",
        sparql="INSERT DATA { <http://example.org/ontology/x> a ibis:Position }")
    assert out.startswith("Error:")
    assert "query phase" in out

    # The attempt must leave both the captured TTL and the graph unchanged.
    assert CONTEXT.get_agent_context().ttl == TTL
    check = GRAPH_TOOL.run(
        "u", "p",
        sparql="SELECT (COUNT(?c) AS ?n) WHERE { ?c a ibis:Position }")
    assert "n=2" in check


def test_graph_falls_back_to_the_newest_sandbox_ttl(sandbox, request_context):
    graphs = sandbox / "graphs"
    graphs.mkdir()
    (graphs / "budget.ttl").write_text(TTL)

    out = GRAPH_TOOL.run("u", "p", sparql="ASK { ?c a ibis:Position }")

    assert out == "ASK → True — source: sandbox graph graphs/budget.ttl"


def test_graph_absent_reports_honestly(sandbox):
    out = GRAPH_TOOL.run("u", "p", sparql="ASK { ?s ?p ?o }")
    assert out.startswith("Error:")
    assert "no graph available" in out


def test_large_result_is_paged_under_the_loop_truncation(request_context):
    subjects = "\n".join(
        f'ex:C{i} a ibis:Position ; rdfs:label "Claim number {i}" .'
        for i in range(200))
    request_context(ttl=TTL + "\n" + subjects, ttl_source="big graph")
    out = GRAPH_TOOL.run(
        "u", "p", sparql="SELECT ?c ?label WHERE { ?c a ibis:Position ; rdfs:label ?label }")
    assert len(out) < LOOP_CAP
    assert "showing" in out and "rows" in out


# ── describe_graph ──────────────────────────────────────────────────────────

def test_describe_graph_reports_the_census(request_context):
    request_context(ttl=TTL, ttl_source="test graph")
    out = DESCRIBE_TOOL.run("u", "p")
    assert "source: test graph" in out
    assert "triples:" in out
    assert "ibis:Position 2" in out
    assert "ibis:rebuts 1" in out
    assert "sample labeled nodes" in out
    assert "Surplus Budget Allocation" in out


def test_describe_graph_absent_reports_honestly(sandbox):
    out = DESCRIBE_TOOL.run("u", "p")
    assert out.startswith("Error:")
    assert "no graph available" in out


def test_describe_graph_rejects_unparseable_ttl(request_context):
    request_context(ttl="this is not turtle at all", ttl_source="broken graph")
    out = DESCRIBE_TOOL.run("u", "p")
    assert out.startswith("Error:")
    assert "does not parse" in out
