"""Real loopback + real Qdrant proof that evidence moves Jc and DQI."""

import json
import sys
from pathlib import Path

import openai
import pytest
from rdflib import Graph, URIRef
from rdflib.namespace import RDF

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402,F401 — binds talos_src

from talos_src.core.deliberation.artifacts import evidence_uri  # noqa: E402
from talos_src.core.deliberation.engine import run_deliberation  # noqa: E402
from talos_src.core.deliberation.metric_compiler import (  # noqa: E402
    compile_run_metrics,
)
from talos_src.core.deliberation.types import DeliberationOptions  # noqa: E402
from talos_src.core.discourse_graph.ontology import EX, SCHEMA  # noqa: E402
from talos_src.core.discourse_graph.sparql import (  # noqa: E402
    PRESET_QUERIES,
    execute_query,
)
from talos_src.core.rag.schemas import MemoryChunk  # noqa: E402
from talos_src.core.rag.vector_store import (  # noqa: E402
    agent_store_path,
    get_store,
    reset_stores,
)
from tests.deliberation_stub import LoopbackServer  # noqa: E402
from tests.test_deliberation_engine import (  # noqa: E402
    SCHEME_REL,
    _configure_engine,
    _seed_vault,
)

GROUNDED = "Habermas-001"


@pytest.fixture(autouse=True)
def _env(tmp_path, monkeypatch):
    monkeypatch.setenv("TALOS_RAG_ENABLED", "true")
    monkeypatch.setenv("TALOS_RAG_MIN_SCORE", "0.0")
    monkeypatch.setenv("TALOS_RAG_MIN_TOKEN_CAPITAL", "0")
    _configure_engine(tmp_path, monkeypatch)
    yield
    reset_stores()


def _seed_memory(agent_id):
    get_store(agent_store_path("alice", agent_id)).replace_agent(
        agent_id, [MemoryChunk(
            chunk_id=f"{agent_id}-001", agent_id=agent_id,
            topic="Legitimacy", stance="support",
            text="My archived position: legitimacy requires communicative power.",
            metadata={})])


def _default_reply(prompt, n):
    ids = [GROUNDED] if n == 0 else [GROUNDED, "fake-404"]
    return json.dumps({
        "reply": f"Claim {n}.",
        "responds_to": ["topic"],
        "relation": "ibis:respondsTo",
        "evidence_ids": ids,
    })


def _run(tmp_path, *, reply=None, turns=2, memory_enabled=True,
         seed_memory=True):
    if seed_memory:
        _seed_memory("Habermas")
    _seed_vault(tmp_path, turns=turns)
    with LoopbackServer() as stub:
        stub.state.active_reply = reply or _default_reply
        client = openai.OpenAI(api_key="loopback", base_url=stub.base_url)
        events = list(run_deliberation(
            user_id="alice", project_id="thesis", topic="Legitimacy?",
            scheme=SCHEME_REL, max_chars=100, client=client,
            options=DeliberationOptions(memory_enabled=memory_enabled)))
    vault = (tmp_path / "data" / "users" / "alice" / "projects" / "thesis"
             / "Verse" / "02.research_vault")
    run_dir = vault / events[0]["run_dir"]
    return events, run_dir


def test_grounded_and_ungrounded_turns_are_frozen_correctly(tmp_path):
    events, run_dir = _run(tmp_path)
    assert events[-1]["ok"] is True
    manifest = json.loads((run_dir / "run.json").read_text())
    by_turn = {row["turn"]: row for row in manifest["evidence"]["turns"]}
    assert by_turn[1]["evidence_ids"] == [GROUNDED]
    assert by_turn[1]["rejected_evidence_ids"] == []
    assert by_turn[2]["evidence_ids"] == []
    assert by_turn[2]["rejected_evidence_ids"] == [GROUNDED, "fake-404"]
    turn_events = [e["turn"] for e in events if e["type"] == "turn"]
    assert turn_events[0]["evidence_ids"] == [GROUNDED]
    assert turn_events[1]["rejected_evidence_ids"] == [GROUNDED, "fake-404"]


def test_rdf_has_evidence_edges_weights_and_no_zero_for_ungrounded(tmp_path):
    _events, run_dir = _run(tmp_path)
    graph = Graph().parse(run_dir / "conversation.ttl", format="turtle")
    manifest = json.loads((run_dir / "run.json").read_text())
    turn_1 = URIRef(
        f"https://talos.local/run/{manifest['run_id']}/turn_001")
    turn_2 = URIRef(str(turn_1).replace("turn_001", "turn_002"))
    evidence = evidence_uri(GROUNDED)
    assert (turn_1, SCHEMA.isBasedOn, evidence) in graph
    assert (evidence, RDF.type, EX.Evidence) in graph
    assert float(next(graph.objects(turn_1, EX.justificationWeight))) == (
        pytest.approx(1 / 3))
    assert not list(graph.objects(turn_2, SCHEMA.isBasedOn))
    assert not list(graph.objects(turn_2, EX.justificationWeight))


def test_compiled_metrics_report_nonzero_jc_and_dqi(tmp_path):
    _events, run_dir = _run(tmp_path)
    metrics = compile_run_metrics(run_dir).read_text(encoding="utf-8")

    jc = execute_query(
        metrics, PRESET_QUERIES["Claim Justification Score (Jc)"])
    assert "Error" not in jc.columns
    rows = {str(row["claim"]): row for row in jc.to_dict("records")}
    grounded = next(row for claim, row in rows.items()
                    if claim.endswith("/turn_001"))
    ungrounded = next(row for claim, row in rows.items()
                      if claim.endswith("/turn_002"))
    assert float(grounded["boundedJustificationScore"]) == pytest.approx(
        1 / 3, abs=1e-6)
    assert float(ungrounded["boundedJustificationScore"]) == 0.0

    dqi = execute_query(
        metrics, PRESET_QUERIES["Discourse Quality Index (DQI)"])
    assert "Error" not in dqi.columns
    by_speaker = {str(row["speaker"]): row for row in dqi.to_dict("records")}
    habermas = next(row for speaker, row in by_speaker.items()
                    if speaker.endswith("/agent_Habermas"))
    assert float(habermas["compositeDQI"]) == pytest.approx(1 / 6, abs=1e-6)


def _evidence_claim_reply(prompt, n):
    return json.dumps({
        "reply": f"Claim {n}.",
        "responds_to": ["topic"],
        "relation": "ibis:respondsTo",
        "evidence_ids": [GROUNDED],
    })


def test_low_relevance_is_not_evidence(tmp_path, monkeypatch):
    monkeypatch.setenv("TALOS_RAG_MIN_SCORE", "0.99")
    events, run_dir = _run(
        tmp_path, reply=_evidence_claim_reply, turns=1)

    assert events[-1]["ok"] is True
    manifest = json.loads((run_dir / "run.json").read_text())
    by_turn = {row["turn"]: row for row in manifest["evidence"]["turns"]}
    assert by_turn[1]["evidence_ids"] == []
    assert by_turn[1]["rejected_evidence_ids"] == [GROUNDED]
    assert manifest["memory"]["retrievals"][0]["reason"] == "low-relevance"
    graph = Graph().parse(run_dir / "conversation.ttl", format="turtle")
    turn_1 = URIRef(
        f"https://talos.local/run/{manifest['run_id']}/turn_001")
    assert not list(graph.objects(turn_1, SCHEMA.isBasedOn))


def test_memory_disabled_is_not_evidence(tmp_path):
    events, run_dir = _run(
        tmp_path, reply=_evidence_claim_reply, turns=1,
        memory_enabled=False)

    assert events[-1]["ok"] is True
    manifest = json.loads((run_dir / "run.json").read_text())
    by_turn = {row["turn"]: row for row in manifest["evidence"]["turns"]}
    assert by_turn[1]["evidence_ids"] == []
    assert by_turn[1]["rejected_evidence_ids"] == [GROUNDED]
    assert manifest["memory"]["enabled"] is False
    assert manifest["memory"]["retrievals"][0]["reason"] == "disabled"
    graph = Graph().parse(run_dir / "conversation.ttl", format="turtle")
    turn_1 = URIRef(
        f"https://talos.local/run/{manifest['run_id']}/turn_001")
    assert not list(graph.objects(turn_1, SCHEMA.isBasedOn))


def test_a_broken_archive_is_not_evidence(tmp_path):
    path = agent_store_path("alice", "Habermas")
    path.parent.mkdir(parents=True)
    path.write_text("not a directory", encoding="utf-8")

    events, run_dir = _run(
        tmp_path, reply=_evidence_claim_reply, turns=1, seed_memory=False)

    assert events[-1]["ok"] is True
    manifest = json.loads((run_dir / "run.json").read_text())
    by_turn = {row["turn"]: row for row in manifest["evidence"]["turns"]}
    assert by_turn[1]["evidence_ids"] == []
    assert by_turn[1]["rejected_evidence_ids"] == [GROUNDED]
    assert manifest["memory"]["retrievals"][0]["reason"] == "error"
    graph = Graph().parse(run_dir / "conversation.ttl", format="turtle")
    turn_1 = URIRef(
        f"https://talos.local/run/{manifest['run_id']}/turn_001")
    assert not list(graph.objects(turn_1, SCHEMA.isBasedOn))


def test_is_based_on_relation_to_a_claim_does_not_inflate_jc(tmp_path):
    def reply(prompt, n):
        if n == 0:
            return json.dumps({
                "reply": "Grounded claim.",
                "responds_to": ["topic"],
                "relation": "ibis:respondsTo",
                "evidence_ids": [GROUNDED],
            })
        return json.dumps({
            "reply": "Ungrounded reply.",
            "responds_to": ["turn_001"],
            "relation": "schema:isBasedOn",
            "evidence_ids": [],
        })

    events, run_dir = _run(tmp_path, reply=reply, turns=2)
    assert events[-1]["ok"] is True
    manifest = json.loads((run_dir / "run.json").read_text())
    turn_1 = URIRef(
        f"https://talos.local/run/{manifest['run_id']}/turn_001")
    turn_2 = URIRef(str(turn_1).replace("turn_001", "turn_002"))
    graph = Graph().parse(run_dir / "conversation.ttl", format="turtle")
    assert (turn_2, SCHEMA.isBasedOn, turn_1) in graph
    assert not list(graph.objects(turn_2, EX.justificationWeight))

    metrics = compile_run_metrics(run_dir).read_text(encoding="utf-8")
    jc = execute_query(
        metrics, PRESET_QUERIES["Claim Justification Score (Jc)"])
    rows = {str(row["claim"]): row for row in jc.to_dict("records")}
    ungrounded = next(row for claim, row in rows.items()
                      if claim.endswith("/turn_002"))
    assert float(ungrounded["boundedJustificationScore"]) == 0.0


def test_retry_cannot_launder_a_new_evidence_id(tmp_path):
    def reply(prompt, n):
        if n == 0:
            return "this is not JSON"
        return json.dumps({
            "reply": "Corrected claim.",
            "responds_to": ["topic"],
            "relation": "ibis:respondsTo",
            "evidence_ids": ["fake-999"],
        })

    events, run_dir = _run(tmp_path, reply=reply, turns=1)
    assert events[-1]["ok"] is True
    manifest = json.loads((run_dir / "run.json").read_text())
    by_turn = {row["turn"]: row for row in manifest["evidence"]["turns"]}
    assert by_turn[1]["evidence_ids"] == []
    assert by_turn[1]["rejected_evidence_ids"] == ["fake-999"]
    graph = Graph().parse(run_dir / "conversation.ttl", format="turtle")
    turn_1 = URIRef(
        f"https://talos.local/run/{manifest['run_id']}/turn_001")
    assert not list(graph.objects(turn_1, SCHEMA.isBasedOn))
