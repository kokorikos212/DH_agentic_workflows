"""The natural-language → SPARQL assistant above the query editor.

The model here is a real local HTTP server speaking the OpenAI chat
protocol, and every toolbase query is executed against a real rdflib graph.
Nothing in this file fabricates a completion or a result row: the assistant's
transport is exercised end to end, and the fallback is proved by taking the
server down, not by stubbing the client.
"""

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402 — binds the vendored engine paths
from app import talos_src  # noqa: E402

from src.config import config  # noqa: E402
from talos_src.core.agent import sparql_assistant  # noqa: E402
from talos_src.core.discourse_graph.sparql import (  # noqa: E402
    PRESET_QUERIES,
    execute_query,
)

CLIENT = TestClient(app.app)

HABERMASIAN_METRICS = (
    "Discourse Quality Index (DQI)",
    "Claim Justification Score (Jc)",
    "Discourse Reciprocity (R)",
    "Procedural Floor Time Distribution (Ti)",
    "Hub Centrality (W_hub)",
    "Node Divergence (D_nd)",
)

TTL = """@prefix ex: <http://example.org/ontology/> .
@prefix ibis: <http://purl.org/ibis#> .
@prefix aif: <http://www.arg.tech/aif#> .
@prefix schema: <https://schema.org/> .
@prefix skos: <http://www.w3.org/2004/02/skos/core#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .

ex:Issue_Budget a ibis:Issue ;
    rdfs:label "Budget priorities" .

ex:Speaker_Alex a schema:Person ;
    rdfs:label "Alex" ;
    ibis:asserts ex:Claim_Labs .

ex:Speaker_Bea a schema:Person ;
    rdfs:label "Bea" ;
    ibis:asserts ex:Claim_Housing .

ex:Claim_Labs a ibis:Position, aif:I-node ;
    rdfs:label "Fund the labs" ;
    aif:claimText "We must fund the labs." ;
    ex:justificationWeight "0.80"^^xsd:float ;
    ibis:respondsTo ex:Issue_Budget ;
    ibis:rebuts ex:Claim_Housing ;
    schema:isBasedOn ex:Evidence_Audit ;
    schema:about ex:Concept_Budget, ex:Concept_Labs .

ex:Claim_Housing a ibis:Position, aif:I-node ;
    rdfs:label "Fund housing" ;
    ex:justificationWeight "0.40"^^xsd:float ;
    ibis:respondsTo ex:Issue_Budget ;
    schema:about ex:Concept_Budget .

ex:Evidence_Audit a schema:CreativeWork ;
    rdfs:label "Audit report" ;
    ex:justificationWeight "0.70"^^xsd:float .

ex:Concept_Budget a skos:Concept ;
    rdfs:label "Budget" .

ex:Concept_Labs a skos:Concept ;
    rdfs:label "Labs" .

# prefLabel only: the concept-label query must prefer it, not require an
# rdfs:label, and must not drop the concept from the list.
ex:Concept_Housing a skos:Concept ;
    skos:prefLabel "Housing" .

ex:Turn_Alex a ex:SpeechAct ;
    schema:speaker ex:Speaker_Alex ;
    ex:durationSeconds "120.0"^^xsd:float .

ex:Turn_Bea a ex:SpeechAct ;
    schema:speaker ex:Speaker_Bea ;
    ex:durationSeconds "90.0"^^xsd:float .
"""


# ── A local OpenAI-compatible chat server ───────────────────────────────────

def _completion(content):
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 0,
        "model": "fake-model",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": content},
            "finish_reason": "stop",
        }],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }


class _ChatServer:
    """Scripted HTTP server; each POST pops one ``(status, content)`` pair."""

    def __init__(self):
        self.requests = []
        self.script = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length)
                try:
                    payload = json.loads(raw)
                except ValueError:
                    payload = {}
                outer.requests.append({"path": self.path, "body": payload})
                if outer.script:
                    status, content = outer.script.pop(0)
                else:
                    status, content = 500, {"error": "no scripted response"}
                body = (content if isinstance(content, str)
                        else json.dumps(content)).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(
            target=self.httpd.serve_forever, daemon=True)
        self.thread.start()
        self.base_url = f"http://127.0.0.1:{self.httpd.server_port}/v1"

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=5)


@pytest.fixture
def chat_server(monkeypatch):
    """Point the production client at a real local chat-completions server."""
    server = _ChatServer()
    monkeypatch.setattr(config, "llm_provider", "deepseek")
    monkeypatch.setattr(config, "llm_model", "fake-model")
    monkeypatch.setattr(config, "llm_api_key", "test-key")
    monkeypatch.setattr(config, "llm_base_url", server.base_url)
    monkeypatch.delenv("DEEPSEEK_KEY", raising=False)
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    try:
        yield server
    finally:
        server.close()


# ── Toolbase ────────────────────────────────────────────────────────────────

def test_toolbase_contains_the_six_habermasian_metrics():
    names = {example.name for example in sparql_assistant.SPARQL_TOOLBASE}
    for metric in HABERMASIAN_METRICS:
        assert metric in names
        assert metric in PRESET_QUERIES

    metrics = [e for e in sparql_assistant.SPARQL_TOOLBASE if e.habermasian]
    assert {e.name for e in metrics} == set(HABERMASIAN_METRICS)


def test_every_toolbase_query_runs_against_a_real_graph():
    for example in sparql_assistant.SPARQL_TOOLBASE:
        assert sparql_assistant.validate_sparql(example.query) == "", example.id
        frame = execute_query(TTL, example.query)
        assert "Error" not in frame.columns, (example.id, frame.to_dict())
        assert len(frame) > 0, example.id


def test_toolbase_includes_the_concept_catalogue_and_degree_use_cases():
    by_id = {example.id: example for example in sparql_assistant.SPARQL_TOOLBASE}
    assert {"concept_labels", "concept_degree"} <= set(by_id)
    assert by_id["concept_labels"].habermasian is False
    assert by_id["concept_degree"].habermasian is False
    # The new raw-degree use case must not replace the canonical W_hub metric.
    assert by_id["hub_centrality"].query == PRESET_QUERIES["Hub Centrality (W_hub)"]


def test_concept_labels_prefers_pref_label_with_an_rdfs_label_fallback():
    example = {e.id: e for e in sparql_assistant.SPARQL_TOOLBASE}["concept_labels"]
    frame = execute_query(TTL, example.query)
    labels = {str(row["concept"]): str(row["displayLabel"])
              for _, row in frame.iterrows()}
    assert labels["http://example.org/ontology/Concept_Housing"] == "Housing"
    assert labels["http://example.org/ontology/Concept_Budget"] == "Budget"
    assert labels["http://example.org/ontology/Concept_Labs"] == "Labs"


def test_concept_degree_reports_each_concepts_connection_count():
    example = {e.id: e for e in sparql_assistant.SPARQL_TOOLBASE}["concept_degree"]
    frame = execute_query(TTL, example.query)
    degrees = {str(row["concept"]): int(float(str(row["degreeCentrality"])))
               for _, row in frame.iterrows()}
    budget = degrees["http://example.org/ontology/Concept_Budget"]
    labs = degrees["http://example.org/ontology/Concept_Labs"]
    assert budget > labs >= 1


def test_suggest_examples_maps_questions_to_the_right_use_case():
    cases = {
        "Which speaker has the highest discourse quality?": "dqi",
        "Who spoke the longest in the debate?": "floor_time",
        "Which issues are most contested?": "divergence",
        "Which claims are best supported by evidence?": "jc",
        "How many claims did each speaker make?": "speaker_claims",
        "Which topics does the debate orbit?": "hub_centrality",
        "Which claim has been rebutted the most?": "most_rebutted",
        "What are the concept labels?": "concept_labels",
        "Which concept has the most connections?": "concept_degree",
    }
    for question, expected in cases.items():
        ranked = sparql_assistant.suggest_examples(question)
        assert ranked, question
        assert ranked[0].id == expected, (question, [e.id for e in ranked])
        assert len(ranked) <= 3


def test_suggest_examples_is_empty_for_an_unrelated_question():
    assert sparql_assistant.suggest_examples("What is the weather in Athens?") == []


# ── Validation ──────────────────────────────────────────────────────────────

def test_validate_accepts_read_only_forms_and_rejects_updates():
    assert sparql_assistant.validate_sparql(
        "SELECT ?s WHERE { ?s a <http://purl.org/ibis#Position> }") == ""
    assert sparql_assistant.validate_sparql(
        "ASK { ?s a <http://purl.org/ibis#Issue> }") == ""
    assert "read-only" in sparql_assistant.validate_sparql(
        "INSERT DATA { <http://example.org/a> a "
        "<http://purl.org/ibis#Position> }").lower()
    assert "read-only" in sparql_assistant.validate_sparql(
        "DELETE WHERE { ?s ?p ?o }").lower()
    assert "parse" in sparql_assistant.validate_sparql(
        "SELECT ?s WHERE {").lower()
    assert sparql_assistant.validate_sparql("") != ""


def test_update_keywords_inside_literals_do_not_trip_the_guard():
    assert sparql_assistant.validate_sparql(
        'SELECT ?s WHERE { ?s rdfs:label ?label . '
        'FILTER(CONTAINS(LCASE(?label), "delete")) }') == ""
    assert sparql_assistant.validate_sparql(
        "SELECT ?s WHERE { ?s rdfs:label ?label . "
        "FILTER(?label != 'drop') }") == ""


def test_canonical_prefixes_are_injected_when_missing():
    query = sparql_assistant.ensure_prefixes(
        "SELECT ?p WHERE { ?p a ibis:Position ; schema:about skos:Concept }")
    for prefix in ("ibis", "schema", "skos"):
        assert f"PREFIX {prefix}:" in query
    assert sparql_assistant.validate_sparql(query) == ""


def test_drifted_namespaces_are_rejected():
    message = sparql_assistant.validate_sparql(
        "SELECT ?s WHERE { ?s a <http://www.arg.dundee.ac.uk/aif#I-node> }")
    assert "arg.tech" in message


# ── Endpoints ───────────────────────────────────────────────────────────────

def test_examples_endpoint_serves_the_toolbase():
    response = CLIENT.get("/api/sparql/assistant/examples")
    assert response.status_code == 200
    payload = response.json()
    assert payload["ok"] is True
    names = {example["name"] for example in payload["examples"]}
    for metric in HABERMASIAN_METRICS:
        assert metric in names
    for example in payload["examples"]:
        assert example["id"]
        assert example["description"]
        assert example["questions"]
        assert example["query"]


def test_assistant_endpoint_returns_a_query_the_editor_can_load(chat_server):
    chat_server.script.append((200, _completion(json.dumps({
        "query": (
            "SELECT ?speaker ?name (COUNT(?claim) AS ?claims) "
            "WHERE { ?speaker a schema:Person ; ibis:asserts ?claim . "
            "OPTIONAL { ?speaker rdfs:label ?name . } } "
            "GROUP BY ?speaker ?name ORDER BY DESC(?claims)"
        ),
        "explanation": "Counts each speaker's asserted positions.",
    }))))

    response = CLIENT.post("/api/sparql/assistant", json={
        "message": "How many claims did each speaker make?",
        "user_id": "researcher",
        "project_id": "assembly_deliberation",
        "ttl": TTL,
        "history": [
            {"role": "user", "content": "We are studying the budget debate."},
            {"role": "assistant", "content": "Understood."},
        ],
    })
    assert response.status_code == 200
    payload = response.json()
    assert payload["ok"] is True
    assert payload["fallback"] is False
    assert payload["explanation"].startswith("Counts each speaker")
    for prefix in ("ibis", "schema", "rdfs"):
        assert f"PREFIX {prefix}:" in payload["query"]
    assert sparql_assistant.validate_sparql(payload["query"]) == ""
    assert payload["examples"][0]["id"] == "speaker_claims"
    assert payload["graph"]["loaded"] is True
    assert payload["graph"]["triples"] > 0

    # One real HTTP request reached the local model server, carrying the
    # question, the toolbase and the prior turn.
    assert len(chat_server.requests) == 1
    sent = json.dumps(chat_server.requests[0]["body"])
    assert "How many claims did each speaker make?" in sent
    assert "Discourse Quality Index" in sent
    assert "budget debate" in sent
    assert chat_server.requests[0]["path"] == "/v1/chat/completions"


def test_a_fenced_sparql_block_is_accepted(chat_server):
    chat_server.script.append((200, _completion(
        "This lists every position in the graph.\n"
        "```sparql\n"
        "SELECT ?claim WHERE { ?claim a ibis:Position . }\n"
        "```\n"
        "It returns one row per position."
    )))

    payload = sparql_assistant.ask_sparql_assistant(
        "List every position", ttl=TTL)
    assert payload["ok"] is True
    assert "a ibis:Position" in payload["query"]
    assert "PREFIX ibis:" in payload["query"]
    assert "position" in payload["explanation"].lower()


def test_one_invalid_query_gets_exactly_one_repair(chat_server):
    chat_server.script.extend([
        (200, _completion(json.dumps({
            "query": "SELECT ?speaker WHERE {",
            "explanation": "broken",
        }))),
        (200, _completion(json.dumps({
            "query": "SELECT ?speaker WHERE { ?speaker a schema:Person . }",
            "explanation": "Lists speakers.",
        }))),
    ])

    payload = sparql_assistant.ask_sparql_assistant(
        "Who are the speakers?", ttl=TTL)
    assert payload["ok"] is True
    assert payload["fallback"] is False
    assert len(chat_server.requests) == 2
    repair = json.dumps(chat_server.requests[1]["body"])
    assert "could not be parsed" in repair.lower()
    assert "SELECT ?speaker WHERE {" in repair


def test_an_unreachable_model_falls_back_to_the_matching_example(chat_server):
    chat_server.script.append((401, {"error": {"message": "invalid key"}}))

    payload = sparql_assistant.ask_sparql_assistant(
        "Which speaker has the highest discourse quality?", ttl=TTL)
    assert payload["ok"] is True
    assert payload["fallback"] is True
    assert "DQI" in payload["examples"][0]["name"]
    assert "compositeDQI" in payload["query"]
    assert payload["error"]


def test_a_failed_repair_falls_back_instead_of_looping(chat_server):
    chat_server.script.extend([
        (200, _completion(json.dumps({"query": "SELECT ?s WHERE {",
                                      "explanation": "broken"}))),
        (200, _completion(json.dumps({"query": "DELETE WHERE { ?s ?p ?o }",
                                      "explanation": "still broken"}))),
    ])

    payload = sparql_assistant.ask_sparql_assistant(
        "Who spoke the longest?", ttl=TTL)
    assert payload["ok"] is True
    assert payload["fallback"] is True
    assert len(chat_server.requests) == 2
    assert "totalFloorTimeSeconds" in payload["query"]


def test_an_outage_without_a_matching_use_case_fails_honestly(chat_server):
    chat_server.script.append((401, {"error": {"message": "invalid key"}}))

    payload = sparql_assistant.ask_sparql_assistant(
        "What is the weather in Athens?", ttl=TTL)
    assert payload["ok"] is False
    assert payload["query"] == ""
    assert payload["error"]


def test_empty_message_is_rejected_without_calling_the_model(chat_server):
    function_result = sparql_assistant.ask_sparql_assistant("   ")
    assert function_result["ok"] is False
    assert chat_server.requests == []

    response = CLIENT.post("/api/sparql/assistant", json={"message": "  "})
    assert response.status_code == 200
    assert response.json()["ok"] is False
    assert chat_server.requests == []
