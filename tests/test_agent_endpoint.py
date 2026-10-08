"""End-to-end tests for ``POST /api/agent`` with a scripted LLM.

These drive the endpoint itself: the payload → ContextVar → tool hop through
FastAPI's threadpool, the tool-call log the SPA renders, and the isolation
between two sequential requests. ``openai.OpenAI`` is replaced by a scripted
stand-in that records every request it receives, so no network or API key is
involved; only the key lookup is stubbed to get past the endpoint's guard.
"""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app import app, talos_src  # noqa: E402

import src.auth_keys  # noqa: E402,F401 — the patched lookup target
import src.config  # noqa: E402,F401 — the sandbox root resolver

CLIENT = TestClient(app)

TTL = """@prefix ex: <http://example.org/ontology/> .
@prefix ibis: <http://purl.org/ibis#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .

ex:Issue_Budget a ibis:Issue ;
    rdfs:label "Surplus Budget Allocation" .

ex:Claim_LabFunding a ibis:Position ;
    rdfs:label "Allocate surplus to computing labs" ;
    ibis:respondsTo ex:Issue_Budget .
"""


def _tool_call(call_id, name, arguments):
    return SimpleNamespace(
        id=call_id,
        function=SimpleNamespace(name=name,
                                 arguments=json.dumps(arguments)))


def _response(content=None, tool_calls=None):
    message = SimpleNamespace(content=content, tool_calls=tool_calls)
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


class FakeOpenAI:
    """Scripted ``openai.OpenAI``: one response per call, all calls recorded."""

    def __init__(self, script):
        self.script = list(script)
        self.requests = []
        outer = self

        class _Completions:
            def create(self, **kwargs):
                outer.requests.append(kwargs)
                return outer.script.pop(0)

        self.chat = SimpleNamespace(completions=_Completions())


@pytest.fixture
def fake_llm(monkeypatch):
    """Install a scripted client; returns the installer."""
    def _install(script):
        fake = FakeOpenAI(script)
        monkeypatch.setattr("openai.OpenAI",
                            lambda api_key, base_url: fake)
        monkeypatch.setattr("src.auth_keys.resolve_api_key",
                            lambda *args, **kwargs: "test-key")
        monkeypatch.setattr("src.auth_keys.resolve_llm_provider",
                            lambda *args, **kwargs: "deepseek")
        return fake
    return _install


def _tool_messages(request):
    return [message for message in request["messages"]
            if isinstance(message, dict) and message.get("role") == "tool"]


def _post(message, **extra):
    return CLIENT.post("/api/agent",
                       json={"message": message, "user_id": "u",
                             "project_id": "p", **extra})


# ── The corpus/graph context reaches the tools through the real threadpool ──

def test_corpus_tool_reads_the_posted_corpus(fake_llm):
    fake = fake_llm([
        _response(tool_calls=[_tool_call("c1", "read_current_corpus", {})]),
        _response(content="The text contains MARKER-42."),
    ])

    body = _post("what does the text say?",
                 corpus="A transcript containing MARKER-42.").json()

    assert body["ok"] is True
    assert body["reply"] == "The text contains MARKER-42."
    tool_content = _tool_messages(fake.requests[1])[0]["content"]
    assert "MARKER-42" in tool_content
    assert body["tool_calls"] == [{
        "tool": "read_current_corpus",
        "details": "{}",
        "status": "done",
    }]


def test_graph_tool_runs_against_the_posted_ttl(fake_llm):
    query = ("SELECT ?label WHERE { ?c a ibis:Position ; rdfs:label ?label }")
    fake = fake_llm([
        _response(tool_calls=[_tool_call("c1", "query_discourse_graph",
                                         {"sparql": query})]),
        _response(content="One position."),
    ])

    body = _post("list the positions", ttl=TTL).json()

    assert body["ok"] is True
    tool_content = _tool_messages(fake.requests[1])[0]["content"]
    assert "Allocate surplus to computing labs" in tool_content
    # The SPA shows the query itself; it must arrive whole, not truncated.
    assert body["tool_calls"][0]["query"] == query


def test_context_never_leaks_into_a_later_request(fake_llm, tmp_path, monkeypatch):
    monkeypatch.setattr("src.config.resolve_project_dir",
                        lambda *args, **kwargs: tmp_path)
    fake = fake_llm([
        _response(tool_calls=[_tool_call("a", "read_current_corpus", {})]),
        _response(content="first"),
        _response(tool_calls=[_tool_call("b", "read_current_corpus", {})]),
        _response(content="second"),
    ])

    _post("first question", corpus="SECRET-MARKER")
    _post("second question")  # no corpus: must not inherit the first request's

    second_tool_content = _tool_messages(fake.requests[3])[0]["content"]
    assert "SECRET-MARKER" not in second_tool_content
    assert "no corpus available" in second_tool_content


def test_request_without_context_still_answers(fake_llm):
    fake_llm([_response(content="hello")])
    body = _post("hi").json()
    assert body == {"ok": True, "reply": "hello", "tool_calls": []}


def test_empty_message_short_circuits(fake_llm):
    # No script installed: proving the guard returns before any LLM call.
    fake_llm([])
    assert _post("   ").json() == {"ok": False, "error": "Empty message."}


# ── The prompt stays static and carries the ontology brief ──────────────────

def test_system_prompt_is_cached_and_carries_the_ontology_brief(fake_llm):
    router = talos_src.routers.agent
    before = router.get_agent_system_prompt()

    fake_llm([_response(content="ok")])
    _post("hi", corpus="MARKER-CORPUS")

    after = router.get_agent_system_prompt()
    assert before == after, "per-request context must not enter the cached prompt"
    assert "MARKER-CORPUS" not in after
    assert "query_discourse_graph" in after
    assert "http://purl.org/ibis#" in after


def test_tools_endpoint_lists_the_discourse_tools():
    body = CLIENT.get("/api/agent/tools").json()
    names = {tool["name"] for tool in body["tools"]}
    assert {"read_current_corpus", "query_discourse_graph",
            "describe_graph"} <= names
