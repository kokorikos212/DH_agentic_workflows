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


class _ScriptedStream:
    """A completion in the OpenAI streaming chunk shape.

    The loop consumes ``stream=True`` completions so a pause can close the
    HTTP response mid-generation; the script therefore yields deltas and is
    also a context-manager-ish stream with a ``close`` the loop calls.
    """

    def __init__(self, deltas):
        self.chunks = [SimpleNamespace(
            choices=[SimpleNamespace(delta=delta)]) for delta in deltas]
        self.closed = False

    def __iter__(self):
        return iter(self.chunks)

    def close(self):
        self.closed = True


def _response(content=None, tool_calls=None):
    deltas = []
    if content is not None:
        deltas.append(SimpleNamespace(content=content, tool_calls=None))
    for index, call in enumerate(tool_calls or []):
        deltas.append(SimpleNamespace(content=None, tool_calls=[
            SimpleNamespace(index=index, id=call.id,
                            function=call.function)]))
    if not deltas:
        deltas.append(SimpleNamespace(content=None, tool_calls=None))
    return _ScriptedStream(deltas)


class FakeOpenAI:
    """Scripted ``openai.OpenAI``: one response per call, all calls recorded."""

    def __init__(self, script):
        self.script = list(script)
        self.requests = []
        outer = self

        class _Completions:
            def create(self, **kwargs):
                outer.requests.append(kwargs)
                item = outer.script.pop(0)
                if isinstance(item, Exception):
                    raise item
                return item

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


def test_active_experiment_context_reaches_the_model(fake_llm):
    fake = fake_llm([_response(content="Context received.")])

    body = _post(
        "use the schema I am looking at",
        active_schema="EXPERIMENTS/Schemas/triad.canvas",
        active_canvas="Workflows/triad.canvas",
    ).json()

    assert body["ok"] is True
    system_messages = [
        message["content"] for message in fake.requests[0]["messages"]
        if message.get("role") == "system"
    ]
    context = "\n".join(system_messages)
    assert "active saved schema: EXPERIMENTS/Schemas/triad.canvas" in context
    assert "active Obsidian canvas: Workflows/triad.canvas" in context


def test_agent_only_carries_two_previous_messages(fake_llm):
    fake = fake_llm([_response(content="ok")])
    history = [
        {"role": "user", "content": "ancient-user"},
        {"role": "assistant", "content": "ancient-assistant"},
        {"role": "user", "content": "older-user"},
        {"role": "assistant", "content": "older-assistant"},
        {"role": "user", "content": "older-user-2"},
        {"role": "assistant", "content": "older-assistant-2"},
        {"role": "user", "content": "second-last"},
        {"role": "assistant", "content": "last"},
    ]

    body = _post("current question", history=history).json()

    assert body["ok"] is True
    sent = [
        message["content"]
        for message in fake.requests[0]["messages"]
        if message.get("role") in ("user", "assistant")
    ]
    assert sent == ["second-last", "last", "current question"]
    assert "ancient-user" not in " ".join(
        message.get("content") or ""
        for message in fake.requests[0]["messages"])


def test_old_tool_results_are_compacted_before_the_model_call():
    from talos_src.routers.agent import (
        TOOL_CONTEXT_BUDGET_CHARS,
        _fit_tool_results,
    )
    messages = [{"role": "system", "content": "system"}]
    messages.extend(
        {"role": "tool", "content": "x" * 4000} for _ in range(16))

    _fit_tool_results(messages)

    assert len(messages[-1]["content"]) == 4000
    assert len(messages[0]["content"]) < 4000
    non_system = sum(
        len(message["content"]) for message in messages[1:]
    )
    assert non_system <= TOOL_CONTEXT_BUDGET_CHARS + 50


def test_tool_iteration_budget_is_double_the_previous_limit():
    from talos_src.routers.agent import MAX_TOOL_ITERATIONS
    assert MAX_TOOL_ITERATIONS == 16


def test_grounding_flags_an_unsupported_action_claim(fake_llm):
    fake_llm([_response(content="I deleted scale_free-deadbeef.")])

    body = _post("delete scale_free-deadbeef", ).json()

    assert body["ok"] is True
    assert body["grounding"]["ok"] is False
    assert body["grounding"]["severe"] is True
    assert any("no successful delete tool" in warning
               for warning in body["grounding"]["warnings"])


def test_grounding_accepts_a_navigation_backed_claim(fake_llm):
    fake_llm([
        _response(tool_calls=[_tool_call(
            "c1", "open_view", {"kind": "experiment_tab", "tab": "reports"})]),
        _response(content="The Reports tab is now open."),
    ])

    body = _post("open the reports tab").json()

    assert body["ok"] is True
    assert body["grounding"]["ok"] is True
    assert body["ui_actions"] == [
        {"kind": "experiment_tab", "tab": "reports"}]


def test_open_view_action_reaches_the_final_envelope(fake_llm):
    fake_llm([
        _response(tool_calls=[_tool_call(
            "c1", "open_view", {"kind": "screen", "screen": 4})]),
        _response(content="Opened the Studio."),
    ])

    body = _post("show me the Studio").json()

    assert body["ok"] is True
    assert body["ui_actions"] == [{"kind": "screen", "screen": 4}]


def test_request_without_context_still_answers(fake_llm):
    fake_llm([_response(content="hello")])
    body = _post("hi").json()
    assert body["ok"] is True
    assert body["reply"] == "hello"
    assert body["tool_calls"] == []
    assert [entry["kind"] for entry in body["telemetry"]] == ["llm", "reply"]


# ── Telemetry: the run trace the SPA shows in the collapsed log ────────────

def test_telemetry_records_llm_tool_and_reply_timings(fake_llm):
    fake_llm([
        _response(tool_calls=[_tool_call("c1", "read_current_corpus", {})]),
        _response(content="done"),
    ])

    body = _post("what does the text say?", corpus="MARKER").json()

    telemetry = body["telemetry"]
    assert [entry["kind"] for entry in telemetry] == [
        "llm", "tool", "llm", "reply"]
    first_llm, tool, second_llm, reply = telemetry
    assert first_llm["iteration"] == 1
    from src.llm import resolve_llm_target
    assert first_llm["model"] == resolve_llm_target(
        "u", require_tools=True).model
    assert first_llm["tool_calls"] == 1
    assert first_llm["seconds"] >= 0
    assert tool["iteration"] == 1
    assert tool["tool"] == "read_current_corpus"
    assert tool["status"] == "done"
    assert tool["seconds"] >= 0
    assert second_llm["iteration"] == 2
    assert second_llm["tool_calls"] == 0
    assert reply["seconds"] >= 0
    assert reply["chars"] == len("done")


def test_telemetry_records_a_failed_tool(fake_llm):
    fake = fake_llm([
        _response(tool_calls=[_tool_call("c1", "no_such_tool", {})]),
        _response(content="ok"),
    ])

    body = _post("run the missing tool").json()

    tool = [entry for entry in body["telemetry"]
            if entry["kind"] == "tool"][0]
    assert tool["tool"] == "no_such_tool"
    assert tool["status"] == "error"
    assert "Unknown tool" in _tool_messages(fake.requests[1])[0]["content"]


def test_telemetry_keeps_partial_history_when_the_llm_fails(fake_llm):
    fake_llm([RuntimeError("upstream 502")])

    body = _post("hi").json()

    assert body["ok"] is False
    assert "upstream 502" in body["error"]
    assert body["tool_calls"] == []
    error = body["telemetry"][-1]
    assert error["kind"] == "error"
    assert error["iteration"] == 1
    assert error["seconds"] >= 0
    assert "upstream 502" in error["message"]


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


def test_system_prompt_points_the_agent_at_the_source_scope():
    """The agent can audit the tools it was given instead of inferring their
    behavior from descriptions alone."""
    prompt = talos_src.routers.agent.get_agent_system_prompt()
    assert 'list_directory(scope="source"' in prompt
    assert 'read_file(scope="source"' in prompt
    assert "parliament_scraper.py" in prompt


def test_read_file_intercepts_the_real_source_through_the_registry(fake_llm):
    """A read_file tool call from the model reaches the real scraper source
    through FastAPI's threadpool and the studio registry."""
    fake = fake_llm([
        _response(tool_calls=[_tool_call("c1", "read_file", {
            "path": "src/core/discourse_graph/EXPERIMENTS/"
                    "parliamentary_connection_test/parliament_scraper.py",
            "scope": "source",
            "max_lines": 3,
        })]),
        _response(content="The scraper is readable."),
    ])

    body = _post("read the parliament scraper source").json()

    assert body["ok"] is True
    tool_content = _tool_messages(fake.requests[1])[0]["content"]
    assert "Hellenic Parliament" in tool_content
    assert body["tool_calls"][0]["tool"] == "read_file"
    assert body["tool_calls"][0]["status"] == "done"


def test_tool_result_job_id_is_exposed_to_the_spa(fake_llm, monkeypatch):
    """A tool that starts a managed job returns {"job_id": …}; the SPA uses
    the log entry to follow it without parsing the model's prose."""
    monkeypatch.setattr(
        talos_src.core.agent.registry.TOOL_REGISTRY, "dispatch",
        lambda name, user, project, arguments: json.dumps(
            {"ok": True, "job_id": "job-42"}))
    fake_llm([
        _response(tool_calls=[_tool_call(
            "c1", "start_collection_download", {"plan_id": "p1"})]),
        _response(content="started"),
    ])

    body = _post("start the download").json()

    assert body["ok"] is True
    assert body["tool_calls"] == [{
        "tool": "start_collection_download",
        "details": str({"plan_id": "p1"})[:200],
        "status": "done",
        "job_id": "job-42",
    }]


def test_tools_endpoint_lists_the_discourse_tools():
    body = CLIENT.get("/api/agent/tools").json()
    names = {tool["name"] for tool in body["tools"]}
    assert {"read_current_corpus", "query_discourse_graph",
            "describe_graph"} <= names
