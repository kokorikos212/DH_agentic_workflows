"""Per-turn agent telemetry cells: the collector, its wire shape, and the
newline-delimited JSON stream the SPA consumes.

The collector is the server half of the chat's collapsible "Thought &amp;
Telemetry Cell": every LLM call, tool invocation, tool result, warning and
failure is appended with an elapsed time, and the same events are pushed to
subscribers while the run is still executing. ``POST /api/agent/stream``
returns those events as NDJSON lines so the cell updates live instead of
appearing only after the reply.

The scripted LLM here drives the endpoint protocol. The live call to the real
DeepSeek API is in ``scripts/e2e_live_agent_telemetry.py``; the browser cell
is exercised in ``scripts/e2e_live_agent_cell.py``.
"""

import json
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app import app  # noqa: E402

CLIENT = TestClient(app)


# ── Wire/collector contract ─────────────────────────────────────────────────

def _collector():
    from talos_src.core.agent.telemetry import TelemetryCollector

    return TelemetryCollector(
        agent_id="talos-agent", task_description="Download session 14/08/2015")


def test_collector_orders_events_and_carries_cell_identity():
    collector = _collector()

    first = collector.emit("thought", "Goal received", {"message": "hi"})
    second = collector.emit(
        "tool_call", "parliament_get_document", {"ada": "0Ζ-033Ζ"})

    assert collector.cell_id.startswith("cell-")
    assert first.task_id == collector.cell_id
    assert first.agent_id == "talos-agent"
    assert first.elapsed_ms >= 0
    assert second.elapsed_ms >= first.elapsed_ms
    assert [event.event_type.value for event in collector.trace.events] == [
        "thought", "tool_call"]


def test_event_dict_matches_the_stream_contract():
    collector = _collector()
    collector.emit("warning", "Scanned page", {"page": 11})

    payload = collector.trace.events[0].to_dict()

    assert set(payload) == {
        "timestamp", "agent_id", "task_id", "event_type", "label",
        "detail", "elapsed_ms"}
    assert payload["event_type"] == "warning"
    assert payload["label"] == "Scanned page"
    assert payload["detail"] == {"page": 11}
    assert payload["task_id"] == collector.cell_id
    assert isinstance(payload["elapsed_ms"], float)


def test_collector_pushes_events_to_subscribers_while_running():
    collector = _collector()
    seen = []
    collector.subscribe(seen.append)

    collector.emit("tool_call", "read_current_corpus", {})
    collector.emit("tool_result", "read_current_corpus", {"status": "done"})

    assert [event.label for event in seen] == [
        "read_current_corpus", "read_current_corpus"]


def test_emit_event_is_a_noop_outside_a_run():
    from talos_src.core.agent.telemetry import emit_event

    assert emit_event("metric", "not running") is None


def test_bound_collector_receives_low_level_tool_events():
    from talos_src.core.agent.telemetry import (
        bind_collector,
        emit_event,
        unbind_collector,
    )

    collector = _collector()
    token = bind_collector(collector)
    try:
        event = emit_event("metric", "pdftotext extracted text",
                           {"pages": 63, "chars": 4200})
    finally:
        unbind_collector(token)

    assert event is collector.trace.events[0]
    assert event.event_type.value == "metric"
    assert event.detail["pages"] == 63


def test_low_level_events_from_a_worker_thread_do_not_leak():
    """The stream runs the agent in its own thread; the context is bound
    there and reset when the run ends."""
    from talos_src.core.agent.telemetry import (
        bind_collector,
        emit_event,
        unbind_collector,
    )

    collector = _collector()
    finished = threading.Event()

    def worker():
        token = bind_collector(collector)
        try:
            emit_event("warning", "worker warning", {"thread": "worker"})
        finally:
            unbind_collector(token)
            finished.set()

    thread = threading.Thread(target=worker)
    thread.start()
    thread.join(timeout=5)
    assert finished.is_set()

    assert [event.label for event in collector.trace.events] == [
        "worker warning"]
    assert emit_event("warning", "main thread") is None


def test_detail_is_bounded_and_json_safe():
    collector = _collector()
    event = collector.emit("tool_result", "payload", {
        "text": "x" * 5000,
        "path": Path("/tmp/example.pdf"),
        "nested": {"count": 2, "items": list(range(30))},
    })

    detail = event.to_dict()["detail"]
    assert len(detail["text"]) <= 1200
    assert isinstance(detail["path"], str)
    assert len(detail["nested"]["items"]) <= 12
    # The bounded copy must be serialisable.
    json.dumps(event.to_dict())


def test_finish_records_status_and_total_duration():
    collector = _collector()
    collector.emit("thought", "Goal received", {})
    collector.finish("completed")

    trace = collector.trace.to_dict()
    assert trace["status"] == "completed"
    assert trace["session_id"] == collector.cell_id
    assert trace["agent_name"] == "talos-agent"
    assert trace["task_description"] == "Download session 14/08/2015"
    assert trace["total_duration_ms"] >= 0
    assert len(trace["events"]) == 1


def test_elapsed_offset_keeps_a_resumed_cells_clock_running():
    """A continued run's first event must not jump back to 0 ms."""
    from talos_src.core.agent.telemetry import TelemetryCollector

    collector = TelemetryCollector(
        task_description="resumed", elapsed_offset=2.0)
    event = collector.emit("thought", "Resumed after pause", {})

    assert event.elapsed_ms >= 2000


# ── Streaming endpoint (scripted LLM) ───────────────────────────────────────

def _tool_call(call_id, name, arguments):
    return SimpleNamespace(
        id=call_id,
        function=SimpleNamespace(name=name,
                                 arguments=json.dumps(arguments)))


class _ScriptedStream:
    """A completion in the OpenAI streaming chunk shape (see the loop)."""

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


def _stream(payload):
    with CLIENT.stream("POST", "/api/agent/stream", json=payload) as response:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith(
            "application/x-ndjson")
        return [json.loads(line) for line in response.iter_lines() if line]


def test_stream_emits_start_telemetry_and_final(fake_llm):
    fake_llm([
        _response(tool_calls=[_tool_call("c1", "read_current_corpus", {})]),
        _response(content="The marker is 42."),
    ])

    lines = _stream({
        "message": "what does the corpus say?",
        "user_id": "u", "project_id": "p", "corpus": "MARKER-42",
    })

    assert lines[0]["type"] == "start"
    assert lines[0]["cell_id"].startswith("cell-")
    assert lines[0]["task_description"] == "what does the corpus say?"
    assert lines[-1]["type"] == "final"

    streamed = [line["event"] for line in lines
                if line["type"] == "telemetry"]
    assert [event["event_type"] for event in streamed] == [
        "thought",       # goal received
        "metric",        # LLM call 1
        "tool_call",     # read_current_corpus
        "tool_result",   # read_current_corpus done
        "metric",        # LLM call 2
        "metric",        # run complete
    ]
    assert streamed[0]["label"] == "Goal received"
    assert streamed[2]["label"] == "read_current_corpus"
    assert streamed[2]["detail"]["arguments"] == {}
    assert streamed[3]["detail"]["status"] == "done"
    assert "MARKER-42" in streamed[3]["detail"]["preview"]

    final = lines[-1]
    assert final["ok"] is True
    assert final["status"] == "completed"
    assert final["reply"] == "The marker is 42."
    assert final["cell_id"] == lines[0]["cell_id"]
    assert [event["event_type"] for event in final["events"]] == [
        event["event_type"] for event in streamed]
    assert final["trace"]["status"] == "completed"
    assert final["total_duration_ms"] >= 0


def test_stream_reports_tool_failure_as_a_red_result(fake_llm):
    fake_llm([
        _response(tool_calls=[_tool_call("c1", "no_such_tool", {})]),
        _response(content="The tool was unavailable."),
    ])

    lines = _stream({"message": "run it", "user_id": "u", "project_id": "p"})

    streamed = [line["event"] for line in lines
                if line["type"] == "telemetry"]
    result = [event for event in streamed
              if event["event_type"] == "tool_result"][0]
    assert result["detail"]["status"] == "error"
    assert "Unknown tool" in result["detail"]["preview"]
    assert lines[-1]["status"] == "completed"


def test_stream_reports_llm_failure_as_a_failed_final(fake_llm):
    fake_llm([RuntimeError("upstream 502")])

    lines = _stream({"message": "hi", "user_id": "u", "project_id": "p"})

    assert lines[-1]["type"] == "final"
    assert lines[-1]["ok"] is False
    assert lines[-1]["status"] == "failed"
    assert "upstream 502" in lines[-1]["error"]
    errors = [line["event"] for line in lines
              if line["type"] == "telemetry"
              and line["event"]["event_type"] == "error"]
    assert errors and "upstream 502" in errors[-1]["detail"]["error"]


def test_stream_empty_message_is_a_final_error(fake_llm):
    fake_llm([])

    lines = _stream({"message": "   ", "user_id": "u", "project_id": "p"})

    assert len(lines) == 1
    assert lines[0]["type"] == "final"
    assert lines[0]["ok"] is False
    assert lines[0]["error"] == "Empty message."


def test_json_endpoint_also_carries_the_enriched_events(fake_llm):
    fake_llm([_response(content="hello")])

    body = CLIENT.post("/api/agent", json={
        "message": "hi", "user_id": "u", "project_id": "p"}).json()

    assert body["ok"] is True
    assert body["cell_id"].startswith("cell-")
    assert [event["event_type"] for event in body["events"]] == [
        "thought", "metric", "metric"]
    # The legacy trace the SPA already understood is still present.
    assert [entry["kind"] for entry in body["telemetry"]] == ["llm", "reply"]
