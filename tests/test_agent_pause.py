"""Pause/cancel tests for the streamed agent loop.

The model here is a real local HTTP server speaking the OpenAI streaming
protocol; only the key lookup is stubbed. Interruption is therefore a real
network event: pausing a completion must close the HTTP response instead of
reading it to the end, and a tool already running must be allowed to finish
before the loop stops. That is the "pending complete tool pause" state the
dashboard shows.
"""

import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from queue import Queue

import httpx
import pytest
import uvicorn
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app import app, talos_src  # noqa: E402

import src.auth_keys  # noqa: E402,F401 — the patched lookup target
from src.config import config  # noqa: E402
from talos_src.core.agent import runs as agent_runs  # noqa: E402
from talos_src.core.agent.telemetry import TelemetryCollector  # noqa: E402
from talos_src.routers.agent import _run_agent  # noqa: E402

CLIENT = TestClient(app)

PAYLOAD = {"message": "hello", "user_id": "u", "project_id": "p"}


# ── A local OpenAI-compatible streaming server ──────────────────────────────

def _chunk(delta, finish_reason=None, delay=0.0):
    return {
        "id": "chatcmpl-fake",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "fake-model",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
        "_delay": delay,
    }


def _text_chunk(text, delay=0.0):
    return _chunk({"content": text}, delay=delay)


def _tool_chunk(index, call_id, name, arguments, delay=0.0):
    return _chunk({
        "tool_calls": [{
            "index": index,
            "id": call_id,
            "type": "function",
            "function": {"name": name, "arguments": json.dumps(arguments)},
        }],
    }, delay=delay)


def _end_chunk(finish_reason="stop"):
    return _chunk({}, finish_reason=finish_reason)


class FakeLLM:
    """One scripted SSE plan per request; records aborts and call count."""

    class _Server(ThreadingHTTPServer):
        daemon_threads = True

    def __init__(self):
        self.plans: Queue = Queue()
        self.requests = []
        self.chunks_sent = 0
        self.disconnects = 0
        self._lock = threading.Lock()
        self._httpd = self._Server(("127.0.0.1", 0), self._make_handler())
        self._thread = threading.Thread(
            target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        self.base_url = (f"http://127.0.0.1:"
                         f"{self._httpd.server_port}/v1")

    def script(self, plan):
        self.plans.put(plan)

    def close(self):
        self._httpd.shutdown()
        self._httpd.server_close()

    def _make_handler(self):
        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                return

            def do_POST(self):
                length = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(length) or b"{}")
                with outer._lock:
                    outer.requests.append(body)
                try:
                    plan = outer.plans.get(timeout=10)
                except Exception:
                    self.send_response(500)
                    self.end_headers()
                    return

                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                try:
                    for chunk in plan:
                        delay = chunk.get("_delay", 0.0)
                        payload = {k: v for k, v in chunk.items()
                                   if k != "_delay"}
                        self.wfile.write(
                            f"data: {json.dumps(payload)}\n\n".encode())
                        self.wfile.flush()
                        with outer._lock:
                            outer.chunks_sent += 1
                        if delay:
                            time.sleep(delay)
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    with outer._lock:
                        outer.disconnects += 1
                finally:
                    self.close_connection = True

        return Handler


@pytest.fixture
def fake_llm(monkeypatch):
    server = FakeLLM()
    monkeypatch.setattr(config, "llm_base_url", server.base_url)
    monkeypatch.setattr(config, "llm_api_key", "test-key")
    monkeypatch.setattr(config, "llm_model", "fake-model")
    monkeypatch.setattr(config, "llm_provider", "deepseek")
    monkeypatch.setattr("src.auth_keys.resolve_api_key",
                        lambda *args, **kwargs: "test-key")
    monkeypatch.setattr("src.auth_keys.resolve_llm_provider",
                        lambda *args, **kwargs: "deepseek")
    try:
        yield server
    finally:
        server.close()


@pytest.fixture(scope="module")
def live_app():
    """Serve the FastAPI app over real HTTP for the streaming test.

    Starlette's ``TestClient`` (0.37) buffers the entire response body, so a
    pause posted after the ``start`` envelope would be handled only once the
    stream had already finished. Uvicorn delivers each line as it is
    yielded — the same transport the SPA talks to.
    """
    server = uvicorn.Server(uvicorn.Config(
        app, host="127.0.0.1", port=0, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 10
    while not server.started and time.time() < deadline:
        time.sleep(0.02)
    assert server.started, "the test app never started"
    port = server.servers[0].sockets[0].getsockname()[1]
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(10)


def _wait_for(predicate, timeout=5.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return False


def _consume_stream(base_url, path, payload):
    """Read a whole NDJSON agent stream over real HTTP."""
    envelopes = []
    with httpx.Client(base_url=base_url, timeout=15) as client:
        with client.stream("POST", path, json=payload) as response:
            assert response.status_code == 200
            for line in response.iter_lines():
                if line:
                    envelopes.append(json.loads(line))
    return envelopes


# ── The registry ────────────────────────────────────────────────────────────

def test_pause_request_targets_only_registered_runs():
    event = agent_runs.register_run("cell-registry")
    try:
        assert event.is_set() is False
        assert agent_runs.request_pause("cell-registry") is True
        assert event.is_set() is True
        assert agent_runs.request_pause("not-a-run") is False
    finally:
        agent_runs.release_run("cell-registry")
    assert agent_runs.request_pause("cell-registry") is False


def test_pause_endpoint_sets_the_registered_run():
    event = agent_runs.register_run("cell-http")
    try:
        accepted = CLIENT.post(
            "/api/agent/pause", json={"cell_id": "cell-http"})
        assert accepted.json() == {
            "ok": True, "cell_id": "cell-http", "status": "pause-pending"}
        assert event.is_set() is True

        missing = CLIENT.post(
            "/api/agent/pause", json={"cell_id": "not-a-run"}).json()
        assert missing["ok"] is False

        empty = CLIENT.post("/api/agent/pause", json={}).json()
        assert empty["ok"] is False
    finally:
        agent_runs.release_run("cell-http")


# ── The loop ────────────────────────────────────────────────────────────────

def test_pause_before_start_makes_no_model_call(fake_llm):
    event = agent_runs.register_run("cell-pre")
    event.set()
    collector = TelemetryCollector(task_description="pre-paused")
    try:
        result = _run_agent(dict(PAYLOAD), collector, pause_event=event)
    finally:
        agent_runs.release_run("cell-pre")

    assert result["paused"] is True
    assert result["reply"] == "Paused by user."
    assert collector.trace.status == "paused"
    assert fake_llm.requests == []


def test_pause_mid_completion_closes_the_model_stream(fake_llm):
    # A long, slow completion: without interruption this would run for ~2 s.
    fake_llm.script(
        [_text_chunk(f"token-{i} ", delay=0.08) for i in range(25)]
        + [_end_chunk()])
    event = agent_runs.register_run("cell-mid")
    collector = TelemetryCollector(task_description="mid-stream")
    outcome = {}

    def run():
        outcome["result"] = _run_agent(
            dict(PAYLOAD), collector, pause_event=event)

    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    try:
        assert _wait_for(lambda: fake_llm.chunks_sent >= 2), \
            "the model stream never started"
        assert agent_runs.request_pause("cell-mid") is True
        worker.join(5)
    finally:
        agent_runs.release_run("cell-mid")

    assert not worker.is_alive()
    assert outcome["result"]["paused"] is True
    assert collector.trace.status == "paused"
    # The response was closed rather than drained to its 26th SSE event.
    assert fake_llm.chunks_sent < 26
    assert _wait_for(lambda: fake_llm.disconnects >= 1, timeout=3), \
        "the fake model never saw the client hang up"


def test_pause_lets_the_running_tool_finish_and_skips_the_next(fake_llm, monkeypatch):
    started = threading.Event()
    release = threading.Event()
    called = []

    def slow_tool(**kwargs):
        called.append("slow")
        started.set()
        assert release.wait(5), "the test never released the slow tool"
        return '{"ok": true, "finished": true}'

    def second_tool(**kwargs):
        called.append("second")
        return "{}"

    monkeypatch.setattr(
        "src.pipeline._build_tool_map",
        lambda *args, **kwargs: {"slow_tool": slow_tool,
                                 "second_tool": second_tool})
    fake_llm.script([
        _tool_chunk(0, "call-slow", "slow_tool", {}),
        _tool_chunk(1, "call-next", "second_tool", {}),
        _end_chunk("tool_calls"),
    ])

    event = agent_runs.register_run("cell-tool")
    collector = TelemetryCollector(task_description="tool-in-flight")
    outcome = {}

    def run():
        outcome["result"] = _run_agent(
            dict(PAYLOAD), collector, pause_event=event)

    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    try:
        assert started.wait(5), "the slow tool never started"
        assert agent_runs.request_pause("cell-tool") is True
        # Pause is pending while the in-flight tool is still running.
        time.sleep(0.1)
        assert worker.is_alive()
        assert collector.trace.status == "running"
        release.set()
        worker.join(5)
    finally:
        release.set()
        agent_runs.release_run("cell-tool")

    assert not worker.is_alive()
    result = outcome["result"]
    assert result["paused"] is True
    assert result["reply"] == "Paused by user."
    assert collector.trace.status == "paused"
    # The running tool completed and was recorded; the queued one never began.
    assert called == ["slow"]
    assert [call["tool"] for call in result["tool_calls"]] == ["slow_tool"]
    assert len(fake_llm.requests) == 1
    # The queued call is checkpointed so Continue can run it, not forget it.
    saved = agent_runs.take_paused_state(collector.cell_id)
    assert saved is not None
    assert [call["name"] for call in saved.pending_tool_calls] == [
        "second_tool"]


def test_stream_endpoint_pause_reaches_the_final_envelope(fake_llm, live_app):
    # Slow enough that the pause request lands before the completion can end.
    fake_llm.script(
        [_text_chunk(f"token-{i} ", delay=0.08) for i in range(25)]
        + [_end_chunk()])
    envelopes = []
    done = threading.Event()
    pause_reply = {}

    def consume():
        # Separate clients: the pause must not wait behind the open stream.
        with httpx.Client(base_url=live_app, timeout=15) as stream_client, \
                httpx.Client(base_url=live_app, timeout=15) as control:
            with stream_client.stream("POST", "/api/agent/stream",
                                      json=dict(PAYLOAD)) as response:
                for line in response.iter_lines():
                    if not line:
                        continue
                    envelope = json.loads(line)
                    envelopes.append(envelope)
                    if envelope["type"] == "start":
                        pause_reply.update(control.post(
                            "/api/agent/pause",
                            json={"cell_id": envelope["cell_id"]}).json())
                    elif envelope["type"] == "final":
                        done.set()

    reader = threading.Thread(target=consume, daemon=True)
    reader.start()
    assert done.wait(10), "the stream never produced a paused final"
    reader.join(5)

    assert pause_reply["ok"] is True
    final = envelopes[-1]
    assert final["type"] == "final"
    assert final["status"] == "paused"
    assert final["paused"] is True
    assert final["reply"] == "Paused by user."
    # Once the final envelope is out, the run is no longer registered.
    assert CLIENT.post("/api/agent/pause",
                       json={"cell_id": final["cell_id"]}).json()["ok"] is False


# ── Continue: re-entering the paused loop ───────────────────────────────────

def test_continue_runs_the_queued_tools_and_finishes(
        fake_llm, monkeypatch, live_app):
    """Pause mid-batch over real HTTP, then Continue over real HTTP.

    A pause between tool calls keeps the batch. Continue must execute the
    queued call and only then ask the model for the next step — not re-plan
    from the start, and not drop the call the model already requested.
    """
    started = threading.Event()
    release = threading.Event()
    pause_posted = threading.Event()
    called = []

    def slow_tool(**kwargs):
        called.append("slow")
        started.set()
        assert release.wait(5), "the test never released the slow tool"
        return '{"ok": true, "finished": true}'

    def second_tool(**kwargs):
        called.append("second")
        return '{"ok": true, "second": true}'

    monkeypatch.setattr(
        "src.pipeline._build_tool_map",
        lambda *args, **kwargs: {"slow_tool": slow_tool,
                                 "second_tool": second_tool})
    fake_llm.script([
        _tool_chunk(0, "call-slow", "slow_tool", {}),
        _tool_chunk(1, "call-next", "second_tool", {}),
        _end_chunk("tool_calls"),
    ])
    fake_llm.script([
        _text_chunk("Finished after resume."),
        _end_chunk(),
    ])

    envelopes = []
    pause_reply = {}
    done = threading.Event()

    def consume():
        # Separate clients: the pause must not wait behind the open stream.
        with httpx.Client(base_url=live_app, timeout=15) as stream_client, \
                httpx.Client(base_url=live_app, timeout=15) as control:
            with stream_client.stream("POST", "/api/agent/stream",
                                      json=dict(PAYLOAD)) as response:
                for line in response.iter_lines():
                    if not line:
                        continue
                    envelope = json.loads(line)
                    envelopes.append(envelope)
                    if envelope["type"] == "telemetry":
                        event = envelope["event"]
                        if (event["event_type"] == "tool_call"
                                and event["label"] == "slow_tool"):
                            # The slow tool is blocked; the pause lands while
                            # it runs, so the queued call cannot have begun.
                            pause_reply.update(control.post(
                                "/api/agent/pause",
                                json={"cell_id": envelope["cell_id"]}).json())
                            pause_posted.set()
                    elif envelope["type"] == "final":
                        done.set()

    reader = threading.Thread(target=consume, daemon=True)
    reader.start()
    try:
        assert started.wait(5), "the slow tool never started"
        assert pause_posted.wait(5), "the pause was never accepted"
        release.set()
        assert done.wait(10), "the paused stream never produced a final"
        reader.join(5)
    finally:
        release.set()

    paused_final = envelopes[-1]
    assert pause_reply["ok"] is True
    assert paused_final["type"] == "final"
    assert paused_final["status"] == "paused"
    assert called == ["slow"]
    paused_cell = paused_final["cell_id"]

    continuation = _consume_stream(
        live_app, "/api/agent/continue/stream",
        {"cell_id": paused_cell})

    start, final = continuation[0], continuation[-1]
    assert start["type"] == "start"
    assert start["cell_id"] != paused_cell  # its own live run
    assert final["type"] == "final"
    assert final["ok"] is True
    assert final["reply"] == "Finished after resume."
    assert called == ["slow", "second"]  # queued exactly once
    assert [call["tool"] for call in final["tool_calls"]] == [
        "slow_tool", "second_tool"]
    assert any(event["label"] == "Resumed after pause"
               for event in final["events"])

    # The model's next step saw both tool results and was called only once:
    # the continuation executed the queue instead of re-planning.
    assert len(fake_llm.requests) == 2
    tool_messages = [
        message for message in fake_llm.requests[1]["messages"]
        if message.get("role") == "tool"
    ]
    assert {message["tool_call_id"] for message in tool_messages} == {
        "call-slow", "call-next"}


def test_continue_after_a_mid_completion_pause_reuses_the_context(
        fake_llm, live_app):
    fake_llm.script(
        [_text_chunk(f"token-{i} ", delay=0.08) for i in range(25)]
        + [_end_chunk()])
    fake_llm.script([
        _text_chunk("Recovered from the pause."),
        _end_chunk(),
    ])

    event = agent_runs.register_run("cell-continue-mid")
    collector = TelemetryCollector(task_description="resume mid-stream")
    outcome = {}

    def run():
        outcome["result"] = _run_agent(
            dict(PAYLOAD), collector, pause_event=event)

    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    try:
        assert _wait_for(lambda: fake_llm.chunks_sent >= 2), \
            "the model stream never started"
        assert agent_runs.request_pause("cell-continue-mid") is True
        worker.join(5)
    finally:
        agent_runs.release_run("cell-continue-mid")
    assert outcome["result"]["paused"] is True
    first_messages = fake_llm.requests[0]["messages"]

    envelopes = _consume_stream(
        live_app, "/api/agent/continue/stream",
        {"cell_id": collector.cell_id})
    final = envelopes[-1]
    assert final["ok"] is True
    assert final["reply"] == "Recovered from the pause."

    # The interrupted completion was discarded; the continuation re-asks with
    # exactly the same conversation — no duplicated user turn, no lost prompt.
    assert len(fake_llm.requests) == 2
    assert fake_llm.requests[1]["messages"] == first_messages

    # The paused checkpoint is single-use: a second Continue is a clear error,
    # not a second run.
    again = _consume_stream(
        live_app, "/api/agent/continue/stream",
        {"cell_id": collector.cell_id})
    assert len(again) == 1
    assert again[0]["type"] == "final"
    assert again[0]["ok"] is False
    assert "No paused run" in again[0]["error"]
    assert len(fake_llm.requests) == 2


def test_continue_without_a_paused_run_is_rejected(fake_llm, live_app):
    missing_id = _consume_stream(
        live_app, "/api/agent/continue/stream", {})
    assert len(missing_id) == 1
    assert missing_id[0]["ok"] is False
    assert missing_id[0]["error"] == "Missing cell_id."

    unknown = _consume_stream(
        live_app, "/api/agent/continue/stream",
        {"cell_id": "cell-never-paused"})
    assert len(unknown) == 1
    assert unknown[0]["type"] == "final"
    assert unknown[0]["ok"] is False
    assert "No paused run" in unknown[0]["error"]
    assert unknown[0]["status"] == "failed"
    assert fake_llm.requests == []
