"""A real loopback OpenAI-compatible server for deliberation tests.

The server speaks HTTP on a loopback socket and a test points a real
``openai.OpenAI`` client at :attr:`LoopbackServer.base_url`; nothing here
patches the SDK. That keeps transport behavior honest: a non-200 status
surfaces as ``openai.APIStatusError`` and a closed connection surfaces as
``openai.APIConnectionError``, exactly as they would against a provider.

Delays, gates, drops and per-call statuses let a test hold one active turn
(the browser test), omit usage from one observer call, or fail a family of
calls without touching the engine.
"""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Dict, Iterator, List, Optional

__all__ = ["LoopbackServer", "LoopbackState"]

_CHAT_PATH = "/v1/chat/completions"
_CHAT_PATH_BARE = "/chat/completions"
_OBSERVER_MARKER = "MODE: OBSERVER"


class LoopbackState:
    """Mutable knobs and the request log shared with the test thread."""

    def __init__(self) -> None:
        self.requests: List[Dict[str, Any]] = []
        self.active_delay = 0.0
        self.observer_delay = 0.0
        #: Optional ``threading.Event``; blocks an active reply until set.
        self.active_gate: Optional[threading.Event] = None
        #: Zero-based active-call index the gate holds; ``None`` holds every one.
        self.active_gate_at: Optional[int] = None
        self.active_calls = 0
        self.active_status = 200       # non-200 returns an OpenAI error body
        self.observer_status = 200
        #: Reject a request carrying ``response_format`` with a 400, so a
        #: provider without JSON mode exercises the network retry path.
        self.reject_response_format = False
        self.drop_active = False       # close without a response
        self.drop_observer = False
        #: Zero-based observer call index whose ``usage`` object is omitted.
        self.omit_usage_for_observer: Optional[int] = None
        self.active_reply: Callable[[str, int], str] = (
            lambda prompt, n: json.dumps({
                "reply": f"Active claim {n}.",
                "responds_to": ["topic"],
                "relation": "ibis:respondsTo",
            }))
        #: A fixed finish reason or a per-active-call callable. The latter lets
        #: a test cut the first reply ("length") and complete the repair
        #: ("stop") in the same run.
        self.active_finish_reason: (
            Callable[[int], str] | str) = "stop"
        self.observer_reply: Callable[[str, int], str] = (
            lambda prompt, n: json.dumps({
                "stance": "conflict", "note": f"Private note {n}."}))
        self.observer_calls = 0
        #: Optional replacement for a streamed active call's frames. The
        #: callable receives the full request payload and the active-call
        #: index and returns an iterator of ``{"delta": {...}, "finish":
        #: "stop" | "tool_calls" | None}`` items. The iterator may block
        #: between yields, which holds the HTTP response open exactly as a
        #: slow provider does — the browser-proof test uses that to inspect
        #: a reply mid-citation. ``None`` keeps the single-content stream.
        self.stream_frames: Optional[
            Callable[[Dict[str, Any], int],
                     Optional[Iterator[Dict[str, Any]]]]] = None


def _last_user_content(payload: Dict[str, Any]) -> str:
    messages = payload.get("messages")
    if not isinstance(messages, list):
        return ""
    for message in reversed(messages):
        if isinstance(message, dict) and message.get("role") == "user":
            content = message.get("content")
            return content if isinstance(content, str) else ""
    return ""


class _LoopbackHandler(BaseHTTPRequestHandler):
    """One OpenAI-compatible ``POST /chat/completions`` endpoint."""

    protocol_version = "HTTP/1.1"
    server: "_LoopbackHTTPServer"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        # A test server must not spam the suite's captured output.
        pass

    def do_POST(self) -> None:  # noqa: N802 — BaseHTTPRequestHandler API
        if self.path not in (_CHAT_PATH, _CHAT_PATH_BARE):
            self._send_json(404, {"error": {
                "message": f"unknown path {self.path!r}",
                "type": "invalid_request_error", "param": None, "code": None}})
            return
        payload = self._read_payload()
        if payload is None:
            return
        state = self.server.state
        state.requests.append(payload)

        prompt = _last_user_content(payload)
        is_observer = _OBSERVER_MARKER in prompt
        response = self._build_response(state, payload, prompt, is_observer)
        if response is None:  # the requested call closes the connection
            return
        status, body, index = response
        if payload.get("stream"):
            # The persona chat always streams. Serve the same content as an
            # SSE chat-completion stream, so a browser-surface test can point
            # a real SDK at this server the way a deliberation test does.
            if status != 200:
                self._send_json(status, body)
                return
            content = body["choices"][0]["message"]["content"]
            frames = (state.stream_frames(payload, index)
                      if state.stream_frames is not None else None)
            self._send_stream(payload, content, frames)
            return
        self._send_json(status, body)

    # ── request plumbing ────────────────────────────────────────────────────

    def _read_payload(self) -> Optional[Dict[str, Any]]:
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = 0
        try:
            raw = self.rfile.read(length) if length else b""
            payload = json.loads(raw.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            self._send_json(400, {"error": {
                "message": "invalid JSON body",
                "type": "invalid_request_error", "param": None, "code": None}})
            return None
        if not isinstance(payload, dict):
            self._send_json(400, {"error": {
                "message": "request body must be a JSON object",
                "type": "invalid_request_error", "param": None, "code": None}})
            return None
        return payload

    def _build_response(
        self,
        state: LoopbackState,
        payload: Dict[str, Any],
        prompt: str,
        is_observer: bool,
    ) -> Optional[tuple[int, Dict[str, Any], int]]:
        if is_observer:
            index = state.observer_calls
            state.observer_calls += 1
            if state.observer_delay:
                time.sleep(state.observer_delay)
            if state.drop_observer:
                self._drop_connection()
                return None
            if state.observer_status != 200:
                return (*self._error_body(state.observer_status, "observer"),
                        index)
            content = state.observer_reply(prompt, index)
            include_usage = state.omit_usage_for_observer != index
        else:
            index = state.active_calls
            state.active_calls += 1
            if state.active_delay:
                time.sleep(state.active_delay)
            gate = state.active_gate
            if gate is not None and (
                    state.active_gate_at is None or state.active_gate_at == index):
                gate.wait()
            if state.drop_active:
                self._drop_connection()
                return None
            if (state.reject_response_format
                    and payload.get("response_format") is not None):
                return (400, {"error": {
                    "message": "response_format is not supported by this "
                               "provider",
                    "type": "invalid_request_error",
                    "param": "response_format", "code": None}}, index)
            if state.active_status != 200:
                return (*self._error_body(state.active_status, "active"), index)
            content = state.active_reply(prompt, index)
            include_usage = True
        finish_reason = "stop"
        if not is_observer:
            configured = state.active_finish_reason
            finish_reason = (configured(index) if callable(configured)
                             else str(configured))
        return (200,
                self._completion_body(
                    payload, content, include_usage, finish_reason),
                index)

    @staticmethod
    def _completion_body(
        payload: Dict[str, Any], content: str, include_usage: bool,
        finish_reason: str = "stop",
    ) -> Dict[str, Any]:
        prompt_text = json.dumps(payload.get("messages") or [])
        body: Dict[str, Any] = {
            "id": f"chatcmpl-loopback-{time.monotonic_ns()}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": str(payload.get("model") or "loopback"),
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": finish_reason,
            }],
        }
        if include_usage:
            prompt_tokens = max(1, len(prompt_text))
            completion_tokens = max(1, len(content))
            body["usage"] = {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            }
        return body

    @staticmethod
    def _error_body(status: int, role: str) -> tuple[int, Dict[str, Any]]:
        return status, {"error": {
            "message": f"loopback {role} error (status {status})",
            "type": "server_error" if status >= 500 else "invalid_request_error",
            "param": None,
            "code": None,
        }}

    def _drop_connection(self) -> None:
        # No status line and no body: the client sees the socket close and the
        # SDK reports ``APIConnectionError``.
        self.close_connection = True

    def _send_stream(
        self,
        payload: Dict[str, Any],
        content: str,
        frames: Optional[Iterator[Dict[str, Any]]] = None,
    ) -> None:
        """Write one OpenAI `chat.completion.chunk` SSE stream.

        ``frames`` replaces the default single content frame. Each item is
        ``{"delta": {...}, "finish": None | "stop" | "tool_calls"}``; the
        iterator is advanced lazily, so a frame script can wait on an event
        between chunks and hold the turn open.
        """
        model = str(payload.get("model") or "loopback")
        base = {
            "id": f"chatcmpl-loopback-{time.monotonic_ns()}",
            "object": "chat.completion.chunk",
            "created": int(time.time()),
            "model": model,
        }

        def frame(delta: Dict[str, Any],
                  finish: Optional[str] = None) -> bytes:
            body = {**base, "choices": [{
                "index": 0, "delta": delta, "finish_reason": finish}]}
            return f"data: {json.dumps(body)}\n\n".encode("utf-8")

        if frames is None:
            frames = iter([
                {"delta": {"role": "assistant", "content": ""}},
                {"delta": {"content": content}},
                {"delta": {}, "finish": "stop"},
            ])

        try:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            for item in frames:
                self.wfile.write(frame(item.get("delta") or {},
                                       item.get("finish")))
                self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            self.close_connection = True

    def _send_json(self, status: int, body: Dict[str, Any]) -> None:
        data = json.dumps(body).encode("utf-8")
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True


class _LoopbackHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self, server_address: tuple[str, int],
        handler_class: type[BaseHTTPRequestHandler], state: LoopbackState,
    ) -> None:
        self.state = state
        super().__init__(server_address, handler_class)


class LoopbackServer:
    """A real HTTP server on a loopback port, serving Chat Completions."""

    def __init__(self, state: Optional[LoopbackState] = None) -> None:
        self.state = state if state is not None else LoopbackState()
        self._server = _LoopbackHTTPServer(
            ("127.0.0.1", 0), _LoopbackHandler, self.state)
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            name="deliberation-loopback",
            daemon=True,
        )

    @property
    def base_url(self) -> str:
        host, port = self._server.server_address[:2]
        return f"http://{host}:{port}/v1"

    def __enter__(self) -> "LoopbackServer":
        self._thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5.0)
