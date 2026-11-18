"""A real loopback emulator of the observed Apopsis servlet routes.

The route names and array shapes come from the public demo's JavaScript;
this server pins our adapter's side of them. It is not the demo and tests
never point at the demo.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional
from urllib.parse import unquote, urlparse

__all__ = ["ServletLoopbackServer", "ServletLoopbackState"]

_SESSION = "stub-session"
_PREFIX = "/apopsis/"


class ServletLoopbackState:
    """Mutable knobs and the request log shared with the test thread."""

    def __init__(self) -> None:
        self.username = "alice"
        self.password = "pw"
        self.scores: Dict[int, float] = {}
        self.fail_on = ""
        self.fail_at_call = 0
        self.requests: List[Dict[str, Any]] = []
        self.calls: Dict[str, int] = {}
        self.position_turns: Dict[str, int] = {}
        self.issue_uri = ""
        self._issue_count = 0
        self._position_count = 0

    def reset(self) -> None:
        self.__init__()


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: "_ServletHTTPServer"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        pass

    def do_POST(self) -> None:  # noqa: N802 — BaseHTTPRequestHandler API
        path = urlparse(self.path).path
        route = path.rsplit("/", 1)[-1]
        body = self._read_body()
        state = self.server.state
        state.calls[route] = state.calls.get(route, 0) + 1
        state.requests.append({
            "path": path,
            "body": body,
            "headers": {key.title(): value
                        for key, value in self.headers.items()},
        })
        if (state.fail_on == route
                and state.calls[route] == state.fail_at_call):
            self._send_json(500, {"error": {"message": "forced failure"}})
            return
        if route == "LoginServlet":
            self._login(body)
            return
        if _SESSION not in self.headers.get("Cookie", ""):
            self._send_json(401, {"error": {"message": "no session"}})
            return
        if route == "DebateServlet":
            self._debate(body)
        elif route == "PositionServlet":
            self._position(body)
        elif route in ("SupportCommentServlet", "AttackCommentServlet"):
            self._send_json(200, [1])
        elif route in ("VoteUpServlet", "VoteDownServlet"):
            self._send_json(200, [1])
        elif route == "onLoadUpdateScoresServlet":
            self._scores(body)
        else:
            self._send_json(404, {"error": {"message": "unknown route"}})

    # ── routes ──────────────────────────────────────────────────────────────

    def _login(self, body: MappingLike) -> None:
        state = self.server.state
        username = unquote(str(body.get("username") or ""))
        password = unquote(str(body.get("password") or ""))
        if username != state.username or password != state.password:
            self._send_json(200, None)
            return
        data = b"true"
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Set-Cookie", f"JSESSIONID={_SESSION}; Path={_PREFIX}")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _debate(self, body: MappingLike) -> None:
        state = self.server.state
        state._issue_count += 1
        state.issue_uri = (
            f"https://apopsis.example/issue/{state._issue_count}")
        self._send_json(200, [
            body.get("category", ""),
            state.issue_uri,
            body.get("topics") or [],
            True,
            "stamp",
        ])

    def _position(self, body: MappingLike) -> None:
        state = self.server.state
        state._position_count += 1
        uri = f"https://apopsis.example/position/{state._position_count}"
        state.position_turns[uri] = state._position_count
        self._send_json(200, [
            "stamp", "alice", 0.0, body.get("positionpost", ""),
            body.get("array") or [], 0, uri, "", 0, 0,
        ])

    def _scores(self, body: MappingLike) -> None:
        state = self.server.state
        uri = str(body.get("uri") or "")
        turn = state.position_turns.get(uri)
        score = state.scores.get(turn) if turn is not None else None
        self._send_json(200, [] if score is None else [[uri, score]])

    # ── request/response plumbing ───────────────────────────────────────────

    def _read_body(self) -> Dict[str, Any]:
        try:
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length) if length else b""
            data = json.loads(raw.decode("utf-8"))
            return data if isinstance(data, dict) else {}
        except (ValueError, UnicodeDecodeError):
            return {}

    def _send_json(self, status: int, body: Any) -> None:
        data = json.dumps(body).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


MappingLike = Dict[str, Any]


class _ServletHTTPServer(ThreadingHTTPServer):
    state: ServletLoopbackState


class ServletLoopbackServer:
    """Start the servlet emulator on an ephemeral loopback port."""

    def __init__(self) -> None:
        self.state = ServletLoopbackState()
        self.base_url = ""

    def __enter__(self) -> "ServletLoopbackServer":
        self._server = _ServletHTTPServer(("127.0.0.1", 0), _Handler)
        self._server.state = self.state
        self._thread = threading.Thread(
            target=self._server.serve_forever, daemon=True)
        self._thread.start()
        host, port = self._server.server_address[:2]
        self.base_url = f"http://{host}:{port}{_PREFIX}"
        return self

    def __exit__(self, *exc: Any) -> bool:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5)
        return False
