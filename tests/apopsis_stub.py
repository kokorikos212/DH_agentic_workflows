"""A real loopback Apopsis service for the canonical contract tests.

The server speaks HTTP on a loopback socket, and tests point a real
``requests``-based client at :attr:`ApopsisLoopbackServer.base_url`. No
transport is patched, so a refusal, a 500 or a malformed body reaches the
client exactly as it would from a deployed service.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Dict, List, Optional
from urllib.parse import urlparse

__all__ = ["ApopsisLoopbackServer", "ApopsisLoopbackState"]

_CONTRACT = "apopsis-client-v0"


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"),
        ensure_ascii=False).encode("utf-8")


class ApopsisLoopbackState:
    """Mutable knobs and the request log shared with the test thread."""

    def __init__(self) -> None:
        self.token: str = ""
        #: idempotency key → stored import record (payload, import_id, positions)
        self.imports: Dict[str, Dict[str, Any]] = {}
        self.scores: Dict[str, List[Dict[str, Any]]] = {}
        self.score_factory: Optional[Callable[[str], List[Dict[str, Any]]]] = None
        self.contract_override: str = ""
        self.scores_run_id: Optional[str] = None
        self.status_sequence: List[int] = []
        self.pending_count: int = 0
        self.malformed: bool = False
        self.requests: List[Dict[str, Any]] = []

    def reset(self) -> None:
        self.__init__()


class _ApopsisHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: "_ApopsisHTTPServer"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        pass

    # ── routing ─────────────────────────────────────────────────────────────

    def do_POST(self) -> None:  # noqa: N802 — BaseHTTPRequestHandler API
        if urlparse(self.path).path != "/imports":
            self._send_json(404, {"error": {"message": "unknown path"}})
            return
        self._handle_submit()

    def do_GET(self) -> None:  # noqa: N802 — BaseHTTPRequestHandler API
        parsed = urlparse(self.path)
        parts = parsed.path.strip("/").split("/")
        if len(parts) != 3 or parts[0] != "imports" or parts[2] != "scores":
            self._send_json(404, {"error": {"message": "unknown path"}})
            return
        self._handle_scores(parts[1])

    # ── shared guards ───────────────────────────────────────────────────────

    def _guard(self) -> bool:
        state = self.server.state
        if state.status_sequence:
            status = state.status_sequence.pop(0)
            if status != 200:
                self._send_json(
                    status, {"error": {"message": f"forced status {status}"}})
                return False
        if state.malformed:
            self._send_raw(200, "not json")
            return False
        token = state.token
        if token and self.headers.get("Authorization") != f"Bearer {token}":
            self._send_json(401, {"error": {"message": "unauthorized"}})
            return False
        return True

    def _read_json(self) -> Optional[Any]:
        try:
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length) if length else b""
            return json.loads(raw.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            self._send_json(400, {"error": {"message": "invalid JSON body"}})
            return None

    def _record(self, body: Any) -> None:
        self.server.state.requests.append({
            "method": self.command,
            "path": self.path,
            "headers": {key.title(): value
                        for key, value in self.headers.items()},
            "body": body,
        })

    # ── endpoints ───────────────────────────────────────────────────────────

    def _handle_submit(self) -> None:
        state = self.server.state
        payload = self._read_json()
        if payload is None:
            return
        self._record(payload)
        if not self._guard():
            return
        key = _canonical_bytes(payload)
        import hashlib
        digest = hashlib.sha256(key).hexdigest()
        supplied = self.headers.get("Idempotency-Key")
        if supplied is not None and supplied != digest:
            self._send_json(400, {"error": {"message": "idempotency key"}})
            return
        if digest in state.imports:
            self._send_json(200, state.imports[digest]["response"])
            return
        run_id = str(payload.get("run_id") or "")
        positions = {
            str(item["turn_index"]): (
                "urn:apopsis:position:" + run_id
                + ":" + f"{item['turn_index']:03d}")
            for item in payload.get("positions") or ()
            if isinstance(item, dict) and "turn_index" in item
        }
        response = {
            "contract": state.contract_override or _CONTRACT,
            "import_id": f"import-{len(state.imports) + 1}",
            "run_id": run_id,
            "positions": positions,
            "warnings": [],
        }
        state.imports[digest] = {
            "payload": payload,
            "import_id": response["import_id"],
            "positions": positions,
            "response": response,
        }
        self._send_json(200, response)

    def _handle_scores(self, import_id: str) -> None:
        state = self.server.state
        self._record({"import_id": import_id, "path": self.path})
        if not self._guard():
            return
        record = next(
            (item for item in state.imports.values()
             if item["import_id"] == import_id),
            None)
        if record is None:
            self._send_json(404, {"error": {"message": "unknown import"}})
            return
        if state.pending_count > 0:
            state.pending_count -= 1
            self._send_json(202, {"status": "pending", "retry_after_s": 0})
            return
        run_id = record["payload"].get("run_id", "")
        scores = (state.score_factory(run_id)
                  if state.score_factory is not None
                  else state.scores.get(run_id, []))
        self._send_json(200, {
            "run_id": (state.scores_run_id
                       if state.scores_run_id is not None else run_id),
            "scores": scores,
            "unmatched": [],
        })

    # ── responses ───────────────────────────────────────────────────────────

    def _send_json(self, status: int, body: Any) -> None:
        data = json.dumps(body).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _send_raw(self, status: int, text: str) -> None:
        data = text.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/plain")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


class _ApopsisHTTPServer(ThreadingHTTPServer):
    state: ApopsisLoopbackState


class ApopsisLoopbackServer:
    """Start the server on an ephemeral loopback port."""

    def __init__(self) -> None:
        self.state = ApopsisLoopbackState()
        self.base_url = ""

    def __enter__(self) -> "ApopsisLoopbackServer":
        self._server = _ApopsisHTTPServer(("127.0.0.1", 0), _ApopsisHandler)
        self._server.state = self.state
        self._thread = threading.Thread(
            target=self._server.serve_forever, daemon=True)
        self._thread.start()
        host, port = self._server.server_address[:2]
        self.base_url = f"http://{host}:{port}"
        return self

    def __exit__(self, *exc: Any) -> bool:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5)
        return False
