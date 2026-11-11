"""Live HTTP proof: disconnect, continue and background cancel.

Every request here crosses a real uvicorn socket. The app is started in a
daemon thread on a free loopback port, the client is a real ``httpx`` stream
reading NDJSON, the provider is the real loopback OpenAI-compatible server,
and the assertions read ``run.json`` from disk. Nothing in the router, the
engine, the stream or the provider is mocked.

These tests pin the behaviours ``TestClient`` cannot show: a reader that hangs
up mid-run, a worker that keeps draining after the reader is gone, an explicit
``/cancel`` racing that disconnect, a full registry answering on the stream,
and the app's shutdown hook joining a live worker.

Each test leaves its uvicorn server stopped and the shared run registry empty
before the next test starts.
"""

import json
import re
import socket
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Tuple

import httpx
import pytest
import uvicorn

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app import app  # noqa: E402,F401 — binds talos_src and the engine roots

from talos_src.core.deliberation.artifacts import (  # noqa: E402
    TERMINAL_STATUSES,
)
from tests.deliberation_stub import LoopbackServer  # noqa: E402
from tests.test_deliberation_endpoint import (  # noqa: E402
    SCHEME_DIR,
    SCHEME_REL,
    URL,
    _configure_loopback,
)

#: The router's worker threads are ``deliberation-<8 hex>``; observer threads
#: are ``deliberation-observer_*`` and the stub's server is
#: ``deliberation-loopback``, so anchor the pattern to the worker's name only.
_WORKER_THREAD = re.compile(r"^deliberation-[0-9a-f]{8}$")

#: One entry per uvicorn server started by a test in this module.
_SERVERS: list[Tuple[uvicorn.Server, threading.Thread]] = []


# ── live app on a real socket ───────────────────────────────────────────────

def _free_port() -> int:
    """Bind port 0 to learn a free loopback port, then release it."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _wait_for_health(
        url: str, thread: Optional[threading.Thread] = None,
        timeout: float = 15.0) -> None:
    """Poll ``/api/health`` until the real server answers, or fail loudly."""
    deadline = time.monotonic() + timeout
    failure = "no attempt was made"
    while time.monotonic() < deadline:
        if thread is not None and not thread.is_alive():
            raise AssertionError(
                f"the uvicorn thread exited before {url} became healthy")
        try:
            response = httpx.get(url, timeout=2.0)
        except httpx.HTTPError as exc:
            failure = f"{type(exc).__name__}: {exc}"
        else:
            if (response.status_code == 200
                    and response.json().get("ok") is True):
                return
            failure = f"status {response.status_code}: {response.text!r}"
        time.sleep(0.02)
    raise AssertionError(f"{url} never became healthy ({failure})")


def _start_app(tmp_path, monkeypatch, stub: LoopbackServer) -> str:
    """Temp vault plus the real app on a real uvicorn socket.

    Returns the base URL. The configured app object is the one ``app.py``
    builds, so the router, its registry and the shutdown hook are the real
    ones ``TestClient`` exercises in the neighbouring suite.
    """
    _configure_loopback(tmp_path, monkeypatch, stub)
    port = _free_port()
    config = uvicorn.Config(
        app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(
        target=server.run, name="uvicorn-live-http", daemon=True)
    thread.start()
    _SERVERS.append((server, thread))
    base = f"http://127.0.0.1:{port}"
    _wait_for_health(base + "/api/health", thread=thread)
    return base


def _stop_app(server: uvicorn.Server, thread: threading.Thread,
              timeout: float = 15.0) -> None:
    """Ask uvicorn to shut down and join it; force it after the grace period."""
    server.should_exit = True
    thread.join(timeout)
    if thread.is_alive():
        server.force_exit = True
        thread.join(timeout)
    assert not thread.is_alive(), "the uvicorn server thread did not stop"


@pytest.fixture(autouse=True)
def _isolated_live_app():
    """Stop every live server and never let a run leak into the next test."""
    yield
    while _SERVERS:
        server, thread = _SERVERS.pop()
        _stop_app(server, thread)

    module = sys.modules.get("talos_src.routers.deliberation")
    if module is None:
        return
    registry = module.REGISTRY
    registry.cancel_all()
    deadline = time.monotonic() + 15.0
    while len(registry) and time.monotonic() < deadline:
        time.sleep(0.01)
    assert len(registry) == 0, "a live run leaked past its test"


# ── payload and on-disk helpers ─────────────────────────────────────────────

def _payload(**overrides: Any) -> Dict[str, Any]:
    """The request body, with per-test option overrides."""
    payload: Dict[str, Any] = {
        "user_id": "alice",
        "project_id": "thesis",
        "topic": "Legitimacy?",
        "scheme": SCHEME_REL,
        "max_chars": 100,
        "observer_roster": "scheme",
        "on_disconnect": "stop",
        "token_accounting": "strict",
    }
    payload.update(overrides)
    return payload


def _vault_root(tmp_path: Path) -> Path:
    """The vault ``_seed_vault`` creates for user ``alice``, project ``thesis``."""
    return (tmp_path / "data" / "users" / "alice" / "projects" / "thesis"
            / "Verse" / "02.research_vault")


def _runs_dir(tmp_path: Path) -> Path:
    return _vault_root(tmp_path) / SCHEME_DIR / "runs"


def _only_run_dir(tmp_path: Path, timeout: float = 10.0) -> Path:
    """Return the one run folder under the scheme's ``runs/``; never two."""
    runs = _runs_dir(tmp_path)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if runs.is_dir():
            folders = sorted(path for path in runs.iterdir()
                             if path.is_dir())
            if folders:
                assert len(folders) == 1, (
                    f"expected one run folder, found "
                    f"{[path.name for path in folders]}")
                return folders[0]
        time.sleep(0.01)
    raise AssertionError(f"no run directory appeared under {runs}")


def _wait_for_status(
        run_dir: Path, statuses: Iterable[str],
        timeout: float = 20.0) -> Dict[str, Any]:
    """Poll ``run.json`` until its status is one of *statuses*."""
    wanted = set(statuses)
    manifest_path = run_dir / "run.json"
    deadline = time.monotonic() + timeout
    last: Any = "run.json never appeared"
    while time.monotonic() < deadline:
        try:
            manifest = json.loads(
                manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            last = f"run.json unreadable: {exc}"
        else:
            last = manifest.get("status")
            if manifest.get("status") in wanted:
                return manifest
        time.sleep(0.01)
    raise AssertionError(
        f"run.json status never became {sorted(wanted)!r}; "
        f"last observed status: {last!r}")


def _registry():
    from talos_src.routers import deliberation

    return deliberation.REGISTRY


def _wait_for_registry_empty(timeout: float = 15.0) -> None:
    registry = _registry()
    deadline = time.monotonic() + timeout
    while len(registry) and time.monotonic() < deadline:
        time.sleep(0.01)
    assert len(registry) == 0, "a deliberation run is still registered"


def _live_worker_threads() -> list[str]:
    return sorted(thread.name for thread in threading.enumerate()
                  if _WORKER_THREAD.match(thread.name))


def _wait_for_worker_threads_gone(timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not _live_worker_threads():
            return
        time.sleep(0.01)
    raise AssertionError(
        f"worker thread(s) still alive: {_live_worker_threads()}")


def _wait_for_turns(run_dir: Path, turns: int, timeout: float = 10.0) -> None:
    """Wait until the manifest records at least *turns* committed turns."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            manifest = json.loads(
                (run_dir / "run.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
        else:
            if manifest.get("turns_completed", 0) >= turns:
                return
        time.sleep(0.01)
    raise AssertionError(
        f"run.json never recorded {turns} committed turn(s)")


# ── disconnect: stop ────────────────────────────────────────────────────────

def test_disconnect_stop_writes_stopped_manifest(tmp_path, monkeypatch):
    with LoopbackServer() as stub:
        stub.state.active_delay = 0.25
        base = _start_app(tmp_path, monkeypatch, stub)
        with httpx.stream(
                "POST", base + URL, json=_payload(on_disconnect="stop"),
                timeout=10) as response:
            assert response.status_code == 200
            for line in response.iter_lines():
                if line.strip() and json.loads(line)["type"] == "turn":
                    break
        run_dir = _only_run_dir(tmp_path)
        manifest = _wait_for_status(run_dir, {"stopped"})
        assert manifest["status"] == "stopped"
        assert any("client_disconnected" in w
                   for w in manifest["warnings"])
        _wait_for_registry_empty()
        before = len(stub.state.requests)
        time.sleep(0.8)
        assert len(stub.state.requests) == before


# ── disconnect racing an explicit cancel ────────────────────────────────────

def test_disconnect_race_with_cancel_leaves_one_terminal_status(
        tmp_path, monkeypatch):
    """Both stop paths may fire; the run still has one terminal outcome."""
    with LoopbackServer() as stub:
        stub.state.active_delay = 0.25
        base = _start_app(tmp_path, monkeypatch, stub)
        cancel: Dict[str, Any] = {}

        def _cancel_run(run_id: str) -> None:
            try:
                cancel["response"] = httpx.post(
                    f"{base}/api/discourse/deliberation/{run_id}/cancel",
                    timeout=10)
            except Exception as exc:  # noqa: BLE001 — surfaced by the test
                cancel["error"] = exc

        run_dir: Optional[Path] = None
        with httpx.stream(
                "POST", base + URL,
                json=_payload(on_disconnect="continue"),
                timeout=10) as response:
            assert response.status_code == 200
            for line in response.iter_lines():
                if line.strip() and json.loads(line)["type"] == "turn":
                    run_dir = _only_run_dir(tmp_path)
                    break
            assert run_dir is not None, "the stream ended before a turn"
            # The POST and the client's socket close now race on the server:
            # one path sets the cancel event over HTTP, the other hangs up.
            racer = threading.Thread(
                target=_cancel_run, args=(run_dir.name,),
                name="cancel-racer", daemon=True)
            racer.start()
        racer.join(timeout=10)
        assert not racer.is_alive()

        assert "error" not in cancel, cancel.get("error")
        cancel_response = cancel["response"]
        assert cancel_response.status_code == 200
        assert cancel_response.json() == {
            "ok": True, "run_id": run_dir.name, "status": "cancelling"}

        manifest = _wait_for_status(run_dir, {"stopped"})
        assert manifest["status"] == "stopped"
        assert manifest["finished_at"] is not None
        _wait_for_registry_empty()
        _wait_for_worker_threads_gone()
        assert _only_run_dir(tmp_path) == run_dir

        # The released slot is not cancellable a second time: one worker ran.
        finished = httpx.post(
            f"{base}/api/discourse/deliberation/{run_dir.name}/cancel",
            timeout=10)
        assert finished.json() == {
            "ok": False, "run_id": run_dir.name, "status": "not-running"}


# ── disconnect: continue ────────────────────────────────────────────────────

def test_disconnect_continue_drains_every_turn_to_disk(tmp_path, monkeypatch):
    with LoopbackServer() as stub:
        stub.state.active_delay = 0.25
        base = _start_app(tmp_path, monkeypatch, stub)
        turns_seen = 0
        with httpx.stream(
                "POST", base + URL,
                json=_payload(on_disconnect="continue"),
                timeout=10) as response:
            assert response.status_code == 200
            for line in response.iter_lines():
                if not line.strip():
                    continue
                if json.loads(line)["type"] == "turn":
                    turns_seen += 1
                    if turns_seen == 3:
                        break
        assert turns_seen == 3
        calls_at_detach = len(stub.state.requests)
        run_dir = _only_run_dir(tmp_path)

        manifest = _wait_for_status(run_dir, {"completed"}, timeout=30)
        assert manifest["status"] == "completed"
        assert manifest["turns_completed"] == 8
        assert any("client_disconnected" in w
                   for w in manifest["warnings"])

        _wait_for_registry_empty()
        # Eight turns, each with one active call and two observer calls.
        assert len(stub.state.requests) == 24, (
            f"expected 24 provider calls, got {len(stub.state.requests)}")
        assert len(stub.state.requests) > calls_at_detach

        transcript = (run_dir / "conversation.md").read_text(encoding="utf-8")
        for turn in range(1, 9):
            assert f"## Turn {turn:03d}" in transcript, (
                f"turn {turn} is missing from the transcript")


# ── background continue, then an explicit cancel ────────────────────────────

def test_background_continue_is_cancelled_while_registered(
        tmp_path, monkeypatch):
    with LoopbackServer() as stub:
        stub.state.active_delay = 0.25
        base = _start_app(tmp_path, monkeypatch, stub)
        with httpx.stream(
                "POST", base + URL,
                json=_payload(on_disconnect="continue"),
                timeout=10) as response:
            assert response.status_code == 200
            for line in response.iter_lines():
                if line.strip() and json.loads(line)["type"] == "turn":
                    break
        run_dir = _only_run_dir(tmp_path)
        registry = _registry()
        assert len(registry) == 1, (
            "the continue policy must leave the worker registered after "
            "the reader hangs up")

        cancel = httpx.post(
            f"{base}/api/discourse/deliberation/{run_dir.name}/cancel",
            timeout=10)
        assert cancel.status_code == 200
        assert cancel.json() == {
            "ok": True, "run_id": run_dir.name, "status": "cancelling"}

        manifest = _wait_for_status(run_dir, {"stopped"})
        assert manifest["status"] == "stopped"
        assert manifest["turns_completed"] < 8, (
            "the cancel must land while the background run is still working")
        _wait_for_registry_empty()
        before = len(stub.state.requests)
        time.sleep(0.8)
        assert len(stub.state.requests) == before


# ── full registry ───────────────────────────────────────────────────────────

def test_full_registry_rejection_writes_no_run_directory(
        tmp_path, monkeypatch):
    registry = _registry()
    with LoopbackServer() as stub:
        base = _start_app(tmp_path, monkeypatch, stub)
        held = []
        try:
            for _ in range(8):
                held.append(registry.reserve())
            assert len(registry) == 8

            response = httpx.post(
                base + URL, json=_payload(), timeout=10)
            assert response.status_code == 200
            lines = [json.loads(line)
                     for line in response.text.splitlines() if line.strip()]
            assert len(lines) == 1, [line["type"] for line in lines]
            final = lines[0]
            assert final["type"] == "final"
            assert final["ok"] is False
            assert final["status"] == "failed"
            assert final["error"] == "run registry is full"
            assert "run_id" not in final
            assert not _runs_dir(tmp_path).exists()
        finally:
            for reservation in held:
                registry.release(reservation)
        assert len(registry) == 0


# ── app shutdown ────────────────────────────────────────────────────────────

def test_app_shutdown_cancels_a_registered_continue_run(tmp_path, monkeypatch):
    """The lifespan shutdown hook joins the worker before uvicorn stops."""
    with LoopbackServer() as stub:
        stub.state.active_delay = 0.25
        base = _start_app(tmp_path, monkeypatch, stub)
        with httpx.stream(
                "POST", base + URL,
                json=_payload(on_disconnect="continue"),
                timeout=10) as response:
            assert response.status_code == 200
            for line in response.iter_lines():
                if line.strip() and json.loads(line)["type"] == "turn":
                    break
        run_dir = _only_run_dir(tmp_path)
        _wait_for_turns(run_dir, 1)
        registry = _registry()
        assert len(registry) == 1, (
            "the continue run must still be registered when the app stops")

        server, thread = _SERVERS[-1]
        _stop_app(server, thread)

        # The uvicorn thread is only gone once the lifespan shutdown returned,
        # and the hook joined the worker, whose ``finally`` released the slot.
        assert not thread.is_alive()
        assert len(registry) == 0, (
            "shutdown returned before the worker exited and released its slot")

        manifest = _wait_for_status(run_dir, TERMINAL_STATUSES)
        assert manifest["status"] == "stopped"
        assert manifest["finished_at"] is not None
        assert manifest["turns_completed"] < 8
        assert _only_run_dir(tmp_path) == run_dir
