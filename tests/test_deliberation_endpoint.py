"""POST /api/discourse/deliberation/run and /{run_id}/cancel.

Every request goes through the real FastAPI app with ``TestClient``. The vault
is a real temporary Obsidian research vault, the provider is the real loopback
OpenAI-compatible server, and each accepted run writes its artifacts to disk.
Nothing in the router is mocked.
"""

import json
import sys
import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app import app  # noqa: E402,F401 — binds talos_src and the engine roots

from talos_src.core.deliberation.types import (  # noqa: E402
    DEFAULT_MAX_CHARS,
)
from tests.deliberation_stub import LoopbackServer  # noqa: E402
from tests.test_deliberation_engine import (  # noqa: E402
    _configure_engine,
    _seed_vault,
)

CLIENT = TestClient(app)
URL = "/api/discourse/deliberation/run"
SCHEME_REL = "04_Workflows/parliamentary_deliberation/scheme.md"
SCHEME_DIR = Path("04_Workflows") / "parliamentary_deliberation"

_FINAL_KEYS = {
    "type", "ok", "status", "error", "turns_completed", "warnings",
}


@pytest.fixture(autouse=True)
def _idle_registry():
    """Never let one test's live run leak into the next test's registry."""
    yield
    module = sys.modules.get("talos_src.routers.deliberation")
    if module is None:
        return
    registry = module.REGISTRY
    registry.cancel_all()
    deadline = time.monotonic() + 10.0
    while len(registry) and time.monotonic() < deadline:
        time.sleep(0.01)


def _configure_loopback(tmp_path, monkeypatch, stub, *, turns=None):
    """Temp vault plus the real provider, resolved exactly as the app does."""
    _configure_engine(tmp_path, monkeypatch)
    vault = _seed_vault(tmp_path, turns=turns)

    from src.config import config as dh_config

    monkeypatch.setattr(dh_config, "llm_api_key", "loopback-key")
    monkeypatch.setattr(dh_config, "llm_base_url", stub.base_url)
    return vault


def _request(**overrides):
    payload = {
        "user_id": "alice",
        "project_id": "thesis",
        "topic": "Legitimacy?",
        "scheme": SCHEME_REL,
        "max_chars": 100,
        "observer_roster": "scheme",
        "on_disconnect": "stop",
        "token_accounting": "strict",
        "apopsis_live": False,
    }
    payload.update(overrides)
    return payload


def _lines(response):
    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith(
        "application/x-ndjson")
    assert response.headers["cache-control"] == "no-store"
    assert response.headers["x-accel-buffering"] == "no"
    return [json.loads(line) for line in response.text.splitlines() if line]


def _runs_dir(vault):
    return vault / SCHEME_DIR / "runs"


def _wait_for_registry_empty(timeout=10.0):
    from talos_src.routers import deliberation

    deadline = time.monotonic() + timeout
    while len(deliberation.REGISTRY) and time.monotonic() < deadline:
        time.sleep(0.01)
    assert len(deliberation.REGISTRY) == 0


def _assert_single_rejection(response, needle):
    lines = _lines(response)
    assert len(lines) == 1, [line["type"] for line in lines]
    final = lines[0]
    assert set(final) == _FINAL_KEYS
    assert final["type"] == "final"
    assert final["ok"] is False
    assert final["status"] == "failed"
    assert final["turns_completed"] == 0
    assert final["warnings"] == []
    assert needle in final["error"]
    return final


# ── the stream ──────────────────────────────────────────────────────────────

def test_run_endpoint_streams_start_turns_and_final(tmp_path, monkeypatch):
    with LoopbackServer() as stub:
        vault = _configure_loopback(tmp_path, monkeypatch, stub)
        response = CLIENT.post(URL, json=_request())

    lines = _lines(response)
    start, final = lines[0], lines[-1]
    assert start["type"] == "start"
    assert start["options"] == {
        "observer_roster": "scheme", "on_disconnect": "stop",
        "token_accounting": "strict", "memory_enabled": True,
        "apopsis_live": False}
    assert [line["type"] for line in lines[1:-1]] == [
        "turn_start", "turn", "observations"] * 8
    assert final["type"] == "final"
    assert final["ok"] is True
    assert final["status"] == "completed"
    assert final["turns_completed"] == 8
    assert final["run_id"] == start["run_id"]
    assert set(final["artifacts"]) == {
        "canvas", "transcript", "graph", "timings", "agents"}

    run_dir = vault / start["run_dir"]
    assert run_dir.is_dir()
    assert (run_dir / "run.json").is_file()
    assert (vault / start["canvas_path"]).is_file()
    assert (vault / final["artifacts"]["canvas"]).is_file()

    # The run is only unregistered once its worker has released the slot.
    _wait_for_registry_empty()


def test_omitted_options_resolve_to_the_documented_defaults(
        tmp_path, monkeypatch):
    with LoopbackServer() as stub:
        _configure_loopback(tmp_path, monkeypatch, stub)
        response = CLIENT.post(URL, json={
            "user_id": "alice",
            "project_id": "thesis",
            "topic": "Legitimacy?",
            "scheme": SCHEME_REL,
        })

    start = _lines(response)[0]
    assert start["options"] == {
        "observer_roster": "scheme", "on_disconnect": "stop",
        "token_accounting": "strict", "memory_enabled": True,
        "apopsis_live": True}
    assert start["max_chars"] == DEFAULT_MAX_CHARS == 100
    assert start["roster"]["participants"] == [
        "Habermas", "Wittgenstein", "Newton"]
    assert start["roster"]["observers"] == [
        "Habermas", "Newton", "Wittgenstein"]
    _wait_for_registry_empty()


def test_apopsis_live_defaults_on_and_streams_snapshots(
        tmp_path, monkeypatch):
    monkeypatch.delenv("APOPSIS_BASE_URL", raising=False)
    with LoopbackServer() as stub:
        vault = _configure_loopback(tmp_path, monkeypatch, stub, turns=2)
        response = CLIENT.post(URL, json={
            "user_id": "alice",
            "project_id": "thesis",
            "topic": "Legitimacy?",
            "scheme": SCHEME_REL,
            "max_chars": 100,
            "apopsis_live": True,
        })

    lines = _lines(response)
    start = lines[0]
    assert start["options"]["apopsis_live"] is True
    apopsis = [line for line in lines if line["type"] == "apopsis"]
    assert [line["turn_index"] for line in apopsis] == [1, 2]
    assert all(line["source"] == "local" for line in apopsis)
    assert apopsis[0]["snapshot"]["positions"]
    run_dir = vault / start["run_dir"]
    for name in ("apopsis_payload.json", "apopsis_receipt.json",
                 "scores.json"):
        assert (run_dir / name).is_file(), name
    assert "APOPSIS" not in response.text
    _wait_for_registry_empty()


def test_memory_enabled_false_is_accepted_and_reported(tmp_path, monkeypatch):
    with LoopbackServer() as stub:
        _configure_loopback(tmp_path, monkeypatch, stub, turns=1)
        response = CLIENT.post(URL, json=_request(memory_enabled=False))

    start = _lines(response)[0]
    assert start["options"]["memory_enabled"] is False
    _wait_for_registry_empty()


def test_roster_agents_carry_paths_and_meet_the_run_directory(
        tmp_path, monkeypatch):
    with LoopbackServer() as stub:
        vault = _configure_loopback(tmp_path, monkeypatch, stub)
        response = CLIENT.post(URL, json=_request())

    start = _lines(response)[0]
    roster = start["roster"]
    assert roster["participants"] == ["Habermas", "Wittgenstein", "Newton"]
    assert roster["observers"] == ["Habermas", "Newton", "Wittgenstein"]
    assert [row["agent_id"] for row in roster["agents"]] == [
        "Habermas", "Wittgenstein", "Newton"]

    run_dir = vault / start["run_dir"]
    for row in roster["agents"]:
        assert {"agent_id", "role", "note_path", "log_path"} <= set(row)
        # The engine's full tab-ready row is forwarded, not reshaped.
        assert {"label", "model", "temperature", "stage"} <= set(row)
        assert row["role"] == "speaker"
        assert (vault / row["note_path"]).is_file()
        assert (run_dir / row["log_path"]).is_file()
    _wait_for_registry_empty()


def test_vault_roster_puts_observer_only_agents_after_the_participants(
        tmp_path, monkeypatch):
    with LoopbackServer() as stub:
        vault = _configure_loopback(tmp_path, monkeypatch, stub)
        response = CLIENT.post(
            URL, json=_request(observer_roster="vault"))

    start = _lines(response)[0]
    roster = start["roster"]
    assert roster["participants"] == ["Habermas", "Wittgenstein", "Newton"]
    assert roster["observers"] == [
        "ExtraAgent", "Habermas", "Newton", "Wittgenstein"]
    assert [row["agent_id"] for row in roster["agents"]] == [
        "Habermas", "Wittgenstein", "Newton", "ExtraAgent"]

    extra = next(row for row in roster["agents"]
                 if row["agent_id"] == "ExtraAgent")
    assert extra["role"] == "observer"
    assert extra["note_path"] == (
        "04_Workflows/parliamentary_deliberation/storage/ExtraAgent.md")
    assert extra["log_path"] == (
        "agents/ExtraAgent/personal_obsidian_logs.md")
    run_dir = vault / start["run_dir"]
    assert (run_dir / extra["log_path"]).is_file()
    assert {"agent_id": "NoModel", "reason": "note has no model"} in \
        roster["skipped"]
    _wait_for_registry_empty()


# ── rejections travel on the same stream ────────────────────────────────────

@pytest.mark.parametrize("override,needle", [
    ({"bogus_field": True}, "bogus_field"),
    ({"observer_roster": "sideways"}, "observer_roster"),
    ({"on_disconnect": "wait"}, "on_disconnect"),
    ({"token_accounting": "lenient"}, "token_accounting"),
    ({"user_id": ""}, "user_id"),
    ({"user_id": 5}, "user_id"),
    ({"project_id": ""}, "project_id"),
    ({"project_id": None}, "project_id"),
    ({"topic": ""}, "topic"),
    ({"topic": 17}, "topic"),
    ({"scheme": 3}, "scheme"),
    ({"max_chars": True}, "max_chars"),
    ({"max_chars": "100"}, "max_chars"),
    ({"memory_enabled": "yes"}, "memory_enabled"),
    ({"apopsis_live": "yes"}, "apopsis_live"),
])
def test_invalid_requests_are_rejected_on_the_stream(
        override, needle, tmp_path, monkeypatch):
    with LoopbackServer() as stub:
        vault = _configure_loopback(tmp_path, monkeypatch, stub, turns=3)
        response = CLIENT.post(URL, json=_request(**override))

    # A misspelled field or option is never a pre-stream 422.
    final = _assert_single_rejection(response, needle)
    assert "run_id" not in final
    assert "artifacts" not in final
    assert "timing" not in final
    assert not _runs_dir(vault).exists()

    from talos_src.routers import deliberation

    assert len(deliberation.REGISTRY) == 0


@pytest.mark.parametrize("body", ["[]", '"a string"', "{not json"])
def test_non_object_or_malformed_json_is_rejected_on_the_stream(
        body, tmp_path, monkeypatch):
    with LoopbackServer() as stub:
        vault = _configure_loopback(tmp_path, monkeypatch, stub, turns=3)
        response = CLIENT.post(
            URL, content=body, headers={"Content-Type": "application/json"})

    final = _assert_single_rejection(response, "request body")
    assert "run_id" not in final
    assert not _runs_dir(vault).exists()

    from talos_src.routers import deliberation

    assert len(deliberation.REGISTRY) == 0


@pytest.mark.parametrize("max_chars", [10, 5000])
def test_out_of_range_max_chars_fails_before_a_run_exists(
        max_chars, tmp_path, monkeypatch):
    with LoopbackServer() as stub:
        vault = _configure_loopback(tmp_path, monkeypatch, stub, turns=3)
        response = CLIENT.post(URL, json=_request(max_chars=max_chars))

    lines = _lines(response)
    assert len(lines) == 1
    final = lines[0]
    assert final["type"] == "final"
    assert final["ok"] is False
    assert final["status"] == "failed"
    assert "max_chars" in final["error"]
    # The router's range check rejects before the run exists, so this final
    # carries no run identity or artifacts.
    assert "run_id" not in final
    assert "artifacts" not in final
    assert "timing" not in final
    assert not _runs_dir(vault).exists()
    _wait_for_registry_empty()


def test_full_registry_rejects_before_any_run_and_a_released_slot_runs(
        tmp_path, monkeypatch):
    from talos_src.routers import deliberation

    with LoopbackServer() as stub:
        vault = _configure_loopback(tmp_path, monkeypatch, stub, turns=3)
        held = []
        try:
            for _ in range(8):
                held.append(deliberation.REGISTRY.reserve())
            response = CLIENT.post(URL, json=_request())
            final = _assert_single_rejection(response, "registry")
            assert final["error"] == "run registry is full"
            assert len(deliberation.REGISTRY) == 8
            assert not _runs_dir(vault).exists()
        finally:
            for reservation in held:
                deliberation.REGISTRY.release(reservation)

        # The slot freed above is enough for a real run to start and finish.
        response = CLIENT.post(URL, json=_request())
        lines = _lines(response)
        assert lines[0]["type"] == "start"
        assert lines[-1]["type"] == "final"
        assert lines[-1]["ok"] is True
        assert lines[-1]["turns_completed"] == 3

    _wait_for_registry_empty()


# ── cancel ──────────────────────────────────────────────────────────────────

def test_cancel_an_unknown_run_reports_not_running():
    response = CLIENT.post(
        "/api/discourse/deliberation/no-such-run/cancel")
    assert response.status_code == 200
    assert response.json() == {
        "ok": False, "run_id": "no-such-run", "status": "not-running"}


def test_cancel_a_live_run_stops_its_stream(tmp_path, monkeypatch):
    with LoopbackServer() as stub:
        vault = _configure_loopback(tmp_path, monkeypatch, stub, turns=3)
        stub.state.active_gate = threading.Event()
        stub.state.active_gate_at = 0

        result = {}

        def _post():
            result["response"] = TestClient(app).post(URL, json=_request())

        request_thread = threading.Thread(target=_post, daemon=True)
        request_thread.start()
        try:
            runs_dir = _runs_dir(vault)
            deadline = time.monotonic() + 10.0
            folder_names = []
            while time.monotonic() < deadline:
                if stub.state.active_calls >= 1 and runs_dir.is_dir():
                    folder_names = [path.name for path in runs_dir.iterdir()
                                    if path.is_dir()]
                    if folder_names:
                        break
                time.sleep(0.01)
            assert stub.state.active_calls >= 1
            assert len(folder_names) == 1
            run_id = folder_names[0]

            cancel = CLIENT.post(
                f"/api/discourse/deliberation/{run_id}/cancel")
            assert cancel.status_code == 200
            assert cancel.json() == {
                "ok": True, "run_id": run_id, "status": "cancelling"}
        finally:
            stub.state.active_gate.set()

        request_thread.join(timeout=10.0)
        assert not request_thread.is_alive()
        lines = _lines(result["response"])

    final = lines[-1]
    assert final["type"] == "final"
    assert final["ok"] is True
    assert final["status"] == "stopped"
    assert final["run_id"] == run_id
    assert final["turns_completed"] == 0
    assert [line["type"] for line in lines] == [
        "start", "turn_start", "final"]

    manifest = json.loads(
        (vault / SCHEME_DIR / "runs" / run_id / "run.json").read_text(
            encoding="utf-8"))
    assert manifest["status"] == "stopped"
    assert manifest["turns_completed"] == 0

    # Once the worker exits, the id is no longer cancellable.
    _wait_for_registry_empty()
    finished = CLIENT.post(
        f"/api/discourse/deliberation/{run_id}/cancel")
    assert finished.json() == {
        "ok": False, "run_id": run_id, "status": "not-running"}


# ── shutdown hook ───────────────────────────────────────────────────────────

def test_shutdown_hook_is_registered_and_cancels_live_runs():
    from talos_src.routers import deliberation

    assert deliberation.shutdown_deliberation_runs in app.router.on_shutdown

    reservation = deliberation.REGISTRY.reserve()
    try:
        deliberation.shutdown_deliberation_runs()
        assert reservation.control.cancel_event.is_set()
    finally:
        deliberation.REGISTRY.release(reservation)
