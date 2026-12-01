"""The live session drives a real run folder through the Apopsis contract."""

import json
import socket
import sys
from pathlib import Path

import openai
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402,F401 — binds talos_src

from talos_src.core.apopsis_bridge import (  # noqa: E402
    APOPSIS_PAYLOAD_NAME,
    APOPSIS_RECEIPT_NAME,
    SCORES_NAME,
)
from talos_src.core.apopsis_bridge.live import (  # noqa: E402
    SNAPSHOT_NAME,
    LiveApopsisSession,
)
from talos_src.core.apopsis_bridge.local import ASPECTS  # noqa: E402
from talos_src.core.deliberation.engine import run_deliberation  # noqa: E402
from talos_src.core.deliberation.types import DeliberationOptions  # noqa: E402
from talos_src.core.rag.vector_store import reset_stores  # noqa: E402
from tests.apopsis_servlet_stub import ServletLoopbackServer  # noqa: E402
from tests.apopsis_stub import ApopsisLoopbackServer  # noqa: E402
from tests.deliberation_stub import LoopbackServer  # noqa: E402
from tests.test_apopsis_bridge import (  # noqa: E402
    _active_reply,
    _observer_reply,
    _seed_memory,
)
from tests.test_deliberation_engine import (  # noqa: E402
    SCHEME_REL,
    _configure_engine,
    _seed_vault,
)

METRIC_KEYS = {"DQI", "Jc", "R", "Ti", "W_hub", "D_nd"}


@pytest.fixture(autouse=True)
def _env(tmp_path, monkeypatch):
    monkeypatch.setenv("TALOS_RAG_ENABLED", "true")
    monkeypatch.setenv("TALOS_RAG_MIN_SCORE", "0.0")
    monkeypatch.setenv("TALOS_RAG_MIN_TOKEN_CAPITAL", "0")
    monkeypatch.delenv("APOPSIS_BASE_URL", raising=False)
    _configure_engine(tmp_path, monkeypatch)
    yield
    reset_stores()


def _run_dir(tmp_path: Path, start: dict) -> Path:
    return (tmp_path / "data" / "users" / "alice" / "projects" / "thesis"
            / "Verse" / "02.research_vault" / start["run_dir"])


def _read(path: Path) -> bytes:
    return path.read_bytes() if path.is_file() else b""


def _drive(tmp_path: Path, session_factory, *,
           turns: int = 4, observer_reply=None):
    """Run the real engine and sync a session after every observer wall."""
    _seed_memory("Habermas")
    _seed_vault(tmp_path, turns=turns)
    with LoopbackServer() as stub:
        stub.state.active_reply = _active_reply
        stub.state.observer_reply = observer_reply or _observer_reply
        client = openai.OpenAI(api_key="loopback", base_url=stub.base_url)
        stream = run_deliberation(
            user_id="alice", project_id="thesis", topic="Legitimacy?",
            scheme=SCHEME_REL, max_chars=100, client=client,
            options=DeliberationOptions(memory_enabled=True))
        start = next(stream)
        run_dir = _run_dir(tmp_path, start)
        session = session_factory(run_dir)
        records = []
        try:
            for event in stream:
                if event["type"] != "observations":
                    continue
                body = session.sync(event["turn"])
                records.append({
                    "turn": event["turn"],
                    "event": body,
                    "scores": _read(run_dir / SCORES_NAME),
                    "receipt": _read(run_dir / APOPSIS_RECEIPT_NAME),
                })
        finally:
            session.close()
    return run_dir, records


def _closed_url() -> str:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    return f"http://127.0.0.1:{port}"


def _position(snapshot: dict, turn: int) -> dict:
    return next(item for item in snapshot["positions"]
                if item["turn_index"] == turn)


def test_local_sync_writes_payload_receipt_scores_and_snapshot_per_turn(tmp_path):
    run_dir, records = _drive(tmp_path, LiveApopsisSession)

    assert len(records) == 4
    for name in (APOPSIS_PAYLOAD_NAME, APOPSIS_RECEIPT_NAME, SCORES_NAME,
                 SNAPSHOT_NAME):
        assert (run_dir / name).is_file(), name
    receipt = json.loads((run_dir / APOPSIS_RECEIPT_NAME).read_text())
    assert receipt["base_url"].startswith("http://127.0.0.1:")
    assert receipt["transport"] == "http"
    assert all(record["event"]["source"] == "local" for record in records)
    assert all(record["event"]["status"] in ("scored", "submitted")
               for record in records)
    first = records[0]
    assert first["receipt"] and first["scores"]

    saved = json.loads((run_dir / SNAPSHOT_NAME).read_text())
    last = records[-1]["event"]
    assert saved["run_id"] == last["run_id"]
    assert saved["source"] == "local"
    assert saved["positions"] == last["snapshot"]["positions"]
    assert saved["warnings"] == last["snapshot"]["warnings"]


def _conflict_incorrect(_prompt, _n):
    return json.dumps({
        "stance": "conflict", "aspect": "incorrect", "note": "private"})


def test_local_snapshot_has_positions_arguments_votes_aspects_and_metrics(
        tmp_path):
    _run_dir_path, records = _drive(
        tmp_path, LiveApopsisSession, observer_reply=_conflict_incorrect)
    snapshot = records[0]["event"]["snapshot"]

    assert snapshot["stage"] == 1
    assert snapshot["issue"]["label"] == "Legitimacy?"
    assert snapshot["positions"]
    assert snapshot["arguments"]
    assert snapshot["votes"]
    assert any(vote.get("aspect") for vote in snapshot["votes"])
    for position in snapshot["positions"]:
        assert 0.0 <= position["acceptance"] <= 1.0
        assert 0.0 <= position["quality"] <= 1.0
        assert set(position["aspects"]) == set(ASPECTS)
    for argument in snapshot["arguments"]:
        assert 0.0 <= argument["acceptance"] <= 1.0
        assert 0.0 <= argument["quality"] <= 1.0
        assert "aspect" in argument
    assert set(snapshot["aspect_breakdown"]) == set(ASPECTS)
    assert set(snapshot["stance_clusters"]) == {"1"}
    assert set(snapshot["metrics"]) == METRIC_KEYS
    assert isinstance(snapshot["acceptance_mean"], float)
    assert isinstance(snapshot["quality_mean"], float)
    assert snapshot["scored_positions"] == len(snapshot["positions"])
    assert snapshot["unmatched"] == []
    assert set(snapshot["artifacts"]) == {
        "payload", "receipt", "scores", "metrics"}


def test_remote_sync_uses_the_canonical_loopback(tmp_path):
    with ApopsisLoopbackServer() as server:
        server.state.score_factory = lambda _run_id: [
            {"turn_index": 1, "acceptance": 0.91, "quality": 0.84}]

        def factory(run_dir):
            return LiveApopsisSession(
                run_dir, base_url=server.base_url, live_score_wait_s=0.2)

        _run_dir_path, records = _drive(tmp_path, factory)

    snapshot = records[0]["event"]["snapshot"]
    assert records[0]["event"]["source"] == "remote"
    assert records[0]["event"]["import_id"].startswith("import-")
    assert _position(snapshot, 1)["acceptance"] == pytest.approx(0.91)
    assert _position(snapshot, 1)["quality"] == pytest.approx(0.84)
    scores = json.loads(records[0]["scores"])
    assert scores["scores"][0]["turn_index"] == 1
    # A remote missing score stays absent rather than borrowing local math.
    later = records[-1]["event"]["snapshot"]
    assert "acceptance" not in _position(later, 2)


def test_servlet_transport_syncs_through_the_servlet_stub(tmp_path):
    def conflict_incorrect(_prompt, _n):
        return json.dumps({
            "stance": "conflict", "aspect": "incorrect",
            "note": "private"})

    with ServletLoopbackServer() as server:
        server.state.scores = {1: 0.77}

        def factory(run_dir):
            return LiveApopsisSession(
                run_dir, base_url=server.base_url, transport="servlet",
                username="alice", password="pw", live_score_wait_s=0.2)

        run_dir, records = _drive(
            tmp_path, factory, observer_reply=conflict_incorrect)

        assert records[0]["event"]["source"] == "remote"
        receipt = json.loads((run_dir / APOPSIS_RECEIPT_NAME).read_text())
        assert receipt["transport"] == "servlet"
        assert receipt["import_id"].startswith("https://apopsis.example/")
        assert (run_dir / SCORES_NAME).is_file()
        attacks = [
            request for request in server.state.requests
            if request["path"].endswith("AttackCommentServlet")]
        assert attacks
        # The speaker's own assertion is authoritative: the shared active
        # fixture rebuts in the ``insufficient`` aspect, so that is the aspect
        # sent even though the observers conflict as ``incorrect``.
        assert attacks[0]["body"].get("aspect") == "insufficient"


def test_remote_failure_is_a_warning(tmp_path):
    url = _closed_url()

    def factory(run_dir):
        return LiveApopsisSession(
            run_dir, base_url=url, max_retries=0, timeout_s=0.2,
            live_score_wait_s=0.05)

    run_dir, records = _drive(tmp_path, factory)

    failed = records[0]["event"]
    assert failed["status"] == "failed"
    assert failed["warnings"]
    assert (run_dir / APOPSIS_PAYLOAD_NAME).is_file()
    assert json.loads(
        (run_dir / APOPSIS_PAYLOAD_NAME).read_text())["run_id"]


def test_an_unreadable_run_folder_is_a_failed_event(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    session = LiveApopsisSession(run_dir, live_score_wait_s=0.05)
    try:
        event = session.sync(1)
    finally:
        session.close()

    assert event is not None
    assert event["status"] == "failed"
    assert event["warnings"]
    assert event["snapshot"]["positions"] == []
    assert str(tmp_path) not in " ".join(event["warnings"])


def test_a_partial_servlet_submission_is_retried(tmp_path):
    run_dir, _records = _drive(tmp_path, LiveApopsisSession, turns=2)
    with ServletLoopbackServer() as server:
        server.state.scores = {3: 0.77, 4: 0.66}
        server.state.fail_on = "AttackCommentServlet"
        server.state.fail_at_call = 1
        session = LiveApopsisSession(
            run_dir, base_url=server.base_url, transport="servlet",
            username="alice", password="pw", live_score_wait_s=0.2)
        try:
            first = session.sync(2)
            second = session.sync(2)
        finally:
            session.close()

    assert first["status"] == "partial"
    assert first["warnings"]
    assert second["status"] == "scored"
    assert second["import_id"].startswith("https://apopsis.example/")
    receipt = json.loads((run_dir / APOPSIS_RECEIPT_NAME).read_text())
    assert receipt["status"] == "scored"
    assert (run_dir / SCORES_NAME).is_file()


def test_no_base_url_selects_the_local_engine(tmp_path):
    run_dir, records = _drive(tmp_path, LiveApopsisSession)

    event = records[0]["event"]
    assert event["source"] == "local"
    receipt = json.loads((run_dir / APOPSIS_RECEIPT_NAME).read_text())
    assert receipt["base_url"].startswith("http://127.0.0.1:")
    assert receipt["base_url"] != "http://127.0.0.1:0"


def test_second_sync_updates_scores(tmp_path):
    _run_dir_path, records = _drive(tmp_path, LiveApopsisSession, turns=2)

    first = records[0]
    second = records[1]
    assert first["event"]["turn_index"] == 1
    assert second["event"]["turn_index"] == 2
    first_acceptance = _position(first["event"]["snapshot"], 1)["acceptance"]
    second_acceptance = _position(second["event"]["snapshot"], 1)["acceptance"]
    assert abs(first_acceptance - second_acceptance) > 1e-9
    assert first["scores"] != second["scores"]
    first_receipt = json.loads(first["receipt"])
    second_receipt = json.loads(second["receipt"])
    assert first_receipt["payload_sha256"] != second_receipt["payload_sha256"]


def test_live_calls_are_bounded_but_settle_uses_the_configured_wait(monkeypatch):
    monkeypatch.setenv("APOPSIS_SCORE_WAIT_S", "7")
    session = LiveApopsisSession(
        base_url="http://127.0.0.1:9", timeout_s=30, max_retries=5)
    try:
        live = session._client_for(settle=False)
        settle = session._client_for(settle=True)
    finally:
        session.close()

    assert live.config.timeout_s == 2.0
    assert live.config.max_retries == 0
    assert live.config.score_wait_s == pytest.approx(1.5)
    assert settle.config.timeout_s == 30
    assert settle.config.max_retries == 5
    assert settle.config.score_wait_s == pytest.approx(7.0)
