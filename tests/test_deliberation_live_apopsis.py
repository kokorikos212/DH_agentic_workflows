"""The engine streams one Apopsis snapshot after every committed turn."""

import json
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
from talos_src.core.deliberation.engine import run_deliberation  # noqa: E402
from talos_src.core.deliberation.types import DeliberationOptions  # noqa: E402
from talos_src.core.rag.vector_store import reset_stores  # noqa: E402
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


@pytest.fixture(autouse=True)
def _env(tmp_path, monkeypatch):
    monkeypatch.setenv("TALOS_RAG_ENABLED", "true")
    monkeypatch.setenv("TALOS_RAG_MIN_SCORE", "0.0")
    monkeypatch.setenv("TALOS_RAG_MIN_TOKEN_CAPITAL", "0")
    monkeypatch.delenv("APOPSIS_BASE_URL", raising=False)
    _configure_engine(tmp_path, monkeypatch)
    yield
    reset_stores()


def _vault(tmp_path: Path) -> Path:
    return (tmp_path / "data" / "users" / "alice" / "projects" / "thesis"
            / "Verse" / "02.research_vault")


def _stream(tmp_path: Path, *, turns: int = 2, options=None,
            live_factory=None):
    _seed_memory("Habermas")
    _seed_vault(tmp_path, turns=turns)
    with LoopbackServer() as stub:
        stub.state.active_reply = _active_reply
        stub.state.observer_reply = _observer_reply
        client = openai.OpenAI(api_key="loopback", base_url=stub.base_url)
        live = live_factory() if live_factory is not None else None
        events = list(run_deliberation(
            user_id="alice", project_id="thesis", topic="Legitimacy?",
            scheme=SCHEME_REL, max_chars=100, client=client,
            options=options or DeliberationOptions(memory_enabled=True),
            live_apopsis=live))
    return events


def _local_live() -> LiveApopsisSession:
    return LiveApopsisSession(user_id="alice", live_score_wait_s=0.2)


def test_each_turn_is_followed_by_an_apopsis_event(tmp_path):
    events = _stream(tmp_path, live_factory=_local_live)
    types = [event["type"] for event in events]
    assert types == [
        "start",
        "turn_start", "turn", "observations", "apopsis",
        "turn_start", "turn", "observations", "apopsis",
        "final",
    ]
    apopsis = [event for event in events if event["type"] == "apopsis"]
    assert [event["turn_index"] for event in apopsis] == [1, 2]
    for event in apopsis:
        assert event["source"] == "local"
        assert event["snapshot"]["positions"]
        assert event["snapshot"]["metrics"]


def test_live_scores_change_after_each_turn(tmp_path):
    events = _stream(tmp_path, live_factory=_local_live)
    apopsis = [event for event in events if event["type"] == "apopsis"]
    first = next(position for position in apopsis[0]["snapshot"]["positions"]
                 if position["turn_index"] == 1)
    second = next(position for position in apopsis[1]["snapshot"]["positions"]
                  if position["turn_index"] == 1)
    assert first["acceptance"] is not None
    assert second["acceptance"] is not None
    assert first["acceptance"] != pytest.approx(second["acceptance"])
    assert apopsis[1]["snapshot"]["stage"] == 2


def test_apopsis_files_exist_before_the_run_ends(tmp_path):
    _seed_memory("Habermas")
    _seed_vault(tmp_path, turns=2)
    with LoopbackServer() as stub:
        stub.state.active_reply = _active_reply
        stub.state.observer_reply = _observer_reply
        client = openai.OpenAI(api_key="loopback", base_url=stub.base_url)
        stream = run_deliberation(
            user_id="alice", project_id="thesis", topic="Legitimacy?",
            scheme=SCHEME_REL, max_chars=100, client=client,
            options=DeliberationOptions(memory_enabled=True),
            live_apopsis=_local_live())
        start = next(stream)
        run_dir = _vault(tmp_path) / start["run_dir"]
        for event in stream:
            if event["type"] == "apopsis":
                break
        assert event["turn_index"] == 1
        assert (run_dir / APOPSIS_PAYLOAD_NAME).is_file()
        assert (run_dir / APOPSIS_RECEIPT_NAME).is_file()
        assert (run_dir / SCORES_NAME).is_file()
        assert (run_dir / SNAPSHOT_NAME).is_file()
        rest = list(stream)
    assert rest[-1]["type"] == "final"
    assert rest[-1]["status"] == "completed"


def test_apopsis_off_keeps_the_old_event_sequence(tmp_path):
    events = _stream(
        tmp_path, options=DeliberationOptions(
            memory_enabled=True, apopsis_live=False))
    types = [event["type"] for event in events]
    assert "apopsis" not in types
    assert types == [
        "start",
        "turn_start", "turn", "observations",
        "turn_start", "turn", "observations",
        "final",
    ]
    assert events[0]["options"]["apopsis_live"] is False


def test_remote_loopback_live_path(tmp_path, monkeypatch):
    with ApopsisLoopbackServer() as server:
        server.state.score_factory = lambda _run_id: [
            {"turn_index": 1, "acceptance": 0.91, "quality": 0.84},
            {"turn_index": 2, "acceptance": 0.72, "quality": 0.61},
        ]
        monkeypatch.setenv("APOPSIS_BASE_URL", server.base_url)
        events = _stream(tmp_path, live_factory=_local_live)

    apopsis = [event for event in events if event["type"] == "apopsis"]
    assert apopsis
    assert all(event["source"] == "remote" for event in apopsis)
    first = apopsis[0]
    assert first["import_id"].startswith("import-")
    position = next(item for item in first["snapshot"]["positions"]
                    if item["turn_index"] == 1)
    assert position["acceptance"] == pytest.approx(0.91)
    assert position["quality"] == pytest.approx(0.84)
