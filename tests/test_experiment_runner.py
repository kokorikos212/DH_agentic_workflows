# tests/test_experiment_runner.py
"""The real runner against a real loopback OpenAI-compatible server."""

import sys
import threading
import time
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402,F401 — binds talos_src

from talos_src.core.experiment.logbook import (  # noqa: E402
    log_path,
    read_memory_sidecar,
)
from talos_src.core.experiment.runner import (  # noqa: E402
    ActiveExperiments,
    ExperimentControl,
    preview_experiment,
    run_experiment,
)
from talos_src.core.experiment.vault import prepare_plan  # noqa: E402
from tests.deliberation_stub import LoopbackServer  # noqa: E402
from tests.test_experiment_vault import _seed  # noqa: E402


@pytest.fixture
def env(tmp_path, monkeypatch):
    # Same configuration the existing deliberation tests use, so the app
    # resolves the provider exactly as it does in production.
    from src.config import config as dh_config

    monkeypatch.setattr(dh_config, "project_root", tmp_path)
    monkeypatch.setenv("LLM_PROVIDER", "deepseek")
    monkeypatch.delenv("DEEPSEEK_KEY", raising=False)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setattr(dh_config, "llm_provider", "deepseek")
    monkeypatch.setattr(dh_config, "llm_api_key", "")
    monkeypatch.setattr(dh_config, "llm_model", "deepseek-chat")

    with LoopbackServer() as stub:
        monkeypatch.setattr(dh_config, "llm_api_key", "loopback-key")
        monkeypatch.setattr(dh_config, "llm_base_url", stub.base_url)
        vault = (tmp_path / "data" / "users" / "alice" / "projects"
                 / "thesis" / "Verse" / "02.research_vault")
        _seed(vault)
        yield stub, vault


def _run(events_out, **overrides):
    kwargs = dict(
        user_id="alice", project_id="thesis", scenario="Harbour",
        schema="triad", run_id="run1", control=ExperimentControl(),
        active=ActiveExperiments(),
    )
    kwargs.update(overrides)
    for event in run_experiment(**kwargs):
        events_out.append(event)


def test_preview_reports_the_chain(env):
    preview = preview_experiment(
        user_id="alice", project_id="thesis", scenario="Harbour",
        schema="triad")
    assert preview["ok"] is True
    assert [turn["speaker"] for turn in preview["turns"]] == [
        "alpha", "beta", "gamma"]
    assert preview["turns"][-1]["target"] == "alpha"
    assert preview["provider_calls"] == 6


def test_preview_requires_a_schema(env):
    stub, _ = env
    preview = preview_experiment(
        user_id="alice", project_id="thesis", scenario="Harbour")
    assert preview["ok"] is False
    assert "schema is required" in preview["error"]
    assert stub.state.requests == []


def test_run_writes_the_whole_log_and_streams_chunks(env):
    stub, vault = env
    stub.state.active_reply = lambda prompt, n: (
        f"PRIVATE-{n}" if "MODE: PRIVATE CONSIDERATION" in prompt
        else f"PUBLIC-{n}")
    events = []
    _run(events)

    start = next(event for event in events if event["type"] == "start")
    appends = [event for event in events if event["type"] == "append"]
    final = next(event for event in events if event["type"] == "final")
    assert start["cast"][0]["agent_id"] == "alpha"
    assert start["overview_path"] == (
        "EXPERIMENTS/Overviews/overview(harbour-triad).canvas")
    # Every event is attributable to the provider that produced it.
    assert start["provider"]["base_url"] == stub.base_url
    assert start["provider"]["default_model"] == "deepseek-chat"
    turn_events = [event for event in events if event["type"] == "turn"]
    assert turn_events
    assert all(event["provider"]["base_url"] == stub.base_url
               for event in turn_events)
    assert (vault / start["overview_path"]).is_file()
    assert final["ok"] is True and final["status"] == "complete"
    assert final["turns_completed"] == 3

    log_file = vault / final["log_path"]
    text = log_file.read_text(encoding="utf-8")
    joined = "".join(event["markdown"] for event in appends)
    assert text == joined
    assert "PRIVATE-0" in text and "PUBLIC-5" in text
    assert text.count("> [!quote]- Private consideration") == 3
    assert text.count("> [!abstract] Public statement") == 3
    assert "<!-- run:end run1 · complete -->" in text
    assert len(stub.state.requests) == 6


def test_every_call_writes_a_memory_callout_and_a_sidecar_row(env):
    stub, vault = env
    stub.state.active_reply = lambda prompt, n: f"REPLY-{n}"
    events = []
    _run(events)

    final = next(event for event in events if event["type"] == "final")
    log_file = vault / final["log_path"]
    rows = read_memory_sidecar(log_file)
    assert [row["phase"] for row in rows] == (
        ["consideration"] * 3 + ["statement"] * 3)
    assert [row["index"] for row in rows] == [1, 2, 3, 1, 2, 3]
    assert {row["run_id"] for row in rows} == {"run1"}
    assert all(row["trace"]["reason"] for row in rows)
    assert rows[0]["trace"]["query"]

    text = log_file.read_text(encoding="utf-8")
    assert text.count("> [!note] Memory ·") == 6
    # The streamed chunks and the file stay byte-for-byte equal.
    joined = "".join(event["markdown"] for event in events
                     if event["type"] == "append")
    assert joined == text


def test_overview_is_written_before_the_first_provider_call(env):
    stub, vault = env
    stub.state.active_gate = threading.Event()
    stub.state.active_gate_at = 0          # hold alpha's consideration call
    events = []
    worker = threading.Thread(target=lambda: _run(events))
    worker.start()
    deadline = time.monotonic() + 10.0
    while stub.state.active_calls < 1 and time.monotonic() < deadline:
        time.sleep(0.01)
    assert stub.state.active_calls == 1
    start = next(event for event in events if event["type"] == "start")
    overview = vault / start["overview_path"]
    assert overview.is_file()
    stub.state.active_gate.set()
    worker.join(timeout=10.0)
    assert not worker.is_alive()


def test_each_statement_sees_only_the_previous_statement(env):
    stub, _ = env
    stub.state.active_reply = lambda prompt, n: f"TEXT-{n}"
    events = []
    _run(events)

    statements = [
        request for request in stub.state.requests
        if "MODE: PUBLIC STATEMENT" in request["messages"][-1]["content"]
    ]
    assert len(statements) == 3
    turn2 = statements[1]["messages"][-1]["content"]
    assert "TEXT-3" in turn2            # alpha's statement, call index 3
    assert "TEXT-4" not in turn2        # beta's own statement does not exist yet
    assert "TEXT-0" not in turn2        # private opinions are not transcripts
    turn3 = statements[2]["messages"][-1]["content"]
    assert "TEXT-4" in turn3 and "TEXT-3" not in turn3


def test_empty_provider_reply_fails_the_run(env):
    stub, vault = env
    stub.state.active_reply = lambda prompt, n: ""
    events = []
    _run(events)
    final = events[-1]
    assert final["type"] == "final"
    assert final["ok"] is False and final["status"] == "failed"
    text = (vault / final["log_path"]).read_text(encoding="utf-8")
    assert "> [!failure] Run failed" in text
    assert "empty" in final["error"].lower()


def test_provider_error_fails_and_marks_the_log(env):
    stub, vault = env
    stub.state.active_status = 500
    events = []
    _run(events)
    final = events[-1]
    assert final["status"] == "failed"
    text = (vault / final["log_path"]).read_text(encoding="utf-8")
    assert "<!-- run:end run1 · failed -->" in text


def test_cancel_before_the_first_call_stops_and_marks_cancelled(env):
    stub, vault = env
    control = ExperimentControl()
    control.cancel()
    events = []
    _run(events, control=control)
    final = events[-1]
    assert final["status"] == "cancelled"
    assert stub.state.requests == []
    text = (vault / final["log_path"]).read_text(encoding="utf-8")
    assert "<!-- run:end run1 · cancelled -->" in text
    assert "> [!quote]-" not in text


def test_cancel_during_a_call_lets_it_finish_then_stops(env):
    stub, vault = env
    stub.state.active_gate = threading.Event()
    stub.state.active_gate_at = 1          # hold beta's consideration call
    control = ExperimentControl()
    events = []

    worker = threading.Thread(target=lambda: _run(events, control=control))
    worker.start()
    deadline = time.monotonic() + 10.0
    while stub.state.active_calls < 2 and time.monotonic() < deadline:
        time.sleep(0.01)
    assert stub.state.active_calls == 2   # alpha done; beta in flight

    control.cancel()
    stub.state.active_gate.set()
    worker.join(timeout=10.0)
    assert not worker.is_alive()
    final = events[-1]
    assert final["status"] == "cancelled"
    text = (vault / final["log_path"]).read_text(encoding="utf-8")
    # alpha's call finished and was written; beta's finished call is written
    # too before the loop stops at the next boundary.
    assert text.count("> [!quote]-") == 2
    assert "<!-- run:end run1 · cancelled -->" in text


def test_closing_the_generator_writes_the_cancelled_marker(env):
    stub, vault = env
    stub.state.active_reply = lambda prompt, n: f"TEXT-{n}"
    generator = run_experiment(
        user_id="alice", project_id="thesis", scenario="Harbour",
        schema="triad", run_id="run1", control=ExperimentControl(),
        active=ActiveExperiments())
    next(generator)
    next(generator)          # start, then the begin append
    generator.close()
    log_file = vault / "EXPERIMENTS" / "Logs" / (
        "log(harbour-triad-run1).md")
    text = log_file.read_text(encoding="utf-8")
    assert "<!-- run:end run1 · cancelled -->" in text


def test_two_runs_of_one_experiment_write_separate_files(env):
    first_events = []
    second_events = []
    _run(first_events, run_id="run1")
    _run(second_events, run_id="run2")
    _, vault = env
    first = next(event for event in first_events
                 if event["type"] == "start")["log_path"]
    second = next(event for event in second_events
                  if event["type"] == "start")["log_path"]
    assert first != second
    assert first.endswith("log(harbour-triad-run1).md")
    assert second.endswith("log(harbour-triad-run2).md")
    for relative in (first, second):
        text = (vault / relative).read_text(encoding="utf-8")
        assert text.count("## Run ·") == 1
        assert text.count("type: experiment-log") == 1


def test_second_writer_of_the_same_run_file_is_refused(env):
    stub, vault = env
    active = ActiveExperiments()
    plan = prepare_plan("alice", "thesis", "Harbour", schema="triad")
    file = log_path(vault, plan.scenario, plan.schema, "run1")
    assert active.acquire_log(file, "holder") is True
    try:
        events = []
        _run(events, active=active, control=ExperimentControl())
    finally:
        active.release_log(file, "holder")
    final = events[-1]
    assert final["type"] == "final"
    assert final["ok"] is False
    assert "already" in final["error"].lower()
    assert stub.state.requests == []
