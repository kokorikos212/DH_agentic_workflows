"""Timing recorder: exact phase arithmetic, token accounting and report shape.

These tests drive the real `TimingRecorder` with a hand-advanced monotonic
stub clock — no sleeps and no doubles standing in for the recorder itself.
They pin §9.9's arithmetic and the §10.6 `timings.json` shape, including the
strict/partial token rules and the report's content-safety guarantees.
"""

import json
import re
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402,F401 — binds talos_src and the engine roots

from talos_src.core.deliberation.timing import (  # noqa: E402
    CallTiming,
    RunTiming,
    TimingRecorder,
    TurnTiming,
    _utc_now,
)
from talos_src.core.deliberation.types import (  # noqa: E402
    TOKEN_ACCOUNTING_MODES,
    DeliberationOptions,
)


class StubClock:
    """A monotonic clock the test advances by hand, in milliseconds."""

    def __init__(self):
        self.ms = 0.0

    def __call__(self):
        return self.ms / 1000.0

    def at(self, ms):
        self.ms = float(ms)


class FlakyClock(StubClock):
    """A stub clock that raises on its first ``failures`` calls."""

    def __init__(self, failures=1):
        super().__init__()
        self.failures = failures

    def __call__(self):
        if self.failures > 0:
            self.failures -= 1
            raise RuntimeError("clock unavailable")
        return super().__call__()


def _call(
    *,
    agent_id="Habermas",
    role="active",
    turn=1,
    attempt=1,
    model="deepseek-chat",
    ok=True,
    ms=10.0,
    prompt_chars=100,
    reply_chars=40,
    prompt_tokens=6,
    completion_tokens=4,
    total_tokens=10,
    fallback=False,
):
    return CallTiming(
        agent_id=agent_id,
        role=role,
        turn=turn,
        attempt=attempt,
        model=model,
        ok=ok,
        ms=ms,
        prompt_chars=prompt_chars,
        reply_chars=reply_chars,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        fallback=fallback,
    )


def _run_with_calls(*active_calls, observer_calls=(), reply_chars=10,
                    active_ms=100.0):
    """One committed turn whose active phase lasts ``active_ms``."""
    clock = StubClock()
    recorder = TimingRecorder("run", clock=clock)
    recorder.start()
    recorder.begin_turns()
    recorder.begin_turn(1, "Habermas")
    with recorder.phase("active"):
        clock.at(active_ms)
    for call in active_calls:
        recorder.add_active_call(call)
    for call in observer_calls:
        recorder.add_observer_call(call)
    recorder.end_turn(reply_chars=reply_chars)
    return recorder.finish()


def _rich_run():
    """Three committed turns with retries, parallel observers and a fallback.

    Wall timeline (ms): setup ends 120.0; turns close at 419.4, 681.9 and
    865.6; the run finishes at 900.0. Turn 2 carries a 5.0 ms unaccounted gap.
    """
    clock = StubClock()
    now = 0.0

    def elapse(ms):
        nonlocal now
        now += ms
        clock.at(now)

    recorder = TimingRecorder("run-abc", clock=clock)
    recorder.start()
    elapse(120.0)
    recorder.begin_turns()

    recorder.begin_turn(1, "Habermas")
    with recorder.phase("active"):
        elapse(200.0)
    with recorder.phase("validation"):
        elapse(1.0)
    with recorder.phase("observer_wall"):
        elapse(90.0)
    with recorder.phase("commit"):
        elapse(8.0)
    with recorder.phase("self_observation"):
        elapse(0.4)
    recorder.add_active_call(_call(
        turn=1, attempt=1, ms=200.0, prompt_chars=1000, reply_chars=98,
        prompt_tokens=600, completion_tokens=40, total_tokens=640))
    recorder.add_active_call(_call(
        turn=1, attempt=2, ms=0.0, prompt_chars=1100, reply_chars=98,
        prompt_tokens=660, completion_tokens=40, total_tokens=700))
    recorder.add_observer_call(_call(
        agent_id="Wittgenstein", role="observer", turn=1, ms=80.0,
        prompt_chars=900, reply_chars=70, prompt_tokens=500,
        completion_tokens=20, total_tokens=520))
    recorder.end_turn(reply_chars=98)

    recorder.begin_turn(2, "Wittgenstein")
    with recorder.phase("active"):
        elapse(150.0)
    with recorder.phase("validation"):
        elapse(2.0)
    with recorder.phase("observer_wall"):
        elapse(100.0)
    with recorder.phase("commit"):
        elapse(5.0)
    with recorder.phase("self_observation"):
        elapse(0.5)
    elapse(5.0)  # outside every phase: a measured accounting gap
    recorder.add_active_call(_call(
        agent_id="Wittgenstein", turn=2, ms=150.0, prompt_chars=800,
        reply_chars=50, prompt_tokens=400, completion_tokens=30,
        total_tokens=430))
    recorder.add_observer_call(_call(
        agent_id="Newton", role="observer", turn=2, ms=80.0,
        prompt_chars=700, reply_chars=40, prompt_tokens=300,
        completion_tokens=15, total_tokens=315))
    recorder.add_observer_call(_call(
        agent_id="Habermas", role="observer", turn=2, ms=70.0,
        prompt_chars=650, reply_chars=35, prompt_tokens=250,
        completion_tokens=10, total_tokens=260))
    recorder.end_turn(reply_chars=50)

    recorder.begin_turn(3, "Newton")
    with recorder.phase("active"):
        elapse(120.0)
    with recorder.phase("validation"):
        elapse(0.5)
    with recorder.phase("observer_wall"):
        elapse(60.0)
    with recorder.phase("commit"):
        elapse(3.0)
    with recorder.phase("self_observation"):
        elapse(0.2)
    recorder.add_active_call(_call(
        agent_id="Newton", turn=3, ms=120.0, prompt_chars=750,
        reply_chars=60, prompt_tokens=350, completion_tokens=25,
        total_tokens=375))
    recorder.add_observer_call(_call(
        agent_id="Habermas", role="observer", turn=3, ms=40.0,
        prompt_chars=600, reply_chars=30, ok=False, fallback=True,
        prompt_tokens=None, completion_tokens=None, total_tokens=None))
    recorder.end_turn(reply_chars=60)

    elapse(34.4)
    return recorder.finish()


# ── phase arithmetic ─────────────────────────────────────────────────────────

def test_fixed_clock_produces_exact_phase_totals():
    clock = StubClock()
    recorder = TimingRecorder("run", clock=clock)
    recorder.start()                    # setup starts at 0.0
    clock.at(100.0)
    recorder.begin_turns()              # setup ends at 100.0
    recorder.begin_turn(1, "Habermas")  # turn starts at 100.0
    with recorder.phase("active"):
        clock.at(1300.0)                # 1200.0
    with recorder.phase("validation"):
        clock.at(1301.0)                # 1.0
    with recorder.phase("commit"):
        clock.at(1309.0)                # 8.0
    with recorder.phase("self_observation"):
        clock.at(1309.4)                # 0.4
    with recorder.phase("observer_wall"):
        clock.at(2209.4)                # 900.0
    recorder.add_active_call(_call(total_tokens=100))
    turn = recorder.end_turn(reply_chars=40)
    clock.at(2210.0)
    run = recorder.finish()
    assert round(turn.turn_total_ms, 1) == 2109.4
    assert round(turn.unaccounted_ms, 1) == 0.0
    assert run.setup_ms == 100.0
    assert run.turns_ms == turn.turn_total_ms
    assert round(run.teardown_ms, 1) == 0.6


def test_summary_sums_every_phase_and_turn():
    clock = StubClock()
    recorder = TimingRecorder("run", clock=clock)
    recorder.start()
    clock.at(100.0)
    recorder.begin_turns()

    recorder.begin_turn(1, "A")
    with recorder.phase("active"):
        clock.at(200.0)                 # 100.0
    with recorder.phase("validation"):
        clock.at(210.0)                 # 10.0
    with recorder.phase("commit"):
        clock.at(220.0)                 # 10.0
    with recorder.phase("self_observation"):
        clock.at(221.0)                 # 1.0
    with recorder.phase("observer_wall"):
        clock.at(321.0)                 # 100.0
    clock.at(350.0)                     # 29.0 ms outside every phase
    first = recorder.end_turn(reply_chars=20)

    recorder.begin_turn(2, "B")
    with recorder.phase("active"):
        clock.at(400.0)                 # 50.0
    second = recorder.end_turn(reply_chars=10)

    clock.at(450.0)
    run = recorder.finish()

    assert round(first.turn_total_ms, 1) == 250.0
    assert round(first.unaccounted_ms, 1) == 29.0
    assert round(second.turn_total_ms, 1) == 50.0
    assert round(second.unaccounted_ms, 1) == 0.0

    summary = run.summary()
    assert summary["setup_ms"] == 100.0
    assert summary["turns_ms"] == 300.0
    assert summary["active_ms"] == 150.0
    assert summary["observer_wall_ms"] == 100.0
    assert summary["observer_compute_ms"] == 0.0
    assert summary["model_ms"] == 150.0
    assert summary["turns_per_minute"] == 266.67  # 2 / (450 ms / 60 000)
    assert round(run.duration_ms, 1) == 450.0
    assert round(run.teardown_ms, 1) == 50.0
    assert round(run.unaccounted_ms, 1) == 0.0


def test_phase_and_run_unaccounted_clamp_at_zero():
    clock = StubClock()
    recorder = TimingRecorder("run", clock=clock)
    recorder.start()
    clock.at(100.0)
    recorder.begin_turns()
    recorder.begin_turn(1, "A")
    with recorder.phase("active"):
        clock.at(90.0)                  # backwards: clamped to zero
    clock.at(150.0)
    turn = recorder.end_turn(reply_chars=5)
    assert turn.active_ms == 0.0
    assert round(turn.turn_total_ms, 1) == 50.0
    assert round(turn.unaccounted_ms, 1) == 50.0

    clock.at(120.0)                     # backwards before finish
    run = recorder.finish()
    assert run.teardown_ms == 0.0
    assert run.unaccounted_ms == 0.0
    assert run.report(DeliberationOptions())["phase_totals"]["unaccounted_ms"] == 0.0


def test_phase_records_even_when_the_body_raises():
    clock = StubClock()
    recorder = TimingRecorder("run", clock=clock)
    recorder.start()
    recorder.begin_turns()
    recorder.begin_turn(1, "A")
    with pytest.raises(RuntimeError, match="boom"):
        with recorder.phase("validation"):
            clock.at(50.0)
            raise RuntimeError("boom")
    turn = recorder.end_turn(reply_chars=0)
    assert round(turn.validation_ms, 1) == 50.0


def test_nested_observers_measure_parallelism_and_model_time():
    clock = StubClock()
    recorder = TimingRecorder("run", clock=clock)
    recorder.start()
    recorder.begin_turns()
    recorder.begin_turn(1, "Habermas")
    with recorder.phase("active"):
        clock.at(100.0)                 # 100.0 ms
    with recorder.phase("observer_wall"):
        recorder.add_observer_call(_call(
            agent_id="Wittgenstein", role="observer", ms=80.0))
        recorder.add_observer_call(_call(
            agent_id="Newton", role="observer", ms=80.0))
        clock.at(200.0)                 # 100.0 ms wall for 160.0 ms compute
    recorder.add_active_call(_call(ms=100.0))
    recorder.end_turn(reply_chars=10)
    run = recorder.finish()

    summary = run.summary()
    assert summary["active_ms"] == 100.0
    assert summary["observer_compute_ms"] == 160.0
    assert summary["observer_parallelism"] > 1.0
    assert summary["observer_parallelism"] == 1.6
    assert summary["model_ms"] == round(
        summary["active_ms"] + summary["observer_compute_ms"], 1)
    assert summary["model_ms"] == 260.0

    report = run.report(DeliberationOptions())
    assert report["efficiency"]["observer_parallelism"] == 1.6
    assert report["phase_totals"]["model_ms"] == 260.0


# ── efficiency rates ─────────────────────────────────────────────────────────

def test_efficiency_rates_use_the_documented_denominators():
    clock = StubClock()
    recorder = TimingRecorder("run", clock=clock)
    recorder.start()
    recorder.begin_turns()

    recorder.begin_turn(1, "A")
    with recorder.phase("active"):
        clock.at(250.0)                 # 250.0 ms
    recorder.add_active_call(_call(completion_tokens=20, total_tokens=50))
    recorder.end_turn(reply_chars=60)

    recorder.begin_turn(2, "B")
    with recorder.phase("active"):
        clock.at(500.0)                 # 250.0 ms
    recorder.add_active_call(_call(completion_tokens=30, total_tokens=70))
    recorder.end_turn(reply_chars=40)

    clock.at(1000.0)
    run = recorder.finish()

    summary = run.summary()
    assert summary["turns_per_minute"] == 120.0      # 2 / (1000 / 60 000)
    assert summary["observer_parallelism"] is None   # no observer wall time

    efficiency = run.report(DeliberationOptions())["efficiency"]
    assert efficiency["turns_per_minute"] == 120.0
    assert efficiency["chars_per_active_second"] == 200.0   # 100 chars / 0.5 s
    assert efficiency["tokens_per_active_second"] == 100.0  # 50 tokens / 0.5 s
    assert efficiency["observer_parallelism"] is None


def test_undefined_rates_are_none():
    clock = StubClock()
    recorder = TimingRecorder("run", clock=clock)
    recorder.start()
    recorder.begin_turns()
    run = recorder.finish()

    summary = run.summary()
    assert summary["duration_ms"] == 0.0
    assert summary["turns_per_minute"] is None
    assert summary["observer_parallelism"] is None

    report = run.report(DeliberationOptions())
    assert report["efficiency"] == {
        "turns_per_minute": None,
        "chars_per_active_second": None,
        "tokens_per_active_second": None,
        "observer_parallelism": None,
    }


def test_real_zero_numerators_are_zero_not_none():
    clock = StubClock()
    recorder = TimingRecorder("run", clock=clock)
    recorder.start()
    recorder.begin_turns()
    recorder.begin_turn(1, "A")
    with recorder.phase("active"):
        clock.at(500.0)
    recorder.add_active_call(_call(
        ms=500.0, prompt_tokens=0, completion_tokens=0, total_tokens=0))
    recorder.end_turn(reply_chars=0)
    run = recorder.finish()

    summary = run.summary()
    assert summary["turns_per_minute"] == 120.0
    assert summary["tokens_complete"] is True
    assert summary["total_tokens"] == 0

    efficiency = run.report(DeliberationOptions())["efficiency"]
    assert efficiency["chars_per_active_second"] == 0.0
    assert efficiency["tokens_per_active_second"] == 0.0
    assert efficiency["observer_parallelism"] is None


# ── token accounting ─────────────────────────────────────────────────────────

def test_strict_accounting_nulls_all_totals_when_one_call_omits_usage():
    reported = _call(
        prompt_tokens=10, completion_tokens=5, total_tokens=15)
    missing = _call(
        agent_id="Wittgenstein", role="observer", model="deepseek-chat",
        prompt_tokens=None, completion_tokens=None, total_tokens=None)
    run = _run_with_calls(reported, observer_calls=(missing,))

    summary = run.summary("strict")
    assert summary["total_tokens"] is None
    assert summary["tokens_complete"] is False
    assert summary["token_reported_calls"] == 1
    assert summary["token_missing_calls"] == 1

    report = run.report(DeliberationOptions(token_accounting="strict"))
    assert report["tokens"] == {
        "prompt": None,
        "completion": None,
        "total": None,
        "complete": False,
        "reported_calls": 1,
        "missing_calls": 1,
    }
    assert report["efficiency"]["tokens_per_active_second"] is None


def test_partial_accounting_sums_only_reported_calls_and_stays_incomplete():
    reported = _call(
        prompt_tokens=10, completion_tokens=5, total_tokens=15)
    missing = _call(
        agent_id="Wittgenstein", role="observer", model="deepseek-chat",
        prompt_tokens=None, completion_tokens=None, total_tokens=None)
    run = _run_with_calls(reported, observer_calls=(missing,))

    summary = run.summary("partial")
    assert summary["total_tokens"] == 15
    assert summary["tokens_complete"] is False
    assert summary["token_reported_calls"] == 1
    assert summary["token_missing_calls"] == 1

    report = run.report(DeliberationOptions(token_accounting="partial"))
    assert report["tokens"] == {
        "prompt": 10,
        "completion": 5,
        "total": 15,
        "complete": False,
        "reported_calls": 1,
        "missing_calls": 1,
    }
    # 5 completion tokens over 100 ms of active time.
    assert report["efficiency"]["tokens_per_active_second"] == 50.0


def test_no_reported_usage_yields_null_sums_in_both_modes():
    missing = _call(
        prompt_tokens=None, completion_tokens=None, total_tokens=10)
    run = _run_with_calls(missing)

    for mode in TOKEN_ACCOUNTING_MODES:
        summary = run.summary(mode)
        assert summary["total_tokens"] is None
        assert summary["tokens_complete"] is False
        assert summary["token_reported_calls"] == 0
        assert summary["token_missing_calls"] == 1

        report = run.report(DeliberationOptions(token_accounting=mode))
        assert report["tokens"]["prompt"] is None
        assert report["tokens"]["completion"] is None
        assert report["tokens"]["total"] is None
        assert report["tokens"]["complete"] is False
        assert report["efficiency"]["tokens_per_active_second"] is None


def test_review_focus_partial_usage_call_is_missing():
    good = _call(
        prompt_tokens=100, completion_tokens=50, total_tokens=150)
    partial_usage = _call(
        agent_id="Wittgenstein", role="observer", model="deepseek-chat",
        prompt_tokens=None, completion_tokens=7, total_tokens=10)
    run = _run_with_calls(good, observer_calls=(partial_usage,))

    # The non-null fields stay on the call record itself ...
    observer = run.turns[0].observer_calls[0]
    assert observer.prompt_tokens is None
    assert observer.completion_tokens == 7
    assert observer.total_tokens == 10

    # ... but the call counts as missing and is never summed.
    strict = run.summary("strict")
    assert strict["total_tokens"] is None
    assert strict["tokens_complete"] is False
    assert strict["token_reported_calls"] == 1
    assert strict["token_missing_calls"] == 1

    partial = run.summary("partial")
    assert partial["total_tokens"] == 150
    assert partial["tokens_complete"] is False

    report = run.report(DeliberationOptions(token_accounting="partial"))
    assert report["tokens"] == {
        "prompt": 100,
        "completion": 50,
        "total": 150,
        "complete": False,
        "reported_calls": 1,
        "missing_calls": 1,
    }


def test_all_calls_reporting_usage_is_complete():
    run = _run_with_calls(
        _call(prompt_tokens=10, completion_tokens=5, total_tokens=15),
        observer_calls=(_call(
            agent_id="Wittgenstein", role="observer",
            prompt_tokens=4, completion_tokens=2, total_tokens=6),),
    )
    summary = run.summary()
    assert summary["tokens_complete"] is True
    assert summary["total_tokens"] == 21
    assert summary["token_reported_calls"] == 2
    assert summary["token_missing_calls"] == 0

    report = run.report(DeliberationOptions())
    assert report["tokens"] == {
        "prompt": 14,
        "completion": 7,
        "total": 21,
        "complete": True,
        "reported_calls": 2,
        "missing_calls": 0,
    }


def test_zero_call_run_is_never_token_complete():
    clock = StubClock()
    recorder = TimingRecorder("zero", clock=clock)
    recorder.start()
    recorder.begin_turns()
    run = recorder.finish()

    for mode in TOKEN_ACCOUNTING_MODES:
        summary = run.summary(mode)
        assert summary["provider_calls"] == 0
        assert summary["total_tokens"] is None
        assert summary["tokens_complete"] is False
        assert summary["token_reported_calls"] == 0
        assert summary["token_missing_calls"] == 0


def test_summary_rejects_an_unknown_token_accounting_mode():
    run = _run_with_calls(_call())
    with pytest.raises(ValueError, match="token_accounting"):
        run.summary("estimated")


# ── clock failures ───────────────────────────────────────────────────────────

def test_raising_clock_is_caught_warned_once_and_the_run_continues():
    clock = FlakyClock(failures=1)
    warnings = []
    recorder = TimingRecorder("run", clock=clock, warnings=warnings)

    recorder.start()                    # raises, falls back to 0.0
    clock.at(100.0)
    recorder.begin_turns()
    recorder.begin_turn(1, "Habermas")
    with recorder.phase("active"):
        clock.at(200.0)
    recorder.add_active_call(_call(ms=100.0))
    turn = recorder.end_turn(reply_chars=10)
    run = recorder.finish()

    assert recorder.warnings is warnings
    assert len(warnings) == 1
    assert "clock" in warnings[0]
    assert round(turn.active_ms, 1) == 100.0
    assert round(run.setup_ms, 1) == 100.0
    assert round(run.duration_ms, 1) == 200.0


def test_always_raising_clock_never_breaks_the_run_and_warns_once():
    warnings = []
    recorder = TimingRecorder(
        "run", clock=FlakyClock(failures=10 ** 6), warnings=warnings)
    recorder.start()
    recorder.begin_turns()
    recorder.begin_turn(1, "A")
    with recorder.phase("active"):
        pass
    recorder.add_active_call(_call(ms=0.0))
    turn = recorder.end_turn(reply_chars=0)
    run = recorder.finish()
    report = run.report(DeliberationOptions())

    assert len(warnings) == 1
    assert turn.turn_total_ms == 0.0
    assert run.duration_ms == 0.0
    assert report["duration_ms"] == 0.0
    assert report["turns"][0]["active_ms"] == 0.0


# ── lifecycle ────────────────────────────────────────────────────────────────

def test_snapshot_uses_zero_teardown_and_no_finished_at():
    clock = StubClock()
    recorder = TimingRecorder("run-1", clock=clock)
    recorder.start()
    clock.at(100.0)
    recorder.begin_turns()
    recorder.begin_turn(1, "A")
    with recorder.phase("active"):
        clock.at(200.0)
    recorder.end_turn(reply_chars=5)
    clock.at(250.0)

    snap = recorder.snapshot()
    assert snap.finished_at is None
    assert snap.teardown_ms == 0.0
    assert round(snap.duration_ms, 1) == 250.0
    assert snap.setup_ms == 100.0
    assert round(snap.turns_ms, 1) == 100.0
    assert round(snap.unaccounted_ms, 1) == 50.0
    assert len(snap.turns) == 1

    clock.at(260.0)
    run = recorder.finish()
    assert run.finished_at is not None
    assert round(run.teardown_ms, 1) == 60.0
    assert round(run.duration_ms, 1) == 260.0


def test_finish_is_idempotent_and_set_run_id_updates_reports():
    clock = StubClock()
    recorder = TimingRecorder("placeholder", clock=clock)
    recorder.start()
    clock.at(100.0)
    recorder.begin_turns()
    recorder.set_run_id("run-42")
    recorder.begin_turn(1, "A")
    with recorder.phase("active"):
        clock.at(200.0)
    recorder.end_turn(reply_chars=1)
    clock.at(260.0)

    first = recorder.finish()
    clock.at(99999.0)
    second = recorder.finish()
    assert second is first
    assert round(second.duration_ms, 1) == 260.0
    assert second.run_id == "run-42"
    assert recorder.snapshot().run_id == "run-42"

    recorder.set_run_id("run-99")
    assert recorder.snapshot().run_id == "run-99"
    assert recorder.finish().run_id == "run-99"


def test_call_and_turn_timings_keep_raw_floats_until_serialization():
    clock = StubClock()
    recorder = TimingRecorder("run", clock=clock)
    recorder.start()
    recorder.begin_turns()
    recorder.begin_turn(1, "A")
    with recorder.phase("active"):
        clock.at(1.2345)
    recorder.add_active_call(_call(ms=1.2345))
    turn = recorder.end_turn(reply_chars=0)
    run = recorder.finish()

    assert turn.active_ms == pytest.approx(1.2345, abs=1e-9)
    assert turn.active_attempts[0].ms == 1.2345
    assert run.summary()["active_ms"] == 1.2
    report = run.report(DeliberationOptions())
    assert report["turns"][0]["active_ms"] == 1.2
    assert report["turns"][0]["active_attempts"][0]["ms"] == 1.2


# ── report shape and content safety ─────────────────────────────────────────

SUMMARY_KEYS = [
    "duration_ms",
    "setup_ms",
    "turns_ms",
    "teardown_ms",
    "active_ms",
    "observer_wall_ms",
    "observer_compute_ms",
    "model_ms",
    "provider_calls",
    "retries",
    "total_tokens",
    "tokens_complete",
    "token_reported_calls",
    "token_missing_calls",
    "turns_per_minute",
    "observer_parallelism",
]


def test_summary_has_exactly_the_documented_keys():
    summary = _rich_run().summary("partial")
    assert list(summary) == SUMMARY_KEYS
    assert summary == {
        "duration_ms": 900.0,
        "setup_ms": 120.0,
        "turns_ms": 745.6,
        "teardown_ms": 34.4,
        "active_ms": 470.0,
        "observer_wall_ms": 250.0,
        "observer_compute_ms": 270.0,
        "model_ms": 740.0,
        "provider_calls": 8,
        "retries": 1,
        "total_tokens": 3240,
        "tokens_complete": False,
        "token_reported_calls": 7,
        "token_missing_calls": 1,
        "turns_per_minute": 200.0,
        "observer_parallelism": 1.08,
    }


def test_report_has_the_documented_shape_and_round_trips():
    run = _rich_run()
    report = run.report(DeliberationOptions("vault", "continue", "partial"))

    assert list(report) == [
        "run_id", "started_at", "finished_at", "options", "duration_ms",
        "phase_totals", "counts", "tokens", "efficiency", "turns",
    ]
    assert report["run_id"] == "run-abc"
    assert re.fullmatch(
        r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", report["started_at"])
    assert re.fullmatch(
        r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", report["finished_at"])
    assert report["options"] == {
        "observer_roster": "vault",
        "on_disconnect": "continue",
        "token_accounting": "partial",
        "memory_enabled": True,
        "apopsis_live": True,
    }
    assert report["duration_ms"] == 900.0
    assert report["phase_totals"] == {
        "setup_ms": 120.0,
        "turns_ms": 745.6,
        "teardown_ms": 34.4,
        "unaccounted_ms": 0.0,
        "active_ms": 470.0,
        "validation_ms": 3.5,
        "commit_ms": 16.0,
        "self_observation_ms": 1.1,
        "observer_wall_ms": 250.0,
        "observer_compute_ms": 270.0,
        "model_ms": 740.0,
    }
    assert report["counts"] == {
        "turns": 3,
        "active_calls": 3,
        "active_attempts": 4,
        "observer_calls": 4,
        "provider_calls": 8,
        "retries": 1,
        "observer_fallbacks": 1,
        "failures": 1,
    }
    assert report["tokens"] == {
        "prompt": 3060,
        "completion": 180,
        "total": 3240,
        "complete": False,
        "reported_calls": 7,
        "missing_calls": 1,
    }
    assert report["efficiency"] == {
        "turns_per_minute": 200.0,
        "chars_per_active_second": 442.55,
        "tokens_per_active_second": 382.98,
        "observer_parallelism": 1.08,
    }

    # JSON round-trip: every value is a plain JSON scalar or container.
    assert json.loads(json.dumps(report)) == report

    turn_keys = {
        "turn", "agent_id", "active_ms", "validation_ms", "commit_ms",
        "self_observation_ms", "observer_wall_ms", "turn_total_ms",
        "unaccounted_ms", "reply_chars", "active_attempts", "observer_calls",
    }
    call_keys = {
        "agent_id", "role", "turn", "attempt", "model", "ok", "ms",
        "prompt_chars", "reply_chars", "prompt_tokens", "completion_tokens",
        "total_tokens", "fallback",
    }
    assert len(report["turns"]) == 3
    for turn in report["turns"]:
        assert set(turn) == turn_keys
        for call in turn["active_attempts"] + turn["observer_calls"]:
            assert set(call) == call_keys
    assert [turn["unaccounted_ms"] for turn in report["turns"]] == [
        0.0, 5.0, 0.0]


def _walk_report(node):
    if isinstance(node, dict):
        for key, value in node.items():
            yield key, value
            yield from _walk_report(value)
    elif isinstance(node, list):
        for value in node:
            yield from _walk_report(value)


def _string_values(node):
    if isinstance(node, str):
        yield node
    elif isinstance(node, dict):
        for value in node.values():
            yield from _string_values(value)
    elif isinstance(node, list):
        for value in node:
            yield from _string_values(value)


def test_report_contains_no_prompt_reply_text_keys_or_paths():
    report = _rich_run().report(DeliberationOptions())
    payload = json.dumps(report)

    keys = {key for key, _ in _walk_report(report)}
    assert not keys & {"reply", "reply_text", "prompt_text", "system_prompt",
                       "content", "messages", "prompt_body"}

    # Every string in the report is timing metadata or an identifier; none
    # carries prompt/reply prose (the only "prompt" key is the token sum).
    allowed = {
        "run-abc", "Habermas", "Wittgenstein", "Newton",
        "active", "observer", "deepseek-chat",
        "scheme", "vault", "stop", "continue", "strict", "partial",
    }
    for value in _string_values(report):
        assert value in allowed or re.fullmatch(
            r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", value), value

    assert "/home/" not in payload
    assert "sk-" not in payload
    # Sizes, not content: the char counts are integers on the wire and the
    # token "prompt" is a numeric sum.
    call = report["turns"][0]["active_attempts"][0]
    assert isinstance(call["prompt_chars"], int)
    assert isinstance(call["reply_chars"], int)
    # The token "prompt" is a numeric sum or null, never text.
    assert not isinstance(report["tokens"]["prompt"], str)


def test_report_per_turn_values_sum_to_the_phase_totals():
    report = _rich_run().report(DeliberationOptions(token_accounting="partial"))
    turns = report["turns"]
    totals = report["phase_totals"]

    assert totals["turns_ms"] == round(
        sum(turn["turn_total_ms"] for turn in turns), 1)
    for field in ("active_ms", "validation_ms", "commit_ms",
                  "self_observation_ms", "observer_wall_ms"):
        assert totals[field] == round(sum(turn[field] for turn in turns), 1)
    assert totals["observer_compute_ms"] == round(
        sum(call["ms"] for turn in turns for call in turn["observer_calls"]), 1)
    assert totals["model_ms"] == round(
        totals["active_ms"] + totals["observer_compute_ms"], 1)

    for turn in turns:
        accounted = sum(turn[field] for field in (
            "active_ms", "validation_ms", "commit_ms",
            "self_observation_ms", "observer_wall_ms", "unaccounted_ms"))
        assert round(accounted, 1) == turn["turn_total_ms"]


def test_utc_now_matches_the_wire_format():
    assert re.fullmatch(
        r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", _utc_now())
