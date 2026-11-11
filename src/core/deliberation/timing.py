"""Monotonic timing recorder and the strict/partial token reports.

The run has three non-overlapping wall segments -- setup, turns and teardown --
and every turn has five sequential phases. Durations are measured with an
injectable monotonic clock; only serialization rounds. The recorder never
breaks the run it describes: clock failures are caught, warned once and
replaced by the last known time.

The token rules are honest by construction. A call reports usage only when
``prompt_tokens``, ``completion_tokens`` and ``total_tokens`` are all non-null.
``"strict"`` publishes sums only when every call reported; ``"partial"`` sums
the calls that did and stays visibly incomplete. Missing values are ``None``,
never zero.
"""

from __future__ import annotations

import logging
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from typing import Any, Callable, Dict, Iterator, List, Literal, Optional

from .types import TOKEN_ACCOUNTING_MODES, DeliberationOptions

__all__ = ["CallTiming", "TurnTiming", "RunTiming", "TimingRecorder"]

_LOGGER = logging.getLogger(__name__)
_CLOCK_WARNING = "timing clock failed; continuing with the last known time"
_MS_PER_SECOND = 1000.0
_MS_PER_MINUTE = 60_000.0


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _round_ms(value: float) -> float:
    """Persisted durations carry one decimal; the value stays a number."""
    return round(float(value), 1)


def _round_rate(value: float) -> float:
    return round(float(value), 2)


@dataclass(frozen=True)
class CallTiming:
    agent_id: str
    role: str                 # "active" | "observer"
    turn: int
    attempt: int
    model: str
    ok: bool
    ms: float
    prompt_chars: int
    reply_chars: int
    prompt_tokens: Optional[int]
    completion_tokens: Optional[int]
    total_tokens: Optional[int]
    fallback: bool = False


@dataclass(frozen=True)
class TurnTiming:
    turn: int
    agent_id: str
    active_ms: float
    validation_ms: float
    commit_ms: float
    self_observation_ms: float
    observer_wall_ms: float
    turn_total_ms: float
    unaccounted_ms: float
    reply_chars: int
    active_attempts: tuple[CallTiming, ...]
    observer_calls: tuple[CallTiming, ...]


def _split_calls(turns: tuple[TurnTiming, ...]):
    active = [call for turn in turns for call in turn.active_attempts]
    observers = [call for turn in turns for call in turn.observer_calls]
    return active, observers


def _usage_reported(call: CallTiming) -> bool:
    return (call.prompt_tokens is not None
            and call.completion_tokens is not None
            and call.total_tokens is not None)


def _token_totals(turns: tuple[TurnTiming, ...],
                  token_accounting: str) -> Dict[str, Any]:
    if token_accounting not in TOKEN_ACCOUNTING_MODES:
        raise ValueError(
            f"token_accounting must be one of {TOKEN_ACCOUNTING_MODES}")
    active, observers = _split_calls(turns)
    calls = active + observers
    provider_calls = len(calls)
    reported = [call for call in calls if _usage_reported(call)]
    reported_calls = len(reported)
    missing_calls = provider_calls - reported_calls
    complete = provider_calls > 0 and missing_calls == 0

    if token_accounting == "strict":
        publish = missing_calls == 0 and provider_calls > 0
    else:  # partial
        publish = reported_calls > 0

    if publish:
        prompt = sum(call.prompt_tokens for call in reported)
        completion = sum(call.completion_tokens for call in reported)
        total = sum(call.total_tokens for call in reported)
    else:
        prompt = completion = total = None

    return {
        "prompt": prompt,
        "completion": completion,
        "total": total,
        "complete": complete,
        "reported_calls": reported_calls,
        "missing_calls": missing_calls,
    }


def _raw_phase_totals(turns: tuple[TurnTiming, ...]) -> Dict[str, float]:
    return {
        "active_ms": sum((turn.active_ms for turn in turns), 0.0),
        "validation_ms": sum((turn.validation_ms for turn in turns), 0.0),
        "commit_ms": sum((turn.commit_ms for turn in turns), 0.0),
        "self_observation_ms": sum(
            (turn.self_observation_ms for turn in turns), 0.0),
        "observer_wall_ms": sum(
            (turn.observer_wall_ms for turn in turns), 0.0),
        "observer_compute_ms": sum(
            (call.ms for turn in turns for call in turn.observer_calls), 0.0),
        "turns_ms": sum((turn.turn_total_ms for turn in turns), 0.0),
    }


def _reported_phase_totals(turns: tuple[TurnTiming, ...]) -> Dict[str, float]:
    """Phase totals summed from the per-turn numbers the report publishes.

    Rounding each per-turn duration first keeps the report's promise that the
    turn rows add up to the phase totals, instead of drifting by a tenth.
    """
    active = _round_ms(sum(
        (_round_ms(turn.active_ms) for turn in turns), 0.0))
    validation = _round_ms(sum(
        (_round_ms(turn.validation_ms) for turn in turns), 0.0))
    commit = _round_ms(sum(
        (_round_ms(turn.commit_ms) for turn in turns), 0.0))
    self_observation = _round_ms(sum(
        (_round_ms(turn.self_observation_ms) for turn in turns), 0.0))
    observer_wall = _round_ms(sum(
        (_round_ms(turn.observer_wall_ms) for turn in turns), 0.0))
    observer_compute = _round_ms(sum(
        (_round_ms(call.ms) for turn in turns for call in turn.observer_calls),
        0.0))
    return {
        "active_ms": active,
        "validation_ms": validation,
        "commit_ms": commit,
        "self_observation_ms": self_observation,
        "observer_wall_ms": observer_wall,
        "observer_compute_ms": observer_compute,
        "turns_ms": _round_ms(sum(
            (_round_ms(turn.turn_total_ms) for turn in turns), 0.0)),
        "model_ms": _round_ms(active + observer_compute),
    }


def _efficiency(turns: tuple[TurnTiming, ...], duration_ms: float,
                tokens: Dict[str, Any]) -> Dict[str, Any]:
    raw = _raw_phase_totals(turns)
    active_ms = raw["active_ms"]
    observer_wall_ms = raw["observer_wall_ms"]
    reply_chars = sum(turn.reply_chars for turn in turns)

    if duration_ms > 0:
        turns_per_minute = _round_rate(
            len(turns) / (duration_ms / _MS_PER_MINUTE))
    else:
        turns_per_minute = None

    if active_ms > 0:
        active_seconds = active_ms / _MS_PER_SECOND
        chars_per_active_second = _round_rate(reply_chars / active_seconds)
        if tokens["completion"] is None:
            tokens_per_active_second = None
        else:
            tokens_per_active_second = _round_rate(
                tokens["completion"] / active_seconds)
    else:
        chars_per_active_second = None
        tokens_per_active_second = None

    if observer_wall_ms > 0:
        observer_parallelism = _round_rate(
            raw["observer_compute_ms"] / observer_wall_ms)
    else:
        observer_parallelism = None

    return {
        "turns_per_minute": turns_per_minute,
        "chars_per_active_second": chars_per_active_second,
        "tokens_per_active_second": tokens_per_active_second,
        "observer_parallelism": observer_parallelism,
    }


def _call_report(call: CallTiming) -> Dict[str, Any]:
    return {
        "agent_id": call.agent_id,
        "role": call.role,
        "turn": call.turn,
        "attempt": call.attempt,
        "model": call.model,
        "ok": call.ok,
        "ms": _round_ms(call.ms),
        "prompt_chars": call.prompt_chars,
        "reply_chars": call.reply_chars,
        "prompt_tokens": call.prompt_tokens,
        "completion_tokens": call.completion_tokens,
        "total_tokens": call.total_tokens,
        "fallback": call.fallback,
    }


def _turn_report(turn: TurnTiming) -> Dict[str, Any]:
    return {
        "turn": turn.turn,
        "agent_id": turn.agent_id,
        "active_ms": _round_ms(turn.active_ms),
        "validation_ms": _round_ms(turn.validation_ms),
        "commit_ms": _round_ms(turn.commit_ms),
        "self_observation_ms": _round_ms(turn.self_observation_ms),
        "observer_wall_ms": _round_ms(turn.observer_wall_ms),
        "turn_total_ms": _round_ms(turn.turn_total_ms),
        "unaccounted_ms": _round_ms(max(0.0, turn.unaccounted_ms)),
        "reply_chars": turn.reply_chars,
        "active_attempts": [
            _call_report(call) for call in turn.active_attempts],
        "observer_calls": [
            _call_report(call) for call in turn.observer_calls],
    }


@dataclass(frozen=True)
class RunTiming:
    run_id: str
    started_at: str
    finished_at: Optional[str]
    duration_ms: float
    setup_ms: float
    turns_ms: float
    teardown_ms: float
    unaccounted_ms: float
    turns: tuple[TurnTiming, ...]

    def summary(
        self,
        token_accounting: Literal["strict", "partial"] = "strict",
    ) -> Dict[str, Any]:
        """The compact timing block used by `run.json` and the final event."""
        tokens = _token_totals(self.turns, token_accounting)
        phases = _reported_phase_totals(self.turns)
        efficiency = _efficiency(self.turns, self.duration_ms, tokens)
        active, observers = _split_calls(self.turns)
        calls = active + observers
        return {
            "duration_ms": _round_ms(self.duration_ms),
            "setup_ms": _round_ms(self.setup_ms),
            "turns_ms": phases["turns_ms"],
            "teardown_ms": _round_ms(self.teardown_ms),
            "active_ms": phases["active_ms"],
            "observer_wall_ms": phases["observer_wall_ms"],
            "observer_compute_ms": phases["observer_compute_ms"],
            "model_ms": phases["model_ms"],
            "provider_calls": len(calls),
            "retries": sum(1 for call in calls if call.attempt > 1),
            "total_tokens": tokens["total"],
            "tokens_complete": tokens["complete"],
            "token_reported_calls": tokens["reported_calls"],
            "token_missing_calls": tokens["missing_calls"],
            "turns_per_minute": efficiency["turns_per_minute"],
            "observer_parallelism": efficiency["observer_parallelism"],
        }

    def report(self, options: DeliberationOptions) -> Dict[str, Any]:
        """The tool-facing §10.6 `timings.json` object.

        Sizes only: no prompt text, reply text, API keys or absolute paths.
        """
        tokens = _token_totals(self.turns, options.token_accounting)
        phases = _reported_phase_totals(self.turns)
        efficiency = _efficiency(self.turns, self.duration_ms, tokens)
        active, observers = _split_calls(self.turns)
        calls = active + observers
        return {
            "run_id": self.run_id,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "options": asdict(options),
            "duration_ms": _round_ms(self.duration_ms),
            "phase_totals": {
                "setup_ms": _round_ms(self.setup_ms),
                "turns_ms": phases["turns_ms"],
                "teardown_ms": _round_ms(self.teardown_ms),
                "unaccounted_ms": _round_ms(max(0.0, self.unaccounted_ms)),
                "active_ms": phases["active_ms"],
                "validation_ms": phases["validation_ms"],
                "commit_ms": phases["commit_ms"],
                "self_observation_ms": phases["self_observation_ms"],
                "observer_wall_ms": phases["observer_wall_ms"],
                "observer_compute_ms": phases["observer_compute_ms"],
                "model_ms": phases["model_ms"],
            },
            "counts": {
                "turns": len(self.turns),
                # One logical active call per turn; retries add attempts.
                "active_calls": sum(
                    1 for turn in self.turns if turn.active_attempts),
                "active_attempts": len(active),
                "observer_calls": len(observers),
                "provider_calls": len(calls),
                "retries": sum(1 for call in calls if call.attempt > 1),
                "observer_fallbacks": sum(
                    1 for call in observers if call.fallback),
                "failures": sum(1 for call in calls if not call.ok),
            },
            "tokens": tokens,
            "efficiency": efficiency,
            "turns": [_turn_report(turn) for turn in self.turns],
        }


class _OpenTurn:
    """Mutable state for the turn currently being measured."""

    __slots__ = ("turn", "agent_id", "started", "phases",
                 "active_calls", "observer_calls")

    def __init__(self, turn: int, agent_id: str, started: float) -> None:
        self.turn = turn
        self.agent_id = agent_id
        self.started = started
        self.phases: Dict[str, float] = {}
        self.active_calls: List[CallTiming] = []
        self.observer_calls: List[CallTiming] = []


class TimingRecorder:
    """Measure a deliberation run without ever being able to fail it."""

    def __init__(
        self,
        run_id: str,
        *,
        clock: Callable[[], float] = time.monotonic,
        wall_clock: Callable[[], str] = _utc_now,
        warnings: Optional[List[str]] = None,
    ) -> None:
        self._run_id = run_id
        self._clock = clock
        self._wall_clock = wall_clock
        self.warnings: List[str] = warnings if warnings is not None else []
        self._last_time: Optional[float] = None
        self._last_wall: Optional[str] = None
        self._clock_warned = False
        self._started_at: Optional[str] = None
        self._start_time: Optional[float] = None
        self._setup_end: Optional[float] = None
        self._setup_ms = 0.0
        self._turns: List[TurnTiming] = []
        self._open: Optional[_OpenTurn] = None
        self._last_turn_close: Optional[float] = None
        self._finished: Optional[RunTiming] = None

    # ── clock plumbing ───────────────────────────────────────────────────────

    def _warn_clock_failure(self) -> None:
        if self._clock_warned:
            return
        self._clock_warned = True
        _LOGGER.warning(_CLOCK_WARNING)
        self.warnings.append(_CLOCK_WARNING)

    def _safe_clock(self) -> float:
        try:
            value = float(self._clock())
        except Exception:  # noqa: BLE001 — the stopwatch must not fail the run
            self._warn_clock_failure()
            return self._last_time if self._last_time is not None else 0.0
        self._last_time = value
        return value

    def _safe_wall_clock(self) -> str:
        try:
            value = self._wall_clock()
        except Exception:  # noqa: BLE001 — the same rule as the monotonic clock
            self._warn_clock_failure()
            return self._last_wall if self._last_wall is not None else ""
        self._last_wall = value
        return value

    # ── lifecycle ────────────────────────────────────────────────────────────

    def set_run_id(self, run_id: str) -> None:
        self._run_id = run_id
        if self._finished is not None:
            self._finished = replace(self._finished, run_id=run_id)

    def start(self) -> None:
        self._start_time = self._safe_clock()
        self._started_at = self._safe_wall_clock()

    def begin_turns(self) -> None:
        self._setup_end = self._safe_clock()
        origin = self._start_time if self._start_time is not None else 0.0
        self._setup_ms = max(
            0.0, (self._setup_end - origin) * _MS_PER_SECOND)

    def begin_turn(self, turn: int, agent_id: str) -> None:
        # An earlier turn that never reached end_turn is abandoned; only
        # committed turns belong to the report.
        self._open = _OpenTurn(turn, agent_id, self._safe_clock())

    @contextmanager
    def phase(self, name: str) -> Iterator[None]:
        entry = self._safe_clock()
        try:
            yield
        finally:
            # Always record, even when the body raised.
            if self._open is not None:
                elapsed = max(
                    0.0, (self._safe_clock() - entry) * _MS_PER_SECOND)
                phases = self._open.phases
                phases[name] = phases.get(name, 0.0) + elapsed

    def add_active_call(self, call: CallTiming) -> None:
        if self._open is not None:
            self._open.active_calls.append(call)

    def add_observer_call(self, call: CallTiming) -> None:
        if self._open is not None:
            self._open.observer_calls.append(call)

    def end_turn(self, *, reply_chars: int) -> TurnTiming:
        if self._open is None:
            raise RuntimeError("end_turn called without begin_turn")
        open_turn = self._open
        closed_at = self._safe_clock()
        turn_total_ms = max(
            0.0, (closed_at - open_turn.started) * _MS_PER_SECOND)
        phases = open_turn.phases
        accounted_ms = sum(phases.values(), 0.0)
        turn = TurnTiming(
            turn=open_turn.turn,
            agent_id=open_turn.agent_id,
            active_ms=phases.get("active", 0.0),
            validation_ms=phases.get("validation", 0.0),
            commit_ms=phases.get("commit", 0.0),
            self_observation_ms=phases.get("self_observation", 0.0),
            observer_wall_ms=phases.get("observer_wall", 0.0),
            turn_total_ms=turn_total_ms,
            unaccounted_ms=max(0.0, turn_total_ms - accounted_ms),
            reply_chars=reply_chars,
            active_attempts=tuple(open_turn.active_calls),
            observer_calls=tuple(open_turn.observer_calls),
        )
        self._turns.append(turn)
        self._last_turn_close = closed_at
        self._open = None
        return turn

    # ── run views ────────────────────────────────────────────────────────────

    def _duration_ms(self, now: float) -> float:
        if self._start_time is None:
            return 0.0
        return max(0.0, (now - self._start_time) * _MS_PER_SECOND)

    def _teardown_origin(self, now: float) -> float:
        if self._last_turn_close is not None:
            return self._last_turn_close
        if self._setup_end is not None:
            return self._setup_end
        if self._start_time is not None:
            return self._start_time
        return now

    def _build_run(self, now: float, teardown_ms: float,
                   finished_at: Optional[str]) -> RunTiming:
        duration_ms = self._duration_ms(now)
        turns_ms = sum((turn.turn_total_ms for turn in self._turns), 0.0)
        started_at = self._started_at
        if started_at is None:
            started_at = self._safe_wall_clock()
        return RunTiming(
            run_id=self._run_id,
            started_at=started_at,
            finished_at=finished_at,
            duration_ms=duration_ms,
            setup_ms=self._setup_ms,
            turns_ms=turns_ms,
            teardown_ms=teardown_ms,
            unaccounted_ms=max(
                0.0, duration_ms - (self._setup_ms + turns_ms + teardown_ms)),
            turns=tuple(self._turns),
        )

    def snapshot(self) -> RunTiming:
        """An unfinished view: zero teardown, duration measured to now."""
        now = self._safe_clock()
        return self._build_run(now, teardown_ms=0.0, finished_at=None)

    def finish(self) -> RunTiming:
        """Close the run once; later calls return the finished record."""
        if self._finished is not None:
            return self._finished
        now = self._safe_clock()
        teardown_ms = max(
            0.0, (now - self._teardown_origin(now)) * _MS_PER_SECOND)
        run = self._build_run(
            now, teardown_ms=teardown_ms, finished_at=self._safe_wall_clock())
        self._finished = run
        return run
