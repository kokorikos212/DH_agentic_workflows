"""Per-turn telemetry cells for the conversational agent.

One agent request is one *cell*: a tiny session trace made of goal, tool-call,
tool-result, warning, error and metric events, each stamped with the time it
happened relative to the start of the run. The router streams those events to
the SPA while the model and its tools are still working, so the chat's
collapsible "Thought & Telemetry Cell" fills in live instead of appearing only
after the final reply.

A tool (or a library it calls) can report low-level progress without knowing
anything about HTTP or the SPA::

    from ..telemetry import emit_event
    emit_event("metric", "pdftotext extracted text", {"pages": 63})

:func:`emit_event` writes to the collector bound by the current agent run and
is a no-op everywhere else (scripts, direct tool calls, tests), so
instrumentation can live next to the work it describes.

The stream transport is newline-delimited JSON. Each line is either a
``start`` envelope, a ``telemetry`` envelope carrying one event, or the
``final`` envelope with the reply and the complete trace.
"""

from __future__ import annotations

import contextvars
import logging
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Callable, Dict, List, Optional
from uuid import uuid4

logger = logging.getLogger("talos.agent.telemetry")

#: Bounds on a detail payload. A tool result can be several kilobytes; the
#: cell shows a preview, not a transcript of the model's context window.
_MAX_DETAIL_STRING = 1200
_MAX_DETAIL_ITEMS = 12
_MAX_DETAIL_KEYS = 24
_MAX_DETAIL_DEPTH = 4


class TelemetryType(str, Enum):
    """The six event kinds the cell renderer colours and icons differently."""

    THOUGHT = "thought"
    TOOL_CALL = "tool_call"
    TOOL_RESULT = "tool_result"
    WARNING = "warning"
    ERROR = "error"
    METRIC = "metric"


def _utc_now() -> str:
    return (datetime.now(timezone.utc)
            .isoformat(timespec="milliseconds")
            .replace("+00:00", "Z"))


def _bounded_detail(value: Any, *, depth: int = 0) -> Any:
    """Return a JSON-safe copy with strings/lists/depth bounded.

    The collector is on the hot path between a tool and the network; an
    accidentally huge payload must not become a huge stream chunk or a
    serialisation failure at the response boundary.
    """
    if depth >= _MAX_DETAIL_DEPTH:
        return str(value)[:_MAX_DETAIL_STRING]
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        if len(value) <= _MAX_DETAIL_STRING:
            return value
        return value[:_MAX_DETAIL_STRING - 1] + "…"
    if isinstance(value, dict):
        bounded: Dict[str, Any] = {}
        limit = (_MAX_DETAIL_KEYS if len(value) <= _MAX_DETAIL_KEYS
                 else _MAX_DETAIL_KEYS - 1)
        for key, item in list(value.items())[:limit]:
            bounded[str(key)] = _bounded_detail(item, depth=depth + 1)
        if len(value) > limit:
            bounded["…"] = f"{len(value) - limit} more keys"
        return bounded
    if isinstance(value, (list, tuple, set)):
        items = list(value)
        limit = (_MAX_DETAIL_ITEMS if len(items) <= _MAX_DETAIL_ITEMS
                 else _MAX_DETAIL_ITEMS - 1)
        bounded_items = [_bounded_detail(item, depth=depth + 1)
                         for item in items[:limit]]
        if len(items) > limit:
            bounded_items.append(f"… {len(items) - limit} more")
        return bounded_items
    return str(value)[:_MAX_DETAIL_STRING]


@dataclass(frozen=True)
class TelemetryEvent:
    """One entry in a cell's timeline."""

    event_type: TelemetryType
    label: str
    elapsed_ms: float
    detail: Optional[Dict[str, Any]] = None
    timestamp: str = field(default_factory=_utc_now)
    agent_id: str = "talos-agent"
    task_id: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "agent_id": self.agent_id,
            "task_id": self.task_id,
            "event_type": self.event_type.value,
            "label": self.label,
            "detail": self.detail,
            "elapsed_ms": round(float(self.elapsed_ms), 1),
        }


@dataclass
class AgentSessionTrace:
    """The complete record of one agent turn (or delegated task)."""

    session_id: str
    agent_name: str
    task_description: str
    status: str = "running"
    events: List[TelemetryEvent] = field(default_factory=list)
    total_duration_ms: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "session_id": self.session_id,
            "agent_name": self.agent_name,
            "task_description": self.task_description,
            "status": self.status,
            "events": [event.to_dict() for event in self.events],
            "total_duration_ms": round(float(self.total_duration_ms), 1),
        }


class TelemetryCollector:
    """Collects a run's events and fans them out to live subscribers.

    ``emit`` is safe to call from any thread; subscribers are invoked after
    the event has been recorded so a slow or broken sink can never lose the
    trace. A sink exception is logged and ignored.
    """

    def __init__(self, *, agent_id: str = "talos-agent",
                 task_description: str = "",
                 task_id: Optional[str] = None,
                 elapsed_offset: float = 0.0) -> None:
        self.trace = AgentSessionTrace(
            session_id=task_id or f"cell-{uuid4().hex[:12]}",
            agent_name=agent_id,
            task_description=task_description[:280],
        )
        # A continued run reports event times as if the clock had never been
        # paused: the offset is the active time elapsed before the checkpoint.
        self._started = time.monotonic() - max(0.0, elapsed_offset)
        self._sinks: List[Callable[[TelemetryEvent], None]] = []
        self._lock = threading.Lock()

    @property
    def cell_id(self) -> str:
        return self.trace.session_id

    def subscribe(self, sink: Callable[[TelemetryEvent], None]) -> None:
        with self._lock:
            self._sinks.append(sink)

    def emit(self, event_type: Any, label: str,
             detail: Optional[Dict[str, Any]] = None) -> TelemetryEvent:
        kind = (event_type if isinstance(event_type, TelemetryType)
                else TelemetryType(str(event_type)))
        event = TelemetryEvent(
            event_type=kind,
            label=str(label),
            elapsed_ms=round((time.monotonic() - self._started) * 1000, 1),
            detail=_bounded_detail(detail) if detail is not None else None,
            agent_id=self.trace.agent_name,
            task_id=self.cell_id,
        )
        with self._lock:
            self.trace.events.append(event)
            sinks = list(self._sinks)
        for sink in sinks:
            try:
                sink(event)
            except Exception:  # a broken listener must not stop the run
                logger.warning("telemetry subscriber failed", exc_info=True)
        return event

    def finish(self, status: str) -> None:
        self.trace.status = status
        self.trace.total_duration_ms = round(
            (time.monotonic() - self._started) * 1000, 1)


#: The collector bound to the current agent run. FastAPI runs the synchronous
#: endpoint in a threadpool worker; the value is confined to that request and
#: the worker thread started by the streaming endpoint binds its own copy.
_CURRENT: contextvars.ContextVar[Optional[TelemetryCollector]] = (
    contextvars.ContextVar("talos_agent_telemetry", default=None))


def bind_collector(collector: TelemetryCollector):
    """Make ``collector`` the target of :func:`emit_event` in this context."""
    return _CURRENT.set(collector)


def unbind_collector(token) -> None:
    _CURRENT.reset(token)


def emit_event(event_type: Any, label: str,
               detail: Optional[Dict[str, Any]] = None
               ) -> Optional[TelemetryEvent]:
    """Report a low-level event to the active run, if there is one.

    Tools call this directly; outside an agent run it returns ``None`` and
    does nothing, which keeps scripts and the offline tool tests unaffected.
    """
    collector = _CURRENT.get()
    if collector is None:
        return None
    try:
        return collector.emit(event_type, label, detail)
    except Exception:
        # Instrumentation must never break the work it is describing.
        logger.warning("could not record telemetry event %r", label,
                       exc_info=True)
        return None
