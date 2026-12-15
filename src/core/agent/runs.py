"""Pause registry for in-flight agent runs.

A streamed run is identified by its telemetry ``cell_id`` (the id the SPA
receives in the stream's ``start`` envelope). The dashboard can ask it to
pause through ``POST /api/agent/pause``; the loop checks the returned event
at every model and tool boundary.

Pausing is deliberately cooperative: a tool that is already executing is
allowed to finish, because Python threads cannot be cancelled safely and
many tools hold open files or network sockets. The UI shows that gap as
"pause pending" and "paused" only once the loop has actually stopped.

A paused loop leaves a :class:`PausedRun` checkpoint here. Continuing claims
it (single-use) and re-enters the loop with the same conversation and any
queued tool calls, so the agent resumes its process instead of starting over.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

_lock = threading.Lock()
_events: Dict[str, threading.Event] = {}
_owners: Dict[str, str] = {}

#: Paused loops waiting to be re-entered, keyed by the cell id the SPA saw.
#: Bounded so an operator who pauses many runs without continuing them cannot
#: grow the process without limit; the oldest checkpoint is evicted first.
_paused: Dict[str, "PausedRun"] = {}
_MAX_PAUSED = 32


@dataclass
class PausedRun:
    """The state needed to re-enter a paused loop at its saved boundary.

    ``messages`` is the chat-completions conversation as it stood when the
    loop stopped. ``pending_tool_calls`` are the calls of the current
    assistant turn that had not started yet — the paused loop deliberately
    skips them, so Continue executes them before asking the model anything
    new. ``messages`` is ``None`` only for a pause that landed before the
    first model call; such a run simply starts from the top.
    """

    payload: Dict[str, Any]
    messages: Optional[List[Dict[str, Any]]]
    iteration: int
    tool_log: List[Dict[str, Any]] = field(default_factory=list)
    telemetry: List[Dict[str, Any]] = field(default_factory=list)
    pending_tool_calls: List[Dict[str, str]] = field(default_factory=list)
    elapsed_seconds: float = 0.0
    task_description: str = ""
    owner: str = ""


def save_paused_state(run_id: str, state: PausedRun) -> None:
    """Checkpoint *state* under *run_id* so the SPA can continue it."""
    with _lock:
        if not state.owner:
            state.owner = _owners.get(run_id, "")
        _paused[run_id] = state
        while len(_paused) > _MAX_PAUSED:
            _paused.pop(next(iter(_paused)))


def paused_owner(run_id: str) -> str:
    """The verified owner of a paused checkpoint, or ``""`` when unknown."""
    with _lock:
        state = _paused.get(run_id)
    if state is None:
        return ""
    if state.owner:
        return state.owner
    payload = state.payload if isinstance(state.payload, dict) else {}
    return str(payload.get("user_id") or "")


def take_paused_state(run_id: str) -> Optional[PausedRun]:
    """Claim the checkpoint for *run_id*.

    Removal makes Continue single-use: two clicks, or two tabs, cannot both
    resume the same loop.
    """
    with _lock:
        return _paused.pop(run_id, None)


def discard_paused_state(run_id: str) -> None:
    """Drop a checkpoint that will not be continued (used by tests)."""
    with _lock:
        _paused.pop(run_id, None)


def register_run(run_id: str, owner: str = "") -> threading.Event:
    """Create the pause handle for *run_id* and return it to the worker."""
    event = threading.Event()
    with _lock:
        _events[run_id] = event
        if owner:
            _owners[run_id] = str(owner)
    return event


def owner_of(run_id: str) -> str:
    """The verified user that started *run_id*, or ``""`` when unknown."""
    with _lock:
        return _owners.get(run_id, "")


def release_run(run_id: str) -> None:
    """Forget a finished run; late pause requests then report no-op."""
    with _lock:
        _events.pop(run_id, None)
        _owners.pop(run_id, None)


def request_pause(run_id: str) -> bool:
    """Ask *run_id* to stop at its next boundary.

    Returns ``False`` when the run is unknown — already finished, or never
    existed — so the endpoint can tell the UI the request was a no-op.
    """
    with _lock:
        event = _events.get(run_id)
    if event is None:
        return False
    event.set()
    return True
