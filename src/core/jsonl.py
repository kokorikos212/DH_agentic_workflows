"""Append-only JSON Lines with thread- and process-safe writes.

Several writers in the Studio's deployment are concurrent by nature: the MCP
operator server handles tools on worker threads, a second MCP transport can
be running as another process, and a research script may append to the same
audit/telemetry file while the app is live.  A plain ``open(..., "a")`` plus
``write`` is not enough — buffered writers can interleave and leave a line
that no reader can parse, and the subsequent ``json.loads`` failure looks
like data corruption to the operator.

The writer below serialises both layers:

* a process-local ``threading.Lock`` per resolved path, and
* an ``flock`` on the open descriptor, which also excludes other processes
  on the same host.

Each record is serialised first and then written with ``O_APPEND`` in one
``os.write`` (looping only for a short write), so a reader sees whole lines
or, at worst, the previous file state.
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any, Dict, Iterable, List

_LOCKS: Dict[str, threading.Lock] = {}
_LOCKS_GUARD = threading.Lock()


def _thread_lock(path: Path) -> threading.Lock:
    key = str(path)
    with _LOCKS_GUARD:
        lock = _LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _LOCKS[key] = lock
        return lock


def _flock(descriptor: int) -> None:
    try:
        import fcntl
    except ImportError:  # pragma: no cover - Windows fallback
        return
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
    except OSError:  # pragma: no cover - filesystems without flock
        pass


def _unlock(descriptor: int) -> None:
    try:
        import fcntl
    except ImportError:  # pragma: no cover - Windows fallback
        return
    try:
        fcntl.flock(descriptor, fcntl.LOCK_UN)
    except OSError:  # pragma: no cover
        pass


def append_jsonl(path: Path | str, record: Dict[str, Any], *,
                 fsync: bool = False) -> None:
    """Append one JSON object as a line to *path*.

    Parent directories are created on demand.  *fsync* is off by default:
    telemetry and audit lines are not worth an fsync per event, and the
    experiment log may emit thousands.  Callers that need durability (for
    example a final manifest) can ask for it explicitly.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False, default=str,
                      separators=(",", ":")) + "\n"
    data = line.encode("utf-8")
    lock = _thread_lock(target.resolve())
    with lock:
        descriptor = os.open(
            target, os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o644)
        try:
            _flock(descriptor)
            try:
                view = memoryview(data)
                while view:
                    written = os.write(descriptor, view)
                    if written <= 0:
                        raise OSError("short write appending a JSON line")
                    view = view[written:]
                if fsync:
                    os.fsync(descriptor)
            finally:
                _unlock(descriptor)
        finally:
            os.close(descriptor)


def read_jsonl(path: Path | str) -> List[Dict[str, Any]]:
    """Read the parseable objects from *path*; a torn line is skipped."""
    target = Path(path)
    if not target.is_file():
        return []
    rows: List[Dict[str, Any]] = []
    try:
        lines: Iterable[str] = target.read_text(
            encoding="utf-8", errors="replace").splitlines()
        for line in lines:
            if not line.strip():
                continue
            try:
                payload = json.loads(line)
            except ValueError:
                continue
            if isinstance(payload, dict):
                rows.append(payload)
    except OSError:
        return rows
    return rows
