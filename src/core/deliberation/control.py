"""Bounded run registry for multi-agent deliberation streams.

The streaming router reserves a slot before it starts a worker, binds the slot
to the engine's ``run_id`` once the start event arrives, and releases it in
``finally``. Cancelling sets only that run's ``cancel_event``; application
shutdown sets every event and joins the registered workers against one shared
grace budget. Pure threading — no model calls and no network I/O.
"""
from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass
from typing import Dict, Optional

from .types import RegistryFull, RunControl


@dataclass
class RunReservation:
    """One admitted run: its secret token, control handle and worker."""

    token: str
    control: RunControl
    run_id: Optional[str] = None
    worker: Optional[threading.Thread] = None
    owner: str = ""


class RunRegistry:
    """A bounded set of live runs guarded by a single lock.

    ``reserve`` admits a run and raises :class:`RegistryFull` once ``limit``
    live reservations exist — bound or not. One dict tracks reservations by
    their token; a second tracks the run ids bound to them.
    """

    def __init__(self, limit: int = 8) -> None:
        if limit < 1:
            raise ValueError("limit must be at least 1")
        self._limit = limit
        self._lock = threading.Lock()
        self._reservations: Dict[str, RunReservation] = {}
        self._run_ids: Dict[str, RunReservation] = {}

    def reserve(self, control: Optional[RunControl] = None, *,
                owner: str = "") -> RunReservation:
        """Admit a run, or raise :class:`RegistryFull` without mutating state."""
        with self._lock:
            if len(self._reservations) >= self._limit:
                raise RegistryFull("run registry is full")
            reservation = RunReservation(
                token=uuid.uuid4().hex,
                control=control if control is not None else RunControl(),
                owner=str(owner or ""),
            )
            self._reservations[reservation.token] = reservation
            return reservation

    def _live(self, reservation: RunReservation) -> RunReservation:
        """Return the stored reservation; reject unknown or expired tokens."""
        stored = self._reservations.get(reservation.token)
        if stored is None:
            raise ValueError("unknown or expired reservation token")
        return stored

    def bind(self, reservation: RunReservation, run_id: str) -> None:
        """Attach ``run_id`` to a live reservation exactly once."""
        if not isinstance(run_id, str) or not run_id:
            raise ValueError("run_id must be a non-empty string")
        with self._lock:
            stored = self._live(reservation)
            if stored.run_id == run_id:
                return
            owner = self._run_ids.get(run_id)
            if owner is not None and owner is not stored:
                raise ValueError(
                    f"run id {run_id!r} is bound to another reservation")
            if stored.run_id is not None:
                raise ValueError(
                    f"reservation is already bound to {stored.run_id!r}")
            stored.run_id = run_id
            self._run_ids[run_id] = stored

    def release(self, reservation: RunReservation) -> None:
        """Drop the reservation and its run-id mapping; idempotent."""
        with self._lock:
            stored = self._reservations.pop(reservation.token, None)
            if stored is None:
                return
            if (stored.run_id is not None
                    and self._run_ids.get(stored.run_id) is stored):
                del self._run_ids[stored.run_id]

    def set_worker(self, reservation: RunReservation,
                   worker: threading.Thread) -> None:
        """Record the thread that executes the run."""
        with self._lock:
            stored = self._live(reservation)
            stored.worker = worker

    def owner_of(self, run_id: str) -> str:
        """The verified user that admitted the live run, or ``""``."""
        with self._lock:
            reservation = self._run_ids.get(run_id)
            return reservation.owner if reservation is not None else ""

    def cancel(self, run_id: str) -> bool:
        """Set the named run's cancel event; False when no live run owns it."""
        with self._lock:
            reservation = self._run_ids.get(run_id)
            if reservation is None:
                return False
            reservation.control.cancel_event.set()
            return True

    def cancel_all(self) -> None:
        """Set every live run's cancel event, leaving disconnect flags alone."""
        with self._lock:
            for reservation in self._reservations.values():
                reservation.control.cancel_event.set()

    def shutdown(self, timeout: float = 5.0) -> None:
        """Cancel every run, then join workers on one shared time budget."""
        self.cancel_all()
        with self._lock:
            workers = []
            seen = set()
            for reservation in self._reservations.values():
                worker = reservation.worker
                if worker is None or id(worker) in seen:
                    continue
                seen.add(id(worker))
                workers.append(worker)

        current = threading.current_thread()
        deadline = time.monotonic() + max(0.0, timeout)
        for worker in workers:
            if worker is current or not worker.is_alive():
                continue
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            worker.join(remaining)

    def __len__(self) -> int:
        with self._lock:
            return len(self._reservations)
