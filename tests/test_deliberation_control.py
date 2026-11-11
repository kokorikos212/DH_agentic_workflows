"""Bounded run registry: admission, cancellation and shutdown joins.

These tests drive the real `RunRegistry` with real `RunControl` objects and
real worker threads. They pin §9.7's contract: admission is bounded by live
reservations, `cancel` touches only the named run, and shutdown sets every
cancel event and joins registered workers against one shared grace budget.
No model calls and no network.
"""

import sys
import threading
import time
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402,F401 — binds talos_src and the engine roots

from talos_src.core.deliberation.control import (  # noqa: E402
    RunRegistry,
    RunReservation,
)
from talos_src.core.deliberation.types import (  # noqa: E402
    RegistryFull,
    RunControl,
)


class _ObservableThread(threading.Thread):
    """A real thread that records when shutdown reaches its join."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.join_started = threading.Event()

    def join(self, timeout=None):
        self.join_started.set()
        return super().join(timeout)


def test_limit_below_one_is_rejected():
    with pytest.raises(ValueError):
        RunRegistry(limit=0)
    with pytest.raises(ValueError):
        RunRegistry(limit=-3)


def test_registry_bound_rejects_before_any_run_exists():
    registry = RunRegistry(limit=2)
    first = registry.reserve(RunControl())
    second = registry.reserve(RunControl())
    with pytest.raises(RegistryFull) as excinfo:
        registry.reserve(RunControl())
    assert str(excinfo.value) == "run registry is full"
    registry.release(first)
    assert len(registry) == 1
    registry.release(second)
    assert len(registry) == 0


def test_reserve_mints_a_unique_hex_token_and_a_fresh_control():
    registry = RunRegistry(limit=2)
    first = registry.reserve()
    second = registry.reserve()

    assert first.token != second.token
    assert len(first.token) == 32
    int(first.token, 16)  # a uuid4 hex token, not an arbitrary string

    assert isinstance(first.control, RunControl)
    assert first.control is not second.control
    assert not first.control.cancel_event.is_set()
    assert not first.control.client_disconnected.is_set()
    assert first.run_id is None
    assert first.worker is None


def test_reserve_keeps_the_supplied_control():
    registry = RunRegistry(limit=1)
    control = RunControl()

    reservation = registry.reserve(control)

    assert reservation.control is control


def test_len_counts_unbound_reservations():
    registry = RunRegistry(limit=3)
    first = registry.reserve()
    registry.reserve()
    registry.bind(first, "run-a")

    assert len(registry) == 2


def test_cancel_only_sets_the_named_run():
    registry = RunRegistry(limit=3)
    a = registry.reserve(RunControl())
    b = registry.reserve(RunControl())
    registry.bind(a, "run-a")
    registry.bind(b, "run-b")
    assert registry.cancel("run-a") is True
    assert a.control.cancel_event.is_set()
    assert not b.control.cancel_event.is_set()
    assert registry.cancel("missing") is False


def test_cancel_all_sets_every_event_and_leaves_disconnect_flags_alone():
    registry = RunRegistry(limit=3)
    reservations = [registry.reserve() for _ in range(3)]
    registry.bind(reservations[0], "run-a")

    registry.cancel_all()

    for reservation in reservations:
        assert reservation.control.cancel_event.is_set()
        assert not reservation.control.client_disconnected.is_set()


def test_bind_requires_a_live_reservation():
    registry = RunRegistry(limit=1)
    foreign = RunReservation(token="deadbeef", control=RunControl())
    with pytest.raises(ValueError):
        registry.bind(foreign, "run-a")

    reservation = registry.reserve()
    registry.release(reservation)
    with pytest.raises(ValueError):
        registry.bind(reservation, "run-a")

    assert len(registry) == 0
    assert registry.cancel("run-a") is False


def test_bind_refuses_a_run_id_owned_by_another_reservation():
    registry = RunRegistry(limit=3)
    owner = registry.reserve()
    other = registry.reserve()
    registry.bind(owner, "run-a")

    with pytest.raises(ValueError):
        registry.bind(other, "run-a")

    assert other.run_id is None
    assert registry.cancel("run-a") is True
    assert owner.control.cancel_event.is_set()
    assert not other.control.cancel_event.is_set()


def test_rebinding_the_same_pair_is_a_no_op():
    registry = RunRegistry(limit=2)
    reservation = registry.reserve()

    registry.bind(reservation, "run-a")
    registry.bind(reservation, "run-a")

    assert reservation.run_id == "run-a"
    assert len(registry) == 1
    assert registry.cancel("run-a") is True


def test_release_is_idempotent_and_clears_the_run_mapping():
    registry = RunRegistry(limit=2)
    reservation = registry.reserve()
    registry.bind(reservation, "run-a")

    registry.release(reservation)
    registry.release(reservation)

    assert len(registry) == 0
    assert registry.cancel("run-a") is False


def test_a_stale_release_never_removes_a_reused_run_mapping():
    registry = RunRegistry(limit=2)
    old = registry.reserve()
    new = registry.reserve()
    registry.bind(old, "run-a")
    registry.release(old)

    registry.bind(new, "run-a")
    registry.release(old)  # the stale reservation, released again

    assert registry.cancel("run-a") is True
    assert new.control.cancel_event.is_set()
    assert not old.control.cancel_event.is_set()


def test_set_worker_requires_a_live_reservation():
    registry = RunRegistry(limit=1)
    reservation = registry.reserve()
    foreign = RunReservation(token="deadbeef", control=RunControl())

    with pytest.raises(ValueError):
        registry.set_worker(foreign, threading.current_thread())

    worker = threading.Thread(target=lambda: None)
    registry.set_worker(reservation, worker)
    assert reservation.worker is worker

    registry.release(reservation)
    with pytest.raises(ValueError):
        registry.set_worker(reservation, worker)


def test_shutdown_cancels_and_joins_a_real_worker():
    registry = RunRegistry(limit=2)
    reservation = registry.reserve()
    registry.bind(reservation, "run-a")

    started = threading.Barrier(2)
    finished = threading.Event()

    def worker_body():
        started.wait(timeout=2.0)
        reservation.control.cancel_event.wait(timeout=2.0)
        # Keep the worker alive briefly so an unjoined shutdown is observable.
        time.sleep(0.2)
        finished.set()

    worker = threading.Thread(target=worker_body, name="deliberation-worker",
                              daemon=True)
    registry.set_worker(reservation, worker)
    worker.start()
    started.wait(timeout=2.0)  # the worker is running and about to block

    registry.shutdown(timeout=2.0)

    assert reservation.control.cancel_event.is_set()
    assert finished.is_set()
    assert not worker.is_alive()


def test_shutdown_joins_workers_against_one_shared_budget():
    registry = RunRegistry(limit=3)
    reservations = [registry.reserve() for _ in range(3)]
    started = threading.Barrier(4)

    def worker_body():
        started.wait(timeout=2.0)
        time.sleep(1.0)  # ignores the cancel event on purpose

    workers = []
    for reservation in reservations:
        worker = threading.Thread(target=worker_body, daemon=True)
        registry.set_worker(reservation, worker)
        workers.append(worker)
    for worker in workers:
        worker.start()
    started.wait(timeout=2.0)

    began = time.monotonic()
    registry.shutdown(timeout=0.3)
    elapsed = time.monotonic() - began

    # A per-thread timeout would spend 0.3 s on each of the three sleeping
    # workers (~0.9 s total); the shared deadline returns after one budget.
    assert elapsed < 0.65
    assert all(worker.is_alive() for worker in workers)

    for worker in workers:
        worker.join(timeout=2.0)
    assert not any(worker.is_alive() for worker in workers)


def test_shutdown_skips_the_current_thread():
    registry = RunRegistry(limit=1)
    reservation = registry.reserve()
    registry.set_worker(reservation, threading.current_thread())

    # Joining the current thread would raise RuntimeError.
    registry.shutdown(timeout=0.5)

    assert reservation.control.cancel_event.is_set()


def test_shutdown_does_not_hold_the_lock_while_joining():
    registry = RunRegistry(limit=1)
    reservation = registry.reserve()
    registry.bind(reservation, "run-a")
    release_worker = threading.Event()

    def worker_body():
        release_worker.wait(timeout=2.0)

    worker = _ObservableThread(target=worker_body, daemon=True)
    registry.set_worker(reservation, worker)
    worker.start()

    shutdown_thread = threading.Thread(
        target=registry.shutdown, kwargs={"timeout": 2.0}, daemon=True)
    shutdown_thread.start()
    assert worker.join_started.wait(timeout=2.0)  # shutdown is inside join

    began = time.monotonic()
    assert len(registry) == 1
    elapsed = time.monotonic() - began

    release_worker.set()
    shutdown_thread.join(timeout=2.0)

    assert elapsed < 0.5
    assert not shutdown_thread.is_alive()
    assert not worker.is_alive()
