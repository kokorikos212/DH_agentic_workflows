"""Managed background job orchestration (thread-safe, in-process).

Long-running operations (whole-channel ingestion at arbitrary scale) run in
daemon worker threads tracked by an in-process registry. The REST layer
returns a job id immediately and the UI polls ``GET /api/jobs/{id}`` for
progress — request threads never hang on hour-long pipelines, and every job
ends with progress = 100% plus a terminal log line, success or failure.

Jobs are in-memory: they do not survive a server restart.
"""

import logging
import threading
import time
import uuid
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger("talos.core.ingestion.jobs")

#: Prune policy — keep at most this many finished jobs in the registry.
_MAX_FINISHED_JOBS = 50

#: Terminal states. ``cancelled`` is terminal even though the job stopped
#: before reaching its natural end (files already written stay on disk).
TERMINAL = ("completed", "failed", "cancelled")


class JobState:
    """Thread-safe progress/status holder for one background job.

    The worker thread is the single writer; readers (the REST layer) call
    :meth:`snapshot`.
    """

    def __init__(self, job_id: str, kind: str, user_id: str,
                 project_id: str) -> None:
        self.id = job_id
        self.kind = kind
        self.user_id = user_id
        self.project_id = project_id
        self.status = "queued"   # queued | running | paused | completed | failed | cancelled
        self.progress = 0.0      # 0..100
        self.stage = "queued"
        self.detail = ""
        #: Set while a safe-download checkpoint holds the worker: what the
        #: UI must ask the operator, and at which percentage.
        self.checkpoint: Optional[Dict[str, Any]] = None
        self.logs: List[str] = []
        #: Every line ever written; ``snapshot`` only carries a window of the
        #: most recent ones, so pollers need an absolute cursor to know which
        #: of them they have not seen yet.
        self._log_total = 0
        self.result: Optional[Dict[str, Any]] = None
        self.error: Optional[str] = None
        self.started_at: Optional[float] = None
        self.finished_at: Optional[float] = None
        self._lock = threading.Lock()
        #: Cooperative stop/continue signals. A stop is checked at safe
        #: boundaries (between tracks/videos); a paused worker waits here.
        self._stop_event = threading.Event()
        self._resume_event = threading.Event()

    def update(self, *, status: Optional[str] = None,
               progress: Optional[float] = None, stage: Optional[str] = None,
               detail: str = "") -> None:
        with self._lock:
            if status is not None:
                self.status = status
            if progress is not None:
                self.progress = max(0.0, min(100.0, float(progress)))
            if stage is not None:
                self.stage = stage
            if detail:
                self.detail = detail

    def log(self, line: str) -> None:
        with self._lock:
            self.logs.append(f"{time.strftime('%H:%M:%S')} {line}")
            self._log_total += 1
            if len(self.logs) > 200:
                self.logs = self.logs[-200:]

    def should_stop(self) -> bool:
        """True once the operator asked to stop this job."""
        return self._stop_event.is_set()

    def request_stop(self) -> bool:
        """Ask the worker to stop at its next safe boundary.

        A paused worker is woken immediately; a running one finishes the
        item it is on (a download or transcription cannot be interrupted
        mid-call) and stops before the next. Files already written remain.
        """
        if self.status in TERMINAL:
            return False
        self._stop_event.set()
        self._resume_event.set()  # wake a worker waiting at a checkpoint
        self.log("⏹ Stop requested — stopping at the next safe point.")
        return True

    def request_continue(self) -> bool:
        """Release a safe-download checkpoint. False if not paused."""
        with self._lock:
            if self.status != "paused":
                return False
        self._resume_event.set()
        return True

    def wait_at_checkpoint(self, percent: int, detail: str) -> bool:
        """Pause until the operator continues, or return False on stop.

        The worker thread blocks here; polling clients see ``status ==
        "paused"`` plus the ``checkpoint`` payload and call
        :meth:`request_continue` or :meth:`request_stop`.
        """
        if self._stop_event.is_set():
            return False
        with self._lock:
            self.status = "paused"
            self.stage = "checkpoint"
            self.checkpoint = {"percent": int(percent), "detail": detail}
        self.log(f"⏸ Checkpoint at {percent}% — waiting for continue or stop.")
        while not self._stop_event.is_set():
            if self._resume_event.wait(timeout=0.5):
                self._resume_event.clear()
                break
        with self._lock:
            self.checkpoint = None
            if not self._stop_event.is_set():
                self.status = "running"
                self.stage = "downloading"
        if self._stop_event.is_set():
            return False
        self.log(f"▶ Continuing past the {percent}% checkpoint.")
        return True

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            window = self.logs[-25:]
            return {
                "id": self.id, "kind": self.kind, "status": self.status,
                "progress": self.progress, "stage": self.stage,
                "detail": self.detail, "logs": list(window),
                # Absolute position of the window, so a poller can ask "what
                # is new" without skipping lines when the window slides.
                "log_total": self._log_total,
                "log_start": self._log_total - len(window),
                "checkpoint": dict(self.checkpoint) if self.checkpoint else None,
                "result": self.result, "error": self.error,
                "started_at": self.started_at, "finished_at": self.finished_at,
            }


class JobManager:
    """Registry + worker-thread lifecycle for background jobs."""

    def __init__(self) -> None:
        self._jobs: Dict[str, JobState] = {}
        self._lock = threading.Lock()

    def submit(self, kind: str, user_id: str, project_id: str,
               runner: Callable[[JobState], None]) -> str:
        """Start ``runner(state)`` on a daemon worker thread; return the id."""
        job_id = uuid.uuid4().hex[:12]
        state = JobState(job_id, kind, user_id, project_id)
        with self._lock:
            self._jobs[job_id] = state
            self._prune_locked()
        threading.Thread(target=self._run, args=(state, runner),
                         name=f"talos-job-{job_id}", daemon=True).start()
        logger.info("[jobs] started %s job %s (user=%s project=%s)",
                    kind, job_id, user_id, project_id)
        return job_id

    def _run(self, state: JobState, runner: Callable[[JobState], None]) -> None:
        state.started_at = time.time()
        state.update(status="running", progress=0.0, stage="starting")
        try:
            runner(state)
        except Exception as exc:  # a runner must NEVER kill the worker thread
            state.error = f"{exc}"
            state.log(f"ERROR: {exc}")
            logger.exception("[jobs] job %s runner raised", state.id)
            state.update(status="failed")
        finally:
            # INVARIANT: progress reaches 100% and a terminal message is
            # emitted for EVERY job — success or failure.
            state.finished_at = time.time()
            elapsed = state.finished_at - (state.started_at or state.finished_at)
            with state._lock:
                state.progress = 100.0
                if state.status not in TERMINAL:
                    state.status = "completed"
            state.log(f"[jobs] job {state.id} {state.status} "
                      f"(100%, {elapsed:.1f}s)")
            logger.info("[jobs] %s job %s finished: %s (%.1fs)",
                        state.kind, state.id, state.status, elapsed)

    def get(self, job_id: str) -> Optional[JobState]:
        with self._lock:
            return self._jobs.get(job_id)

    def list_jobs(self, user_id: str = "", project_id: str = "",
                  active_only: bool = False) -> List[Dict[str, Any]]:
        with self._lock:
            jobs = list(self._jobs.values())
        if user_id:
            jobs = [j for j in jobs if j.user_id == user_id]
        if project_id:
            jobs = [j for j in jobs if j.project_id == project_id]
        if active_only:
            jobs = [j for j in jobs if j.status not in TERMINAL]
        return [j.snapshot() for j in jobs]

    def _prune_locked(self) -> None:
        """Drop the oldest finished jobs beyond the retention bound."""
        finished = [j for j in self._jobs.values()
                    if j.status in TERMINAL]
        if len(finished) > _MAX_FINISHED_JOBS:
            oldest = sorted(finished, key=lambda j: j.finished_at or 0.0)
            for j in oldest[:len(finished) - _MAX_FINISHED_JOBS]:
                self._jobs.pop(j.id, None)


JOB_MANAGER = JobManager()
