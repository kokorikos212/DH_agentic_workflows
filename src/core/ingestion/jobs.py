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

#: Terminal states.
TERMINAL = ("completed", "failed")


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
        self.status = "queued"   # queued | running | completed | failed
        self.progress = 0.0      # 0..100
        self.stage = "queued"
        self.detail = ""
        self.logs: List[str] = []
        self.result: Optional[Dict[str, Any]] = None
        self.error: Optional[str] = None
        self.started_at: Optional[float] = None
        self.finished_at: Optional[float] = None
        self._lock = threading.Lock()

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
            if len(self.logs) > 200:
                self.logs = self.logs[-200:]

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "id": self.id, "kind": self.kind, "status": self.status,
                "progress": self.progress, "stage": self.stage,
                "detail": self.detail, "logs": list(self.logs[-25:]),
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
