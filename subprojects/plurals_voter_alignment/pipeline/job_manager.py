"""Asynchronous, deduplicated questionnaire-generation jobs.

``submit`` returns a job id immediately (HTTP 202 in the API router) and a
single background worker runs the Plurals pipeline serially.  Active jobs are
deduplicated by a hash of their sorted chunk ids; a completed/failed job is
evicted from the active index so a retry can start a fresh run.  Every status
change and the final Questionnaire are persisted under ``runs/jobs`` unless
persistence is disabled.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import logging
import os
import queue
import re
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Mapping, Optional, Sequence

from pydantic import BaseModel, ConfigDict, Field, field_validator

from ..config.settings import Settings
from ..schemas.questionnaire import Questionnaire
from ..schemas.rag_chunk import SpeechChunk

logger = logging.getLogger("plurals_voter_alignment.jobs")

JOB_STATUSES = ("pending", "running", "completed", "failed")
TERMINAL_STATUSES = frozenset({"completed", "failed"})
_JOB_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,79}$")


class JobNotFoundError(KeyError):
    """No job exists for the requested job id."""


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def chunk_id_hash(chunks: Sequence[SpeechChunk]) -> str:
    """Stable SHA-256 over unique sorted chunk ids (the dedup key)."""

    ids = sorted({chunk.chunk_id for chunk in chunks})
    return hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()


class StageOutput(BaseModel):
    """Validated outcome of one completed Plurals stage."""

    model_config = ConfigDict(extra="forbid")

    stage: str
    output: Any
    completed_at: datetime
    duration_ms: Optional[float] = None


class JobSnapshot(BaseModel):
    """Public job record returned by the API and ``get_job``."""

    model_config = ConfigDict(extra="forbid")

    job_id: str
    status: Literal["pending", "running", "completed", "failed"]
    current_stage: Optional[str] = None
    chunk_hash: str
    chunk_ids: List[str] = Field(default_factory=list)
    speaker_id: str
    created_at: datetime
    updated_at: datetime
    stage_outputs: List[StageOutput] = Field(default_factory=list)
    questionnaire: Optional[Questionnaire] = None
    error: Optional[str] = None

    @field_validator("job_id")
    @classmethod
    def _job_id(cls, value: str) -> str:
        if not _JOB_ID_RE.match(value):
            raise ValueError("invalid job_id")
        return value


@dataclass(frozen=True)
class SubmitResult:
    job: JobSnapshot
    deduplicated: bool = False


@dataclass
class _JobEntry:
    snapshot: JobSnapshot
    chunks: Optional[List[SpeechChunk]] = None
    stage_started_at: Optional[float] = None


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp",
        text=True)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise


def _default_runner(
    chunks: Sequence[SpeechChunk],
    *,
    job_id: str,
    on_stage: Callable[[str], None],
    on_stage_output: Optional[Callable[[str, Any], None]] = None,
) -> Questionnaire:
    from .plurals_runner import run_questionnaire

    return run_questionnaire(
        chunks,
        job_id=job_id,
        on_stage=on_stage,
        on_stage_output=on_stage_output,
    )


def _runner_supports_stage_output(runner: Callable[..., Any]) -> bool:
    """Keep compatibility with injected runners that only accept on_stage."""

    try:
        signature = inspect.signature(runner)
    except (TypeError, ValueError):
        return False
    for parameter in signature.parameters.values():
        if parameter.kind == inspect.Parameter.VAR_KEYWORD:
            return True
        if parameter.name == "on_stage_output":
            return True
    return False


class QuestionnaireJobManager:
    """In-process async job manager for questionnaire generation."""

    def __init__(
        self,
        runner: Optional[Callable[..., Any]] = None,
        *,
        settings: Optional[Settings] = None,
        jobs_dir: Optional[Path] = None,
        persist: Optional[bool] = None,
        load_persisted: Optional[bool] = None,
    ) -> None:
        self.settings = settings or Settings.from_env()
        self.jobs_dir = Path(jobs_dir) if jobs_dir is not None else (
            self.settings.jobs_dir)
        if persist is None:
            persist = bool(self.settings.jobs_persist)
        self.persist = bool(persist)
        if load_persisted is None:
            load_persisted = self.persist
        self._runner = runner or _default_runner
        self._lock = threading.RLock()
        self._condition = threading.Condition(self._lock)
        self._jobs: Dict[str, _JobEntry] = {}
        self._active_by_hash: Dict[str, str] = {}
        self._queue: "queue.Queue[Optional[str]]" = queue.Queue()
        self._worker: Optional[threading.Thread] = None
        self._closed = False
        if load_persisted:
            self._load_persisted()

    # ── persistence ─────────────────────────────────────────────────────

    def _job_path(self, job_id: str) -> Path:
        return self.jobs_dir / f"{job_id}.json"

    def _persist_locked(self, entry: _JobEntry) -> None:
        if not self.persist:
            return
        try:
            payload = entry.snapshot.model_dump(mode="json")
            _atomic_write_json(
                self._job_path(entry.snapshot.job_id), payload)
        except Exception as exc:  # noqa: BLE001 — persistence must not kill worker
            logger.warning(
                "could not persist questionnaire job %s: %s",
                entry.snapshot.job_id, type(exc).__name__)

    def _load_persisted(self) -> None:
        if not self.jobs_dir.is_dir():
            return
        for path in sorted(self.jobs_dir.glob("*.json")):
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                snapshot = JobSnapshot.model_validate(raw)
            except Exception:  # noqa: BLE001 — ignore foreign/corrupt artifacts
                continue
            if snapshot.status in ("pending", "running"):
                snapshot = snapshot.model_copy(update={
                    "status": "failed",
                    "current_stage": "failed",
                    "error": "interrupted by service restart",
                    "updated_at": _utc_now(),
                })
                entry = _JobEntry(snapshot=snapshot)
                self._jobs[snapshot.job_id] = entry
                self._persist_locked(entry)
            else:
                self._jobs[snapshot.job_id] = _JobEntry(snapshot=snapshot)

    # ── lifecycle ──────────────────────────────────────────────────────

    def _ensure_worker_locked(self) -> None:
        if self._worker is not None and self._worker.is_alive():
            return
        self._worker = threading.Thread(
            target=self._worker_loop,
            name="plurals-voter-alignment-worker",
            daemon=True,
        )
        self._worker.start()

    def _release_active_locked(self, chunk_hash: str, job_id: str) -> None:
        if self._active_by_hash.get(chunk_hash) == job_id:
            self._active_by_hash.pop(chunk_hash, None)

    def _worker_loop(self) -> None:
        while True:
            job_id = self._queue.get()
            if job_id is None:
                return
            with self._lock:
                entry = self._jobs.get(job_id)
                if entry is None or entry.snapshot.status != "pending":
                    continue
                chunks = list(entry.chunks or [])
                entry.snapshot = entry.snapshot.model_copy(update={
                    "status": "running",
                    "current_stage": "starting",
                    "updated_at": _utc_now(),
                })
                self._persist_locked(entry)
                self._condition.notify_all()

            def on_stage(stage: str, *, _job_id: str = job_id) -> None:
                with self._lock:
                    current = self._jobs.get(_job_id)
                    if current is None:
                        return
                    current.stage_started_at = time.monotonic()
                    current.snapshot = current.snapshot.model_copy(update={
                        "current_stage": str(stage),
                        "updated_at": _utc_now(),
                    })
                    self._persist_locked(current)
                    self._condition.notify_all()

            def on_stage_output(
                stage: str,
                output: Any,
                *,
                _job_id: str = job_id,
            ) -> None:
                with self._lock:
                    current = self._jobs.get(_job_id)
                    if current is None:
                        return
                    duration_ms: Optional[float] = None
                    if current.stage_started_at is not None:
                        duration_ms = round(
                            (time.monotonic() - current.stage_started_at) * 1000,
                            1,
                        )
                    current.stage_started_at = None
                    record = StageOutput(
                        stage=str(stage),
                        output=output,
                        completed_at=_utc_now(),
                        duration_ms=duration_ms,
                    )
                    current.snapshot = current.snapshot.model_copy(update={
                        "stage_outputs": [
                            *current.snapshot.stage_outputs, record],
                        "updated_at": _utc_now(),
                    })
                    self._persist_locked(current)
                    self._condition.notify_all()

            try:
                if _runner_supports_stage_output(self._runner):
                    result = self._runner(
                        chunks,
                        job_id=job_id,
                        on_stage=on_stage,
                        on_stage_output=on_stage_output,
                    )
                else:
                    result = self._runner(
                        chunks, job_id=job_id, on_stage=on_stage)
                if isinstance(result, Mapping):
                    result = Questionnaire.model_validate(result)
                if not isinstance(result, Questionnaire):
                    raise TypeError(
                        "questionnaire runner returned "
                        f"{type(result).__name__}, expected Questionnaire")
                if result.job_id != job_id:
                    result = result.model_copy(update={"job_id": job_id})
            except Exception as exc:  # noqa: BLE001 — reported via job status
                with self._lock:
                    current = self._jobs.get(job_id)
                    if current is not None:
                        current.snapshot = current.snapshot.model_copy(update={
                            "status": "failed",
                            "current_stage": "failed",
                            "error": f"{type(exc).__name__}: {exc}",
                            "updated_at": _utc_now(),
                        })
                        self._release_active_locked(
                            current.snapshot.chunk_hash, job_id)
                        self._persist_locked(current)
                        self._condition.notify_all()
            else:
                with self._lock:
                    current = self._jobs.get(job_id)
                    if current is not None:
                        current.snapshot = current.snapshot.model_copy(update={
                            "status": "completed",
                            "current_stage": "completed",
                            "questionnaire": result,
                            "error": None,
                            "updated_at": _utc_now(),
                        })
                        current.chunks = None
                        self._release_active_locked(
                            current.snapshot.chunk_hash, job_id)
                        self._persist_locked(current)
                        self._condition.notify_all()

    # ── public API ─────────────────────────────────────────────────────

    def submit(self, chunks: Sequence[SpeechChunk]) -> SubmitResult:
        """Enqueue one questionnaire job or join an identical active one."""

        chunk_list = [
            item if isinstance(item, SpeechChunk)
            else SpeechChunk.model_validate(item)
            for item in chunks
        ]
        if not chunk_list:
            raise ValueError("at least one SpeechChunk is required")
        speaker_ids = {chunk.speaker_id for chunk in chunk_list}
        if len(speaker_ids) != 1:
            raise ValueError(
                "all chunks in one questionnaire must share one speaker_id")
        digest = chunk_id_hash(chunk_list)
        with self._lock:
            if self._closed:
                raise RuntimeError("job manager is shut down")
            active_id = self._active_by_hash.get(digest)
            if active_id and active_id in self._jobs:
                active = self._jobs[active_id].snapshot
                if active.status in ("pending", "running"):
                    return SubmitResult(
                        job=active.model_copy(deep=True), deduplicated=True)
                self._active_by_hash.pop(digest, None)
            job_id = f"va_{uuid.uuid4().hex[:16]}"
            while job_id in self._jobs:
                job_id = f"va_{uuid.uuid4().hex[:16]}"
            now = _utc_now()
            snapshot = JobSnapshot(
                job_id=job_id,
                status="pending",
                current_stage=None,
                chunk_hash=digest,
                chunk_ids=[chunk.chunk_id for chunk in chunk_list],
                speaker_id=chunk_list[0].speaker_id,
                created_at=now,
                updated_at=now,
            )
            entry = _JobEntry(snapshot=snapshot, chunks=chunk_list)
            self._jobs[job_id] = entry
            self._active_by_hash[digest] = job_id
            self._persist_locked(entry)
            self._ensure_worker_locked()
            self._queue.put(job_id)
            self._condition.notify_all()
            return SubmitResult(
                job=snapshot.model_copy(deep=True), deduplicated=False)

    def get_job(self, job_id: str) -> JobSnapshot:
        key = str(job_id or "").strip()
        if not _JOB_ID_RE.match(key):
            raise JobNotFoundError(key)
        with self._lock:
            entry = self._jobs.get(key)
            if entry is None:
                raise JobNotFoundError(key)
            return entry.snapshot.model_copy(deep=True)

    def list_jobs(self) -> List[JobSnapshot]:
        with self._lock:
            return [
                entry.snapshot.model_copy(deep=True)
                for entry in sorted(
                    self._jobs.values(),
                    key=lambda item: item.snapshot.created_at)
            ]

    def wait(self, job_id: str, timeout: Optional[float] = None) -> JobSnapshot:
        """Block until the job reaches completed/failed."""

        key = str(job_id or "").strip()
        deadline = None if timeout is None else time.monotonic() + float(timeout)
        with self._condition:
            while True:
                entry = self._jobs.get(key)
                if entry is None:
                    raise JobNotFoundError(key)
                if entry.snapshot.status in TERMINAL_STATUSES:
                    return entry.snapshot.model_copy(deep=True)
                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError(
                            f"timed out waiting for job {key!r}")
                    self._condition.wait(remaining)
                else:
                    self._condition.wait()

    def shutdown(self, wait: bool = False) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            worker = self._worker
            self._queue.put(None)
        if wait and worker is not None:
            worker.join(timeout=5.0)


__all__ = [
    "JOB_STATUSES",
    "JobNotFoundError",
    "JobSnapshot",
    "QuestionnaireJobManager",
    "StageOutput",
    "SubmitResult",
    "TERMINAL_STATUSES",
    "chunk_id_hash",
]
