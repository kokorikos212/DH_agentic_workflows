"""Persistent asynchronous graph-synthesis jobs.

Screen 3 synthesis can take minutes on a slow or shared model endpoint, which
used to leave a synchronous HTTP request open until the browser's 2-minute
timeout aborted it (while the server kept working).  This module decouples the
request from the work:

* ``POST /api/synthesize_graph`` enqueues one job and returns its ``job_id``
  immediately (HTTP 202);
* one daemon worker thread runs jobs serially, so a single process cannot
  pile several long model requests on top of each other;
* every status change and the final TTL / rendered HTML / graph JSON are
  persisted under ``data/synthesis_jobs/`` keyed by the job/audit id;
* identical active submissions attach to the existing job instead of
  spawning another model run.
"""

from __future__ import annotations

import hashlib
import json
import os
import queue
import re
import tempfile
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional

from ..paths import PROJECT_ROOT

JOB_STATUSES = ("pending", "running", "completed", "failed")
TERMINAL_STATUSES = frozenset({"completed", "failed"})
_JOB_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,79}$")


def _now_iso() -> str:
    return (datetime.now(timezone.utc).isoformat(timespec="seconds")
            .replace("+00:00", "Z"))


def jobs_dir() -> Path:
    """Directory holding persisted synthesis job records and artifacts."""
    configured = os.environ.get("TALOS_SYNTHESIS_JOBS_DIR", "").strip()
    if configured:
        return Path(configured).expanduser()
    return PROJECT_ROOT / "data" / "synthesis_jobs"


def valid_job_id(job_id: Any) -> bool:
    return bool(_JOB_ID_RE.match(str(job_id or "").strip()))


def _job_path(job_id: str) -> Path:
    return jobs_dir() / f"{job_id}.json"


def _result_path(job_id: str) -> Path:
    return jobs_dir() / f"{job_id}.result.json"


def _ttl_path(job_id: str) -> Path:
    return jobs_dir() / f"{job_id}.ttl"


def _html_path(job_id: str) -> Path:
    return jobs_dir() / f"{job_id}.html"


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp",
        text=True)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(content)
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    _atomic_write_text(
        path, json.dumps(payload, ensure_ascii=False, indent=2))


def _read_json(path: Path) -> Optional[Dict[str, Any]]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except OSError:
        return ""


def corpus_hash(text: str) -> str:
    return hashlib.sha256(str(text or "").encode("utf-8")).hexdigest()


def request_fingerprint(*, text: str, engine: str, genre: str,
                        requested_model: str,
                        metadata: Optional[Mapping[str, Any]]) -> str:
    payload = json.dumps({
        "text_hash": corpus_hash(text),
        "engine": str(engine or ""),
        "genre": str(genre or ""),
        "requested_model": str(requested_model or ""),
        "metadata": dict(metadata or {}),
    }, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _job_label(text: str, metadata: Optional[Mapping[str, Any]]) -> str:
    meta = metadata if isinstance(metadata, Mapping) else {}
    name = ""
    for key in ("display_name", "speaker_name", "speaker_display_name",
                "speaker_id"):
        value = meta.get(key)
        if isinstance(value, str) and value.strip():
            name = " ".join(value.split())
            break
    date = ""
    for key in ("session_date", "date"):
        value = meta.get(key)
        if isinstance(value, str) and value.strip():
            date = value.strip()
            break
    preview = " ".join(str(text or "").split())
    if len(preview) > 72:
        preview = preview[:71] + "…"
    parts = []
    if name:
        parts.append(name)
    if date:
        parts.append(date)
    if not parts and preview:
        parts.append(preview)
    parts.append(f"{len(str(text or ''))} chars")
    return " · ".join(parts)


# ── Progress listener registry ──────────────────────────────────────────────

_PROGRESS_LOCK = threading.Lock()
_PROGRESS_LISTENERS: Dict[str, Callable[[str, Dict[str, Any]], None]] = {}


def register_progress_listener(
        audit_id: str,
        callback: Callable[[str, Dict[str, Any]], None]) -> None:
    if not audit_id or callback is None:
        return
    with _PROGRESS_LOCK:
        _PROGRESS_LISTENERS[str(audit_id)] = callback


def unregister_progress_listener(audit_id: str) -> None:
    with _PROGRESS_LOCK:
        _PROGRESS_LISTENERS.pop(str(audit_id), None)


def notify_synthesis_progress(audit_id: str, event: str,
                              data: Optional[Mapping[str, Any]] = None) -> None:
    """Forward one pipeline audit event to an active job listener."""
    with _PROGRESS_LOCK:
        callback = _PROGRESS_LISTENERS.get(str(audit_id or ""))
    if callback is None:
        return
    try:
        callback(str(event or ""), dict(data or {}))
    except Exception:  # noqa: BLE001 — progress must never break synthesis
        pass


def progress_for_event(event: str,
                       data: Optional[Mapping[str, Any]] = None
                       ) -> Optional[tuple[str, str]]:
    """Map a Plurals pipeline audit event to a human progress step."""
    payload = data or {}
    if event == "plurals_graph_chunk_start":
        index = payload.get("chunk_index", "?")
        total = payload.get("chunk_total", "?")
        return (f"claim_bundle_chunk_{index}",
                f"Extracting claims and evidence — chunk {index}/{total}")
    if event == "plurals_graph_stage_start":
        stage = str(payload.get("stage") or "")
        if stage == "issue_brief":
            return "issue_brief", (
                "Designing the issue brief (Ontology Architect)")
        if stage == "relation_plan":
            return "relation_plan", "Mapping relations (Relation Mapper)"
        if stage.startswith("claim_bundle_chunk_"):
            index = stage.rsplit("_", 1)[-1]
            return stage, ("Extracting claims and evidence — chunk "
                           f"{index} (Claim Extractor)")
        if stage == "claim_bundle":
            return "claim_bundle", (
                "Extracting claims and evidence (Claim Extractor)")
        if stage.startswith("claim_extension_"):
            index = stage.rsplit("_", 1)[-1]
            return stage, (
                f"Completing missing claims — extension {index}")
        if stage:
            return stage, f"Running {stage.replace('_', ' ')}"
    if event == "plurals_graph_extension_start":
        attempt = payload.get("attempt", "?")
        return "claim_extension", (
            f"Completing missing claims — extension {attempt}")
    if event == "plurals_graph_stage_retry":
        stage = str(payload.get("stage") or "stage")
        return stage, f"Retrying {stage.replace('_', ' ')} after validation issue"
    if event == "plurals_graph_stage_failed":
        stage = str(payload.get("stage") or "stage")
        return stage, f"Stage {stage.replace('_', ' ')} failed"
    if event == "plurals_graph_backend_ready":
        return "connecting", "Connected to the model endpoint"
    if event == "plurals_graph_route":
        return "preparing", "Preparing graph synthesis"
    if event == "plurals_graph_prepared":
        genre = payload.get("genre") or "corpus"
        turns = payload.get("turn_count", "?")
        language = payload.get("language", "?")
        return "preparing", (
            f"Corpus prepared ({genre}, {turns} turn(s), {language})")
    if event == "plurals_graph_chunk_merge":
        count = payload.get("claim_count", "?")
        return "merging_claims", f"Merged {count} claims across chunks"
    if event == "plurals_graph_complete":
        return "rendering", "Rendering graph and writing audit artifacts"
    if event == "plurals_graph_screen_complete":
        return "rendering", "Finalizing graph"
    return None


# ── Job manager ─────────────────────────────────────────────────────────────

class SynthesisJobManager:
    """Single-worker queue + on-disk job records for graph synthesis."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._active_by_key: Dict[str, str] = {}
        self._payloads: Dict[str, Dict[str, Any]] = {}
        self._queue: "queue.Queue[str]" = queue.Queue()
        self._worker: Optional[threading.Thread] = None

    def _ensure_worker(self) -> None:
        with self._lock:
            if self._worker is None or not self._worker.is_alive():
                self._worker = threading.Thread(
                    target=self._worker_loop, name="talos-synthesis-worker",
                    daemon=True)
                self._worker.start()

    def submit(self, *, user_id: str, project_id: str, text: str,
               genre: str, engine: str, requested_model: str = "",
               metadata: Optional[Mapping[str, Any]] = None,
               audit_id: str = "", enqueue: bool = False) -> Dict[str, Any]:
        text = str(text or "")
        metadata_dict = dict(metadata) if isinstance(metadata, Mapping) else {}
        c_hash = corpus_hash(text)
        fingerprint = request_fingerprint(
            text=text, engine=engine, genre=genre,
            requested_model=requested_model, metadata=metadata_dict)
        # Same user + same corpus/request fingerprint attaches to the active
        # job even if the project selector changed; privacy stays per-user.
        dedupe_key = f"{user_id}\x00{fingerprint}"
        with self._lock:
            existing_id = self._active_by_key.get(dedupe_key)
            if existing_id:
                existing = _read_json(_job_path(existing_id))
                if (existing
                        and existing.get("status") in {"pending", "running"}
                        and existing.get("worker_pid") == os.getpid()):
                    return {
                        "job_id": existing_id,
                        "audit_id": existing_id,
                        "status": existing.get("status", "pending"),
                        "progress_step": existing.get("progress_step", "queued"),
                        "progress_label": existing.get(
                            "progress_label", "Waiting for synthesis worker"),
                        "deduplicated": True,
                    }
                self._active_by_key.pop(dedupe_key, None)

            candidate = str(audit_id or "").strip()
            if not valid_job_id(candidate) or _job_path(candidate).exists():
                candidate = f"pg_{uuid.uuid4().hex[:12]}"
            job_id = candidate
            now = _now_iso()
            record: Dict[str, Any] = {
                "version": 1,
                "job_id": job_id,
                "audit_id": job_id,
                "user_id": user_id,
                "project_id": project_id,
                "status": "pending",
                "progress_step": "queued",
                "progress_label": "Queued for the synthesis worker",
                "created_at": now,
                "updated_at": now,
                "started_at": "",
                "completed_at": "",
                "worker_pid": os.getpid(),
                "corpus_hash": c_hash,
                "request_fingerprint": fingerprint,
                "text_chars": len(text),
                "genre": genre,
                "engine": engine,
                "requested_model": requested_model,
                "metadata_keys": sorted(str(key) for key in metadata_dict),
                "label": _job_label(text, metadata_dict),
                "text_preview": " ".join(text.split())[:160],
            }
            _atomic_write_json(_job_path(job_id), record)
            self._active_by_key[dedupe_key] = job_id
            self._payloads[job_id] = {
                "user_id": user_id,
                "project_id": project_id,
                "text": text,
                "genre": genre,
                "engine": engine,
                "requested_model": requested_model,
                "metadata": metadata_dict,
                "dedupe_key": dedupe_key,
            }
            if enqueue:
                self._ensure_worker()
                self._queue.put(job_id)
            return {
                "job_id": job_id,
                "audit_id": job_id,
                "status": "pending",
                "progress_step": "queued",
                "progress_label": "Queued for the synthesis worker",
                "deduplicated": False,
            }

    def enqueue(self, job_id: str) -> None:
        with self._lock:
            if job_id not in self._payloads:
                return
            self._ensure_worker()
            self._queue.put(job_id)

    def _worker_loop(self) -> None:
        while True:
            job_id = self._queue.get()
            payload: Optional[Dict[str, Any]] = None
            try:
                with self._lock:
                    payload = self._payloads.pop(job_id, None)
                if payload is not None:
                    self._run(job_id, payload)
            except Exception:  # noqa: BLE001 — worker must stay alive
                try:
                    self._mark_failed(
                        job_id, "Unexpected synthesis worker error",
                        payload=payload)
                except Exception:  # noqa: BLE001
                    pass
            finally:
                self._queue.task_done()

    def _update_record(self, job_id: str, **changes: Any) -> Dict[str, Any]:
        with self._lock:
            record = _read_json(_job_path(job_id)) or {
                "job_id": job_id, "audit_id": job_id}
            record.update(changes)
            record["updated_at"] = _now_iso()
            _atomic_write_json(_job_path(job_id), record)
            return record

    def _set_progress(self, job_id: str, step: str, label: str) -> None:
        with self._lock:
            record = _read_json(_job_path(job_id))
            if not record or record.get("status") in TERMINAL_STATUSES:
                return
            record["progress_step"] = step
            record["progress_label"] = label
            record["updated_at"] = _now_iso()
            _atomic_write_json(_job_path(job_id), record)

    def _on_pipeline_event(self, job_id: str, event: str,
                           data: Dict[str, Any]) -> None:
        step_label = progress_for_event(event, data)
        with self._lock:
            record = _read_json(_job_path(job_id))
            if not record or record.get("status") in TERMINAL_STATUSES:
                return
            changed = False
            if step_label is not None:
                step, label = step_label
                record["progress_step"] = step
                record["progress_label"] = label
                changed = True
            if event == "plurals_graph_backend_ready":
                model = str(data.get("model") or "")
                if model:
                    record["model"] = model
                profile = str(data.get("profile") or "")
                if profile:
                    record["profile"] = profile
                changed = True
            if changed:
                record["updated_at"] = _now_iso()
                _atomic_write_json(_job_path(job_id), record)

    def _run(self, job_id: str, payload: Dict[str, Any]) -> None:
        self._update_record(
            job_id, status="running", started_at=_now_iso(),
            worker_pid=os.getpid(), progress_step="starting",
            progress_label="Starting graph synthesis...")
        register_progress_listener(
            job_id,
            lambda event, data: self._on_pipeline_event(
                job_id, event, data))
        started = time.perf_counter()
        try:
            # Lazy imports keep this module light and avoid import cycles.
            from .discourse_graph.invariants import health_fields
            from .discourse_graph.plurals_integration import (
                build_screen_graph,
            )
            from .discourse_graph.visualizer import ttl_to_graph_json

            if (payload.get("engine") == "legacy"
                    or payload.get("genre") == "resolution"):
                self._set_progress(
                    job_id, "legacy_pipeline",
                    "Running legacy graph extraction pipeline")
            result = build_screen_graph(
                payload["text"],
                payload["user_id"],
                payload["project_id"],
                genre=payload.get("genre"),
                engine=payload.get("engine") or "legacy",
                requested_model=payload.get("requested_model") or "",
                metadata=payload.get("metadata") or {},
                audit_id=job_id,
            )
            ttl = result.ttl or ""
            html_doc = result.html or ""
            note = result.note or ""
            genre_value = str(payload.get("genre") or "")
            ok = bool(ttl)
            graph_json: Dict[str, Any] = {"nodes": [], "edges": []}
            error = ""
            health: Optional[Dict[str, Any]] = None
            if ok:
                try:
                    graph_json = ttl_to_graph_json(ttl)
                    health = health_fields(ttl, genre=genre_value or None)
                except Exception as exc:  # noqa: BLE001
                    ok = False
                    error = (
                        "Graph rendered but Turtle could not be converted "
                        f"to canvas JSON: {type(exc).__name__}: {exc}")
            else:
                error = note or "Graph synthesis produced no graph."

            if ok and (not graph_json.get("nodes")):
                ok = False
                error = (
                    "Graph synthesis returned Turtle with no renderable "
                    "nodes.")

            result_payload: Dict[str, Any] = {
                "ok": bool(ok),
                "note": note,
                "genre": genre_value,
                "engine": result.engine,
                "engine_info": dict(result.engine_info or {}),
                "nodes": graph_json.get("nodes", []),
                "edges": graph_json.get("edges", []),
                "health": health,
                "ttl_chars": len(ttl),
                "html_chars": len(html_doc),
            }
            if not ok:
                result_payload["error"] = error
            _atomic_write_json(_result_path(job_id), result_payload)
            if ttl:
                _atomic_write_text(_ttl_path(job_id), ttl)
            if html_doc:
                _atomic_write_text(_html_path(job_id), html_doc)

            elapsed = round((time.perf_counter() - started) * 1000, 1)
            info = dict(result.engine_info or {})
            if ok:
                self._update_record(
                    job_id,
                    status="completed",
                    ok=True,
                    completed_at=_now_iso(),
                    elapsed_ms=elapsed,
                    progress_step="completed",
                    progress_label="Graph ready",
                    result_file=_result_path(job_id).name,
                    ttl_file=_ttl_path(job_id).name,
                    html_file=_html_path(job_id).name,
                    ttl_chars=len(ttl),
                    html_chars=len(html_doc),
                    triples=int(info.get("triples") or 0),
                    node_count=len(graph_json.get("nodes", [])),
                    edge_count=len(graph_json.get("edges", [])),
                    note=note,
                    engine=result.engine,
                    model=str(info.get("model") or ""),
                    profile=str(info.get("profile") or ""),
                    error="",
                )
            else:
                self._mark_failed(
                    job_id, error, payload=payload,
                    note=note, result=result, elapsed_ms=elapsed)
        except Exception as exc:  # noqa: BLE001
            self._mark_failed(
                job_id, f"{type(exc).__name__}: {exc}", payload=payload,
                elapsed_ms=round((time.perf_counter() - started) * 1000, 1))
        finally:
            unregister_progress_listener(job_id)
            with self._lock:
                dedupe_key = payload.get("dedupe_key")
                if dedupe_key and self._active_by_key.get(dedupe_key) == job_id:
                    self._active_by_key.pop(dedupe_key, None)

    def _mark_failed(self, job_id: str, error: str, *,
                     payload: Optional[Mapping[str, Any]] = None,
                     note: str = "", result: Any = None,
                     elapsed_ms: Optional[float] = None) -> None:
        if result is not None:
            result_payload: Dict[str, Any] = {
                "ok": False,
                "error": error,
                "note": note or error,
                "genre": str(
                    (payload or {}).get("genre") or ""),
                "engine": getattr(result, "engine", "plurals"),
                "engine_info": dict(
                    getattr(result, "engine_info", {}) or {}),
                "nodes": [],
                "edges": [],
                "health": None,
                "ttl_chars": 0,
                "html_chars": 0,
            }
        else:
            result_payload = {
                "ok": False,
                "error": error,
                "note": error,
                "genre": str((payload or {}).get("genre") or ""),
                "engine": str((payload or {}).get("engine") or ""),
                "engine_info": {},
                "nodes": [],
                "edges": [],
                "health": None,
                "ttl_chars": 0,
                "html_chars": 0,
            }
        _atomic_write_json(_result_path(job_id), result_payload)
        changes: Dict[str, Any] = {
            "status": "failed",
            "ok": False,
            "completed_at": _now_iso(),
            "progress_step": "failed",
            "progress_label": "Synthesis failed",
            "error": error,
            "note": note or error,
            "result_file": _result_path(job_id).name,
        }
        if elapsed_ms is not None:
            changes["elapsed_ms"] = elapsed_ms
        self._update_record(job_id, **changes)


_MANAGER = SynthesisJobManager()


def submit_synthesis_job(**kwargs: Any) -> Dict[str, Any]:
    return _MANAGER.submit(**kwargs)


def enqueue_synthesis_job(job_id: str) -> None:
    _MANAGER.enqueue(job_id)


def _public_job_record(record: Dict[str, Any]) -> Dict[str, Any]:
    job_id = str(record.get("job_id") or record.get("audit_id") or "")
    status = str(record.get("status") or "pending")
    if status not in JOB_STATUSES:
        status = "pending"
    progress_step = str(record.get("progress_step") or "")
    progress_label = str(record.get("progress_label") or "")
    public: Dict[str, Any] = {
        "job_id": job_id,
        "audit_id": job_id,
        "status": status,
        "ok": status == "completed",
        "progress_step": progress_step,
        "progress_label": progress_label,
        "progress": {
            "step": progress_step,
            "label": progress_label,
            "updated_at": record.get("updated_at", ""),
        },
        "created_at": record.get("created_at", ""),
        "updated_at": record.get("updated_at", ""),
        "started_at": record.get("started_at", ""),
        "completed_at": record.get("completed_at", ""),
        "elapsed_ms": record.get("elapsed_ms"),
        "corpus_hash": record.get("corpus_hash", ""),
        "text_chars": record.get("text_chars", 0),
        "genre": record.get("genre", ""),
        "engine": record.get("engine", ""),
        "requested_model": record.get("requested_model", ""),
        "model": record.get("model", ""),
        "profile": record.get("profile", ""),
        "project_id": record.get("project_id", ""),
        "label": record.get("label", ""),
        "text_preview": record.get("text_preview", ""),
        "ttl_chars": record.get("ttl_chars", 0),
        "html_chars": record.get("html_chars", 0),
        "triples": record.get("triples", 0),
        "node_count": record.get("node_count", 0),
        "edge_count": record.get("edge_count", 0),
    }
    if record.get("error"):
        public["error"] = record.get("error")
    if record.get("note"):
        public["note"] = record.get("note")
    return public


def _load_owned_record(job_id: str, user_id: Optional[str],
                       update_stale: bool = True
                       ) -> Optional[Dict[str, Any]]:
    if not valid_job_id(job_id):
        return None
    record = _read_json(_job_path(job_id))
    if record is None:
        return None
    if user_id is not None and str(record.get("user_id") or "") != str(user_id):
        return None
    if (update_stale and record.get("status") in {"pending", "running"}
            and record.get("worker_pid") != os.getpid()):
        error = "Server restarted before this synthesis job finished."
        record.update({
            "status": "failed",
            "ok": False,
            "error": error,
            "note": error,
            "progress_step": "failed",
            "progress_label": "Server restarted",
            "updated_at": _now_iso(),
            "completed_at": _now_iso(),
        })
        _atomic_write_json(_job_path(job_id), record)
        _atomic_write_json(_result_path(job_id), {
            "ok": False, "error": error, "note": error,
            "genre": record.get("genre", ""),
            "engine": record.get("engine", ""),
            "engine_info": {}, "nodes": [], "edges": [],
            "health": None, "ttl_chars": 0, "html_chars": 0,
        })
    return record


def synthesis_job_status(job_id: str,
                         user_id: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Return the public status payload for one job, or None if absent."""
    record = _load_owned_record(job_id, user_id)
    if record is None:
        return None
    public = _public_job_record(record)
    result = _read_json(_result_path(job_id))
    if result is not None:
        public.update(result)
    if public.get("status") == "completed":
        public["ttl"] = _read_text(_ttl_path(job_id))
        public["html"] = _read_text(_html_path(job_id))
        public["ok"] = bool(public.get("ok", True))
    elif public.get("status") == "failed":
        public["ok"] = False
        public.setdefault("nodes", [])
        public.setdefault("edges", [])
        public.setdefault("ttl", "")
        public.setdefault("html", "")
        if result is None:
            public["engine_info"] = {}
    else:
        public["ok"] = False
    return public


def list_synthesis_jobs(*, user_id: str, project_id: str = "",
                        status: str = "", limit: int = 25
                        ) -> List[Dict[str, Any]]:
    directory = jobs_dir()
    if not directory.is_dir():
        return []
    status_filter = str(status or "").strip().lower()
    project_filter = str(project_id or "").strip()
    rows: List[Dict[str, Any]] = []
    try:
        paths = list(directory.glob("*.json"))
    except OSError:
        return []
    for path in paths:
        if path.name.endswith(".result.json"):
            continue
        job_id = path.stem
        record = _load_owned_record(job_id, user_id)
        if record is None:
            continue
        if project_filter and str(record.get("project_id") or "") != project_filter:
            continue
        if status_filter and str(record.get("status") or "") != status_filter:
            continue
        rows.append(_public_job_record(record))
    rows.sort(key=lambda row: str(row.get("created_at") or ""), reverse=True)
    try:
        cutoff = max(1, min(int(limit), 200))
    except (TypeError, ValueError):
        cutoff = 25
    return rows[:cutoff]


__all__ = [
    "JOB_STATUSES",
    "TERMINAL_STATUSES",
    "corpus_hash",
    "enqueue_synthesis_job",
    "jobs_dir",
    "list_synthesis_jobs",
    "notify_synthesis_progress",
    "progress_for_event",
    "register_progress_listener",
    "request_fingerprint",
    "submit_synthesis_job",
    "synthesis_job_status",
    "unregister_progress_listener",
    "valid_job_id",
]
