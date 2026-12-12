"""Local-first per-boot telemetry run manager and retention engine.

The manager owns exactly one boot directory::

    <TALOS_LOGS_DIR>/run_<YYYYMMDD_HHMMSS>_<pid>/
        manifest.json
        pipeline.jsonl
        agent_turns.jsonl
        rag_nlp.jsonl
        experiments.jsonl
        research_notes.jsonl

Every record is one compact JSON line.  Writes go through
:func:`talos_src.core.jsonl.append_jsonl`, which serialises a process-local
lock and an ``flock`` and emits the line with one ``O_APPEND`` write; the
manager adds an ``RLock`` around manifest counters.  Secret material is
scrubbed and bulky payloads are bounded *before* serialisation.

The module-level helpers (``log_pipeline``, ``log_agent_turn`` …) are safe to
call before initialization: they become no-ops rather than failing the work
they describe.  The retention helpers are independent of the active manager so
the MCP operator can audit a checkout even while the Studio is down.
"""

from __future__ import annotations

import gzip
import json
import logging
import os
import re
import shutil
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from ..jsonl import append_jsonl
from .models import (
    DEFAULT_MAX_AGE_DAYS,
    DEFAULT_THRESHOLD_BYTES,
    SUBSYSTEMS,
    LogRetentionThresholdExceeded,
    RetentionStatus,
    RunManifest,
    RunSummary,
    TelemetryError,
    TelemetryEvent,
)

logger = logging.getLogger("talos.telemetry")

MANIFEST_NAME = "manifest.json"
_RUN_RE = re.compile(r"^run_\d{8}_\d{6}_\d+(?:_\d+)?$")
_MAX_STRING = 200
_MAX_LIST = 20
_MAX_DICT_KEYS = 40
_MAX_DEPTH = 5
_MANIFEST_FLUSH_INTERVAL = 1.0

# Credential shapes seen in this project's provider configuration.  The
# third pattern catches ``"api_key": "…"``-style payloads before they reach
# a stream.  ``amd-pan-pan`` is a local sentinel used by one deployment.
_SECRET_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"(?i)\b(?:sk|hf|bsa)[-_A-Za-z0-9]{6,}\b"),
    re.compile(r"(?i)\bamd-pan-pan[-_A-Za-z0-9]*\b"),
    re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{8,}"),
    re.compile(
        r"(?i)\b(?:api[_-]?key|deepseek[_-]?key|brave[_-]?api[_-]?key|"
        r"hf[_-]?token|access[_-]?token|auth[_-]?token|secret|password)"
        r"\b\s*[:=]\s*['\"]?[^\s'\",;}]{6,}"),
)
#: Dict keys whose whole value is credential material regardless of shape.
_SENSITIVE_KEYS = re.compile(
    r"(?i)^(?:api[_-]?key|deepseek[_-]?key|brave[_-]?api[_-]?key|"
    r"llm[_-]?api[_-]?key|hf[_-]?token|.*[_-]token|access[_-]?token|"
    r"auth[_-]?token|secret|password|passwd|authorization|credentials?)$")
_SECRET_ENV_KEYS = (
    "LLM_API_KEY",
    "DEEPSEEK_KEY",
    "DEEPSEEK_API_KEY",
    "HF_TOKEN",
    "BRAVE_API_KEY",
    "GEMINI_API_KEY",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "TALOS_OPERATOR_TOKEN",
)


def _utc_now() -> str:
    return (datetime.now(timezone.utc)
            .isoformat(timespec="milliseconds")
            .replace("+00:00", "Z"))


def default_logs_root() -> Path:
    """``TALOS_LOGS_DIR`` when set, else ``<repo>/logs``."""
    configured = os.environ.get("TALOS_LOGS_DIR", "").strip()
    if configured:
        return Path(configured).expanduser().resolve()
    project_root = os.environ.get("TALOS_PROJECT_ROOT", "").strip()
    base = Path(project_root).expanduser() if project_root else (
        Path(__file__).resolve().parents[3])
    return (base / "logs").resolve()


def _known_secrets() -> Tuple[str, ...]:
    values = []
    for key in _SECRET_ENV_KEYS:
        value = (os.environ.get(key) or "").strip()
        if len(value) >= 8:
            values.append(value)
    return tuple(values)


def scrub_secrets(text: str) -> str:
    """Replace credential-shaped substrings with ``[REDACTED]``."""
    if not isinstance(text, str) or not text:
        return text
    scrubbed = text
    for value in _known_secrets():
        scrubbed = scrubbed.replace(value, "[REDACTED]")
    for pattern in _SECRET_PATTERNS:
        scrubbed = pattern.sub("[REDACTED]", scrubbed)
    return scrubbed


def compact_value(value: Any, *, depth: int = 0,
                  max_string: int = _MAX_STRING) -> Any:
    """Bound and scrub a payload before it is written.

    Routine events keep ids/scores and 200-character previews rather than
    duplicating corpus text; this is what keeps a long research session
    compact on disk.
    """
    if depth >= _MAX_DEPTH:
        return scrub_secrets(str(value)[:max_string])
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        clipped = value if len(value) <= max_string else (
            value[: max_string - 1] + "…")
        return scrub_secrets(clipped)
    if isinstance(value, dict):
        out: Dict[str, Any] = {}
        for index, (key, item) in enumerate(value.items()):
            if index >= _MAX_DICT_KEYS:
                out["…"] = f"{len(value) - _MAX_DICT_KEYS} more keys"
                break
            key_text = scrub_secrets(str(key))[:80]
            if _SENSITIVE_KEYS.match(key_text):
                out[key_text] = ("[REDACTED]" if item not in (None, "")
                                 else item)
            else:
                out[key_text] = compact_value(
                    item, depth=depth + 1, max_string=max_string)
        return out
    if isinstance(value, (list, tuple, set)):
        items = list(value)
        bounded = [compact_value(item, depth=depth + 1,
                                 max_string=max_string)
                   for item in items[:_MAX_LIST]]
        if len(items) > _MAX_LIST:
            bounded.append(f"… {len(items) - _MAX_LIST} more")
        return bounded
    return scrub_secrets(str(value)[:max_string])


def _write_json_atomic(path: Path, payload: Dict[str, Any]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    tmp.write_text(data, encoding="utf-8")
    os.replace(tmp, path)


def _run_dir_size(run_dir: Path) -> int:
    total = 0
    for path in run_dir.rglob("*"):
        try:
            if path.is_file():
                total += path.stat().st_size
        except OSError:
            continue
    return total


def _total_size_excluding(root: Path, active_dir: Optional[Path]) -> int:
    """Sum every file under *root* except the active boot directory."""
    if not root.is_dir():
        return 0
    active = active_dir.resolve() if active_dir else None
    total = 0
    for path in root.rglob("*"):
        try:
            if not path.is_file():
                continue
            if active is not None and path.resolve().is_relative_to(active):
                continue
            total += path.stat().st_size
        except OSError:
            continue
    return total


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except (OSError, ValueError):
        return False


def _started_from_name(run_id: str) -> Optional[float]:
    match = re.match(r"^run_(\d{8})_(\d{6})_", run_id)
    if not match:
        return None
    try:
        return datetime.strptime(
            match.group(1) + match.group(2), "%Y%m%d%H%M%S"
        ).replace(tzinfo=timezone.utc).timestamp()
    except ValueError:
        return None


def read_manifest_file(run_dir: Path) -> Optional[RunManifest]:
    path = run_dir / MANIFEST_NAME
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return RunManifest.model_validate(payload)
    except (OSError, ValueError):
        return None


class TelemetryRunManager:
    """One boot directory and its five append-only streams."""

    def __init__(self, run_dir: Path, *, log_root: Path,
                 create: bool = True) -> None:
        self.log_root = Path(log_root)
        self.run_dir = Path(run_dir)
        self.run_id = self.run_dir.name
        self._lock = threading.RLock()
        self._closed = False
        self._owns_manifest = create
        self._manifest_flushed_at = 0.0
        if create:
            self.run_dir.mkdir(parents=True, exist_ok=False)
            started = datetime.now(timezone.utc)
            self._manifest = RunManifest(
                run_id=self.run_id,
                pid=os.getpid(),
                started_at_iso=started.isoformat(timespec="seconds")
                .replace("+00:00", "Z"),
                started_at_epoch=started.timestamp(),
                event_counts={name: 0 for name in SUBSYSTEMS},
            )
            self.flush_manifest()
        else:
            loaded = read_manifest_file(self.run_dir)
            if loaded is None:
                raise TelemetryError(
                    f"run directory has no readable manifest: {run_dir}")
            self._manifest = loaded

    # ── paths ─────────────────────────────────────────────────────────────
    def stream_path(self, subsystem: str) -> Path:
        if subsystem not in SUBSYSTEMS:
            raise TelemetryError(f"unknown telemetry subsystem: {subsystem}")
        return self.run_dir / f"{subsystem}.jsonl"

    @property
    def manifest(self) -> RunManifest:
        with self._lock:
            return self._manifest.model_copy(deep=True)

    # ── manifest ──────────────────────────────────────────────────────────
    def flush_manifest(self, *, force: bool = False) -> None:
        """Persist the in-memory manifest (throttled unless forced)."""
        with self._lock:
            now = time.monotonic()
            if (not force and self._manifest_flushed_at
                    and now - self._manifest_flushed_at
                    < _MANIFEST_FLUSH_INTERVAL):
                return
            payload = self._manifest.model_dump(mode="json")
            _write_json_atomic(self.run_dir / MANIFEST_NAME, payload)
            self._manifest_flushed_at = now

    # ── writes ────────────────────────────────────────────────────────────
    def log_event(self, subsystem: str, event: str,
                  data: Optional[Dict[str, Any]] = None,
                  *, level: str = "info") -> Dict[str, Any]:
        if subsystem not in SUBSYSTEMS:
            raise TelemetryError(f"unknown telemetry subsystem: {subsystem}")
        payload = compact_value(dict(data or {}))
        record = TelemetryEvent(
            ts=_utc_now(),
            run_id=self.run_id,
            subsystem=subsystem,
            event=str(event)[:120],
            level=str(level or "info")[:16],
            data=payload,
        ).model_dump(mode="json")
        with self._lock:
            # An attached MCP manager shares the directory with the Studio
            # process. Re-read the disk manifest before merging this event so
            # a note write does not clobber the app's newer counters.
            if not self._owns_manifest:
                latest = read_manifest_file(self.run_dir)
                if latest is not None:
                    self._manifest = latest
            append_jsonl(self.stream_path(subsystem), record)
            self._manifest.event_counts[subsystem] = (
                self._manifest.event_counts.get(subsystem, 0) + 1)
            self._manifest.byte_size += len(
                json.dumps(record, ensure_ascii=False,
                           separators=(",", ":")).encode("utf-8")) + 1
            self.flush_manifest()
        return record

    def log_pipeline(self, event: str,
                     data: Optional[Dict[str, Any]] = None, *,
                     level: str = "info") -> Dict[str, Any]:
        return self.log_event("pipeline", event, data, level=level)

    def log_agent_turn(self, *, agent_id: str = "", status: str = "",
                       model: str = "", base_url: str = "",
                       history_turns: int = 0, iterations: int = 0,
                       tool_calls: Optional[List[Dict[str, Any]]] = None,
                       chars: int = 0,
                       grounding: Optional[Dict[str, Any]] = None,
                       elapsed_ms: float = 0.0, user_id: str = "",
                       project_id: str = "", cell_id: str = "",
                       error: str = "",
                       extra: Optional[Dict[str, Any]] = None
                       ) -> Dict[str, Any]:
        data: Dict[str, Any] = {
            "agent_id": agent_id,
            "cell_id": cell_id,
            "status": status,
            "model": model,
            "base_url": base_url,
            "history_turns": history_turns,
            "iterations": iterations,
            "tool_calls": list(tool_calls or []),
            "chars": chars,
            "grounding": dict(grounding or {}),
            "elapsed_ms": round(float(elapsed_ms), 1),
            "user_id": user_id,
            "project_id": project_id,
        }
        if error:
            data["error"] = error
        if extra:
            data.update(extra)
        return self.log_event("agent_turns", "agent_turn", data)

    def log_rag_nlp(self, event: str,
                    data: Optional[Dict[str, Any]] = None, *,
                    level: str = "info") -> Dict[str, Any]:
        return self.log_event("rag_nlp", event, data, level=level)

    def log_experiment(self, event: str,
                       data: Optional[Dict[str, Any]] = None, *,
                       level: str = "info") -> Dict[str, Any]:
        return self.log_event("experiments", event, data, level=level)

    def write_user_note(self, note: str, tags: Optional[List[str]] = None,
                        *, author: str = "user") -> Dict[str, Any]:
        text = str(note or "").strip()
        if not text:
            raise TelemetryError("a research note cannot be empty")
        return self.log_event("research_notes", "research_note", {
            "note": text[:4000],
            "tags": [str(tag)[:40] for tag in (tags or [])[:12]],
            "author": author,
        })

    # ── lifecycle ─────────────────────────────────────────────────────────
    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self._owns_manifest:
                self._manifest.closed_at_iso = _utc_now()
            self.flush_manifest(force=True)


#: Process-wide manager (one boot = one manager).
_MANAGER: Optional[TelemetryRunManager] = None
_MANAGER_LOCK = threading.RLock()


def get_run_manager() -> Optional[TelemetryRunManager]:
    return _MANAGER


def init_run_telemetry(logs_root: Optional[Path] = None, *,
                       active_model: str = "",
                       vllm_endpoints: Optional[Iterable[str]] = None,
                       force: bool = False) -> TelemetryRunManager:
    """Create this process's boot directory and make it the active run.

    Called from ``app.py`` startup.  ``force`` is for tests that need a new
    run in the same process; normal boots always create a fresh directory.
    """
    global _MANAGER
    with _MANAGER_LOCK:
        if _MANAGER is not None and not force:
            return _MANAGER
        if _MANAGER is not None:
            _MANAGER.close()
        root = Path(logs_root).expanduser().resolve() if logs_root else (
            default_logs_root())
        root.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        base_id = f"run_{stamp}_{os.getpid()}"
        run_id = base_id
        suffix = 1
        while (root / run_id).exists():
            suffix += 1
            run_id = f"{base_id}_{suffix}"
        manager = TelemetryRunManager(root / run_id, log_root=root)
        manager._manifest.active_model = str(active_model or "")
        manager._manifest.vllm_endpoints = [
            str(endpoint) for endpoint in (vllm_endpoints or [])][:16]
        manager.flush_manifest(force=True)
        _MANAGER = manager
        return manager


def shutdown_run_telemetry() -> None:
    global _MANAGER
    with _MANAGER_LOCK:
        manager, _MANAGER = _MANAGER, None
    if manager is not None:
        manager.close()


def _manager_for_write() -> Optional[TelemetryRunManager]:
    """The active manager, or a manager attached to the newest open run.

    The MCP operator is a separate process: when it writes a research note it
    must append to the Studio's live run rather than create a second boot
    directory.  If no run exists yet, one is created.
    """
    manager = get_run_manager()
    if manager is not None:
        return manager
    active = resolve_active_run()
    if active is not None:
        return attach_run(active)
    return init_run_telemetry()


def attach_run(run_id: str,
               logs_root: Optional[Path] = None) -> TelemetryRunManager:
    """Attach to an existing run directory without creating or closing it."""
    root = Path(logs_root).expanduser().resolve() if logs_root else (
        default_logs_root())
    run_dir = _validated_run_dir(root, run_id)
    manager = TelemetryRunManager(run_dir, log_root=root, create=False)
    manager._owns_manifest = False
    return manager


def _validated_run_dir(root: Path, run_id: str) -> Path:
    candidate = str(run_id or "").strip()
    if not _RUN_RE.match(candidate):
        raise TelemetryError(f"invalid telemetry run id: {run_id!r}")
    run_dir = (root / candidate).resolve()
    if not run_dir.is_relative_to(root.resolve()) or not run_dir.is_dir():
        raise TelemetryError(f"telemetry run not found: {run_id}")
    return run_dir


# ── module-level logging helpers (no-ops before initialization) ─────────────
def log_pipeline(event: str, data: Optional[Dict[str, Any]] = None,
                 *, level: str = "info") -> None:
    manager = get_run_manager()
    if manager is not None:
        manager.log_pipeline(event, data, level=level)


def log_pipeline_external(event: str,
                          data: Optional[Dict[str, Any]] = None, *,
                          level: str = "info") -> Optional[str]:
    """Mirror an out-of-process event into the live run, if one exists.

    The MCP operator is a separate process; it must not create a boot
    directory just to audit a file edit, but while the Studio is live its
    audit rows belong in that run's ``pipeline.jsonl``.  Returns the run id
    that received the event, or ``None`` when no run was open.
    """
    manager = get_run_manager()
    if manager is None:
        active = resolve_active_run()
        if active is None:
            return None
        manager = attach_run(active)
    manager.log_pipeline(event, data, level=level)
    return manager.run_id


def log_agent_turn(**kwargs: Any) -> None:
    manager = get_run_manager()
    if manager is not None:
        manager.log_agent_turn(**kwargs)


def log_rag_nlp(event: str, data: Optional[Dict[str, Any]] = None,
                *, level: str = "info") -> None:
    manager = get_run_manager()
    if manager is not None:
        manager.log_rag_nlp(event, data, level=level)


def log_experiment(event: str, data: Optional[Dict[str, Any]] = None,
                   *, level: str = "info") -> None:
    manager = get_run_manager()
    if manager is not None:
        manager.log_experiment(event, data, level=level)


def write_user_note(note: str, tags: Optional[List[str]] = None,
                    *, author: str = "user",
                    logs_root: Optional[Path] = None) -> Dict[str, Any]:
    """Append a note to the active run (attaching or creating if needed)."""
    global _MANAGER
    with _MANAGER_LOCK:
        manager = _MANAGER
        if manager is None:
            root = (Path(logs_root).expanduser().resolve()
                    if logs_root else default_logs_root())
            active_id = resolve_active_run(root)
            manager = (attach_run(active_id, root) if active_id
                       else init_run_telemetry(root))
            _MANAGER = manager
    return manager.write_user_note(note, tags, author=author)


# ── discovery / retention ───────────────────────────────────────────────────
def _summary_for(run_dir: Path, *, active_id: Optional[str],
                 now_epoch: float) -> RunSummary:
    manifest = read_manifest_file(run_dir)
    if manifest is not None:
        pid = manifest.pid
        started_iso = manifest.started_at_iso
        started_epoch = manifest.started_at_epoch
        closed = manifest.closed_at_iso is not None
        counts = dict(manifest.event_counts)
        compressed = list(manifest.compressed_streams)
    else:
        name_epoch = _started_from_name(run_dir.name)
        started_epoch = name_epoch or run_dir.stat().st_mtime
        started_iso = datetime.fromtimestamp(
            started_epoch, tz=timezone.utc).isoformat(
                timespec="seconds").replace("+00:00", "Z")
        match = re.match(r"^run_\d{8}_\d{6}_(\d+)", run_dir.name)
        pid = int(match.group(1)) if match else 0
        closed = False
        counts = {}
        compressed = [path.name for path in run_dir.glob("*.jsonl.gz")]
    size = _run_dir_size(run_dir)
    age_days = max(0.0, (now_epoch - started_epoch) / 86400.0)
    live = (not closed) and (run_dir.name == active_id
                             or _pid_alive(pid))
    return RunSummary(
        run_id=run_dir.name,
        path=str(run_dir),
        pid=pid,
        started_at_iso=started_iso,
        age_days=round(age_days, 3),
        size_bytes=size,
        event_counts=counts,
        closed=closed,
        live=live,
        compressed_streams=compressed,
    )


def _iter_run_dirs(root: Path) -> List[Path]:
    if not root.is_dir():
        return []
    found = []
    for path in root.iterdir():
        try:
            if path.is_dir() and _RUN_RE.match(path.name):
                found.append(path)
        except OSError:
            continue
    return found


def list_runs(logs_root: Optional[Path] = None) -> List[RunSummary]:
    root = Path(logs_root).expanduser().resolve() if logs_root else (
        default_logs_root())
    manager = get_run_manager()
    active_id = (manager.run_id if manager is not None
                 and manager.log_root == root else None)
    now_epoch = time.time()
    runs = [_summary_for(path, active_id=active_id, now_epoch=now_epoch)
            for path in _iter_run_dirs(root)]
    runs.sort(key=lambda run: run.started_at_iso, reverse=True)
    return runs


def resolve_active_run(logs_root: Optional[Path] = None) -> Optional[str]:
    root = Path(logs_root).expanduser().resolve() if logs_root else (
        default_logs_root())
    manager = get_run_manager()
    if manager is not None and manager.log_root == root:
        return manager.run_id
    open_runs: List[Tuple[str, int, bool]] = []
    for run_dir in _iter_run_dirs(root):
        manifest = read_manifest_file(run_dir)
        if manifest is None or manifest.closed_at_iso is not None:
            continue
        open_runs.append((run_dir.name, manifest.started_at_iso,
                          _pid_alive(manifest.pid)))
    if not open_runs:
        return None
    open_runs.sort(key=lambda item: item[1], reverse=True)
    for run_id, _started, alive in open_runs:
        if alive:
            return run_id
    return open_runs[0][0]


def compute_retention_status(
        logs_root: Optional[Path] = None, *,
        threshold_bytes: int = DEFAULT_THRESHOLD_BYTES,
        max_age_days: int = DEFAULT_MAX_AGE_DAYS,
        now_epoch: Optional[float] = None) -> RetentionStatus:
    root = Path(logs_root).expanduser().resolve() if logs_root else (
        default_logs_root())
    now_epoch = time.time() if now_epoch is None else float(now_epoch)
    active_id = resolve_active_run(root)
    active_dir = (root / active_id) if active_id else None
    runs = list_runs(root)
    historical = [run for run in runs if run.run_id != active_id]
    total = _total_size_excluding(root, active_dir)
    expired = [run for run in historical if run.age_days > max_age_days]
    triggered = total >= int(threshold_bytes) and bool(expired)
    message = ""
    if triggered:
        message = (
            "Logs exceeded 50MB and contain runs older than 20 days. "
            "Delete old files?")
    return RetentionStatus(
        logs_root=str(root),
        active_run_id=active_id,
        total_size_bytes=total,
        total_size_mb=round(total / (1024 * 1024), 3),
        threshold_bytes=int(threshold_bytes),
        threshold_mb=round(int(threshold_bytes) / (1024 * 1024), 3),
        max_age_days=int(max_age_days),
        expired_runs=expired,
        triggered=triggered,
        message=message,
    )


def check_retention_policy(
        logs_root: Optional[Path] = None, *,
        threshold_bytes: int = DEFAULT_THRESHOLD_BYTES,
        max_age_days: int = DEFAULT_MAX_AGE_DAYS,
        raise_on_exceeded: bool = True,
        now_epoch: Optional[float] = None) -> RetentionStatus:
    """Return the policy status; raise when both conditions hold.

    ``raise_on_exceeded=False`` is for read-only UI/MCP inspection.
    """
    status = compute_retention_status(
        logs_root, threshold_bytes=threshold_bytes,
        max_age_days=max_age_days, now_epoch=now_epoch)
    if status.triggered and raise_on_exceeded:
        raise LogRetentionThresholdExceeded(
            status.total_size_mb, status.expired_runs, status.message)
    return status


def delete_runs(run_ids: Iterable[str], *,
                logs_root: Optional[Path] = None,
                allow_active: bool = False) -> Dict[str, Any]:
    root = Path(logs_root).expanduser().resolve() if logs_root else (
        default_logs_root())
    active_id = resolve_active_run(root)
    deleted: List[str] = []
    errors: Dict[str, str] = {}
    freed = 0
    for run_id in run_ids:
        try:
            if run_id == active_id and not allow_active:
                raise TelemetryError("refusing to delete the active run")
            run_dir = _validated_run_dir(root, run_id)
            size = _run_dir_size(run_dir)
            shutil.rmtree(run_dir)
            deleted.append(run_id)
            freed += size
        except (TelemetryError, OSError) as exc:
            errors[str(run_id)] = str(exc)
    return {"deleted": deleted, "errors": errors, "freed_bytes": freed}


def compress_runs(run_ids: Optional[Iterable[str]] = None, *,
                  logs_root: Optional[Path] = None,
                  min_age_days: int = 7,
                  include_active: bool = False) -> Dict[str, Any]:
    """Gzip each closed run's ``*.jsonl`` streams, keeping them readable."""
    root = Path(logs_root).expanduser().resolve() if logs_root else (
        default_logs_root())
    active_id = resolve_active_run(root)
    if run_ids is None:
        targets = [run.run_id for run in list_runs(root)
                   if run.age_days >= min_age_days
                   and run.run_id != active_id and run.closed]
    else:
        targets = list(run_ids)
    compressed: List[str] = []
    errors: Dict[str, str] = {}
    saved = 0
    for run_id in targets:
        try:
            if run_id == active_id and not include_active:
                raise TelemetryError("refusing to compress the active run")
            run_dir = _validated_run_dir(root, run_id)
            for stream_path in sorted(run_dir.glob("*.jsonl")):
                target = stream_path.with_name(stream_path.name + ".gz")
                before = stream_path.stat().st_size
                with stream_path.open("rb") as source, gzip.open(
                        target, "wb") as sink:
                    shutil.copyfileobj(source, sink)
                after = target.stat().st_size
                stream_path.unlink()
                saved += max(0, before - after)
            manifest = read_manifest_file(run_dir)
            if manifest is not None:
                manifest.compressed_streams = sorted(
                    path.name for path in run_dir.glob("*.jsonl.gz"))
                manifest.byte_size = _run_dir_size(run_dir)
                _write_json_atomic(run_dir / MANIFEST_NAME,
                                   manifest.model_dump(mode="json"))
            compressed.append(run_id)
        except (TelemetryError, OSError) as exc:
            errors[str(run_id)] = str(exc)
    return {"compressed": compressed, "errors": errors,
            "saved_bytes": saved}


# ── inspection / export ─────────────────────────────────────────────────────
def _read_stream(path: Path) -> List[Dict[str, Any]]:
    opener = (gzip.open if path.suffix == ".gz" else open)
    rows: List[Dict[str, Any]] = []
    try:
        with opener(path, "rt", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                text = line.strip()
                if not text:
                    continue
                try:
                    payload = json.loads(text)
                except ValueError:
                    continue
                if isinstance(payload, dict):
                    rows.append(payload)
    except OSError:
        return rows
    return rows


def _stream_files(run_dir: Path, subsystem: str) -> List[Tuple[str, Path]]:
    names = [subsystem] if subsystem != "all" else list(SUBSYSTEMS)
    files: List[Tuple[str, Path]] = []
    for name in names:
        plain = run_dir / f"{name}.jsonl"
        packed = run_dir / f"{name}.jsonl.gz"
        if plain.is_file():
            files.append((name, plain))
        elif packed.is_file():
            files.append((name, packed))
    return files


def _resolve_run_id(root: Path, run_id: str) -> Optional[str]:
    """Resolve ``active``/``latest`` to a concrete run directory name."""
    if run_id in ("", "active"):
        return resolve_active_run(root)
    if run_id == "latest":
        active = resolve_active_run(root)
        if active:
            return active
        runs = list_runs(root)
        return runs[0].run_id if runs else None
    return run_id


def read_events(run_id: str = "active", subsystem: str = "all",
                limit: int = 50, query: str = "",
                logs_root: Optional[Path] = None) -> List[Dict[str, Any]]:
    """Newest-first events, transparently reading plain and gzip files."""
    if subsystem not in (*SUBSYSTEMS, "all"):
        raise TelemetryError(f"unknown telemetry subsystem: {subsystem}")
    root = Path(logs_root).expanduser().resolve() if logs_root else (
        default_logs_root())
    resolved = _resolve_run_id(root, run_id)
    if not resolved:
        return []
    run_dir = _validated_run_dir(root, resolved)
    needle = (query or "").strip().lower()
    rows: List[Dict[str, Any]] = []
    for name, path in _stream_files(run_dir, subsystem):
        for row in _read_stream(path):
            row.setdefault("subsystem", name)
            if needle:
                haystack = json.dumps(row, ensure_ascii=False).lower()
                if needle not in haystack:
                    continue
            rows.append(row)
    rows.sort(key=lambda row: str(row.get("ts") or ""), reverse=True)
    try:
        cap = max(1, min(int(limit), 5000))
    except (TypeError, ValueError):
        cap = 50
    return rows[:cap]


def export_events_text(run_id: str = "active", subsystem: str = "all",
                       logs_root: Optional[Path] = None) -> str:
    """Concatenate the selected streams as JSON Lines for a download."""
    if subsystem not in (*SUBSYSTEMS, "all"):
        raise TelemetryError(f"unknown telemetry subsystem: {subsystem}")
    root = Path(logs_root).expanduser().resolve() if logs_root else (
        default_logs_root())
    resolved = _resolve_run_id(root, run_id)
    if not resolved:
        raise TelemetryError("there is no active telemetry run")
    run_dir = _validated_run_dir(root, resolved)
    chunks: List[str] = []
    for _name, path in _stream_files(run_dir, subsystem):
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8", errors="replace") as handle:
            chunks.append(handle.read())
    return "".join(chunk if chunk.endswith("\n") else chunk + "\n"
                   for chunk in chunks if chunk)


def run_detail(run_id: str = "active",
               logs_root: Optional[Path] = None) -> Dict[str, Any]:
    root = Path(logs_root).expanduser().resolve() if logs_root else (
        default_logs_root())
    resolved = _resolve_run_id(root, run_id)
    if not resolved:
        raise TelemetryError("there is no active telemetry run")
    run_dir = _validated_run_dir(root, resolved)
    manifest = read_manifest_file(run_dir)
    streams = {}
    for name in SUBSYSTEMS:
        plain = run_dir / f"{name}.jsonl"
        packed = run_dir / f"{name}.jsonl.gz"
        path = plain if plain.is_file() else (
            packed if packed.is_file() else None)
        streams[name] = ({
            "file": path.name,
            "size_bytes": path.stat().st_size,
            "compressed": path.suffix == ".gz",
        } if path else None)
    return {
        "run_id": resolved,
        "path": str(run_dir),
        "manifest": manifest.model_dump(mode="json") if manifest else None,
        "streams": streams,
        "size_bytes": _run_dir_size(run_dir),
    }
