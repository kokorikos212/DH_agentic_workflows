"""Durable state for the corpus pipeline.

Every write is atomic: the payload goes to a sibling temporary file, is
flushed and fsynced, then replaces the target with :func:`os.replace`. A
multi-hour harvest interrupted by a crash therefore resumes from the last
committed event instead of a truncated JSON file.

The pipeline is single-writer by design (``flock`` on ``state/corpus.lock``).
That keeps the append-only event log readable and avoids two processes
racing on the same session directory.
"""

from __future__ import annotations

import fcntl
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional

from .models import PIPELINE_VERSION, SCHEMA_VERSION, utc_now


@dataclass(frozen=True)
class CorpusPaths:
    """All derived paths for one corpus root."""

    root: Path

    @property
    def catalog(self) -> Path:
        return self.root / "catalog"

    @property
    def state(self) -> Path:
        return self.root / "state"

    @property
    def raw(self) -> Path:
        return self.root / "sources" / "parliament" / "raw"

    @property
    def clean(self) -> Path:
        return self.root / "clean"

    @property
    def exports(self) -> Path:
        return self.root / "exports"

    @property
    def qa(self) -> Path:
        return self.root / "qa"

    @property
    def logs(self) -> Path:
        return self.root / "logs"

    @property
    def catalog_file(self) -> Path:
        return self.catalog / "sessions.jsonl"

    @property
    def events_file(self) -> Path:
        return self.state / "events.jsonl"

    @property
    def lock_file(self) -> Path:
        return self.state / "corpus.lock"

    def year_raw(self, year: int | str) -> Path:
        return self.raw / str(year)

    def session_dir(self, year: int | str, session_id: str) -> Path:
        return self.year_raw(year) / session_id

    def clean_file(self, year: int | str, session_id: str) -> Path:
        return self.clean / str(year) / f"{session_id}.json"

    def state_file(self, name: str) -> Path:
        return self.state / f"{name}.json"

    def export_path(self, name: str) -> Path:
        return self.exports / name


def ensure_layout(root: Path) -> CorpusPaths:
    """Create the corpus directory tree and return its paths."""
    paths = CorpusPaths(Path(root).resolve())
    for directory in (
            paths.root, paths.catalog, paths.state, paths.raw,
            paths.clean, paths.exports, paths.qa, paths.logs):
        directory.mkdir(parents=True, exist_ok=True)
    corpus_state = paths.state_file("corpus")
    if not corpus_state.exists():
        atomic_write_json(corpus_state, {
            "schema_version": SCHEMA_VERSION,
            "pipeline_version": PIPELINE_VERSION,
            "created_at": utc_now(),
            "updated_at": utc_now(),
        })
    return paths


def atomic_write_json(path: Path, payload: Any) -> None:
    """Write one JSON document atomically."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=str(path.parent),
        prefix=f".{path.name}.", suffix=".tmp", delete=False)
    temporary = Path(handle.name)
    try:
        with handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2,
                      sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def atomic_write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    """Write JSON Lines atomically, one object per line."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=str(path.parent),
        prefix=f".{path.name}.", suffix=".tmp", delete=False)
    temporary = Path(handle.name)
    try:
        with handle:
            for row in rows:
                handle.write(json.dumps(
                    row, ensure_ascii=False, sort_keys=True))
                handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def read_json(path: Path, default: Any = None) -> Any:
    """Read a JSON document, returning ``default`` when it is absent."""
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return default
    except (OSError, json.JSONDecodeError):
        return default


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    """Read JSON Lines, skipping blank or malformed lines."""
    rows: List[Dict[str, Any]] = []
    try:
        with Path(path).open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    payload = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(payload, dict):
                    rows.append(payload)
    except FileNotFoundError:
        return []
    return rows


def iter_jsonl(path: Path) -> Iterator[Dict[str, Any]]:
    """Stream JSON Lines without loading the whole file."""
    try:
        with Path(path).open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    payload = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(payload, dict):
                    yield payload
    except FileNotFoundError:
        return


def append_event(root: Path, event: Dict[str, Any],
                 *, flush: bool = True) -> None:
    """Append one audit event to ``state/events.jsonl``."""
    paths = CorpusPaths(Path(root).resolve())
    paths.state.mkdir(parents=True, exist_ok=True)
    payload = {"at": utc_now(), **event}
    with paths.events_file.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False, sort_keys=True))
        handle.write("\n")
        handle.flush()
        if flush:
            os.fsync(handle.fileno())


def load_state(paths: CorpusPaths, name: str,
               default: Optional[Dict[str, Any]] = None
               ) -> Dict[str, Any]:
    payload = read_json(paths.state_file(name), default={})
    return payload if isinstance(payload, dict) else {}


def save_state(paths: CorpusPaths, name: str,
               payload: Dict[str, Any]) -> None:
    payload = dict(payload)
    payload["updated_at"] = utc_now()
    atomic_write_json(paths.state_file(name), payload)


def load_catalog(paths: CorpusPaths) -> Dict[str, Dict[str, Any]]:
    """Return the catalog keyed by session id."""
    return {
        str(row.get("session_id")): row
        for row in read_jsonl(paths.catalog_file)
        if row.get("session_id")
    }


def save_catalog(paths: CorpusPaths,
                 catalog: Dict[str, Dict[str, Any]]) -> None:
    """Write the catalog sorted by date then session id."""
    rows = sorted(
        catalog.values(),
        key=lambda row: (
            str(row.get("session_date") or ""),
            str(row.get("session_id") or "")))
    atomic_write_jsonl(paths.catalog_file, rows)


class FileLock:
    """A non-blocking exclusive lock with a clear owner message."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._handle: Optional[Any] = None

    def __enter__(self) -> "FileLock":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        handle = self.path.open("a+", encoding="utf-8")
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            handle.seek(0)
            owner = handle.read().strip() or "another process"
            handle.close()
            raise RuntimeError(
                f"another corpus run holds {self.path} ({owner})") from exc
        handle.seek(0)
        handle.truncate()
        handle.write(f"pid={os.getpid()} at={utc_now()}\n")
        handle.flush()
        self._handle = handle
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        if self._handle is not None:
            try:
                fcntl.flock(self._handle.fileno(), fcntl.LOCK_UN)
            finally:
                self._handle.close()
                self._handle = None
