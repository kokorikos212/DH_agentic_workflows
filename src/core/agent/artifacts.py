"""Files an agent run writes into the caller's project sandbox.

The agent's tools (parliament downloads, transcripts, collection plans, media
downloads) persist artifacts, but the model only names them in passing — and
sometimes not at all. Rather than teach every tool a reporting convention, a
run takes a metadata-only snapshot before it starts and diffs it at the end:
a path that was absent is *created*, one whose size or mtime moved is
*updated*. The walk never opens a file, so even a multi-gigabyte sandbox costs
only a few hundred stats.

Only deliverables are reported. Databases, WAL sidecars, bytecode, logs and
hidden/internal directories are filtered out: they are implementation state,
not the file the operator asked the agent to produce.
"""

from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

#: ``(resolved sandbox root, {relative POSIX path: (mtime_ns, size)})``.
Snapshot = Tuple[Path, Dict[str, Tuple[int, int]]]

#: Directories that hold internals rather than operator-facing artifacts.
_SKIP_DIR_NAMES = frozenset({
    ".agent_backups",
    "__pycache__",
    ".git",
    ".hg",
    ".svn",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".tox",
    "node_modules",
})

#: Sidecars and stores that a tool may touch during a run. They are real
#: writes, but listing ``youtube_channels.db-wal`` as an artifact would bury
#: the PDF or transcript the run actually produced.
_SKIP_FILE_SUFFIXES = frozenset({
    ".db", ".sqlite", ".sqlite3", ".duckdb", ".pyc", ".pyo", ".log",
})

#: Guard against a pathological tree; the real sandbox holds hundreds.
_MAX_SNAPSHOT_FILES = 20_000

#: The envelope is a chat payload, not a file browser. Beyond this the UI
#: says how many more there were.
MAX_REPORTED_FILES = 100


def _skip_file(name: str) -> bool:
    """True for files that are internal state rather than deliverables."""
    if name.startswith("."):
        return True
    if name.endswith(("-wal", "-shm")):
        return True
    return Path(name).suffix.lower() in _SKIP_FILE_SUFFIXES


def sandbox_root(user_id: str, project_id: str) -> Optional[Path]:
    """Resolve the caller's project sandbox, or ``None`` when unusable.

    Resolution is pure (no folder scaffolding), so the root may not exist yet:
    it is still returned, and the snapshot simply sees an empty tree. A
    malformed user/project is ``None`` — the agent will report it in its own
    envelope.
    """
    if not user_id or not project_id:
        return None
    from src.config import resolve_project_dir  # Digital_Humanities
    from .identity import AgentIdError, validate_user_id

    try:
        root = resolve_project_dir(
            validate_user_id(str(user_id)),
            validate_user_id(str(project_id)),
        ).resolve()
    except (AgentIdError, OSError, ValueError):
        return None
    return root


def snapshot_sandbox(user_id: str, project_id: str) -> Optional[Snapshot]:
    """Record the sandbox's files without reading their contents.

    Symlinks are skipped rather than followed, so the snapshot cannot wander
    outside the sandbox even if a tool planted a link.
    """
    root = sandbox_root(user_id, project_id)
    if root is None:
        return None

    files: Dict[str, Tuple[int, int]] = {}
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        current = Path(dirpath)
        dirnames[:] = [
            name for name in dirnames
            if name not in _SKIP_DIR_NAMES
            and not name.startswith(".")
            and not (current / name).is_symlink()
        ]
        for name in filenames:
            if _skip_file(name):
                continue
            target = current / name
            try:
                if target.is_symlink():
                    continue
                stat = target.stat()
            except OSError:
                continue
            files[target.relative_to(root).as_posix()] = (
                stat.st_mtime_ns, stat.st_size)
            if len(files) >= _MAX_SNAPSHOT_FILES:
                return root, files
    return root, files


def diff_sandbox(before: Optional[Snapshot],
                 after: Optional[Snapshot]) -> Tuple[List[dict], int]:
    """Return ``(reported rows, total changes)`` for a finished run.

    Newest first. Rows are capped at :data:`MAX_REPORTED_FILES`; ``total`` is
    the uncapped count so the caller can say "showing 100 of N".
    """
    if before is None or after is None:
        return [], 0

    root, old = before
    after_root, new = after
    if after_root != root:
        # A checkpoint can only resume its original workspace, so this is a
        # defensive branch rather than a real state. Compare what we can.
        old = {}

    changed: List[Tuple[int, str, int, bool]] = []
    for rel_path, (mtime_ns, size) in new.items():
        previous = old.get(rel_path)
        if previous == (mtime_ns, size):
            continue
        changed.append((mtime_ns, rel_path, size, previous is None))
    changed.sort(key=lambda item: item[0], reverse=True)

    rows: List[dict] = []
    for mtime_ns, rel_path, size, created in changed[:MAX_REPORTED_FILES]:
        target = after_root / rel_path
        rows.append({
            "path": str(target),
            "rel_path": rel_path,
            "name": target.name,
            "folder": str(target.parent),
            "size": size,
            "modified": datetime.fromtimestamp(
                mtime_ns / 1_000_000_000, tz=timezone.utc).isoformat(),
            "change": "created" if created else "updated",
        })
    return rows, len(changed)
