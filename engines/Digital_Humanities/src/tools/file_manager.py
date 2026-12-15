"""
Linux-like file manager — directory listing, safe deletion, batch workspace
management, and zip packaging within the project sandbox.
"""

from __future__ import annotations

import json
import shutil
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

from src.config import resolve_project_dir


def list_project_directory(
    user_id: str, project_id: str, rel_path: str = ""
) -> pd.DataFrame:
    """List files and folders inside the project sandbox as a DataFrame.

    Columns: ``Name``, ``Type``, ``Size``, ``Relative Path``.
    """
    empty = pd.DataFrame(columns=["Name", "Type", "Size", "Relative Path"])
    if not user_id or not project_id:
        return empty

    # [VENDORED PATCH] resolve_project_dir no longer creates the sandbox, and
    # a missing directory must list as empty rather than falling back to the
    # project root (which hid a missing documents/ folder behind root files).
    project_root = resolve_project_dir(user_id, project_id).resolve()
    if not project_root.is_dir():
        return empty
    target_dir = (project_root / rel_path).resolve() if rel_path else project_root

    if not target_dir.is_relative_to(project_root):
        target_dir = project_root
    if not target_dir.is_dir():
        return empty

    items = []
    for entry in sorted(target_dir.iterdir(), key=lambda e: (not e.is_dir(), e.name.lower())):
        rel = str(entry.relative_to(project_root))
        is_dir = entry.is_dir()
        try:
            size = "<DIR>" if is_dir else f"{entry.stat().st_size:,} B"
        except OSError:
            size = "—"
        items.append({
            "Name": entry.name,
            "Type": "Folder" if is_dir else (entry.suffix or "File"),
            "Size": size,
            "Relative Path": rel,
        })

    if not items:
        return pd.DataFrame(columns=["Name", "Type", "Size", "Relative Path"])
    return pd.DataFrame(items)


def delete_project_item(user_id: str, project_id: str, rel_path: str) -> str:
    """Safely delete a file or directory within the project sandbox."""
    if not user_id or not project_id or not rel_path.strip():
        return "Error: Invalid target path."

    project_root = resolve_project_dir(user_id, project_id).resolve()
    target = (project_root / rel_path).resolve()

    if not str(target).startswith(str(project_root)) or target == project_root:
        return "Error: Cannot delete outside project sandbox."

    if not target.exists():
        return f"Error: '{rel_path}' does not exist."

    try:
        if target.is_dir():
            shutil.rmtree(target)
        else:
            target.unlink()
        return f"✅ Deleted '{rel_path}'."
    except Exception as exc:
        return f"Delete failed: {exc}"


def prepare_download(user_id: str, project_id: str, rel_path: str) -> str:
    """Prepare a file or folder for download.

    - Single file → returns its absolute path directly.
    - Folder → creates a temporary ``.zip`` inside the project sandbox and
      returns the zip path.

    Returns an error string starting with ``"Error:"`` on failure.
    """
    if not user_id or not project_id or not rel_path.strip():
        return "Error: No path specified."

    project_root = resolve_project_dir(user_id, project_id).resolve()
    target = (project_root / rel_path).resolve()

    if not str(target).startswith(str(project_root)):
        return "Error: Path outside project sandbox."
    if not target.exists():
        return f"Error: '{rel_path}' does not exist."

    # Single file — return directly
    if target.is_file():
        return str(target)

    # Folder — create zip
    import tempfile

    tmp_dir = project_root / ".tmp"
    # [VENDORED PATCH] pure resolve_project_dir: create the sandbox on demand.
    tmp_dir.mkdir(parents=True, exist_ok=True)
    zip_path = tmp_dir / f"{target.name}.zip"

    try:
        with zipfile.ZipFile(str(zip_path), "w", zipfile.ZIP_DEFLATED) as zf:
            for f in target.rglob("*"):
                if f.is_file():
                    zf.write(f, f.relative_to(target))
        return str(zip_path)
    except Exception as exc:
        return f"Error: ZIP creation failed: {exc}"


# ── Batch Workspace Management ──────────────────────────────────────────────


def _batch_root(user_id: str, project_id: str) -> Path:
    """Return the resolved batches directory for a project."""
    return resolve_project_dir(user_id, project_id).resolve() / "batches"


def _resolve_batch_dir(user_id: str, project_id: str, batch_id: str) -> Path:
    """Resolve and sandbox-validate a batch directory path."""
    from src.analytics.health_diagnostics import InvalidParameterError

    base = _batch_root(user_id, project_id)
    target = (base / batch_id).resolve()

    # Path-traversal guard
    if not str(target).startswith(str(base)):
        raise InvalidParameterError(
            f"Batch ID {batch_id!r} escapes the project sandbox."
        )

    return target


def get_batch_manifest(
    user_id: str, project_id: str, batch_id: str
) -> Dict[str, Any]:
    """Read and return the ``manifest.json`` for a batch workspace.

    Parameters
    ----------
    user_id:
        User identifier.
    project_id:
        Project identifier.
    batch_id:
        Batch directory name (e.g. ``"BATCH_20260812_8F3A"``).

    Returns
    -------
    dict
        The manifest contents, or an error dict with key ``"error"``.

    Examples
    --------
    >>> from src.ingestion import create_batch_workspace
    >>> bid, _ = create_batch_workspace("testuser", "testproj")
    >>> m = get_batch_manifest("testuser", "testproj", bid)
    >>> m["batch_id"] == bid
    True
    """
    batch_dir = _resolve_batch_dir(user_id, project_id, batch_id)
    manifest_path = batch_dir / "manifest.json"

    if not manifest_path.exists():
        return {"error": f"Batch {batch_id!r} not found."}

    try:
        return json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {"error": f"Corrupt manifest.json in batch {batch_id!r}."}


def list_project_batches(
    user_id: str, project_id: str
) -> List[Dict[str, Any]]:
    """Enumerate all batch directories with creation dates and status.

    Parameters
    ----------
    user_id:
        User identifier.
    project_id:
        Project identifier.

    Returns
    -------
    list[dict]
        Each dict has keys ``batch_id``, ``created_at``, ``status``, and
        ``path``.  Sorted by *created_at* descending (newest first).

    Examples
    --------
    >>> batches = list_project_batches("testuser", "testproj")
    >>> isinstance(batches, list)
    True
    """
    base = _batch_root(user_id, project_id)
    if not base.exists():
        return []

    results: List[Dict[str, Any]] = []
    for entry in sorted(base.iterdir(), reverse=True):
        if not entry.is_dir():
            continue
        manifest_path = entry / "manifest.json"
        created_at = ""
        status = "UNKNOWN"
        if manifest_path.exists():
            try:
                m = json.loads(manifest_path.read_text(encoding="utf-8"))
                created_at = m.get("created_at", "")
                status = m.get("status", "UNKNOWN")
            except json.JSONDecodeError:
                pass
        results.append({
            "batch_id": entry.name,
            "created_at": created_at,
            "status": status,
            "path": str(entry),
        })

    return results


def package_batch_zip(
    user_id: str, project_id: str, batch_id: str
) -> Path:
    """Compress an entire batch directory into a downloadable ``.zip`` archive.

    Parameters
    ----------
    user_id:
        User identifier.
    project_id:
        Project identifier.
    batch_id:
        Batch directory name.

    Returns
    -------
    Path
        Absolute path to the created ``.zip`` file.

    Raises
    ------
    InvalidParameterError
        If the batch does not exist or the path escapes the sandbox.

    Examples
    --------
    >>> from src.ingestion import create_batch_workspace
    >>> bid, _ = create_batch_workspace("testuser", "testproj")
    >>> zip_path = package_batch_zip("testuser", "testproj", bid)
    >>> zip_path.suffix == ".zip"
    True
    """
    batch_dir = _resolve_batch_dir(user_id, project_id, batch_id)

    if not batch_dir.exists():
        from src.analytics.health_diagnostics import InvalidParameterError
        raise InvalidParameterError(f"Batch {batch_id!r} does not exist.")

    proj_dir = resolve_project_dir(user_id, project_id).resolve()
    tmp_dir = proj_dir / ".tmp"
    tmp_dir.mkdir(exist_ok=True)
    zip_path = tmp_dir / f"{batch_id}.zip"

    with zipfile.ZipFile(str(zip_path), "w", zipfile.ZIP_DEFLATED) as zf:
        for f in batch_dir.rglob("*"):
            if f.is_file():
                zf.write(f, f.relative_to(batch_dir))

    return zip_path


def delete_batch(
    user_id: str, project_id: str, batch_id: str
) -> bool:
    """Safely remove a batch directory with path-traversal guards.

    Parameters
    ----------
    user_id:
        User identifier.
    project_id:
        Project identifier.
    batch_id:
        Batch directory name.

    Returns
    -------
    bool
        ``True`` if the batch was successfully deleted.

    Raises
    ------
    InvalidParameterError
        If *batch_id* contains directory-traversal sequences (e.g. ``../``)
        or the resolved path escapes the project sandbox.

    Examples
    --------
    >>> from src.ingestion import create_batch_workspace
    >>> bid, _ = create_batch_workspace("testuser", "testproj")
    >>> delete_batch("testuser", "testproj", bid)
    True
    """
    from src.analytics.health_diagnostics import InvalidParameterError

    # Explicitly reject traversal sequences before any filesystem access
    if ".." in batch_id or "/" in batch_id or "\\" in batch_id:
        raise InvalidParameterError(
            f"Batch ID {batch_id!r} contains illegal path characters."
        )

    batch_dir = _resolve_batch_dir(user_id, project_id, batch_id)

    if not batch_dir.exists():
        return False

    # Double-check the resolved path is within the project sandbox
    proj_dir = resolve_project_dir(user_id, project_id).resolve()
    if not str(batch_dir).startswith(str(proj_dir)):
        raise InvalidParameterError(
            f"Resolved batch path {batch_dir} escapes the project sandbox."
        )

    shutil.rmtree(batch_dir)
    return True
