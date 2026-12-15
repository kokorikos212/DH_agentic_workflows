"""
File ingestion handler — safely saves uploaded documents into a user's project
directory, maintains a lightweight project manifest, and creates collision-safe
batch workspaces for multi-file pipeline runs.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

from src.config import resolve_project_dir

SUPPORTED_EXTENSIONS = {".txt", ".md", ".ttl", ".json", ".pdf", ".csv", ".rdf", ".xml"}


def save_uploaded_files(
    uploaded_files: List[Any], user_id: str, project_id: str
) -> Dict[str, Any]:
    """Copy uploaded files into ``data/users/{uid}/{pid}/documents/``.

    Parameters
    ----------
    uploaded_files:
        List of file-like objects with a ``.name`` attribute (e.g. Gradio
        ``gr.File`` return values, or ``pathlib.Path`` instances).
    user_id:
        User identifier (e.g. ``"alice"``).
    project_id:
        Project identifier (e.g. ``"debate_analysis"``).

    Returns
    -------
    A dict with ``status``, ``saved_files``, ``total_files``, and
    ``project_dir``.
    """
    project_dir = resolve_project_dir(user_id, project_id)
    doc_dir = project_dir / "documents"
    # [VENDORED PATCH] resolve_project_dir is pure; create the destination on
    # demand instead of relying on a pre-scaffolded skeleton.
    doc_dir.mkdir(parents=True, exist_ok=True)
    saved_files: List[str] = []

    for file_obj in uploaded_files:
        # Gradio File returns a temp path string; Path objects pass through
        if isinstance(file_obj, (str, Path)):
            source = Path(file_obj)
            fname = source.name
        else:
            # File-like with .name attribute
            fname = Path(file_obj.name).name
            source = Path(file_obj.name)

        if source.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue

        target = doc_dir / fname
        shutil.copy(str(source), str(target))
        saved_files.append(fname)

    # Update project manifest
    manifest_path = project_dir / "manifest.json"
    manifest: Dict[str, Any] = {}
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            manifest = {}

    manifest.setdefault("documents", [])
    for fname in saved_files:
        if fname not in manifest["documents"]:
            manifest["documents"].append(fname)
    manifest["last_updated"] = datetime.now(timezone.utc).isoformat()

    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return {
        "status": "success",
        "saved_files": saved_files,
        "total_files": len(saved_files),
        "project_dir": str(project_dir),
    }


def save_transcribed_document(
    user_id: str, project_id: str, filename: str, content: str
) -> str:
    """Persist transcribed OCR text as a ``.md`` file inside the project documents dir.

    Returns a status message.
    """
    if not user_id or not project_id or not content.strip():
        return "Error: Invalid user, project, or empty content."

    proj_dir = resolve_project_dir(user_id, project_id)
    doc_dir = proj_dir / "documents"
    doc_dir.mkdir(parents=True, exist_ok=True)

    clean_name = Path(filename).stem + "_transcript.md"
    target = doc_dir / clean_name
    target.write_text(content, encoding="utf-8")

    return f"Successfully saved transcript to /documents/{clean_name}"


# ── Batch Workspace Builder ─────────────────────────────────────────────────


def create_batch_workspace(
    user_id: str,
    project_id: str,
    batch_prefix: str = "BATCH",
) -> Tuple[str, Path]:
    """Create a collision-safe batch workspace under the user's project.

    Generates a unique batch ID from the current UTC timestamp and a 4-byte
    hex hash (e.g. ``BATCH_20260812_8F3A``), then scaffolds the following
    directory tree::

        data/users/{uid}/projects/{pid}/batches/{batch_id}/
        ├── raw_transcripts/
        ├── rdf/
        ├── graphs/
        ├── notes/
        ├── stats/
        └── manifest.json

    Parameters
    ----------
    user_id:
        User identifier (e.g. ``"alice"``).
    project_id:
        Project identifier (e.g. ``"debate_analysis"``).
    batch_prefix:
        Prefix for the batch directory name (default ``"BATCH"``).

    Returns
    -------
    tuple[str, Path]
        ``(batch_id, batch_dir)`` — the generated batch ID and the resolved
        :class:`pathlib.Path` to the batch root directory.

    Examples
    --------
    >>> bid, bdir = create_batch_workspace("testuser", "testproj")
    >>> bid.startswith("BATCH_")
    True
    >>> bdir.name == bid
    True
    >>> (bdir / "manifest.json").exists()
    True
    """
    # Collision-safe ID: UTC timestamp + 4-char hex hash
    now = datetime.now(timezone.utc)
    ts = now.strftime("%Y%m%d")
    # 2-byte random hash → 4 hex chars
    rand_hash = hashlib.sha256(os.urandom(16)).hexdigest()[:4].upper()
    batch_id = f"{batch_prefix}_{ts}_{rand_hash}"

    # Resolve project sandbox
    proj_dir = resolve_project_dir(user_id, project_id)
    batch_dir = proj_dir / "batches" / batch_id

    # Scaffold subdirectories
    for sub in ("raw_transcripts", "rdf", "graphs", "notes", "stats"):
        (batch_dir / sub).mkdir(parents=True, exist_ok=True)

    # Write manifest.json
    manifest = {
        "batch_id": batch_id,
        "created_at": now.isoformat(),
        "total_inputs": 0,
        "status": "INITIALIZED",
        "completed_files": [],
        "failed_files": [],
        "outputs": {},
    }
    (batch_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )

    return batch_id, batch_dir
