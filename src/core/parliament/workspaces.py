"""Researcher workspaces over one shared, pre-indexed baseline.

A visiting researcher should not copy the corpus, nor write into the same
project directory as the next visitor.  The layout used here separates the
two concerns:

* ``data/projects/gender_immigration_shared`` — the pre-indexed baseline.
  It is produced once by ``scripts/prepare_topic_workspace.py`` and treated
  as read-only afterwards.  Its persona chunks live in the owner's agent
  library (``data/users/<user>/agents/<agent_id>/rag/qdrant``), which is
  what ``search_persona_memory`` reads.
* ``data/projects/session_<slug>`` — one folder per researcher session.
  Raw downloads, persona cards, notes and experiment outputs for that
  session land here; the manifest records the baseline path and the shared
  agent library so a client can show where reads come from.

The helper deliberately accepts an explicit ``user_id`` because a bare
``data/projects/...`` path carries no owner component.  It resolves the
single existing agent library when no user is given, mirroring
``europarl_ingest.resolve_user_id``.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from ..agent.identity import validate_user_id

WORKSPACE_SCHEMA = "talos-research-workspace/v1"
DEFAULT_SHARED_BASELINE = "gender_immigration_shared"

_SAFE_NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}\Z")
_SLUG_SEPARATORS = re.compile(r"[^a-z0-9]+")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(
        timespec="seconds").replace("+00:00", "Z")


def _project_root(root: Path | str | None = None) -> Path:
    if root is not None:
        return Path(root).expanduser().resolve()
    configured = (os.environ.get("TALOS_PROJECT_ROOT")
                  or os.environ.get("TALOS_OPERATOR_ROOT"))
    if configured and configured.strip():
        return Path(configured).expanduser().resolve()
    return Path(__file__).resolve().parents[3]


def workspaces_root(root: Path | str | None = None) -> Path:
    """Where researcher project folders live (``data/projects`` by default)."""
    configured = os.environ.get("TALOS_RESEARCH_WORKSPACES_ROOT", "").strip()
    if configured:
        return Path(configured).expanduser().resolve()
    return _project_root(root) / "data" / "projects"


def workspace_slug(workspace_name: str) -> str:
    """A filesystem-safe ``session_<slug>`` name from a human label."""
    text = unicodedata.normalize("NFKD", str(workspace_name or ""))
    text = text.encode("ascii", "ignore").decode("ascii").casefold()
    slug = _SLUG_SEPARATORS.sub("-", text).strip("-")
    if not slug:
        raise ValueError("workspace_name must contain letters or digits")
    if not slug.startswith("session_"):
        slug = f"session_{slug}"
    return slug[:80].rstrip("-") or "session_researcher"


def safe_workspace_name(workspace_name: str) -> str:
    """Validate a baseline/workspace folder name (no path separators)."""
    text = str(workspace_name or "").strip()
    if not _SAFE_NAME_RE.fullmatch(text):
        raise ValueError(
            "workspace_name must be 1-128 letters, digits, '.', '_' or '-'")
    return text


def _resolve_user(user_id: str,
                  root: Path | str | None = None) -> str:
    if str(user_id or "").strip():
        return validate_user_id(user_id)
    for variable in ("TALOS_EP_USER", "TALOS_OPERATOR_USER"):
        candidate = os.environ.get(variable, "").strip()
        if candidate:
            return validate_user_id(candidate)
    users = _project_root(root) / "data" / "users"
    if users.is_dir():
        candidates = [
            path.name for path in users.iterdir()
            if path.is_dir() and (path / "agents").is_dir()
            and not path.name.startswith(".")
        ]
        if len(candidates) == 1:
            return validate_user_id(candidates[0])
    raise ValueError(
        "could not infer user_id for the workspace; pass user_id or set "
        "TALOS_EP_USER")


def agent_library_dir(user_id: str,
                      root: Path | str | None = None) -> Path:
    """The shared agent library the baseline stores live under."""
    return (_project_root(root) / "data" / "users"
            / validate_user_id(user_id) / "agents")


def shared_baseline_dir(name: str = DEFAULT_SHARED_BASELINE,
                        root: Path | str | None = None) -> Path:
    """The baseline project folder, never created here."""
    return workspaces_root(root) / safe_workspace_name(name)


def _write_json_atomic(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp",
        text=True)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2,
                      default=str)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise


def _read_manifest(path: Path) -> Dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _workspace_layout(project_dir: Path) -> None:
    for relative in ("raw/europarl", "personas", "rag/stances", "notes"):
        (project_dir / relative).mkdir(parents=True, exist_ok=True)


def create_or_select_researcher_workspace(
    workspace_name: str,
    *,
    user_id: str = "",
    root: Path | str | None = None,
    shared_baseline: str = DEFAULT_SHARED_BASELINE,
    create: bool = True,
) -> Dict[str, Any]:
    """Create or reuse ``data/projects/session_<slug>`` for one researcher.

    Returns the manifest (also written to ``workspace.json`` when *create* is
    true).  Re-running with the same name is safe: the folder is reused, the
    creation timestamp preserved and only ``updated_at`` moves.  The shared
    baseline is referenced, never copied, and marked read-only for clients.
    """
    slug = workspace_slug(workspace_name)
    user = _resolve_user(user_id, root)
    project_dir = workspaces_root(root) / slug
    baseline = shared_baseline_dir(shared_baseline, root)
    manifest_path = project_dir / "workspace.json"
    previous = _read_manifest(manifest_path) if manifest_path.is_file() else {}
    existed = manifest_path.is_file()

    if create:
        _workspace_layout(project_dir)

    now = _now()
    manifest: Dict[str, Any] = {
        "schema": WORKSPACE_SCHEMA,
        "kind": "researcher-session",
        "name": str(workspace_name),
        "slug": slug,
        "user_id": user,
        "project_dir": str(project_dir),
        "agent_library": str(agent_library_dir(user, root)),
        "shared_baseline": str(baseline),
        "shared_baseline_exists": baseline.is_dir(),
        "baseline_read_only": True,
        "created_at": previous.get("created_at") or now,
        "updated_at": now,
        "routing": {
            "studio_port": 7860,
            "rag_search": "/api/rag/search",
            "mcp_tool": "search_persona_memory",
        },
    }
    if previous:
        # Keep caller-added keys (notes, session metadata) across re-entry.
        manifest = {**previous, **manifest}
    if create:
        _write_json_atomic(manifest_path, manifest)
    manifest["created"] = not existed
    return manifest


def create_shared_baseline(
    name: str = DEFAULT_SHARED_BASELINE,
    *,
    user_id: str = "",
    root: Path | str | None = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Create/update the read-only baseline manifest for a topic session."""
    baseline_name = safe_workspace_name(name)
    user = _resolve_user(user_id, root)
    project_dir = workspaces_root(root) / baseline_name
    manifest_path = project_dir / "workspace.json"
    previous = _read_manifest(manifest_path) if manifest_path.is_file() else {}
    for relative in ("raw/europarl", "personas", "rag/stances", "notes"):
        (project_dir / relative).mkdir(parents=True, exist_ok=True)
    now = _now()
    manifest: Dict[str, Any] = {
        "schema": WORKSPACE_SCHEMA,
        "kind": "shared-baseline",
        "name": baseline_name,
        "slug": baseline_name,
        "user_id": user,
        "project_dir": str(project_dir),
        "agent_library": str(agent_library_dir(user, root)),
        "read_only": True,
        "created_at": previous.get("created_at") or now,
        "updated_at": now,
        **(metadata or {}),
    }
    _write_json_atomic(manifest_path, manifest)
    return manifest
