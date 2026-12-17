"""Per-user Verse safe: storage, quota, path containment and repositories.

The safe lives at ``data/users/<user>/<user>_Verse``. Authenticated users may
store any kind of file there; only structural containment is enforced so a
write cannot escape the safe. The active agents repository is a directory
inside the safe, persisted in the user's ``settings.json`` under
``agents_repository``.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .agent.identity import AgentIdError, validate_user_id
from .vault.agents import is_agent_workflow_note

DEFAULT_QUOTA_BYTES = 5 * 1024 ** 3
QUOTA_ENV = "TALOS_VERSE_SAFE_QUOTA_BYTES"

_SKIP_DIRS = frozenset({
    "node_modules", "__pycache__", "venv",
})
_SKIP_PREFIXES = (
    "EXPERIMENTS/Networks", "EXPERIMENTS/Logs", "EXPERIMENTS/Overviews",
)


class VerseSafeError(ValueError):
    """An invalid or unusable Verse safe path or repository."""


def safe_name(user_id: str) -> str:
    """Directory name of the user's safe: ``<user>_Verse``."""
    try:
        clean = validate_user_id(user_id)
    except AgentIdError as exc:
        raise VerseSafeError(str(exc)) from exc
    return f"{clean}_Verse"


def safe_dir(user_id: str) -> Path:
    """Absolute safe path for *user_id*; never creates anything."""
    from src.config import config  # Digital_Humanities

    try:
        clean = validate_user_id(user_id)
    except AgentIdError as exc:
        raise VerseSafeError(str(exc)) from exc
    return Path(config.project_root) / "data" / "users" / clean / f"{clean}_Verse"


def ensure_safe_dir(user_id: str) -> Path:
    """Create and return the user's safe directory."""
    path = safe_dir(user_id)
    path.mkdir(parents=True, exist_ok=True)
    return path


def quota_bytes() -> int:
    """Per-user quota in bytes (default 5 GiB, env-overridable)."""
    raw = os.environ.get(QUOTA_ENV, "").strip()
    if raw:
        try:
            value = int(raw)
        except ValueError:
            value = 0
        if value > 0:
            return value
    return DEFAULT_QUOTA_BYTES


def used_bytes(user_id: str) -> int:
    """Total size of regular files in the user's safe."""
    root = safe_dir(user_id)
    if not root.is_dir():
        return 0
    total = 0
    for path in root.rglob("*"):
        try:
            if path.is_symlink() or not path.is_file():
                continue
            total += path.stat().st_size
        except OSError:
            continue
    return total


def resolve_safe_path(
    user_id: str,
    rel_path: str,
    *,
    must_exist: bool = False,
) -> Tuple[Path, Path, str]:
    """Resolve *rel_path* inside the user's safe with structural containment.

    Returns ``(safe_root, target, relative_posix)``. Absolute paths, ``..``,
    NUL, backslashes and symlinked components are refused; filenames are not
    restricted.
    """
    root = safe_dir(user_id)
    raw = "" if rel_path is None else str(rel_path)
    if "\x00" in raw:
        raise VerseSafeError("Path contains a NUL byte.")
    if "\\" in raw:
        raise VerseSafeError("Path must use '/' separators.")
    if raw.startswith("/"):
        raise VerseSafeError("Path must be relative to the Verse safe.")
    parts = [part for part in raw.split("/") if part not in ("", ".")]
    if any(part == ".." for part in parts):
        raise VerseSafeError("Path must not contain '..'.")
    root_resolved = root.resolve()
    current = root
    for part in parts:
        current = current / part
        if current.is_symlink():
            raise VerseSafeError("Path must not traverse a symlink.")
    try:
        resolved = current.resolve()
    except OSError as exc:
        raise VerseSafeError(f"Path cannot be resolved: {exc}") from exc
    if resolved != root_resolved and root_resolved not in resolved.parents:
        raise VerseSafeError("Path escapes the Verse safe.")
    relative = "/".join(parts)
    if must_exist and not current.exists():
        raise VerseSafeError(f"Path not found in the Verse safe: {relative}")
    return root, current, relative


def _settings_path(user_id: str) -> Path:
    from src.auth_keys import get_user_settings_path  # Digital_Humanities

    return Path(get_user_settings_path(user_id))


def _read_settings(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _write_settings(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=".settings-")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(data, handle, indent=2)
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def get_active_repository(user_id: str) -> Optional[str]:
    """Return the saved safe-relative agents repository, or ``None``."""
    try:
        path = _settings_path(user_id)
    except (AgentIdError, OSError, ValueError):
        return None
    data = _read_settings(path)
    raw = data.get("agents_repository")
    if not isinstance(raw, str) or not raw.strip():
        return None
    return raw.strip()


def set_active_repository(
    user_id: str, repository: Optional[str],
) -> Optional[str]:
    """Validate and persist the active repository inside the safe.

    ``None`` or an empty string clears the setting. Returns the saved
    safe-relative path or ``None``.
    """
    path = _settings_path(user_id)
    data = _read_settings(path)
    raw = "" if repository is None else str(repository).strip()
    if not raw:
        data.pop("agents_repository", None)
        _write_settings(path, data)
        return None
    _root, target, relative = resolve_safe_path(
        user_id, raw, must_exist=True)
    if not target.is_dir():
        raise VerseSafeError(f"Repository is not a directory: {relative}")
    data["agents_repository"] = relative
    _write_settings(path, data)
    return relative


def _walk_persona_notes(root: Path) -> List[Path]:
    """Persona notes under *root*, skipping hidden/generated directories."""
    found: List[Path] = []
    for current, dirs, files in os.walk(root):
        current_path = Path(current)
        rel_dir = current_path.relative_to(root)
        rel_posix = "" if rel_dir.as_posix() == "." else rel_dir.as_posix()
        kept = []
        for name in sorted(dirs):
            if name.startswith(".") or name in _SKIP_DIRS:
                continue
            child = f"{rel_posix}/{name}" if rel_posix else name
            if any(child == prefix or child.startswith(prefix + "/")
                   for prefix in _SKIP_PREFIXES):
                continue
            kept.append(name)
        dirs[:] = kept
        for entry in sorted(files):
            if not entry.lower().endswith(".md"):
                continue
            path = current_path / entry
            if path.is_symlink():
                continue
            if is_agent_workflow_note(path):
                found.append(path)
    return found


def discover_repositories(user_id: str) -> List[Dict[str, Any]]:
    """Repository candidates inside the safe for Screen 1 / pickers."""
    root = safe_dir(user_id)
    if not root.is_dir():
        return []
    counts: Dict[str, int] = {}
    for note in _walk_persona_notes(root):
        try:
            rel = note.relative_to(root)
        except ValueError:
            continue
        if len(rel.parts) < 2:
            continue
        top = rel.parts[0]
        counts[top] = counts.get(top, 0) + 1
    active = get_active_repository(user_id)
    rows: Dict[str, Dict[str, Any]] = {}
    for path, count in counts.items():
        rows[path] = {
            "path": path,
            "label": path,
            "persona_count": count,
            "is_active": path == active,
        }
    if active and active not in rows:
        try:
            _root, target, relative = resolve_safe_path(user_id, active)
            if target.is_dir():
                subtree = _walk_persona_notes(target)
                rows[relative] = {
                    "path": relative,
                    "label": relative,
                    "persona_count": len(subtree),
                    "is_active": True,
                }
        except VerseSafeError:
            pass
    return sorted(rows.values(),
                  key=lambda row: (-row["persona_count"], row["path"]))
