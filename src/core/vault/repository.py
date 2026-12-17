"""Resolve the configured Verse root for a user/project.

The active agents repository lives in the user's Verse safe and is configured
from Screen 1. When none is configured, resolution falls back to the legacy
project vault ``<project>/Verse/02.research_vault``. Explicit request folders
either name a safe folder (``verse:<relative>``) or a project-relative
sandbox path.
"""

from __future__ import annotations

from pathlib import Path

from ..verse_safe import (
    VerseSafeError,
    get_active_repository,
    resolve_safe_path,
)


class VerseRepositoryError(ValueError):
    """A configured or requested Verse repository is missing or unusable."""


def resolve_verse_root(
    user_id: str, project_id: str, folder: str = "",
) -> Path:
    """Return the resolved Verse root for *user_id* / *project_id*."""
    raw = str(folder or "").strip()
    if raw.startswith("verse:"):
        relative_in = raw[len("verse:"):].strip()
        if not relative_in:
            raise VerseRepositoryError("Verse repository path is required.")
        try:
            _root, target, relative = resolve_safe_path(
                user_id, relative_in)
        except VerseSafeError as exc:
            raise VerseRepositoryError(str(exc)) from exc
        if not target.is_dir():
            raise VerseRepositoryError(
                f"Verse repository '{relative}' was not found in the Verse "
                "safe. Configure it in Screen 1.")
        return target
    if raw:
        from ..ingestion.service import resolve_sandbox_path

        _root, target = resolve_sandbox_path(user_id, project_id, raw)
        return target

    active = get_active_repository(user_id)
    if active:
        try:
            _root, target, relative = resolve_safe_path(user_id, active)
        except VerseSafeError as exc:
            raise VerseRepositoryError(
                f"Active Verse repository '{active}' is unavailable: {exc}"
            ) from exc
        if not target.is_dir():
            raise VerseRepositoryError(
                f"Active Verse repository '{relative}' was not found in the "
                "Verse safe. Choose another in Screen 1.")
        return target

    from src.config import resolve_project_dir  # Digital_Humanities

    return resolve_project_dir(user_id, project_id) / "Verse" / "02.research_vault"


def resolve_reports_base(
    user_id: str, project_id: str,
) -> tuple[Path, Path]:
    """Return ``(relative_base, reports_root)`` for branching reports.

    When an active safe repository is configured, reports live under
    ``<verse>/EXPERIMENTS/branching`` and paths are relative to the verse
    root. Without one, the legacy project-root ``EXPERIMENTS/branching``
    layout is preserved.
    """
    if get_active_repository(user_id):
        base = resolve_verse_root(user_id, project_id)
    else:
        from src.config import resolve_project_dir  # Digital_Humanities

        base = resolve_project_dir(user_id, project_id).resolve()
    return base, base / "EXPERIMENTS" / "branching"
