"""A sandbox-scoped ``write_file`` for the Studio agent.

The vendored Digital_Humanities writer is anchored to the engine's shared
``output/`` directory. That is right for a standalone pipeline, but a Studio
run belongs to one user's project: a report written to the shared folder is
invisible to the Files created list and lies outside the sandbox, so reveal
must refuse it. This keeps the engine tool's contract — Markdown only, the
same success string the model already knows — while anchoring the write to
the caller's project sandbox.
"""

from __future__ import annotations

from typing import Callable

from ..ingestion.service import SandboxPathError, resolve_sandbox_path


def build_write_file(user_id: str, project_id: str) -> Callable[..., str]:
    """Return a ``write_file(filename, content)`` bound to one sandbox.

    ``filename`` may name a subdirectory (``notes/report.md``) but is resolved
    through :func:`resolve_sandbox_path`, so absolute paths, ``..`` segments
    and symlinks out of the project are refused before anything is created.
    """

    def write_file(filename: str, content: str) -> str:
        name = str(filename or "").strip()
        if not name.lower().endswith(".md"):
            return "Tool Error: Constraint: Only .md files are permitted."
        try:
            _root, target = resolve_sandbox_path(user_id, project_id, name)
        except SandboxPathError as exc:
            return f"Tool Error: {exc}"
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(str(content), encoding="utf-8")
        except OSError as exc:
            return f"Tool Error: {exc}"
        return f"Successfully saved to {target}"

    return write_file
