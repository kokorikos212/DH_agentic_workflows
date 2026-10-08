"""Newest-artifact lookups inside a project sandbox.

Two callers need the same thing: the graph builder, recovering a TTL the
pipeline's writer tool persisted instead of returning, and the agent tools,
falling back to the last transcript when the client posts no corpus. Both
want "the most recently written file matching a glob, read through the sandbox
guard".

This module sits outside ``ingestion`` and ``discourse_graph`` on purpose:
``ingestion.service`` already imports ``discourse_graph``, so a helper shared
by both has to live below them to keep the import graph acyclic.
"""

from __future__ import annotations

import logging
from typing import Optional, Tuple

logger = logging.getLogger("talos.core.sandbox_files")


def newest_sandbox_file(user_id: str, project_id: str,
                        pattern: str) -> Optional[Tuple[str, str]]:
    """The newest file matching ``pattern`` in the project sandbox.

    ``pattern`` is a glob relative to the project root (``"*.ttl"``,
    ``"documents/*.md"``); selection is by ``st_mtime`` descending, matching
    the "last artifact written" the pipeline produces. Returns
    ``(rel_path, text)`` or ``None`` when nothing matches or every candidate
    is unreadable — the read goes through
    :func:`~talos_src.core.ingestion.service.read_sandbox_file`, so the
    sandbox guard and the size cap apply here too. A newest candidate that is
    refused (oversized, unreadable) falls through to the next one rather than
    failing the whole lookup.
    """
    from src.config import resolve_project_dir  # Digital_Humanities

    if not user_id or not project_id or not pattern:
        return None
    from .ingestion.service import read_sandbox_file

    try:
        project = resolve_project_dir(user_id, project_id).resolve()
        candidates = sorted(
            (path for path in project.rglob(pattern) if path.is_file()),
            key=lambda path: path.stat().st_mtime, reverse=True,
        )
    except Exception as exc:  # sandbox scan must never take the caller down
        logger.warning("[sandbox] scan for %r failed (user=%s project=%s): %s",
                       pattern, user_id, project_id, exc)
        return None
    for candidate in candidates:
        rel_path = candidate.relative_to(project).as_posix()
        read = read_sandbox_file(user_id, project_id, rel_path)
        if read.get("ok"):
            return read["rel_path"], read["content"]
        logger.warning("[sandbox] newest %r skipped (%s): %s",
                       pattern, rel_path, read.get("error"))
    return None
