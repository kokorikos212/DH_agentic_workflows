"""Persist a reviewed Turtle graph into the user's sandbox ``graphs/`` folder.

The Studio's canvas is the review surface: a graph that only exists in the
browser is lost on reload, and the export button hands it to the user's
downloads folder rather than to Talos. This module is the third path —
``data/users/<user_id>/graphs/`` — where later sessions, the sandbox listing
and the agent tools can find the document again.

The user id is validated as a single path segment and the target is resolved
through the same containment rule as sandbox reads, so the endpoint cannot be
used to write outside the users root.
"""

from __future__ import annotations

import logging
import re
import time
from pathlib import Path, PurePosixPath
from typing import Any, Dict

from ..system_open import open_folder

logger = logging.getLogger("talos.core.discourse_graph.storage")

#: One directory name: no separators, no traversal, no leading punctuation.
_SAFE_USER_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")

#: Characters a project name may keep inside a filename.
_UNSAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")

#: The same ceiling the sandbox reader applies: a graph is text, not media.
_MAX_GRAPH_BYTES = 5 * 1024 * 1024


def _graph_filename(project_id: str, stamp: str) -> str:
    """``<project>_graph_<timestamp>.ttl``; the project survives sanitizing."""
    project = _UNSAFE_FILENAME_RE.sub("_", (project_id or "").strip()).strip("._-")
    stem = f"{project}_graph" if project else "graph"
    return f"{stem}_{stamp}.ttl"


def _unique_target(graphs_dir: Path, filename: str) -> Path:
    """Avoid clobbering an earlier save made within the same second."""
    target = graphs_dir / filename
    if not target.exists():
        return target
    stem, suffix = target.stem, target.suffix
    for index in range(1, 1000):
        candidate = graphs_dir / f"{stem}_{index}{suffix}"
        if not candidate.exists():
            return candidate
    return graphs_dir / f"{stem}_{time.time_ns()}{suffix}"


def save_user_graph(user_id: str, project_id: str, ttl: str) -> Dict[str, Any]:
    """Write ``ttl`` to ``data/users/<user_id>/graphs/``.

    Returns ``{"ok": True, "rel_path": "graphs/<file>.ttl", "bytes": n}`` or
    ``{"ok": False, "error": str}``. The user folder must already exist —
    saving never conjures an account directory for an unknown reader.
    """
    from src.auth import USERS_DIR  # Digital_Humanities

    user_id = (user_id or "").strip()
    if not user_id or not _SAFE_USER_RE.match(user_id) or ".." in user_id:
        return {"ok": False, "error": "A valid user_id is required."}
    if not isinstance(ttl, str) or not ttl.strip():
        return {"ok": False, "error": "The canvas holds no Turtle to save."}

    payload = ttl.encode("utf-8")
    if len(payload) > _MAX_GRAPH_BYTES:
        return {"ok": False, "error": f"Graph is too large to save ({len(payload):,} B)."}

    users_root = USERS_DIR.resolve()
    user_dir = (USERS_DIR / user_id).resolve()
    if not user_dir.is_relative_to(users_root) or not user_dir.is_dir():
        return {"ok": False, "error": f"Unknown user folder: {user_id}"}

    graphs_dir = user_dir / "graphs"
    try:
        graphs_dir.mkdir(parents=True, exist_ok=True)
        target = _unique_target(
            graphs_dir,
            _graph_filename(project_id, time.strftime("%Y%m%d_%H%M%S")),
        )
        target.write_text(ttl, encoding="utf-8")
    except OSError as exc:
        logger.warning("[graph-save] could not write for user=%s: %s", user_id, exc)
        return {"ok": False, "error": f"Could not save the graph: {exc}"}

    rel_path = target.relative_to(user_dir).as_posix()
    logger.info("[graph-save] user=%s project=%s → %s (%d B)",
                user_id, project_id, rel_path, len(payload))
    return {"ok": True, "rel_path": rel_path, "bytes": len(payload)}


def reveal_user_graph(user_id: str, rel_path: str) -> Dict[str, Any]:
    """Show a saved graph's folder in the machine's file manager.

    The Save button writes the file server-side, so the browser cannot point
    at the result. This resolves the same path :func:`save_user_graph` wrote,
    refuses anything that is not a direct child of that user's ``graphs/``,
    and asks the host to open the folder. Returns ``{"ok": True}`` or
    ``{"ok": False, "error": str}``; a failure here never undoes the save.
    """
    from src.auth import USERS_DIR  # Digital_Humanities

    user_id = (user_id or "").strip()
    if not user_id or not _SAFE_USER_RE.match(user_id) or ".." in user_id:
        return {"ok": False, "error": "A valid user_id is required."}

    graph_path = (rel_path or "").strip()
    parts = PurePosixPath(graph_path).parts
    if len(parts) != 2 or parts[0] != "graphs":
        return {"ok": False,
                "error": "Only a file directly inside graphs/ can be revealed."}

    users_root = USERS_DIR.resolve()
    user_dir = (USERS_DIR / user_id).resolve()
    target = (user_dir / graph_path).resolve()
    if not user_dir.is_dir() or not user_dir.is_relative_to(users_root):
        return {"ok": False, "error": f"Unknown user folder: {user_id}"}
    if not target.is_relative_to(user_dir):
        return {"ok": False, "error": "The graph path leaves the user folder."}
    if not target.is_file():
        return {"ok": False, "error": f"No such graph: {graph_path}"}

    opened, error = open_folder(target.parent)
    if not opened:
        logger.warning("[graph-reveal] user=%s %s: %s",
                       user_id, graph_path, error)
        return {"ok": False, "error": error}
    logger.info("[graph-reveal] user=%s opened %s", user_id, target.parent)
    return {"ok": True}
