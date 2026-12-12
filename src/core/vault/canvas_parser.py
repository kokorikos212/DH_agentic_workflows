"""Obsidian ``.canvas`` ingestion: spatial layouts → Studio payload.

A ``.canvas`` file is JSON with ``nodes`` and ``edges``. File nodes point at
notes by vault-relative path; a note typed ``agent-workflow-node`` gains the
same persona metadata the RDF workflow view exposes, while keeping the
author's x/y/width/height. This module is read-only: it never writes a layout
back to disk.

Path handling is deliberately defensive. Obsidian stores file paths relative
to the vault root, but the vault root can be the project's ``Verse`` folder,
the ``02.research_vault`` folder inside it, or a folder opened directly in
Obsidian. The resolver tries those roots in order and accepts only a file
that still resolves inside ``02.research_vault`` — a canvas cannot make the
Studio read an arbitrary file through ``..`` or an absolute path.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import frontmatter

logger = logging.getLogger(__name__)

_AGENT_NODE_TYPE = "agent-workflow-node"
_CANVAS_SUFFIX = ".canvas"


class CanvasParseError(ValueError):
    """A ``.canvas`` file is missing, unreadable, or not a valid canvas."""


def discover_canvas_files(vault_path: Path) -> List[Path]:
    """Return every ``.canvas`` file below *vault_path*, sorted by path.

    A symlinked canvas that resolves outside the vault is skipped: the canvas
    view may only open files the user actually keeps in this project's vault.
    """
    vault = Path(vault_path).resolve()
    if not vault.is_dir():
        raise FileNotFoundError(f"Vault path '{vault}' not found.")

    canvases: List[Path] = []
    for path in vault.glob(f"**/*{_CANVAS_SUFFIX}"):
        if not path.is_file():
            continue
        try:
            resolved = path.resolve()
            relative = resolved.relative_to(vault)
        except (OSError, ValueError):
            continue
        # Hidden folders are application state, not authored canvases.
        # In particular ``EXPERIMENTS/.trash`` holds archived run canvases;
        # listing them made every deleted network run appear as a second
        # canvas named "Network" in the spatial picker.
        if any(part.startswith(".") for part in relative.parts):
            continue
        if resolved.is_relative_to(vault):
            canvases.append(resolved)
    return sorted(canvases, key=lambda path: path.relative_to(vault).as_posix())


def list_canvases(vault_path: Path) -> List[Dict[str, Any]]:
    """Summaries for the canvas picker: name, relative path and counts.

    A malformed canvas is reported as one entry carrying ``error`` rather
    than failing the whole listing — the other canvases are still usable, and
    the Studio can show the broken file as a problem the user can fix.
    """
    vault = Path(vault_path).resolve()
    return [_summarize_canvas(path, vault)
            for path in discover_canvas_files(vault)]


def resolve_canvas_file(vault_path: Path, requested: str) -> Path:
    """Resolve a canvas path or a unique bare name inside *vault_path*.

    The picker sends the ``path`` from :func:`list_canvases`; a request may
    also use just the file stem when it is unique. Anything absolute, or
    anything that resolves outside the vault, is refused rather than read.
    """
    vault = Path(vault_path).resolve()
    if not vault.is_dir():
        raise FileNotFoundError(f"Vault path '{vault}' not found.")

    raw = str(requested or "").strip()
    if not raw:
        raise CanvasParseError("A non-empty canvas name is required.")

    relative = Path(raw)
    if relative.is_absolute():
        raise CanvasParseError("Canvas paths must be relative to the vault.")

    exact = _resolve_inside(vault, relative)
    if (exact is not None and exact.is_relative_to(vault)
            and exact.is_file() and exact.suffix == _CANVAS_SUFFIX):
        return exact

    # Models and users often lowercase a path they copied from prose. Accept
    # an unambiguous case-insensitive match; the exact path is still tried
    # first and remains authoritative.
    raw_parts = Path(raw.replace("\\", "/")).parts
    if ".." not in raw_parts:
        normalized = raw.replace("\\", "/").strip("/").lower()
        ci_matches = []
        for path in discover_canvas_files(vault):
            relative = path.relative_to(vault)
            names = {
                relative.as_posix().lower(),
                path.name.lower(),
                path.stem.lower(),
            }
            if normalized in names:
                ci_matches.append(path)
        if len(ci_matches) == 1:
            return ci_matches[0]
        if len(ci_matches) > 1:
            names = ", ".join(path.relative_to(vault).as_posix()
                              for path in ci_matches)
            raise CanvasParseError(
                f"Canvas name '{raw}' is ambiguous by case ({names}); "
                "use its exact path.")

    if "/" not in raw and "\\" not in raw:
        matches = [path for path in discover_canvas_files(vault)
                   if path.stem == raw]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            names = ", ".join(path.relative_to(vault).as_posix()
                              for path in matches)
            raise CanvasParseError(
                f"Canvas name '{raw}' is ambiguous ({names}); use its path.")

    raise CanvasParseError(f"Canvas '{raw}' not found in '{vault}'.")


class ObsidianCanvasParser:
    """Parse one ``.canvas`` file and join its file nodes to their notes."""

    def __init__(self, canvas_file_path: Path,
                 vault_root: Optional[Path] = None):
        self.canvas_file_path = Path(canvas_file_path)
        self.vault_root = (Path(vault_root).resolve()
                           if vault_root is not None
                           else _infer_vault_root(self.canvas_file_path))

    def parse_canvas(self) -> Dict[str, Any]:
        canvas_path = self.canvas_file_path
        if not canvas_path.is_file():
            raise FileNotFoundError(f"Canvas file not found: {canvas_path}")

        try:
            raw_data = json.loads(canvas_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise CanvasParseError(
                f"Could not read canvas '{canvas_path}': {exc}") from exc

        if not isinstance(raw_data, dict):
            raise CanvasParseError("A canvas must be a JSON object.")

        raw_nodes = raw_data.get("nodes")
        if raw_nodes is None:
            raw_nodes = []
        if not isinstance(raw_nodes, list):
            raise CanvasParseError("'nodes' must be a list.")

        nodes = [self._parse_node(raw_node, index)
                 for index, raw_node in enumerate(raw_nodes)]
        node_ids = [node["id"] for node in nodes]
        if len(node_ids) != len(set(node_ids)):
            raise CanvasParseError("Canvas node ids must be unique.")

        return {
            "ok": True,
            "canvas_name": canvas_path.stem,
            "path": self._relative_path(canvas_path),
            "nodes": nodes,
            "edges": self._parse_edges(raw_data.get("edges")),
        }

    def _parse_node(self, raw_node: Any, index: int) -> Dict[str, Any]:
        if not isinstance(raw_node, dict):
            raise CanvasParseError(f"Node {index} must be a JSON object.")

        node_id = raw_node.get("id")
        if not isinstance(node_id, str) or not node_id.strip():
            raise CanvasParseError(f"Node {index} has no id.")

        node_type = str(raw_node.get("type") or "file")
        node: Dict[str, Any] = {
            "id": node_id,
            "type": node_type,
            "x": _number(raw_node.get("x"), 0),
            "y": _number(raw_node.get("y"), 0),
            "width": _number(raw_node.get("width"), 300),
            "height": _number(raw_node.get("height"), 200),
            "label": str(raw_node.get("label") or node_id),
            "is_agent": False,
        }

        if node_type == "file":
            raw_file = raw_node.get("file")
            if not isinstance(raw_file, str) or not raw_file.strip():
                raise CanvasParseError(
                    f"File node '{node_id}' has no 'file' path.")
            node["file"] = raw_file
            self._attach_file(node, raw_file)
        elif node_type == "text":
            node["text"] = str(raw_node.get("text") or "")
        elif node_type == "link":
            raw_url = raw_node.get("url")
            if isinstance(raw_url, str):
                node["url"] = raw_url
        # Group nodes keep the generic label above. Unknown types are kept
        # rather than rejected, so a newer Obsidian field does not make the
        # whole layout unreadable.

        return node

    def _attach_file(self, node: Dict[str, Any], raw_file: str) -> None:
        file_path = _resolve_file_path(
            raw_file, self.vault_root, self.canvas_file_path)
        if file_path is None:
            node["missing"] = True
            node["label"] = _stem_or_id(raw_file, node["id"])
            return

        node["missing"] = False
        node["note_path"] = _relative_to_vault(file_path, self.vault_root)
        node["label"] = file_path.stem
        if file_path.suffix.lower() != ".md":
            return

        note = _load_note(file_path)
        if note is None:
            node["note_error"] = "unreadable markdown note"
            return

        if not note["is_agent"]:
            node["label"] = note["label"]
            return

        node.update({
            "agent_id": note["agent_id"],
            "label": note["label"],
            "model": note["model"],
            "pipeline": note["pipeline"],
            "systemPrompt": note["system_prompt"],
            "is_agent": True,
        })

    def _relative_path(self, path: Path) -> str:
        return _relative_to_vault(path, self.vault_root)

    @staticmethod
    def _parse_edges(raw_edges: Any) -> List[Dict[str, Any]]:
        if raw_edges is None:
            return []
        if not isinstance(raw_edges, list):
            raise CanvasParseError("'edges' must be a list.")

        edges: List[Dict[str, Any]] = []
        for index, raw_edge in enumerate(raw_edges):
            if not isinstance(raw_edge, dict):
                raise CanvasParseError(f"Edge {index} must be a JSON object.")
            from_node = raw_edge.get("fromNode")
            to_node = raw_edge.get("toNode")
            if not isinstance(from_node, str) or not from_node.strip():
                raise CanvasParseError(f"Edge {index} has no 'fromNode'.")
            if not isinstance(to_node, str) or not to_node.strip():
                raise CanvasParseError(f"Edge {index} has no 'toNode'.")
            # Edges are authored by Obsidian. Preserve the whole object,
            # including fromSide/toSide, fromEnd/toEnd and the label; the
            # renderer decides which fields it draws.
            edges.append(dict(raw_edge))
        return edges


def _summarize_canvas(canvas_path: Path, vault: Path) -> Dict[str, Any]:
    try:
        relative = canvas_path.relative_to(vault).as_posix()
    except ValueError:
        relative = canvas_path.name

    summary: Dict[str, Any] = {
        "name": canvas_path.stem,
        "path": relative,
        "node_count": 0,
        "edge_count": 0,
    }
    try:
        raw_data = json.loads(canvas_path.read_text(encoding="utf-8"))
        if not isinstance(raw_data, dict):
            raise CanvasParseError("A canvas must be a JSON object.")
        nodes = raw_data.get("nodes")
        edges = raw_data.get("edges")
        if nodes is None:
            nodes = []
        if edges is None:
            edges = []
        if not isinstance(nodes, list) or not isinstance(edges, list):
            raise CanvasParseError("'nodes' and 'edges' must be lists.")
        summary["node_count"] = len(nodes)
        summary["edge_count"] = len(edges)
        marker = raw_data.get("talos")
        if isinstance(marker, dict) and marker.get("draft") is True:
            # A generated temporary canvas is openable in the Studio but is
            # not yet an experiment schema; the experiment picker hides it.
            summary["draft"] = True
            if isinstance(marker.get("source"), str):
                summary["source"] = marker["source"]
        elif isinstance(marker, dict) and marker.get("schema") is True:
            # A schema generated from a canvas. The Studio uses this to
            # re-select the experiment schema for that canvas after a reload.
            summary["schema"] = True
            if isinstance(marker.get("source_canvas"), str):
                summary["source_canvas"] = marker["source_canvas"]
    except (OSError, UnicodeDecodeError, json.JSONDecodeError,
            CanvasParseError) as exc:
        logger.warning("Could not summarize canvas %s: %s", canvas_path, exc)
        summary["error"] = f"Invalid canvas: {exc}"
    return summary


def _infer_vault_root(canvas_path: Path) -> Path:
    """Use the nearest ``02.research_vault`` ancestor, else the canvas folder."""
    resolved = Path(canvas_path).resolve()
    for parent in resolved.parents:
        if parent.name == "02.research_vault":
            return parent
    return resolved.parent


def _resolve_inside(root: Path, relative: Path) -> Path:
    """Resolve *relative* under *root*, reporting a malformed path as ours."""
    try:
        return (root / relative).resolve()
    except (OSError, ValueError) as exc:
        raise CanvasParseError(f"Invalid canvas path: {exc}") from exc


def _resolve_file_path(raw_file: str, vault_root: Path,
                       canvas_path: Path) -> Optional[Path]:
    """Resolve a canvas file reference to a real file inside the vault.

    Candidate roots cover the three plausible Obsidian vault roots: the
    research vault (``04_Workflows/...``), the project ``Verse`` folder
    (``02.research_vault/...``) and the project root
    (``Verse/02.research_vault/...``). The canvas's own folder is tried last
    so a sibling reference still works. Every candidate is containment-checked
    after resolution, so ``..`` and symlinks cannot escape.
    """
    try:
        relative = Path(raw_file.replace("\\", "/"))
    except (TypeError, ValueError):
        return None
    if relative.is_absolute():
        return None

    canvas_resolved = Path(canvas_path).resolve()
    roots: List[Path] = []
    for root in (vault_root, vault_root.parent, vault_root.parent.parent,
                 canvas_resolved.parent, canvas_resolved.parent.parent):
        try:
            resolved_root = root.resolve()
        except (OSError, ValueError):
            continue
        if resolved_root not in roots:
            roots.append(resolved_root)

    for root in roots:
        try:
            candidate = (root / relative).resolve()
        except (OSError, ValueError):
            continue
        if not candidate.is_relative_to(vault_root):
            continue
        try:
            if candidate.is_file():
                return candidate
        except OSError:
            continue
    return None


def _load_note(note_path: Path) -> Optional[Dict[str, Any]]:
    try:
        post = frontmatter.load(note_path)
    except Exception as exc:  # noqa: BLE001 — one bad note must not hide the canvas
        logger.warning("Skipping unreadable canvas note %s: %s",
                       note_path, exc)
        return None

    metadata = post.metadata or {}
    label = str(metadata.get("label") or metadata.get("title") or note_path.stem)
    if metadata.get("type") != _AGENT_NODE_TYPE:
        return {"is_agent": False, "label": label}

    return {
        "is_agent": True,
        "agent_id": str(metadata.get("agent_id") or note_path.stem),
        "label": label,
        "model": str(metadata.get("model") or "default"),
        "pipeline": str(metadata.get("pipeline") or "default"),
        "system_prompt": str(post.content or ""),
    }


def _stem_or_id(raw_file: str, node_id: str) -> str:
    try:
        stem = Path(raw_file.replace("\\", "/")).stem
    except (TypeError, ValueError):
        stem = ""
    return stem or node_id


def _relative_to_vault(path: Path, vault_root: Path) -> str:
    try:
        return path.resolve().relative_to(vault_root).as_posix()
    except (OSError, ValueError):
        return path.name


def _number(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default
