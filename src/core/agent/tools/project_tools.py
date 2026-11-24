"""Broad, sandboxed project-file operations for the platform agent.

``project_write`` can create, replace, append, move, copy and make
directories; ``project_delete`` can clean any project element (schema,
scenario, persona, canvas, log, report, experiment folder, ...). Both are
restricted to the caller's project sandbox and verify every mutation by
reading the filesystem back:

* writes are atomic and compared byte-for-byte;
* moves and copies compare the destination with the source fingerprint;
* deletions are moved to a project ``.trash`` and compared there; permanent
  removal is allowed only for entries already inside a trash folder.

The experiment-specific tools remain the semantic layer: they validate
casts and canvases. These tools are the escape hatch for everything else.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional
from typing import Sequence

from pydantic import BaseModel, Field

from ..base_tool import BaseAgentTool


def _json(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _file_stats(path: Path) -> Dict[str, Any]:
    data = path.read_bytes()
    return {
        "type": "file",
        "bytes": len(data),
        "sha256": _sha256(data),
    }


def _tree_stats(path: Path) -> Dict[str, Any]:
    files = 0
    total = 0
    names: List[str] = []
    for dirpath, _dirnames, filenames in os.walk(path, followlinks=False):
        current = Path(dirpath)
        for name in filenames:
            candidate = current / name
            try:
                stat = candidate.lstat()
            except OSError:
                continue
            files += 1
            total += stat.st_size
            names.append(candidate.relative_to(path).as_posix())
    return {
        "type": "dir",
        "files": files,
        "bytes": total,
        "names_sha256": _sha256("\n".join(sorted(names)).encode("utf-8")),
    }


def _stats(path: Path) -> Dict[str, Any]:
    if path.is_symlink():
        try:
            target = path.resolve()
        except OSError:
            target = path
        return _stats(target)
    if path.is_file():
        return _file_stats(path)
    if path.is_dir():
        return _tree_stats(path)
    return {"type": "missing"}


def _resolve(user: str, project: str, relative: str) -> tuple[Path, Path]:
    from ...ingestion.service import resolve_sandbox_path

    root, target = resolve_sandbox_path(user, project, relative)
    if target == root:
        raise ValueError("The project sandbox root cannot be modified.")
    return root, target


def _relative(root: Path, target: Path) -> str:
    return target.relative_to(root).as_posix()


def _atomic_write(target: Path, data: bytes) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.parent / f".{target.name}.tmp-{uuid.uuid4().hex}"
    try:
        temp.write_bytes(data)
        os.replace(temp, target)
    finally:
        temp.unlink(missing_ok=True)


def _validate_text(path: Path, text: str) -> None:
    suffix = path.suffix.lower()
    if suffix not in {".json", ".canvas"}:
        return
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path.name} is not valid JSON: {exc}") from exc
    if suffix == ".canvas":
        if not isinstance(parsed, dict):
            raise ValueError("A .canvas file must contain a JSON object.")
        if not isinstance(parsed.get("nodes", []), list):
            raise ValueError("A .canvas file's nodes must be a list.")
        if not isinstance(parsed.get("edges", []), list):
            raise ValueError("A .canvas file's edges must be a list.")


class ProjectWriteInput(BaseModel):
    op: Literal["create", "replace", "append", "move", "copy", "mkdir"]
    path: str = Field(
        ..., description="Project-relative target path, e.g. "
                        "Verse/02.research_vault/EXPERIMENTS/Schemas/x.canvas.")
    destination: str = Field(
        default="",
        description="Project-relative destination for move/copy.")
    content: str = Field(
        default="",
        description="UTF-8 text for create/replace/append. JSON objects are "
                    "validated for .json/.canvas files.")
    confirm: bool = Field(
        default=False,
        description="Required for replace (and for any overwrite-like action).")


class ProjectWriteTool(BaseAgentTool):
    name = "project_write"
    description = (
        "Broad sandboxed project-file writer. op=create/replace/append writes "
        "UTF-8 text (any extension; JSON and canvas JSON validated), op=move/"
        "copy relocates files or directories, op=mkdir creates a directory. "
        "Every action is verified by reading the result back. replace needs "
        "confirm=true. Paths are relative to the project sandbox; source code "
        "and other users' data are out of scope."
    )
    args_schema = ProjectWriteInput

    def run(self, user: str, project: str, op: str, path: str,
            destination: str = "", content: str = "", confirm: bool = False
            ) -> str:
        try:
            root, target = _resolve(user, project, path)
            if op in {"create", "replace", "append"}:
                if op == "replace" and not confirm:
                    raise ValueError("replace requires confirm=true.")
                if op == "replace" and not target.is_file():
                    raise ValueError(
                        "replace requires an existing regular file.")
                if op == "create" and target.exists():
                    raise ValueError(
                        f"'{_relative(root, target)}' already exists; use op="
                        "replace with confirm=true, or append.")
                if target.is_dir():
                    raise ValueError("Cannot write text over a directory.")
                _validate_text(target, content)
                if op == "append":
                    if target.suffix.lower() in {".json", ".canvas"}:
                        raise ValueError(
                            "append is not supported for JSON/canvas files.")
                    existing = target.read_bytes() if target.is_file() else b""
                    data = existing + content.encode("utf-8")
                else:
                    data = content.encode("utf-8")
                _atomic_write(target, data)
                readback = target.read_bytes()
                if readback != data:
                    return _json({
                        "ok": False, "op": op, "verified": False,
                        "error": "write verification failed: read-back differs.",
                        "path": _relative(root, target),
                    })
                return _json({
                    "ok": True, "op": op, "verified": True,
                    "path": _relative(root, target),
                    "bytes": len(data),
                    "sha256": _sha256(data),
                    "verification": "byte-for-byte read-back matched",
                })

            if op == "mkdir":
                target.mkdir(parents=True, exist_ok=True)
                verified = target.is_dir()
                return _json({
                    "ok": verified, "op": op, "verified": verified,
                    "path": _relative(root, target),
                    "verification": "directory exists" if verified else
                                    "directory was not created",
                    **({} if verified else {"error": "mkdir verification failed"}),
                })

            if op in {"move", "copy"}:
                if not destination.strip():
                    raise ValueError(f"{op} requires destination.")
                _root2, dest = _resolve(user, project, destination)
                if dest == target:
                    raise ValueError("Source and destination are identical.")
                if not target.exists():
                    raise ValueError(
                        f"'{_relative(root, target)}' does not exist.")
                if dest.exists():
                    raise ValueError(
                        f"Destination '{_relative(root, dest)}' already exists; "
                        "remove it first or choose another path.")
                if dest.is_relative_to(target) if target.is_dir() else False:
                    raise ValueError(
                        "Cannot copy or move a directory inside itself.")
                before = _stats(target)
                dest.parent.mkdir(parents=True, exist_ok=True)
                if op == "move":
                    shutil.move(str(target), str(dest))
                else:
                    if target.is_dir():
                        shutil.copytree(target, dest)
                    else:
                        shutil.copy2(target, dest)
                after = _stats(dest)
                source_gone = not target.exists()
                verified = (
                    after == before
                    and (source_gone if op == "move" else target.exists())
                )
                if not verified:
                    # Best-effort rollback so a failed verification does not
                    # leave a half-moved tree.
                    try:
                        if op == "move" and dest.exists() and not target.exists():
                            shutil.move(str(dest), str(target))
                        elif op == "copy" and dest.exists():
                            if dest.is_dir():
                                shutil.rmtree(dest)
                            else:
                                dest.unlink()
                    except OSError:
                        pass
                return _json({
                    "ok": verified, "op": op, "verified": verified,
                    "path": _relative(root, target),
                    "destination": _relative(root, dest),
                    "before": before, "after": after,
                    **({} if verified else
                       {"error": "move/copy verification failed"}),
                })

            raise ValueError(f"Unknown op '{op}'.")
        except (ValueError, OSError) as exc:
            return _json({"ok": False, "op": op, "verified": False,
                          "error": str(exc)})


class ProjectDeleteInput(BaseModel):
    paths: List[str] = Field(
        ..., min_length=1,
        description="Project-relative files or directories to remove.")
    confirm: bool = Field(
        default=False,
        description="False is a dry run. True performs the move/deletion.")
    mode: Literal["trash", "permanent"] = Field(
        default="trash",
        description="trash moves to the project .trash (recoverable); "
                    "permanent is allowed only for paths already in a trash.")
    reason: str = Field(
        default="", description="Short audit reason for the operation.")


class ProjectDeleteTool(BaseAgentTool):
    name = "project_delete"
    description = (
        "Broad project cleanup for any file or directory: schemas, scenarios, "
        "personas, canvases, logs, reports, experiment folders, generated "
        "artifacts. Defaults to a dry run; confirm=true moves items to the "
        "project .trash preserving their relative paths and verifies count/"
        "size fingerprints. mode=permanent is only allowed for entries "
        "already inside a trash. Never touches source code or another user."
    )
    args_schema = ProjectDeleteInput

    def run(self, user: str, project: str, paths: List[str],
            confirm: bool = False,
            mode: str = "trash",
            reason: str = "") -> str:
        try:
            from src.config import resolve_project_dir

            root = resolve_project_dir(user, project).resolve()
            resolved: List[tuple[str, Path]] = []
            for raw in paths:
                if not str(raw or "").strip():
                    raise ValueError("Every path must be non-empty.")
                _root, target = _resolve(user, project, raw)
                resolved.append((_relative(root, target), target))

            if len({target for _, target in resolved}) != len(resolved):
                raise ValueError("Duplicate paths are not allowed.")
            for index, (_rel, target) in enumerate(resolved):
                for other_index, (_other_rel, other) in enumerate(resolved):
                    if index == other_index:
                        continue
                    if target == other or target.is_relative_to(other):
                        raise ValueError(
                            "Overlapping paths are not allowed; delete the "
                            "parent or its children, not both.")

            trash_roots = [
                root / ".trash",
                root / "Verse" / "02.research_vault" / "EXPERIMENTS" / ".trash",
            ]
            for _rel, target in resolved:
                if not target.exists():
                    raise ValueError(f"'{_rel}' does not exist.")
                inside_trash = any(
                    target == trash_root or trash_root in target.parents
                    for trash_root in trash_roots
                )
                if mode == "trash" and inside_trash:
                    raise ValueError(
                        f"'{_rel}' is already archived; use mode=permanent "
                        "to purge it.")
                if mode == "permanent":
                    if not inside_trash:
                        raise ValueError(
                            f"'{_rel}' is not inside a trash; use mode=trash.")
                    if any(target == trash_root for trash_root in trash_roots):
                        raise ValueError("A trash root cannot be purged whole.")

            plan = [
                {"path": rel, "target": target, "stats": _stats(target)}
                for rel, target in resolved
            ]
            if not confirm:
                return _json({
                    "ok": True, "dry_run": True, "verified": False,
                    "mode": mode,
                    "items": [
                        {"path": row["path"], "stats": row["stats"]}
                        for row in plan
                    ],
                    "next_step": (
                        "Show these paths to the operator; call again with "
                        "confirm=true only after approval."),
                })

            if mode == "permanent":
                verified_items = []
                for row in plan:
                    target: Path = row["target"]
                    if target.is_dir():
                        shutil.rmtree(target)
                    else:
                        target.unlink()
                    gone = not target.exists()
                    verified_items.append({
                        "path": row["path"],
                        "verified": gone,
                        "stats": row["stats"],
                    })
                verified = all(row["verified"] for row in verified_items)
                return _json({
                    "ok": verified, "dry_run": False, "verified": verified,
                    "deleted": verified, "mode": mode,
                    "items": verified_items,
                    "reason": str(reason or "").strip(),
                })

            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            trash_root = root / ".trash" / f"{stamp}-agent"
            trash_root.mkdir(parents=True, exist_ok=True)
            moved: List[Dict[str, Any]] = []
            all_verified = True
            for row in plan:
                target: Path = row["target"]
                destination = trash_root / row["path"]
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(target), str(destination))
                after = _stats(destination)
                verified = not target.exists() and after == row["stats"]
                all_verified = all_verified and verified
                moved.append({
                    "path": row["path"],
                    "trash_path": destination.relative_to(root).as_posix(),
                    "verified": verified,
                    "before": row["stats"],
                    "after": after,
                })
            manifest = {
                "created_at": stamp,
                "reason": str(reason or "").strip(),
                "items": moved,
            }
            (trash_root / "manifest.json").write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8")
            return _json({
                "ok": all_verified,
                "dry_run": False,
                "verified": all_verified,
                "deleted": all_verified,
                "mode": mode,
                "trash_path": trash_root.relative_to(root).as_posix(),
                "items": moved,
            })
        except (ValueError, OSError) as exc:
            return _json({"ok": False, "verified": False,
                          "error": str(exc)})
