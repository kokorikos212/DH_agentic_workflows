"""Verse safe API: repository status, uploads, mkdir/delete and repository config."""

from __future__ import annotations

import os
import shutil
import uuid
from pathlib import Path
from typing import Any, Dict, List

from fastapi import APIRouter, Body, Depends, File, Form, UploadFile
from fastapi.responses import JSONResponse

from ..core.access import current_user
from ..core.vault.agents import is_agent_workflow_note
from ..core.verse_audit import record_verse_action
from ..core.verse_safe import (
    VerseSafeError,
    discover_repositories,
    ensure_safe_dir,
    get_active_repository,
    quota_bytes,
    resolve_safe_path,
    set_active_repository,
    used_bytes,
)

router = APIRouter()

_CHUNK_SIZE = 1024 * 1024


def _error(status: int, message: str, **extra: Any) -> JSONResponse:
    return JSONResponse({"ok": False, "error": message, **extra},
                        status_code=status)


def _verse_state(user_id: str) -> Dict[str, Any]:
    safe = ensure_safe_dir(user_id)
    return {
        "ok": True,
        "name": safe.name,
        "rel_path": safe.name,
        "used_bytes": used_bytes(user_id),
        "quota_bytes": quota_bytes(),
        "active_repository": get_active_repository(user_id),
        "repositories": discover_repositories(user_id),
    }


@router.get("/api/user/verse")
def api_verse_info(session_user: str = Depends(current_user)):
    """Return the user's Verse safe state and repositories."""
    try:
        state = _verse_state(session_user)
    except (VerseSafeError, OSError) as exc:
        record_verse_action(session_user, "verse.info", status="error",
                            detail=str(exc))
        return _error(400, str(exc))
    record_verse_action(session_user, "verse.info", status="ok")
    return state


def _top_level_folders(paths: List[str]) -> List[str]:
    tops: List[str] = []
    for relative in paths:
        parts = [part for part in relative.split("/") if part]
        if len(parts) >= 2 and parts[0] not in tops:
            tops.append(parts[0])
    return tops


def _contains_persona(root: Path) -> bool:
    if not root.is_dir():
        return False
    for path in root.rglob("*.md"):
        try:
            if path.is_symlink() or not path.is_file():
                continue
        except OSError:
            continue
        if is_agent_workflow_note(path):
            return True
    return False


@router.post("/api/user/verse/upload")
async def api_verse_upload(
    files: List[UploadFile] = File(...),
    paths: List[str] = Form(...),
    destination: str = Form(""),
    overwrite: bool = Form(False),
    session_user: str = Depends(current_user),
):
    """Upload files into the safe preserving relative paths."""
    raw_paths = [str(path or "") for path in paths]
    audit_paths = list(raw_paths)
    staging_root: Path | None = None
    total_bytes = 0
    try:
        if len(raw_paths) != len(files):
            message = "files and paths must have the same length."
            record_verse_action(session_user, "verse.upload", status="error",
                                paths=audit_paths, detail=message)
            return _error(400, message)

        safe = ensure_safe_dir(session_user)
        dest_raw = str(destination or "").strip()
        if dest_raw:
            _root, dest_target, dest_rel = resolve_safe_path(
                session_user, dest_raw)
            if dest_target.exists() and not dest_target.is_dir():
                message = f"Destination is not a directory: {dest_rel}"
                record_verse_action(session_user, "verse.upload",
                                    status="error", paths=audit_paths,
                                    detail=message)
                return _error(400, message)
        else:
            dest_rel = ""

        entries: List[tuple[Path, Path, str, Any]] = []
        conflicts: List[str] = []
        hard_conflicts: List[str] = []
        replaced_paths: set[Path] = set()
        for upload, raw_path in zip(files, raw_paths):
            combined = f"{dest_rel}/{raw_path}" if dest_rel else raw_path
            _root, target, relative = resolve_safe_path(
                session_user, combined)
            if not relative:
                message = "Upload path must name a file inside the Verse safe."
                record_verse_action(session_user, "verse.upload",
                                    status="error", paths=audit_paths,
                                    detail=message)
                return _error(400, message)
            audit_paths.append(relative)
            # File-vs-directory conflicts are refused regardless of overwrite.
            conflict = False
            if target.exists() and target.is_dir():
                hard_conflicts.append(relative)
                conflict = True
            prefix = safe
            for part in Path(relative).parts[:-1]:
                prefix = prefix / part
                if prefix.exists() and not prefix.is_dir():
                    hard_conflicts.append(relative)
                    conflict = True
                    break
            if conflict:
                continue
            if target.exists() and target.is_file():
                if not overwrite:
                    conflicts.append(relative)
                else:
                    replaced_paths.add(target)
            entries.append((upload, target, relative, raw_path))

        if hard_conflicts:
            message = "Upload conflicts with an existing directory or file: " \
                      + ", ".join(hard_conflicts)
            record_verse_action(session_user, "verse.upload", status="error",
                                paths=audit_paths, detail=message)
            return _error(409, message, conflicts=hard_conflicts)
        if conflicts:
            message = "File(s) already exist; pass overwrite=true to replace: " \
                      + ", ".join(conflicts)
            record_verse_action(session_user, "verse.upload", status="error",
                                paths=audit_paths, detail=message)
            return _error(409, message, conflicts=conflicts)

        existing_used = used_bytes(session_user)
        replaced_bytes = 0
        for target in replaced_paths:
            try:
                replaced_bytes += target.stat().st_size
            except OSError:
                pass

        staging_base = safe.parent / ".verse_upload_staging"
        staging_root = staging_base / uuid.uuid4().hex
        staging_root.mkdir(parents=True, exist_ok=True)
        staged_entries: List[tuple[Path, Path, str]] = []
        total_bytes = 0
        for upload, target, relative, _raw_path in entries:
            staged_path = staging_root / relative
            staged_path.parent.mkdir(parents=True, exist_ok=True)
            with staged_path.open("wb") as handle:
                while True:
                    chunk = await upload.read(_CHUNK_SIZE)
                    if not chunk:
                        break
                    handle.write(chunk)
                    total_bytes += len(chunk)
            staged_entries.append((staged_path, target, relative))

        limit = quota_bytes()
        projected = existing_used - replaced_bytes + total_bytes
        if projected > limit:
            message = (
                f"Upload would exceed the Verse safe quota: "
                f"{existing_used} used - {replaced_bytes} replaced + "
                f"{total_bytes} incoming > {limit} bytes.")
            record_verse_action(session_user, "verse.upload", status="error",
                                paths=audit_paths, bytes=total_bytes,
                                detail=message)
            return _error(413, message, used_bytes=existing_used,
                          quota_bytes=limit)

        for staged_path, target, _relative in staged_entries:
            target.parent.mkdir(parents=True, exist_ok=True)
            os.replace(staged_path, target)

        tops = _top_level_folders([relative for _s, _t, relative
                                   in staged_entries])
        persona_tops = [top for top in tops
                        if _contains_persona(safe / top)]
        detected = persona_tops[0] if len(persona_tops) == 1 else None
        state = _verse_state(session_user)
        record_verse_action(
            session_user, "verse.upload", status="ok",
            paths=[relative for _s, _t, relative in staged_entries],
            bytes=total_bytes, detail=f"{len(staged_entries)} files")
        return {
            "ok": True,
            "uploaded": len(staged_entries),
            "bytes": total_bytes,
            "used_bytes": state["used_bytes"],
            "quota_bytes": state["quota_bytes"],
            "detected_repository": detected,
            "repositories": state["repositories"],
        }
    except (VerseSafeError, OSError) as exc:
        record_verse_action(session_user, "verse.upload", status="error",
                            paths=audit_paths, bytes=total_bytes,
                            detail=str(exc))
        return _error(400, str(exc))
    finally:
        if staging_root is not None:
            shutil.rmtree(staging_root, ignore_errors=True)
            try:
                staging_root.parent.rmdir()
            except OSError:
                pass


@router.post("/api/user/verse/repository")
def api_verse_repository(
    payload: Dict[str, Any] = Body(...),
    session_user: str = Depends(current_user),
):
    """Set or clear the active agents repository inside the safe."""
    repository = payload.get("repository")
    try:
        saved = set_active_repository(session_user, repository)
        state = _verse_state(session_user)
    except (VerseSafeError, OSError) as exc:
        record_verse_action(session_user, "verse.repository", status="error",
                            detail=str(exc))
        return _error(400, str(exc))
    record_verse_action(
        session_user, "verse.repository", status="ok",
        paths=[saved] if saved else [],
        detail="set repository" if saved else "cleared repository")
    return {
        "ok": True,
        "active_repository": saved,
        "repositories": state["repositories"],
    }


@router.post("/api/user/verse/mkdir")
def api_verse_mkdir(
    payload: Dict[str, Any] = Body(...),
    session_user: str = Depends(current_user),
):
    """Create a folder inside the safe."""
    raw = str(payload.get("rel_path") or "")
    try:
        ensure_safe_dir(session_user)
        _root, target, relative = resolve_safe_path(session_user, raw)
        if not relative:
            raise VerseSafeError(
                "rel_path must name a folder inside the Verse safe.")
        if target.exists():
            raise VerseSafeError(f"Folder already exists: {relative}")
        target.mkdir(parents=True, exist_ok=False)
    except (VerseSafeError, OSError) as exc:
        record_verse_action(session_user, "verse.mkdir", status="error",
                            paths=[raw], detail=str(exc))
        return _error(400, str(exc))
    record_verse_action(session_user, "verse.mkdir", status="ok",
                        paths=[relative])
    return {"ok": True, "rel_path": relative}


@router.post("/api/user/verse/delete")
def api_verse_delete(
    payload: Dict[str, Any] = Body(...),
    session_user: str = Depends(current_user),
):
    """Delete one file or folder inside the safe."""
    raw = str(payload.get("rel_path") or "")
    try:
        _root, target, relative = resolve_safe_path(session_user, raw)
        if not relative:
            raise VerseSafeError(
                "rel_path must name an entry inside the Verse safe.")
        if not target.exists():
            raise VerseSafeError(f"Path not found in the Verse safe: {relative}")
        kind = "directory" if target.is_dir() else "file"
        if target.is_dir():
            shutil.rmtree(target)
        else:
            target.unlink()
        cleared = False
        active = get_active_repository(session_user)
        if active and (active == relative
                       or active.startswith(relative + "/")):
            set_active_repository(session_user, None)
            cleared = True
    except (VerseSafeError, OSError) as exc:
        record_verse_action(session_user, "verse.delete", status="error",
                            paths=[raw], detail=str(exc))
        return _error(400, str(exc))
    record_verse_action(session_user, "verse.delete", status="ok",
                        paths=[relative],
                        detail=f"deleted {kind}" + (
                            ", cleared active repository" if cleared else ""))
    return {"ok": True, "deleted": relative, "cleared_repository": cleared}
