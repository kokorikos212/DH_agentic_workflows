"""Account, project, key-vault and sandbox-file endpoints.

Also hosts the one-time user-data migrations (the legacy CWD-relative settings
path) invoked at app bootstrap.
"""

import logging
import os
import shutil
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Body, Depends, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse
from starlette.background import BackgroundTask

from ..paths import PROJECT_ROOT
from ..core.access import (
    allow_registration,
    current_user,
    host_only_user,
    login_throttle_remaining,
    record_login_attempt,
)
from ..core.ingestion.service import (
    SandboxPathError,
    read_sandbox_file,
    resolve_sandbox_path,
    safe_list_dir,
)
from ..core.system_open import open_folder
from ..core.user_paths import (
    PRIVATE_FILENAMES as _USER_DB_PRIVATE_NAMES,
    contains_private_name as _contains_private_name,
)

logger = logging.getLogger("talos.routers.auth")

router = APIRouter()

# The pipeline/agent resolve "LLM_API_KEY" for the pangaia/lab profiles,
# "DEEPSEEK_KEY" for the public DeepSeek API, plus "HF_TOKEN" and
# "BRAVE_API_KEY"; the UI vault uses friendly names, so map them before
# persisting. "llm"/"pangaia" keep the active lab key out of DEEPSEEK_KEY.
_KEY_NAME_MAP = {
    "deepseek": "DEEPSEEK_KEY",
    "llm": "LLM_API_KEY",
    "pangaia": "LLM_API_KEY",
    "hf": "HF_TOKEN",
    "brave": "BRAVE_API_KEY",
}

#: A real credential is far longer than a display suffix. A stored 4-char
#: fragment (e.g. "2722") looks like a key to ``save_user_keys`` but shadows
#: the working ``.env`` key, so every request fails with 401 instead.
_MIN_KEY_LENGTH = 12


def _validate_key(value: str) -> Optional[str]:
    """Return why *value* cannot be a credential, or None when it looks sane.

    Masked placeholders are the dangerous case: a mask saved into the vault
    is indistinguishable from a key at call time, but always fails auth.
    """
    if "•" in value or "*" in value:
        return "looks like a masked placeholder, not a key"
    if len(value) < _MIN_KEY_LENGTH:
        return f"too short ({len(value)} chars)"
    if any(character.isspace() for character in value):
        return "contains whitespace"
    return None


@router.post("/api/auth")
def api_auth(request: Request, payload: Dict[str, Any] = Body(...)):
    from src.auth import INVALID_CREDENTIALS, authenticate_user
    from src.auth import list_user_projects, register_user
    from src.auth_keys import issue_session_token

    from ..core.telemetry import log_pipeline

    action = payload.get("action", "login")
    username = payload.get("username", "")
    password = payload.get("password", "")
    if action == "register":
        if not allow_registration():
            return JSONResponse(status_code=403, content={
                "ok": False,
                "message": "Registration is disabled on this server.",
            })
        ok, msg = register_user(username, password)
        log_pipeline(
            "session_registered" if ok else "session_registration_failed",
            {"user": username, "action": action,
             "reason": "" if ok else msg},
            level="info" if ok else "warn")
        if not ok:
            return {"ok": False, "message": msg}
        issued = issue_session_token(str(username).strip())
        return {
            "ok": True,
            "message": msg,
            "username": issued["username"],
            "projects": [],
            "token": issued["token"],
            "expires_at": issued["expires_at"],
            "expires_in": issued["expires_in"],
        }

    client_ip = (request.client.host if request.client else "unknown") or "unknown"
    wait = login_throttle_remaining(client_ip, str(username or ""))
    if wait:
        raise HTTPException(
            status_code=429,
            detail="Too many failed login attempts. Try again later.",
            headers={"Retry-After": str(wait)})
    ok, msg = authenticate_user(username, password)
    record_login_attempt(client_ip, str(username or ""), ok=ok)
    if ok:
        projects = list_user_projects(username)
        issued = issue_session_token(username)
        log_pipeline("session_authenticated", {
            "user": username,
            "action": action,
            "projects": len(projects),
        })
        return {
            "ok": True,
            "message": msg,
            "username": issued["username"],
            "projects": projects,
            "token": issued["token"],
            "expires_at": issued["expires_at"],
            "expires_in": issued["expires_in"],
        }
    log_pipeline("session_authentication_failed", {
        "user": username,
        "action": action,
        "reason": "invalid credentials",
    }, level="warn")
    return {"ok": False, "message": INVALID_CREDENTIALS}


@router.get("/api/auth/me")
def api_auth_me(session_user: str = Depends(current_user)):
    """Return the verified session identity and its projects."""
    from src.auth import list_user_projects

    return {
        "ok": True,
        "username": session_user,
        "projects": list_user_projects(session_user),
    }


@router.post("/api/projects")
def api_projects(payload: Dict[str, Any] = Body(...),
                 session_user: str = Depends(current_user)):
    from src.auth import create_project, list_user_projects

    from ..core.telemetry import log_pipeline

    user_id = session_user
    action = payload.get("action", "list")
    if action == "create":
        project_name = payload.get("project_name", "")
        ok, msg = create_project(user_id, project_name)
        if ok:
            log_pipeline("sandbox_created", {
                "user": user_id,
                "project": project_name,
            })
        else:
            log_pipeline("sandbox_create_failed", {
                "user": user_id,
                "project": project_name,
                "reason": msg,
            }, level="warn")
        return {"ok": ok, "message": msg, "projects": list_user_projects(user_id)}
    return {"ok": True, "projects": list_user_projects(user_id)}


@router.get("/api/files")
def api_files(user_id: str = Query(""), project_id: str = Query(""),
              rel_path: str = Query(""),
              session_user: str = Depends(current_user)):
    """List the project sandbox (root by default, or a subdirectory).

    Non-recursive. A project starts empty: nothing is scaffolded, and the
    caller creates the files/folders it needs via ``/api/files/write``,
    ``/api/files/mkdir`` and ``/api/files/delete``.
    """
    df = safe_list_dir(session_user, project_id, rel_path)
    return {"ok": True, "columns": list(df.columns), "rows": df.fillna("").values.tolist()}


@router.post("/api/files/write")
def api_write_sandbox_file(payload: Dict[str, Any] = Body(...),
                 session_user: str = Depends(current_user)):
    """Create (or overwrite, with ``overwrite: true``) a UTF-8 text file.

    ``rel_path`` is project-relative and confined by the same sandbox guard
    as every read/download endpoint; missing parent directories are created
    on demand so a new folder is not a prerequisite for creating a file.
    """
    user_id = session_user
    project_id = str(payload.get("project_id", "")).strip()
    rel_path = str(payload.get("rel_path", "")).strip()
    content = payload.get("content", "")
    overwrite = payload.get("overwrite") is True
    if not isinstance(content, str):
        return {"ok": False, "error": "content must be a string."}
    try:
        root, target = resolve_sandbox_path(user_id, project_id, rel_path)
        if target == root:
            raise SandboxPathError("rel_path must name a file inside the sandbox.")
        if target.is_dir():
            return {"ok": False, "error": "rel_path points to a directory."}
        if target.exists() and not overwrite:
            return {"ok": False,
                    "error": f"'{rel_path}' already exists; pass overwrite=true to replace it."}
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    except (SandboxPathError, OSError) as exc:
        return {"ok": False, "error": str(exc)}
    return {
        "ok": True,
        "rel_path": target.relative_to(root).as_posix(),
        "bytes": len(content.encode("utf-8")),
    }


@router.post("/api/files/mkdir")
def api_mkdir_sandbox(payload: Dict[str, Any] = Body(...),
                 session_user: str = Depends(current_user)):
    """Create a directory inside the project sandbox (parents included)."""
    user_id = session_user
    project_id = str(payload.get("project_id", "")).strip()
    rel_path = str(payload.get("rel_path", "")).strip()
    try:
        root, target = resolve_sandbox_path(user_id, project_id, rel_path)
        if target == root:
            raise SandboxPathError(
                "rel_path must name a directory inside the sandbox.")
        if target.exists():
            return {"ok": False, "error": f"'{rel_path}' already exists."}
        target.mkdir(parents=True, exist_ok=False)
    except (SandboxPathError, OSError) as exc:
        return {"ok": False, "error": str(exc)}
    return {"ok": True, "rel_path": target.relative_to(root).as_posix()}


@router.post("/api/files/delete")
def api_delete_sandbox_entry(payload: Dict[str, Any] = Body(...),
                 session_user: str = Depends(current_user)):
    """Delete one file or directory (recursively) inside the project sandbox.

    The project root itself is protected; everything the user created inside
    it is fair game, matching the create/write endpoints.
    """
    user_id = session_user
    project_id = str(payload.get("project_id", "")).strip()
    rel_path = str(payload.get("rel_path", "")).strip()
    try:
        root, target = resolve_sandbox_path(user_id, project_id, rel_path)
        if target == root:
            raise SandboxPathError("The project sandbox root cannot be deleted.")
        if not target.exists():
            return {"ok": False,
                    "error": f"No such file in the sandbox: {rel_path}"}
        kind = "directory" if target.is_dir() else "file"
        if kind == "directory":
            shutil.rmtree(target)
        else:
            target.unlink()
    except (SandboxPathError, OSError) as exc:
        return {"ok": False, "error": str(exc)}
    return {
        "ok": True,
        "deleted": target.relative_to(root).as_posix(),
        "kind": kind,
    }


@router.post("/api/files/reveal")
def api_reveal_file(payload: Dict[str, Any] = Body(...),
                    session_user: str = Depends(host_only_user)):
    """Show a sandbox file's folder in the host's file manager.

    The agent writes artifacts server-side, so the reply can only *name* the
    path. A browser cannot navigate an ``http`` page to ``file://``; this
    endpoint is the bridge, and it re-resolves the path through the same
    sandbox guard as reads and downloads before asking the desktop to open
    the containing folder. Opening a folder is not executing the file: the
    target is required to exist and stays inside the caller's sandbox.
    """
    user_id = session_user
    project_id = str(payload.get("project_id", "")).strip()
    rel_path = str(payload.get("rel_path", "")).strip()
    try:
        _root, target = resolve_sandbox_path(user_id, project_id, rel_path)
    except SandboxPathError as exc:
        return {"ok": False, "error": str(exc)}
    if not target.exists():
        return {"ok": False,
                "error": f"No such file in the sandbox: {rel_path}"}

    folder = target if target.is_dir() else target.parent
    opened, error = open_folder(folder)
    if not opened:
        logger.warning("[files-reveal] %s: %s", rel_path, error)
        return {"ok": False, "error": error}
    logger.info("[files-reveal] opened %s", folder)
    return {"ok": True, "folder": str(folder)}


@router.get("/api/files/read")
def api_read_file(user_id: str = Query(""), project_id: str = Query(""),
                  rel_path: str = Query(""),
                  session_user: str = Depends(current_user)):
    """Serve a text file from inside the project sandbox.

    The read is confined to the caller's project root — ``..`` segments,
    absolute paths and symlinks escaping the sandbox are rejected by
    ``core.ingestion.service.read_sandbox_file``. This is what lets the
    Studio load a freshly transcribed document into the corpus buffer
    without a manual copy-paste.
    """
    return read_sandbox_file(session_user, project_id, rel_path)


@router.get("/api/files/download")
def api_download_file(user_id: str = Query(""), project_id: str = Query(""),
                      rel_path: str = Query(""),
                      session_user: str = Depends(current_user)):
    user_id = session_user
    """Serve one sandbox file as an attachment.

    Same traversal guard as ``/api/files/read`` (``..``, absolute paths and
    symlinks escaping the sandbox are refused), but the response is a
    ``FileResponse`` with a ``Content-Disposition`` filename — this is what
    lets a remote Studio user save a harvested MP3 that lives on the server,
    where they have no filesystem access.
    """
    try:
        _root, target = resolve_sandbox_path(user_id, project_id, rel_path)
        if target.is_dir():
            raise SandboxPathError(
                "rel_path points to a directory, not a file.")
        if not target.is_file():
            raise SandboxPathError(f"No such file in the sandbox: {rel_path}")
    except SandboxPathError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except OSError as exc:
        raise HTTPException(
            status_code=404,
            detail=f"Could not read {rel_path}: {exc}") from exc
    return FileResponse(target, filename=target.name)


def _archivable_entries(folder: Path) -> list[Path]:
    """Regular files directly inside ``folder``, leaving symlinks that escape.

    Non-recursive by design: a playlist folder is flat, and skipping
    subdirectories keeps the archive exactly the tracks.
    """
    entries = []
    for entry in sorted(folder.iterdir(), key=lambda p: p.name):
        try:
            if entry.is_file() and entry.resolve().is_relative_to(folder):
                entries.append(entry)
        except (OSError, RuntimeError):
            continue  # a broken or looping symlink is not an archive member
    return entries


@router.get("/api/files/download_zip")
def api_download_zip(user_id: str = Query(""), project_id: str = Query(""),
                     rel_path: str = Query(""),
                     session_user: str = Depends(current_user)):
    user_id = session_user
    """Pack a sandbox folder — a harvested playlist — into one ZIP download.

    Entries are added in name order, so the ``01.`` numbering the playlist
    downloader gives its tracks keeps the playlist's own order inside the
    archive. The archive is named after the folder, which is the playlist
    title.
    """
    try:
        _root, folder = resolve_sandbox_path(user_id, project_id, rel_path)
        if not folder.is_dir():
            raise SandboxPathError(
                "rel_path points to a file, not a directory."
                if folder.exists()
                else f"No such directory in the sandbox: {rel_path}")
        files = _archivable_entries(folder)
    except SandboxPathError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except OSError as exc:
        raise HTTPException(
            status_code=404,
            detail=f"Could not read {rel_path}: {exc}") from exc
    if not files:
        raise HTTPException(status_code=404,
                            detail="The folder holds no files to archive.")
    fd, tmp_name = tempfile.mkstemp(prefix="talos_zip_", suffix=".zip")
    os.close(fd)
    try:
        # MP3s are already compressed; storing them keeps the archive fast to
        # build and the bytes identical to the files on disk.
        with zipfile.ZipFile(tmp_name, "w", zipfile.ZIP_STORED) as zf:
            for path in files:
                zf.write(path, arcname=path.name)
    except Exception:
        os.unlink(tmp_name)
        raise
    # The temp file is removed once the response has been fully sent.
    return FileResponse(tmp_name, filename=f"{folder.name}.zip",
                        media_type="application/zip",
                        background=BackgroundTask(os.unlink, tmp_name))


# ── User database explorer (read-only) ───────────────────────────────────────

_USER_FILE_TEXT_SUFFIXES = frozenset({
    ".md", ".markdown", ".txt", ".text", ".json", ".jsonl", ".ndjson",
    ".csv", ".tsv", ".py", ".ts", ".tsx", ".js", ".jsx", ".css",
    ".html", ".htm", ".yaml", ".yml", ".toml", ".ini", ".cfg", ".conf",
    ".ttl", ".rdf", ".xml", ".svg", ".log", ".sh", ".bash", ".sql",
    ".canvas", ".bib", ".tex", ".rst",
})

_USER_FILE_PREVIEW_LIMIT = 2_000_000


def _user_database_root(user_id: str) -> tuple[Path, str]:
    """Resolve ``data/users/<user_id>`` without creating anything."""
    from src.auth import USERS_DIR
    from ..core.agent.identity import AgentIdError, validate_user_id

    try:
        clean = validate_user_id(user_id)
    except AgentIdError as exc:
        raise ValueError(str(exc)) from exc
    root = (Path(USERS_DIR) / clean)
    try:
        resolved = root.resolve()
    except OSError as exc:
        raise ValueError(f"invalid user database path: {exc}") from exc
    if not resolved.is_dir():
        raise ValueError(f"user database folder not found: {clean}")
    return resolved, clean


def _resolve_user_database_path(
    user_id: str, rel_path: str, *, allow_root: bool,
) -> tuple[Path, Path, str, str]:
    """Return ``(root, target, relative, user_id)`` under the user database.

    Every user-database endpoint goes through this guard. Absolute paths,
    ``..`` escapes and symlinks resolving outside the account folder are
    rejected; credential-bearing names are rejected at any depth.
    """
    root, clean = _user_database_root(user_id)
    raw = str(rel_path or "").strip().replace("\\", "/")
    if not raw or raw == ".":
        if not allow_root:
            raise ValueError("rel_path is required.")
        return root, root, "", clean
    candidate = Path(raw)
    if candidate.is_absolute():
        raise ValueError("rel_path must be relative to the user database.")
    try:
        target = (root / candidate).resolve()
    except (OSError, ValueError) as exc:
        raise ValueError(f"Invalid path ({exc}).") from exc
    if not target.is_relative_to(root):
        logger.warning("[user-files] rejected out-of-root path: %r", raw)
        raise ValueError("Path escapes the user database.")
    relative = target.relative_to(root).as_posix()
    if (not _inside_verse_safe(target, root)
            and _contains_private_name(Path(relative).parts)):
        raise ValueError("This file is private to the account.")
    return root, target, relative, clean


def _inside_verse_safe(resolved: Path, root: Path) -> bool:
    """True when *resolved* lies inside ``data/users/<user>/<user>_Verse``."""
    safe_root = root / f"{root.name}_Verse"
    try:
        safe_resolved = safe_root.resolve()
    except OSError:
        return False
    return resolved == safe_resolved or safe_resolved in resolved.parents


def _user_file_previewable(path: Path) -> bool:
    return path.suffix.casefold() in _USER_FILE_TEXT_SUFFIXES


def _user_file_entry(entry: Path, root: Path) -> Optional[Dict[str, Any]]:
    """One listing row, or ``None`` for a private/escaping entry."""
    name = entry.name
    try:
        resolved = entry.resolve()
        if not resolved.is_relative_to(root):
            return None
        in_safe = _inside_verse_safe(resolved, root)
        if not in_safe and (
                name.casefold() in _USER_DB_PRIVATE_NAMES
                or _contains_private_name(resolved.relative_to(root).parts)):
            return None
        stat = entry.stat()
        is_dir = entry.is_dir()
    except (OSError, RuntimeError):
        return None
    return {
        "name": name,
        "rel_path": entry.relative_to(root).as_posix(),
        "kind": "directory" if is_dir else "file",
        "size": None if is_dir else int(stat.st_size),
        "modified": datetime.fromtimestamp(
            stat.st_mtime, tz=timezone.utc).isoformat(timespec="seconds"),
        "previewable": False if is_dir else _user_file_previewable(entry),
    }


@router.get("/api/user/files")
def api_user_files(user_id: str = Query(""), rel_path: str = Query(""),
                   session_user: str = Depends(current_user)):
    user_id = session_user
    """List one directory of the signed-in user's database folder.

    The explorer is read-only and confined to ``data/users/<user_id>``.
    Credential-bearing files (``.credentials.json``, ``settings.json``) are
    never listed; the same names are refused by read/download below.
    """
    from ..core.verse_audit import record_verse_action

    try:
        root, target, relative, clean = _resolve_user_database_path(
            user_id, rel_path, allow_root=True)
        if not target.is_dir():
            raise ValueError("rel_path points to a file, not a directory.")
        entries = [
            row for entry in target.iterdir()
            if (row := _user_file_entry(entry, root)) is not None
        ]
    except (OSError, ValueError) as exc:
        record_verse_action(user_id, "user_files.list", status="error",
                            paths=[str(rel_path or "")], detail=str(exc))
        return {"ok": False, "error": str(exc)}
    entries.sort(key=lambda row: (
        row["kind"] != "directory", row["name"].casefold()))
    parent = None
    if relative:
        parent = str(Path(relative).parent.as_posix())
        if parent == ".":
            parent = ""
    record_verse_action(user_id, "user_files.list", status="ok",
                        paths=[relative],
                        detail=f"{len(entries)} entries")
    return {
        "ok": True,
        "user_id": clean,
        "root_label": f"data/users/{clean}",
        "rel_path": relative,
        "parent": parent,
        "entries": entries,
    }


@router.get("/api/user/files/read")
def api_read_user_file(user_id: str = Query(""), rel_path: str = Query(""),
                       session_user: str = Depends(current_user)):
    user_id = session_user
    """Preview a text file inside the user's database folder (read-only)."""
    from ..core.verse_audit import record_verse_action

    try:
        _root, target, relative, _clean = _resolve_user_database_path(
            user_id, rel_path, allow_root=False)
        if target.is_dir():
            raise ValueError("rel_path points to a directory, not a file.")
        if not target.is_file():
            raise ValueError(f"No such file in the user database: {rel_path}")
        stat = target.stat()
        if stat.st_size > _USER_FILE_PREVIEW_LIMIT:
            record_verse_action(user_id, "user_files.read", status="ok",
                                paths=[relative], bytes=int(stat.st_size),
                                detail="preview limit")
            return {
                "ok": False,
                "rel_path": relative,
                "size": int(stat.st_size),
                "binary": not _user_file_previewable(target),
                "error": (
                    f"File is larger than the "
                    f"{_USER_FILE_PREVIEW_LIMIT:,}-byte preview limit; "
                    "download it to inspect the full content."),
            }
        if not _user_file_previewable(target):
            record_verse_action(user_id, "user_files.read", status="ok",
                                paths=[relative], bytes=int(stat.st_size),
                                detail="binary")
            return {
                "ok": True,
                "rel_path": relative,
                "size": int(stat.st_size),
                "modified": datetime.fromtimestamp(
                    stat.st_mtime, tz=timezone.utc).isoformat(
                        timespec="seconds"),
                "binary": True,
                "content": "",
            }
        content = target.read_text(encoding="utf-8", errors="replace")
    except (OSError, ValueError) as exc:
        record_verse_action(user_id, "user_files.read", status="error",
                            paths=[str(rel_path or "")], detail=str(exc))
        return {"ok": False, "error": str(exc)}
    record_verse_action(user_id, "user_files.read", status="ok",
                        paths=[relative], bytes=int(stat.st_size))
    return {
        "ok": True,
        "rel_path": relative,
        "size": int(stat.st_size),
        "modified": datetime.fromtimestamp(
            stat.st_mtime, tz=timezone.utc).isoformat(timespec="seconds"),
        "binary": False,
        "content": content,
    }


@router.get("/api/user/files/download")
def api_download_user_file(user_id: str = Query(""),
                           rel_path: str = Query(""),
                           session_user: str = Depends(current_user)):
    user_id = session_user
    """Download one file from the user's database folder.

    The same containment and private-name guards as the list/preview
    endpoints apply; this only serves regular files.
    """
    from ..core.verse_audit import record_verse_action

    try:
        _root, target, relative, _clean = _resolve_user_database_path(
            user_id, rel_path, allow_root=False)
        if target.is_dir():
            raise ValueError("rel_path points to a directory, not a file.")
        if not target.is_file():
            raise ValueError(f"No such file in the user database: {rel_path}")
        size = int(target.stat().st_size)
    except (OSError, ValueError) as exc:
        record_verse_action(user_id, "user_files.download", status="error",
                            paths=[str(rel_path or "")], detail=str(exc))
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    record_verse_action(user_id, "user_files.download", status="ok",
                        paths=[relative], bytes=size)
    return FileResponse(target, filename=target.name)


@router.post("/api/keys")
def api_save_keys(payload: Dict[str, Any] = Body(...),
                  session_user: str = Depends(current_user)):
    from src.auth_keys import save_llm_provider, save_user_keys

    user_id = session_user
    clean: Dict[str, str] = {}
    rejected: List[str] = []
    for friendly, value in (payload.get("keys") or {}).items():
        name = _KEY_NAME_MAP.get(str(friendly), str(friendly))
        raw = str(value or "").strip()
        if not raw:
            # Empty means "leave the stored key alone"; the engine treats ""
            # as a removal, so it must never reach save_user_keys from here.
            continue
        reason = _validate_key(raw)
        if reason:
            rejected.append(f"{name} ({reason})")
            continue
        clean[name] = raw

    msgs = []
    if clean:
        msgs.append(save_user_keys(user_id, clean))
    provider = payload.get("provider", "deepseek")
    msgs.append(save_llm_provider(user_id, provider))
    if rejected:
        msgs.append("Ignored invalid key(s): " + "; ".join(rejected))
    return {"ok": not rejected, "message": " | ".join(msgs),
            "rejected": rejected}


@router.get("/api/keys")
def api_get_keys(user_id: str = Query(""),
                 session_user: str = Depends(current_user)):
    from src.auth_keys import load_user_keys, mask_key, resolve_llm_provider

    user_id = session_user

    return {"ok": True,
            "keys": {k: mask_key(v) for k, v in load_user_keys(user_id).items()},
            "provider": resolve_llm_provider(user_id)}


def migrate_legacy_key_names() -> None:
    """Rename vault keys saved under the UI's friendly names.

    An early Enclave build posted ``brave``/``hf``/``deepseek`` directly. The
    pipelines look up ``BRAVE_API_KEY``/``HF_TOKEN``/``DEEPSEEK_KEY``, so those
    entries were silently invisible. The value is preserved; only the name
    changes, and an existing correctly-named entry always wins.
    """
    try:
        from src.auth import USERS_DIR
        from src.auth_keys import load_user_keys, save_user_keys

        for child in USERS_DIR.iterdir():
            if not child.is_dir():
                continue
            stored = load_user_keys(child.name)
            for legacy, vault_name in _KEY_NAME_MAP.items():
                if legacy == vault_name or not stored.get(legacy):
                    continue
                if stored.get(vault_name):
                    continue
                save_user_keys(child.name,
                               {vault_name: stored[legacy], legacy: ""})
    except Exception:
        logger.exception("legacy key-name migration failed")


def migrate_legacy_user_settings() -> None:
    """Move settings.json files written by the old CWD-relative key path."""
    legacy_dir = PROJECT_ROOT / "data" / "users"
    if not legacy_dir.is_dir():
        return
    try:
        from src.auth_keys import get_user_settings_path
        for child in legacy_dir.iterdir():
            src_file = child / "settings.json"
            if child.is_dir() and src_file.is_file():
                dst = get_user_settings_path(child.name)
                if not dst.exists():
                    dst.write_text(src_file.read_text(encoding="utf-8"),
                                   encoding="utf-8")
    except Exception:
        pass
