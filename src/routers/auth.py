"""Account, project, key-vault and sandbox-listing endpoints.

Also hosts the one-time user-data migrations (skeleton backfill and the
legacy CWD-relative settings path) invoked at app bootstrap.
"""

import logging
import os
import tempfile
import zipfile
from pathlib import Path
from typing import Any, Dict

from fastapi import APIRouter, Body, HTTPException, Query
from fastapi.responses import FileResponse
from starlette.background import BackgroundTask

from ..paths import PROJECT_ROOT
from ..core.ingestion.service import (
    SandboxPathError,
    read_sandbox_file,
    resolve_sandbox_path,
    safe_list_dir,
)

logger = logging.getLogger("talos.routers.auth")

router = APIRouter()

# The pipeline/agent resolve "DEEPSEEK_KEY" / "HF_TOKEN"; the UI vault uses
# friendly names, so map them before persisting.
_KEY_NAME_MAP = {"deepseek": "DEEPSEEK_KEY", "hf": "HF_TOKEN"}


@router.post("/api/auth")
def api_auth(payload: Dict[str, Any] = Body(...)):
    from src.auth import authenticate_user, list_user_projects, register_user

    action = payload.get("action", "login")
    username = payload.get("username", "")
    password = payload.get("password", "")
    if action == "register":
        ok, msg = register_user(username, password)
        return {"ok": ok, "message": msg}
    ok, msg = authenticate_user(username, password)
    if ok:
        return {"ok": True, "message": msg, "projects": list_user_projects(username)}
    return {"ok": False, "message": msg}


@router.post("/api/projects")
def api_projects(payload: Dict[str, Any] = Body(...)):
    from src.auth import create_project, list_user_projects

    user_id = payload.get("user_id", "")
    action = payload.get("action", "list")
    if action == "create":
        ok, msg = create_project(user_id, payload.get("project_name", ""))
        return {"ok": ok, "message": msg, "projects": list_user_projects(user_id)}
    return {"ok": True, "projects": list_user_projects(user_id)}


@router.get("/api/files")
def api_files(user_id: str = Query(""), project_id: str = Query(""),
              rel_path: str = Query("")):
    """List the project sandbox (root by default, or a subdirectory).

    Non-recursive: ``rel_path=documents`` returns the transcript Markdown
    files that the ingestion pipeline writes.
    """
    df = safe_list_dir(user_id, project_id, rel_path)
    return {"ok": True, "columns": list(df.columns), "rows": df.fillna("").values.tolist()}


@router.get("/api/files/read")
def api_read_file(user_id: str = Query(""), project_id: str = Query(""),
                  rel_path: str = Query("")):
    """Serve a text file from inside the project sandbox.

    The read is confined to the caller's project root — ``..`` segments,
    absolute paths and symlinks escaping the sandbox are rejected by
    ``core.ingestion.service.read_sandbox_file``. This is what lets the
    Studio load a freshly transcribed document into the corpus buffer
    without a manual copy-paste.
    """
    return read_sandbox_file(user_id, project_id, rel_path)


@router.get("/api/files/download")
def api_download_file(user_id: str = Query(""), project_id: str = Query(""),
                      rel_path: str = Query("")):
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
                     rel_path: str = Query("")):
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


@router.post("/api/keys")
def api_save_keys(payload: Dict[str, Any] = Body(...)):
    from src.auth_keys import save_llm_provider, save_user_keys

    user_id = payload.get("user_id", "")
    keys = {_KEY_NAME_MAP.get(str(k), str(k)): str(v)
            for k, v in payload.get("keys", {}).items() if v}
    msgs = []
    if keys:
        msgs.append(save_user_keys(user_id, keys))
    provider = payload.get("provider", "deepseek")
    msgs.append(save_llm_provider(user_id, provider))
    return {"ok": True, "message": " | ".join(msgs)}


@router.get("/api/keys")
def api_get_keys(user_id: str = Query("")):
    from src.auth_keys import load_user_keys, mask_key, resolve_llm_provider

    return {"ok": True,
            "keys": {k: mask_key(v) for k, v in load_user_keys(user_id).items()},
            "provider": resolve_llm_provider(user_id)}


def ensure_all_user_skeletons() -> None:
    """Idempotent backfill of the canonical per-user folder structure."""
    try:
        from src.auth import USERS_DIR, ensure_user_skeleton
        for child in USERS_DIR.iterdir():
            if child.is_dir() and not child.name.startswith("."):
                ensure_user_skeleton(child)
    except Exception:
        pass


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
