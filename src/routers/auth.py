"""Account, project, key-vault and sandbox-listing endpoints.

Also hosts the one-time user-data migrations (skeleton backfill and the
legacy CWD-relative settings path) invoked at app bootstrap.
"""

import logging
from typing import Any, Dict

from fastapi import APIRouter, Body, Query

from ..paths import PROJECT_ROOT
from ..services.ingest_service import safe_list_dir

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
def api_files(user_id: str = Query(""), project_id: str = Query("")):
    df = safe_list_dir(user_id, project_id)
    return {"ok": True, "columns": list(df.columns), "rows": df.fillna("").values.tolist()}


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
