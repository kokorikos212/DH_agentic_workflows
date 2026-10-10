"""
User-scoped API key manager — save, load, resolve, and mask personal keys
stored inside ``data/users/{uid}/settings.json``.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, Optional

from src.config import config


def get_user_settings_path(user_id: str) -> Path:
    """Absolute path to the user's ``settings.json`` inside the enclave."""
    user_dir = config.project_root / "data" / "users" / user_id
    user_dir.mkdir(parents=True, exist_ok=True)
    return user_dir / "settings.json"


def load_user_keys(user_id: str) -> Dict[str, str]:
    """Load saved API keys for *user_id*."""
    if not user_id:
        return {}
    sf = get_user_settings_path(user_id)
    if sf.exists():
        try:
            return json.loads(sf.read_text(encoding="utf-8")).get("api_keys", {})
        except Exception:
            return {}
    return {}


def save_user_keys(user_id: str, keys: Dict[str, str]) -> str:
    """Merge *keys* into the user's settings and persist.

    Empty values are treated as removals.  Values starting with ``"••••"``
    (masked) are ignored so the UI doesn't overwrite with placeholders.
    """
    if not user_id:
        return "Error: No active user session."

    sf = get_user_settings_path(user_id)
    data: dict = {}
    if sf.exists():
        try:
            data = json.loads(sf.read_text(encoding="utf-8"))
        except Exception:
            data = {}

    current = data.get("api_keys", {})
    for k, v in keys.items():
        if v and v.strip() and not v.startswith("••••"):
            current[k] = v.strip()
        elif v == "":
            current.pop(k, None)

    data["api_keys"] = current
    sf.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return "✅ API keys updated successfully!"


def resolve_api_key(user_id: str, key_name: str) -> str:
    """Resolve a key: user-saved → system env → empty string."""
    if user_id:
        uk = load_user_keys(user_id)
        if uk.get(key_name):
            return uk[key_name]
    return os.getenv(key_name, "")


# ── LLM provider preference ─────────────────────────────────────────────────


def save_llm_provider(user_id: str, provider: str) -> str:
    """Persist the user's LLM provider preference in ``settings.json``."""
    if not user_id:
        return "Error: No active user session."
    provider = (provider or "").strip().lower()
    if provider not in ("deepseek", "hf"):
        return f"Error: Unknown provider {provider!r} (expected 'deepseek' or 'hf')."

    sf = get_user_settings_path(user_id)
    data: dict = {}
    if sf.exists():
        try:
            data = json.loads(sf.read_text(encoding="utf-8"))
        except Exception:
            data = {}
    data["llm_provider"] = provider
    sf.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return f"✅ LLM provider set to '{provider}'."


def resolve_llm_provider(user_id: str) -> str:
    """Resolve the LLM provider: user-saved → env → ``"deepseek"`` default."""
    if user_id:
        sf = get_user_settings_path(user_id)
        if sf.exists():
            try:
                saved = json.loads(sf.read_text(encoding="utf-8")).get("llm_provider")
            except Exception:
                saved = None
            if saved in ("deepseek", "hf"):
                return saved
    return os.getenv("LLM_PROVIDER", "deepseek").strip().lower() or "deepseek"


def mask_key(key_val: str) -> str:
    """Return a masked version safe for UI display."""
    if not key_val:
        return ""
    if len(key_val) <= 8:
        return "••••••••"
    return key_val[:4] + "••••••••" + key_val[-4:]
