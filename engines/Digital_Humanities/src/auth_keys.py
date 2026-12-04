"""
User-scoped API key manager — save, load, resolve, and mask personal keys
stored inside ``data/users/{uid}/settings.json``.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, Optional

from src.config import config, is_deepseek_endpoint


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


def resolve_llm_api_key(user_id: str, provider: str = "") -> str:
    """Resolve the credential for the active LLM provider.

    ``LLM_API_KEY`` is the generic key for any OpenAI-compatible endpoint
    (the lab's vLLM servers by default).  The legacy ``DEEPSEEK_KEY`` is a
    provider-specific credential and is only honoured when the configured
    endpoint is the public DeepSeek API — otherwise a key saved for that API
    would be sent to the lab server and every call would fail with 401.
    The server-wide ``config.llm_api_key`` is the final fallback.
    """
    provider = (provider or resolve_llm_provider(user_id)
                or config.llm_provider or "deepseek").strip().lower()
    if provider == "hf":
        # The Hub has its own credential; never send the lab/DeepSeek key
        # there.  An empty result is an honest "no HF token configured".
        return resolve_api_key(user_id, "HF_TOKEN") or config.hf_token

    active_key = resolve_api_key(user_id, "LLM_API_KEY")
    if active_key:
        return active_key
    on_deepseek = is_deepseek_endpoint(config.llm_base_url)
    if on_deepseek:
        return (resolve_api_key(user_id, "DEEPSEEK_KEY")
                or config.llm_api_key)
    # A DEEPSEEK_KEY loaded from .env (not exported to os.environ) is still
    # provider-specific: never send it to the lab server.
    if getattr(config, "llm_api_key_source", "") == "DEEPSEEK_KEY":
        return ""
    return config.llm_api_key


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
