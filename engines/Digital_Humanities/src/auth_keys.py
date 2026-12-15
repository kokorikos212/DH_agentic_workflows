"""
User-scoped API key manager — save, load, resolve, and mask personal keys
stored inside ``data/users/{uid}/settings.json``.
"""

from __future__ import annotations

import argparse
import base64
import getpass
import hashlib
import hmac
import json
import os
import secrets
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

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

# ── Signed session tokens (stdlib HMAC-SHA256) ──────────────────────────────

SESSION_TTL_DEFAULT = 43200
_SESSION_SECRET_MIN_BYTES = 32
_DEV_SECRET: Optional[bytes] = None


def _public_mode() -> bool:
    raw = os.environ.get("TALOS_PUBLIC_MODE", "")
    return str(raw).strip().lower() in {"1", "true", "yes", "on"}


def session_ttl_seconds() -> int:
    """Token lifetime in seconds (``TALOS_SESSION_TTL_SECONDS``, default 12h)."""
    raw = os.environ.get("TALOS_SESSION_TTL_SECONDS", "").strip()
    if not raw:
        return SESSION_TTL_DEFAULT
    try:
        value = int(raw)
    except ValueError:
        return SESSION_TTL_DEFAULT
    return value if value > 0 else SESSION_TTL_DEFAULT


def _dev_secret_path() -> Path:
    """Where a local-mode development secret is persisted for sibling tools."""
    logs_dir = os.environ.get("TALOS_LOGS_DIR", "").strip()
    base = Path(logs_dir) if logs_dir else (Path(config.project_root) / "logs")
    return base / ".session_secret"


def _session_secret(secret: Optional[str] = None) -> bytes:
    """Return the signing secret; in public mode a strong env secret is required.

    In local/development mode without ``TALOS_SESSION_SECRET`` a random
    secret is generated and persisted under ``logs/.session_secret`` (0600)
    so the MCP operator process, which authenticates its loopback Studio
    calls, signs with the same key across a restart.
    """
    global _DEV_SECRET
    raw = secret if secret is not None else os.environ.get("TALOS_SESSION_SECRET", "")
    if raw:
        return raw.encode("utf-8")
    if _public_mode():
        raise RuntimeError(
            "TALOS_SESSION_SECRET is required when TALOS_PUBLIC_MODE=true")
    if _DEV_SECRET is not None:
        return _DEV_SECRET
    path = _dev_secret_path()
    try:
        if path.is_file():
            stored = path.read_text(encoding="utf-8").strip()
            if len(stored.encode("utf-8")) >= 32:
                _DEV_SECRET = stored.encode("utf-8")
                return _DEV_SECRET
        if path.exists():
            path.unlink()
        path.parent.mkdir(parents=True, exist_ok=True)
        generated = secrets.token_hex(32)
        path.write_text(generated, encoding="utf-8")
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass
        _DEV_SECRET = generated.encode("utf-8")
        return _DEV_SECRET
    except OSError:
        _DEV_SECRET = secrets.token_bytes(32)
        return _DEV_SECRET


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(value: str) -> bytes:
    padding = "=" * (-len(value) % 4)
    return base64.urlsafe_b64decode(value + padding)


def _b64url_decode_canonical(value: str) -> bytes:
    """Decode and refuse non-canonical trailing padding bits."""
    decoded = _b64url_decode(value)
    if _b64url_encode(decoded) != value:
        raise ValueError("non-canonical base64url")
    return decoded


def create_session_token(username: str, *, ttl_seconds: Optional[int] = None,
                         secret: Optional[str] = None) -> str:
    """Return a signed ``base64url(payload).base64url(HMAC-SHA256)`` token."""
    if not isinstance(username, str) or not username.strip():
        raise ValueError("username must be a non-empty string")
    issued_at = int(time.time())
    ttl = int(session_ttl_seconds() if ttl_seconds is None else ttl_seconds)
    payload = {
        "sub": username.strip(),
        "iat": issued_at,
        "exp": issued_at + ttl,
    }
    body = json.dumps(payload, separators=(",", ":"), sort_keys=True,
                      ensure_ascii=False).encode("utf-8")
    body_b64 = _b64url_encode(body)
    sig = hmac.new(_session_secret(secret), body_b64.encode("ascii"),
                   hashlib.sha256).digest()
    return f"{body_b64}.{_b64url_encode(sig)}"


def issue_session_token(username: str, *, ttl_seconds: Optional[int] = None,
                        secret: Optional[str] = None) -> Dict[str, Any]:
    """Return the login payload: token, username, expires_at and ttl."""
    ttl = int(session_ttl_seconds() if ttl_seconds is None else ttl_seconds)
    token = create_session_token(username, ttl_seconds=ttl, secret=secret)
    now = int(time.time())
    return {
        "token": token,
        "username": username.strip(),
        "expires_at": now + ttl,
        "expires_in": ttl,
    }


def verify_session_token(token: str, *, secret: Optional[str] = None
                         ) -> Optional[Dict[str, Any]]:
    """Verify signature and expiry; return the claims dict or ``None``."""
    if not isinstance(token, str) or token.count(".") != 1:
        return None
    body_b64, sig_b64 = token.split(".", 1)
    if not body_b64 or not sig_b64:
        return None
    try:
        expected = hmac.new(_session_secret(secret),
                            body_b64.encode("ascii"),
                            hashlib.sha256).digest()
        supplied = _b64url_decode_canonical(sig_b64)
    except Exception:  # noqa: BLE001 — malformed base64/secret is invalid
        return None
    if not hmac.compare_digest(expected, supplied):
        return None
    try:
        claims = json.loads(
            _b64url_decode_canonical(body_b64).decode("utf-8"))
    except Exception:  # noqa: BLE001
        return None
    if not isinstance(claims, dict):
        return None
    sub = claims.get("sub")
    exp = claims.get("exp")
    if not isinstance(sub, str) or not sub.strip():
        return None
    if isinstance(exp, bool) or not isinstance(exp, (int, float)):
        return None
    if float(exp) <= time.time():
        return None
    return claims


def _cli_password(args: argparse.Namespace, *, confirm_new: bool = False
                  ) -> Optional[str]:
    """Resolve a password from --password, env, stdin (pipe) or getpass."""
    password = getattr(args, "password", None)
    if password is not None:
        return password
    password = os.environ.get("TALOS_CREATE_USER_PASSWORD")
    if password is not None:
        return password
    if not sys.stdin.isatty():
        try:
            lines = [line.rstrip("\r\n") for line in sys.stdin.read().splitlines()]
        except OSError:
            lines = []
        if lines:
            password = lines[0]
            if len(lines) > 1 and lines[1] and lines[1] != password:
                print("Passwords do not match.", file=sys.stderr)
                return None
            return password
        print("Provide --password, TALOS_CREATE_USER_PASSWORD, or pipe the "
              "password on stdin.", file=sys.stderr)
        return None
    prompt = "New password: " if confirm_new else "Password: "
    password = getpass.getpass(prompt)
    confirm = getpass.getpass("Confirm password: ")
    if password != confirm:
        print("Passwords do not match.", file=sys.stderr)
        return None
    return password


#: Short aliases for callers that use the simpler names.
create_token = create_session_token
verify_token = verify_session_token


def create_user_cli(args: argparse.Namespace) -> int:
    """``create-user`` CLI handler (pre-provisions an account)."""
    from src.auth import register_user

    password = _cli_password(args, confirm_new=True)
    if password is None:
        return 2
    ok, message = register_user(args.username, password)
    print(message)
    return 0 if ok else 1


def reset_password_cli(args: argparse.Namespace) -> int:
    from src.auth import set_password

    password = _cli_password(args, confirm_new=True)
    if password is None:
        return 2
    ok, message = set_password(args.username, password)
    print(message)
    return 0 if ok else 1


def _cli(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m src.auth_keys",
        description="Talos account and session helper")
    sub = parser.add_subparsers(dest="command", required=True)
    create = sub.add_parser("create-user",
                            help="create an account without open registration")
    create.add_argument("username")
    create.add_argument("--password", default=None)
    reset = sub.add_parser("reset-password",
                           help="set a new password for an existing account")
    reset.add_argument("username")
    reset.add_argument("--password", default=None)
    args = parser.parse_args(argv)
    if args.command == "create-user":
        return create_user_cli(args)
    if args.command == "reset-password":
        return reset_password_cli(args)
    parser.error("unknown command")
    return 2


if __name__ == "__main__":
    raise SystemExit(_cli())
