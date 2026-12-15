"""
Lightweight authentication — user registration, login, and project listing.

Credentials are stored as ``.credentials.json`` inside each user directory
under ``data/users/{username}/``.  No external database required.

[VENDORED PATCH] Passwords are hashed with salted PBKDF2-HMAC-SHA256
(constant-time verified). Legacy unsalted SHA-256 records remain readable and
are transparently upgraded on the next successful login. Usernames are
validated as single path components before touching the filesystem.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
from pathlib import Path
from typing import List, Tuple

from src.config import config

USERS_DIR = config.project_root / "data" / "users"

# [VENDORED PATCH] The per-user folder skeleton (documents/graphs/input/notes)
# was removed on purpose. Users start with an empty account folder and create
# only the files and folders they need (the Studio's file explorer does so on
# demand); writes ensure their own parent directories exist.

_USERNAME_RE = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,79}\Z")
_PBKDF2_ALGO = "pbkdf2_sha256"
_PBKDF2_ITERATIONS = 600_000
_SALT_BYTES = 16
INVALID_CREDENTIALS = "Invalid username or password."


def _valid_username(username: object) -> bool:
    if not isinstance(username, str):
        return False
    if username in (".", ".."):
        return False
    if any(ch in username for ch in ("/", "\\", "\x00")):
        return False
    return bool(_USERNAME_RE.fullmatch(username))


def _hash_password_legacy(password: str) -> str:
    return hashlib.sha256(password.encode("utf-8")).hexdigest()


def _hash_password(password: str) -> str:
    """Return a salted PBKDF2-HMAC-SHA256 hash string."""
    salt = secrets.token_hex(_SALT_BYTES)
    derived = hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), bytes.fromhex(salt),
        _PBKDF2_ITERATIONS)
    return f"{_PBKDF2_ALGO}${_PBKDF2_ITERATIONS}${salt}${derived.hex()}"


def _verify_password(password: str, stored: str) -> Tuple[bool, bool]:
    """Verify *password* against *stored*.

    Returns ``(ok, needs_upgrade)``. Recognises the current PBKDF2 format and
    the legacy unsalted SHA-256 hex digest, so existing accounts keep working
    while their next successful login rewrites the record.
    """
    if not isinstance(stored, str) or not stored:
        return False, False
    if stored.startswith(_PBKDF2_ALGO + "$"):
        try:
            _algo, iterations, salt, expected = stored.split("$", 3)
            derived = hashlib.pbkdf2_hmac(
                "sha256", password.encode("utf-8"), bytes.fromhex(salt),
                int(iterations))
        except (ValueError, TypeError):
            return False, False
        return hmac.compare_digest(derived.hex(), expected), False
    if len(stored) == 64 and all(c in "0123456789abcdef" for c in stored):
        candidate = _hash_password_legacy(password)
        if hmac.compare_digest(candidate, stored):
            return True, True
        return False, False
    return False, False


def _write_credentials(creds_file: Path, username: str, password: str) -> None:
    payload = json.dumps({
        "username": username,
        "password": _hash_password(password),
    })
    creds_file.parent.mkdir(parents=True, exist_ok=True)
    temp = creds_file.with_name(
        f".{creds_file.name}.{secrets.token_hex(4)}.tmp")
    temp.write_text(payload, encoding="utf-8")
    os.replace(temp, creds_file)


def register_user(username: str, password: str) -> Tuple[bool, str]:
    """Create a new user account.  Returns (success, message)."""
    if not username or not password:
        return False, "Username and password cannot be empty."
    if not _valid_username(username):
        return False, (
            "Username must be 1-80 characters of letters, digits, '_', '-' "
            "or '.'.")

    user_dir = USERS_DIR / username
    if user_dir.exists():
        return False, "Username already exists."

    _write_credentials(user_dir / ".credentials.json", username, password)
    return True, f"Welcome, {username}! Account created successfully."


def authenticate_user(username: str, password: str) -> Tuple[bool, str]:
    """Verify credentials.  Returns (success, message).

    Every failure — unknown account, malformed username, unreadable record,
    wrong password — returns the same generic message to avoid enumeration.
    """
    if not _valid_username(username) or not isinstance(password, str):
        return False, INVALID_CREDENTIALS
    user_dir = USERS_DIR / username
    creds_file = user_dir / ".credentials.json"
    if not creds_file.is_file():
        return False, INVALID_CREDENTIALS
    try:
        creds = json.loads(creds_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False, INVALID_CREDENTIALS
    stored = creds.get("password") if isinstance(creds, dict) else None
    ok, needs_upgrade = _verify_password(password, str(stored or ""))
    if not ok:
        return False, INVALID_CREDENTIALS
    if needs_upgrade:
        try:
            _write_credentials(creds_file, username, password)
        except OSError:
            # A read-only record must not turn a valid login into a failure;
            # it will simply upgrade on a writable attempt later.
            pass
    return True, "Login successful."


def set_password(username: str, password: str) -> Tuple[bool, str]:
    """Set a new password for an existing account (operator CLI helper)."""
    if not _valid_username(username):
        return False, "Invalid username."
    if not password:
        return False, "Password cannot be empty."
    creds_file = USERS_DIR / username / ".credentials.json"
    if not creds_file.is_file():
        return False, f"User '{username}' does not exist."
    try:
        _write_credentials(creds_file, username, password)
    except OSError as exc:
        return False, f"Could not update credentials: {exc}"
    return True, f"Password updated for {username}."


def list_user_projects(username: str) -> List[str]:
    """Return a sorted list of project directory names for *username*."""
    if not _valid_username(username):
        return []
    projects_dir = USERS_DIR / username / "projects"
    if not projects_dir.exists():
        return []
    return sorted(p.name for p in projects_dir.iterdir() if p.is_dir())


def create_project(username: str, project_name: str) -> Tuple[bool, str]:
    """Create a new project directory for *username*.  Returns (success, message)."""
    if not _valid_username(username):
        return False, "Invalid username."
    if not project_name.strip():
        return False, "Project name cannot be empty."

    safe = project_name.strip().replace(" ", "_").lower()
    proj_dir = USERS_DIR / username / "projects" / safe
    if proj_dir.exists():
        return False, f"Project '{safe}' already exists."

    # [VENDORED PATCH] A project is just its folder; no identical skeleton
    # subdirectories (documents/notes/graphs) are pre-created.
    proj_dir.mkdir(parents=True, exist_ok=True)
    return True, safe
