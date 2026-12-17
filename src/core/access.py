"""Public-split session authentication, host guards and path redaction.

The Studio is normally launched on the lab workstation behind a tunnel. In
``TALOS_PUBLIC_MODE=true`` only ``POST /api/auth`` (login; registration only
when explicitly allowed) and ``GET /api/health`` are unauthenticated. Every
other route resolves the caller from a signed ``Authorization: Bearer`` token.

Local mode keeps the same Bearer-token contract; the offline test suite
installs a dependency override (see ``tests/conftest.py``) so legacy fixtures
written before session tokens keep exercising their user-scoped payloads.
"""

from __future__ import annotations

import collections
import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Deque, Dict, Optional, Tuple

from fastapi import Depends, HTTPException, Request

from .agent.identity import (
    AgentIdError,
    validate_project_id,
    validate_user_id,
)
from ..paths import PROJECT_ROOT

_TRUTHY = {"1", "true", "yes", "on", "y"}
_FALSY = {"0", "false", "no", "off", "n"}

#: Login throttling: failures inside the window lock a (key) briefly.
_LOGIN_WINDOW_SECONDS = 300.0
_LOGIN_MAX_FAILURES_PER_KEY = 5
_LOGIN_MAX_FAILURES_PER_IP = 20
_login_failures: Dict[str, Deque[float]] = collections.defaultdict(
    collections.deque)
_login_lock = threading.Lock()


def is_public_mode() -> bool:
    """True when ``TALOS_PUBLIC_MODE`` requests the hardened public split."""
    raw = os.environ.get("TALOS_PUBLIC_MODE", "")
    return str(raw).strip().lower() in _TRUTHY


def allow_registration() -> bool:
    """Whether ``POST /api/auth`` may create accounts.

    Local mode defaults to allowed; public mode defaults to disabled unless
    ``TALOS_ALLOW_REGISTRATION=true`` is set explicitly.
    """
    raw = os.environ.get("TALOS_ALLOW_REGISTRATION")
    if raw is None or not str(raw).strip():
        return not is_public_mode()
    return str(raw).strip().lower() in _TRUTHY


def public_spa_enabled() -> bool:
    """Whether public mode should serve the SPA from this backend.

    Default false keeps the original split where a static host serves the
    frontend. Set ``TALOS_PUBLIC_SPA=true`` when a reverse proxy sends the
    whole public site path to this process; API authentication and host
    guards remain in force either way.
    """
    raw = os.environ.get("TALOS_PUBLIC_SPA", "")
    return str(raw).strip().lower() in _TRUTHY


def _required_public_secret() -> None:
    secret = os.environ.get("TALOS_SESSION_SECRET", "")
    if len(secret.encode("utf-8")) < 32:
        raise RuntimeError(
            "TALOS_SESSION_SECRET must be set to at least 32 bytes when "
            "TALOS_PUBLIC_MODE=true")


def validate_public_mode_env() -> None:
    """Fail-closed startup check for public mode (called from app.py)."""
    if is_public_mode():
        _required_public_secret()


def _extract_bearer(request: Request) -> str:
    header = request.headers.get("authorization", "")
    if not header:
        return ""
    scheme, _, token = header.partition(" ")
    if scheme.casefold() != "bearer":
        return ""
    return token.strip()


def _validate_project_fields(value: Any) -> None:
    if value is None:
        return
    if not isinstance(value, str):
        raise HTTPException(status_code=403, detail="Invalid project id.")
    if not value.strip():
        return
    try:
        validate_project_id(value)
    except AgentIdError as exc:
        raise HTTPException(
            status_code=403, detail="Invalid project id.") from exc


async def _validate_request_project_ids(request: Request) -> None:
    """Validate any ``project_id`` carried in query/body at the trust boundary."""
    _validate_project_fields(request.query_params.get("project_id"))
    ctype = request.headers.get("content-type", "").lower()
    if "application/json" in ctype:
        try:
            raw = await request.body()
            data = json.loads(raw) if raw else None
        except (ValueError, UnicodeDecodeError):
            data = None
        if isinstance(data, dict):
            _validate_project_fields(data.get("project_id"))
    elif ctype.startswith("application/x-www-form-urlencoded"):
        try:
            form = await request.form()
            _validate_project_fields(form.get("project_id"))
        except Exception:  # noqa: BLE001 — body parsing is the route's job
            pass


async def current_user(request: Request) -> str:
    """Resolve and verify the session user from ``Authorization: Bearer``.

    Client-supplied ``user_id`` fields are never trusted: the returned value
    is the token's ``sub`` validated as a path component. Any invalid,
    expired or missing token is a 401 with a Bearer challenge.
    """
    token = _extract_bearer(request)
    if not token:
        raise HTTPException(
            status_code=401, detail="Authentication required.",
            headers={"WWW-Authenticate": "Bearer"})
    try:
        from src.auth_keys import verify_session_token
        claims = verify_session_token(token)
    except Exception:  # noqa: BLE001 — misconfigured secret is not a 500 leak
        claims = None
    if not claims:
        raise HTTPException(
            status_code=401, detail="Invalid or expired session.",
            headers={"WWW-Authenticate": "Bearer"})
    try:
        user_id = validate_user_id(str(claims.get("sub") or ""))
    except AgentIdError as exc:
        raise HTTPException(
            status_code=401, detail="Invalid or expired session.",
            headers={"WWW-Authenticate": "Bearer"}) from exc
    await _validate_request_project_ids(request)
    return user_id


def host_only_user(session_user: str = Depends(current_user)) -> str:
    """Authenticated identity for host-bound routes.

    In public mode these routes (shell/terminal, host file-manager reveal,
    global telemetry, raw ingestion) are disabled with 403.
    """
    if is_public_mode():
        raise HTTPException(
            status_code=403,
            detail="This endpoint is disabled in public mode.")
    return session_user


def resolve_verified_project(user_id: str, project_id: str) -> Path:
    """Resolve one project root strictly inside the verified user's folder.

    Raises HTTP 403 when either id is invalid or the resolved path leaves
    ``data/users/<user_id>/projects``.
    """
    try:
        clean_user = validate_user_id(user_id)
        clean_project = validate_project_id(project_id)
    except AgentIdError as exc:
        raise HTTPException(status_code=403, detail="Invalid project path.") from exc
    from src.config import config as engine_config

    users_root = (Path(engine_config.project_root) / "data" / "users"
                  / clean_user / "projects")
    try:
        root = users_root.resolve()
        target = (users_root / clean_project).resolve()
    except OSError as exc:
        raise HTTPException(status_code=403, detail="Invalid project path.") from exc
    if target != root and root not in target.parents:
        raise HTTPException(status_code=403, detail="Invalid project path.")
    return target


# ── Login throttling ────────────────────────────────────────────────────────

def _prune(bucket: Deque[float], now: float) -> None:
    cutoff = now - _LOGIN_WINDOW_SECONDS
    while bucket and bucket[0] < cutoff:
        bucket.popleft()


def login_throttle_remaining(ip: str, username: str) -> int:
    """Seconds until the caller may retry, or 0 when not throttled."""
    now = time.monotonic()
    keys = [f"user:{ip}:{username.strip().casefold()}", f"ip:{ip}"]
    with _login_lock:
        for key in keys:
            bucket = _login_failures.get(key)
            if not bucket:
                continue
            _prune(bucket, now)
            limit = (_LOGIN_MAX_FAILURES_PER_IP
                     if key.startswith("ip:") else
                     _LOGIN_MAX_FAILURES_PER_KEY)
            if len(bucket) >= limit:
                retry = int(_LOGIN_WINDOW_SECONDS - (now - bucket[-1])) + 1
                return max(1, retry)
    return 0


def record_login_attempt(ip: str, username: str, *, ok: bool) -> None:
    """Record one login outcome; a success clears that key's failures."""
    now = time.monotonic()
    user_key = f"user:{ip}:{username.strip().casefold()}"
    ip_key = f"ip:{ip}"
    with _login_lock:
        if ok:
            _login_failures.pop(user_key, None)
            _login_failures.pop(ip_key, None)
            return
        for key in (user_key, ip_key):
            bucket = _login_failures[key]
            _prune(bucket, now)
            bucket.append(now)


# ── Error redaction for public mode ─────────────────────────────────────────

def redact_host_paths(text: str) -> str:
    """Replace host absolute project/home paths in a message when public."""
    if not text or not is_public_mode():
        return text
    replacements = []
    for candidate in (str(PROJECT_ROOT), str(PROJECT_ROOT.resolve())):
        if candidate:
            replacements.append(candidate)
    try:
        from src.config import config as engine_config
        cfg_root = Path(engine_config.project_root)
        replacements.extend([str(cfg_root), str(cfg_root.resolve())])
    except Exception:  # noqa: BLE001 — redaction must never fail
        pass
    home = str(Path.home())
    if home and home != "/":
        replacements.append(home)
    result = text
    for needle in sorted(set(replacements), key=len, reverse=True):
        result = result.replace(needle, ".")
    return result


def sanitize_error(error: Any) -> str:
    return redact_host_paths(str(error))


def _public_spa_static_request(scope: Dict[str, Any]) -> bool:
    """Whether a public-mode non-API request may reach the SPA mount."""
    if not public_spa_enabled():
        return False
    return str(scope.get("method") or "GET").upper() in ("GET", "HEAD")


class PublicPathSanitizeMiddleware:
    """ASGI middleware that scrubs host paths from public-mode JSON errors.

    Only ``application/json`` responses are buffered and rewritten; NDJSON
    streams pass through untouched (the heartbeat wrapper redacts stream
    lines separately).
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope.get("type") != "http" or not is_public_mode():
            await self.app(scope, receive, send)
            return

        # In public mode the API is the default surface; with
        # TALOS_PUBLIC_SPA=true the reverse-proxied SPA and /lib assets may
        # also pass through. Interactive docs and the OpenAPI schema remain
        # unregistered in public mode either way.
        path = str(scope.get("path") or "")
        if not path.startswith("/api/") and not _public_spa_static_request(scope):
            body = b'{"detail":"Not Found"}'
            await send({
                "type": "http.response.start",
                "status": 404,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode("ascii")),
                ],
            })
            await send({"type": "http.response.body", "body": body,
                        "more_body": False})
            return

        start_message: Optional[Dict[str, Any]] = None
        chunks: list[bytes] = []
        passthrough = False

        async def _send(message):
            nonlocal start_message, passthrough
            kind = message.get("type")
            if kind == "http.response.start":
                raw_headers = list(message.get("headers") or [])
                content_type = ""
                for key, value in raw_headers:
                    if key.lower() == b"content-type":
                        content_type = value.decode("latin-1", "replace")
                        break
                if content_type.startswith("application/json"):
                    start_message = dict(message)
                    start_message["headers"] = raw_headers
                else:
                    passthrough = True
                    await send(message)
                return
            if kind == "http.response.body":
                if passthrough:
                    await send(message)
                    return
                body = message.get("body", b"")
                if body:
                    chunks.append(body)
                if message.get("more_body", False):
                    return
                raw = b"".join(chunks)
                try:
                    cleaned = redact_host_paths(raw.decode("utf-8")).encode("utf-8")
                except UnicodeDecodeError:
                    cleaned = raw
                if start_message is not None:
                    headers = [
                        (k, v) for k, v in start_message.get("headers", [])
                        if k.lower() != b"content-length"
                    ]
                    headers.append((b"content-length", str(len(cleaned)).encode("ascii")))
                    start_message["headers"] = headers
                    await send(start_message)
                await send({"type": "http.response.body",
                            "body": cleaned, "more_body": False})
                return
            await send(message)

        await self.app(scope, receive, _send)


def authorize_owner(request: Request, owner: str, user: str) -> None:
    """Refuse access to a live run/job owned by another user.

    The legacy-test dependency override marks requests with
    ``request.state.legacy_auth``; those fixtures predate session tokens and
    did not attach a user id to control requests.
    """
    if not owner or owner == user:
        return
    if getattr(request.state, "legacy_auth", False):
        return
    raise HTTPException(
        status_code=403, detail="Not authorized for this resource.")


def cors_origins() -> list[str]:
    """Exact CORS origins from ``TALOS_CORS_ORIGINS`` (comma-separated).

    A literal ``*`` is ignored: the public split uses an exact allowlist.
    """
    return [
        origin.strip()
        for origin in os.environ.get("TALOS_CORS_ORIGINS", "").split(",")
        if origin.strip() and origin.strip() != "*"
    ]


def _studio_cors_middleware():
    """Lazily build a CORSMiddleware whose allowlist reads the env per request."""
    from starlette.middleware.cors import CORSMiddleware

    class StudioCORSMiddleware(CORSMiddleware):
        def is_allowed_origin(self, origin: str) -> bool:
            origins = cors_origins()
            if origin in origins:
                return True
            # Never read "*" from the env as a wildcard allowlist.
            return super().is_allowed_origin(origin)

    return StudioCORSMiddleware


StudioCORSMiddleware = _studio_cors_middleware()
