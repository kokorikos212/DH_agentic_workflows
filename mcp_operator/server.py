"""``talos-operator`` — an MCP server for the Talos discourse studio.

The server lets an MCP-compatible operator assistant (chat-gini, Claude Code,
Cursor, a Studio MCP client bridge, …) inspect and edit repository files,
search the workspace, run project commands, read studio health and persona
dossiers, ingest European Parliament speeches into a persona's memory, and
run Screen-2 NER/stylometry over speeches, topic slices or speaker pairs.

Run it with the project virtualenv::

    venv/bin/python -m mcp_operator.server                  # stdio (default)
    venv/bin/python -m mcp_operator.server \\
        --transport streamable-http --port 8765             # HTTP at /mcp

Design rules:

* Every filesystem path is confined to the project root; ``..`` and absolute
  paths outside the checkout are rejected.
* Every edit writes a sibling ``<name>.bak`` backup and appends a JSON line to
  ``logs/operator_audit.jsonl`` (the ``logs/`` root is git-ignored).
* Commands run through the shell in the project root. That is deliberately
  powerful: only expose this server to clients you trust, and keep the HTTP
  transport bound to loopback.
* Embedded Qdrant is single-writer, so commands that mention ``rag/qdrant``
  carry a warning while the studio is listening on port 7860. Memory searches
  and Screen-2 NLP bundles are routed through the Studio's loopback API when
  it is live, so this process neither opens a second writer nor loads a
  second copy of the embedding/reranking/stanza models.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import hmac
import importlib.util
import json
import os
import re
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Literal, Optional, Sequence, Tuple

import yaml
from mcp.server.fastmcp import FastMCP

from mcp_operator.sandbox import SandboxJail, is_forbidden_name

SERVER_NAME = "talos-operator"
DEFAULT_HTTP_PORT = 8765
STUDIO_PORT = 7860
STUDIO_BASE_URL = f"http://127.0.0.1:{STUDIO_PORT}"


def _load_lab_endpoints() -> Tuple[Dict[str, Any], ...]:
    """Lab endpoints from the engine's model-profile registry.

    The registry (``engines/Digital_Humanities/src/llm_profiles.py``) is the
    single place model endpoints are defined; loading it by path avoids
    binding the engine package just to report health.
    """
    profile_path = (Path(__file__).resolve().parent.parent
                    / "engines" / "Digital_Humanities" / "src"
                    / "llm_profiles.py")
    try:
        spec = importlib.util.spec_from_file_location(
            "talos_llm_profiles", profile_path)
        if spec is None or spec.loader is None:
            return ()
        module = importlib.util.module_from_spec(spec)
        # Python 3.10 dataclasses resolve annotations through sys.modules.
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
    except Exception:  # noqa: BLE001 — health degrades, server still serves
        return ()
    return tuple(
        {"name": profile.name, "url": profile.base_url}
        for profile in module.lab_deployment_profiles()
    )


LAB_ENDPOINTS: Tuple[Dict[str, Any], ...] = _load_lab_endpoints()

AUDIT_LOG_NAME = "operator_audit.jsonl"
MAX_READ_LINES = 2000
MAX_READ_BYTES = 25_000_000
MAX_SEARCH_FILES = 5000
MAX_SEARCH_MATCHES = 200
MAX_GREP_FILE_BYTES = 2_000_000
MAX_COMMAND_OUTPUT = 20_000
MAX_REPORT_LIMIT = 20

_AGENT_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}\Z")

#: Directories that are never searched, edited, or walked for reports. The
#: ``qdrant`` entry also covers an embedded store's binary segment files.
SKIP_DIRS = frozenset({
    ".git", ".hg", ".svn", "venv", ".venv", "env", "node_modules",
    "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache",
    "dist", "build", "coverage", "models", "qdrant",
})

#: ``.env`` keys safe to echo in the health resource. ``TALOS_*`` keys are
#: included automatically; explicit secrets are reduced to "set"/"unset".
SAFE_ENV_KEYS = frozenset({
    "APP_URL", "LLM_PROFILE", "LLM_BASE_URL", "LLM_MODEL", "LLM_THINKING",
    "ASR_MODEL",
})
SECRET_ENV_KEYS = frozenset({
    "LLM_API_KEY", "DEEPSEEK_KEY", "HF_TOKEN", "BRAVE_API_KEY",
    "GEMINI_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY",
    "TALOS_OPERATOR_TOKEN",
})


def _default_project_root() -> Path:
    """The checkout this server operates on.

    ``TALOS_OPERATOR_ROOT`` wins, then the app's ``TALOS_PROJECT_ROOT``, then
    the directory containing the ``mcp_operator`` package. Resolving from the
    package location keeps stdio launches independent of the client's cwd.
    """
    configured = (os.environ.get("TALOS_OPERATOR_ROOT")
                  or os.environ.get("TALOS_PROJECT_ROOT"))
    if configured:
        return Path(configured).expanduser().resolve()
    return Path(__file__).resolve().parent.parent


PROJECT_ROOT = _default_project_root()

_LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")
_LOG_LEVEL = os.environ.get("TALOS_OPERATOR_LOG_LEVEL", "INFO").upper()
if _LOG_LEVEL not in _LOG_LEVELS:
    _LOG_LEVEL = "INFO"


def _public_mode() -> bool:
    raw = os.environ.get("TALOS_PUBLIC_MODE", "")
    return str(raw).strip().lower() in {"1", "true", "yes", "on"}


def _sandbox_root() -> Optional[Path]:
    """The per-user project jail root when the public split is active."""
    raw = os.environ.get("TALOS_OPERATOR_SANDBOX_ROOT", "").strip()
    if not raw:
        return None
    return Path(raw).expanduser().resolve(strict=False)


def _jailed() -> bool:
    return _public_mode() or _sandbox_root() is not None


def _require_admin(tool_name: str) -> None:
    if _jailed():
        raise PermissionError(
            f"permission denied: tool '{tool_name}' is disabled in public "
            "sandbox mode")


def _root() -> Path:
    """The active filesystem root: sandbox jail in public mode, else repo."""
    sandbox = _sandbox_root()
    if sandbox is not None:
        return sandbox
    return Path(PROJECT_ROOT)


#: Tools that stay available inside the public SandboxJail.
SANDBOX_ALLOWED_TOOLS = frozenset({
    "read_project_file", "edit_project_file", "search_workspace",
})

#: Sensitive basenames never exposed inside the sandbox jail.
_SANDBOX_FORBIDDEN_NAMES = frozenset({
    ".credentials.json", "credentials.json", "settings.json",
    ".settings.json", ".env", "keys.json", "auth.json", "secrets.json",
})

#: Repository-root directories that are never addressable inside the jail.
_SANDBOX_FORBIDDEN_TOP_LEVEL = frozenset({
    "src", "engines", "docs", "scripts", "tests", "frontend", ".git",
    "venv", ".venv", "node_modules", "logs",
})


def _export_rag_env(env_file: Path) -> None:
    """Publish only ``TALOS_RAG_*`` from ``.env`` (the engine loader does not).

    The Studio does the same at boot.  Without it a local (Studio-down)
    memory search could use a different checkpoint/collection than the one
    the baseline was built with.  ``setdefault`` keeps an explicit shell
    value, and only the RAG prefix is ever exported.
    """
    try:
        lines = env_file.read_text(encoding="utf-8").splitlines()
    except OSError:
        return
    for line in lines:
        line = line.strip()
        if not line.startswith("TALOS_RAG_") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip())


_export_rag_env(_root() / ".env")


# ── Small shared helpers ────────────────────────────────────────────────────


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace(
        "+00:00", "Z")


def _relative(path: Path) -> str:
    """Render *path* relative to the project root when possible."""
    try:
        return str(path.resolve().relative_to(_root().resolve()))
    except (OSError, ValueError):
        return str(path)


def _clip(value: Any, limit: int) -> str:
    """Collapse whitespace and truncate a human-readable string."""
    text = " ".join(str(value or "").split())
    return text if len(text) <= limit else text[:limit - 1] + "…"


def _is_forbidden_name(name: str) -> bool:
    return is_forbidden_name(name)


def _resolve_inside_root(path: str) -> Path:
    """Resolve *path* against the active root and reject escapes.

    In the public SandboxJail every requested path must be relative, must not
    name a credential file, and must resolve (following symlinks) inside the
    user's project sandbox root.
    """
    sandbox = _sandbox_root()
    if _public_mode() and sandbox is None:
        raise PermissionError(
            "permission denied: no sandbox root is configured")
    if sandbox is not None:
        return SandboxJail(sandbox).resolve(str(path or "."))

    raw = Path(str(path or ".")).expanduser()
    candidate = raw if raw.is_absolute() else _root() / raw
    resolved = candidate.resolve(strict=False)
    root = _root().resolve()
    if resolved != root and root not in resolved.parents:
        raise ValueError(
            f"path escapes the project root ({root}): {path}")
    return resolved


def _is_skipped(path: Path) -> bool:
    if _jailed() and _is_forbidden_name(path.name):
        return True
    try:
        parts = path.resolve(strict=False).relative_to(
            _root().resolve()).parts
    except ValueError:
        parts = path.parts
    return any(part in SKIP_DIRS for part in parts)


def _url_host_port(url: str) -> Tuple[str, int]:
    """The host and TCP port a lab endpoint URL connects to."""
    parts = urllib.parse.urlsplit(url)
    host = parts.hostname or ""
    port = parts.port or (443 if parts.scheme == "https" else 80)
    return host, int(port)


def _probe_tcp(host: str, port: int,
               timeout: float = 0.75) -> Dict[str, Any]:
    """TCP-connect to *host*:*port* and report reachability."""
    started = time.monotonic()
    try:
        with socket.create_connection((host, int(port)), timeout=timeout):
            pass
    except OSError as exc:
        return {
            "reachable": False,
            "latency_ms": round((time.monotonic() - started) * 1000, 1),
            "error": str(exc),
        }
    return {
        "reachable": True,
        "latency_ms": round((time.monotonic() - started) * 1000, 1),
    }


def _studio_available(timeout: float = 0.25) -> bool:
    """True when this checkout's Studio is listening on its loopback port."""
    return bool(_probe_tcp("127.0.0.1", STUDIO_PORT, timeout=timeout)
                ["reachable"])


def _studio_signing_secret() -> str:
    """Resolve the session signing secret shared with the Studio process."""
    env = os.environ.get("TALOS_SESSION_SECRET", "").strip()
    if env:
        return env
    try:
        env_file = _root() / ".env"
        if env_file.is_file():
            for line in env_file.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line.startswith("TALOS_SESSION_SECRET="):
                    value = line.split("=", 1)[1].strip().strip("'\"")
                    if value:
                        return value
    except OSError:
        pass
    logs_dir = os.environ.get("TALOS_LOGS_DIR", "").strip()
    base = Path(logs_dir) if logs_dir else (_root() / "logs")
    try:
        secret_file = base / ".session_secret"
        if secret_file.is_file():
            value = secret_file.read_text(encoding="utf-8").strip()
            if len(value.encode("utf-8")) >= 32:
                return value
    except OSError:
        pass
    return ""


def _studio_session_token(user_id: str) -> str:
    """Mint a short-lived bearer token for the loopback Studio call."""
    secret = _studio_signing_secret()
    user = str(user_id or "").strip()
    if not secret or not user:
        return ""
    now = int(time.time())
    payload = {"sub": user, "iat": now, "exp": now + 3600}
    body = json.dumps(payload, separators=(",", ":"), sort_keys=True,
                      ensure_ascii=False).encode("utf-8")
    body_b64 = base64.urlsafe_b64encode(body).rstrip(b"=").decode("ascii")
    sig = hmac.new(secret.encode("utf-8"), body_b64.encode("ascii"),
                   hashlib.sha256).digest()
    sig_b64 = base64.urlsafe_b64encode(sig).rstrip(b"=").decode("ascii")
    return f"{body_b64}.{sig_b64}"


def _studio_post(path: str, payload: Dict[str, Any], *,
                 timeout: float = 180.0) -> Dict[str, Any]:
    """POST one JSON body to the Studio's loopback API.

    Used for work that must run where the embedded Qdrant clients and the
    loaded models already live: the MCP process must not open a second
    writer.  Only loopback is ever contacted. The call authenticates with a
    short-lived session token for the payload's owner when a signing secret
    is available.
    """
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
    owner = str(payload.get("user_id") or "").strip()
    if not owner:
        owner = _user_from_project(str(payload.get("project_dir") or ""))
    token = _studio_session_token(owner)
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(
        f"{STUDIO_BASE_URL}{path}",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        body = response.read()
    parsed = json.loads(body.decode("utf-8"))
    if not isinstance(parsed, dict):
        raise ValueError("Studio returned a non-object JSON response")
    return parsed


def _audit(entry: Dict[str, Any]) -> None:
    """Append one JSON line to ``logs/operator_audit.jsonl``.

    Tools can run on several worker threads, and a second transport may be a
    separate process, so the append goes through the project's locked JSONL
    writer.  The local fallback exists only for the bootstrap window in which
    ``talos_src`` cannot be loaded yet (for example a broken checkout); it
    still uses a blocking ``flock`` where available.
    """
    log_path = _root() / "logs" / AUDIT_LOG_NAME
    record = {"ts": _now(), **entry}
    try:
        _talos_src()
        from talos_src.core.jsonl import append_jsonl
    except Exception:  # noqa: BLE001 — auditing must never fail a tool
        append_jsonl = None
    if append_jsonl is not None:
        append_jsonl(log_path, record)
        _mirror_audit_to_run(record)
        return
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as handle:
        try:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        except (ImportError, OSError):
            pass
        handle.write(json.dumps(record, ensure_ascii=False,
                                default=str) + "\n")
    _mirror_audit_to_run(record)


def _mirror_audit_to_run(record: Dict[str, Any]) -> None:
    """Mirror the compatibility audit row into the live run's pipeline stream.

    The legacy ``logs/operator_audit.jsonl`` stays readable; the unified run
    gets the same event with credential-shaped values scrubbed. No open run
    (Studio down) means no boot directory is created just for an audit.
    """
    try:
        _talos_src()
        from talos_src.core.telemetry import log_pipeline_external

        log_pipeline_external("operator_audit", record)
    except Exception:  # noqa: BLE001 — auditing must never fail a tool
        pass


mcp = FastMCP(
    SERVER_NAME,
    instructions=(
        "Operate the Talos discourse studio checkout. Read and edit project "
        "files (edits are backed up as .bak and audited under "
        "logs/operator_audit.jsonl), search the workspace, run project "
        "commands, inspect experiment and persona-validation reports, read "
        "studio health and persona dossiers, search one persona's memory, "
        "create isolated researcher session workspaces, ingest European "
        "Parliament speeches into a persona's searchable memory, and manage "
        "the local per-boot telemetry runs (inspect, annotate, compress and "
        "delete). Every path is confined to the repository. The Studio's "
        "embedded Qdrant is single-writer: when port 7860 is live, memory "
        "and NLP reads are routed through its loopback API and store writes "
        "are staged rather than opened a second time."
    ),
    host="127.0.0.1",
    port=DEFAULT_HTTP_PORT,
    log_level=_LOG_LEVEL,
)


# ── Tools ───────────────────────────────────────────────────────────────────

def _telemetry_module() -> Any:
    """Load ``talos_src.core.telemetry`` without importing the FastAPI app."""
    _talos_src()
    from talos_src.core import telemetry  # noqa: WPS433 — deliberate lazy load

    return telemetry


@mcp.tool()
def inspect_telemetry_logs(
    run_id: str = "active",
    subsystem: str = "all",
    limit: int = 50,
    query: str = "",
) -> str:
    """Inspect local per-boot telemetry (newest first).

    ``run_id`` may be ``active`` (the live/latest boot), a full
    ``run_<timestamp>_<pid>`` id, or ``latest``. ``subsystem`` is ``all``,
    ``pipeline``, ``agent_turns``, ``rag_nlp``, ``experiments`` or
    ``research_notes``. ``query`` filters across the serialized event.
    Reads both plain and ``.jsonl.gz`` streams transparently.
    """
    _require_admin("inspect_telemetry_logs")
    try:
        telemetry = _telemetry_module()
        resolved = (telemetry.resolve_active_run()
                    if run_id in ("", "active") else run_id)
        events = telemetry.read_events(
            run_id=run_id, subsystem=subsystem, limit=limit, query=query)
        return json.dumps({
            "ok": True,
            "run_id": resolved,
            "count": len(events),
            "events": events,
        }, ensure_ascii=False, default=str)
    except Exception as exc:  # noqa: BLE001 — return a tool-readable error
        return json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False)


@mcp.tool()
def write_telemetry_note(note: str,
                         tags: Optional[List[str]] = None) -> str:
    """Append a research note/tag row to the active run.

    Writes into ``research_notes.jsonl`` for the live run; when no run is
    open, a new run directory is created so the note is never lost.
    """
    _require_admin("write_telemetry_note")
    try:
        telemetry = _telemetry_module()
        record = telemetry.write_user_note(note, tags or [],
                                           author="chat_gini")
        return json.dumps({"ok": True, "record": record},
                          ensure_ascii=False, default=str)
    except Exception as exc:  # noqa: BLE001
        return json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False)


@mcp.tool()
def check_log_retention_status() -> str:
    """Report disk totals and the 50 MB / 20-day retention verdict.

    Read-only: nothing is deleted or compressed. ``triggered`` is true only
    when total historical size is at least 50 MB *and* at least one run is
    older than 20 days.
    """
    _require_admin("check_log_retention_status")
    try:
        telemetry = _telemetry_module()
        status = telemetry.compute_retention_status()
        return json.dumps({"ok": True,
                           "retention": status.model_dump(mode="json")},
                          ensure_ascii=False)
    except Exception as exc:  # noqa: BLE001
        return json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False)


@mcp.tool()
def delete_telemetry_runs(run_ids: List[str],
                          all_expired: bool = False) -> str:
    """Delete explicitly named telemetry run folders.

    ``all_expired`` (or ``run_ids=["expired"]``) deletes only runs older than
    20 days. The active boot run is always refused. This is destructive; call
    it only when the operator asked.
    """
    _require_admin("delete_telemetry_runs")
    try:
        telemetry = _telemetry_module()
        ids = [str(item) for item in (run_ids or [])]
        if all_expired or "expired" in ids:
            status = telemetry.compute_retention_status()
            ids = [run.run_id for run in status.expired_runs]
        if not ids:
            return json.dumps({"ok": False,
                               "error": "No telemetry runs were selected."})
        result = telemetry.delete_runs(ids)
        telemetry.log_pipeline("telemetry_runs_deleted", {
            "run_ids": result["deleted"],
            "freed_bytes": result["freed_bytes"],
            "errors": result["errors"],
        })
        return json.dumps({"ok": not result["errors"], **result},
                          ensure_ascii=False)
    except Exception as exc:  # noqa: BLE001
        return json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False)


@mcp.tool()
def compress_old_telemetry_runs(min_age_days: int = 7,
                                run_ids: Optional[List[str]] = None) -> str:
    """Gzip closed telemetry streams (``*.jsonl.gz``) to reclaim disk space.

    With no ``run_ids``, every closed run at least ``min_age_days`` old is
    compressed. The active run is never touched; inspection reads gzip
    transparently.
    """
    _require_admin("compress_old_telemetry_runs")
    try:
        telemetry = _telemetry_module()
        result = telemetry.compress_runs(
            run_ids, min_age_days=max(0, int(min_age_days)))
        telemetry.log_pipeline("telemetry_runs_compressed", {
            "run_ids": result["compressed"],
            "saved_bytes": result["saved_bytes"],
            "errors": result["errors"],
        })
        return json.dumps({"ok": not result["errors"], **result},
                          ensure_ascii=False)
    except Exception as exc:  # noqa: BLE001
        return json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False)




@mcp.tool()
def read_project_file(path: str, start_line: int = 1,
                      end_line: int = 400) -> str:
    """Read a UTF-8 text file from the project, 1-indexed inclusive.

    Use this before editing a file: the returned text is the exact content an
    edit needs to match. Reads are capped at 2000 lines per call; continue
    with another ``start_line`` when the file is longer.

    Args:
        path: File path relative to the project root (or absolute inside it).
        start_line: First line to return, 1-indexed.
        end_line: Last line to return, inclusive.

    Returns:
        The requested text, plus a short note when the range was clamped or
        the file ended before ``end_line``.
    """
    target = _resolve_inside_root(path)
    if not target.exists():
        raise ValueError(f"file not found: {path}")
    if not target.is_file():
        raise ValueError(f"not a regular file: {path}")
    size = target.stat().st_size
    if size > MAX_READ_BYTES:
        raise ValueError(
            f"file is too large to read whole ({size} bytes; limit "
            f"{MAX_READ_BYTES}); use run_workspace_command with head/sed "
            "or search_workspace instead")
    try:
        start = int(start_line)
        end = int(end_line)
    except (TypeError, ValueError) as exc:
        raise ValueError("start_line and end_line must be integers") from exc
    if start < 1:
        raise ValueError("start_line must be >= 1")
    if end < start:
        raise ValueError("end_line must be >= start_line")

    lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
    total = len(lines)
    notes: List[str] = []
    if start > total:
        return (f"[file has {total} line(s); start_line {start} is past "
                f"the end]")
    if end - start + 1 > MAX_READ_LINES:
        end = start + MAX_READ_LINES - 1
        notes.append(f"[read capped at {MAX_READ_LINES} lines per call]")

    selected = lines[start - 1:min(end, total)]
    body = "\n".join(selected)
    if end > total:
        notes.append(f"[end of file: {total} line(s) total]")
    if notes:
        body = body + "\n" + "\n".join(notes)
    return body


@mcp.tool()
def edit_project_file(
    path: str,
    content: str,
    mode: Literal["overwrite", "replace_block"] = "overwrite",
    target_block: str = "",
) -> str:
    """Write or patch a repository file, with a backup and an audit entry.

    Modes:

    * ``overwrite`` — replace the whole file with ``content`` (creates the
      file and any missing parent directories).
    * ``replace_block`` — replace one exact occurrence of ``target_block``
      with ``content``. The block must occur exactly once; include more
      surrounding lines when it is ambiguous.

    Every edit of an existing file first writes ``<name>.bak`` next to it and
    appends an entry to ``logs/operator_audit.jsonl``.

    Args:
        path: File path relative to the project root (or absolute inside it).
        content: The new file text (or the replacement block text).
        mode: ``overwrite`` or ``replace_block``.
        target_block: Exact text to replace; required for ``replace_block``.

    Returns:
        JSON with ``ok``, ``path``, ``mode``, ``bytes_written``, ``backup``,
        ``occurrences``, and ``created``.
    """
    if mode not in ("overwrite", "replace_block"):
        raise ValueError("mode must be 'overwrite' or 'replace_block'")
    target = _resolve_inside_root(path)
    if target.exists() and target.is_dir():
        raise ValueError(f"path is a directory: {path}")
    if target == _root().resolve():
        raise ValueError("cannot edit the project root itself")

    original: Optional[str] = None
    if target.exists():
        original = target.read_text(encoding="utf-8", errors="replace")

    occurrences: Optional[int] = None
    if mode == "overwrite":
        new_text = content
    else:
        if not target_block:
            raise ValueError(
                "target_block is required when mode='replace_block'")
        if original is None:
            raise ValueError(
                f"replace_block needs an existing file: {path}")
        occurrences = original.count(target_block)
        if occurrences != 1:
            detail = ("not found" if occurrences == 0
                      else f"occurs {occurrences} times; include more "
                           "surrounding context to make it unique")
            _audit({
                "tool": "edit_project_file", "ok": False, "path": _relative(target),
                "mode": mode, "error": f"target_block {detail}",
                "occurrences": occurrences,
            })
            raise ValueError(f"target_block {detail} in {path}")
        new_text = original.replace(target_block, content, 1)

    backup_path: Optional[Path] = None
    if original is not None:
        backup_path = target.with_name(target.name + ".bak")
        backup_path.write_text(original, encoding="utf-8")

    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(new_text, encoding="utf-8")
    created = original is None
    result = {
        "ok": True,
        "path": _relative(target),
        "mode": mode,
        "bytes_written": len(new_text.encode("utf-8")),
        "backup": _relative(backup_path) if backup_path else None,
        "occurrences": occurrences,
        "created": created,
    }
    _audit({
        "tool": "edit_project_file", "ok": True, "path": result["path"],
        "mode": mode, "bytes_written": result["bytes_written"],
        "backup": result["backup"], "occurrences": occurrences,
        "created": created,
    })
    return json.dumps(result, indent=2, ensure_ascii=False)


@mcp.tool()
def search_workspace(directory: str = ".", glob_pattern: str = "*",
                     grep_query: str = "") -> str:
    """Search repository files by name and/or text content.

    With an empty ``grep_query`` the tool lists matching file paths; with a
    query it returns ``path:line: text`` matches (case-insensitive substring).
    Binary files, files larger than 2 MB, and common noise directories
    (``.git``, ``venv``, ``node_modules``, ``__pycache__``, ``qdrant`` stores,
    …) are skipped. Scanning stops at 5000 files / 200 matches.

    Args:
        directory: Directory relative to the project root to search.
        glob_pattern: ``Path.rglob`` pattern for candidate files, e.g.
            ``"*.py"`` or ``"src/**/*.ts"``.
        grep_query: Optional case-insensitive substring to find in the files.

    Returns:
        A text report with a header, matches (or paths), and a truncation note
        when a limit was hit.
    """
    base = _resolve_inside_root(directory)
    if not base.is_dir():
        raise ValueError(f"not a directory: {directory}")
    pattern = (glob_pattern or "*").strip() or "*"
    sandbox = _sandbox_root()
    sandbox_root = sandbox.resolve() if sandbox is not None else None

    def _candidate_allowed(path: Path) -> bool:
        if not path.is_file() or _is_skipped(path):
            return False
        if sandbox_root is not None:
            try:
                resolved = path.resolve(strict=False)
            except OSError:
                return False
            if resolved != sandbox_root and sandbox_root not in resolved.parents:
                return False
        return True

    try:
        candidates = sorted(
            (p for p in base.rglob(pattern) if _candidate_allowed(p)),
            key=lambda p: str(p),
        )
    except (OSError, ValueError, NotImplementedError) as exc:
        raise ValueError(f"invalid glob pattern {pattern!r}: {exc}") from exc

    query = (grep_query or "").strip()
    header = (f"# search directory={_relative(base)!r} "
              f"glob={pattern!r} query={query!r}")
    if not query:
        rows = [_relative(path) for path in
                candidates[:MAX_SEARCH_FILES]]
        lines = [header, f"# {len(rows)} file(s)"]
        lines.extend(rows)
        if len(candidates) > MAX_SEARCH_FILES:
            lines.append(
                f"# [truncated: showing {MAX_SEARCH_FILES} of "
                f"{len(candidates)} files]")
        return "\n".join(lines)

    needle = query.casefold()
    matches: List[str] = []
    scanned = 0
    truncated = False
    for path in candidates:
        if scanned >= MAX_SEARCH_FILES:
            truncated = True
            break
        try:
            if path.stat().st_size > MAX_GREP_FILE_BYTES:
                continue
            with path.open("rb") as handle:
                head = handle.read(4096)
                if b"\x00" in head:
                    continue
                handle.seek(0)
                text = handle.read().decode("utf-8", errors="replace")
        except OSError:
            continue
        scanned += 1
        for number, line in enumerate(text.splitlines(), start=1):
            if needle in line.casefold():
                matches.append(f"{_relative(path)}:{number}: {line.strip()}")
                if len(matches) >= MAX_SEARCH_MATCHES:
                    truncated = True
                    break
        if truncated:
            break

    lines = [header,
             f"# {len(matches)} match(es) across {scanned} file(s) scanned"]
    lines.extend(matches)
    if truncated:
        lines.append(
            f"# [truncated at {len(matches)} match(es) / "
            f"{scanned} file(s)]")
    return "\n".join(lines)


def _qdrant_warning(command: str) -> Optional[str]:
    """Warn when a command touches Qdrant while the studio holds the lock."""
    lowered = command.lower()
    touches_qdrant = ("rag/qdrant" in lowered
                      or "rag\\qdrant" in lowered
                      or ("qdrant" in lowered and "rag" in lowered))
    if not touches_qdrant:
        return None
    if not _probe_tcp("127.0.0.1", STUDIO_PORT, timeout=0.25)["reachable"]:
        return None
    return (
        f"WARNING: the studio is listening on port {STUDIO_PORT}. Embedded "
        "Qdrant is single-writer; stop the studio before writing to "
        "rag/qdrant, or run a guarded CLI script that checks the port "
        "itself."
    )


@mcp.tool()
def run_workspace_command(command: str, timeout_sec: int = 60) -> str:
    """Run a shell command in the project root and return its output.

    The command is executed with ``/bin/sh`` and the repository as cwd. The
    tool is intentionally powerful: use it for tests, git inspection, RAG
    scripts, and project CLIs, not for destructive operations outside the
    repository. Commands that mention ``rag/qdrant`` get a warning while the
    studio is listening on port 7860 (embedded Qdrant is single-writer).

    Args:
        command: Shell command line.
        timeout_sec: Hard timeout in seconds (clamped to 1–600).

    Returns:
        JSON with ``command``, ``returncode``, ``stdout``, ``stderr``,
        ``duration_ms``, ``timed_out``, and ``warning``. Output is truncated
        to 20000 characters per stream.
    """
    _require_admin("run_workspace_command")
    if not command or not command.strip():
        raise ValueError("command must not be empty")
    timeout = max(1, min(int(timeout_sec), 600))
    warning = _qdrant_warning(command)
    started = time.monotonic()
    timed_out = False
    returncode: Optional[int] = None
    stdout = ""
    stderr = ""

    try:
        completed = subprocess.run(
            command,
            shell=True,
            cwd=str(_root()),
            capture_output=True,
            text=True,
            errors="replace",
            timeout=timeout,
        )
        returncode = completed.returncode
        stdout = completed.stdout or ""
        stderr = completed.stderr or ""
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        stdout = _as_text(exc.stdout)
        stderr = _as_text(exc.stderr)
        if not stderr:
            stderr = f"command timed out after {timeout}s"
    except OSError as exc:
        returncode = -1
        stderr = f"failed to start command: {exc}"

    duration_ms = round((time.monotonic() - started) * 1000, 1)
    payload = {
        "command": command,
        "returncode": returncode,
        "stdout": _truncate(stdout, MAX_COMMAND_OUTPUT),
        "stderr": _truncate(stderr, MAX_COMMAND_OUTPUT),
        "duration_ms": duration_ms,
        "timed_out": timed_out,
        "warning": warning,
    }
    _audit({
        "tool": "run_workspace_command", "ok": not timed_out,
        "command": command, "returncode": returncode,
        "timed_out": timed_out, "duration_ms": duration_ms,
        "warning": warning,
    })
    return json.dumps(payload, indent=2, ensure_ascii=False)


def _as_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n... [truncated: {len(text) - limit} chars]"


@mcp.tool()
def inspect_experiment_reports(limit: int = 5) -> str:
    """Summarize the most recent experiment and persona-validation reports.

    Scans:

    * ``data/users/*/projects/*/EXPERIMENTS/**/report.json`` (branching /
      network experiment runs)
    * ``reports/persona_validation_report.json`` and any copy under
      ``data/`` (written by ``scripts/validate_persona_fidelity.py``)

    Args:
        limit: Maximum reports to return (1–20).

    Returns:
        JSON with ``reports`` (newest first), ``total_found``, and the
        ``searched`` roots. Missing reports are normal — the list is empty.
    """
    _require_admin("inspect_experiment_reports")
    limit = max(1, min(int(limit), MAX_REPORT_LIMIT))
    found: List[Tuple[float, Dict[str, Any]]] = []

    for path in _experiment_report_paths():
        found.append(_summarize_experiment_report(path))
    for path in _persona_validation_paths():
        found.append(_summarize_validation_report(path))

    found.sort(key=lambda item: item[0], reverse=True)
    payload = {
        "reports": [entry for _, entry in found[:limit]],
        "returned": min(len(found), limit),
        "total_found": len(found),
        "searched": [
            "data/users/*/projects/*/EXPERIMENTS/**/report.json",
            "reports/persona_validation_report.json",
            "data/**/persona_validation_report.json",
        ],
    }
    return json.dumps(payload, indent=2, ensure_ascii=False)


def _walk_named(base: Path, name: str) -> Iterator[Path]:
    """Yield files named *name* under *base*, pruning noise directories."""
    if not base.is_dir():
        return
    for dirpath, dirnames, filenames in os.walk(base):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
        if name in filenames:
            yield Path(dirpath) / name


def _experiment_report_paths() -> List[Path]:
    base = _root() / "data" / "users"
    if not base.is_dir():
        return []
    paths = set()
    for entry in base.glob("*/projects/*/EXPERIMENTS/**/report.json"):
        if entry.is_file() and not _is_skipped(entry):
            paths.add(entry)
    return sorted(paths)


def _persona_validation_paths() -> List[Path]:
    paths = set()
    direct = _root() / "reports" / "persona_validation_report.json"
    if direct.is_file():
        paths.add(direct)
    for entry in _walk_named(_root() / "data",
                             "persona_validation_report.json"):
        if entry.is_file() and not _is_skipped(entry):
            paths.add(entry)
    return sorted(paths)


def _report_base(path: Path) -> Tuple[float, Dict[str, Any]]:
    try:
        stat = path.stat()
    except OSError:
        return 0.0, {"path": _relative(path), "modified": None}
    return stat.st_mtime, {
        "path": _relative(path),
        "modified": datetime.fromtimestamp(
            stat.st_mtime, tz=timezone.utc).isoformat(timespec="seconds"),
    }


def _summarize_experiment_report(
        path: Path) -> Tuple[float, Dict[str, Any]]:
    modified_ts, entry = _report_base(path)
    entry["kind"] = "experiment"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        entry["error"] = f"{type(exc).__name__}: {exc}"
        return modified_ts, entry
    if not isinstance(data, dict):
        entry["error"] = "report root is not a JSON object"
        return modified_ts, entry

    config = data.get("config") if isinstance(data.get("config"), dict) else {}
    agents = data.get("agents") if isinstance(data.get("agents"), dict) else {}
    baseline = (data.get("baseline")
                if isinstance(data.get("baseline"), dict) else {})
    branches = (data.get("branches")
                if isinstance(data.get("branches"), dict) else {})
    turns = len(baseline.get("turns") or [])
    for branch in branches.values():
        if isinstance(branch, dict):
            turns += len(branch.get("turns") or [])

    divergence = data.get("divergence")
    if isinstance(divergence, dict):
        # Keep the headline metric and step count; the full step table is
        # large and the operator can read report.json when it needs it.
        divergence = {
            "metric": divergence.get("metric"),
            "mean_divergence": divergence.get("mean_divergence"),
            "steps": len(divergence.get("steps") or []),
        }

    entry.update({
        "schema": data.get("schema"),
        "run_id": data.get("run_id"),
        "generated_at": data.get("generated_at"),
        "topic": _clip(data.get("topic"), 200),
        "agents": sorted(str(key) for key in agents),
        "turns": turns,
        "divergence": divergence,
        "isolation": data.get("isolation"),
        "config": {key: config.get(key) for key in (
            "turns_per_agent", "baseline_turns", "branch_steps",
            "temperature", "max_context_tokens")},
    })
    return modified_ts, entry


def _summarize_validation_report(
        path: Path) -> Tuple[float, Dict[str, Any]]:
    modified_ts, entry = _report_base(path)
    entry["kind"] = "persona_validation"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        entry["error"] = f"{type(exc).__name__}: {exc}"
        return modified_ts, entry
    if not isinstance(data, dict):
        entry["error"] = "report root is not a JSON object"
        return modified_ts, entry

    config = data.get("config") if isinstance(data.get("config"), dict) else {}
    personas = data.get("personas") if isinstance(data.get("personas"),
                                                  list) else []
    ids = config.get("personas")
    if not isinstance(ids, list):
        ids = []
    if not ids:
        ids = [item.get("agent_id") for item in personas
               if isinstance(item, dict)]
    entry.update({
        "generated_at": config.get("generated_at"),
        "personas": [str(item) for item in ids if item],
        "eligible_personas": data.get("eligible_personas"),
        "positive_personas": data.get("positive_personas"),
        "pooled": data.get("pooled"),
        "pooled_rag_hit_rate": data.get("pooled_rag_hit_rate"),
        "judge_model": config.get("judge_model"),
        "warnings": (data.get("warnings") or [])[:5],
    })
    return modified_ts, entry


# ── European Parliament ingestion ───────────────────────────────────────────


def _talos_src() -> Any:
    """Load this checkout's ``src/`` package under its ``talos_src`` alias.

    The MCP server itself is intentionally independent of the FastAPI app, so
    it cannot rely on ``app.py`` having registered the alias.  Loading the
    package by path is the same bootstrap the scripts use; the package's
    imports remain lazy enough that Qdrant and torch are only touched when
    the ingest tool actually runs.
    """
    module = sys.modules.get("talos_src")
    if module is not None:
        return module
    package_root = Path(__file__).resolve().parent.parent
    spec = importlib.util.spec_from_file_location(
        "talos_src", package_root / "src" / "__init__.py",
        submodule_search_locations=[str(package_root / "src")],
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("could not locate the talos_src package")
    module = importlib.util.module_from_spec(spec)
    sys.modules["talos_src"] = module
    spec.loader.exec_module(module)
    return module


def _ep_project_cache(project_dir: str) -> Path:
    """Resolve a project directory and return its EP cache folder."""
    project = _resolve_inside_root(project_dir)
    return project / "raw" / "europarl"


def _user_from_project(project_dir: str) -> str:
    """Infer the owner from a project path or its ``workspace.json``.

    Researcher sessions live under ``data/projects/session_<slug>``, which
    has no ``data/users/<user>`` component; their manifest records the agent
    library owner instead, so memory calls can pass just the project path.
    """
    if not str(project_dir or "").strip():
        return ""
    try:
        target = _resolve_inside_root(project_dir)
    except (ValueError, OSError):
        return ""
    try:
        relative = target.relative_to(_root())
    except (ValueError, OSError):
        relative = None
    if relative is not None:
        parts = relative.parts
        if len(parts) >= 3 and parts[0] == "data" and parts[1] == "users":
            return parts[2]
    manifest = target / "workspace.json"
    if manifest.is_file():
        try:
            payload = json.loads(manifest.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            payload = None
        if isinstance(payload, dict):
            owner = str(payload.get("user_id") or "").strip()
            if owner:
                return owner
    return ""


@mcp.tool()
def search_europarl_meps(name_query: str, limit: int = 10,
                         project_dir: str = "", refresh: bool = False) -> str:
    """Find European Parliament members by name and return EP person ids.

    The EP Open Data API has no name-search parameter; this tool scans the
    MEP list (cached for 24 hours under ``data/cache/europarl`` or the
    supplied project's ``raw/europarl`` directory) and matches folded Latin
    and Greek names.  Use the returned ``person_id`` with
    :func:`ingest_europarl_speaker`.

    Args:
        name_query: Full or partial name, e.g. ``"Nikos Androulakis"`` or
            ``"Ανδρουλάκης"``.
        limit: Maximum candidates to return (1-25).
        project_dir: Optional project directory whose ``raw/europarl``
            directory should hold the MEP cache.
        refresh: Ignore the cached MEP list and re-query the EP API.

    Returns:
        JSON with ``ok``, ``query``, ``count``, ``candidates`` (person id,
        label, names, EP source URL), and the cache path.
    """
    _require_admin("search_europarl_meps")
    try:
        query = str(name_query or "").strip()
        if not query:
            raise ValueError("name_query must not be blank")
        limit = max(1, min(int(limit), 25))
        if project_dir.strip():
            cache_dir = _ep_project_cache(project_dir)
        else:
            cache_dir = _root() / "data" / "cache" / "europarl"
        cache_dir.mkdir(parents=True, exist_ok=True)
        _talos_src()
        from talos_src.core.parliament.europarl_client import (  # noqa: E402
            EuroparlApiClient,
        )

        client = EuroparlApiClient(cache_dir=cache_dir)
        try:
            candidates = client.resolve_mep(
                query, limit=limit, refresh=bool(refresh))
        finally:
            client.close()
        payload = {
            "ok": True,
            "query": query,
            "count": len(candidates),
            "candidates": candidates,
            "cache": _relative(cache_dir),
            "next": ("Choose a person_id, then call "
                     "ingest_europarl_speaker with the speaker's name or id; "
                     "project_dir is optional and defaults automatically."),
        }
        _audit({
            "tool": "search_europarl_meps", "ok": True, "query": query,
            "count": len(candidates), "cache": _relative(cache_dir),
        })
        return json.dumps(payload, indent=2, ensure_ascii=False)
    except Exception as exc:  # noqa: BLE001 — reported to the operator
        payload = {
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
            "query": str(name_query or ""),
        }
        _audit({
            "tool": "search_europarl_meps", "ok": False,
            "query": str(name_query or ""), "error": payload["error"],
        })
        return json.dumps(payload, indent=2, ensure_ascii=False)


@mcp.tool()
def ingest_europarl_speaker(
    agent_id: str,
    person_id: str,
    project_dir: str = "",
    date_start: str = "",
    date_end: str = "",
    original_language: str = "",
    prefer_language: str = "el",
    display_name: str = "",
    user_id: str = "",
    refresh: bool = False,
    max_speeches: int = 0,
    batch_size: int = 64,
    index_for_search: bool = True,
) -> str:
    """Fetch an MEP's EP speeches and make them searchable.

    New speakers are expected.  A Greek or human-readable ``agent_id`` is
    normalized automatically (``Αφροδίτη Λατινοπούλου`` ->
    ``afroditi_latinopoulou_agent``) and the original is kept as
    ``display_name``.  The tool writes project raw JSONL, project and
    canonical persona cards, a project-scoped Qdrant store at
    ``<project>/rag/qdrant`` and the per-agent store read by
    ``search_persona_memory``.

    Args:
        agent_id: Target persona id or human/Greek name.  Normalization is
            automatic; do not reject spaces or Greek characters.
        person_id: Numeric EP person id from :func:`search_europarl_meps`.
        project_dir: Optional project directory.  Omit to use
            ``TALOS_EP_PROJECT_DIR`` or the only user library's
            ``projects/europarl_ingest``.
        date_start: Optional inclusive YYYY-MM-DD sitting-date start.
        date_end: Optional inclusive YYYY-MM-DD sitting-date end.
        original_language: Optional strict ISO 639-1 filter (drops other
            original languages).  Leave blank for all speeches.
        prefer_language: Preferred text language when available; defaults to
            Greek and falls back to the original/English.  It does not filter
            out speeches delivered in another language.
        display_name: Original human name, e.g. ``Αφροδίτη Λατινοπούλου``.
        user_id: Owner of the agent library; inferred when omitted.
        refresh: Ignore the local speech cache and re-query the EP API.
        max_speeches: Optional cap on records for a pilot (0 = all).
        batch_size: Embedding/upsert batch size (1-256).
        index_for_search: Append each full speech (before chunking) to the
            Screen-2 SQLite/FTS catalogue in addition to Qdrant memory
            (default true).

    Returns:
        JSON with normalized agent id, display name, speech/chunk counts,
        oldest/newest dates, project and per-agent stores, persona paths and
        ``searchable``.  A locked per-agent store returns ``staged`` and an
        exact ``next_command``.
    """
    _require_admin("ingest_europarl_speaker")
    try:
        raw_agent_id = str(agent_id or "").strip()
        if not raw_agent_id:
            raise ValueError("agent_id must not be blank")
        if not str(person_id or "").strip().isdigit():
            raise ValueError("person_id must be the numeric EP person id")
        project = (_resolve_inside_root(project_dir)
                   if str(project_dir or "").strip() else "")
        _talos_src()
        from talos_src.core.parliament.europarl_ingest import (  # noqa: E402
            ingest_europarl_speaker as run_ingest,
        )

        result = run_ingest(
            agent_id=raw_agent_id,
            person_id=str(person_id).strip(),
            project_dir=project,
            user_id=str(user_id or "").strip(),
            date_start=str(date_start or "").strip(),
            date_end=str(date_end or "").strip(),
            original_language=str(original_language or "").strip().lower(),
            prefer_language=str(prefer_language or "el").strip().lower(),
            display_name=str(display_name or "").strip(),
            refresh=bool(refresh),
            max_speeches=max(0, int(max_speeches)),
            batch_size=max(1, min(int(batch_size), 256)),
            index_for_search=bool(index_for_search),
        )
        _audit({
            "tool": "ingest_europarl_speaker",
            "ok": bool(result.get("ok")),
            "agent_id": result.get("agent_id") or raw_agent_id,
            "display_name": result.get("display_name"),
            "person_id": str(person_id),
            "project_dir": result.get("project_dir") or _relative(project),
            "speeches": result.get("speeches"),
            "chunks": result.get("chunks"),
            "stored": result.get("stored"),
            "staged": result.get("staged"),
            "searchable": result.get("searchable"),
            "search_indexed": result.get("search_indexed"),
        })
        return json.dumps(result, indent=2, ensure_ascii=False)
    except Exception as exc:  # noqa: BLE001 — reported to the operator
        payload = {
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
            "agent_id": str(agent_id or ""),
            "person_id": str(person_id or ""),
        }
        _audit({
            "tool": "ingest_europarl_speaker", "ok": False,
            "agent_id": str(agent_id or ""),
            "person_id": str(person_id or ""),
            "error": payload["error"],
        })
        return json.dumps(payload, indent=2, ensure_ascii=False)


# ── Screen-2 NER / stylometry analyst tools ─────────────────────────────────


def _nlp_user(user_id: str, project_dir: str, *, required: bool = True) -> str:
    owner = str(user_id or "").strip() or _user_from_project(project_dir)
    if required and not owner:
        raise ValueError(
            "Pass user_id, or a project_dir under data/users/<user>/.")
    return owner


def _studio_nlp_endpoint(path: str,
                         payload: Dict[str, Any]) -> Optional[str]:
    """Run one NER/stylometry bundle inside the Studio when it is live.

    The Studio already holds the stanza pipelines (and pays the model's RAM);
    a second copy in the MCP process would double both.  The compact summary
    is exactly the MCP tool's existing return shape.  Any transport failure
    returns ``None`` and the caller falls back to its local implementation.
    """
    if not _studio_available():
        return None
    try:
        result = _studio_post(path, {**payload, "compact": True})
    except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError,
            OSError, ValueError):
        return None
    summary = result.get("summary")
    return str(summary) if summary else None


@mcp.tool()
def inspect_speech_nlp(
    chunk_ids: Optional[List[str]] = None,
    agent_id: str = "",
    user_id: str = "",
    project_dir: str = "",
    speech_ids: Optional[List[str]] = None,
) -> str:
    """Run NER and stylometry over explicit Screen-2 speech/chunk ids.

    The bundle reports PER/ORG/LOC/LAW/NUM entities, an aggregated entity
    table, per-speaker stylometry and the delta against the persona's mined
    baseline when one exists.  The annotated HTML is omitted from this
    compact tool result; the REST endpoint returns it for the UI.

    Args:
        chunk_ids: Screen-2 speech ids (or stored ``epar-*`` chunk ids).
            The ``<speech_id>-full`` row id is accepted as well.
        agent_id: Optional persona id whose mined baseline should be used.
        user_id: Owner of the persona library; inferred from ``project_dir``
            when omitted.
        project_dir: Optional project directory used to infer the user.
        speech_ids: Alias for ``chunk_ids`` kept for older Studio calls.

    Returns:
        JSON with ``ok``, speech count/ids, entity rows and stylometry rows.
    """
    _require_admin("inspect_speech_nlp")
    try:
        requested_ids = chunk_ids if chunk_ids is not None else speech_ids
        ids = [str(item).strip() for item in (requested_ids or [])
               if str(item).strip()]
        if not ids:
            raise ValueError("speech_ids must not be empty")
        owner = _nlp_user(user_id, project_dir, required=False)
        routed = _studio_nlp_endpoint("/api/search/nlp/inspect", {
            "speech_ids": ids,
            "user_id": owner,
            "agent_id": str(agent_id or ""),
        })
        if routed is not None:
            _audit({
                "tool": "inspect_speech_nlp", "ok": True,
                "speech_count": len(ids), "agent_id": str(agent_id or ""),
                "user_id": owner, "routed": "studio",
            })
            return routed
        _talos_src()
        from talos_src.core.parliament.nlp_analyzer import (  # noqa: E402
            inspect_speech_nlp as run_inspect,
            bundle_summary,
        )

        bundle = run_inspect(ids, user_id=owner, agent_id=str(agent_id or ""))
        _audit({
            "tool": "inspect_speech_nlp", "ok": bundle.ok,
            "speech_count": bundle.speech_count,
            "agent_id": str(agent_id or ""), "user_id": owner,
            "routed": "local",
        })
        return bundle_summary(bundle)
    except Exception as exc:  # noqa: BLE001 — reported to the operator
        payload = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        _audit({"tool": "inspect_speech_nlp", "ok": False,
                "error": payload["error"]})
        return json.dumps(payload, ensure_ascii=False)


@mcp.tool()
def analyze_query_slice_nlp(
    agent_id: str,
    query: str,
    top_k: int = 8,
    user_id: str = "",
    project_dir: str = "",
) -> str:
    """Retrieve one persona's topic slice and run NER/stylometry on it.

    Args:
        agent_id: Persona whose searchable memory is queried.
        query: Topic, argument or question defining the slice.
        top_k: Maximum memory chunks to retrieve (1-10).
        user_id: Owner of the persona library; inferred from ``project_dir``
            when omitted.
        project_dir: Optional project directory used to infer the user.

    Returns:
        JSON with entity rows, stylometry values and their mined baselines.
    """
    _require_admin("analyze_query_slice_nlp")
    try:
        agent = str(agent_id or "").strip()
        topic = str(query or "").strip()
        if not agent or not topic:
            raise ValueError("agent_id and query are required")
        owner = _nlp_user(user_id, project_dir)
        limit = max(1, min(int(top_k), 10))
        routed = _studio_nlp_endpoint("/api/search/nlp/slice", {
            "agent_id": agent,
            "query": topic,
            "user_id": owner,
            "top_k": limit,
        })
        if routed is not None:
            _audit({
                "tool": "analyze_query_slice_nlp", "ok": True,
                "agent_id": agent, "query": topic, "user_id": owner,
                "routed": "studio",
            })
            return routed
        _talos_src()
        from talos_src.core.parliament.nlp_analyzer import (  # noqa: E402
            analyze_query_slice_nlp as run_slice,
            bundle_summary,
        )

        bundle = run_slice(agent, topic, user_id=owner, top_k=limit)
        _audit({
            "tool": "analyze_query_slice_nlp", "ok": bundle.ok,
            "agent_id": agent, "query": topic,
            "speech_count": bundle.speech_count, "routed": "local",
        })
        return bundle_summary(bundle)
    except Exception as exc:  # noqa: BLE001 — reported to the operator
        payload = {
            "ok": False, "error": f"{type(exc).__name__}: {exc}",
            "agent_id": str(agent_id or ""), "query": str(query or ""),
        }
        _audit({"tool": "analyze_query_slice_nlp", "ok": False,
                "error": payload["error"]})
        return json.dumps(payload, ensure_ascii=False)


@mcp.tool()
def compare_speakers_nlp(
    agent_ids: List[str],
    topic_query: str,
    top_k: int = 6,
    user_id: str = "",
    project_dir: str = "",
) -> str:
    """Compare two or more speakers on the same retrieved topic slice.

    Args:
        agent_ids: Two to six persona ids.
        topic_query: Topic used to retrieve a comparable slice per speaker.
        top_k: Maximum memory chunks retrieved per speaker (1-10).
        user_id: Owner of the persona library; inferred from ``project_dir``
            when omitted.
        project_dir: Optional project directory used to infer the user.

    Returns:
        JSON with per-speaker entity/stylometry rows and baseline deltas.
    """
    _require_admin("compare_speakers_nlp")
    try:
        agents = [str(item).strip() for item in agent_ids
                  if str(item).strip()]
        topic = str(topic_query or "").strip()
        if len(agents) < 2 or not topic:
            raise ValueError(
                "at least two agent_ids and a topic_query are required")
        owner = _nlp_user(user_id, project_dir)
        limit = max(1, min(int(top_k), 10))
        routed = _studio_nlp_endpoint("/api/search/nlp/compare", {
            "agent_ids": agents,
            "topic_query": topic,
            "user_id": owner,
            "top_k": limit,
        })
        if routed is not None:
            _audit({
                "tool": "compare_speakers_nlp", "ok": True,
                "agent_ids": agents, "topic_query": topic, "user_id": owner,
                "routed": "studio",
            })
            return routed
        _talos_src()
        from talos_src.core.parliament.nlp_analyzer import (  # noqa: E402
            compare_speakers_nlp as run_compare,
            bundle_summary,
        )

        bundle = run_compare(agents, topic, user_id=owner, top_k=limit)
        _audit({
            "tool": "compare_speakers_nlp", "ok": bundle.ok,
            "agent_ids": agents, "topic_query": topic,
            "speech_count": bundle.speech_count, "routed": "local",
        })
        return bundle_summary(bundle)
    except Exception as exc:  # noqa: BLE001 — reported to the operator
        payload = {
            "ok": False, "error": f"{type(exc).__name__}: {exc}",
            "agent_ids": list(agent_ids or []),
            "topic_query": str(topic_query or ""),
        }
        _audit({"tool": "compare_speakers_nlp", "ok": False,
                "error": payload["error"]})
        return json.dumps(payload, ensure_ascii=False)


# ── Persona memory & researcher workspaces ─────────────────────────────────


#: Metadata keys worth returning from a chunk: provenance and filters.
_MEMORY_METADATA_KEYS = (
    "chamber", "sitting_date", "party", "political_party", "source",
    "source_url", "debate_title", "activity_id", "speaker_id",
)
MAX_MEMORY_RESULT_CHARS = 12_000


def _compact_memory_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Trim a ``RetrievalContext`` dump for an MCP tool result.

    Full speech chunks run to kilobytes each; an operator model needs the
    ids, scores and a readable preview, not the whole transcript.  Whole
    chunks are shed when the JSON would still exceed the cap, never bytes
    from the middle of a string.
    """
    chunks: List[Dict[str, Any]] = []
    for raw in payload.get("chunks") or []:
        if not isinstance(raw, dict):
            continue
        metadata = raw.get("metadata") if isinstance(
            raw.get("metadata"), dict) else {}
        chunks.append({
            "chunk_id": raw.get("chunk_id"),
            "agent_id": raw.get("agent_id"),
            "topic": raw.get("topic"),
            "stance": raw.get("stance"),
            "score": raw.get("score"),
            "text": str(raw.get("text") or "")[:1200],
            "metadata": {
                key: metadata.get(key)
                for key in _MEMORY_METADATA_KEYS
                if metadata.get(key) not in (None, "")
            },
        })
    compact: Dict[str, Any] = {
        "ok": True,
        "agent_id": payload.get("agent_id"),
        "count": len(chunks),
        "used": payload.get("used"),
        "reranked": payload.get("reranked"),
        "reason": payload.get("reason"),
        "memory_count": payload.get("memory_count"),
        "elapsed_ms": payload.get("elapsed_ms"),
        "chunks": chunks,
    }
    if payload.get("source"):
        compact["source"] = payload["source"]
    while len(json.dumps(compact, ensure_ascii=False)) > \
            MAX_MEMORY_RESULT_CHARS and len(compact["chunks"]) > 1:
        compact["chunks"].pop()
        compact["truncated"] = True
        compact["returned"] = len(compact["chunks"])
    return compact


def _studio_memory_search(payload: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Try the Studio route; ``None`` means "fall back to local".

    A 503 from the Studio is a *routing* failure (the store is locked in
    another process), not something a local open can fix, so it is raised.
    Connection/timeout errors fall back to the MCP process's own store.
    """
    if not _studio_available():
        return None
    try:
        result = _studio_post("/api/rag/search", payload)
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", "replace")
        detail = body
        try:
            parsed = json.loads(body)
            if isinstance(parsed, dict) and parsed.get("detail"):
                detail = str(parsed["detail"])
        except ValueError:
            pass
        if exc.code == 503:
            raise RuntimeError(detail) from exc
        raise ValueError(
            f"Studio memory search returned HTTP {exc.code}: {detail}"
        ) from exc
    except (urllib.error.URLError, TimeoutError, OSError):
        return None
    result["source"] = "studio"
    return result


@mcp.tool()
def search_persona_memory(
    agent_id: str,
    query: str,
    top_k: int = 4,
    topic: str = "",
    political_party: str = "",
    sitting_date: str = "",
    user_id: str = "",
    project_dir: str = "",
) -> str:
    """Search one persona's archived positions in the embedded memory.

    When the Studio is listening on port 7860 the search runs through
    ``POST /api/rag/search`` inside the process that already holds the
    Qdrant client and the embedding model.  If it is not listening, this
    server opens the store itself; a store locked by another process is
    reported with the exact remedy instead of a raw Qdrant error.

    Args:
        agent_id: Persona whose memory is searched. Results never cross it.
        query: Argument, question or topic to match.
        top_k: Chunks to return (1-10).
        topic: Optional topic payload filter.
        political_party: Optional party filter.
        sitting_date: Optional YYYY-MM-DD sitting-date filter.
        user_id: Owner of the agent library; inferred from ``project_dir``.
        project_dir: Optional project path used to infer ``user_id``.

    Returns:
        JSON with ``ok``, chunk ids/scores/previews, ``used``, ``reason``,
        ``memory_count`` and ``source`` (``studio`` or ``local``).
    """
    _require_admin("search_persona_memory")
    payload: Dict[str, Any] = {}
    try:
        agent = str(agent_id or "").strip()
        text = str(query or "").strip()
        if not agent or not text:
            raise ValueError("agent_id and query are required")
        owner = _nlp_user(user_id, project_dir)
        limit = max(1, min(int(top_k), 10))
        payload = {
            "user_id": owner,
            "agent_id": agent,
            "query": text,
            "top_k": limit,
            "topic": str(topic or "").strip(),
            "political_party": str(political_party or "").strip(),
            "sitting_date": str(sitting_date or "").strip(),
        }
        result = _studio_memory_search(payload)
        if result is None:
            _talos_src()
            from talos_src.core.rag.service import (  # noqa: E402
                search_memory,
            )
            # Let ``_ensure_open`` decide: a store this process already
            # holds is reusable, while a directory locked by another process
            # raises StoreLockedError with the routing hint.
            context = search_memory(
                user_id=owner, agent_id=agent, query=text,
                top_k=limit,
                topic=payload["topic"],
                political_party=payload["political_party"],
                sitting_date=payload["sitting_date"],
            )
            result = {**context.model_dump(), "source": "local"}
        compact = _compact_memory_payload(result)
        _audit({
            "tool": "search_persona_memory", "ok": True,
            "agent_id": agent, "user_id": owner, "query": text,
            "top_k": limit, "count": compact.get("count"),
            "source": compact.get("source"),
        })
        return json.dumps(compact, ensure_ascii=False)
    except Exception as exc:  # noqa: BLE001 — reported to the operator
        error = f"{type(exc).__name__}: {exc}"
        _audit({
            "tool": "search_persona_memory", "ok": False,
            "agent_id": str(agent_id or ""),
            "query": str(query or ""), "error": error,
        })
        return json.dumps({
            "ok": False,
            "agent_id": str(agent_id or ""),
            "query": str(query or ""),
            "error": error,
            "source": payload.get("source", "studio" if _studio_available()
                                     else "local"),
        }, ensure_ascii=False)


@mcp.tool()
def create_or_select_researcher_workspace(
    workspace_name: str,
    user_id: str = "",
    shared_baseline: str = "gender_immigration_shared",
    project_dir: str = "",
) -> str:
    """Create or reuse one researcher's isolated session project.

    The folder is ``data/projects/session_<slug>`` (or under
    ``TALOS_RESEARCH_WORKSPACES_ROOT``).  The baseline project named by
    ``shared_baseline`` is referenced and marked read-only; the researcher's
    own raw records, persona cards, notes and experiment outputs go in the
    session folder.  Read paths (``search_persona_memory``) share the owner's
    agent library, so every session sees the pre-indexed baseline.

    Args:
        workspace_name: Human label, e.g. ``"Maria gender session"``.
        user_id: Owner of the shared agent library.  Inferred from
            ``project_dir``, ``TALOS_EP_USER`` or the single library when
            omitted.
        shared_baseline: Baseline project name under ``data/projects``.
        project_dir: Optional existing project path used to infer ``user_id``.

    Returns:
        JSON manifest with ``project_dir``, ``user_id``, ``shared_baseline``,
        ``baseline_read_only`` and ``created``.
    """
    _require_admin("create_or_select_researcher_workspace")
    try:
        owner = str(user_id or "").strip() or _user_from_project(project_dir)
        _talos_src()
        from talos_src.core.parliament.workspaces import (  # noqa: E402
            create_or_select_researcher_workspace as run_workspace,
        )

        manifest = run_workspace(
            workspace_name,
            user_id=owner,
            root=_root(),
            shared_baseline=shared_baseline,
        )
        _audit({
            "tool": "create_or_select_researcher_workspace", "ok": True,
            "workspace": manifest.get("slug"),
            "user_id": manifest.get("user_id"),
            "project_dir": _relative(Path(manifest["project_dir"])),
            "created": manifest.get("created"),
            "shared_baseline": manifest.get("shared_baseline"),
        })
        return json.dumps(manifest, indent=2, ensure_ascii=False)
    except Exception as exc:  # noqa: BLE001 — reported to the operator
        payload = {
            "ok": False,
            "workspace_name": str(workspace_name or ""),
            "error": f"{type(exc).__name__}: {exc}",
        }
        _audit({
            "tool": "create_or_select_researcher_workspace", "ok": False,
            "workspace_name": str(workspace_name or ""),
            "error": payload["error"],
        })
        return json.dumps(payload, ensure_ascii=False)


# ── Resources ───────────────────────────────────────────────────────────────


@mcp.resource(
    "talos://status/health",
    name="talos-status-health",
    description=("Studio port, lab LLM endpoints, and active .env settings. "
                 "Secret values are reported only as set/unset."),
    mime_type="application/yaml",
)
def health_resource() -> str:
    """Report studio, lab endpoint, and .env health as YAML."""
    targets = [
        (endpoint, *_url_host_port(endpoint["url"]))
        for endpoint in LAB_ENDPOINTS
    ]
    with ThreadPoolExecutor(max_workers=1 + len(targets)) as pool:
        studio_future = pool.submit(
            _probe_tcp, "127.0.0.1", STUDIO_PORT, 0.6)
        endpoint_futures = [
            (endpoint, host, port,
             pool.submit(_probe_tcp, host, port, 0.8))
            for endpoint, host, port in targets
        ]
        studio_probe = studio_future.result()
        endpoints = []
        for endpoint, host, port, future in endpoint_futures:
            probe = future.result()
            endpoints.append({
                "name": endpoint["name"],
                "host": host,
                "port": port,
                "url": endpoint["url"],
                **probe,
            })

    payload = {
        "server": {
            "name": SERVER_NAME,
            "project_root": str(_root()),
            "checked_at": _now(),
        },
        "studio": {
            "host": "127.0.0.1",
            "port": STUDIO_PORT,
            "url": f"http://127.0.0.1:{STUDIO_PORT}",
            **studio_probe,
        },
        "lab_endpoints": endpoints,
        "env": _env_snapshot(),
    }
    return yaml.safe_dump(payload, sort_keys=False, allow_unicode=True)


def _parse_env_file(path: Path) -> Dict[str, str]:
    """Parse a simple ``KEY=VALUE`` .env file without importing dotenv."""
    values: Dict[str, str] = {}
    if not path.is_file():
        return values
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return values
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].lstrip()
        if "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        if key:
            values[key] = value
    return values


def _env_snapshot() -> Dict[str, Any]:
    """Safe view of ``.env`` plus the environment overrides that win."""
    env_path = _root() / ".env"
    file_values = _parse_env_file(env_path)
    settings: Dict[str, str] = {}
    overridden: List[str] = []
    keys = set(file_values)
    keys.update(key for key in os.environ
                if key.startswith("TALOS_") or key in SAFE_ENV_KEYS)
    for key in sorted(keys):
        if key in SECRET_ENV_KEYS:
            continue
        if not (key.startswith("TALOS_") or key in SAFE_ENV_KEYS):
            continue
        file_value = file_values.get(key)
        env_value = os.environ.get(key)
        if (file_value is not None and env_value is not None
                and env_value != file_value):
            overridden.append(key)
        value = env_value if env_value is not None else file_value
        if value is not None:
            settings[key] = value
    secrets = {
        key: "set" if (file_values.get(key) or os.environ.get(key))
        else "unset"
        for key in sorted(SECRET_ENV_KEYS)
    }
    return {
        "file": ".env" if env_path.is_file() else None,
        "exists": env_path.is_file(),
        "settings": settings,
        "secrets": secrets,
        "overridden_by_environment": overridden,
    }


@mcp.resource(
    "talos://persona/{agent_id}",
    name="talos-persona-dossier",
    description=("A persona's mined YAML style_vector, persona_anchor, and "
                 "archived dossier summary from the agent library or the "
                 "parliament corpus archive."),
    mime_type="application/yaml",
)
def persona_resource(agent_id: str) -> str:
    """Return one persona's mined style metadata and dossier summary."""
    agent_id = (agent_id or "").strip()
    if not _AGENT_ID_RE.fullmatch(agent_id):
        return yaml.safe_dump({
            "error": "invalid agent_id",
            "agent_id": agent_id,
            "hint": "use letters, digits, underscore, dot, or hyphen",
        }, sort_keys=False, allow_unicode=True)

    note = _find_agent_note(agent_id)
    if note is None:
        return yaml.safe_dump({
            "error": "persona not found",
            "agent_id": agent_id,
            "searched": [str(entry) for entry in _agent_note_candidates(
                agent_id)],
            "suggestions": _agent_suggestions(agent_id),
        }, sort_keys=False, allow_unicode=True)

    try:
        text = note.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        return yaml.safe_dump({
            "error": f"could not read persona note: {exc}",
            "agent_id": agent_id,
            "source": _relative(note),
        }, sort_keys=False, allow_unicode=True)

    metadata, body = _split_frontmatter(text)
    yaml_error = metadata.pop("__yaml_error__", "")
    style_vector = metadata.get("style_vector")
    persona_anchor = str(metadata.get("persona_anchor") or "")
    payload = {
        "agent_id": str(metadata.get("agent_id") or agent_id),
        "source": _relative(note),
        "display_name": str(metadata.get("display_name")
                            or metadata.get("title") or ""),
        "persona_anchor": persona_anchor,
        "style_vector": style_vector,
        "mined": bool(style_vector or persona_anchor),
        "dossier": _dossier_summary(metadata, body),
    }
    if yaml_error:
        payload["frontmatter_error"] = yaml_error
    provenance = metadata.get("mining_provenance")
    if isinstance(provenance, dict):
        calibration = provenance.get("calibration")
        if not isinstance(calibration, dict):
            calibration = {}
        payload["mining_provenance"] = {
            "method": provenance.get("method"),
            "generated_at": provenance.get("generated_at"),
            "judge": provenance.get("judge"),
            "sample_size": calibration.get("sample_size"),
            "held_out_sessions": provenance.get("held_out_sessions"),
            "held_out_chunks": provenance.get("held_out_chunks"),
        }
    return yaml.safe_dump(payload, sort_keys=False, allow_unicode=True)


def _agent_note_candidates(agent_id: str) -> List[Path]:
    root = _root()
    candidates = [
        root / "data" / "parliament_corpus" / "personas" / "agents"
        / agent_id / "agent.md",
    ]
    for pattern in (
        f"data/users/*/agents/{agent_id}/agent.md",
        f"data/users/*/projects/*/agents/{agent_id}/agent.md",
    ):
        candidates.extend(sorted(root.glob(pattern)))
    unique: List[Path] = []
    seen = set()
    for candidate in candidates:
        key = str(candidate)
        if key not in seen:
            seen.add(key)
            unique.append(candidate)
    return unique


def _find_agent_note(agent_id: str) -> Optional[Path]:
    existing = [path for path in _agent_note_candidates(agent_id)
                if path.is_file()]
    if not existing:
        return None
    return max(existing, key=lambda path: path.stat().st_mtime)


def _split_frontmatter(text: str) -> Tuple[Dict[str, Any], str]:
    """Split Obsidian-style YAML frontmatter from a markdown body."""
    lines = text.splitlines(keepends=True)
    if not lines or lines[0].strip() != "---":
        return {}, text
    for index in range(1, len(lines)):
        if lines[index].strip() == "---":
            raw = "".join(lines[1:index])
            body = "".join(lines[index + 1:]).lstrip("\n")
            try:
                metadata = yaml.safe_load(raw) or {}
            except yaml.YAMLError as exc:
                metadata = {"__yaml_error__": str(exc)}
            if not isinstance(metadata, dict):
                metadata = {}
            return metadata, body
    return {}, text


def _dossier_summary(metadata: Dict[str, Any],
                     body: str) -> Dict[str, Any]:
    sections = [line.lstrip("#").strip()
                for line in body.splitlines()
                if line.startswith("## ")]
    return {
        "title": metadata.get("title"),
        "type": metadata.get("type"),
        "pipeline": metadata.get("pipeline"),
        "model": metadata.get("model"),
        "temperature": metadata.get("temperature"),
        "evidence_tier": metadata.get("evidence_tier"),
        "generated_at": metadata.get("generated_at"),
        "session_count": metadata.get("session_count"),
        "speech_turns": metadata.get("speech_turns"),
        "tags": metadata.get("tags") or [],
        "sections": sections[:20],
        "word_count": len(body.split()),
        "excerpt": _clip(_section_text(body, "IDENTITY AND EVIDENCE")
                         or body, 600),
    }


def _section_text(body: str, heading: str) -> str:
    """Return the paragraphs under ``## heading`` (first match)."""
    marker = f"## {heading}"
    lines = body.splitlines()
    for index, line in enumerate(lines):
        if line.strip() == marker:
            collected: List[str] = []
            for later in lines[index + 1:]:
                if later.startswith("## "):
                    break
                collected.append(later)
            return "\n".join(collected).strip()
    return ""


def _agent_suggestions(agent_id: str, limit: int = 5) -> List[str]:
    needle = agent_id.casefold()
    known: List[str] = []
    root = _root()
    corpus = root / "data" / "parliament_corpus" / "personas" / "agents"
    if corpus.is_dir():
        known.extend(path.name for path in corpus.iterdir() if path.is_dir())
    users = root / "data" / "users"
    if users.is_dir():
        for library in users.glob("*/agents"):
            if library.is_dir():
                known.extend(path.name for path in library.iterdir()
                             if path.is_dir())
    matches = sorted({name for name in known
                      if needle in name.casefold() or
                      name.casefold() in needle})
    return matches[:limit]


# ── Entry point ─────────────────────────────────────────────────────────────


def main(argv: Optional[Sequence[str]] = None) -> None:
    """Run the MCP server over stdio or streamable HTTP."""
    parser = argparse.ArgumentParser(
        prog=SERVER_NAME,
        description="MCP operator server for the Talos discourse studio.",
    )
    parser.add_argument(
        "--transport", choices=("stdio", "streamable-http"), default="stdio",
        help="MCP transport (default: stdio).",
    )
    parser.add_argument(
        "--host", default="127.0.0.1",
        help="HTTP bind host for streamable-http (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--port", type=int, default=DEFAULT_HTTP_PORT,
        help=f"HTTP port for streamable-http "
             f"(default: {DEFAULT_HTTP_PORT}).",
    )
    args = parser.parse_args(argv)
    mcp.settings.host = args.host
    mcp.settings.port = args.port
    mcp.run(transport=args.transport)


def _apply_sandbox_tool_filter() -> None:
    """Unregister non-sandbox tools when the server starts in public mode."""
    if not _jailed():
        return
    try:
        existing = {tool.name for tool in mcp._tool_manager._tools.values()}
    except Exception:  # noqa: BLE001 — best effort; guards still enforce
        existing = set()
    for name in sorted(existing - SANDBOX_ALLOWED_TOOLS):
        try:
            mcp.remove_tool(name)
        except Exception:  # noqa: BLE001
            pass


_apply_sandbox_tool_filter()


if __name__ == "__main__":
    main()
