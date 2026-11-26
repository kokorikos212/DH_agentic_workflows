"""``talos-operator`` — an MCP server for the Talos discourse studio.

The server lets an MCP-compatible operator assistant (chat-gini, Claude Code,
Cursor, a Studio MCP client bridge, …) inspect and edit repository files,
search the workspace, run project commands, and read studio health and persona
dossiers.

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
  carry a warning while the studio is listening on port 7860.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import socket
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Literal, Optional, Sequence, Tuple

import yaml
from mcp.server.fastmcp import FastMCP

SERVER_NAME = "talos-operator"
DEFAULT_HTTP_PORT = 8765
STUDIO_PORT = 7860
LAB_ENDPOINTS: Tuple[Dict[str, Any], ...] = (
    {"name": "gemma", "host": "139.91.183.23", "port": 1234},
    {"name": "qwen", "host": "139.91.183.23", "port": 12345},
)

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


def _root() -> Path:
    """Read the module-level root so tests can monkeypatch it."""
    return Path(PROJECT_ROOT)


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


def _resolve_inside_root(path: str) -> Path:
    """Resolve *path* against the root and reject anything that escapes it."""
    raw = Path(str(path or ".")).expanduser()
    candidate = raw if raw.is_absolute() else _root() / raw
    resolved = candidate.resolve(strict=False)
    root = _root().resolve()
    if resolved != root and root not in resolved.parents:
        raise ValueError(
            f"path escapes the project root ({root}): {path}")
    return resolved


def _is_skipped(path: Path) -> bool:
    try:
        parts = path.resolve(strict=False).relative_to(
            _root().resolve()).parts
    except ValueError:
        parts = path.parts
    return any(part in SKIP_DIRS for part in parts)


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


def _audit(entry: Dict[str, Any]) -> None:
    """Append one JSON line to ``logs/operator_audit.jsonl``."""
    log_path = _root() / "logs" / AUDIT_LOG_NAME
    log_path.parent.mkdir(parents=True, exist_ok=True)
    record = {"ts": _now(), **entry}
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False,
                                default=str) + "\n")


mcp = FastMCP(
    SERVER_NAME,
    instructions=(
        "Operate the Talos discourse studio checkout. Read and edit project "
        "files (edits are backed up as .bak and audited under "
        "logs/operator_audit.jsonl), search the workspace, run project "
        "commands, inspect experiment and persona-validation reports, and "
        "read studio health and persona dossiers. Every path is confined to "
        "the repository; the studio's embedded Qdrant is single-writer, so "
        "stop port 7860 before writing to rag/qdrant."
    ),
    host="127.0.0.1",
    port=DEFAULT_HTTP_PORT,
    log_level=_LOG_LEVEL,
)


# ── Tools ───────────────────────────────────────────────────────────────────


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
    try:
        candidates = sorted(
            (p for p in base.rglob(pattern)
             if p.is_file() and not _is_skipped(p)),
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


# ── Resources ───────────────────────────────────────────────────────────────


@mcp.resource(
    "talos://status/health",
    name="talos-status-health",
    description=("Studio port, lab vLLM endpoints, and active .env settings. "
                 "Secret values are reported only as set/unset."),
    mime_type="application/yaml",
)
def health_resource() -> str:
    """Report studio, lab endpoint, and .env health as YAML."""
    with ThreadPoolExecutor(max_workers=1 + len(LAB_ENDPOINTS)) as pool:
        studio_future = pool.submit(
            _probe_tcp, "127.0.0.1", STUDIO_PORT, 0.6)
        endpoint_futures = [
            (endpoint,
             pool.submit(_probe_tcp, endpoint["host"], endpoint["port"], 0.8))
            for endpoint in LAB_ENDPOINTS
        ]
        studio_probe = studio_future.result()
        endpoints = []
        for endpoint, future in endpoint_futures:
            probe = future.result()
            endpoints.append({
                "name": endpoint["name"],
                "host": endpoint["host"],
                "port": endpoint["port"],
                "url": f"http://{endpoint['host']}:{endpoint['port']}/v1",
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


if __name__ == "__main__":
    main()
