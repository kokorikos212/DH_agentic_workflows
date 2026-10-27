"""Read-only file inspection for the studio agent.

The agent can only explain what the toolset does if it can read the code that
implements it. This module adds that capability without widening the write or
multi-tenant boundaries:

* ``read_file`` (scope ``project``, the default) reads any UTF-8 text file in
  the caller's own project sandbox — transcripts, notes, graphs, collection
  plans, manifests, saved sources and so on. The shared sandbox guard in
  :func:`talos_src.core.ingestion.service.resolve_sandbox_path` refuses ``..``,
  absolute paths and symlink escapes.
* ``read_file`` (scope ``source``) reads this application's code and
  documentation in read-only mode, so the agent can inspect the tools it was
  given. Only an explicit allowlist of code/documentation roots is exposed;
  user data (``data/``), dotfiles such as ``.env``, credential files and
  binary media are refused.

``list_directory`` in :mod:`db_tools` uses the same source-scope helpers, so
the agent can browse the tree before reading a file.
"""

from __future__ import annotations

import json
import re
from pathlib import Path, PurePosixPath
from typing import Any, Literal

from pydantic import BaseModel, Field

from ..base_tool import BaseAgentTool

#: The agent loop truncates every tool result at 4 000 characters
#: (``src/routers/agent.py``); budget below it and page instead.
_MAX_RESULT_CHARS = 3800
#: A text read larger than this is refused rather than pulled into memory.
_MAX_FILE_BYTES = 2 * 1024 * 1024
#: One pathological line (minified JS, a base64 blob) must not consume the
#: whole tool result.
_MAX_LINE_CHARS = 2000
#: Cap on a recursive listing; the model can narrow the path when it needs
#: more, and a huge tree would otherwise crowd out the conversation.
MAX_LIST_ENTRIES = 300

#: Application roots the source scope may read. Everything else is refused,
#: which keeps ``data/users`` (other tenants' sandboxes), ``.git`` and local
#: virtualenvs out of reach by construction.
SOURCE_ROOTS = frozenset({
    "src",
    "engines",
    "docs",
    "scripts",
    "tests",
    "frontend",
})

#: Root-level files that describe or boot the application. Dotfiles are not
#: listed unless they are explicitly safe (``.env.example``).
SOURCE_ROOT_FILES = frozenset({
    "app.py",
    "README.md",
    ".env.example",
    "requirements.txt",
    "requirements-notebook.txt",
    "initiate.bash",
    "pyproject.toml",
    "pytest.ini",
    "setup.cfg",
})

#: Directory names that are never descended into, even inside an allowed root.
DENIED_PARTS = frozenset({
    ".git",
    ".hg",
    ".svn",
    ".venv",
    "venv",
    "node_modules",
    "dist",
    "__pycache__",
    ".agent_backups",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".tox",
})

#: Binary extensions that cannot be meaningfully read as text.
BINARY_SUFFIXES = frozenset({
    ".pdf", ".png", ".jpg", ".jpeg", ".gif", ".webp", ".ico", ".heic",
    ".mp3", ".m4a", ".wav", ".mp4", ".webm", ".ogg", ".flac",
    ".zip", ".gz", ".tar", ".7z", ".db", ".sqlite", ".sqlite3", ".duckdb",
    ".xlsx", ".docx", ".pptx", ".woff", ".woff2", ".ttf", ".otf",
    ".bin", ".pkl", ".npy", ".npz", ".pt", ".pth", ".h5", ".onnx",
    ".safetensors", ".gguf", ".so", ".dylib", ".dll", ".exe",
})

_ABSOLUTE_WINDOWS_RE = re.compile(r"^[A-Za-z]:[\\/]")


def _json(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def _is_secret_name(name: str) -> bool:
    """True for credential-bearing files that must never reach the model."""
    lowered = name.lower()
    if lowered == ".env.example":
        return False
    if lowered == ".env" or lowered.startswith(".env."):
        return True
    return lowered in {
        ".credentials.json",
        "id_rsa",
        "id_dsa",
        "id_ed25519",
    } or lowered.endswith((".pem", ".key", ".p12", ".pfx"))


def source_root() -> Path:
    """The application root that the ``source`` scope is anchored to."""
    from ....paths import PROJECT_ROOT

    return PROJECT_ROOT.resolve()


def is_denied_part(part: str) -> bool:
    """True for a directory name the source walker must prune."""
    return part in DENIED_PARTS


def source_path_allowed(relative: Path) -> bool:
    """Whether an application-relative path may be listed or read.

    The rule is deliberately an allowlist: only the code/documentation roots
    and a short list of root files are visible. ``data/`` (user sandboxes and
    credentials), dotfiles and binary/credential names are refused.
    """
    parts = relative.parts
    if not parts or parts[0] == "data":
        return False
    if any(part in DENIED_PARTS for part in parts):
        return False
    if any(_is_secret_name(part) for part in parts):
        return False
    if parts[0] in SOURCE_ROOTS:
        return True
    return len(parts) == 1 and parts[0] in SOURCE_ROOT_FILES


def resolve_source_path(relative_path: str) -> Path:
    """Resolve a source-scope path, raising ``ValueError`` when it is refused.

    ``relative_path`` must be relative to :func:`source_root`. Parent
    segments, absolute paths, symlink escapes and non-allowlisted targets are
    all rejected before any file is opened.
    """
    raw = (relative_path or "").strip().replace("\\", "/")
    if not raw:
        raise ValueError("path is required.")
    if raw.startswith("/") or _ABSOLUTE_WINDOWS_RE.match(raw):
        raise ValueError("path must be relative to the application source "
                         "root.")
    candidate = PurePosixPath(raw)
    if ".." in candidate.parts:
        raise ValueError("path escapes the application source root.")
    root = source_root()
    try:
        target = (root / candidate).resolve()
    except (OSError, ValueError) as exc:
        raise ValueError(f"invalid path ({exc}).") from exc
    if target != root and root not in target.parents:
        raise ValueError("path escapes the application source root.")
    if target == root:
        return root
    relative = target.relative_to(root)
    if not source_path_allowed(relative):
        raise ValueError(
            f"'{relative.as_posix()}' is not readable in the source scope; "
            "only the application code and documentation roots are exposed.")
    return target


def _resolve_project_path(user: str, project: str, relative_path: str) -> \
        tuple[Path, Path]:
    """Resolve a project-scope path through the shared sandbox guard."""
    from ...ingestion.service import SandboxPathError, resolve_sandbox_path

    try:
        return resolve_sandbox_path(user, project, relative_path)
    except SandboxPathError as exc:
        raise ValueError(str(exc)) from exc


def _read_text_file(target: Path) -> str:
    """Read a UTF-8 text file, refusing directories and binary payloads."""
    if target.is_dir():
        raise ValueError(f"'{target.name}' is a directory, not a file.")
    if not target.is_file():
        raise ValueError(f"file not found: {target.name}")
    try:
        size = target.stat().st_size
    except OSError as exc:
        raise ValueError(f"could not stat '{target.name}': {exc}") from exc
    if size > _MAX_FILE_BYTES:
        raise ValueError(
            f"file is too large to read ({size:,} bytes; limit "
            f"{_MAX_FILE_BYTES:,}).")
    if target.suffix.lower() in BINARY_SUFFIXES:
        raise ValueError(
            f"'{target.name}' is a binary file; use a text export or the "
            "dedicated tool for this format.")
    try:
        data = target.read_bytes()
    except OSError as exc:
        raise ValueError(f"could not read '{target.name}': {exc}") from exc
    if b"\x00" in data:
        raise ValueError(
            f"'{target.name}' is a binary file; it is not readable as text.")
    return data.decode("utf-8", errors="replace")


def _window_payload(scope: str, relative: str, text: str,
                    start_line: int, max_lines: int) -> dict[str, Any]:
    """Number a line window and trim it to the agent's result budget."""
    lines = text.splitlines()
    total = len(lines)
    start = min(max(1, start_line), total + 1) if total else 1
    end = min(total, start + max_lines - 1) if start <= total else start - 1

    numbered: list[str] = []
    for offset, line in enumerate(lines[start - 1:end]):
        if len(line) > _MAX_LINE_CHARS:
            line = line[:_MAX_LINE_CHARS] + " …[line truncated]"
        numbered.append(f"{start + offset}\t{line}")

    payload: dict[str, Any] = {
        "ok": True,
        "scope": scope,
        "path": relative,
        "start_line": start,
        "end_line": end,
        "total_lines": total,
        "truncated": end < total,
        "next_start": end + 1 if end < total else None,
        "content": "\n".join(numbered),
    }
    # JSON escaping can inflate the content, so measure the encoded reply and
    # drop trailing lines until it fits. Paging is preserved through
    # ``next_start``.
    while len(_json(payload)) > _MAX_RESULT_CHARS and payload["content"]:
        kept = payload["content"].splitlines()[:-1]
        payload["content"] = "\n".join(kept)
        payload["end_line"] = start + len(kept) - 1
        payload["truncated"] = True
        payload["next_start"] = payload["end_line"] + 1
    return payload


class ReadFileInput(BaseModel):
    path: str = Field(
        description="File to read. scope='project' (default): relative to "
                    "the project sandbox, e.g. 'documents/transcript.md'. "
                    "scope='source': relative to the application root, e.g. "
                    "'src/core/agent/tools/parliament_tools.py'.")
    scope: Literal["project", "source"] = Field(
        default="project",
        description="'project' reads this workspace's artifacts; 'source' "
                    "reads the application code and documentation that "
                    "define the available tools (read-only).")
    start_line: int = Field(
        default=1, ge=1,
        description="First 1-based line to return (default 1).")
    max_lines: int = Field(
        default=200, ge=1, le=1000,
        description="Maximum number of lines to return (default 200).")


class ReadFileTool(BaseAgentTool):
    name = "read_file"
    description = (
        "Read a UTF-8 text file, read-only. scope='project' (default) reads "
        "from the current user/project sandbox: transcripts, notes, graphs, "
        "collection plans, manifests, saved sources and other artifacts. "
        "scope='source' reads the application's own code and documentation "
        "(src/, engines/, docs/, scripts/, tests/, frontend/ and root files "
        "such as app.py) so you can explain exactly what the available tools "
        "do. Returns numbered lines and pages long files with `next_start`; "
        "increase `start_line` to continue. Binary files, user data outside "
        "the sandbox, and .env/credential files are refused.")
    args_schema = ReadFileInput

    def run(self, user: str, project: str, path: str,
            scope: str = "project", start_line: int = 1,
            max_lines: int = 200) -> str:
        try:
            if scope == "source":
                root = source_root()
                target = resolve_source_path(path)
            elif scope == "project":
                root, target = _resolve_project_path(user, project, path)
            else:
                raise ValueError(
                    f"unknown scope '{scope}'; use 'project' or 'source'.")

            text = _read_text_file(target)
            relative = (target.relative_to(root).as_posix()
                        if target != root else ".")
            return _json(_window_payload(
                scope, relative, text, start_line, max_lines))
        except (ValueError, OSError) as exc:
            return _json({"ok": False, "error": str(exc)})
