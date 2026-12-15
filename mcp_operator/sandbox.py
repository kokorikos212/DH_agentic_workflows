"""Reusable SandboxJail path resolver for public-mode operator tools.

The jail is rooted at one verified user's active project folder
(``data/users/<user_id>/projects/<project_id>/``). Every requested path is
resolved relative to that root; absolute paths, credential filenames,
repository-root directories and symlinks resolving outside the root are
rejected with ``PermissionError`` (rendered by MCP as a permission denial).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable, Optional

FORBIDDEN_NAMES = frozenset({
    ".credentials.json", "credentials.json", "settings.json",
    ".settings.json", ".env", "keys.json", "auth.json", "secrets.json",
})
FORBIDDEN_TOP_LEVEL = frozenset({
    "src", "engines", "docs", "scripts", "tests", "frontend", ".git",
    "venv", ".venv", "node_modules", "logs",
})


def is_forbidden_name(name: str) -> bool:
    lowered = str(name or "").casefold()
    if lowered == ".env.example":
        return False
    return lowered in FORBIDDEN_NAMES or lowered.startswith(".env.")


class SandboxJail:
    """Resolve paths strictly inside one sandbox root."""

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root).expanduser().resolve(strict=False)

    @classmethod
    def from_env(cls, env_name: str = "TALOS_OPERATOR_SANDBOX_ROOT"
                 ) -> Optional["SandboxJail"]:
        raw = os.environ.get(env_name, "").strip()
        if not raw:
            return None
        return cls(raw)

    def resolve(self, path: str) -> Path:
        raw = Path(str(path or ".")).expanduser()
        if raw.is_absolute():
            raise PermissionError(
                "permission denied: absolute paths are not allowed in the "
                "sandbox")
        if any(is_forbidden_name(part) for part in raw.parts):
            raise PermissionError(
                "permission denied: credential files are not accessible")
        if (raw.parts
                and raw.parts[0].casefold() in FORBIDDEN_TOP_LEVEL):
            raise PermissionError(
                "permission denied: path is outside the project sandbox")
        current = self.root
        for part in raw.parts:
            current = current / part
            if current.is_symlink():
                try:
                    link_target = current.resolve(strict=False)
                except OSError as exc:
                    raise PermissionError(
                        "permission denied: unresolvable symlink") from exc
                if (link_target != self.root
                        and self.root not in link_target.parents):
                    raise PermissionError(
                        "permission denied: symlink escapes the sandbox")
        resolved = (self.root / raw).resolve(strict=False)
        if resolved != self.root and self.root not in resolved.parents:
            raise PermissionError(
                "permission denied: path escapes the sandbox jail")
        return resolved

    def is_inside(self, path: Path | str) -> bool:
        try:
            resolved = Path(path).resolve(strict=False)
        except OSError:
            return False
        return resolved == self.root or self.root in resolved.parents


__all__ = [
    "SandboxJail", "FORBIDDEN_NAMES", "FORBIDDEN_TOP_LEVEL",
    "is_forbidden_name",
]
