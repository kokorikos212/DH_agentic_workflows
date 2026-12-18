"""Shared filename guard for the account folder outside the Verse safe."""

from __future__ import annotations

from typing import Any, Iterable

#: Files that carry credentials or account secrets. They are omitted from
#: listings and refused by read/download anywhere below ``data/users/<user>``
#: except inside the user's own ``<user>_Verse`` safe.
PRIVATE_FILENAMES = frozenset({
    ".credentials.json", "credentials.json",
    "settings.json", ".settings.json",
    ".env", ".env.local", "keys.json", "auth.json", "secrets.json",
    ".netrc", ".git-credentials", "id_rsa", "id_ed25519",
})


def contains_private_name(parts: Iterable[Any]) -> bool:
    """True when any path component names a credential-bearing file."""
    return any(str(part).casefold() in PRIVATE_FILENAMES for part in parts)
