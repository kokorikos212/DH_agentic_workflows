"""Agent identity: the ``(user_id, agent_id)`` pair and its directory names.

An agent is one prompt and one archive. Both live under a directory named by
``agent_id`` inside ``<project_root>/data/users/<user_id>/agents/``, so the
identity is also a filesystem address. That makes these strings a path
component: validate them strictly and refuse anything that could escape the
library, rather than silently normalising it into something else.

Ids are refused, never repaired. A caller that typo'd ``../other`` should
learn about it here, before a store directory is created somewhere it does
not belong.
"""

from __future__ import annotations

from pathlib import Path

MAX_ID_LENGTH = 80


class AgentIdError(ValueError):
    """An agent or user id that cannot safely name a directory."""


def _validate(value: str, label: str) -> str:
    if not isinstance(value, str):
        raise AgentIdError(f"{label} must be a string")
    stripped = value.strip()
    if not stripped:
        raise AgentIdError(f"{label} must not be blank")
    if len(stripped) > MAX_ID_LENGTH:
        raise AgentIdError(
            f"{label} must be at most {MAX_ID_LENGTH} characters")
    if stripped in {".", ".."}:
        raise AgentIdError(f"{label} must not be {stripped!r}")
    if any(character in stripped for character in ("/", "\\", "\x00")):
        raise AgentIdError(
            f"{label} must not contain '/', '\\\\' or NUL")
    return stripped


def validate_agent_id(agent_id: str) -> str:
    """Return ``agent_id`` stripped, or raise ``AgentIdError``."""
    return _validate(agent_id, "agent_id")


def validate_user_id(user_id: str) -> str:
    """Return ``user_id`` stripped, or raise ``AgentIdError``."""
    return _validate(user_id, "user_id")


def validate_project_id(project_id: str) -> str:
    """Return ``project_id`` stripped, or raise ``AgentIdError``.

    Project ids name a directory under ``data/users/<user>/projects/``; the
    same path-component rules as user and agent ids apply.
    """
    return _validate(project_id, "project_id")


def agent_library_dir(user_id: str) -> Path:
    """``<project_root>/data/users/<user_id>/agents`` — never created here."""
    from src.config import config  # Digital_Humanities

    return (Path(config.project_root) / "data" / "users"
            / validate_user_id(user_id) / "agents")
