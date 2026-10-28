"""Write a persona prompt back into its Obsidian workflow note.

The Studio's chat can show a note body, but until this module existed the body
was read-only: changing a persona meant opening Obsidian. The writer finds the
one note whose effective agent id is the requested one, replaces the note body
and leaves the YAML frontmatter untouched. It mirrors the parser's lookup and
note-type rules so "the agent on the canvas" and "the note we edit" cannot
disagree.

Writes are deliberately narrow. A request may only touch a regular Markdown
file discovered inside the vault, never a symlink, and never a path derived
from the agent id. The file is replaced atomically, so a failed save leaves
the previous prompt in place.
"""

from __future__ import annotations

import os
import stat
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import List

import frontmatter

_AGENT_NODE_TYPE = "agent-workflow-node"
MAX_PROMPT_BYTES = 200_000


class AgentPromptError(ValueError):
    """A prompt save was refused; the message is safe to show the user."""


@dataclass(frozen=True)
class SavedPrompt:
    """The persisted body plus the identity the caller can display."""

    agent_id: str
    system_prompt: str
    note_path: str
    byte_count: int


def save_agent_prompt(
    vault_path: Path,
    agent_id: str,
    prompt: str,
) -> SavedPrompt:
    """Replace the body of *agent_id*'s note with *prompt*.

    ``agent_id`` is matched exactly against the same effective id the workflow
    parser uses (frontmatter ``agent_id``, else the file stem). The note must
    be typed ``agent-workflow-node`` and live directly under *vault_path*
    after resolution. Zero or multiple matches are refused rather than guessed
    at, and a symlink is never written through.
    """
    vault = Path(vault_path).resolve()
    if not vault.is_dir():
        raise AgentPromptError(f"Vault path '{vault}' not found.")

    if not isinstance(agent_id, str) or not agent_id.strip():
        raise AgentPromptError("A non-empty 'agent_id' string is required.")
    agent_id = agent_id.strip()

    body, byte_count = _normalise_prompt(prompt)
    note_path = _find_note(vault, agent_id)
    _replace_body(note_path, body)

    return SavedPrompt(
        agent_id=agent_id,
        system_prompt=body,
        note_path=note_path.relative_to(vault).as_posix(),
        byte_count=byte_count,
    )


def _normalise_prompt(prompt: object) -> tuple[str, int]:
    if not isinstance(prompt, str):
        raise AgentPromptError("A non-empty 'prompt' string is required.")
    body = prompt.replace("\r\n", "\n").replace("\r", "\n").strip("\n")
    if not body.strip():
        raise AgentPromptError("A non-empty 'prompt' string is required.")
    byte_count = len(body.encode("utf-8"))
    if byte_count > MAX_PROMPT_BYTES:
        raise AgentPromptError(
            f"The prompt is too large ({byte_count} bytes; "
            f"the limit is {MAX_PROMPT_BYTES})."
        )
    return body, byte_count


def _find_note(vault: Path, agent_id: str) -> Path:
    matches: List[Path] = []
    for candidate in sorted(vault.glob("**/*.md")):
        # A symlinked note that resolves outside the vault would let a save
        # write beyond the project. Refuse the matching note by name instead
        # of following it; the user can see which path is the problem.
        if candidate.is_symlink():
            if _declares_agent(candidate, agent_id):
                raise AgentPromptError(
                    f"Vault note '{candidate.relative_to(vault).as_posix()}' "
                    "is a symlink; refusing to write through it."
                )
            continue

        try:
            resolved = candidate.resolve()
        except (OSError, ValueError):
            continue
        if not resolved.is_relative_to(vault) or not resolved.is_file():
            continue
        if _declares_agent(resolved, agent_id):
            matches.append(resolved)

    if not matches:
        raise AgentPromptError(
            f"Agent '{agent_id}' was not found in the vault.")
    if len(matches) > 1:
        names = ", ".join(path.relative_to(vault).as_posix()
                          for path in matches)
        raise AgentPromptError(
            f"Agent '{agent_id}' is declared by more than one vault note "
            f"({names}); refusing to choose one."
        )
    return matches[0]


def _declares_agent(note_path: Path, agent_id: str) -> bool:
    try:
        post = frontmatter.load(note_path)
    except Exception:  # noqa: BLE001 — one unreadable note must not break a save
        return False
    metadata = post.metadata or {}
    if metadata.get("type") != _AGENT_NODE_TYPE:
        return False
    effective_id = str(metadata.get("agent_id") or note_path.stem)
    return effective_id == agent_id


def _replace_body(note_path: Path, body: str) -> None:
    try:
        post = frontmatter.load(note_path)
    except Exception as exc:  # noqa: BLE001 — reported as a refused save
        raise AgentPromptError(
            f"Vault note '{note_path.name}' could not be read: {exc}") from exc

    post.content = body
    rendered = frontmatter.dumps(post)
    if not rendered.endswith("\n"):
        rendered += "\n"

    descriptor, temporary = tempfile.mkstemp(
        dir=str(note_path.parent),
        prefix=f".{note_path.name}.",
        suffix=".tmp",
        text=True,
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(rendered)
            handle.flush()
            os.fsync(handle.fileno())
        # Keep the note's own mode where the filesystem exposes one; the
        # temporary file otherwise inherits mkstemp's 0600.
        try:
            os.chmod(temporary, stat.S_IMODE(note_path.stat().st_mode))
        except OSError:
            pass
        os.replace(temporary, note_path)
    except BaseException:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise
