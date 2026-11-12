"""Read a persona note and write its prompt (and editable metadata) back.

The Studio's chat can show a note body, but until this module existed the body
was read-only: changing a persona meant opening Obsidian. The reader and the
writer find the one note whose effective agent id is the requested one. The
original writer replaced the body and left the YAML frontmatter untouched; the
note API adds ``model``, ``temperature`` and ``stage`` as the only editable
frontmatter keys. Both mirror the parser's lookup and note-type rules so "the
agent on the canvas" and "the note we edit" cannot disagree.

Writes are deliberately narrow. A request may only touch a regular Markdown
file discovered inside the vault, never a symlink, and never a path derived
from the agent id. The file is replaced atomically, so a failed save leaves
the previous prompt in place.
"""

from __future__ import annotations

import math
import os
import stat
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Mapping, Optional

import frontmatter

_AGENT_NODE_TYPE = "agent-workflow-node"
MAX_PROMPT_BYTES = 200_000
MAX_MODEL_CHARS = 200
MAX_STAGE_CHARS = 100


class AgentPromptError(ValueError):
    """A prompt save was refused; the message is safe to show the user."""


@dataclass(frozen=True)
class SavedPrompt:
    """The persisted body plus the identity the caller can display."""

    agent_id: str
    system_prompt: str
    note_path: str
    byte_count: int


@dataclass(frozen=True)
class AgentNote:
    """One persona note: its editable metadata plus the prompt body."""

    agent_id: str
    label: str
    model: str
    temperature: Optional[float]
    stage: Optional[str]
    pipeline: str
    system_prompt: str
    note_path: str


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

    This is the prompt-only save the chat uses; it delegates to
    :func:`save_agent_note` so both surfaces share the same validation,
    lookup and atomic write.
    """
    note = save_agent_note(vault_path, agent_id, system_prompt=prompt)
    return SavedPrompt(
        agent_id=note.agent_id,
        system_prompt=note.system_prompt,
        note_path=note.note_path,
        byte_count=len(note.system_prompt.encode("utf-8")),
    )


def find_agent_note(vault_path: Path, agent_id: str) -> Optional[Path]:
    """Return the one note whose effective id is *agent_id*, else ``None``.

    The lookup is shared by the readers, the writer and canonical resolution
    so all of them agree on which note is the persona. A duplicate id or a
    symlink that declares the id is still refused: ambiguity must never be
    resolved by picking one file.
    """
    vault = Path(vault_path).resolve()
    if not vault.is_dir():
        return None

    if not isinstance(agent_id, str) or not agent_id.strip():
        raise AgentPromptError("A non-empty 'agent_id' string is required.")
    agent_id = agent_id.strip()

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
        return None
    if len(matches) > 1:
        names = ", ".join(path.relative_to(vault).as_posix()
                          for path in matches)
        raise AgentPromptError(
            f"Agent '{agent_id}' is declared by more than one vault note "
            f"({names}); refusing to choose one."
        )
    return matches[0]


def write_agent_note(
    note_path: Path,
    *,
    metadata: Mapping[str, Any],
    system_prompt: str,
) -> Path:
    """Create or replace *note_path* with *metadata* and the prompt body.

    Used for canonical records and binding notes, which do not exist before
    the write. The body is normalised exactly like an inspector save, the
    parent folder is created, and a symlink is refused so a write can never
    escape the library or the vault.
    """
    path = Path(note_path)
    if path.is_symlink():
        raise AgentPromptError(
            f"Note '{path.name}' is a symlink; refusing to write through it.")
    body, _ = _normalise_prompt(system_prompt)
    if not isinstance(metadata, Mapping):
        raise AgentPromptError("Note metadata must be a mapping.")
    path.parent.mkdir(parents=True, exist_ok=True)
    post = frontmatter.Post(body, **dict(metadata))
    _write_post(path, post)
    return path


def load_agent_note(vault_path: Path, agent_id: str) -> AgentNote:
    """Return the one persona note whose effective id is *agent_id*.

    The lookup is the same one the save path uses, so the note the inspector
    reads is the note a save would edit. ``label`` falls back from the
    ``label`` key to ``title`` to the file stem, the parser's own preference
    order; a quoted numeric ``temperature`` is coerced with ``float`` exactly
    like the workflow parser does.
    """
    vault = Path(vault_path).resolve()
    if not vault.is_dir():
        raise AgentPromptError(f"Vault path '{vault}' not found.")

    if not isinstance(agent_id, str) or not agent_id.strip():
        raise AgentPromptError("A non-empty 'agent_id' string is required.")
    agent_id = agent_id.strip()

    note_path = _find_note(vault, agent_id)
    post = _load_post(note_path)
    metadata = post.metadata or {}
    return AgentNote(
        agent_id=agent_id,
        label=str(metadata.get("label") or metadata.get("title")
                  or note_path.stem),
        model=str(metadata.get("model") or ""),
        temperature=_coerce_temperature(metadata.get("temperature")),
        stage=_coerce_stage(metadata.get("stage")),
        pipeline=str(metadata.get("pipeline") or "default"),
        system_prompt=post.content,
        note_path=note_path.relative_to(vault).as_posix(),
    )


def save_agent_note(
    vault_path: Path,
    agent_id: str,
    *,
    system_prompt: str,
    model: Optional[str] = None,
    temperature: Optional[float] = None,
    stage: Optional[str] = None,
) -> AgentNote:
    """Write *system_prompt* and the supplied metadata into one persona note.

    ``None`` means "leave this metadata key unchanged" for all three fields.
    ``stage`` that trims to the empty string removes the key. Every other
    frontmatter key is preserved; the body is normalised and size-checked
    exactly as :func:`save_agent_prompt` always did, and the replacement is
    atomic.
    """
    vault = Path(vault_path).resolve()
    if not vault.is_dir():
        raise AgentPromptError(f"Vault path '{vault}' not found.")

    if not isinstance(agent_id, str) or not agent_id.strip():
        raise AgentPromptError("A non-empty 'agent_id' string is required.")
    agent_id = agent_id.strip()

    body, _ = _normalise_prompt(system_prompt)
    clean_model = _validated_model(model)
    clean_temperature = _validated_temperature(temperature)
    clean_stage = _validated_stage(stage)

    note_path = _find_note(vault, agent_id)
    post = _load_post(note_path)
    metadata = post.metadata
    if clean_model is not None:
        metadata["model"] = clean_model
    if clean_temperature is not None:
        metadata["temperature"] = clean_temperature
    if clean_stage is not None:
        if clean_stage:
            metadata["stage"] = clean_stage
        else:
            metadata.pop("stage", None)
    post.content = body
    _write_post(note_path, post)

    return AgentNote(
        agent_id=agent_id,
        label=str(metadata.get("label") or metadata.get("title")
                  or note_path.stem),
        model=str(metadata.get("model") or ""),
        temperature=_coerce_temperature(metadata.get("temperature")),
        stage=_coerce_stage(metadata.get("stage")),
        pipeline=str(metadata.get("pipeline") or "default"),
        system_prompt=body,
        note_path=note_path.relative_to(vault).as_posix(),
    )


def _coerce_temperature(value: object) -> Optional[float]:
    """Return *value* as a finite float, or ``None`` when it is not usable.

    Hand-edited YAML admits values ``float`` accepts but JSON cannot carry:
    ``.nan``/``.inf`` (non-finite) and integers too large for a float
    (``OverflowError``). Returning ``None`` keeps a broken temperature from
    turning a read or a post-write response into a 500.
    """
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _coerce_stage(value: object) -> Optional[str]:
    """Return *value* stripped, or ``None`` when absent or blank."""
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _validated_model(model: Optional[str]) -> Optional[str]:
    if model is None:
        return None
    if not isinstance(model, str) or not model.strip():
        raise AgentPromptError("A non-empty 'model' string is required.")
    model = model.strip()
    if len(model) > MAX_MODEL_CHARS:
        raise AgentPromptError(
            f"The model is too long ({len(model)} characters; "
            f"the limit is {MAX_MODEL_CHARS})."
        )
    return model


def _validated_temperature(temperature: Optional[float]) -> Optional[float]:
    if temperature is None:
        return None
    if (isinstance(temperature, bool)
            or not isinstance(temperature, (int, float))
            or not 0 <= temperature <= 2):
        raise AgentPromptError(
            f"'temperature' must be a number between 0 and 2 "
            f"(got {temperature!r})."
        )
    return float(temperature)


def _validated_stage(stage: Optional[str]) -> Optional[str]:
    if stage is None:
        return None
    if not isinstance(stage, str):
        raise AgentPromptError(
            "'stage' must be a string of at most 100 characters.")
    stage = stage.strip()
    if len(stage) > MAX_STAGE_CHARS:
        raise AgentPromptError(
            f"The stage is too long ({len(stage)} characters; "
            f"the limit is {MAX_STAGE_CHARS})."
        )
    return stage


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
    note_path = find_agent_note(vault, agent_id)
    if note_path is None:
        raise AgentPromptError(
            f"Agent '{agent_id.strip()}' was not found in the vault.")
    return note_path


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


def _load_post(note_path: Path) -> frontmatter.Post:
    try:
        return frontmatter.load(note_path)
    except Exception as exc:  # noqa: BLE001 — reported as a refused save
        raise AgentPromptError(
            f"Vault note '{note_path.name}' could not be read: {exc}") from exc


def _write_post(note_path: Path, post: frontmatter.Post) -> None:
    """Atomically replace *note_path* with the rendered *post*.

    The temporary file lives beside the note, is fsynced, inherits the note's
    mode and is renamed over it; on any failure the temporary file is removed
    so a refused save leaves no residue.
    """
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
