"""Durable conversation transcripts inside the active user's project.

Every interactive chat and deliberation run can mirror itself into

    <PROJECT_ROOT>/Verse/conversations_log/<YYYYMMDD_HHMMSS>_<id>.json
    <PROJECT_ROOT>/Verse/conversations_log/<YYYYMMDD_HHMMSS>_<id>.md

The JSON record is the machine-readable source of truth (turns, timestamps,
agents, cognitive mode, RAG ids and the DeepThought trace).  The Markdown
record is the Obsidian-friendly view: clean spoken text, with each reasoning
trace collapsed inside a ``<details>`` block.

Writes are atomic (``.tmp`` + ``os.replace``) and happen after every completed
turn, so an interrupted overnight run keeps everything committed so far.
The log directory sits beside the vault, not inside a Qdrant store, so the
two never contend for a lock.
"""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional

logger = logging.getLogger("talos.telemetry.conversations")

LOG_DIR_NAME = "conversations_log"
_UNSAFE_NAME = re.compile(r"[^A-Za-z0-9._-]+")


class ConversationLogError(ValueError):
    """A conversation id or transcript is not usable."""


def _now() -> datetime:
    return datetime.now(timezone.utc).astimezone()


def _iso(value: Optional[datetime] = None) -> str:
    return (value or _now()).isoformat(timespec="seconds")


def safe_name(value: str, *, limit: int = 80) -> str:
    """A filesystem-safe stem; never empty and never a path fragment."""
    text = _UNSAFE_NAME.sub("_", str(value or "").strip()).strip("._-")
    return (text or "conversation")[:limit]


def conversations_dir(user_id: str, project_id: str) -> Path:
    """``<project>/Verse/conversations_log``, created on demand."""
    from src.config import resolve_project_dir

    project = resolve_project_dir(user_id, project_id)
    path = Path(project) / "Verse" / LOG_DIR_NAME
    path.mkdir(parents=True, exist_ok=True)
    return path


def _write_atomic(path: Path, text: str) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def repair_streamed_reasoning(text: str) -> str:
    """Repair a trace saved by the old streaming collector.

    That collector joined every provider token delta with a newline, so a
    saved trace read ``The\\n user is\\n asking`` or even ``Kyriak\\n os``.
    New traces are joined verbatim; this read-time repair keeps old logs and
    their Markdown exports readable.
    """
    normalized = str(text or "").replace("\r\n", "\n").strip()
    if not normalized:
        return ""
    lines = normalized.split("\n")
    newlines = normalized.count("\n")
    average_line = len(normalized) / max(1, len(lines))
    word_splits = 0
    for index, char in enumerate(normalized):
        if char != "\n" or index == 0 or index + 1 >= len(normalized):
            continue
        if normalized[index - 1] == "\n" or normalized[index + 1] == "\n":
            continue
        if normalized[index - 1].isalnum() and normalized[index + 1].isalnum():
            word_splits += 1
    looks_token_split = average_line < 16 or (
        newlines > 0 and word_splits / newlines > 0.2)
    if newlines < 8 or not looks_token_split:
        return normalized

    def join_paragraph(paragraph: str) -> str:
        parts = paragraph.split("\n")
        out = parts[0] if parts else ""
        for line in parts[1:]:
            if not line:
                continue
            previous = out[-1:] or ""
            nxt = line[0]
            if nxt in "-*" and previous in ".:;!?":
                # A bullet after a completed clause is a new item, not a
                # hyphenated word continuation.
                out += "\n" + line
            elif nxt.isspace() or nxt in ".,;:!?)]»”’-'’/\\*_":
                out += line
            elif (previous.isalnum() or previous in "*_/\\") and nxt.isalnum():
                out += line
            else:
                out += " " + line
        return re.sub(r"[ \t]{2,}", " ", out).strip()

    paragraphs = [join_paragraph(part)
                  for part in re.split(r"\n{2,}", normalized)]
    return "\n\n".join(part for part in paragraphs if part)


def _blockquote(text: str) -> List[str]:
    return [f"> {line}" if line.strip() else ">"
            for line in text.split("\n")]


def _turn_markdown(index: int, turn: Mapping[str, Any]) -> List[str]:
    role = str(turn.get("role") or "agent")
    label = str(turn.get("label") or turn.get("agent_id") or "").strip()
    heading = f"## {index}. {role}"
    if label:
        heading += f" — {label}"
    stamp = str(turn.get("timestamp") or "")
    if stamp:
        heading += f" · {stamp}"
    lines = [heading, ""]
    text = str(turn.get("text") or "").strip()
    lines.extend([text or "_(empty turn)_", ""])

    deep = turn.get("deep_thought") or {}
    reasoning = repair_streamed_reasoning(
        str(deep.get("reasoning_text") or ""))
    if reasoning:
        summary = "DeepThought Trace"
        mode = str(deep.get("mode") or "").strip()
        if mode:
            summary += f" · {mode}"
        tokens = deep.get("reasoning_tokens")
        if tokens:
            summary += f" · {tokens} tokens"
        if deep.get("self_critique_applied"):
            summary += " · self-critique"
        lines.extend([
            "<details>",
            f"<summary>{summary}</summary>",
            "",
            "> **Private reasoning trace**",
            ">",
            *_blockquote(reasoning),
            "",
            "</details>",
            "",
        ])

    rag = turn.get("rag") or {}
    chunk_ids = [str(chunk) for chunk in (rag.get("chunk_ids") or [])
                 if str(chunk).strip()]
    if rag or chunk_ids:
        pieces = []
        if rag.get("reason"):
            pieces.append(f"reason `{rag['reason']}`")
        if rag.get("query"):
            pieces.append(f"query “{rag['query']}”")
        if rag.get("effective_query") and (
                rag.get("effective_query") != rag.get("query")):
            pieces.append(f"effective query “{rag['effective_query']}”")
        if chunk_ids:
            pieces.append("chunks " + ", ".join(f"`{c}`" for c in chunk_ids))
        if pieces:
            lines.extend(["RAG: " + " · ".join(pieces), ""])
    return lines


def render_markdown(record: Mapping[str, Any]) -> str:
    """The Obsidian-compatible transcript for one conversation record."""
    title = str(record.get("title") or "Conversation")
    mode = str(record.get("cognitive_mode") or "SYSTEM_2")
    lines = [
        f"# {title}",
        "",
        f"- **Conversation:** `{record.get('conversation_id', '')}`",
        f"- **Project:** {record.get('user_id', '')}/"
        f"{record.get('project_id', '')}",
        f"- **Kind:** {record.get('kind', 'chat')}",
        f"- **Cognitive mode:** {mode}"
        + (" · DeepThought" if record.get("deep_thought_enabled") else ""),
        f"- **Started:** {record.get('started_at', '')}",
        f"- **Updated:** {record.get('updated_at', '')}",
        f"- **Turns:** {len(record.get('turns') or [])}",
        "",
    ]
    for index, turn in enumerate(record.get("turns") or [], start=1):
        lines.extend(_turn_markdown(index, turn))
    return "\n".join(lines).rstrip() + "\n"


@dataclass
class ConversationLog:
    """One incrementally flushed conversation record.

    Reopening the same ``conversation_id`` appends to its existing file, so a
    browser that sends one HTTP request per chat turn keeps one transcript.
    """

    user_id: str
    project_id: str
    conversation_id: str
    kind: str = "chat"
    title: str = ""
    cognitive_mode: str = "SYSTEM_2"
    deep_thought_enabled: bool = True
    metadata: Dict[str, Any] = field(default_factory=dict)
    turns: List[Dict[str, Any]] = field(default_factory=list)
    started_at: str = field(default_factory=_iso)
    updated_at: str = field(default_factory=_iso)
    path: Optional[Path] = None
    markdown_path: Optional[Path] = None
    #: False replaces the turns of an existing conversation (manual save);
    #: true reopens it and appends (an ongoing chat's next HTTP turn).
    append: bool = True
    _directory: Optional[Path] = field(default=None, repr=False)

    def __post_init__(self) -> None:
        self.conversation_id = str(self.conversation_id or "").strip()
        if not self.conversation_id:
            raise ConversationLogError("conversation_id must not be blank")
        self._directory = conversations_dir(self.user_id, self.project_id)
        if self.path is None:
            existing = sorted(
                self._directory.glob(f"*_{safe_name(self.conversation_id)}.json"))
            if existing:
                self.path = existing[-1]
                self.markdown_path = self.path.with_suffix(".md")
                if self.append:
                    self._load_existing()
            else:
                stem = (f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_"
                        f"{safe_name(self.conversation_id)}")
                self.path = self._directory / f"{stem}.json"
                self.markdown_path = self._directory / f"{stem}.md"

    def _load_existing(self) -> None:
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        if not isinstance(payload, dict):
            return
        self.turns = list(payload.get("turns") or [])
        self.started_at = str(payload.get("started_at") or self.started_at)
        self.updated_at = str(payload.get("updated_at") or self.updated_at)
        self.title = self.title or str(payload.get("title") or "")
        merged = dict(payload.get("metadata") or {})
        merged.update(self.metadata)
        self.metadata = merged

    @property
    def record(self) -> Dict[str, Any]:
        return {
            "version": 1,
            "conversation_id": self.conversation_id,
            "kind": self.kind,
            "title": self.title or self.conversation_id,
            "user_id": self.user_id,
            "project_id": self.project_id,
            "cognitive_mode": self.cognitive_mode,
            "deep_thought_enabled": bool(self.deep_thought_enabled),
            "started_at": self.started_at,
            "updated_at": self.updated_at,
            "metadata": dict(self.metadata),
            "turns": list(self.turns),
        }

    def add_turn(self, *, role: str, text: str = "", agent_id: str = "",
                 label: str = "", deep_thought: Optional[Mapping[str, Any]] = None,
                 rag: Optional[Mapping[str, Any]] = None,
                 timestamp: Optional[str] = None,
                 extra: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
        """Append one turn and flush the JSON + Markdown pair."""
        turn: Dict[str, Any] = {
            "index": len(self.turns) + 1,
            "role": str(role or "agent"),
            "agent_id": str(agent_id or ""),
            "label": str(label or ""),
            "timestamp": timestamp or _iso(),
            "text": str(text or ""),
            "deep_thought": dict(deep_thought or {}),
            "rag": dict(rag or {}),
            "metadata": dict(extra or {}),
        }
        self.turns.append(turn)
        self.updated_at = _iso()
        self.save()
        return turn

    def save(self) -> Dict[str, str]:
        """Atomically rewrite both files and announce the save."""
        assert self.path is not None and self.markdown_path is not None
        record = self.record
        _write_atomic(self.path, json.dumps(
            record, ensure_ascii=False, indent=2) + "\n")
        _write_atomic(self.markdown_path, render_markdown(record))
        try:
            from . import log_experiment

            log_experiment("CONVERSATION_SAVED", {
                "conversation_id": self.conversation_id,
                "kind": self.kind,
                "turns": len(self.turns),
                "json_path": str(self.path),
                "markdown_path": str(self.markdown_path),
                "user_id": self.user_id,
                "project_id": self.project_id,
            })
        except Exception:  # noqa: BLE001 — a transcript save must not fail a turn
            logger.debug("could not emit CONVERSATION_SAVED", exc_info=True)
        return {"json": str(self.path), "markdown": str(self.markdown_path)}

    @property
    def files(self) -> Dict[str, str]:
        return {
            "json": str(self.path) if self.path else "",
            "markdown": str(self.markdown_path) if self.markdown_path else "",
        }


def save_transcript(*, user_id: str, project_id: str,
                    conversation_id: str, turns: Iterable[Mapping[str, Any]],
                    kind: str = "chat", title: str = "",
                    cognitive_mode: str = "SYSTEM_2",
                    deep_thought_enabled: bool = True,
                    metadata: Optional[Mapping[str, Any]] = None,
                    ) -> Dict[str, Any]:
    """Write a complete client-supplied transcript (manual save)."""
    log = ConversationLog(
        user_id=user_id, project_id=project_id,
        conversation_id=conversation_id, kind=kind, title=title,
        cognitive_mode=cognitive_mode,
        deep_thought_enabled=deep_thought_enabled,
        metadata=dict(metadata or {}),
        append=False)
    for item in turns:
        if not isinstance(item, Mapping):
            raise ConversationLogError("each turn must be an object")
        log.turns.append({
            "index": len(log.turns) + 1,
            "role": str(item.get("role") or "agent"),
            "agent_id": str(item.get("agent_id") or ""),
            "label": str(item.get("label") or ""),
            "timestamp": str(item.get("timestamp") or _iso()),
            "text": str(item.get("text") or item.get("content") or ""),
            "deep_thought": dict(item.get("deep_thought") or {}),
            "rag": dict(item.get("rag") or {}),
            "metadata": dict(item.get("metadata") or {}),
        })
    log.updated_at = _iso()
    files = log.save()
    return {"conversation_id": log.conversation_id, "turns": len(log.turns),
            **files, "record": log.record}


def list_conversations(user_id: str, project_id: str) -> List[Dict[str, Any]]:
    """Summaries of every saved JSON transcript, newest first."""
    directory = conversations_dir(user_id, project_id)
    rows: List[Dict[str, Any]] = []
    for path in directory.glob("*.json"):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(payload, dict):
            continue
        rows.append({
            "name": path.name,
            "markdown_name": path.with_suffix(".md").name,
            "conversation_id": str(payload.get("conversation_id") or ""),
            "title": str(payload.get("title") or path.stem),
            "kind": str(payload.get("kind") or "chat"),
            "turns": len(payload.get("turns") or []),
            "started_at": str(payload.get("started_at") or ""),
            "updated_at": str(payload.get("updated_at") or ""),
            "cognitive_mode": str(payload.get("cognitive_mode") or ""),
            "deep_thought_enabled": bool(
                payload.get("deep_thought_enabled")),
            "bytes": path.stat().st_size,
            "modified": datetime.fromtimestamp(
                path.stat().st_mtime, tz=timezone.utc).isoformat(
                    timespec="seconds"),
        })
    rows.sort(key=lambda row: row.get("started_at") or "",
              reverse=True)
    return rows


def resolve_conversation_file(user_id: str, project_id: str,
                              name: str) -> Path:
    """One file inside the log directory; rejects traversal and wrong types."""
    directory = conversations_dir(user_id, project_id).resolve()
    raw = str(name or "").strip()
    if not raw or Path(raw).name != raw:
        raise ConversationLogError("invalid conversation file name")
    if not raw.endswith((".json", ".md")):
        raise ConversationLogError("conversation file must be .json or .md")
    path = (directory / raw).resolve()
    if path.parent != directory or not path.is_file():
        raise ConversationLogError(f"conversation file not found: {raw}")
    return path


def load_conversation(user_id: str, project_id: str,
                      name: str) -> Dict[str, Any]:
    """The parsed JSON record for one saved conversation."""
    if not str(name).endswith(".json"):
        name = f"{Path(str(name)).stem}.json"
    path = resolve_conversation_file(user_id, project_id, name)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ConversationLogError(
            f"could not read conversation {name}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ConversationLogError("conversation record must be an object")
    payload.setdefault("name", path.name)
    return payload


__all__ = [
    "ConversationLog",
    "ConversationLogError",
    "LOG_DIR_NAME",
    "conversations_dir",
    "list_conversations",
    "load_conversation",
    "render_markdown",
    "repair_streamed_reasoning",
    "resolve_conversation_file",
    "safe_name",
    "save_transcript",
]
