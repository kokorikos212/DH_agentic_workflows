"""Turn-passing dialogue experiment.

A scheme note lists who speaks, in which order; the cast canvas lists the
persona notes those agents are. Each agent is called with its persona as the
system prompt and the transcript so far as the user message, so the previous
agent's reply is the next agent's input. What they say is decided by their
persona notes, not by the scheme: the scheme only orders the turns.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import frontmatter

from ..vault.agents import VaultAgent, resolve_agent_note
from ..vault.canvas_parser import ObsidianCanvasParser, resolve_canvas_file
from ..vault.parser import ObsidianWorkflowParser
from ..vault.prompt_writer import AgentPromptError
from .persona_chat import resolve_chat_client

_SCHEME_TYPE = "deliberation-scheme"
_RUN_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")


class DialogueExperimentError(RuntimeError):
    """A scheme, cast or turn cannot be used for a run."""


@dataclass(frozen=True)
class SchemeTurn:
    number: int
    agent_id: str
    move: str
    relation: Optional[str]


@dataclass(frozen=True)
class DialoguePlan:
    user_id: str
    project_id: str
    vault_path: Path
    scheme_path: Path
    scheme_id: str
    cast_canvas: str
    topic: str
    run_name: str
    turns: Tuple[SchemeTurn, ...]
    agents: Dict[str, VaultAgent]

    @property
    def canvas_path(self) -> Path:
        return self.scheme_path.parent / "runs" / f"{self.run_name}.canvas"

    @property
    def transcript_path(self) -> Path:
        return self.scheme_path.parent / "runs" / f"{self.run_name}.md"


@dataclass
class DialogueTurn:
    number: int
    agent_id: str
    speaker: str
    move: str
    relation: Optional[str]
    text: str


def _vault_path(user_id: str, project_id: str) -> Path:
    from src.config import resolve_project_dir  # Digital_Humanities

    return (resolve_project_dir(user_id, project_id)
            / "Verse" / "02.research_vault")


def _find_scheme_note(vault_path: Path, name: str) -> Path:
    matches: List[Path] = []
    for note in sorted(vault_path.glob("**/*.md")):
        try:
            post = frontmatter.load(note)
        except Exception:  # noqa: BLE001 — one bad note must not hide the rest
            continue
        metadata = post.metadata or {}
        if metadata.get("type") != _SCHEME_TYPE:
            continue
        if name in (note.stem, str(metadata.get("scheme_id") or "")):
            matches.append(note)
    if not matches:
        raise DialogueExperimentError(
            f"Scheme '{name}' was not found in the workflow vault.")
    if len(matches) > 1:
        names = ", ".join(note.relative_to(vault_path).as_posix()
                          for note in matches)
        raise DialogueExperimentError(
            f"Scheme name '{name}' is ambiguous ({names}); use its path stem.")
    return matches[0]


def _parse_turns(metadata: Dict[str, Any]) -> Tuple[SchemeTurn, ...]:
    raw = metadata.get("turns")
    if not isinstance(raw, list) or not raw:
        raise DialogueExperimentError(
            "The scheme has no 'turns' list in its frontmatter.")
    turns: List[SchemeTurn] = []
    for index, item in enumerate(raw, start=1):
        if not isinstance(item, dict):
            raise DialogueExperimentError(
                f"Scheme turn {index} must be a mapping.")
        try:
            number = int(item["turn"])
        except (KeyError, TypeError, ValueError) as exc:
            raise DialogueExperimentError(
                f"Scheme turn {index} has no numeric 'turn'.") from exc
        agent_id = str(item.get("agent_id") or "").strip()
        if not agent_id:
            raise DialogueExperimentError(
                f"Scheme turn {number} has no 'agent_id'.")
        turns.append(SchemeTurn(
            number=number,
            agent_id=agent_id,
            move=str(item.get("move") or f"Turn {number}"),
            relation=(str(item["relation"]).strip()
                      if item.get("relation") else None),
        ))
    numbers = [turn.number for turn in turns]
    if numbers != list(range(1, len(turns) + 1)):
        raise DialogueExperimentError(
            "Scheme turns must be numbered 1..N in order; got "
            f"{numbers}.")
    return tuple(turns)


def _load_cast(vault_path: Path, raw_reference: Any,
               user_id: str) -> Tuple[str, Dict[str, VaultAgent]]:
    targets = ObsidianWorkflowParser._extract_wikilinks(raw_reference)
    if not targets:
        raise DialogueExperimentError(
            "The scheme has no 'cast_canvas' reference.")
    canvas_name = targets[0]
    try:
        canvas_path = resolve_canvas_file(vault_path, canvas_name)
    except (FileNotFoundError, ValueError) as exc:
        raise DialogueExperimentError(
            f"Cast canvas '{canvas_name}' could not be resolved: {exc}") from exc

    payload = ObsidianCanvasParser(canvas_path, vault_path).parse_canvas()
    cast: Dict[str, VaultAgent] = {}
    for node in payload["nodes"]:
        if not node.get("is_agent"):
            continue
        agent_id = str(node.get("agent_id") or node["id"])
        try:
            # Library-first: a project note may be a binding whose body is a
            # pointer, not the prompt.
            agent = resolve_agent_note(user_id, agent_id, vault_path)
        except AgentPromptError as exc:
            raise DialogueExperimentError(
                f"Cast node '{agent_id}' has no readable persona note: "
                f"{exc}") from exc
        cast[agent_id] = agent
    if not cast:
        raise DialogueExperimentError(
            f"Cast canvas '{canvas_name}' has no agent file nodes.")
    return canvas_name, cast


def build_plan(user_id: str, project_id: str, scheme: str, topic: str,
               run_name: str = "dialogue_run") -> DialoguePlan:
    """Resolve and validate a scheme + cast without calling any model."""
    user_id = str(user_id or "").strip()
    project_id = str(project_id or "").strip()
    if not user_id or not project_id:
        raise DialogueExperimentError(
            "user_id and project_id are required.")
    scheme = str(scheme or "").strip() or "deliberation_scheme1"
    topic = str(topic or "").strip()
    if not topic:
        raise DialogueExperimentError("A non-empty topic is required.")
    run_name = str(run_name or "").strip() or "dialogue_run"
    if not _RUN_NAME.fullmatch(run_name):
        raise DialogueExperimentError(
            "run_name must be 1-64 letters, digits, '-' or '_'.")

    vault_path = _vault_path(user_id, project_id)
    if not vault_path.is_dir():
        raise DialogueExperimentError(
            f"Vault path '{vault_path}' not found.")
    scheme_path = _find_scheme_note(vault_path, scheme)
    metadata = frontmatter.load(scheme_path).metadata or {}
    turns = _parse_turns(metadata)
    canvas_name, cast = _load_cast(vault_path, metadata.get("cast_canvas"),
                                   user_id)

    missing = [turn.agent_id for turn in turns if turn.agent_id not in cast]
    if missing:
        raise DialogueExperimentError(
            "These scheme agents are not in the cast canvas "
            f"'{canvas_name}': {', '.join(sorted(set(missing)))}.")

    return DialoguePlan(
        user_id=user_id,
        project_id=project_id,
        vault_path=vault_path,
        scheme_path=scheme_path,
        scheme_id=str(metadata.get("scheme_id") or scheme_path.stem),
        cast_canvas=canvas_name,
        topic=topic,
        run_name=run_name,
        turns=turns,
        agents=cast,
    )


def build_turn_message(plan: DialoguePlan, turn: SchemeTurn,
                       records: List[DialogueTurn]) -> str:
    """The user message that carries the transcript into this turn."""
    lines = [f"TOPIC: {plan.topic}", ""]
    if records:
        lines.append("TRANSCRIPT SO FAR:")
        for record in records:
            lines.append(f"Turn {record.number:03d} — {record.speaker}:")
            lines.append(record.text)
            lines.append("")
        previous = records[-1]
        lines.append(
            f"The latest turn is by {previous.speaker}. Respond to it in "
            "character. Do not speak for the other agents.")
    else:
        lines.append(
            "Open the deliberation from your persona's standpoint. Do not "
            "speak for the other agents.")
    return "\n".join(lines)


_SENTENCE = re.compile(r"(?<=[.!?])\s+")
_COLUMNS = 3
_NODE_WIDTH = 420
_NODE_HEIGHT = 520
_COLUMN_STEP = 620
_ROW_STEP = 660


def _turn_id(number: int) -> str:
    return f"turn_{number:03d}"


def _idea_description(text: str) -> str:
    """The first two sentences, as the canvas template shows them."""
    collapsed = " ".join(text.split())
    sentences = _SENTENCE.split(collapsed)
    return " ".join(sentences[:2]).strip()


def _ontology(record: DialogueTurn) -> str:
    return record.relation or "ibis:Position"


def _position(index: int) -> Tuple[int, int]:
    return index // _COLUMNS, index % _COLUMNS


def _node_text(record: DialogueTurn, previous: Optional[DialogueTurn]) -> str:
    if previous is None:
        responds_to = f"N/A ({record.move})"
        trigger = "**Triggered By:** N/A  "
    else:
        responds_to = (f"{previous.speaker} (Turn {previous.number:03d})")
        trigger = f"**Triggered By ID:** `{_turn_id(previous.number)}`  "
    return (
        f"### [Turn {record.number:03d}] {record.speaker}\n"
        f"**Speaker:** {record.speaker}\n"
        f"**Target Concept:** {record.move}\n"
        f"**Primary Ontology:** `{_ontology(record)}`  \n"
        f"**Responds To:** {responds_to}  \n"
        f"{trigger}\n\n"
        f"**Idea Description:**  \n"
        f"{_idea_description(record.text)}"
    )


def _canvas_payload(records: List[DialogueTurn]) -> Dict[str, Any]:
    nodes: List[Dict[str, Any]] = []
    edges: List[Dict[str, Any]] = []
    for index, record in enumerate(records):
        row, column = _position(index)
        nodes.append({
            "id": _turn_id(record.number),
            "type": "text",
            "text": _node_text(record,
                               records[index - 1] if index else None),
            "x": -100 + column * _COLUMN_STEP,
            "y": -280 + row * _ROW_STEP,
            "width": _NODE_WIDTH,
            "height": _NODE_HEIGHT,
        })
        if index == 0:
            continue
        previous = records[index - 1]
        from_row, _ = _position(index - 1)
        if row > from_row:
            from_side, to_side = "bottom", "top"
        else:
            from_side, to_side = "right", "left"
        edges.append({
            "id": f"edge_{previous.number:03d}_{record.number:03d}",
            "fromNode": _turn_id(previous.number),
            "fromSide": from_side,
            "toNode": _turn_id(record.number),
            "toSide": to_side,
            "label": record.relation or "ibis:respondsTo",
        })
    return {"nodes": nodes, "edges": edges}


def _transcript_text(plan: DialoguePlan,
                     records: List[DialogueTurn]) -> str:
    metadata = {
        "type": "dialogue-run",
        "run": plan.run_name,
        "scheme": plan.scheme_id,
        "cast_canvas": plan.cast_canvas,
        "topic": plan.topic,
        "turns": len(records),
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    lines = [
        f"# Dialogue Experiment — {plan.run_name}",
        "",
        f"**Scheme:** [[{plan.scheme_path.stem}]]  ",
        f"**Cast canvas:** [[{plan.cast_canvas}]]  ",
        f"**Topic:** {plan.topic}",
        "",
    ]
    for index, record in enumerate(records):
        previous = records[index - 1] if index else None
        lines.append(f"## Turn {record.number:03d} — {record.speaker}")
        lines.append("")
        lines.append(f"- **Move:** {record.move}")
        lines.append(f"- **Primary Ontology:** `{_ontology(record)}`")
        if previous is None:
            lines.append(f"- **Responds To:** N/A ({record.move})")
            lines.append("- **Triggered By:** N/A")
        else:
            lines.append(
                f"- **Responds To:** {previous.speaker} "
                f"(Turn {previous.number:03d})")
            lines.append(
                f"- **Triggered By ID:** `{_turn_id(previous.number)}`")
        lines.append("")
        lines.append(record.text)
        lines.append("")
    return frontmatter.dumps(frontmatter.Post("\n".join(lines), **metadata))


def _write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def write_run_artifacts(plan: DialoguePlan,
                        records: List[DialogueTurn]) -> Tuple[Path, Path]:
    """Write the Obsidian canvas and the markdown transcript side by side."""
    canvas = json.dumps(_canvas_payload(records), indent="\t",
                        ensure_ascii=False)
    _write_atomic(plan.canvas_path, canvas)
    _write_atomic(plan.transcript_path, _transcript_text(plan, records))
    return plan.canvas_path, plan.transcript_path


def run_dialogue_experiment(plan: DialoguePlan, *,
                            state: Any = None) -> Dict[str, Any]:
    """Call each agent in scheme order, feeding the transcript forward."""
    records: List[DialogueTurn] = []
    total = len(plan.turns)
    for turn in plan.turns:
        if state is not None and state.should_stop():
            canvas_path, transcript_path = write_run_artifacts(plan, records)
            state.update(status="cancelled", stage="cancelled",
                         detail=f"stopped before turn {turn.number}")
            state.log(f"⏹ Stopped before turn {turn.number}.")
            return {
                "ok": False,
                "cancelled": True,
                "turns": len(records),
                "canvas": str(canvas_path),
                "transcript": str(transcript_path),
            }

        try:
            agent = resolve_agent_note(plan.user_id, turn.agent_id,
                                       plan.vault_path)
        except AgentPromptError as exc:
            raise DialogueExperimentError(
                f"Turn {turn.number}: persona '{turn.agent_id}' is "
                f"missing: {exc}") from exc
        if state is not None:
            state.update(
                status="running",
                progress=(turn.number - 1) / total * 100,
                stage=f"turn {turn.number}/{total}",
                detail=f"{agent.label} is speaking",
            )

        client, model = resolve_chat_client(plan.user_id, agent.model)
        kwargs: Dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": agent.system_prompt},
                {"role": "user",
                 "content": build_turn_message(plan, turn, records)},
            ],
        }
        if agent.temperature is not None:
            kwargs["temperature"] = agent.temperature

        try:
            from .deepthought import create_completion, extract_message_reasoning

            response = create_completion(client, kwargs)
            message = response.choices[0].message
            visible, _reasoning = extract_message_reasoning(
                message, getattr(message, "content", None))
            text = (visible or "").strip()
        except Exception as exc:  # noqa: BLE001 — name the turn, then stop
            write_run_artifacts(plan, records)
            raise DialogueExperimentError(
                f"Turn {turn.number} ({agent.label}) failed: {exc}") from exc
        if not text:
            write_run_artifacts(plan, records)
            raise DialogueExperimentError(
                f"Turn {turn.number} ({agent.label}) returned an empty reply.")

        records.append(DialogueTurn(
            number=turn.number,
            agent_id=turn.agent_id,
            speaker=agent.label,
            move=turn.move,
            relation=turn.relation,
            text=text,
        ))
        if state is not None:
            state.log(f"Turn {turn.number:03d} — {agent.label} ({len(text)} chars)")
            state.update(progress=turn.number / total * 100)

    canvas_path, transcript_path = write_run_artifacts(plan, records)
    return {
        "ok": True,
        "turns": len(records),
        "canvas": str(canvas_path),
        "transcript": str(transcript_path),
    }
