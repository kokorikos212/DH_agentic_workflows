"""Read experiment scenarios and canvas schemas from an Obsidian vault.

A scenario is a Markdown note under ``EXPERIMENTS/Senarios`` typed
``experiment-topic``: its ``## Experiment topic`` section is the only text an
agent ever sees, and its frontmatter names the schema canvas and optionally
an ordered cast. A schema is a ``.canvas`` whose file nodes are persona notes
and whose edges are the pass chain.

Nothing here writes to the vault. The planner refuses a schema it cannot
follow — a missing pass edge, a branch, a duplicate persona — instead of
guessing, because a guessed chain would record a conversation the author did
not arrange.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import frontmatter

from ..vault.agents import load_agents
from ..vault.canvas_parser import CanvasParseError, ObsidianCanvasParser
from .types import (
    DEFAULT_STATEMENT_CHARS,
    MAX_STATEMENT_CHARS,
    MAX_TOPIC_CHARS,
    MIN_STATEMENT_CHARS,
    SCENARIO_DIRS,
    SCENARIO_TYPE,
    SCHEMA_DIR,
    ExperimentError,
    ExperimentPlan,
    Scenario,
    SchemaAgent,
    SchemaPlan,
    TurnPlan,
)

_TOPIC_HEADING = re.compile(r"^##\s+(?:experiment topic|topic)\s*$",
                            re.IGNORECASE | re.MULTILINE)
_NEXT_HEADING = re.compile(r"^##\s", re.MULTILINE)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _relative(path: Path, vault: Path) -> str:
    return path.resolve().relative_to(vault.resolve()).as_posix()


def _vault_root(user_id: str, project_id: str) -> Path:
    from src.config import resolve_project_dir  # Digital_Humanities

    return (resolve_project_dir(user_id, project_id)
            / "Verse" / "02.research_vault")


def vault_root(user_id: str, project_id: str) -> Path:
    """The project's research vault, resolved the same way every caller does."""
    return _vault_root(user_id, project_id)


def _existing_scenario_dirs(vault: Path) -> List[Path]:
    return [vault / relative for relative in SCENARIO_DIRS
            if (vault / relative).is_dir()]


def _resolve_scenario_file(vault: Path, requested: str) -> Path:
    raw = str(requested or "").strip()
    dirs = _existing_scenario_dirs(vault)
    not_found = ExperimentError(
        f"Scenario '{raw}' not found in {[str(d) for d in dirs]}.")

    if not raw or Path(raw).is_absolute():
        raise not_found

    for base in dirs:
        base_resolved = base.resolve()
        candidate = (vault / raw)
        try:
            resolved = candidate.resolve()
        except (OSError, ValueError):
            continue
        if (resolved.is_relative_to(base_resolved)
                and resolved.suffix.lower() == ".md"
                and resolved.is_file()):
            return resolved

    if "/" not in raw and "\\" not in raw:
        matches: List[Path] = []
        for base in dirs:
            base_resolved = base.resolve()
            for path in sorted(base.glob("*.md")):
                if path.stem != raw:
                    continue
                try:
                    resolved = path.resolve()
                except (OSError, ValueError):
                    continue
                if resolved.is_relative_to(base_resolved):
                    matches.append(resolved)
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            raise ExperimentError(
                f"Scenario '{raw}' is ambiguous: "
                + ", ".join(str(path) for path in matches))
    raise not_found


def _extract_topic(body: str) -> str:
    match = _TOPIC_HEADING.search(body)
    if match is None:
        return body.strip()
    remainder = body[match.end():]
    following = _NEXT_HEADING.search(remainder)
    if following is not None:
        remainder = remainder[:following.start()]
    return remainder.strip()


def _scenario_cast(metadata: Dict[str, Any]) -> Tuple[str, ...]:
    raw = metadata.get("cast")
    if raw is None:
        return ()
    if not isinstance(raw, (list, tuple)):
        raise ExperimentError("cast must be a list of agent ids")
    cast = tuple(str(item).strip() for item in raw if str(item).strip())
    if len(set(cast)) != len(cast):
        raise ExperimentError("cast contains a duplicate agent id")
    return cast


def _scenario_max_chars(metadata: Dict[str, Any]) -> int:
    raw = metadata.get("max_chars")
    if raw is None or str(raw).strip() == "":
        return DEFAULT_STATEMENT_CHARS
    try:
        value = int(raw)
    except (TypeError, ValueError) as exc:
        raise ExperimentError(
            f"max_chars must be an integer, got {raw!r}.") from exc
    if not MIN_STATEMENT_CHARS <= value <= MAX_STATEMENT_CHARS:
        raise ExperimentError(
            f"max_chars must be between {MIN_STATEMENT_CHARS} and "
            f"{MAX_STATEMENT_CHARS}.")
    return value


def list_scenarios(vault: Path) -> List[Dict[str, Any]]:
    """Scenario summaries for the picker, sorted by vault path.

    A malformed topic note is reported with ``error`` instead of failing the
    whole listing: the other scenarios are still usable, and the user can fix
    the broken note where it lives.
    """
    vault = Path(vault).resolve()
    rows: List[Dict[str, Any]] = []
    for base in _existing_scenario_dirs(vault):
        base_resolved = base.resolve()
        for path in sorted(base.glob("*.md")):
            try:
                resolved = path.resolve()
                relative = _relative(path, vault)
            except (OSError, ValueError):
                continue
            if not resolved.is_relative_to(base_resolved):
                # A symlink that resolves outside the scenario folder (or the
                # vault) is not a scenario; one bad link must not fail the
                # whole picker.
                continue
            try:
                note = frontmatter.load(path)
            except Exception as exc:  # noqa: BLE001 — a broken note is data
                rows.append({"title": path.stem, "path": relative,
                             "schema": "", "cast": [],
                             "max_chars": DEFAULT_STATEMENT_CHARS,
                             "error": str(exc)})
                continue
            if note.metadata.get("type") != SCENARIO_TYPE:
                continue
            try:
                cast = _scenario_cast(note.metadata)
                max_chars = _scenario_max_chars(note.metadata)
                topic = _extract_topic(note.content)
                if not topic:
                    raise ExperimentError("scenario has an empty topic")
                if len(topic) > MAX_TOPIC_CHARS:
                    raise ExperimentError(
                        f"topic is longer than {MAX_TOPIC_CHARS} characters")
                rows.append({
                    "title": str(note.metadata.get("title") or path.stem),
                    "path": relative,
                    "schema": str(note.metadata.get("schema") or "").strip(),
                    "cast": list(cast),
                    "max_chars": max_chars,
                })
            except ExperimentError as exc:
                rows.append({"title": str(
                    note.metadata.get("title") or path.stem),
                    "path": relative,
                    "schema": str(note.metadata.get("schema") or "").strip(),
                    "cast": [], "max_chars": DEFAULT_STATEMENT_CHARS,
                    "error": str(exc)})
    rows.sort(key=lambda row: row["path"])
    return rows


def load_scenario(vault: Path, requested: str) -> Scenario:
    """Load one scenario note; only its topic section reaches an agent."""
    vault = Path(vault).resolve()
    path = _resolve_scenario_file(vault, requested)
    try:
        note = frontmatter.load(path)
    except Exception as exc:  # noqa: BLE001 — surface the author's error
        raise ExperimentError(
            f"Scenario '{path}' could not be read: {exc}") from exc

    if note.metadata.get("type") != SCENARIO_TYPE:
        raise ExperimentError(
            f"Scenario '{_relative(path, vault)}' must declare "
            f"type: {SCENARIO_TYPE}.")

    title = str(note.metadata.get("title") or path.stem)
    schema = str(note.metadata.get("schema") or "").strip()
    if not schema:
        raise ExperimentError(
            f"Scenario '{_relative(path, vault)}' has no schema.")

    cast = _scenario_cast(note.metadata)
    max_chars = _scenario_max_chars(note.metadata)
    topic = _extract_topic(note.content)
    if not topic:
        raise ExperimentError(
            f"Scenario '{_relative(path, vault)}' has an empty topic.")
    if len(topic) > MAX_TOPIC_CHARS:
        raise ExperimentError(
            f"Scenario topic is longer than {MAX_TOPIC_CHARS} characters.")

    return Scenario(
        title=title,
        path=_relative(path, vault),
        schema=schema,
        cast=cast,
        max_chars=max_chars,
        topic=topic,
        sha256=_sha256(path),
    )


def _resolve_schema_file(vault: Path, requested: str) -> Path:
    raw = str(requested or "").strip()
    base = (vault / SCHEMA_DIR).resolve()
    if not raw or Path(raw).is_absolute():
        raise ExperimentError(f"Schema '{raw}' not found in {base}.")

    candidate = (vault / raw)
    try:
        resolved = candidate.resolve()
    except (OSError, ValueError):
        resolved = None
    if (resolved is not None and resolved.is_relative_to(base)
            and resolved.suffix.lower() == ".canvas" and resolved.is_file()):
        return resolved

    if "/" not in raw and "\\" not in raw:
        matches: List[Path] = []
        for path in sorted(base.glob("*.canvas")):
            if path.stem != raw:
                continue
            try:
                resolved = path.resolve()
            except (OSError, ValueError):
                continue
            if resolved.is_relative_to(base):
                matches.append(resolved)
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            raise ExperimentError(
                f"Schema '{raw}' is ambiguous: "
                + ", ".join(str(path) for path in matches))
    raise ExperimentError(f"Schema '{raw}' not found in {base}.")


def _relay_target(node_id: str,
                  text_nodes: Dict[str, Dict[str, Any]],
                  agent_ids: Dict[str, str],
                  outgoing: Dict[str, List[str]],
                  visited: Optional[set] = None) -> str:
    """Follow a text node's single outgoing edge to the agent it hands to.

    Obsidian canvases often route an edge through a floating text note. The
    text is a relay, not a speaker: a relay with no edge or a branch is an
    authoring error, because either would make the recorded chain differ from
    the one the author sees.
    """
    visited = set() if visited is None else visited
    if node_id in visited:
        raise ExperimentError(f"text relay '{node_id}' loops without an agent.")
    visited.add(node_id)

    targets = outgoing.get(node_id, [])
    if len(targets) != 1:
        raise ExperimentError(
            f"text relay '{node_id}' must have exactly one outgoing edge "
            f"(found {len(targets)}).")
    next_id = targets[0]
    if next_id in agent_ids:
        return agent_ids[next_id]
    if next_id in text_nodes:
        return _relay_target(next_id, text_nodes, agent_ids, outgoing, visited)
    raise ExperimentError(
        f"text relay '{node_id}' points at '{next_id}', which is not an agent.")


def load_schema(vault: Path, requested: str) -> SchemaPlan:
    """Parse a schema canvas into agents (canvas order) and pass edges."""
    vault = Path(vault).resolve()
    path = _resolve_schema_file(vault, requested)
    parsed = ObsidianCanvasParser(path, vault).parse_canvas()

    people = {agent.agent_id: agent for agent in load_agents(vault)}
    agent_ids: Dict[str, str] = {}
    seen_agents: Dict[str, str] = {}
    agents: List[SchemaAgent] = []
    text_nodes: Dict[str, Dict[str, Any]] = {}

    for node in parsed["nodes"]:
        if node.get("type") == "text":
            text_nodes[node["id"]] = node
            continue
        # A markdown file node whose note is missing or unreadable would
        # silently shrink the cast; refuse instead, naming the reference.
        file_ref = str(node.get("file") or "")
        if file_ref.lower().endswith((".md", ".markdown")):
            if node.get("missing"):
                raise ExperimentError(
                    f"schema note '{file_ref}' is missing from the vault; "
                    "restore it or remove the node.")
            if node.get("note_error"):
                raise ExperimentError(
                    f"schema note '{file_ref}' could not be read; "
                    "fix it or remove the node.")
        if not node.get("is_agent"):
            continue
        agent_id = str(node["agent_id"])
        if agent_id in seen_agents:
            raise ExperimentError(
                f"agent '{agent_id}' appears twice in the schema: "
                f"{seen_agents[agent_id]!r} and {node.get('file')!r}.")
        seen_agents[agent_id] = str(node.get("file"))
        agent_ids[node["id"]] = agent_id
        persona = people.get(agent_id)
        if persona is None:
            raise ExperimentError(
                f"agent '{agent_id}' has no persona note in the vault.")
        agents.append(SchemaAgent(
            agent_id=agent_id,
            label=persona.label,
            note_path=str(node["note_path"]),
            model=persona.model,
            temperature=persona.temperature,
            system_prompt=persona.system_prompt,
            x=float(node["x"]),
            y=float(node["y"]),
        ))

    if len(agents) < 2:
        raise ExperimentError(
            f"Schema '{parsed['path']}' needs at least two agent nodes.")

    outgoing: Dict[str, List[str]] = {}
    raw_edges: List[Tuple[str, str]] = []
    for edge in parsed["edges"]:
        source = edge["fromNode"]
        target = edge["toNode"]
        outgoing.setdefault(source, []).append(target)
        raw_edges.append((source, target))

    edges: List[Tuple[str, str]] = []
    for source, target in raw_edges:
        source_id = agent_ids.get(source)
        if source_id is None:
            continue
        if target in agent_ids:
            target_id = agent_ids[target]
        elif target in text_nodes:
            target_id = _relay_target(target, text_nodes, agent_ids, outgoing)
        else:
            continue
        edges.append((source_id, target_id))

    return SchemaPlan(
        name=str(parsed["canvas_name"]),
        path=str(parsed["path"]),
        sha256=_sha256(path),
        agents=tuple(agents),
        edges=tuple(edges),
    )


def _derive_cast(schema: SchemaPlan) -> Tuple[SchemaAgent, ...]:
    by_id = {agent.agent_id: agent for agent in schema.agents}
    incoming = {target for _, target in schema.edges}
    starts = [agent for agent in schema.agents
              if agent.agent_id not in incoming]
    current = (starts[0] if starts else schema.agents[0]).agent_id
    adjacency: Dict[str, List[str]] = {}
    for source, target in schema.edges:
        adjacency.setdefault(source, []).append(target)

    order: List[str] = []
    while current not in order:
        order.append(current)
        targets = adjacency.get(current, [])
        if len(targets) > 1:
            raise ExperimentError(
                f"schema branches at {current}; declare cast in the scenario")
        if not targets:
            break
        current = targets[0]
        if current in order:
            break

    unvisited = [agent.agent_id for agent in schema.agents
                 if agent.agent_id not in order]
    if unvisited:
        raise ExperimentError(
            "schema does not connect: " + ", ".join(unvisited))
    return tuple(by_id[agent_id] for agent_id in order)


def build_plan(scenario: Scenario, schema: SchemaPlan,
               max_chars: Optional[int] = None) -> ExperimentPlan:
    """Validate the scenario against its schema and produce the turn plan."""
    effective = scenario.max_chars if max_chars is None else int(max_chars)
    if not MIN_STATEMENT_CHARS <= effective <= MAX_STATEMENT_CHARS:
        raise ExperimentError(
            f"max_chars must be between {MIN_STATEMENT_CHARS} and "
            f"{MAX_STATEMENT_CHARS}.")

    by_id = {agent.agent_id: agent for agent in schema.agents}
    schema_ids = set(by_id)

    if scenario.cast:
        declared = tuple(scenario.cast)
        if len(set(declared)) != len(declared):
            raise ExperimentError("cast contains a duplicate agent id")
        missing = sorted(schema_ids - set(declared))
        extra = sorted(set(declared) - schema_ids)
        if missing:
            raise ExperimentError(
                "scenario omits schema agent(s): " + ", ".join(missing))
        if extra:
            raise ExperimentError(
                "scenario names unknown agent(s): " + ", ".join(extra))
        cast = tuple(by_id[agent_id] for agent_id in declared)
    else:
        cast = _derive_cast(schema)

    for agent in cast:
        if not agent.system_prompt.strip():
            raise ExperimentError(
                f"agent '{agent.agent_id}' has an empty system prompt.")

    edges = set(schema.edges)
    turns: List[TurnPlan] = []
    for index, speaker in enumerate(cast):
        if index + 1 < len(cast):
            target: Optional[SchemaAgent] = cast[index + 1]
            pair = (speaker.agent_id, target.agent_id)
            if pair not in edges:
                raise ExperimentError(
                    f"no pass edge from {speaker.label} "
                    f"({speaker.agent_id}) to {target.label} "
                    f"({target.agent_id})")
            turns.append(TurnPlan(index=index + 1, speaker=speaker,
                                  target=target))
            continue

        first = cast[0]
        closes = (speaker.agent_id, first.agent_id) in edges
        turns.append(TurnPlan(index=index + 1, speaker=speaker,
                              target=first if closes else None,
                              closes_loop=closes))

    return ExperimentPlan(
        scenario=scenario,
        schema=schema,
        cast=cast,
        turns=tuple(turns),
        max_chars=effective,
        closed_loop=turns[-1].closes_loop,
    )


def prepare_plan(user_id: str, project_id: str, scenario: str,
                 schema: str = "",
                 max_chars: Optional[int] = None) -> ExperimentPlan:
    """Resolve the project vault, load both inputs, and plan one lap."""
    vault = _vault_root(user_id, project_id)
    if not vault.is_dir():
        raise ExperimentError(f"Vault path '{vault}' not found.")
    loaded = load_scenario(vault, scenario)
    effective = str(schema or "").strip() or loaded.schema
    return build_plan(loaded, load_schema(vault, effective), max_chars)
