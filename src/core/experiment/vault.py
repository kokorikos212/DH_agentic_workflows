"""Read experiment scenarios and canvas schemas from an Obsidian vault.

The two inputs are independent. A scenario is a Markdown note under
``EXPERIMENTS/Senarios`` typed ``experiment-topic``: its
``## Experiment topic`` section is the only text an agent ever sees, and its
frontmatter may set ``max_chars``. A schema is a ``.canvas`` whose file nodes
are persona notes and whose edges are the pass chain; it owns the cast and
the turn order. Any scenario can be paired with any schema at run time.

Nothing here writes to the vault except :func:`create_scenario_note`, which
writes the one ad-hoc topic note the creation form is allowed to make. The
planner refuses a schema it cannot follow — a missing pass edge, a branch, a
duplicate persona — instead of guessing, because a guessed chain would record
a conversation the author did not arrange.
"""

from __future__ import annotations

import hashlib
import json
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


def _vault_root(user_id: str, project_id: str, folder: str = "") -> Path:
    from ..vault.agents import resolve_persona_folder

    return resolve_persona_folder(user_id, project_id, folder)


def vault_root(user_id: str, project_id: str, folder: str = "") -> Path:
    """The project's research vault, resolved the same way every caller does."""
    return _vault_root(user_id, project_id, folder)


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
                             "max_chars": DEFAULT_STATEMENT_CHARS,
                             "error": str(exc)})
                continue
            if note.metadata.get("type") != SCENARIO_TYPE:
                continue
            try:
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
                    "max_chars": max_chars,
                })
            except ExperimentError as exc:
                rows.append({"title": str(
                    note.metadata.get("title") or path.stem),
                    "path": relative, "max_chars": DEFAULT_STATEMENT_CHARS,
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
        max_chars=max_chars,
        topic=topic,
        sha256=_sha256(path),
    )


_SLUG_INVALID = re.compile(r"[^a-z0-9]+")


def _scenario_slug(topic: str) -> str:
    slug = _SLUG_INVALID.sub("-", topic.casefold()).strip("-")
    return slug[:48].strip("-") or "experiment"


def _scenario_note_matches(path: Path, *, topic: str, schema: str,
                           cast: Sequence[str], max_chars: int) -> bool:
    """Whether an existing note already encodes exactly these form inputs."""
    try:
        note = frontmatter.load(path)
        metadata = note.metadata or {}
        stored_chars = _scenario_max_chars(metadata)
        stored_cast = [str(agent).strip()
                       for agent in metadata.get("cast") or []]
    except (ExperimentError, OSError, TypeError, ValueError):
        return False
    return (metadata.get("type") == SCENARIO_TYPE
            and str(metadata.get("schema") or "") == schema
            and stored_cast == list(cast)
            and stored_chars == max_chars
            and _extract_topic(note.content) == topic)


def create_scenario_note(vault: Path, *, topic: str, schema: str,
                         cast: Sequence[str],
                         max_chars: int = DEFAULT_STATEMENT_CHARS) -> str:
    """Write (or reuse) the ad-hoc topic note for the form's three inputs.

    Returns the vault-relative path. An existing note with the same topic,
    schema, cast and statement cap is reused untouched; any other slug
    collision takes the next free ``-N`` suffix instead of overwriting a note
    the user may have edited by hand.
    """
    vault = Path(vault).resolve()
    title = str(topic or "").strip()
    if not title:
        raise ExperimentError("topic is required.")
    if len(title) > MAX_TOPIC_CHARS:
        raise ExperimentError(
            f"Scenario topic is longer than {MAX_TOPIC_CHARS} characters.")
    schema_name = str(schema or "").strip()
    if not schema_name:
        raise ExperimentError("schema is required.")
    cast_ids = tuple(str(agent).strip() for agent in cast
                     if str(agent).strip())
    if not cast_ids:
        raise ExperimentError("cast is required.")
    if not MIN_STATEMENT_CHARS <= int(max_chars) <= MAX_STATEMENT_CHARS:
        raise ExperimentError(
            f"max_chars must be between {MIN_STATEMENT_CHARS} and "
            f"{MAX_STATEMENT_CHARS}.")
    effective = int(max_chars)

    dirs = _existing_scenario_dirs(vault)
    folder = dirs[0] if dirs else vault / SCENARIO_DIRS[0]
    folder.mkdir(parents=True, exist_ok=True)

    base = f"ad-hoc-{_scenario_slug(title)}"
    suffix = 1
    while True:
        name = base if suffix == 1 else f"{base}-{suffix}"
        path = folder / f"{name}.md"
        if not path.exists():
            break
        if _scenario_note_matches(path, topic=title, schema=schema_name,
                                  cast=cast_ids, max_chars=effective):
            return _relative(path, vault)
        suffix += 1

    note = frontmatter.Post(
        f"# {title}\n\n## Experiment topic\n\n{title}\n",
        **{"type": SCENARIO_TYPE, "title": title, "schema": schema_name,
           "cast": list(cast_ids), "max_chars": effective})
    text = frontmatter.dumps(note)
    if not text.endswith("\n"):
        text += "\n"
    try:
        path.write_text(text, encoding="utf-8")
    except OSError as exc:
        raise ExperimentError(
            f"Scenario note '{path}' could not be written: {exc}") from exc
    return _relative(path, vault)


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

    # The model often echoes a path in lowercase after the user does. Accept
    # a case-insensitive match when it is unambiguous; Linux paths remain
    # authoritative and an exact-case request still wins above.
    raw_parts = Path(raw.replace("\\", "/")).parts
    if ".." not in raw_parts:
        normalized = raw.replace("\\", "/").strip("/").lower()
        prefix = "experiments/schemas/"
        if normalized.startswith(prefix):
            normalized = normalized[len(prefix):]
        ci_matches: List[Path] = []
        for path in sorted(base.rglob("*.canvas")):
            relative = path.relative_to(base)
            if any(part.startswith(".") for part in relative.parts):
                continue
            names = {
                relative.as_posix().lower(),
                path.name.lower(),
                path.stem.lower(),
            }
            if normalized not in names:
                continue
            try:
                candidate_path = path.resolve()
            except (OSError, ValueError):
                continue
            if candidate_path.is_relative_to(base):
                ci_matches.append(candidate_path)
        unique = sorted(set(ci_matches))
        if len(unique) == 1:
            return unique[0]
        if len(unique) > 1:
            raise ExperimentError(
                f"Schema '{raw}' is ambiguous by case: "
                + ", ".join(str(path) for path in unique))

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


def load_schema(vault: Path, requested: str = "",
                user_id: Optional[str] = None) -> SchemaPlan:
    """Parse a schema canvas into agents (canvas order) and pass edges."""
    vault = Path(vault).resolve()
    path = _resolve_schema_file(vault, requested)
    parsed = ObsidianCanvasParser(path, vault).parse_canvas()

    people = {agent.agent_id: agent
              for agent in load_agents(vault, user_id=user_id)}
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
            display_name=persona.display_name,
            persona_anchor=persona.persona_anchor,
            style_vector=persona.style_vector,
            mining_provenance=persona.mining_provenance,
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


def schema_note_targets(vault: Path, schema: str) -> Dict[str, Path]:
    """Where each markdown node of a schema expects its note to live.

    Read from the raw canvas JSON, so a note that does not exist yet still
    gets a target: the creation form writes a library-only binding exactly
    where the author drew the node. Keys are note stems (the id a binding
    note will declare); file references that are absolute or resolve outside
    the vault are dropped rather than followed.
    """
    vault = Path(vault).resolve()
    path = _resolve_schema_file(vault, schema)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise ExperimentError(
            f"Schema '{path}' could not be read: {exc}") from exc
    nodes = raw.get("nodes") if isinstance(raw, dict) else None
    if not isinstance(nodes, list):
        raise ExperimentError(f"Schema '{path}' has no node list.")

    # Same candidate roots the canvas parser tries, so a Verse-relative
    # reference lands where the parser would later look for it.
    roots: List[Path] = []
    for root in (vault, vault.parent, vault.parent.parent,
                 path.parent, path.parent.parent):
        try:
            resolved_root = root.resolve()
        except (OSError, ValueError):
            continue
        if resolved_root not in roots:
            roots.append(resolved_root)

    targets: Dict[str, Path] = {}
    for node in nodes:
        if not isinstance(node, dict):
            continue
        if str(node.get("type") or "file") != "file":
            continue
        raw_file = node.get("file")
        if not isinstance(raw_file, str) or not raw_file.strip():
            continue
        try:
            relative = Path(raw_file.replace("\\", "/"))
        except (TypeError, ValueError):
            continue
        if relative.is_absolute():
            continue
        if relative.suffix.lower() not in (".md", ".markdown"):
            continue

        candidates: List[Path] = []
        for root in roots:
            try:
                resolved = (root / relative).resolve()
            except (OSError, ValueError):
                continue
            if (resolved.is_relative_to(vault)
                    and resolved not in candidates):
                candidates.append(resolved)
        if not candidates:
            continue
        # A missing note is the normal case here; prefer the candidate whose
        # folder exists so a Verse-relative reference is not misread as a
        # vault-relative one.
        target = next((candidate for candidate in candidates
                       if candidate.parent.is_dir()), candidates[0])
        targets.setdefault(target.stem, target)
    return targets


def derive_cast(schema: SchemaPlan) -> Tuple[SchemaAgent, ...]:
    """Order the schema's agents along its one-lap pass chain.

    The canvas array order is authoring order, not speaking order; the opener
    is the only agent with no incoming edge (or the first agent for a closed
    loop).  Raises when the schema branches or is disconnected.
    """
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
                f"schema branches at {current}; a schema must have one "
                "pass edge per speaker")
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
    """Pair a scenario with any schema and produce the turn plan."""
    effective = scenario.max_chars if max_chars is None else int(max_chars)
    if not MIN_STATEMENT_CHARS <= effective <= MAX_STATEMENT_CHARS:
        raise ExperimentError(
            f"max_chars must be between {MIN_STATEMENT_CHARS} and "
            f"{MAX_STATEMENT_CHARS}.")

    cast = derive_cast(schema)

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
                 max_chars: Optional[int] = None,
                 folder: str = "") -> ExperimentPlan:
    """Resolve the project vault, load both independent inputs, and plan one lap."""
    vault = _vault_root(user_id, project_id, folder)
    if not vault.is_dir():
        raise ExperimentError(f"Vault path '{vault}' not found.")
    loaded = load_scenario(vault, scenario)
    effective = str(schema or "").strip()
    if not effective:
        raise ExperimentError(
            "schema is required: choose a schema canvas to pair with this "
            "scenario.")
    return build_plan(loaded, load_schema(vault, effective,
                                          user_id=user_id), max_chars)
