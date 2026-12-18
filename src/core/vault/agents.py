"""Load one agent's persona from an Obsidian workflow vault.

The workflow graph endpoint projects the whole vault; a chat request needs one
node. Both read the same parser output, so a note has exactly one meaning on
the canvas and in a conversation.
"""

from __future__ import annotations

import os
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import frontmatter
from rdflib.namespace import RDF

from ..agent.identity import (
    AgentIdError,
    agent_library_dir,
    validate_agent_id,
)
from ..agent.persona_prompt_compiler import (
    StyleVector,
    parse_metadata_mapping,
    parse_style_vector,
)
from .parser import TALOS_WF, ObsidianWorkflowParser
from .prompt_writer import AgentPromptError, find_agent_note, write_agent_note

_AGENT_NODE_TYPE = "agent-workflow-node"
_AGENT_NODE_LINE = re.compile(
    r"^type\s*:\s*['\"]?agent-workflow-node['\"]?\s*$")


def is_agent_workflow_note(path: Path) -> bool:
    """Cheap frontmatter check for ``type: agent-workflow-node``."""
    try:
        with Path(path).open("r", encoding="utf-8", errors="replace") as handle:
            head = handle.read(65536)
    except OSError:
        return False
    if not head.lstrip().startswith("---"):
        return False
    for line in head.splitlines()[1:]:
        stripped = line.strip()
        if stripped in ("---", "..."):
            break
        if _AGENT_NODE_LINE.match(stripped):
            return True
    return False


@dataclass(frozen=True)
class VaultAgent:
    """One ``agent-workflow-node`` note, resolved by its exact agent id."""

    agent_id: str
    label: str
    model: str
    temperature: Optional[float]
    system_prompt: str
    pipeline: str
    seed: Optional[int] = None
    top_p: Optional[float] = None
    max_tokens: Optional[int] = None
    #: Frontmatter ``role``.  ``system_operator`` is the only value the
    #: chat loop treats specially: it may open the talos-operator MCP
    #: bridge.
    role: str = ""
    #: Mined parametric persona metadata.  Empty/missing values mean the
    #: note predates mining and its body remains the active prompt.
    display_name: str = ""
    persona_anchor: str = ""
    style_vector: Optional[StyleVector] = None
    mining_provenance: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ResolvedAgent(VaultAgent):
    """A persona plus the note it came from and which library held it.

    ``source`` is ``"library"`` for the canonical record at
    ``agents/<agent_id>/agent.md`` and ``"vault"`` for a legacy project note.
    """

    note_path: Path = Path(".")
    source: str = "vault"


def _optional_int(value) -> Optional[int]:
    """Parse a frontmatter value as an int, or ``None`` when it is not one."""
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return None


def _build_agent(graph, agent_id: str) -> VaultAgent:
    """Project one parsed graph subject into a :class:`VaultAgent`."""
    subject = TALOS_WF[agent_id]
    temperature: Optional[float] = None
    raw_temperature = graph.value(subject, TALOS_WF.temperature)
    if raw_temperature is not None:
        try:
            # Providers reject values outside this range; a note is edited by
            # hand, so clamp rather than fail the whole conversation.
            temperature = max(0.0, min(2.0, float(raw_temperature)))
        except (TypeError, ValueError):
            temperature = None

    seed = _optional_int(graph.value(subject, TALOS_WF.seed))
    if seed is not None and seed < 0:
        seed = None

    top_p: Optional[float] = None
    raw_top_p = graph.value(subject, TALOS_WF.topP)
    if raw_top_p is not None:
        try:
            candidate = float(raw_top_p)
        except (TypeError, ValueError):
            candidate = None
        if candidate is not None and 0.0 <= candidate <= 1.0:
            top_p = candidate

    max_tokens = _optional_int(graph.value(subject, TALOS_WF.maxTokens))
    if max_tokens is not None and max_tokens <= 0:
        max_tokens = None

    return VaultAgent(
        agent_id=agent_id,
        label=str(graph.value(subject, TALOS_WF.label) or agent_id),
        model=str(graph.value(subject, TALOS_WF.model) or "default"),
        temperature=temperature,
        system_prompt=str(
            graph.value(subject, TALOS_WF.systemPrompt) or ""),
        pipeline=str(graph.value(subject, TALOS_WF.pipeline) or "default"),
        seed=seed,
        top_p=top_p,
        max_tokens=max_tokens,
        role=str(graph.value(subject, TALOS_WF.role) or ""),
        display_name=str(
            graph.value(subject, TALOS_WF.displayName) or ""),
        persona_anchor=str(
            graph.value(subject, TALOS_WF.personaAnchor) or ""),
        style_vector=parse_style_vector(
            graph.value(subject, TALOS_WF.styleVector)),
        mining_provenance=parse_metadata_mapping(
            graph.value(subject, TALOS_WF.miningProvenance)),
    )


def load_agent(vault_path: Path, agent_id: str) -> Optional[VaultAgent]:
    """Return the note for *agent_id*, or ``None`` when no such node exists.

    The subject is looked up with the parser's own namespace rather than by
    scanning predicate or subject strings: ids may overlap as suffixes
    (``party_agent`` is not ``nd_party_agent``), and a substring match would
    hand a request the wrong persona.
    """
    graph = ObsidianWorkflowParser(vault_path).parse_workflow_graph()
    subject = TALOS_WF[agent_id]
    if (subject, RDF.type, TALOS_WF.AgentNode) not in graph:
        return None
    return _build_agent(graph, agent_id)


def _persona_note_type_is_workflow(path: Path) -> bool:
    """Cheap frontmatter check for ``type: agent-workflow-node``."""
    return is_agent_workflow_note(path)


def discover_persona_folders(project_root: Path) -> List[Dict[str, Any]]:
    """Project-relative folders that directly contain persona notes."""
    project_root = Path(project_root)
    counts: Counter[str] = Counter()
    skip_names = {
        ".git", ".obsidian", "node_modules", "venv", "__pycache__", "rag",
        "downloads", "sources",
    }
    skip_prefixes = (
        "EXPERIMENTS/Networks", "EXPERIMENTS/Logs", "EXPERIMENTS/Overviews",
    )
    for current, dirs, files in os.walk(project_root):
        rel_dir = Path(current).relative_to(project_root)
        rel_posix = "" if rel_dir.as_posix() == "." else rel_dir.as_posix()
        kept = []
        for name in sorted(dirs):
            if name.startswith(".") or name in skip_names:
                continue
            if "backup" in name.casefold():
                continue
            child = f"{rel_posix}/{name}" if rel_posix else name
            if any(child == prefix or child.startswith(prefix + "/")
                   for prefix in skip_prefixes):
                continue
            kept.append(name)
        dirs[:] = kept
        for entry in sorted(files):
            if not entry.lower().endswith(".md"):
                continue
            path = Path(current) / entry
            if path.is_symlink():
                continue
            if _persona_note_type_is_workflow(path):
                counts[rel_posix or "."] += 1

    vault_rel = "Verse/02.research_vault"
    entries: List[Dict[str, Any]] = []
    seen = set()
    if (project_root / vault_rel).is_dir():
        vault_total = sum(
            count for folder, count in counts.items()
            if folder == vault_rel or folder.startswith(vault_rel + "/")
        )
        entries.append({
            "folder": vault_rel,
            "label": vault_rel,
            "persona_count": vault_total,
            "is_default": True,
        })
        seen.add(vault_rel)
    for folder, count in sorted(
            counts.items(), key=lambda item: (-item[1], item[0])):
        if folder in seen or folder == ".":
            continue
        entries.append({
            "folder": folder,
            "label": folder,
            "persona_count": count,
            "is_default": False,
        })
    return entries[:60]


def resolve_default_persona_root(user_id: str, project_id: str) -> Path:
    """Fallback root when no active Verse repository is configured.

    Empty *folder* prefers the historic ``Verse/02.research_vault`` when it
    exists and is not empty (or when no other folder has personas), and
    otherwise falls back to the richest discovered persona folder. An empty
    or absent legacy vault falls through to the conventional modern locations
    before paying for a full project scan.
    """
    from src.config import resolve_project_dir

    project_root = Path(resolve_project_dir(user_id, project_id))
    legacy = project_root / "Verse" / "02.research_vault"

    def _has_notes(folder: Path) -> bool:
        try:
            if not folder.is_dir():
                return False
            next(folder.rglob("*.md"))
            return True
        except (OSError, StopIteration):
            return False

    # Preserve the historic vault whenever it actually holds notes.
    if _has_notes(legacy):
        return legacy

    def _has_persona_notes(folder: Path) -> bool:
        try:
            if not folder.is_dir():
                return False
            for path in sorted(folder.iterdir()):
                if (path.is_file() and not path.is_symlink()
                        and path.suffix.lower() == ".md"
                        and is_agent_workflow_note(path)):
                    return True
        except OSError:
            return False
        return False

    conventional = (
        project_root / "data" / "personas",
        project_root / "personas",
        project_root / "Verse" / "personas",
    )
    for candidate in conventional:
        if _has_persona_notes(candidate):
            return candidate
    folders = [
        row for row in discover_persona_folders(project_root)
        if int(row.get("persona_count") or 0) > 0
    ]
    if folders:
        return project_root / str(folders[0]["folder"])
    return legacy


def resolve_persona_folder(user_id: str, project_id: str,
                           folder: str = "") -> Path:
    """Resolve the folder that holds persona notes for one project.

    Delegates to :func:`resolve_verse_root`: ``verse:<path>`` selects a safe
    folder, other non-empty values stay project-relative, and an empty value
    uses the configured active repository or the legacy project vault (with
    the richest discovered persona folder as a fallback when the legacy vault
    is empty or absent).
    """
    from .repository import resolve_verse_root

    return resolve_verse_root(user_id, project_id, folder)


def load_agents(vault_path: Path,
                user_id: Optional[str] = None) -> List[VaultAgent]:
    """Return every persona visible from a project vault, sorted by label.

    A persona chat asks one vault question twice: which note is the caller,
    and which other notes may it message. Parsing once and projecting the
    whole graph keeps those two answers from disagreeing when a note changes
    between reads. Labels are only a display name; the agent id remains the
    exact routing key.

    When *user_id* is supplied, the user's agent library is overlaid on the
    vault: a canonical ``agents/<id>/agent.md`` wins over a same-id vault
    note, and an agent that exists only in the library is still addressable
    from every project.
    """
    graph = ObsidianWorkflowParser(vault_path).parse_workflow_graph()
    prefix = str(TALOS_WF)
    agents: List[VaultAgent] = []
    seen = set()
    for subject in graph.subjects(RDF.type, TALOS_WF.AgentNode):
        raw = str(subject)
        if not raw.startswith(prefix):
            continue
        agent_id = raw[len(prefix):]
        if not agent_id or agent_id in seen:
            continue
        seen.add(agent_id)
        agents.append(_build_agent(graph, agent_id))
    agents.sort(key=lambda agent: (agent.label.casefold(), agent.agent_id))
    if user_id is None:
        return agents
    return _overlay_library(agents, user_id)


def _overlay_library(agents: List[VaultAgent],
                     user_id: str) -> List[VaultAgent]:
    """Merge canonical records into the vault projection, canonical wins."""
    try:
        library = agent_library_dir(user_id)
    except AgentIdError as exc:
        raise AgentPromptError(str(exc)) from exc

    by_id = {agent.agent_id: agent for agent in agents}
    if library.is_dir():
        for note in sorted(library.glob("*/agent.md")):
            if note.is_symlink():
                continue
            canonical = load_agent(note.parent, note.parent.name)
            if canonical is not None:
                by_id[canonical.agent_id] = canonical
    return sorted(by_id.values(),
                  key=lambda agent: (agent.label.casefold(), agent.agent_id))


def resolve_agent_note(
    user_id: str,
    agent_id: str,
    vault_path: Optional[Path] = None,
) -> ResolvedAgent:
    """Resolve one persona: the canonical library record, else the vault note.

    The library wins even when a project note shares the id, so editing one
    prompt edits every project that uses that agent. The returned note path
    is the file a prompt editor must write.
    """
    try:
        validated = validate_agent_id(agent_id)
        library = agent_library_dir(user_id)
    except AgentIdError as exc:
        raise AgentPromptError(str(exc)) from exc

    canonical_note = library / validated / "agent.md"
    if canonical_note.is_symlink():
        raise AgentPromptError(
            f"Canonical record '{canonical_note}' is a symlink; refusing "
            "to read through it.")
    if canonical_note.is_file():
        canonical = load_agent(canonical_note.parent, validated)
        if canonical is not None:
            return ResolvedAgent(
                agent_id=canonical.agent_id,
                label=canonical.label,
                model=canonical.model,
                temperature=canonical.temperature,
                system_prompt=canonical.system_prompt,
                pipeline=canonical.pipeline,
                seed=canonical.seed,
                top_p=canonical.top_p,
                max_tokens=canonical.max_tokens,
                role=canonical.role,
                display_name=canonical.display_name,
                persona_anchor=canonical.persona_anchor,
                style_vector=canonical.style_vector,
                mining_provenance=canonical.mining_provenance,
                note_path=canonical_note,
                source="library",
            )

    if vault_path is not None:
        vault_note = find_agent_note(vault_path, validated)
        if vault_note is not None:
            vault = Path(vault_path)
            legacy = load_agent(vault, validated)
            if legacy is not None:
                return ResolvedAgent(
                    agent_id=legacy.agent_id,
                    label=legacy.label,
                    model=legacy.model,
                    temperature=legacy.temperature,
                    system_prompt=legacy.system_prompt,
                    pipeline=legacy.pipeline,
                    seed=legacy.seed,
                    top_p=legacy.top_p,
                    max_tokens=legacy.max_tokens,
                    role=legacy.role,
                    display_name=legacy.display_name,
                    persona_anchor=legacy.persona_anchor,
                    style_vector=legacy.style_vector,
                    mining_provenance=legacy.mining_provenance,
                    note_path=vault_note,
                    source="vault",
                )

    where = (f"vault note '{Path(vault_path) / f'{validated}.md'}'"
             if vault_path is not None else "no vault note (no vault given)")
    raise AgentPromptError(
        f"Agent '{validated}' was not found: checked canonical record "
        f"'{canonical_note}' and {where}.")


def ensure_binding_note(
    user_id: str,
    project_id: str,
    agent_id: str,
    *,
    note_path: Optional[Path] = None,
    folder: str = "",
) -> Path:
    """Point a project at one canonical agent record.

    The binding note carries the canonical frontmatter, so the vault looks
    like it always did, and a body that names the record instead of copying
    it. The note is idempotent: an existing binding with the same id is
    returned untouched, a same-name note for a different agent is refused.
    """
    from .repository import resolve_verse_root

    try:
        validated = validate_agent_id(agent_id)
        library = agent_library_dir(user_id)
    except AgentIdError as exc:
        raise AgentPromptError(str(exc)) from exc

    try:
        vault = resolve_verse_root(user_id, project_id, folder)
    except (OSError, ValueError) as exc:
        raise AgentPromptError(str(exc)) from exc
    if not vault.is_dir():
        label = "Persona folder" if str(folder or "").strip() else "Vault path"
        raise AgentPromptError(f"{label} '{vault}' not found.")

    canonical_note = library / validated / "agent.md"
    if not canonical_note.is_file():
        raise AgentPromptError(
            f"Agent '{validated}' has no canonical record at "
            f"'{canonical_note}'.")

    if note_path is None:
        target = _binding_folder(vault) / f"{validated}.md"
    else:
        target = Path(note_path)
        try:
            resolved = target.resolve()
        except (OSError, ValueError) as exc:
            raise AgentPromptError(
                f"Binding note path '{target}' is not usable: {exc}") from exc
        if not resolved.is_relative_to(vault.resolve()):
            raise AgentPromptError(
                f"Binding note path '{target}' is outside the project vault.")
        target = resolved

    if target.is_symlink():
        raise AgentPromptError(
            f"Binding note '{target.name}' is a symlink; refusing to write "
            "through it.")
    if target.exists():
        try:
            post = frontmatter.load(target)
        except Exception as exc:  # noqa: BLE001 — reported as a refusal
            raise AgentPromptError(
                f"Binding note '{target.name}' could not be read: "
                f"{exc}") from exc
        metadata = post.metadata or {}
        declared = str(metadata.get("agent_id") or target.stem)
        if declared != validated:
            raise AgentPromptError(
                f"Vault note '{target.name}' declares a different agent_id "
                f"({declared!r}); refusing to rebind it to {validated!r}.")
        return target

    canonical = frontmatter.load(canonical_note)
    metadata = dict(canonical.metadata or {})
    metadata["type"] = _AGENT_NODE_TYPE
    metadata["agent_id"] = validated
    return write_agent_note(
        target,
        metadata=metadata,
        system_prompt=f"Canonical record: agents/{validated}/agent.md",
    )


def _binding_folder(vault: Path) -> Path:
    """The vault folder where most persona notes live, as a binding home.

    Counting declared notes (never filenames) keeps the choice close to
    where the project already keeps its cast. Ties resolve to the
    lexicographically first POSIX path, and an empty vault falls back to the
    conventional ``04_Workflows/personas``.
    """
    counts: Counter[str] = Counter()
    for candidate in sorted(vault.glob("**/*.md")):
        if candidate.is_symlink():
            continue
        try:
            post = frontmatter.load(candidate)
        except Exception:  # noqa: BLE001 — one unreadable note is skipped
            continue
        metadata = post.metadata or {}
        if metadata.get("type") != _AGENT_NODE_TYPE:
            continue
        counts[candidate.parent.relative_to(vault).as_posix()] += 1
    if not counts:
        return vault / "04_Workflows" / "personas"
    folder = sorted(counts, key=lambda name: (-counts[name], name))[0]
    return vault if folder == "." else vault / folder
