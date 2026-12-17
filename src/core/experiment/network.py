"""Iterative small-world experiments over a vault's agent roster.

The canvas-driven runner in :mod:`vault` executes one lap over a fixed pass
chain. This module builds a different object: a Watts-Strogatz small-world
network over every agent visible from the research vault, then runs a short
diffusion experiment on it with a control spy as the seed.

The topology is built in two stages, and the first stage is deliberately
iterative: a seeded :class:`RandomAgentPicker` chooses one agent at a time,
and the builder attaches that agent to the ring lattice before the next pick.
A small fraction of lattice edges is then rewired to long-range shortcuts,
which is what gives the graph high clustering and a short average path.

This module is the offline graph-preview path: a round is a send/no-send
decision per informed agent, and no message body is invented. The
deliberative path in :mod:`network_live` drives the same graph and
eligibility snapshot with one receiver persona turn per scheduled edge, so a
live run writes the same artifacts from distinct deliberative reactions.
"""

from __future__ import annotations

import json
import hashlib
import logging
import math
import random
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import (
    Any,
    Callable,
    Dict,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
)
from urllib.parse import quote

import frontmatter
import networkx as nx
import yaml

from ..agent.persona_prompt_compiler import (
    StyleVector,
    parse_metadata_mapping,
    parse_style_vector,
)
from ..deliberation.assertion import (
    ATTACK_ASPECTS,
    STANCE_TO_VOTE,
    relation_argument_mapping,
    relation_stance,
)
from ..deliberation.types import ALLOWED_RELATIONS
from ..vault.parser import strip_archived_dossier
from .logbook import memory_callout, memory_sidecar_path, slug
from .types import LOG_DIR, LOG_TYPE
from .vault import load_scenario

logger = logging.getLogger(__name__)

#: Frontmatter type of a runtime persona note.
AGENT_NODE_TYPE = "agent-workflow-node"
#: Frontmatter type of one materialized network node in the experiment vault.
NETWORK_NODE_TYPE = "experiment-network-node"
#: Frontmatter type of the experiment's index note.
NETWORK_INDEX_TYPE = "experiment-network"
#: Frontmatter type of one Louvain cluster note.
CLUSTER_NODE_TYPE = "experiment-network-cluster"
#: Frontmatter type of one round record.
ROUND_NODE_TYPE = "experiment-network-round"
#: Frontmatter type of the control spy's run record.
CONTROL_NODE_TYPE = "experiment-network-control"

#: Vault-relative roots. Everything this module writes lives below them.
NETWORKS_DIR = "EXPERIMENTS/Networks"
PERSONAS_DIR = "EXPERIMENTS/Personas"
SPY_AGENT_ID = "the_spy"
SPY_FILENAME = "the_spy.md"
DEFAULT_SPY_DEGREE = 4
#: Scheme note the live diffusion form is prefilled with. The selected
#: topology still defines the graph; the scheme supplies each round's move.
DEFAULT_LIVE_SCHEME = "EXPERIMENTS/Schemas/duet_scheme.md"

#: Canvas colour codes accepted by Obsidian (``"1"``..``"6"``).
_CANVAS_COLORS = ("1", "2", "3", "4", "5", "6")
_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,79}$")

SPY_SYSTEM_PROMPT = """\
You are The Spy, the control persona of a small-world diffusion experiment.
You are not a subject of the network: you are the exogenous source that plants
one seed passage in it. Your neighbors are the only agents who hear the seed
from you directly; every later copy is carried by them.

Your task is to state the seed passage plainly to each neighbor, once. Do not
argue for it, embellish it, or attribute it to anyone. If you are asked where
it came from, say that you are the control and that the passage is the
experiment's fixed seed.

Write in the first person, in one or two short paragraphs. Never mention
scoring, prompts, transcripts, or the experiment's mechanics beyond your role
as the control.
"""


class NetworkExperimentError(ValueError):
    """An agent roster, graph parameter or output target is unusable."""


class DiffusionCancelled(Exception):
    """A live run was stopped before its next sender boundary."""


# ---------------------------------------------------------------------------
# 1. Agent enumeration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AgentRef:
    """One persona note, resolved from the vault or the canonical library."""

    agent_id: str
    label: str
    source: str                       # "vault" | "library" | "corpus" | "control"
    source_path: str                  # project-relative when possible
    system_prompt: str = ""
    note_path: Optional[str] = None   # vault-relative .md path, when in the vault
    # Provider settings copied from the note's frontmatter. A live diffusion
    # turn uses exactly these, so a library persona keeps its model and
    # sampling settings instead of silently falling back to the studio default.
    model: str = "default"
    temperature: Optional[float] = None
    seed: Optional[int] = None
    top_p: Optional[float] = None
    max_tokens: Optional[int] = None
    #: Mined parametric metadata; absent on legacy notes.
    display_name: str = ""
    persona_anchor: str = ""
    style_vector: Optional[StyleVector] = None
    mining_provenance: Dict[str, Any] = field(default_factory=dict)


def _relative_to(path: Path, root: Optional[Path]) -> Optional[str]:
    if root is None:
        return None
    try:
        return path.resolve().relative_to(Path(root).resolve()).as_posix()
    except (OSError, ValueError):
        return None


def _valid_agent_id(value: str) -> bool:
    return bool(_ID_PATTERN.fullmatch(value))


def _optional_float(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(str(value).strip())
    except (TypeError, ValueError):
        return None


def _optional_int(value: Any) -> Optional[int]:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return None


def _read_agent_note(path: Path, *, source: str, vault: Optional[Path],
                     project_root: Optional[Path]) -> Optional[AgentRef]:
    """Parse one ``agent-workflow-node`` note, or return ``None``.

    The vault's storage notes are deliberately thin stubs that point at a
    canonical ``agents/<id>/agent.md`` record. Both sources are accepted; the
    caller overlays the library on the vault so the canonical record wins.
    """
    try:
        note = frontmatter.load(path)
    except Exception:  # noqa: BLE001 — a broken note is data, not a crash
        return None

    metadata = note.metadata or {}
    if str(metadata.get("type", "")).strip() != AGENT_NODE_TYPE:
        return None

    fallback = path.parent.name if source in ("library", "corpus") else path.stem
    agent_id = str(metadata.get("agent_id") or fallback).strip()
    if not _valid_agent_id(agent_id):
        return None

    # Refactored library notes keep their original dossier in a <details>
    # appendix.  Obsidian should show it; the model must not receive it.
    system_prompt = strip_archived_dossier(note.content).strip()
    if not system_prompt:
        return None

    label = str(
        metadata.get("title") or metadata.get("label") or agent_id
    ).strip() or agent_id
    source_path = _relative_to(path, project_root) or str(path.resolve())

    return AgentRef(
        agent_id=agent_id,
        label=label,
        source=source,
        source_path=source_path,
        system_prompt=system_prompt,
        note_path=_relative_to(path, vault),
        model=str(metadata.get("model") or "default").strip() or "default",
        temperature=_optional_float(metadata.get("temperature")),
        seed=_optional_int(metadata.get("seed")),
        top_p=_optional_float(metadata.get("top_p")),
        max_tokens=_optional_int(metadata.get("max_tokens")),
        display_name=str(metadata.get("display_name") or "").strip(),
        persona_anchor=str(metadata.get("persona_anchor") or "").strip(),
        style_vector=parse_style_vector(metadata.get("style_vector")),
        mining_provenance=parse_metadata_mapping(
            metadata.get("mining_provenance")),
    )


def enumerate_agents(
    *,
    vault: Optional[Path] = None,
    library_dir: Optional[Path] = None,
    corpus_dir: Optional[Path] = None,
    project_root: Optional[Path] = None,
    exclude_ids: Sequence[str] = (SPY_AGENT_ID,),
) -> Tuple[List[AgentRef], Dict[str, Any]]:
    """Return every persona visible from the supplied sources.

    Overlay order is ``corpus`` -> ``vault`` -> ``library``: a canonical
    library record wins over a same-id vault note, matching
    :func:`talos_src.core.vault.agents.load_agents`. The control spy is
    excluded from the subject roster by default.
    """
    excluded = {str(value).strip() for value in exclude_ids}
    stats: Dict[str, Any] = {
        "vault_files": 0,
        "library_files": 0,
        "corpus_files": 0,
        "valid": {"vault": 0, "library": 0, "corpus": 0},
        "skipped": 0,
        "duplicates": 0,
        "sources": {},
    }
    by_id: Dict[str, AgentRef] = {}

    def ingest(path: Path, source: str) -> None:
        ref = _read_agent_note(
            path, source=source, vault=vault, project_root=project_root)
        if ref is None or ref.agent_id in excluded:
            stats["skipped"] += 1
            return
        stats["valid"][source] += 1
        if ref.agent_id in by_id:
            stats["duplicates"] += 1
        by_id[ref.agent_id] = ref

    if corpus_dir is not None:
        corpus_root = Path(corpus_dir)
        for path in sorted(corpus_root.glob("*/agent.md")):
            if path.is_symlink():
                continue
            stats["corpus_files"] += 1
            ingest(path, "corpus")

    if vault is not None:
        vault_root = Path(vault)
        for path in sorted(vault_root.rglob("*.md")):
            relative = path.relative_to(vault_root)
            if any(part.startswith(".") for part in relative.parts):
                continue
            # The experiment's own notes carry a different type; skipping the
            # folder keeps a re-run cheap on a vault with hundreds of nodes.
            if relative.parts[:2] == ("EXPERIMENTS", "Networks"):
                continue
            stats["vault_files"] += 1
            ingest(path, "vault")

    if library_dir is not None:
        library_root = Path(library_dir)
        for path in sorted(library_root.glob("*/agent.md")):
            if path.is_symlink():
                continue
            stats["library_files"] += 1
            ingest(path, "library")

    agents = sorted(by_id.values(),
                    key=lambda agent: (agent.label.casefold(), agent.agent_id))
    stats["total"] = len(agents)
    stats["sources"] = {
        source: sum(1 for agent in agents if agent.source == source)
        for source in ("vault", "library", "corpus")
        if any(agent.source == source for agent in agents)
    }
    return agents, stats


# ---------------------------------------------------------------------------
# 2. Random agent picker and iterative small-world builder
# ---------------------------------------------------------------------------


class RandomAgentPicker:
    """Draw agents one at a time, without replacement, from a seeded RNG."""

    def __init__(self, agents: Sequence[AgentRef], seed: int):
        if not agents:
            raise NetworkExperimentError("the agent roster is empty")
        self._agents = tuple(agents)
        self._seed = int(seed)
        self._rng = random.Random(self._seed)
        self._remaining: List[AgentRef] = list(self._agents)
        self._picked: List[AgentRef] = []

    def reset(self) -> None:
        """Restore the initial order and RNG state."""
        self._rng = random.Random(self._seed)
        self._remaining = list(self._agents)
        self._picked = []

    def pick(self) -> AgentRef:
        """Choose one remaining agent uniformly at random."""
        if not self._remaining:
            raise NetworkExperimentError(
                "the random picker is exhausted; it has already chosen every "
                "agent")
        index = self._rng.randrange(len(self._remaining))
        agent = self._remaining.pop(index)
        self._picked.append(agent)
        return agent

    def pick_many(self, count: int) -> List[AgentRef]:
        if count < 0:
            raise NetworkExperimentError("cannot pick a negative number")
        return [self.pick() for _ in range(count)]

    @property
    def order(self) -> Tuple[AgentRef, ...]:
        return tuple(self._picked)

    def __len__(self) -> int:
        return len(self._remaining)


def select_agents(agents: Sequence[AgentRef], limit: Optional[int],
                  seed: int) -> List[AgentRef]:
    """Select a seeded subset, keeping the roster's display order."""
    if limit is None or limit >= len(agents):
        return list(agents)
    if limit < 3:
        raise NetworkExperimentError("a network experiment needs at least 3 agents")
    picker = RandomAgentPicker(agents, seed)
    chosen = picker.pick_many(limit)
    return sorted(chosen, key=lambda agent: (agent.label.casefold(),
                                             agent.agent_id))


#: Topologies the builder can generate.
TOPOLOGIES = ("complete", "line", "small_world", "scale_free", "modular")

#: Human labels used by the notes, the setup table and the RDF header.
TOPO_LABELS = {
    "complete": "Complete graph (K_N)",
    "line": "Line / chain",
    "small_world": "Small world",
    "scale_free": "Scale-free",
    "modular": "Modular / polarized",
}

#: Default scenario folder and the four topology demonstrations.
SCENARIO_DIR = "EXPERIMENTS/Senarios"

TOPOLOGY_DEMOS: Dict[str, Dict[str, Any]] = {
    "complete": {
        "topology": "complete",
        "label": "Complete graph (K_N)",
        "title": "The Assembly Floor (K_N)",
        "analog": "Lafont's participatory baseline: everyone hears everyone",
        "description": (
            "Every agent is adjacent to every other agent. There are no "
            "structural bottlenecks to blame: any change in coverage or "
            "argument quality is attributable to the personas, the seed and "
            "the deliberative process itself. Use this as the participatory "
            "baseline against the constrained topologies."),
        "num_agents": 12,
        "rounds": 3,
        "send_prob": 0.5,
        "spy_degree": 3,
        "seed": 42,
        "seed_passage": (
            "A cross-party budget amendment restores municipal clinic "
            "funding, but only if every parliamentary group accepts the same "
            "audit mechanism."),
        "canary_phrase": "universal audit clause",
        "scenario_slug": "complete-assembly-floor",
        "scenario_title": "The Assembly Floor (K_N)",
        "scenario_topic": (
            "Every member can address every other member directly. The seed "
            "is: \"A cross-party budget amendment restores municipal clinic "
            "funding, but only if every parliamentary group accepts the same "
            "audit mechanism.\" The run is the participatory baseline: "
            "measure whether universal reach changes the argument, the "
            "canary's survival, or the post-deliberation attitude "
            "distribution."),
        "params": {"topology": "complete"},
    },
    "line": {
        "topology": "line",
        "label": "Line / Chain",
        "title": "Bureaucratic & Legislative Briefing Chain",
        "analog": "The institutional telephone game",
        "description": (
            "A ten-node legislative pipeline from a junior policy drafter to "
            "an opposition floor speaker. With no shortcuts, every agent is a "
            "single point of failure; the run shows where technical constraints "
            "are stripped and replaced by partisan shorthand."),
        "num_agents": 10,
        "rounds": 8,
        "send_prob": 0.5,
        "spy_degree": 1,
        "seed": 42,
        "seed_passage": (
            "To prevent an immediate 15% structural shortfall in rural "
            "university labs, we must reallocate unspent regional cohesion "
            "funds through a mandatory sunset-clause mechanism."),
        "canary_phrase": "ring-fenced intergenerational equity",
        "scenario_slug": "bureaucratic-briefing-chain",
        "scenario_title": "The Bureaucratic Briefing Chain",
        "scenario_topic": (
            "A junior policy drafter sends a proposal down a ten-step "
            "legislative briefing chain: drafters, committee advisers, legal "
            "reviewers, party whips, and finally an opposition floor speaker. "
            "The seed is: \"To prevent an immediate 15% structural shortfall "
            "in rural university labs, we must reallocate unspent regional "
            "cohesion funds through a mandatory sunset-clause mechanism.\" "
            "The final speaker must decide whether to table the proposal, and "
            "the record must state which technical constraint survived each "
            "hop."),
        "params": {"topology": "line"},
    },
    "small_world": {
        "topology": "small_world",
        "label": "Small World",
        "title": "Cross-Party Committee Leak",
        "analog": "Cross-party committees and corridor diplomacy",
        "description": (
            "Sixteen MPs in tight local clusters with a few long-range "
            "shortcuts. The run distinguishes local echo-chamber "
            "amplification from rapid cross-cluster contagion, and whether a "
            "receiving MP treats the leak as a warning or as lobbying."),
        "num_agents": 16,
        "rounds": 5,
        "send_prob": 0.5,
        "spy_degree": 4,
        "seed": 42,
        "seed_passage": (
            "Leaked ministry projections show that delaying the public-school "
            "energy retrofit by one fiscal year will increase municipal "
            "heating deficits by €42M."),
        "canary_phrase": "compound fiscal inertia",
        "scenario_slug": "cross-party-committee-leak",
        "scenario_title": "The Cross-Party Committee Leak",
        "scenario_topic": (
            "A leaked ministry projection moves through cross-party committee "
            "clusters (Education, Finance, Energy) with a few informal "
            "corridor shortcuts. The seed is: \"Leaked ministry projections "
            "show that delaying the public-school energy retrofit by one "
            "fiscal year will increase municipal heating deficits by €42M.\" "
            "The final decision must state whether the Finance committee "
            "treats the projection as an actionable policy warning or as "
            "committee-level lobbying, and whether the €42M figure survives "
            "the cross-cluster jump."),
        "params": {
            "topology": "small_world", "k": 4, "rewire_prob": 0.15},
    },
    "scale_free": {
        "topology": "scale_free",
        "label": "Scale-Free",
        "title": "Hub-Gated Tax Exemption",
        "analog": "Media-amplified debate: leaders and backbenchers",
        "description": (
            "Sixteen agents with preferential attachment: a few party leaders "
            "hold most ties, the rest are peripheral backbenchers. Compare "
            "periphery-first and hub-first seeding to see whether a hub "
            "legitimises and broadcasts the warning or kills it at the "
            "bottleneck."),
        "num_agents": 16,
        "rounds": 5,
        "send_prob": 0.5,
        "spy_degree": 3,
        "seed": 42,
        "seed_passage": (
            "Any emergency tax exemption granted to private logistics "
            "contractors without a parliamentary audit constitutes an "
            "irreversible erosion of public oversight."),
        "canary_phrase": "procedural impunity",
        "scenario_slug": "hub-gated-tax-exemption",
        "scenario_title": "The Hub-Gated Tax Exemption",
        "scenario_topic": (
            "A backbench warning about emergency tax exemptions enters a "
            "hub-dominated debate. Party leaders and high-visibility "
            "spokespersons hold most ties; the remaining members are "
            "peripheral. The seed is: \"Any emergency tax exemption granted "
            "to private logistics contractors without a parliamentary audit "
            "constitutes an irreversible erosion of public oversight.\" The "
            "final decision must state whether a hub legitimises and "
            "broadcasts the warning or kills it at the bottleneck, and what "
            "the backbenchers concede to keep it alive."),
        "params": {"topology": "scale_free", "m_edges": 2},
    },
    "modular": {
        "topology": "modular",
        "label": "Modular / Polarized",
        "title": "Two-Bloc Hospital Grant",
        "analog": "Government coalition versus opposition bloc",
        "description": (
            "Two dense ideological blocs with only one or two weak bridges. "
            "The run measures whether the proposal crosses the bridge intact "
            "or arrives inverted in valence, reframed by the opposition as "
            "covert privatisation."),
        "num_agents": 16,
        "rounds": 5,
        "send_prob": 0.5,
        "spy_degree": 2,
        "seed": 42,
        "seed_passage": (
            "Introducing performance-linked block grants for public hospitals "
            "will protect baseline care budgets without raising VAT."),
        "canary_phrase": "meritocratic solvency",
        "scenario_slug": "two-bloc-hospital-grant",
        "scenario_title": "The Two-Bloc Hospital Grant",
        "scenario_topic": (
            "A performance-linked hospital grant proposal enters a two-bloc "
            "parliament. The governing bloc reads it as an efficiency reform; "
            "the opposition may reframe it as covert privatisation. The seed "
            "is: \"Introducing performance-linked block grants for public "
            "hospitals will protect baseline care budgets without raising "
            "VAT.\" The final decision must name whether the proposal crosses "
            "the bridge intact or inverted, and what concession each bloc "
            "extracts."),
        "params": {
            "topology": "modular", "num_clusters": 2,
            "intra_cluster_prob": 0.75, "inter_cluster_prob": 0.05},
    },
}


@dataclass(frozen=True)
class GraphTopologyParams:
    """Graph-generation parameters for any supported topology.

    Only the fields relevant to the chosen topology are read. The defaults
    match the demo specs: a four-neighbour ring with a 15% rewire for the
    small world, two blocs with dense intra- and sparse inter-cluster ties for
    the modular graph, and two edges per new node for the scale-free graph.
    """

    topology: str = "small_world"
    k: int = 4
    rewire_prob: float = 0.15
    m_edges: int = 2
    num_clusters: int = 2
    intra_cluster_prob: float = 0.75
    inter_cluster_prob: float = 0.05
    seed: int = 42
    max_attempts: int = 50

    def __post_init__(self) -> None:
        if self.topology not in TOPOLOGIES:
            raise NetworkExperimentError(
                f"unknown topology '{self.topology}'; choose one of "
                f"{', '.join(TOPOLOGIES)}")
        if self.k < 2 or self.k % 2 != 0:
            raise NetworkExperimentError(
                "k must be an even integer of at least 2")
        if not 0.0 <= self.rewire_prob <= 1.0:
            raise NetworkExperimentError("rewire_prob must be in [0, 1]")
        if self.m_edges < 1:
            raise NetworkExperimentError("m_edges must be at least 1")
        if self.num_clusters < 2:
            raise NetworkExperimentError("num_clusters must be at least 2")
        if not 0.0 <= self.intra_cluster_prob <= 1.0:
            raise NetworkExperimentError(
                "intra_cluster_prob must be in [0, 1]")
        if not 0.0 <= self.inter_cluster_prob <= 1.0:
            raise NetworkExperimentError(
                "inter_cluster_prob must be in [0, 1]")
        if self.max_attempts < 1:
            raise NetworkExperimentError("max_attempts must be at least 1")


#: The original name, kept for callers that only generate small worlds.
SmallWorldParams = GraphTopologyParams


#: Topic-agnostic fallback when an antipodal run does not supply its own
#: opposing passage. A run should normally pass a topic-specific target.
DEFAULT_ANTIPODAL_TARGET_PASSAGE = (
    "An opposing bloc rejects the seed proposal: its costs are understated, "
    "its remedy is illegitimate, and the evidence does not support it.")


@dataclass(frozen=True)
class DiffusionParams:
    """Round count, send policy and optional antipodal seeding."""

    rounds: int = 3
    send_prob: float = 0.5
    spy_degree: int = DEFAULT_SPY_DEGREE
    seed: int = 42
    #: Place a second exogenous source at maximum eccentricity (or at the
    #: explicit ``target_seed_ids``) with an opposing passage.
    antipodal_seeding: bool = False
    #: Additional subject sources that broadcast the main seed in round 0.
    source_seed_ids: Tuple[str, ...] = ()
    #: Subject receivers seeded with the opposing passage in round 0.
    target_seed_ids: Tuple[str, ...] = ()
    target_seed_passage: str = ""

    def __post_init__(self) -> None:
        if self.rounds < 1:
            raise NetworkExperimentError("rounds must be at least 1")
        if not 0.0 <= self.send_prob <= 1.0:
            raise NetworkExperimentError("send_prob must be in [0, 1]")
        if self.spy_degree < 1:
            raise NetworkExperimentError("spy_degree must be at least 1")
        for name in ("source_seed_ids", "target_seed_ids"):
            values = getattr(self, name)
            if not isinstance(values, tuple) or not all(
                    isinstance(value, str) and value.strip()
                    for value in values):
                raise NetworkExperimentError(
                    f"{name} must be a tuple of non-empty agent ids")
        if len(set(self.target_seed_ids)) != len(self.target_seed_ids):
            raise NetworkExperimentError("target_seed_ids must be unique")
        if len(set(self.source_seed_ids)) != len(self.source_seed_ids):
            raise NetworkExperimentError("source_seed_ids must be unique")
        overlap = set(self.source_seed_ids) & set(self.target_seed_ids)
        if overlap:
            raise NetworkExperimentError(
                "a seed cannot be both source and target: "
                + ", ".join(sorted(overlap)))


@dataclass(frozen=True)
class BuildResult:
    """The graph and the provenance needed to explain its layout."""

    graph: nx.Graph
    attachment_order: Tuple[str, ...]
    shortcut_edges: Tuple[Tuple[str, str], ...]
    lattice_edges: Tuple[Tuple[str, str], ...]
    effective_k: int
    attempts: int
    topology: str = "small_world"
    #: True block assignment for the modular topology; ``None`` otherwise.
    blocks: Optional[Dict[str, int]] = None


def _ring_lattice(order: Sequence[str], k: int) -> Tuple[nx.Graph, set]:
    """Attach nodes in pick order, then close the ring at the wrap points.

    The first pass is the iterative attachment the experiment asks for: when
    an agent is placed at ring position ``i`` it links to the already-placed
    agents at ``i-1 .. i-k/2``. The second pass adds the wrap edges from the
    first ``k/2`` positions to the last ones, completing the ring lattice.
    """
    graph = nx.Graph()
    graph.add_nodes_from(order)
    lattice: set = set()
    n = len(order)

    for index, node in enumerate(order):
        for offset in range(1, k // 2 + 1):
            neighbour_index = index - offset
            if neighbour_index < 0:
                continue
            neighbour = order[neighbour_index]
            graph.add_edge(neighbour, node)
            lattice.add(frozenset((neighbour, node)))

    for index in range(k // 2):
        for offset in range(1, k // 2 + 1):
            neighbour_index = (index - offset) % n
            if neighbour_index <= index:
                continue
            neighbour = order[neighbour_index]
            graph.add_edge(order[index], neighbour)
            lattice.add(frozenset((order[index], neighbour)))
    return graph, lattice


def _weighted_pick(rng: random.Random, candidates: List[str],
                   weights: List[float]) -> str:
    """One deterministic draw from a weighted candidate list."""
    total = sum(weights)
    if total <= 0:
        return rng.choice(candidates)
    target = rng.random() * total
    running = 0.0
    for candidate, weight in zip(candidates, weights):
        running += weight
        if target <= running:
            return candidate
    return candidates[-1]


def _build_complete(picker: RandomAgentPicker, n: int) -> BuildResult:
    """Lafont's participatory baseline: every agent adjacent to every other."""
    picker.reset()
    attachment = [picker.pick().agent_id for _ in range(n)]
    graph = nx.Graph()
    graph.add_nodes_from(attachment)
    for left in range(n):
        for right in range(left + 1, n):
            graph.add_edge(attachment[left], attachment[right])
    edges = tuple(sorted((min(u, v), max(u, v))
                         for u, v in graph.edges()))
    return BuildResult(
        graph=graph,
        attachment_order=tuple(attachment),
        shortcut_edges=(),
        lattice_edges=edges,
        effective_k=n - 1,
        attempts=1,
        topology="complete",
    )


def _build_line(picker: RandomAgentPicker, n: int) -> BuildResult:
    """A chain: every agent is picked once and attached to the previous one."""
    picker.reset()
    attachment = [picker.pick().agent_id for _ in range(n)]
    graph = nx.Graph()
    graph.add_nodes_from(attachment)
    for source, target in zip(attachment, attachment[1:]):
        graph.add_edge(source, target)
    edges = tuple(sorted((min(u, v), max(u, v)) for u, v in graph.edges()))
    return BuildResult(
        graph=graph,
        attachment_order=tuple(attachment),
        shortcut_edges=(),
        lattice_edges=edges,
        effective_k=2,
        attempts=1,
        topology="line",
    )


def _build_small_world(picker: RandomAgentPicker,
                       params: GraphTopologyParams,
                       n: int) -> BuildResult:
    """The iterative ring lattice plus rewired long-range shortcuts."""
    effective_k = params.k
    if effective_k > n - 1:
        effective_k = n - 1 if (n - 1) % 2 == 0 else n - 2
    if effective_k < 2:
        raise NetworkExperimentError(
            f"{n} agents are too few for k={params.k}")

    last_size = 0
    for attempt in range(1, params.max_attempts + 1):
        picker.reset()
        attachment = [picker.pick().agent_id for _ in range(n)]
        graph, lattice = _ring_lattice(attachment, effective_k)

        rng = random.Random(params.seed + attempt)
        edges = list(graph.edges())
        rng.shuffle(edges)
        rewire_target = int(round(params.rewire_prob * len(edges)))
        nodes = list(graph.nodes())

        for source, target in edges[:rewire_target]:
            if not graph.has_edge(source, target):
                continue
            if rng.random() < 0.5:
                source, target = target, source
            candidates = [node for node in nodes
                          if node != source and not graph.has_edge(source, node)]
            if not candidates:
                continue
            replacement = rng.choice(candidates)
            graph.remove_edge(source, target)
            graph.add_edge(source, replacement)

        last_size = graph.number_of_edges()
        if not nx.is_connected(graph):
            continue

        shortcut_edges = tuple(sorted(
            (min(u, v), max(u, v))
            for u, v in graph.edges()
            if frozenset((u, v)) not in lattice))
        lattice_edges = tuple(sorted(
            (min(u, v), max(u, v)) for u, v in lattice))
        return BuildResult(
            graph=graph,
            attachment_order=tuple(attachment),
            shortcut_edges=shortcut_edges,
            lattice_edges=lattice_edges,
            effective_k=effective_k,
            attempts=attempt,
            topology="small_world",
        )

    raise NetworkExperimentError(
        f"failed to build a connected small world after {params.max_attempts} "
        f"attempts (last edge count {last_size}); lower rewire_prob")


def _build_scale_free(picker: RandomAgentPicker,
                      params: GraphTopologyParams,
                      n: int) -> BuildResult:
    """Preferential attachment: each picked agent joins high-degree hubs."""
    m_edges = min(params.m_edges, n - 1)
    if m_edges < 1:
        raise NetworkExperimentError(
            f"{n} agents are too few for m_edges={params.m_edges}")

    picker.reset()
    seed_count = min(max(2, m_edges + 1), n)
    seeds = [picker.pick().agent_id for _ in range(seed_count)]
    graph = nx.Graph()
    graph.add_nodes_from(seeds)
    for source, target in zip(seeds, seeds[1:]):
        graph.add_edge(source, target)

    rng = random.Random(params.seed)
    while len(picker.order) < n:
        node = picker.pick().agent_id
        graph.add_node(node)
        candidates = [candidate for candidate in graph.nodes()
                      if candidate != node]
        weights = [float(graph.degree(candidate) + 1)
                   for candidate in candidates]
        chosen: List[str] = []
        while candidates and len(chosen) < m_edges:
            picked = _weighted_pick(rng, candidates, weights)
            chosen.append(picked)
            index = candidates.index(picked)
            candidates.pop(index)
            weights.pop(index)
        for target in chosen:
            graph.add_edge(node, target)

    degrees = dict(graph.degree())
    mean_degree = sum(degrees.values()) / len(degrees)
    bridge_edges = tuple(sorted(
        (min(source, target), max(source, target))
        for source, target in graph.edges()
        if max(degrees[source], degrees[target]) > 2.0 * mean_degree))
    return BuildResult(
        graph=graph,
        attachment_order=tuple(agent.agent_id for agent in picker.order),
        shortcut_edges=bridge_edges,
        lattice_edges=(),
        effective_k=0,
        attempts=1,
        topology="scale_free",
    )


def _build_modular(picker: RandomAgentPicker,
                   params: GraphTopologyParams,
                   n: int) -> BuildResult:
    """Two or more blocks with dense intra- and sparse inter-block ties."""
    if params.num_clusters > n:
        raise NetworkExperimentError(
            f"{n} agents are too few for {params.num_clusters} clusters")

    rng = random.Random(params.seed)
    picker.reset()
    attachment = [picker.pick().agent_id for _ in range(n)]
    blocks = [index % params.num_clusters for index in range(n)]
    rng.shuffle(blocks)
    block_of = {node: blocks[index] for index, node in enumerate(attachment)}

    graph = nx.Graph()
    graph.add_nodes_from(attachment)
    for left in range(n):
        for right in range(left + 1, n):
            probability = (params.intra_cluster_prob
                           if blocks[left] == blocks[right]
                           else params.inter_cluster_prob)
            if rng.random() < probability:
                graph.add_edge(attachment[left], attachment[right])

    # A zero-degree node would sit outside the diffusion entirely.
    for index, node in enumerate(attachment):
        if graph.degree(node) > 0:
            continue
        same_block = [attachment[other] for other in range(n)
                      if other != index and blocks[other] == blocks[index]]
        if same_block:
            graph.add_edge(node, rng.choice(same_block))

    bridge_pairs = {
        frozenset((source, target))
        for source, target in graph.edges()
        if block_of[source] != block_of[target]
    }
    # Separate components would be separate experiments; bridge them.
    while not nx.is_connected(graph):
        components = sorted(
            nx.connected_components(graph), key=len, reverse=True)
        source = rng.choice(sorted(components[0]))
        target = rng.choice(sorted(components[1]))
        graph.add_edge(source, target)
        if block_of[source] != block_of[target]:
            bridge_pairs.add(frozenset((source, target)))

    bridge_edges = tuple(sorted(
        (min(source, target), max(source, target))
        for source, target in graph.edges()
        if frozenset((source, target)) in bridge_pairs))
    return BuildResult(
        graph=graph,
        attachment_order=tuple(attachment),
        shortcut_edges=bridge_edges,
        lattice_edges=tuple(sorted(
            (min(source, target), max(source, target))
            for source, target in graph.edges()
            if frozenset((source, target)) not in bridge_pairs)),
        effective_k=0,
        attempts=1,
        topology="modular",
        blocks=block_of,
    )


def build_graph(agents: Sequence[AgentRef],
                params: GraphTopologyParams,
                *, picker: Optional[RandomAgentPicker] = None,
                ) -> BuildResult:
    """Build one connected experimental graph of the requested topology.

    The random picker chooses every agent once. The line attaches each new
    agent to the previous one; the small world completes a ring and rewires a
    fraction of its edges; the scale-free graph attaches each new agent to
    ``m_edges`` existing agents chosen by degree; the modular graph assigns
    agents to blocks and samples intra/inter edges.
    """
    n = len(agents)
    if n < 3:
        raise NetworkExperimentError(
            "a network experiment needs at least 3 agents")
    if n > 10_000:
        raise NetworkExperimentError(
            "the iterative builder is limited to 10,000 agents per run")

    if picker is None:
        picker = RandomAgentPicker(agents, params.seed)
    elif len(picker) + len(picker.order) != n:
        raise NetworkExperimentError(
            "the supplied picker does not cover exactly the agent roster")

    if params.topology == "complete":
        return _build_complete(picker, n)
    if params.topology == "line":
        return _build_line(picker, n)
    if params.topology == "scale_free":
        return _build_scale_free(picker, params, n)
    if params.topology == "modular":
        return _build_modular(picker, params, n)
    return _build_small_world(picker, params, n)


def build_small_world(agents: Sequence[AgentRef],
                      params: SmallWorldParams,
                      *, picker: Optional[RandomAgentPicker] = None,
                      ) -> BuildResult:
    """Backward-compatible name for :func:`build_graph`."""
    return build_graph(agents, params, picker=picker)


# ---------------------------------------------------------------------------
# 3. Metrics, clusters and the control spy
# ---------------------------------------------------------------------------


def graph_metrics(graph: nx.Graph, *, seed: int) -> Dict[str, Any]:
    """Small-world statistics plus one random-regular reference graph."""
    n = graph.number_of_nodes()
    m = graph.number_of_edges()
    degrees = [degree for _, degree in graph.degree()]
    metrics: Dict[str, Any] = {
        "num_nodes": n,
        "num_edges": m,
        "average_degree": round(sum(degrees) / n, 3) if n else 0.0,
        "min_degree": min(degrees) if degrees else 0,
        "max_degree": max(degrees) if degrees else 0,
        "clustering": round(nx.average_clustering(graph), 4) if n else 0.0,
        "connected": nx.is_connected(graph) if n else False,
    }
    if n and metrics["connected"]:
        metrics["average_shortest_path"] = round(
            nx.average_shortest_path_length(graph), 3)
        metrics["diameter"] = nx.diameter(graph)

    mean_degree = round(sum(degrees) / n) if n else 0
    if n >= 3 and mean_degree >= 1 and (n * mean_degree) % 2 == 0:
        try:
            reference = nx.random_regular_graph(mean_degree, n, seed=seed)
        except nx.NetworkXError:
            reference = nx.gnm_random_graph(n, m, seed=seed)
    else:
        reference = nx.gnm_random_graph(n, m, seed=seed)

    metrics["random_clustering"] = round(
        nx.average_clustering(reference), 4)
    if nx.is_connected(reference):
        metrics["random_average_shortest_path"] = round(
            nx.average_shortest_path_length(reference), 3)

    clustering = metrics["clustering"]
    random_clustering = metrics["random_clustering"]
    path = metrics.get("average_shortest_path")
    random_path = metrics.get("random_average_shortest_path")
    if random_clustering and path and random_path:
        metrics["small_world_sigma"] = round(
            (clustering / random_clustering) / (path / random_path), 3)
    return metrics


def detect_clusters(graph: nx.Graph, *,
                    seed: int) -> Tuple[Dict[str, Any],
                                        Tuple[Tuple[int, Tuple[str, ...]], ...]]:
    """Partition the graph into deterministically ordered communities."""
    try:
        communities = nx.community.louvain_communities(graph, seed=seed)
    except (AttributeError, nx.NetworkXError):
        communities = list(nx.community.greedy_modularity_communities(graph))

    members = [sorted(community) for community in communities]
    members.sort(key=lambda group: (-len(group), group[0]))
    cluster_of: Dict[str, Any] = {}
    ordered: List[Tuple[int, Tuple[str, ...]]] = []
    for index, group in enumerate(members, start=1):
        for node in group:
            cluster_of[node] = index
        ordered.append((index, tuple(group)))
    return cluster_of, tuple(ordered)


def attach_spy(graph: nx.Graph, *, spy: AgentRef, degree: int,
               seed: int) -> Tuple[str, ...]:
    """Add the control spy and connect it to a seeded random sample."""
    if spy.agent_id in graph:
        raise NetworkExperimentError(
            f"agent '{spy.agent_id}' is already in the subject graph")
    candidates = sorted(graph.nodes())
    if not candidates:
        raise NetworkExperimentError("cannot attach a spy to an empty graph")
    rng = random.Random(seed)
    count = min(degree, len(candidates))
    neighbours = tuple(sorted(rng.sample(candidates, count)))
    graph.add_node(spy.agent_id)
    graph.add_edges_from((spy.agent_id, node) for node in neighbours)
    return neighbours


def ensure_spy_persona(vault: Path, *,
                       project_root: Optional[Path] = None) -> AgentRef:
    """Create the reusable control persona if it is missing, then return it."""
    path = Path(vault) / PERSONAS_DIR / SPY_FILENAME
    if path.exists():
        ref = _read_agent_note(
            path, source="control", vault=Path(vault),
            project_root=project_root)
        if ref is None:
            raise NetworkExperimentError(
                f"existing spy note '{path}' is not a valid "
                f"{AGENT_NODE_TYPE} note with a non-empty prompt")
        return ref

    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "type": AGENT_NODE_TYPE,
        "agent_id": SPY_AGENT_ID,
        "title": "The Spy",
        "model": "default",
        "temperature": 0.0,
        "pipeline": "network_experiment",
        "tags": ["persona", "persona/control", "experiment/control"],
    }
    path.write_text(_render_note(metadata, SPY_SYSTEM_PROMPT),
                    encoding="utf-8")
    return AgentRef(
        agent_id=SPY_AGENT_ID,
        label="The Spy",
        source="control",
        source_path=_relative_to(path, project_root) or str(path),
        system_prompt=SPY_SYSTEM_PROMPT,
        note_path=_relative_to(path, vault),
        model="default",
        temperature=0.0,
    )


# ---------------------------------------------------------------------------
# 4. Diffusion rounds
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RoundRecord:
    """One seeding or diffusion round, in a compact form."""

    round: int
    kind: str                         # "seed" | "diffusion"
    informed_before: int
    informed_after: int
    subject_total: int
    coverage: float
    senders: Tuple[str, ...]
    silent: Tuple[str, ...]
    newly_informed: Tuple[str, ...]
    transmissions: Tuple[Tuple[str, str], ...]
    cross_cluster_transmissions: int


@dataclass(frozen=True)
class DiffusionResult:
    """Every round plus the final reach of the seed."""

    records: Tuple[RoundRecord, ...]
    informed_round: Dict[str, int]
    sent_rounds: Dict[str, Tuple[int, ...]]
    messages: Tuple[Dict[str, Any], ...]
    target_id: str
    target_distance: int
    target_reached_round: Optional[int]
    final_coverage: float
    subject_total: int
    informed_total: int
    cluster_coverage: Dict[str, Dict[str, Any]]
    source_seed_ids: Tuple[str, ...] = ()
    target_seed_ids: Tuple[str, ...] = ()
    antipodal_target_id: Optional[str] = None
    antipodal_target_passage: str = ""


def run_diffusion(
    graph: nx.Graph,
    *,
    spy_id: str,
    seed_passage: str,
    canary_phrase: str,
    params: DiffusionParams,
    cluster_of: Dict[str, Any],
    labels: Dict[str, str],
    text_factory: Optional[Callable[..., str]] = None,
    edge_turn: Optional[Callable[..., Mapping[str, Any]]] = None,
    extra_sources: Sequence[Tuple[str, str, str]] = (),
    on_sender: Optional[Callable[..., None]] = None,
    on_edge: Optional[Callable[..., None]] = None,
    on_message: Optional[Callable[..., None]] = None,
    on_round: Optional[Callable[..., None]] = None,
    cancel_event: Optional[Any] = None,
) -> DiffusionResult:
    """Run the control seed plus ``params.rounds`` send/no-send rounds.

    Round 0 is the spy's unconditional broadcast to its neighbors. In every
    later round each informed agent draws one number and either broadcasts
    its current utterance to all its neighbors or stays silent. Eligibility
    is snapshotted at the start of a round, so an agent informed during round
    ``r`` does not also send during ``r``; this keeps the round order-
    independent.

    There are three passage modes:

    * ``edge_turn`` — the deliberative mode. Each scheduled edge invokes the
      callback with the receiver and the incoming claim; the receiver's reply
      becomes that agent's current utterance for later rounds. This is the
      live runner's mode.
    * ``text_factory`` — one text per sender/recipient edge, for callers that
      already have a generator.
    * neither — a graph-only simulation with empty message bodies. It is used
      for topology previews and no longer writes relay templates.

    The Spy is a source only: after round 0 it is never a recipient. The
    callbacks may raise :class:`DiffusionCancelled` to stop at a boundary.
    """
    nodes = list(graph.nodes())
    if spy_id not in graph:
        raise NetworkExperimentError(f"spy '{spy_id}' is not in the graph")
    subjects = [node for node in nodes if node != spy_id]
    if not subjects:
        raise NetworkExperimentError("the graph has no subject agents")

    def stopped() -> bool:
        return cancel_event is not None and cancel_event.is_set()

    def received_for(agent: str, round_number: int) -> Tuple[Dict[str, Any], ...]:
        """Passages a sender received before this round's snapshot."""
        return tuple(
            message for message in messages
            if message.get("recipient") == agent
            and int(message.get("round") or 0) < round_number)

    rng = random.Random(params.seed)
    informed: Dict[str, int] = {spy_id: 0}
    sent_rounds: Dict[str, List[int]] = {}
    messages: List[Dict[str, Any]] = []
    records: List[RoundRecord] = []
    # In deliberative mode a receiver's reply becomes that agent's current
    # utterance for later rounds. The Spy is the only exogenous source.
    utterances: Dict[str, str] = {spy_id: seed_passage}

    def notify(message: Dict[str, Any], sender: str,
               recipient: str) -> None:
        messages.append(message)
        if on_message is not None:
            on_message(
                message=dict(message),
                messages=tuple(messages),
                round_number=int(message.get("round") or 0),
                sender=sender,
                recipient=recipient,
                informed=dict(informed),
                sent_rounds={
                    agent: tuple(rounds)
                    for agent, rounds in sent_rounds.items()},
            )

    def passage(sender: str, recipient: str, round_number: int,
                received: Sequence[Dict[str, Any]]) -> str:
        if text_factory is not None:
            return str(text_factory(
                sender=sender,
                recipient=recipient,
                round_number=round_number,
                received=tuple(received),
                messages=tuple(messages),
            ))
        # Graph-only simulation: no relay template is invented.
        return ""

    def emit(sender: str, recipient: str, round_number: int,
             newly: bool, text: str) -> None:
        notify({
            "round": round_number,
            "sender": sender,
            "sender_label": labels.get(sender, sender),
            "recipient": recipient,
            "recipient_label": labels.get(recipient, recipient),
            "speaker": sender,
            "speaker_label": labels.get(sender, sender),
            "agent_id": sender,
            "text": text,
            "incoming_text": "",
            "kind": "passage",
            "newly_informed": newly,
            "cross_cluster": cluster_of.get(sender) != cluster_of.get(recipient),
        }, sender, recipient)

    def edge_reaction(sender: str, recipient: str, round_number: int,
                      incoming: str) -> Dict[str, Any]:
        """Run one receiver deliberative turn for one scheduled edge."""
        if stopped():
            raise DiffusionCancelled(
                f"stopped before {sender} -> {recipient}")
        if on_edge is not None:
            on_edge(
                round_number=round_number, sender=sender,
                recipient=recipient, incoming=incoming,
                messages=tuple(messages))
        reaction = edge_turn(
            sender=sender, recipient=recipient,
            round_number=round_number, incoming=incoming,
            messages=tuple(messages))
        if not isinstance(reaction, Mapping):
            raise NetworkExperimentError(
                f"the edge turn for {sender!r} -> {recipient!r} returned "
                "no reaction object")
        text = str(reaction.get("text") or "").strip()
        if not text:
            raise NetworkExperimentError(
                f"the edge turn for {sender!r} -> {recipient!r} returned "
                "an empty reaction")
        result = dict(reaction)
        result["text"] = text
        return result

    def emit_edge(sender: str, recipient: str, round_number: int,
                  newly: bool, reaction: Mapping[str, Any],
                  incoming: str) -> None:
        text = str(reaction["text"])
        notify({
            "round": round_number,
            "sender": sender,
            "sender_label": labels.get(sender, sender),
            "recipient": recipient,
            "recipient_label": labels.get(recipient, recipient),
            "speaker": recipient,
            "speaker_label": labels.get(recipient, recipient),
            "agent_id": recipient,
            "text": text,
            "incoming_text": incoming,
            "kind": "seed_reaction" if round_number == 0 else "reaction",
            "rag": dict(reaction.get("rag") or {}),
            # The full shared memory trace (query, gate decision, chunk text)
            # travels with the message so the log sidecar and Sources view
            # can show exactly what the receiver consulted.
            "trace": reaction.get("trace"),
            "cognitive_mode": reaction.get("cognitive_mode"),
            "duration_ms": float(reaction.get("duration_ms") or 0.0),
            "truncated": bool(reaction.get("truncated")),
            "finish_reason": str(reaction.get("finish_reason") or ""),
            "repair": str(reaction.get("repair") or ""),
            "repair_error": str(reaction.get("repair_error") or ""),
            "attempts": int(reaction.get("attempts") or 1),
            "max_tokens": reaction.get("max_tokens"),
            "output_contract_sha256": str(
                reaction.get("output_contract_sha256") or ""),
            "execution_envelope": dict(
                reaction.get("execution_envelope") or {}),
            "usage": dict(reaction.get("usage") or {}),
            # The receiver's argumentation assertion. The payload builder
            # reads these keys; an older graph-preview message has none.
            "relation": reaction.get("relation"),
            "aspect": reaction.get("aspect"),
            "stance": reaction.get("stance"),
            "assertion": dict(reaction.get("assertion") or {}),
            "evidence_ids": list(reaction.get("evidence_ids") or []),
            "rejected_evidence_ids": list(
                reaction.get("rejected_evidence_ids") or []),
            "canary_preserved": bool(
                canary_phrase and canary_phrase in text),
            "newly_informed": newly,
            "cross_cluster": cluster_of.get(sender) != cluster_of.get(recipient),
        }, sender, recipient)

    # Round 0: the control persona expresses the seed to every neighbor.
    if stopped():
        raise DiffusionCancelled("stopped before the seed round")
    spy_neighbours = tuple(sorted(graph.neighbors(spy_id)))
    received: Tuple[Dict[str, Any], ...] = ()
    if edge_turn is None and on_sender is not None:
        on_sender(
            round_number=0, sender=spy_id,
            recipients=spy_neighbours, received=received,
            messages=tuple(messages))
    seed_texts: Dict[str, str] = {}
    before = len([node for node in informed if node != spy_id])
    newly: List[str] = []
    transmissions: List[Tuple[str, str]] = []
    for recipient in spy_neighbours:
        if edge_turn is not None:
            reaction = edge_reaction(
                spy_id, recipient, 0, seed_passage)
            utterances[recipient] = reaction["text"]
            was_new = recipient not in informed
            if was_new:
                informed[recipient] = 0
                newly.append(recipient)
            transmissions.append((spy_id, recipient))
            emit_edge(spy_id, recipient, 0, was_new,
                      reaction, seed_passage)
            continue
        if recipient not in seed_texts:
            seed_texts[recipient] = passage(
                spy_id, recipient, 0, received)
        was_new = recipient not in informed
        if was_new:
            informed[recipient] = 0
            newly.append(recipient)
        transmissions.append((spy_id, recipient))
        emit(spy_id, recipient, 0, was_new, seed_texts[recipient])
    sent_rounds.setdefault(spy_id, []).append(0)
    # Antipodal / additional exogenous sources broadcast after the spy. They
    # are subjects from this point onward, so their later rounds follow the
    # normal send/no-send rule; only round 0 is unconditional.
    source_ids: List[str] = []
    target_ids: List[str] = []
    target_passage = ""
    for source_id, source_passage, source_kind in extra_sources:
        source_id = str(source_id)
        source_passage = str(source_passage or "").strip()
        if source_id == spy_id:
            raise NetworkExperimentError(
                "an extra source cannot be the spy")
        if source_id not in graph:
            raise NetworkExperimentError(
                f"extra source {source_id!r} is not in the graph")
        if not source_passage:
            raise NetworkExperimentError(
                f"extra source {source_id!r} has an empty passage")
        utterances[source_id] = source_passage
        informed.setdefault(source_id, 0)
        sent_rounds.setdefault(source_id, []).append(0)
        if source_kind == "target":
            target_ids.append(source_id)
            target_passage = source_passage
        else:
            source_ids.append(source_id)
        source_neighbours = tuple(
            node for node in sorted(graph.neighbors(source_id))
            if node != spy_id)
        if edge_turn is None and on_sender is not None:
            on_sender(
                round_number=0, sender=source_id,
                recipients=source_neighbours, received=(),
                messages=tuple(messages))
        for recipient in source_neighbours:
            if edge_turn is not None:
                reaction = edge_reaction(
                    source_id, recipient, 0, source_passage)
                utterances[recipient] = reaction["text"]
                was_new = recipient not in informed
                if was_new:
                    informed[recipient] = 0
                    newly.append(recipient)
                transmissions.append((source_id, recipient))
                emit_edge(source_id, recipient, 0, was_new,
                          reaction, source_passage)
                continue
            text = passage(source_id, recipient, 0, ())
            was_new = recipient not in informed
            if was_new:
                informed[recipient] = 0
                newly.append(recipient)
            transmissions.append((source_id, recipient))
            emit(source_id, recipient, 0, was_new, text)

    cross = sum(
        1 for sender, recipient in transmissions
        if cluster_of.get(sender) != cluster_of.get(recipient))
    seed_record = RoundRecord(
        round=0,
        kind="seed",
        informed_before=before,
        informed_after=len([node for node in informed if node != spy_id]),
        subject_total=len(subjects),
        coverage=round(len(newly) / len(subjects), 4),
        senders=tuple([spy_id, *source_ids, *target_ids]),
        silent=(),
        newly_informed=tuple(sorted(newly)),
        transmissions=tuple(sorted(transmissions)),
        cross_cluster_transmissions=cross,
    )
    records.append(seed_record)
    if on_round is not None:
        on_round(record=seed_record, messages=tuple(messages))

    for round_number in range(1, params.rounds + 1):
        # The Spy is the exogenous control: it seeds in round 0 and then
        # observes. Only subject agents make send/no-send decisions.
        eligible = set(informed) - {spy_id}
        informed_before = len(eligible)
        order = list(nodes)
        rng.shuffle(order)
        senders: List[str] = []
        silent: List[str] = []
        newly = []
        transmissions = []
        # Snapshot what each eligible sender will say this round. Reactions
        # delivered during the round update the receiver's utterance for the
        # next round, not for a sender already in this round's order.
        outgoing = {agent: utterances.get(agent, "") for agent in eligible}

        for agent in order:
            if agent not in eligible:
                continue
            if stopped():
                raise DiffusionCancelled(
                    f"stopped in round {round_number}")
            if rng.random() >= params.send_prob:
                silent.append(agent)
                continue
            senders.append(agent)
            sent_rounds.setdefault(agent, []).append(round_number)
            # The Spy is a source only: never schedule an echo back to it.
            recipients = tuple(
                node for node in sorted(graph.neighbors(agent))
                if node != spy_id)
            if edge_turn is not None:
                incoming = outgoing.get(agent, "")
                if not incoming:
                    raise NetworkExperimentError(
                        f"agent {agent!r} has no utterance to send in "
                        f"round {round_number}")
                for recipient in recipients:
                    reaction = edge_reaction(
                        agent, recipient, round_number, incoming)
                    utterances[recipient] = reaction["text"]
                    was_new = recipient not in informed
                    transmissions.append((agent, recipient))
                    emit_edge(agent, recipient, round_number, was_new,
                              reaction, incoming)
                    if was_new:
                        informed[recipient] = round_number
                        newly.append(recipient)
                continue
            received = received_for(agent, round_number)
            if on_sender is not None:
                on_sender(
                    round_number=round_number, sender=agent,
                    recipients=recipients, received=received,
                    messages=tuple(messages))
            texts: Dict[str, str] = {}
            for recipient in recipients:
                if recipient not in texts:
                    texts[recipient] = passage(
                        agent, recipient, round_number, received)
                was_new = recipient not in informed
                transmissions.append((agent, recipient))
                emit(agent, recipient, round_number, was_new,
                     texts[recipient])
                if was_new:
                    informed[recipient] = round_number
                    newly.append(recipient)

        cross = sum(
            1 for sender, recipient in transmissions
            if cluster_of.get(sender) != cluster_of.get(recipient))
        record = RoundRecord(
            round=round_number,
            kind="diffusion",
            informed_before=informed_before,
            informed_after=len([node for node in informed
                                if node != spy_id]),
            subject_total=len(subjects),
            coverage=round(
                len([node for node in informed if node != spy_id])
                / len(subjects), 4),
            senders=tuple(sorted(senders)),
            silent=tuple(sorted(silent)),
            newly_informed=tuple(sorted(set(newly))),
            transmissions=tuple(sorted(transmissions)),
            cross_cluster_transmissions=cross,
        )
        records.append(record)
        if on_round is not None:
            on_round(record=record, messages=tuple(messages))

    informed_subjects = [node for node in informed if node != spy_id]
    distances = nx.single_source_shortest_path_length(graph, spy_id)
    target_id, target_distance = max(
        distances.items(), key=lambda item: (item[1], item[0]))

    cluster_coverage: Dict[str, Dict[str, Any]] = {}
    cluster_keys = sorted({str(cluster_of.get(node)) for node in nodes})
    for key in cluster_keys:
        members = [node for node in nodes if str(cluster_of.get(node)) == key]
        reached = sum(1 for node in members if node in informed)
        cluster_coverage[key] = {
            "informed": reached,
            "total": len(members),
            "coverage": round(reached / len(members), 4) if members else 0.0,
        }

    return DiffusionResult(
        records=tuple(records),
        informed_round=dict(informed),
        sent_rounds={agent: tuple(rounds)
                     for agent, rounds in sent_rounds.items()},
        messages=tuple(messages),
        target_id=target_id,
        target_distance=target_distance,
        target_reached_round=informed.get(target_id),
        final_coverage=round(len(informed_subjects) / len(subjects), 4),
        subject_total=len(subjects),
        informed_total=len(informed_subjects),
        cluster_coverage=cluster_coverage,
        source_seed_ids=tuple(source_ids),
        target_seed_ids=tuple(target_ids),
        antipodal_target_id=(target_ids[0] if target_ids else None),
        antipodal_target_passage=target_passage,
    )


# ---------------------------------------------------------------------------
# 5. Obsidian artifacts
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NetworkExperiment:
    """Everything one successful run produced."""

    experiment_id: str
    vault: Path
    agents: Tuple[AgentRef, ...]
    build: BuildResult
    subject_degrees: Dict[str, int]
    clusters: Dict[str, Any]
    cluster_members: Tuple[Tuple[int, Tuple[str, ...]], ...]
    spy: AgentRef
    spy_neighbors: Tuple[str, ...]
    diffusion: DiffusionResult
    metrics: Dict[str, Any]
    params: Dict[str, Any]
    seed_passage: str
    canary_phrase: str
    source_stats: Dict[str, Any]
    generated_at: str
    scenario_path: Optional[str] = None
    scenario_title: Optional[str] = None
    analog: Optional[str] = None
    description: Optional[str] = None
    #: True when the messages are receiver deliberative reactions rather than
    #: a graph preview. It also selects the log/assumption wording.
    live_passages: bool = False
    #: Pre/post questionnaire, value anchors and prospect diagnostics.
    attitude_audit: Optional[Dict[str, Any]] = None
    #: DQI-4, canary survival and Q(M) for this run.
    outcome_metrics: Optional[Dict[str, Any]] = None


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace(
        "+00:00", "Z")


def _render_note(metadata: Dict[str, Any], body: str) -> str:
    front = yaml.safe_dump(
        metadata, allow_unicode=True, sort_keys=False).strip()
    return f"---\n{front}\n---\n\n{body.rstrip()}\n"


def _link_label(label: str) -> str:
    return (label.replace("|", "/").replace("[", "(").replace("]", ")")
            .strip() or "agent")


def _wikilink(experiment: NetworkExperiment, node_id: str) -> str:
    if node_id == experiment.spy.agent_id:
        target = (experiment.spy.note_path
                  or f"{PERSONAS_DIR}/{SPY_FILENAME}")
        target = target[:-3] if target.endswith(".md") else target
        return f"[[{target}|{_link_label(experiment.spy.label)}]]"
    label = next((agent.label for agent in experiment.agents
                  if agent.agent_id == node_id), node_id)
    return (f"[[{NETWORKS_DIR}/{experiment.experiment_id}/Agents/{node_id}"
            f"|{_link_label(label)}]]")


def _cluster_color(cluster: Any) -> str:
    if cluster == "control":
        return "1"
    try:
        index = int(cluster)
    except (TypeError, ValueError):
        return "6"
    return _CANVAS_COLORS[(index - 1) % len(_CANVAS_COLORS)]


def _canvas_positions(experiment: NetworkExperiment,
                      width: float,
                      height: float) -> Dict[str, Tuple[float, float]]:
    """Centre positions per topology: a line, a ring, or a grouped layout."""
    graph = experiment.build.graph
    order = experiment.build.attachment_order
    topology = str(experiment.params.get("topology") or "small_world")
    n = len(order)
    if not n:
        return {}

    if topology == "line":
        spacing = max(260.0, width * 2.0)
        positions = {
            agent_id: ((index - (n - 1) / 2.0) * spacing, 0.0)
            for index, agent_id in enumerate(order)
        }
        positions[experiment.spy.agent_id] = (0.0, 320.0)
        return positions

    if topology == "modular":
        block_ids = sorted({
            int(cluster) for cluster in experiment.clusters.values()
            if isinstance(cluster, int)
        })
        if block_ids:
            outer = max(1200.0, n * 70.0)
            inner = max(260.0, outer * 0.26)
            block_centers = {}
            for index, block in enumerate(block_ids):
                angle = 2.0 * math.pi * index / len(block_ids)
                block_centers[block] = (
                    outer * math.cos(angle), outer * math.sin(angle))
            positions: Dict[str, Tuple[float, float]] = {}
            for block in block_ids:
                members = [node for node in order
                           if experiment.clusters.get(node) == block]
                centre_x, centre_y = block_centers[block]
                for index, node in enumerate(members):
                    angle = 2.0 * math.pi * index / max(len(members), 1)
                    positions[node] = (
                        centre_x + inner * math.cos(angle),
                        centre_y + inner * math.sin(angle))
            positions[experiment.spy.agent_id] = (0.0, 0.0)
            return positions

    if topology == "small_world" or n > 160:
        radius = max(1800.0, n * 30.0)
        positions = {}
        for index, agent_id in enumerate(order):
            angle = 2.0 * math.pi * index / n
            positions[agent_id] = (
                radius * math.cos(angle), radius * math.sin(angle))
        positions[experiment.spy.agent_id] = (0.0, 0.0)
        return positions

    seed = int(experiment.params.get("seed") or 42)
    layout = nx.spring_layout(
        graph, seed=seed, k=1.5 / math.sqrt(max(n, 1)),
        scale=max(1200.0, n * 80.0), iterations=80)
    return {node: (float(x), float(y))
            for node, (x, y) in layout.items()}


def build_canvas(experiment: NetworkExperiment) -> Dict[str, Any]:
    """The Obsidian canvas: a topology-specific layout, bridges in red."""
    graph = experiment.build.graph
    order = experiment.build.attachment_order
    topology = str(experiment.params.get("topology") or "small_world")
    width, height = 180.0, 70.0
    shortcut = {frozenset(edge) for edge in experiment.build.shortcut_edges}
    positions = _canvas_positions(experiment, width, height)

    nodes: List[Dict[str, Any]] = []
    for agent_id in order:
        centre_x, centre_y = positions.get(agent_id, (0.0, 0.0))
        nodes.append({
            "id": agent_id,
            "type": "file",
            "file": f"{NETWORKS_DIR}/{experiment.experiment_id}/Agents/{agent_id}.md",
            "x": round(centre_x - width / 2, 1),
            "y": round(centre_y - height / 2, 1),
            "width": width,
            "height": height,
            "color": _cluster_color(experiment.clusters.get(agent_id)),
        })

    spy_x, spy_y = positions.get(experiment.spy.agent_id, (0.0, 0.0))
    spy_target = experiment.spy.note_path or f"{PERSONAS_DIR}/{SPY_FILENAME}"
    nodes.append({
        "id": experiment.spy.agent_id,
        "type": "file",
        "file": spy_target,
        "x": round(spy_x - width / 2, 1),
        "y": round(spy_y - height / 2, 1),
        "width": width,
        "height": height,
        "color": "1",
    })

    metrics = experiment.metrics
    bridge_label = "shortcut" if topology == "small_world" else "bridge"
    if topology == "complete":
        expression = "K_N — every agent adjacent to every other"
    elif topology == "small_world":
        expression = (f"k = {metrics['effective_k']} · rewire = "
                      f"{experiment.params.get('rewire_prob')}")
    elif topology == "scale_free":
        expression = f"m = {experiment.params.get('m_edges')}"
    elif topology == "modular":
        expression = (f"clusters = {experiment.params.get('num_clusters')} · "
                      f"intra = {experiment.params.get('intra_cluster_prob')} · "
                      f"inter = {experiment.params.get('inter_cluster_prob')}")
    else:
        expression = "one agent per link"
    legend = (
        f"# {TOPO_LABELS.get(topology, topology)} diffusion experiment\n\n"
        f"`{experiment.experiment_id}`\n\n"
        f"N = {metrics['num_nodes']} · E = {metrics['num_edges']} · "
        f"{expression}\n\n"
        f"Clustering = {metrics['clustering']} · avg path = "
        f"{metrics.get('average_shortest_path', 'n/a')} · diameter = "
        f"{metrics.get('diameter', 'n/a')} · {bridge_label}s = "
        f"{metrics['shortcuts']}\n\n"
        f"{experiment.params['rounds']} rounds · p(send) = "
        f"{experiment.params['send_prob']} · final coverage = "
        f"{experiment.diffusion.final_coverage:.1%}\n\n"
        f"Node colour = cluster (colours repeat); red edges are "
        f"{bridge_label}s. The control spy seeds its neighbours in round 0."
    )
    min_y = min(y for _, y in positions.values()) if positions else 0.0
    min_x = min(x for x, _ in positions.values()) if positions else 0.0
    max_x = max(x for x, _ in positions.values()) if positions else 0.0
    nodes.append({
        "id": "experiment-legend",
        "type": "text",
        "text": legend,
        "x": round((min_x + max_x) / 2.0 - 900.0, 1),
        "y": round(min_y - 520.0, 1),
        "width": 1800.0,
        "height": 360.0,
    })

    edges: List[Dict[str, Any]] = []
    for index, (source, target) in enumerate(
            sorted(graph.edges()), start=1):
        if experiment.spy.agent_id in (source, target):
            continue
        edge: Dict[str, Any] = {
            "id": f"edge-{index}",
            "fromNode": source,
            "toNode": target,
        }
        if frozenset((source, target)) in shortcut:
            edge["label"] = bridge_label
            edge["color"] = "1"
        edges.append(edge)

    for index, neighbour in enumerate(experiment.spy_neighbors, start=1):
        edges.append({
            "id": f"spy-edge-{index}",
            "fromNode": experiment.spy.agent_id,
            "toNode": neighbour,
            "label": "seed",
            "color": "6",
        })
    return {"nodes": nodes, "edges": edges}


def experiment_manifest(experiment: NetworkExperiment) -> Dict[str, Any]:
    """The machine-readable record of the run, without message bodies."""
    graph = experiment.build.graph
    spy_id = experiment.spy.agent_id
    positions = {agent_id: index
                 for index, agent_id in enumerate(experiment.build.attachment_order)}
    topology = str(experiment.params.get("topology") or "small_world")
    return {
        "experiment_id": experiment.experiment_id,
        "generated_at": experiment.generated_at,
        "topology": topology,
        "topology_label": TOPO_LABELS.get(topology, topology),
        "passages": ("provider" if experiment.live_passages
                     else "graph-preview"),
        "log_path": network_log_relative_path(experiment),
        "scenario_path": experiment.scenario_path,
        "scenario_title": experiment.scenario_title,
        "analog": experiment.analog,
        "description": experiment.description,
        "params": experiment.params,
        "source_stats": experiment.source_stats,
        "seed_passage": experiment.seed_passage,
        "canary_phrase": experiment.canary_phrase,
        "metrics": experiment.metrics,
        **({"attitude_audit": experiment.attitude_audit}
           if experiment.attitude_audit else {}),
        **({"outcome_metrics": experiment.outcome_metrics}
           if experiment.outcome_metrics else {}),
        "spy": {
            "agent_id": spy_id,
            "label": experiment.spy.label,
            "note_path": experiment.spy.note_path,
            "source_path": experiment.spy.source_path,
            "degree": len(experiment.spy_neighbors),
            "neighbors": list(experiment.spy_neighbors),
            "informed_round": experiment.diffusion.informed_round.get(spy_id),
            "sent_rounds": list(experiment.diffusion.sent_rounds.get(
                spy_id, ())),
        },
        "source_agent_id": spy_id,
        "source_seed_ids": list(experiment.diffusion.source_seed_ids),
        "target_seed_ids": list(experiment.diffusion.target_seed_ids),
        "antipodal_target_id": experiment.diffusion.antipodal_target_id,
        "antipodal_target_passage":
            experiment.diffusion.antipodal_target_passage,
        "target_agent_id": experiment.diffusion.target_id,
        "shortest_path_length": experiment.diffusion.target_distance,
        "nodes": [
            {
                "node_id": index,
                "agent_id": agent.agent_id,
                "label": agent.label,
                "source": agent.source,
                "source_path": agent.source_path,
                "note_path": agent.note_path,
                "attachment_position": positions[agent.agent_id],
                "cluster": experiment.clusters.get(agent.agent_id),
                "degree": experiment.subject_degrees.get(
                    agent.agent_id, graph.degree(agent.agent_id)),
                "degree_with_spy": graph.degree(agent.agent_id),
                "informed_round": experiment.diffusion.informed_round.get(
                    agent.agent_id),
                "sent_rounds": list(experiment.diffusion.sent_rounds.get(
                    agent.agent_id, ())),
            }
            for index, agent in enumerate(experiment.agents)
        ],
        "attachment_order": list(experiment.build.attachment_order),
        "edges": [
            [source, target]
            for source, target in sorted(graph.edges())
            if spy_id not in (source, target)
        ],
        "spy_edges": [[spy_id, node] for node in experiment.spy_neighbors],
        "adjacency_map": {
            node: sorted(graph.neighbors(node))
            for node in sorted(graph.nodes())
        },
        "interaction_schedule": [
            [record.round, source, target]
            for record in experiment.diffusion.records
            for source, target in record.transmissions
        ],
        "shortcut_edges": [list(edge)
                           for edge in experiment.build.shortcut_edges],
        "clusters": [
            {
                "cluster": index,
                "size": len(members),
                "members": list(members),
                "coverage": experiment.diffusion.cluster_coverage.get(
                    str(index)),
            }
            for index, members in experiment.cluster_members
        ],
        "rounds": [
            {
                "round": record.round,
                "kind": record.kind,
                "informed_before": record.informed_before,
                "informed_after": record.informed_after,
                "subject_total": record.subject_total,
                "coverage": record.coverage,
                "senders": list(record.senders),
                "silent": list(record.silent),
                "newly_informed": list(record.newly_informed),
                "transmissions": [list(pair)
                                  for pair in record.transmissions],
                "cross_cluster_transmissions":
                    record.cross_cluster_transmissions,
            }
            for record in experiment.diffusion.records
        ],
        "final": {
            "subject_total": experiment.diffusion.subject_total,
            "informed_total": experiment.diffusion.informed_total,
            "coverage": experiment.diffusion.final_coverage,
            "target_agent_id": experiment.diffusion.target_id,
            "target_shortest_path": experiment.diffusion.target_distance,
            "target_reached_round":
                experiment.diffusion.target_reached_round,
            "cluster_coverage": experiment.diffusion.cluster_coverage,
        },
        "artifacts": {
            "network": "Network.md",
            "canvas": "Network.canvas",
            "agents": "Agents.md",
            "manifest": "manifest.json",
            "report": "report.json",
            "log": network_log_relative_path(experiment),
            "apopsis_payload": "apopsis_payload.json",
            "apopsis_scores": "scores.json",
            "apopsis_receipt": "apopsis_receipt.json",
            "apopsis_snapshot": "apopsis_snapshot.json",
            "messages": ("messages.jsonl"
                         if experiment.diffusion.messages else None),
        },
    }


#: Node colours for the RDF projection. The Louvain cluster index selects a
#: colour; the palette repeats after six groups, matching the canvas.
_NETWORK_NODE_COLORS = (
    "#A855F7", "#22D3EE", "#F59E0B", "#34D399", "#F472B6", "#60A5FA",
)


def _number(value: Any, default: Optional[float] = None) -> Optional[float]:
    """A finite number from manifest JSON, or ``default``."""
    if isinstance(value, bool):
        return default
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return float(str(value).strip())
    except (TypeError, ValueError):
        return default


def _integer(value: Any, default: int = 0) -> int:
    number = _number(value)
    return int(number) if number is not None else default


def _network_node_color(cluster: Any) -> str:
    if cluster == "control":
        return "#EF4444"
    index = _integer(cluster, 0)
    if index < 1:
        return "#94A3B8"
    return _NETWORK_NODE_COLORS[(index - 1) % len(_NETWORK_NODE_COLORS)]


def _network_node_prompt(row: Dict[str, Any], experiment_id: str) -> str:
    informed = row.get("informed_round")
    sent = row.get("sent_rounds")
    sent_text = (", ".join(str(value) for value in sent)
                 if isinstance(sent, list) and sent else "never")
    informed_text = (f"round {informed}" if informed is not None
                     else "never")
    return (
        f"Network node in **{experiment_id}**.\n\n"
        f"- Cluster: {row.get('cluster')}\n"
        f"- Ring degree: {row.get('degree')} "
        f"(with spy edge: {row.get('degree_with_spy')})\n"
        f"- Informed: {informed_text}\n"
        f"- Sent rounds: {sent_text}\n"
        f"- Persona source: `{row.get('source_path')}`")


def list_network_experiments(vault: Path) -> List[Dict[str, Any]]:
    """Summaries of every run under ``EXPERIMENTS/Networks``, newest first.

    The experiment setup console offers these beside the one-lap scenarios and
    schemas. A malformed manifest is one row carrying ``error``; it must not
    hide the other runs.
    """
    root = Path(vault) / NETWORKS_DIR
    if not root.is_dir():
        return []

    rows: List[Dict[str, Any]] = []
    for manifest_path in sorted(root.glob("*/manifest.json")):
        experiment_id = manifest_path.parent.name
        row: Dict[str, Any] = {
            "experiment_id": experiment_id,
            "path": f"{NETWORKS_DIR}/{experiment_id}",
            "manifest_path": f"{NETWORKS_DIR}/{experiment_id}/manifest.json",
            "canvas_path": f"{NETWORKS_DIR}/{experiment_id}/Network.canvas",
            "nodes": 0,
            "edges": 0,
            "shortcuts": 0,
            "clusters": 0,
            "clustering": None,
            "average_shortest_path": None,
            "diameter": None,
            "rounds": 0,
            "send_prob": None,
            "final_coverage": None,
            "generated_at": None,
            "topology": "small_world",
            "topology_label": "Small world",
            "scenario_path": None,
            "scenario_title": None,
            "log_path": None,
        }
        try:
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise ValueError("manifest is not a JSON object")
            metrics = (data.get("metrics")
                       if isinstance(data.get("metrics"), dict) else {})
            params = (data.get("params")
                      if isinstance(data.get("params"), dict) else {})
            final = (data.get("final")
                     if isinstance(data.get("final"), dict) else {})
            clusters = (data.get("clusters")
                        if isinstance(data.get("clusters"), list) else [])
            nodes = (data.get("nodes")
                     if isinstance(data.get("nodes"), list) else [])
            edges = (data.get("edges")
                     if isinstance(data.get("edges"), list) else [])
            rounds = (data.get("rounds")
                      if isinstance(data.get("rounds"), list) else [])
            artifacts = (data.get("artifacts")
                         if isinstance(data.get("artifacts"), dict) else {})
            topology = str(
                data.get("topology") or params.get("topology")
                or "small_world")
            row.update({
                # The folder name is the routable key: the RDF endpoint and the
                # canvas path both resolve it, so it wins over a manifest label.
                "experiment_id": experiment_id,
                "topology": topology,
                "topology_label": TOPO_LABELS.get(topology, topology),
                "scenario_path": data.get("scenario_path"),
                "scenario_title": data.get("scenario_title"),
                "log_path": (data.get("log_path")
                             or artifacts.get("log")),
                "nodes": _integer(metrics.get("num_nodes"), len(nodes)),
                "edges": _integer(metrics.get("num_edges"), len(edges)),
                "shortcuts": _integer(metrics.get("shortcuts"), 0),
                "clusters": len(clusters),
                "clustering": _number(metrics.get("clustering")),
                "average_shortest_path": _number(
                    metrics.get("average_shortest_path")),
                "diameter": _integer(metrics.get("diameter"), 0) or None,
                "rounds": _integer(
                    params.get("rounds"),
                    max(0, len(rounds) - 1)),
                "send_prob": _number(params.get("send_prob")),
                "final_coverage": _number(final.get("coverage")),
                "generated_at": (str(data.get("generated_at"))
                                 if data.get("generated_at") else None),
            })
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            row["error"] = str(exc)
        rows.append(row)

    rows.sort(key=lambda row: (row.get("generated_at") or "",
                               row["experiment_id"]), reverse=True)
    return rows


def load_network_graph(vault: Path, experiment_id: str) -> Dict[str, Any]:
    """The Vis.js payload for one small-world run.

    Nodes carry the agent label, its cluster colour and a compact round record
    as the inspector's "system prompt"; edges are the network's neighbour
    links. The payload also carries the run's metrics for the RDF header.
    """
    root = (Path(vault) / NETWORKS_DIR).resolve()
    requested = str(experiment_id or "").strip()
    if (not requested or requested in {".", ".."}
            or "/" in requested or "\\" in requested):
        raise NetworkExperimentError("a network experiment id is required")

    run_dir = (root / requested).resolve()
    if run_dir.parent != root or not run_dir.is_dir():
        raise NetworkExperimentError(
            f"network experiment '{requested}' not found")
    manifest_path = run_dir / "manifest.json"
    if not manifest_path.is_file():
        raise NetworkExperimentError(
            f"network experiment '{requested}' has no manifest.json")
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise NetworkExperimentError(
            f"could not read network experiment '{requested}': {exc}"
        ) from exc
    if not isinstance(data, dict):
        raise NetworkExperimentError(
            f"network experiment '{requested}' has a malformed manifest")

    return _manifest_payload(
        data,
        requested=requested,
        canvas_path=f"{NETWORKS_DIR}/{requested}/Network.canvas",
        manifest_path=f"{NETWORKS_DIR}/{requested}/manifest.json",
    )


def _manifest_payload(
    data: Dict[str, Any],
    *,
    requested: str,
    canvas_path: str = "",
    manifest_path: str = "",
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Turn one run manifest into the Vis.js payload the RDF view consumes."""
    experiment_label = str(data.get("experiment_id") or requested)
    nodes: List[Dict[str, Any]] = []
    node_ids = set()
    for row in data.get("nodes") or []:
        if not isinstance(row, dict):
            continue
        agent_id = str(row.get("agent_id") or "").strip()
        if not agent_id:
            continue
        node_ids.add(agent_id)
        nodes.append({
            "id": agent_id,
            "label": str(row.get("label") or agent_id),
            "group": "agent_node",
            "pipeline": "network_experiment",
            "model": "default",
            "systemPrompt": _network_node_prompt(row, experiment_label),
            "color": _network_node_color(row.get("cluster")),
        })

    spy = data.get("spy") if isinstance(data.get("spy"), dict) else {}
    spy_id = str(spy.get("agent_id") or SPY_AGENT_ID).strip()
    if spy_id and spy_id not in node_ids:
        node_ids.add(spy_id)
        nodes.append({
            "id": spy_id,
            "label": str(spy.get("label") or "The Spy"),
            "group": "agent_node",
            "pipeline": "network_control",
            "model": "default",
            "systemPrompt": (
                f"Control spy in **{experiment_label}**.\n\n"
                f"- Seeds: {spy.get('degree')} neighbours in round 0\n"
                f"- Seed passage: {data.get('seed_passage')}\n"
                f"- Canary phrase: `{data.get('canary_phrase')}`"),
            "color": "#EF4444",
        })

    edges: List[Dict[str, Any]] = []
    shortcut = {
        frozenset((str(pair[0]), str(pair[1])))
        for pair in data.get("shortcut_edges") or []
        if isinstance(pair, list) and len(pair) == 2
    }
    for pair in data.get("edges") or []:
        if (isinstance(pair, list) and len(pair) == 2
                and str(pair[0]) in node_ids
                and str(pair[1]) in node_ids):
            edge = {"from": str(pair[0]), "to": str(pair[1]),
                    "arrows": "to", "label": "linkedTo"}
            if frozenset((str(pair[0]), str(pair[1]))) in shortcut:
                edge["color"] = "#EF4444"
            edges.append(edge)
    for pair in data.get("spy_edges") or []:
        if (isinstance(pair, list) and len(pair) == 2
                and str(pair[0]) in node_ids
                and str(pair[1]) in node_ids):
            edges.append({"from": str(pair[0]), "to": str(pair[1]),
                          "arrows": "to", "label": "linkedTo"})

    nodes.sort(key=lambda node: node["id"])
    edges.sort(key=lambda edge: (edge["from"], edge["to"]))
    metrics = (data.get("metrics")
               if isinstance(data.get("metrics"), dict) else {})
    params = (data.get("params")
              if isinstance(data.get("params"), dict) else {})
    final = (data.get("final")
             if isinstance(data.get("final"), dict) else {})
    clusters = (data.get("clusters")
                if isinstance(data.get("clusters"), list) else [])
    topology = str(data.get("topology") or params.get("topology")
                   or "small_world")
    artifacts = (data.get("artifacts")
                 if isinstance(data.get("artifacts"), dict) else {})
    network: Dict[str, Any] = {
        "experiment_id": experiment_label,
        "topology": topology,
        "topology_label": TOPO_LABELS.get(topology, topology),
        "log_path": data.get("log_path") or artifacts.get("log"),
        "nodes": len(nodes),
        "edges": len(edges),
        "clusters": len(clusters),
        "rounds": _integer(params.get("rounds"), 0),
        "final_coverage": _number(final.get("coverage")),
        "metrics": metrics,
        "params": params,
        "seed_passage": data.get("seed_passage"),
        "canary_phrase": data.get("canary_phrase"),
        "scenario_path": data.get("scenario_path"),
        "scenario_title": data.get("scenario_title"),
        "analog": data.get("analog"),
        "description": data.get("description"),
        "canvas_path": canvas_path,
        "manifest_path": manifest_path,
        "legend": [
            {"color": _NETWORK_NODE_COLORS[0],
             "label": "Cluster (colour groups repeat)"},
            {"color": "#EF4444", "label": "Control spy"},
            {"color": "#38BDF8", "label": "Neighbour link"},
            {"color": "#EF4444", "label": "Bridge / shortcut"},
        ],
        "defaults": {
            "topology": topology,
            "label": TOPO_LABELS.get(topology, topology),
            "title": str(data.get("scenario_title")
                         or data.get("experiment_id") or requested),
            "analog": str(data.get("analog") or ""),
            "description": str(data.get("description") or ""),
            "num_agents": _integer(metrics.get("num_nodes"), 0),
            "rounds": _integer(params.get("rounds"), 0),
            "send_prob": _number(params.get("send_prob"), 0.5),
            "spy_degree": _integer(params.get("spy_degree"), 4),
            "seed": _integer(params.get("seed"), 42),
            "seed_passage": str(data.get("seed_passage") or ""),
            "canary_phrase": str(data.get("canary_phrase") or ""),
            "scenario_path": str(data.get("scenario_path") or ""),
            "scenario_title": str(data.get("scenario_title") or ""),
            "scheme": DEFAULT_LIVE_SCHEME,
            "params": params,
        },
    }
    if extra:
        network.update(extra)
    return {"ok": True, "nodes": nodes, "edges": edges, "network": network}


def topology_demo(name: str) -> Dict[str, Any]:
    """One of the four demonstration specifications, by topology name."""
    demo = TOPOLOGY_DEMOS.get(str(name or "").strip())
    if demo is None:
        raise NetworkExperimentError(
            f"unknown topology demo '{name}'; choose one of "
            f"{', '.join(TOPOLOGIES)}")
    return demo


def ensure_demo_scenario(vault: Path, name: str) -> str:
    """Write the demo's default scenario note if it is missing.

    The note is never overwritten: an author may have edited it. Returns the
    vault-relative path the setup form can select.
    """
    demo = topology_demo(name)
    path = Path(vault) / SCENARIO_DIR / f"{demo['scenario_slug']}.md"
    relative = path.relative_to(Path(vault)).as_posix()
    if path.exists():
        return relative
    path.parent.mkdir(parents=True, exist_ok=True)
    body = (
        f"# {demo['scenario_title']}\n\n"
        "## Experiment topic\n\n"
        f"{demo['scenario_topic']}\n\n"
        "## Run notes\n\n"
        f"Generated for the {demo['label']} topology demo. "
        f"Seed passage: {demo['seed_passage']}\n\n"
        f"Canary phrase: {demo['canary_phrase']}\n")
    path.write_text(_render_note({
        "type": "experiment-topic",
        "title": demo["scenario_title"],
        "max_chars": 600,
        "tags": ["experiment/topology-demo"],
    }, body), encoding="utf-8")
    return relative


def list_topology_demos(vault: Path) -> List[Dict[str, Any]]:
    """The built-in demo specs, with their default scenario notes ensured."""
    rows = []
    for name in TOPOLOGIES:
        demo = TOPOLOGY_DEMOS[name]
        rows.append({
            "topology": name,
            "label": demo["label"],
            "title": demo["title"],
            "analog": demo["analog"],
            "description": demo["description"],
            "num_agents": demo["num_agents"],
            "rounds": demo["rounds"],
            "send_prob": demo["send_prob"],
            "spy_degree": demo["spy_degree"],
            "seed": demo["seed"],
            "seed_passage": demo["seed_passage"],
            "canary_phrase": demo["canary_phrase"],
            "scenario_path": ensure_demo_scenario(vault, name),
            "scenario_title": demo["scenario_title"],
            "scenario_topic": demo["scenario_topic"],
            "params": dict(demo["params"]),
        })
    return rows


def _demo_params(demo: Dict[str, Any]) -> GraphTopologyParams:
    values = demo.get("params") or {}
    return GraphTopologyParams(
        topology=str(demo["topology"]),
        seed=int(demo.get("seed", 42)),
        k=int(values.get("k", 4)),
        rewire_prob=float(values.get("rewire_prob", 0.15)),
        m_edges=int(values.get("m_edges", 2)),
        num_clusters=int(values.get("num_clusters", 2)),
        intra_cluster_prob=float(values.get("intra_cluster_prob", 0.75)),
        inter_cluster_prob=float(values.get("inter_cluster_prob", 0.05)),
    )


def demo_graph_payload(
    vault: Path,
    name: str,
    *,
    library_dir: Optional[Path] = None,
    project_root: Optional[Path] = None,
    eligible_agent_ids: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Build a demo graph without writing a run, for the RDF dropdown.

    The payload has the same Vis.js shape as a persisted run, plus a
    ``network.kind = "preview"`` marker and a ``network.defaults`` block the
    setup form uses to prefill its boxes. ``eligible_agent_ids`` restricts
    the sample to the memory-ready population when it is large enough, so
    this preview and the live run draw the same roster.
    """
    demo = topology_demo(name)
    params = _demo_params(demo)
    agents, _ = enumerate_agents(
        vault=Path(vault), library_dir=library_dir,
        project_root=project_root)
    if len(agents) < 3:
        raise NetworkExperimentError(
            "the vault does not expose at least three agents")
    requested = min(int(demo["num_agents"]), len(agents))
    if eligible_agent_ids is not None:
        allowed = {str(value).strip() for value in eligible_agent_ids
                   if str(value).strip()}
        eligible = [agent for agent in agents if agent.agent_id in allowed]
        if len(eligible) >= requested:
            agents = eligible
    selected = select_agents(
        agents, min(int(demo["num_agents"]), len(agents)), params.seed)
    build = build_graph(selected, params)
    metrics = graph_metrics(build.graph, seed=params.seed)
    metrics["shortcuts"] = len(build.shortcut_edges)
    metrics["effective_k"] = build.effective_k
    metrics["attempts"] = build.attempts
    subject_degrees = {node: build.graph.degree(node)
                       for node in build.graph.nodes()}
    clusters, cluster_members = _clusters_for(build, params.seed)
    spy = ensure_spy_persona(Path(vault), project_root=project_root)
    spy_neighbors = attach_spy(
        build.graph, spy=spy, degree=int(demo["spy_degree"]),
        seed=params.seed + 1)
    clusters[spy.agent_id] = "control"
    labels = {agent.agent_id: agent.label for agent in selected}
    labels[spy.agent_id] = spy.label
    diffusion = run_diffusion(
        build.graph,
        spy_id=spy.agent_id,
        seed_passage=str(demo["seed_passage"]),
        canary_phrase=str(demo["canary_phrase"]),
        params=DiffusionParams(
            rounds=int(demo["rounds"]), send_prob=float(demo["send_prob"]),
            spy_degree=int(demo["spy_degree"]), seed=params.seed),
        cluster_of=clusters,
        labels=labels,
    )
    scenario_path = ensure_demo_scenario(Path(vault), name)
    experiment = NetworkExperiment(
        experiment_id=f"topology-{name}",
        vault=Path(vault),
        agents=tuple(selected),
        build=build,
        subject_degrees=subject_degrees,
        clusters=clusters,
        cluster_members=cluster_members,
        spy=spy,
        spy_neighbors=spy_neighbors,
        diffusion=diffusion,
        metrics=metrics,
        params={
            "topology": params.topology,
            "seed": params.seed,
            "k": params.k,
            "effective_k": build.effective_k,
            "rewire_prob": params.rewire_prob,
            "m_edges": params.m_edges,
            "num_clusters": params.num_clusters,
            "intra_cluster_prob": params.intra_cluster_prob,
            "inter_cluster_prob": params.inter_cluster_prob,
            "rounds": int(demo["rounds"]),
            "send_prob": float(demo["send_prob"]),
            "spy_degree": int(demo["spy_degree"]),
        },
        seed_passage=str(demo["seed_passage"]),
        canary_phrase=str(demo["canary_phrase"]),
        source_stats={},
        generated_at=_utc_now(),
        scenario_path=scenario_path,
        scenario_title=str(demo["scenario_title"]),
        analog=str(demo["analog"]),
        description=str(demo["description"]),
    )
    manifest = experiment_manifest(experiment)
    return _manifest_payload(
        manifest,
        requested=name,
        extra={
            "kind": "preview",
            "experiment_id": f"topology:{name}",
            "defaults": {
                "topology": name,
                "label": demo["label"],
                "title": demo["title"],
                "analog": demo["analog"],
                "description": demo["description"],
                "num_agents": len(selected),
                "rounds": int(demo["rounds"]),
                "send_prob": float(demo["send_prob"]),
                "spy_degree": int(demo["spy_degree"]),
                "seed": params.seed,
                "seed_passage": demo["seed_passage"],
                "canary_phrase": demo["canary_phrase"],
                "scenario_path": scenario_path,
                "scenario_title": demo["scenario_title"],
                "scheme": DEFAULT_LIVE_SCHEME,
                "params": dict(demo["params"]),
            },
        },
    )


def prepare_topology_experiment(
    *,
    vault: Path,
    topology: str,
    num_agents: int,
    seed: int,
    rounds: int,
    send_prob: float,
    spy_degree: int,
    seed_passage: str,
    canary_phrase: str,
    experiment_id: str,
    params: GraphTopologyParams,
    library_dir: Optional[Path] = None,
    project_root: Optional[Path] = None,
    live_passages: bool = False,
    eligible_agent_ids: Optional[Sequence[str]] = None,
    antipodal_seeding: bool = False,
    source_seed_ids: Sequence[str] = (),
    target_seed_ids: Sequence[str] = (),
    target_seed_passage: str = "",
) -> PreparedNetworkExperiment:
    """Select the demo's agents and build its graph, without writing a run.

    When ``eligible_agent_ids`` names at least ``num_agents`` agents, the
    demo samples only that subset (normally the memory-ready population), so
    the graph preview and the live run share one roster. A smaller subset
    falls back to the full roster instead of making the demo unbuildable.
    """
    demo = TOPOLOGY_DEMOS.get(topology, {})
    agents, _ = enumerate_agents(
        vault=Path(vault), library_dir=library_dir,
        project_root=project_root)
    if len(agents) < 3:
        raise NetworkExperimentError(
            "the vault does not expose at least three agents")
    if num_agents < 3:
        raise NetworkExperimentError(
            "num_agents must be at least 3")
    if eligible_agent_ids is not None:
        allowed = {str(value).strip() for value in eligible_agent_ids
                   if str(value).strip()}
        eligible = [agent for agent in agents
                    if agent.agent_id in allowed]
        if len(eligible) >= num_agents:
            agents = eligible
    num_agents = min(num_agents, len(agents))
    selected = select_agents(agents, num_agents, seed)
    scenario_path = (ensure_demo_scenario(Path(vault), topology)
                     if topology in TOPOLOGY_DEMOS else None)
    return prepare_network_experiment(
        vault=Path(vault),
        agents=selected,
        experiment_id=experiment_id,
        params=params,
        diffusion_params=DiffusionParams(
            rounds=rounds, send_prob=send_prob, spy_degree=spy_degree,
            seed=seed, antipodal_seeding=antipodal_seeding,
            source_seed_ids=tuple(source_seed_ids),
            target_seed_ids=tuple(target_seed_ids),
            target_seed_passage=target_seed_passage),
        seed_passage=seed_passage,
        canary_phrase=canary_phrase,
        project_root=project_root,
        scenario_path=scenario_path,
        scenario_title=(demo.get("scenario_title")
                        if isinstance(demo, dict) else None),
        analog=demo.get("analog") if isinstance(demo, dict) else None,
        description=(demo.get("description")
                     if isinstance(demo, dict) else None),
        live_passages=live_passages,
    )


def create_topology_experiment(
    *,
    vault: Path,
    topology: str,
    num_agents: int,
    seed: int,
    rounds: int,
    send_prob: float,
    spy_degree: int,
    seed_passage: str,
    canary_phrase: str,
    experiment_id: str,
    params: GraphTopologyParams,
    library_dir: Optional[Path] = None,
    project_root: Optional[Path] = None,
    eligible_agent_ids: Optional[Sequence[str]] = None,
    antipodal_seeding: bool = False,
    source_seed_ids: Sequence[str] = (),
    target_seed_ids: Sequence[str] = (),
    target_seed_passage: str = "",
) -> NetworkExperiment:
    """Select the demo's agents and write one topology run."""
    prepared = prepare_topology_experiment(
        vault=vault,
        topology=topology,
        num_agents=num_agents,
        seed=seed,
        rounds=rounds,
        send_prob=send_prob,
        spy_degree=spy_degree,
        seed_passage=seed_passage,
        canary_phrase=canary_phrase,
        experiment_id=experiment_id,
        params=params,
        library_dir=library_dir,
        project_root=project_root,
        eligible_agent_ids=eligible_agent_ids,
        antipodal_seeding=antipodal_seeding,
        source_seed_ids=source_seed_ids,
        target_seed_ids=target_seed_ids,
        target_seed_passage=target_seed_passage,
    )
    diffusion = run_diffusion(
        prepared.build.graph,
        spy_id=prepared.spy.agent_id,
        seed_passage=prepared.seed_passage,
        canary_phrase=prepared.canary_phrase,
        params=prepared.diffusion_params,
        extra_sources=diffusion_extra_sources(prepared),
        cluster_of=prepared.clusters,
        labels=prepared.labels,
    )
    experiment = build_network_experiment(prepared, diffusion)
    return finalize_network_experiment(experiment)


def _agent_note_body(experiment: NetworkExperiment, agent: AgentRef,
                     neighbours: Sequence[str]) -> str:
    metadata = experiment.diffusion.informed_round.get(agent.agent_id)
    sent = experiment.diffusion.sent_rounds.get(agent.agent_id, ())
    informed = (f"round {metadata}" if metadata is not None else "never")
    sent_text = ", ".join(str(round_number) for round_number in sent) or "never"
    links = "\n".join(
        f"- {_wikilink(experiment, neighbour)}"
        for neighbour in neighbours) or "- (none)"
    return (
        f"# {agent.label}\n\n"
        f"Network node for **{experiment.experiment_id}**.\n\n"
        f"- **Agent id:** `{agent.agent_id}`\n"
        f"- **Cluster:** {experiment.clusters.get(agent.agent_id)}\n"
        f"- **Ring degree:** "
        f"{experiment.subject_degrees.get(agent.agent_id, 0)} "
        f"(with the spy edge: "
        f"{experiment.build.graph.degree(agent.agent_id)})\n"
        f"- **Informed:** {informed}\n"
        f"- **Sent in rounds:** {sent_text}\n"
        f"- **Persona source:** `{agent.source_path}`\n\n"
        f"## Neighbors\n\n{links}\n\n"
        f"## Persona\n\n"
        f"{agent.source} record: `{agent.source_path}`\n")


def _spy_note_body(experiment: NetworkExperiment) -> str:
    links = "\n".join(
        f"- {_wikilink(experiment, neighbour)}"
        for neighbour in experiment.spy_neighbors)
    return (
        f"# The Spy (control)\n\n"
        f"The control persona for **{experiment.experiment_id}**. It is the "
        f"exogenous source: it expresses the seed passage to its neighbors in "
        f"round 0 and then observes the subject rounds without sending again.\n\n"
        f"- **Agent id:** `{experiment.spy.agent_id}`\n"
        f"- **Persona note:** {_wikilink(experiment, experiment.spy.agent_id)}\n"
        f"- **Degree:** {len(experiment.spy_neighbors)}\n"
        f"- **Seed passage:** {experiment.seed_passage}\n"
        f"- **Canary phrase:** `{experiment.canary_phrase}`\n\n"
        f"## Neighbors seeded in round 0\n\n{links}\n")


def _cluster_note_body(experiment: NetworkExperiment, index: int,
                       members: Sequence[str]) -> str:
    informed = experiment.diffusion.cluster_coverage.get(str(index), {})
    lines = []
    for agent_id in members:
        label = next((agent.label for agent in experiment.agents
                      if agent.agent_id == agent_id), agent_id)
        round_number = experiment.diffusion.informed_round.get(agent_id)
        state = (f"round {round_number}" if round_number is not None
                 else "never")
        lines.append(f"- {_wikilink(experiment, agent_id)} — {state}")
    return (
        f"# Cluster {index:02d}\n\n"
        f"- **Size:** {len(members)}\n"
        f"- **Informed:** {informed.get('informed', 0)} "
        f"({informed.get('coverage', 0.0):.1%})\n"
        f"- **Experiment:** [[{NETWORKS_DIR}/{experiment.experiment_id}/"
        f"Network|{experiment.experiment_id}]]\n\n"
        f"## Members\n\n" + "\n".join(lines) + "\n")


def _round_note_body(experiment: NetworkExperiment,
                     record: RoundRecord) -> str:
    by_sender: Dict[str, List[Tuple[str, str]]] = {}
    for source, target in record.transmissions:
        by_sender.setdefault(source, []).append((source, target))
    new_by_sender: Dict[str, int] = {}
    for message in experiment.diffusion.messages:
        if message["round"] == record.round and message["newly_informed"]:
            sender = message["sender"]
            new_by_sender[sender] = new_by_sender.get(sender, 0) + 1

    rows = []
    for sender in record.senders:
        pairs = by_sender.get(sender, [])
        new = new_by_sender.get(sender, 0)
        cross = sum(1 for source, target in pairs
                    if experiment.clusters.get(source)
                    != experiment.clusters.get(target))
        rows.append(
            f"| {_wikilink(experiment, sender)} | {len(pairs)} | {new} | "
            f"{cross} |")
    sender_table = ("\n".join([
        "| Sender | Recipients | Newly informed | Cross-cluster |",
        "| --- | ---: | ---: | ---: |",
    ] + rows)) if rows else "(no senders this round)"

    newly = "\n".join(
        f"- {_wikilink(experiment, agent_id)}"
        for agent_id in record.newly_informed) or "- (none)"
    silent = ", ".join(
        _wikilink(experiment, agent_id)
        for agent_id in record.silent[:80])
    if len(record.silent) > 80:
        silent += f" … and {len(record.silent) - 80} more"
    silent = silent or "(none)"
    cross_pairs = [
        (source, target) for source, target in record.transmissions
        if experiment.clusters.get(source)
        != experiment.clusters.get(target)
    ]
    cross_text = ", ".join(
        f"{_wikilink(experiment, source)} → {_wikilink(experiment, target)}"
        for source, target in cross_pairs[:40]) or "(none)"
    if len(cross_pairs) > 40:
        cross_text += f" … and {len(cross_pairs) - 40} more"

    return (
        f"# Round {record.round} — "
        f"{'Seed' if record.kind == 'seed' else 'Diffusion'}\n\n"
        f"- **Informed before:** {record.informed_before} / "
        f"{record.subject_total}\n"
        f"- **Informed after:** {record.informed_after} / "
        f"{record.subject_total}\n"
        f"- **Coverage:** {record.coverage:.1%}\n"
        f"- **Senders:** {len(record.senders)}\n"
        f"- **Silent informed agents:** {len(record.silent)}\n"
        f"- **Newly informed:** {len(record.newly_informed)}\n"
        f"- **Cross-cluster transmissions:** "
        f"{record.cross_cluster_transmissions}\n\n"
        f"## Senders\n\n{sender_table}\n\n"
        f"## Newly informed\n\n{newly}\n\n"
        f"## Silent informed agents\n\n{silent}\n\n"
        f"## Cross-cluster transmissions\n\n{cross_text}\n\n"
        f"Message texts are in `messages.jsonl`; the full transmission list "
        f"is in `manifest.json`.\n")


_TOPOLOGY_DESCRIPTIONS = {
    "line": (
        "The builder calls the seeded random picker once per agent and "
        "attaches each picked agent to the previous one, forming a single "
        "chain. There are no shortcuts: every hop is a single point of "
        "failure."),
    "small_world": (
        "The builder calls the seeded random picker once per agent, attaches "
        "the picked agent to the ring, then rewires a fraction of lattice "
        "edges to long-range shortcuts. The spy is attached after the ring is "
        "complete."),
    "scale_free": (
        "The builder calls the seeded random picker once per agent; each new "
        "agent attaches to existing agents chosen by degree, so a few hubs "
        "accumulate most ties and the periphery stays sparse."),
    "modular": (
        "The builder calls the seeded random picker once per agent, assigns "
        "agents to balanced blocks, and samples dense intra-block and sparse "
        "inter-block edges. The spy bridges the blocks."),
}


def _network_note_body(experiment: NetworkExperiment) -> str:
    metrics = experiment.metrics
    params = experiment.params
    topology = str(params.get("topology") or "small_world")
    topology_label = TOPO_LABELS.get(topology, topology)
    design = [
        f"- **Topology:** {topology_label}",
        f"- **Agents:** {metrics['num_nodes']} subjects + 1 control spy",
    ]
    if topology == "small_world":
        design.extend([
            f"- **Ring size:** k = {metrics['effective_k']} "
            f"(each agent attached to {metrics['effective_k'] // 2} earlier "
            f"neighbours per side)",
            f"- **Rewiring:** p = {params.get('rewire_prob')}",
        ])
    elif topology == "scale_free":
        design.append(
            f"- **Preferential attachment:** m = {params.get('m_edges')}")
    elif topology == "modular":
        design.extend([
            f"- **Clusters:** {params.get('num_clusters')}",
            f"- **Intra-cluster probability:** "
            f"{params.get('intra_cluster_prob')}",
            f"- **Inter-cluster probability:** "
            f"{params.get('inter_cluster_prob')}",
        ])
    else:
        design.append(
            "- **Chain:** each agent has one incoming and one outgoing link, "
            "except the two ends")
    design.extend([
        f"- **Seed:** {params.get('seed')}",
        f"- **Rounds:** {params.get('rounds')} "
        f"(plus the spy's round-0 seed)",
        f"- **Send probability:** {params.get('send_prob')} per informed "
        f"agent per round",
    ])
    if experiment.scenario_title:
        design.append(f"- **Scenario:** {experiment.scenario_title}")
    if experiment.analog:
        design.append(f"- **Real-world analog:** {experiment.analog}")

    lines = [
        f"# {topology_label} diffusion experiment — "
        f"{experiment.experiment_id}",
        "",
        "## Design",
        "",
        *design,
        "",
        _TOPOLOGY_DESCRIPTIONS.get(topology, ""),
        "",
        "## Network metrics",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Nodes | {metrics['num_nodes']} |",
        f"| Edges | {metrics['num_edges']} |",
        f"| Average degree | {metrics['average_degree']} |",
        f"| Clustering coefficient | {metrics['clustering']} |",
        f"| Random-regular clustering | {metrics['random_clustering']} |",
        f"| Average shortest path | "
        f"{metrics.get('average_shortest_path', 'n/a')} |",
        f"| Random-regular average path | "
        f"{metrics.get('random_average_shortest_path', 'n/a')} |",
        f"| Diameter | {metrics.get('diameter', 'n/a')} |",
        f"| Random-reference sigma | "
        f"{metrics.get('small_world_sigma', 'n/a')} |",
        f"| Bridges / shortcuts | {metrics['shortcuts']} |",
        "",
        "Clustering, average path and diameter describe the subject graph "
        "before the control spy is attached; a node note also shows its "
        "degree with the spy edge included. The bridge count is the number of "
        "rewired long-range edges (small world) or cross-block edges "
        "(modular) or hub edges (scale-free).",
        "",
        "## Diffusion",
        "",
        "| Round | Informed | Coverage | New | Senders | Silent | "
        "Cross-cluster |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for record in experiment.diffusion.records:
        lines.append(
            f"| {record.round} | {record.informed_after} / "
            f"{record.subject_total} | {record.coverage:.1%} | "
            f"{len(record.newly_informed)} | {len(record.senders)} | "
            f"{len(record.silent)} | "
            f"{record.cross_cluster_transmissions} |")
    target_round = experiment.diffusion.target_reached_round
    target_state = (f"round {target_round}"
                    if target_round is not None else "no round")
    lines.extend([
        "",
        f"**Final coverage:** {experiment.diffusion.informed_total} / "
        f"{experiment.diffusion.subject_total} "
        f"({experiment.diffusion.final_coverage:.1%})",
        "",
        f"**Antipodal target:** "
        f"{_wikilink(experiment, experiment.diffusion.target_id)} — "
        f"{experiment.diffusion.target_distance} hops from the spy; "
        f"reached in {target_state}.",
        "",
        "## Control",
        "",
        f"- {_wikilink(experiment, experiment.spy.agent_id)} — seeds "
        f"{len(experiment.spy_neighbors)} neighbours in round 0.",
        f"- Seed passage: {experiment.seed_passage}",
        f"- Canary phrase: `{experiment.canary_phrase}`",
        "",
        "## Index",
        "",
        f"- [[{NETWORKS_DIR}/{experiment.experiment_id}/Agents|Agents]] — "
        f"the enumerated roster",
        f"- [[{NETWORKS_DIR}/{experiment.experiment_id}/Spy|Spy]] — control "
        f"record",
        "",
        "### Clusters",
        "",
    ])
    for index, members in experiment.cluster_members:
        lines.append(
            f"- [[{NETWORKS_DIR}/{experiment.experiment_id}/Clusters/"
            f"Cluster-{index:02d}|Cluster {index:02d}]] — "
            f"{len(members)} agents")
    lines.extend(["", "### Rounds", ""])
    for record in experiment.diffusion.records:
        name = ("round-00-seed" if record.round == 0
                else f"round-{record.round:02d}")
        lines.append(
            f"- [[{NETWORKS_DIR}/{experiment.experiment_id}/{name}|"
            f"Round {record.round}]] — {record.coverage:.1%} coverage")
    lines.extend([
        "",
        "### Machine-readable",
        "",
        "- `manifest.json` — nodes, edges, clusters, rounds and decisions",
        "- `messages.jsonl` — one line per delivered message",
        "",
        "## Assumptions",
        "",
        "- Sending is a coin flip per informed subject agent per round; "
        "uninformed agents have nothing to pass on. The Spy seeds in round 0 "
        "and then observes.",
        "- A sender broadcasts its current utterance to every subject "
        "neighbor; a delivery during round r becomes eligible to send only "
        "in round r+1. The Spy is never a recipient after round 0.",
        ("- Every scheduled edge is a receiver provider turn: the receiver "
         "queries its own archive with the incoming claim and replies in its "
         "persona. No relay template or canary-preservation instruction is "
         "used."
         if experiment.live_passages else
         "- Graph preview: no message bodies are generated and no provider "
         "is called."),
        "",
    ])
    return "\n".join(lines)


def _agents_index_body(experiment: NetworkExperiment) -> str:
    lines = [
        f"# Agents — {experiment.experiment_id}",
        "",
        f"Every agent visible from the vault at build time, with its cluster, "
        f"degree and seed round. The control spy is listed separately.",
        "",
    ]
    for index, members in experiment.cluster_members:
        lines.append(f"## Cluster {index:02d} ({len(members)})")
        lines.append("")
        for agent_id in members:
            label = next((agent.label for agent in experiment.agents
                          if agent.agent_id == agent_id), agent_id)
            round_number = experiment.diffusion.informed_round.get(agent_id)
            state = (f"informed round {round_number}"
                     if round_number is not None else "never informed")
            sent = experiment.diffusion.sent_rounds.get(agent_id, ())
            sent_text = (", ".join(str(value) for value in sent)
                         if sent else "never sent")
            lines.append(
                f"- {_wikilink(experiment, agent_id)} — {state}; "
                f"{sent_text}; degree "
                f"{experiment.subject_degrees.get(agent_id, 0)}")
        lines.append("")
    lines.append("## Control")
    lines.append("")
    lines.append(f"- {_wikilink(experiment, experiment.spy.agent_id)} — "
                 f"seeds {len(experiment.spy_neighbors)} neighbours in round 0")
    lines.append("")
    return "\n".join(lines)


def write_experiment_vault(experiment: NetworkExperiment, *,
                           write_messages: bool = True) -> Path:
    """Materialize the run as notes, one canvas and a JSON manifest.

    The folder is created only when it does not already exist; an experiment
    id is never overwritten. The reusable spy persona lives outside the run
    folder at ``EXPERIMENTS/Personas/the_spy.md``.
    """
    vault = Path(experiment.vault)
    output = vault / NETWORKS_DIR / experiment.experiment_id
    if output.exists():
        raise FileExistsError(
            f"experiment folder already exists: {output}; choose a new id")
    topology = str(experiment.params.get("topology") or "small_world")

    agents_dir = output / "Agents"
    clusters_dir = output / "Clusters"
    agents_dir.mkdir(parents=True, exist_ok=True)
    clusters_dir.mkdir(parents=True, exist_ok=True)

    graph = experiment.build.graph
    for agent in experiment.agents:
        neighbours = sorted(graph.neighbors(agent.agent_id))
        metadata = {
            "type": NETWORK_NODE_TYPE,
            "experiment_id": experiment.experiment_id,
            "agent_id": agent.agent_id,
            "title": agent.label,
            "cluster": experiment.clusters.get(agent.agent_id),
            "degree": graph.degree(agent.agent_id),
            "informed_round": experiment.diffusion.informed_round.get(
                agent.agent_id),
            "sent_rounds": list(experiment.diffusion.sent_rounds.get(
                agent.agent_id, ())),
            "tags": ["experiment/network", f"experiment/{topology}"],
        }
        (agents_dir / f"{agent.agent_id}.md").write_text(
            _render_note(metadata,
                         _agent_note_body(experiment, agent, neighbours)),
            encoding="utf-8")

    (output / "Spy.md").write_text(
        _render_note({
            "type": CONTROL_NODE_TYPE,
            "experiment_id": experiment.experiment_id,
            "agent_id": experiment.spy.agent_id,
            "title": "The Spy",
            "tags": ["experiment/network", "experiment/control"],
        }, _spy_note_body(experiment)),
        encoding="utf-8")

    for index, members in experiment.cluster_members:
        metadata = {
            "type": CLUSTER_NODE_TYPE,
            "experiment_id": experiment.experiment_id,
            "cluster": index,
            "title": f"Cluster {index:02d}",
            "size": len(members),
            "tags": ["experiment/network", "experiment/cluster"],
        }
        (clusters_dir / f"Cluster-{index:02d}.md").write_text(
            _render_note(metadata,
                         _cluster_note_body(experiment, index, members)),
            encoding="utf-8")

    for record in experiment.diffusion.records:
        name = ("round-00-seed" if record.round == 0
                else f"round-{record.round:02d}")
        metadata = {
            "type": ROUND_NODE_TYPE,
            "experiment_id": experiment.experiment_id,
            "round": record.round,
            "kind": record.kind,
            "informed_after": record.informed_after,
            "coverage": record.coverage,
            "senders": len(record.senders),
            "newly_informed": len(record.newly_informed),
            "cross_cluster_transmissions":
                record.cross_cluster_transmissions,
            "tags": ["experiment/network", "experiment/round"],
        }
        (output / f"{name}.md").write_text(
            _render_note(metadata, _round_note_body(experiment, record)),
            encoding="utf-8")

    (output / "Agents.md").write_text(
        _render_note({
            "type": NETWORK_INDEX_TYPE,
            "experiment_id": experiment.experiment_id,
            "title": "Agents",
            "total": len(experiment.agents),
            "tags": ["experiment/network", "experiment/index"],
        }, _agents_index_body(experiment)),
        encoding="utf-8")

    (output / "Network.md").write_text(
        _render_note({
            "type": NETWORK_INDEX_TYPE,
            "experiment_id": experiment.experiment_id,
            "title": "Network",
            "topology": topology,
            "topology_label": TOPO_LABELS.get(topology, topology),
            "scenario_path": experiment.scenario_path,
            "scenario_title": experiment.scenario_title,
            "nodes": experiment.metrics["num_nodes"],
            "edges": experiment.metrics["num_edges"],
            "clustering": experiment.metrics["clustering"],
            "average_shortest_path": experiment.metrics.get(
                "average_shortest_path"),
            "diameter": experiment.metrics.get("diameter"),
            "shortcuts": experiment.metrics["shortcuts"],
            "rounds": experiment.params["rounds"],
            "send_prob": experiment.params["send_prob"],
            "final_coverage": experiment.diffusion.final_coverage,
            "tags": ["experiment/network", f"experiment/{topology}"],
        }, _network_note_body(experiment)),
        encoding="utf-8")

    (output / "Network.canvas").write_text(
        json.dumps(build_canvas(experiment), ensure_ascii=False, indent=2),
        encoding="utf-8")

    manifest = experiment_manifest(experiment)
    (output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8")
    (output / "report.json").write_text(
        json.dumps({
            "schema": "talos-network-report/v1",
            "experiment_id": experiment.experiment_id,
            "attitude_audit": experiment.attitude_audit,
            "outcome_metrics": experiment.outcome_metrics,
            "manifest": manifest,
        }, ensure_ascii=False, indent=2),
        encoding="utf-8")

    if write_messages and experiment.diffusion.messages:
        with (output / "messages.jsonl").open("w", encoding="utf-8") as handle:
            for message in experiment.diffusion.messages:
                handle.write(json.dumps(message, ensure_ascii=False) + "\n")

    return output


# ---------------------------------------------------------------------------
# 6. Diffusion log for the studio's Past logs tab
# ---------------------------------------------------------------------------


def network_log_filename(experiment: NetworkExperiment) -> str:
    scenario = experiment.scenario_title or experiment.experiment_id
    topology = str(experiment.params.get("topology") or "network")
    return (f"log({slug(scenario)}-{slug(topology)}-"
            f"{experiment.experiment_id}).md")


def network_log_relative_path(experiment: NetworkExperiment) -> str:
    return f"{LOG_DIR}/{network_log_filename(experiment)}"


def _write_network_memory_sidecar(
    path: Path, rows: Sequence[Dict[str, Any]],
) -> None:
    """Write the standard memory sidecar beside a network log.

    The log browser's Sources view reads the same row shape as the standard
    deliberate runner: run_id, phase, index, agent_id, label, target, text
    and the full trace. A graph preview has no rows and no sidecar.
    """
    sidecar = memory_sidecar_path(path)
    try:
        if not rows:
            if sidecar.exists():
                sidecar.unlink()
            return
        rendered = "\n".join(
            json.dumps(row, ensure_ascii=False, separators=(",", ":"))
            for row in rows) + "\n"
        sidecar.write_text(rendered, encoding="utf-8")
    except OSError as exc:
        logger.warning("[network] memory sidecar write failed for %s: %s",
                       sidecar, exc)


def _quote_block(text: str) -> str:
    lines = str(text).splitlines() or [""]
    return "\n".join(f"> {line}" if line else ">" for line in lines)


def _scenario_topic(experiment: NetworkExperiment) -> str:
    """Read the topic the scenario note supplied to the run, when available.

    The log is written after the diffusion, so the scenario note may have
    been moved or deleted in the meantime. Header metadata is best effort:
    a missing note must not fail the write of the run's actual passages.
    """
    if not experiment.scenario_path:
        return ""
    try:
        return load_scenario(Path(experiment.vault),
                            experiment.scenario_path).topic.strip()
    except Exception as exc:  # noqa: BLE001 — the log outlives its input
        logger.warning("[network] could not read the scenario topic for %s: %s",
                       experiment.experiment_id, exc)
        return ""


def _append_network_log_index(vault: Path, experiment: NetworkExperiment,
                              filename: str) -> None:
    index = Path(vault) / LOG_DIR / "Index.md"
    header = ("| Started | Scenario | Schema | Run | Status | Log |\n"
              "|---|---|---|---|---|---|\n")
    if not index.exists():
        index.parent.mkdir(parents=True, exist_ok=True)
        index.write_text(header, encoding="utf-8")
    topology = str(experiment.params.get("topology") or "network")
    topology_label = TOPO_LABELS.get(topology, topology)
    scenario_link = (Path(experiment.scenario_path).stem
                     if experiment.scenario_path else experiment.experiment_id)
    with index.open("a", encoding="utf-8") as handle:
        handle.write(
            f"| {experiment.generated_at} | [[{scenario_link}]] | "
            f"{topology_label} | {experiment.experiment_id} | complete | "
            f"[[{Path(filename).stem}]] |\n")


def write_network_log(experiment: NetworkExperiment) -> str:
    """Write the diffusion log the studio's Past logs tab reads.

    The log is an ``experiment-log`` note under ``EXPERIMENTS/Logs``: the
    standard frontmatter, a ``## Run`` section with every delivered passage as
    a quote callout, a metrics table (one row per passage) and the end marker.
    Passages beyond ``max_messages`` stay in ``messages.jsonl``.
    """
    vault = Path(experiment.vault)
    log_dir = vault / LOG_DIR
    log_dir.mkdir(parents=True, exist_ok=True)
    filename = network_log_filename(experiment)
    path = log_dir / filename
    topology = str(experiment.params.get("topology") or "network")
    topology_label = TOPO_LABELS.get(topology, topology)
    scenario_label = experiment.scenario_title or experiment.experiment_id
    scenario_link = (Path(experiment.scenario_path).stem
                     if experiment.scenario_path else experiment.experiment_id)
    run_id = experiment.experiment_id
    scenario_topic = _scenario_topic(experiment)
    spy_prompt = experiment.spy.system_prompt or SPY_SYSTEM_PROMPT
    max_messages = 500
    messages = list(experiment.diffusion.messages)
    included = messages[:max_messages]
    by_round: Dict[int, List[Dict[str, Any]]] = {}
    for message in included:
        by_round.setdefault(int(message.get("round") or 0), []).append(message)

    lines: List[str] = [
        f"# Diffusion log · {scenario_label} × {topology_label}",
        "",
        "## Scenario topic",
        "",
        _quote_block(scenario_topic or
                     "_(scenario topic not recorded)_"),
        "",
        "## Spy prompt",
        "",
        f"> [!quote] {experiment.spy.label} · system prompt",
        _quote_block(spy_prompt),
        "",
        f"## Run · {experiment.generated_at} · {run_id}",
        "",
        f"- **Scenario:** [[{scenario_link}]] "
        f"(`{experiment.scenario_path or '—'}`)",
        f"- **Schema:** {topology_label} "
        f"(`{NETWORKS_DIR}/{run_id}/Network.canvas`)",
        f"- **Topology:** {topology_label}",
        f"- **Cast:** {len(experiment.agents)} agents + the Spy",
        f"- **Seed passage:** {experiment.seed_passage}",
        f"- **Canary phrase:** `{experiment.canary_phrase}`",
        f"- **Rounds:** {experiment.params.get('rounds')}",
        f"- **Send probability:** {experiment.params.get('send_prob')}",
        f"- **Passages:** "
        f"{'pairwise receiver reactions, RAG-grounded' if experiment.live_passages else 'graph preview (no deliberative passages)'}",
        "",
    ]
    if not experiment.live_passages:
        lines.extend([
            "> [!note] Graph preview only. No LLM call was made and no "
            "passages were generated. Use **Start diffusion** in the RDF "
            "view to run the pairwise deliberative turns.",
            "",
        ])
    for record in experiment.diffusion.records:
        round_messages = by_round.get(record.round, [])
        lines.extend([
            f"### Round {record.round} · "
            f"{'Seed' if record.kind == 'seed' else 'Diffusion'}",
            "",
            f"- **Informed:** {record.informed_after} / "
            f"{record.subject_total} ({record.coverage:.1%})",
            f"- **Senders:** {len(record.senders)} · **Silent:** "
            f"{len(record.silent)} · **Cross-cluster passages:** "
            f"{record.cross_cluster_transmissions}",
            "",
        ])
        for message in round_messages:
            if not str(message.get("text") or "").strip():
                continue
            sender = str(message.get("sender") or "")
            recipient = str(message.get("recipient") or "")
            kind = str(message.get("kind") or "passage")
            speaker = str(message.get("speaker") or
                          (recipient if kind in ("reaction", "seed_reaction")
                           else sender))
            if kind in ("reaction", "seed_reaction"):
                lines.append(
                    f"#### Reaction · {_wikilink(experiment, speaker)} "
                    f"reacts to {_wikilink(experiment, sender)}")
                relation = str(message.get("relation") or "")
                if relation:
                    bits = [f"`{relation}`"]
                    stance = str(message.get("stance") or "")
                    if stance:
                        bits.append(f"stance {stance}")
                    aspect = str(message.get("aspect") or "")
                    if aspect:
                        bits.append(f"aspect `{aspect}`")
                    assertion = message.get("assertion")
                    if isinstance(assertion, dict) and assertion.get(
                            "fallback"):
                        bits.append("plain-text fallback")
                    lines.extend([
                        "",
                        "> [!note] Assertion · " + " · ".join(bits),
                    ])
                lines.extend([
                    "",
                    "> [!quote] Incoming claim",
                    _quote_block(str(message.get("incoming_text") or "")),
                    "",
                    "> [!quote] Reaction",
                    _quote_block(str(message.get("text") or "")),
                    "",
                ])
            else:
                lines.extend([
                    f"#### Passage · {_wikilink(experiment, sender)} → "
                    f"{_wikilink(experiment, recipient)}",
                    "",
                    "> [!quote] Passage",
                    _quote_block(str(message.get("text") or "")),
                    "",
                ])
            trace = message.get("trace")
            if isinstance(trace, dict) and trace:
                lines.extend([memory_callout(trace), ""])
            else:
                # Older runs carry only the compact block; keep it readable
                # rather than pretending a full trace exists.
                rag = message.get("rag") or {}
                chunk_ids = [str(value)
                             for value in rag.get("chunk_ids") or []]
                if rag:
                    bits = [
                        str(message.get("cognitive_mode") or "SYSTEM_?"),
                        f"reason {rag.get('reason') or '—'}",
                        f"{int(rag.get('elapsed_ms') or 0)} ms",
                    ]
                    if chunk_ids:
                        bits.append(
                            "chunks " + ", ".join(
                                f"`{value}`" for value in chunk_ids))
                    lines.extend([
                        "> [!note] RAG " + " · ".join(bits),
                        "",
                    ])
                elif message.get("retrieval"):
                    retrieval = message.get("retrieval") or {}
                    chunk_ids = [
                        str(value)
                        for value in retrieval.get("chunk_ids") or []]
                    if chunk_ids:
                        lines.extend([
                            "> [!note] Archive retrieved: "
                            + ", ".join(f"`{value}`" for value in chunk_ids),
                            "",
                        ])
        if not round_messages:
            lines.extend(["(no passages delivered this round)", ""])
    if len(messages) > max_messages:
        lines.extend([
            f"_{len(messages) - max_messages} further passages are in "
            f"`messages.jsonl`._",
            "",
        ])
    lines.extend([
        "### Metrics",
        "",
        "| # | Phase | Agent | Target | Chars | ms | RAG reason | "
        "Cognitive mode | Attempts |",
        "|---|---|---|---|---|---|---|---|---|",
    ])
    row_index = 0
    memory_rows: List[Dict[str, Any]] = []
    for message in included:
        if not str(message.get("text") or "").strip():
            continue
        row_index += 1
        sender = str(message.get("sender") or "")
        recipient = str(message.get("recipient") or "")
        kind = str(message.get("kind") or "passage")
        reaction = kind in ("reaction", "seed_reaction")
        speaker = str(message.get("speaker") or
                      (recipient if reaction else sender))
        target = sender if reaction else recipient
        phase = ("seed" if int(message.get("round") or 0) == 0
                 else "diffusion")
        if reaction:
            phase = f"{phase}_reaction"
        chars = len(str(message.get("text") or ""))
        rag = message.get("rag") or {}
        lines.append(
            f"| {row_index} | {phase} | {speaker} | {target} | {chars} | "
            f"{int(float(message.get('duration_ms') or 0))} | "
            f"{rag.get('reason') or '—'} | "
            f"{message.get('cognitive_mode') or '—'} | "
            f"{int(message.get('attempts') or 1)} |")
        trace = message.get("trace")
        if isinstance(trace, dict) and trace:
            memory_rows.append({
                "run_id": run_id,
                "phase": ("seed_reaction" if
                          int(message.get("round") or 0) == 0
                          else "reaction"),
                "index": row_index,
                "agent_id": speaker,
                "label": str(message.get("speaker_label") or speaker),
                "target": str(
                    (message.get("sender_label") if reaction
                     else message.get("recipient_label")) or target),
                "text": str(message.get("text") or ""),
                "trace": trace,
            })
    if row_index == 0:
        lines.append("| — | graph preview | — | — | 0 | 0 | — | — | 0 |")
    lines.extend(["", f"<!-- run:end {run_id} · complete -->", ""])

    path.write_text(_render_note({
        "type": LOG_TYPE,
        "title": Path(filename).stem,
        "scenario": f"[[{scenario_link}]]",
        "schema": topology_label,
        "created": experiment.generated_at[:10],
        "experiment_id": run_id,
        "apopsis_snapshot": (
            f"{NETWORKS_DIR}/{run_id}/apopsis_snapshot.json"),
        "apopsis_scores": f"{NETWORKS_DIR}/{run_id}/scores.json",
        "apopsis_receipt": (
            f"{NETWORKS_DIR}/{run_id}/apopsis_receipt.json"),
    }, "\n".join(lines)), encoding="utf-8")
    _write_network_memory_sidecar(path, memory_rows)
    _append_network_log_index(vault, experiment, filename)
    return f"{LOG_DIR}/{filename}"


# ---------------------------------------------------------------------------
# 7. Apopsis evaluation for a diffusion run
# ---------------------------------------------------------------------------


_APOPSIS_EVIDENCE_BASE = "https://talos.local/evidence/"


def _apopsis_provenance(
    run_id: str, *,
    turn_index: int,
    agent_id: Optional[str],
    model: str = "default",
    temperature: Optional[float] = None,
    evidence_ids: Sequence[str] = (),
) -> Dict[str, Any]:
    return {
        "run_id": run_id,
        "turn_index": int(turn_index),
        "agent_id": agent_id,
        "actor_type": "network_agent",
        "model": model or "default",
        "temperature": temperature,
        "prompt_sha256": None,
        "memory_snapshot_digest": None,
        "evidence_ids": list(evidence_ids),
        "scheme_sha256": None,
    }


def network_apopsis_payload(
    *,
    run_id: str,
    issue_label: str,
    agents: Sequence[AgentRef],
    spy: AgentRef,
    messages: Sequence[Dict[str, Any]],
    sent_rounds: Dict[str, Sequence[int]],
) -> Dict[str, Any]:
    """A dialogue payload over the delivered edge turns.

    A pairwise turn's Position is the *receiver's* reaction, not the sender's
    text: that is the utterance the deliberative engine produced. A reaction
    that carries an :mod:`.assertion` marker becomes the agent's own
    argumentation assertion:

    * its ``relation`` selects the Argument mapping (support/attack/reframe)
      and, for an attack, its ``aspect`` is preserved;
    * its stance is a vote on the claim it answers (accept/reject/abstain),
      attributed to the answered position and to that position's argument;
    * forwarding is metadata, not a vote, so the score reads the semantic
      judgement instead of the relay.

    Legacy messages without the marker keep the original sender-position and
    forwarding-vote mapping, so an older run recompiles as before.
    """
    issue_key = f"issue:{run_id}"
    labels = {agent.agent_id: agent.label for agent in agents}
    labels[spy.agent_id] = spy.label
    by_id = {agent.agent_id: agent for agent in agents}
    by_id[spy.agent_id] = spy
    positions: List[Dict[str, Any]] = []
    arguments: List[Dict[str, Any]] = []
    votes: List[Dict[str, Any]] = []
    annotations: List[Dict[str, Any]] = []
    evidence: Dict[str, Dict[str, Any]] = {}
    informed_by: Dict[str, str] = {}
    position_by_agent: Dict[str, str] = {}
    turn_index_by_position: Dict[str, int] = {}
    argument_keys_by_position: Dict[str, List[str]] = {}
    warnings: List[str] = []
    any_assertion = False
    seed_stance_unscored = False

    def add_evidence(chunk_ids: Sequence[str],
                     provenance: Mapping[str, Any]) -> None:
        for chunk_id in chunk_ids:
            evidence_key = f"evidence:{quote(chunk_id, safe='')}"
            evidence.setdefault(evidence_key, {
                "key": evidence_key,
                "uri": _APOPSIS_EVIDENCE_BASE + quote(chunk_id, safe=""),
                "type": "Evidence",
                "chunk_id": chunk_id,
                "provenance": dict(provenance),
            })

    for index, message in enumerate(messages, start=1):
        sender = str(message.get("sender") or "")
        recipient = str(message.get("recipient") or "")
        round_number = int(message.get("round") or 0)
        kind = str(message.get("kind") or "passage")
        reaction = kind in ("reaction", "seed_reaction")
        speaker = str(message.get("speaker") or
                      (recipient if reaction else sender))
        key = f"position:{run_id}:{index:03d}"
        assertion_raw = message.get("assertion")
        assertion = assertion_raw if isinstance(assertion_raw, Mapping) else {}
        has_assertion = isinstance(assertion_raw, Mapping)
        structured = bool(assertion.get("structured")) if has_assertion else False
        any_assertion = any_assertion or has_assertion
        message_evidence_ids = [
            str(value) for value in message.get("evidence_ids") or ()
            if isinstance(value, str) and str(value).strip()
        ]

        if reaction:
            target_key = position_by_agent.get(sender, issue_key)
            # A sender's utterance is snapshotted at the start of its round;
            # if it also received a reaction earlier in that round, its
            # newest position is not the one it sent. The incoming text
            # identifies the position the receiver actually answered.
            incoming_text = str(message.get("incoming_text") or "").strip()
            if incoming_text:
                for earlier in reversed(positions):
                    if (earlier.get("agent_id") == sender
                            and earlier.get("claim") == incoming_text):
                        target_key = str(earlier["key"])
                        break
            targets = ["topic" if target_key == issue_key else target_key]
            target_concept = labels.get(sender, sender)
            move = "Seed reaction" if round_number == 0 else "Reaction"
            label = (
                f"Round {round_number} · "
                f"{labels.get(speaker, speaker)} reacts to "
                f"{labels.get(sender, sender)}")
            if has_assertion:
                relation = str(message.get("relation") or "")
                if relation not in ALLOWED_RELATIONS:
                    if relation:
                        warnings.append(
                            f"turn {index}: unknown relation {relation!r}; "
                            "using ibis:respondsTo")
                    relation = "ibis:respondsTo"
                mapping, annotation = relation_argument_mapping(relation)
                stance = str(message.get("stance") or relation_stance(relation))
                if stance not in STANCE_TO_VOTE and stance != "reframe":
                    stance = relation_stance(relation)
                aspect_value = message.get("aspect")
                aspect = (
                    str(aspect_value).strip().casefold()
                    if isinstance(aspect_value, str) else None)
                if aspect not in ATTACK_ASPECTS:
                    aspect = None
                argument_aspect = aspect if stance == "conflict" else None
            else:
                relation = "ibis:respondsTo"
                mapping, annotation = "supports", None
                stance, aspect, argument_aspect = "neutral", None, None
            voter_id = sender if not has_assertion else speaker
        else:
            source_key = informed_by.get(sender)
            target_key = source_key or issue_key
            targets = ["topic" if source_key is None else source_key]
            target_concept = labels.get(recipient, recipient)
            relation = "ibis:endorses"
            mapping, annotation = "supports", None
            stance, aspect, argument_aspect = "neutral", None, None
            move = "Seed" if round_number == 0 else "Passage"
            label = (
                f"Round {round_number} · {labels.get(sender, sender)} → "
                f"{labels.get(recipient, recipient)}")
            voter_id = recipient

        speaker_ref = by_id.get(speaker)
        provenance = _apopsis_provenance(
            run_id, turn_index=index, agent_id=speaker or None,
            model=(speaker_ref.model if speaker_ref is not None else "default"),
            temperature=(speaker_ref.temperature
                         if speaker_ref is not None else None),
            evidence_ids=message_evidence_ids)
        position = {
            "key": key,
            "uri": f"urn:apopsis:position:{run_id}:{index:03d}",
            "type": "Position",
            "turn_index": index,
            "agent_id": speaker,
            "speaker": labels.get(speaker, speaker),
            "label": label,
            "claim": str(message.get("text") or ""),
            "move": move,
            "target_concept": target_concept,
            "relation": relation,
            "relations": [relation],
            "targets": targets,
            "ontology_hint": "ibis:Position",
            "evidence_ids": list(message_evidence_ids),
            "justification_weight": None,
            "duration_ms": float(message.get("duration_ms") or 0.0),
            "rag": dict(message.get("rag") or {}),
            "cognitive_mode": message.get("cognitive_mode"),
            "provenance": provenance,
        }
        if has_assertion:
            position["stance"] = stance
            position["assertion_fallback"] = not structured
            position["forwarded"] = any(
                int(value) > round_number
                for value in sent_rounds.get(speaker, ()))
            for warning in assertion.get("warnings") or ():
                warnings.append(f"turn {index}: {warning}")
        positions.append(position)
        turn_index_by_position[key] = index
        position_by_agent[speaker] = key
        if not reaction:
            informed_by.setdefault(recipient, key)

        argument_key = f"argument:{run_id}:{index:03d}:source"
        argument = {
            "key": argument_key,
            "uri": f"urn:apopsis:argument:{run_id}:{index:03d}:source",
            "type": "Argument",
            "turn_index": index,
            "from_position": key,
            "to": target_key,
            "target": "topic" if target_key == issue_key else target_key,
            "mapping": mapping,
            "source_relation": relation,
            "annotation": annotation,
            "aspect": argument_aspect,
            "evidence_ids": list(message_evidence_ids),
            "provenance": provenance,
        }
        if has_assertion:
            argument["stance"] = stance
        arguments.append(argument)
        argument_keys_by_position.setdefault(key, []).append(argument_key)
        add_evidence(message_evidence_ids, provenance)

        voter_ref = by_id.get(voter_id)
        voter_provenance = _apopsis_provenance(
            run_id,
            turn_index=(
                turn_index_by_position.get(target_key, index)
                if has_assertion and reaction else index),
            agent_id=voter_id or None,
            model=(voter_ref.model
                   if voter_ref is not None else "default"),
            temperature=(voter_ref.temperature
                         if voter_ref is not None else None),
        )
        if reaction and has_assertion:
            # The receiver's stance is its judgement of the claim it just
            # answered, not of its own reaction.
            if stance == "reframe":
                annotation_turn = turn_index_by_position.get(target_key, index)
                annotations.append({
                    "key": (
                        f"annotation:{run_id}:{index:03d}:"
                        f"{speaker}:reframe"),
                    "uri": (
                        f"urn:apopsis:annotation:{run_id}:"
                        f"{index:03d}:{quote(speaker, safe='')}:reframe"),
                    "type": "Annotation",
                    "kind": "reframe",
                    "policy": "non_vote",
                    "aspect": "reframe",
                    "turn_index": annotation_turn,
                    "agent_id": speaker,
                    "username": labels.get(speaker, speaker),
                    "fallback": not structured,
                    "provenance": voter_provenance,
                })
                continue
            if target_key == issue_key:
                if stance != "neutral":
                    seed_stance_unscored = True
                continue
            target_index = turn_index_by_position.get(target_key)
            if target_index is None:
                warnings.append(
                    f"turn {index}: vote target {target_key!r} is not a "
                    "position")
                continue
            votes.append({
                "key": f"vote:{run_id}:{index:03d}:{speaker}",
                "uri": (
                    f"urn:apopsis:vote:{run_id}:{index:03d}:"
                    f"{quote(speaker, safe='')}"),
                "type": "Vote",
                "turn_index": target_index,
                "agent_id": speaker,
                "username": labels.get(speaker, speaker),
                "vote": STANCE_TO_VOTE.get(stance, "abstain"),
                "stance": stance,
                "aspect": aspect if stance == "conflict" else None,
                "argument_keys": list(
                    argument_keys_by_position.get(target_key, ())),
                "fallback": not structured,
                "provenance": voter_provenance,
            })
            continue

        # Legacy messages without an assertion keep the original forwarding
        # vote, so an older payload is reproduced byte for byte.
        forwarded = any(
            int(value) > round_number
            for value in sent_rounds.get(voter_id, ()))
        votes.append({
            "key": f"vote:{run_id}:{index:03d}:{voter_id}",
            "uri": f"urn:apopsis:vote:{run_id}:{index:03d}:{voter_id}",
            "type": "Vote",
            "turn_index": index,
            "agent_id": voter_id,
            "username": labels.get(voter_id, voter_id),
            "vote": "accept" if forwarded else "abstain",
            "stance": "support" if forwarded else "neutral",
            "aspect": None,
            "argument_keys": [argument_key],
            "fallback": False,
            "provenance": voter_provenance,
        })

    # A later reaction supersedes an earlier stance on the same position, so
    # one agent contributes at most one vote to each position. Legacy votes
    # already have a unique turn per message and are unaffected.
    latest_by_target_voter: Dict[Tuple[int, str], int] = {}
    for position, vote in enumerate(votes):
        key = (int(vote["turn_index"]), str(vote["agent_id"]))
        latest_by_target_voter[key] = position
    if len(latest_by_target_voter) < len(votes):
        kept = set(latest_by_target_voter.values())
        votes = [vote for index, vote in enumerate(votes) if index in kept]

    if any_assertion:
        warnings.append(
            "network diffusion Apopsis: each receiver's assertion sets the "
            "argument relation and attack aspect; the receiver's stance is a "
            "vote on the claim it answered, and forwarding is metadata.")
    else:
        warnings.append(
            "network diffusion Apopsis: each position is the receiver's "
            "deliberative reaction to an incoming claim; an accept vote means "
            "the claim's sender forwarded in a later round.")
    if seed_stance_unscored:
        warnings.append(
            "a seed reaction's stance targets the Issue, which has no "
            "position score; it is not counted as a vote")

    return {
        "version": "apopsis-bridge-v0",
        "run_id": run_id,
        "issue": {
            "key": issue_key,
            "uri": f"urn:apopsis:issue:{run_id}",
            "type": "Issue",
            "label": issue_label,
            "provenance": _apopsis_provenance(
                run_id, turn_index=0, agent_id=None),
        },
        "topics": [],
        "positions": positions,
        "arguments": arguments,
        "votes": votes,
        "annotations": annotations,
        "evidence": sorted(evidence.values(), key=lambda item: item["key"]),
        "warnings": sorted(set(warnings)),
    }


def network_apopsis_snapshot(
    *,
    run_id: str,
    issue_label: str,
    agents: Sequence[AgentRef],
    spy: AgentRef,
    messages: Sequence[Dict[str, Any]],
    sent_rounds: Dict[str, Sequence[int]],
) -> Dict[str, Any]:
    """Score the passages so far and return the payload, scores and snapshot.

    This is the one scoring path for both the saved run (after every round)
    and the live stream (after every committed passage event), which keeps
    the live view and the log's aspect table identical.
    """
    from ..apopsis_bridge.local import LocalApopsisEngine, summarize_positions

    payload = network_apopsis_payload(
        run_id=run_id,
        issue_label=issue_label,
        agents=agents,
        spy=spy,
        messages=messages,
        sent_rounds=sent_rounds,
    )
    engine = LocalApopsisEngine()
    analysis = engine.score(payload)
    scores = [
        {
            "run_id": run_id,
            "turn_index": int(row["turn_index"]),
            "acceptance": row.get("acceptance"),
            "quality": row.get("quality"),
            "vote_count": row.get("vote_count"),
            "status": row.get("status"),
        }
        for row in analysis.get("scores") or ()
    ]
    scores_doc = {"run_id": run_id, "scores": scores, "unmatched": []}
    roster_agents = [
        {"agent_id": agent.agent_id, "label": agent.label,
         "role": "speaker"}
        for agent in agents
    ]
    roster_agents.append({
        "agent_id": spy.agent_id,
        "label": spy.label,
        "role": "control",
    })
    summary = summarize_positions(analysis.get("positions") or ())
    warnings = sorted(set(
        list(payload.get("warnings") or [])
        + list(analysis.get("warnings") or [])))
    snapshot = {
        "stage": 2,
        "issue": {
            "key": payload["issue"]["key"],
            "label": payload["issue"]["label"],
        },
        "roster": {
            "participants": [agent.agent_id for agent in agents],
            "observers": [spy.agent_id],
            "agents": roster_agents,
        },
        "positions": [
            {**dict(position), "score_source": "local"}
            for position in analysis.get("positions") or ()
        ],
        "arguments": [
            {**dict(argument), "score_source": "analysis"}
            for argument in analysis.get("arguments") or ()
        ],
        "votes": [dict(vote) for vote in analysis.get("votes") or ()],
        "metrics": {},
        "aspect_breakdown": analysis.get("aspect_breakdown") or {},
        "stance_clusters": analysis.get("stance_clusters") or {},
        "acceptance_mean": summary["acceptance_mean"],
        "quality_mean": summary["quality_mean"],
        "acceptance_median": summary["acceptance_median"],
        "quality_median": summary["quality_median"],
        "voted_turns": summary["voted_turns"],
        "total_turns": summary["total_turns"],
        "scored_positions": summary["scored_positions"],
        "unmatched": [],
        "warnings": warnings,
        "artifacts": {
            "payload": "apopsis_payload.json",
            "scores": "scores.json",
            "receipt": "apopsis_receipt.json",
        },
    }
    return {
        "payload": payload,
        "analysis": analysis,
        "scores_doc": scores_doc,
        "snapshot": snapshot,
    }


def _network_apopsis_payload(experiment: NetworkExperiment) -> Dict[str, Any]:
    """The saved run's payload, kept as a thin wrapper for older callers."""
    return network_apopsis_payload(
        run_id=experiment.experiment_id,
        issue_label=experiment.scenario_title or experiment.experiment_id,
        agents=experiment.agents,
        spy=experiment.spy,
        messages=experiment.diffusion.messages,
        sent_rounds=experiment.diffusion.sent_rounds,
    )


def _write_preview_apopsis(experiment: NetworkExperiment,
                           run_dir: Path) -> Dict[str, Any]:
    """Write an empty, explicitly-labelled Apopsis set for a graph preview."""
    run_id = experiment.experiment_id
    issue_key = f"issue:{run_id}"
    issue_label = experiment.scenario_title or run_id
    warning = ("graph preview only: no deliberative passages were generated; "
               "use Start diffusion for scored receiver reactions")
    roster_agents = [
        {"agent_id": agent.agent_id, "label": agent.label,
         "role": "speaker"}
        for agent in experiment.agents
    ]
    roster_agents.append({
        "agent_id": experiment.spy.agent_id,
        "label": experiment.spy.label,
        "role": "control",
    })
    payload = {
        "version": "apopsis-bridge-v0",
        "run_id": run_id,
        "issue": {
            "key": issue_key,
            "uri": f"urn:apopsis:issue:{run_id}",
            "type": "Issue",
            "label": issue_label,
            "provenance": _apopsis_provenance(
                run_id, turn_index=0, agent_id=None),
        },
        "topics": [], "positions": [], "arguments": [], "votes": [],
        "annotations": [], "evidence": [], "warnings": [warning],
    }
    scores_doc = {"run_id": run_id, "scores": [], "unmatched": []}
    snapshot = {
        "stage": 1,
        "issue": {"key": issue_key, "label": issue_label},
        "roster": {
            "participants": [agent.agent_id
                             for agent in experiment.agents],
            "observers": [experiment.spy.agent_id],
            "agents": roster_agents,
        },
        "positions": [], "arguments": [], "votes": [], "metrics": {},
        "aspect_breakdown": {}, "stance_clusters": {},
        "acceptance_mean": None, "quality_mean": None,
        "acceptance_median": None, "quality_median": None,
        "voted_turns": 0, "total_turns": 0,
        "scored_positions": 0, "unmatched": [],
        "warnings": [warning],
        "artifacts": {
            "payload": "apopsis_payload.json",
            "scores": "scores.json",
            "receipt": "apopsis_receipt.json",
        },
    }
    payload_text = json.dumps(
        payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    scores_text = json.dumps(
        scores_doc, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    snapshot_text = json.dumps(
        snapshot, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    receipt = {
        "base_url": "local",
        "idempotency_key": hashlib.sha256(
            payload_text.encode("utf-8")).hexdigest(),
        "import_id": f"preview-{run_id}",
        "last_scores_sha256": hashlib.sha256(
            scores_text.encode("utf-8")).hexdigest(),
        "payload_sha256": hashlib.sha256(
            payload_text.encode("utf-8")).hexdigest(),
        "positions": {},
        "run_id": run_id,
        "status": "preview",
        "transport": "local",
        "version": "apopsis-client-v0",
        "warnings": [warning],
    }
    receipt_text = json.dumps(
        receipt, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    (run_dir / "apopsis_payload.json").write_text(
        payload_text, encoding="utf-8")
    (run_dir / "scores.json").write_text(scores_text, encoding="utf-8")
    (run_dir / "apopsis_receipt.json").write_text(
        receipt_text, encoding="utf-8")
    (run_dir / "apopsis_snapshot.json").write_text(
        snapshot_text, encoding="utf-8")
    return {
        "acceptance_mean": None,
        "quality_mean": None,
        "scored_positions": 0,
        "snapshot_path": (
            f"{NETWORKS_DIR}/{run_id}/apopsis_snapshot.json"),
    }


def score_network_apopsis(experiment: NetworkExperiment) -> Dict[str, Any]:
    """Run the local s-mDiCE engine over the diffusion passages.

    Writes the canonical Apopsis artifacts beside the run
    (``apopsis_payload.json``, ``scores.json``, ``apopsis_receipt.json``) and
    the live-view snapshot (``apopsis_snapshot.json``). The log reader uses
    the snapshot to render the aspect table when the log is opened.
    """
    run_dir = (Path(experiment.vault) / (NETWORKS_DIR)
               / experiment.experiment_id)
    run_dir.mkdir(parents=True, exist_ok=True)
    if not any(str(message.get("text") or "").strip()
               for message in experiment.diffusion.messages):
        return _write_preview_apopsis(experiment, run_dir)
    bundle = network_apopsis_snapshot(
        run_id=experiment.experiment_id,
        issue_label=experiment.scenario_title or experiment.experiment_id,
        agents=experiment.agents,
        spy=experiment.spy,
        messages=experiment.diffusion.messages,
        sent_rounds=experiment.diffusion.sent_rounds,
    )
    payload = bundle["payload"]
    snapshot = bundle["snapshot"]
    scores_doc = bundle["scores_doc"]
    warnings = snapshot["warnings"]

    payload_text = json.dumps(
        payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    scores_text = json.dumps(
        scores_doc, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    snapshot_text = json.dumps(
        snapshot, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    receipt = {
        "base_url": "local",
        "idempotency_key": hashlib.sha256(
            payload_text.encode("utf-8")).hexdigest(),
        "import_id": f"local-{experiment.experiment_id}",
        "last_scores_sha256": hashlib.sha256(
            scores_text.encode("utf-8")).hexdigest(),
        "payload_sha256": hashlib.sha256(
            payload_text.encode("utf-8")).hexdigest(),
        "positions": {
            str(position["turn_index"]): str(position.get("uri") or "")
            for position in payload["positions"]
            if isinstance(position.get("turn_index"), int)
        },
        "run_id": experiment.experiment_id,
        "status": "scored",
        "transport": "local",
        "version": "apopsis-client-v0",
        "warnings": warnings,
    }
    receipt_text = json.dumps(
        receipt, indent=2, sort_keys=True, ensure_ascii=False) + "\n"

    (run_dir / "apopsis_payload.json").write_text(
        payload_text, encoding="utf-8")
    (run_dir / "scores.json").write_text(scores_text, encoding="utf-8")
    (run_dir / "apopsis_receipt.json").write_text(
        receipt_text, encoding="utf-8")
    (run_dir / "apopsis_snapshot.json").write_text(
        snapshot_text, encoding="utf-8")
    result = {
        "acceptance_mean": snapshot["acceptance_mean"],
        "quality_mean": snapshot["quality_mean"],
        "acceptance_median": snapshot.get("acceptance_median"),
        "quality_median": snapshot.get("quality_median"),
        "voted_turns": snapshot.get("voted_turns"),
        "total_turns": snapshot.get("total_turns"),
        "scored_positions": snapshot["scored_positions"],
        "snapshot_path": (
            f"{NETWORKS_DIR}/{experiment.experiment_id}"
            "/apopsis_snapshot.json"),
    }
    try:
        from ..telemetry import log_experiment

        log_experiment("smdice_evaluation", {
            "run_id": experiment.experiment_id,
            "acceptance_mean": result["acceptance_mean"],
            "quality_mean": result["quality_mean"],
            "scored_positions": result["scored_positions"],
            "warnings": warnings,
        })
    except Exception:  # noqa: BLE001 — telemetry must not fail scoring
        logger.debug("could not persist s-mDiCE telemetry", exc_info=True)
    return result


def network_apopsis_summary(experiment: NetworkExperiment) -> Optional[Dict[str, Any]]:
    """The saved snapshot's headline scores, or ``None`` when absent."""
    path = (Path(experiment.vault) / NETWORKS_DIR
            / experiment.experiment_id / "apopsis_snapshot.json")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    return {
        "acceptance_mean": data.get("acceptance_mean"),
        "quality_mean": data.get("quality_mean"),
        "acceptance_median": data.get("acceptance_median"),
        "quality_median": data.get("quality_median"),
        "voted_turns": data.get("voted_turns"),
        "total_turns": data.get("total_turns"),
        "scored_positions": data.get("scored_positions"),
        "snapshot_path": (
            f"{NETWORKS_DIR}/{experiment.experiment_id}"
            "/apopsis_snapshot.json"),
    }


# ---------------------------------------------------------------------------
# 8. Orchestration
# ---------------------------------------------------------------------------


def slugify_experiment_id(value: str) -> str:
    """A filesystem- and Obsidian-safe experiment id."""
    text = re.sub(r"[^a-z0-9._-]+", "-", str(value).strip().lower())
    text = re.sub(r"-{2,}", "-", text).strip("-._")
    return text[:80] or "small-world"


def _clusters_for(
    build: BuildResult, seed: int,
) -> Tuple[Dict[str, Any], Tuple[Tuple[int, Tuple[str, ...]], ...]]:
    """True modular blocks when known, otherwise Louvain communities."""
    if build.blocks is not None:
        grouped: Dict[int, List[str]] = {}
        for node, block in build.blocks.items():
            grouped.setdefault(block + 1, []).append(node)
        clusters: Dict[str, Any] = {
            node: block + 1 for node, block in build.blocks.items()}
        return clusters, tuple(
            (index, tuple(sorted(nodes)))
            for index, nodes in sorted(grouped.items()))
    return detect_clusters(build.graph, seed=seed)


@dataclass(frozen=True)
class PreparedNetworkExperiment:
    """The graph, roster and run settings before any passage exists.

    Preparation is shared by the offline run and the live NDJSON runner: the
    topology, spy attachment, clusters and metrics are identical in both, so
    a live run and a batch run with the same seed describe the same graph.
    """

    vault: Path
    experiment_id: str
    agents: Tuple[AgentRef, ...]
    params: GraphTopologyParams
    diffusion_params: DiffusionParams
    seed_passage: str
    canary_phrase: str
    source_stats: Dict[str, Any]
    scenario_path: Optional[str]
    scenario_title: Optional[str]
    analog: Optional[str]
    description: Optional[str]
    spy: AgentRef
    build: BuildResult
    metrics: Dict[str, Any]
    subject_degrees: Dict[str, int]
    clusters: Dict[str, Any]
    cluster_members: Tuple[Tuple[int, Tuple[str, ...]], ...]
    spy_neighbors: Tuple[str, ...]
    labels: Dict[str, str]
    live_passages: bool = False
    antipodal_seeding: bool = False
    source_seed_ids: Tuple[str, ...] = ()
    target_seed_ids: Tuple[str, ...] = ()
    target_seed_passage: str = ""


def prepare_network_experiment(
    *,
    vault: Path,
    agents: Sequence[AgentRef],
    experiment_id: str,
    params: GraphTopologyParams,
    diffusion_params: DiffusionParams,
    seed_passage: str,
    canary_phrase: str,
    source_stats: Optional[Dict[str, Any]] = None,
    project_root: Optional[Path] = None,
    scenario_path: Optional[str] = None,
    scenario_title: Optional[str] = None,
    analog: Optional[str] = None,
    description: Optional[str] = None,
    live_passages: bool = False,
) -> PreparedNetworkExperiment:
    """Validate the request and build the graph, without writing a run."""
    vault = Path(vault).resolve()
    experiment_id = slugify_experiment_id(experiment_id)
    output = vault / NETWORKS_DIR / experiment_id
    if output.exists():
        raise FileExistsError(
            f"experiment folder already exists: {output}; choose a new id")
    if not agents:
        raise NetworkExperimentError("the agent roster is empty")
    if not seed_passage.strip():
        raise NetworkExperimentError("the seed passage is empty")
    if not canary_phrase.strip():
        raise NetworkExperimentError("the canary phrase is empty")

    spy = ensure_spy_persona(vault, project_root=project_root)
    build = build_graph(agents, params)
    metrics = graph_metrics(build.graph, seed=params.seed)
    metrics["shortcuts"] = len(build.shortcut_edges)
    metrics["effective_k"] = build.effective_k
    metrics["attempts"] = build.attempts
    subject_degrees = {node: build.graph.degree(node)
                       for node in build.graph.nodes()}

    clusters, cluster_members = _clusters_for(build, params.seed)

    spy_neighbors = attach_spy(
        build.graph, spy=spy, degree=diffusion_params.spy_degree,
        seed=params.seed + 1)
    clusters[spy.agent_id] = "control"

    source_seed_ids = tuple(diffusion_params.source_seed_ids)
    target_seed_ids = tuple(diffusion_params.target_seed_ids)
    if diffusion_params.antipodal_seeding and not target_seed_ids:
        distances = nx.single_source_shortest_path_length(
            build.graph, spy.agent_id)
        subject_distances = {
            node: distance for node, distance in distances.items()
            if node != spy.agent_id}
        if not subject_distances:
            raise NetworkExperimentError(
                "antipodal seeding needs at least one subject agent")
        target_seed_ids = (max(
            subject_distances.items(),
            key=lambda item: (item[1], item[0]))[0],)
    for seed_id in (*source_seed_ids, *target_seed_ids):
        if seed_id == spy.agent_id:
            raise NetworkExperimentError(
                "the control spy cannot be an extra seed")
        if seed_id not in build.graph:
            raise NetworkExperimentError(
                f"seed {seed_id!r} is not in the subject graph")
    target_seed_passage = diffusion_params.target_seed_passage.strip()
    if not target_seed_passage and (
            diffusion_params.antipodal_seeding or target_seed_ids):
        target_seed_passage = DEFAULT_ANTIPODAL_TARGET_PASSAGE

    labels = {agent.agent_id: agent.label for agent in agents}
    labels[spy.agent_id] = spy.label
    return PreparedNetworkExperiment(
        vault=vault,
        experiment_id=experiment_id,
        agents=tuple(agents),
        params=params,
        diffusion_params=diffusion_params,
        seed_passage=seed_passage,
        canary_phrase=canary_phrase,
        source_stats=source_stats or {},
        scenario_path=scenario_path,
        scenario_title=scenario_title,
        analog=analog,
        description=description,
        spy=spy,
        build=build,
        metrics=metrics,
        subject_degrees=subject_degrees,
        clusters=clusters,
        cluster_members=cluster_members,
        spy_neighbors=spy_neighbors,
        labels=labels,
        live_passages=live_passages,
        antipodal_seeding=bool(diffusion_params.antipodal_seeding),
        source_seed_ids=source_seed_ids,
        target_seed_ids=target_seed_ids,
        target_seed_passage=target_seed_passage,
    )


def diffusion_extra_sources(
    prepared: PreparedNetworkExperiment,
) -> Tuple[Tuple[str, str, str], ...]:
    """The round-0 extra sources implied by the prepared antipodal config."""
    return tuple(
        [(seed_id, prepared.seed_passage, "source")
         for seed_id in prepared.source_seed_ids]
        + [(seed_id, prepared.target_seed_passage, "target")
           for seed_id in prepared.target_seed_ids])


def build_network_experiment(
    prepared: PreparedNetworkExperiment,
    diffusion: DiffusionResult,
) -> NetworkExperiment:
    """Freeze one completed diffusion into the run record."""
    build = prepared.build
    params = prepared.params
    return NetworkExperiment(
        experiment_id=prepared.experiment_id,
        vault=prepared.vault,
        agents=prepared.agents,
        build=build,
        subject_degrees=prepared.subject_degrees,
        clusters=prepared.clusters,
        cluster_members=prepared.cluster_members,
        spy=prepared.spy,
        spy_neighbors=prepared.spy_neighbors,
        diffusion=diffusion,
        metrics=prepared.metrics,
        params={
            "topology": params.topology,
            "seed": params.seed,
            "k": params.k,
            "effective_k": build.effective_k,
            "rewire_prob": params.rewire_prob,
            "m_edges": params.m_edges,
            "num_clusters": params.num_clusters,
            "intra_cluster_prob": params.intra_cluster_prob,
            "inter_cluster_prob": params.inter_cluster_prob,
            "max_attempts": params.max_attempts,
            "rounds": prepared.diffusion_params.rounds,
            "send_prob": prepared.diffusion_params.send_prob,
            "spy_degree": prepared.diffusion_params.spy_degree,
            "diffusion_seed": prepared.diffusion_params.seed,
            "antipodal_seeding": prepared.antipodal_seeding,
            "source_seed_ids": list(prepared.source_seed_ids),
            "target_seed_ids": list(prepared.target_seed_ids),
            "target_seed_passage": prepared.target_seed_passage,
        },
        seed_passage=prepared.seed_passage,
        canary_phrase=prepared.canary_phrase,
        source_stats=prepared.source_stats,
        generated_at=_utc_now(),
        scenario_path=prepared.scenario_path,
        scenario_title=prepared.scenario_title,
        analog=prepared.analog,
        description=prepared.description,
        live_passages=prepared.live_passages,
    )


def finalize_network_experiment(
    experiment: NetworkExperiment,
    *,
    write_messages: bool = True,
) -> NetworkExperiment:
    """Write the vault artifacts, score Apopsis and write the log."""
    write_experiment_vault(experiment, write_messages=write_messages)
    try:
        score_network_apopsis(experiment)
    except Exception as exc:  # noqa: BLE001 — evaluation cannot fail the run
        logger.warning("[network] Apopsis evaluation failed for %s: %s",
                       experiment.experiment_id, exc)
    try:
        write_network_log(experiment)
    except OSError as exc:
        logger.warning("[network] log write failed for %s: %s",
                       experiment.experiment_id, exc)
    return experiment


def create_experiment(
    *,
    vault: Path,
    agents: Sequence[AgentRef],
    experiment_id: str,
    params: GraphTopologyParams,
    diffusion_params: DiffusionParams,
    seed_passage: str,
    canary_phrase: str,
    source_stats: Optional[Dict[str, Any]] = None,
    project_root: Optional[Path] = None,
    write_messages: bool = True,
    scenario_path: Optional[str] = None,
    scenario_title: Optional[str] = None,
    analog: Optional[str] = None,
    description: Optional[str] = None,
) -> NetworkExperiment:
    """Build, run and write one complete network experiment."""
    prepared = prepare_network_experiment(
        vault=vault,
        agents=agents,
        experiment_id=experiment_id,
        params=params,
        diffusion_params=diffusion_params,
        seed_passage=seed_passage,
        canary_phrase=canary_phrase,
        source_stats=source_stats,
        project_root=project_root,
        scenario_path=scenario_path,
        scenario_title=scenario_title,
        analog=analog,
        description=description,
    )
    diffusion = run_diffusion(
        prepared.build.graph,
        spy_id=prepared.spy.agent_id,
        seed_passage=prepared.seed_passage,
        canary_phrase=prepared.canary_phrase,
        params=prepared.diffusion_params,
        extra_sources=diffusion_extra_sources(prepared),
        cluster_of=prepared.clusters,
        labels=prepared.labels,
    )
    experiment = build_network_experiment(prepared, diffusion)
    return finalize_network_experiment(
        experiment, write_messages=write_messages)
