"""Load one agent's persona from an Obsidian workflow vault.

The workflow graph endpoint projects the whole vault; a chat request needs one
node. Both read the same parser output, so a note has exactly one meaning on
the canvas and in a conversation.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

from rdflib.namespace import RDF

from .parser import TALOS_WF, ObsidianWorkflowParser


@dataclass(frozen=True)
class VaultAgent:
    """One ``agent-workflow-node`` note, resolved by its exact agent id."""

    agent_id: str
    label: str
    model: str
    temperature: Optional[float]
    system_prompt: str
    pipeline: str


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

    return VaultAgent(
        agent_id=agent_id,
        label=str(graph.value(subject, TALOS_WF.label) or agent_id),
        model=str(graph.value(subject, TALOS_WF.model) or "default"),
        temperature=temperature,
        system_prompt=str(
            graph.value(subject, TALOS_WF.systemPrompt) or ""),
        pipeline=str(graph.value(subject, TALOS_WF.pipeline) or "default"),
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


def load_agents(vault_path: Path) -> List[VaultAgent]:
    """Return every ``agent-workflow-node`` in the vault, sorted by label.

    A persona chat asks one vault question twice: which note is the caller,
    and which other notes may it message. Parsing once and projecting the
    whole graph keeps those two answers from disagreeing when a note changes
    between reads. Labels are only a display name; the agent id remains the
    exact routing key.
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
    return agents
