"""A derived Obsidian canvas: the cast laid out on its schema positions.

The overview is never an input. The runner refreshes it from the same plan it
is about to execute, so the vault shows the arrangement a run used even after
the scenario or schema is later edited. It is written only under
``EXPERIMENTS/Overviews`` and can be regenerated at any time.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from .logbook import slug
from .types import OVERVIEW_DIR, ExperimentPlan, Scenario, SchemaPlan

_NODE_WIDTH = 360
_NODE_HEIGHT = 240
_GROUP_MARGIN = 40
_TOPIC_WIDTH = 620
_TOPIC_HEIGHT = 180
_TOPIC_GAP = 220
_EXCERPT_CHARS = 600


def overview_filename(scenario: Scenario, schema: SchemaPlan) -> str:
    return (f"overview({slug(Path(scenario.path).stem)}-"
            f"{slug(Path(schema.path).stem)}).canvas")


def overview_path(vault: Path, scenario: Scenario,
                  schema: SchemaPlan) -> Path:
    return Path(vault) / OVERVIEW_DIR / overview_filename(scenario, schema)


def _excerpt(topic: str) -> str:
    text = " ".join(str(topic).split())
    if len(text) <= _EXCERPT_CHARS:
        return text
    return text[:_EXCERPT_CHARS].rstrip() + "…"


def _turn_chain(plan: ExperimentPlan) -> str:
    labels = [turn.speaker.label for turn in plan.turns]
    if plan.closed_loop and plan.turns and plan.turns[-1].target is not None:
        labels.append(plan.turns[-1].target.label)
    return " → ".join(labels)


def build_overview(plan: ExperimentPlan) -> Dict[str, Any]:
    """Build the canvas JSON from a validated plan."""
    xs = [agent.x for agent in plan.cast]
    ys = [agent.y for agent in plan.cast]
    min_x, min_y = min(xs), min(ys)
    max_x = max(agent.x + _NODE_WIDTH for agent in plan.cast)
    max_y = max(agent.y + _NODE_HEIGHT for agent in plan.cast)

    arrangement = "closed loop" if plan.closed_loop else "open chain"
    topic_text = (
        f"**{plan.scenario.title}**\n\n"
        f"{_excerpt(plan.scenario.topic)}\n\n"
        f"**Turn order:** {_turn_chain(plan)}\n\n"
        f"Statements ≤ {plan.max_chars} chars · {arrangement}"
    )

    nodes: List[Dict[str, Any]] = [{
        "id": "experiment-group",
        "type": "group",
        "label": f"Experiment · {plan.scenario.title}",
        "x": min_x - _GROUP_MARGIN,
        "y": min_y - _GROUP_MARGIN,
        "width": max_x - min_x + 2 * _GROUP_MARGIN,
        "height": max_y - min_y + 2 * _GROUP_MARGIN,
    }, {
        "id": "experiment-topic",
        "type": "text",
        "text": topic_text,
        "x": min_x,
        "y": min_y - _TOPIC_GAP,
        "width": _TOPIC_WIDTH,
        "height": _TOPIC_HEIGHT,
    }]

    for agent in plan.cast:
        nodes.append({
            "id": agent.agent_id,
            "type": "file",
            "file": agent.note_path,
            "x": agent.x,
            "y": agent.y,
            "width": _NODE_WIDTH,
            "height": _NODE_HEIGHT,
        })

    positions = {agent.agent_id: position
                 for position, agent in enumerate(plan.cast, start=1)}
    edges: List[Dict[str, Any]] = []
    for turn in plan.turns:
        if turn.target is None:
            continue
        target_index = positions.get(turn.target.agent_id)
        if target_index is None:
            continue
        edges.append({
            "id": f"turn_{turn.index}_{target_index}",
            "fromNode": turn.speaker.agent_id,
            "toNode": turn.target.agent_id,
            "label": f"{turn.index} → {target_index}",
        })

    return {"nodes": nodes, "edges": edges}


def write_overview(vault: Path, plan: ExperimentPlan) -> Path:
    """Write (or refresh) the derived canvas and return its path."""
    path = overview_path(vault, plan.scenario, plan.schema)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(build_overview(plan), ensure_ascii=False, indent=2),
        encoding="utf-8")
    return path
