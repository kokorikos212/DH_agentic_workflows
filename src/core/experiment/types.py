"""Dataclasses and constants for the canvas-driven experiment mechanism."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from ..agent.persona_prompt_compiler import StyleVector

EXPERIMENTS_DIR = "EXPERIMENTS"
SCENARIO_DIRS = (
    "EXPERIMENTS/Senarios",
    "EXPERIMENTS/Scenarios",
)
SCHEMA_DIR = "EXPERIMENTS/Schemas"
LOG_DIR = "EXPERIMENTS/Logs"
OVERVIEW_DIR = "EXPERIMENTS/Overviews"
SCENARIO_TYPE = "experiment-topic"
LOG_TYPE = "experiment-log"

DEFAULT_STATEMENT_CHARS = 600
MIN_STATEMENT_CHARS = 100
MAX_STATEMENT_CHARS = 4000
MAX_TOPIC_CHARS = 8000

STATUS_COMPLETE = "complete"
STATUS_CANCELLED = "cancelled"
STATUS_FAILED = "failed"
STATUS_INTERRUPTED = "interrupted"


class ExperimentError(ValueError):
    """A scenario, schema or run request is unusable."""


@dataclass(frozen=True)
class Scenario:
    title: str
    path: str                 # vault-relative
    max_chars: int
    topic: str
    sha256: str


@dataclass(frozen=True)
class SchemaAgent:
    agent_id: str
    label: str
    note_path: str            # vault-relative .md path
    model: str
    temperature: Optional[float]
    system_prompt: str
    display_name: str = ""
    persona_anchor: str = ""
    style_vector: Optional[StyleVector] = None
    mining_provenance: Dict[str, Any] = field(default_factory=dict)
    x: float = 0.0            # canvas position, for the overview layout
    y: float = 0.0


@dataclass(frozen=True)
class SchemaPlan:
    name: str
    path: str                 # vault-relative
    sha256: str
    agents: Tuple[SchemaAgent, ...]           # canvas array order
    edges: Tuple[Tuple[str, str], ...]        # agent_id -> agent_id


@dataclass(frozen=True)
class TurnPlan:
    index: int                # 1-based
    speaker: SchemaAgent
    target: Optional[SchemaAgent]
    closes_loop: bool = False


@dataclass(frozen=True)
class ExperimentPlan:
    scenario: Scenario
    schema: SchemaPlan
    cast: Tuple[SchemaAgent, ...]
    turns: Tuple[TurnPlan, ...]
    max_chars: int
    closed_loop: bool
    warnings: Tuple[str, ...] = ()
