"""Per-boot, split-stream telemetry schemas and the retention exception.

One server boot owns one ``run_<YYYYMMDD_HHMMSS>_<pid>`` directory under
``TALOS_LOGS_DIR`` (default ``<repo>/logs``).  Inside it, five append-only
JSONL streams partition the event space:

``pipeline.jsonl``
    Boot/initialization, authentication, sandbox switches, Qdrant notices,
    retention alerts.
``agent_turns.jsonl``
    One record per conversational agent turn, including tool calls.
``rag_nlp.jsonl``
    Persona-memory retrievals, ingestion, NER/stylometry runs.
``experiments.jsonl``
    Deliberation/diffusion runs, forks, token-capital transitions, metrics.
``research_notes.jsonl``
    User/agent-authored notes and milestone markers.

The models are deliberately small and JSON-round-trippable: the frontend and
the MCP operator both consume ``model_dump(mode="json")``.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

#: The five split streams.  ``all`` is a read-only selector, never a file.
SUBSYSTEMS: tuple[str, ...] = (
    "pipeline",
    "agent_turns",
    "rag_nlp",
    "experiments",
    "research_notes",
)

#: Human labels for the Telemetry Dock tabs.
SUBSYSTEM_LABELS: Dict[str, str] = {
    "pipeline": "Pipeline",
    "agent_turns": "Agent & Tools",
    "rag_nlp": "RAG & NLP",
    "experiments": "Experiments",
    "research_notes": "Research Notes",
}

DEFAULT_THRESHOLD_BYTES = 50 * 1024 * 1024
DEFAULT_MAX_AGE_DAYS = 20


class TelemetryEvent(BaseModel):
    """One compact line in one subsystem stream."""

    ts: str
    run_id: str
    subsystem: str
    event: str
    level: str = "info"
    data: Dict[str, Any] = Field(default_factory=dict)


class RunManifest(BaseModel):
    """The compact ``manifest.json`` written inside every run directory."""

    schema_version: int = 1
    run_id: str
    pid: int
    started_at_iso: str
    started_at_epoch: float
    active_model: str = ""
    vllm_endpoints: List[str] = Field(default_factory=list)
    event_counts: Dict[str, int] = Field(default_factory=dict)
    byte_size: int = 0
    closed_at_iso: Optional[str] = None
    compressed_streams: List[str] = Field(default_factory=list)


class RunSummary(BaseModel):
    """A run-directory row for the selector and the retention audit."""

    run_id: str
    path: str
    pid: int
    started_at_iso: str
    age_days: float
    size_bytes: int
    event_counts: Dict[str, int] = Field(default_factory=dict)
    closed: bool = False
    live: bool = False
    compressed_streams: List[str] = Field(default_factory=list)


class RetentionStatus(BaseModel):
    """Result of the 50 MB / 20-day policy check."""

    logs_root: str
    active_run_id: Optional[str] = None
    total_size_bytes: int = 0
    total_size_mb: float = 0.0
    threshold_bytes: int = DEFAULT_THRESHOLD_BYTES
    threshold_mb: float = DEFAULT_THRESHOLD_BYTES / (1024 * 1024)
    max_age_days: int = DEFAULT_MAX_AGE_DAYS
    expired_runs: List[RunSummary] = Field(default_factory=list)
    triggered: bool = False
    message: str = ""


class LogRetentionThresholdExceeded(RuntimeError):
    """Raised when size >= 50 MB *and* a historical run is older than 20 days.

    The app catches this exception at boot so the server never crashes; the
    Telemetry Dock turns it into an actionable banner.  Deleting logs is
    always a separate, explicitly confirmed user action.
    """

    def __init__(self, total_mb: float,
                 expired_runs: List[RunSummary],
                 message: str = (
                     "Logs exceeded 50MB and contain runs older than 20 days. "
                     "Delete old files?")) -> None:
        super().__init__(message)
        self.total_mb = round(float(total_mb), 3)
        self.expired_runs = list(expired_runs)
        self.message = message


class TelemetryError(RuntimeError):
    """An invalid run id, subsystem, or filesystem operation."""
