"""The shapes that cross the RAG boundary.

``MemoryChunk`` is both the ingestion contract and the retrieval result:
the routing fields (agent, topic, stance, text) are first-class columns so
the vector store can filter on them, while ``metadata`` carries provenance
(party, sitting date, source). Metadata may not shadow the routing fields —
a chunk whose payload claims a different ``agent_id`` than its column would
defeat the cross-persona isolation filter.
"""

from __future__ import annotations

from typing import Any, Dict, List

from pydantic import BaseModel, ConfigDict, Field, field_validator

RESERVED_METADATA_KEYS = frozenset(
    {"chunk_id", "agent_id", "topic", "stance", "text"})


class MemoryChunk(BaseModel):
    """One stored belief of one persona."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    agent_id: str
    topic: str
    stance: str
    text: str
    metadata: Dict[str, Any] = Field(default_factory=dict)

    @field_validator("chunk_id", "agent_id", "topic", "stance", "text")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("must not be blank")
        return stripped

    @field_validator("metadata")
    @classmethod
    def _no_reserved_keys(cls, value: Dict[str, Any]) -> Dict[str, Any]:
        clash = RESERVED_METADATA_KEYS.intersection(value)
        if clash:
            raise ValueError(
                f"metadata keys are reserved: {sorted(clash)}")
        return dict(value)


class RetrievedChunk(MemoryChunk):
    """A chunk plus the similarity that surfaced it."""

    score: float


class RetrievalContext(BaseModel):
    """The outcome of one retrieval decision, used and unused alike."""

    model_config = ConfigDict(extra="forbid")

    agent_id: str = ""
    query: str = ""
    chunks: List[RetrievedChunk] = Field(default_factory=list)
    used: bool = False
    reason: str = ""
    elapsed_ms: int = 0
    error: str = ""

    @property
    def chunk_ids(self) -> List[str]:
        return [chunk.chunk_id for chunk in self.chunks]
