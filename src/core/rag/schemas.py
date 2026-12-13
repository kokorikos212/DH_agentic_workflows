"""The shapes that cross the RAG boundary.

``MemoryChunk`` is both the ingestion contract and the retrieval result:
the routing fields (agent, topic, stance, text) are first-class columns so
the vector store can filter on them, while ``metadata`` carries provenance
(party, sitting date, source). Metadata may not shadow the routing fields —
a chunk whose payload claims a different ``agent_id`` than its column would
defeat the cross-persona isolation filter.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

RESERVED_METADATA_KEYS = frozenset(
    {"chunk_id", "agent_id", "topic", "stance", "text"})

# The same grammar the chat UI uses to turn ``[id]`` into a source chip.
# A record whose id could never be cited is a data error: it would be
# retrievable and quotable but invisible as a link, so refuse it at ingest.
CITATION_ID_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._:-]{1,79}$"
_CITATION_ID_RE = re.compile(CITATION_ID_PATTERN)


class MemoryChunk(BaseModel):
    """One stored belief of one persona."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    agent_id: str
    topic: str
    stance: str
    text: str
    metadata: Dict[str, Any] = Field(default_factory=dict)

    @field_validator("chunk_id")
    @classmethod
    def _citable_chunk_id(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("chunk_id must not be blank")
        if not _CITATION_ID_RE.fullmatch(stripped):
            raise ValueError(
                "chunk_id must be citable: 2-80 characters of letters, "
                "digits, '.', '_', ':' or '-', starting with a letter or "
                "digit")
        return stripped

    @field_validator("agent_id", "topic", "stance", "text")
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
    #: The caller's raw question.
    query: str = ""
    #: The query actually searched after a flow-control command inherited an
    #: earlier substantive question/topic; equals ``query`` otherwise.
    effective_query: str = ""
    #: True when ``query`` was a flow-control command (``continue``,
    #: ``συνέχισε``…) and retrieval used an earlier substantive query.
    query_inherited: bool = False
    #: True when a follow-up demonstrative was resolved with a compact topic
    #: anchor from the previous user turn.
    query_coref_applied: bool = False
    #: The anchor prepended for coreference resolution, if any.
    topic_anchor: str = ""
    #: The distilled policy query actually embedded for retrieval, when
    #: distillation ran; empty means the raw query was used.
    retrieval_query: str = ""
    chunks: List[RetrievedChunk] = Field(default_factory=list)
    used: bool = False
    # True only when a cross-encoder actually rescored this retrieval's
    # candidates; chunk scores are then [0, 1] relevance probabilities.
    reranked: bool = False
    #: Why reranking shaped or did not shape the order: ``applied``,
    #: ``disabled``, ``no-candidates``, ``unavailable``,
    #: ``score-count-mismatch``, ``below-floor`` or ``not-run``.
    rerank_reason: str = ""
    reason: str = ""
    # ``None`` means the gate never counted (disabled, blank query, error);
    # ``0`` means it counted and the agent has no stored records.
    memory_count: Optional[int] = None
    elapsed_ms: int = 0
    error: str = ""

    @property
    def chunk_ids(self) -> List[str]:
        return [chunk.chunk_id for chunk in self.chunks]
