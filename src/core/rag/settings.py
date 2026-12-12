"""Settings for the persona-memory retrieval path.

Every value comes from the environment (``TALOS_RAG_*``) so a deployment can
tune retrieval without code changes. Defaults are local-first: an on-disk
Qdrant store and a cached SentenceTransformer — no provider calls.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

# Gate outcomes reported by ``service.consult``.
REASON_RETRIEVED = "retrieved"
REASON_NO_MEMORY = "no-memory"
REASON_NO_QUERY = "no-query"
REASON_NO_RELEVANT_MEMORY = "no-relevant-memory"
REASON_LOW_TOKEN_CAPITAL = "low-token-capital"
REASON_LOW_RELEVANCE = "low-relevance"
REASON_DISABLED = "disabled"
REASON_ERROR = "error"
#: The turn was a flow-control command (``continue``, ``συνέχισε``…) and no
#: earlier substantive question/topic existed to inherit, so no search ran.
REASON_FLOW_CONTROL_SKIP = "flow-control-skip"

_TRUTHY = {"1", "true", "yes", "on"}
_FALSY = {"0", "false", "no", "off"}


def _env_str(name: str, default: str) -> str:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip()


def _env_int(name: str, default: int, *, minimum: int, maximum: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw.strip())
    except ValueError as exc:
        raise ValueError(f"{name} must be a number, got {raw!r}") from exc
    return max(minimum, min(maximum, value))


def _env_optional_int(name: str, default: Optional[int], *,
                      minimum: int, maximum: int) -> Optional[int]:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw.strip())
    except ValueError as exc:
        raise ValueError(f"{name} must be a number, got {raw!r}") from exc
    return max(minimum, min(maximum, value))


def _env_float(name: str, default: float, *, minimum: float,
               maximum: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw.strip())
    except ValueError as exc:
        raise ValueError(f"{name} must be a number, got {raw!r}") from exc
    return max(minimum, min(maximum, value))


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    lowered = raw.strip().lower()
    if lowered in _TRUTHY:
        return True
    if lowered in _FALSY:
        return False
    raise ValueError(f"{name} must be true or false, got {raw!r}")


@dataclass(frozen=True)
class RagSettings:
    """Tunable knobs for one retrieval decision."""

    enabled: bool = True
    # bge-m3 is deliberately multilingual.  The runtime query is usually
    # English while the archived speech is Greek; a monolingual MiniLM
    # checkpoint retrieves only surface-level cognates across that gap.
    embedding_model: str = "BAAI/bge-m3"
    # ``None`` means "derive it from the model" (known map or first vector).
    embedding_dim: Optional[int] = None
    collection: str = "persona_memory"
    top_k: int = 4
    #: Distill a metaphor-heavy question to its policy mechanisms before the
    #: embedding search.  The raw question is still kept in the trace.
    query_distillation: bool = True
    # bge-m3 cross-lingual cosine scores cluster lower than MiniLM's; 0.35
    # keeps relevant Greek passages and still rejects unrelated ones.
    min_score: float = 0.35
    # Off by default: the cross-encoder is a second checkpoint load.  When
    # on, the embedding search fetches ``max(top_k, rerank_candidate_k)``
    # candidates and the cross-encoder picks the final ``top_k``.
    rerank_enabled: bool = False
    rerank_model: str = "BAAI/bge-reranker-v2-m3"
    rerank_candidate_k: int = 8
    max_chunk_chars: int = 1200
    trace_max_chunk_chars: int = 4000
    max_tool_calls: int = 4
    min_token_capital: int = 1024
    token_capital: int = 6000
    chunk_target_words: int = 160
    chunk_overlap_words: int = 30
    chunk_min_words: int = 35
    chunk_max_words: int = 200

    def __post_init__(self) -> None:
        if self.chunk_target_words < 1 or self.chunk_max_words < 1:
            raise ValueError("chunk word targets must be positive")
        if self.chunk_overlap_words >= self.chunk_target_words:
            raise ValueError(
                "chunk_overlap_words must be smaller than chunk_target_words")
        if self.chunk_min_words > self.chunk_max_words:
            raise ValueError(
                "chunk_min_words must not exceed chunk_max_words")
        if self.embedding_dim is not None and self.embedding_dim < 1:
            raise ValueError("embedding_dim must be positive")
        if self.rerank_candidate_k < 1:
            raise ValueError("rerank_candidate_k must be positive")

    @classmethod
    def from_env(cls) -> "RagSettings":
        """Read ``TALOS_RAG_*`` overrides; never cached, env may change."""
        target_words = _env_int(
            "TALOS_RAG_CHUNK_TARGET_WORDS", 160,
            minimum=20, maximum=4000)
        max_words = _env_int(
            "TALOS_RAG_CHUNK_MAX_WORDS", 200,
            minimum=20, maximum=8000)
        return cls(
            enabled=_env_bool("TALOS_RAG_ENABLED", True),
            embedding_model=_env_str(
                "TALOS_RAG_EMBEDDING_MODEL", "BAAI/bge-m3"),
            embedding_dim=_env_optional_int(
                "TALOS_RAG_EMBEDDING_DIM", None,
                minimum=1, maximum=16_384),
            collection=_env_str("TALOS_RAG_COLLECTION", "persona_memory"),
            top_k=_env_int("TALOS_RAG_TOP_K", 4, minimum=1, maximum=10),
            query_distillation=_env_bool(
                "TALOS_RAG_QUERY_DISTILL", True),
            min_score=_env_float("TALOS_RAG_MIN_SCORE", 0.35,
                                 minimum=0.0, maximum=1.0),
            rerank_enabled=_env_bool("TALOS_RAG_RERANK_ENABLED", False),
            rerank_model=_env_str(
                "TALOS_RAG_RERANK_MODEL", "BAAI/bge-reranker-v2-m3"),
            rerank_candidate_k=_env_int(
                "TALOS_RAG_CANDIDATE_K", 8, minimum=1, maximum=100),
            max_chunk_chars=_env_int("TALOS_RAG_MAX_CHUNK_CHARS", 1200,
                                     minimum=100, maximum=8000),
            trace_max_chunk_chars=_env_int(
                "TALOS_RAG_TRACE_MAX_CHUNK_CHARS", 4000,
                minimum=100, maximum=20_000),
            max_tool_calls=_env_int("TALOS_RAG_MAX_TOOL_CALLS", 4,
                                    minimum=0, maximum=20),
            min_token_capital=_env_int("TALOS_RAG_MIN_TOKEN_CAPITAL", 1024,
                                       minimum=0, maximum=100_000),
            token_capital=_env_int("TALOS_RAG_TOKEN_CAPITAL", 6000,
                                   minimum=1, maximum=1_000_000),
            chunk_target_words=target_words,
            chunk_overlap_words=_env_int(
                "TALOS_RAG_CHUNK_OVERLAP_WORDS", 30,
                minimum=0, maximum=target_words - 1),
            chunk_min_words=_env_int(
                "TALOS_RAG_CHUNK_MIN_WORDS", 35,
                minimum=0, maximum=max_words),
            chunk_max_words=max_words,
        )
