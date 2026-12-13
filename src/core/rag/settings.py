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
    #: Legacy keyword distillation.  The dense bge-m3 path embeds the clean,
    #: accented natural-language query verbatim; keyword compression and
    #: accent folding are for a separate lexical/BM25 index only.
    query_distillation: bool = False
    # bge-m3 cross-lingual cosine scores cluster lower than MiniLM's; 0.35
    # keeps relevant Greek passages and still rejects unrelated ones.
    min_score: float = 0.35
    # Off by default: the cross-encoder is a second checkpoint load.  When
    # on, the embedding search fetches ``max(top_k, rerank_candidate_k)``
    # candidates and the cross-encoder picks the final ``top_k``.
    rerank_enabled: bool = False
    rerank_model: str = "BAAI/bge-reranker-v2-m3"
    #: The embedding search is widened to this many candidates before the
    #: cross-encoder rescores them.  ``top_k * 2`` is the intended ceiling;
    #: the cross-encoder is the expensive step, not the vector search.
    rerank_candidate_k: int = 8
    #: Cross-encoder inference knobs.  A 128-token ceiling keeps the pair
    #: short enough to rerank on CPU in well under a second while still
    #: showing the query and the passage's opening claim to the model.
    rerank_batch_size: int = 8
    rerank_max_length: int = 128
    rerank_threads: int = 8
    rerank_device: str = "auto"
    rerank_fp16: bool = True
    #: When the cross-encoder's best probability is below this floor it has
    #: found no candidate it can defend; its ordering is noise, so the
    #: embedding order is kept instead.  A follow-up such as Q10 produced
    #: scores around 0.01 for every candidate, and the dense order was the
    #: one that put the banking/ECB record first.
    rerank_min_score: float = 0.05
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
        if self.rerank_batch_size < 1:
            raise ValueError("rerank_batch_size must be positive")
        if self.rerank_max_length < 16:
            raise ValueError("rerank_max_length must be at least 16")
        if self.rerank_threads < 1:
            raise ValueError("rerank_threads must be positive")
        if str(self.rerank_device).strip().lower() not in ("auto", "cpu", "cuda"):
            raise ValueError(
                "rerank_device must be 'auto', 'cpu' or 'cuda'")
        if not 0.0 <= self.rerank_min_score <= 1.0:
            raise ValueError("rerank_min_score must be in [0, 1]")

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
                "TALOS_RAG_QUERY_DISTILL", False),
            min_score=_env_float("TALOS_RAG_MIN_SCORE", 0.35,
                                 minimum=0.0, maximum=1.0),
            rerank_enabled=_env_bool("TALOS_RAG_RERANK_ENABLED", False),
            rerank_model=_env_str(
                "TALOS_RAG_RERANK_MODEL", "BAAI/bge-reranker-v2-m3"),
            rerank_candidate_k=_env_int(
                "TALOS_RAG_CANDIDATE_K", 8, minimum=1, maximum=100),
            rerank_batch_size=_env_int(
                "TALOS_RAG_RERANK_BATCH_SIZE", 8, minimum=1, maximum=64),
            rerank_max_length=_env_int(
                "TALOS_RAG_RERANK_MAX_LENGTH", 128,
                minimum=16, maximum=8192),
            rerank_threads=_env_int(
                "TALOS_RAG_RERANK_THREADS", 8, minimum=1, maximum=64),
            rerank_device=_env_str("TALOS_RAG_RERANK_DEVICE", "auto"),
            rerank_fp16=_env_bool("TALOS_RAG_RERANK_FP16", True),
            rerank_min_score=_env_float(
                "TALOS_RAG_RERANK_MIN_SCORE", 0.05,
                minimum=0.0, maximum=1.0),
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
