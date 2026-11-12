"""Settings for the persona-memory retrieval path.

Every value comes from the environment (``TALOS_RAG_*``) so a deployment can
tune retrieval without code changes. Defaults are local-first: an on-disk
Qdrant store and a cached SentenceTransformer — no provider calls.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

# Gate outcomes reported by ``service.consult``.
REASON_RETRIEVED = "retrieved"
REASON_NO_MEMORY = "no-memory"
REASON_NO_QUERY = "no-query"
REASON_NO_RELEVANT_MEMORY = "no-relevant-memory"
REASON_LOW_TOKEN_CAPITAL = "low-token-capital"
REASON_LOW_RELEVANCE = "low-relevance"
REASON_DISABLED = "disabled"
REASON_ERROR = "error"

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
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    collection: str = "persona_memory"
    top_k: int = 4
    min_score: float = 0.30
    max_chunk_chars: int = 1200
    trace_max_chunk_chars: int = 4000
    max_tool_calls: int = 4
    min_token_capital: int = 1024
    token_capital: int = 6000

    @classmethod
    def from_env(cls) -> "RagSettings":
        """Read ``TALOS_RAG_*`` overrides; never cached, env may change."""
        return cls(
            enabled=_env_bool("TALOS_RAG_ENABLED", True),
            embedding_model=_env_str(
                "TALOS_RAG_EMBEDDING_MODEL",
                "sentence-transformers/all-MiniLM-L6-v2"),
            collection=_env_str("TALOS_RAG_COLLECTION", "persona_memory"),
            top_k=_env_int("TALOS_RAG_TOP_K", 4, minimum=1, maximum=10),
            min_score=_env_float("TALOS_RAG_MIN_SCORE", 0.30,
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
        )
