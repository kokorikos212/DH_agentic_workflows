"""Cross-encoder reranking for the multilingual persona-memory path.

``BAAI/bge-m3`` embeds an English query and a Greek parliamentary passage
into one vector space.  The cosine score is good at *finding* candidates and
blunt at ordering them, because the two sides never see each other.  A
cross-encoder reads ``(query, passage)`` jointly and scores relevance
directly; ``BAAI/bge-reranker-v2-m3`` is multilingual, so it handles the
English-query/Greek-passage pair this project actually produces.

The model is loaded lazily on first use and cached process-wide: importing
the RAG package must stay free of torch, and a deployment that never enables
reranking must never pay for a second checkpoint.  Scores are normalized to
``[0, 1]`` with a sigmoid, so the same ``min_score`` gate keeps a consistent
meaning; callers that fail to load the model report ``RerankerUnavailable``
and fall back to embedding order rather than failing a persona turn.
"""

from __future__ import annotations

import logging
import math
import threading
from typing import Any, Dict, List, Optional, Sequence

from ..runtime import apply_torch_threads

logger = logging.getLogger("talos.rag")

#: The multilingual reranker this project ships with.  Deliberately the same
#: BAAI family as the embedding model, and 1024-d-capable on either side.
DEFAULT_RERANK_MODEL = "BAAI/bge-reranker-v2-m3"

_DEFAULT_BATCH_SIZE = 8

_MODELS: Dict[str, Any] = {}
_LOAD_ERRORS: Dict[str, str] = {}
#: Per-checkpoint load locks: failed/slow loads of one model never block
#: another, and concurrent first calls still allocate exactly one copy.
_LOAD_LOCKS: Dict[str, threading.Lock] = {}
_REGISTRY_LOCK = threading.RLock()


class RerankerUnavailable(RuntimeError):
    """The cross-encoder could not be loaded or scored the candidate list."""


def _resolve_device(requested: str) -> str:
    """Resolve ``auto``/``cuda``/``cpu`` against the installed runtime.

    A CUDA request on a CPU-only box is a misconfiguration, not a failed
    persona turn: warn once and fall back rather than making retrieval
    unavailable.
    """
    choice = str(requested or "auto").strip().lower()
    if choice not in ("auto", "cpu", "cuda"):
        choice = "auto"
    try:
        import torch
    except Exception:  # noqa: BLE001 — sentence-transformers will report it
        return "cpu"
    if choice == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if choice == "cuda" and not torch.cuda.is_available():
        logger.warning("[rag] rerank_device=cuda but CUDA is unavailable; "
                       "using cpu")
        return "cpu"
    return choice


def _load_cross_encoder(model_name: str, *, max_length: int = 128,
                        device: str = "auto", fp16: bool = True,
                        threads: int = 8) -> Any:
    """Import and load the checkpoint; a seam tests replace with a fake.

    The checkpoint is a singleton per ``(model, max_length, device, fp16)``
    configuration.  ``max_length`` is the single largest latency lever on
    CPU: the model advertises an 8192-token window, and letting it see whole
    parliamentary passages took ~5.5 s per turn.  A 128-token pair keeps the
    query and the passage's opening claim and reranks eight candidates in
    roughly 0.6 s on eight threads.
    """
    from huggingface_hub.constants import HF_HUB_CACHE
    from sentence_transformers import CrossEncoder

    resolved = _resolve_device(device)
    model = CrossEncoder(
        model_name,
        device=resolved,
        cache_folder=HF_HUB_CACHE,
    )
    if int(max_length) > 0:
        try:
            model.max_seq_length = int(max_length)
        except (AttributeError, TypeError, ValueError):
            logger.warning("[rag] could not set reranker max_length=%s",
                           max_length)
    if resolved == "cuda" and fp16:
        try:
            model.model.half()
        except (AttributeError, RuntimeError):
            logger.warning("[rag] reranker fp16 requested but not applied")
    # The import above pulled torch into the process; apply the budget now.
    apply_torch_threads(max(1, int(threads)))
    return model


def _load_lock(model_name: str) -> threading.Lock:
    with _REGISTRY_LOCK:
        lock = _LOAD_LOCKS.get(model_name)
        if lock is None:
            lock = threading.Lock()
            _LOAD_LOCKS[model_name] = lock
        return lock


def _cache_key(model_name: str, max_length: int, device: str,
               fp16: bool) -> str:
    return (f"{model_name}|ml={int(max_length)}|dev={str(device).lower()}"
            f"|fp16={int(bool(fp16))}")


def get_cross_encoder(model_name: str = DEFAULT_RERANK_MODEL, *,
                      max_length: int = 128, device: str = "auto",
                      fp16: bool = True, threads: int = 8) -> Any:
    """Return the process-wide ``CrossEncoder`` for this configuration.

    A failed load is remembered (not retried on every retrieval): without
    network or disk the load can take minutes, and the gate's contract is to
    keep answering.  The load itself happens under a per-configuration lock,
    with the registry and the failure map checked again after acquiring it,
    so simultaneous first requests cannot allocate two model copies.
    ``reset_rerankers`` clears the cache for tests and for a deliberate
    reload.
    """
    name = (model_name or DEFAULT_RERANK_MODEL).strip()
    key = _cache_key(name, max_length, device, fp16)
    cached = _MODELS.get(key)
    if cached is not None:
        return cached
    with _load_lock(key):
        cached = _MODELS.get(key)
        if cached is not None:
            return cached
        previous_error = _LOAD_ERRORS.get(key)
        if previous_error:
            raise RerankerUnavailable(previous_error)
        try:
            model = _load_cross_encoder(
                name, max_length=max_length, device=device, fp16=fp16,
                threads=threads)
        except Exception as exc:  # noqa: BLE001 — reported as unavailable
            message = f"could not load reranker '{name}': {exc}"
            _LOAD_ERRORS[key] = message
            logger.warning("[rag] %s", message)
            raise RerankerUnavailable(message) from exc
        _MODELS[key] = model
        return model


def reset_rerankers() -> None:
    """Forget loaded models and remembered failures (tests, reconfiguration)."""
    with _REGISTRY_LOCK:
        _MODELS.clear()
        _LOAD_ERRORS.clear()


def _sigmoid(value: float) -> float:
    if value >= 0.0:
        return 1.0 / (1.0 + math.exp(-value))
    factor = math.exp(value)
    return factor / (1.0 + factor)


def _as_float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _softmax(values: Sequence[float]) -> List[float]:
    if not values:
        return []
    largest = max(values)
    exponents = [math.exp(value - largest) for value in values]
    total = sum(exponents)
    if total <= 0.0:
        return [0.0 for _ in values]
    return [value / total for value in exponents]


def _row_values(row: Any) -> List[float]:
    if hasattr(row, "tolist"):
        row = row.tolist()
    if isinstance(row, (list, tuple)):
        return [_as_float(value) for value in row]
    return [_as_float(row)]


def _probabilities(raw: Any) -> List[float]:
    """Normalize whatever a ``CrossEncoder`` returns into one score per pair.

    A single-logit reranker (this project's model) returns logits or already
    sigmoid-activated values.  A binary/multi-class head returns a matrix;
    the positive class's probability is used.  The conversion is deliberately
    tolerant so a mocked model in tests and a real model agree on the
    contract: one float in ``[0, 1]`` per input pair, in input order.
    """
    if raw is None:
        return []
    if hasattr(raw, "tolist"):
        raw = raw.tolist()
    if isinstance(raw, (int, float)):
        return [_bounded(_sigmoid(float(raw)))]
    if not isinstance(raw, (list, tuple)):
        return []

    rows = list(raw)
    if not rows:
        return []

    first = rows[0]
    if isinstance(first, (list, tuple)) or hasattr(first, "tolist"):
        scores: List[float] = []
        for row in rows:
            values = _row_values(row)
            if not values:
                scores.append(0.0)
            elif len(values) == 1:
                scores.append(_bounded(
                    values[0] if 0.0 <= values[0] <= 1.0
                    else _sigmoid(values[0])))
            else:
                looks_normalized = (
                    all(0.0 <= value <= 1.0 for value in values)
                    and abs(sum(values) - 1.0) <= 1e-3)
                probabilities = (values if looks_normalized
                                 else _softmax(values))
                scores.append(_bounded(probabilities[1]))
        return scores

    values = [_as_float(value) for value in rows]
    if all(0.0 <= value <= 1.0 for value in values):
        return [_bounded(value) for value in values]
    return [_bounded(_sigmoid(value)) for value in values]


def _bounded(value: float) -> float:
    return min(1.0, max(0.0, float(value)))


def rerank_scores(
    query: str,
    passages: Sequence[str],
    *,
    model_name: Optional[str] = None,
    batch_size: int = _DEFAULT_BATCH_SIZE,
    max_length: int = 128,
    device: str = "auto",
    fp16: bool = True,
    threads: int = 8,
) -> List[float]:
    """Score every ``(query, passage)`` pair with the cross-encoder.

    One score per passage, in input order, normalized to ``[0, 1]``.  An
    empty passage list is not a model call.  Load or inference failures are
    raised as :class:`RerankerUnavailable` so the retrieval path can fall
    back to embedding order explicitly.
    """
    name = (model_name or DEFAULT_RERANK_MODEL).strip()
    texts = [str(passage or "") for passage in passages]
    if not texts:
        return []
    if not (query or "").strip():
        return [0.0 for _ in texts]

    model = get_cross_encoder(
        name, max_length=max_length, device=device, fp16=fp16, threads=threads)
    pairs = [(query, text) for text in texts]
    try:
        try:
            raw = model.predict(
                pairs,
                batch_size=max(1, int(batch_size)),
                show_progress_bar=False,
                convert_to_numpy=True,
            )
        except TypeError:
            # Older/minimal CrossEncoder stand-ins accept only the pairs.
            raw = model.predict(pairs)
    except Exception as exc:  # noqa: BLE001 — reported as unavailable
        raise RerankerUnavailable(
            f"reranker '{name}' failed to score {len(pairs)} pair(s): {exc}"
        ) from exc

    scores = _probabilities(raw)
    if len(scores) != len(texts):
        raise RerankerUnavailable(
            f"reranker '{name}' returned {len(scores)} score(s) for "
            f"{len(texts)} pair(s)")
    return scores
