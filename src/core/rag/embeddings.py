"""The local SentenceTransformer, loaded once per process.

LlamaIndex's ``HuggingFaceEmbedding`` defaults its ``cache_folder`` to
``~/.cache/llama_index``; this project already keeps its Hugging Face
checkpoints under ``HF_HUB_CACHE`` (``~/.cache/huggingface/hub``). Passing
the constant reuses the cached bge-m3 (or MiniLM) copy instead of
downloading it again. The dimension is answered from a small table where
possible, so a count or collection check does not load the model; imports
are deferred so importing the app never pays for torch.
"""

from __future__ import annotations

import os
import threading
from typing import Any, Dict, Optional

from ..runtime import apply_torch_threads

_MODELS: Dict[str, Any] = {}
#: One load lock per checkpoint.  A process-wide lock would also serialise a
#: MiniLM test helper behind a bge-m3 load; per-name locks keep unrelated
#: models independent while still guaranteeing a single load per name.
_LOAD_LOCKS: Dict[str, threading.Lock] = {}
_REGISTRY_LOCK = threading.RLock()

#: Dimensions of the checkpoints this project actually ships with.  Knowing
#: them lets a fresh Qdrant collection be created with the right vector size
#: without loading the model just to probe it (``PersonaMemoryStore.count``
#: must stay a cheap filesystem read).
KNOWN_EMBEDDING_DIMENSIONS: Dict[str, int] = {
    "BAAI/bge-m3": 1024,
    "sentence-transformers/all-MiniLM-L6-v2": 384,
    "ibm-granite/granite-embedding-311m-multilingual-r2": 768,
    "ibm-granite/granite-embedding-97m-multilingual-r2": 384,
}

_DEFAULT_EMBED_BATCH_SIZE = 16


class EmbeddingUnavailable(RuntimeError):
    """The local embedding model could not be loaded."""


def known_embedding_dimension(model_name: str) -> Optional[int]:
    """The dimension for a checkpoint we ship, or ``None`` for an unknown one."""
    return KNOWN_EMBEDDING_DIMENSIONS.get((model_name or "").strip())


def embedding_dimension(model_name: str, *,
                        override: Optional[int] = None,
                        probe: bool = False) -> Optional[int]:
    """Resolve a model's vector size.

    An explicit override wins; otherwise a known checkpoint is answered from
    the table.  ``probe=True`` loads an unknown model and asks its
    ``SentenceTransformer`` wrapper (falling back to a one-text embedding),
    which is only appropriate on the ingestion/query path, never on a count.
    """
    if override is not None:
        return int(override)
    known = known_embedding_dimension(model_name)
    if known is not None or not probe:
        return known
    model = get_embedding_model(model_name)
    wrapper = getattr(model, "_model", None)
    getter = getattr(wrapper, "get_sentence_embedding_dimension", None)
    if callable(getter):
        value = getter()
        if value:
            return int(value)
    return len(model.get_text_embedding("dimension probe"))


def _load_embedding_model(model_name: str) -> Any:
    """Import and load the checkpoint; a seam tests replace with a fake.

    Imports stay inside the function so importing the RAG package never pays
    for torch.  ``apply_torch_threads`` is called after the import because
    sentence-transformers is what pulls torch into the process.
    """
    from huggingface_hub.constants import HF_HUB_CACHE
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding

    batch_size = int(os.environ.get(
        "TALOS_RAG_EMBED_BATCH_SIZE", _DEFAULT_EMBED_BATCH_SIZE))
    model = HuggingFaceEmbedding(
        model_name=model_name,
        device="cpu",
        show_progress_bar=False,
        cache_folder=HF_HUB_CACHE,
        embed_batch_size=max(1, batch_size),
    )
    # The import above pulled torch into the process; apply the budget now.
    apply_torch_threads()
    return model


def _load_lock(model_name: str) -> threading.Lock:
    with _REGISTRY_LOCK:
        lock = _LOAD_LOCKS.get(model_name)
        if lock is None:
            lock = threading.Lock()
            _LOAD_LOCKS[model_name] = lock
        return lock


def get_embedding_model(model_name: str) -> Any:
    """Return a process-wide ``HuggingFaceEmbedding`` for ``model_name``.

    Double-checked: the fast path is a lock-free dict read, and only the
    first caller for a checkpoint takes its load lock.  A second request that
    arrives while the first is still downloading/allocating waits and then
    receives the same object, so two browser tabs can never allocate two
    copies of a ~2.2 GB checkpoint.
    """
    name = (model_name or "").strip()
    cached = _MODELS.get(name)
    if cached is not None:
        return cached
    with _load_lock(name):
        cached = _MODELS.get(name)
        if cached is not None:
            return cached
        try:
            model = _load_embedding_model(name)
        except EmbeddingUnavailable:
            raise
        except Exception as exc:
            raise EmbeddingUnavailable(
                f"could not load embedding model '{name}': {exc}"
            ) from exc
        _MODELS[name] = model
        return model


def reset_embedding_models() -> None:
    """Forget loaded checkpoints (tests, reconfiguration).

    Load locks are intentionally kept: a reset racing a live load must not
    hand two threads two different locks for the same checkpoint.
    """
    with _REGISTRY_LOCK:
        _MODELS.clear()
