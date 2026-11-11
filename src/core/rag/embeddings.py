"""The local SentenceTransformer, loaded once per process.

LlamaIndex's ``HuggingFaceEmbedding`` defaults its ``cache_folder`` to
``~/.cache/llama_index``; this project already keeps its Hugging Face
checkpoints under ``HF_HUB_CACHE`` (``~/.cache/huggingface/hub``). Passing
the constant keeps the cached MiniLM copy in use instead of downloading it
again. Imports are deferred so importing the app never pays for torch.
"""

from __future__ import annotations

import threading
from typing import Any, Dict

_MODELS: Dict[str, Any] = {}
_LOCK = threading.Lock()


class EmbeddingUnavailable(RuntimeError):
    """The local embedding model could not be loaded."""


def get_embedding_model(model_name: str) -> Any:
    """Return a process-wide ``HuggingFaceEmbedding`` for ``model_name``."""
    with _LOCK:
        cached = _MODELS.get(model_name)
        if cached is not None:
            return cached
        try:
            from huggingface_hub.constants import HF_HUB_CACHE
            from llama_index.embeddings.huggingface import HuggingFaceEmbedding

            model = HuggingFaceEmbedding(
                model_name=model_name,
                device="cpu",
                show_progress_bar=False,
                cache_folder=HF_HUB_CACHE,
            )
        except Exception as exc:
            raise EmbeddingUnavailable(
                f"could not load embedding model '{model_name}': {exc}"
            ) from exc
        _MODELS[model_name] = model
        return model
