"""The embedding model is local, cached on disk, and loaded once.

This exercises the real checkpoint from the Hugging Face cache — no network,
no provider. The model name must be identical to the store's default so the
dimension asserted here is the dimension the Qdrant collection is built with.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402,F401 — binds talos_src

from talos_src.core.rag.embeddings import (  # noqa: E402
    embedding_dimension,
    get_embedding_model,
    known_embedding_dimension,
)

MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def test_known_multilingual_dimensions_are_answered_without_loading():
    assert known_embedding_dimension("BAAI/bge-m3") == 1024
    assert known_embedding_dimension(MODEL) == 384
    assert known_embedding_dimension(
        "ibm-granite/granite-embedding-311m-multilingual-r2") == 768
    assert embedding_dimension("BAAI/bge-m3") == 1024
    assert embedding_dimension("unknown/model") is None
    assert embedding_dimension("BAAI/bge-m3", override=512) == 512


def test_the_cached_model_loads_once_and_emits_384_dimensions():
    first = get_embedding_model(MODEL)
    second = get_embedding_model(MODEL)

    assert first is second
    vector = first.get_text_embedding("education budget")
    assert len(vector) == 384


def test_different_texts_embed_differently():
    model = get_embedding_model(MODEL)

    budget = model.get_text_embedding("the education budget")
    tax = model.get_text_embedding("the flat-tax amendment")

    assert budget != tax
