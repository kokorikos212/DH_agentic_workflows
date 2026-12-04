"""RagSettings: the env-driven knobs of the persona-memory retrieval path.

Defaults must be local-first (no API calls) and enabled; every override is
read from a ``TALOS_RAG_*`` variable so a deployment can tune retrieval
without touching code. A malformed override names the variable that is wrong.
"""

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402,F401 — binds talos_src

from talos_src.core.rag.settings import RagSettings  # noqa: E402


def test_settings_defaults_are_multilingual_and_sentence_chunked(monkeypatch):
    for name in ("TALOS_RAG_EMBEDDING_MODEL", "TALOS_RAG_COLLECTION",
                 "TALOS_RAG_MIN_SCORE"):
        monkeypatch.delenv(name, raising=False)

    settings = RagSettings.from_env()

    assert settings.enabled is True
    assert settings.embedding_model == "BAAI/bge-m3"
    assert settings.collection == "persona_memory"
    assert settings.top_k == 4
    assert settings.min_score == 0.35
    assert settings.embedding_dim is None
    assert settings.max_chunk_chars >= 100
    assert settings.min_token_capital > 0
    assert settings.token_capital > settings.min_token_capital
    assert settings.trace_max_chunk_chars == 4000
    assert settings.max_tool_calls == 4
    assert settings.chunk_target_words == 160
    assert settings.chunk_overlap_words == 30
    assert settings.chunk_min_words == 35
    assert settings.chunk_max_words == 200


def test_settings_read_env_overrides(monkeypatch):
    monkeypatch.setenv("TALOS_RAG_ENABLED", "0")
    monkeypatch.setenv("TALOS_RAG_TOP_K", "2")
    monkeypatch.setenv("TALOS_RAG_MIN_SCORE", "0.5")
    monkeypatch.setenv("TALOS_RAG_EMBEDDING_MODEL", "BAAI/bge-m3")
    monkeypatch.setenv("TALOS_RAG_COLLECTION", "other_memory")
    monkeypatch.setenv("TALOS_RAG_TRACE_MAX_CHUNK_CHARS", "2000")
    monkeypatch.setenv("TALOS_RAG_MAX_TOOL_CALLS", "2")

    settings = RagSettings.from_env()

    assert settings.enabled is False
    assert settings.top_k == 2
    assert settings.min_score == 0.5
    assert settings.embedding_model == "BAAI/bge-m3"
    assert settings.collection == "other_memory"
    assert settings.trace_max_chunk_chars == 2000
    assert settings.max_tool_calls == 2


def test_settings_refuse_a_non_numeric_override(monkeypatch):
    monkeypatch.setenv("TALOS_RAG_TOP_K", "many")

    with pytest.raises(ValueError, match="TALOS_RAG_TOP_K"):
        RagSettings.from_env()


def test_settings_clamp_top_k_to_a_sane_range(monkeypatch):
    monkeypatch.setenv("TALOS_RAG_TOP_K", "99")

    assert RagSettings.from_env().top_k == 10


def test_settings_read_embedding_dimension_and_chunk_overrides(monkeypatch):
    monkeypatch.setenv("TALOS_RAG_EMBEDDING_DIM", "1024")
    monkeypatch.setenv("TALOS_RAG_CHUNK_TARGET_WORDS", "120")
    monkeypatch.setenv("TALOS_RAG_CHUNK_OVERLAP_WORDS", "20")
    monkeypatch.setenv("TALOS_RAG_CHUNK_MIN_WORDS", "25")
    monkeypatch.setenv("TALOS_RAG_CHUNK_MAX_WORDS", "180")

    settings = RagSettings.from_env()

    assert settings.embedding_dim == 1024
    assert settings.chunk_target_words == 120
    assert settings.chunk_overlap_words == 20
    assert settings.chunk_min_words == 25
    assert settings.chunk_max_words == 180


def test_settings_refuse_an_overlap_as_large_as_the_window():
    with pytest.raises(ValueError, match="overlap"):
        RagSettings(chunk_target_words=160, chunk_overlap_words=160)
