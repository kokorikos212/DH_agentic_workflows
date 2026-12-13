"""Cross-encoder reranking: lazy load, normalization and gate integration.

The CrossEncoder itself is replaced at the loader seam: no checkpoint is
downloaded and no torch inference runs in the suite.
"""

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402,F401 — binds talos_src

from talos_src.core.rag import reranker, service  # noqa: E402
from talos_src.core.rag.schemas import (  # noqa: E402
    RetrievalContext,
    RetrievedChunk,
)
from talos_src.core.rag.settings import RagSettings  # noqa: E402
from talos_src.core.rag.trace import trace_for  # noqa: E402


@pytest.fixture(autouse=True)
def _clean_reranker():
    reranker.reset_rerankers()
    yield
    reranker.reset_rerankers()


class _FakeCrossEncoder:
    """Stands in for the model weights: returns a fixed prediction."""

    def __init__(self, output):
        self.output = output
        self.calls = []

    def predict(self, pairs, **kwargs):
        self.calls.append((list(pairs), dict(kwargs)))
        return self.output(pairs) if callable(self.output) else self.output


class _FakeStore:
    def __init__(self, chunks):
        self.chunks = list(chunks)
        self.search_calls = []

    def search(self, query, *, agent_id, top_k=None, topic="",
               political_party="", sitting_date=""):
        self.search_calls.append(top_k)
        return self.chunks[:top_k]

    def count(self, agent_id=""):
        return len(self.chunks)


def _chunk(chunk_id, score=0.5):
    return RetrievedChunk(
        chunk_id=chunk_id, agent_id="zoe", topic="Pensions", stance="for",
        text=f"stored record {chunk_id}", metadata={}, score=score)


def _settings(**overrides):
    values = dict(enabled=True, top_k=2, min_score=0.35,
                  rerank_enabled=True, rerank_model="test-reranker",
                  rerank_candidate_k=6)
    values.update(overrides)
    return RagSettings(**values)


# ── the reranker module ─────────────────────────────────────────────────────

def test_scores_are_sigmoid_normalized_and_stay_in_input_order(monkeypatch):
    model = _FakeCrossEncoder([2.0, -2.0, 0.0])
    monkeypatch.setattr(reranker, "_load_cross_encoder", lambda name, **kwargs: model)

    scores = reranker.rerank_scores("pension reform", ["a", "b", "c"])

    assert len(scores) == 3
    assert scores[0] > 0.5 > scores[1]
    assert scores[2] == pytest.approx(0.5)
    pairs = model.calls[0][0]
    assert [passage for _, passage in pairs] == ["a", "b", "c"]
    assert all(query == "pension reform" for query, _ in pairs)


def test_probability_matrix_uses_the_positive_class(monkeypatch):
    model = _FakeCrossEncoder([[0.05, 0.95], [0.80, 0.20]])
    monkeypatch.setattr(reranker, "_load_cross_encoder", lambda name, **kwargs: model)

    assert reranker.rerank_scores("q", ["a", "b"]) == pytest.approx(
        [0.95, 0.20])


def test_model_is_loaded_once_per_process(monkeypatch):
    loads = []
    model = _FakeCrossEncoder([0.7])

    def loader(name, **kwargs):
        loads.append(name)
        return model

    monkeypatch.setattr(reranker, "_load_cross_encoder", loader)

    reranker.rerank_scores("q", ["a"])
    reranker.rerank_scores("q", ["b"])

    assert loads == ["BAAI/bge-reranker-v2-m3"]
    assert reranker.get_cross_encoder() is model


def test_load_failure_is_reported_and_not_retried(monkeypatch):
    calls = []

    def loader(name, **kwargs):
        calls.append(name)
        raise OSError("checkpoint unavailable")

    monkeypatch.setattr(reranker, "_load_cross_encoder", loader)

    with pytest.raises(reranker.RerankerUnavailable, match="checkpoint"):
        reranker.rerank_scores("q", ["a"])
    with pytest.raises(reranker.RerankerUnavailable, match="checkpoint"):
        reranker.rerank_scores("q", ["a"])

    assert len(calls) == 1


def test_empty_inputs_never_load_the_model(monkeypatch):
    monkeypatch.setattr(
        reranker, "_load_cross_encoder",
        lambda name, **kwargs: pytest.fail("empty input must not load a checkpoint"))

    assert reranker.rerank_scores("q", []) == []
    assert reranker.rerank_scores("  ", ["a", "b"]) == [0.0, 0.0]


def test_rerank_settings_defaults_and_env_overrides(monkeypatch):
    for name in ("TALOS_RAG_RERANK_ENABLED", "TALOS_RAG_RERANK_MODEL",
                 "TALOS_RAG_CANDIDATE_K"):
        monkeypatch.delenv(name, raising=False)

    settings = RagSettings.from_env()
    assert settings.rerank_enabled is False
    assert settings.rerank_model == "BAAI/bge-reranker-v2-m3"
    assert settings.rerank_candidate_k == 8
    assert settings.rerank_batch_size == 8
    assert settings.rerank_max_length == 128
    assert settings.rerank_threads == 8
    assert settings.rerank_device == "auto"
    assert settings.rerank_min_score == 0.05

    monkeypatch.setenv("TALOS_RAG_RERANK_ENABLED", "true")
    monkeypatch.setenv("TALOS_RAG_RERANK_MODEL", "custom/reranker")
    monkeypatch.setenv("TALOS_RAG_CANDIDATE_K", "12")
    monkeypatch.setenv("TALOS_RAG_RERANK_BATCH_SIZE", "4")
    monkeypatch.setenv("TALOS_RAG_RERANK_MAX_LENGTH", "256")
    monkeypatch.setenv("TALOS_RAG_RERANK_THREADS", "6")
    monkeypatch.setenv("TALOS_RAG_RERANK_DEVICE", "cpu")
    monkeypatch.setenv("TALOS_RAG_RERANK_MIN_SCORE", "0.2")

    settings = RagSettings.from_env()
    assert settings.rerank_enabled is True
    assert settings.rerank_model == "custom/reranker"
    assert settings.rerank_candidate_k == 12
    assert settings.rerank_batch_size == 4
    assert settings.rerank_max_length == 256
    assert settings.rerank_threads == 6
    assert settings.rerank_device == "cpu"
    assert settings.rerank_min_score == 0.2


# ── service integration ─────────────────────────────────────────────────────

def test_search_memory_reranks_widened_candidates_and_slices(monkeypatch):
    store = _FakeStore([_chunk(f"c{index}", 0.9 - index * 0.1)
                        for index in range(8)])
    monkeypatch.setattr(service, "get_store", lambda path: store)
    seen = {}

    def fake_rerank(query, passages, *, model_name=None, batch_size=16,
                    **kwargs):
        seen.update(query=query, passages=passages, model=model_name)
        return [0.1, 0.2, 0.3, 0.4, 0.95, 0.5]

    monkeypatch.setattr(service, "rerank_scores", fake_rerank)

    context = service.search_memory(
        user_id="alice", agent_id="zoe", query="pensions", top_k=2,
        settings=_settings())

    assert store.search_calls == [6]
    assert [chunk.chunk_id for chunk in context.chunks] == ["c4", "c5"]
    assert [chunk.score for chunk in context.chunks] == [0.95, 0.5]
    assert [chunk.metadata["retrieval_score"] for chunk in context.chunks] == [
        0.5, 0.4]
    assert context.reranked is True
    assert context.rerank_reason == "applied"
    assert seen["query"] == "pensions"
    assert len(seen["passages"]) == 6
    assert seen["model"] == "test-reranker"


def test_reranker_failure_keeps_embedding_order(monkeypatch):
    store = _FakeStore([_chunk("c0", 0.9), _chunk("c1", 0.8),
                        _chunk("c2", 0.7)])
    monkeypatch.setattr(service, "get_store", lambda path: store)

    def unavailable(*args, **kwargs):
        raise reranker.RerankerUnavailable("offline")

    monkeypatch.setattr(service, "rerank_scores", unavailable)

    context = service.search_memory(
        user_id="alice", agent_id="zoe", query="pensions", top_k=2,
        settings=_settings())

    assert store.search_calls == [6]
    assert [chunk.chunk_id for chunk in context.chunks] == ["c0", "c1"]
    assert context.reranked is False
    assert context.rerank_reason == "unavailable"


def test_score_count_mismatch_keeps_embedding_order(monkeypatch):
    store = _FakeStore([_chunk("c0", 0.9), _chunk("c1", 0.8)])
    monkeypatch.setattr(service, "get_store", lambda path: store)
    monkeypatch.setattr(service, "rerank_scores",
                        lambda *args, **kwargs: [0.9])

    context = service.search_memory(
        user_id="alice", agent_id="zoe", query="pensions", top_k=2,
        settings=_settings())

    assert [chunk.chunk_id for chunk in context.chunks] == ["c0", "c1"]
    assert context.reranked is False
    assert context.rerank_reason == "score-count-mismatch"


def test_disabled_reranking_uses_the_requested_top_k(monkeypatch):
    store = _FakeStore([_chunk("c0"), _chunk("c1"), _chunk("c2")])
    monkeypatch.setattr(service, "get_store", lambda path: store)
    monkeypatch.setattr(
        service, "rerank_scores",
        lambda *args, **kwargs: pytest.fail("reranking is disabled"))

    context = service.search_memory(
        user_id="alice", agent_id="zoe", query="pensions", top_k=2,
        settings=_settings(rerank_enabled=False))

    assert store.search_calls == [2]
    assert [chunk.chunk_id for chunk in context.chunks] == ["c0", "c1"]
    assert context.reranked is False
    assert context.rerank_reason == "disabled"


def test_consult_gates_on_the_embedding_score_not_the_rerank_probability(
        monkeypatch):
    store = _FakeStore([_chunk("c0", 0.20), _chunk("c1", 0.10)])
    monkeypatch.setattr(service, "get_store", lambda path: store)
    monkeypatch.setattr(service, "rerank_scores",
                        lambda *args, **kwargs: [0.9, 0.8])

    context = service.consult(
        user_id="alice", agent_id="zoe", query="pensions",
        settings=_settings(top_k=2, rerank_candidate_k=4, min_score=0.35))

    assert store.search_calls == [4]
    assert context.reranked is True
    assert context.rerank_reason == "applied"
    assert context.reason == "low-relevance"
    assert context.used is False


def test_low_confidence_reranker_keeps_the_embedding_order(monkeypatch):
    store = _FakeStore([_chunk("c0", 0.90), _chunk("c1", 0.80)])
    monkeypatch.setattr(service, "get_store", lambda path: store)
    monkeypatch.setattr(service, "rerank_scores",
                        lambda *args, **kwargs: [0.02, 0.01])

    context = service.consult(
        user_id="alice", agent_id="zoe", query="pensions",
        settings=_settings(top_k=2, rerank_candidate_k=4, min_score=0.35))

    assert context.used is True
    assert context.reason == "retrieved"
    assert context.reranked is False
    assert context.rerank_reason == "below-floor"
    assert [chunk.chunk_id for chunk in context.chunks] == ["c0", "c1"]
    assert context.chunks[0].score == 0.90


def test_consult_gate_sees_candidates_the_reranker_did_not_keep(monkeypatch):
    store = _FakeStore([_chunk("c0", 0.20), _chunk("c1", 0.20),
                        _chunk("c2", 0.20), _chunk("c3", 0.90)])
    monkeypatch.setattr(service, "get_store", lambda path: store)
    monkeypatch.setattr(service, "rerank_scores",
                        lambda *args, **kwargs: [0.9, 0.8, 0.7, 0.1])

    context = service.consult(
        user_id="alice", agent_id="zoe", query="pensions",
        settings=_settings(top_k=2, rerank_candidate_k=4, min_score=0.35))

    assert context.used is True
    assert context.reranked is True
    assert context.rerank_reason == "applied"
    assert [chunk.chunk_id for chunk in context.chunks] == ["c0", "c1"]


def test_consult_retrieves_when_a_reranked_score_clears_the_floor(monkeypatch):
    store = _FakeStore([_chunk("c0", 0.9), _chunk("c1", 0.8)])
    monkeypatch.setattr(service, "get_store", lambda path: store)
    monkeypatch.setattr(service, "rerank_scores",
                        lambda *args, **kwargs: [0.2, 0.9])

    context = service.consult(
        user_id="alice", agent_id="zoe", query="pensions",
        settings=_settings(top_k=2, rerank_candidate_k=4, min_score=0.35))

    assert context.used is True
    assert context.reason == "retrieved"
    assert context.reranked is True
    assert context.rerank_reason == "applied"
    assert [chunk.chunk_id for chunk in context.chunks] == ["c1", "c0"]
    assert context.chunks[0].score == 0.9


def test_trace_records_whether_reranking_ran():
    context = RetrievalContext(
        agent_id="zoe", query="q", used=True, reranked=True)

    assert trace_for(context, via="automatic")["reranked"] is True
