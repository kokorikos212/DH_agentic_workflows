"""Multi-user concurrency: one store, one model, one JSONL file.

These tests fire six threads at the three places a second browser tab used to
break: the embedded Qdrant store, the lazily loaded models, and the append-only
telemetry/audit JSONL files.  They use the same real store and real MiniLM
checkpoint as the rest of the suite (conftest pins the small model), with the
heavy bge-m3 path replaced by counting fakes only where the test is about the
singleton registry itself.

Everything is offline and uses ``tmp_path``; the MCP audit writer is exercised
through the shared :mod:`talos_src.core.jsonl` appender with a
``logs/telemetry_bus.jsonl`` path.
"""

from __future__ import annotations

import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, List

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402,F401 — binds the talos_src alias

from talos_src.core import runtime  # noqa: E402
from talos_src.core.jsonl import append_jsonl, read_jsonl  # noqa: E402
from talos_src.core.parliament import nlp_analyzer  # noqa: E402
from talos_src.core.parliament import europarl_client  # noqa: E402
from talos_src.core.parliament.nlp_analyzer import (  # noqa: E402
    extract_entities,
)
from talos_src.core.parliament.workspaces import (  # noqa: E402
    create_or_select_researcher_workspace,
)
from talos_src.core.rag import embeddings, reranker  # noqa: E402
from talos_src.core.rag.schemas import MemoryChunk  # noqa: E402
from talos_src.core.rag.vector_store import (  # noqa: E402
    PersonaMemoryStore,
    get_store,
    reset_stores,
)

DATA = Path(__file__).parent / "data" / "dummy_persona_stances.json"
WORKERS = 6


def _chunks() -> List[MemoryChunk]:
    return [MemoryChunk.model_validate(item)
            for item in json.loads(DATA.read_text(encoding="utf-8"))]


def _run_concurrently(workers: int,
                      operation: Callable[[int], Any]) -> List[Any]:
    """Run *operation* in *workers* threads released by one barrier."""
    barrier = threading.Barrier(workers)

    def wrapped(index: int) -> Any:
        barrier.wait(timeout=10)
        return operation(index)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(wrapped, index) for index in range(workers)]
        return [future.result(timeout=120) for future in futures]


# ── CPU thread budget ───────────────────────────────────────────────────────


def test_thread_budget_honours_explicit_overrides(monkeypatch):
    monkeypatch.setenv("TALOS_TORCH_THREADS", "3")
    assert runtime.configured_threads() == 3
    monkeypatch.delenv("TALOS_TORCH_THREADS")
    monkeypatch.setenv("TORCH_NUM_THREADS", "2")
    assert runtime.configured_threads() == 2
    monkeypatch.delenv("TORCH_NUM_THREADS")
    monkeypatch.setenv("OMP_NUM_THREADS", "5")
    assert runtime.configured_threads() == 5


# ── Embedded Qdrant: one client per path ────────────────────────────────────


def test_six_threads_share_one_store_and_search_cleanly(tmp_path):
    path = tmp_path / "rag" / "qdrant"
    reset_stores()
    try:
        store = get_store(path)
        chunks = [chunk for chunk in _chunks()
                  if chunk.agent_id == "dr_eleanor_vance"]
        store.replace_agent("dr_eleanor_vance", chunks)

        def search(_index: int):
            hits = store.search(
                "public funding must follow the evidence",
                agent_id="dr_eleanor_vance", top_k=4)
            return [hit.chunk_id for hit in hits]

        results = _run_concurrently(WORKERS, search)

        assert all(results)
        assert all(ids == results[0] for ids in results)
        assert get_store(path) is store
        assert get_store(path)._lock is store._lock
    finally:
        reset_stores()


def test_direct_store_reuses_the_registered_path_lock(tmp_path):
    path = tmp_path / "rag" / "qdrant"
    reset_stores()
    direct = PersonaMemoryStore(path)
    cached = get_store(path)
    try:
        assert direct is not cached
        assert direct._lock is cached._lock
    finally:
        direct.close()
        reset_stores()


# ── Model singletons: one load, one object ──────────────────────────────────


def test_embedding_loader_runs_once_under_six_threads(monkeypatch):
    calls: List[str] = []
    calls_lock = threading.Lock()

    def fake_loader(name: str) -> Any:
        with calls_lock:
            calls.append(name)
        time.sleep(0.05)
        return object()

    monkeypatch.setattr(embeddings, "_load_embedding_model", fake_loader)
    model_name = "test/fake-singleton-embedding"

    models = _run_concurrently(
        WORKERS, lambda _index: embeddings.get_embedding_model(model_name))

    try:
        assert calls == [model_name]
        assert len({id(model) for model in models}) == 1
    finally:
        embeddings._MODELS.pop(model_name, None)


def test_reranker_loader_runs_once_under_six_threads(monkeypatch):
    calls: List[str] = []
    calls_lock = threading.Lock()

    def fake_loader(name: str, **kwargs: Any) -> Any:
        with calls_lock:
            calls.append(name)
        time.sleep(0.05)
        return object()

    monkeypatch.setattr(reranker, "_load_cross_encoder", fake_loader)
    model_name = "test/fake-singleton-reranker"

    models = _run_concurrently(
        WORKERS, lambda _index: reranker.get_cross_encoder(model_name))

    try:
        assert calls == [model_name]
        assert len({id(model) for model in models}) == 1
    finally:
        reranker.reset_rerankers()


def test_stanza_pipeline_loads_once_under_six_threads(monkeypatch):
    calls: List[str] = []
    calls_lock = threading.Lock()

    def fake_loader(language: str) -> Any:
        with calls_lock:
            calls.append(language)
        time.sleep(0.05)
        return object()

    nlp_analyzer.reset_stanza_ner_pipelines()
    monkeypatch.setattr(nlp_analyzer, "_load_stanza_pipeline", fake_loader)

    pipelines = _run_concurrently(
        WORKERS, lambda _index: nlp_analyzer._get_stanza_pipeline("el"))

    try:
        assert calls == ["el"]
        assert len({id(pipeline) for pipeline in pipelines}) == 1
    finally:
        nlp_analyzer.reset_stanza_ner_pipelines()


# ── NER: deterministic under concurrency ────────────────────────────────────


GREEK_TEXT = (
    "Ο κ. Γιώργος Παπανδρέου μίλησε στην Ευρωπαϊκή Ένωση για τον "
    "νόμο 1234/2020 και το 45% των πολιτών. Η Αθήνα απέχει από τις "
    "Βρυξέλλες."
)


def test_concurrent_entity_extraction_returns_identical_spans():
    def extract(_index: int):
        spans = extract_entities(GREEK_TEXT, use_stanza=False)
        return [(span.label, span.text, span.start, span.end)
                for span in spans]

    results = _run_concurrently(WORKERS, extract)

    assert all(results)
    assert all(result == results[0] for result in results)


# ── JSONL: no interleaved or torn lines ─────────────────────────────────────


def test_six_threads_append_parseable_jsonl_lines(tmp_path):
    path = tmp_path / "logs" / "telemetry_bus.jsonl"
    per_thread = 100

    def writer(index: int) -> int:
        for number in range(per_thread):
            append_jsonl(path, {
                "session": "session_alice",
                "worker": index,
                "seq": number,
                "payload": "x" * 40,
            })
        return per_thread

    counts = _run_concurrently(WORKERS, writer)

    assert sum(counts) == WORKERS * per_thread
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == WORKERS * per_thread
    records = [json.loads(line) for line in lines]
    keys = {(record["worker"], record["seq"]) for record in records}
    assert len(keys) == WORKERS * per_thread
    assert all(record["session"] == "session_alice" for record in records)
    assert len(read_jsonl(path)) == WORKERS * per_thread


# ── EP API pacing: one process-wide window ──────────────────────────────────


def test_ep_request_slots_are_shared_between_clients(monkeypatch):
    clock = {"now": 1_000.0}
    sleeps: List[float] = []

    def fake_monotonic() -> float:
        return clock["now"]

    def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        clock["now"] += seconds

    monkeypatch.setattr(europarl_client.time, "monotonic", fake_monotonic)
    monkeypatch.setattr(europarl_client.time, "sleep", fake_sleep)
    monkeypatch.setenv("TALOS_EP_RATE_WINDOW_SEC", "300")
    monkeypatch.setenv("TALOS_EP_RATE_WINDOW_MAX", "10000")
    europarl_client.reset_request_pacing()
    try:
        europarl_client._reserve_request_slot(0.65)
        europarl_client._reserve_request_slot(0.65)
        assert sleeps == [pytest.approx(0.65)]
    finally:
        europarl_client.reset_request_pacing()


def test_ep_sliding_window_caps_the_process(monkeypatch):
    clock = {"now": 2_000.0}
    sleeps: List[float] = []

    def fake_monotonic() -> float:
        return clock["now"]

    def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        clock["now"] += seconds

    monkeypatch.setattr(europarl_client.time, "monotonic", fake_monotonic)
    monkeypatch.setattr(europarl_client.time, "sleep", fake_sleep)
    monkeypatch.setenv("TALOS_EP_RATE_WINDOW_SEC", "30")
    monkeypatch.setenv("TALOS_EP_RATE_WINDOW_MAX", "2")
    europarl_client.reset_request_pacing()
    try:
        europarl_client._reserve_request_slot(0)
        europarl_client._reserve_request_slot(0)
        europarl_client._reserve_request_slot(0)
        assert sleeps == [pytest.approx(30.0)]
    finally:
        europarl_client.reset_request_pacing()


# ── Researcher workspace isolation ─────────────────────────────────────────


def test_researcher_workspaces_are_isolated_and_reused(tmp_path):
    first = create_or_select_researcher_workspace(
        "Maria gender session", user_id="alice", root=tmp_path,
        shared_baseline="gender_immigration_shared")
    second = create_or_select_researcher_workspace(
        "Maria gender session", user_id="alice", root=tmp_path,
        shared_baseline="gender_immigration_shared")

    project = Path(first["project_dir"])
    assert project == (tmp_path / "data" / "projects"
                       / "session_maria-gender-session")
    assert project.is_dir()
    assert (project / "workspace.json").is_file()
    assert first["created"] is True
    assert second["created"] is False
    assert first["created_at"] == second["created_at"]
    assert first["shared_baseline"].endswith("gender_immigration_shared")
    assert first["baseline_read_only"] is True
    assert first["user_id"] == "alice"
    assert first["agent_library"].endswith(
        str(Path("data") / "users" / "alice" / "agents"))

    other = create_or_select_researcher_workspace(
        "Nikos session", user_id="alice", root=tmp_path)
    assert other["project_dir"] != first["project_dir"]
