"""Startup embedding prewarm: opt-out flag, model selection, and non-blocking."""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app as app_module  # noqa: E402,F401 — binds talos_src + engine roots


def test_prewarm_is_enabled_by_default_and_can_be_disabled(monkeypatch):
    monkeypatch.delenv("TALOS_PREWARM_EMBEDDINGS", raising=False)
    assert app_module._prewarm_embeddings_enabled() is True

    for value in ("0", "false", "no", "off"):
        monkeypatch.setenv("TALOS_PREWARM_EMBEDDINGS", value)
        assert app_module._prewarm_embeddings_enabled() is False

    for value in ("1", "true", "yes", "on"):
        monkeypatch.setenv("TALOS_PREWARM_EMBEDDINGS", value)
        assert app_module._prewarm_embeddings_enabled() is True


def test_prewarm_loads_the_configured_embedding_model(monkeypatch):
    calls = {}

    class FakeModel:
        def get_text_embedding(self, text):
            calls["probe"] = text
            return [0.0]

    def fake_get_embedding_model(name):
        calls["model"] = name
        return FakeModel()

    monkeypatch.setenv("TALOS_RAG_ENABLED", "true")
    monkeypatch.setenv("TALOS_RAG_EMBEDDING_MODEL", "test/prewarm-model")
    monkeypatch.setattr(
        "talos_src.core.rag.embeddings.get_embedding_model",
        fake_get_embedding_model,
    )

    app_module._prewarm_embeddings()

    assert calls == {"model": "test/prewarm-model", "probe": "warmup"}


def test_prewarm_skips_when_rag_is_disabled(monkeypatch):
    called = []
    monkeypatch.setenv("TALOS_RAG_ENABLED", "false")
    monkeypatch.setattr(
        "talos_src.core.rag.embeddings.get_embedding_model",
        lambda name: called.append(name),
    )

    app_module._prewarm_embeddings()

    assert called == []


def test_prewarm_startup_is_non_blocking_and_single_flight(monkeypatch):
    started = threading.Event()
    release = threading.Event()

    def fake_prewarm():
        started.set()
        release.wait(timeout=5)

    monkeypatch.delenv("TALOS_PREWARM_EMBEDDINGS", raising=False)
    monkeypatch.setattr(app_module, "_prewarm_embeddings", fake_prewarm)
    monkeypatch.setattr(app_module, "_PREWARM_THREAD", None)
    thread = None
    try:
        before = time.perf_counter()
        app_module._prewarm_embeddings_startup()
        elapsed = time.perf_counter() - before

        thread = app_module._PREWARM_THREAD
        assert elapsed < 0.2
        assert started.wait(timeout=2)
        assert thread is not None
        assert thread.name == "talos-embedding-prewarm"
        assert thread.is_alive()

        # A second startup call while the first load is running is a no-op.
        app_module._prewarm_embeddings_startup()
        assert app_module._PREWARM_THREAD is thread
    finally:
        release.set()
        if thread is not None:
            thread.join(timeout=2)
        app_module._PREWARM_THREAD = None


def test_prewarm_startup_does_not_spawn_when_disabled(monkeypatch):
    called = []
    monkeypatch.setenv("TALOS_PREWARM_EMBEDDINGS", "false")
    monkeypatch.setattr(
        app_module, "_prewarm_embeddings", lambda: called.append(True))
    monkeypatch.setattr(app_module, "_PREWARM_THREAD", None)

    app_module._prewarm_embeddings_startup()

    assert called == []
    assert app_module._PREWARM_THREAD is None
