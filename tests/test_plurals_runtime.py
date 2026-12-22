"""Plurals runtime timeout/retry behaviour for long model responses."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import importlib.util  # noqa: E402

if "talos_src" not in sys.modules:
    spec = importlib.util.spec_from_file_location(
        "talos_src", _ROOT / "src" / "__init__.py",
        submodule_search_locations=[str(_ROOT / "src")])
    module = importlib.util.module_from_spec(spec)
    sys.modules["talos_src"] = module
    spec.loader.exec_module(module)

from talos_src.core import plurals_runtime as rt  # noqa: E402
from talos_src.core.plurals_runtime import (  # noqa: E402
    BackendError,
    OpenAICompatibleBackend,
)


def _install_fake_openai(monkeypatch, error_name: str):
    state: dict = {}

    class BadRequestError(Exception):
        pass

    class AuthenticationError(Exception):
        pass

    class RateLimitError(Exception):
        pass

    class APIConnectionError(Exception):
        pass

    class APITimeoutError(Exception):
        pass

    class InternalServerError(Exception):
        pass

    class APIStatusError(Exception):
        pass

    error_cls = {
        "APITimeoutError": APITimeoutError,
        "APIConnectionError": APIConnectionError,
    }[error_name]

    class FakeCompletions:
        def __init__(self):
            self.calls = []

        def create(self, **kwargs):
            self.calls.append(kwargs)
            raise error_cls("Request timed out.")

    class FakeOpenAI:
        def __init__(self, **kwargs):
            self.chat = types.SimpleNamespace(
                completions=FakeCompletions())
            self.models = types.SimpleNamespace(list=lambda: [])
            state["client"] = self

    module = types.ModuleType("openai")
    module.OpenAI = FakeOpenAI
    for name, cls in {
        "BadRequestError": BadRequestError,
        "AuthenticationError": AuthenticationError,
        "RateLimitError": RateLimitError,
        "APIConnectionError": APIConnectionError,
        "APITimeoutError": APITimeoutError,
        "InternalServerError": InternalServerError,
        "APIStatusError": APIStatusError,
    }.items():
        setattr(module, name, cls)
    monkeypatch.setitem(sys.modules, "openai", module)
    return state


def test_timeout_is_not_retried_and_reports_configured_budget(monkeypatch):
    state = _install_fake_openai(monkeypatch, "APITimeoutError")
    sleeps: list[float] = []
    monkeypatch.setattr(rt.time, "sleep", lambda delay: sleeps.append(delay))
    backend = OpenAICompatibleBackend(
        model="qwen-long", base_url="http://127.0.0.1:8000/v1",
        api_key="test", timeout=600, max_retries=2)

    with pytest.raises(BackendError) as excinfo:
        backend.complete(messages=[{"role": "user", "content": "hi"}])

    assert "timed out after 600s" in str(excinfo.value)
    assert len(state["client"].chat.completions.calls) == 1
    assert sleeps == []


def test_connection_error_still_retries(monkeypatch):
    state = _install_fake_openai(monkeypatch, "APIConnectionError")
    monkeypatch.setattr(rt.time, "sleep", lambda delay: None)
    backend = OpenAICompatibleBackend(
        model="qwen-long", base_url="http://127.0.0.1:8000/v1",
        api_key="test", timeout=30, max_retries=1)

    with pytest.raises(BackendError) as excinfo:
        backend.complete(messages=[{"role": "user", "content": "hi"}])

    assert "after 2 attempts" in str(excinfo.value)
    assert len(state["client"].chat.completions.calls) == 2


def _install_streaming_openai(monkeypatch):
    state: dict = {}

    class BadRequestError(Exception):
        pass

    class AuthenticationError(Exception):
        pass

    class RateLimitError(Exception):
        pass

    class APIConnectionError(Exception):
        pass

    class APITimeoutError(Exception):
        pass

    class InternalServerError(Exception):
        pass

    class APIStatusError(Exception):
        pass

    class FakeCompletions:
        def __init__(self):
            self.calls = []

        def create(self, **kwargs):
            self.calls.append(kwargs)
            return iter([
                types.SimpleNamespace(
                    model="qwen-stream",
                    usage=None,
                    choices=[types.SimpleNamespace(
                        delta=types.SimpleNamespace(content='{"claims":'),
                        finish_reason=None)]),
                types.SimpleNamespace(
                    model="qwen-stream",
                    usage=None,
                    choices=[types.SimpleNamespace(
                        delta=types.SimpleNamespace(content=" []}"),
                        finish_reason="stop")]),
                types.SimpleNamespace(
                    model="qwen-stream",
                    usage=types.SimpleNamespace(
                        model_dump=lambda: {"completion_tokens": 2}),
                    choices=[]),
            ])

    class FakeOpenAI:
        def __init__(self, **kwargs):
            self.chat = types.SimpleNamespace(
                completions=FakeCompletions())
            self.models = types.SimpleNamespace(list=lambda: [])
            state["client"] = self

    module = types.ModuleType("openai")
    module.OpenAI = FakeOpenAI
    for name, cls in {
        "BadRequestError": BadRequestError,
        "AuthenticationError": AuthenticationError,
        "RateLimitError": RateLimitError,
        "APIConnectionError": APIConnectionError,
        "APITimeoutError": APITimeoutError,
        "InternalServerError": InternalServerError,
        "APIStatusError": APIStatusError,
    }.items():
        setattr(module, name, cls)
    monkeypatch.setitem(sys.modules, "openai", module)
    return state


def test_streaming_accumulates_chunks_and_usage(monkeypatch):
    state = _install_streaming_openai(monkeypatch)
    backend = OpenAICompatibleBackend(
        model="qwen-stream", base_url="http://127.0.0.1:8000/v1",
        api_key="test", timeout=180, max_retries=1)

    result = backend.complete(messages=[{"role": "user", "content": "hi"}])

    assert result.content == '{"claims": []}'
    assert result.finish_reason == "stop"
    assert result.usage == {"completion_tokens": 2}
    call = state["client"].chat.completions.calls[0]
    assert call["stream"] is True
    assert call["stream_options"] == {"include_usage": True}
