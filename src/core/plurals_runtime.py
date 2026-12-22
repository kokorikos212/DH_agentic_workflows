"""Shared in-process runtime for Plurals agents.

Plurals 0.7 imports LiteLLM, which is intentionally not installed in the lab
venv because its dependency range can move the pinned OpenAI/httpx/pydantic
versions.  This module injects a minimal LiteLLM-compatible ``completion``
object before ``plurals`` is imported and routes it to an explicit backend:

* :class:`OpenAICompatibleBackend` talks to the local vLLM server through the
  already-pinned ``openai`` client;
* :class:`CallableBackend` lets tests supply deterministic responses without
  touching the network.

The active backend is process-global, mirroring ``litellm.completion``.  Call
:func:`activate_backend` before constructing/running Plurals agents.
"""

from __future__ import annotations

import re
import sys
import threading
import time
import types
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional

_THINK_BLOCK = re.compile(
    r"<think\b[^>]*>(.*?)</think\s*>", re.IGNORECASE | re.DOTALL)
_THINK_OPEN = re.compile(r"<think\b[^>]*>", re.IGNORECASE)


class BackendError(ValueError):
    """The completion backend could not produce a usable response."""


def strip_think_blocks(text: str) -> str:
    """Remove inline reasoning blocks so they never enter JSON or scoring."""

    clean = _THINK_BLOCK.sub("", str(text or ""))
    opener = _THINK_OPEN.search(clean)
    if opener is not None:
        clean = clean[:opener.start()]
    return clean.strip()


@dataclass
class CompletionResult:
    content: str
    reasoning: str = ""
    finish_reason: Optional[str] = None
    usage: Optional[Dict[str, Any]] = None
    call_id: int = 0


class BaseBackend:
    """Minimal completion interface consumed by the in-process shim."""

    model: str = ""

    def complete(self, *, model: Optional[str] = None, messages=None,
                 **params: Any) -> CompletionResult:
        raise NotImplementedError


class CallableBackend(BaseBackend):
    """Deterministic backend for tests.

    ``responder`` receives ``(messages, params)`` and returns either a string
    or a :class:`CompletionResult`.
    """

    def __init__(self, responder: Callable[
        [List[Dict[str, str]], Dict[str, Any]], Any], model: str = "callable"):
        self.responder = responder
        self.model = model
        self.calls: List[Dict[str, Any]] = []

    def complete(self, *, model: Optional[str] = None, messages=None,
                 **params: Any) -> CompletionResult:
        normalized = [
            {"role": str(message.get("role", "user")),
             "content": str(message.get("content", ""))}
            for message in (messages or [])
        ]
        self.calls.append({"model": model or self.model, "messages": normalized,
                           "params": dict(params)})
        result = self.responder(normalized, dict(params))
        if isinstance(result, CompletionResult):
            return result
        content = strip_think_blocks(str(result))
        if not content:
            raise BackendError("callable backend returned no visible content")
        return CompletionResult(content=content)


def _usage_dict(usage_obj: Any) -> Dict[str, Any]:
    if usage_obj is None:
        return {}
    try:
        return dict(usage_obj.model_dump())
    except Exception:
        return {
            "prompt_tokens": getattr(usage_obj, "prompt_tokens", None),
            "completion_tokens": getattr(usage_obj, "completion_tokens", None),
            "total_tokens": getattr(usage_obj, "total_tokens", None),
        }


def _consume_completion(response: Any) -> Dict[str, Any]:
    """Read either a ChatCompletion object or an SSE stream of chunks."""

    choices = getattr(response, "choices", None)
    if choices:
        choice = choices[0]
        message = getattr(choice, "message", None)
        return {
            "content": str(getattr(message, "content", "") or ""),
            "reasoning": str(
                getattr(message, "reasoning_content", None)
                or getattr(message, "reasoning", None)
                or ""),
            "finish_reason": getattr(choice, "finish_reason", None),
            "usage": _usage_dict(getattr(response, "usage", None)),
            "model_returned": getattr(response, "model", None),
        }

    content_parts: List[str] = []
    reasoning_parts: List[str] = []
    finish_reason: Optional[str] = None
    usage: Dict[str, Any] = {}
    model_returned: Optional[str] = None
    for chunk in response:
        returned = getattr(chunk, "model", None)
        if returned:
            model_returned = returned
        usage_obj = getattr(chunk, "usage", None)
        if usage_obj is not None:
            usage = _usage_dict(usage_obj)
        choices = getattr(chunk, "choices", None) or []
        if not choices:
            continue
        choice = choices[0]
        if getattr(choice, "finish_reason", None):
            finish_reason = choice.finish_reason
        delta = getattr(choice, "delta", None)
        if delta is None:
            continue
        piece = getattr(delta, "content", None)
        if isinstance(piece, str):
            content_parts.append(piece)
        reasoning_piece = (
            getattr(delta, "reasoning_content", None)
            or getattr(delta, "reasoning", None))
        if isinstance(reasoning_piece, str):
            reasoning_parts.append(reasoning_piece)
    return {
        "content": "".join(content_parts),
        "reasoning": "".join(reasoning_parts),
        "finish_reason": finish_reason,
        "usage": usage,
        "model_returned": model_returned,
    }


class OpenAICompatibleBackend(BaseBackend):
    """OpenAI-compatible chat completions (local vLLM by default)."""

    def __init__(self, *, model: str, base_url: str, api_key: str = "local-no-key",
                 timeout: float = 240.0, max_retries: int = 2,
                 enable_thinking: bool = False, stream: bool = True):
        import openai

        self._openai = openai
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout
        self.max_retries = max(0, max_retries)
        self.enable_thinking = enable_thinking
        self.stream = stream
        self._disable_chat_template_kwargs = False
        self._disable_stream_options = False
        self.client = openai.OpenAI(
            api_key=api_key, base_url=self.base_url,
            timeout=timeout, max_retries=0)
        self._lock = threading.Lock()
        self._counter = 0
        self.calls: List[Dict[str, Any]] = []

    def list_models(self) -> List[str]:
        response = self.client.models.list()
        return [str(item.id) for item in getattr(response, "data", [])]

    def complete(self, *, model: Optional[str] = None, messages=None,
                 **params: Any) -> CompletionResult:
        if not messages:
            raise BackendError("completion requires at least one message")
        request_model = str(model or self.model)
        if not request_model:
            raise BackendError("no model id configured")
        normalized = [
            {"role": str(message.get("role", "user")),
             "content": str(message.get("content", ""))}
            for message in messages
        ]
        kwargs: Dict[str, Any] = {
            "model": request_model,
            "messages": normalized,
        }
        for key in ("temperature", "max_tokens", "top_p", "seed", "stop",
                    "presence_penalty", "frequency_penalty"):
            if params.get(key) is not None:
                kwargs[key] = params[key]
        repetition = params.get("repetition_penalty")

        def _build_extra_body() -> Optional[Dict[str, Any]]:
            extra: Dict[str, Any] = {}
            if repetition is not None:
                extra["repetition_penalty"] = float(repetition)
            if not self._disable_chat_template_kwargs:
                extra["chat_template_kwargs"] = {
                    "enable_thinking": self.enable_thinking}
            return extra or None

        use_extra = not self._disable_chat_template_kwargs
        extra_body = _build_extra_body()
        if extra_body:
            kwargs["extra_body"] = extra_body
        if self.stream:
            kwargs["stream"] = True
            if not self._disable_stream_options:
                kwargs["stream_options"] = {"include_usage": True}

        attempts = self.max_retries + 1
        last_error: Optional[Exception] = None
        with self._lock:
            self._counter += 1
            call_id = self._counter
        started = time.perf_counter()
        for attempt in range(attempts):
            try:
                response = self.client.chat.completions.create(**kwargs)
                completed = _consume_completion(response)
                raw_content = str(completed["content"] or "")
                reasoning_extra = str(completed["reasoning"] or "")
                finish_reason = completed["finish_reason"]
                content = strip_think_blocks(raw_content)
                if not content:
                    raise BackendError(
                        "model returned no visible content after stripping "
                        f"reasoning (finish_reason={finish_reason!r})")
                usage = dict(completed["usage"] or {})
                with self._lock:
                    self.calls.append({
                        "call_id": call_id,
                        "model": request_model,
                        "model_returned": completed["model_returned"],
                        "duration_ms": round(
                            (time.perf_counter() - started) * 1000, 2),
                        "finish_reason": finish_reason,
                        "usage": usage,
                        "params": {key: params[key] for key in (
                            "temperature", "max_tokens", "seed",
                            "repetition_penalty") if key in params},
                    })
                return CompletionResult(
                    content=content, reasoning=reasoning_extra,
                    finish_reason=finish_reason,
                    usage=usage, call_id=call_id)
            except BackendError:
                raise
            except self._openai.BadRequestError as exc:
                last_error = exc
                text = str(exc)
                retried = False
                if use_extra and any(token in text for token in (
                        "chat_template_kwargs", "enable_thinking", "extra_body")):
                    self._disable_chat_template_kwargs = True
                    use_extra = False
                    rebuilt = _build_extra_body()
                    if rebuilt:
                        kwargs["extra_body"] = rebuilt
                    else:
                        kwargs.pop("extra_body", None)
                    retried = True
                lowered = text.lower()
                if (self.stream and not self._disable_stream_options
                        and "stream_options" in lowered):
                    self._disable_stream_options = True
                    kwargs.pop("stream_options", None)
                    retried = True
                if retried:
                    continue
                raise BackendError(
                    f"vLLM rejected the request for {request_model!r}: {text[:400]}"
                ) from exc
            except self._openai.AuthenticationError as exc:
                raise BackendError("vLLM authentication failed") from exc
            except self._openai.APITimeoutError as exc:
                # Retrying a timed-out generation doubles the wait and keeps
                # the server busy on the same unproductive request.  Surface
                # the timeout immediately with the configured budget.
                raise BackendError(
                    f"vLLM request timed out after {self.timeout:g}s for "
                    f"{request_model!r}: {exc}"
                ) from exc
            except (
                self._openai.RateLimitError,
                self._openai.APIConnectionError,
                self._openai.InternalServerError,
            ) as exc:
                last_error = exc
                if attempt + 1 < attempts:
                    time.sleep(min(2 ** attempt, 8))
                    continue
                raise BackendError(
                    f"vLLM request failed after {attempts} attempts: {exc}"
                ) from exc
            except self._openai.APIStatusError as exc:
                last_error = exc
                status = getattr(exc, "status_code", 0)
                if status >= 500 and attempt + 1 < attempts:
                    time.sleep(min(2 ** attempt, 8))
                    continue
                raise BackendError(
                    f"vLLM HTTP {status} for {request_model!r}: {str(exc)[:400]}"
                ) from exc
        raise BackendError(f"vLLM request failed: {last_error}")


_ACTIVE_BACKEND: Optional[BaseBackend] = None
_SHIM: Optional[types.ModuleType] = None


def get_backend() -> BaseBackend:
    if _ACTIVE_BACKEND is None:
        raise BackendError("no Plurals completion backend is active")
    return _ACTIVE_BACKEND


_COMPLETION_STATE = threading.local()


def _record_completion_meta(meta: Optional[Dict[str, Any]]) -> None:
    _COMPLETION_STATE.last = dict(meta) if meta else None


def clear_last_completion() -> None:
    """Forget the completion metadata recorded by the previous call."""

    _COMPLETION_STATE.last = None


def take_last_completion() -> Optional[Dict[str, Any]]:
    """Return and clear metadata for the most recent in-process completion.

    Plurals' ``Agent`` returns only the response string (and swallows backend
    errors into ``None``).  The shim keeps ``finish_reason``, token usage and
    the last backend error here so the graph pipeline can distinguish a
    truncated response, a timeout, and a parse failure in its audit logs.
    """

    meta = getattr(_COMPLETION_STATE, "last", None)
    _COMPLETION_STATE.last = None
    return dict(meta) if meta else None


def _dispatch_completion(model: str = "", messages=None, **kwargs):
    backend = get_backend()
    clear_last_completion()
    try:
        result = backend.complete(model=model, messages=messages, **kwargs)
    except Exception as exc:
        _record_completion_meta({
            "backend": type(backend).__name__,
            "model": str(model or getattr(backend, "model", "")),
            "error_type": type(exc).__name__,
            "error": str(exc),
            "finish_reason": None,
            "usage": {},
        })
        raise
    _record_completion_meta({
        "backend": type(backend).__name__,
        "model": str(model or getattr(backend, "model", "")),
        "content_chars": len(result.content or ""),
        "finish_reason": result.finish_reason,
        "usage": dict(result.usage or {}),
        "call_id": result.call_id,
        "error_type": "",
        "error": "",
    })
    return SimpleNamespace(
        choices=[SimpleNamespace(
            message=SimpleNamespace(content=result.content),
            finish_reason=result.finish_reason,
        )],
        model=getattr(backend, "model", ""),
    )


def _patch_loaded_plurals() -> None:
    module = _SHIM
    for module_name in ("plurals.agent", "plurals.interview"):
        loaded = sys.modules.get(module_name)
        if loaded is not None:
            setattr(loaded, "completion", _dispatch_completion)
            if module is not None:
                setattr(loaded, "litellm", module)


def install_plurals_shim() -> types.ModuleType:
    """Inject the minimal ``litellm`` module and patch already-loaded Plurals."""

    global _SHIM
    if _SHIM is None:
        module = sys.modules.get("litellm")
        if not getattr(module, "_talos_plurals_runtime_shim", False):
            module = types.ModuleType("litellm")
            module._talos_plurals_runtime_shim = True

            class AuthenticationError(Exception):
                pass

            class BadRequestError(Exception):
                pass

            class APIError(Exception):
                pass

            class RateLimitError(APIError):
                pass

            class APIConnectionError(APIError):
                pass

            class Timeout(APIError):
                pass

            class ContextWindowExceededError(BadRequestError):
                pass

            module.AuthenticationError = AuthenticationError
            module.BadRequestError = BadRequestError
            module.APIError = APIError
            module.RateLimitError = RateLimitError
            module.APIConnectionError = APIConnectionError
            module.Timeout = Timeout
            module.ContextWindowExceededError = ContextWindowExceededError
            module.completion = _dispatch_completion
            sys.modules["litellm"] = module
        _SHIM = module
    _patch_loaded_plurals()
    return _SHIM


def activate_backend(backend: BaseBackend) -> BaseBackend:
    global _ACTIVE_BACKEND
    _ACTIVE_BACKEND = backend
    install_plurals_shim()
    _patch_loaded_plurals()
    return backend


__all__ = [
    "BackendError",
    "BaseBackend",
    "CallableBackend",
    "CompletionResult",
    "OpenAICompatibleBackend",
    "activate_backend",
    "clear_last_completion",
    "get_backend",
    "install_plurals_shim",
    "strip_think_blocks",
    "take_last_completion",
]
