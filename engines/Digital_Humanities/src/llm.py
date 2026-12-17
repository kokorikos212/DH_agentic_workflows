"""Resolve the active inference profile and build chat clients.

Every chat-completions call in the application — persona chat, the agent tool
loop, the SPARQL assistant, Turtle repair, the DH pipeline and the experiment
CLIs — resolves through :func:`resolve_llm_target`.  The profile table lives
in :mod:`src.llm_profiles`, so adding a model is one entry there and switching
is one environment variable: ``LLM_PROFILE=qwen|gemma|deepseek|hf``.

The legacy knobs keep working: ``LLM_BASE_URL`` / ``LLM_MODEL`` override the
selected profile field by field, a user-saved provider of ``"hf"`` maps that
user onto the Hub profile, ``DEEPSEEK_KEY`` is only ever sent to the DeepSeek
API, and a vault note whose model is the old default (``deepseek-chat``)
follows the configured default model instead of asking a lab server for a
model it does not serve.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

# Imported as a module, not as individual functions: tests (and the Client
# Key Enclave) swap ``auth_keys.resolve_*`` at runtime, and a by-value import
# would freeze whichever binding happened to exist at first import.
from src import auth_keys
from src.config import config
from src.llm_profiles import (
    DEEPSEEK_LLM_MODEL,
    LLMProfile,
    get_llm_profile,
    is_switchable_default_model,
    model_matches_profile,
    tool_capable_profile,
)

__all__ = [
    "LLMConfigurationError",
    "LLMTarget",
    "build_chat_client",
    "resolve_llm_target",
]


class LLMConfigurationError(RuntimeError):
    """The resolved profile has no usable credential."""


@dataclass(frozen=True)
class LLMTarget:
    """Everything one inference call needs to reach a model."""

    profile: str
    provider: str
    base_url: str
    model: str
    api_key: str
    #: Request fields every ``chat.completions.create`` on this target must
    #: carry (for example ``extra_body.chat_template_kwargs``).  Applied by
    #: :func:`build_chat_client`; callers never merge these by hand.
    request_defaults: Mapping[str, Any] = field(default_factory=dict)

    @property
    def key_label(self) -> str:
        """The credential a user would look for when ``api_key`` is empty."""
        return ("Hugging Face token" if self.provider == "hf"
                else "LLM API key")

    @property
    def configured(self) -> bool:
        return bool(self.api_key)


def _profile_for(provider: str) -> LLMProfile:
    """The profile a (possibly per-user) provider selects.

    ``hf`` always means the Hub profile: a user who chose the Hugging Face
    provider must not be sent the deployment's lab model id.  Every other
    provider uses the deployment profile (``qwen`` by default).
    """
    overridden = (provider or "").strip().lower()
    return get_llm_profile("hf" if overridden == "hf" else config.llm_profile)


def resolve_llm_target(user_id: str = "", requested_model: str = "",
                       provider: str = "",
                       require_tools: bool = False) -> LLMTarget:
    """Resolve the endpoint, model and credential for one inference call.

    Parameters
    ----------
    user_id:
        Scopes the saved-key lookup; empty means the deployment defaults.
    requested_model:
        A model id from a vault note or CLI flag.  ``""`` and ``"default"``
        mean the configured default model.
    provider:
        An explicit provider override (``"deepseek"`` or ``"hf"``); when
        empty the user's saved preference, then ``LLM_PROVIDER``, decides.
    require_tools:
        Resolve to a tool-capable profile when the active profile's served
        deployment does not accept OpenAI tool calling.  A custom deployment
        override (a base URL or model different from the profile default) is
        left untouched, so ad-hoc endpoints and tests keep their target.
    """
    provider = (provider or auth_keys.resolve_llm_provider(user_id)
                or config.llm_provider or "deepseek").strip().lower()
    profile = _profile_for(provider)
    original_profile = profile

    if profile.name == config.llm_profile:
        # The deployment profile is active: its effective values already
        # include any field-by-field environment override.
        base_url = config.llm_base_url or profile.base_url
        default_model = config.llm_model or profile.model
    else:
        # A per-user legacy provider switch away from the deployment
        # profile.  Honour explicit overrides, but never send the
        # deployment's default endpoint/model to the other provider.
        base_url = (config.llm_base_url if config.llm_base_url_explicit
                    else profile.base_url)
        default_model = (config.llm_model if config.llm_model_explicit
                         else profile.model)

    custom_deployment = (base_url != profile.base_url
                         or default_model != profile.model)
    fell_back = False
    if (require_tools and not profile.supports_tool_calling
            and not custom_deployment):
        fallback = tool_capable_profile(profile)
        if fallback.name != profile.name:
            profile = fallback
            provider = profile.provider
            base_url = profile.base_url
            default_model = profile.model
            fell_back = True

    requested_is_default = requested_model in ("", "default")
    if fell_back:
        # A model that merely named the inactive profile's default (or the
        # legacy DeepSeek default) follows the tool-capable profile; an
        # explicit unrelated model id is passed through unchanged.
        model_is_profile_default = (
            requested_is_default
            or requested_model == DEEPSEEK_LLM_MODEL
            or is_switchable_default_model(requested_model)
            or model_matches_profile(original_profile, requested_model))
        model = default_model if model_is_profile_default else requested_model
    else:
        model = (requested_model if not requested_is_default
                 else default_model)
        if provider == "hf" and is_switchable_default_model(model):
            # A note/CLI asking for a lab or DeepSeek default on the Hub
            # would 404; the Hub profile's own model is the honest
            # substitution.
            model = profile.model
        elif (model == DEEPSEEK_LLM_MODEL
              and default_model != DEEPSEEK_LLM_MODEL):
            # ``deepseek-chat`` was the studio default before the lab
            # endpoint; existing notes follow the configured default now.
            model = default_model

    request_defaults: dict[str, Any] = {}
    if profile.supports_thinking:
        # The lab's Qwen 3.x/4 and Gemma 4 templates put their chain-of-
        # thought in a separate ``reasoning_content`` field.  Deep thinking
        # is on by default for the configured endpoint (``LLM_THINKING=1``);
        # a caller that needs a small/utility JSON response overrides it per
        # call, and a provider that rejects the field falls back once below.
        request_defaults["extra_body"] = {
            "chat_template_kwargs": {
                "enable_thinking": bool(config.llm_thinking),
            },
        }

    return LLMTarget(
        profile=profile.name,
        provider=provider,
        base_url=base_url,
        model=model,
        api_key=auth_keys.resolve_llm_api_key(user_id, provider),
        request_defaults=request_defaults,
    )


def _merge_request(defaults: Mapping[str, Any],
                   kwargs: Mapping[str, Any]) -> dict[str, Any]:
    """Merge profile defaults under one call's keyword arguments.

    The caller always wins.  Mapping-valued fields (``extra_body`` and its
    nested ``chat_template_kwargs``) merge one level so an explicit
    ``enable_thinking`` is not lost beside an unrelated field.
    """
    merged = {**defaults, **kwargs}
    for key, value in defaults.items():
        override = kwargs.get(key)
        if isinstance(value, Mapping) and isinstance(override, Mapping):
            merged[key] = {**value, **override}
    return merged


#: Substrings that mean a provider rejected an optional thinking field.
_UNSUPPORTED_OPTION_HINTS = (
    "extra_body", "chat_template_kwargs", "enable_thinking",
    "reasoning_effort", "repetition_penalty", "unexpected keyword",
    "unrecognized field", "unknown field", "extra fields not permitted",
)


def _is_unsupported_option_error(exc: BaseException) -> bool:
    """True when *exc* looks like a rejected optional request field."""
    message = str(exc).lower()
    if not message or not any(hint in message
                              for hint in _UNSUPPORTED_OPTION_HINTS):
        return False
    status = getattr(exc, "status_code", None)
    if status in (401, 403, 404):
        return False
    return True


def _strip_optional_options(kwargs: Mapping[str, Any]) -> dict[str, Any]:
    """*kwargs* without the optional thinking/decoding fields."""
    reduced = dict(kwargs)
    reduced.pop("reasoning_effort", None)
    extra = reduced.get("extra_body")
    if isinstance(extra, Mapping):
        extra_copy = dict(extra)
        extra_copy.pop("chat_template_kwargs", None)
        if extra_copy:
            reduced["extra_body"] = extra_copy
        else:
            reduced.pop("extra_body", None)
    return reduced


class _CompletionsProxy:
    """``chat.completions`` with profile defaults applied to every create."""

    def __init__(self, completions: Any, defaults: Mapping[str, Any]) -> None:
        self._completions = completions
        self._defaults = dict(defaults)

    def create(self, **kwargs: Any) -> Any:
        merged = _merge_request(self._defaults, kwargs)
        try:
            return self._completions.create(**merged)
        except Exception as exc:  # noqa: BLE001 — re-raised unless it is a field
            if not _is_unsupported_option_error(exc):
                raise
            # The endpoint does not understand an optional thinking field:
            # retry once with neither the profile defaults nor the caller's
            # optional fields, so a template quirk never breaks the call.
            return self._completions.create(
                **_strip_optional_options(kwargs))

    def __getattr__(self, name: str) -> Any:
        return getattr(self._completions, name)


class _ChatProxy:
    def __init__(self, chat: Any, defaults: Mapping[str, Any]) -> None:
        self._chat = chat
        self.completions = _CompletionsProxy(chat.completions, defaults)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._chat, name)


class _DefaultedClient:
    """An OpenAI client whose requests carry the profile's defaults.

    Everything else (``base_url``, ``api_key``, ``close``, …) forwards to
    the wrapped SDK client, so callers cannot tell the difference.
    """

    def __init__(self, client: Any, defaults: Mapping[str, Any]) -> None:
        self._client = client
        self.chat = _ChatProxy(client.chat, defaults)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._client, name)


def build_chat_client(target: LLMTarget, **client_kwargs: Any) -> Any:
    """Construct the OpenAI-compatible client for *target*.

    ``client_kwargs`` pass through to ``openai.OpenAI`` (``timeout``,
    ``max_retries``, …).  The target's :attr:`~LLMTarget.request_defaults`
    are applied to every ``chat.completions.create`` call.  Raises
    :class:`LLMConfigurationError` when the target has no credential, so
    callers that treat a missing key as an error need only one branch.
    """
    if not target.api_key:
        raise LLMConfigurationError(
            f"No {target.key_label} configured for the "
            f"'{target.profile}' profile. Add it to the project .env or save "
            "one in the Client Key Enclave first.")
    import openai

    client = openai.OpenAI(api_key=target.api_key,
                           base_url=target.base_url, **client_kwargs)
    if target.request_defaults:
        return _DefaultedClient(client, target.request_defaults)
    return client
