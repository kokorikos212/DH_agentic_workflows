"""Inference model profiles: the single edit point for changing models.

A *profile* is a named (endpoint, model, credential, request defaults) bundle.
Every inference surface resolves through ``src.llm.resolve_llm_target``, which
reads the profile selected by ``LLM_PROFILE``.  Changing the deployment model
is therefore one edit to ``LLM_PROFILES`` below (or one environment variable):

    LLM_PROFILE=qwen        # default: the lab's Qwen 4 server
    LLM_PROFILE=gemma       # lab Gemma 4 benchmark profile
    LLM_PROFILE=deepseek    # public DeepSeek API (legacy)
    LLM_PROFILE=hf          # Hugging Face serverless

To add a model, add one ``LLMProfile`` entry here.  Its capability flags keep
model-specific behaviour out of the callers:

* ``supports_thinking`` — the chat template understands
  ``chat_template_kwargs.enable_thinking``.
* ``supports_tool_calling`` — the served deployment accepts OpenAI-style
  ``tools`` + ``tool_choice`` and returns parsed ``tool_calls``.  When the
  active profile is False, tool-using surfaces resolve to a tool-capable
  profile instead (see ``src.llm.resolve_llm_target(require_tools=True)``).
* ``greek_repetition_penalty`` — the Greek-tuned ``repetition_penalty``
  applies to this model family (its tokenizer splits Greek suffixes).
* ``model_hints`` — case-insensitive substrings that recognise this profile's
  model id in persisted notes/run artifacts (for the capability above).
* ``lab_deployment`` — include this endpoint in lab health probes.

``LLM_BASE_URL`` / ``LLM_MODEL`` / ``LLM_API_KEY`` remain individual overrides
on top of the selected profile, so an ad-hoc endpoint needs no table entry.
"""

from __future__ import annotations

from dataclasses import dataclass

LAB_LLM_BASE_URL = "https://pangaia.ics.forth.gr/llm/qwen/v1"
LAB_LLM_MODEL = "Ar4ikov/Qwen4-35B-A3B-AWQ-INT4-W4A16-ASYM"
LAB_GEMMA_BASE_URL = "https://pangaia.ics.forth.gr/llm/gemma/v1"
LAB_GEMMA_MODEL = "RedHatAI/gemma-4-26B-A4B-it-FP8-Dynamic"
HF_LLM_BASE_URL = "https://api-inference.huggingface.co/v1"
HF_LLM_MODEL = "Qwen/Qwen2.5-72B-Instruct"
DEEPSEEK_LLM_BASE_URL = "https://api.deepseek.com"
DEEPSEEK_LLM_MODEL = "deepseek-chat"


@dataclass(frozen=True)
class LLMProfile:
    """One named inference target.

    ``provider`` is the credential *family*, not the vendor: ``"deepseek"``
    means any OpenAI-compatible endpoint keyed by ``LLM_API_KEY`` (or the
    legacy ``DEEPSEEK_KEY`` when the endpoint is the DeepSeek API itself),
    while ``"hf"`` means Hugging Face keyed by ``HF_TOKEN``.
    """

    name: str
    provider: str
    base_url: str
    model: str
    key_name: str
    label: str
    #: True when the served chat template understands
    #: ``chat_template_kwargs.enable_thinking`` (Qwen 3.x/4, Gemma 4).  The
    #: resolution seam then sends ``LLM_THINKING`` (default on) with every
    #: request; an endpoint that rejects the field falls back once without it.
    supports_thinking: bool = False
    #: True when the deployment accepts OpenAI tool calling (``tools``).
    supports_tool_calling: bool = True
    #: True when this model family needs the Greek-tuned repetition penalty.
    greek_repetition_penalty: bool = False
    #: Case-insensitive substrings matching this profile's model id.
    model_hints: tuple[str, ...] = ()
    #: True for the self-hosted lab deployments reported by health probes.
    lab_deployment: bool = False


LLM_PROFILES: dict[str, LLMProfile] = {
    "qwen": LLMProfile(
        name="qwen", provider="deepseek",
        base_url=LAB_LLM_BASE_URL, model=LAB_LLM_MODEL,
        key_name="LLM_API_KEY", label="Lab Qwen 4 (default)",
        supports_thinking=True,
        # The 2026-12-15 pangaia Qwen deployment was launched without
        # --enable-auto-tool-choice / --tool-call-parser, so any request with
        # ``tools`` returns 400.  Tool surfaces fall back to a capable
        # profile until the server enables the parser; flip this to True then.
        supports_tool_calling=False,
        greek_repetition_penalty=True,
        model_hints=("qwen4", "qwen3.6"),
        lab_deployment=True),
    "gemma": LLMProfile(
        name="gemma", provider="deepseek",
        base_url=LAB_GEMMA_BASE_URL, model=LAB_GEMMA_MODEL,
        key_name="LLM_API_KEY", label="Lab Gemma 4 (benchmark)",
        supports_thinking=True,
        lab_deployment=True),
    "deepseek": LLMProfile(
        name="deepseek", provider="deepseek",
        base_url=DEEPSEEK_LLM_BASE_URL, model=DEEPSEEK_LLM_MODEL,
        key_name="DEEPSEEK_KEY", label="DeepSeek public API (legacy)"),
    "hf": LLMProfile(
        name="hf", provider="hf",
        base_url=HF_LLM_BASE_URL, model=HF_LLM_MODEL,
        key_name="HF_TOKEN", label="Hugging Face serverless"),
}

DEFAULT_LLM_PROFILE = "qwen"


def get_llm_profile(name: str | None = None) -> LLMProfile:
    """The profile named *name*, or the default profile when unknown."""
    key = (name or DEFAULT_LLM_PROFILE).strip().lower()
    return LLM_PROFILES.get(key, LLM_PROFILES[DEFAULT_LLM_PROFILE])


def is_switchable_default_model(model: str | None) -> bool:
    """True when *model* is a profile default, not an explicit model choice."""
    return (model or "").strip() in {
        profile.model for profile in LLM_PROFILES.values()}


def model_matches_profile(profile: LLMProfile, model: str | None) -> bool:
    """True when *model* names this profile's model family."""
    name = str(model or "").strip().casefold()
    if not name:
        return False
    return name == profile.model.casefold() or any(
        hint in name for hint in profile.model_hints)


def uses_greek_repetition_penalty(model: str | None) -> bool:
    """True when *model* belongs to a profile needing the Greek penalty."""
    return any(
        profile.greek_repetition_penalty
        and model_matches_profile(profile, model)
        for profile in LLM_PROFILES.values())


def tool_capable_profile(profile: LLMProfile) -> LLMProfile:
    """*profile* when it supports tool calling, else a lab fallback profile."""
    if profile.supports_tool_calling:
        return profile
    for candidate in LLM_PROFILES.values():
        if candidate.lab_deployment and candidate.supports_tool_calling:
            return candidate
    for candidate in LLM_PROFILES.values():
        if candidate.supports_tool_calling:
            return candidate
    return profile


def lab_deployment_profiles() -> tuple[LLMProfile, ...]:
    """The self-hosted lab endpoints reported by health probes."""
    return tuple(
        profile for profile in LLM_PROFILES.values()
        if profile.lab_deployment)


__all__ = [
    "DEFAULT_LLM_PROFILE",
    "DEEPSEEK_LLM_BASE_URL",
    "DEEPSEEK_LLM_MODEL",
    "HF_LLM_BASE_URL",
    "HF_LLM_MODEL",
    "LAB_GEMMA_BASE_URL",
    "LAB_GEMMA_MODEL",
    "LAB_LLM_BASE_URL",
    "LAB_LLM_MODEL",
    "LLMProfile",
    "LLM_PROFILES",
    "get_llm_profile",
    "is_switchable_default_model",
    "lab_deployment_profiles",
    "model_matches_profile",
    "tool_capable_profile",
    "uses_greek_repetition_penalty",
]
