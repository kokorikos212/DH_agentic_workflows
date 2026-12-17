"""The single inference-resolution seam shared by every LLM surface.

``src.llm.resolve_llm_target`` is what persona chat, the agent tool loop, the
SPARQL assistant, Turtle repair, the DH pipeline and the experiment CLIs all
call.  These tests pin the behaviour that makes model changes a one-line
profile edit: profile selection, per-field overrides, legacy provider
switching, and key isolation between the lab, DeepSeek and the Hub.

No request leaves the machine: every test inspects the resolved target or a
real ``openai.OpenAI`` client pointed at a loopback/invalid URL.
"""

import json
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402,F401 — binds talos_src and the engine roots


@pytest.fixture
def settings(monkeypatch, tmp_path):
    """Pin the config singleton to the default lab profile."""
    from src.config import LAB_LLM_BASE_URL, LAB_LLM_MODEL
    from src.config import config as dh_config

    monkeypatch.setattr(dh_config, "project_root", tmp_path)
    monkeypatch.setattr(dh_config, "llm_profile", "qwen")
    monkeypatch.setattr(dh_config, "llm_provider", "deepseek")
    monkeypatch.setattr(dh_config, "llm_base_url", LAB_LLM_BASE_URL)
    monkeypatch.setattr(dh_config, "llm_model", LAB_LLM_MODEL)
    monkeypatch.setattr(dh_config, "llm_base_url_explicit", False)
    monkeypatch.setattr(dh_config, "llm_model_explicit", False)
    monkeypatch.setattr(dh_config, "llm_api_key", "lab-key")
    monkeypatch.setattr(dh_config, "llm_api_key_source", "LLM_API_KEY")
    monkeypatch.setattr(dh_config, "hf_token", "")
    monkeypatch.setattr(dh_config, "llm_thinking", True)
    monkeypatch.setenv("LLM_PROVIDER", "deepseek")
    for name in ("LLM_PROFILE", "LLM_API_KEY", "DEEPSEEK_KEY", "HF_TOKEN",
                 "LLM_THINKING"):
        monkeypatch.delenv(name, raising=False)
    return dh_config


def test_the_default_target_is_the_lab_qwen_server(settings):
    from src.llm import resolve_llm_target

    target = resolve_llm_target("alice")

    assert target.profile == "qwen"
    assert target.provider == "deepseek"
    assert target.base_url == "https://pangaia.ics.forth.gr/llm/qwen/v1"
    assert target.model == "Ar4ikov/Qwen4-35B-A3B-AWQ-INT4-W4A16-ASYM"
    assert target.api_key == "lab-key"
    assert target.configured is True


def test_switching_the_profile_switches_endpoint_and_model(settings):
    from src.config import LAB_GEMMA_BASE_URL, LAB_GEMMA_MODEL
    from src.llm import resolve_llm_target

    settings.llm_profile = "gemma"
    settings.llm_base_url = LAB_GEMMA_BASE_URL
    settings.llm_model = LAB_GEMMA_MODEL

    target = resolve_llm_target("alice")

    assert target.profile == "gemma"
    assert target.base_url == LAB_GEMMA_BASE_URL
    assert target.model == LAB_GEMMA_MODEL


def test_an_explicit_model_override_beats_the_profile(settings):
    from src.llm import resolve_llm_target

    settings.llm_model = "my-org/my-model"
    settings.llm_model_explicit = True

    assert resolve_llm_target("alice").model == "my-org/my-model"


def test_legacy_note_models_follow_the_configured_default(settings):
    from src.llm import resolve_llm_target

    # ``deepseek-chat`` was the old studio default: it follows the profile.
    assert resolve_llm_target(
        "alice", "deepseek-chat").model == (
            "Ar4ikov/Qwen4-35B-A3B-AWQ-INT4-W4A16-ASYM")
    # Anything else is an explicit choice and passes through untouched.
    assert resolve_llm_target(
        "alice", "deepseek-reasoner").model == "deepseek-reasoner"
    assert resolve_llm_target(
        "alice", "RedHatAI/gemma-4-26B-A4B-it-FP8-Dynamic"
    ).model == "RedHatAI/gemma-4-26B-A4B-it-FP8-Dynamic"


def test_a_saved_hf_provider_routes_to_the_hub_profile(
        settings, monkeypatch, tmp_path):
    from src.config import HF_LLM_BASE_URL, HF_LLM_MODEL
    from src.llm import resolve_llm_target

    path = tmp_path / "data" / "users" / "alice" / "settings.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"llm_provider": "hf"}), encoding="utf-8")
    monkeypatch.setattr(
        "src.auth_keys.resolve_api_key",
        lambda user, name: "hf-token" if name == "HF_TOKEN" else "")

    target = resolve_llm_target("alice")

    assert target.provider == "hf"
    assert target.base_url == HF_LLM_BASE_URL
    assert target.model == HF_LLM_MODEL
    assert target.api_key == "hf-token"


def test_a_saved_deepseek_key_never_reaches_the_lab_endpoint(
        settings, tmp_path):
    from src.llm import resolve_llm_target

    path = tmp_path / "data" / "users" / "alice" / "settings.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({
        "api_keys": {"DEEPSEEK_KEY": "sk-saved-deepseek"},
    }), encoding="utf-8")

    assert resolve_llm_target("alice").api_key == "lab-key"


def test_a_saved_pangaia_key_overrides_the_env_fallback(settings, tmp_path):
    """A personal LLM_API_KEY from the key vault beats .env's fallback."""
    from src.auth_keys import resolve_llm_api_key
    from src.llm import resolve_llm_target

    path = tmp_path / "data" / "users" / "alice" / "settings.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({
        "api_keys": {"LLM_API_KEY": "sk-user-pangaia"},
    }), encoding="utf-8")

    assert resolve_llm_api_key("alice") == "sk-user-pangaia"
    target = resolve_llm_target("alice")
    assert target.base_url == "https://pangaia.ics.forth.gr/llm/qwen/v1"
    assert target.api_key == "sk-user-pangaia"
    assert resolve_llm_target(
        "alice", require_tools=True).api_key == "sk-user-pangaia"


def test_pangaia_key_falls_back_to_the_env_when_user_has_none(
        settings, tmp_path, monkeypatch):
    """Without a personal key, Config.load_env's LLM_API_KEY is the fallback."""
    from src.auth_keys import resolve_llm_api_key
    from src.config import Config

    env_file = tmp_path / ".env"
    env_file.write_text(
        "LLM_PROFILE=qwen\nLLM_API_KEY=sk-env-pangaia\n", encoding="utf-8")
    cfg = Config(project_root=tmp_path)
    cfg.load_env(env_file=env_file)
    monkeypatch.setattr("src.auth_keys.config", cfg)

    assert resolve_llm_api_key("alice") == "sk-env-pangaia"
    assert resolve_llm_api_key("alice", "deepseek") == "sk-env-pangaia"

    # A personal key in the vault takes precedence over the .env fallback.
    path = tmp_path / "data" / "users" / "alice" / "settings.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "api_keys": {"LLM_API_KEY": "sk-user-pangaia"},
    }), encoding="utf-8")
    assert resolve_llm_api_key("alice") == "sk-user-pangaia"


def test_a_legacy_deepseek_env_key_is_not_sent_to_the_lab(settings):
    """The final fallback respects where the deployment key came from."""
    from src.llm import resolve_llm_target

    settings.llm_api_key = "sk-from-deepseek-var"
    settings.llm_api_key_source = "DEEPSEEK_KEY"

    assert resolve_llm_target("alice").api_key == ""
    assert resolve_llm_target("alice").configured is False


def test_the_saved_deepseek_key_is_used_on_the_deepseek_endpoint(
        settings, tmp_path):
    from src.config import DEEPSEEK_LLM_BASE_URL, DEEPSEEK_LLM_MODEL
    from src.llm import resolve_llm_target

    settings.llm_profile = "deepseek"
    settings.llm_base_url = DEEPSEEK_LLM_BASE_URL
    settings.llm_model = DEEPSEEK_LLM_MODEL
    settings.llm_api_key = ""
    path = tmp_path / "data" / "users" / "alice" / "settings.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({
        "api_keys": {"DEEPSEEK_KEY": "sk-saved-deepseek"},
    }), encoding="utf-8")

    target = resolve_llm_target("alice")

    assert target.profile == "deepseek"
    assert target.model == "deepseek-chat"
    assert target.api_key == "sk-saved-deepseek"


def test_build_chat_client_refuses_a_missing_key(settings):
    from src.llm import (
        LLMConfigurationError, build_chat_client, resolve_llm_target,
    )

    settings.llm_api_key = ""
    target = resolve_llm_target("alice")

    assert target.configured is False
    assert target.key_label == "LLM API key"
    with pytest.raises(LLMConfigurationError, match="LLM API key"):
        build_chat_client(target)


def test_build_chat_client_targets_the_resolved_endpoint(settings):
    from src.llm import build_chat_client, resolve_llm_target

    target = resolve_llm_target("alice")
    client = build_chat_client(target)

    assert str(client.base_url).rstrip("/") == target.base_url
    assert client.api_key == "lab-key"


def _capturing_openai(monkeypatch):
    """Install a fake SDK client that records every create() keyword set."""
    import types

    captured = {}

    class _Completions:
        def create(self, **kwargs):
            captured.update(kwargs)
            return object()

    fake = types.SimpleNamespace(
        chat=types.SimpleNamespace(completions=_Completions()))
    monkeypatch.setattr("openai.OpenAI", lambda **kwargs: fake)
    return captured


def test_thinking_is_enabled_by_default_on_the_configured_endpoint(
        settings, monkeypatch):
    """Deep thinking is on for the configured lab endpoint(s) by default."""
    from src.llm import build_chat_client, resolve_llm_target

    captured = _capturing_openai(monkeypatch)
    target = resolve_llm_target("alice")

    assert target.request_defaults["extra_body"]["chat_template_kwargs"][
        "enable_thinking"] is True

    build_chat_client(target).chat.completions.create(
        model=target.model, messages=[])
    assert captured["extra_body"]["chat_template_kwargs"][
        "enable_thinking"] is True


def test_llm_thinking_can_disable_chain_of_thought(settings):
    from src.llm import resolve_llm_target

    settings.llm_thinking = False

    assert resolve_llm_target("alice").request_defaults["extra_body"][
        "chat_template_kwargs"]["enable_thinking"] is False


def test_a_caller_can_override_an_enabled_profile_request_default(
        settings, monkeypatch):
    from src.llm import build_chat_client, resolve_llm_target

    captured = _capturing_openai(monkeypatch)
    target = resolve_llm_target("alice")

    build_chat_client(target).chat.completions.create(
        model=target.model, messages=[],
        extra_body={"chat_template_kwargs": {"enable_thinking": False}})

    assert captured["extra_body"]["chat_template_kwargs"][
        "enable_thinking"] is False


def test_a_provider_rejecting_thinking_fields_is_retried_without_them(
        settings, monkeypatch):
    """An endpoint without enable_thinking still answers after one retry."""
    import types

    from src.llm import build_chat_client, resolve_llm_target

    calls = []

    class _Completions:
        def create(self, **kwargs):
            calls.append(kwargs)
            if len(calls) == 1:
                raise RuntimeError(
                    "400 Bad Request: unknown field chat_template_kwargs")
            return "ok"

    fake = types.SimpleNamespace(
        chat=types.SimpleNamespace(completions=_Completions()))
    monkeypatch.setattr("openai.OpenAI", lambda **kwargs: fake)

    target = resolve_llm_target("alice")
    result = build_chat_client(target).chat.completions.create(
        model=target.model, messages=[],
        reasoning_effort="high")

    assert result == "ok"
    assert calls[0]["extra_body"]["chat_template_kwargs"][
        "enable_thinking"] is True
    assert "extra_body" not in calls[1]
    assert "reasoning_effort" not in calls[1]


def test_profiles_without_thinking_support_send_no_extra_body(settings):
    from src.llm import resolve_llm_target

    settings.llm_profile = "deepseek"
    settings.llm_base_url = "https://api.deepseek.com"
    settings.llm_model = "deepseek-chat"

    assert resolve_llm_target("alice").request_defaults == {}


def test_tool_surfaces_fall_back_to_a_tool_capable_profile(settings):
    """The default Qwen deployment lacks a tool parser; tools use Gemma."""
    from src.config import LAB_GEMMA_BASE_URL, LAB_GEMMA_MODEL
    from src.llm import resolve_llm_target

    target = resolve_llm_target("alice", require_tools=True)

    assert target.profile == "gemma"
    assert target.base_url == LAB_GEMMA_BASE_URL
    assert target.model == LAB_GEMMA_MODEL
    # Gemma 4 is thinking-capable too, so tool surfaces (the general agent)
    # keep chain-of-thought on the fallback profile.
    assert target.request_defaults["extra_body"]["chat_template_kwargs"][
        "enable_thinking"] is True
    # Ordinary (non-tool) inference still uses the default profile.
    assert resolve_llm_target("alice").profile == "qwen"


def test_tool_fallback_leaves_a_custom_deployment_override_alone(settings):
    from src.llm import resolve_llm_target

    settings.llm_base_url = "http://127.0.0.1:9999/v1"
    settings.llm_model = "custom-model"

    target = resolve_llm_target("alice", require_tools=True)

    assert target.profile == "qwen"
    assert target.base_url == "http://127.0.0.1:9999/v1"
    assert target.model == "custom-model"


def test_the_model_registry_is_the_single_source_of_capabilities():
    """Changing a model means editing one LLMProfile row."""
    from src.llm_profiles import (
        LAB_GEMMA_MODEL,
        LAB_LLM_MODEL,
        lab_deployment_profiles,
        uses_greek_repetition_penalty,
    )

    assert {profile.name for profile in lab_deployment_profiles()} == {
        "qwen", "gemma"}
    assert uses_greek_repetition_penalty(LAB_LLM_MODEL) is True
    # Persisted notes naming the previous default keep their Greek tuning.
    assert uses_greek_repetition_penalty(
        "QuantTrio/Qwen3.6-35B-A3B-AWQ") is True
    assert uses_greek_repetition_penalty(LAB_GEMMA_MODEL) is False
    assert uses_greek_repetition_penalty("") is False
