"""Provider resolution for persona chat — the public seam the deliberation
engine reuses.

The client is a real ``openai.OpenAI`` pointed at a loopback base URL, so the
test proves the SDK receives the resolved key, endpoint and model. Only the
settings singleton is redirected at a temporary project root; no request ever
leaves the machine.
"""

import json
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402,F401 — binds talos_src and the engine roots


def _isolate_settings(monkeypatch, tmp_path):
    """Keep provider resolution away from the checkout's ``data/users``."""
    from src.config import config as dh_config

    monkeypatch.setattr(dh_config, "project_root", tmp_path)


def test_resolve_chat_client_uses_configured_provider(monkeypatch, tmp_path):
    from src.config import config as dh_config
    from talos_src.core.agent.persona_chat import resolve_chat_client

    _isolate_settings(monkeypatch, tmp_path)
    # ``resolve_llm_provider`` prefers the env over ``config.llm_provider``,
    # so the ambient shell must be pinned for either branch to be predictable.
    monkeypatch.setenv("LLM_PROVIDER", "deepseek")
    monkeypatch.delenv("DEEPSEEK_KEY", raising=False)
    monkeypatch.setattr(dh_config, "llm_provider", "deepseek")
    monkeypatch.setattr(dh_config, "llm_base_url", "http://127.0.0.1:9999/v1")
    monkeypatch.setattr(dh_config, "llm_api_key", "loopback-key")
    monkeypatch.setattr(dh_config, "llm_model", "loopback-model")

    client, model = resolve_chat_client("alice", "default")

    assert model == "loopback-model"
    assert str(client.base_url).rstrip("/") == "http://127.0.0.1:9999/v1"
    # The real resolve_api_key path fell through to the config key.
    assert client.api_key == "loopback-key"


def test_missing_key_names_the_provider_not_the_key(monkeypatch, tmp_path):
    from src.config import config as dh_config
    from talos_src.core.agent.persona_chat import (
        PersonaUnavailable, resolve_chat_client,
    )

    _isolate_settings(monkeypatch, tmp_path)
    monkeypatch.setenv("LLM_PROVIDER", "deepseek")
    monkeypatch.setattr(dh_config, "llm_provider", "deepseek")
    monkeypatch.setattr(dh_config, "llm_api_key", "")
    monkeypatch.setattr("src.auth_keys.resolve_api_key", lambda *a, **k: "")

    with pytest.raises(PersonaUnavailable) as caught:
        resolve_chat_client("alice", "deepseek-chat")

    assert "LLM API key" in str(caught.value)
    assert "loopback" not in str(caught.value)


def test_resolve_chat_model_default_is_the_configured_model(
        monkeypatch, tmp_path):
    from src.config import config as dh_config
    from talos_src.core.agent.persona_chat import resolve_chat_model

    _isolate_settings(monkeypatch, tmp_path)
    monkeypatch.setattr(dh_config, "llm_model", "loopback-model")

    assert resolve_chat_model("default") == "loopback-model"


def test_resolve_chat_model_maps_deepseek_chat_for_an_hf_user(
        monkeypatch, tmp_path):
    from src.config import config as dh_config
    from talos_src.core.agent.persona_chat import (
        resolve_chat_client, resolve_chat_model,
    )

    _isolate_settings(monkeypatch, tmp_path)
    settings = tmp_path / "data" / "users" / "alice" / "settings.json"
    settings.parent.mkdir(parents=True)
    settings.write_text(json.dumps({"llm_provider": "hf"}), encoding="utf-8")
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setattr(dh_config, "hf_token", "hf-loopback")
    monkeypatch.setattr(dh_config, "llm_base_url", "http://127.0.0.1:9999/v1")

    assert resolve_chat_model(
        "deepseek-chat", user_id="alice") == "Qwen/Qwen2.5-72B-Instruct"
    # The client must carry the same user-scoped mapping it will send.
    _, model = resolve_chat_client("alice", "deepseek-chat")
    assert model == "Qwen/Qwen2.5-72B-Instruct"


def test_resolve_chat_model_maps_deepseek_chat_for_the_hf_env(
        monkeypatch, tmp_path):
    from talos_src.core.agent.persona_chat import resolve_chat_model

    _isolate_settings(monkeypatch, tmp_path)
    monkeypatch.setenv("LLM_PROVIDER", "hf")

    assert resolve_chat_model("deepseek-chat") == "Qwen/Qwen2.5-72B-Instruct"


def test_a_legacy_deepseek_chat_note_follows_the_configured_default(
        monkeypatch, tmp_path):
    """Existing vault notes that named the old default model still run.

    ``model: deepseek-chat`` was the studio default for every note before
    the lab endpoint; once the configured model is anything else, that old
    default resolves to the configured one instead of asking the lab server
    for a model it does not serve.  An explicit custom id is never rewritten.
    """
    from src.config import config as dh_config
    from talos_src.core.agent.persona_chat import resolve_chat_model

    _isolate_settings(monkeypatch, tmp_path)
    monkeypatch.setenv("LLM_PROVIDER", "deepseek")
    monkeypatch.setattr(dh_config, "llm_model",
                        "Ar4ikov/Qwen4-35B-A3B-AWQ-INT4-W4A16-ASYM")

    assert resolve_chat_model(
        "deepseek-chat") == "Ar4ikov/Qwen4-35B-A3B-AWQ-INT4-W4A16-ASYM"
    assert resolve_chat_model(
        "deepseek-reasoner") == "deepseek-reasoner"
    assert resolve_chat_model(
        "RedHatAI/gemma-4-26B-A4B-it-FP8-Dynamic"
    ) == "RedHatAI/gemma-4-26B-A4B-it-FP8-Dynamic"


def test_resolve_chat_client_passes_a_self_hosted_model_through(
        monkeypatch, tmp_path):
    """A custom vLLM model id and the configured base URL go to the SDK."""
    from src.config import config as dh_config
    from talos_src.core.agent.persona_chat import resolve_chat_client

    _isolate_settings(monkeypatch, tmp_path)
    monkeypatch.setenv("LLM_PROVIDER", "deepseek")
    monkeypatch.delenv("DEEPSEEK_KEY", raising=False)
    monkeypatch.setattr(dh_config, "llm_provider", "deepseek")
    monkeypatch.setattr(dh_config, "llm_base_url",
                        "https://pangaia.ics.forth.gr/llm/gemma/v1")
    monkeypatch.setattr(dh_config, "llm_api_key", "test-lab-key")
    monkeypatch.setattr(dh_config, "llm_model",
                        "RedHatAI/gemma-4-26B-A4B-it-FP8-Dynamic")

    client, model = resolve_chat_client(
        "alice", "RedHatAI/gemma-4-26B-A4B-it-FP8-Dynamic")

    assert model == "RedHatAI/gemma-4-26B-A4B-it-FP8-Dynamic"
    assert str(client.base_url).rstrip("/") == (
        "https://pangaia.ics.forth.gr/llm/gemma/v1")
    assert client.api_key == "test-lab-key"
