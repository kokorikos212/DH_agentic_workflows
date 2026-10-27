"""
Tests for centralized configuration (src/config.py).
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pytest

from src.config import Config


class TestConfig:
    """Verify Config dataclass behaviour."""

    def test_project_root_resolves_to_repo_root(self):
        """Config.project_root should point at the repository that owns the data.

        The vendored config reads ``TALOS_PROJECT_ROOT`` (set by
        tests/conftest.py, exactly as app.py sets it) so the engine anchors its
        ``data/``, ``output/`` and ``.env`` to this repository. With the
        variable unset it falls back to the engine checkout — see
        docs/VENDORED.md.
        """
        cfg = Config()
        root = cfg.project_root
        assert root.is_dir()
        # The data-owning root is the one with the application entry point.
        assert (root / "app.py").exists()
        assert (root / "engines").is_dir()

    def test_output_dir_is_under_project_root(self):
        """output_dir should be a subdirectory of project_root."""
        cfg = Config()
        assert cfg.output_dir == cfg.project_root / "output"

    def test_test_suite_user_data_is_isolated_from_the_checkout(self):
        """The suite must never create accounts or projects in data/users.

        ``tests/conftest.py`` redirects the config singleton and the auth
        module at a session temporary directory. Without that fixture, tests
        that register users or resolve project sandboxes leave ``testuser``,
        ``provtest`` and similar folders in the repository.
        """
        from src import auth
        from src.config import config as suite_config

        checkout = Path(__file__).resolve().parent.parent
        assert suite_config.project_root != checkout
        assert not suite_config.project_root.is_relative_to(checkout)
        assert auth.USERS_DIR.is_relative_to(suite_config.project_root)

    def test_property_paths_are_absolute(self):
        """All path properties should be absolute Paths."""
        cfg = Config()
        for attr in [
            "output_dir",
            "data_dir",
            "graphs_dir",
            "rdf_dir",
            "conversations_dir",
            "verse_dir",
        ]:
            p = getattr(cfg, attr)
            assert isinstance(p, Path), f"{attr} is not a Path"
            assert p.is_absolute(), f"{attr} is not absolute"

    def test_default_values(self):
        """Sanity-check default settings."""
        cfg = Config()
        assert cfg.model == "deepseek-chat"
        assert cfg.max_iterations == 30
        assert cfg.spacy_model == "en_core_web_sm"
        assert cfg.deepseek_key == ""

    def test_ensure_output_dirs_creates_directories(self):
        """ensure_output_dirs should create all output subdirectories."""
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Config(project_root=Path(tmp))
            cfg.ensure_output_dirs()

            for d in [
                cfg.output_dir,
                cfg.graphs_dir,
                cfg.rdf_dir,
                cfg.conversations_dir,
                cfg.verse_dir,
            ]:
                assert d.exists(), f"{d} was not created"
                assert d.is_dir(), f"{d} is not a directory"

    def test_load_env_reads_key(self):
        """load_env should extract DEEPSEEK_KEY from a .env file."""
        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / ".env"
            env_file.write_text("DEEPSEEK_KEY=sk-test-key-12345\n")

            cfg = Config(project_root=Path(tmp))
            cfg.load_env(env_file=env_file)
            assert cfg.deepseek_key == "sk-test-key-12345"

    def test_load_env_reads_vlm_model_and_fallbacks(self):
        """The VLM selection comes from .env, not only from os.environ.

        Both fields have an ``os.environ`` default_factory, but this project
        parses ``.env`` by hand and never exports it, so without an explicit
        clause in ``load_env`` the values written there were silently ignored
        and the hardcoded defaults won.
        """
        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / ".env"
            env_file.write_text(
                "DEEPSEEK_KEY=sk-test-key-12345\n"
                "BYTEZ_VL_MODEL=vendor/primary-vlm\n"
                "VLM_FALLBACK_MODELS=vendor/fallback-a, vendor/fallback-b\n"
            )

            cfg = Config(project_root=Path(tmp))
            cfg.load_env(env_file=env_file)
            assert cfg.vl_model == "vendor/primary-vlm"
            assert cfg.vlm_fallback_models == ["vendor/fallback-a",
                                               "vendor/fallback-b"]

    def test_vlm_fallback_models_always_a_list(self):
        """With nothing configured the fallbacks are still a usable list."""
        cfg = Config()
        assert isinstance(cfg.vlm_fallback_models, list)
        assert cfg.vlm_fallback_models

    def test_load_env_missing_file_raises(self):
        """load_env should raise RuntimeError if .env doesn't exist."""
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Config(project_root=Path(tmp))
            with pytest.raises(RuntimeError, match="does not exist"):
                cfg.load_env(env_file=Path(tmp) / "nonexistent.env")

    def test_load_env_missing_key_raises(self):
        """load_env should raise RuntimeError if DEEPSEEK_KEY is absent."""
        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / ".env"
            env_file.write_text("OTHER_KEY=some_value\n")

            cfg = Config(project_root=Path(tmp))
            with pytest.raises(RuntimeError, match="not found"):
                cfg.load_env(env_file=env_file)


# ═══════════════════════════════════════════════════════════════════════════════
# LLM Provider Switching (DeepSeek ↔ Hugging Face Qwen)
# ═══════════════════════════════════════════════════════════════════════════════


class TestLLMProviderConfig:
    """Provider-aware defaults in Config."""

    def test_hf_provider_defaults_to_qwen(self, monkeypatch):
        """LLM_PROVIDER=hf → Qwen model + HF OpenAI-compatible endpoint."""
        from src.config import Config

        monkeypatch.setenv("LLM_PROVIDER", "hf")
        monkeypatch.delenv("LLM_MODEL", raising=False)
        monkeypatch.delenv("LLM_BASE_URL", raising=False)

        cfg = Config()
        assert cfg.llm_provider == "hf"
        assert cfg.llm_model == "Qwen/Qwen2.5-72B-Instruct"
        assert cfg.llm_base_url == "https://api-inference.huggingface.co/v1"

    def test_deepseek_defaults_unchanged(self, monkeypatch):
        """Default provider stays deepseek with the legacy model/URL."""
        from src.config import Config

        monkeypatch.delenv("LLM_PROVIDER", raising=False)
        monkeypatch.delenv("LLM_MODEL", raising=False)
        monkeypatch.delenv("LLM_BASE_URL", raising=False)

        cfg = Config()
        assert cfg.llm_provider == "deepseek"
        assert cfg.llm_model == "deepseek-chat"
        assert cfg.llm_base_url == "https://api.deepseek.com"

    def test_explicit_model_overrides_provider_default(self, monkeypatch):
        """An explicit LLM_MODEL always wins, even on the hf provider."""
        from src.config import Config

        monkeypatch.setenv("LLM_PROVIDER", "hf")
        monkeypatch.setenv("LLM_MODEL", "Qwen/Qwen2.5-Coder-32B-Instruct")

        cfg = Config()
        assert cfg.llm_model == "Qwen/Qwen2.5-Coder-32B-Instruct"


class TestLLMProviderPersistence:
    """Per-user provider preference in auth_keys."""

    def test_save_and_resolve_provider(self):
        from src.auth_keys import save_llm_provider, resolve_llm_provider

        save_llm_provider("provtest", "hf")
        assert resolve_llm_provider("provtest") == "hf"

        save_llm_provider("provtest", "deepseek")
        assert resolve_llm_provider("provtest") == "deepseek"

    def test_invalid_provider_rejected(self):
        from src.auth_keys import save_llm_provider

        msg = save_llm_provider("provtest", "openai")
        assert msg.startswith("Error")

    def test_unknown_user_falls_back_to_env(self, monkeypatch):
        from src.auth_keys import resolve_llm_provider

        monkeypatch.setenv("LLM_PROVIDER", "hf")
        assert resolve_llm_provider("no_such_user_xyz") == "hf"
        monkeypatch.delenv("LLM_PROVIDER", raising=False)
        assert resolve_llm_provider("no_such_user_xyz") == "deepseek"
