"""
Centralized configuration for the ontological analysis pipeline.

All paths, API settings, and defaults live here.  Nothing reads from
disk or the environment until ``config.load_env()`` is called, so
importing this module is side-effect-free.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Config:
    """Single source of truth for all pipeline settings.

    Usage::

        from src.config import config
        config.load_env()
        client = openai.OpenAI(api_key=config.deepseek_key, base_url=config.deepseek_base_url)
    """

    # ── Paths ──────────────────────────────────────────────────────────

    # [VENDORED PATCH] The host application (DH_agentic_workflows) exports
    # TALOS_PROJECT_ROOT so this vendored copy anchors ``data/``, ``output/``
    # and ``.env`` to the app that owns them.  Standalone use of this repo is
    # unaffected: with the variable unset the default is unchanged.
    project_root: Path = field(
        default_factory=lambda: Path(
            os.environ.get("TALOS_PROJECT_ROOT")
            or Path(__file__).resolve().parent.parent
        )
    )

    @property
    def output_dir(self) -> Path:
        return self.project_root / "output"

    @property
    def data_dir(self) -> Path:
        return self.project_root / "data"

    @property
    def graphs_dir(self) -> Path:
        return self.output_dir / "graphs"

    @property
    def rdf_dir(self) -> Path:
        return self.output_dir / "rdf"

    @property
    def conversations_dir(self) -> Path:
        return self.output_dir / "conversations"

    @property
    def verse_dir(self) -> Path:
        return self.output_dir / "verse"

    # ── LLM provider (env-var driven) ────────────────────────────────────

    llm_provider: str = field(
        default_factory=lambda: os.getenv("LLM_PROVIDER", "deepseek")
    )
    llm_api_key: str = field(
        default_factory=lambda: os.getenv("DEEPSEEK_KEY") or os.getenv("LLM_API_KEY", "")
    )
    llm_base_url: str = field(
        default_factory=lambda: os.getenv("LLM_BASE_URL")
        or (
            # HF serverless OpenAI-compatible endpoint
            "https://api-inference.huggingface.co/v1"
            if os.getenv("LLM_PROVIDER", "deepseek") == "hf"
            else "https://api.deepseek.com"
        )
    )
    llm_model: str = field(
        default_factory=lambda: os.getenv("LLM_MODEL")
        or (
            "Qwen/Qwen2.5-72B-Instruct"
            if os.getenv("LLM_PROVIDER", "deepseek") == "hf"
            else "deepseek-chat"
        )
    )
    bytez_key: str = field(default_factory=lambda: os.getenv("BYTEZ_API_KEY", ""))
    hf_token: str = field(
        default_factory=lambda: os.getenv("HF_TOKEN", "")
        or os.getenv("HUGGINGFACE_HUB_TOKEN", "")
    )
    vl_model: str = field(
        default_factory=lambda: os.getenv("BYTEZ_VL_MODEL",
                                          "Qwen/Qwen2.5-VL-72B-Instruct")
    )
    # [VENDORED PATCH] Ordered fallbacks tried when the primary VLM has no
    # serving provider (the inference router raises StopIteration for a model
    # no provider hosts). Account-level errors — 402/401/403 — short-circuit
    # the whole chain instead, since those are not model-specific.
    vlm_fallback_models: list[str] = field(
        default_factory=lambda: [
            m.strip() for m in os.getenv(
                "VLM_FALLBACK_MODELS",
                "Qwen/Qwen2.5-VL-7B-Instruct,Qwen/Qwen2.5-VL-3B-Instruct",
            ).split(",") if m.strip()
        ]
    )
    whisper_model: str = field(
        default_factory=lambda: os.getenv("WHISPER_MODEL",
                                          "openai/whisper-large-v3-turbo")
    )
    bytez_api_url: str = field(
        default_factory=lambda: os.getenv("BYTEZ_API_URL", "https://api.bytez.com/v1/model/run")
    )
    max_iterations: int = 30

    # Legacy compat
    @property
    def deepseek_key(self) -> str:
        return self.llm_api_key

    @property
    def deepseek_base_url(self) -> str:
        return self.llm_base_url

    @property
    def model(self) -> str:
        return self.llm_model

    # ── NLP settings ───────────────────────────────────────────────────

    spacy_model: str = "en_core_web_sm"

    # ── Methods ────────────────────────────────────────────────────────

    def load_env(self, env_file: Path | None = None) -> None:
        """Load API keys from the project ``.env`` file.

        Supports ``DEEPSEEK_KEY``, ``HF_TOKEN``, ``GROQ_API_KEY``,
        ``OLLAMA_BASE_URL``, and ``BYTEZ_API_KEY``.

        Parameters
        ----------
        env_file:
            Optional explicit path to a ``.env`` file.  Defaults to
            ``<project_root>/.env``.
        """
        if env_file is None:
            env_file = self.project_root / ".env"

        if not env_file.exists():
            raise RuntimeError(
                f"API key not found.  {env_file} does not exist.  "
                "Copy .env.example to .env and add your key."
            )

        with open(env_file) as f:
            for line in f:
                line = line.strip()
                if line.startswith("DEEPSEEK_KEY=") or line.startswith("LLM_API_KEY="):
                    self.llm_api_key = line.split("=", 1)[1].strip()
                elif line.startswith("HF_TOKEN="):
                    self.hf_token = line.split("=", 1)[1].strip()
                elif line.startswith("BYTEZ_API_KEY="):
                    self.bytez_key = line.split("=", 1)[1].strip()
                # [VENDORED PATCH] These two are read here rather than only in
                # the dataclass default_factory: that factory runs at import
                # time against os.environ, and this .env file is parsed by hand
                # rather than exported, so an env-only lookup never saw them.
                elif line.startswith("BYTEZ_VL_MODEL="):
                    self.vl_model = line.split("=", 1)[1].strip()
                elif line.startswith("VLM_FALLBACK_MODELS="):
                    self.vlm_fallback_models = [
                        m.strip()
                        for m in line.split("=", 1)[1].split(",") if m.strip()
                    ]
                elif line.startswith("LLM_BASE_URL="):
                    self.llm_base_url = line.split("=", 1)[1].strip()
                elif line.startswith("LLM_MODEL="):
                    self.llm_model = line.split("=", 1)[1].strip()
                elif line.startswith("LLM_PROVIDER="):
                    self.llm_provider = line.split("=", 1)[1].strip().lower()
                elif line.startswith("WHISPER_MODEL="):
                    self.whisper_model = line.split("=", 1)[1].strip()

        # Provider-aware defaults when the .env file sets LLM_PROVIDER=hf
        # but leaves LLM_MODEL / LLM_BASE_URL unset
        if self.llm_provider == "hf" and not os.getenv("LLM_MODEL"):
            self.llm_model = "Qwen/Qwen2.5-72B-Instruct"
        if self.llm_provider == "hf" and not os.getenv("LLM_BASE_URL"):
            self.llm_base_url = "https://api-inference.huggingface.co/v1"

        # The LLM key is provider-dependent: HF provider uses HF_TOKEN
        if self.llm_provider == "hf":
            if not (self.hf_token or self.llm_api_key):
                raise RuntimeError(
                    "No HF token found for provider 'hf'.  "
                    "Add `HF_TOKEN=hf_...` to your .env file."
                )
        elif not self.llm_api_key:
            raise RuntimeError(
                "API key not found in .env file.  "
                "Add `DEEPSEEK_KEY=sk-...` or `LLM_API_KEY=...` to your .env file."
            )

    def ensure_output_dirs(self) -> None:
        """Create all output subdirectories if they don't exist."""
        for d in [
            self.output_dir,
            self.graphs_dir,
            self.rdf_dir,
            self.conversations_dir,
            self.verse_dir,
        ]:
            d.mkdir(parents=True, exist_ok=True)


# ── Multi-tenant project path helpers ─────────────────────────────────────


def resolve_project_dir(user_id: str, project_id: str) -> Path:
    """Return the absolute path to a user project root, creating dirs if missing."""
    base = config.project_root / "data" / "users" / user_id / "projects" / project_id
    (base / "documents").mkdir(parents=True, exist_ok=True)
    (base / "notes").mkdir(parents=True, exist_ok=True)
    (base / "graphs").mkdir(parents=True, exist_ok=True)
    return base


def resolve_documents_dir(user_id: str, project_id: str) -> Path:
    """Return the documents subdirectory for a user project."""
    return resolve_project_dir(user_id, project_id) / "documents"


# Singleton instance — call ``config.load_env()`` once at startup.
config = Config()
