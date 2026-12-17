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

# The model registry lives in its own module so changing models is one edit
# there; these re-exports keep the historic ``from src.config import ...`` API.
from .llm_profiles import (
    DEFAULT_LLM_PROFILE,
    DEEPSEEK_LLM_BASE_URL,
    DEEPSEEK_LLM_MODEL,
    HF_LLM_BASE_URL,
    HF_LLM_MODEL,
    LAB_GEMMA_BASE_URL,
    LAB_GEMMA_MODEL,
    LAB_LLM_BASE_URL,
    LAB_LLM_MODEL,
    LLM_PROFILES,
    LLMProfile,
    get_llm_profile,
    is_switchable_default_model,
    lab_deployment_profiles,
    uses_greek_repetition_penalty,
)


def _initial_profile() -> LLMProfile:
    """The profile selected by the process environment at import time."""
    explicit = os.getenv("LLM_PROFILE", "").strip()
    if explicit:
        return get_llm_profile(explicit)
    if os.getenv("LLM_PROVIDER", "").strip().lower() == "hf":
        return get_llm_profile("hf")
    return get_llm_profile(DEFAULT_LLM_PROFILE)


def default_llm_base_url(provider: str | None = None) -> str:
    """The endpoint used when ``LLM_BASE_URL`` is not configured."""
    if (provider or os.getenv("LLM_PROVIDER", "")).strip().lower() == "hf":
        return get_llm_profile("hf").base_url
    return _initial_profile().base_url


def default_llm_model(provider: str | None = None) -> str:
    """The model id used when ``LLM_MODEL`` is not configured."""
    if (provider or os.getenv("LLM_PROVIDER", "")).strip().lower() == "hf":
        return get_llm_profile("hf").model
    return _initial_profile().model


def _env_flag(name: str, default: bool = False) -> bool:
    """Parse a boolean environment variable (``1/true/yes/on``)."""
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def is_deepseek_endpoint(base_url: str | None = None) -> bool:
    """True when *base_url* is the public DeepSeek API itself.

    ``DEEPSEEK_KEY`` is a provider-specific credential.  It is only sent to
    a DeepSeek endpoint; on the lab's OpenAI-compatible servers the generic
    ``LLM_API_KEY`` is used, so a key saved for the public API can neither
    leak to the self-hosted server nor shadow the server-wide lab key.
    """
    url = (base_url if base_url is not None
           else os.getenv("LLM_BASE_URL", ""))
    url = url.strip() or default_llm_base_url()
    return "deepseek.com" in url.lower()


@dataclass
class Config:
    """Single source of truth for all pipeline settings.

    Usage::

        from src.config import config
        config.load_env()
        from src.llm import build_chat_client, resolve_llm_target
        client = build_chat_client(resolve_llm_target(""))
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

    # ── LLM provider (profile- and env-var driven) ───────────────────────
    # ``llm_profile`` selects the row in ``LLM_PROFILES``; the endpoint and
    # model below are that profile's values unless ``LLM_BASE_URL`` /
    # ``LLM_MODEL`` override them.  The ``*_explicit`` flags record which
    # happened, so a per-user legacy provider switch never silently replaces
    # an operator's explicit deployment setting.

    llm_profile: str = field(
        default_factory=lambda: _initial_profile().name
    )
    llm_provider: str = field(
        default_factory=lambda: (
            os.getenv("LLM_PROVIDER") or _initial_profile().provider)
    )
    llm_api_key: str = field(
        default_factory=lambda: (
            os.getenv("LLM_API_KEY") or os.getenv("DEEPSEEK_KEY", ""))
    )
    #: Which variable supplied ``llm_api_key``.  Resolution refuses to send a
    #: ``DEEPSEEK_KEY`` (a provider-specific credential) to a non-DeepSeek
    #: endpoint such as the lab's vLLM server.
    llm_api_key_source: str = field(
        default_factory=lambda: (
            "LLM_API_KEY" if os.getenv("LLM_API_KEY")
            else ("DEEPSEEK_KEY" if os.getenv("DEEPSEEK_KEY") else ""))
    )
    llm_base_url: str = field(
        default_factory=lambda: (
            os.getenv("LLM_BASE_URL") or _initial_profile().base_url)
    )
    llm_model: str = field(
        default_factory=lambda: (
            os.getenv("LLM_MODEL") or _initial_profile().model)
    )
    llm_base_url_explicit: bool = field(
        default_factory=lambda: bool(os.getenv("LLM_BASE_URL", "").strip())
    )
    llm_model_explicit: bool = field(
        default_factory=lambda: bool(os.getenv("LLM_MODEL", "").strip())
    )
    #: Whether a thinking-capable model (Qwen 3.x/4, Gemma 4) should emit
    #: its chain-of-thought.  On by default for the configured API
    #: endpoint(s) the Talos system uses; set ``LLM_THINKING=0`` to turn it
    #: off.  Callers with a small token budget or a strict JSON/utility
    #: response opt out per request (``enable_thinking: false``).
    llm_thinking: bool = field(
        default_factory=lambda: _env_flag("LLM_THINKING", True)
    )
    #: Slow System-2 DeepThought: allocate reasoning tokens and ask a
    #: thinking-capable endpoint to emit its private trace.  On by default
    #: for every chat surface; a request or ``LLM_DEEPTHOUGHT_ENABLED=0``
    #: can still turn it off per turn.
    llm_deepthought_enabled: bool = field(
        default_factory=lambda: _env_flag("LLM_DEEPTHOUGHT_ENABLED", True)
    )
    #: Provider output budget: enough for the trace plus the spoken answer.
    llm_max_tokens: int = field(
        default_factory=lambda: int(os.getenv("LLM_MAX_TOKENS", "3072"))
    )
    llm_reasoning_effort: str = field(
        default_factory=lambda: os.getenv("LLM_REASONING_EFFORT", "high")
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

        Supports ``LLM_PROFILE`` (``qwen`` / ``gemma`` / ``deepseek`` /
        ``hf``), ``LLM_API_KEY`` (the generic key for the lab's
        OpenAI-compatible server), its legacy alias ``DEEPSEEK_KEY``, the
        per-field overrides ``LLM_BASE_URL`` / ``LLM_MODEL`` /
        ``LLM_PROVIDER``, the ``LLM_THINKING`` and
        ``LLM_DEEPTHOUGHT_ENABLED`` toggles (both on by default), ``HF_TOKEN``,
        ``GROQ_API_KEY``, ``OLLAMA_BASE_URL``, and ``BYTEZ_API_KEY``.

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

        # Which llm_* entries the file itself supplies.  The dataclass
        # defaults already answer "what if nothing is configured", so these
        # flags exist so the provider-aware pass below cannot overwrite a
        # value the operator wrote in .env.
        env_api_key = ""
        env_deepseek_key = ""
        env_base_url = ""
        env_model = ""
        env_profile = ""
        env_provider = ""

        with open(env_file) as f:
            for line in f:
                line = line.strip()
                if line.startswith("LLM_API_KEY="):
                    env_api_key = line.split("=", 1)[1].strip()
                elif line.startswith("DEEPSEEK_KEY="):
                    env_deepseek_key = line.split("=", 1)[1].strip()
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
                    env_base_url = line.split("=", 1)[1].strip()
                    self.llm_base_url = env_base_url
                elif line.startswith("LLM_MODEL="):
                    env_model = line.split("=", 1)[1].strip()
                    self.llm_model = env_model
                elif line.startswith("LLM_PROFILE="):
                    env_profile = line.split("=", 1)[1].strip().lower()
                elif line.startswith("LLM_THINKING="):
                    self.llm_thinking = (
                        line.split("=", 1)[1].strip().lower()
                        in {"1", "true", "yes", "on"})
                elif line.startswith("LLM_DEEPTHOUGHT_ENABLED="):
                    self.llm_deepthought_enabled = (
                        line.split("=", 1)[1].strip().lower()
                        in {"1", "true", "yes", "on"})
                elif line.startswith("LLM_MAX_TOKENS="):
                    try:
                        self.llm_max_tokens = int(
                            line.split("=", 1)[1].strip())
                    except ValueError:
                        pass
                elif line.startswith("LLM_REASONING_EFFORT="):
                    self.llm_reasoning_effort = (
                        line.split("=", 1)[1].strip())
                elif line.startswith("LLM_PROVIDER="):
                    env_provider = line.split("=", 1)[1].strip().lower()
                    self.llm_provider = env_provider
                elif line.startswith("WHISPER_MODEL="):
                    self.whisper_model = line.split("=", 1)[1].strip()

        # ``LLM_API_KEY`` is the generic credential and wins over the legacy
        # ``DEEPSEEK_KEY`` alias when both appear in the file.  DEEPSEEK_KEY
        # remains accepted so an existing deployment .env keeps working.
        if env_api_key or env_deepseek_key:
            self.llm_api_key = env_api_key or env_deepseek_key
            self.llm_api_key_source = (
                "LLM_API_KEY" if env_api_key else "DEEPSEEK_KEY")
        if env_base_url:
            self.llm_base_url_explicit = True
        if env_model:
            self.llm_model_explicit = True

        # Select the profile: an explicit LLM_PROFILE wins; otherwise the
        # legacy LLM_PROVIDER=hf selects the Hub profile.  An explicit
        # endpoint or model always overrides the profile, so an ad-hoc
        # deployment needs no table entry.
        selected_profile = (os.getenv("LLM_PROFILE", "").strip()
                            or env_profile)
        if selected_profile:
            self.llm_profile = get_llm_profile(selected_profile).name
        elif self.llm_provider == "hf":
            self.llm_profile = "hf"
        profile = get_llm_profile(self.llm_profile)
        if not env_provider and not os.getenv("LLM_PROVIDER"):
            self.llm_provider = profile.provider
        if not env_base_url and not os.getenv("LLM_BASE_URL"):
            self.llm_base_url = profile.base_url
            self.llm_base_url_explicit = False
        if not env_model and not os.getenv("LLM_MODEL"):
            self.llm_model = profile.model
            self.llm_model_explicit = False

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
                "Add `LLM_API_KEY=...` for the lab endpoint (or "
                "`DEEPSEEK_KEY=sk-...` for the DeepSeek API) to your .env file."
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


def _safe_path_component(value: object, label: str) -> str:
    """Validate one path component without silently normalising it."""
    if not isinstance(value, str):
        raise ValueError(f"{label} must be a string")
    text = value.strip()
    if not text or len(text) > 80:
        raise ValueError(f"invalid {label}")
    if text in (".", "..") or any(ch in text for ch in ("/", "\\", "\x00")):
        raise ValueError(f"invalid {label}")
    return text


def resolve_project_dir(user_id: str, project_id: str) -> Path:
    """Return the absolute path to a user project root.

    [VENDORED PATCH] Pure resolution: it creates no directories. Reads must
    not leave empty folders behind, and the old skeleton (documents/notes/
    graphs) is deprecated — each writer creates the parent it needs. User and
    project ids are validated as single path components so a crafted
    ``project_id``/``user_id`` cannot traverse into another account's tree.
    """
    clean_user = _safe_path_component(user_id, "user_id")
    clean_project = _safe_path_component(project_id, "project_id")
    root = config.project_root / "data" / "users" / clean_user / "projects" / clean_project
    try:
        users_root = (config.project_root / "data" / "users" / clean_user
                      / "projects").resolve()
        resolved = root.resolve()
    except OSError as exc:
        raise ValueError("invalid project path") from exc
    if resolved != users_root and users_root not in resolved.parents:
        raise ValueError("invalid project path")
    return root


def resolve_documents_dir(user_id: str, project_id: str) -> Path:
    """Return the documents subdirectory for a user project."""
    return resolve_project_dir(user_id, project_id) / "documents"


# Singleton instance — call ``config.load_env()`` once at startup.
config = Config()
