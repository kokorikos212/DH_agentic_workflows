"""Local-only LLM endpoint policy for answer_reframing_pipeline.

The subsystem may call only the lab's local vLLM endpoints (the
``pangaia.ics.forth.gr/llm/...`` paths, loopback, or private-network hosts).
Every other endpoint is refused before any request is made.  Credentials are
resolved from the repository's existing profile/auth-key configuration; they
are never written into manifests or artifacts.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple
from urllib.parse import urlparse

PIPELINE_NAME = "answer_reframing_pipeline"
NETWORK_POLICY = "local-vllm-only"
DEFAULT_PRIMARY_PROFILE = "qwen"
DEFAULT_AGREEMENT_PROFILE = "gemma"
LOCAL_ENDPOINT_PROFILES: Dict[str, Dict[str, str]] = {
    "qwen": {
        "role": "primary panel",
        "base_url": "https://pangaia.ics.forth.gr/llm/qwen/v1",
    },
    "gemma": {
        "role": "secondary agreement panel",
        "base_url": "https://pangaia.ics.forth.gr/llm/gemma/v1",
    },
}

PROJECT_ROOT = Path(__file__).resolve().parent.parent
HOST_ALLOWED_PANGAIA = "pangaia.ics.forth.gr"
PRIVATE_HOST_PREFIXES = (
    "139.91.", "10.", "192.168.",
    "172.16.", "172.17.", "172.18.", "172.19.", "172.20.", "172.21.",
    "172.22.", "172.23.", "172.24.", "172.25.", "172.26.", "172.27.",
    "172.28.", "172.29.", "172.30.", "172.31.",
)


def is_local_llm_endpoint(url: str) -> bool:
    """Return True only for local lab vLLM paths / loopback / private hosts."""

    parsed = urlparse(str(url or ""))
    host = (parsed.hostname or "").lower()
    if parsed.scheme not in {"http", "https"} or not host:
        return False
    if host == HOST_ALLOWED_PANGAIA:
        return parsed.path.startswith("/llm/")
    if host in {"localhost", "127.0.0.1", "::1"}:
        return True
    for prefix in PRIVATE_HOST_PREFIXES:
        if host.startswith(prefix):
            return True
    return False


def resolve_lab_backend(profile_name: str,
                        requested_model: str = "") -> Tuple[Any, Dict[str, Any]]:
    """Resolve a configured local profile into an OpenAI-compatible backend.

    The endpoint URL is validated against :func:`is_local_llm_endpoint` before
    constructing the backend.  ``/models`` is queried for model discovery; if
    the configured profile model is not advertised, the first advertised model
    is used unless the caller explicitly requested a model.
    """

    from talos_src import paths

    paths.bind_engine_paths()

    from src.auth_keys import resolve_llm_api_key
    from src.config import config
    from src.llm_profiles import get_llm_profile

    from talos_src.core.plurals_runtime import OpenAICompatibleBackend
    from .question import ReverseQuestionError

    if not getattr(config, "llm_api_key", ""):
        env_file = PROJECT_ROOT / ".env"
        if env_file.exists():
            config.load_env(env_file)
    profile = get_llm_profile(profile_name)
    api_key = resolve_llm_api_key("", profile.provider)
    if not api_key:
        raise ReverseQuestionError(
            f"No credential configured for profile '{profile.name}' "
            f"(needs {profile.key_name})")
    if not is_local_llm_endpoint(profile.base_url):
        raise ReverseQuestionError(
            f"Refusing non-local LLM endpoint for profile '{profile.name}': "
            f"{profile.base_url}")
    backend = OpenAICompatibleBackend(
        model=requested_model or profile.model,
        base_url=profile.base_url,
        api_key=api_key,
        timeout=240.0,
        max_retries=1,
        enable_thinking=False,
    )
    advertised = backend.list_models()
    if requested_model:
        served = requested_model
    elif profile.model in advertised or not advertised:
        served = profile.model
    else:
        served = advertised[0]
    if advertised and served not in advertised:
        raise ReverseQuestionError(
            f"requested model {served!r} is not advertised by profile "
            f"'{profile.name}' (served: {advertised})")
    backend.model = served
    info = {
        "profile": profile.name,
        "provider": profile.provider,
        "base_url": profile.base_url,
        "profile_model": profile.model,
        "served_model": served,
        "advertised_models": advertised,
    }
    return backend, info
