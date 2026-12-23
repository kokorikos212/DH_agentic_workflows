"""Environment-backed settings and leader directory for voter alignment.

All values are local-first and opt-in.  The sub-project never reads secrets
from files or logs; the FORTH embedding token is read from the environment
by the alignment engine only.
"""

from __future__ import annotations

import os
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional, Tuple

PACKAGE_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = PACKAGE_DIR.parents[1]

# FORTH Pangia embedding endpoint used by the optional rationale similarity
# metric.  The token is read from PANGAIA_EMBED_TOKEN and never stored here.
FORTH_EMBEDDINGS_ENDPOINT = (
    "https://pangaia.ics.forth.gr/embeddings/v1/embed"
)
FORTH_PRIMARY_MODEL = "nvidia/llama-nemotron-embed-1b-v2"
FORTH_FALLBACK_MODEL = "nomic-ai/nomic-embed-text-v2-moe"
FORTH_EMBEDDING_MODELS: Tuple[str, ...] = (
    FORTH_PRIMARY_MODEL,
    FORTH_FALLBACK_MODEL,
)
PANGAIA_EMBED_TOKEN_ENV = "PANGAIA_EMBED_TOKEN"
PANGAIA_EMBED_AUTH_HEADER_ENV = "PANGAIA_EMBED_AUTH_HEADER"

DEFAULT_API_PREFIX = "/api/v1/voter-alignment"
DEFAULT_SEED = 20261221

_TRUTHY = {"1", "true", "yes", "on"}
_FALSY = {"0", "false", "no", "off"}


def _env_str(name: str, default: str) -> str:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip()


def _env_int(name: str, default: int, *, minimum: int,
             maximum: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw.strip())
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from exc
    return max(minimum, min(maximum, value))


def _env_float(name: str, default: float, *, minimum: float,
               maximum: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw.strip())
    except ValueError as exc:
        raise ValueError(f"{name} must be a number, got {raw!r}") from exc
    if value != value or value in (float("inf"), float("-inf")):
        raise ValueError(f"{name} must be finite, got {raw!r}")
    return max(minimum, min(maximum, value))


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    lowered = raw.strip().lower()
    if lowered in _TRUTHY:
        return True
    if lowered in _FALSY:
        return False
    raise ValueError(f"{name} must be true or false, got {raw!r}")


def _env_path(name: str) -> Optional[Path]:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return None
    return Path(raw.strip()).expanduser()


def fold_text(value: Any) -> str:
    """Case-, accent- and separator-insensitive Greek/Latin matching key."""

    text = unicodedata.normalize("NFD", str(value or ""))
    text = "".join(char for char in text if not unicodedata.combining(char))
    text = text.replace("ς", "σ").casefold()
    text = re.sub(r"[_\-]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


@dataclass(frozen=True)
class LeaderProfile:
    """One politician known to the sub-project and their RAG store."""

    key: str
    display_name: str
    agent_id: str
    party: str = ""
    display_name_en: str = ""
    speaker_ids: Tuple[str, ...] = ()
    aliases: Tuple[str, ...] = ()

    @property
    def search_keys(self) -> Tuple[str, ...]:
        values: Iterable[str] = (
            self.key,
            self.agent_id,
            self.display_name,
            self.display_name_en,
            *self.speaker_ids,
            *self.aliases,
        )
        return tuple(dict.fromkeys(
            str(value).strip() for value in values if str(value).strip()))


@dataclass(frozen=True)
class Settings:
    """Resolved configuration for one sub-project process."""

    project_root: Path = PROJECT_ROOT
    package_dir: Path = PACKAGE_DIR
    prompts_dir: Path = PACKAGE_DIR / "prompts"
    leaders_path: Path = PACKAGE_DIR / "config" / "leaders.yaml"
    runs_dir: Path = PACKAGE_DIR / "runs"
    jobs_dir: Path = PACKAGE_DIR / "runs" / "jobs"
    default_user_id: str = "Panos"
    api_prefix: str = DEFAULT_API_PREFIX
    rag_top_k: int = 5
    rag_root: Optional[Path] = None
    # Gemma is the sub-project default: the six-stage chain historically
    # completes in ~1 minute on Gemma vs 7-15 minutes on the Qwen profile.
    llm_profile: str = "gemma"
    llm_model: str = ""
    seed: int = DEFAULT_SEED
    max_attempts: int = 2
    embedding_endpoint: str = FORTH_EMBEDDINGS_ENDPOINT
    embedding_models: Tuple[str, ...] = FORTH_EMBEDDING_MODELS
    embedding_timeout_s: float = 30.0
    embedding_token_env: str = PANGAIA_EMBED_TOKEN_ENV
    embedding_auth_header_env: str = PANGAIA_EMBED_AUTH_HEADER_ENV
    jobs_persist: bool = True

    @classmethod
    def from_env(cls) -> "Settings":
        """Read ``PLURALS_VOTER_*`` overrides (never cached)."""

        runs_dir = _env_path("PLURALS_VOTER_RUNS_DIR") or (
            PACKAGE_DIR / "runs")
        jobs_dir = _env_path("PLURALS_VOTER_JOBS_DIR") or (
            runs_dir / "jobs")
        custom_leaders = _env_path("PLURALS_VOTER_LEADERS_PATH")
        return cls(
            runs_dir=runs_dir,
            jobs_dir=jobs_dir,
            leaders_path=custom_leaders or (
                PACKAGE_DIR / "config" / "leaders.yaml"),
            default_user_id=_env_str("PLURALS_VOTER_USER_ID", "Panos"),
            api_prefix=_env_str("PLURALS_VOTER_API_PREFIX",
                                DEFAULT_API_PREFIX),
            rag_top_k=_env_int(
                "PLURALS_VOTER_RAG_TOP_K", 5, minimum=1, maximum=50),
            rag_root=_env_path("PLURALS_VOTER_RAG_ROOT"),
            llm_profile=_env_str("PLURALS_VOTER_LLM_PROFILE", "gemma"),
            llm_model=_env_str("PLURALS_VOTER_MODEL", ""),
            seed=_env_int(
                "PLURALS_VOTER_SEED", DEFAULT_SEED,
                minimum=0, maximum=2_147_483_647),
            max_attempts=_env_int(
                "PLURALS_VOTER_MAX_ATTEMPTS", 2, minimum=1, maximum=5),
            embedding_endpoint=_env_str(
                "PLURALS_VOTER_EMBEDDING_ENDPOINT",
                FORTH_EMBEDDINGS_ENDPOINT),
            embedding_timeout_s=_env_float(
                "PLURALS_VOTER_EMBEDDING_TIMEOUT", 30.0,
                minimum=1.0, maximum=300.0),
            jobs_persist=_env_bool("PLURALS_VOTER_JOBS_PERSIST", True),
        )


def _string_tuple(value: Any, field: str) -> Tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"leader {field} must be a list of strings")
    cleaned = []
    for item in value:
        text = str(item or "").strip()
        if text:
            cleaned.append(text)
    return tuple(dict.fromkeys(cleaned))


def load_leaders(path: Optional[Path] = None) -> Dict[str, LeaderProfile]:
    """Load ``leaders.yaml`` into validated :class:`LeaderProfile` records."""

    target = Path(path) if path else (
        PACKAGE_DIR / "config" / "leaders.yaml")
    try:
        import yaml
    except ImportError as exc:  # pragma: no cover - PyYAML is standard here
        raise RuntimeError(
            "PyYAML is required to read leaders.yaml") from exc
    try:
        raw = yaml.safe_load(target.read_text(encoding="utf-8"))
    except OSError as exc:
        raise FileNotFoundError(f"cannot read leaders file {target}: {exc}") from exc
    except yaml.YAMLError as exc:
        raise ValueError(f"invalid YAML in {target}: {exc}") from exc
    if not isinstance(raw, Mapping):
        raise ValueError(f"{target}: leaders file must be a mapping")
    entries = raw.get("leaders")
    if not isinstance(entries, Mapping) or not entries:
        raise ValueError(f"{target}: missing non-empty 'leaders' mapping")
    leaders: Dict[str, LeaderProfile] = {}
    for key, value in entries.items():
        profile_key = str(key or "").strip()
        if not profile_key:
            raise ValueError(f"{target}: leader key must not be blank")
        if not isinstance(value, Mapping):
            raise ValueError(f"{target}: leader {profile_key!r} must be a mapping")
        agent_id = str(value.get("agent_id") or "").strip()
        display_name = str(value.get("display_name") or "").strip()
        if not agent_id:
            raise ValueError(
                f"{target}: leader {profile_key!r} needs an agent_id")
        if not display_name:
            raise ValueError(
                f"{target}: leader {profile_key!r} needs a display_name")
        leaders[profile_key] = LeaderProfile(
            key=profile_key,
            display_name=display_name,
            display_name_en=str(value.get("display_name_en") or "").strip(),
            party=str(value.get("party") or "").strip(),
            agent_id=agent_id,
            speaker_ids=_string_tuple(
                value.get("speaker_ids"), "speaker_ids"),
            aliases=_string_tuple(value.get("aliases"), "aliases"),
        )
    return leaders


def resolve_leader(
    speaker_id: Any,
    leaders: Optional[Mapping[str, LeaderProfile]] = None,
) -> Optional[LeaderProfile]:
    """Resolve a leader key, alias, agent id or corpus speaker id."""

    target = str(speaker_id or "").strip()
    if not target:
        return None
    directory = leaders if leaders is not None else load_leaders()
    folded_target = fold_text(target)
    for profile in directory.values():
        if target in profile.search_keys:
            return profile
        if any(fold_text(key) == folded_target
               for key in profile.search_keys):
            return profile
    return None


__all__ = [
    "DEFAULT_API_PREFIX",
    "DEFAULT_SEED",
    "FORTH_EMBEDDING_MODELS",
    "FORTH_EMBEDDINGS_ENDPOINT",
    "FORTH_FALLBACK_MODEL",
    "FORTH_PRIMARY_MODEL",
    "LeaderProfile",
    "PACKAGE_DIR",
    "PANGAIA_EMBED_AUTH_HEADER_ENV",
    "PANGAIA_EMBED_TOKEN_ENV",
    "PROJECT_ROOT",
    "Settings",
    "fold_text",
    "load_leaders",
    "resolve_leader",
]
