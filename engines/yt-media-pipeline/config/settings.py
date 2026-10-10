"""Centralized application configuration.

All runtime configuration is read from environment variables / a `.env` file
via pydantic-settings. No secrets or API keys are ever hardcoded in source.
"""

from functools import lru_cache
import json
import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
from typing import Optional

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings, loaded from the environment / `.env`."""

    # --- API ---
    api_key: str = ""
    yt_channel_ids: list[str] = []
    channel_ids_json: Path = Path("data/channel_ids.json")

    # --- Storage ---
    database_path: Path = Path("db/political.db")
    player_database_path: Path = Path("db/player.db")
    duckdb_path: Path = Path("db/analytics.duckdb")

    # --- Engine ---
    checkpoint_path: Path = Path("checkpoint.json")
    request_timeout_seconds: int = 30
    max_videos_per_channel: int = 0  # 0 = unlimited
    mock_data_path: Path = Path("data/moke.json")

    # --- Media ---
    proxy_file: Optional[Path] = None
    output_dir: Path = Path("downloads")
    #: Netscape-format cookies file for yt-dlp (private/unavailable videos).
    cookies_file: Optional[Path] = None

    # --- NLP ---
    model_path: Path = Path("models/2nt")

    # --- Exporters ---
    obsidian_vault_path: Path = Path("exports/vault")
    rdf_output_path: Path = Path("exports/graph.ttl")

    # --- Logging ---
    log_level: str = "INFO"
    log_dir: Path = Path("logs")
    log_max_bytes: int = 5 * 1024 * 1024
    log_backup_count: int = 5

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # [VENDORED PATCH] Re-anchor relative paths to the host application.
    #
    # The defaults above are deliberately settings-relative, and every
    # consumer resolves them against this checkout (`_resolve_settings_path`
    # in `agent/tools.py`, `_resolve_path` in `agent/channel_playlists.py`).
    # That is correct for this repo standalone.  But DH_agentic_workflows
    # vendors this package and owns the data, so it exports
    # TALOS_PROJECT_ROOT and every relative path here becomes absolute under
    # that root -- absolute, so the resolvers pass it through untouched, and
    # uniform, so no consumer has to know which mode it is in.
    #
    # Without the variable this is a no-op and behaviour is unchanged,
    # including for paths supplied through `.env` or the environment.
    @model_validator(mode="after")
    def _anchor_to_project_root(self) -> "Settings":
        root_value = os.environ.get("TALOS_PROJECT_ROOT")
        if not root_value:
            return self
        root = Path(root_value).expanduser()
        for name in type(self).model_fields:
            value = getattr(self, name)
            if isinstance(value, Path) and not value.is_absolute():
                setattr(self, name, root / value)
        return self


@lru_cache
def get_settings() -> Settings:
    """Return the cached Settings singleton."""
    return Settings()


def effective_channel_ids(settings: Settings | None = None) -> list[str]:
    """Resolve the channel IDs to crawl.

    Prefers `YT_CHANNEL_IDS` from the environment; falls back to
    `data/channel_ids.json` (party + media channel roster).
    """
    settings = settings or get_settings()
    if settings.yt_channel_ids:
        return settings.yt_channel_ids
    if settings.channel_ids_json.exists():
        with open(settings.channel_ids_json, encoding="utf-8") as f:
            roster = json.load(f)
        if isinstance(roster, dict):
            return [cid for cid in roster.values() if isinstance(cid, str)]
        if isinstance(roster, list):
            return roster
    return []


def setup_logging(level: str | None = None) -> None:
    """Configure the root logger: rotating file handler + console."""
    level = (level or get_settings().log_level).upper()
    log_dir = get_settings().log_dir
    log_dir.mkdir(parents=True, exist_ok=True)

    formatter = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    )

    file_handler = RotatingFileHandler(
        log_dir / "pipeline.log",
        maxBytes=get_settings().log_max_bytes,
        backupCount=get_settings().log_backup_count,
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)

    root = logging.getLogger()
    root.setLevel(level)
    # Avoid duplicate handlers when called repeatedly.
    for handler in root.handlers[:]:
        root.removeHandler(handler)
    root.addHandler(file_handler)
    root.addHandler(console_handler)
