"""Core package: unified engine, persistence, proxy and audio handling."""

from core.engine import (
    CheckpointManager,
    Crawler,
    DataSaver,
    MockEngine,
    QuotaExceededError,
    YouTubeAPIClient,
    YouTubePlaylist,
)
from core.persistence import (
    Database,
    DatabaseHandler,
    DuckDBBackend,
    PlayerDatabase,
    SqliteBackend,
    StorageBackend,
)

__all__ = [
    "CheckpointManager",
    "Crawler",
    "DataSaver",
    "MockEngine",
    "QuotaExceededError",
    "YouTubeAPIClient",
    "YouTubePlaylist",
    "Database",
    "DatabaseHandler",
    "DuckDBBackend",
    "PlayerDatabase",
    "SqliteBackend",
    "StorageBackend",
]
