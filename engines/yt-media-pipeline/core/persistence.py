"""Storage layer: SQLite (transactional collection) + DuckDB (analytics).

Both database schemas of the original projects are supported:
  - the political schema (Channels / Playlists / Vids / video_comments /
    metadata), and
  - the player schema (Songs / Artists / SongArtist) with the many-to-many
    join wired correctly.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import logging
from pathlib import Path
from typing import Any, Optional

import pandas as pd
import sqlite3 as sql


class StorageBackend(ABC):
    """Minimal storage interface shared by SQLite and DuckDB backends."""

    @abstractmethod
    def execute(self, query: str, params: Optional[tuple] = None) -> list[tuple]:
        """Execute a statement and return all resulting rows."""

    @abstractmethod
    def executemany(self, query: str, rows: list[tuple]) -> None:
        """Execute a statement once per row in `rows`."""

    @abstractmethod
    def query_df(self, query: str, params: Optional[tuple] = None) -> pd.DataFrame:
        """Execute a query and return the result as a pandas DataFrame."""

    @abstractmethod
    def commit(self) -> None:
        """Commit pending changes (no-op for auto-committing backends)."""

    @abstractmethod
    def table_exists(self, name: str) -> bool:
        """Return True if a table/view with `name` exists."""

    @abstractmethod
    def close(self) -> None:
        """Close the backend connection."""


class SqliteBackend(StorageBackend):
    """SQLite backend with WAL journaling.

    Exposes `.conn` and `.cursor` for compatibility with the legacy
    DataSaver code style.
    """

    def __init__(self, path: Path | str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # check_same_thread=False: the download queue's worker thread uses
        # a PlayerDatabase that was constructed on the Gradio handler
        # thread (SQLite serializes writers itself; each queue instance
        # uses its connection from its worker thread only).
        self.conn = sql.connect(str(self.path), check_same_thread=False)
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA foreign_keys=ON")
        self.cursor = self.conn.cursor()
        self.logger = logging.getLogger(__name__)
        self.logger.info("SQLite connection established to '%s'", self.path)

    def execute(self, query: str, params: Optional[tuple] = None) -> list[tuple]:
        cur = self.conn.execute(query, params or ())
        self.conn.commit()
        return cur.fetchall()

    def executemany(self, query: str, rows: list[tuple]) -> None:
        self.conn.executemany(query, rows)
        self.conn.commit()

    def query_df(self, query: str, params: Optional[tuple] = None) -> pd.DataFrame:
        return pd.read_sql_query(query, self.conn, params=params)

    def commit(self) -> None:
        self.conn.commit()

    def table_exists(self, name: str) -> bool:
        row = self.conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type IN ('table','view') AND name = ?",
            (name,),
        ).fetchone()
        return row is not None

    def close(self) -> None:
        self.conn.close()


class DuckDBBackend(StorageBackend):
    """DuckDB backend for analytics queries over exported CSVs / attached SQLite."""

    def __init__(self, path: Path | str):
        import duckdb  # heavy import kept lazy

        self.duckdb = duckdb
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = duckdb.connect(str(self.path))
        self.logger = logging.getLogger(__name__)
        self.logger.info("DuckDB connection established to '%s'", self.path)

    def execute(self, query: str, params: Optional[tuple] = None) -> list[tuple]:
        result = self.conn.execute(query, params or ())
        return result.fetchall() if result is not None else []

    def executemany(self, query: str, rows: list[tuple]) -> None:
        self.conn.executemany(query, rows)

    def query_df(self, query: str, params: Optional[tuple] = None) -> pd.DataFrame:
        return self.conn.execute(query, params or ()).df()

    def commit(self) -> None:
        # DuckDB is auto-committing; kept for interface parity.
        return None

    def table_exists(self, name: str) -> bool:
        rows = self.conn.execute(
            "SELECT 1 FROM information_schema.tables WHERE table_name = ?",
            (name,),
        ).fetchall()
        return len(rows) > 0

    def register_csv(self, csv_path: Path | str, name: str) -> None:
        """Register a CSV file as a queryable view/table."""
        csv_path = Path(csv_path)
        if not csv_path.exists():
            self.logger.warning("CSV not found for registration: %s", csv_path)
            return
        self.conn.execute(
            f"CREATE OR REPLACE VIEW {name} AS SELECT * FROM "
            f"read_csv_auto('{csv_path}')"
        )

    def attach_sqlite(self, sqlite_path: Path | str, alias: str = "s") -> bool:
        """Best-effort ATTACH of a SQLite database (requires the bundled
        sqlite extension). Returns True on success, False otherwise."""
        try:
            self.conn.execute(
                f"ATTACH '{sqlite_path}' AS {alias} (TYPE sqlite)"
            )
            self.logger.info("Attached SQLite '%s' as '%s'", sqlite_path, alias)
            return True
        except Exception as e:  # noqa: BLE001 — extension may be unavailable
            self.logger.warning("Could not attach SQLite '%s': %s", sqlite_path, e)
            return False

    def materialize(self, sql_query: str, table_name: str) -> None:
        """Materialize a query result into a persistent table."""
        self.conn.execute(
            f"CREATE OR REPLACE TABLE {table_name} AS {sql_query}"
        )

    def close(self) -> None:
        self.conn.close()


class Database(SqliteBackend):
    """Political-schema database: Channels, Playlists, Vids, video_comments,
    metadata. Maintains the legacy `.cursor`/`.conn` usage pattern."""

    def __init__(self, db_filename: Path | str = "youtube_channels.db"):
        super().__init__(db_filename)
        self.db_filename = str(db_filename)
        self.create_tables()

    def create_tables(self) -> None:
        """Create the political schema if it does not already exist."""
        logger = logging.getLogger(__name__)
        self.cursor.execute("""
            CREATE TABLE IF NOT EXISTS Channels (
                relational_channel_id INTEGER PRIMARY KEY AUTOINCREMENT,
                channel_id TEXT UNIQUE NOT NULL,
                title TEXT,
                description TEXT,
                published_at TEXT,
                video_count INTEGER DEFAULT 0,
                subscribers_count INTEGER DEFAULT 0,
                view_count INTEGER DEFAULT 0
            );
        """)
        self.cursor.execute("""
            CREATE TABLE IF NOT EXISTS Playlists (
                playlist_id INTEGER PRIMARY KEY AUTOINCREMENT,
                playlist_title TEXT,
                playlist_description TEXT,
                playlist_length INTEGER,
                playlist_publish_date TEXT,
                relational_channel_id INTEGER,
                playlist_url TEXT,
                playlist_youtube_id TEXT,
                FOREIGN KEY (relational_channel_id)
                    REFERENCES Channels (relational_channel_id)
            )
        """)
        self.cursor.execute("""
            CREATE TABLE IF NOT EXISTS Vids (
                video_id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT,
                viewCount INTEGER,
                video_length INTEGER,
                likeCount INTEGER,
                favoriteCount INTEGER,
                commentCount INTEGER,
                publish_date DATE,
                video_youtube_id TEXT,
                playlist_youtube_id TEXT,
                related_channel_id INTEGER,
                video_youtube_link TEXT,
                FOREIGN KEY (related_channel_id)
                    REFERENCES Channels (relational_channel_id)
            )
        """)
        self.cursor.execute("""
            CREATE TABLE IF NOT EXISTS video_comments (
                comment_id INTEGER PRIMARY KEY AUTOINCREMENT,
                related_channel_id INTEGER,
                comments TEXT,
                video_sum_comment_likes INTEGER,
                video_youtube_link TEXT,
                FOREIGN KEY (related_channel_id)
                    REFERENCES Channels (relational_channel_id)
            )
        """)
        self.cursor.execute("""
            CREATE TABLE IF NOT EXISTS metadata (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                last_processed_video_id TEXT,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        """)
        self.conn.commit()
        logger.info("Database '%s' tables initialized successfully.",
                    self.db_filename)

    def get_last_processed_video_id(self) -> Optional[str]:
        """Retrieve the last processed video ID from the metadata table."""
        try:
            self.cursor.execute(
                "SELECT last_processed_video_id FROM metadata "
                "ORDER BY timestamp DESC LIMIT 1"
            )
            result = self.cursor.fetchone()
            return result[0] if result else None
        except sql.OperationalError:
            self.logger.warning("Metadata table not available.")
            return None


class PlayerDatabase(SqliteBackend):
    """Player schema: Songs, Artists, SongArtist and Playlists/SongPlaylist
    (playlist downloads register a Playlists row and link each song)."""

    def __init__(self, db_filename: Path | str = "player.db"):
        super().__init__(db_filename)
        self.db_filename = str(db_filename)
        self.create_tables()

    def create_tables(self) -> None:
        """Create the player schema if it does not already exist."""
        logger = logging.getLogger(__name__)
        self.cursor.execute("""
            CREATE TABLE IF NOT EXISTS Songs (
                song_id INTEGER PRIMARY KEY,
                title TEXT,
                author TEXT,
                views INTEGER,
                length INTEGER,
                publish_date TEXT,
                link TEXT
            )
        """)
        self.cursor.execute("""
            CREATE TABLE IF NOT EXISTS Artists (
                artist_id INTEGER PRIMARY KEY,
                name TEXT UNIQUE
            )
        """)
        self.cursor.execute("""
            CREATE TABLE IF NOT EXISTS SongArtist (
                relation_id INTEGER PRIMARY KEY,
                song_id INTEGER,
                artist_id INTEGER,
                FOREIGN KEY (song_id) REFERENCES Songs (song_id),
                FOREIGN KEY (artist_id) REFERENCES Artists (artist_id)
            )
        """)
        self.cursor.execute("""
            CREATE TABLE IF NOT EXISTS Playlists (
                playlist_id INTEGER PRIMARY KEY,
                playlist_youtube_id TEXT,
                title TEXT,
                url TEXT,
                channel TEXT,
                fmt TEXT,
                downloaded_at TEXT,
                total_entries INTEGER,
                downloaded_count INTEGER
            )
        """)
        self.cursor.execute("""
            CREATE TABLE IF NOT EXISTS SongPlaylist (
                relation_id INTEGER PRIMARY KEY,
                song_id INTEGER,
                playlist_id INTEGER,
                FOREIGN KEY (song_id) REFERENCES Songs (song_id),
                FOREIGN KEY (playlist_id) REFERENCES Playlists (playlist_id)
            )
        """)
        self.conn.commit()
        logger.info("Player database '%s' tables initialized successfully.",
                    self.db_filename)

    def get_or_create_artist(self, name: str) -> int:
        """Return the artist_id for `name`, inserting it if new."""
        row = self.conn.execute(
            "SELECT artist_id FROM Artists WHERE name = ?", (name,)
        ).fetchone()
        if row:
            return row[0]
        cur = self.conn.execute(
            "INSERT INTO Artists (name) VALUES (?)", (name,)
        )
        self.conn.commit()
        return cur.lastrowid

    def save_song(self, title: str, author: str, views: int, length: int,
                  publish_date: str, link: str) -> tuple[int, int]:
        """Insert a song AND wire the SongArtist join table correctly.

        Returns
        -------
        tuple
            (song_id, artist_id)
        """
        artist_id = self.get_or_create_artist(author)

        cur = self.conn.execute(
            """
            INSERT INTO Songs (title, author, views, length, publish_date, link)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (title, author, views, length, publish_date, link),
        )
        song_id = cur.lastrowid

        self.conn.execute(
            "INSERT INTO SongArtist (song_id, artist_id) VALUES (?, ?)",
            (song_id, artist_id),
        )
        self.conn.commit()
        self.logger.info("Saved song '%s' (song_id=%s, artist_id=%s)",
                         title, song_id, artist_id)
        return song_id, artist_id

    def save_playlist(self, title: str, url: str, playlist_youtube_id: str,
                      channel: str, fmt: str, total_entries: int,
                      downloaded_at: str) -> int:
        """Insert a Playlists row (downloaded_count=0); return playlist_id."""
        cur = self.conn.execute(
            """
            INSERT INTO Playlists (playlist_youtube_id, title, url, channel,
                                   fmt, downloaded_at, total_entries,
                                   downloaded_count)
            VALUES (?, ?, ?, ?, ?, ?, ?, 0)
            """,
            (playlist_youtube_id, title, url, channel, fmt, downloaded_at,
             total_entries),
        )
        playlist_id = cur.lastrowid
        self.conn.commit()
        self.logger.info(
            "Registered playlist '%s' (playlist_id=%s, entries=%s)",
            title, playlist_id, total_entries)
        return playlist_id

    def link_song_to_playlist(self, song_id: int, playlist_id: int) -> None:
        """Wire a Song into the SongPlaylist join table."""
        self.conn.execute(
            "INSERT INTO SongPlaylist (song_id, playlist_id) VALUES (?, ?)",
            (song_id, playlist_id),
        )
        self.conn.commit()
        self.logger.info("Linked song_id=%s to playlist_id=%s",
                         song_id, playlist_id)

    def update_playlist_download_count(self, playlist_id: int,
                                       downloaded_count: int) -> None:
        """Set the final downloaded_count for a playlist download."""
        self.conn.execute(
            "UPDATE Playlists SET downloaded_count = ? WHERE playlist_id = ?",
            (downloaded_count, playlist_id),
        )
        self.conn.commit()
        self.logger.info("Playlist %s final downloaded_count=%s",
                         playlist_id, downloaded_count)

    def songs_by_artist(self, artist_name: str) -> pd.DataFrame:
        """The query that the legacy slqite3queries.py intended to support."""
        return self.query_df(
            """
            SELECT s.title, s.views, s.length, s.publish_date, s.link
            FROM Songs s
            JOIN SongArtist sa ON sa.song_id = s.song_id
            JOIN Artists a ON a.artist_id = sa.artist_id
            WHERE a.name = ?
            """,
            (artist_name,),
        )


class DatabaseHandler:
    """Pandas read layer over a StorageBackend (ported from the legacy
    EDA DatabaseHandler)."""

    def __init__(self, backend: StorageBackend | Path | str):
        if isinstance(backend, StorageBackend):
            self.backend = backend
        else:
            self.backend = SqliteBackend(backend)
        self.logger = logging.getLogger(__name__)

    def fetch_columns(self, table_name: str) -> pd.DataFrame:
        """Return column details (name, type) for a table."""
        if isinstance(self.backend, SqliteBackend):
            return self.backend.query_df(f"PRAGMA table_info({table_name})")
        return self.backend.query_df(f"DESCRIBE {table_name}")

    def execute_query(self, query: str,
                      params: Optional[tuple] = None) -> pd.DataFrame:
        """Execute a SQL query and return a pandas DataFrame."""
        return self.backend.query_df(query, params=params)

    def get_vids(self, columns=None) -> pd.DataFrame:
        """Fetch rows from the Vids table."""
        if columns:
            if isinstance(columns, list):
                columns = ", ".join(columns)
            return self.execute_query(f"SELECT {columns} FROM Vids")
        return self.execute_query("SELECT * FROM Vids")

    def get_channel(self) -> pd.DataFrame:
        return self.execute_query("SELECT * FROM Channels")

    def get_comments(self) -> pd.DataFrame:
        return self.execute_query("SELECT * FROM video_comments")

    def get_playlists(self) -> pd.DataFrame:
        return self.execute_query("SELECT * FROM Playlists")

    def get_video_comments(self) -> pd.DataFrame:
        return self.execute_query("SELECT * FROM video_comments")

    def get_dataset(self) -> list[pd.DataFrame]:
        """Return the core tables as DataFrames."""
        return [
            self.get_vids(), self.get_channel(),
            self.get_comments(), self.get_playlists(),
            self.get_video_comments(),
        ]

    def save_table_to_csv(self, table_name: str, save_path: Path | str) -> Path:
        """Export a table to CSV (the bridge into DuckDB analytics)."""
        save_path = Path(save_path)
        save_path.mkdir(parents=True, exist_ok=True)
        df = self.execute_query(f"SELECT * FROM {table_name}")
        file_path = save_path / f"{table_name}.csv"
        df.to_csv(file_path, index=False)
        self.logger.info("Table '%s' exported to '%s'", table_name, file_path)
        return file_path

    def close(self) -> None:
        self.backend.close()
