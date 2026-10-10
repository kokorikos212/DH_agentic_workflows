"""Agent-harness tool registration & behaviour tests (offline)."""

from __future__ import annotations

from pathlib import Path
import sqlite3

import pytest

import agent.tools  # noqa: F401 — importing registers every tool
from agent.registry import registry


def test_core_tools_registered():
    expected = {
        "harvest", "video_comments", "download_video", "download_playlist",
        "query_database", "list_directory",
        "propose_feature",
        "analyze", "export_obsidian", "export_rdf",
        "read_file", "write_file", "apply_edit", "run_tests", "rollback",
    }
    assert expected <= set(registry.names())


def test_download_video_tool_schema():
    schema = {m["name"]: m for m in registry.manifest()}["download_video"]
    props = schema["input_schema"]["properties"]
    assert {"url", "fmt", "output_dir", "save_name"} <= set(props)
    assert "url" in schema["input_schema"]["required"]


def test_download_video_rejects_bad_format():
    # fmt is validated before any network access — safe offline.
    out = registry.invoke("download_video", {"url": "x", "fmt": "ogg"})
    assert "Unsupported format" in out


def test_manifest_includes_new_tools():
    names = {entry["name"] for entry in registry.manifest()}
    assert {"query_database", "list_directory", "propose_feature"} <= names
    for entry in registry.manifest():
        if entry["name"] in {"query_database", "list_directory"}:
            assert entry["input_schema"]["type"] == "object"


@pytest.fixture
def political_db(tmp_path):
    db = tmp_path / "political.db"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE Vids (video_id INTEGER, title TEXT)")
    conn.execute("INSERT INTO Vids VALUES (1, 'Mock Video 1')")
    conn.commit()
    conn.close()
    return db


@pytest.fixture
def patch_db_path(tmp_path, monkeypatch):
    """Point PROJECT_ROOT and settings.database_path at tmp_path."""

    def _patch(db_path=None):
        monkeypatch.setattr(agent.tools, "PROJECT_ROOT", tmp_path)
        from config.settings import get_settings
        if db_path is not None:
            monkeypatch.setattr(get_settings(), "database_path", db_path)
        return get_settings()

    return _patch


def test_query_database_select(political_db, patch_db_path):
    patch_db_path(political_db)
    out = registry.invoke("query_database", {"sql": "SELECT * FROM Vids"})
    assert "Mock Video 1" in out
    assert "target=political" in out


def test_query_database_rejects_writes(political_db, patch_db_path):
    patch_db_path(political_db)
    for bad_sql in [
        "INSERT INTO Vids VALUES (2, 'x')",
        "UPDATE Vids SET title='x'",
        "DELETE FROM Vids",
        "DROP TABLE Vids",
        "CREATE TABLE Nope (id INTEGER)",
        "ALTER TABLE Vids ADD COLUMN x TEXT",
        "ATTACH 'other.db' AS o",
        "PRAGMA writable_schema=ON",
    ]:
        out = registry.invoke("query_database", {"sql": bad_sql})
        assert "only SELECT queries are permitted" in out, bad_sql


def test_query_database_missing_db(tmp_path, patch_db_path):
    patch_db_path(tmp_path / "nope.db")
    out = registry.invoke("query_database", {"sql": "SELECT * FROM Vids"})
    assert "Database file not found" in out


def test_query_database_custom_path(tmp_path, patch_db_path):
    patch_db_path()  # defaults unused — custom path drives everything
    custom = tmp_path / "custom.sqlite"
    conn = sqlite3.connect(custom)
    conn.execute("CREATE TABLE Notes (id INTEGER, text TEXT)")
    conn.execute("INSERT INTO Notes VALUES (1, 'hello')")
    conn.commit()
    conn.close()

    out = registry.invoke(
        "query_database", {"sql": "SELECT * FROM Notes",
                           "db_path": str(custom)})
    assert "hello" in out
    assert "target" in out and str(custom) in out


def test_query_database_blank_text_filter(tmp_path, patch_db_path):
    db = tmp_path / "political.db"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE Vids (video_id INTEGER, title TEXT)")
    conn.execute("INSERT INTO Vids VALUES (1, '')")
    conn.execute("INSERT INTO Vids VALUES (2, '   ')")
    conn.execute("INSERT INTO Vids VALUES (3, 'Real Title')")
    conn.commit()
    conn.close()
    patch_db_path(db)

    out = registry.invoke("query_database", {"sql": "SELECT * FROM Vids"})
    assert "Real Title" in out
    assert "blank_rows_dropped=2" in out

    out2 = registry.invoke("query_database", {
        "sql": "SELECT * FROM Vids", "filter_blank_text": False})
    assert "blank_rows_dropped" not in out2


def test_query_database_duckdb(tmp_path, monkeypatch):
    duckdb = pytest.importorskip("duckdb")
    analytics = tmp_path / "analytics.duckdb"
    conn = duckdb.connect(str(analytics))
    conn.execute("CREATE TABLE Vids AS SELECT 1 AS video_id, 'Mock' AS title")
    conn.close()

    monkeypatch.setattr(agent.tools, "PROJECT_ROOT", tmp_path)
    from config.settings import get_settings
    monkeypatch.setattr(get_settings(), "duckdb_path", analytics)

    out = registry.invoke(
        "query_database",
        {"sql": "SELECT * FROM Vids", "db_path": "duckdb"})
    assert "Mock" in out
    assert "target=duckdb" in out


def test_system_prompt_contains_schema_manifest():
    from agent.prompt import SYSTEM_PROMPT
    # Real column names must appear — a wrong manifest breeds bad SQL.
    assert "viewCount" in SYSTEM_PROMPT
    assert "likeCount" in SYSTEM_PROMPT
    assert "video_comments" in SYSTEM_PROMPT
    assert "related_channel_id" in SYSTEM_PROMPT
    assert "subscribers_count" in SYSTEM_PROMPT
    assert "SongArtist" in SYSTEM_PROMPT
    assert "SongPlaylist" in SYSTEM_PROMPT
    assert "downloaded_count" in SYSTEM_PROMPT
    assert "filter_blank_text=False" in SYSTEM_PROMPT


def test_build_system_prompt_embeds_skills():
    from agent.prompt import build_system_prompt
    prompt = build_system_prompt(registry)
    # The skills catalogue is embedded so intents are handled single-shot.
    assert "## Skills" in prompt
    assert "Database Inspection" in prompt
    assert "Random Comment Sampling" in prompt
    assert "End-to-End Pipeline Execution" in prompt
    assert "## Available tools" in prompt


def test_skills_manifest_matches_tool_signatures():
    """skills.md patterns must use real tool names/parameters — otherwise
    the agent follows patterns that fail validation."""
    import re
    from pathlib import Path
    # The skills catalogue ships with the vendored yt-media-pipeline engine.
    skills_path = (Path(__file__).resolve().parent.parent
                   / "engines" / "yt-media-pipeline" / "skills.md")
    skills = skills_path.read_text(encoding="utf-8")

    # Every `tool_name(...)` call in skills.md must name a registered tool.
    called = set(re.findall(r"`(\w+)\(", skills))
    registered = set(registry.names())
    assert called <= registered, f"unknown tools in skills.md: {called - registered}"

    # Sample parameters for known tools must exist in their schemas.
    harvest_schema = {m["name"]: m for m in registry.manifest()}["harvest"]
    assert "channel_ids" in harvest_schema["input_schema"]["properties"]
    assert "max_videos_per_channel" in harvest_schema["input_schema"]["properties"]
    query_schema = {m["name"]: m for m in registry.manifest()}["query_database"]
    assert "db_path" in query_schema["input_schema"]["properties"]
    assert "filter_blank_text" in query_schema["input_schema"]["properties"]


def test_list_directory(tmp_path, monkeypatch):
    monkeypatch.setattr(agent.tools, "PROJECT_ROOT", tmp_path)
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "moke.json").write_text("{}")
    (tmp_path / "README.md").write_text("# hi")

    out = registry.invoke("list_directory", {"relative_path": "data"})
    assert "[FILE] moke.json" in out

    out = registry.invoke("list_directory", {"relative_path": "."})
    assert "[DIR]  data/" in out
    assert "[FILE] README.md" in out

    out = registry.invoke("list_directory", {"relative_path": ".."})
    assert "escapes the project root" in out

    out = registry.invoke("list_directory", {"relative_path": "nope"})
    assert "does not exist" in out

    out = registry.invoke(
        "list_directory", {"relative_path": "README.md"})
    assert "not a directory" in out


class FakeDownloader:
    """Records constructor kwargs and answers like AudioDownloader."""

    captured: dict = {}
    kind: str = "Video"  # what identify_link_type answers

    def __init__(self, **kwargs):
        FakeDownloader.captured = kwargs

    def identify_link_type(self, raw):
        return FakeDownloader.kind

    def download_video(self, raw, fmt="mp3", save_name=None):
        return "/tmp/fake.mp3"

    def download_playlist(self, raw, fmt="mp3"):
        return ["/tmp/fake1.mp3", "/tmp/fake2.mp3"]


@pytest.fixture
def fake_downloader(monkeypatch):
    FakeDownloader.captured = {}
    FakeDownloader.kind = "Video"
    monkeypatch.setattr("core.audio.AudioDownloader", FakeDownloader)


@pytest.fixture
def patch_player_db(tmp_path, monkeypatch):
    """Point PROJECT_ROOT and settings.player_database_path at tmp_path."""
    monkeypatch.setattr(agent.tools, "PROJECT_ROOT", tmp_path)
    from config.settings import get_settings
    settings = get_settings()
    monkeypatch.setattr(settings, "player_database_path", Path("player.db"))
    monkeypatch.setattr(settings, "output_dir", Path("downloads"))
    return tmp_path


def test_download_playlist_tool_registered_and_schema():
    assert "download_playlist" in registry.names()
    entry = {m["name"]: m for m in registry.manifest()}["download_playlist"]
    assert set(entry["input_schema"]["properties"]) == {
        "url", "fmt", "output_dir"}
    assert "url" in entry["input_schema"]["required"]


def test_download_playlist_tool_rejects_bad_format():
    # fmt is validated before any network access — safe offline.
    out = registry.invoke("download_playlist", {"url": "x", "fmt": "ogg"})
    assert "Unsupported format" in out


def test_download_video_tool_injects_player_db(fake_downloader,
                                               patch_player_db):
    from core.persistence import PlayerDatabase

    out = registry.invoke("download_video", {"url": "https://example.com/v"})
    assert '"status": "ok"' in out
    player_db = FakeDownloader.captured["player_db"]
    assert isinstance(player_db, PlayerDatabase)
    assert Path(player_db.db_filename) == patch_player_db / "player.db"

    # Playlist URLs keep being rejected by the single-video tool.
    FakeDownloader.kind = "Playlist"
    out = registry.invoke("download_video", {"url": "https://example.com/pl"})
    assert "Playlist URLs are not supported" in out


def test_download_playlist_tool_constructs_downloader_with_player_db(
        fake_downloader, patch_player_db):
    from core.persistence import PlayerDatabase

    FakeDownloader.kind = "Playlist"
    out = registry.invoke("download_playlist",
                          {"url": "https://example.com/pl"})
    assert '"status": "ok"' in out
    assert '"downloaded": 2' in out
    player_db = FakeDownloader.captured["player_db"]
    assert isinstance(player_db, PlayerDatabase)
    assert Path(player_db.db_filename) == patch_player_db / "player.db"

    FakeDownloader.kind = "Video"
    out = registry.invoke("download_playlist",
                          {"url": "https://example.com/v"})
    assert "not a YouTube playlist URL" in out
