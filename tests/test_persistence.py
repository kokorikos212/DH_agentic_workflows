"""PlayerDatabase schema & playlist registration unit tests (offline)."""

import sqlite3

from core.persistence import PlayerDatabase


def _table_names(db_path):
    conn = sqlite3.connect(db_path)
    rows = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'").fetchall()
    conn.close()
    return {row[0] for row in rows}


def _columns(db_path, table):
    conn = sqlite3.connect(db_path)
    cols = conn.execute(f"PRAGMA table_info({table})").fetchall()
    conn.close()
    return [col[1] for col in cols]


def test_create_tables_adds_playlist_tables(tmp_path):
    db = PlayerDatabase(tmp_path / "player.db")
    assert {"Songs", "Artists", "SongArtist", "Playlists",
            "SongPlaylist"} <= _table_names(db.db_filename)
    assert _columns(db.db_filename, "Playlists") == [
        "playlist_id", "playlist_youtube_id", "title", "url", "channel",
        "fmt", "downloaded_at", "total_entries", "downloaded_count"]
    assert _columns(db.db_filename, "SongPlaylist") == [
        "relation_id", "song_id", "playlist_id"]
    db.close()


def test_migration_preserves_existing_rows(tmp_path):
    db_path = tmp_path / "player.db"
    conn = sqlite3.connect(db_path)
    conn.executescript("""
        CREATE TABLE Songs (
            song_id INTEGER PRIMARY KEY, title TEXT, author TEXT,
            views INTEGER, length INTEGER, publish_date TEXT, link TEXT);
        CREATE TABLE Artists (artist_id INTEGER PRIMARY KEY, name TEXT UNIQUE);
        CREATE TABLE SongArtist (
            relation_id INTEGER PRIMARY KEY, song_id INTEGER,
            artist_id INTEGER);
        INSERT INTO Songs VALUES (1, 'Old Song', 'Old Artist', 5, 180,
                                  '2020-01-01', 'https://example.com/v');
        INSERT INTO Artists VALUES (1, 'Old Artist');
        INSERT INTO SongArtist VALUES (1, 1, 1);
    """)
    conn.commit()
    conn.close()

    db = PlayerDatabase(db_path)  # create_tables migrates the old file
    assert {"Playlists", "SongPlaylist"} <= _table_names(db.db_filename)
    row = db.conn.execute(
        "SELECT title, author FROM Songs WHERE song_id = 1").fetchone()
    assert row == ("Old Song", "Old Artist")
    db.close()


def test_save_playlist_returns_id_and_defaults(tmp_path):
    db = PlayerDatabase(tmp_path / "player.db")
    playlist_id = db.save_playlist(
        title="My Mix", url="https://example.com/pl",
        playlist_youtube_id="PL123", channel="Some Channel", fmt="mp3",
        total_entries=7, downloaded_at="2026-09-12T10:00:00")
    assert isinstance(playlist_id, int)
    row = db.conn.execute(
        "SELECT playlist_youtube_id, title, url, channel, fmt,"
        " downloaded_at, total_entries, downloaded_count"
        " FROM Playlists WHERE playlist_id = ?", (playlist_id,)).fetchone()
    assert row == ("PL123", "My Mix", "https://example.com/pl",
                   "Some Channel", "mp3", "2026-09-12T10:00:00", 7, 0)
    db.close()


def test_link_song_to_playlist_and_update_count(tmp_path):
    db = PlayerDatabase(tmp_path / "player.db")
    song_id, _artist_id = db.save_song(
        title="Song", author="Artist", views=1, length=60,
        publish_date="2026-01-01", link="https://example.com/v")
    playlist_id = db.save_playlist(
        title="P", url="u", playlist_youtube_id="id", channel="c",
        fmt="mp4", total_entries=1, downloaded_at="2026-09-12T10:00:00")

    db.link_song_to_playlist(song_id, playlist_id)
    row = db.conn.execute(
        "SELECT song_id, playlist_id FROM SongPlaylist").fetchone()
    assert row == (song_id, playlist_id)

    db.update_playlist_download_count(playlist_id, 1)
    count = db.conn.execute(
        "SELECT downloaded_count FROM Playlists WHERE playlist_id = ?",
        (playlist_id,)).fetchone()[0]
    assert count == 1
    db.close()
