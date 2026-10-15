"""Reshaped media downloader unit tests (offline — no network)."""

import pytest

from tests.conftest import FakeYDL
from core.audio import AudioDownloader


@pytest.fixture
def downloader(tmp_path):
    return AudioDownloader(output_directory=tmp_path / "downloads")


def test_ydl_options_audio_extracts_stream(downloader):
    opts = downloader._ydl_options("/tmp", fmt="mp3")
    assert opts["format"] == "bestaudio/best"
    assert "merge_output_format" not in opts
    post = opts["postprocessors"][0]
    assert post["key"] == "FFmpegExtractAudio"
    assert post["preferredcodec"] == "mp3"
    assert post["preferredquality"] == "320"
    assert opts["noplaylist"] is True


def test_ydl_options_video_merges_to_mp4(downloader):
    opts = downloader._ydl_options("/tmp", fmt="mp4")
    assert opts["format"] == "bestvideo+bestaudio/best"
    assert opts["merge_output_format"] == "mp4"
    # Video downloads must not run the audio-extraction postprocessor.
    assert "postprocessors" not in opts
    assert opts["noplaylist"] is True


def test_ydl_options_rejects_unknown_format(downloader):
    with pytest.raises(ValueError, match="Unsupported format 'ogg'"):
        downloader._ydl_options("/tmp", fmt="ogg")


def test_ydl_options_custom_save_name(downloader):
    opts = downloader._ydl_options("/tmp", fmt="mp3", save_name="My Song!")
    assert opts["outtmpl"] == "/tmp/My Song!.%(ext)s"


def test_ydl_options_save_name_strips_media_extension(downloader):
    opts = downloader._ydl_options("/tmp", fmt="mp4", save_name="clip.mp4")
    assert opts["outtmpl"] == "/tmp/clip.%(ext)s"


def test_ydl_options_save_name_sanitizes_invalid_chars(downloader):
    opts = downloader._ydl_options("/tmp", fmt="mp3", save_name='a/b:c*?"<')
    assert opts["outtmpl"] == "/tmp/abc.%(ext)s"


def test_download_audio_alias_delegates_to_download_video(downloader, monkeypatch):
    calls = []

    def fake_download_video(url, custom_folder=None, fmt="mp3", proxy=None,
                            save_name=None):
        calls.append((url, fmt, save_name))
        return f"downloaded.{fmt}"

    monkeypatch.setattr(downloader, "download_video", fake_download_video)
    result = downloader.download_audio("https://example.com/v", fmt="m4a",
                                       save_name="custom")
    assert result == "downloaded.m4a"
    assert calls == [("https://example.com/v", "m4a", "custom")]


# ---------------------------------------------------------------------- #
# Playlist registration tests (fake yt-dlp, offline)
# ---------------------------------------------------------------------- #


@pytest.fixture
def playlist_downloader(tmp_path):
    from core.persistence import PlayerDatabase
    return AudioDownloader(
        output_directory=tmp_path / "downloads",
        player_db=PlayerDatabase(tmp_path / "player.db"))


def test_download_playlist_registers_playlist_and_songs(
        playlist_downloader, fake_ytdl):
    files = playlist_downloader.download_playlist(
        "https://example.com/playlist", fmt="mp3")
    assert len(files) == 2

    db = playlist_downloader.player_db
    row = db.conn.execute(
        "SELECT playlist_youtube_id, title, url, channel, fmt,"
        " total_entries, downloaded_count FROM Playlists").fetchone()
    assert row == ("PLtest123", "Test Playlist",
                   "https://example.com/playlist", "Playlist Channel",
                   "mp3", 2, 2)
    songs = db.conn.execute(
        "SELECT link FROM Songs ORDER BY song_id").fetchall()
    assert [s[0] for s in songs] == ["https://example.com/v1",
                                     "https://example.com/v2"]
    playlist_id = db.conn.execute(
        "SELECT playlist_id FROM Playlists").fetchone()[0]
    links = db.conn.execute(
        "SELECT song_id, playlist_id FROM SongPlaylist").fetchall()
    assert len(links) == 2
    assert all(pid == playlist_id for _, pid in links)


def test_download_playlist_one_failure_still_links_others(
        playlist_downloader, fake_ytdl, monkeypatch):
    monkeypatch.setitem(FakeYDL.PLAYLIST, "entries", [
        {"url": "https://example.com/v1", "id": "vid1"},
        {"url": FakeYDL.FAIL_URL, "id": "fail"},
    ])
    files = playlist_downloader.download_playlist(
        "https://example.com/playlist", fmt="mp3")
    assert len(files) == 1

    db = playlist_downloader.player_db
    count = db.conn.execute(
        "SELECT downloaded_count FROM Playlists").fetchone()[0]
    assert count == 1
    links = db.conn.execute("SELECT * FROM SongPlaylist").fetchall()
    assert len(links) == 1


def test_download_playlist_no_entries_registers_zero_counts(
        playlist_downloader, fake_ytdl, monkeypatch):
    monkeypatch.setitem(FakeYDL.PLAYLIST, "entries", [])
    files = playlist_downloader.download_playlist(
        "https://example.com/playlist", fmt="mp4")
    assert files == []
    row = playlist_downloader.player_db.conn.execute(
        "SELECT total_entries, downloaded_count FROM Playlists").fetchone()
    assert row == (0, 0)


def test_download_playlist_without_player_db_creates_no_db(
        tmp_path, fake_ytdl):
    downloader = AudioDownloader(output_directory=tmp_path / "downloads")
    files = downloader.download_playlist("https://example.com/playlist")
    assert len(files) == 2
    assert not (tmp_path / "player.db").exists()


def test_download_video_sets_last_song_id(tmp_path, fake_ytdl):
    from core.persistence import PlayerDatabase

    db = PlayerDatabase(tmp_path / "player.db")
    downloader = AudioDownloader(output_directory=tmp_path / "downloads",
                                 player_db=db)
    path = downloader.download_video("https://example.com/v1", fmt="mp3")
    assert path is not None
    song_id = db.conn.execute("SELECT song_id FROM Songs").fetchone()[0]
    assert downloader._last_song_id == song_id

    # A failed download resets the bookmark so no stale id is linked.
    assert downloader.download_video(FakeYDL.FAIL_URL) is None
    assert downloader._last_song_id is None


def test_download_video_without_player_db_leaves_bookmark_none(
        tmp_path, fake_ytdl):
    downloader = AudioDownloader(output_directory=tmp_path / "downloads")
    assert downloader.download_video("https://example.com/v1") is not None
    assert downloader._last_song_id is None


# ---------------------------------------------------------------------- #
# on_event emission tests (GUI live-log channel)
# ---------------------------------------------------------------------- #

def test_on_event_receives_video_emissions(tmp_path, fake_ytdl):
    events: list[str] = []
    downloader = AudioDownloader(output_directory=tmp_path / "downloads",
                                 on_event=events.append)
    path = downloader.download_video("https://example.com/v1", fmt="mp3")
    assert path is not None
    assert any(m.startswith("⬇ Downloading:") for m in events)
    assert any("Media saved to" in m for m in events)


def test_download_playlist_emits_progress_lines(tmp_path, fake_ytdl):
    events: list[str] = []
    downloader = AudioDownloader(output_directory=tmp_path / "downloads",
                                 on_event=events.append)
    files = downloader.download_playlist("https://example.com/playlist")
    assert len(files) == 2
    joined = "\n".join(events)
    assert "Playlist 'Test Playlist': 2 entries" in joined
    assert "[1/2] vid1" in joined
    assert "[2/2] vid2" in joined
    assert "Playlist download complete: 2/2 files (Test Playlist)" in joined


def test_progress_hook_only_with_callback(tmp_path):
    plain = AudioDownloader(output_directory=tmp_path / "downloads")
    assert "progress_hooks" not in plain._ydl_options("/tmp", fmt="mp3")
    hooked = AudioDownloader(output_directory=tmp_path / "downloads",
                             on_event=lambda msg: None)
    assert "progress_hooks" in hooked._ydl_options("/tmp", fmt="mp3")


# ---------------------------------------------------------------------- #
# A playlist URL handed to download_video (single-file entry point)
# ---------------------------------------------------------------------- #


def test_download_video_reports_playlist_url_without_a_bogus_na_path(
        tmp_path, fake_ytdl):
    """A playlist-only URL makes yt-dlp return a *playlist* dict, whose
    ``%(ext)s`` is absent and renders as the literal ``NA``. The old path
    check compared that phantom name against the disk and raised
    "Neither <folder>.mp3 nor <folder>.NA exists after download" — which the
    broad handler then swallowed into a bare ``None``, so a harvest aborted
    after every entry had already been saved.
    """
    events: list[str] = []
    downloader = AudioDownloader(output_directory=tmp_path / "downloads",
                                 on_event=events.append)

    result = downloader.download_video(FakeYDL.PLAYLIST_URL, fmt="mp3")

    # No single file to return — but the caller must be told why, and where
    # the entries it did download went.
    assert result is None
    joined = "\n".join(events)
    assert "NA exists after download" not in joined
    assert "Test Playlist" in joined
    assert "download_playlist" in joined
    assert str(tmp_path / "downloads") in joined

