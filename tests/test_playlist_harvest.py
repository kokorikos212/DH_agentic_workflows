"""A playlist as the harvest initiator: foldered download, honest result.

yt-dlp expands a playlist-only URL even with ``noplaylist: True`` — the flag
only applies when the URL *also* names a video (``extractor/common.py``,
``_yes_playlist`` returns early when there is no video id). A playlist handed
to ``download_video`` therefore downloads every entry and then returns a
*playlist* info dict, whose ``%(ext)s`` is absent and renders as the literal
``NA``. The single-file existence check then failed against
``<dir>/<playlist title>.NA`` and the harvest reported "downloader returned no
path" — aborting a run whose files were all on disk already.

These tests pin both halves of the fix: the ingestion entry point routes a
playlist to the foldered downloader, and the pipeline reports the folder it
wrote instead of inventing a transcript for one arbitrary track.
"""

from pathlib import Path
import shutil
import sys

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402 — binds engine roots + loads talos_src
from talos_src.core.ingestion import service as ingest_service  # noqa: E402
from tests.conftest import FakeYDL  # noqa: E402

USER_ID = "_playlist_probe"
PROJECT_ID = "assembly_deliberation"
PLAYLIST_URL = "https://www.youtube.com/playlist?list=PLphos"
PLAYLIST_TITLE = "Socrates Drank the Conium - Phos (Full Album)"
TRACKS = ["Socrates - Killer", "Mountains - Phos ( Socrates ).wmv"]


@pytest.fixture(scope="module", autouse=True)
def sandbox():
    """Throwaway project sandbox, removed afterwards (see test_document_staging)."""
    from src.config import resolve_project_dir

    project_dir = resolve_project_dir(USER_ID, PROJECT_ID)
    project_dir.mkdir(parents=True, exist_ok=True)
    yield project_dir
    # Remove only the throwaway user dir this fixture created, and verify the
    # path before touching it — it is derived from a helper's return value.
    user_dir = project_dir.parent.parent
    assert user_dir.name == USER_ID, f"refusing to remove unexpected path {user_dir}"
    shutil.rmtree(user_dir, ignore_errors=True)


class _FakeEngine:
    """Records which AudioDownloader entry point a harvest used."""

    def __init__(self):
        self.calls: list = []
        self.kind = "Video"


@pytest.fixture
def engine(monkeypatch):
    """Substitute the downloader the ingestion service builds per harvest."""
    import core.audio

    engine = _FakeEngine()

    class FakeDownloader:
        def __init__(self, output_directory=None, on_event=None, **kwargs):
            self.output_directory = Path(output_directory)
            self.output_directory.mkdir(parents=True, exist_ok=True)
            self.on_event = on_event

        def identify_link_type(self, url):
            engine.calls.append(("identify_link_type", url))
            return engine.kind

        def download_video(self, url, fmt="mp3", **kwargs):
            engine.calls.append(("download_video", url, fmt))
            path = self.output_directory / f"single.{fmt}"
            path.write_bytes(b"media")
            return str(path)

        def download_playlist(self, url, fmt="mp3", **kwargs):
            engine.calls.append(("download_playlist", url, fmt))
            folder = self.output_directory / PLAYLIST_TITLE
            folder.mkdir(parents=True, exist_ok=True)
            paths = []
            for title in TRACKS:
                path = folder / f"{title}.{fmt}"
                path.write_bytes(b"media")
                paths.append(str(path))
            return paths

    monkeypatch.setattr(core.audio, "AudioDownloader", FakeDownloader)
    return engine


# ═══════════════════════════════════════════════════════════════════════════
# ingest_stream — the initiator decides the entry point
# ═══════════════════════════════════════════════════════════════════════════


class TestIngestStreamRouting:
    def test_playlist_initiator_downloads_into_a_folder_named_after_it(
            self, engine, sandbox):
        engine.kind = "Playlist"
        res = ingest_service.ingest_stream(PLAYLIST_URL, "mp3", USER_ID,
                                           PROJECT_ID)

        assert res["ok"] is True
        # No probe: `?list=…` with no `v=` is a playlist by yt-dlp's own rule,
        # so the downloader is asked straight away — probing would be a second
        # extraction of the same playlist, and the one that can fail.
        assert [c[0] for c in engine.calls] == ["download_playlist"]
        folder = sandbox / "input" / "audio" / PLAYLIST_TITLE
        assert res["directory"] == str(folder)
        assert res["playlist_title"] == PLAYLIST_TITLE
        assert res["files"] == [str(folder / f"{t}.mp3") for t in TRACKS]
        # The advertised paths are the real ones on disk.
        assert all(Path(f).is_file() for f in res["files"])

    def test_playlist_harvest_never_falls_back_to_the_single_video_path(
            self, engine, sandbox):
        """The regression itself: download_video returns None for a playlist
        URL after downloading every entry, which aborted the whole run."""
        engine.kind = "Playlist"
        ingest_service.ingest_stream(PLAYLIST_URL, "mp3", USER_ID, PROJECT_ID)

        assert "download_video" not in [c[0] for c in engine.calls]

    def test_playlist_url_still_routes_to_the_playlist_path_when_the_probe_fails(
            self, engine, sandbox):
        """The probe is all-or-nothing; the download is not.

        ``identify_link_type`` extracts the playlist for real, with no
        ``ignoreerrors``: one unavailable or private entry makes yt-dlp raise,
        and the probe answers "unknown". The subsequent download *does* set
        ``ignoreerrors`` and happily saves the other entries — so a probe
        failure must not be what decides the routing for a URL that is
        unambiguously a playlist.
        """
        engine.kind = "unknown"
        res = ingest_service.ingest_stream(PLAYLIST_URL, "mp3", USER_ID,
                                           PROJECT_ID)

        assert "download_playlist" in [c[0] for c in engine.calls]
        assert res["kind"] == "playlist"
        assert res["directory"].endswith(PLAYLIST_TITLE)

    def test_playlist_url_still_routes_to_the_playlist_path_when_the_probe_raises(
            self, sandbox, monkeypatch):
        """A probe that throws (bot check, network, bad entry) is still not a
        reason to hand a playlist to the single-video downloader."""
        import core.audio

        class RaisingDownloader:
            def __init__(self, output_directory=None, on_event=None, **kwargs):
                self.output_directory = Path(output_directory)
                self.output_directory.mkdir(parents=True, exist_ok=True)

            def identify_link_type(self, url):
                raise RuntimeError("Sign in to confirm you're not a bot")

            def download_playlist(self, url, fmt="mp3", **kwargs):
                folder = self.output_directory / PLAYLIST_TITLE
                folder.mkdir(parents=True, exist_ok=True)
                path = folder / f"{TRACKS[0]}.{fmt}"
                path.write_bytes(b"media")
                return [str(path)]

            def download_video(self, url, fmt="mp3", **kwargs):
                raise AssertionError("a playlist must not use download_video")

        monkeypatch.setattr(core.audio, "AudioDownloader", RaisingDownloader)
        res = ingest_service.ingest_stream(PLAYLIST_URL, "mp3", USER_ID,
                                           PROJECT_ID)

        assert res["kind"] == "playlist"
        assert res["files"] == [str(sandbox / "input" / "audio" /
                                    PLAYLIST_TITLE / f"{TRACKS[0]}.mp3")]

    def test_watch_url_with_a_list_parameter_stays_a_single_video(
            self, engine, sandbox):
        """`watch?v=…&list=…` names a video *and* a playlist — yt-dlp expands
        the list only when there is no video id, so this is still one video
        and must not be captured by the playlist routing."""
        res = ingest_service.ingest_stream(
            "https://www.youtube.com/watch?v=abcdefghijk&list=PLphos&index=2",
            "mp3", USER_ID, PROJECT_ID)

        assert [c[0] for c in engine.calls] == ["identify_link_type",
                                                "download_video"]
        assert "kind" not in res

    def test_video_initiator_still_uses_the_single_video_path(
            self, engine, sandbox):
        res = ingest_service.ingest_stream(
            "https://www.youtube.com/watch?v=abcdefghijk", "mp3",
            USER_ID, PROJECT_ID)

        assert res["ok"] is True
        assert [c[0] for c in engine.calls] == ["identify_link_type",
                                                "download_video"]
        assert res["file_path"].endswith("single.mp3")
        assert "files" not in res

    def test_unclassifiable_link_falls_back_to_the_single_video_path(
            self, engine, sandbox):
        """`identify_link_type` answers "unknown" when extraction fails —
        that must not stop the download from being attempted."""
        engine.kind = "unknown"
        res = ingest_service.ingest_stream("https://example.com/whatever",
                                           "mp3", USER_ID, PROJECT_ID)

        assert res["ok"] is True
        assert [c[0] for c in engine.calls] == ["identify_link_type",
                                                "download_video"]

    def test_empty_playlist_reports_failure_instead_of_a_folder(
            self, engine, sandbox, monkeypatch):
        engine.kind = "Playlist"
        import core.audio

        class EmptyDownloader:
            def __init__(self, **kwargs):
                pass

            def identify_link_type(self, url):
                return "Playlist"

            def download_playlist(self, url, fmt="mp3"):
                return []

        monkeypatch.setattr(core.audio, "AudioDownloader", EmptyDownloader)
        res = ingest_service.ingest_stream(PLAYLIST_URL, "mp3", USER_ID,
                                           PROJECT_ID)

        assert res["ok"] is False
        assert "no files" in res["error"].lower()


# ═══════════════════════════════════════════════════════════════════════════
# run_stream_pipeline — a playlist harvest is download-only
# ═══════════════════════════════════════════════════════════════════════════


class TestPlaylistPipeline:
    FILES = [f"/tmp/audio/{PLAYLIST_TITLE}/Socrates - Killer.mp3"]
    DIRECTORY = f"/tmp/audio/{PLAYLIST_TITLE}"

    def _run(self, monkeypatch, ingest_result):
        asr_calls: list = []
        monkeypatch.setattr(ingest_service, "ingest_stream",
                            lambda *a, **k: ingest_result)
        monkeypatch.setattr(ingest_service, "transcribe_local_audio",
                            lambda *a, **k: asr_calls.append(a) or
                            {"ok": True, "text": "should not run"})
        result = ingest_service.run_stream_pipeline(
            PLAYLIST_URL, "mp3", "Auto-Detect", USER_ID, PROJECT_ID)
        return result, asr_calls

    def test_playlist_harvest_returns_the_folder_and_skips_asr(self, monkeypatch):
        result, asr_calls = self._run(monkeypatch, {
            "ok": True, "kind": "playlist", "files": self.FILES,
            "directory": self.DIRECTORY, "playlist_title": PLAYLIST_TITLE,
            "detail": f"1 files → {self.DIRECTORY}"})

        assert result["ok"] is True
        assert result["kind"] == "playlist"
        assert result["files"] == self.FILES
        assert result["directory"] == self.DIRECTORY
        assert result["playlist_title"] == PLAYLIST_TITLE
        # No track may be picked arbitrarily as *the* transcript.
        assert asr_calls == []
        assert "text" not in result

    def test_playlist_harvest_reports_the_folder_in_its_stages(self, monkeypatch):
        result, _ = self._run(monkeypatch, {
            "ok": True, "kind": "playlist", "files": self.FILES,
            "directory": self.DIRECTORY, "playlist_title": PLAYLIST_TITLE,
            "detail": f"1 files → {self.DIRECTORY}"})

        download = [s for s in result["stages"] if s["stage"] == "download"]
        assert len(download) == 1
        assert download[0]["ok"] is True
        assert self.DIRECTORY in download[0]["detail"]
        # Nothing after the download ran, so no stage may claim it did.
        assert "asr" not in [s["stage"] for s in result["stages"]]

    def test_playlist_download_failure_stays_a_failure(self, monkeypatch):
        result, asr_calls = self._run(monkeypatch, {
            "ok": False, "error": "Playlist download produced no files."})

        assert result["ok"] is False
        assert result["error"] == "Playlist download produced no files."
        assert asr_calls == []


# ═══════════════════════════════════════════════════════════════════════════
# End to end through the vendored engine (fake yt-dlp, no network)
# ═══════════════════════════════════════════════════════════════════════════


class AlbumFakeYDL(FakeYDL):
    """FakeYDL whose playlist is the one that failed in production.

    Real entry titles, including the dotted one, so the files on disk are the
    ones a real run produced — notably "<title>.wmv.mp3", which is what
    ffmpeg's ``replace_extension()`` does to a title that ends in ".wmv".
    """

    PLAYLIST = {
        **FakeYDL.PLAYLIST,
        "title": PLAYLIST_TITLE,
        "entries": [
            {"url": "https://example.com/v1", "id": "vid1",
             "title": "Socrates - Killer"},
            {"url": "https://example.com/v2", "id": "vid2",
             "title": "Mountains - Phos ( Socrates ).wmv"},
        ],
    }

    def extract_info(self, url, download=False):
        if not download:
            return self.PLAYLIST
        # yt-dlp hands download_video the *entry's* metadata, not the
        # playlist's — the title in it is what names the file.
        entry = next((e for e in self.PLAYLIST["entries"] if e["url"] == url),
                     {})
        info = dict(self.VIDEO_INFO, url=url,
                    title=entry.get("title") or self.VIDEO_INFO["title"])
        self._simulate_postprocess(info)
        return info


class GappedAlbumFakeYDL(AlbumFakeYDL):
    """The same album with its opening track unavailable.

    yt-dlp skips it (``ignoreerrors``) and ``download_video`` answers None, so
    the harvest has to carry on with the remaining entries.
    """

    MISSING_URL = "https://example.com/v1"
    PLAYLIST = {
        **AlbumFakeYDL.PLAYLIST,
        "entries": AlbumFakeYDL.PLAYLIST["entries"] + [
            {"url": "https://example.com/v3", "id": "vid3",
             "title": "The bride - Phos ( Socrates ).wmv"},
        ],
    }

    def extract_info(self, url, download=False):
        if download and url == self.MISSING_URL:
            return None  # unavailable/private, as yt-dlp reports it
        return super().extract_info(url, download=download)


class LongAlbumFakeYDL(AlbumFakeYDL):
    """An album long enough to reach double-digit positions."""

    PLAYLIST = {
        **AlbumFakeYDL.PLAYLIST,
        "entries": [{"url": f"https://example.com/t{i}", "id": f"t{i:02d}",
                     "title": f"Track {i}"} for i in range(1, 13)],
    }


class TestRealEngineEndToEnd:
    """The tests above stub AudioDownloader; these do not.

    Classification → download_playlist → per-entry download_video → path
    resolution all run through the vendored engine, with only yt-dlp itself
    faked, so the folder and file names asserted here are the ones the real
    downloader produces.
    """

    def test_playlist_initiator_lands_in_a_folder_named_after_it(
            self, fake_ytdl, sandbox, monkeypatch):
        import yt_dlp

        monkeypatch.setattr(yt_dlp, "YoutubeDL", AlbumFakeYDL)
        res = ingest_service.ingest_stream(PLAYLIST_URL, "mp3", USER_ID,
                                           PROJECT_ID)

        assert res["ok"] is True
        assert res["kind"] == "playlist"
        folder = sandbox / "input" / "audio" / PLAYLIST_TITLE
        assert res["directory"] == str(folder)
        assert res["playlist_title"] == PLAYLIST_TITLE
        # Numbered by playlist position: yt-dlp names files after their
        # titles, and a title-sorted folder is not the order of the album.
        assert res["files"] == [str(folder / "01. Socrates - Killer.mp3"),
                                str(folder /
                                    "02. Mountains - Phos ( Socrates ).wmv.mp3")]
        assert all(Path(f).is_file() for f in res["files"])

    def test_a_skipped_entry_leaves_its_number_unused(
            self, fake_ytdl, sandbox, monkeypatch):
        """The number is the entry's position, not a running count: with the
        opening track unavailable the second is still "02", so a gap in the
        folder says which track of the album is missing."""
        import yt_dlp

        monkeypatch.setattr(yt_dlp, "YoutubeDL", GappedAlbumFakeYDL)
        folder = sandbox / "input" / "audio" / PLAYLIST_TITLE
        res = ingest_service.ingest_stream(PLAYLIST_URL, "mp3", USER_ID,
                                           PROJECT_ID)

        assert res["files"] == [
            str(folder / "02. Mountains - Phos ( Socrates ).wmv.mp3"),
            str(folder / "03. The bride - Phos ( Socrates ).wmv.mp3"),
        ]

    def test_double_digit_positions_stay_in_playlist_order(
            self, fake_ytdl, sandbox, monkeypatch):
        """A folder listing sorts as text: unpadded, "10" lands between "1"
        and "2" and the album order is lost from the tenth track on."""
        import yt_dlp

        monkeypatch.setattr(yt_dlp, "YoutubeDL", LongAlbumFakeYDL)
        res = ingest_service.ingest_stream(PLAYLIST_URL, "mp3", USER_ID,
                                           PROJECT_ID)
        names = [Path(f).name for f in res["files"]]

        assert names == [f"{i:02d}. Track {i}.mp3" for i in range(1, 13)]
        assert names == sorted(names)

    def test_no_track_is_left_loose_in_the_audio_root(
            self, fake_ytdl, sandbox, monkeypatch):
        """The point of the folder: a playlist harvest does not scatter its
        entries among the project's other audio."""
        import yt_dlp

        monkeypatch.setattr(yt_dlp, "YoutubeDL", AlbumFakeYDL)
        audio_root = sandbox / "input" / "audio"
        # Files only — the playlist folder itself is shared with the test above.
        before = {p.name for p in audio_root.iterdir() if p.is_file()}

        ingest_service.ingest_stream(PLAYLIST_URL, "mp3", USER_ID, PROJECT_ID)

        assert {p.name for p in audio_root.iterdir() if p.is_file()} == before
        assert (audio_root / PLAYLIST_TITLE).is_dir()


# ═══════════════════════════════════════════════════════════════════════════
# The terminal's `ingest` command — a second harvest initiator
# ═══════════════════════════════════════════════════════════════════════════


class TestTerminalPlaylistJob:
    def test_playlist_ingest_job_reports_files_instead_of_chars(
            self, monkeypatch, sandbox):
        """`ingest <playlist url>` runs the same pipeline in a job: its
        progress detail must name the downloaded files, not count the
        characters of a transcript that was never made."""
        import time

        from talos_src.core.ingestion.jobs import JOB_MANAGER
        from talos_src.routers import terminal as terminal_router

        directory = str(sandbox / "input" / "audio" / PLAYLIST_TITLE)
        monkeypatch.setattr(terminal_router, "run_stream_pipeline",
                            lambda *a, **k: {"ok": True, "kind": "playlist",
                                             "files": [f"{directory}/a.mp3",
                                                       f"{directory}/b.mp3"],
                                             "directory": directory,
                                             "playlist_title": PLAYLIST_TITLE})
        res = terminal_router.api_terminal({
            "command": f"ingest {PLAYLIST_URL}", "user_id": USER_ID,
            "project_id": PROJECT_ID}, session_user=USER_ID)
        assert res["ok"] is True

        deadline = time.time() + 5
        job = None
        while time.time() < deadline:
            jobs = JOB_MANAGER.list_jobs(user_id=USER_ID,
                                         project_id=PROJECT_ID)
            if jobs and jobs[-1]["status"] in ("completed", "failed"):
                job = jobs[-1]
                break
            time.sleep(0.01)

        assert job is not None, "the ingest job never reached a terminal state"
        assert job["status"] == "completed"
        assert "2 files" in job["detail"]
        assert directory in job["detail"]
        assert job["result"]["files"] == [f"{directory}/a.mp3",
                                          f"{directory}/b.mp3"]
