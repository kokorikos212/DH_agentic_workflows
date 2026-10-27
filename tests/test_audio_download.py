"""Downloading harvested audio out of the sandbox.

A harvest writes its MP3s into the project sandbox on the server. A user
working through the Studio may have no filesystem access to that machine, so
the Studio hands them a plain HTTP link:

* ``GET /api/files/download`` serves one file as an attachment;
* ``GET /api/files/download_zip`` packs a whole playlist folder into one
  archive, because a playlist is a batch download.

Both go through the same traversal guard as ``/api/files/read``: ``..``
segments, absolute paths and symlinks pointing out of the sandbox are
refused, so a crafted link can never reach the host filesystem.

The harvest responses must carry project-relative handles for the UI to build
those links — ``audio_rel_path`` for a video, ``directory_rel_path`` for a
playlist — because the absolute server paths they already carry mean nothing
to a remote browser.
"""

import io
import shutil
import sys
import zipfile
from pathlib import Path
from urllib.parse import unquote

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402 — binds engine roots + loads talos_src
from starlette.testclient import TestClient  # noqa: E402

from talos_src.core.ingestion import service as ingest_service  # noqa: E402

USER_ID = "_audio_download_user"
PROJECT_ID = "_audio_download_probe"

ALBUM = "Socrates Drank the Conium - Phos"
TRACK_ONE = "01. Killer.mp3"
TRACK_TWO = "02. Mountains.mp3"
TRACK_ONE_BYTES = b"\xff\xfb\x90\x00track-one-payload"
TRACK_TWO_BYTES = b"\xff\xfb\x90\x00track-two-payload"

client = TestClient(app.app)


@pytest.fixture(scope="module", autouse=True)
def sandbox():
    """Throwaway project sandbox holding a two-track album, removed afterwards."""
    from src.config import resolve_project_dir

    project_dir = resolve_project_dir(USER_ID, PROJECT_ID)
    album = project_dir / "input" / "audio" / ALBUM
    album.mkdir(parents=True, exist_ok=True)
    (album / TRACK_ONE).write_bytes(TRACK_ONE_BYTES)
    (album / TRACK_TWO).write_bytes(TRACK_TWO_BYTES)
    (album / "sub").mkdir(exist_ok=True)
    (album / "sub" / "nested.mp3").write_bytes(b"nested")
    (project_dir / "input" / "audio" / "Empty Album").mkdir(parents=True,
                                                           exist_ok=True)
    yield project_dir
    # Remove only the throwaway user dir this fixture created, and verify the
    # path before touching it — it is derived from a helper's return value.
    user_dir = project_dir.parent.parent
    assert user_dir.name == USER_ID, f"refusing to remove unexpected path {user_dir}"
    shutil.rmtree(user_dir, ignore_errors=True)


def _params(rel_path, user_id=USER_ID, project_id=PROJECT_ID):
    return {"user_id": user_id, "project_id": project_id, "rel_path": rel_path}


def _download(rel_path, **kwargs):
    return client.get("/api/files/download", params=_params(rel_path, **kwargs))


def _download_zip(rel_path, **kwargs):
    return client.get("/api/files/download_zip",
                      params=_params(rel_path, **kwargs))


def _zip_names(res) -> list[str]:
    with zipfile.ZipFile(io.BytesIO(res.content)) as zf:
        return zf.namelist()


def _zip_entry(res, name: str) -> bytes:
    with zipfile.ZipFile(io.BytesIO(res.content)) as zf:
        return zf.read(name)


# ═══════════════════════════════════════════════════════════════════════════
# Single file
# ═══════════════════════════════════════════════════════════════════════════


class TestSingleFileDownload:
    def test_serves_the_audio_as_an_attachment(self):
        res = _download(f"input/audio/{ALBUM}/{TRACK_ONE}")

        assert res.status_code == 200
        assert res.content == TRACK_ONE_BYTES
        disposition = res.headers["content-disposition"]
        assert disposition.startswith("attachment")
        # Starlette percent-encodes the name (RFC 6266 filename*), which the
        # browser decodes back before saving.
        assert unquote(disposition).endswith(f'"{TRACK_ONE}"') or \
            unquote(disposition).endswith(TRACK_ONE)

    def test_missing_file_is_a_404(self):
        res = _download(f"input/audio/{ALBUM}/no-such-track.mp3")

        assert res.status_code == 404
        assert "No such file" in res.json()["detail"]

    def test_directory_is_refused(self):
        res = _download(f"input/audio/{ALBUM}")

        assert res.status_code == 404
        assert "directory" in res.json()["detail"]


class TestDownloadTraversalIsRejected:
    """A crafted rel_path must never reach the host filesystem."""

    @pytest.mark.parametrize("rel_path", [
        "../secret.mp3",
        "../../../../etc/passwd",
        f"input/audio/{ALBUM}/../../../../../etc/passwd",
        "..",
    ])
    def test_relative_escapes_are_refused(self, rel_path):
        res = _download(rel_path)

        assert res.status_code == 404, f"{rel_path!r} escaped the sandbox!"
        assert ("sandbox" in res.json()["detail"]
                or "No such file" in res.json()["detail"])

    @pytest.mark.parametrize("rel_path", ["/etc/passwd", "/etc/hostname", "/"])
    def test_absolute_paths_are_refused(self, rel_path):
        res = _download(rel_path)

        assert res.status_code == 404
        assert "relative" in res.json()["detail"]

    def test_symlink_escape_is_refused(self, sandbox, tmp_path):
        outside = tmp_path / "outside.mp3"
        outside.write_bytes(b"host filesystem content")
        link = sandbox / "input" / "audio" / "escape.mp3"
        try:
            link.symlink_to(outside)
        except OSError:
            pytest.skip("symlinks unsupported on this filesystem")
        try:
            res = _download("input/audio/escape.mp3")
        finally:
            link.unlink()

        assert res.status_code == 404, "symlink escaped the sandbox!"
        assert "sandbox" in res.json()["detail"]


# ═══════════════════════════════════════════════════════════════════════════
# Playlist folder → one archive
# ═══════════════════════════════════════════════════════════════════════════


class TestPlaylistArchive:
    def test_packs_every_track_in_the_folder(self):
        res = _download_zip(f"input/audio/{ALBUM}")

        assert res.status_code == 200
        # The numbered names are what keeps the playlist order inside the
        # archive; the listing is sorted, so track 1 stays first.
        assert _zip_names(res) == [TRACK_ONE, TRACK_TWO]
        assert _zip_entry(res, TRACK_ONE) == TRACK_ONE_BYTES
        assert _zip_entry(res, TRACK_TWO) == TRACK_TWO_BYTES

    def test_archive_is_named_after_the_folder(self):
        res = _download_zip(f"input/audio/{ALBUM}")

        disposition = res.headers["content-disposition"]
        assert disposition.startswith("attachment")
        assert unquote(disposition).endswith(f"{ALBUM}.zip")

    def test_subdirectories_are_not_packed(self):
        res = _download_zip(f"input/audio/{ALBUM}")

        assert "nested.mp3" not in _zip_names(res)

    def test_symlinks_escaping_the_folder_are_not_packed(self, sandbox,
                                                         tmp_path):
        outside = tmp_path / "outside.mp3"
        outside.write_bytes(b"host filesystem content")
        link = sandbox / "input" / "audio" / ALBUM / "linked.mp3"
        try:
            link.symlink_to(outside)
        except OSError:
            pytest.skip("symlinks unsupported on this filesystem")
        try:
            res = _download_zip(f"input/audio/{ALBUM}")
        finally:
            link.unlink()

        assert res.status_code == 200
        assert "linked.mp3" not in _zip_names(res)
        assert set(_zip_names(res)) == {TRACK_ONE, TRACK_TWO}

    def test_empty_folder_is_a_404(self):
        res = _download_zip("input/audio/Empty Album")

        assert res.status_code == 404
        assert "no files" in res.json()["detail"]

    def test_missing_folder_is_a_404(self):
        res = _download_zip("input/audio/No Such Album")

        assert res.status_code == 404
        assert "No such" in res.json()["detail"]

    def test_file_is_not_a_folder(self):
        res = _download_zip(f"input/audio/{ALBUM}/{TRACK_ONE}")

        assert res.status_code == 404
        assert "directory" in res.json()["detail"]

    def test_folder_traversal_is_refused(self):
        res = _download_zip("../../../..")

        assert res.status_code == 404
        assert "sandbox" in res.json()["detail"]


# ═══════════════════════════════════════════════════════════════════════════
# Harvest responses carry the handles the links are built from
# ═══════════════════════════════════════════════════════════════════════════


class _FakeEngine:
    def __init__(self):
        self.kind = "Video"


@pytest.fixture
def engine(monkeypatch):
    import core.audio

    engine = _FakeEngine()

    class FakeDownloader:
        def __init__(self, output_directory=None, on_event=None, **kwargs):
            self.output_directory = Path(output_directory)
            self.output_directory.mkdir(parents=True, exist_ok=True)

        def identify_link_type(self, url):
            return engine.kind

        def download_video(self, url, fmt="mp3", **kwargs):
            path = self.output_directory / f"single.{fmt}"
            path.write_bytes(TRACK_ONE_BYTES)
            return str(path)

        def download_playlist(self, url, fmt="mp3", **kwargs):
            folder = self.output_directory / ALBUM
            folder.mkdir(parents=True, exist_ok=True)
            paths = []
            for name, payload in ((TRACK_ONE, TRACK_ONE_BYTES),
                                  (TRACK_TWO, TRACK_TWO_BYTES)):
                path = folder / name
                path.write_bytes(payload)
                paths.append(str(path))
            return paths

    monkeypatch.setattr(core.audio, "AudioDownloader", FakeDownloader)
    return engine


PLAYLIST_URL = "https://www.youtube.com/playlist?list=PLaudio"


class TestHarvestHandles:
    def test_video_harvest_advertises_a_project_relative_audio_path(
            self, engine):
        res = ingest_service.ingest_stream(
            "https://www.youtube.com/watch?v=dQw4w9WgXcQ", "mp3",
            USER_ID, PROJECT_ID)

        assert res["ok"] is True
        assert res["audio_rel_path"] == "input/audio/single.mp3"

    def test_playlist_harvest_advertises_a_project_relative_directory(
            self, engine):
        engine.kind = "Playlist"
        res = ingest_service.ingest_stream(
            PLAYLIST_URL, "mp3", USER_ID, PROJECT_ID)

        assert res["ok"] is True
        assert res["directory_rel_path"] == f"input/audio/{ALBUM}"

    def test_pipeline_carries_the_archive_handle_to_the_client(
            self, engine, monkeypatch):
        engine.kind = "Playlist"

        res = ingest_service.run_stream_pipeline(
            PLAYLIST_URL, "mp3", "en", USER_ID, PROJECT_ID)

        assert res["ok"] is True
        assert res["directory_rel_path"] == f"input/audio/{ALBUM}"

    def test_download_only_pipeline_never_starts_transcription(
            self, engine, monkeypatch):
        """Harvesting is a download; ASR belongs to the transcribe button.

        The Studio's video harvest used to run the whole pipeline, so Whisper
        started before the user could choose a language or a task — and a
        transcription failure took the harvest down with it.
        """
        asr_calls = []
        monkeypatch.setattr(
            ingest_service, "transcribe_local_audio",
            lambda *a, **k: asr_calls.append(a) or {"ok": True, "text": ""})

        res = ingest_service.run_stream_pipeline(
            "https://www.youtube.com/watch?v=dQw4w9WgXcQ", "mp3", "en",
            USER_ID, PROJECT_ID, download_only=True)

        assert res["ok"] is True
        assert res["kind"] == "audio"
        assert res["audio_rel_path"] == "input/audio/single.mp3"
        assert asr_calls == []

    def test_pipeline_carries_the_audio_handle_to_the_client(self, monkeypatch):
        monkeypatch.setattr(ingest_service, "ingest_stream", lambda *a, **k: {
            "ok": True, "file_path": "unused.mp3",
            "audio_rel_path": "input/audio/single.mp3",
            "info": {"id": "vid"}})
        monkeypatch.setattr(ingest_service, "register_yt_download",
                            lambda *a, **k: True)
        monkeypatch.setattr(ingest_service, "transcribe_local_audio",
                            lambda *a, **k: {"ok": True, "text": "hello",
                                             "engine": "fake"})
        monkeypatch.setattr(ingest_service, "persist_transcript",
                            lambda *a, **k: "documents/single_transcript.md")
        monkeypatch.setattr(ingest_service, "build_discourse_graph",
                            lambda *a, **k: ("", "", ""))
        monkeypatch.setattr(ingest_service, "ttl_to_graph_json",
                            lambda *a, **k: {"nodes": [], "edges": []})

        res = ingest_service.run_stream_pipeline(
            "https://www.youtube.com/watch?v=dQw4w9WgXcQ", "mp3", "en",
            USER_ID, PROJECT_ID)

        assert res["ok"] is True
        assert res["audio_rel_path"] == "input/audio/single.mp3"
