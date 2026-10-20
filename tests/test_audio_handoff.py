"""The video → Audio Speech → corpus buffer hand-off.

A stream harvest already produces the transcript, but the Audio Speech panel
is upload-only: the downloaded file never reaches it and the panel has no URL
to play. These tests pin the two backend pieces that close the seam — the
sandbox-relative audio handle the pipeline reports, and the read-only route
that streams the file back into the panel's player.

The traversal cases are the security-relevant ones: the media route serves
bytes, so it must apply the same containment rule as the text read endpoint
and must not become a way to fetch arbitrary host files.
"""

import sys
import shutil
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402 — binds engine roots + loads talos_src
from starlette.testclient import TestClient  # noqa: E402

from talos_src.core.ingestion import service as ingest_service  # noqa: E402

client = TestClient(app.app)

USER_ID = "_audio_handoff_user"
PROJECT_ID = "_audio_handoff_probe"
AUDIO_BYTES = b"ID3\x03\x00\x00\x00" + b"\x00" * 64
TRANSCRIPT = "Speaker A: The budget must be approved."


@pytest.fixture(scope="module", autouse=True)
def sandbox():
    """Throwaway project sandbox holding one audio file and one document."""
    from src.config import resolve_project_dir

    project_dir = resolve_project_dir(USER_ID, PROJECT_ID)
    audio_dir = project_dir / "input" / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    (audio_dir / "harvested.mp3").write_bytes(AUDIO_BYTES)
    (project_dir / "documents").mkdir(parents=True, exist_ok=True)
    (project_dir / "documents" / "notes.md").write_text("notes", encoding="utf-8")
    # A symlink that points out of the sandbox: resolve() must catch it.
    escape = audio_dir / "escape.mp3"
    if not escape.exists():
        escape.symlink_to("/etc/passwd")
    yield project_dir
    user_dir = project_dir.parent.parent
    assert user_dir.name == USER_ID, f"refusing to remove unexpected path {user_dir}"
    shutil.rmtree(user_dir, ignore_errors=True)


def _media(rel_path: str, user_id: str = USER_ID,
           project_id: str = PROJECT_ID):
    return client.get("/api/files/media", params={
        "user_id": user_id, "project_id": project_id, "rel_path": rel_path,
    })


# ═══════════════════════════════════════════════════════════════════════════════
# GET /api/files/media — the Audio Speech preview player's source
# ═══════════════════════════════════════════════════════════════════════════════


class TestMediaEndpoint:
    def test_streams_a_sandboxed_audio_file_with_its_media_type(self):
        r = _media("input/audio/harvested.mp3")
        assert r.status_code == 200
        assert r.content == AUDIO_BYTES
        assert r.headers["content-type"].startswith("audio/mpeg")

    def test_missing_audio_is_a_404_with_a_json_body(self):
        r = _media("input/audio/no_such_file.mp3")
        assert r.status_code == 404
        assert r.json()["ok"] is False
        assert "no_such_file.mp3" in r.json()["error"]

    def test_a_non_audio_file_is_refused(self):
        """The sandbox also holds transcripts and scans; a media URL must not
        become a second way to read them."""
        r = _media("documents/notes.md")
        assert r.status_code == 415
        assert r.json()["ok"] is False

    @pytest.mark.parametrize("rel_path", ["../outside.mp3", "/etc/passwd",
                                          "input/audio/escape.mp3"])
    def test_paths_outside_the_sandbox_are_refused(self, rel_path):
        r = _media(rel_path)
        assert r.status_code == 404
        assert r.json()["ok"] is False

    @pytest.mark.parametrize("user_id,project_id", [("", PROJECT_ID),
                                                    (USER_ID, "")])
    def test_missing_scope_is_refused(self, user_id, project_id):
        r = _media("input/audio/harvested.mp3", user_id, project_id)
        assert r.status_code == 404
        assert r.json()["ok"] is False


# ═══════════════════════════════════════════════════════════════════════════════
# ingest_stream — reporting the audio it downloaded
# ═══════════════════════════════════════════════════════════════════════════════


def _install_downloader(monkeypatch, returned_path: Path, payload: bytes = AUDIO_BYTES):
    """Substitute the downloader and return the path it reports."""
    import core.audio

    class FakeDownloader:
        def __init__(self, output_directory=None, on_event=None, **kwargs):
            self.output_directory = Path(output_directory)
            self.output_directory.mkdir(parents=True, exist_ok=True)

        def identify_link_type(self, url):
            return "Video"

        def download_video(self, url, fmt="mp3", **kwargs):
            returned_path.parent.mkdir(parents=True, exist_ok=True)
            returned_path.write_bytes(payload)
            return str(returned_path)

    monkeypatch.setattr(core.audio, "AudioDownloader", FakeDownloader)


class TestIngestStreamAudioHandle:
    def test_video_harvest_reports_the_download_relative_to_the_project(
            self, monkeypatch):
        # Resolve after the fixture has made the sandbox, so the fake writes
        # into the same input/audio directory the real downloader uses.
        from src.config import resolve_project_dir

        target = (resolve_project_dir(USER_ID, PROJECT_ID)
                  / "input" / "audio" / "vid.mp3")
        _install_downloader(monkeypatch, target)

        res = ingest_service.ingest_stream(
            "https://www.youtube.com/watch?v=abcdefghijk", "mp3",
            USER_ID, PROJECT_ID)

        assert res["ok"] is True
        assert res["audio_rel_path"] == "input/audio/vid.mp3"
        assert res["audio_name"] == "vid.mp3"
        assert res["audio_size"] == len(AUDIO_BYTES)

    def test_a_path_outside_the_project_gets_no_handle(self, monkeypatch, tmp_path):
        """The handle is advertised only when the file really sits inside the
        caller's sandbox — a downloader that writes elsewhere must not hand
        the UI a path the media route would refuse."""
        outside = tmp_path / "elsewhere.mp3"
        _install_downloader(monkeypatch, outside)

        res = ingest_service.ingest_stream(
            "https://www.youtube.com/watch?v=abcdefghijk", "mp3",
            USER_ID, PROJECT_ID)

        assert res["ok"] is True
        assert res["audio_rel_path"] is None
        # The handle is all-or-nothing: no unaddressable name or size either.
        assert res["audio_name"] is None
        assert res["audio_size"] is None


# ═══════════════════════════════════════════════════════════════════════════════
# run_stream_pipeline — the response the UI stages from
# ═══════════════════════════════════════════════════════════════════════════════


class TestStreamPipelineAudioHandle:
    def test_pipeline_forwards_the_audio_handle(self, monkeypatch):
        monkeypatch.setattr(ingest_service, "ingest_stream", lambda *a, **k: {
            "ok": True, "file_path": "/tmp/single.mp3",
            "audio_rel_path": "input/audio/single.mp3",
            "audio_name": "single.mp3", "audio_size": 5,
            "info": {"id": "vid00000001"},
        })
        monkeypatch.setattr(ingest_service, "register_yt_download",
                            lambda *a, **k: True)
        monkeypatch.setattr(ingest_service, "transcribe_local_audio",
                            lambda *a, **k: {"ok": True, "text": TRANSCRIPT,
                                             "engine": "fake"})
        monkeypatch.setattr(ingest_service, "persist_transcript",
                            lambda *a, **k: "documents/single_transcript.md")
        monkeypatch.setattr(ingest_service, "build_discourse_graph",
                            lambda *a, **k: ("@prefix : <x> .", "", "note"))
        monkeypatch.setattr(ingest_service, "ttl_to_graph_json",
                            lambda *a, **k: {"nodes": [{"id": "n"}],
                                             "edges": []})

        res = ingest_service.run_stream_pipeline(
            "https://www.youtube.com/watch?v=abcdefghijk", "mp3", "English",
            USER_ID, PROJECT_ID)

        assert res["ok"] is True
        assert res["text"] == TRANSCRIPT
        assert res["audio_rel_path"] == "input/audio/single.mp3"
        assert res["audio_name"] == "single.mp3"
        assert res["audio_size"] == 5


class TestDownloadOnlyPipeline:
    def test_download_only_pipeline_skips_asr(self, monkeypatch, sandbox):
        """A harvest must stop after the download: the Audio Speech panel owns
        the transcription click, so ASR here would run it without one."""
        from src.config import resolve_project_dir

        target = (resolve_project_dir(USER_ID, PROJECT_ID)
                  / "input" / "audio" / "noam.mp3")
        _install_downloader(monkeypatch, target)
        monkeypatch.setattr(ingest_service, "register_yt_download",
                            lambda *a, **k: True)

        def _forbidden(*a, **k):
            raise AssertionError("a download-only harvest must not run ASR")

        monkeypatch.setattr(ingest_service, "transcribe_local_audio", _forbidden)

        res = ingest_service.run_stream_pipeline(
            "https://www.youtube.com/watch?v=abcdefghijk", "mp3", "English",
            USER_ID, PROJECT_ID, transcribe=False)

        assert res["ok"] is True
        assert res["kind"] == "download"
        assert res["audio_rel_path"] == "input/audio/noam.mp3"
        assert res["audio_name"] == "noam.mp3"
        assert "text" not in res
        assert [s["stage"] for s in res["stages"]] == ["download",
                                                       "sql_registration"]


class TestTranscribeSandboxAudio:
    def test_transcribes_a_file_that_is_already_in_the_sandbox(
            self, monkeypatch, sandbox):
        seen = {}

        def fake_asr(file_path, language):
            seen["path"] = Path(file_path)
            seen["language"] = language
            return {"ok": True, "text": TRANSCRIPT, "engine": "fake"}

        monkeypatch.setattr(ingest_service, "transcribe_local_audio", fake_asr)
        monkeypatch.setattr(
            ingest_service, "persist_transcript",
            lambda user, project, stem, text: f"documents/{stem}_transcript.md")

        res = ingest_service.transcribe_sandbox_audio(
            "input/audio/harvested.mp3", "English", USER_ID, PROJECT_ID)

        assert res["ok"] is True
        assert res["text"] == TRANSCRIPT
        assert seen["path"] == (sandbox / "input" / "audio" / "harvested.mp3").resolve()
        assert seen["language"] == "English"
        assert res["rel_path"] == "documents/harvested_transcript.md"
        assert res["audio_rel_path"] == "input/audio/harvested.mp3"

    def test_a_non_audio_path_is_refused(self):
        res = ingest_service.transcribe_sandbox_audio(
            "documents/notes.md", "English", USER_ID, PROJECT_ID)
        assert res["ok"] is False
        assert "audio" in res["error"].lower()

    def test_a_missing_file_is_refused(self):
        res = ingest_service.transcribe_sandbox_audio(
            "input/audio/nope.mp3", "English", USER_ID, PROJECT_ID)
        assert res["ok"] is False


# ═══════════════════════════════════════════════════════════════════════════════
# POST /api/ingest — the Audio Speech panel's transcription click
# ═══════════════════════════════════════════════════════════════════════════════


class TestTranscribeRoute:
    def test_mode_transcribe_runs_asr_on_the_sandboxed_audio(self, monkeypatch):
        monkeypatch.setattr(ingest_service, "transcribe_local_audio",
                            lambda *a, **k: {"ok": True, "text": TRANSCRIPT})
        monkeypatch.setattr(ingest_service, "persist_transcript",
                            lambda *a, **k: "documents/harvested_transcript.md")

        r = client.post("/api/ingest", json={
            "mode": "transcribe",
            "rel_path": "input/audio/harvested.mp3",
            "language": "English",
            "user_id": USER_ID,
            "project_id": PROJECT_ID,
        })

        assert r.status_code == 200
        body = r.json()
        assert body["ok"] is True
        assert body["text"] == TRANSCRIPT
        assert body["rel_path"] == "documents/harvested_transcript.md"
