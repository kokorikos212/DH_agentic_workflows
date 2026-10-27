"""Live download telemetry: the queue as it happens.

A download used to be one opaque POST: the telemetry dock stayed silent until
the whole playlist was on disk. The Studio now runs a download as a managed
job and polls it, so the engine's own events — total entries, the current
track, each completed file — reach the dock while the run is still going.

These tests pin the translation layer (engine event → counted log line and
progress), the job plumbing that carries the final result to the UI, and the
absolute log cursor that lets a poller follow a sliding log window without
skipping or repeating lines.
"""

import shutil
import sys
import time
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402 — binds engine roots + loads talos_src
from starlette.testclient import TestClient  # noqa: E402

from talos_src.core.ingestion import service as ingest_service  # noqa: E402
from talos_src.core.ingestion.jobs import TERMINAL, JobState  # noqa: E402

USER_ID = "_telemetry_user"
PROJECT_ID = "_telemetry_probe"
PLAYLIST_URL = "https://www.youtube.com/playlist?list=PLtelemetry"


@pytest.fixture(scope="module", autouse=True)
def sandbox():
    from src.config import resolve_project_dir

    project_dir = resolve_project_dir(USER_ID, PROJECT_ID)
    project_dir.mkdir(parents=True, exist_ok=True)
    yield project_dir
    user_dir = project_dir.parent.parent
    assert user_dir.name == USER_ID, f"refusing to remove unexpected path {user_dir}"
    shutil.rmtree(user_dir, ignore_errors=True)


@pytest.fixture
def engine(monkeypatch):
    """A downloader that emits the real engine's event lines while it works."""
    import core.audio

    class FakeDownloader:
        def __init__(self, output_directory=None, on_event=None, **kwargs):
            self.output_directory = Path(output_directory)
            self.output_directory.mkdir(parents=True, exist_ok=True)
            self.on_event = on_event

        def identify_link_type(self, url):
            return ("Playlist" if "list=" in url and "v=" not in url
                    else "Video")

        def download_video(self, url, fmt="mp3", **kwargs):
            path = self.output_directory / f"single.{fmt}"
            path.write_bytes(b"audio")
            self.on_event(f"⬇ Downloading: {url} (fmt={fmt})")
            self.on_event("⬇ Downloading: Parliament Session")
            self.on_event(f"✅ Media saved to {path}")
            return str(path)

        def download_playlist(self, url, fmt="mp3", **kwargs):
            entries = [("01. Killer", "Killer"), ("02. Mountains", "Mountains")]
            folder = self.output_directory / "Album"
            folder.mkdir(parents=True, exist_ok=True)
            self.on_event(f"Playlist 'Album': {len(entries)} entries")
            paths = []
            for idx, (name, title) in enumerate(entries, 1):
                self.on_event(f"[{idx}/{len(entries)}] {title}")
                path = folder / f"{name}.{fmt}"
                path.write_bytes(b"audio")
                paths.append(str(path))
                self.on_event(f"✅ Media saved to {path}")
            self.on_event(
                f"✅ Playlist download complete: {len(paths)}/{len(entries)} "
                f"files (Album)")
            return paths

    monkeypatch.setattr(core.audio, "AudioDownloader", FakeDownloader)


def _telemetry(state: JobState):
    return ingest_service._DownloadTelemetry(state)


def _logs(state: JobState) -> str:
    return "\n".join(state.logs)


class TestEventTranslation:
    def test_playlist_progress_carries_total_current_and_completed(self):
        state = JobState("t", "unit", USER_ID, PROJECT_ID)
        telemetry = _telemetry(state)

        for msg in [
            "▶ Playlist: https://www.youtube.com/playlist?list=PLx (fmt=mp3)",
            "Playlist 'Phos': 3 entries",
            "[1/3] Killer",
            "⬇ Downloading: https://youtu.be/killer (fmt=mp3)",
            "✅ Media saved to /sandbox/input/audio/Phos/01. Killer.mp3",
            "[2/3] Mountains",
            "✅ Media saved to /sandbox/input/audio/Phos/02. Mountains.mp3",
            "✅ Playlist download complete: 2/3 files (Phos)",
        ]:
            telemetry(msg)

        logs = _logs(state)
        assert "Playlist: 3 video(s) to download" in logs
        assert "[1/3] Downloading: Killer" in logs
        assert "[2/3] Downloading: Mountains" in logs
        assert "✅ Completed (1/3): 01. Killer.mp3" in logs
        assert "✅ Completed (2/3): 02. Mountains.mp3" in logs
        # Raw extractor URLs are noise in the dock; the title already arrived.
        assert "youtu.be" not in logs
        assert state.detail == "2/3 completed"

    def test_progress_advances_with_completed_downloads(self):
        state = JobState("t", "unit", USER_ID, PROJECT_ID)
        telemetry = _telemetry(state)

        telemetry("Playlist 'Phos': 2 entries")
        telemetry("[1/2] Killer")
        telemetry("✅ Media saved to /x/01. Killer.mp3")

        assert 40 <= state.progress <= 60  # half the queue at the midpoint

    def test_single_video_logs_its_title_and_saved_file(self):
        state = JobState("t", "unit", USER_ID, PROJECT_ID)
        telemetry = _telemetry(state)

        telemetry("⬇ Downloading: https://youtu.be/x (fmt=mp3)")
        telemetry("⬇ Downloading: Parliament Session")
        telemetry("✅ Media saved to /sandbox/input/audio/Parliament Session.mp3")

        logs = _logs(state)
        assert "Downloading: Parliament Session" in logs
        assert "✅ Saved: Parliament Session.mp3" in logs
        assert "youtu.be" not in logs
        assert state.detail == "Saved Parliament Session.mp3"

    def test_warnings_pass_through_untouched(self):
        state = JobState("t", "unit", USER_ID, PROJECT_ID)
        telemetry = _telemetry(state)

        telemetry("⚠️ Skipping [2/3] Broken: unavailable")

        assert "⚠️ Skipping [2/3] Broken: unavailable" in _logs(state)

    def test_single_video_progress_moves_the_bar(self):
        state = JobState("t", "unit", USER_ID, PROJECT_ID)
        telemetry = _telemetry(state)

        telemetry("⬇ Downloading: Parliament Session")
        telemetry("⬇ Progress: 40%")

        # A single video has no queue to count, so the bar follows yt-dlp's
        # own percentage instead of sitting at the pipeline's initial 2%.
        assert state.progress >= 40
        assert "40%" in state.detail
        assert "Parliament Session" in state.detail

    def test_playlist_ignores_per_track_percentages(self):
        state = JobState("t", "unit", USER_ID, PROJECT_ID)
        telemetry = _telemetry(state)

        telemetry("Playlist 'Phos': 1 entries")
        telemetry("[1/1] Killer")
        telemetry("⬇ Progress: 90%")  # one track of the queue, not the queue

        assert state.progress <= 10


class TestEngineProgressHook:
    def test_emits_coarse_percentages_without_repeating(self, tmp_path):
        import core.audio

        events: list[str] = []
        downloader = core.audio.AudioDownloader(
            output_directory=tmp_path, on_event=events.append)

        for downloaded in (1, 5, 9, 10, 100):
            downloader._progress_hook({
                "status": "downloading",
                "downloaded_bytes": downloaded,
                "total_bytes": 100,
                "info_dict": {"title": "Parliament Session"},
            })

        assert events == [
            "⬇ Downloading: Parliament Session",
            "⬇ Progress: 5%",
            "⬇ Progress: 10%",
            "⬇ Progress: 100%",
        ]


class TestTelemetryWiring:
    def test_pipeline_download_feeds_the_job_while_it_runs(self, engine):
        state = JobState("t", "unit", USER_ID, PROJECT_ID)

        res = ingest_service.run_stream_pipeline(
            PLAYLIST_URL, "mp3", "en", USER_ID, PROJECT_ID,
            job=state, download_only=True)

        assert res["ok"] is True
        logs = _logs(state)
        assert "Playlist: 2 video(s) to download" in logs
        assert "[2/2] Downloading: Mountains" in logs
        assert "✅ Completed (2/2): 02. Mountains.mp3" in logs

    def test_single_video_download_feeds_the_job(self, engine):
        state = JobState("t", "unit", USER_ID, PROJECT_ID)

        ingest_service.run_stream_pipeline(
            "https://www.youtube.com/watch?v=dQw4w9WgXcQ", "mp3", "en",
            USER_ID, PROJECT_ID, job=state, download_only=True)

        assert "✅ Saved: single.mp3" in _logs(state)


class TestSubmitStreamJob:
    @staticmethod
    def _wait(job_id: str, timeout: float = 10.0) -> dict:
        deadline = time.time() + timeout
        while time.time() < deadline:
            state = ingest_service.JOB_MANAGER.get(job_id)
            snap = state.snapshot() if state else None
            if snap and snap["status"] in TERMINAL:
                return snap
            time.sleep(0.05)
        raise AssertionError(f"job {job_id} did not terminate within {timeout}s")

    def test_result_is_available_to_the_polling_client(self, monkeypatch):
        monkeypatch.setattr(
            ingest_service, "run_stream_pipeline",
            lambda *a, **k: {"ok": True, "kind": "audio",
                             "audio_rel_path": "input/audio/x.mp3"})

        started = ingest_service.submit_stream_job(
            "https://youtu.be/x", "mp3", "en", USER_ID, PROJECT_ID,
            download_only=True)
        assert started["ok"] is True

        snap = self._wait(started["job_id"])
        assert snap["status"] == "completed"
        assert snap["result"]["audio_rel_path"] == "input/audio/x.mp3"

    def test_failure_marks_the_job_failed_with_the_reason(self, monkeypatch):
        monkeypatch.setattr(
            ingest_service, "run_stream_pipeline",
            lambda *a, **k: {"ok": False, "error": "video unavailable"})

        started = ingest_service.submit_stream_job(
            "https://youtu.be/x", "mp3", "en", USER_ID, PROJECT_ID,
            download_only=True)

        snap = self._wait(started["job_id"])
        assert snap["status"] == "failed"
        assert "video unavailable" in (snap["error"] or "")


class TestBackgroundIngestRoute:
    def test_background_stream_request_returns_a_job_id(self, monkeypatch):
        import talos_src.routers.ingest as ingest_router

        seen = {}

        def fake_submit(url, fmt, language, user_id, project_id,
                        download_only=False):
            seen.update(url=url, download_only=download_only)
            return {"ok": True, "job_id": "abc123"}

        monkeypatch.setattr(ingest_router, "submit_stream_job", fake_submit)
        res = TestClient(app.app).post("/api/ingest", json={
            "mode": "stream", "url": "https://youtu.be/x", "background": True,
            "download_only": True, "user_id": "u", "project_id": "p"})

        assert res.json() == {"ok": True, "job_id": "abc123"}
        assert seen == {"url": "https://youtu.be/x", "download_only": True}


class TestLogCursor:
    def test_snapshot_reports_absolute_position_of_the_window(self):
        state = JobState("t", "unit", "u", "p")
        for i in range(30):
            state.log(f"line {i}")

        snap = state.snapshot()

        assert snap["log_total"] == 30      # every line ever written
        assert snap["log_start"] == 5       # absolute index of logs[0]
        assert len(snap["logs"]) == 25      # the window the poller receives
        assert snap["logs"][0].endswith("line 5")
        assert snap["logs"][-1].endswith("line 29")
