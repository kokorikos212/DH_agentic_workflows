"""Offline tests for collection jobs: checkpoints, stop and the download loop.

yt-dlp and the media downloader are replaced with fakes, so nothing touches
the network or ffmpeg. The job state is the real ``JobState``, which is what
the REST layer polls and what the safe-download checkpoints act on.
"""

import sys
import threading
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402 — binds engine roots + loads talos_src
from talos_src.core.collections import downloader  # noqa: E402
from talos_src.core.collections import planner  # noqa: E402
from talos_src.core.ingestion.jobs import JobState  # noqa: E402


def _state() -> JobState:
    return JobState("job-test", "collection_download", "u", "p")


def _wait_for(predicate, timeout: float = 5.0, message: str = "condition"):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError(f"timed out waiting for {message}")


# ── Checkpoint semantics on JobState ────────────────────────────────────────

def test_checkpoint_pauses_and_continue_resumes():
    state = _state()
    outcome = []
    thread = threading.Thread(
        target=lambda: outcome.append(state.wait_at_checkpoint(25, "2/8 tracks")))
    thread.start()

    _wait_for(lambda: state.snapshot()["status"] == "paused",
              message="the 25% checkpoint")
    snap = state.snapshot()
    assert snap["checkpoint"] == {"percent": 25, "detail": "2/8 tracks"}
    assert snap["stage"] == "checkpoint"

    assert state.request_continue() is True
    thread.join(timeout=2)
    assert not thread.is_alive()
    assert outcome == [True]
    assert state.snapshot()["checkpoint"] is None
    assert state.snapshot()["status"] == "running"


def test_stop_wakes_a_paused_checkpoint_without_continuing():
    state = _state()
    outcome = []
    thread = threading.Thread(
        target=lambda: outcome.append(state.wait_at_checkpoint(50, "4/8 tracks")))
    thread.start()

    _wait_for(lambda: state.snapshot()["status"] == "paused",
              message="the 50% checkpoint")
    assert state.request_stop() is True
    thread.join(timeout=2)
    assert not thread.is_alive()
    assert outcome == [False]
    assert state.should_stop() is True


def test_continue_is_refused_when_not_paused():
    assert _state().request_continue() is False


# ── Download loop ──────────────────────────────────────────────────────────

class FakeDownloader:
    """Writes a small file per track and records every call."""

    def __init__(self, events=None):
        self.calls = []
        self.events = events if events is not None else []

    def download_video(self, url, custom_folder=None, fmt="mp3", save_name=""):
        self.calls.append({"url": url, "folder": custom_folder,
                           "fmt": fmt, "save_name": save_name})
        self.events.append(f"download:{url}")
        target = Path(custom_folder) / f"{save_name}.{fmt}"
        target.write_bytes(b"fake-audio")
        return str(target)


PLAYLISTS = {
    "https://example.test/album1": [
        {"title": "Track A", "video_id": "a", "url": "u-a", "duration": 100},
        {"title": "Track B", "video_id": "b", "url": "u-b", "duration": 110},
    ],
    "https://example.test/album2": [
        {"title": "Track C", "video_id": "c", "url": "u-c", "duration": 120},
        {"title": "Track D", "video_id": "d", "url": "u-d", "duration": 130},
    ],
}


def _playlist_info(url, *args, **kwargs):
    return {"ok": True, "title": url.rsplit("/", 1)[-1],
            "tracks": PLAYLISTS[url]}


def _plan():
    return {
        "plan_id": "plan-test",
        "composer": "Maurice Ravel",
        "albums": [
            {"title": "Album One", "playlist_id": "PL1",
             "url": "https://example.test/album1"},
            {"title": "Album Two", "playlist_id": "PL2",
             "url": "https://example.test/album2"},
        ],
    }


def test_download_enumerates_every_album_before_the_first_download(tmp_path):
    events = []

    def info(url, *args, **kwargs):
        events.append(f"info:{url}")
        return _playlist_info(url)

    fake = FakeDownloader(events)
    state = _state()
    result = downloader.run_collection_download(
        state, project_dir=tmp_path, plan=_plan(),
        playlist_info_fn=info, downloader_factory=lambda root: fake)

    assert result["tracks_total"] == 4
    assert result["downloaded"] == 4
    assert result["failed"] == 0
    assert result["cancelled"] is False
    assert state.snapshot()["status"] == "completed"
    assert state.snapshot()["progress"] == 100.0
    # Both inspections happen before any track is fetched.
    assert events[:2] == ["info:https://example.test/album1",
                          "info:https://example.test/album2"]
    assert events[2:] == ["download:u-a", "download:u-b",
                          "download:u-c", "download:u-d"]

    root = tmp_path / "downloads" / "Maurice Ravel"
    assert (root / "Album One" / "01. Track A.mp3").is_file()
    assert (root / "Album Two" / "02. Track D.mp3").is_file()


def test_existing_tracks_are_skipped_not_downloaded_again(tmp_path):
    root = tmp_path / "downloads" / "Maurice Ravel" / "Album One"
    root.mkdir(parents=True)
    (root / "01. Track A.mp3").write_bytes(b"already-here")

    fake = FakeDownloader()
    state = _state()
    result = downloader.run_collection_download(
        state, project_dir=tmp_path, plan=_plan(),
        playlist_info_fn=_playlist_info,
        downloader_factory=lambda _root: fake)

    assert result["skipped_existing"] == 1
    assert result["downloaded"] == 3
    assert [call["url"] for call in fake.calls] == ["u-b", "u-c", "u-d"]
    assert any("already present" in line for line in state.logs)


def test_partial_or_wrong_format_files_are_not_treated_as_present(tmp_path):
    folder = tmp_path / "downloads" / "Maurice Ravel" / "Album One"
    folder.mkdir(parents=True)
    (folder / "01. Track A.webm").write_bytes(b"unconverted")
    (folder / "02. Track B.mp3.part").write_bytes(b"partial")

    fake = FakeDownloader()
    state = _state()
    result = downloader.run_collection_download(
        state, project_dir=tmp_path, plan=_plan(),
        playlist_info_fn=_playlist_info,
        downloader_factory=lambda _root: fake)

    assert result["skipped_existing"] == 0
    assert result["downloaded"] == 4
    assert [call["url"] for call in fake.calls] == ["u-a", "u-b", "u-c", "u-d"]
    assert (folder / "01. Track A.mp3").is_file()
    assert (folder / "02. Track B.mp3").is_file()


class ReasonDownloader(FakeDownloader):
    last_error = "ffmpeg/ffprobe are required for conversion"

    def download_video(self, url, custom_folder=None, fmt="mp3", save_name=""):
        self.calls.append({"url": url, "folder": custom_folder,
                           "fmt": fmt, "save_name": save_name})
        return None


def test_a_failed_track_logs_the_downloader_reason(tmp_path):
    state = _state()
    downloader.run_collection_download(
        state, project_dir=tmp_path, plan=_plan(),
        playlist_info_fn=_playlist_info,
        downloader_factory=lambda _root: ReasonDownloader())

    assert any("ffmpeg/ffprobe are required" in line for line in state.logs)


def test_safe_download_pauses_at_25_50_and_75_percent(tmp_path):
    fake = FakeDownloader()
    state = _state()
    errors = []
    seen = []

    def run():
        try:
            downloader.run_collection_download(
                state, project_dir=tmp_path, plan=_plan(), safe_download=True,
                playlist_info_fn=_playlist_info,
                downloader_factory=lambda _root: fake)
        except Exception as exc:  # surface a worker failure to the test
            errors.append(exc)

    thread = threading.Thread(target=run)
    thread.start()
    try:
        for percent in (25, 50, 75):
            _wait_for(
                lambda p=percent: state.snapshot()["status"] == "paused"
                and (state.snapshot().get("checkpoint") or {}).get("percent") == p,
                message=f"the {percent}% checkpoint")
            seen.append(percent)
            assert state.request_continue() is True
    finally:
        thread.join(timeout=5)

    assert not thread.is_alive()
    assert errors == []
    assert seen == [25, 50, 75]
    assert state.snapshot()["status"] == "completed"
    assert state.result["downloaded"] == 4


def test_stop_at_a_checkpoint_cancels_and_keeps_finished_files(tmp_path):
    fake = FakeDownloader()
    state = _state()

    def run():
        downloader.run_collection_download(
            state, project_dir=tmp_path, plan=_plan(), safe_download=True,
            playlist_info_fn=_playlist_info,
            downloader_factory=lambda _root: fake)

    thread = threading.Thread(target=run)
    thread.start()

    _wait_for(lambda: state.snapshot()["status"] == "paused",
              message="the 25% checkpoint")
    assert state.request_stop() is True
    thread.join(timeout=5)

    assert not thread.is_alive()
    assert state.snapshot()["status"] == "cancelled"
    assert state.result["cancelled"] is True
    assert state.result["downloaded"] == 1  # the track before the checkpoint
    assert len(fake.calls) == 1


def test_stop_before_enumeration_finishes_cleanly(tmp_path):
    state = _state()
    state.request_stop()
    result = downloader.run_collection_download(
        state, project_dir=tmp_path, plan=_plan(),
        playlist_info_fn=_playlist_info,
        downloader_factory=lambda _root: FakeDownloader())

    assert result["tracks_total"] == 0
    assert result["cancelled"] is True
    assert state.snapshot()["status"] == "cancelled"
    assert state.snapshot()["progress"] == 100.0


def test_an_uninspectable_plan_fails_instead_of_completing(tmp_path):
    """A 429/private playlist on every album is a failure, not a no-op."""
    def broken_info(url, *args, **kwargs):
        raise ValueError("HTTP Error 429: Too Many Requests")

    state = _state()
    result = downloader.run_collection_download(
        state, project_dir=tmp_path, plan=_plan(),
        playlist_info_fn=broken_info,
        downloader_factory=lambda _root: FakeDownloader())

    assert result["tracks_total"] == 0
    assert result["cancelled"] is False
    assert state.snapshot()["status"] == "failed"
    assert state.snapshot()["progress"] == 100.0
    assert "could be inspected" in (state.error or "")
    assert any("429" in line for line in state.logs)


def test_a_plan_with_no_downloadable_tracks_fails(tmp_path):
    state = _state()
    result = downloader.run_collection_download(
        state, project_dir=tmp_path, plan=_plan(),
        playlist_info_fn=lambda url, *a, **kw: {"ok": True, "tracks": []},
        downloader_factory=lambda _root: FakeDownloader())

    assert result["tracks_total"] == 0
    assert state.snapshot()["status"] == "failed"
    assert "no downloadable tracks" in (state.error or "")


class NoneDownloader(FakeDownloader):
    """Simulates yt-dlp skipping every video (private/unavailable)."""

    def download_video(self, url, custom_folder=None, fmt="mp3", save_name=""):
        self.calls.append({"url": url, "folder": custom_folder,
                           "fmt": fmt, "save_name": save_name})
        return None


def test_all_tracks_failing_fails_the_job(tmp_path):
    state = _state()
    result = downloader.run_collection_download(
        state, project_dir=tmp_path, plan=_plan(),
        playlist_info_fn=_playlist_info,
        downloader_factory=lambda _root: NoneDownloader())

    assert result["tracks_total"] == 4
    assert result["downloaded"] == 0
    assert result["failed"] == 4
    assert state.snapshot()["status"] == "failed"
    assert "All 4 tracks failed" in (state.error or "")


class OneTrackFailsDownloader(FakeDownloader):
    def download_video(self, url, custom_folder=None, fmt="mp3", save_name=""):
        if url == "u-b":
            self.calls.append({"url": url, "folder": custom_folder,
                               "fmt": fmt, "save_name": save_name})
            return None
        return super().download_video(url, custom_folder, fmt, save_name)


def test_partial_failures_complete_but_report_the_count(tmp_path):
    state = _state()
    result = downloader.run_collection_download(
        state, project_dir=tmp_path, plan=_plan(),
        playlist_info_fn=_playlist_info,
        downloader_factory=lambda _root: OneTrackFailsDownloader())

    assert result["downloaded"] == 3
    assert result["failed"] == 1
    assert state.snapshot()["status"] == "completed"
    assert "1 failed" in state.snapshot()["detail"]


def test_album_folder_collision_gets_a_disambiguating_suffix():
    used = set()
    first = downloader._album_folder_name("Complete Works", "PL111111", used)
    second = downloader._album_folder_name("Complete Works", "PL222222", used)
    assert first == "Complete Works"
    assert second != first
    assert second.startswith("Complete Works (")


def test_run_plan_job_loads_the_stored_plan(tmp_path, monkeypatch):
    plan = {**_plan(), "created_at": "2026-01-01T00:00:00+00:00"}
    planner.save_plan(tmp_path, plan)
    captured = {}

    def fake_run(state, **kwargs):
        captured.update(kwargs)
        return {"plan_id": kwargs["plan"]["plan_id"]}

    monkeypatch.setattr(downloader, "run_collection_download", fake_run)
    result = downloader.run_plan_job(_state(), project_dir=tmp_path,
                                     plan_id=plan["plan_id"], fmt="m4a",
                                     safe_download=True)
    assert result == {"plan_id": plan["plan_id"]}
    assert captured["plan"]["composer"] == "Maurice Ravel"
    assert captured["fmt"] == "m4a"
    assert captured["safe_download"] is True
