"""Terminal site-operation command tests (download job, help surface)."""

import sys
import time
from pathlib import Path
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402 — binds engine roots + loads talos_src
from app import talos_src  # noqa: E402
from starlette.testclient import TestClient  # noqa: E402

from talos_src.core.ingestion.jobs import JOB_MANAGER, TERMINAL  # noqa: E402

client = TestClient(app.app)


def _term(command: str) -> dict:
    return client.post("/api/terminal", json={
        "command": command, "user_id": "Panos",
        "project_id": "assembly_deliberation", "cwd": ""}).json()


def _wait(job_id: str, timeout: float = 10.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        state = JOB_MANAGER.get(job_id)
        snap = state.snapshot() if state else None
        if snap and snap["status"] in TERMINAL:
            return snap
        time.sleep(0.05)
    raise AssertionError(f"job {job_id} did not finish within {timeout}s")


def test_help_lists_download_command():
    out = _term("help")["output"]
    assert "download <yt-url|id>" in out
    assert "SITE OPERATION COMMANDS" in out


def test_download_usage_errors():
    r = _term("download")
    assert not r["ok"] and "Usage: download" in r["error"]
    r = _term("download https://youtu.be/abc flac")
    assert not r["ok"] and "Unsupported format" in r["error"]
    r = _term("download https://youtu.be/abc mp3 x ../../escape")
    assert not r["ok"] and "escapes the project sandbox" in r["error"]


def test_download_single_video_as_background_job(tmp_path):
    """`download <url> mp3` submits a job whose runner uses the engine
    AudioDownloader — mocked here to stay offline."""
    fake_path = tmp_path / "out.mp3"
    fake_path.write_bytes(b"x")

    class FakeDownloader:
        def __init__(self, output_directory=None, on_event=None):
            self.output_directory = output_directory
            self.on_event = on_event

        def identify_link_type(self, url):
            return "Video"

        def download_video(self, url, fmt="mp3", save_name=None):
            if self.on_event:
                self.on_event(f"Mock download of {url} done")
            return str(fake_path)

    with mock.patch("core.audio.AudioDownloader", FakeDownloader):
        r = _term("download https://youtu.be/ABC12345 mp3")
        assert r["ok"], r
        job_id = r["output"].split(" ")[5]  # "Download started as background job <id> ..."
        snap = _wait(job_id)
        assert snap["status"] == "completed"
        assert snap["progress"] == 100.0
        assert str(fake_path) in (snap["result"] or {}).get("files", [])
