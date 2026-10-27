"""Unit tests for the background job manager.

Covers the deterministic-termination invariant: every job — success or
failure — ends in a terminal state at 100% progress with a terminal log
line, and unknown job ids are reported cleanly.
"""

import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402 — binds engine roots + loads talos_src

from fastapi.testclient import TestClient  # noqa: E402

from app import app as fastapi_app  # noqa: E402
from app import talos_src  # noqa: E402

from talos_src.core.ingestion.jobs import JOB_MANAGER, TERMINAL  # noqa: E402

CLIENT = TestClient(fastapi_app)


def _wait(job_id: str, timeout: float = 10.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        state = JOB_MANAGER.get(job_id)
        snap = state.snapshot() if state else None
        if snap and snap["status"] in TERMINAL:
            return snap
        time.sleep(0.05)
    raise AssertionError(f"job {job_id} did not reach a terminal state "
                         f"within {timeout}s")


def test_job_completes_at_100_percent_with_terminal_log():
    def runner(state):
        state.update(status="running", progress=50, stage="middle")
        state.update(status="completed", progress=100, stage="completed")

    job_id = JOB_MANAGER.submit("unit", "u", "p", runner)
    snap = _wait(job_id)
    assert snap["status"] == "completed"
    assert snap["progress"] == 100.0
    assert any("100%" in line or "completed" in line for line in snap["logs"])


def test_job_failure_still_reaches_100_percent_and_terminates():
    def runner(state):
        state.update(status="running", progress=20, stage="downloading")
        raise RuntimeError("boom")

    job_id = JOB_MANAGER.submit("unit", "u", "p", runner)
    snap = _wait(job_id)
    assert snap["status"] == "failed"
    # INVARIANT: progress reaches 100% even on failure.
    assert snap["progress"] == 100.0
    assert "boom" in (snap["error"] or "")
    assert any("failed" in line for line in snap["logs"])


def test_runner_exception_never_kills_worker_thread():
    def runner(state):
        raise ValueError("worker survives")

    job_id = JOB_MANAGER.submit("unit", "u", "p", runner)
    snap = _wait(job_id)
    assert snap["status"] == "failed"


def test_progress_clamped_to_100():
    def runner(state):
        state.update(status="running", progress=150, stage="x")
        state.update(status="completed")

    job_id = JOB_MANAGER.submit("unit", "u", "p", runner)
    snap = _wait(job_id)
    assert snap["progress"] == 100.0


def test_unknown_job_reported():
    assert JOB_MANAGER.get("no_such_job") is None


def test_channel_processor_ticks_progress_to_100(monkeypatch):
    """The per-video loop must advance progress on every video — including
    failures — and end at exactly 100% (generator-based islice limit)."""
    from talos_src.core.ingestion import service as ingest_service
    from talos_src.core.ingestion.jobs import JobState

    import src.ingestion  # Digital_Humanities

    videos = [{"id": f"v{i}", "title": f"Title {i}"} for i in range(5)]
    monkeypatch.setattr(ingest_service, "ingest_stream",
                        lambda *a, **k: {"ok": True, "file_path": "/tmp/x.mp3"})
    monkeypatch.setattr(ingest_service, "transcribe_local_audio",
                        lambda *a, **k: {"ok": True, "text": "hello"})
    monkeypatch.setattr(src.ingestion, "save_transcribed_document",
                        lambda *a, **k: "ok")

    state = JobState("t", "unit", "u", "p")
    processed = ingest_service.process_channel_videos(videos, "u", "p", 3, state)

    assert len(processed) == 3                       # islice limit honored
    assert state.progress == 100.0                   # final tick reaches 100
    assert any("finished" in line for line in state.logs)  # per-video terminal lines


def test_channel_processor_continues_after_failed_video(monkeypatch):
    """One crashing video must not stop the batch — progress still advances
    and the surviving videos are processed."""
    from talos_src.core.ingestion import service as ingest_service
    from talos_src.core.ingestion.jobs import JobState

    import src.ingestion  # Digital_Humanities

    videos = [{"id": f"v{i}", "title": f"Title {i}"} for i in range(3)]
    calls = {"n": 0}

    def _flaky(url, fmt, user, project):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("network blip")
        return {"ok": True, "file_path": "/tmp/x.mp3"}

    monkeypatch.setattr(ingest_service, "ingest_stream", _flaky)
    monkeypatch.setattr(ingest_service, "transcribe_local_audio",
                        lambda *a, **k: {"ok": True, "text": "hello"})
    monkeypatch.setattr(src.ingestion, "save_transcribed_document",
                        lambda *a, **k: "ok")

    state = JobState("t", "unit", "u", "p")
    processed = ingest_service.process_channel_videos(videos, "u", "p", None, state)

    assert len(processed) == 2
    assert state.progress == 100.0
    assert any("ERROR" in line for line in state.logs)


# ── Safe-download checkpoints through the REST control endpoint ─────────────

def _wait_paused(job_id: str, timeout: float = 5.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        state = JOB_MANAGER.get(job_id)
        snap = state.snapshot() if state else None
        if snap and snap["status"] == "paused":
            return snap
        time.sleep(0.02)
    raise AssertionError(f"job {job_id} did not pause within {timeout}s")


def test_control_endpoint_continue_releases_a_checkpoint():
    job_id = JOB_MANAGER.submit(
        "unit", "u", "p",
        lambda state: state.wait_at_checkpoint(25, "2/8 tracks"))

    snap = _wait_paused(job_id)
    assert snap["checkpoint"] == {"percent": 25, "detail": "2/8 tracks"}

    body = CLIENT.post(f"/api/jobs/{job_id}/control",
                       json={"action": "continue"}).json()
    assert body["ok"] is True
    assert body["changed"] is True

    final = _wait(job_id)
    assert final["status"] == "completed"
    assert final["progress"] == 100.0
    assert final["checkpoint"] is None


def test_control_endpoint_rejects_unknown_jobs_and_actions():
    unknown = CLIENT.post("/api/jobs/no-such-job/control",
                          json={"action": "stop"}).json()
    assert unknown["ok"] is False
    assert "Unknown job" in unknown["error"]

    job_id = JOB_MANAGER.submit("unit", "u", "p", lambda state: None)
    _wait(job_id)
    invalid = CLIENT.post(f"/api/jobs/{job_id}/control",
                          json={"action": "explode"}).json()
    assert invalid["ok"] is False
    assert "action must be" in invalid["error"]
