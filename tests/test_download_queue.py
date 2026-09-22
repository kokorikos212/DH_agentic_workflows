"""Offline unit tests for DownloadQueue (no network, FakeYDL)."""

import time
from types import SimpleNamespace

import pytest

from core.audio import AudioDownloader
from core.download_queue import DownloadQueue, QueueItem


@pytest.fixture
def queue(tmp_path, fake_ytdl):
    """A queue over a real AudioDownloader wired to the fake yt-dlp."""
    q = DownloadQueue(
        AudioDownloader(output_directory=tmp_path / "downloads"))
    yield q
    q.shutdown()


def _wait_until_running(q, timeout: float = 5.0) -> bool:
    deadline = time.time() + timeout
    while not q.is_running and time.time() < deadline:
        time.sleep(0.01)
    return q.is_running


def test_enqueue_idle_starts_worker_and_finishes(queue):
    assert queue.enqueue_batch("https://example.com/v1", "mp3") == 1
    assert queue.wait_until_idle(5)
    log = queue.log_snapshot()
    assert "▶ Run queued: 1 link(s)" in log
    assert "▶ Run started: 1 link(s)" in log
    assert "✅ Run finished." in log


def test_submit_while_running_registers_for_next_run(queue, monkeypatch):
    monkeypatch.setattr(queue.downloader, "identify_link_type",
                        lambda url: "Video")
    monkeypatch.setattr(queue.downloader, "download_video",
                        lambda url, **kw: time.sleep(0.3) or "x.mp3")
    queue.enqueue_batch("https://example.com/a", "mp3")
    assert _wait_until_running(queue)
    queue.enqueue_batch("https://example.com/b", "mp3")
    assert ("Registered for next run: https://example.com/b"
            in queue.log_snapshot())
    assert queue.wait_until_idle(10)
    log = queue.log_snapshot()
    assert log.count("▶ Run started") == 2
    assert log.count("✅ Run finished.") == 2
    assert log.index("Registered for next run: https://example.com/b") < \
        log.index("✅ Run finished.")


def test_auto_start_fifo_order(queue, monkeypatch):
    monkeypatch.setattr(queue.downloader, "identify_link_type",
                        lambda url: "Video")
    monkeypatch.setattr(queue.downloader, "download_video",
                        lambda url, **kw: time.sleep(0.1) or "x.mp3")
    queue.enqueue_batch("https://example.com/a", "mp3")
    assert _wait_until_running(queue)
    queue.enqueue_batch("https://example.com/b", "mp3")
    queue.enqueue_batch("https://example.com/c", "mp3")
    assert queue.wait_until_idle(10)
    log = queue.log_snapshot()
    assert log.count("▶ Run started") == 3
    assert log.index("Registered for next run: https://example.com/b") < \
        log.index("Registered for next run: https://example.com/c")


def test_empty_and_comment_only_input_logs_warning(queue):
    assert queue.enqueue_batch("", "mp3") == 0
    assert queue.enqueue_batch("# just a comment\n\n   ", "mp3") == 0
    assert queue.log_snapshot().count("⚠️ No valid links provided.") == 2


def test_comment_lines_skipped(queue):
    assert queue.enqueue_batch(
        "# note\nhttps://example.com/v1\n\n", "mp3") == 1
    assert queue.wait_until_idle(5)
    assert "▶ Run started: 1 link(s)" in queue.log_snapshot()


def test_unrecognised_link_logged_and_skipped(queue, monkeypatch):
    monkeypatch.setattr(queue.downloader, "identify_link_type",
                        lambda url: "unknown")
    queue.enqueue_items([
        QueueItem("https://example.com/bad1"),
        QueueItem("https://example.com/bad2"),
    ])
    assert queue.wait_until_idle(5)
    log = queue.log_snapshot()
    assert "⚠️ Unrecognised link (skipped): https://example.com/bad1" in log
    assert "⚠️ Unrecognised link (skipped): https://example.com/bad2" in log
    assert "✅ Run finished." in log


def test_mixed_batch_dispatches_playlist_and_video(queue, monkeypatch):
    calls = []

    def fake_playlist(url, fmt="mp3", **kw):
        calls.append(("pl", url, fmt))
        return ["p.mp3"]

    def fake_video(url, fmt="mp3", save_name=None, **kw):
        calls.append(("v", url, fmt, save_name))
        return "v.mp3"

    monkeypatch.setattr(queue.downloader, "download_playlist", fake_playlist)
    monkeypatch.setattr(queue.downloader, "download_video", fake_video)
    queue.enqueue_items([
        QueueItem("https://example.com/pl", known_kind="Playlist"),
        QueueItem("https://example.com/v", fmt="m4a",
                  save_name="song", known_kind="Video"),
    ])
    assert queue.wait_until_idle(5)
    assert calls == [("pl", "https://example.com/pl", "mp3"),
                     ("v", "https://example.com/v", "m4a", "song")]


def test_worker_exception_does_not_kill_worker(queue, monkeypatch):
    monkeypatch.setattr(queue.downloader, "identify_link_type",
                        lambda url: "Video")

    def boom(url, **kw):
        raise RuntimeError("boom")

    monkeypatch.setattr(queue.downloader, "download_video", boom)
    queue.enqueue_batch("https://example.com/a", "mp3")
    assert queue.wait_until_idle(5)
    assert not queue.is_running
    log = queue.log_snapshot()
    assert "⚠️ Failed: https://example.com/a (boom)" in log
    assert "✅ Run finished." in log

    # The worker survived and _is_running was reset: a second run works.
    monkeypatch.setattr(queue.downloader, "download_video",
                        lambda url, **kw: "ok.mp3")
    queue.enqueue_batch("https://example.com/b", "mp3")
    assert queue.wait_until_idle(5)
    assert queue.log_snapshot().count("✅ Run finished.") == 2


def test_log_buffer_bounded():
    queue = DownloadQueue(downloader=SimpleNamespace(), max_log_lines=10)
    try:
        for i in range(50):
            queue.append_log(f"line {i}")
        lines = queue.log_snapshot().splitlines()
        assert len(lines) == 10
        assert lines[0] == "line 40"
        assert lines[-1] == "line 49"
    finally:
        queue.shutdown()


def test_shutdown_clears_pending_and_exits(queue, monkeypatch):
    monkeypatch.setattr(queue.downloader, "identify_link_type",
                        lambda url: "Video")
    calls = []

    def slow(url, **kw):
        calls.append(url)
        time.sleep(0.5)
        return "x.mp3"

    monkeypatch.setattr(queue.downloader, "download_video", slow)
    queue.enqueue_batch("https://example.com/a", "mp3")
    assert _wait_until_running(queue)
    queue.enqueue_batch("https://example.com/b", "mp3")  # pending batch
    queue.shutdown()
    queue._worker.join(timeout=5)
    assert not queue._worker.is_alive()
    assert calls == ["https://example.com/a"]
    assert "⏹ Queue stopped" in queue.log_snapshot()
    assert not queue.is_running
    assert queue.pending_batches == 0


def test_queue_attaches_callback_to_downloader(tmp_path):
    downloader = AudioDownloader(output_directory=tmp_path / "downloads")
    queue = DownloadQueue(downloader=downloader)
    try:
        assert downloader.on_event == queue.append_log
    finally:
        queue.shutdown()
