"""Thread-safe FIFO download queue with a bounded live log buffer.

One daemon worker drains batches of :class:`QueueItem`; while a run is
active, newly submitted batches are logged as "registered for next run"
and start automatically when the current run finishes. Pure stdlib — no
Gradio dependency — so it is fully unit-testable offline.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import logging
import threading
from typing import Optional

from core.audio import AudioDownloader

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class QueueItem:
    """One unit of download work."""

    url: str
    fmt: str = "mp3"
    save_name: Optional[str] = None
    #: Pre-classified link kind ("Video"/"Playlist") or None = auto-detect
    #: in the worker (avoids a duplicate network round-trip when the caller
    #: already validated the URL synchronously).
    known_kind: Optional[str] = None


class DownloadQueue:
    """Owns an AudioDownloader, a worker thread, and a bounded log buffer."""

    def __init__(self, downloader: Optional[AudioDownloader] = None,
                 max_log_lines: int = 500) -> None:
        self._downloader = downloader or AudioDownloader()
        # Wire the live-log callback (GUI channel; best-effort by design).
        self._downloader.on_event = self.append_log
        self._batches: deque[list[QueueItem]] = deque()
        self._log: deque[str] = deque(maxlen=max_log_lines)
        self._lock = threading.Lock()      # guards _log
        self._cond = threading.Condition()  # guards _batches/_is_running/_stop
        self._is_running = False
        self._stop = False
        self._worker = threading.Thread(
            target=self._run, name="download-queue-worker", daemon=True)
        self._worker.start()

    # ------------------------------------------------------------------ #
    # Log buffer (thread-safe)
    # ------------------------------------------------------------------ #

    def append_log(self, msg: str) -> None:
        """Append one line; also mirrored to the module logger (file log)."""
        with self._lock:
            self._log.append(msg)
        logger.info("%s", msg)

    def log_snapshot(self) -> str:
        """Current buffer joined with newlines (newest last)."""
        with self._lock:
            return "\n".join(self._log)

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    @property
    def downloader(self) -> AudioDownloader:
        """The wrapped AudioDownloader (read-only access for validation)."""
        return self._downloader

    @property
    def is_running(self) -> bool:
        with self._cond:
            return self._is_running

    @property
    def pending_batches(self) -> int:
        with self._cond:
            return len(self._batches)

    def wait_until_idle(self, timeout: float = 30.0) -> bool:
        """Block until the worker has drained every batch (or timeout)."""
        with self._cond:
            return self._cond.wait_for(
                lambda: not self._is_running and not self._batches,
                timeout=timeout)

    def enqueue_batch(self, links_text: str, fmt: str) -> int:
        """Parse a multiline link block (skip blanks and ``#`` comment
        lines, like ``download_links_file``) into QueueItems and enqueue
        them as one batch. Returns the item count (0 on empty input)."""
        items = []
        for raw_line in (links_text or "").splitlines():
            line = raw_line.strip()
            if line and not line.startswith("#"):
                items.append(QueueItem(url=line, fmt=fmt))
        if not items:
            self.append_log("⚠️ No valid links provided.")
            return 0
        return self.enqueue_items(items)

    def enqueue_items(self, items: list[QueueItem]) -> int:
        """Enqueue pre-built items as one batch (single-video panel)."""
        if not items:
            self.append_log("⚠️ No valid links provided.")
            return 0
        # The busy-check and the append share the same Condition the worker
        # tests before wait(), so a submit landing in the gap between runs
        # can never strand a batch.
        with self._cond:
            busy = self._is_running or bool(self._batches)
            self._batches.append(items)
            if busy:
                for item in items:
                    self.append_log(f"Registered for next run: {item.url}")
            else:
                self.append_log(f"▶ Run queued: {len(items)} link(s)")
                self._cond.notify_all()
        return len(items)

    def shutdown(self) -> None:
        """Stop after the current item: drop pending batches and wake the
        worker (used as the gr.State delete_callback on session end)."""
        with self._cond:
            self._stop = True
            self._cond.notify_all()

    # ------------------------------------------------------------------ #
    # Worker
    # ------------------------------------------------------------------ #

    def _run(self) -> None:
        """Worker loop: drain batches FIFO; newly registered batches start
        automatically once the current run finishes."""
        while True:
            with self._cond:
                while not self._batches and not self._stop:
                    self._cond.wait()
                if self._stop:
                    self._batches.clear()
                    self._is_running = False
                    self.append_log("⏹ Queue stopped (browser session "
                                    "closed) — pending runs discarded.")
                    # Wake any wait_until_idle caller (Condition.__exit__
                    # only releases the lock — it never notifies).
                    self._cond.notify_all()
                    return
                items = self._batches.popleft()
                self._is_running = True
            self.append_log(f"▶ Run started: {len(items)} link(s)")
            try:
                for item in items:
                    self._process_item(item)
                self.append_log("✅ Run finished.")
            except Exception as e:  # noqa: BLE001 — worker must survive
                logger.error("Unexpected queue error: %s", e, exc_info=True)
                self.append_log(
                    f"⚠️ Run aborted due to an unexpected error ({e}).")
            finally:
                # Never strand is_running=True: a stranded flag would turn
                # every future submit into an eternally-pending batch.
                # Also notify wait_until_idle callers (see stop path above).
                with self._cond:
                    self._is_running = False
                    self._cond.notify_all()

    def _process_item(self, item: QueueItem) -> None:
        """Identify the link kind and dispatch to the right download."""
        try:
            kind = item.known_kind or self._downloader.identify_link_type(
                item.url)
            if kind == "Playlist":
                self._downloader.download_playlist(item.url, fmt=item.fmt)
            elif kind == "Video":
                self._downloader.download_video(item.url, fmt=item.fmt,
                                                save_name=item.save_name)
            else:
                self.append_log(f"⚠️ Unrecognised link (skipped): {item.url}")
        except Exception as e:  # noqa: BLE001 — per-item isolation
            logger.warning("Queue item failed: %s (%s)", item.url, e)
            self.append_log(f"⚠️ Failed: {item.url} ({e})")
