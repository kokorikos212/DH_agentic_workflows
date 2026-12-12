"""Download orchestration for the corpus.

The transport is the existing :class:`TransparencyClient.fetch_url_to_file`
(it already validates redirects, refuses HTML/JSON, streams to a ``.part``
sibling and hashes the bytes). This module adds what a bulk harvest needs:
format priority, retry/backoff, a circuit breaker, signature sniffing,
quality-based fallback across formats, idempotent resume and the per-session
``session.json`` aggregate.
"""

from __future__ import annotations

import logging
import os
import random
import shutil
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

from ..documents import SavedDocument, save_document
from ..transparency import ParliamentAPIError, TransparencyClient
from ..wayback import WaybackResolver
from .discovery import RateLimiter
from .extract import (
    UnsupportedDocument,
    ordered_candidates,
    preview_extract,
    score_extraction,
    sniff_format,
    sniff_is_supported,
)
from .models import (
    PIPELINE_VERSION,
    SessionRef,
    TranscriptCandidate,
    utc_now,
)
from .state import (
    CorpusPaths,
    append_event,
    atomic_write_json,
    ensure_layout,
    load_state,
    read_json,
    save_state,
)


logger = logging.getLogger("talos.parliament.corpus.store")


def _persist_ingest(event: str, data: Dict[str, Any], *,
                    level: str = "info") -> None:
    """Record one Hellenic corpus event without failing the download."""
    try:
        from ...telemetry import log_rag_nlp

        log_rag_nlp(event, data, level=level)
    except Exception:  # noqa: BLE001 — telemetry must not break ingestion
        logger.debug("could not persist corpus ingestion telemetry",
                     exc_info=True)


class HostUnavailable(RuntimeError):
    """Too many consecutive host-level failures; stop the run."""


@dataclass
class DownloadOutcome:
    session_id: str
    status: str
    format: str = ""
    url: str = ""
    text_chars: int = 0
    warning: str = ""
    error: str = ""
    skipped: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "session_id": self.session_id,
            "status": self.status,
            "format": self.format,
            "url": self.url,
            "text_chars": self.text_chars,
            "warning": self.warning,
            "error": self.error,
            "skipped": self.skipped,
        }


class TranscriptStore:
    """Download one sitting at a time into the corpus tree."""

    def __init__(
        self,
        root: Path,
        *,
        rps: float = 0.5,
        max_attempts: int = 3,
        wayback: str = "auto",
        ocr: str = "off",
        pdf_mode: str = "raw",
        min_free_gb: float = 10.0,
        client: Optional[TransparencyClient] = None,
        on_event: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> None:
        if wayback not in ("auto", "always", "never"):
            raise ValueError("wayback must be 'auto', 'always' or 'never'")
        if ocr not in ("off", "auto", "force"):
            raise ValueError("ocr must be 'off', 'auto' or 'force'")
        if pdf_mode not in ("raw", "layout"):
            raise ValueError("pdf_mode must be 'raw' or 'layout'")
        self.paths: CorpusPaths = ensure_layout(Path(root))
        self.throttle = RateLimiter(max(0.0, float(rps)))
        self.max_attempts = max(1, int(max_attempts))
        self.wayback = wayback
        self.ocr = ocr
        self.pdf_mode = pdf_mode
        self.min_free_gb = max(0.0, float(min_free_gb))
        self.on_event = on_event
        resolver = WaybackResolver() if wayback != "never" else None
        self.client = client or TransparencyClient(
            timeout=60.0, wayback_resolver=resolver)
        self.downloads: Dict[str, Dict[str, Any]] = load_state(
            self.paths, "downloads", {})
        if not isinstance(self.downloads, dict):
            self.downloads = {}
        self.downloads.pop("updated_at", None)
        self._consecutive_failures = 0
        (self.paths.state / "tmp").mkdir(parents=True, exist_ok=True)
        self._clean_stale_temp()

    def _clean_stale_temp(self, max_age_seconds: float = 3600.0) -> None:
        cutoff = time.time() - max_age_seconds
        for path in (self.paths.state / "tmp").glob("*"):
            try:
                if path.stat().st_mtime < cutoff:
                    path.unlink()
            except OSError:
                continue

    # -- public ------------------------------------------------------------

    def check_disk_space(self, estimated_gb: float = 3.0) -> None:
        usage = shutil.disk_usage(self.paths.root)
        required = (self.min_free_gb + max(0.0, estimated_gb)) * 1024 ** 3
        if usage.free < required:
            raise OSError(
                f"not enough free space under {self.paths.root}: "
                f"{usage.free / 1024 ** 3:.1f} GiB free, "
                f"{required / 1024 ** 3:.1f} GiB required")

    def process(self, ref: SessionRef, *, force: bool = False
                ) -> DownloadOutcome:
        """Download, validate and persist one sitting."""
        if not force and self._is_complete(ref):
            return DownloadOutcome(
                session_id=ref.session_id, status="ok", skipped=True)
        if force:
            self._reset_session_dir(ref)

        candidates = ordered_candidates(ref.candidates)
        if not candidates:
            return self._fail(ref, "no transcript URL was discovered")

        year = ref.session_date[:4] if ref.session_date else "unknown"
        best: Optional[Dict[str, Any]] = None
        errors: List[str] = []
        for candidate in candidates:
            try:
                outcome = self._evaluate_candidate(ref, candidate)
            except HostUnavailable:
                raise
            except (ParliamentAPIError, UnsupportedDocument, OSError,
                    ValueError) as exc:
                errors.append(
                    f"{getattr(candidate, 'format', '?')}: {exc}")
                if isinstance(exc, ParliamentAPIError):
                    self._note_host_failure(exc)
                continue
            self._consecutive_failures = 0
            if best is None or outcome["score"]["chars"] > best["score"]["chars"]:
                best = outcome
            if outcome["score"]["accepted"]:
                break

        if best is None:
            return self._fail(ref, "; ".join(errors) or "download failed")

        return self._persist(ref, year, best, errors)

    def close(self) -> None:
        self._save_downloads()

    # -- candidate evaluation ---------------------------------------------

    def _evaluate_candidate(
        self, ref: SessionRef, candidate: TranscriptCandidate
    ) -> Dict[str, Any]:
        downloaded = self._download(candidate.url)
        sniffed = sniff_format(downloaded.path)
        if not sniff_is_supported(sniffed):
            raise UnsupportedDocument(
                f"{candidate.url} is {sniffed or 'an unknown format'}, "
                "not a transcript")
        target = downloaded.path.with_suffix(f".{sniffed}")
        if target != downloaded.path:
            downloaded.path.replace(target)
        text, warning = preview_extract(
            target, sniffed, pdf_mode=self.pdf_mode)
        score = score_extraction(text, sniffed)
        return {
            "candidate": candidate,
            "downloaded": downloaded,
            "path": target,
            "format": sniffed,
            "text": text,
            "warning": warning,
            "score": score,
            "url": downloaded.url or candidate.url,
        }

    def _download(self, url: str):
        last_error: Optional[BaseException] = None
        for attempt in range(1, self.max_attempts + 1):
            self.throttle.wait()
            descriptor, raw_target = tempfile.mkstemp(
                prefix="candidate-", suffix=".bin",
                dir=str(self.paths.state / "tmp"))
            os.close(descriptor)
            target = Path(raw_target)
            try:
                allow_wayback = (
                    self.wayback == "always"
                    or (self.wayback == "auto"
                        and attempt == self.max_attempts))
                return self.client.fetch_url_to_file(
                    url, target, allow_wayback=allow_wayback)
            except ParliamentAPIError as exc:
                last_error = exc
                target.unlink(missing_ok=True)
                status = getattr(exc, "status", None)
                if status in (400, 401, 403, 404, 410):
                    raise
                if attempt >= self.max_attempts:
                    raise
                self._sleep_backoff(attempt)
            except (OSError, ValueError) as exc:
                last_error = exc
                target.unlink(missing_ok=True)
                if attempt >= self.max_attempts:
                    raise
                self._sleep_backoff(attempt)
        raise ParliamentAPIError(
            f"could not download {url}: {last_error}")

    @staticmethod
    def _sleep_backoff(attempt: int) -> None:
        delay = min(30.0, (2 ** attempt) + random.random())
        time.sleep(delay)

    def _note_host_failure(self, error: ParliamentAPIError) -> None:
        status = getattr(error, "status", None)
        if status is None or status in (429, 500, 502, 503, 504):
            self._consecutive_failures += 1
            if self._consecutive_failures >= 5:
                raise HostUnavailable(
                    "the Hellenic Parliament host failed five times in a "
                    "row; stopping instead of marking the remaining "
                    "sittings failed")

    # -- persistence -------------------------------------------------------

    def _persist(self, ref: SessionRef, year: str,
                 best: Dict[str, Any], errors: Sequence[str]) -> DownloadOutcome:
        candidate: TranscriptCandidate = best["candidate"]
        downloaded = best["downloaded"]
        score = best["score"]
        fmt = best["format"]
        ocr_enabled = bool(
            fmt == "pdf" and (
                self.ocr == "force"
                or (self.ocr == "auto"
                    and bool(os.environ.get("HF_TOKEN")))))
        try:
            saved: SavedDocument = save_document(
                self.paths.root,
                slug=ref.session_id,
                filename=f"transcript.{fmt}",
                source_url=best["url"],
                source_path=best["path"],
                content_type=downloaded.content_type,
                metadata={
                    "session_id": ref.session_id,
                    "session_date": ref.session_date,
                    "session_title": ref.session_title,
                    "selected_format": fmt,
                    "source_page_url": ref.session_details_url,
                    "server_filename": downloaded.filename,
                    "retrieved_from": (
                        "wayback" if downloaded.wayback else "live"),
                },
                subdir=f"raw/{year}",
                extract=True,
                ocr=ocr_enabled,
                pdf_mode=self.pdf_mode,
            )
        except (OSError, ValueError) as exc:
            return self._fail(ref, f"could not persist {fmt}: {exc}")

        directory = saved.directory
        alternates: Dict[str, List[str]] = {}
        for item in ordered_candidates(ref.candidates):
            if item.url == candidate.url:
                continue
            alternates.setdefault(item.format, []).append(item.url)
        status = "ok" if score["accepted"] else "needs_review"
        payload = ref.to_dict()
        payload.update({
            "schema_version": "parliament-session-v1",
            "selected_format": fmt,
            "selected_url": best["url"],
            "alternate_urls": alternates,
            "retrieved_from": (
                "wayback" if downloaded.wayback else "live"),
            "parts": [{
                "path": str(saved.file_path.relative_to(self.paths.root)),
                "sha256": saved.sha256,
                "bytes": saved.size,
                "text_chars": len(saved.text),
            }],
            "fetched_at": utc_now(),
            "extraction": {
                "mode": fmt,
                "text_chars": len(saved.text),
                "warning": saved.warning,
                "ocr_used": bool(saved.ocr.get("pages")),
                "ocr_skipped_pages": list(
                    saved.ocr.get("skipped_pages") or []),
            },
            "preview": score,
            "warnings": errors,
            "status": status,
            "pipeline_version": PIPELINE_VERSION,
        })
        atomic_write_json(directory / "session.json", payload)
        self.downloads[ref.session_id] = {
            "status": status,
            "chosen_format": fmt,
            "url": best["url"],
            "bytes": saved.size,
            "sha256": saved.sha256,
            "text_chars": len(saved.text),
            "warning": saved.warning,
            "error": "",
            "updated_at": utc_now(),
        }
        self._save_downloads()
        append_event(self.paths.root, {
            "phase": "download",
            "session_id": ref.session_id,
            "status": status,
            "format": fmt,
            "text_chars": len(saved.text),
        })
        if self.on_event:
            self.on_event({
                "phase": "download",
                "session_id": ref.session_id,
                "status": status,
                "format": fmt,
                "text_chars": len(saved.text),
            })
        return DownloadOutcome(
            session_id=ref.session_id, status=status, format=fmt,
            url=best["url"], text_chars=len(saved.text),
            warning=saved.warning)

    def _fail(self, ref: SessionRef, message: str) -> DownloadOutcome:
        year = ref.session_date[:4] if ref.session_date else "unknown"
        directory = self.paths.session_dir(year, ref.session_id)
        directory.mkdir(parents=True, exist_ok=True)
        payload = ref.to_dict()
        payload.update({
            "schema_version": "parliament-session-v1",
            "status": "failed",
            "error": message,
            "fetched_at": utc_now(),
            "pipeline_version": PIPELINE_VERSION,
        })
        atomic_write_json(directory / "session.json", payload)
        self.downloads[ref.session_id] = {
            "status": "failed",
            "error": message,
            "updated_at": utc_now(),
        }
        self._save_downloads()
        append_event(self.paths.root, {
            "phase": "download",
            "session_id": ref.session_id,
            "status": "failed",
            "error": message,
        })
        if self.on_event:
            self.on_event({
                "phase": "download",
                "session_id": ref.session_id,
                "status": "failed",
                "error": message,
            })
        return DownloadOutcome(
            session_id=ref.session_id, status="failed", error=message)

    def _save_downloads(self) -> None:
        save_state(self.paths, "downloads", self.downloads)

    def _is_complete(self, ref: SessionRef) -> bool:
        state = self.downloads.get(ref.session_id) or {}
        year = ref.session_date[:4] if ref.session_date else "unknown"
        session_file = self.paths.session_dir(year, ref.session_id) / "session.json"
        payload = read_json(session_file, {})
        if not isinstance(payload, dict):
            return False
        status = state.get("status") or payload.get("status")
        if status not in ("ok", "needs_review"):
            return False
        parts = payload.get("parts")
        if not parts:
            return False
        part = parts[0] if isinstance(parts[0], dict) else {}
        part_path = self.paths.root / str(part.get("path") or "")
        return bool(part.get("path")) and part_path.is_file()

    def _reset_session_dir(self, ref: SessionRef) -> None:
        year = ref.session_date[:4] if ref.session_date else "unknown"
        directory = self.paths.session_dir(year, ref.session_id).resolve()
        raw_root = self.paths.raw.resolve()
        if directory.is_relative_to(raw_root) and directory.exists():
            shutil.rmtree(directory, ignore_errors=True)


def run_download(
    refs: Sequence[SessionRef],
    root: Path,
    *,
    limit: Optional[int] = None,
    force: bool = False,
    check_space: bool = True,
    estimated_gb: float = 3.0,
    **kwargs: Any,
) -> Dict[str, Any]:
    """Process refs serially and return a compact run report."""
    store = TranscriptStore(root, **kwargs)
    if check_space:
        store.check_disk_space(estimated_gb)
    _persist_ingest("hellenic_corpus_download_start", {
        "root": str(root),
        "sessions": len(refs),
        "limit": limit,
        "force": force,
    })
    processed = skipped = failed = needs_review = 0
    outcomes: List[DownloadOutcome] = []
    try:
        for ref in refs:
            if limit is not None and processed >= limit:
                break
            try:
                outcome = store.process(ref, force=force)
            except HostUnavailable as exc:
                _persist_ingest("hellenic_corpus_download_stopped", {
                    "root": str(root), "error": str(exc),
                    "processed": processed, "failed": failed,
                }, level="error")
                return {
                    "stopped": "host_unavailable",
                    "error": str(exc),
                    "processed": processed,
                    "skipped": skipped,
                    "failed": failed,
                    "needs_review": needs_review,
                    "outcomes": [item.to_dict() for item in outcomes],
                }
            outcomes.append(outcome)
            if outcome.skipped:
                skipped += 1
                continue
            processed += 1
            if outcome.status == "failed":
                failed += 1
            elif outcome.status == "needs_review":
                needs_review += 1
    finally:
        store.close()
    report = {
        "processed": processed,
        "skipped": skipped,
        "failed": failed,
        "needs_review": needs_review,
        "outcomes": [item.to_dict() for item in outcomes],
    }
    _persist_ingest("hellenic_corpus_download_complete", {
        "root": str(root),
        "sessions": len(refs),
        **{key: report[key] for key in
           ("processed", "skipped", "failed", "needs_review")},
    }, level="warn" if failed else "info")
    return report
