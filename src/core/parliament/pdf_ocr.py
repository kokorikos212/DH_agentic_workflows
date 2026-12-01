"""Scanned-page OCR fallback for parliament PDFs.

Poppler's ``pdftotext`` is fast and exact for a PDF with a text layer, but the
2015 plenary transcripts interleave scanned pages (the body is one embedded
image, the header is text). A whole-document text check therefore succeeds
while the vote protocols stay invisible.

This module works page by page:

1. split ``pdftotext`` output on form feeds;
2. flag pages whose text layer is below ``min_chars``;
3. rasterise each flagged page with the real ``pdftoppm`` binary;
4. send the JPEG to an OCR callable.

The default callable is the studio's existing Hugging Face VLM service
(:func:`src.tools.transcription.transcribe_document_image`), so the operator's
saved ``HF_TOKEN`` resolves through the same key vault as the rest of the
platform. Account-level failures (401/402) stop the run immediately instead of
multiplying the cost of a request that cannot succeed; a single unreadable page
is a warning and the text layer survives.

OCR output is cached per page under
``sources/parliament/<slug>/ocr/<sha256>/page-NNNN.txt``. A later call with a
higher ``max_pages`` therefore resumes instead of paying for the same pages
again.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, List, Optional, Sequence, Tuple

DEFAULT_MIN_CHARS = 80
DEFAULT_MAX_PAGES = 40
DEFAULT_DPI = 150
_RENDER_TIMEOUT = 60

#: Failures that are properties of the account, not of one page. Trying the
#: remaining pages would fail the same way, so the run stops.
_ACCOUNT_LEVEL = frozenset({"credits_exhausted", "auth", "not_configured"})


class PdfOcrError(RuntimeError):
    """One page could not be rendered or transcribed."""


class PdfOcrUnavailable(PdfOcrError):
    """The OCR account/provider is unavailable, so the run must stop."""


@dataclass(frozen=True)
class PageOcrResult:
    """The page list after OCR, plus what was read and what was skipped."""

    pages: List[str]
    ocr_pages: Tuple[int, ...] = ()
    skipped_pages: Tuple[int, ...] = ()
    warnings: Tuple[str, ...] = ()


def split_pages(raw_text: str) -> List[str]:
    """Split ``pdftotext`` output into pages.

    pdftotext separates pages with a form feed and usually leaves one trailing
    form feed after the final page; that artefact is dropped, not a real page.
    """
    pages = (raw_text or "").split("\f")
    while pages and not pages[-1].strip():
        pages.pop()
    return pages


def _visible_chars(text: str) -> int:
    return len(re.sub(r"\s+", "", text or ""))


def pages_needing_ocr(pages: Sequence[str],
                      min_chars: int = DEFAULT_MIN_CHARS) -> List[int]:
    """Return 1-based page numbers whose text layer is below the threshold."""
    threshold = max(1, int(min_chars))
    return [index for index, page in enumerate(pages, 1)
            if _visible_chars(page) < threshold]


def render_page(pdf_path: Path, page_number: int, out_dir: Path,
                dpi: int = DEFAULT_DPI,
                timeout: int = _RENDER_TIMEOUT) -> Path:
    """Rasterise one PDF page to a JPEG with ``pdftoppm``."""
    binary = shutil.which("pdftoppm")
    if not binary:
        raise PdfOcrError(
            "pdftoppm is not installed, so the scanned page could not be "
            "rendered. Install poppler-utils and call this tool again.")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = out_dir / f"page-{int(page_number):04d}"
    try:
        process = subprocess.run(
            [binary, "-f", str(int(page_number)),
             "-l", str(int(page_number)), "-r", str(int(dpi)), "-jpeg",
             "-jpegopt", "quality=85", "-singlefile",
             str(pdf_path), str(prefix)],
            capture_output=True, timeout=timeout, check=False)
    except subprocess.TimeoutExpired as exc:
        raise PdfOcrError(
            f"pdftoppm timed out rendering page {page_number}") from exc
    except OSError as exc:
        raise PdfOcrError(f"pdftoppm could not start: {exc}") from exc
    image = prefix.with_suffix(".jpg")
    if process.returncode != 0:
        error = process.stderr.decode("utf-8", "replace").strip()[:300]
        raise PdfOcrError(
            f"pdftoppm failed on page {page_number} (exit "
            f"{process.returncode}): {error or 'no error output'}")
    if not image.is_file() or image.stat().st_size == 0:
        raise PdfOcrError(
            f"pdftoppm wrote no image for page {page_number}")
    return image


def _configured_token(user_id: str) -> str:
    """Resolve the HF token exactly as the rest of the platform does."""
    from src.auth_keys import resolve_api_key
    from src.config import config

    return resolve_api_key(user_id, "HF_TOKEN") or config.hf_token


def hf_ocr_page(image_path: Path, page_number: int = 0, *,
                user_id: str = "") -> str:
    """Transcribe one rendered page with the studio's Hugging Face VLM."""
    token = _configured_token(user_id)
    if not token:
        raise PdfOcrUnavailable(
            "no Hugging Face token is configured, so scanned pages cannot be "
            "read; set HF_TOKEN or save it in the key enclave")
    from src.tools.transcription import (  # Digital_Humanities
        OcrError,
        transcribe_document_image,
    )

    try:
        return transcribe_document_image(
            str(image_path), user_id=user_id, api_key=token,
            raise_on_failure=True)
    except OcrError as exc:
        if exc.reason in _ACCOUNT_LEVEL:
            raise PdfOcrUnavailable(str(exc)) from exc
        raise PdfOcrError(f"page {page_number}: {exc}") from exc


def _clean_ocr_text(text: str) -> str:
    return ((text or "").replace("﻿", "")
            .replace("\r\n", "\n").replace("\r", "\n").strip())


def _cache_path(cache_dir: Optional[Path], page_number: int) -> Optional[Path]:
    if cache_dir is None:
        return None
    return Path(cache_dir) / f"page-{int(page_number):04d}.txt"


def _read_cached_page(cache_dir: Optional[Path], page_number: int) -> str:
    path = _cache_path(cache_dir, page_number)
    if path is None or not path.is_file():
        return ""
    try:
        return _clean_ocr_text(path.read_text(encoding="utf-8"))
    except OSError:
        return ""


def _write_cached_page(cache_dir: Optional[Path], page_number: int,
                       text: str) -> None:
    path = _cache_path(cache_dir, page_number)
    if path is None:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".part")
        partial.write_text(text, encoding="utf-8")
        partial.replace(path)
    except OSError:
        # The text is already in memory and will be written to document.txt;
        # a failed cache write must not discard a successful OCR call.
        pass


def _notify_page(on_page: Optional[Callable[[int, str], None]],
                 page_number: int, phase: str) -> None:
    """Report a page phase to an observer, never letting it break OCR."""
    if on_page is None:
        return
    try:
        on_page(int(page_number), str(phase))
    except Exception:  # instrumentation must not abort the transcription
        pass


def fill_scanned_pages(
        pdf_path: Path,
        pages: Sequence[str],
        *,
        user_id: str = "",
        min_chars: int = DEFAULT_MIN_CHARS,
        max_pages: int = DEFAULT_MAX_PAGES,
        dpi: int = DEFAULT_DPI,
        ocr_page: Optional[Callable[[Path, int], str]] = None,
        cache_dir: Optional[Path] = None,
        on_page: Optional[Callable[[int, str], None]] = None
        ) -> PageOcrResult:
    """OCR the low-text pages, up to ``max_pages``, and merge them back.

    ``ocr_page`` is a seam: production passes ``None`` (the Hugging Face VLM
    callable), tests pass a callable that speaks to a local HTTP server. The
    merged page list keeps every page's text-layer text when OCR fails.

    ``on_page(page_number, phase)`` reports ``cached``, ``start``, ``done``
    and ``error`` so the agent's telemetry cell can show which scanned page is
    being transcribed while the tool is still running.
    """
    merged_pages = list(pages)
    flagged = pages_needing_ocr(pages, min_chars)
    if not flagged:
        return PageOcrResult(merged_pages)

    limit = max(0, int(max_pages))
    processed = flagged[:limit]
    skipped = list(flagged[limit:])
    warnings: List[str] = []
    if len(flagged) > limit:
        warnings.append(
            f"OCR was capped at {limit} page(s); "
            f"{len(flagged) - limit} scanned page(s) were not read (first "
            f"skipped: {skipped[0]}). Call again with a higher ocr_max_pages "
            "to continue; pages already read are cached.")

    if not processed:
        return PageOcrResult(merged_pages, (), tuple(skipped), tuple(warnings))

    runner: Optional[Callable[[Path, int], str]] = ocr_page
    renderer_available: Optional[bool] = None

    ocr_pages: List[int] = []
    with tempfile.TemporaryDirectory(prefix="parliament-ocr-") as tmp:
        for position, page_number in enumerate(processed):
            # A cached page is usable even when no HF token is configured:
            # the expensive transcription already happened on an earlier
            # call, and refusing it here would make a resumed run re-read
            # pages it already owns.
            cached = _read_cached_page(cache_dir, page_number)
            if cached:
                _notify_page(on_page, page_number, "cached")
                merged_pages[page_number - 1] = cached
                ocr_pages.append(page_number)
                continue

            if runner is None:
                if not _configured_token(user_id):
                    warnings.append(
                        f"{len(processed) - position} page(s) have no text "
                        "layer, but OCR needs a Hugging Face token. Set "
                        "HF_TOKEN or save it in the key enclave, then call "
                        "this tool again.")
                    skipped.extend(processed[position:])
                    break
                runner = (
                    lambda image, page: hf_ocr_page(
                        image, page, user_id=user_id))
            if renderer_available is None:
                renderer_available = bool(shutil.which("pdftoppm"))
            if not renderer_available:
                warnings.append(
                    "pdftoppm is not installed, so scanned pages could not "
                    "be rendered for OCR. Install poppler-utils and call "
                    "this tool again.")
                skipped.extend(processed[position:])
                break

            _notify_page(on_page, page_number, "start")
            try:
                image = render_page(pdf_path, page_number, Path(tmp), dpi)
                text = _clean_ocr_text(runner(image, page_number))
            except PdfOcrUnavailable as exc:
                _notify_page(on_page, page_number, "error")
                warnings.append(f"OCR stopped at page {page_number}: {exc}")
                skipped.extend(processed[position:])
                break
            except PdfOcrError as exc:
                _notify_page(on_page, page_number, "error")
                warnings.append(str(exc) if str(exc).startswith("page ")
                                else f"page {page_number}: {exc}")
                skipped.append(page_number)
                continue
            except Exception as exc:  # OCR transport or model failure
                _notify_page(on_page, page_number, "error")
                warnings.append(
                    f"page {page_number}: OCR failed: {exc}")
                skipped.append(page_number)
                continue
            if not text:
                _notify_page(on_page, page_number, "error")
                warnings.append(f"page {page_number}: OCR returned no text")
                skipped.append(page_number)
                continue
            merged_pages[page_number - 1] = text
            ocr_pages.append(page_number)
            _write_cached_page(cache_dir, page_number, text)
            _notify_page(on_page, page_number, "done")

    return PageOcrResult(
        merged_pages,
        tuple(ocr_pages),
        tuple(sorted(set(skipped))),
        tuple(warnings),
    )
