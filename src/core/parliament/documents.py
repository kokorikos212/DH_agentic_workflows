"""Disk side of the parliament tools: save, verify and extract documents.

Everything the agent downloads lands under
``<project>/sources/parliament/<slug>/`` with three artifacts:

* the original file (PDF, DOCX or TXT),
* ``document.txt`` when text could be extracted,
* ``metadata.json`` with the provenance URL, SHA-256 and extraction status.

The SHA-256 check is deliberate. The transparency API publishes a digest for
every attachment; a mismatch means the bytes are not the record the metadata
describes, so the file is refused rather than saved and silently trusted.

Text extraction uses the system ``pdftotext`` (poppler-utils) for PDFs and the
OOXML package for ``.docx``. A missing ``pdftotext`` is reported as a warning
with the PDF still saved — the operator can install poppler-utils and re-run
extraction without re-downloading — never as a silent empty success. PDF pages
whose text layer is empty or header-only are routed through :mod:`.pdf_ocr`,
which rasterises them and transcribes them with the saved ``HF_TOKEN``.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import tempfile
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional, Tuple
from xml.etree import ElementTree

from . import pdf_ocr

_MAX_NAME = 180
_MAX_SLUG = 80
_MAX_TEXT_BYTES = 20 * 1024 * 1024
_DOCX_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"

#: ``on_event(kind, label, detail)`` reports extraction milestones to the
#: caller (the parliament tool forwards them to the agent's telemetry cell).
#: ``on_page(page_number, phase)`` reports OCR page phases.
ExtractionEvent = Callable[[str, str, Dict[str, Any]], None]
PageEvent = Callable[[int, str], None]


def _notify_event(on_event: Optional[ExtractionEvent], kind: str,
                  label: str, detail: Dict[str, Any]) -> None:
    """Deliver an extraction event; a broken observer never breaks extraction."""
    if on_event is None:
        return
    try:
        on_event(kind, label, dict(detail))
    except Exception:
        pass


class HashMismatchError(ValueError):
    """The downloaded bytes do not match the API's published SHA-256."""

    def __init__(self, expected: str, actual: str) -> None:
        super().__init__(
            "SHA-256 mismatch: the API metadata expected "
            f"{expected.upper()}, but the downloaded file hashes to "
            f"{actual.upper()}. The file was not saved.")
        self.expected = expected.upper()
        self.actual = actual.upper()


@dataclass
class SavedDocument:
    """A document written into the project sandbox."""

    directory: Path
    file_path: Path
    text_path: Optional[Path]
    metadata_path: Path
    text: str
    warning: str
    sha256: str
    filename: str
    content_type: str
    size: int
    ocr: Dict[str, Any]


@dataclass(frozen=True)
class ExtractedText:
    """The extracted text and the provenance of any OCR fallback."""

    text: str
    warning: str
    ocr_pages: Tuple[int, ...] = ()
    ocr_skipped_pages: Tuple[int, ...] = ()


def safe_filename(name: str, *, default: str = "document") -> str:
    """Strip path components and control characters from a server filename."""
    value = str(name or "").replace("\\", "/").split("/")[-1]
    value = re.sub(r"[\x00-\x1f\x7f]", "", value).strip().strip(". ")
    if not value:
        value = default
    if len(value) > _MAX_NAME:
        suffix = Path(value).suffix
        stem = value[: max(1, _MAX_NAME - len(suffix))]
        value = f"{stem}{suffix}"
    return value or default


def safe_slug(value: str, *, default: str = "document") -> str:
    """A conservative directory name that keeps Greek letters and digits."""
    text = safe_filename(value, default=default)
    text = re.sub(r"[^\w.\-]+", "_", text, flags=re.UNICODE)
    text = text.strip("._-")[:_MAX_SLUG]
    return text or default


def sha256_bytes(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest().upper()


def _sha256_file(path: Path) -> str:
    """Hash a file without reading it into memory.

    Transcript PDFs run to tens of megabytes, so the digest is computed while
    the bytes are already on disk instead of materialising a second copy.
    """
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def extract_text(path: Path, *, user_id: str = "", ocr: bool = True,
                 ocr_max_pages: int = pdf_ocr.DEFAULT_MAX_PAGES,
                 ocr_page: Optional[Callable[[Path, int], str]] = None,
                 ocr_cache_dir: Optional[Path] = None,
                 on_event: Optional[ExtractionEvent] = None,
                 on_page: Optional[PageEvent] = None,
                 pdf_mode: str = "layout") -> Tuple[str, str]:
    """Return ``(text, warning)`` for a saved document.

    A warning is returned (with empty text) for every unsupported or failed
    extraction path; callers must surface it instead of pretending the
    document was read. Scanned PDF pages are sent to OCR unless ``ocr`` is
    false; see :func:`extract_document` for the page provenance.
    """
    result = extract_document(
        path, user_id=user_id, ocr=ocr, ocr_max_pages=ocr_max_pages,
        ocr_page=ocr_page, ocr_cache_dir=ocr_cache_dir,
        on_event=on_event, on_page=on_page, pdf_mode=pdf_mode)
    return result.text, result.warning


def extract_document(path: Path, *, user_id: str = "", ocr: bool = True,
                     ocr_max_pages: int = pdf_ocr.DEFAULT_MAX_PAGES,
                     ocr_page: Optional[Callable[[Path, int], str]] = None,
                     ocr_cache_dir: Optional[Path] = None,
                     on_event: Optional[ExtractionEvent] = None,
                     on_page: Optional[PageEvent] = None,
                     pdf_mode: str = "layout") -> ExtractedText:
    """Extract text from ``path``, OCR-ing low-text PDF pages.

    The OCR fallback is page-level: a PDF whose text layer covers the body
    but whose vote protocols are scanned images still gets those pages read.
    ``pdf_mode="raw"`` asks ``pdftotext`` for reading order instead of page
    layout; official two-column transcripts need it.
    """
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return _extract_pdf(
            path, user_id=user_id, ocr=ocr, ocr_max_pages=ocr_max_pages,
            ocr_page=ocr_page, ocr_cache_dir=ocr_cache_dir,
            on_event=on_event, on_page=on_page, pdf_mode=pdf_mode)
    if suffix == ".docx":
        text, warning = _extract_docx(path)
    elif suffix in (".txt", ".md", ".csv", ".json", ".xml", ".log"):
        text, warning = _extract_plain(path)
    elif suffix in (".html", ".htm"):
        text, warning = _extract_html(path)
    elif suffix == ".doc":
        text, warning = _extract_doc(path)
    else:
        label = suffix or "a file without an extension"
        text, warning = "", (
            f"no text extractor for {label}; the file was saved unchanged")
    return ExtractedText(text, warning)


def _extract_pdf(
        path: Path, *, user_id: str = "", ocr: bool = True,
        ocr_max_pages: int = pdf_ocr.DEFAULT_MAX_PAGES,
        ocr_page: Optional[Callable[[Path, int], str]] = None,
        ocr_cache_dir: Optional[Path] = None,
        on_event: Optional[ExtractionEvent] = None,
        on_page: Optional[PageEvent] = None,
        pdf_mode: str = "layout") -> ExtractedText:
    if pdf_mode not in ("layout", "raw"):
        raise ValueError("pdf_mode must be 'layout' or 'raw'")
    binary = shutil.which("pdftotext")
    if not binary:
        _notify_event(on_event, "warning", "pdftotext unavailable",
                      {"reason": "pdftotext is not installed"})
        return ExtractedText("", (
            "pdftotext is not installed, so the PDF was saved but its "
            "text was not extracted. Install poppler-utils "
            "(pdftotext) and call this tool again."))
    mode_flag = "-raw" if pdf_mode == "raw" else "-layout"
    try:
        process = subprocess.run(
            [binary, mode_flag, "-enc", "UTF-8", str(path), "-"],
            capture_output=True, timeout=120, check=False)
    except subprocess.TimeoutExpired:
        _notify_event(on_event, "warning", "pdftotext timed out", {})
        return ExtractedText(
            "", "pdftotext timed out while extracting this PDF")
    except OSError as exc:
        _notify_event(on_event, "warning", "pdftotext could not start",
                      {"error": str(exc)})
        return ExtractedText("", f"pdftotext could not start: {exc}")
    if process.returncode != 0:
        error = process.stderr.decode("utf-8", "replace").strip()[:300]
        _notify_event(on_event, "warning", "pdftotext failed",
                      {"exit": process.returncode, "error": error})
        return ExtractedText("", (
            f"pdftotext failed (exit {process.returncode}): "
            f"{error or 'no error output'}"))
    raw = process.stdout.decode("utf-8", "replace")
    text = _clean_text(raw)
    pages = pdf_ocr.split_pages(raw)
    flagged = pdf_ocr.pages_needing_ocr(pages)
    _notify_event(on_event, "metric", "pdftotext extracted text",
                  {"pages": len(pages), "chars": len(text),
                   "scanned_pages": flagged})
    if not flagged:
        if not text:
            return ExtractedText("", (
                "the PDF contains no extractable text; it may be a "
                "scanned image and needs OCR"))
        return ExtractedText(text, "")
    _notify_event(on_event, "warning", "Scanned pages detected",
                  {"count": len(flagged), "pages": flagged[:20],
                   "ocr": bool(ocr)})
    if not ocr:
        return ExtractedText(text, (
            f"{len(flagged)} page(s) have no text layer; OCR is disabled. "
            "Call this tool again with ocr=true to transcribe them."),
            (), tuple(flagged))

    result = pdf_ocr.fill_scanned_pages(
        path, pages, user_id=user_id, max_pages=ocr_max_pages,
        ocr_page=ocr_page, cache_dir=ocr_cache_dir, on_page=on_page)
    merged = _clean_text("\n\n".join(
        _clean_text(page) for page in result.pages))
    warning = "; ".join(result.warnings)
    _notify_event(on_event, "metric", "OCR complete",
                  {"pages": list(result.ocr_pages),
                   "skipped_pages": list(result.skipped_pages),
                   "warnings": len(result.warnings)})
    if result.warnings:
        _notify_event(on_event, "warning", "OCR reported warnings",
                      {"warnings": list(result.warnings)})
    return ExtractedText(
        merged or text,
        warning,
        tuple(result.ocr_pages),
        tuple(result.skipped_pages),
    )


def _extract_docx(path: Path) -> Tuple[str, str]:
    try:
        with zipfile.ZipFile(path) as archive:
            xml = archive.read("word/document.xml")
    except (zipfile.BadZipFile, KeyError, OSError) as exc:
        return "", f"could not read the .docx package: {exc}"
    try:
        root = ElementTree.fromstring(xml)
    except ElementTree.ParseError as exc:
        return "", f"could not parse word/document.xml: {exc}"
    paragraphs = []
    for paragraph in root.iter(f"{_DOCX_NS}p"):
        text = "".join(node.text or "" for node in paragraph.iter(
            f"{_DOCX_NS}t"))
        text = re.sub(r"[ \t]+", " ", text).strip()
        if text:
            paragraphs.append(text)
    text = _clean_text("\n".join(paragraphs))
    if not text:
        return "", "the .docx file contains no text"
    return text, ""


def _extract_doc(path: Path) -> Tuple[str, str]:
    """Convert a legacy Word ``.doc`` with LibreOffice, headless.

    The 2015 plenary transcripts are published as OLE ``.doc`` files. There is
    no pure-Python reader in the dependency set, so the converter is used when
    it is installed; a missing converter is a warning, never an empty success.
    Each call gets a private LibreOffice profile so concurrent conversions do
    not fight over the same lock.
    """
    binary = shutil.which("soffice") or shutil.which("libreoffice")
    if not binary:
        return "", ("LibreOffice (soffice) is not installed, so the .doc was "
                    "saved but its text was not extracted. Install "
                    "LibreOffice and call this tool again.")
    try:
        with tempfile.TemporaryDirectory(prefix="parliament-doc-") as tmp:
            profile = Path(tmp) / "profile"
            profile.mkdir()
            process = subprocess.run(
                [binary, f"-env:UserInstallation={profile.as_uri()}",
                 "--headless", "--convert-to",
                 "txt:Text (encoded):UTF8", "--outdir", tmp, str(path)],
                capture_output=True, timeout=180, check=False)
            if process.returncode != 0:
                error = process.stderr.decode("utf-8", "replace").strip()[:300]
                return "", (f"LibreOffice could not convert the .doc (exit "
                            f"{process.returncode}): "
                            f"{error or 'no error output'}")
            output = Path(tmp) / f"{path.stem}.txt"
            if not output.is_file():
                return "", ("LibreOffice reported success but wrote no text "
                            "file for the .doc")
            if output.stat().st_size > _MAX_TEXT_BYTES:
                return "", (f"the converted .doc text is larger than "
                            f"{_MAX_TEXT_BYTES} bytes; it was saved but not "
                            "read")
            text = _clean_text(output.read_text(
                encoding="utf-8", errors="replace"))
    except subprocess.TimeoutExpired:
        return "", "LibreOffice timed out while converting the .doc"
    except OSError as exc:
        return "", f"LibreOffice could not start: {exc}"
    if not text:
        return "", "the .doc file contains no text"
    return text, ""


def _extract_plain(path: Path) -> Tuple[str, str]:
    try:
        if path.stat().st_size > _MAX_TEXT_BYTES:
            return "", (f"the text file is larger than {_MAX_TEXT_BYTES} "
                        "bytes; it was saved but not read")
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        return "", f"could not read {path.name}: {exc}"
    text = _clean_text(text)
    return (text, "") if text else ("", f"{path.name} is empty")


def _extract_html(path: Path) -> Tuple[str, str]:
    try:
        if path.stat().st_size > _MAX_TEXT_BYTES:
            return "", (f"the HTML file is larger than {_MAX_TEXT_BYTES} "
                        "bytes; it was saved but not read")
        html = path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        return "", f"could not read {path.name}: {exc}"
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript", "svg", "iframe", "form",
                     "nav", "footer", "header", "aside", "button"]):
        tag.decompose()
    text = _clean_text(soup.get_text("\n", strip=True))
    return (text, "") if text else ("", f"{path.name} has no readable text")


def _clean_text(text: str) -> str:
    text = (text or "").replace("﻿", "")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\x0c", "\n")
    lines = [line.rstrip() for line in text.split("\n")]
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    return "\n".join(lines).strip()


def save_document(project_dir: Path, *, slug: str, filename: str,
                  source_url: str, content: Optional[bytes] = None,
                  source_path: Optional[Path] = None,
                  expected_sha256: str = "", content_type: str = "",
                  metadata: Optional[Mapping[str, Any]] = None,
                  extract: bool = True, user_id: str = "",
                  ocr: bool = True,
                  ocr_max_pages: int = pdf_ocr.DEFAULT_MAX_PAGES,
                  ocr_page: Optional[Callable[[Path, int], str]] = None,
                  on_event: Optional[ExtractionEvent] = None,
                  on_page: Optional[PageEvent] = None,
                  subdir: str = "",
                  pdf_mode: str = "layout",
                  ) -> SavedDocument:
    """Write a document atomically, verify its digest and extract its text.

    The bytes come either from ``content`` (already in memory) or from
    ``source_path`` (a streaming download already on disk). The source is
    hashed *before* it is moved into the document directory, so a mismatch
    refuses the file instead of saving unverified bytes. Passing neither or
    both is a programming error and is rejected.

    ``user_id`` scopes the OCR key lookup to the active user. OCR sidecars are
    cached under ``ocr/<sha256>/`` so raising ``ocr_max_pages`` later resumes
    instead of re-reading pages already transcribed.
    """
    if (content is None) == (source_path is None):
        raise ValueError("provide exactly one of content or source_path")
    if pdf_mode not in ("layout", "raw"):
        raise ValueError("pdf_mode must be 'layout' or 'raw'")

    project_dir = Path(project_dir).resolve()
    parliament_root = (project_dir / "sources" / "parliament").resolve()
    base = parliament_root
    if subdir:
        raw_subdir = str(subdir).strip()
        if Path(raw_subdir).is_absolute():
            raise ValueError("subdir must be relative to sources/parliament")
        parts = [part for part in re.split(r"[\\/]+", raw_subdir) if part]
        if not parts or any(part in (".", "..") for part in parts):
            raise ValueError("subdir must not contain '.' or '..'")
        base = base.joinpath(*(safe_slug(part) for part in parts))
    directory = (base / safe_slug(slug)).resolve()
    if not directory.is_relative_to(parliament_root):
        raise ValueError("the document directory escapes sources/parliament")
    directory.mkdir(parents=True, exist_ok=True)

    source = Path(source_path).resolve() if source_path is not None else None
    if source is not None and not source.is_file():
        raise OSError(f"the downloaded file does not exist: {source}")

    name = safe_filename(filename)
    if not Path(name).suffix:
        extension = {
            "application/pdf": ".pdf",
            "text/plain": ".txt",
            "application/vnd.openxmlformats-officedocument."
            "wordprocessingml.document": ".docx",
        }.get(content_type)
        if extension:
            name += extension
    file_path = (directory / name).resolve()
    if file_path.parent != directory:
        raise ValueError("the filename escapes the document directory")

    if content is not None:
        actual = sha256_bytes(content)
        size = len(content)
    else:
        actual = _sha256_file(source)
        size = source.stat().st_size
    expected = (expected_sha256 or "").strip().upper()
    if expected and actual != expected:
        raise HashMismatchError(expected, actual)

    if content is not None:
        if not file_path.exists() or _sha256_file(file_path) != actual:
            temporary = file_path.with_suffix(file_path.suffix + ".part")
            temporary.write_bytes(content)
            temporary.replace(file_path)
    elif file_path.exists() and _sha256_file(file_path) == actual:
        source.unlink(missing_ok=True)
    else:
        try:
            source.replace(file_path)
        except OSError:
            # The streaming download may live on another filesystem; copy it
            # next to the destination and rename there, never into place
            # partially.
            temporary = file_path.with_suffix(file_path.suffix + ".part")
            shutil.copyfile(source, temporary)
            temporary.replace(file_path)
            source.unlink(missing_ok=True)

    text = ""
    warning = ""
    text_path: Optional[Path] = None
    ocr_pages: Tuple[int, ...] = ()
    ocr_skipped: Tuple[int, ...] = ()
    if extract:
        extraction = extract_document(
            file_path, user_id=user_id, ocr=ocr,
            ocr_max_pages=ocr_max_pages, ocr_page=ocr_page,
            ocr_cache_dir=directory / "ocr" / actual,
            on_event=on_event, on_page=on_page, pdf_mode=pdf_mode)
        text, warning = extraction.text, extraction.warning
        ocr_pages = extraction.ocr_pages
        ocr_skipped = extraction.ocr_skipped_pages
        if text:
            text_path = (directory / "document.txt").resolve()
            text_path.write_text(text, encoding="utf-8")

    ocr_record: Dict[str, Any] = {
        "enabled": bool(extract and ocr),
        "engine": "hf-vlm" if ocr_pages else "",
        "pages": list(ocr_pages),
        "skipped_pages": list(ocr_skipped),
        "max_pages": int(ocr_max_pages),
    }

    metadata_path = directory / "metadata.json"
    record: Dict[str, Any] = dict(metadata or {})
    record.update({
        "source_url": source_url,
        "original_filename": filename,
        "saved_filename": name,
        "content_type": content_type,
        "sha256": actual,
        "expected_sha256": expected,
        "sha256_verified": bool(expected) and actual == expected,
        "bytes": size,
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "text_extracted": bool(text),
        "text_chars": len(text),
        "warning": warning,
        "ocr": ocr_record,
        "pdf_mode": pdf_mode,
    })
    metadata_path.write_text(
        json.dumps(record, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8")

    return SavedDocument(
        directory=directory,
        file_path=file_path,
        text_path=text_path,
        metadata_path=metadata_path,
        text=text,
        warning=warning,
        sha256=actual,
        filename=name,
        content_type=content_type,
        size=size,
        ocr=ocr_record,
    )
