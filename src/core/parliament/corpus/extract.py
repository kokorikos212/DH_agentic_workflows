"""Byte-signature sniffing and extraction quality scoring.

The archive's URL suffix is not trustworthy: an error page can be served with
``.docx`` in the path, and a legacy ``.doc`` may contain OLE bytes. The store
sniffs the actual bytes, saves the file with the sniffed suffix and only then
asks :mod:`talos_src.core.parliament.documents` to extract it.
"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

from ..documents import extract_document
from .quality import greek_ratio
from .speakers import assemble_header_lines, parse_speaker_header

PRIORITY: Dict[str, int] = {
    "docx": 0,
    "txt": 1,
    "doc": 2,
    "pdf": 3,
    "text": 4,
    "rtf": 9,
}

_OLE_MAGIC = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"
_HTML_PREFIXES = (b"<!doctype", b"<html", b"<?xml")


class UnsupportedDocument(ValueError):
    """The downloaded bytes are HTML, JSON, or otherwise not a transcript."""


def sniff_format(path: Path | str) -> str:
    """Return the real document format of ``path`` from its first bytes."""
    target = Path(path)
    with target.open("rb") as handle:
        head = handle.read(512)
    if not head:
        return "empty"
    lowered = head.lstrip().lower()
    if head.startswith(b"%PDF-"):
        return "pdf"
    if head.startswith(b"PK\x03\x04"):
        try:
            with zipfile.ZipFile(io.BytesIO(target.read_bytes())) as archive:
                if "word/document.xml" in archive.namelist():
                    return "docx"
                return "zip"
        except (OSError, zipfile.BadZipFile):
            return "zip"
    if head.startswith(_OLE_MAGIC):
        return "doc"
    if lowered.startswith(b"{\\rtf"):
        return "rtf"
    if lowered.startswith(_HTML_PREFIXES):
        return "html"
    if lowered.startswith((b"{", b"[")):
        return "json"
    if head.startswith((b"\xff\xfe", b"\xfe\xff")):
        return "txt"
    try:
        sample = head.decode("utf-8")
    except UnicodeDecodeError:
        return "unknown"
    printable = sum(1 for char in sample
                    if char.isprintable() or char in "\r\n\t")
    if sample and printable / len(sample) >= 0.9:
        return "txt"
    return "unknown"


def sniff_is_supported(fmt: str) -> bool:
    return fmt in {"pdf", "docx", "doc", "txt"}


def ordered_candidates(candidates: Iterable[object]) -> List[object]:
    """Deduplicate candidates and sort them DOCX > TXT > DOC > PDF."""
    unique: Dict[Tuple[str, str], object] = {}
    for candidate in candidates:
        fmt = str(getattr(candidate, "format", "text") or "text").lower()
        url = str(getattr(candidate, "url", "") or "")
        if url:
            unique.setdefault((fmt, url), candidate)
    return sorted(
        unique.values(),
        key=lambda item: (
            PRIORITY.get(str(getattr(item, "format", "text")).lower(), 99),
            str(getattr(item, "url", "")),
        ))


def count_headers(text: str) -> int:
    """Count validated speaker headers, assembling split ones first."""
    if not text:
        return 0
    logical = assemble_header_lines(text.splitlines())
    return sum(1 for line in logical if parse_speaker_header(line) is not None)


def score_extraction(text: str, fmt: str) -> Dict[str, object]:
    """Score one candidate extraction and decide whether it is usable."""
    chars = len(text or "")
    headers = count_headers(text or "")
    ratio = greek_ratio(text or "")
    accepted = (
        (chars >= 5_000 and headers >= 3)
        or (chars >= 1_000 and headers >= 5)
    )
    return {
        "format": fmt,
        "chars": chars,
        "headers": headers,
        "greek_ratio": round(ratio, 4),
        "accepted": accepted,
    }


def preview_extract(path: Path, fmt: str, *,
                    pdf_mode: str = "raw") -> Tuple[str, str]:
    """Extract text for candidate scoring without OCR."""
    extraction = extract_document(
        Path(path), ocr=False, pdf_mode=pdf_mode)
    return extraction.text, extraction.warning
