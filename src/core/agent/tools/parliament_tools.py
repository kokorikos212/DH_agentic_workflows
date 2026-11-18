"""Agent tools for the Hellenic Parliament's public databases.

Three tools, matching the two real sources:

* ``parliament_search_documents`` — the live Parliamentary Transparency Open
  Data API (decisions, acts, reports; 22k+ records, PDF attachments).
* ``parliament_get_document`` — download an ADA's attachment (or any
  parliament-hosted transcript URL), verify the published SHA-256, save it
  under ``sources/parliament/`` and extract its text.
* ``parliament_search_sessions`` — the plenary session archive search
  (stenographic transcripts and broadcast links), adapted from the operator's
  ``parliament_scraper.py``.

The two-step transcript flow is intentional: ``parliament_search_sessions``
returns links, and ``parliament_get_document(url=...)`` saves and reads the
chosen PDF/DOCX. That keeps a search cheap and gives the operator a chance to
choose the session before a large transcript is downloaded.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import unquote, urlparse
from uuid import uuid4

from pydantic import BaseModel, Field

from ..base_tool import BaseAgentTool
from ...parliament.documents import (
    HashMismatchError,
    safe_slug,
    save_document,
)
from ...parliament.sessions import (
    ParliamentParseError,
    ParliamentUnavailable,
    PlenarySessionClient,
)
from ...parliament.transparency import (
    SOURCE,
    DownloadedFile,
    ParliamentAPIError,
    TransparencyClient,
    normalize_date_range,
)
from ...parliament.wayback import WaybackResolver
from ..telemetry import emit_event

#: The agent loop truncates every tool result at 4 000 characters, silently
#: and mid-string (routers/agent.py). Every tool budgets itself below that.
_MAX_RESULT_CHARS = 3800
_TEXT_WINDOW = 2000


def _project_dir(user: str, project: str) -> Path:
    from src.config import resolve_project_dir  # Digital_Humanities
    if not user or not project:
        raise ValueError("select a workspace (user + project) first")
    return resolve_project_dir(user, project)


def _transparency_client() -> TransparencyClient:
    """Constructed per call so the request session is never shared across
    FastAPI's threadpool workers."""
    return TransparencyClient(wayback_resolver=WaybackResolver())


def _sessions_client() -> PlenarySessionClient:
    return PlenarySessionClient(wayback_resolver=WaybackResolver())


def _json(payload: Dict[str, Any], *, limit: int = _MAX_RESULT_CHARS) -> str:
    """Compact JSON, trimming preview lists until it fits the agent cap."""
    for key in ("documents", "sessions", "matches"):
        while True:
            text = json.dumps(payload, ensure_ascii=False,
                              separators=(",", ":"))
            items = payload.get(key)
            if len(text) <= limit or not isinstance(items, list) or not items:
                break
            items.pop()
            payload["truncated"] = True
            payload["returned"] = len(items)
    text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    if len(text) <= limit:
        return text
    preview = payload.get("text")
    if isinstance(preview, str) and preview:
        overflow = len(text) - limit
        keep = len(preview) - overflow - 80
        if keep < 200:
            payload.pop("text", None)
            payload["text_truncated"] = True
            payload["next_start"] = None
        else:
            payload["text"] = preview[:keep]
            payload["text_truncated"] = True
            if "text_start" in payload:
                payload["next_start"] = int(payload["text_start"]) + keep
        text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return text if len(text) <= limit else text[:limit - 3] + "..."


def _error(message: str) -> str:
    return json.dumps({"ok": False, "error": str(message)},
                      ensure_ascii=False, separators=(",", ":"))


def _document_slug(ada: str, url: str) -> str:
    """A stable directory name: the ADA, or a URL-derived unique stem."""
    if ada.strip():
        return safe_slug(ada.strip())
    collected = url.strip()
    stem = Path(unquote(urlparse(collected).path)).stem or "document"
    digest = hashlib.sha1(collected.encode("utf-8")).hexdigest()[:8]
    return safe_slug(f"{stem}-{digest}")


def _download_path(project_dir: Path, slug: str) -> Path:
    """A private staging path inside the document's own directory.

    Keeping the download beside its destination means the final
    :func:`save_document` move is on the same filesystem, and an interrupted
    run leaves only this dot-file to clean up.
    """
    directory = project_dir / "sources" / "parliament" / safe_slug(slug)
    directory.mkdir(parents=True, exist_ok=True)
    return directory / f".download-{uuid4().hex}.bin"


def _fold_search_text(text: str) -> Tuple[str, List[int]]:
    """Accent/case-insensitive Greek folding with a map back to the original.

    Each folded character remembers the index of the source character it came
    from, so a match on the folded string reports the exact offsets in the
    saved transcript even when accents or final sigma differ.
    """
    folded: List[str] = []
    offsets: List[int] = []
    for index, char in enumerate(text):
        base = unicodedata.normalize("NFD", char)
        base = "".join(part for part in base
                       if not unicodedata.combining(part))
        base = base.casefold().replace("ς", "σ")
        if not base:
            continue
        for part in base:
            folded.append(part)
            offsets.append(index)
    return "".join(folded), offsets


def _read_cached_text(project_dir: Path, slug: str, text_start: int, *,
                      include_text: bool) -> Optional[Dict[str, Any]]:
    """Return a paging reply from an already-saved document, if present.

    The first request downloads and saves; later paging requests reuse the
    extracted text so a multi-megabyte transcript is not fetched again.
    """
    if int(text_start) <= 0:
        return None
    directory = project_dir / "sources" / "parliament" / safe_slug(slug)
    text_path = directory / "document.txt"
    metadata_path = directory / "metadata.json"
    if not text_path.exists() or not metadata_path.exists():
        return None
    try:
        text = text_path.read_text(encoding="utf-8", errors="replace")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    start = max(0, int(text_start))
    window = text[start:start + _TEXT_WINDOW] if include_text else ""
    saved = metadata.get("saved_filename") or ""
    expected = str(metadata.get("expected_sha256") or "")
    payload: Dict[str, Any] = {
        "ok": True,
        "source": SOURCE,
        "document": metadata.get("document") or {},
        "saved": {
            "file": (str(Path("sources") / "parliament" / safe_slug(slug) /
                         saved) if saved else ""),
            "text": str(text_path.relative_to(project_dir)),
            "metadata": str(metadata_path.relative_to(project_dir)),
        },
        "source_url": metadata.get("source_url", ""),
        "bytes": metadata.get("bytes", 0),
        "sha256": metadata.get("sha256", ""),
        "sha256_verified": bool(metadata.get("sha256_verified")) if expected
        else None,
        "filename": saved,
        "slug": safe_slug(slug),
        "wayback": bool(metadata.get("wayback")),
        "retrieved_from": str(metadata.get("retrieved_from") or ""),
        "text_chars": len(text),
        "text_start": start,
        "next_start": (start + len(window)
                       if include_text and start + len(window) < len(text)
                       else None),
        "cached": True,
        "ocr": metadata.get("ocr") or {},
    }
    if include_text:
        payload["text"] = window
    return payload


class ParliamentSearchDocumentsInput(BaseModel):
    query: str = Field(
        default="",
        description="Free-text search in the published documents (Greek or "
                    "English), e.g. 'προϋπολογισμός'.")
    ada: str = Field(
        default="",
        description="Exact ADA (Αριθμός Διαδικτυακής Ανάρτησης), e.g. "
                    "'01-0ΑΙΒ'. Prefer this when the user gives an ADA.")
    protocol_number: str = Field(
        default="",
        description="Exact protocol number (Αριθμός Πρωτοκόλλου).")
    date_from: str = Field(
        default="",
        description="Start of publication window, YYYY-MM-DD or DD/MM/YYYY.")
    date_to: str = Field(
        default="",
        description="End of publication window, YYYY-MM-DD or DD/MM/YYYY.")
    document_type: str = Field(
        default="",
        description="Document type GUID or a title fragment, e.g. "
                    "'Έκθεση Επιστημονικής Υπηρεσίας'. Omit for all types.")
    page: int = Field(default=1, ge=1,
                      description="Page number (1-based).")
    page_size: int = Field(default=8, ge=1, le=20,
                           description="Results per page (1-20).")


class ParliamentSearchDocumentsTool(BaseAgentTool):
    name = "parliament_search_documents"
    description = (
        "Search the Hellenic Parliament's live Parliamentary Transparency "
        "Open Data database (decisions, acts, reports, budgets; not plenary "
        "transcripts). Returns paginated metadata with ADA, subject, dates, "
        "type, signer and the attachment URL. Use it for questions about "
        "published parliament decisions or when the user names an ADA. Then "
        "call parliament_get_document with the ADA or attachment_url to "
        "download and read the document. Dates use YYYY-MM-DD or DD/MM/YYYY.")
    args_schema = ParliamentSearchDocumentsInput

    def run(self, user: str, project: str, query: str = "", ada: str = "",
            protocol_number: str = "", date_from: str = "", date_to: str = "",
            document_type: str = "", page: int = 1, page_size: int = 8) -> str:
        try:
            date_from_api, date_to_api = normalize_date_range(
                date_from, date_to)
            client = _transparency_client()
            data = client.search_documents(
                query=query, ada=ada, protocol_number=protocol_number,
                date_from=date_from_api, date_to=date_to_api,
                document_type=document_type, page=page,
                page_size=page_size)
            documents = [client.summarize_document(record)
                         for record in data.get("Data", [])]
            total = int(data.get("TotalRecords") or 0)
            total_pages = int(data.get("TotalPages") or 0)
            current = int(data.get("PageNo") or page)
            payload: Dict[str, Any] = {
                "ok": True,
                "source": SOURCE,
                "filters": {
                    "query": query.strip(),
                    "ada": ada.strip(),
                    "protocol_number": protocol_number.strip(),
                    "date_from": date_from_api,
                    "date_to": date_to_api,
                    "document_type": document_type.strip(),
                },
                "total_records": total,
                "total_pages": total_pages,
                "page": current,
                "page_size": int(data.get("PageSize") or page_size),
                "returned": len(documents),
                "documents": documents,
                "next_page": (current + 1
                              if total_pages and current < total_pages
                              else None),
            }
            if total == 0:
                payload["message"] = (
                    "No published documents matched these filters.")
            else:
                payload["hint"] = (
                    "Call parliament_get_document with an ada or "
                    "attachment_url to download and extract the document.")
            return _json(payload)
        except (ValueError, ParliamentAPIError) as exc:
            return _error(str(exc))


class ParliamentGetDocumentInput(BaseModel):
    ada: str = Field(
        default="",
        description="ADA of a transparency record, e.g. '01-0ΑΙΒ'. The tool "
                    "looks up its metadata and attachment.")
    url: str = Field(
        default="",
        description="Direct parliament-hosted document URL (PDF/DOCX/TXT), "
                    "e.g. a transcript link returned by "
                    "parliament_search_sessions. Only "
                    "*.hellenicparliament.gr hosts are accepted.")
    include_text: bool = Field(
        default=True,
        description="Include a text window in the reply. The full text is "
                    "always saved under sources/parliament/.")
    text_start: int = Field(
        default=0, ge=0,
        description="Character offset for reading a long transcript in "
                    "windows; use the previous reply's next_start.")
    ocr: bool = Field(
        default=True,
        description="Transcribe scanned/image-only PDF pages with the saved "
                    "Hugging Face token. The text layer is always used first; "
                    "set false to skip OCR and see how many pages lack text.")
    ocr_max_pages: int = Field(
        default=40, ge=1, le=500,
        description="Maximum scanned pages to OCR in one call (1-500). Pages "
                    "already transcribed are cached, so a later call with a "
                    "higher value resumes where this one stopped.")


class ParliamentGetDocumentTool(BaseAgentTool):
    name = "parliament_get_document"
    description = (
        "Download a Hellenic Parliament document (an ADA's attachment or a "
        "plenary transcript URL), verify the API's SHA-256 when available, "
        "save the original and extracted text under sources/parliament/, "
        "and return a text window plus next_start for paging. Use "
        "parliament_search_documents to find an ADA, or "
        "parliament_search_sessions to get a transcript URL. Only "
        "*.hellenicparliament.gr URLs are accepted.")
    args_schema = ParliamentGetDocumentInput

    def run(self, user: str, project: str, ada: str = "", url: str = "",
            include_text: bool = True, text_start: int = 0,
            ocr: bool = True, ocr_max_pages: int = 40) -> str:
        if not ada.strip() and not url.strip():
            return _error("provide an ada or a parliament document url")
        slug = _document_slug(ada, url)
        temp_path: Optional[Path] = None
        try:
            project_dir = _project_dir(user, project)
            cached = _read_cached_text(project_dir, slug, text_start,
                                       include_text=include_text)
            if cached is not None:
                emit_event("metric", "Cached document", {
                    "slug": slug,
                    "text_chars": int(cached.get("text_chars") or 0),
                    "text_start": max(0, int(text_start)),
                })
                return _json(cached)

            emit_event("metric", "Document request", {
                "ada": ada.strip(),
                "url": url.strip(),
                "slug": slug,
                "ocr": bool(ocr),
                "ocr_max_pages": int(ocr_max_pages),
            })

            client = _transparency_client()
            source_url = url.strip()
            expected_sha = ""
            filename = ""
            content_type = ""
            content: Optional[bytes] = None
            document_summary: Dict[str, Any] = {}
            wayback_used = False
            retrieved_from = ""

            # Byte progress is throttled to every 10% or 8 MB so a 43 MB
            # transcript contributes about ten timeline rows, not 700.
            progress_state = {"bytes": 0, "percent": 0}

            def report_progress(done: int, total: Optional[int]) -> None:
                percent = int(round(done * 100 / total)) if total else None
                complete = bool(total) and done >= int(total)
                if not complete:
                    next_percent = (percent is not None
                                    and percent - progress_state["percent"] >= 10)
                    next_bytes = (done - progress_state["bytes"]
                                  >= 8 * 1024 * 1024)
                    if not next_percent and not next_bytes:
                        return
                progress_state["bytes"] = done
                if percent is not None:
                    progress_state["percent"] = percent
                emit_event("metric", "Downloading attachment", {
                    "bytes": done,
                    "total_bytes": total,
                    "percent": percent,
                })

            def report_page(page_number: int, phase: str) -> None:
                kinds = {"start": "thought", "done": "metric",
                         "cached": "metric", "error": "warning"}
                labels = {"start": "OCR page", "done": "OCR page transcribed",
                          "cached": "OCR page from cache",
                          "error": "OCR page failed"}
                emit_event(kinds.get(phase, "metric"),
                           labels.get(phase, "OCR page"), {
                               "page": page_number,
                               "phase": phase,
                           })

            if ada.strip():
                record = client.document_by_ada(ada) or {}
                if not record:
                    return _error(
                        f"no transparency record found for ADA {ada!r}. "
                        "Search with parliament_search_documents first.")
                document_summary = client.summarize_document(record)
                attachment = record.get("Attachment") or {}
                expected_sha = str(attachment.get("SHA256") or "")
                filename = str(attachment.get("OriginalFileName") or "")
                source_url = client.attachment_url(record)
                if source_url:
                    temp_path = _download_path(project_dir, slug)
                    fetched: DownloadedFile = client.fetch_url_to_file(
                        source_url, temp_path, on_progress=report_progress)
                    emit_event("metric", "Downloaded attachment", {
                        "bytes": fetched.size,
                        "sha256": fetched.sha256,
                        "wayback": bool(fetched.wayback),
                    })
                    content_type = fetched.content_type
                    wayback_used = fetched.wayback
                    retrieved_from = fetched.url if fetched.wayback else ""
                    source_url = fetched.original_url or fetched.url
                    filename = filename or fetched.filename
                else:
                    document_content = str(record.get("DocumentContent") or "")
                    if not document_content.strip():
                        return _error(
                            "this record has no attachment and no document "
                            "content; nothing to download.")
                    content = document_content.encode("utf-8")
                    if document_content.lstrip().startswith("<"):
                        content_type = "text/html"
                        filename = f"{ada.strip()}.html"
                    else:
                        content_type = "text/plain"
                        filename = f"{ada.strip()}.txt"
                    source_url = client.clean_url(record) or source_url
            else:
                temp_path = _download_path(project_dir, slug)
                fetched = client.fetch_url_to_file(
                    url.strip(), temp_path, on_progress=report_progress)
                emit_event("metric", "Downloaded attachment", {
                    "bytes": fetched.size,
                    "sha256": fetched.sha256,
                    "wayback": bool(fetched.wayback),
                })
                content_type = fetched.content_type
                wayback_used = fetched.wayback
                retrieved_from = fetched.url if fetched.wayback else ""
                source_url = fetched.original_url or fetched.url
                filename = fetched.filename
                document_summary = {
                    "ada": "",
                    "subject": "",
                    "attachment_filename": filename,
                    "attachment_url": source_url,
                }

            if content is None and temp_path is None:
                return _error("no document bytes were retrieved")
            saved = save_document(
                project_dir, slug=slug, filename=filename, content=content,
                source_path=temp_path, source_url=source_url,
                expected_sha256=expected_sha, content_type=content_type,
                user_id=user, ocr=ocr, ocr_max_pages=ocr_max_pages,
                on_event=emit_event, on_page=report_page,
                metadata={
                    "document": document_summary,
                    "wayback": wayback_used,
                    "retrieved_from": retrieved_from,
                })
            # save_document moved (or copied) the staged file into place.
            temp_path = None

            text = saved.text
            emit_event("metric", "Document saved", {
                "file": str(saved.file_path.relative_to(project_dir)),
                "bytes": saved.size,
                "sha256": saved.sha256,
                "text_chars": len(text),
                "ocr_pages": list(saved.ocr.get("pages") or []),
                "warning": saved.warning[:500],
            })
            window = ""
            next_start: Optional[int] = None
            if include_text and text:
                start = max(0, int(text_start))
                window = text[start:start + _TEXT_WINDOW]
                if start + len(window) < len(text):
                    next_start = start + len(window)
            payload: Dict[str, Any] = {
                "ok": True,
                "source": SOURCE,
                "document": document_summary,
                "saved": {
                    "file": str(saved.file_path.relative_to(project_dir)),
                    "text": (str(saved.text_path.relative_to(project_dir))
                             if saved.text_path else ""),
                    "metadata": str(saved.metadata_path.relative_to(project_dir)),
                },
                "source_url": source_url,
                "bytes": saved.size,
                "sha256": saved.sha256,
                "sha256_verified": (bool(expected_sha)
                                    if expected_sha else None),
                "filename": saved.filename,
                "slug": slug,
                "wayback": wayback_used,
                "retrieved_from": retrieved_from,
                "text_chars": len(text),
                "text_start": max(0, int(text_start)),
                "next_start": next_start,
                "ocr": saved.ocr,
            }
            if include_text:
                payload["text"] = window
            if text:
                payload["hint"] = (
                    "Call parliament_search_transcript with this slug to "
                    "find a Greek term in the saved text without downloading "
                    "it again.")
            if saved.warning:
                payload["warning"] = saved.warning
            if not text and include_text:
                payload["message"] = (
                    "The document was saved but no text could be extracted; "
                    "see warning.")
            return _json(payload)
        except HashMismatchError as exc:
            return _error(str(exc))
        except (ValueError, ParliamentAPIError, OSError) as exc:
            return _error(str(exc))
        finally:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)


class ParliamentSearchSessionsInput(BaseModel):
    date_from: str = Field(
        default="",
        description="Start date, YYYY-MM-DD or DD/MM/YYYY, e.g. "
                    "'15/07/2015'.")
    date_to: str = Field(
        default="",
        description="End date, YYYY-MM-DD or DD/MM/YYYY, e.g. '16/07/2015'.")
    keyword: str = Field(
        default="",
        description="Optional Greek keyword, e.g. 'Επείγουσες ρυθμίσεις' "
                    "or 'Κύρωση του Σχεδίου Σύμβασης'.")
    max_results: int = Field(
        default=8, ge=1, le=20,
        description="Maximum session records (1-20).")
    deep_scrape: bool = Field(
        default=True,
        description="Visit each session detail page to fill missing "
                    "transcript/video links. Set false for a faster search.")


class ParliamentSearchSessionsTool(BaseAgentTool):
    name = "parliament_search_sessions"
    description = (
        "Search the Hellenic Parliament plenary session archive by date "
        "window and optional keyword. Returns session date, title, session "
        "id, detail URL, PDF transcript URL, DOCX/TXT transcript URL, "
        "legacy DOC URL when present, and broadcast video URL. The archive "
        "at www.hellenicparliament.gr is separate from the transparency Open "
        "Data API; when it is down the tool reports the outage instead of "
        "returning an empty list. To read a transcript, pass its pdf_url, "
        "txt_url or doc_url to parliament_get_document.")
    args_schema = ParliamentSearchSessionsInput

    def run(self, user: str, project: str, date_from: str = "",
            date_to: str = "", keyword: str = "", max_results: int = 8,
            deep_scrape: bool = True) -> str:
        try:
            date_from, date_to = normalize_date_range(date_from, date_to)
            client = _sessions_client()
            records = client.search_sessions(
                date_from=date_from, date_to=date_to, keyword=keyword,
                max_results=max_results, deep_scrape=deep_scrape)
            sessions = []
            for record in records:
                metadata = record.metadata or {}
                session = {
                    "session_id": record.session_id,
                    "title": record.session_title[:180],
                    "date": record.session_date,
                    "details_url": record.session_details_url,
                    "pdf_url": record.pdf_transcript_url or "",
                    "txt_url": record.txt_transcript_url or "",
                    "video_url": record.broadcast_video_url or "",
                    "period": str(metadata.get("period", ""))[:90],
                    "series": str(metadata.get("series", ""))[:50],
                    "number": str(metadata.get("session_number", ""))[:50],
                    "wayback": bool(metadata.get("retrieved_from_wayback")),
                }
                if record.doc_transcript_url:
                    session["doc_url"] = record.doc_transcript_url
                sessions.append(session)
            payload: Dict[str, Any] = {
                "ok": True,
                "source": "Hellenic Parliament — Plenary Session Archive",
                "date_from": date_from,
                "date_to": date_to,
                "keyword": keyword.strip(),
                "count": len(sessions),
                "returned": len(sessions),
                "sessions": sessions,
            }
            if sessions:
                payload["hint"] = (
                    "Pass a pdf_url, txt_url or doc_url to "
                    "parliament_get_document to save and extract the "
                    "transcript.")
            else:
                payload["message"] = (
                    "The archive responded, but no session matched this "
                    "date window and keyword.")
            return _json(payload)
        except (ValueError, ParliamentUnavailable, ParliamentParseError) as exc:
            return _error(str(exc))


class ParliamentSearchTranscriptInput(BaseModel):
    slug_or_ada: str = Field(
        description="The slug (or ADA) returned by parliament_get_document, "
                    "e.g. '01-0ΑΙΒ'. The transcript must already be saved.")
    keyword: str = Field(
        description="Greek text to find, accent- and case-insensitive, e.g. "
                    "'ψυχολογων' matches 'ψυχολόγων' and 'ΨΥΧΟΛΟΓΩΝ'.")
    max_matches: int = Field(
        default=5, ge=1, le=20,
        description="Maximum snippets to return (1-20).")
    context_chars: int = Field(
        default=300, ge=50, le=1000,
        description="Characters of context on each side of a match.")


class ParliamentSearchTranscriptTool(BaseAgentTool):
    name = "parliament_search_transcript"
    description = (
        "Search inside a plenary transcript already saved by "
        "parliament_get_document. Matching is Greek accent- and "
        "case-insensitive (final sigma included). Returns each match with its "
        "character offset in the full text, a snippet with surrounding "
        "context, and total_matches; snippets are trimmed to fit the agent's "
        "result budget, with truncated=true when not all max_matches fit. "
        "Call parliament_get_document first if the transcript is not saved.")
    args_schema = ParliamentSearchTranscriptInput

    def run(self, user: str, project: str, slug_or_ada: str, keyword: str,
            max_matches: int = 5, context_chars: int = 300) -> str:
        identifier = (slug_or_ada or "").strip()
        query = (keyword or "").strip()
        if not identifier:
            return _error(
                "provide the slug or ADA returned by parliament_get_document")
        if not query:
            return _error("provide a keyword to search for")

        slug = safe_slug(identifier)
        try:
            project_dir = _project_dir(user, project)
            text_path = (project_dir / "sources" / "parliament" / slug
                         / "document.txt")
            if not text_path.is_file():
                return _error(
                    f"no saved transcript for {identifier!r}; call "
                    "parliament_get_document first to download and extract "
                    "it.")
            text = text_path.read_text(encoding="utf-8", errors="replace")
        except (ValueError, OSError) as exc:
            return _error(str(exc))

        needle, _ = _fold_search_text(query)
        if not needle:
            return _error("the keyword has no searchable characters")
        haystack, offsets = _fold_search_text(text)

        matches: List[Dict[str, Any]] = []
        total = 0
        limit = max(1, int(max_matches))
        context = max(0, int(context_chars))
        for found in re.finditer(re.escape(needle), haystack):
            total += 1
            if len(matches) >= limit:
                continue
            start = offsets[found.start()]
            end = offsets[found.end() - 1] + 1
            while end < len(text) and unicodedata.combining(text[end]):
                end += 1
            context_start = max(0, start - context)
            context_end = min(len(text), end + context)
            matches.append({
                "offset": start,
                "start_char": context_start,
                "end_char": context_end,
                "snippet": text[context_start:context_end],
            })

        payload: Dict[str, Any] = {
            "ok": True,
            "slug": slug,
            "query": query,
            "total_matches": total,
            "returned": len(matches),
            "has_more": total > len(matches),
            "matches": matches,
        }
        if not matches:
            payload["message"] = (
                "No occurrence of the keyword was found in this transcript.")
        return _json(payload)
