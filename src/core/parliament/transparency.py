"""Client for the Hellenic Parliament Parliamentary Transparency Open Data API.

The API is documented at ``https://diafaneia.hellenicparliament.gr/OpenData``.
Every call goes to ``/api.ashx`` and is selected with the mandatory ``q``
parameter. The only search endpoint in this version is ``q=documents``:

    /api.ashx?q=documents&pageNo=1&pageSize=10
        &freetext=...&ada=...&protocolnumber=...
        &datefrom=dd/MM/yyyy&dateto=dd/MM/yyyy&type=<guid>

Attachments are served by ``/api.ashx?q=fetch-file&id=<document id>`` and the
metadata carries the expected SHA-256, which :mod:`.documents` verifies before
keeping the file.

Failure policy
--------------
This is a live public source, so the client never turns a transport failure
into an empty result set. Timeouts, 429/5xx and malformed bodies raise
:class:`ParliamentAPIError`; invalid dates and unknown document types raise
``ValueError`` before a request is made. The date validation matters: the API
silently *ignores* a malformed ``datefrom`` and returns the whole 22k-record
database, which would look like a successful search.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
import unicodedata
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional
from urllib.parse import unquote, urljoin, urlparse

import requests

from .wayback import WaybackError, WaybackResolver, WaybackSnapshot

BASE_URL = "https://diafaneia.hellenicparliament.gr"
API_PATH = "/api.ashx"
SOURCE = "Hellenic Parliament — Parliamentary Transparency Open Data API"
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0.0.0 Safari/537.36"
)

#: Any subdomain of the parliament's domain is acceptable for document
#: downloads; nothing else is. The default covers both the transparency host
#: and ``www.hellenicparliament.gr``, where plenary transcripts live.
DEFAULT_ALLOWED_HOSTS = ("hellenicparliament.gr",)

#: Plenary transcript PDFs routinely run to tens of megabytes; the 2015
#: session of 14 August alone is 43 MB. The old 25 MB cap silently excluded
#: them. The cap still exists so a hostile or misconfigured server cannot fill
#: the disk, but it is high enough for every real transcript seen so far.
MAX_DOWNLOAD_BYTES = 100 * 1024 * 1024

_RETRY_STATUS = {429, 500, 502, 503, 504}
_GUID_RE = re.compile(
    r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-"
    r"[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
)
_DOTNET_DATE_RE = re.compile(r"^/Date\((-?\d+)([+-]\d{4})?\)/$")
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_API_DATE_RE = re.compile(r"^\d{2}/\d{2}/\d{4}$")


class ParliamentAPIError(RuntimeError):
    """A transport or protocol failure in the Open Data API."""

    def __init__(self, message: str, *, status: Optional[int] = None,
                 url: str = "") -> None:
        super().__init__(message)
        self.status = status
        self.url = url


@dataclass(frozen=True)
class FetchedFile:
    """Bytes downloaded from an allowed parliament host."""

    content: bytes
    url: str
    filename: str
    content_type: str

    @property
    def size(self) -> int:
        return len(self.content)


@dataclass(frozen=True)
class DownloadedFile:
    """A document streamed to disk, with the digest computed as it arrived."""

    path: Path
    url: str
    filename: str
    content_type: str
    size: int
    sha256: str
    wayback: bool = False
    original_url: str = ""


# ---------------------------------------------------------------------------
# Dates, accents and GUIDs
# ---------------------------------------------------------------------------

def format_api_date(value: str) -> str:
    """Normalize ``YYYY-MM-DD`` or ``DD/MM/YYYY`` to the API's ``DD/MM/YYYY``.

    Raises ``ValueError`` for anything else, because the API treats invalid
    dates as "no filter" and would return the entire database.
    """
    text = (value or "").strip()
    if not text:
        return ""
    for fmt in ("%Y-%m-%d", "%d/%m/%Y"):
        try:
            return datetime.strptime(text, fmt).strftime("%d/%m/%Y")
        except ValueError:
            continue
    raise ValueError(
        f"invalid date {value!r}; use YYYY-MM-DD or DD/MM/YYYY")


def normalize_date_range(date_from: str = "",
                         date_to: str = "") -> tuple[str, str]:
    """Validate and normalize an optional date window."""
    start = format_api_date(date_from)
    end = format_api_date(date_to)
    if start and end:
        if datetime.strptime(start, "%d/%m/%Y") > datetime.strptime(
                end, "%d/%m/%Y"):
            raise ValueError(
                f"date_from {date_from!r} is after date_to {date_to!r}")
    return start, end


def parse_api_date(value: Any) -> str:
    """Convert the API's ``/Date(ms+offset)/`` value to ``YYYY-MM-DD``.

    The embedded offset is the publication's local offset; using it (rather
    than UTC) keeps a late-evening publication on its actual Greek date.
    """
    if not value:
        return ""
    text = str(value).strip()
    match = _DOTNET_DATE_RE.match(text)
    if not match:
        return text[:10] if _ISO_DATE_RE.match(text[:10]) else ""
    milliseconds = int(match.group(1))
    offset = match.group(2) or "+0000"
    sign = 1 if offset[0] == "+" else -1
    delta = timedelta(hours=int(offset[1:3]),
                      minutes=int(offset[3:5])) * sign
    local = datetime.fromtimestamp(milliseconds / 1000.0,
                                   tz=timezone(delta))
    return local.date().isoformat()


def normalize_for_match(value: Any) -> str:
    """Case- and accent-insensitive Greek/Latin comparison key.

    ``Έκθεση`` and ``εκθεση`` must match the same document type, and the
    final-sigma spelling difference (``ς`` / ``σ``) must not split a title.
    """
    text = unicodedata.normalize("NFD", str(value or ""))
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.casefold().replace("ς", "σ")
    return re.sub(r"\s+", " ", text).strip()


def _host_allowed(host: str, allowed_hosts: Iterable[str]) -> bool:
    host = (host or "").lower().rstrip(".")
    for entry in allowed_hosts:
        entry = (entry or "").lower().strip().lstrip(".")
        if not entry:
            continue
        if host == entry or host.endswith("." + entry):
            return True
    return False


def _retry_delay(response: requests.Response, attempt: int) -> float:
    raw = (response.headers.get("Retry-After") or "").strip()
    if raw.isdigit():
        return min(float(raw), 5.0)
    return min(1.0 * (attempt + 1), 5.0)


def _notify_progress(on_progress: Optional[Callable[[int, Optional[int]],
                                                    None]],
                     done: int, total: Optional[int]) -> None:
    """Report downloaded bytes; a broken observer never breaks the download."""
    if on_progress is None:
        return
    try:
        on_progress(int(done), total)
    except Exception:  # instrumentation must not abort the transfer
        pass


def _filename_from_disposition(header: str) -> str:
    if not header:
        return ""
    match = re.search(r"filename\*=UTF-8''([^;]+)", header, re.IGNORECASE)
    if match:
        return unquote(match.group(1).strip())
    match = re.search(r'filename="?([^";]+)"?', header, re.IGNORECASE)
    if not match:
        return ""
    value = match.group(1).strip()
    # requests decodes headers as latin-1; recover a UTF-8 filename when the
    # server sent one without RFC 5987 encoding.
    try:
        return value.encode("latin-1").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return value


def _filename_from_url(url: str) -> str:
    name = unquote(urlparse(url).path.rsplit("/", 1)[-1])
    return name or "document"


class TransparencyClient:
    """Thin, retrying client for the parliament transparency API."""

    def __init__(self, base_url: str = BASE_URL, *, timeout: float = 30.0,
                 session: Optional[requests.Session] = None,
                 allowed_hosts: Optional[Iterable[str]] = None,
                 max_download_bytes: int = MAX_DOWNLOAD_BYTES,
                 wayback_resolver: Optional[WaybackResolver] = None) -> None:
        self.base_url = (base_url or BASE_URL).rstrip("/")
        self.api_url = f"{self.base_url}{API_PATH}"
        self.timeout = timeout
        self.session = session or requests.Session()
        self.session.headers.update({
            "User-Agent": USER_AGENT,
            "Accept": "application/json",
            "Accept-Language": "el-GR,el;q=0.9,en;q=0.8",
        })
        self.allowed_hosts = tuple(
            allowed_hosts if allowed_hosts is not None
            else DEFAULT_ALLOWED_HOSTS)
        self.max_download_bytes = max(1, int(max_download_bytes))
        self.wayback = wayback_resolver
        self._types_cache: Optional[List[Dict[str, Any]]] = None

    # -- transport ---------------------------------------------------------

    def _request(self, params: Mapping[str, Any], *,
                 timeout: Optional[float] = None,
                 stream: bool = False,
                 headers: Optional[Mapping[str, str]] = None
                 ) -> requests.Response:
        clean = {key: value for key, value in params.items()
                 if value not in (None, "")}
        for attempt in range(3):
            try:
                response = self.session.get(
                    self.api_url, params=clean,
                    timeout=timeout or self.timeout,
                    stream=stream, headers=dict(headers or {}))
            except requests.RequestException as exc:
                if attempt < 2:
                    time.sleep(1.0 * (attempt + 1))
                    continue
                raise ParliamentAPIError(
                    "could not reach the Hellenic Parliament Open Data API "
                    f"({self.api_url}): {exc}") from exc
            if response.status_code in _RETRY_STATUS and attempt < 2:
                delay = _retry_delay(response, attempt)
                response.close()
                time.sleep(delay)
                continue
            if response.status_code >= 400:
                snippet = response.text[:240].strip().replace("\n", " ")
                status = response.status_code
                url = response.url
                response.close()
                raise ParliamentAPIError(
                    "the Hellenic Parliament Open Data API returned HTTP "
                    f"{status}: {snippet}", status=status, url=url)
            return response
        raise ParliamentAPIError(
            "the Hellenic Parliament Open Data API did not return a response")

    def _json(self, params: Mapping[str, Any]) -> Any:
        response = self._request(params)
        try:
            try:
                return response.json()
            except ValueError as exc:
                raise ParliamentAPIError(
                    "the Hellenic Parliament Open Data API returned non-JSON "
                    f"content ({response.headers.get('Content-Type', '?')}) "
                    f"for q={params.get('q')!r}: "
                    f"{response.text[:200]}") from exc
        finally:
            response.close()

    # -- reference data ----------------------------------------------------

    def document_types(self) -> List[Dict[str, Any]]:
        """Return the two-level document taxonomy (113 real types)."""
        if self._types_cache is None:
            data = self._json({"q": "document-types"})
            if not isinstance(data, list):
                raise ParliamentAPIError(
                    "the document-types endpoint returned an unexpected "
                    f"{type(data).__name__}, not a list")
            self._types_cache = data
        return self._types_cache

    def resolve_document_type(self, value: str) -> str:
        """Turn a GUID or a title (or title fragment) into a type GUID.

        An ambiguous fragment is an error with the candidate titles and IDs,
        never an arbitrary first match: the model can retry with an exact
        title or GUID without silently narrowing the search to the wrong type.
        """
        text = (value or "").strip()
        if not text:
            return ""
        if _GUID_RE.match(text):
            return text
        target = normalize_for_match(text)
        types = self.document_types()
        exact = [item for item in types
                 if normalize_for_match(item.get("Title", "")) == target]
        if len(exact) == 1:
            return str(exact[0]["ID"])
        matches = [item for item in types
                   if target in normalize_for_match(item.get("Title", ""))]
        if len(matches) == 1:
            return str(matches[0]["ID"])
        if not matches:
            raise ValueError(
                f"unknown document type {value!r}. Omit document_type, or use "
                "a title fragment from parliament_search_documents.")
        choices = "; ".join(
            f"{str(item.get('Title', ''))[:90]} [{item.get('ID')}]"
            for item in matches[:5])
        raise ValueError(
            f"document type {value!r} is ambiguous ({len(matches)} matches); "
            f"use a GUID or a more specific title: {choices}")

    # -- document search ---------------------------------------------------

    def search_documents(self, *, query: str = "", ada: str = "",
                         protocol_number: str = "", date_from: str = "",
                         date_to: str = "", document_type: str = "",
                         page: int = 1,
                         page_size: int = 10) -> Dict[str, Any]:
        """Search published decisions/acts; returns the API's paged envelope."""
        api_from, api_to = normalize_date_range(date_from, date_to)
        type_id = self.resolve_document_type(document_type) if document_type else ""
        params: Dict[str, Any] = {
            "q": "documents",
            "pageNo": max(1, int(page)),
            "pageSize": max(1, min(int(page_size), 100)),
        }
        if (query or "").strip():
            params["freetext"] = query.strip()
        if (ada or "").strip():
            params["ada"] = ada.strip()
        if (protocol_number or "").strip():
            params["protocolnumber"] = protocol_number.strip()
        if api_from:
            params["datefrom"] = api_from
        if api_to:
            params["dateto"] = api_to
        if type_id:
            params["type"] = type_id
        data = self._json(params)
        if not isinstance(data, dict) or not isinstance(data.get("Data"), list):
            raise ParliamentAPIError(
                "the documents endpoint returned an unexpected response "
                f"shape: {str(data)[:200]}")
        return data

    def document_by_ada(self, ada: str) -> Optional[Dict[str, Any]]:
        """Look up one record by its ADA; ``None`` when it does not exist."""
        wanted = (ada or "").strip()
        if not wanted:
            raise ValueError("ada is required")
        data = self.search_documents(ada=wanted, page_size=10)
        records = data.get("Data") or []
        target = normalize_for_match(wanted)
        for record in records:
            if normalize_for_match(record.get("ADA", "")) == target:
                return record
        # Never fall back to the first row. If the API ignored an
        # unrecognized ADA it would hand back an arbitrary document, and the
        # SHA-256 check would verify the wrong record perfectly.
        return None

    # -- URLs and presentation --------------------------------------------

    def attachment_url(self, record: Mapping[str, Any]) -> str:
        attachment = record.get("Attachment") or {}
        path = str(attachment.get("FilePath") or "").strip()
        if not path:
            return ""
        if path.startswith(("http://", "https://")):
            return path
        return urljoin(self.base_url + "/", path)

    def clean_url(self, record: Mapping[str, Any]) -> str:
        path = str(record.get("CleanUrl") or "").strip()
        return urljoin(self.base_url + "/", path) if path else ""

    def summarize_document(self, record: Mapping[str, Any], *,
                           subject_chars: int = 280) -> Dict[str, Any]:
        """Compact a 40-field API record for the agent's 4 000-char budget."""
        def text(value: Any, limit: int) -> str:
            return str(value or "").strip()[:limit]

        document_type = record.get("DocumentType") or {}
        sector = record.get("Sector") or {}
        signer = record.get("FinalSigner") or {}
        attachment = record.get("Attachment") or {}
        return {
            "id": text(record.get("ID"), 40),
            "ada": text(record.get("ADA"), 40),
            "protocol_number": text(record.get("ProtocolNumber"), 40),
            "subject": text(record.get("Subject"), subject_chars),
            "publish_date": parse_api_date(record.get("PublishDate")),
            "decision_date": parse_api_date(record.get("DecisionDate")),
            "document_type": text(document_type.get("Title"), 120),
            "sector": text(sector.get("Title"), 100),
            "signer": text(signer.get("Fullname"), 80),
            "attachment_filename": text(
                attachment.get("OriginalFileName"), 140),
            "attachment_sha256": text(attachment.get("SHA256"), 64),
            "attachment_url": self.attachment_url(record),
            "clean_url": self.clean_url(record),
            "has_content": bool(record.get("DocumentContent")),
        }

    # -- downloads ---------------------------------------------------------

    def _assert_allowed_url(self, url: str) -> None:
        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https"):
            raise ValueError("only http:// and https:// URLs are supported")
        if parsed.username or parsed.password:
            raise ValueError("credentials in URLs are not allowed")
        host = (parsed.hostname or "").lower().rstrip(".")
        if not host:
            raise ValueError("URL has no host")
        if not _host_allowed(host, self.allowed_hosts):
            raise ValueError(
                f"refusing to download from {host!r}: only Hellenic "
                "Parliament hosts are allowed")

    def fetch_url(self, url: str, *, max_bytes: int = 25 * 1024 * 1024,
                  timeout: Optional[float] = None) -> FetchedFile:
        """Download a parliament-hosted document, following allowed redirects.

        HTML and JSON bodies are refused: they are error pages or bot
        challenges, not transcripts, and should not be saved as a document.
        """
        current = url
        response: Optional[requests.Response] = None
        for _ in range(6):
            self._assert_allowed_url(current)
            try:
                response = self.session.get(
                    current, timeout=timeout or max(self.timeout, 60.0),
                    stream=True, allow_redirects=False,
                    headers={
                        "Accept": (
                            "application/pdf,application/octet-stream,"
                            "application/vnd.openxmlformats-officedocument."
                            "wordprocessingml.document,text/plain,*/*"),
                    })
            except requests.RequestException as exc:
                raise ParliamentAPIError(
                    f"could not download {current}: {exc}") from exc
            if response.is_redirect:
                location = response.headers.get("Location", "")
                response.close()
                if not location:
                    raise ParliamentAPIError(
                        f"redirect from {current} has no Location header")
                current = urljoin(current, location)
                continue
            break
        else:
            raise ParliamentAPIError(f"too many redirects while fetching {url}")

        assert response is not None
        try:
            if response.status_code >= 400:
                snippet = response.text[:200].strip().replace("\n", " ")
                raise ParliamentAPIError(
                    f"HTTP {response.status_code} while downloading "
                    f"{current}: {snippet}",
                    status=response.status_code, url=current)
            content_type = (response.headers.get("Content-Type") or "").split(
                ";")[0].strip().lower()
            if content_type.startswith(("text/html", "application/json")):
                snippet = response.text[:200].strip().replace("\n", " ")
                raise ParliamentAPIError(
                    f"{current} returned {content_type or 'an unknown type'} "
                    f"instead of a document: {snippet}")
            length = (response.headers.get("Content-Length") or "").strip()
            if length.isdigit() and int(length) > max_bytes:
                raise ParliamentAPIError(
                    f"{current} is {int(length)} bytes; the limit is "
                    f"{max_bytes} bytes")
            chunks: List[bytes] = []
            total = 0
            for chunk in response.iter_content(64 * 1024):
                if not chunk:
                    continue
                total += len(chunk)
                if total > max_bytes:
                    raise ParliamentAPIError(
                        f"download of {current} exceeded the "
                        f"{max_bytes}-byte limit")
                chunks.append(chunk)
            content = b"".join(chunks)
            if not content:
                raise ParliamentAPIError(
                    f"{current} returned an empty body")
            filename = (_filename_from_disposition(
                response.headers.get("Content-Disposition", ""))
                or _filename_from_url(current))
            return FetchedFile(content=content, url=current,
                               filename=filename,
                               content_type=content_type)
        finally:
            response.close()

    def fetch_url_to_file(self, url: str, target: Path, *,
                          max_bytes: Optional[int] = None,
                          timeout: Optional[float] = None,
                          allow_wayback: bool = True,
                          on_progress: Optional[Callable[[int, Optional[int]],
                                                         None]] = None
                          ) -> DownloadedFile:
        """Stream a document to ``target``, verifying every redirect.

        The bytes never pass through a Python list: they go straight to a
        ``.part`` sibling and are renamed only after the digest and size checks
        pass. On any failure the partial file is removed. If the live host
        fails and a Wayback resolver was injected, the same checks are applied
        to a raw snapshot of the exact URL.

        ``on_progress(downloaded_bytes, total_bytes)`` is called as chunks
        arrive, with ``total_bytes`` ``None`` when the server sends no
        ``Content-Length``. HTML and JSON bodies (error pages, bot challenges)
        are refused, as they are in :meth:`fetch_url`.
        """
        limit = (self.max_download_bytes if max_bytes is None
                 else max(1, int(max_bytes)))
        effective_timeout = timeout or max(self.timeout, 60.0)

        try:
            return self._download_to_path(
                url, target, max_bytes=limit, timeout=effective_timeout,
                snapshot=None, on_progress=on_progress)
        except ParliamentAPIError as live_error:
            if not allow_wayback or self.wayback is None:
                raise
            resolver = self.wayback
            failure = live_error

        try:
            snapshot = resolver.snapshot_for(url)
        except WaybackError as exc:
            raise ParliamentAPIError(
                f"{failure} The Wayback Machine fallback could not be "
                f"queried: {exc}", url=url) from failure
        if snapshot is None:
            raise ParliamentAPIError(
                f"{failure} No Wayback snapshot of {url} was found in the "
                "CDX index.", url=url) from failure

        try:
            return self._download_to_path(
                snapshot.url, target, max_bytes=limit,
                timeout=effective_timeout, snapshot=snapshot,
                on_progress=on_progress)
        except (ParliamentAPIError, ValueError) as exc:
            raise ParliamentAPIError(
                f"{failure} The Wayback snapshot {snapshot.url} could not "
                f"be used: {exc}", url=snapshot.url) from failure

    def _open_download(self, url: str, *, timeout: float,
                       snapshot: Optional[WaybackSnapshot]
                       ) -> tuple[requests.Response, str]:
        current = url
        response: Optional[requests.Response] = None
        for _ in range(6):
            if snapshot is None:
                self._assert_allowed_url(current)
            else:
                assert self.wayback is not None
                self.wayback.assert_snapshot(
                    WaybackSnapshot(
                        url=current,
                        original=snapshot.original,
                        timestamp=snapshot.timestamp,
                        mimetype=snapshot.mimetype,
                        length=snapshot.length,
                    ),
                    snapshot.original,
                )
            try:
                response = self.session.get(
                    current, timeout=timeout, stream=True,
                    allow_redirects=False,
                    headers={
                        "Accept": (
                            "application/pdf,application/octet-stream,"
                            "application/vnd.openxmlformats-officedocument."
                            "wordprocessingml.document,text/plain,*/*"),
                    })
            except requests.RequestException as exc:
                raise ParliamentAPIError(
                    f"could not download {current}: {exc}") from exc
            if response.is_redirect:
                location = response.headers.get("Location", "")
                response.close()
                if not location:
                    raise ParliamentAPIError(
                        f"redirect from {current} has no Location header")
                current = urljoin(current, location)
                continue
            break
        else:
            raise ParliamentAPIError(
                f"too many redirects while fetching {url}")
        assert response is not None
        return response, current

    def _download_to_path(self, url: str, target: Path, *,
                          max_bytes: int, timeout: float,
                          snapshot: Optional[WaybackSnapshot],
                          on_progress: Optional[Callable[[int, Optional[int]],
                                                         None]] = None
                          ) -> DownloadedFile:
        target = Path(target)
        target.parent.mkdir(parents=True, exist_ok=True)
        part = target.with_name(target.name + ".part")
        response: Optional[requests.Response] = None
        try:
            response, current = self._open_download(
                url, timeout=timeout, snapshot=snapshot)
            if response.status_code >= 400:
                snippet = response.text[:200].strip().replace("\n", " ")
                raise ParliamentAPIError(
                    f"HTTP {response.status_code} while downloading "
                    f"{current}: {snippet}",
                    status=response.status_code, url=current)
            content_type = (response.headers.get("Content-Type") or "").split(
                ";")[0].strip().lower()
            if content_type.startswith(("text/html", "application/json")):
                snippet = response.text[:200].strip().replace("\n", " ")
                raise ParliamentAPIError(
                    f"{current} returned {content_type or 'an unknown type'} "
                    f"instead of a document: {snippet}")
            length = (response.headers.get("Content-Length") or "").strip()
            if length.isdigit() and int(length) > max_bytes:
                raise ParliamentAPIError(
                    f"{current} is {int(length)} bytes; the limit is "
                    f"{max_bytes} bytes")

            digest = hashlib.sha256()
            total = 0
            expected_total = int(length) if length.isdigit() else None
            try:
                with part.open("wb") as handle:
                    for chunk in response.iter_content(64 * 1024):
                        if not chunk:
                            continue
                        total += len(chunk)
                        if total > max_bytes:
                            raise ParliamentAPIError(
                                f"download of {current} exceeded the "
                                f"{max_bytes}-byte limit")
                        digest.update(chunk)
                        handle.write(chunk)
                        _notify_progress(on_progress, total, expected_total)
            except requests.RequestException as exc:
                raise ParliamentAPIError(
                    f"download of {current} was interrupted: "
                    f"{exc}") from exc
            if total == 0:
                raise ParliamentAPIError(
                    f"{current} returned an empty body")
            part.replace(target)
            filename = (_filename_from_disposition(
                response.headers.get("Content-Disposition", ""))
                or _filename_from_url(current))
            return DownloadedFile(
                path=target,
                url=current,
                filename=filename,
                content_type=content_type,
                size=total,
                sha256=digest.hexdigest().upper(),
                wayback=snapshot is not None,
                original_url=(snapshot.original if snapshot is not None
                              else current),
            )
        except BaseException:
            part.unlink(missing_ok=True)
            raise
        finally:
            if response is not None:
                response.close()
