"""Plenary session archive client for the Hellenic Parliament.

Adapted from ``src/core/discourse_graph/Experiment/parliament_scraper.py``.
The retrieval logic is the same one that produced the reference notebook's
December 2024 result: a GET to ``/Praktika/Synedriaseis-Olomeleias`` with
``search=on``, a ``DateFrom``/``DateTo`` window, an optional ``Keywords``
filter and descending session-date sort; the result table is parsed with
BeautifulSoup, and a session detail page is inspected when the row itself
does not carry the transcript and video links.

Two changes are deliberate:

* transport failures raise :class:`ParliamentUnavailable` instead of returning
  ``[]``. An outage and a legitimate "no sessions matched" must not look the
  same to the agent.
* a 200 response that is not the archive's results page (a bot challenge, a
  proxy error page, a redesigned layout) raises :class:`ParliamentParseError`
  rather than producing an empty list.
"""

from __future__ import annotations

import hashlib
import logging
import re
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional
from urllib.parse import parse_qs, urlencode, urljoin, urlparse

import requests
from bs4 import BeautifulSoup

from .transparency import format_api_date, normalize_date_range
from .wayback import WaybackError, WaybackResolver

logger = logging.getLogger("talos.core.parliament.sessions")

BASE_URL = "https://www.hellenicparliament.gr"
PLENARY_PATH = "/Praktika/Synedriaseis-Olomeleias"
_RETRY_STATUS = {429, 500, 502, 503, 504}
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0.0.0 Safari/537.36"
)
_DATE_RE = re.compile(r"^\d{2}/\d{2}/\d{4}(?:\s*\([^)]*\))?$")


class ParliamentUnavailable(RuntimeError):
    """The plenary archive could not be reached or returned an HTTP error."""

    def __init__(self, message: str, *, status: Optional[int] = None,
                 url: str = "") -> None:
        super().__init__(message)
        self.status = status
        self.url = url


class ParliamentParseError(RuntimeError):
    """The archive answered, but not with a session-results page."""


@dataclass
class ParliamentSessionRecord:
    """One plenary session and the links discovered for it."""

    session_id: str
    session_title: str
    session_date: str
    session_details_url: str
    pdf_transcript_url: Optional[str] = None
    txt_transcript_url: Optional[str] = None
    docx_transcript_url: Optional[str] = None
    doc_transcript_url: Optional[str] = None
    broadcast_video_url: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SearchSummary:
    """The result-count header of one archive search page."""

    total_reported: Optional[int] = None
    page_no: Optional[int] = None
    pages_reported: Optional[int] = None


@dataclass(frozen=True)
class SessionSearchPage:
    """One parsed archive page plus the pagination summary it carried."""

    records: List[ParliamentSessionRecord]
    total_reported: Optional[int] = None
    pages_reported: Optional[int] = None
    page_no: int = 1
    search_url: str = ""


_FILE_SUFFIX_RE = re.compile(r"\.(pdf|docx|doc|txt|rtf)$", re.IGNORECASE)
_SUMMARY_RE = re.compile(
    r"Βρέθηκαν\s+([\d.,\s]+?)\s+συνεδριάσεις"
    r"(?:\s*\|\s*Σελίδα\s+(\d+)\s+από\s+(\d+))?")
_ROWS_RE = re.compile(
    r"Εγγραφές:\s*(\d+)\s*-\s*(\d+)\s*από\s*([\d.,\s]+)")


def _file_format(url: str) -> str:
    """Return the transcript file suffix of ``url`` (``pdf``, ``docx``, ...)."""
    match = _FILE_SUFFIX_RE.search(urlparse(url).path or "")
    return match.group(1).lower() if match else ""


def _as_int(raw: str) -> Optional[int]:
    digits = re.sub(r"\D", "", raw or "")
    return int(digits) if digits else None


def parse_session_search_summary(
        page: str | BeautifulSoup) -> SearchSummary:
    """Read ``Βρέθηκαν N συνεδριάσεις | Σελίδα P από T`` from a results page.

    Missing numbers are returned as ``None``; the caller decides whether to
    fall back to following the pager links or stop on an empty page.
    """
    soup = (BeautifulSoup(page, "html.parser")
            if isinstance(page, str) else page)
    text = soup.get_text(" ", strip=True)
    match = _SUMMARY_RE.search(text)
    if match:
        return SearchSummary(
            total_reported=_as_int(match.group(1)),
            page_no=int(match.group(2)) if match.group(2) else None,
            pages_reported=int(match.group(3)) if match.group(3) else None,
        )
    rows = _ROWS_RE.search(text)
    if rows:
        return SearchSummary(total_reported=_as_int(rows.group(3)))
    return SearchSummary()


def format_session_date(value: str) -> str:
    """Normalize ISO or Greek dates to ``DD/MM/YYYY``; reject the rest."""
    return format_api_date(value)


def _extract_session_id(details_url: str, fallback_date: str,
                        context: str = "") -> str:
    parsed = urlparse(details_url or "")
    params = parse_qs(parsed.query)
    if "sessionRecord" in params and params["sessionRecord"]:
        return params["sessionRecord"][0]
    cleaned = "".join(filter(str.isalnum, fallback_date or ""))
    digest = hashlib.sha1(
        f"{fallback_date}|{context}".encode("utf-8")).hexdigest()[:10]
    return f"SYN_{cleaned}_{digest}" if cleaned else f"SYN_UNKNOWN_{digest}"


def _looks_like_results_page(soup: BeautifulSoup) -> bool:
    """Tell the archive's results page from an error page or bot challenge."""
    text = soup.get_text(" ", strip=True)
    if "Βρέθηκαν" in text or "Συνεδριάσεις Ολομέλειας" in text:
        return True
    for name in ("DateFrom", "txtDateFrom", "Keywords", "txtKeywords"):
        if soup.find("input", attrs={"name": name}) is not None:
            return True
    return False


def parse_session_search_page(
    page: str | BeautifulSoup, *, max_results: int = 10,
    base_url: str = BASE_URL, deep_scrape: bool = False,
    fetch_detail: Optional[Callable[[str], Optional[str]]] = None,
) -> List[ParliamentSessionRecord]:
    """Parse a real session-results page into records.

    ``fetch_detail`` is an optional callback used for the deep scrape; the
    pure parser never performs network I/O itself, which keeps the recorded
    snapshot testable.
    """
    soup = (BeautifulSoup(page, "html.parser")
            if isinstance(page, str) else page)
    records: List[ParliamentSessionRecord] = []
    limit = max(1, min(int(max_results), 50))

    for row in soup.find_all("tr"):
        if len(records) >= limit:
            break
        cols = row.find_all("td")
        if not cols:
            continue
        session_date_raw = cols[0].get_text(" ", strip=True)
        if not _DATE_RE.match(session_date_raw):
            continue
        session_date = session_date_raw[:10]
        session_variant = session_date_raw[10:].strip()
        links = row.find_all("a", href=True)
        if not links:
            continue

        details_url = ""
        session_number = ""
        pdf_url: Optional[str] = None
        txt_url: Optional[str] = None
        docx_url: Optional[str] = None
        doc_url: Optional[str] = None
        video_url: Optional[str] = None
        candidates: List[Dict[str, str]] = []
        seen_candidates: set[tuple[str, str]] = set()

        def add_candidate(fmt: str, url: str, label: str,
                          source: str = "row") -> None:
            key = (fmt, url)
            if not url or key in seen_candidates:
                return
            seen_candidates.add(key)
            candidates.append({
                "format": fmt, "url": url,
                "label": label, "source": source,
            })

        for anchor in links:
            href = str(anchor.get("href") or "").strip()
            if not href or href.startswith(("#", "javascript:", "mailto:")):
                continue
            text = anchor.get_text(" ", strip=True)
            lowered = text.lower()
            full_url = urljoin(base_url + "/", href)
            file_format = _file_format(full_url)

            if file_format == "pdf":
                pdf_url = pdf_url or full_url
                add_candidate("pdf", full_url, text)
            elif file_format == "docx":
                docx_url = docx_url or full_url
                txt_url = txt_url or full_url
                add_candidate("docx", full_url, text)
            elif file_format == "txt":
                txt_url = txt_url or full_url
                add_candidate("txt", full_url, text)
            elif file_format == "doc":
                doc_url = doc_url or full_url
                add_candidate("doc", full_url, text)
            elif file_format == "rtf":
                add_candidate("rtf", full_url, text)
            elif "pdf" in lowered:
                pdf_url = pdf_url or full_url
                add_candidate("pdf", full_url, text)
            elif "sessionrecord" in href.lower():
                details_url = full_url
                session_number = text
            elif ("youtube.com" in href or "youtu.be" in href
                  or "webtv" in href.lower() or "video" in lowered):
                video_url = full_url
            elif "αρχείο κειμένου" in lowered:
                txt_url = txt_url or full_url
                add_candidate("text", full_url, text)
            elif ("synedriaseis-olomeleias" in href.lower()
                  and not details_url and text
                  and text.lower() not in ("english", "français", "ελληνικά")):
                details_url = full_url
                session_number = text

        period = cols[1].get_text(" ", strip=True) if len(cols) > 1 else ""
        series = cols[2].get_text(" ", strip=True) if len(cols) > 2 else ""
        number = (cols[3].get_text(" ", strip=True)
                  if len(cols) > 3 else session_number)
        description = (cols[4].get_text(" ", strip=True)
                       if len(cols) > 4 else "")

        if deep_scrape and details_url and fetch_detail and (
                not pdf_url or not video_url or not txt_url):
            detail_html = fetch_detail(details_url)
            if detail_html:
                (pdf_url, txt_url, video_url, docx_url,
                 doc_url) = _merge_detail_links(
                    BeautifulSoup(detail_html, "html.parser"), base_url,
                    pdf_url, txt_url, video_url, docx_url, doc_url,
                    add_candidate)

        title = description if len(description) > 12 else (session_number
                                                          or number)
        if not title:
            title = f"Συνεδρίαση {session_date}"
        if not (details_url or pdf_url or txt_url or docx_url or doc_url
                or video_url):
            continue

        context = "|".join(filter(None, [
            session_date_raw, period, series, number or session_number,
            description, details_url, pdf_url, docx_url, doc_url, txt_url,
        ]))
        records.append(ParliamentSessionRecord(
            session_id=_extract_session_id(
                details_url, session_date, context),
            session_title=title,
            session_date=session_date,
            session_details_url=details_url,
            pdf_transcript_url=pdf_url,
            txt_transcript_url=txt_url,
            docx_transcript_url=docx_url,
            doc_transcript_url=doc_url,
            broadcast_video_url=video_url,
            metadata={
                "period": period,
                "series": series,
                "session_number": number or session_number,
                "description": description,
                "session_date_label": session_date_raw,
                "session_variant": session_variant,
                "transcript_candidates": candidates,
            },
        ))
    return records


def _merge_detail_links(
    soup: BeautifulSoup, base_url: str,
    current_pdf: Optional[str], current_txt: Optional[str],
    current_video: Optional[str],
    current_docx: Optional[str] = None,
    current_doc: Optional[str] = None,
    add_candidate: Optional[Callable[[str, str, str, str], None]] = None,
) -> tuple[Optional[str], Optional[str], Optional[str], Optional[str],
           Optional[str]]:
    """Fill missing transcript/video links from a session detail page."""
    pdf_url, txt_url, video_url = current_pdf, current_txt, current_video
    docx_url, doc_url = current_docx, current_doc
    for anchor in soup.find_all("a", href=True):
        href = str(anchor.get("href") or "").strip()
        if not href or href.startswith(("#", "javascript:", "mailto:")):
            continue
        label = anchor.get_text(" ", strip=True)
        lowered = label.lower()
        full_url = urljoin(base_url + "/", href)
        file_format = _file_format(full_url)
        if file_format == "pdf":
            pdf_url = pdf_url or full_url
            if add_candidate:
                add_candidate("pdf", full_url, label, "detail")
        elif file_format == "docx":
            docx_url = docx_url or full_url
            txt_url = txt_url or full_url
            if add_candidate:
                add_candidate("docx", full_url, label, "detail")
        elif file_format == "txt":
            txt_url = txt_url or full_url
            if add_candidate:
                add_candidate("txt", full_url, label, "detail")
        elif file_format == "doc":
            doc_url = doc_url or full_url
            if add_candidate:
                add_candidate("doc", full_url, label, "detail")
        elif file_format == "rtf":
            if add_candidate:
                add_candidate("rtf", full_url, label, "detail")
        elif "pdf" in lowered:
            pdf_url = pdf_url or full_url
            if add_candidate:
                add_candidate("pdf", full_url, label, "detail")
        elif "αρχείο κειμένου" in lowered:
            txt_url = txt_url or full_url
            if add_candidate:
                add_candidate("text", full_url, label, "detail")
        elif ("youtube.com" in href or "youtu.be" in href
              or "webtv" in href.lower()):
            video_url = video_url or full_url
    if not video_url:
        for iframe in soup.find_all("iframe", src=True):
            src = str(iframe.get("src") or "")
            if "youtube.com" in src or "webtv" in src.lower():
                video_url = src
                break
    return pdf_url, txt_url, video_url, docx_url, doc_url


class PlenarySessionClient:
    """Client for the plenary session search and transcript links."""

    def __init__(self, base_url: str = BASE_URL, *, timeout: float = 25.0,
                 session: Optional[requests.Session] = None,
                 retries: int = 2, retry_delay: float = 1.0,
                 wayback_resolver: Optional[WaybackResolver] = None) -> None:
        self.base_url = (base_url or BASE_URL).rstrip("/")
        self.search_url = f"{self.base_url}{PLENARY_PATH}"
        self.timeout = timeout
        self.session = session or requests.Session()
        self.session.headers.update({
            "User-Agent": USER_AGENT,
            "Accept": ("text/html,application/xhtml+xml,application/xml;"
                       "q=0.9,*/*;q=0.8"),
            "Accept-Language": "el-GR,el;q=0.9,en;q=0.8",
        })
        self.retries = max(0, int(retries))
        self.retry_delay = max(0.0, float(retry_delay))
        self.wayback = wayback_resolver

    def _retry_delay_for(self, response: requests.Response,
                         attempt: int) -> float:
        raw = (response.headers.get("Retry-After") or "").strip()
        if raw.isdigit():
            return min(float(raw), 5.0)
        if self.retry_delay <= 0:
            return 0.0
        return min(self.retry_delay * (attempt + 1), 5.0)

    def _get(self, url: str, *, params: Optional[Dict[str, str]] = None,
             timeout: Optional[float] = None) -> requests.Response:
        """GET with retries for transient transport and 429/5xx failures."""
        for attempt in range(self.retries + 1):
            try:
                response = self.session.get(
                    url, params=params, timeout=timeout or self.timeout)
            except requests.RequestException as exc:
                if attempt < self.retries:
                    time.sleep(self.retry_delay * (attempt + 1))
                    continue
                raise ParliamentUnavailable(
                    "the Hellenic Parliament plenary archive did not respond "
                    f"({url}): {exc}. The site may be temporarily down or "
                    "blocking this network; try again later. The transparency "
                    "Open Data API is a different host and may still work.",
                    url=url) from exc
            if response.status_code in _RETRY_STATUS and attempt < self.retries:
                delay = self._retry_delay_for(response, attempt)
                response.close()
                time.sleep(delay)
                continue
            if response.status_code >= 400:
                status = response.status_code
                response_url = response.url
                response.close()
                raise ParliamentUnavailable(
                    "the Hellenic Parliament plenary archive returned HTTP "
                    f"{status} for {response_url}. The site may be "
                    "temporarily down; try again later.",
                    status=status, url=response_url)
            return response
        raise ParliamentUnavailable(
            "the Hellenic Parliament plenary archive did not return a "
            f"response for {url}.", url=url)

    def _search_from_wayback(self, live_url: str,
                             live_error: ParliamentUnavailable
                             ) -> requests.Response:
        resolver = self.wayback
        assert resolver is not None
        try:
            snapshot = resolver.snapshot_for(live_url)
        except WaybackError as exc:
            raise ParliamentUnavailable(
                f"{live_error} The Wayback Machine fallback could not be "
                f"queried: {exc}", url=live_url) from live_error
        if snapshot is None:
            raise ParliamentUnavailable(
                f"{live_error} No successful Wayback Machine snapshot of the "
                "search page was found.", url=live_url) from live_error
        try:
            resolver.assert_snapshot(snapshot, live_url)
            response = self.session.get(snapshot.url, timeout=self.timeout)
        except (ValueError, requests.RequestException) as exc:
            raise ParliamentUnavailable(
                f"{live_error} The Wayback snapshot {snapshot.url} could not "
                f"be fetched: {exc}", url=snapshot.url) from live_error
        if response.status_code >= 400:
            status = response.status_code
            response.close()
            raise ParliamentUnavailable(
                f"{live_error} The Wayback snapshot {snapshot.url} returned "
                f"HTTP {status}.", status=status,
                url=snapshot.url) from live_error
        soup = BeautifulSoup(response.text, "html.parser")
        if not _looks_like_results_page(soup):
            raise ParliamentUnavailable(
                f"{live_error} The Wayback snapshot {snapshot.url} is not a "
                "session-results page.", url=snapshot.url) from live_error
        return response

    def _fetch_detail(self, url: str) -> Optional[str]:
        try:
            response = self.session.get(url, timeout=self.timeout)
        except requests.RequestException:
            return None
        if response.status_code != 200:
            return None
        return response.text

    def search_sessions_page(
        self, *, date_from: str = "", date_to: str = "",
        keyword: str = "", page: int = 1, max_results: int = 10,
        deep_scrape: bool = True, sort_direction: str = "desc",
    ) -> SessionSearchPage:
        """Search one archive page and return its records plus pagination.

        An outage raises instead of returning ``[]``. ``pageNo`` is sent only
        for page 2 and later so the reference query for page 1 is unchanged.
        """
        api_from, api_to = normalize_date_range(date_from, date_to)
        direction = (sort_direction or "desc").lower()
        if direction not in ("asc", "desc"):
            raise ValueError("sort_direction must be 'asc' or 'desc'")
        page_number = max(1, int(page))
        params: Dict[str, str] = {
            "search": "on",
            "SortBy": "SessionDate",
            "SortDirection": direction,
        }
        if api_from:
            params["DateFrom"] = api_from
        if api_to:
            params["DateTo"] = api_to
        if (keyword or "").strip():
            params["Keywords"] = keyword.strip()
        if page_number > 1:
            params["pageNo"] = str(page_number)

        live_url = f"{self.search_url}?{urlencode(params)}"
        try:
            response = self._get(self.search_url, params=params)
        except ParliamentUnavailable as live_error:
            if self.wayback is None:
                raise
            response = self._search_from_wayback(live_url, live_error)
            used_wayback = True
        else:
            used_wayback = False

        soup = BeautifulSoup(response.text, "html.parser")
        records = parse_session_search_page(
            soup, max_results=max_results, base_url=self.base_url,
            deep_scrape=bool(deep_scrape), fetch_detail=self._fetch_detail)
        if not records and not _looks_like_results_page(soup):
            raise ParliamentParseError(
                "the Hellenic Parliament plenary archive returned HTTP 200 "
                "but not a session-results page (no 'Βρέθηκαν' or search "
                "form found). It may be a bot challenge or a changed layout. "
                "This is not an empty result set; nothing was returned.")
        if used_wayback:
            for record in records:
                record.metadata["retrieved_from_wayback"] = True
        summary = parse_session_search_summary(soup)
        return SessionSearchPage(
            records=records,
            total_reported=summary.total_reported,
            pages_reported=summary.pages_reported,
            page_no=page_number,
            search_url=live_url,
        )

    def search_sessions(self, *, date_from: str = "", date_to: str = "",
                        keyword: str = "", max_results: int = 10,
                        deep_scrape: bool = True
                        ) -> List[ParliamentSessionRecord]:
        """Search the archive; an outage raises instead of returning ``[]``."""
        return self.search_sessions_page(
            date_from=date_from, date_to=date_to, keyword=keyword,
            max_results=max_results, deep_scrape=deep_scrape).records
