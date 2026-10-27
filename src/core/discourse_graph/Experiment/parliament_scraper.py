"""Hellenic Parliament Session & Transcript Scraper Module.

Designed for automated ingestion pipelines feeding deliberation platforms
(APOPSIS, Onto4JARGs) and multi-agent persona profiling.

Overview
--------
This module talks to the public website of the Hellenic Parliament
(https://www.hellenicparliament.gr) and answers one question:

    "Which plenary sessions happened in this date range, and where can I
    download their transcripts and watch their videos?"

It returns plain Python data (:class:`ParliamentSessionRecord` objects), so it
can be dropped into any pipeline without depending on a database, a web
framework, or a specific storage layout.

What it retrieves
-----------------
For every matching plenary session (Greek: "Συνεδρίαση Ολομέλειας") the
scraper tries to collect:

* ``session_details_url`` -- the session's own page on the Parliament site.
* ``pdf_transcript_url``   -- the stenographic transcript (Πρακτικά) as PDF.
* ``txt_transcript_url``   -- a plain-text / Word version, when published.
* ``broadcast_video_url``  -- YouTube / WebTV recording of the debate.

Availability varies per session: older sessions may only have a PDF, newer
ones may only have a video. Missing values are ``None`` and never cause the
whole search to fail.

How it works (two stages)
-------------------------
1. **Search page** -- :meth:`HellenicParliamentScraper.search_sessions`
   submits the date range to the plenary search form and walks the HTML
   table returned by the server. Links found directly inside each table row
   are recorded.
2. **Session detail page** -- if a row is missing a transcript or video,
   :meth:`HellenicParliamentScraper._deep_scrape_session_page` fetches the
   session's detail page and looks for the missing links there (including
   embedded ``<iframe>`` players).

Typical usage
-------------
::

    from parliament_scraper import HellenicParliamentScraper

    scraper = HellenicParliamentScraper(timeout=30)

    sessions = scraper.search_sessions(
        date_from="11/12/2024",   # DD/MM/YYYY, as the website expects
        date_to="18/12/2024",
        keyword="Προϋπολογισμός",  # optional; Greek works best
        max_results=5,
    )

    for session in sessions:
        print(session.session_id, session.session_date)
        if session.pdf_transcript_url:
            download_transcript(session.pdf_transcript_url)
        if session.broadcast_video_url:
            queue_video_for_transcription(session.broadcast_video_url)

Pipeline integration
--------------------
The module only *discovers* URLs; downloading and processing them is left to
the caller. A common flow is::

    search_sessions()  ->  ParliamentSessionRecord list
                       ->  download PDF/TXT  ->  text extraction
                       ->  speech-to-text on the video (if no transcript)
                       ->  speaker diarisation / persona profiling

Lightweight legislative metadata can be fetched separately with
:meth:`HellenicParliamentScraper.fetch_laws_metadata`.

Error handling
--------------
The scraper is deliberately *soft-failing*: network errors, timeouts and
malformed pages are logged and produce empty or partial results instead of
exceptions. This keeps long batch runs alive when a single request fails.
Callers that need strict behaviour should check for empty results and retry.

Notes
-----
* Dates must be passed as ``DD/MM/YYYY`` strings -- that is the format the
  site's search form uses.
* Greek search keywords work best (e.g. ``"Προϋπολογισμός"``); the site's
  content is in Greek.
* Importing this module calls ``logging.basicConfig``, which also configures
  the root logger of the host application.

Dependencies: ``requests`` (HTTP) and ``beautifulsoup4`` (HTML parsing).
"""

from dataclasses import asdict, dataclass
import json
import logging
from typing import Any, Dict, List, Optional
import urllib.parse
from bs4 import BeautifulSoup
import requests

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)


@dataclass
class ParliamentSessionRecord:
    """A single plenary session discovered on the Parliament website.

    Attributes:
        session_id: Stable identifier for the session. Taken from the
            ``sessionRecord`` query parameter of the detail URL when present
            (a GUID); otherwise a deterministic ``SYN_<date>`` fallback.
        session_title: Human-readable title as shown on the site, e.g.
            ``"Συνεδρίαση Ολομέλειας"``. Falls back to
            ``"Συνεδρίαση <date>"`` when no title could be scraped.
        session_date: Session date exactly as displayed on the site,
            normally ``DD/MM/YYYY``.
        session_details_url: Absolute URL of the session's page on
            hellenicparliament.gr.
        pdf_transcript_url: Absolute URL of the stenographic transcript in
            PDF format, or ``None`` when no PDF was published.
        txt_transcript_url: Absolute URL of a TXT/DOCX transcript variant,
            or ``None``.
        broadcast_video_url: Absolute URL of the debate recording
            (YouTube / WebTV), or ``None``.
        metadata: Free-form slot for extra information added by callers.
            The scraper itself leaves it as ``None``.
    """

    session_id: str
    session_title: str
    session_date: str
    session_details_url: str
    pdf_transcript_url: Optional[str] = None
    txt_transcript_url: Optional[str] = None
    broadcast_video_url: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        """Return the record as a plain dictionary.

        Keys match the dataclass field names, which makes the result directly
        serialisable with ``json.dumps`` or safe to pass across process
        boundaries.

        Returns:
            A new dictionary with one entry per field.
        """
        return asdict(self)


class HellenicParliamentScraper:
    """Client for discovering Hellenic Parliament plenary sessions and media.

    The class wraps a single ``requests.Session`` (so cookies and headers are
    reused between calls) and exposes two public operations:

    * :meth:`search_sessions` -- find sessions in a date range and return
      fully populated :class:`ParliamentSessionRecord` objects.
    * :meth:`fetch_laws_metadata` -- pull lightweight legislative metadata
      from the site's JSON endpoint.

    All HTML parsing uses BeautifulSoup's built-in ``html.parser``, so no
    extra parser dependency is required.

    Attributes:
        BASE_URL: Origin of the Parliament website; used to turn relative
            links into absolute URLs.
        PLENARY_SEARCH_URL: The plenary session search page
            ("Συνεδριάσεις Ολομέλειας").
        LAWS_API_ENDPOINT: JSON endpoint used by :meth:`fetch_laws_metadata`.

    Example::

        scraper = HellenicParliamentScraper(timeout=15)
        sessions = scraper.search_sessions("01/01/2024", "31/01/2024")
        pdfs = [s.pdf_transcript_url for s in sessions if s.pdf_transcript_url]
    """

    BASE_URL = "https://www.hellenicparliament.gr"
    PLENARY_SEARCH_URL = f"{BASE_URL}/Praktika/Synedriaseis-Olomeleias"
    LAWS_API_ENDPOINT = f"{BASE_URL}/api.ashx?q=laws"

    def __init__(self, timeout: int = 20):
        """Create a scraper with its own reusable HTTP session.

        The session sends a desktop-browser ``User-Agent`` and prefers Greek
        content (``Accept-Language: el-GR``), because the Parliament site
        serves different markup to obvious bots or English clients.

        Args:
            timeout: Timeout in seconds applied to every HTTP request made by
                this instance. Increase it when scraping from a slow network.
        """
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update(
            {
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/124.0.0.0 Safari/537.36"
                ),
                "Accept-Language": "el-GR,el;q=0.9,en;q=0.8",
            }
        )

    def search_sessions(
        self,
        date_from: str,
        date_to: str,
        keyword: Optional[str] = None,
        max_results: int = 10,
    ) -> List[ParliamentSessionRecord]:
        """Search plenary sessions within a date window and extract links.

        Submits the date range (and optional keyword) to the plenary search
        page, then parses the resulting table. For every row it collects the
        session detail link plus any transcript/video links that appear
        directly in the row; rows with gaps are enriched by visiting their
        detail page (see :meth:`_deep_scrape_session_page`).

        Args:
            date_from: Start of the window in ``DD/MM/YYYY`` format, e.g.
                ``'11/12/2024'``.
            date_to: End of the window in ``DD/MM/YYYY`` format, e.g.
                ``'18/12/2024'``.
            keyword: Optional search term; Greek works best, e.g.
                ``'Προϋπολογισμός'`` (budget). When ``None`` the search is
                filtered only by the date range.
            max_results: Maximum number of records to return. Parsing stops
                as soon as this many usable rows have been collected.

        Returns:
            A list of :class:`ParliamentSessionRecord`, newest first (the
            site is queried with descending session date). Returns an empty
            list -- rather than raising -- if the request fails or the page
            cannot be parsed. Individual records may have ``None`` for
            transcript/video URLs when those media were not published.

        Note:
            One extra HTTP request is made per row that is missing a
            transcript or video link, so large ``max_results`` values cost
            proportionally more time.
        """
        params = {
            "search": "on",
            "DateFrom": date_from,
            "DateTo": date_to,
            "SortBy": "SessionDate",
            "SortDirection": "desc",
        }
        if keyword:
            params["Keywords"] = keyword

        logger.info(
            f"Querying sessions: {date_from} to {date_to} (keyword='{keyword}')"
        )
        try:
            resp = self.session.get(
                self.PLENARY_SEARCH_URL, params=params, timeout=self.timeout
            )
            resp.raise_for_status()
        except requests.RequestException as exc:
            logger.error(f"Failed to fetch session list: {exc}")
            return []

        soup = BeautifulSoup(resp.text, "html.parser")
        return self._parse_session_search_page(soup, max_results=max_results)

    def _parse_session_search_page(
        self, soup: BeautifulSoup, max_results: int
    ) -> List[ParliamentSessionRecord]:
        """Parse the HTML table returned by the plenary search page.

        Every ``<tr>`` that has at least one ``<td>`` and at least one link is
        treated as a candidate session. The first column is read as the
        session date, and the link whose ``href`` identifies it as the session
        permalink supplies the title and detail URL. Rows that end up with
        neither a detail URL nor a PDF are skipped.

        Link classification within a row:

        * contains ``sessionrecord`` / ``synedriaseis-olomeleias`` -> details
        * ends with ``.pdf`` (or link text mentions "pdf") -> PDF transcript
        * ends with ``.txt`` / ``.docx`` (or Greek "αρχείο κειμένου") -> text
        * YouTube / youtu.be / WebTV (or link text mentions "video") -> video

        Args:
            soup: Parsed search results page.
            max_results: Stop after collecting this many records.

        Returns:
            List of parsed :class:`ParliamentSessionRecord` objects.
        """
        records: List[ParliamentSessionRecord] = []
        table_rows = soup.find_all("tr")

        for row in table_rows:
            if len(records) >= max_results:
                break

            cols = row.find_all("td")
            if not cols:
                continue

            session_date = cols[0].get_text(strip=True)
            links = row.find_all("a", href=True)
            if not links:
                continue

            session_title = ""
            details_url = ""
            pdf_url = None
            txt_url = None
            video_url = None

            for a_tag in links:
                href = a_tag["href"]
                text = a_tag.get_text(strip=True).lower()
                full_url = urllib.parse.urljoin(self.BASE_URL, href)

                # 1. Identify Session Details permalink (contains sessionRecord UUID)
                if (
                    "sessionrecord" in href.lower()
                    or "synedriaseis-olomeleias" in href.lower()
                ):
                    session_title = a_tag.get_text(strip=True)
                    details_url = full_url

                # 2. Identify PDF Stenographic Transcripts
                if href.lower().endswith(".pdf") or "pdf" in text:
                    pdf_url = full_url

                # 3. Identify TXT / Word formats
                elif (
                    href.lower().endswith(".txt")
                    or href.lower().endswith(".docx")
                    or "αρχείο κειμένου" in text
                ):
                    txt_url = full_url

                # 4. Identify YouTube / WebTV Video streams
                elif (
                    "youtube.com" in href
                    or "youtu.be" in href
                    or "webtv" in href.lower()
                    or "video" in text
                ):
                    video_url = full_url

            # If video or PDF is not in the row, inspect the child session record page
            if details_url and (not pdf_url or not video_url):
                pdf_url, txt_url, video_url = self._deep_scrape_session_page(
                    details_url, pdf_url, txt_url, video_url
                )

            # Generate stable session_id from URL query or hash
            session_id = self._extract_session_id(details_url, session_date)

            if details_url or pdf_url:
                record = ParliamentSessionRecord(
                    session_id=session_id,
                    session_title=session_title or f"Συνεδρίαση {session_date}",
                    session_date=session_date,
                    session_details_url=details_url,
                    pdf_transcript_url=pdf_url,
                    txt_transcript_url=txt_url,
                    broadcast_video_url=video_url,
                )
                records.append(record)

        return records

    def _deep_scrape_session_page(
        self,
        details_url: str,
        current_pdf: Optional[str],
        current_txt: Optional[str],
        current_video: Optional[str],
    ) -> tuple[Optional[str], Optional[str], Optional[str]]:
        """Fetch a session detail page to fill in missing transcript/video links.

        Second-pass helper for search rows that did not contain everything.
        Only values that are still missing are filled in: the ``current_*``
        arguments act both as input (what we already have) and as fallback
        (what is returned when nothing new is found).

        The method inspects every ``<a>`` link on the page and, if no video
        has been found yet, checks ``<iframe>`` players for YouTube / WebTV
        embeds.

        Args:
            details_url: Absolute URL of the session detail page.
            current_pdf: PDF transcript URL already found in the search row,
                or ``None``.
            current_txt: TXT/DOCX transcript URL already found, or ``None``.
            current_video: Video URL already found, or ``None``.

        Returns:
            A ``(pdf_url, txt_url, video_url)`` tuple. Each element is either
            an absolute URL or ``None``. If the request fails (network error
            or non-200 response), the inputs are returned unchanged.
        """
        try:
            resp = self.session.get(details_url, timeout=self.timeout)
            if resp.status_code != 200:
                return current_pdf, current_txt, current_video

            soup = BeautifulSoup(resp.text, "html.parser")

            # Search links inside the details page
            for a_tag in soup.find_all("a", href=True):
                href = a_tag["href"]
                text = a_tag.get_text(strip=True).lower()
                full_url = urllib.parse.urljoin(self.BASE_URL, href)

                if not current_pdf and (
                    href.lower().endswith(".pdf") or "pdf" in text
                ):
                    current_pdf = full_url
                elif not current_txt and (
                    href.lower().endswith(".txt") or "αρχείο κειμένου" in text
                ):
                    current_txt = full_url
                elif not current_video and (
                    "youtube.com" in href
                    or "youtu.be" in href
                    or "webtv" in href.lower()
                ):
                    current_video = full_url

            # Check for embedded iframe players (e.g., YouTube embeds)
            if not current_video:
                for iframe in soup.find_all("iframe", src=True):
                    src = iframe["src"]
                    if "youtube.com" in src or "webtv" in src:
                        current_video = src
                        break

        except requests.RequestException:
            pass

        return current_pdf, current_txt, current_video

    @staticmethod
    def _extract_session_id(details_url: str, fallback_date: str) -> str:
        """Build a stable session identifier.

        Prefers the ``sessionRecord`` GUID embedded in the detail URL's query
        string (e.g. ``...?sessionRecord=abc-123``). If the URL has no such
        parameter, falls back to ``SYN_`` plus the alphanumeric characters of
        the date, which keeps IDs deterministic across repeated runs.

        Args:
            details_url: Session detail URL; may be empty.
            fallback_date: Date string used when no GUID is available.

        Returns:
            The session identifier, or ``"SYN_UNKNOWN"`` if neither a GUID
            nor a usable date could be derived.
        """
        parsed = urllib.parse.urlparse(details_url)
        params = urllib.parse.parse_qs(parsed.query)
        if "sessionRecord" in params:
            return params["sessionRecord"][0]
        # Clean alphanumeric date fallback
        cleaned_date = "".join(filter(str.isalnum, fallback_date))
        return f"SYN_{cleaned_date}" if cleaned_date else "SYN_UNKNOWN"

    def fetch_laws_metadata(self, limit: int = 5) -> List[Dict[str, Any]]:
        """Fetch high-level legislative metadata from the laws JSON endpoint.

        The endpoint is expected to return a JSON array; any other payload is
        wrapped in a single-element list so callers always receive a list.

        Args:
            limit: Maximum number of entries to return.

        Returns:
            A list of dictionaries with legislative metadata, or an empty
            list if the endpoint is unavailable or does not return JSON.
            Errors are logged as warnings and never raised.
        """
        try:
            resp = self.session.get(self.LAWS_API_ENDPOINT, timeout=self.timeout)
            resp.raise_for_status()
            data = resp.json()
            return data[:limit] if isinstance(data, list) else [data]
        except Exception as exc:
            logger.warning(
                f"Laws REST endpoint unavailable or returned non-JSON: {exc}"
            )
            return []


# ==============================================================================
# Usage & Pipeline Integration Example
# ==============================================================================
# Run this file directly for a quick live check:
#
#     python parliament_scraper.py
#
# It searches the mid-December 2024 budget debates and prints the discovered
# session records as JSON. Nothing is downloaded here -- the output shows the
# URLs a downstream pipeline would hand to its download/transcription stages.
if __name__ == "__main__":
    client = HellenicParliamentScraper()

    # Search for the plenary budget debates (typically mid-December)
    records = client.search_sessions(
        date_from="11/12/2024",
        date_to="18/12/2024",
        keyword="Προϋπολογισμός",
        max_results=3,
    )

    print(f"\nDiscovered {len(records)} session records:")
    print(json.dumps([r.to_dict() for r in records], ensure_ascii=False, indent=2))