"""Wayback Machine fallback for parliament documents and archive pages.

The resolver asks the CDX index for a successful capture of the exact URL and
returns a raw ``id_`` snapshot URL. Nothing is guessed: the timestamp comes
from the index, and the archived original is compared with the requested URL
by host, path and query before it is used.

The fallback is deliberately separate from the live downloader's allowlist.
Only a URL that is already on an allowed parliament host can be resolved, and
the resulting snapshot must point back at that same archived original. This
keeps a model-supplied "web.archive.org/..." URL from turning the downloader
into an open proxy.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional
from urllib.parse import parse_qsl, unquote, urlparse

import requests

CDX_URL = "https://web.archive.org/cdx/search/cdx"
SNAPSHOT_BASE = "https://web.archive.org"
DEFAULT_ALLOWED_HOSTS = ("hellenicparliament.gr",)
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0.0.0 Safari/537.36"
)

_RETRY_STATUS = {429, 500, 502, 503, 504}
_TIMESTAMP_RE = re.compile(r"^\d{8,14}$")
_CDX_FIELDS = ("timestamp", "original", "statuscode", "mimetype", "length")


class WaybackError(RuntimeError):
    """The Wayback CDX index could not be queried or returned bad data."""

    def __init__(self, message: str, *, status: Optional[int] = None,
                 url: str = "") -> None:
        super().__init__(message)
        self.status = status
        self.url = url


@dataclass(frozen=True)
class WaybackSnapshot:
    """One successful CDX capture, expressed as a raw ``id_`` URL."""

    url: str
    original: str
    timestamp: str
    mimetype: str = ""
    length: str = ""


def _host_allowed(host: str, allowed_hosts: Iterable[str]) -> bool:
    host = (host or "").lower().rstrip(".")
    for entry in allowed_hosts:
        entry = (entry or "").lower().strip().lstrip(".")
        if not entry:
            continue
        if host == entry or host.endswith("." + entry):
            return True
    return False


def _explicit_port(parsed) -> Optional[int]:
    """Return a non-default port, or ``None`` for a default/absent one.

    CDX captures often rewrite ``https://host/path`` as ``http://host:80/path``
    (or vice versa). Treating those as different documents would reject a
    perfectly valid transcript, so only non-default explicit ports separate
    documents.
    """
    try:
        port = parsed.port
    except ValueError:
        return -1
    if port is None:
        return None
    if parsed.scheme == "http" and port == 80:
        return None
    if parsed.scheme == "https" and port == 443:
        return None
    return port


def _same_document(left: str, right: str) -> bool:
    """Compare two URLs by host, path and query, ignoring scheme/default port."""
    a, b = urlparse(left), urlparse(right)
    if not a.hostname or not b.hostname:
        return False
    if a.hostname.lower().rstrip(".") != b.hostname.lower().rstrip("."):
        return False
    if _explicit_port(a) != _explicit_port(b):
        return False
    if a.path != b.path:
        return False
    return sorted(parse_qsl(a.query, keep_blank_values=True)) == sorted(
        parse_qsl(b.query, keep_blank_values=True))


class WaybackResolver:
    """Resolve a parliament URL to a raw Wayback snapshot."""

    def __init__(self, *, cdx_url: str = CDX_URL,
                 snapshot_base: str = SNAPSHOT_BASE, timeout: float = 30.0,
                 session: Optional[requests.Session] = None,
                 allowed_hosts: Iterable[str] = DEFAULT_ALLOWED_HOSTS,
                 retry_delay: float = 1.0) -> None:
        self.cdx_url = cdx_url
        self.snapshot_base = (snapshot_base or SNAPSHOT_BASE).rstrip("/")
        self.timeout = timeout
        self.session = session or requests.Session()
        self.session.headers.update({
            "User-Agent": USER_AGENT,
            "Accept": "application/json",
        })
        self.allowed_hosts = tuple(allowed_hosts)
        self.retry_delay = max(0.0, float(retry_delay))
        self._cache: Dict[str, Optional[WaybackSnapshot]] = {}
        parsed = urlparse(self.snapshot_base)
        self.snapshot_host = (parsed.hostname or "").lower().rstrip(".")
        prefix = parsed.path.rstrip("/")
        if prefix.endswith("/web"):
            self.snapshot_prefix = prefix + "/"
        else:
            self.snapshot_prefix = (prefix + "/web/") if prefix else "/web/"

    def _assert_parliament_url(self, url: str) -> None:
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
                f"refusing to resolve {host!r}: only Hellenic Parliament "
                "hosts are allowed")

    def snapshot_for(self, original_url: str, *, from_year: Optional[int] = None,
                     to_year: Optional[int] = None
                     ) -> Optional[WaybackSnapshot]:
        """Return the newest successful capture of ``original_url``, or None."""
        self._assert_parliament_url(original_url)
        key = f"{original_url}|{from_year or ''}|{to_year or ''}"
        if key in self._cache:
            return self._cache[key]

        params: Dict[str, Any] = {
            "url": original_url,
            "output": "json",
            "filter": "statuscode:200",
            "limit": "20",
            "fl": ",".join(_CDX_FIELDS),
            "collapse": "digest",
        }
        if from_year is not None:
            params["from"] = str(from_year)
        if to_year is not None:
            params["to"] = str(to_year)

        response = self._request(params)
        try:
            try:
                data = response.json()
            except ValueError as exc:
                raise WaybackError(
                    "the Wayback CDX API returned non-JSON content: "
                    f"{response.text[:200]}") from exc
        finally:
            response.close()

        snapshot = self._pick(data, original_url)
        self._cache[key] = snapshot
        return snapshot

    def assert_snapshot(self, snapshot: WaybackSnapshot,
                        requested: str) -> None:
        """Refuse a snapshot that is not a raw capture of the requested URL."""
        parsed = urlparse(snapshot.url)
        if parsed.scheme not in ("http", "https"):
            raise ValueError("the Wayback snapshot is not an HTTP URL")
        if parsed.username or parsed.password:
            raise ValueError("credentials in URLs are not allowed")
        host = (parsed.hostname or "").lower().rstrip(".")
        if host != self.snapshot_host:
            raise ValueError(
                f"refusing a snapshot from {host!r}; expected "
                f"{self.snapshot_host!r}")
        original = urlparse(snapshot.original)
        if original.username or original.password:
            raise ValueError("credentials in URLs are not allowed")
        if not _host_allowed(original.hostname or "", self.allowed_hosts):
            raise ValueError(
                "the archived original is not a Hellenic Parliament host")
        if not parsed.path.startswith(self.snapshot_prefix):
            raise ValueError("the Wayback URL is not a snapshot path")
        marker = "id_/"
        if marker not in parsed.path:
            raise ValueError("the Wayback URL is not a raw id_ snapshot")
        suffix = parsed.path.split(marker, 1)[1]
        if parsed.query:
            suffix = f"{suffix}?{parsed.query}"
        if not _same_document(snapshot.original, requested):
            raise ValueError(
                "the Wayback snapshot is for a different document")
        if not _same_document(unquote(suffix), snapshot.original):
            raise ValueError(
                "the Wayback snapshot URL does not point at the archived "
                "original")

    def _request(self, params: Dict[str, Any]) -> requests.Response:
        for attempt in range(3):
            try:
                response = self.session.get(
                    self.cdx_url, params=params, timeout=self.timeout)
            except requests.RequestException as exc:
                if attempt < 2:
                    time.sleep(self._delay(attempt))
                    continue
                raise WaybackError(
                    "could not reach the Wayback CDX API: "
                    f"{exc}") from exc
            if response.status_code in _RETRY_STATUS and attempt < 2:
                delay = self._delay(attempt, response)
                response.close()
                time.sleep(delay)
                continue
            if response.status_code >= 400:
                snippet = response.text[:200].strip().replace("\n", " ")
                status = response.status_code
                url = response.url
                response.close()
                raise WaybackError(
                    "the Wayback CDX API returned HTTP "
                    f"{status}: {snippet}", status=status, url=url)
            return response
        raise WaybackError(
            "the Wayback CDX API did not return a response")

    def _delay(self, attempt: int,
               response: Optional[requests.Response] = None) -> float:
        if response is not None:
            raw = (response.headers.get("Retry-After") or "").strip()
            if raw.isdigit():
                return min(float(raw), 5.0)
        if self.retry_delay <= 0:
            return 0.0
        return min(self.retry_delay * (attempt + 1), 5.0)

    def _pick(self, data: Any, requested: str
              ) -> Optional[WaybackSnapshot]:
        if not isinstance(data, list):
            raise WaybackError(
                "the Wayback CDX API returned an unexpected "
                f"{type(data).__name__}, not a list")

        header: Optional[List[str]] = None
        candidates: List[Dict[str, str]] = []
        for row in data:
            if not isinstance(row, list):
                continue
            values = [str(value) for value in row]
            if header is None and "timestamp" in values and "original" in values:
                header = values
                continue
            fields = header or list(_CDX_FIELDS)
            record = {
                key: (values[index] if index < len(values) else "")
                for index, key in enumerate(fields)
            }
            if record.get("statuscode") != "200":
                continue
            original = record.get("original", "")
            if not _same_document(original, requested):
                continue
            candidates.append(record)

        if not candidates:
            return None

        requested_scheme = urlparse(requested).scheme
        candidates.sort(
            key=lambda record: (
                urlparse(record.get("original", "")).scheme
                == requested_scheme,
                record.get("timestamp", ""),
            ),
            reverse=True,
        )
        chosen = candidates[0]
        timestamp = chosen.get("timestamp", "")
        if not _TIMESTAMP_RE.match(timestamp):
            raise WaybackError(
                "the Wayback CDX API returned an invalid timestamp "
                f"{timestamp!r}")
        original = chosen.get("original", "")
        base = self.snapshot_base
        if base.endswith("/web"):
            url = f"{base}/{timestamp}id_/{original}"
        else:
            url = f"{base}/web/{timestamp}id_/{original}"
        return WaybackSnapshot(
            url=url,
            original=original,
            timestamp=timestamp,
            mimetype=chosen.get("mimetype", ""),
            length=chosen.get("length", ""),
        )
