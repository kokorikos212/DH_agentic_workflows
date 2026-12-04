"""European Parliament Open Data API v2 client.

The client is deliberately small and synchronous.  It resolves a speaker by
name, pages through ``/speeches`` activities, and fetches the speech text from
``/speeches/{activity-id}?include-output=xml_fragment``.  The API returns a
speech *activity* in the list endpoint and the actual words only in the
detail endpoint's ``api:xmlFragment`` payload.

Two details matter for reproducible research:

* The API is rate-limited (500 requests / 5 minutes per endpoint).  Every
  request is spaced by ``min_interval_sec`` and 429/503 responses are retried
  with a bounded exponential backoff.
* The same MEP activity can be requested repeatedly while a researcher
  iterates on a query.  The optional on-disk cache keeps the normalized
  records in a JSONL file and only asks the API for activities that are not
  already present.  A cache whose covered date range includes the requested
  range is served without a network call at all.

The client never imports the Studio, Qdrant or an embedding model.  It can be
used by an MCP tool, a CLI script or a test without those dependencies.
"""

from __future__ import annotations

import collections
import hashlib
import json
import os
import re
import tempfile
import threading
import time
import unicodedata
import xml.etree.ElementTree as ET
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import httpx

EP_API_BASE = "https://data.europarl.europa.eu/api/v2"
DEFAULT_USER_AGENT = "TalosDeliberationResearch/1.0 (computational-social-science)"
DEFAULT_MIN_INTERVAL_SEC = 0.65
DEFAULT_TIMEOUT_SEC = 30.0
DEFAULT_MEP_CACHE_TTL_SEC = 24 * 60 * 60
DEFAULT_SPEECH_CACHE_TTL_SEC = 60 * 60

# ── Process-wide request pacing ─────────────────────────────────────────────
# Several researchers, the MCP server and an ingest CLI can each hold their
# own EuroparlApiClient.  Pacing on an instance timestamp only keeps one
# client polite; together they can still cross the 500-req/5-min limit.  The
# slot reservation below is shared by every client in the process, so the
# spacing and the sliding-window cap apply globally.
_REQUEST_PACING_LOCK = threading.Lock()
_GLOBAL_NEXT_REQUEST_TS = 0.0
_GLOBAL_REQUEST_TIMES: "collections.deque[float]" = collections.deque()
DEFAULT_RATE_WINDOW_SEC = 300.0
DEFAULT_RATE_WINDOW_MAX = 500

_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

#: ISO 639-2/B codes used by the EP's language authority URIs.
_LANGUAGE_URIS: Dict[str, str] = {
    "BUL": "bg", "SPA": "es", "CES": "cs", "DAN": "da", "DEU": "de",
    "EST": "et", "ELL": "el", "ENG": "en", "FRA": "fr", "GLE": "ga",
    "HRV": "hr", "ITA": "it", "LAV": "lv", "LIT": "lt", "HUN": "hu",
    "MLT": "mt", "NLD": "nl", "POL": "pl", "POR": "pt", "RON": "ro",
    "SLK": "sk", "SLV": "sl", "FIN": "fi", "SWE": "sv",
}

#: Activities that are procedural chair announcements rather than a
#: researcher-visible intervention.  They are skipped even when the API
#: happens to return a date for them.
_PROCEDURAL_ACTIVITY_TYPES = frozenset({
    "MEETING_NAME_CHAIR",
    "PROCEEDING_ACTIVITY",
})

_LEADING_DASH_RE = re.compile(r"^\s*[‒–—-]\s*")
_WHITESPACE_RE = re.compile(r"[ \t]+")
newline_re = re.compile(r"\n{3,}")


class EuroparlApiError(RuntimeError):
    """The EP API returned an error or an unusable response."""


class EuroparlDateError(ValueError):
    """A date did not follow the strict ``YYYY-MM-DD`` contract."""


def validate_iso_date(value: str, field: str = "date") -> str:
    """Return a strict ISO date, or raise :class:`EuroparlDateError`.

    The API silently accepts several date spellings.  Research records must
    not: an undated activity is dropped rather than guessed, so the caller
    validates every date before it reaches the cache.
    """
    text = str(value or "").strip()
    if not text:
        raise EuroparlDateError(f"{field} must be YYYY-MM-DD")
    if not _DATE_RE.fullmatch(text):
        raise EuroparlDateError(f"{field} must be YYYY-MM-DD, got {value!r}")
    try:
        date.fromisoformat(text)
    except ValueError as exc:
        raise EuroparlDateError(
            f"{field} is not a real calendar date: {value!r}") from exc
    return text


def fold_name(value: Any) -> str:
    """Accent/case-insensitive Latin+Greek folding for MEP-name matching."""
    text = unicodedata.normalize("NFD", str(value or ""))
    text = "".join(char for char in text if not unicodedata.combining(char))
    text = text.casefold().replace("ς", "σ")
    return re.sub(r"[^a-zα-ω0-9]+", " ", text).strip()


#: ISO 843-style Greek transliteration. The digraphs must be applied before
#: single letters (``ου`` is ``ou``, not ``oy``).
_GREEK_DIGRAPHS: Tuple[Tuple[str, str], ...] = (
    ("ου", "ou"), ("αι", "ai"), ("ει", "ei"), ("οι", "oi"),
    ("υι", "yi"), ("αυ", "av"), ("ευ", "ev"),
    ("γγ", "ng"), ("γκ", "gk"), ("γξ", "nx"), ("γχ", "nch"),
    ("μπ", "b"), ("ντ", "d"), ("τσ", "ts"), ("τζ", "tz"),
)
_GREEK_SINGLE: Dict[str, str] = {
    "α": "a", "β": "v", "γ": "g", "δ": "d", "ε": "e", "ζ": "z",
    "η": "i", "θ": "th", "ι": "i", "κ": "k", "λ": "l", "μ": "m",
    "ν": "n", "ξ": "x", "ο": "o", "π": "p", "ρ": "r", "σ": "s",
    "ς": "s", "τ": "t", "υ": "y", "φ": "f", "χ": "ch", "ψ": "ps",
    "ω": "o",
}


def normalize_agent_id(raw_id_or_name: str) -> str:
    """Turn a human/Greek name into a deterministic ``<latin_snake>_agent``.

    Examples::

        "Αφροδίτη Λατινοπούλου" -> "afroditi_latinopoulou_agent"
        "Nikos Androulakis"    -> "nikos_androulakis_agent"
        "nikolaos_androulakis_agent" -> unchanged

    The original name is **not** discarded by the caller: ingestion stores it
    as ``display_name`` so the Greek persona card keeps its human label.
    """
    text = unicodedata.normalize("NFD", str(raw_id_or_name or ""))
    text = "".join(char for char in text if not unicodedata.combining(char))
    text = text.casefold().replace("ς", "σ")
    for greek, latin in _GREEK_DIGRAPHS:
        text = text.replace(greek, latin)
    text = "".join(_GREEK_SINGLE.get(char, char) for char in text)
    text = re.sub(r"[^a-z0-9]+", "_", text).strip("_")
    if not text:
        raise ValueError("agent_id/name contains no transliterable characters")
    if not text.endswith("_agent"):
        text = f"{text}_agent"
    return text[:128]


def display_name_for(raw_id_or_name: str, provided: str = "") -> str:
    """A human-readable display name, preserving Greek input verbatim."""
    if str(provided or "").strip():
        return str(provided).strip()
    text = str(raw_id_or_name or "").strip()
    if not text:
        return ""
    if any("Ͱ" <= char <= "Ͽ" or char.isspace() for char in text):
        return text
    base = text[:-6] if text.casefold().endswith("_agent") else text
    words = [word for word in re.split(r"[._\-\s]+", base) if word]
    return " ".join(word[:1].upper() + word[1:] for word in words)


def _choose_language(values: Optional[Iterable[Any]], *,
                     preferred: str = "") -> str:
    """Pick a two-letter language from a list of URIs or ISO codes."""
    candidates: List[str] = []
    for value in values or ():
        text = str(value or "").strip()
        if not text:
            continue
        tail = text.rsplit("/", 1)[-1].upper()
        code = _LANGUAGE_URIS.get(tail)
        if code is None and len(text) == 2:
            code = text.lower()
        if code and code not in candidates:
            candidates.append(code)
    if preferred:
        preferred = preferred.strip().lower()
        if preferred in candidates:
            return preferred
    for code in ("el", "en"):
        if code in candidates:
            return code
    return candidates[0] if candidates else ""


def _language_from_record(record: Dict[str, Any]) -> str:
    for realization in record.get("recorded_in_a_realization_of") or []:
        if not isinstance(realization, dict):
            continue
        code = _choose_language(realization.get("originalLanguage"))
        if code:
            return code
    return ""


def _choose_label(label: Any, preferred: str = "en") -> str:
    if isinstance(label, str):
        return label.strip()
    if not isinstance(label, dict):
        return ""
    for language in (preferred, "en", "el"):
        value = label.get(language)
        if isinstance(value, str) and value.strip():
            return value.strip()
    for value in label.values():
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _clean_text(text: str) -> str:
    text = str(text or "").replace("\r\n", "\n").replace("\r", "\n")
    text = _LEADING_DASH_RE.sub("", text, count=1)
    text = _WHITESPACE_RE.sub(" ", text)
    text = newline_re.sub("\n\n", text)
    return text.strip()


def _first_tag(root: ET.Element, name: str) -> Optional[ET.Element]:
    for element in root.iter():
        if element.tag.rsplit("}", 1)[-1] == name:
            return element
    return None


def parse_xml_fragment(fragment: str) -> Tuple[str, str, str]:
    """Return ``(text, speaker_name, party)`` from an EP XML fragment.

    The fragment has an ``<oralStatements>`` (or written-statements) root with
    a ``<from>`` header and one or more ``<blockContainer>`` paragraphs.  The
    header is kept as provenance but excluded from the speech text.
    """
    raw = str(fragment or "").strip()
    if not raw:
        return "", "", ""
    try:
        root = ET.fromstring(raw)
    except ET.ParseError:
        # A fragment that is not well-formed is still better than silently
        # dropping an otherwise usable speech.  Strip tags as a last resort.
        text = re.sub(r"<[^>]+>", " ", raw)
        return _clean_text(text), "", ""

    speaker = ""
    party = ""
    header = _first_tag(root, "from")
    if header is not None:
        speaker = _clean_text("".join(header.itertext()))
        organization = _first_tag(header, "organization")
        if organization is not None:
            party = _clean_text("".join(organization.itertext()))
        if party:
            # ``Nikos ANDROULAKIS (S&D).`` -> speaker without the party tail.
            speaker = _clean_text(
                re.sub(r"\s*\([^)]*\)\s*\.?\s*$", "", speaker))
    if not party:
        match = re.search(r"\(([^)]+)\)\s*\.?\s*$", speaker)
        if match:
            party = match.group(1).strip()

    paragraphs: List[str] = []
    for element in root.iter():
        tag = element.tag.rsplit("}", 1)[-1]
        if tag not in {"p", "list"}:
            continue
        text = _clean_text("".join(element.itertext()))
        if text and text not in paragraphs:
            paragraphs.append(text)
    if not paragraphs:
        for container in root.iter():
            if container.tag.rsplit("}", 1)[-1] != "blockContainer":
                continue
            text = _clean_text("".join(container.itertext()))
            if text and text not in paragraphs:
                paragraphs.append(text)
    return "\n\n".join(paragraphs).strip(), speaker, party


def _http_error(response: httpx.Response) -> EuroparlApiError:
    body = (response.text or "")[:300].replace("\n", " ")
    return EuroparlApiError(
        f"EP API {response.status_code} on {response.request.url}: {body}")


def _rate_limits() -> Tuple[float, int]:
    """The sliding window (seconds, max requests), overridable for tests."""
    window = DEFAULT_RATE_WINDOW_SEC
    maximum = DEFAULT_RATE_WINDOW_MAX
    raw_window = os.environ.get("TALOS_EP_RATE_WINDOW_SEC")
    raw_max = os.environ.get("TALOS_EP_RATE_WINDOW_MAX")
    try:
        if raw_window is not None and raw_window.strip():
            window = max(1.0, float(raw_window))
    except ValueError:
        pass
    try:
        if raw_max is not None and raw_max.strip():
            maximum = max(1, int(raw_max))
    except ValueError:
        pass
    return window, maximum


def _reserve_request_slot(min_interval_sec: float) -> float:
    """Block until this process may issue one more EP API request.

    The caller gets a slot only when both limits allow it:

    * at least ``min_interval_sec`` since the previous *reservation*, and
    * fewer than 500 reservations in the trailing five minutes.

    Holding the module lock while sleeping is deliberate: it makes the wait
    FIFO and prevents a thundering herd from every worker waking at once and
    firing a burst.  The reservation timestamp is taken before the HTTP call
    (not after), so a slow response cannot compact the spacing.
    """
    interval = max(0.0, float(min_interval_sec))
    window, maximum = _rate_limits()
    global _GLOBAL_NEXT_REQUEST_TS
    with _REQUEST_PACING_LOCK:
        while True:
            now = time.monotonic()
            cutoff = now - window
            while _GLOBAL_REQUEST_TIMES and \
                    _GLOBAL_REQUEST_TIMES[0] <= cutoff:
                _GLOBAL_REQUEST_TIMES.popleft()
            wait = max(0.0, _GLOBAL_NEXT_REQUEST_TS - now)
            if len(_GLOBAL_REQUEST_TIMES) >= maximum and _GLOBAL_REQUEST_TIMES:
                wait = max(
                    wait,
                    _GLOBAL_REQUEST_TIMES[0] + window - now,
                )
            if wait > 0:
                time.sleep(wait)
                continue
            now = time.monotonic()
            _GLOBAL_NEXT_REQUEST_TS = now + interval
            _GLOBAL_REQUEST_TIMES.append(now)
            return now


def reset_request_pacing() -> None:
    """Forget reservations (tests and a deliberate client reset)."""
    global _GLOBAL_NEXT_REQUEST_TS
    with _REQUEST_PACING_LOCK:
        _GLOBAL_NEXT_REQUEST_TS = 0.0
        _GLOBAL_REQUEST_TIMES.clear()


class EuroparlApiClient:
    """Rate-limited, cached client for the EP Open Data API v2.

    Parameters
    ----------
    cache_dir:
        Optional directory for ``meps.json`` and per-speaker JSONL caches.
    transport / client:
        Injection points for tests.  A supplied ``httpx.Client`` is owned by
        the caller and is not closed by :meth:`close`.
    """

    def __init__(
        self,
        base_url: str = EP_API_BASE,
        user_agent: str = DEFAULT_USER_AGENT,
        min_interval_sec: float = DEFAULT_MIN_INTERVAL_SEC,
        timeout_sec: float = DEFAULT_TIMEOUT_SEC,
        *,
        cache_dir: Optional[Path | str] = None,
        transport: Optional[httpx.BaseTransport] = None,
        client: Optional[httpx.Client] = None,
        max_retries: int = 5,
        mep_cache_ttl_sec: int = DEFAULT_MEP_CACHE_TTL_SEC,
        speech_cache_ttl_sec: int = DEFAULT_SPEECH_CACHE_TTL_SEC,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.user_agent = user_agent
        self.min_interval_sec = max(0.0, float(min_interval_sec))
        self.max_retries = max(0, int(max_retries))
        self.mep_cache_ttl_sec = max(0, int(mep_cache_ttl_sec))
        self.speech_cache_ttl_sec = max(0, int(speech_cache_ttl_sec))
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._owns_client = client is None
        self._client = client or httpx.Client(
            timeout=timeout_sec,
            transport=transport,
            follow_redirects=True,
            headers={
                "Accept": "application/ld+json, application/json",
                "User-Agent": user_agent,
            },
        )
        self._last_request_ts = 0.0

    # ── HTTP plumbing ────────────────────────────────────────────────────

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> "EuroparlApiClient":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.close()
        return False

    def _throttle(self) -> None:
        """Reserve the next process-wide EP request slot.

        The instance timestamp is kept for introspection, but the pacing
        decision is global: concurrent researchers' clients, the MCP server
        and the ingest CLI all draw from the same 500-req/5-min window.
        """
        _reserve_request_slot(self.min_interval_sec)
        self._last_request_ts = time.monotonic()

    def _retry_delay(self, attempt: int,
                     response: Optional[httpx.Response] = None) -> float:
        if response is not None:
            retry_after = response.headers.get("Retry-After", "").strip()
            if retry_after:
                try:
                    return max(0.0, min(60.0, float(retry_after)))
                except ValueError:
                    pass
        return min(60.0, 2.0 ** attempt)

    def _get(self, path: str, params: Optional[Dict[str, Any]] = None, *,
             allow_404: bool = False) -> Optional[Dict[str, Any]]:
        url = f"{self.base_url}/{path.lstrip('/')}"
        last_error: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            self._throttle()
            response: Optional[httpx.Response] = None
            try:
                response = self._client.get(url, params=dict(params or {}))
            except httpx.HTTPError as exc:
                last_error = exc
                if attempt >= self.max_retries:
                    break
                time.sleep(self._retry_delay(attempt))
                continue
            finally:
                self._last_request_ts = time.monotonic()

            if allow_404 and response.status_code == 404:
                return None
            if response.status_code == 204:
                return {"data": []}
            if response.status_code in (429, 503):
                last_error = _http_error(response)
                if attempt >= self.max_retries:
                    raise last_error
                time.sleep(self._retry_delay(attempt, response))
                continue
            if response.status_code >= 400:
                raise _http_error(response)
            try:
                payload = response.json()
            except ValueError as exc:
                raise EuroparlApiError(
                    f"EP API returned non-JSON from {url}: {exc}") from exc
            if not isinstance(payload, dict):
                raise EuroparlApiError(
                    f"EP API returned an unexpected JSON root from {url}")
            return payload

        raise EuroparlApiError(
            f"EP API request failed after {self.max_retries + 1} attempts "
            f"for {url}: {last_error}")

    # ── MEP lookup ───────────────────────────────────────────────────────

    def _meps_cache_path(self) -> Optional[Path]:
        return self.cache_dir / "meps.json" if self.cache_dir else None

    def _read_meps_cache(self) -> Optional[List[Dict[str, Any]]]:
        path = self._meps_cache_path()
        if path is None or not path.is_file():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        fetched = str(payload.get("fetched_at") or "")
        people = payload.get("data")
        if not isinstance(people, list):
            return None
        if self.mep_cache_ttl_sec and fetched:
            try:
                age = datetime.now(timezone.utc) - datetime.fromisoformat(
                    fetched.replace("Z", "+00:00"))
            except ValueError:
                age = timedelta(days=2)
            if age.total_seconds() > self.mep_cache_ttl_sec:
                return None
        return people

    def _write_json_atomic(self, path: Path, payload: Any) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary = tempfile.mkstemp(
            dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp",
            text=True)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, ensure_ascii=False, indent=2)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, path)
        except BaseException:
            try:
                os.unlink(temporary)
            except OSError:
                pass
            raise

    def _fetch_meps(self) -> List[Dict[str, Any]]:
        people: List[Dict[str, Any]] = []
        offset = 0
        page_size = 500
        while True:
            payload = self._get("meps", {
                "format": "application/ld+json",
                "limit": page_size,
                "offset": offset,
            })
            records = payload.get("data") if isinstance(payload, dict) else []
            if not isinstance(records, list) or not records:
                break
            people.extend(record for record in records
                          if isinstance(record, dict))
            if len(records) < page_size:
                break
            offset += page_size
            if offset > 100_000:
                break
        path = self._meps_cache_path()
        if path is not None:
            self._write_json_atomic(path, {
                "fetched_at": datetime.now(timezone.utc).isoformat(
                    timespec="seconds"),
                "data": people,
            })
        return people

    def list_meps(self, *, refresh: bool = False) -> List[Dict[str, Any]]:
        """All MEP records, served from the 24-hour cache when possible."""
        if not refresh:
            cached = self._read_meps_cache()
            if cached is not None:
                return cached
        return self._fetch_meps()

    def resolve_mep(self, name_query: str, *, limit: int = 10,
                    refresh: bool = False) -> List[Dict[str, Any]]:
        """Find MEP candidates whose name contains every query token.

        The API has no name-search parameter, so the client scans the MEP
        list (one local cache, then paginated requests) and folds Latin and
        Greek accents.  The result is a small, deterministic list for the
        operator to confirm before downloading speeches.
        """
        query = fold_name(name_query)
        if not query:
            raise ValueError("name_query must not be blank")
        tokens = query.split()
        people = self.list_meps(refresh=refresh)
        matches: List[Tuple[int, str, Dict[str, Any]]] = []
        for person in people:
            fields = [
                person.get("label"), person.get("sortLabel"),
                person.get("familyName"), person.get("givenName"),
                person.get("officialFamilyName"),
                person.get("officialGivenName"),
            ]
            haystack = " ".join(fold_name(value) for value in fields if value)
            if not haystack or not all(token in haystack for token in tokens):
                continue
            person_id = str(person.get("identifier")
                            or person.get("id") or "").rsplit("/", 1)[-1]
            if not person_id:
                continue
            label = str(person.get("label")
                        or person.get("sortLabel") or "").strip()
            folded_label = fold_name(label)
            score = 0
            if folded_label == query:
                score += 100
            if all(token in folded_label for token in tokens):
                score += 10
            family = fold_name(person.get("familyName")
                               or person.get("officialFamilyName"))
            if family and family in query:
                score += 20
            given = fold_name(person.get("givenName")
                              or person.get("officialGivenName"))
            if given and given in query:
                score += 10
            matches.append((score, label, {
                "person_id": person_id,
                "label": label,
                "family_name": person.get("familyName") or "",
                "given_name": person.get("givenName") or "",
                "official_family_name": person.get("officialFamilyName") or "",
                "official_given_name": person.get("officialGivenName") or "",
                "sort_label": person.get("sortLabel") or "",
                "source": (f"https://data.europarl.europa.eu/api/v2/"
                           f"meps/{person_id}"),
            }))
        matches.sort(key=lambda item: (-item[0], fold_name(item[1]),
                                       item[2]["person_id"]))
        return [item[2] for item in matches[:max(1, int(limit))]]

    # ── Speech cache ─────────────────────────────────────────────────────

    def _speech_cache_paths(self, cache_key: str) -> Tuple[Path, Path]:
        if self.cache_dir is None:
            raise ValueError("cache_key requires a cache_dir")
        safe = re.sub(r"[^A-Za-z0-9._-]+", "_", cache_key).strip("._")
        if not safe:
            raise ValueError("cache_key must contain a safe character")
        return (self.cache_dir / f"{safe}.jsonl",
                self.cache_dir / f"{safe}.meta.json")

    def _read_speech_cache(self, cache_key: str, person_id: str
                           ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        rows_path, meta_path = self._speech_cache_paths(cache_key)
        if not rows_path.is_file() or not meta_path.is_file():
            return [], {}
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return [], {}
        if str(meta.get("person_id") or "") != str(person_id):
            return [], {}
        rows: List[Dict[str, Any]] = []
        try:
            for line in rows_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    if isinstance(row, dict):
                        rows.append(row)
        except (OSError, ValueError):
            return [], {}
        return rows, meta if isinstance(meta, dict) else {}

    def _cache_covers(self, meta: Dict[str, Any], date_start: str,
                      date_end: str) -> bool:
        if not meta:
            return False
        covered_start = str(meta.get("covered_start") or "")
        covered_end = str(meta.get("covered_end") or "")
        if date_start:
            if not covered_start or covered_start > date_start:
                return False
        if date_end:
            if not covered_end or covered_end < date_end:
                return False
        if not date_start and not date_end:
            # A cache built from a bounded date window is not evidence that
            # the person has no earlier speeches.  Only a cache fetched with
            # no bounds may answer an unbounded request.
            if not meta.get("complete"):
                return False
            fetched = str(meta.get("fetched_at") or "")
            if not fetched:
                return False
            try:
                age = datetime.now(timezone.utc) - datetime.fromisoformat(
                    fetched.replace("Z", "+00:00"))
            except ValueError:
                return False
            return age.total_seconds() <= self.speech_cache_ttl_sec
        return True

    def _filter_cached(self, rows: List[Dict[str, Any]], date_start: str,
                       date_end: str) -> List[Dict[str, Any]]:
        selected = []
        for row in rows:
            sitting = str(row.get("sitting_date") or "")
            if not sitting:
                continue
            if date_start and sitting < date_start:
                continue
            if date_end and sitting > date_end:
                continue
            selected.append(row)
        return sorted(selected, key=lambda row: (
            row.get("sitting_date", ""), row.get("activity_id", "")))

    def _write_speech_cache(self, cache_key: str, person_id: str,
                            rows: List[Dict[str, Any]],
                            date_start: str, date_end: str,
                            previous_meta: Dict[str, Any]) -> None:
        rows_path, meta_path = self._speech_cache_paths(cache_key)
        rows = sorted(rows, key=lambda row: (
            row.get("sitting_date", ""), row.get("activity_id", "")))
        payload = "".join(json.dumps(row, ensure_ascii=False) + "\n"
                          for row in rows)
        descriptor, temporary = tempfile.mkstemp(
            dir=str(rows_path.parent), prefix=f".{rows_path.name}.",
            suffix=".tmp", text=True)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, rows_path)
        except BaseException:
            try:
                os.unlink(temporary)
            except OSError:
                pass
            raise

        dates = sorted(str(row.get("sitting_date") or "") for row in rows
                       if row.get("sitting_date"))
        previous_start = str(previous_meta.get("covered_start") or "")
        previous_end = str(previous_meta.get("covered_end") or "")
        start_candidates = [value for value in (
            previous_start, date_start, dates[0] if dates else "") if value]
        end_candidates = [value for value in (
            previous_end, date_end, dates[-1] if dates else "") if value]
        meta = {
            "person_id": str(person_id),
            "fetched_at": datetime.now(timezone.utc).isoformat(
                timespec="seconds"),
            "covered_start": min(start_candidates) if start_candidates else "",
            "covered_end": max(end_candidates) if end_candidates else "",
            "records": len(rows),
            # True only when at least one fetch covered the full history.
            "complete": bool(previous_meta.get("complete")
                             or (not date_start and not date_end)),
        }
        self._write_json_atomic(meta_path, meta)

    # ── Speech listing and detail ────────────────────────────────────────

    def list_speech_activities(
        self, person_id: str, *, date_start: str = "", date_end: str = "",
        original_language: str = "", page_size: int = 100,
        title_language: str = "en",
    ) -> List[Dict[str, Any]]:
        """Page through ``/speeches`` and return raw activity records."""
        params_base: Dict[str, Any] = {
            "person-id": str(person_id),
            "limit": max(1, min(int(page_size), 500)),
            "sort-by": "sitting-date:asc",
            "language": title_language or "en",
        }
        if date_start:
            params_base["sitting-date"] = date_start
        if date_end:
            params_base["sitting-date-end"] = date_end
        if original_language:
            params_base["original-language"] = original_language

        records: List[Dict[str, Any]] = []
        offset = 0
        limit = params_base["limit"]
        while True:
            params = dict(params_base, offset=offset)
            payload = self._get("speeches", params)
            page = payload.get("data") if isinstance(payload, dict) else []
            if not isinstance(page, list) or not page:
                break
            records.extend(item for item in page if isinstance(item, dict))
            if len(page) < limit:
                break
            offset += limit
            if offset > 100_000:
                break
        return records

    def _fetch_speech_detail(self, activity_id: str,
                             languages: Sequence[str]
                             ) -> Tuple[str, str, str, str]:
        """Try detail languages in order; return text, speaker, party, lang."""
        attempted = []
        for language in languages:
            code = str(language or "").strip().lower()
            if not code or code in attempted:
                continue
            attempted.append(code)
            payload = self._get(
                f"speeches/{activity_id}",
                {"include-output": "xml_fragment", "language": code},
                allow_404=True,
            )
            if payload is None:
                continue
            data = payload.get("data")
            record = data[0] if isinstance(data, list) and data else data
            if not isinstance(record, dict):
                continue
            fragment = ""
            for realization in record.get("recorded_in_a_realization_of") or []:
                if not isinstance(realization, dict):
                    continue
                fragments = realization.get("api:xmlFragment") or {}
                if isinstance(fragments, dict):
                    value = fragments.get(code)
                    if isinstance(value, str) and value.strip():
                        fragment = value
                        break
            if not fragment:
                continue
            text, speaker, party = parse_xml_fragment(fragment)
            if text:
                return text, speaker, party, code
        return "", "", "", ""

    def _normalize_activity(
        self, record: Dict[str, Any], *, person_id: str,
        original_language: str = "", prefer_language: str = "",
        title_language: str = "en",
    ) -> Optional[Dict[str, Any]]:
        activity_id = str(record.get("activity_id")
                          or record.get("id") or "").rsplit("/", 1)[-1]
        if not activity_id:
            return None
        activity_type = str(record.get("had_activity_type") or "")
        type_tail = activity_type.rsplit("/", 1)[-1]
        if type_tail in _PROCEDURAL_ACTIVITY_TYPES:
            return None
        sitting_date = str(record.get("activity_date") or "").strip()
        if not sitting_date:
            return None
        try:
            sitting_date = validate_iso_date(sitting_date, "sitting_date")
        except EuroparlDateError:
            return None

        original = _language_from_record(record) or original_language or "el"
        # ``prefer_language`` selects the best available text (Greek in the
        # common case) without filtering out a speech delivered in another
        # language: the original language is always the next fallback.
        language_order: List[str] = []
        for code in (prefer_language, original, "el", "en"):
            code = str(code or "").strip().lower()
            if code and code not in language_order:
                language_order.append(code)
        text, speaker, party, used_language = self._fetch_speech_detail(
            activity_id, language_order)
        if not text:
            return None

        title = _choose_label(record.get("activity_label"), title_language)
        if not title:
            title = "European Parliament debate"
        stance = ("vote_explanation"
                  if "VOTE_EXPLANATION" in type_tail
                  or "WRITTEN_STATEMENT" in type_tail
                  else "speech")
        record_hash = hashlib.sha1(
            activity_id.encode("utf-8")).hexdigest()[:8]
        base_id = (f"epar-{sitting_date.replace('-', '')}-{record_hash}")
        source_uri = (f"https://data.europarl.europa.eu/api/v2/"
                      f"speeches/{activity_id}")
        return {
            "record_id": base_id,
            "base_chunk_id": base_id,
            "activity_id": activity_id,
            "person_id": str(person_id),
            "sitting_date": sitting_date,
            "debate_title": title,
            "chamber": "European Parliament",
            "text": text,
            "source": "europarl-api-v2",
            "source_uri": source_uri,
            "source_url": source_uri,
            "original_language": original,
            "text_language": used_language or original,
            "preferred_language": str(prefer_language or "").strip().lower(),
            "activity_type": type_tail,
            "stance": stance,
            "speaker_name": speaker,
            "party": party,
            "fetched_at": datetime.now(timezone.utc).isoformat(
                timespec="seconds"),
        }

    def iter_speeches(
        self,
        person_id: str,
        *,
        date_start: str = "",
        date_end: str = "",
        original_language: str = "",
        prefer_language: str = "",
        cache_key: str = "",
        refresh: bool = False,
        page_size: int = 100,
        title_language: str = "en",
        max_speeches: int = 0,
    ) -> Iterator[Dict[str, Any]]:
        """Yield normalized speeches for one MEP, newest cache first.

        A cache hit for the requested date window performs no network call.
        A partial cache still avoids details for activities it already has;
        only the list endpoint is re-read (one or more small pages).
        """
        person_id = str(person_id or "").strip()
        if not person_id:
            raise ValueError("person_id must not be blank")
        if date_start:
            date_start = validate_iso_date(date_start, "date_start")
        if date_end:
            date_end = validate_iso_date(date_end, "date_end")
        if date_start and date_end and date_start > date_end:
            raise EuroparlDateError(
                "date_start must be on or before date_end")

        cached_rows: List[Dict[str, Any]] = []
        cached_meta: Dict[str, Any] = {}
        if cache_key and not refresh:
            cached_rows, cached_meta = self._read_speech_cache(
                cache_key, person_id)
            if cached_rows and self._cache_covers(
                    cached_meta, date_start, date_end):
                selected = self._filter_cached(
                    cached_rows, date_start, date_end)
                for row in selected[:max_speeches or None]:
                    yield row
                return

        by_activity = {
            str(row.get("activity_id") or ""): row for row in cached_rows
            if row.get("activity_id")
        }
        activities = self.list_speech_activities(
            person_id, date_start=date_start, date_end=date_end,
            original_language=original_language, page_size=page_size,
            title_language=title_language)
        new_rows: List[Dict[str, Any]] = []
        for activity in activities:
            activity_id = str(activity.get("activity_id")
                              or activity.get("id") or "").rsplit("/", 1)[-1]
            if not activity_id:
                continue
            existing = by_activity.get(activity_id)
            if existing is not None and str(existing.get("text") or "").strip():
                continue
            normalized = self._normalize_activity(
                activity, person_id=person_id,
                original_language=original_language,
                prefer_language=prefer_language,
                title_language=title_language)
            if normalized is not None:
                new_rows.append(normalized)

        rows = list({**{str(row.get("activity_id")): row
                        for row in cached_rows if row.get("activity_id")},
                    **{str(row.get("activity_id")): row
                       for row in new_rows if row.get("activity_id")}}
                   .values())
        # The cache is the full fetched record set; a date-scoped request must
        # not prune records outside that scope from the reusable cache.
        if cache_key:
            self._write_speech_cache(
                cache_key, person_id, rows, date_start, date_end,
                cached_meta)
        selected = self._filter_cached(rows, date_start, date_end)
        for row in selected[:max_speeches or None]:
            yield row
