"""Resolve a composer's work catalogue from Wikipedia.

The Studio needs the *works*, not a prose biography. Wikipedia's
"List of compositions by X" pages are the best public, keyless source and
they are mostly tables. This module finds that page, parses the work tables
(and, as a fallback, list items under a works heading), and returns a
deduplicated catalogue with a source URL.

Nothing is inferred: if the page yields no works, the result says so instead
of inventing titles. The planner reports that warning to the operator.
"""

from __future__ import annotations

import re
import time
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import quote

import requests
from bs4 import BeautifulSoup

from .text import normalize, strip_accents

_WIKI_API = "https://en.wikipedia.org/w/api.php"
_USER_AGENT = ("TalosStudio/1.0 (agentic research; "
               "+https://github.com/kokorikos212/DH_agentic_workflows)")
_WIKI_RETRY_DELAYS = (1.0, 3.0)


def _wiki_get(params: Dict[str, Any], *, timeout: int = 20) -> Any:
    """GET the MediaWiki API, honouring a 429 before giving up.

    Anonymous API clients are rate-limited by source address; a catalogue
    request is cheap, so two backed-off retries turn a transient 429 into a
    normal answer instead of a failed research step.
    """
    for attempt in range(len(_WIKI_RETRY_DELAYS) + 1):
        response = requests.get(
            _WIKI_API, params=params,
            headers={"User-Agent": _USER_AGENT, "Accept": "application/json"},
            timeout=timeout,
        )
        if response.status_code == 429 and attempt < len(_WIKI_RETRY_DELAYS):
            try:
                delay = float(response.headers.get("Retry-After", ""))
            except ValueError:
                delay = _WIKI_RETRY_DELAYS[attempt]
            time.sleep(min(delay, 5.0))
            continue
        response.raise_for_status()
        return response.json()
    raise RuntimeError("unreachable")


def _wiki_search(query: str, limit: int = 5) -> List[Dict[str, str]]:
    payload = _wiki_get(
        {"action": "query", "list": "search", "srsearch": query,
         "srlimit": max(1, min(limit, 10)), "format": "json",
         "formatversion": "2"},
    )
    hits = ((payload.get("query") or {}).get("search") or [])
    return [{"title": hit.get("title", ""),
             "snippet": hit.get("snippet", "")}
            for hit in hits if hit.get("title")]


def _fetch_parse_html(title: str) -> Optional[Dict[str, str]]:
    payload = _wiki_get(
        {"action": "parse", "page": title, "prop": "text",
         "format": "json", "formatversion": "2", "redirects": "1"},
        timeout=25,
    )
    if "error" in payload:
        return None
    parsed = payload.get("parse") or {}
    return {"title": parsed.get("title", title), "html": parsed.get("text") or ""}


_TITLE_HEADERS = {"title", "work", "composition", "name", "work title", "piece"}
_DATE_HEADERS = ("date", "year", "composed")
_CATALOGUE_HEADERS = {"m.", "m", "catalogue", "catalog", "opus", "opus no.",
                      "no.", "number", "cat."}
_GENRE_HEADERS = ("genre", "category", "type", "form")

_SKIP_TABLE_CLASSES = ("navbox", "infobox", "vertical-navbox", "metadata",
                       "sidebar", "ambox", "mbox", "toc")

_BAD_TITLES = {
    "title", "work", "works", "composition", "compositions", "name", "piece",
    "list of compositions", "references", "external links", "notes", "see also",
    "discography", "bibliography", "v", "t", "e", "edit",
}

#: Ravel's page journals works without an M. number as "A…" (the M.A.
#: catalogue). Some are his own harmonisations; others are arrangements of
#: works by other composers, written "Composer: Work" with the composer
#: linked first. Only the latter are dropped from the catalogue.
_ARRANGEMENT_CATALOGUE = re.compile(r"^A\d+[a-z]?$", re.IGNORECASE)


def _is_arrangement_of_other_composer(cell: Any, catalogue: str) -> bool:
    """True for a row such as ``Nikolai Rimsky-Korsakov: Antar``.

    The structural tell is specific: the title cell starts with an anchor to
    the *other composer*, and the text right after it starts with a colon.
    Ravel's own works start with ``<i>`` (or plain text), so they survive.
    """
    if not _ARRANGEMENT_CATALOGUE.match((catalogue or "").strip()):
        return False
    first = next((child for child in cell.children if getattr(child, "name", None)),
                 None)
    if first is None or first.name != "a":
        return False
    tail = first.next_sibling
    return isinstance(tail, str) and tail.lstrip().startswith(":")


def find_catalogue_page(composer: str) -> Tuple[Optional[str], List[str]]:
    """Return the best catalogue page title plus warnings.

    Search order mirrors how these pages are named: "List of compositions by
    X" first, then "List of works by X", then a broader search constrained by
    the composer's surname.
    """
    warnings: List[str] = []
    search_errors: List[str] = []
    surname = (composer.split() or [composer])[-1]
    queries = [
        f"list of compositions by {composer}",
        f"list of works by {composer}",
        f"{composer} compositions",
        composer,
    ]
    seen: set = set()
    for query in queries:
        try:
            hits = _wiki_search(query)
        except Exception as exc:  # network failure: try the next query
            search_errors.append(f"Wikipedia search failed for {query!r}: {exc}")
            continue
        for hit in hits:
            title = hit["title"]
            if title in seen:
                continue
            seen.add(title)
            lowered = title.lower()
            if "list of compositions" in lowered or "list of works" in lowered:
                return title, warnings
    # No explicit list page: accept a page about the composer that mentions
    # compositions/works. The parser will report if it finds nothing.
    try:
        fallback_hits = _wiki_search(composer) if composer else []
    except Exception as exc:
        fallback_hits = []
        search_errors.append(f"Wikipedia search failed for {composer!r}: {exc}")
    for hit in fallback_hits:
        lowered = hit["title"].lower()
        if strip_accents(surname).lower() in lowered:
            warnings.append(
                "No 'List of compositions' page found; using the closest "
                "composer page.")
            return hit["title"], warnings
    # A failed probe is only worth reporting when it cost us the result; a
    # transient 429 that a later query recovered from is noise.
    warnings.extend(search_errors)
    warnings.append(f"No Wikipedia catalogue page found for {composer!r}.")
    return None, warnings


def _clean(text: str) -> str:
    text = re.sub(r"\[\s*edit\s*\]", "", text or "", flags=re.IGNORECASE)
    text = re.sub(r"\[[^\]]{0,30}\]", "", text)  # footnotes/markers
    text = re.sub(r"\s+", " ", text)
    return text.strip("  •·-–—")


def _cell_texts(row: Any) -> List[str]:
    return [_clean(cell.get_text(" ", strip=True))
            for cell in row.find_all(["th", "td"], recursive=False)]


def _cell_lines(cell: Any) -> List[str]:
    """The cell's visual lines: a work title, then its movements.

    Wikipedia puts a multi-movement work's title on the first line and its
    movements on the following lines (usually as a nested list). Matching
    against the flattened cell would make the title look like
    "Rapsodie espagnole Prélude à la nuit Malagueña…", which no album track
    ever matches, so the first line is the title.
    """
    raw = cell.get_text("\n", strip=True)
    return [_clean(line) for line in raw.split("\n") if line.strip()]


def _plausible_title(title: str) -> bool:
    lowered = title.lower().strip()
    if not title or len(title) < 2 or len(title) > 250:
        return False
    if lowered in _BAD_TITLES:
        return False
    if re.fullmatch(r"[\d\s.,–—-]+", title):
        return False
    if re.search(r"https?://|wikidata|wikimedia|retrieved from", lowered):
        return False
    return True


def _guess_title_column(rows: List[Any], max_cols: int) -> int:
    best_col, best_score = 0, float("-inf")
    for col in range(max_cols):
        values = []
        for row in rows:
            cells = _cell_texts(row)
            if col < len(cells) and cells[col]:
                values.append(cells[col])
        if not values:
            continue
        alpha = sum(1 for v in values if re.search(r"[A-Za-z]{2,}", v)) / len(values)
        average_length = min(sum(len(v) for v in values) / len(values), 60) / 60
        years = sum(1 for v in values if re.fullmatch(r"\d{3,4}", v)) / len(values)
        score = alpha * 2 + average_length - years * 2
        if score > best_score:
            best_col, best_score = col, score
    return best_col


def _parse_table(table: Any, heading_genre: str) -> List[Dict[str, str]]:
    rows = table.find_all("tr")
    if len(rows) < 2:
        return []
    if any(cls in " ".join(table.get("class") or []).lower()
           for cls in _SKIP_TABLE_CLASSES):
        return []

    # Locate the header row and the title/date/catalogue columns.
    header_index = -1
    title_col: Optional[int] = None
    date_col: Optional[int] = None
    catalogue_col: Optional[int] = None
    genre_col: Optional[int] = None
    for index, row in enumerate(rows[:3]):
        cells = _cell_texts(row)
        lowered = [c.lower().strip(" .") for c in cells]
        if any(c in _TITLE_HEADERS for c in lowered):
            header_index = index
            for col, value in enumerate(lowered):
                if value in _TITLE_HEADERS and title_col is None:
                    title_col = col
                elif any(word in value for word in _DATE_HEADERS) and date_col is None:
                    date_col = col
                elif value in {c.strip(" .") for c in _CATALOGUE_HEADERS} and catalogue_col is None:
                    catalogue_col = col
                elif any(word in value for word in _GENRE_HEADERS) and genre_col is None:
                    genre_col = col
            break

    max_cols = max((len(_cell_texts(row)) for row in rows), default=0)
    if title_col is None:
        if max_cols < 2:
            return []
        title_col = _guess_title_column(rows[max(header_index + 1, 0):], max_cols)
        header_index = header_index if header_index >= 0 else -1

    works: List[Dict[str, str]] = []
    row_genre = heading_genre
    for row in rows[header_index + 1:]:
        cell_elements = row.find_all(["th", "td"], recursive=False)
        cells = _cell_texts(row)
        if not cells:
            continue
        if len(cells) == 1:
            # A section row such as "Orchestra [edit]" spans the table.
            section = _clean(cells[0])
            if section and len(section.split()) <= 10 and not re.search(r"\d{3,}", section):
                row_genre = section
            continue
        if title_col >= len(cells):
            continue
        title_cell = cell_elements[title_col]
        title = cells[title_col]
        lines = _cell_lines(title_cell)
        if lines and _plausible_title(lines[0]):
            title = lines[0]
        catalogue = (cells[catalogue_col]
                     if catalogue_col is not None and catalogue_col < len(cells) else "")
        if _is_arrangement_of_other_composer(title_cell, catalogue):
            continue
        if not _plausible_title(title):
            continue
        date = cells[date_col] if date_col is not None and date_col < len(cells) else ""
        genre = (cells[genre_col] if genre_col is not None and genre_col < len(cells)
                 else row_genre)
        # Some tables repeat the catalogue number inside the title cell.
        if catalogue and title.lower().startswith(catalogue.lower()):
            title = _clean(title[len(catalogue):])
        works.append({"title": title, "date": date, "genre": genre,
                      "catalogue": catalogue})
    return works


def _parse_list_items(soup: Any) -> List[Dict[str, str]]:
    """Fallback for pages that list works as bullets instead of tables."""
    works: List[Dict[str, str]] = []
    content = soup.find(id="mw-content-text") or soup
    genre = ""
    for element in content.find_all(["h2", "h3", "h4", "ul"]):
        if element.name in ("h2", "h3", "h4"):
            genre = _clean(element.get_text(" ", strip=True))
            continue
        if not any(word in genre.lower() for word in
                   ("composition", "works", "catalogue", "list of")):
            continue
        for item in element.find_all("li", recursive=False):
            text = _clean(item.get_text(" ", strip=True))
            if _plausible_title(text) and len(text) <= 180:
                works.append({"title": text, "date": "", "genre": genre,
                              "catalogue": ""})
    return works


def parse_catalogue_html(html: str, page_title: str,
                         page_url: str) -> Dict[str, Any]:
    """Parse a rendered Wikipedia page into a deduplicated work catalogue."""
    soup = BeautifulSoup(html, "html.parser")
    for selector in ("sup.reference", "table.navbox", "table.infobox",
                     "table.vertical-navbox", "table.metadata", "style",
                     "script"):
        for element in soup.select(selector):
            element.decompose()

    body = soup.find(id="mw-content-text") or soup
    works: List[Dict[str, str]] = []
    heading_genre = ""
    skip_section = False
    for element in body.find_all(["h2", "h3", "h4", "table"]):
        if element.name != "table":
            heading_genre = _clean(element.get_text(" ", strip=True))
            lowered = heading_genre.lower()
            # Some catalogue pages collect arrangements of other composers in
            # their own section; those are not the subject's works.
            skip_section = ("arrangement" in lowered
                            and ("other composer" in lowered
                                 or "by other" in lowered))
            continue
        if skip_section:
            continue
        if element.find_parent("table"):
            continue  # nested layout table inside a real work table
        works.extend(_parse_table(element, heading_genre))

    if len(works) < 3:
        works.extend(_parse_list_items(soup))

    deduped: List[Dict[str, str]] = []
    seen: set = set()
    for work in works:
        key = normalize(work["title"])
        if not key or key in seen:
            continue
        seen.add(key)
        deduped.append(work)

    warnings: List[str] = []
    if not deduped:
        warnings.append(
            "No works could be parsed from the page; inspect it with "
            "web_fetch and extract the works manually.")
    elif not any(word in page_title.lower() for word in ("composition", "works")):
        warnings.append(
            "The source is not an explicit list page; the catalogue may be "
            "partial.")

    return {
        "ok": bool(deduped),
        "page_title": page_title,
        "page_url": page_url,
        "works": deduped,
        "count": len(deduped),
        "warnings": warnings,
    }


#: Catalogues are stable and expensive in requests; keep them for an hour so
#: an agent retry or a second prepare call does not re-hit the Wikipedia API.
_CATALOGUE_CACHE: Dict[str, Tuple[float, Dict[str, Any]]] = {}
_CATALOGUE_TTL = 3600.0


def wikipedia_catalogue(composer: str) -> Dict[str, Any]:
    """Find and parse a composer's Wikipedia work catalogue."""
    cache_key = normalize(composer)
    cached = _CATALOGUE_CACHE.get(cache_key)
    if cached and time.time() - cached[0] < _CATALOGUE_TTL:
        return cached[1]
    title, warnings = find_catalogue_page(composer)
    if not title:
        return {"ok": False, "composer": composer, "works": [], "count": 0,
                "page_title": "", "page_url": "", "warnings": warnings}
    parsed = _fetch_parse_html(title)
    if not parsed:
        warnings.append(f"Could not fetch the Wikipedia page {title!r}.")
        return {"ok": False, "composer": composer, "works": [], "count": 0,
                "page_title": title, "page_url": "", "warnings": warnings}
    page_url = ("https://en.wikipedia.org/wiki/"
                + quote(parsed["title"].replace(" ", "_")))
    result = parse_catalogue_html(parsed["html"], parsed["title"], page_url)
    result["composer"] = composer
    result["warnings"] = warnings + result.get("warnings", [])
    if result.get("ok"):
        _CATALOGUE_CACHE[cache_key] = (time.time(), result)
    return result
