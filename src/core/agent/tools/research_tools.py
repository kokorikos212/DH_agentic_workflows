"""Web-research agent tools: Brave search, guarded page fetch, Wikipedia.

The composer-collection workflow needs two different kinds of browsing:

* **discovery** — find candidate sources across the open web. That is Brave
  (a stored per-user key, like the LLM keys); it is the only tool here that
  needs credentials.
* **reading** — turn a page into text the model can reason over. Wikipedia
  has keyless, stable APIs and is the primary catalogue source, while
  ``web_fetch`` handles every other URL.

Two rules shape the implementation:

* **The agent router caps every tool result at 4 000 characters.** The read
  tools therefore return a bounded window plus ``next_start`` so the agent
  pages instead of silently losing the end of a page.
* **Fetched URLs are untrusted input.** ``web_fetch`` accepts HTTP(S) only,
  rejects credentials in the URL, resolves the host and refuses anything that
  is not a global unicast address, and re-validates every redirect hop. This
  blocks loopback, private-range, link-local and cloud-metadata targets.

Nothing here writes to disk or executes page content.
"""

from __future__ import annotations

import ipaddress
import json
import re
import socket
import time
from typing import Any, Dict, List, Optional
from urllib.parse import quote, urljoin, urlparse

import requests
from pydantic import BaseModel, Field

from ..base_tool import BaseAgentTool

#: Sent to Wikipedia/Brave and ordinary sites. Some APIs (Wikipedia in
#: particular) reject requests without a descriptive User-Agent.
_USER_AGENT = ("TalosStudio/1.0 (agentic research; "
               "+https://github.com/kokorikos212/DH_agentic_workflows)")

#: Hard ceiling on a downloaded body, before text extraction.
_MAX_BODY_BYTES = 2 * 1024 * 1024

#: Text window returned by the read tools. The agent router truncates every
#: tool result at 4 000 characters, and truncation would cut the JSON envelope
#: mid-string — the model would then advance by a ``next_start`` it never
#: actually received. 3 000 leaves room for the metadata fields.
_MAX_RESULT_CHARS = 3000

#: Redirect hops followed by ``web_fetch`` (each one re-validated).
_MAX_REDIRECTS = 5

#: Content types the text extractor understands. Anything else is refused so
#: a fetch can never silently return binary bytes for the model to read.
_TEXT_CONTENT_TYPES = (
    "text/html", "application/xhtml+xml", "text/plain", "text/markdown",
    "application/json", "application/xml", "text/xml", "text/csv",
)

#: Hostnames that resolve to internal services often enough to refuse by name
#: even before the address check (defence in depth against split-horizon DNS).
_BLOCKED_HOSTNAMES = {
    "localhost", "localhost.localdomain", "metadata", "metadata.google.internal",
    "instance-data", "kubernetes.default", "kubernetes.default.svc",
}

#: Backoff after a Wikipedia 429 (the API rate-limits bursts of research).
_WIKI_RETRY_DELAYS = (1.0, 3.0)
_WIKI_API = "https://en.wikipedia.org/w/api.php"


def _json(payload: Dict[str, Any]) -> str:
    """Compact JSON for the LLM (the router caps the result length anyway)."""
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def _strip_tags(fragment: str) -> str:
    """Remove HTML tags from API snippets without pulling in a parser."""
    return re.sub(r"<[^>]+>", "", fragment or "")


def _assert_public_url(url: str) -> None:
    """Refuse a URL that is not public HTTP(S).

    Every resolved address must be globally routable: loopback, RFC1918,
    link-local (including the 169.254.169.254 metadata endpoint), CGNAT,
    multicast, reserved and unspecified ranges are all rejected. Resolution
    happens per redirect hop in ``fetch_page`` so a redirect cannot smuggle
    an internal target past the first check.
    """
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError("only http:// and https:// URLs are supported")
    if parsed.username or parsed.password:
        raise ValueError("credentials in URLs are not allowed")
    host = (parsed.hostname or "").strip().lower()
    if not host:
        raise ValueError("URL has no host")
    if host in _BLOCKED_HOSTNAMES or host.endswith(".internal"):
        raise ValueError(f"refusing internal host {host!r}")
    try:
        infos = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80))
    except socket.gaierror as exc:
        raise ValueError(f"could not resolve host {host!r}") from exc
    if not infos:
        raise ValueError(f"could not resolve host {host!r}")
    for info in infos:
        address = info[4][0]
        try:
            ip = ipaddress.ip_address(address)
        except ValueError as exc:
            raise ValueError(f"unusable address for {host!r}") from exc
        # ``is_global`` is the single check that covers loopback, private,
        # link-local, multicast, reserved and unspecified ranges.
        if not ip.is_global:
            raise ValueError(
                f"refusing non-public address {address} for host {host!r}")


def _read_capped(response: requests.Response) -> bytes:
    """Read at most ``_MAX_BODY_BYTES`` from a streaming response."""
    chunks: List[bytes] = []
    total = 0
    for chunk in response.iter_content(64 * 1024):
        if not chunk:
            continue
        total += len(chunk)
        if total > _MAX_BODY_BYTES:
            chunks.append(chunk[: len(chunk) - (total - _MAX_BODY_BYTES)])
            break
        chunks.append(chunk)
    return b"".join(chunks)


def fetch_page(url: str, *, max_chars: int = _MAX_RESULT_CHARS,
               start: int = 0) -> Dict[str, Any]:
    """Fetch *url* and return readable text plus a paging cursor.

    The function is intentionally a plain helper (not a bound tool) so the
    catalogue/planner modules can reuse the exact same SSRF policy.
    """
    max_chars = max(500, min(int(max_chars), _MAX_RESULT_CHARS))
    start = max(0, int(start))

    session = requests.Session()
    session.headers.update({
        "User-Agent": _USER_AGENT,
        "Accept": "text/html,application/xhtml+xml,text/plain,application/json;q=0.9,*/*;q=0.5",
    })
    current = url
    response: Optional[requests.Response] = None
    for _ in range(_MAX_REDIRECTS + 1):
        _assert_public_url(current)
        response = session.get(current, timeout=20, allow_redirects=False,
                               stream=True)
        if response.is_redirect:
            location = response.headers.get("Location", "")
            response.close()
            if not location:
                raise ValueError("redirect without a Location header")
            current = urljoin(current, location)
            continue
        break
    else:
        raise ValueError("too many redirects")

    assert response is not None
    try:
        if response.status_code >= 400:
            raise ValueError(f"HTTP {response.status_code} from {current}")
        content_type = (response.headers.get("Content-Type") or "").split(";")[0].strip().lower()
        if content_type and not content_type.startswith(_TEXT_CONTENT_TYPES):
            raise ValueError(f"unsupported content type {content_type!r}")
        body = _decode_body_from_bytes(_read_capped(response), response)
    finally:
        response.close()

    is_html = "html" in content_type or body.lstrip().lower().startswith(("<!doctype html", "<html"))
    text = _html_to_text(body) if is_html else body
    text = text.strip()
    window = text[start:start + max_chars]
    title = _html_title(body) if is_html else ""
    return {
        "ok": True,
        "url": current,
        "title": title,
        "chars": len(text),
        "start": start,
        "text": window,
        "next_start": start + len(window) if start + len(window) < len(text) else None,
    }


def _decode_body_from_bytes(body: bytes, response: requests.Response) -> str:
    """Decode already-read bytes using the declared charset."""
    match = re.search(r"charset=([\w.-]+)", response.headers.get("Content-Type", ""),
                      re.IGNORECASE)
    encoding = match.group(1) if match else "utf-8"
    try:
        return body.decode(encoding, errors="replace")
    except LookupError:
        return body.decode("utf-8", errors="replace")


def _html_title(html: str) -> str:
    match = re.search(r"<title[^>]*>(.*?)</title>", html, re.IGNORECASE | re.DOTALL)
    return re.sub(r"\s+", " ", _strip_tags(match.group(1))).strip() if match else ""


def _html_to_text(html: str) -> str:
    """Extract readable block text from HTML, preserving headings and tables."""
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript", "svg", "iframe", "form",
                     "nav", "footer", "header", "aside", "button"]):
        tag.decompose()

    root = (soup.find("main") or soup.find("article")
            or soup.find(id="mw-content-text") or soup.find(id="content")
            or soup.body or soup)
    lines: List[str] = []
    for element in root.find_all(["h1", "h2", "h3", "h4", "h5", "p", "li",
                                  "pre", "blockquote", "tr", "dt", "dd"]):
        if element.name == "tr":
            cells = [cell.get_text(" ", strip=True)
                     for cell in element.find_all(["td", "th"], recursive=False)]
            text = " | ".join(cell for cell in cells if cell)
        else:
            text = element.get_text(" ", strip=True)
        text = re.sub(r"\s+", " ", text).strip()
        if text and (not lines or lines[-1] != text):
            lines.append(text)
    return "\n".join(lines)


def _brave_search(query: str, max_results: int, user_id: str) -> Dict[str, Any]:
    """Call Brave's Web Search API with the caller's stored key."""
    from src.auth_keys import resolve_api_key  # Digital_Humanities

    key = resolve_api_key(user_id, "BRAVE_API_KEY")
    if not key:
        raise PermissionError(
            "No Brave Search API key is stored for this user. Open the Client "
            "Key Enclave and save a Brave Search API key (BRAVE_API_KEY), or "
            "use wikipedia_search for keyless research.")
    response = requests.get(
        "https://api.search.brave.com/res/v1/web/search",
        params={"q": query, "count": max(1, min(max_results, 20)),
                "text_decorations": "false", "search_lang": "en",
                "safesearch": "moderate"},
        headers={"Accept": "application/json",
                 "Accept-Encoding": "gzip",
                 "X-Subscription-Token": key,
                 "User-Agent": _USER_AGENT},
        timeout=20,
    )
    if response.status_code == 401:
        raise PermissionError("Brave rejected the stored API key (401). Update "
                              "BRAVE_API_KEY in the Client Key Enclave.")
    if response.status_code == 429:
        raise RuntimeError("Brave Search rate limit reached (429); retry later.")
    if response.status_code >= 400:
        raise RuntimeError(f"Brave Search returned HTTP {response.status_code}.")
    data = response.json()
    results = ((data.get("web") or {}).get("results") or [])[:max_results]
    return {
        "ok": True,
        "query": query,
        "results": [
            {
                "title": _strip_tags(item.get("title", "")).strip(),
                "url": item.get("url", ""),
                "description": _strip_tags(item.get("description", "")).strip(),
            }
            for item in results
            if item.get("url")
        ],
    }


def _wiki_request(params: Dict[str, Any], *, timeout: int = 20) -> Any:
    """GET the MediaWiki API, retrying a 429 with server-advised backoff.

    Wikipedia rate-limits research bursts (especially during a catalogue
    build); a single 429 should not make the agent report that it cannot
    browse. ``Retry-After`` is honoured, capped so a hostile header cannot
    stall the request.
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


def _wikipedia_search(query: str, max_results: int) -> Dict[str, Any]:
    payload = _wiki_request(
        {"action": "query", "list": "search", "srsearch": query,
         "srlimit": max(1, min(max_results, 10)), "format": "json",
         "formatversion": "2"})
    hits = ((payload.get("query") or {}).get("search") or [])
    return {
        "ok": True,
        "query": query,
        "results": [
            {
                "title": hit.get("title", ""),
                "url": "https://en.wikipedia.org/wiki/" + quote(hit.get("title", "").replace(" ", "_")),
                "snippet": _strip_tags(hit.get("snippet", "")).strip(),
            }
            for hit in hits
        ],
    }


def _wikipedia_page(title: str, max_chars: int, start: int) -> Dict[str, Any]:
    payload = _wiki_request(
        {"action": "parse", "page": title, "prop": "text",
         "format": "json", "formatversion": "2", "redirects": "1"},
        timeout=25)
    if "error" in payload:
        raise ValueError(payload["error"].get("info") or "Wikipedia page not found")
    parsed = payload.get("parse") or {}
    text = _html_to_text(parsed.get("text") or "")
    max_chars = max(500, min(int(max_chars), _MAX_RESULT_CHARS))
    start = max(0, int(start))
    window = text[start:start + max_chars]
    return {
        "ok": True,
        "title": parsed.get("title", title),
        "url": "https://en.wikipedia.org/wiki/" + quote(parsed.get("title", title).replace(" ", "_")),
        "chars": len(text),
        "start": start,
        "text": window,
        "next_start": start + len(window) if start + len(window) < len(text) else None,
    }


# ---------------------------------------------------------------------------
# Agent tools
# ---------------------------------------------------------------------------

class WebSearchInput(BaseModel):
    query: str = Field(description="Search query")
    max_results: int = Field(default=5, description="1–20 results (default 5)")


class WebSearchTool(BaseAgentTool):
    name = "web_search"
    description = (
        "Search the open web with the user's Brave Search API key. Returns "
        "title, URL and snippet for each hit. Use it to discover sources "
        "(Wikipedia lists, discographies, album reviews), then read them with "
        "web_fetch. If no Brave key is stored the tool says so; "
        "wikipedia_search works without a key.")
    args_schema = WebSearchInput

    def run(self, user: str, project: str, query: str,
            max_results: int = 5) -> str:
        try:
            return _json(_brave_search(query.strip(), int(max_results), user))
        except PermissionError as exc:
            return f"Error: {exc}"
        except Exception as exc:
            return f"Error: web_search failed: {exc}"


class WebFetchInput(BaseModel):
    url: str = Field(description="Public http(s) URL to read")
    max_chars: int = Field(
        default=_MAX_RESULT_CHARS,
        description="Characters to return (500–3000; larger values are clamped)")
    start: int = Field(default=0, description="Character offset for paging")


class WebFetchTool(BaseAgentTool):
    name = "web_fetch"
    description = (
        "Fetch a public web page and return readable text (headings, "
        "paragraphs, list items and table rows). Long pages are paged: pass "
        "the returned next_start as `start` to read the next window. Private, "
        "loopback and metadata addresses are refused.")
    args_schema = WebFetchInput

    def run(self, user: str, project: str, url: str,
            max_chars: int = _MAX_RESULT_CHARS, start: int = 0) -> str:
        try:
            return _json(fetch_page(url.strip(), max_chars=max_chars, start=start))
        except Exception as exc:
            return f"Error: web_fetch failed: {exc}"


class WikipediaSearchInput(BaseModel):
    query: str = Field(description="Search query, e.g. a composer name")
    max_results: int = Field(default=5, description="1–10 results (default 5)")


class WikipediaSearchTool(BaseAgentTool):
    name = "wikipedia_search"
    description = (
        "Search Wikipedia without an API key. Best first step for composer "
        "catalogues: search '<composer> list of compositions'. Returns title, "
        "URL and snippet.")
    args_schema = WikipediaSearchInput

    def run(self, user: str, project: str, query: str,
            max_results: int = 5) -> str:
        try:
            return _json(_wikipedia_search(query.strip(), int(max_results)))
        except Exception as exc:
            return f"Error: wikipedia_search failed: {exc}"


class WikipediaPageInput(BaseModel):
    title: str = Field(description="Exact Wikipedia page title or URL")
    max_chars: int = Field(
        default=_MAX_RESULT_CHARS,
        description="Characters to return (500–3000; larger values are clamped)")
    start: int = Field(default=0, description="Character offset for paging")


class WikipediaPageTool(BaseAgentTool):
    name = "wikipedia_page"
    description = (
        "Read a Wikipedia page as plain text, without an API key. Windows are "
        "capped at 3000 characters; pass the returned next_start as `start`. "
        "Use the exact title returned by wikipedia_search. For a composer's "
        "complete catalogue DO NOT page this manually: call "
        "prepare_composer_collection, which parses the list in one step.")
    args_schema = WikipediaPageInput

    def run(self, user: str, project: str, title: str,
            max_chars: int = _MAX_RESULT_CHARS, start: int = 0) -> str:
        try:
            # Accept a pasted URL as a convenience; the API wants the title.
            cleaned = title.strip()
            if "wikipedia.org/wiki/" in cleaned:
                cleaned = cleaned.split("/wiki/", 1)[1].split("#", 1)[0]
                cleaned = cleaned.replace("_", " ")
            return _json(_wikipedia_page(cleaned, max_chars, start))
        except Exception as exc:
            return f"Error: wikipedia_page failed: {exc}"
