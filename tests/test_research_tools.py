"""Offline tests for the web-research agent tools.

Everything network-facing is stubbed: DNS resolution is replaced so the SSRF
guard can be exercised against loopback/private/metadata addresses, and the
Brave call is replaced so only the request/response contract is tested.
"""

import json
import socket
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402 — binds engine roots + loads talos_src
import src.auth_keys  # noqa: E402 — the patched key lookup target
from talos_src.core.agent.tools import research_tools as rt  # noqa: E402

PUBLIC_ADDRESS = "93.184.216.34"


def _resolver(*addresses):
    def _getaddrinfo(host, port, *args, **kwargs):
        family = socket.AF_INET6 if ":" in addresses[0] else socket.AF_INET
        return [(family, socket.SOCK_STREAM, 6, "", (address, port, 0, 0)
                 if family == socket.AF_INET6 else (address, port))
                for address in addresses]
    return _getaddrinfo


# ── SSRF guard ──────────────────────────────────────────────────────────────

@pytest.mark.parametrize("url", [
    "ftp://example.com/file",
    "file:///etc/passwd",
    "gopher://example.com/",
    "https://user:pass@example.com/",
    "http://localhost/",
    "http://metadata.google.internal/",
    "http://router.internal/",
    "http:///no-host",
])
def test_public_url_guard_rejects_unsafe_shapes(url):
    with pytest.raises(ValueError):
        rt._assert_public_url(url)


@pytest.mark.parametrize("address", [
    "127.0.0.1",
    "10.1.2.3",
    "172.16.5.4",
    "192.168.1.10",
    "169.254.169.254",  # cloud metadata
    "::1",
    "fe80::1",
])
def test_public_url_guard_rejects_non_global_addresses(
        monkeypatch, address):
    monkeypatch.setattr(rt.socket, "getaddrinfo", _resolver(address))
    with pytest.raises(ValueError, match="non-public address|refusing"):
        rt._assert_public_url("https://example.com/page")


def test_public_url_guard_accepts_a_global_address(monkeypatch):
    monkeypatch.setattr(rt.socket, "getaddrinfo", _resolver(PUBLIC_ADDRESS))
    rt._assert_public_url("https://example.com/page")  # must not raise


def test_public_url_guard_rejects_when_any_answer_is_private(monkeypatch):
    """A split answer (public + private) must fail closed."""
    monkeypatch.setattr(rt.socket, "getaddrinfo",
                        _resolver(PUBLIC_ADDRESS, "127.0.0.1"))
    with pytest.raises(ValueError):
        rt._assert_public_url("https://example.com/page")


def test_public_url_guard_reports_resolution_failure(monkeypatch):
    def _fail(*args, **kwargs):
        raise socket.gaierror("no such host")

    monkeypatch.setattr(rt.socket, "getaddrinfo", _fail)
    with pytest.raises(ValueError, match="could not resolve"):
        rt._assert_public_url("https://no-such-host.example/")


# ── HTML extraction ─────────────────────────────────────────────────────────

def test_html_to_text_keeps_content_and_drops_chrome():
    html = """
    <html><head><title>Works</title><style>body{}</style></head><body>
      <nav>navigation junk</nav>
      <main>
        <h1>List of works</h1>
        <p>Some <b>bold</b> prose.</p>
        <table>
          <tr><th>M.</th><th>Title</th></tr>
          <tr><td>19</td><td>Pavane</td></tr>
        </table>
        <ul><li>First work</li><li>Second work</li></ul>
      </main>
      <footer>footer junk</footer>
    </body></html>
    """
    text = rt._html_to_text(html)
    assert "List of works" in text
    assert "Some bold prose." in text
    assert "M. | Title" in text
    assert "19 | Pavane" in text
    assert "First work" in text
    assert "navigation junk" not in text
    assert "footer junk" not in text
    assert "body{}" not in text


def test_html_title_strips_markup():
    assert rt._html_title(
        "<html><head><title>  Ravel   works </title></head></html>"
    ) == "Ravel works"


# ── Brave search ────────────────────────────────────────────────────────────

class _DummyResponse:
    def __init__(self, payload, status_code=200):
        self._payload = payload
        self.status_code = status_code
        self.headers = {}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self):
        return self._payload


def test_brave_search_without_key_returns_actionable_error(monkeypatch):
    monkeypatch.setattr(src.auth_keys, "resolve_api_key",
                        lambda *args, **kwargs: "")
    result = rt.WebSearchTool().run(user="u", project="p", query="Ravel")
    assert result.startswith("Error:")
    assert "BRAVE_API_KEY" in result
    assert "Client Key Enclave" in result


def test_brave_search_parses_results_and_sends_the_key(monkeypatch):
    monkeypatch.setattr(src.auth_keys, "resolve_api_key",
                        lambda user, name: "brave-secret"
                        if name == "BRAVE_API_KEY" else "")
    captured = {}

    def _get(url, params=None, headers=None, timeout=None):
        captured.update(url=url, params=params, headers=headers)
        return _DummyResponse({"web": {"results": [
            {"title": "Ravel <b>works</b>", "url": "https://example.com/a",
             "description": "A <i>catalogue</i>."},
            {"title": "No URL", "description": "dropped"},
        ]}})

    monkeypatch.setattr(rt.requests, "get", _get)
    payload = json.loads(rt.WebSearchTool().run(
        user="u", project="p", query="Ravel works", max_results=3))

    assert payload["ok"] is True
    assert payload["results"] == [{
        "title": "Ravel works",
        "url": "https://example.com/a",
        "description": "A catalogue.",
    }]
    assert captured["url"] == "https://api.search.brave.com/res/v1/web/search"
    assert captured["headers"]["X-Subscription-Token"] == "brave-secret"
    assert captured["params"]["q"] == "Ravel works"
    assert captured["params"]["count"] == 3


def test_brave_search_reports_rejected_key(monkeypatch):
    monkeypatch.setattr(src.auth_keys, "resolve_api_key",
                        lambda *args, **kwargs: "stale")
    monkeypatch.setattr(rt.requests, "get",
                        lambda *args, **kwargs: _DummyResponse({}, 401))
    result = rt.WebSearchTool().run(user="u", project="p", query="x")
    assert "401" in result
    assert "BRAVE_API_KEY" in result


# ── Wikipedia search contract ──────────────────────────────────────────────

def test_wikipedia_search_retries_a_rate_limit(monkeypatch):
    """A transient 429 must not surface as 'cannot browse'."""
    limited = _DummyResponse({}, 429)
    limited.headers = {"Retry-After": "0"}
    responses = [
        limited,
        _DummyResponse({"query": {"search": [
            {"title": "Ravel", "snippet": "composer"},
        ]}}),
    ]
    calls, sleeps = [], []
    monkeypatch.setattr(rt.requests, "get",
                        lambda *args, **kwargs: (calls.append(1),
                                                 responses.pop(0))[1])
    monkeypatch.setattr(rt.time, "sleep", sleeps.append)

    payload = rt._wikipedia_search("Ravel", 1)

    assert len(calls) == 2
    assert sleeps == [0.0]
    assert payload["results"][0]["title"] == "Ravel"


def test_wikipedia_search_builds_article_urls(monkeypatch):
    def _get(url, params=None, headers=None, timeout=None):
        assert params["list"] == "search"
        assert headers["User-Agent"].startswith("TalosStudio/")
        return _DummyResponse({"query": {"search": [
            {"title": "List of compositions by Maurice Ravel",
             "snippet": "The <span>works</span> of Ravel"},
        ]}})

    monkeypatch.setattr(rt.requests, "get", _get)
    payload = rt._wikipedia_search("Ravel list of compositions", 5)
    assert payload["results"][0]["url"] == (
        "https://en.wikipedia.org/wiki/"
        "List_of_compositions_by_Maurice_Ravel")
    assert payload["results"][0]["snippet"] == "The works of Ravel"
