"""Parliament tools against a real local HTTP server and recorded fixtures.

No request is mocked at the string level: every client under test speaks HTTP
to a ``ThreadingHTTPServer`` that serves the real responses captured from
``diafaneia.hellenicparliament.gr`` and the archived plenary search page. The
negative paths (bad dates, unknown types, a foreign redirect, a 429, a 504,
an HTML error body, a missing ``pdftotext``) each have to produce a deliberate
error or warning.

The fixtures in ``tests/fixtures/parliament`` are genuine captures:
``documents_search_psyxologon.json`` (38 records for a Greek query),
``documents_ada_01-0aib.json`` (a single ADA), ``document_types.json`` (113
types), ``attachment_01-0aib.pdf`` (the record's attachment, whose SHA-256
matches the metadata), and ``sessions_page.html`` (a 91 KB Wayback snapshot of
the plenary search page, with its original links intact).
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
import threading
import zipfile
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import parse_qs, urlparse

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402 — binds the engine roots and loads talos_src
from app import talos_src  # noqa: E402

parliament_tools = talos_src.core.agent.tools.parliament_tools
from talos_src.core.parliament import documents  # noqa: E402
from talos_src.core.parliament.sessions import (  # noqa: E402
    ParliamentParseError,
    ParliamentUnavailable,
    PlenarySessionClient,
    parse_session_search_page,
    parse_session_search_summary,
)
from talos_src.core.parliament.transparency import (  # noqa: E402
    TransparencyClient,
)

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "parliament"
PDF_BYTES = (FIXTURES / "attachment_01-0aib.pdf").read_bytes()
PDF_SHA = hashlib.sha256(PDF_BYTES).hexdigest().upper()
PDF_NAME = "Πρόσκληση προς τα μέλη της ΔτΠ.pdf"
ADA_JSON = (FIXTURES / "documents_ada_01-0aib.json").read_bytes()
SEARCH_JSON = (FIXTURES / "documents_search_psyxologon.json").read_bytes()
TYPES_JSON = (FIXTURES / "document_types.json").read_bytes()
SESSIONS_HTML = (FIXTURES / "sessions_page.html").read_bytes()
GENERIC_SEARCH_JSON = json.dumps({
    "Data": [{
        "ID": "00000000-0000-0000-0000-000000000001",
        "ADA": "0Ζ-033Ζ",
        "Subject": "unrelated record",
        "Attachment": {},
    }],
    "TotalRecords": 1,
    "TotalPages": 1,
    "PageNo": 1,
    "PageSize": 10,
}, ensure_ascii=False).encode("utf-8")


class Response:
    def __init__(self, status=200, body=b"", headers=None):
        self.status = status
        self.body = body.encode("utf-8") if isinstance(body, str) else body
        self.headers = dict(headers or {})


@contextmanager
def serve(responder):
    """Run a real HTTP server; yield ``(base_url, request_paths)``."""
    seen = []

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self):  # noqa: N802 — stdlib name
            seen.append(self.path)
            result = responder(self.path, seen)
            if not isinstance(result, Response):
                result = Response(body=result)
            self.send_response(result.status)
            headers = dict(result.headers)
            headers.setdefault("Content-Length", str(len(result.body)))
            for key, value in headers.items():
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(result.body)

        def log_message(self, *args):  # keep pytest output clean
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", seen
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def query_of(path: str):
    return parse_qs(urlparse(path).query)


def transparency_responder(path: str, seen):
    query = query_of(path)
    q = (query.get("q") or [""])[0]
    if q == "document-types":
        return Response(body=TYPES_JSON,
                        headers={"Content-Type": "application/json"})
    if q == "documents":
        body = ADA_JSON if query.get("ada") else SEARCH_JSON
        return Response(body=body,
                        headers={"Content-Type": "application/json"})
    if q == "fetch-file":
        disposition = ("attachment; filename*=UTF-8''"
                       + "".join(f"%{byte:02X}" for byte in
                                 PDF_NAME.encode("utf-8")))
        return Response(body=PDF_BYTES, headers={
            "Content-Type": "application/pdf",
            "Content-Disposition": disposition,
        })
    return Response(status=404, body=b"not found")


def local_client(base: str) -> TransparencyClient:
    return TransparencyClient(base_url=base, timeout=5,
                              allowed_hosts=("127.0.0.1",))


# ---------------------------------------------------------------------------
# Client: search, ADA lookup, date/type validation
# ---------------------------------------------------------------------------

def test_search_documents_sends_filters_and_parses_real_fixture():
    with serve(transparency_responder) as (base, seen):
        client = local_client(base)
        data = client.search_documents(
            query="ψυχολόγων", date_from="2024-12-01",
            date_to="2024-12-31", page=2, page_size=3)
        assert data["TotalRecords"] == 38
        assert len(data["Data"]) == 3
        query = query_of(seen[0])
        assert query["freetext"] == ["ψυχολόγων"]
        assert query["datefrom"] == ["01/12/2024"]
        assert query["dateto"] == ["31/12/2024"]
        assert query["pageNo"] == ["2"]
        assert query["pageSize"] == ["3"]
        summary = client.summarize_document(data["Data"][0])
        assert summary["ada"] == "0Ζ-033Ζ"
        assert summary["publish_date"] == "2014-12-19"


def test_ada_lookup_matches_the_exact_record():
    with serve(transparency_responder) as (base, seen):
        client = local_client(base)
        record = client.document_by_ada("01-0ΑΙΒ")
        assert record is not None
        assert record["ADA"] == "01-0ΑΙΒ"
        assert query_of(seen[0])["ada"] == ["01-0ΑΙΒ"]


def test_ada_lookup_against_server_with_unrelated_rows():
    """If the API ignored the ADA, an exact-match requirement returns None."""
    with serve(lambda path, seen: Response(
            body=GENERIC_SEARCH_JSON,
            headers={"Content-Type": "application/json"})) as (base, _):
        assert local_client(base).document_by_ada("01-0ΑΙΒ") is None


def test_document_type_resolves_exact_title_and_rejects_ambiguity():
    with serve(transparency_responder) as (base, seen):
        client = local_client(base)
        resolved = client.resolve_document_type(
            "ιε) εκθέσεις της Επιστημονικής Υπηρεσίας της Βουλής")
        assert resolved == "73db33f2-b6d1-4104-a4a1-a29500aa06b7"
        with pytest.raises(ValueError, match="ambiguous"):
            client.resolve_document_type("πράξεις")
        with pytest.raises(ValueError, match="unknown document type"):
            client.resolve_document_type("no such type xyz")
        # Only the taxonomy was fetched; no document search was attempted.
        assert all(query_of(path).get("q") == ["document-types"]
                   for path in seen)


def test_invalid_date_is_rejected_before_any_request():
    with serve(transparency_responder) as (base, seen):
        client = local_client(base)
        with pytest.raises(ValueError, match="invalid date"):
            client.search_documents(date_from="2015-13-40")
        with pytest.raises(ValueError, match="is after"):
            client.search_documents(date_from="2024-12-31",
                                    date_to="2024-12-01")
        assert seen == []


# ---------------------------------------------------------------------------
# Downloads, SHA-256 and extraction
# ---------------------------------------------------------------------------

def _pdf_responder(path, seen):
    return transparency_responder(path, seen)


def test_fetch_pdf_verifies_sha_and_extracts_greek_text(tmp_path):
    with serve(_pdf_responder) as (base, seen):
        client = local_client(base)
        fetched = client.fetch_url(
            f"{base}/api.ashx?q=fetch-file&id=3864a7e1")
        assert fetched.content == PDF_BYTES
        assert fetched.filename == PDF_NAME
        assert fetched.content_type == "application/pdf"

        saved = documents.save_document(
            tmp_path, slug="01-0ΑΙΒ", filename=fetched.filename,
            content=fetched.content, source_url=fetched.url,
            expected_sha256=PDF_SHA, content_type=fetched.content_type)
        assert saved.sha256 == PDF_SHA
        assert saved.file_path.read_bytes() == PDF_BYTES
        assert saved.warning == ""
        if shutil.which("pdftotext"):
            assert "ΔΙΑΣΚΕΨΗ ΤΩΝ ΠΡΟΕΔΡΩΝ" in saved.text
            assert saved.text_path is not None
            assert saved.text_path.read_text(encoding="utf-8") == saved.text
        metadata = json.loads(saved.metadata_path.read_text(encoding="utf-8"))
        assert metadata["sha256_verified"] is True
        assert metadata["bytes"] == len(PDF_BYTES)
        assert metadata["source_url"].startswith(base + "/api.ashx")
        assert len(seen) == 1


def test_hash_mismatch_refuses_to_save_anything(tmp_path):
    with serve(_pdf_responder) as (base, _):
        fetched = local_client(base).fetch_url(
            f"{base}/api.ashx?q=fetch-file&id=3864a7e1")
        with pytest.raises(documents.HashMismatchError, match="SHA-256"):
            documents.save_document(
                tmp_path, slug="01-0ΑΙΒ", filename=fetched.filename,
                content=fetched.content, source_url=fetched.url,
                expected_sha256="0" * 64)
        directory = tmp_path / "sources" / "parliament" / "01-0ΑΙΒ"
        assert list(directory.iterdir()) == []


def test_missing_pdftotext_is_a_warning_not_silent_success(tmp_path,
                                                           monkeypatch):
    monkeypatch.setattr(documents.shutil, "which", lambda _name: None)
    saved = documents.save_document(
        tmp_path, slug="01-0ΑΙΒ", filename=PDF_NAME, content=PDF_BYTES,
        source_url="https://diafaneia.hellenicparliament.gr/api.ashx",
        expected_sha256=PDF_SHA, content_type="application/pdf")
    assert saved.file_path.read_bytes() == PDF_BYTES
    assert saved.text == ""
    assert saved.text_path is None
    assert "pdftotext is not installed" in saved.warning
    metadata = json.loads(saved.metadata_path.read_text(encoding="utf-8"))
    assert metadata["text_extracted"] is False
    assert "pdftotext" in metadata["warning"]


def test_docx_extraction_reads_real_ooxml_package(tmp_path):
    path = tmp_path / "transcript.docx"
    xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/'
        'wordprocessingml/2006/main"><w:body>'
        '<w:p><w:r><w:t>Συνεδρίαση Ολομέλειας</w:t></w:r></w:p>'
        '<w:p><w:r><w:t>Πρακτικά </w:t></w:r>'
        '<w:r><w:t>15 Ιουλίου 2015</w:t></w:r></w:p>'
        '</w:body></w:document>'
    )
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("word/document.xml", xml)
    text, warning = documents.extract_text(path)
    assert warning == ""
    assert text == "Συνεδρίαση Ολομέλειας\nΠρακτικά 15 Ιουλίου 2015"


def test_html_and_json_bodies_are_refused_not_saved():
    with serve(lambda path, seen: Response(
            body="<html><body>Access denied</body></html>",
            headers={"Content-Type": "text/html"})) as (base, _):
        with pytest.raises(talos_src.core.parliament.ParliamentAPIError,
                           match="instead of a document"):
            local_client(base).fetch_url(f"{base}/api.ashx?q=fetch-file")


def test_http_error_on_attachment_is_reported():
    with serve(lambda path, seen: Response(status=404, body="missing")
               ) as (base, _):
        with pytest.raises(talos_src.core.parliament.ParliamentAPIError) as err:
            local_client(base).fetch_url(f"{base}/api.ashx?q=fetch-file")
        assert err.value.status == 404


def test_foreign_host_and_credentials_are_refused_before_connecting():
    client = TransparencyClient()
    with pytest.raises(ValueError, match="only Hellenic Parliament hosts"):
        client.fetch_url("https://example.com/document.pdf")
    with pytest.raises(ValueError, match="credentials"):
        client.fetch_url("https://user:pass@www.hellenicparliament.gr/x.pdf")
    with pytest.raises(ValueError, match="http"):
        client.fetch_url("file:///etc/passwd")


def test_redirect_to_a_foreign_host_is_refused():
    with serve(lambda path, seen: Response(
            status=302, headers={"Location": "https://example.com/x.pdf"})
    ) as (base, seen):
        with pytest.raises(ValueError, match="only Hellenic Parliament hosts"):
            local_client(base).fetch_url(f"{base}/api.ashx?q=fetch-file")
        assert len(seen) == 1


def test_redirect_to_the_same_host_is_followed():
    def responder(path, seen):
        if urlparse(path).path.endswith("/start"):
            return Response(status=302, headers={"Location": "/file.pdf"})
        return Response(body=b"%PDF-1.4 real bytes",
                        headers={"Content-Type": "application/pdf"})

    with serve(responder) as (base, seen):
        fetched = local_client(base).fetch_url(f"{base}/start")
        assert fetched.content.startswith(b"%PDF")
        assert [urlparse(path).path for path in seen] == ["/start",
                                                          "/file.pdf"]


def test_rate_limit_is_retried_then_succeeds():
    def responder(path, seen):
        if len(seen) == 1:
            return Response(status=429, headers={"Retry-After": "0"})
        return Response(body=ADA_JSON,
                        headers={"Content-Type": "application/json"})

    with serve(responder) as (base, seen):
        record = local_client(base).document_by_ada("01-0ΑΙΒ")
        assert record["ADA"] == "01-0ΑΙΒ"
        assert len(seen) == 2


def test_permanent_rate_limit_raises_after_retries():
    with serve(lambda path, seen: Response(
            status=429, headers={"Retry-After": "0"})) as (base, seen):
        with pytest.raises(talos_src.core.parliament.ParliamentAPIError) as err:
            local_client(base).search_documents(query="x")
        assert err.value.status == 429
        assert len(seen) == 3


# ---------------------------------------------------------------------------
# Session archive
# ---------------------------------------------------------------------------

def test_session_page_parser_uses_the_archived_real_page():
    records = parse_session_search_page(
        SESSIONS_HTML.decode("utf-8"), max_results=3)
    assert len(records) == 3
    first = records[0]
    assert first.session_date == "07/09/2026"
    assert first.session_id.startswith("2d9192f0") or "-" in first.session_id
    assert "Συνεδρίαση Ολομέλειας" in first.session_title
    assert first.session_details_url.startswith(
        "https://www.hellenicparliament.gr/")
    transcript = first.pdf_transcript_url or first.txt_transcript_url
    assert transcript
    assert transcript.startswith("https://www.hellenicparliament.gr/")


def test_session_search_sends_the_reference_query_and_parses_rows():
    with serve(lambda path, seen: Response(
            body=SESSIONS_HTML,
            headers={"Content-Type": "text/html; charset=utf-8"})) as (base,
                                                                      seen):
        client = PlenarySessionClient(base_url=base, timeout=5)
        records = client.search_sessions(
            date_from="15/07/2015", date_to="16/07/2015",
            keyword="Επείγουσες ρυθμίσεις", max_results=8,
            deep_scrape=False)
        assert len(records) == 8
        query = query_of(seen[0])
        assert query["search"] == ["on"]
        assert query["DateFrom"] == ["15/07/2015"]
        assert query["DateTo"] == ["16/07/2015"]
        assert query["Keywords"] == ["Επείγουσες ρυθμίσεις"]
        assert query["SortBy"] == ["SessionDate"]
        assert query["SortDirection"] == ["desc"]


def test_session_search_504_is_a_deliberate_outage():
    with serve(lambda path, seen: Response(status=504, body="gateway timeout")
               ) as (base, _):
        client = PlenarySessionClient(base_url=base, timeout=5)
        with pytest.raises(ParliamentUnavailable, match="HTTP 504"):
            client.search_sessions(date_from="15/07/2015",
                                   date_to="16/07/2015", deep_scrape=False)


def test_session_search_unreachable_host_is_a_deliberate_outage():
    client = PlenarySessionClient(base_url="http://127.0.0.1:1", timeout=1)
    with pytest.raises(ParliamentUnavailable, match="did not respond"):
        client.search_sessions(date_from="15/07/2015", deep_scrape=False)


def test_session_search_results_page_with_no_rows_is_an_empty_result():
    page = ('<html><body><form><input name="DateFrom"></form>'
            '<p>Δεν βρέθηκαν συνεδριάσεις</p></body></html>')
    with serve(lambda path, seen: Response(
            body=page, headers={"Content-Type": "text/html; charset=utf-8"})
    ) as (base, _):
        client = PlenarySessionClient(base_url=base, timeout=5)
        assert client.search_sessions(date_from="15/07/2015",
                                      deep_scrape=False) == []


def test_session_search_non_results_html_is_a_parse_error_not_empty():
    with serve(lambda path, seen: Response(
            body="<html><body>Access denied</body></html>",
            headers={"Content-Type": "text/html"})) as (base, _):
        client = PlenarySessionClient(base_url=base, timeout=5)
        with pytest.raises(ParliamentParseError, match="not a session-results"):
            client.search_sessions(date_from="15/07/2015", deep_scrape=False)


# ---------------------------------------------------------------------------
# Agent tools
# ---------------------------------------------------------------------------

def test_search_documents_tool_returns_compact_json_under_the_cap():
    with serve(transparency_responder) as (base, _):
        client = local_client(base)
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(parliament_tools, "_transparency_client",
                          lambda: client)
            result = parliament_tools.ParliamentSearchDocumentsTool().run(
                "u", "p", query="ψυχολόγων", page_size=3)
        assert len(result) <= 4000
        payload = json.loads(result)
        assert payload["ok"] is True
        assert payload["returned"] == 3
        assert payload["total_records"] == 38
        attachment_url = payload["documents"][0]["attachment_url"]
        assert urlparse(attachment_url).path == "/api.ashx"
        assert query_of(attachment_url)["q"] == ["fetch-file"]


def test_search_documents_tool_reports_invalid_date_without_a_request():
    result = parliament_tools.ParliamentSearchDocumentsTool().run(
        "u", "p", date_from="2015-13-40")
    payload = json.loads(result)
    assert payload["ok"] is False
    assert "invalid date" in payload["error"]


def test_get_document_tool_saves_verifies_and_pages_from_cache(tmp_path):
    with serve(transparency_responder) as (base, seen):
        client = local_client(base)
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(parliament_tools, "_transparency_client",
                          lambda: client)
            patch.setattr(parliament_tools, "_project_dir",
                          lambda user, project: tmp_path)
            tool = parliament_tools.ParliamentGetDocumentTool()
            first = json.loads(tool.run("u", "p", ada="01-0ΑΙΒ"))
            assert first["ok"] is True
            assert first["sha256_verified"] is True
            assert first["sha256"] == PDF_SHA
            assert first["bytes"] == len(PDF_BYTES)
            assert first["document"]["ada"] == "01-0ΑΙΒ"
            assert "ΔΙΑΣΚΕΨΗ ΤΩΝ ΠΡΟΕΔΡΩΝ" in first["text"]
            saved_path = tmp_path / first["saved"]["file"]
            assert saved_path.read_bytes() == PDF_BYTES
            assert (tmp_path / first["saved"]["metadata"]).exists()
            requests_after_first = len(seen)

            second = json.loads(tool.run("u", "p", ada="01-0ΑΙΒ",
                                         text_start=len(first["text"])))
        assert second["ok"] is True
        assert second["cached"] is True
        assert len(seen) == requests_after_first
        assert second["sha256"] == PDF_SHA


def test_get_document_tool_pages_a_long_text_url_without_refetching(tmp_path):
    body = ("ΑΡΧΗ ΣΥΝΕΔΡΙΑΣΗΣ\n"
            + ("Η συζήτηση συνεχίζεται. " * 400)).rstrip()
    body_bytes = body.encode("utf-8")

    def responder(path, seen):
        return Response(body=body_bytes,
                        headers={"Content-Type": "text/plain; charset=utf-8",
                                 "Content-Disposition":
                                 'attachment; filename="praktika.txt"'})

    with serve(responder) as (base, seen):
        client = local_client(base)
        url = f"{base}/transcripts/2015-07-15.txt"
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(parliament_tools, "_transparency_client",
                          lambda: client)
            patch.setattr(parliament_tools, "_project_dir",
                          lambda user, project: tmp_path)
            tool = parliament_tools.ParliamentGetDocumentTool()
            first = json.loads(tool.run("u", "p", url=url))
            assert first["ok"] is True
            assert first["text_chars"] == len(body)
            assert first["next_start"] == len(first["text"])
            requests_after_first = len(seen)
            second = json.loads(tool.run(
                "u", "p", url=url, text_start=first["next_start"]))
        assert second["ok"] is True
        assert second["cached"] is True
        assert second["text_start"] == first["next_start"]
        assert len(seen) == requests_after_first
        assert second["text"] != first["text"]


def test_get_document_tool_requires_an_identifier():
    payload = json.loads(parliament_tools.ParliamentGetDocumentTool().run(
        "u", "p"))
    assert payload["ok"] is False
    assert "provide an ada" in payload["error"]


def test_get_document_tool_reports_a_missing_ada(tmp_path):
    with serve(lambda path, seen: Response(
            body=GENERIC_SEARCH_JSON,
            headers={"Content-Type": "application/json"})) as (base, _):
        client = local_client(base)
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(parliament_tools, "_transparency_client",
                          lambda: client)
            patch.setattr(parliament_tools, "_project_dir",
                          lambda user, project: tmp_path)
            result = parliament_tools.ParliamentGetDocumentTool().run(
                "u", "p", ada="01-0ΑΙΒ")
        payload = json.loads(result)
        assert payload["ok"] is False
        assert "no transparency record" in payload["error"]


def test_search_sessions_tool_reports_the_outage_as_ok_false():
    with serve(lambda path, seen: Response(status=504, body="down")) as (base,
                                                                        _):
        client = PlenarySessionClient(base_url=base, timeout=5)
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(parliament_tools, "_sessions_client",
                          lambda: client)
            result = parliament_tools.ParliamentSearchSessionsTool().run(
                "u", "p", date_from="15/07/2015", date_to="16/07/2015",
                keyword="Επείγουσες ρυθμίσεις", deep_scrape=False)
        payload = json.loads(result)
        assert payload["ok"] is False
        assert "HTTP 504" in payload["error"]


def test_search_sessions_tool_returns_under_the_cap():
    with serve(lambda path, seen: Response(
            body=SESSIONS_HTML,
            headers={"Content-Type": "text/html; charset=utf-8"})) as (base,
                                                                      _):
        client = PlenarySessionClient(base_url=base, timeout=5)
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(parliament_tools, "_sessions_client",
                          lambda: client)
            result = parliament_tools.ParliamentSearchSessionsTool().run(
                "u", "p", date_from="15/07/2015", date_to="16/07/2015",
                keyword="Επείγουσες ρυθμίσεις", max_results=20,
                deep_scrape=False)
        assert len(result) <= 4000
        payload = json.loads(result)
        assert payload["ok"] is True
        assert payload["count"] >= 8
        assert payload["returned"] <= payload["count"]
        assert payload["sessions"][0]["session_id"]
        assert payload["sessions"][0]["txt_url"].startswith(
            "https://www.hellenicparliament.gr/")


def test_session_date_validation_rejects_an_inverted_window():
    result = parliament_tools.ParliamentSearchSessionsTool().run(
        "u", "p", date_from="16/07/2015", date_to="15/07/2015")
    payload = json.loads(result)
    assert payload["ok"] is False
    assert "is after" in payload["error"]


def test_tool_schemas_are_registered():
    registry = talos_src.core.agent.registry.TOOL_REGISTRY
    for name in ("parliament_search_documents", "parliament_get_document",
                 "parliament_search_sessions", "parliament_search_transcript"):
        spec = registry._tools[name].to_openai_tool()
        assert spec["function"]["name"] == name
        assert spec["function"]["description"]
        assert spec["function"]["parameters"]["type"] == "object"


# ---------------------------------------------------------------------------
# Streaming downloads: 100 MB ceiling, disk writes, no partial files
# ---------------------------------------------------------------------------

def test_fetch_url_to_file_streams_pdf_and_reports_digest(tmp_path):
    with serve(_pdf_responder) as (base, _):
        client = local_client(base)
        target = tmp_path / "download.part"
        fetched = client.fetch_url_to_file(
            f"{base}/api.ashx?q=fetch-file&id=3864a7e1", target)
        assert fetched.path == target
        assert fetched.size == len(PDF_BYTES)
        assert fetched.sha256 == PDF_SHA
        assert fetched.filename == PDF_NAME
        assert fetched.content_type == "application/pdf"
        assert fetched.wayback is False
        assert target.read_bytes() == PDF_BYTES
        assert list(tmp_path.iterdir()) == [target]


def test_fetch_url_to_file_enforces_the_limit_and_removes_partial(tmp_path):
    body = b"x" * 5000
    with serve(lambda path, seen: Response(
            body=body, headers={"Content-Type": "application/pdf"})
    ) as (base, _):
        client = TransparencyClient(
            base_url=base, timeout=5, allowed_hosts=("127.0.0.1",),
            max_download_bytes=1024)
        target = tmp_path / "download.part"
        with pytest.raises(talos_src.core.parliament.ParliamentAPIError,
                           match="limit"):
            client.fetch_url_to_file(f"{base}/big.pdf", target)
        assert not target.exists()
        assert list(tmp_path.iterdir()) == []


def test_fetch_url_to_file_refuses_html_and_leaves_nothing(tmp_path):
    with serve(lambda path, seen: Response(
            body="<html><body>Access denied</body></html>",
            headers={"Content-Type": "text/html"})) as (base, _):
        with pytest.raises(talos_src.core.parliament.ParliamentAPIError,
                           match="instead of a document"):
            local_client(base).fetch_url_to_file(
                f"{base}/api.ashx?q=fetch-file", tmp_path / "x.pdf")
        assert list(tmp_path.iterdir()) == []


def test_fetch_url_to_file_refuses_a_foreign_redirect(tmp_path):
    with serve(lambda path, seen: Response(
            status=302, headers={"Location": "https://example.com/x.pdf"})
    ) as (base, seen):
        with pytest.raises(ValueError, match="only Hellenic Parliament hosts"):
            local_client(base).fetch_url_to_file(
                f"{base}/api.ashx?q=fetch-file", tmp_path / "x.pdf")
        assert len(seen) == 1
        assert list(tmp_path.iterdir()) == []


def test_fetch_url_to_file_refuses_a_foreign_host_before_connecting(tmp_path):
    client = TransparencyClient()
    with pytest.raises(ValueError, match="only Hellenic Parliament hosts"):
        client.fetch_url_to_file("https://example.com/x.pdf",
                                 tmp_path / "x.pdf")
    assert list(tmp_path.iterdir()) == []


def test_fetch_url_to_file_refuses_an_empty_body(tmp_path):
    with serve(lambda path, seen: Response(
            body=b"", headers={"Content-Type": "application/pdf"})
    ) as (base, _):
        with pytest.raises(talos_src.core.parliament.ParliamentAPIError,
                           match="empty body"):
            local_client(base).fetch_url_to_file(
                f"{base}/empty.pdf", tmp_path / "x.pdf")
        assert list(tmp_path.iterdir()) == []


# ---------------------------------------------------------------------------
# save_document from a downloaded file
# ---------------------------------------------------------------------------

def test_save_document_from_source_path_verifies_and_moves(tmp_path):
    incoming = tmp_path / "incoming.part"
    incoming.write_bytes(PDF_BYTES)
    saved = documents.save_document(
        tmp_path, slug="01-0ΑΙΒ", filename=PDF_NAME, source_path=incoming,
        source_url="https://diafaneia.hellenicparliament.gr/api.ashx",
        expected_sha256=PDF_SHA, content_type="application/pdf")
    assert saved.sha256 == PDF_SHA
    assert saved.size == len(PDF_BYTES)
    assert saved.file_path.read_bytes() == PDF_BYTES
    assert not incoming.exists()
    metadata = json.loads(saved.metadata_path.read_text(encoding="utf-8"))
    assert metadata["sha256_verified"] is True


def test_save_document_from_source_path_refuses_hash_mismatch(tmp_path):
    incoming = tmp_path / "incoming.part"
    incoming.write_bytes(PDF_BYTES)
    with pytest.raises(documents.HashMismatchError, match="SHA-256"):
        documents.save_document(
            tmp_path, slug="01-0ΑΙΒ", filename=PDF_NAME,
            source_path=incoming,
            source_url="https://diafaneia.hellenicparliament.gr/api.ashx",
            expected_sha256="0" * 64, content_type="application/pdf")
    assert incoming.exists()
    directory = tmp_path / "sources" / "parliament" / "01-0ΑΙΒ"
    assert not directory.exists() or list(directory.iterdir()) == []


# ---------------------------------------------------------------------------
# Legacy .doc extraction through LibreOffice
# ---------------------------------------------------------------------------

def test_legacy_doc_extraction_reads_the_real_2015_transcript():
    text, warning = documents.extract_text(FIXTURES / "es150715.doc")
    assert warning == ""
    # 400 640 UTF-8 bytes convert to ~220 k Greek characters; the point is the
    # whole transcript, not a stub or a table of contents alone.
    assert len(text) > 200_000
    assert "ΠΙΝΑΚΑΣ ΠΕΡΙΕΧΟΜΕΝΩΝ" in text[:200]
    assert "﻿" not in text[:1]


def test_legacy_doc_without_libreoffice_is_a_warning(tmp_path, monkeypatch):
    monkeypatch.setattr(documents.shutil, "which", lambda _name: None)
    path = tmp_path / "transcript.doc"
    path.write_bytes(b"\xd0\xcf\x11\xe0 fake word file")
    text, warning = documents.extract_text(path)
    assert text == ""
    assert "LibreOffice" in warning or "soffice" in warning
    assert path.read_bytes() == b"\xd0\xcf\x11\xe0 fake word file"


# ---------------------------------------------------------------------------
# Wayback: dynamic CDX resolution, scoped fallback
# ---------------------------------------------------------------------------

def test_wayback_resolver_builds_a_raw_snapshot_from_cdx():
    from talos_src.core.parliament.wayback import WaybackResolver

    original = "https://www.hellenicparliament.gr/UserFiles/x/es20150715.pdf"
    rows = [
        ["timestamp", "original", "statuscode", "mimetype", "length"],
        ["20190710210411", original, "200", "application/pdf", "8402268"],
    ]
    with serve(lambda path, seen: Response(
            body=json.dumps(rows),
            headers={"Content-Type": "application/json"})) as (base, seen):
        resolver = WaybackResolver(
            cdx_url=f"{base}/cdx", timeout=5,
            allowed_hosts=("hellenicparliament.gr",), retry_delay=0)
        snapshot = resolver.snapshot_for(original)
        assert snapshot is not None
        assert snapshot.timestamp == "20190710210411"
        assert snapshot.original == original
        assert snapshot.url == (
            f"https://web.archive.org/web/20190710210411id_/{original}")
        query = query_of(seen[0])
        assert query["url"] == [original]
        assert query["output"] == ["json"]
        assert query["filter"] == ["statuscode:200"]


def test_wayback_resolver_returns_none_when_no_snapshot_matches():
    from talos_src.core.parliament.wayback import WaybackResolver

    rows = [["timestamp", "original", "statuscode", "mimetype", "length"]]
    with serve(lambda path, seen: Response(
            body=json.dumps(rows),
            headers={"Content-Type": "application/json"})) as (base, _):
        resolver = WaybackResolver(cdx_url=f"{base}/cdx", timeout=5,
                                   retry_delay=0)
        assert resolver.snapshot_for(
            "https://www.hellenicparliament.gr/x.pdf") is None


def test_wayback_resolver_rejects_a_foreign_host_before_any_request():
    from talos_src.core.parliament.wayback import WaybackResolver

    resolver = WaybackResolver(cdx_url="http://127.0.0.1:1/cdx", timeout=1)
    with pytest.raises(ValueError, match="only Hellenic Parliament hosts"):
        resolver.snapshot_for("https://example.com/x.pdf")


def test_wayback_resolver_retries_a_rate_limit():
    from talos_src.core.parliament.wayback import WaybackResolver

    original = "https://www.hellenicparliament.gr/UserFiles/x/x.pdf"
    rows = [
        ["timestamp", "original", "statuscode", "mimetype", "length"],
        ["20190710210411", original, "200", "application/pdf", "1"],
    ]
    state = {"attempts": 0}

    def responder(path, seen):
        state["attempts"] += 1
        if state["attempts"] == 1:
            return Response(status=429, headers={"Retry-After": "0"})
        return Response(body=json.dumps(rows),
                        headers={"Content-Type": "application/json"})

    with serve(responder) as (base, _):
        resolver = WaybackResolver(cdx_url=f"{base}/cdx", timeout=5,
                                   allowed_hosts=("hellenicparliament.gr",),
                                   retry_delay=0)
        assert resolver.snapshot_for(original) is not None
        assert state["attempts"] == 2


def test_fetch_url_to_file_falls_back_to_a_wayback_snapshot(tmp_path):
    from talos_src.core.parliament.wayback import WaybackResolver

    state = {"base": ""}

    def responder(path, seen):
        parsed = urlparse(path)
        if parsed.path == "/live.pdf":
            return Response(status=504, body="down")
        if parsed.path == "/cdx":
            original = f"{state['base']}/live.pdf"
            rows = [
                ["timestamp", "original", "statuscode", "mimetype", "length"],
                ["20160405122235", original, "200", "application/pdf",
                 str(len(PDF_BYTES))],
            ]
            return Response(body=json.dumps(rows),
                            headers={"Content-Type": "application/json"})
        if parsed.path.startswith(
                "/web/20160405122235id_/http://127.0.0.1:"):
            return Response(body=PDF_BYTES,
                            headers={"Content-Type": "application/pdf"})
        return Response(status=404, body="no")

    with serve(responder) as (base, seen):
        state["base"] = base
        resolver = WaybackResolver(
            cdx_url=f"{base}/cdx", snapshot_base=f"{base}/web",
            timeout=5, allowed_hosts=("127.0.0.1",), retry_delay=0)
        client = TransparencyClient(
            base_url=base, timeout=2, allowed_hosts=("127.0.0.1",),
            wayback_resolver=resolver)
        target = tmp_path / "live.pdf"
        fetched = client.fetch_url_to_file(f"{base}/live.pdf", target)
        assert fetched.wayback is True
        assert fetched.original_url == f"{base}/live.pdf"
        assert fetched.url.startswith(f"{base}/web/20160405122235id_/")
        assert fetched.size == len(PDF_BYTES)
        assert fetched.sha256 == PDF_SHA
        assert target.read_bytes() == PDF_BYTES
        assert any("/cdx" in path for path in seen)


def test_fetch_url_to_file_without_a_resolver_does_not_use_wayback(tmp_path):
    with serve(lambda path, seen: Response(status=504, body="down")) as (base,
                                                                        _):
        client = local_client(base)
        with pytest.raises(talos_src.core.parliament.ParliamentAPIError,
                           match="504"):
            client.fetch_url_to_file(f"{base}/live.pdf", tmp_path / "x.pdf")


def test_fetch_url_to_file_reports_a_missing_wayback_snapshot(tmp_path):
    from talos_src.core.parliament.wayback import WaybackResolver

    empty = [["timestamp", "original", "statuscode", "mimetype", "length"]]

    def responder(path, seen):
        if urlparse(path).path == "/cdx":
            return Response(body=json.dumps(empty),
                            headers={"Content-Type": "application/json"})
        return Response(status=504, body="down")

    with serve(responder) as (base, _):
        resolver = WaybackResolver(cdx_url=f"{base}/cdx", timeout=5,
                                   allowed_hosts=("127.0.0.1",),
                                   retry_delay=0)
        client = TransparencyClient(
            base_url=base, timeout=2, allowed_hosts=("127.0.0.1",),
            wayback_resolver=resolver)
        with pytest.raises(talos_src.core.parliament.ParliamentAPIError,
                           match="No Wayback snapshot"):
            client.fetch_url_to_file(f"{base}/live.pdf", tmp_path / "x.pdf")


# ---------------------------------------------------------------------------
# Plenary archive retries and Wayback fallback
# ---------------------------------------------------------------------------

def test_session_search_retries_transient_504():
    state = {"attempts": 0}

    def responder(path, seen):
        state["attempts"] += 1
        if state["attempts"] < 3:
            return Response(status=504, body="down")
        return Response(body=SESSIONS_HTML,
                        headers={"Content-Type": "text/html; charset=utf-8"})

    with serve(responder) as (base, seen):
        client = PlenarySessionClient(base_url=base, timeout=5, retries=2,
                                      retry_delay=0)
        records = client.search_sessions(date_from="15/07/2015",
                                         deep_scrape=False)
        assert records
        assert len(seen) == 3


def test_session_search_uses_wayback_when_the_live_archive_fails():
    from talos_src.core.parliament.wayback import WaybackResolver

    state = {"base": "", "search_url": ""}

    def responder(path, seen):
        parsed = urlparse(path)
        if (parsed.path == "/Praktika/Synedriaseis-Olomeleias"
                and "search=on" in (parsed.query or "")):
            if not state["search_url"]:
                state["search_url"] = f"{state['base']}{path}"
            return Response(status=504, body="down")
        if parsed.path == "/cdx":
            rows = [
                ["timestamp", "original", "statuscode", "mimetype", "length"],
                ["20240101000000", state["search_url"], "200", "text/html",
                 "90000"],
            ]
            return Response(body=json.dumps(rows),
                            headers={"Content-Type": "application/json"})
        if (parsed.path.startswith("/web/20240101000000id_/http://127.0.0.1:")
                and parsed.path.endswith(
                    "/Praktika/Synedriaseis-Olomeleias")):
            return Response(body=SESSIONS_HTML,
                            headers={"Content-Type":
                                     "text/html; charset=utf-8"})
        return Response(status=404, body="no")

    with serve(responder) as (base, seen):
        state["base"] = base
        resolver = WaybackResolver(
            cdx_url=f"{base}/cdx", snapshot_base=f"{base}/web",
            timeout=5, allowed_hosts=("127.0.0.1",), retry_delay=0)
        client = PlenarySessionClient(
            base_url=base, timeout=2, retries=0, retry_delay=0,
            wayback_resolver=resolver)
        records = client.search_sessions(date_from="15/07/2015",
                                         deep_scrape=False)
        assert records
        assert records[0].metadata["retrieved_from_wayback"] is True


# ---------------------------------------------------------------------------
# Transcript search over a saved file
# ---------------------------------------------------------------------------

def _write_transcript(tmp_path, slug, text):
    directory = tmp_path / "sources" / "parliament" / slug
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "document.txt").write_text(text, encoding="utf-8")
    return directory


def test_search_transcript_finds_accent_and_case_variants(tmp_path):
    slug = "01-0ΑΙΒ"
    text = ("ΑΡΧΗ. Οι ψυχολόγων συζητήσεις. ΨΥΧΟΛΟΓΩΝ πάλι. "
            "ψυχολογων χωρίς τόνο.")
    _write_transcript(tmp_path, slug, text)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(parliament_tools, "_project_dir",
                      lambda user, project: tmp_path)
        result = parliament_tools.ParliamentSearchTranscriptTool().run(
            "u", "p", slug_or_ada=slug, keyword="ψυχολογων",
            max_matches=10, context_chars=20)
    payload = json.loads(result)
    assert payload["ok"] is True
    assert payload["total_matches"] == 3
    assert len(payload["matches"]) == 3
    for match in payload["matches"]:
        assert text[match["offset"]:match["offset"] + 10].lower().startswith(
            "ψυχολ")


def test_search_transcript_requires_a_saved_transcript(tmp_path):
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(parliament_tools, "_project_dir",
                      lambda user, project: tmp_path)
        result = parliament_tools.ParliamentSearchTranscriptTool().run(
            "u", "p", slug_or_ada="missing", keyword="Πρόεδρος")
    payload = json.loads(result)
    assert payload["ok"] is False
    assert "parliament_get_document" in payload["error"]


def test_search_transcript_result_fits_the_agent_cap(tmp_path):
    slug = "01-0ΑΙΒ"
    text = ("Η συζήτηση συνεχίζεται. " * 1500) + ("ψυχολόγων " * 40)
    _write_transcript(tmp_path, slug, text)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(parliament_tools, "_project_dir",
                      lambda user, project: tmp_path)
        result = parliament_tools.ParliamentSearchTranscriptTool().run(
            "u", "p", slug_or_ada=slug, keyword="ψυχολογων",
            max_matches=10, context_chars=1000)
    assert len(result) <= 4000
    payload = json.loads(result)
    assert payload["ok"] is True
    assert payload["truncated"] is True


# ---------------------------------------------------------------------------
# Tool wiring: slug, streaming limit, real transcript fixtures
# ---------------------------------------------------------------------------

def test_get_document_tool_returns_the_saved_slug(tmp_path):
    with serve(transparency_responder) as (base, _):
        client = local_client(base)
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(parliament_tools, "_transparency_client",
                          lambda: client)
            patch.setattr(parliament_tools, "_project_dir",
                          lambda user, project: tmp_path)
            payload = json.loads(
                parliament_tools.ParliamentGetDocumentTool().run(
                    "u", "p", ada="01-0ΑΙΒ"))
    assert payload["slug"] == "01-0ΑΙΒ"


def test_get_document_tool_reports_the_streaming_limit(tmp_path):
    body = b"x" * 5000
    with serve(lambda path, seen: Response(
            body=body, headers={"Content-Type": "application/pdf"})
    ) as (base, _):
        client = TransparencyClient(
            base_url=base, timeout=5, allowed_hosts=("127.0.0.1",),
            max_download_bytes=1024)
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(parliament_tools, "_transparency_client",
                          lambda: client)
            patch.setattr(parliament_tools, "_project_dir",
                          lambda user, project: tmp_path)
            payload = json.loads(
                parliament_tools.ParliamentGetDocumentTool().run(
                    "u", "p", url=f"{base}/big.pdf"))
    assert payload["ok"] is False
    assert "limit" in payload["error"]
    parliament_dir = tmp_path / "sources" / "parliament"
    if parliament_dir.exists():
        for directory in parliament_dir.iterdir():
            assert list(directory.iterdir()) == []


def test_streaming_download_handles_the_real_2015_transcripts(tmp_path):
    names = ("es20150715.pdf", "es20150814.pdf")
    expected_sizes = {
        "es20150715.pdf": 8_785_757,
        "es20150814.pdf": 43_339_981,
    }

    def responder(path, seen):
        name = Path(urlparse(path).path).name
        if name not in expected_sizes:
            return Response(status=404, body="no")
        return Response(body=(FIXTURES / name).read_bytes(),
                        headers={"Content-Type": "application/pdf"})

    with serve(responder) as (base, _):
        client = TransparencyClient(
            base_url=base, timeout=30, allowed_hosts=("127.0.0.1",))
        for name in names:
            target = tmp_path / name
            fetched = client.fetch_url_to_file(
                f"{base}/UserFiles/{name}", target)
            source = FIXTURES / name
            assert fetched.size == expected_sizes[name]
            assert fetched.size == source.stat().st_size
            assert fetched.sha256 == hashlib.sha256(
                source.read_bytes()).hexdigest().upper()
            assert target.read_bytes()[:5] == b"%PDF-"


# ---------------------------------------------------------------------------
# Corpus-oriented parser and extraction additions
# ---------------------------------------------------------------------------

def test_session_search_summary_reads_the_real_archived_page():
    summary = parse_session_search_summary(SESSIONS_HTML.decode("utf-8"))
    assert summary.total_reported == 6474
    assert summary.page_no == 1
    assert summary.pages_reported == 648


def test_session_parser_recognises_legacy_doc_and_date_variants():
    page = (
        '<html><body><table><tr>'
        '<td>10/01/2013 (πρωί)</td>'
        '<td>ΙΕ΄ ΠΕΡΙΟΔΟΣ</td><td>Α΄ Σύνοδος</td>'
        '<td>Α΄</td><td>Συνεδρίαση Α΄</td>'
        '<td><a href="/UserFiles/x/es130110.doc">αρχείο κειμένου</a></td>'
        '<td><a href="/UserFiles/x/es130110.pdf">αρχείο pdf</a></td>'
        '</tr></table></body></html>')
    records = parse_session_search_page(page)
    assert len(records) == 1
    record = records[0]
    assert record.session_date == "10/01/2013"
    assert record.metadata["session_variant"] == "(πρωί)"
    assert record.doc_transcript_url.endswith("es130110.doc")
    assert record.pdf_transcript_url.endswith("es130110.pdf")
    assert record.txt_transcript_url is None
    formats = [item["format"]
               for item in record.metadata["transcript_candidates"]]
    assert formats == ["doc", "pdf"]
    assert record.session_id.startswith("SYN_10012013_")


def test_session_page_two_sends_page_no_and_keeps_the_summary():
    with serve(lambda path, seen: Response(
            body=SESSIONS_HTML,
            headers={"Content-Type": "text/html; charset=utf-8"})) as (base,
                                                                      seen):
        client = PlenarySessionClient(base_url=base, timeout=5)
        page = client.search_sessions_page(
            date_from="01/01/2013", date_to="31/12/2013", page=2,
            max_results=10, deep_scrape=False)
        assert query_of(seen[0])["pageNo"] == ["2"]
        assert page.page_no == 2
        assert page.total_reported == 6474
        assert page.pages_reported == 648


def test_save_document_subdir_lands_under_the_year(tmp_path):
    saved = documents.save_document(
        tmp_path, slug="session-1", filename="transcript.txt",
        source_url="https://www.hellenicparliament.gr/x.txt",
        content=b"hello world\n", subdir="raw/2013", extract=True,
        ocr=False)
    assert saved.directory == (
        tmp_path / "sources" / "parliament" / "raw" / "2013" / "session-1")
    assert (saved.directory / "transcript.txt").is_file()


def test_save_document_rejects_subdir_escape(tmp_path):
    with pytest.raises(ValueError, match="subdir"):
        documents.save_document(
            tmp_path, slug="session-1", filename="transcript.txt",
            source_url="https://www.hellenicparliament.gr/x.txt",
            content=b"hello\n", subdir="../outside", extract=False)


def test_pdf_mode_raw_is_passed_to_pdftotext(monkeypatch):
    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(
            returncode=0, stdout=b"hello " * 200, stderr=b"")

    monkeypatch.setattr(documents.shutil, "which",
                        lambda name: "/usr/bin/pdftotext")
    monkeypatch.setattr(documents.subprocess, "run", fake_run)
    text, warning = documents.extract_text(
        FIXTURES / "es20150715.pdf", ocr=False, pdf_mode="raw")
    assert text.startswith("hello")
    assert warning == ""
    assert "-raw" in calls[0]
    assert "-layout" not in calls[0]


def test_ocr_disabled_reports_skipped_pages_on_the_real_2015_pdf():
    result = documents.extract_document(
        FIXTURES / "es20150715.pdf", ocr=False, pdf_mode="raw")
    assert result.ocr_skipped_pages
    assert "OCR is disabled" in result.warning
