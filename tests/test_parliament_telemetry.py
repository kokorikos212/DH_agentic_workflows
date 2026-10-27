"""Low-level telemetry emitted by the parliament document path.

The agent's telemetry cell is only useful if the work happening *inside* a
tool reports itself: the download's byte progress, ``pdftotext`` status,
scanned-page detection and the HF OCR fallback. These tests speak real HTTP to
a local server and use the genuine 2015 transcript PDFs from ``tests/fixtures``
— no string-level mocks — and assert the callback/event contract those
modules expose to the agent collector.
"""

from __future__ import annotations

import json
import subprocess
import sys
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402 — binds the engine roots and loads talos_src
from app import talos_src  # noqa: E402

from talos_src.core.agent.telemetry import (  # noqa: E402
    TelemetryCollector,
    bind_collector,
    unbind_collector,
)
from talos_src.core.parliament import documents, pdf_ocr  # noqa: E402
from talos_src.core.parliament.transparency import TransparencyClient  # noqa: E402

parliament_tools = talos_src.core.agent.tools.parliament_tools

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "parliament"
JULY_PDF = FIXTURES / "es20150715.pdf"
ATTACHMENT = FIXTURES / "attachment_01-0aib.pdf"
PDF_BYTES = ATTACHMENT.read_bytes()
PDF_NAME = "Πρόσκληση προς τα μέλη της ΔτΠ.pdf"
ADA_JSON = (FIXTURES / "documents_ada_01-0aib.json").read_bytes()
LOW_TEXT_PAGES = [11, 12, 13, 35, 36, 38, 40, 41, 42, 43, 44, 45, 46, 47,
                  48, 49, 50, 51, 52, 53, 54, 55, 56, 57]


class Response:
    def __init__(self, status=200, body=b"", headers=None):
        self.status = status
        self.body = body.encode("utf-8") if isinstance(body, str) else body
        self.headers = dict(headers or {})


@contextmanager
def serve(responder):
    """A real HTTP server; yields ``(base_url, request_paths)``."""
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


def responder(path: str, seen):
    query = parse_qs(urlparse(path).query)
    if (query.get("q") or [""])[0] == "documents":
        return Response(body=ADA_JSON,
                        headers={"Content-Type": "application/json"})
    if (query.get("q") or [""])[0] == "fetch-file":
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


def july_pages():
    raw = subprocess.run(
        ["pdftotext", "-layout", "-enc", "UTF-8", str(JULY_PDF), "-"],
        capture_output=True, check=True).stdout.decode("utf-8", "replace")
    return pdf_ocr.split_pages(raw)


# ── pdftotext / scanned-page detection ─────────────────────────────────────

def test_extract_document_reports_pdftotext_and_scanned_pages(tmp_path):
    events = []

    documents.extract_document(
        JULY_PDF, ocr=False, ocr_max_pages=1,
        ocr_cache_dir=tmp_path / "cache",
        on_event=lambda kind, label, detail:
            events.append((kind, label, dict(detail))))

    extracted = [event for event in events
                 if event[1] == "pdftotext extracted text"]
    assert extracted, events
    kind, _label, detail = extracted[0]
    assert kind == "metric"
    assert detail["pages"] == 63
    assert detail["scanned_pages"] == LOW_TEXT_PAGES

    scanned = [event for event in events
               if event[1] == "Scanned pages detected"]
    assert scanned, events
    assert scanned[0][0] == "warning"
    assert scanned[0][2]["count"] == len(LOW_TEXT_PAGES)
    assert scanned[0][2]["ocr"] is False


def test_ocr_reports_each_page_phase(tmp_path):
    phases = []

    result = pdf_ocr.fill_scanned_pages(
        JULY_PDF, july_pages(), max_pages=1,
        cache_dir=tmp_path / "cache",
        ocr_page=lambda image, page: f"OCR PAGE {page}",
        on_page=lambda page, phase: phases.append((page, phase)))

    assert result.ocr_pages == (11,)
    assert phases == [(11, "start"), (11, "done")]


def test_a_broken_progress_callback_cannot_break_the_ocr_run(tmp_path):
    def explode(page, phase):
        raise RuntimeError("telemetry listener is down")

    result = pdf_ocr.fill_scanned_pages(
        JULY_PDF, july_pages(), max_pages=1,
        cache_dir=tmp_path / "cache",
        ocr_page=lambda image, page: f"OCR PAGE {page}",
        on_page=explode)

    assert result.ocr_pages == (11,)


def test_ocr_fallback_reports_completion_with_pages(tmp_path):
    events = []
    documents.extract_document(
        JULY_PDF, ocr=True, ocr_max_pages=1,
        ocr_page=lambda image, page: f"OCR PAGE {page}",
        ocr_cache_dir=tmp_path / "cache",
        on_event=lambda kind, label, detail:
            events.append((kind, label, dict(detail))))

    complete = [event for event in events if event[1] == "OCR complete"]
    assert complete, events
    assert complete[0][0] == "metric"
    assert complete[0][2]["pages"] == [11]
    assert complete[0][2]["skipped_pages"][0] == 12

    warnings = [event for event in events if event[1] == "OCR reported warnings"]
    assert warnings, events
    assert warnings[0][0] == "warning"
    assert warnings[0][2]["warnings"]


def test_extract_document_forwards_ocr_page_phases(tmp_path):
    phases = []

    documents.extract_document(
        JULY_PDF, ocr=True, ocr_max_pages=1,
        ocr_page=lambda image, page: f"OCR PAGE {page}",
        ocr_cache_dir=tmp_path / "cache",
        on_page=lambda page, phase: phases.append((page, phase)))

    assert phases == [(11, "start"), (11, "done")]


def test_a_broken_extraction_callback_cannot_break_extraction():
    def explode(kind, label, detail):
        raise RuntimeError("telemetry listener is down")

    result = documents.extract_document(JULY_PDF, ocr=False,
                                        on_event=explode)

    assert result.text
    assert "no text layer" in result.warning


# ── Streaming download progress ────────────────────────────────────────────

def test_fetch_url_to_file_reports_monotonic_byte_progress(tmp_path):
    progress = []
    with serve(responder) as (base, _seen):
        fetched = local_client(base).fetch_url_to_file(
            f"{base}/api.ashx?q=fetch-file", tmp_path / "document.pdf",
            on_progress=lambda done, total: progress.append((done, total)))

    assert fetched.size == len(PDF_BYTES)
    assert progress, "the downloader never reported progress"
    done_values = [done for done, _total in progress]
    assert done_values == sorted(done_values)
    assert done_values[-1] == len(PDF_BYTES)
    assert all(total == len(PDF_BYTES) for _done, total in progress)


def test_a_broken_download_progress_callback_cannot_break_the_download(
        tmp_path):
    def explode(done, total):
        raise RuntimeError("telemetry listener is down")

    with serve(responder) as (base, _seen):
        fetched = local_client(base).fetch_url_to_file(
            f"{base}/api.ashx?q=fetch-file", tmp_path / "document.pdf",
            on_progress=explode)

    assert (tmp_path / "document.pdf").read_bytes() == PDF_BYTES
    assert fetched.size == len(PDF_BYTES)


# ── The tool wires both into the active agent cell ─────────────────────────

def test_parliament_tool_emits_a_low_level_timeline(tmp_path):
    collector = TelemetryCollector(task_description="download the ADA")
    token = bind_collector(collector)
    try:
        with serve(responder) as (base, _seen):
            client = local_client(base)
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(parliament_tools, "_transparency_client",
                              lambda: client)
                patch.setattr(parliament_tools, "_project_dir",
                              lambda user, project: tmp_path)
                payload = json.loads(
                    parliament_tools.ParliamentGetDocumentTool().run(
                        "u", "p", ada="01-0ΑΙΒ", ocr=False))
    finally:
        unbind_collector(token)

    assert payload["ok"] is True
    labels = [event.label for event in collector.trace.events]
    assert "Document request" in labels
    assert "Downloading attachment" in labels
    assert "Downloaded attachment" in labels
    assert "pdftotext extracted text" in labels
    assert "Document saved" in labels
    # The progress rows carry real byte counts, not a placeholder.
    progresses = [event.detail for event in collector.trace.events
                  if event.label == "Downloading attachment"]
    assert progresses and progresses[-1]["bytes"] == len(PDF_BYTES)
    assert progresses[-1]["percent"] == 100
