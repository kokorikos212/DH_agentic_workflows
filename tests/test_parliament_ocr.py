"""Scanned-page OCR fallback for parliament PDFs.

The July 2015 transcript is the acceptance case: its text layer carries only a
running header on 24 pages (11-13, 35-36, 38, 40-57) while the body is an
embedded image. :mod:`talos_src.core.parliament.pdf_ocr` detects those pages,
renders them with the real ``pdftoppm`` binary and sends each JPEG to an OCR
callable.

The pipeline tests below speak real HTTP to a ``ThreadingHTTPServer`` — the
image bytes travel over a socket and the server validates the JPEG magic. They
do not call Hugging Face: the live probe in ``scripts/e2e_live_parliament_ocr.py``
does that, and the account currently answers HTTP 402 (no inference credits).
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pytest
import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402 — binds the engine roots and loads talos_src
from app import talos_src  # noqa: E402

from talos_src.core.parliament import documents, pdf_ocr  # noqa: E402
from talos_src.core.agent.tools import parliament_tools  # noqa: E402

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "parliament"
JULY_PDF = FIXTURES / "es20150715.pdf"
JULY_SHA = hashlib.sha256(JULY_PDF.read_bytes()).hexdigest().upper()
LOW_TEXT_PAGES = [11, 12, 13, 35, 36, 38, 40, 41, 42, 43, 44, 45, 46, 47,
                  48, 49, 50, 51, 52, 53, 54, 55, 56, 57]


@contextmanager
def serve_ocr(reply):
    """A real HTTP OCR endpoint; yields ``(base_url, requests_seen)``."""
    seen = []

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self):  # noqa: N802 — stdlib name
            length = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(length)
            seen.append({
                "path": self.path,
                "content_type": self.headers.get("Content-Type", ""),
                "body": body,
            })
            payload = json.dumps(
                {"generated_text": reply(self.path, body)},
                ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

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


def http_ocr(base: str):
    """An OCR callable that uploads the rendered page over HTTP."""

    def call(image: Path, page: int) -> str:
        response = requests.post(
            f"{base}/ocr?page={page}", data=Path(image).read_bytes(),
            headers={"Content-Type": "image/jpeg"}, timeout=10)
        response.raise_for_status()
        return response.json()["generated_text"]

    return call


def july_pages() -> list[str]:
    import subprocess

    raw = subprocess.run(
        ["pdftotext", "-layout", "-enc", "UTF-8", str(JULY_PDF), "-"],
        capture_output=True, check=True).stdout.decode("utf-8", "replace")
    return pdf_ocr.split_pages(raw)


def ocr_cache(tmp_path: Path, cache_dir: Path | None = None) -> Path:
    return cache_dir or (tmp_path / "ocr")


# ---------------------------------------------------------------------------
# Page detection and rendering
# ---------------------------------------------------------------------------

def test_split_pages_drops_only_the_trailing_form_feed():
    assert pdf_ocr.split_pages("one\ftwo\f") == ["one", "two"]
    assert pdf_ocr.split_pages("one\ftwo") == ["one", "two"]
    assert pdf_ocr.split_pages("") == []


def test_low_text_pages_match_the_scanned_pages_of_the_real_july_pdf():
    pages = july_pages()
    assert len(pages) == 63
    assert pdf_ocr.pages_needing_ocr(pages) == LOW_TEXT_PAGES


def test_render_page_writes_a_real_jpeg(tmp_path):
    image = pdf_ocr.render_page(JULY_PDF, 11, tmp_path)
    assert image.suffix == ".jpg"
    assert image.stat().st_size > 50_000
    assert image.read_bytes()[:3] == b"\xff\xd8\xff"


# ---------------------------------------------------------------------------
# The page pipeline speaks HTTP with real image bytes
# ---------------------------------------------------------------------------

def test_fill_renders_and_ocrs_only_the_flagged_pages(tmp_path):
    pages = july_pages()
    with serve_ocr(lambda path, body: f"OCR {path} 0") as (base, seen):
        result = pdf_ocr.fill_scanned_pages(
            JULY_PDF, pages, max_pages=3, cache_dir=ocr_cache(tmp_path),
            ocr_page=http_ocr(base))

    assert result.ocr_pages == (11, 12, 13)
    assert len(seen) == 3
    assert [parse_qs(urlparse(item["path"]).query)["page"][0]
            for item in seen] == ["11", "12", "13"]
    assert all(item["content_type"] == "image/jpeg" for item in seen)
    assert all(item["body"][:3] == b"\xff\xd8\xff" for item in seen)
    assert result.pages[10].startswith("OCR /ocr?page=11")
    # Pages beyond the cap and pages with a real text layer are untouched.
    assert result.pages[34] == pages[34]
    assert result.pages[9] == pages[9]


def test_fill_caps_the_pages_and_reports_the_rest(tmp_path):
    pages = july_pages()
    result = pdf_ocr.fill_scanned_pages(
        JULY_PDF, pages, max_pages=3, cache_dir=ocr_cache(tmp_path),
        ocr_page=lambda image, page: f"OCR PAGE {page}")

    assert result.ocr_pages == (11, 12, 13)
    assert result.pages[34] == pages[34]
    assert result.skipped_pages[0] == 35
    assert result.skipped_pages == tuple(LOW_TEXT_PAGES[3:])
    assert any("capped at 3" in warning for warning in result.warnings)


def test_a_failed_page_keeps_its_text_layer_and_warns(tmp_path):
    pages = july_pages()

    def flaky(image: Path, page: int) -> str:
        if page == 12:
            raise RuntimeError("renderer exploded")
        return f"OCR PAGE {page}"

    result = pdf_ocr.fill_scanned_pages(
        JULY_PDF, pages, max_pages=3, cache_dir=ocr_cache(tmp_path),
        ocr_page=flaky)

    assert result.ocr_pages == (11, 13)
    assert 12 in result.skipped_pages
    assert result.pages[10] == "OCR PAGE 11"
    assert result.pages[11] == pages[11]  # header-only text survived
    assert any("page 12" in warning and "renderer exploded" in warning
               for warning in result.warnings)


def test_account_level_failure_stops_the_whole_run(tmp_path):
    pages = july_pages()
    calls = []

    def no_credits(image: Path, page: int) -> str:
        calls.append(page)
        raise pdf_ocr.PdfOcrUnavailable(
            "the Hugging Face account has no inference credits left (HTTP 402)")

    result = pdf_ocr.fill_scanned_pages(
        JULY_PDF, pages, max_pages=10, cache_dir=ocr_cache(tmp_path),
        ocr_page=no_credits)

    assert calls == [11], "an account error must not rasterise the other pages"
    assert result.ocr_pages == ()
    assert result.skipped_pages == tuple(LOW_TEXT_PAGES)
    assert any("no inference credits" in warning
               for warning in result.warnings)


def test_cached_pages_are_reused_without_rendering_again(tmp_path):
    pages = july_pages()
    cache = ocr_cache(tmp_path)
    first = pdf_ocr.fill_scanned_pages(
        JULY_PDF, pages, max_pages=2, cache_dir=cache,
        ocr_page=lambda image, page: f"CACHED PAGE {page}")
    calls = []

    def must_not_run(image: Path, page: int) -> str:
        calls.append(page)
        raise AssertionError("cache was ignored")

    second = pdf_ocr.fill_scanned_pages(
        JULY_PDF, pages, max_pages=2, cache_dir=cache, ocr_page=must_not_run)

    assert calls == []
    assert second.ocr_pages == (11, 12)
    assert second.pages == first.pages
    assert (cache / "page-0011.txt").read_text(encoding="utf-8") == \
        "CACHED PAGE 11"


def test_cached_pages_are_used_even_without_a_hf_token(tmp_path, monkeypatch):
    """A resumed run must not refuse transcriptions it already owns."""
    from src.config import config

    pages = july_pages()
    cache = ocr_cache(tmp_path)
    first = pdf_ocr.fill_scanned_pages(
        JULY_PDF, pages, max_pages=2, cache_dir=cache,
        ocr_page=lambda image, page: f"CACHED PAGE {page}")
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGINGFACE_HUB_TOKEN", raising=False)
    monkeypatch.setattr(config, "hf_token", "")

    second = pdf_ocr.fill_scanned_pages(
        JULY_PDF, pages, max_pages=2, cache_dir=cache)

    assert second.ocr_pages == first.ocr_pages == (11, 12)
    assert second.pages[10] == "CACHED PAGE 11"
    assert second.pages[11] == "CACHED PAGE 12"
    assert all("HF_TOKEN" not in warning for warning in second.warnings)


def test_missing_hf_token_is_one_warning_and_no_work(tmp_path, monkeypatch):
    from src.config import config

    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGINGFACE_HUB_TOKEN", raising=False)
    monkeypatch.setattr(config, "hf_token", "")
    monkeypatch.setattr(config, "llm_api_key", "")

    pages = july_pages()
    result = pdf_ocr.fill_scanned_pages(
        JULY_PDF, pages, user_id="ocr_user_without_a_token",
        cache_dir=ocr_cache(tmp_path))

    assert result.ocr_pages == ()
    assert result.skipped_pages == tuple(LOW_TEXT_PAGES)
    assert len(result.warnings) == 1
    assert "HF_TOKEN" in result.warnings[0]
    assert not (tmp_path / "ocr").exists()


# ---------------------------------------------------------------------------
# Integration with document extraction and saving
# ---------------------------------------------------------------------------

def test_extract_text_merges_ocr_into_the_transcript(tmp_path):
    def fake(image: Path, page: int) -> str:
        return f"ΑΠΟΤΕΛΕΣΜΑ OCR ΣΕΛΙΔΑΣ {page}"

    text, warning = documents.extract_text(
        JULY_PDF, user_id="u", ocr_page=fake, ocr_max_pages=2)

    assert "ΑΠΟΤΕΛΕΣΜΑ OCR ΣΕΛΙΔΑΣ 11" in text
    assert "ΑΠΟΤΕΛΕΣΜΑ OCR ΣΕΛΙΔΑΣ 12" in text
    assert "ΑΠΟΤΕΛΕΣΜΑ OCR ΣΕΛΙΔΑΣ 13" not in text
    assert "capped at 2" in warning


def test_save_document_records_ocr_metadata_and_cache(tmp_path):
    incoming = tmp_path / "incoming.pdf"
    shutil.copyfile(JULY_PDF, incoming)

    saved = documents.save_document(
        tmp_path, slug="july-2015", filename="es20150715.pdf",
        source_path=incoming,
        source_url="https://www.hellenicparliament.gr/praktika/es20150715.pdf",
        content_type="application/pdf", user_id="u",
        ocr_page=lambda image, page: f"OCR PAGE {page}", ocr_max_pages=1)

    assert "OCR PAGE 11" in saved.text
    metadata = json.loads(saved.metadata_path.read_text(encoding="utf-8"))
    assert metadata["ocr"]["enabled"] is True
    assert metadata["ocr"]["pages"] == [11]
    assert metadata["ocr"]["skipped_pages"] == LOW_TEXT_PAGES[1:]
    assert metadata["ocr"]["max_pages"] == 1
    cache = (saved.directory / "ocr" / JULY_SHA / "page-0011.txt")
    assert cache.read_text(encoding="utf-8") == "OCR PAGE 11"


def test_get_document_tool_uses_cached_ocr_pages_and_user_context(
        tmp_path, monkeypatch):
    """The tool passes ``user`` and its OCR options through to save_document."""
    captured = {}
    real_save = parliament_tools.save_document

    def capture(project_dir, **kwargs):
        captured.update(kwargs)
        captured["project_dir"] = Path(project_dir)
        return real_save(project_dir, **kwargs)

    monkeypatch.setattr(parliament_tools, "save_document", capture)
    monkeypatch.setattr(parliament_tools, "_project_dir",
                        lambda user, project: tmp_path)

    # A direct URL from an allowed test host, served over real HTTP.
    from talos_src.core.parliament.transparency import TransparencyClient

    with _serve_pdf(JULY_PDF.read_bytes()) as base:
        client = TransparencyClient(base_url=base, timeout=10,
                                    allowed_hosts=("127.0.0.1",))
        local_url = f"{base}/praktika/es20150715.pdf"
        monkeypatch.setattr(parliament_tools, "_transparency_client",
                            lambda: client)
        local_slug = parliament_tools._document_slug("", local_url)
        local_cache = (tmp_path / "sources" / "parliament" / local_slug
                       / "ocr" / JULY_SHA)
        local_cache.mkdir(parents=True)
        for page in LOW_TEXT_PAGES:
            (local_cache / f"page-{page:04d}.txt").write_text(
                f"OCR-PAGE-{page}", encoding="utf-8")
        payload = json.loads(parliament_tools.ParliamentGetDocumentTool().run(
            "Panos", "p", url=local_url, ocr_max_pages=40))

    assert payload["ok"] is True
    assert captured["user_id"] == "Panos"
    assert captured["ocr_max_pages"] == 40
    assert payload["ocr"]["pages"] == LOW_TEXT_PAGES
    assert payload["ocr"]["skipped_pages"] == []
    saved_text = tmp_path / payload["saved"]["text"]
    assert "OCR-PAGE-11" in saved_text.read_text(encoding="utf-8")
    assert "OCR-PAGE-57" in saved_text.read_text(encoding="utf-8")


@contextmanager
def _serve_pdf(content: bytes):
    """Serve one PDF over a real HTTP socket with an attachment filename."""
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self):  # noqa: N802 — stdlib name
            self.send_response(200)
            self.send_header("Content-Type", "application/pdf")
            self.send_header(
                "Content-Disposition",
                'attachment; filename="es20150715.pdf"')
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
