"""The OCR result contract — a failed OCR must never read as a transcript.

The engine reports failure by *returning* a human-readable notice string, which
is indistinguishable from extracted text to a caller that only checks for a
non-empty result. That is exactly how a 117-character "[OCR Notice] …" error
reached the Studio as a successful transcript and the telemetry dock announced
"Ingestion completed". These tests pin the boundary where that stopped: the
service and the two upload endpoints.

Everything here is offline — the engine call is stubbed at its own module, and
the router-level tests stub ``run_ocr`` in the router's namespace, matching the
existing convention in tests/test_document_staging.py.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402 — binds engine roots + loads talos_src
from starlette.testclient import TestClient  # noqa: E402

client = TestClient(app.app)

USER_ID = "researcher_alpha"
PROJECT_ID = "assembly_deliberation"
PNG_BYTES = b"\x89PNG\r\n\x1a\n"


def _upload_scan(monkeypatch, stub):
    """POST a PNG through the scan endpoint with ``run_ocr`` stubbed out."""
    monkeypatch.setattr("talos_src.routers.ingest.run_ocr", stub)
    return client.post(
        "/api/ingest/upload",
        files={"file": ("scan.png", PNG_BYTES, "image/png")},
        data={"mode": "scan", "ocr_mode": "Original",
              "user_id": USER_ID, "project_id": PROJECT_ID},
    )


class TestScanUploadContract:
    def test_failure_is_not_reported_as_success(self, monkeypatch):
        """The regression: an OCR failure used to arrive as {"ok": True}."""
        r = _upload_scan(monkeypatch, lambda *a, **k: {
            "ok": False, "error": "OCR failed: no inference credits (402)."})

        assert r.status_code == 200  # repo convention: failures stay 200
        body = r.json()
        assert body["ok"] is False
        assert "402" in body["error"]
        assert "text" not in body

    def test_success_carries_the_text(self, monkeypatch):
        r = _upload_scan(monkeypatch, lambda *a, **k: {
            "ok": True, "text": "TRANSCRIBED BODY"})

        assert r.status_code == 200
        assert r.json() == {"ok": True, "text": "TRANSCRIBED BODY"}

    def test_unexpected_exception_is_shaped_not_raised(self, monkeypatch):
        def boom(*a, **k):
            raise RuntimeError("engine exploded")

        r = _upload_scan(monkeypatch, boom)

        assert r.status_code == 200
        body = r.json()
        assert body["ok"] is False
        assert "engine exploded" in body["error"]


class TestJsonOcrModeContract:
    """The legacy JSON path lies identically and is pinned for the same reason."""

    def test_failure_passes_through(self, monkeypatch):
        monkeypatch.setattr("talos_src.routers.ingest.run_ocr", lambda *a, **k: {
            "ok": False, "error": "OCR failed: no inference credits (402)."})

        r = client.post("/api/ingest", json={"mode": "ocr", "file_path": "x.png",
                                             "user_id": USER_ID})

        assert r.status_code == 200
        assert r.json()["ok"] is False
        assert "402" in r.json()["error"]

    def test_empty_path_is_a_failure_not_a_notice(self, monkeypatch):
        """No stubbing: the guard is the real one and must not touch the engine."""
        r = client.post("/api/ingest", json={"mode": "ocr", "file_path": "",
                                             "user_id": USER_ID})

        assert r.status_code == 200
        assert r.json() == {"ok": False,
                            "error": "Please upload a scan or PDF first."}


class TestRunOcrResultContract:
    """run_ocr shapes the engine's outcome into {"ok", "text"/"error"}."""

    def test_empty_text_is_a_failure(self, monkeypatch):
        from talos_src.core.ingestion.service import run_ocr

        monkeypatch.setattr("src.tools.transcription.transcribe_document_image",
                            lambda *a, **k: "   \n  ")

        res = run_ocr("scan.png", "Original", USER_ID)

        assert res["ok"] is False
        assert "no text" in res["error"]

    def test_engine_error_is_surfaced_with_its_reason(self, monkeypatch):
        from src.tools.transcription import OcrError
        from talos_src.core.ingestion.service import run_ocr

        def boom(*a, **k):
            raise OcrError("credits_exhausted", "no inference credits left")

        monkeypatch.setattr("src.tools.transcription.transcribe_document_image", boom)

        res = run_ocr("scan.png", "Original", USER_ID)

        assert res["ok"] is False
        assert "credits" in res["error"]

    def test_text_is_returned_on_success(self, monkeypatch):
        from talos_src.core.ingestion.service import run_ocr

        monkeypatch.setattr("src.tools.transcription.transcribe_document_image",
                            lambda *a, **k: "REAL TRANSCRIPT")

        res = run_ocr("scan.png", "Original", USER_ID)

        assert res == {"ok": True, "text": "REAL TRANSCRIPT"}

    def test_empty_path_short_circuits_before_the_engine(self, monkeypatch):
        from talos_src.core.ingestion.service import run_ocr

        def must_not_run(*a, **k):
            raise AssertionError("engine must not be reached")

        monkeypatch.setattr("src.tools.transcription.transcribe_document_image",
                            must_not_run)

        res = run_ocr("", "Original", USER_ID)

        assert res == {"ok": False, "error": "Please upload a scan or PDF first."}
