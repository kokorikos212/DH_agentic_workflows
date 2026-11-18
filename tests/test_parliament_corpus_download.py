"""Offline tests for signature sniffing and the resumable download store."""

from __future__ import annotations

import hashlib
import shutil
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402 — binds the engine roots and loads talos_src
from app import talos_src  # noqa: E402

from talos_src.core.parliament.corpus.extract import (  # noqa: E402
    ordered_candidates,
    score_extraction,
    sniff_format,
)
from talos_src.core.parliament.corpus.models import (  # noqa: E402
    SessionRef,
    TranscriptCandidate,
)
from talos_src.core.parliament.corpus.store import (  # noqa: E402
    HostUnavailable,
    TranscriptStore,
    run_download,
)
from talos_src.core.parliament.transparency import (  # noqa: E402
    DownloadedFile,
    ParliamentAPIError,
)

HEADERS = [
    "ΠΡΟΕΔΡΟΣ (Αλέξιος Μητρόπουλος): Κυρίες και κύριοι, αρχίζει η συνεδρίαση.",
    "ΝΙΚΟΛΑΟΣ ΜΙΧΑΛΟΛΙΑΚΟΣ (Γενικός Γραμματέας του Λαϊκού Συνδέσμου): "
    "Κυρία Πρόεδρε, θα ήθελα τον λόγο.",
    "ΕΥΚΛΕΙΔΗΣ ΤΣΑΚΑΛΩΤΟΣ (Υπουργός Οικονομικών): Κυρίες και κύριοι "
    "Βουλευτές, η συζήτηση αφορά το νομοσχέδιο.",
    "ΒΑΣΙΛΕΙΟΣ ΚΕΓΚΕΡΟΓΛΟΥ: Κύριε Πρόεδρε, έχω προσωπικό θέμα.",
    "ΠΡΟΕΔΡΕΥΩΝ (Νικήτας Κακλαμάνης): Έχετε τον λόγο για ένα λεπτό.",
]
FILLER = ("Η συζήτηση συνεχίζεται με τις τοποθετήσεις των αρχηγών των "
          "κοινοβουλευτικών ομάδων. ") * 40
GOOD_TEXT = ("Αθήνα, σήμερα στις 10.30΄\n"
             + "\n".join(HEADERS) + "\n" + FILLER)


def _ref(*candidates: TranscriptCandidate,
         session_id: str = "sess-1") -> SessionRef:
    return SessionRef(
        session_id=session_id, session_date="2013-01-07",
        session_date_label="07/01/2013", session_variant="",
        session_title="Συνεδρίαση Α΄",
        candidates=list(candidates))


def _candidate(fmt: str, name: str) -> TranscriptCandidate:
    return TranscriptCandidate(
        fmt, f"https://www.hellenicparliament.gr/{name}")


def _downloaded(path: Path, url: str, data: bytes) -> DownloadedFile:
    return DownloadedFile(
        path=path, url=url, filename=path.name,
        content_type="text/plain", size=len(data),
        sha256=hashlib.sha256(data).hexdigest().upper())


class FakeDownloader:
    def __init__(self, responses):
        self.responses = responses
        self.calls = []

    def fetch_url_to_file(self, url, target, *, allow_wayback=True,
                          **kwargs):
        self.calls.append({"url": url, "allow_wayback": allow_wayback})
        action = self.responses[url]
        if isinstance(action, Exception):
            raise action
        data = action
        Path(target).write_bytes(data)
        return _downloaded(Path(target), url, data)


def _docx_bytes() -> bytes:
    import io
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("word/document.xml", "<document/>")
    return buffer.getvalue()


def test_sniff_format_recognises_the_real_containers(tmp_path):
    cases = {
        "a.pdf": b"%PDF-1.7\n",
        "a.docx": _docx_bytes(),
        "a.doc": b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" + b"\0" * 32,
        "a.txt": "Καλημέρα\n".encode("utf-8"),
        "a.html": b"<!DOCTYPE html><html></html>",
    }
    expected = {
        "a.pdf": "pdf", "a.docx": "docx", "a.doc": "doc",
        "a.txt": "txt", "a.html": "html",
    }
    for name, data in cases.items():
        path = tmp_path / name
        path.write_bytes(data)
        assert sniff_format(path) == expected[name]


def test_ordered_candidates_prefers_docx_then_txt_then_doc_then_pdf():
    candidates = [
        _candidate("pdf", "a.pdf"), _candidate("doc", "a.doc"),
        _candidate("txt", "a.txt"), _candidate("docx", "a.docx"),
    ]
    ordered = ordered_candidates(candidates)
    assert [item.format for item in ordered] == ["docx", "txt", "doc", "pdf"]


def test_score_extraction_accepts_a_real_transcript_body():
    score = score_extraction(GOOD_TEXT, "txt")
    assert score["accepted"] is True
    assert score["headers"] >= 5
    assert score_extraction("", "txt")["accepted"] is False


def test_store_downloads_and_is_idempotent(tmp_path):
    candidate = _candidate("txt", "a.txt")
    fake = FakeDownloader({candidate.url: GOOD_TEXT.encode("utf-8")})
    store = TranscriptStore(tmp_path, client=fake, rps=0, ocr="off")
    outcome = store.process(_ref(candidate))
    assert outcome.status == "ok"
    assert outcome.format == "txt"
    assert outcome.text_chars > 1_000
    assert (tmp_path / "sources" / "parliament" / "raw" / "2013"
            / "sess-1" / "session.json").is_file()
    second = store.process(_ref(candidate))
    assert second.skipped is True
    assert len(fake.calls) == 1
    store.close()


def test_store_falls_back_from_a_bad_docx_to_txt(tmp_path):
    docx = _candidate("docx", "a.docx")
    txt = _candidate("txt", "a.txt")
    fake = FakeDownloader({
        docx.url: b"<!DOCTYPE html><html>blocked</html>",
        txt.url: GOOD_TEXT.encode("utf-8"),
    })
    store = TranscriptStore(tmp_path, client=fake, rps=0, ocr="off")
    outcome = store.process(_ref(docx, txt))
    assert outcome.status == "ok"
    assert outcome.format == "txt"
    assert [call["url"] for call in fake.calls] == [docx.url, txt.url]
    store.close()


def test_store_does_not_retry_a_404(tmp_path):
    candidate = _candidate("txt", "missing.txt")
    fake = FakeDownloader({
        candidate.url: ParliamentAPIError("not found", status=404),
    })
    store = TranscriptStore(tmp_path, client=fake, rps=0, ocr="off")
    outcome = store.process(_ref(candidate))
    assert outcome.status == "failed"
    assert len(fake.calls) == 1
    store.close()


def test_store_retries_a_503_then_succeeds(tmp_path, monkeypatch):
    candidate = _candidate("txt", "a.txt")
    fake = FakeDownloader({})
    store = TranscriptStore(
        tmp_path, client=fake, rps=0, ocr="off", max_attempts=2)
    monkeypatch.setattr(store, "_sleep_backoff", lambda attempt: None)

    def flaky(url, target, *, allow_wayback=True, **kwargs):
        fake.calls.append({"url": url, "allow_wayback": allow_wayback})
        if len(fake.calls) == 1:
            raise ParliamentAPIError("busy", status=503)
        data = GOOD_TEXT.encode("utf-8")
        Path(target).write_bytes(data)
        return _downloaded(Path(target), url, data)

    fake.fetch_url_to_file = flaky
    outcome = store.process(_ref(candidate))
    assert outcome.status == "ok"
    assert len(fake.calls) == 2
    store.close()


def test_store_circuit_breaker_stops_after_five_host_failures(
        tmp_path, monkeypatch):
    candidate = _candidate("txt", "a.txt")
    fake = FakeDownloader({
        candidate.url: ParliamentAPIError("busy", status=503)})
    store = TranscriptStore(
        tmp_path, client=fake, rps=0, ocr="off", max_attempts=1)
    monkeypatch.setattr(store, "_sleep_backoff", lambda attempt: None)
    with pytest.raises(HostUnavailable):
        for index in range(5):
            store.process(_ref(candidate, session_id=f"s{index}"))
    store.close()


def test_store_refuses_to_start_without_disk_space(tmp_path, monkeypatch):
    fake = FakeDownloader({})
    store = TranscriptStore(tmp_path, client=fake, rps=0, ocr="off")
    monkeypatch.setattr(
        "talos_src.core.parliament.corpus.store.shutil.disk_usage",
        lambda path: SimpleNamespace(free=0))
    with pytest.raises(OSError, match="not enough free space"):
        store.check_disk_space()
    store.close()


def test_run_download_reports_failures_without_aborting(tmp_path):
    candidate = _candidate("txt", "a.txt")
    fake = FakeDownloader({candidate.url: GOOD_TEXT.encode("utf-8")})
    report = run_download(
        [_ref(candidate)], tmp_path, client=fake, rps=0, ocr="off",
        check_space=False)
    assert report["processed"] == 1
    assert report["failed"] == 0
    assert report["outcomes"][0]["status"] == "ok"
