"""Offline tests for official-praktika cleaning and speaker segmentation."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402 — binds the engine roots and loads talos_src
from app import talos_src  # noqa: E402

from talos_src.core.parliament import documents  # noqa: E402
from talos_src.core.parliament.corpus.clean import (  # noqa: E402
    clean_transcript,
    extract_agenda,
    find_body_start,
    normalize_text,
)
from talos_src.core.parliament.corpus.speakers import (  # noqa: E402
    assemble_header_lines,
    parse_speaker_header,
)

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "parliament"
PDF = FIXTURES / "es20150715.pdf"
DOC = FIXTURES / "es150715.doc"


def _clean(text: str, *, source_format: str = "docx"):
    return clean_transcript(
        text, session_id="sess-1", session_date="2017-02-09",
        session_title="Συνεδρίαση", source_format=source_format)


def test_normalize_text_handles_pdf_artifacts():
    raw = "Α­θήνα και µικρό​\r\n\r\n\r\nκόσμος"
    normalized = normalize_text(raw)
    assert "­" not in normalized
    assert " " not in normalized
    assert "​" not in normalized
    assert "μικρό" in normalized
    assert "\r" not in normalized


def test_parse_presiding_and_role_headers_directly():
    presiding = parse_speaker_header(
        "ΠΡΟΕΔΡΕΥΩΝ (Νικήτας Κακλαμάνης): Έχετε τον λόγο.")
    assert presiding is not None
    assert presiding.is_presiding is True
    assert presiding.name == "Νικήτας Κακλαμάνης"
    assert presiding.author_id.startswith("grpar-")

    role = parse_speaker_header(
        "ΕΥΚΛΕΙΔΗΣ ΤΣΑΚΑΛΩΤΟΣ (Υπουργός Οικονομικών): Κυρίες και κύριοι.")
    assert role is not None
    assert role.name_raw == "ΕΥΚΛΕΙΔΗΣ ΤΣΑΚΑΛΩΤΟΣ"
    assert role.role == "Υπουργός Οικονομικών"
    assert role.is_presiding is False


def test_parse_nickname_collective_and_non_speaker_labels():
    nickname = parse_speaker_header(
        "ΠΑΡΑΣΚΕΥΗ (ΕΥΗ) ΧΡΙΣΤΟΦΟΥΛΟΠΟΥΛΟΥ (Βουλευτής): Κυρία Πρόεδρε.")
    assert nickname is not None
    assert nickname.alias == "ΕΥΗ"
    assert nickname.name_raw == "ΠΑΡΑΣΚΕΥΗ ΧΡΙΣΤΟΦΟΥΛΟΠΟΥΛΟΥ"

    collective = parse_speaker_header(
        "ΟΛΟΙ ΟΙ ΒΟΥΛΕΥΤΕΣ: Μάλιστα, μάλιστα.")
    assert collective is not None
    assert collective.speaker_type == "collective"

    assert parse_speaker_header("ΘΕΜΑ: Επίκαιρες ερωτήσεις") is None
    assert parse_speaker_header("ΚΥΡΙΕ ΠΡΟΕΔΡΕ: κάτι") is None


def test_header_assembly_joins_a_split_pdf_header():
    lines = [
        "ΝΙΚΟΛΑΟΣ ΜΙΧΑΛΟΛΙΑΚΟΣ (Γενικός Γραμματέας του Λαϊ-",
        "κού Συνδέσμου-Χρυσή Αυγή): Κυρία Πρόεδρε, θα ήθελα τον λόγο.",
    ]
    joined = assemble_header_lines(lines)
    assert len(joined) == 1
    header = parse_speaker_header(joined[0])
    assert header is not None
    assert header.name_raw == "ΝΙΚΟΛΑΟΣ ΜΙΧΑΛΟΛΙΑΚΟΣ"
    assert "Λαϊκού Συνδέσμου" in header.role


def test_body_marker_and_agenda_extraction():
    lines = [
        "ΠΙΝΑΚΑΣ ΠΕΡΙΕΧΟΜΕΝΩΝ",
        "1. Ορκωμοσία Βουλευτή, σελ. 4365",
        "2. Επί διαδικαστικού θέματος, σελ. 4366",
        "Αθήνα, σήμερα στις 10.30΄",
        "ΠΡΟΕΔΡΟΣ (Αλέξιος Μητρόπουλος): Κυρίες και κύριοι.",
    ]
    index, kind = find_body_start(lines)
    assert kind == "marker"
    assert index == 3
    agenda = extract_agenda(lines[:index])
    assert agenda == [
        "Ορκωμοσία Βουλευτή",
        "Επί διαδικαστικού θέματος",
    ]


def test_synthetic_modern_docx_paragraphs():
    text = "\n".join([
        "Αθήνα, σήμερα στις 10.30΄",
        "ΠΡΟΕΔΡΕΥΩΝ (Νικήτας Κακλαμάνης): Κυρίες και κύριοι, αρχίζει η "
        "συνεδρίαση. Το Σώμα θα ασχοληθεί με το νομοσχέδιο του Υπουργείου "
        "Οικονομικών και τις σχετικές τροπολογίες.",
        "ΠΑΡΑΣΚΕΥΗ (ΕΥΗ) ΧΡΙΣΤΟΦΟΥΛΟΠΟΥΛΟΥ (Βουλευτής): Κυρία Πρόεδρε, "
        "η τοποθέτησή μου αφορά τη διάταξη για την τοπική αυτοδιοίκηση και "
        "τις αρμοδιότητες των δήμων.",
        "ΟΛΟΙ ΟΙ ΒΟΥΛΕΥΤΕΣ: Μάλιστα!",
        "(Χειροκροτήματα από την πτέρυγα του ΣΥΡΙΖΑ)",
        "ΝΙΚΟΛΑΟΣ ΜΙΧΑΛΟΛΙΑΚΟΣ (Γενικός Γραμματέας του Λαϊκού Συνδέσμου): "
        "Κυρία Πρόεδρε, η συζήτηση πρέπει να ολοκληρωθεί εγκαίρως και με "
        "σεβασμό στον Κανονισμό της Βουλής.",
        "(Ανακοινώνεται προς το Σώμα ότι κατατέθηκε η τροπολογία.)",
    ])
    cleaned = _clean(text)
    assert [turn.speaker_type for turn in cleaned.turns] == [
        "person", "person", "collective", "person"]
    assert cleaned.turns[1].speaker_name == "Παρασκευη Χριστοφουλοπουλου"
    assert cleaned.turns[1].speaker_role == "Βουλευτής"
    assert cleaned.turns[2].segment_type == "interjection"
    assert any("Χειροκροτήματα" in note
               for turn in cleaned.turns for note in turn.annotations)
    assert any("Ανακοινώνεται" in note
               for turn in cleaned.turns for note in turn.annotations)


@pytest.mark.skipif(shutil.which("pdftotext") is None,
                    reason="poppler-utils is not installed")
def test_clean_real_2015_pdf_fixture():
    extraction = documents.extract_document(PDF, ocr=False, pdf_mode="raw")
    cleaned = clean_transcript(
        extraction.text, session_id="pdf-2015", session_date="2015-07-15",
        session_title="Συνεδρίαση ΟΕ΄", source_format="pdf",
        ocr_skipped=extraction.ocr_skipped_pages)
    assert len(cleaned.turns) > 250
    assert cleaned.quality["speaker_count"] > 40
    assert cleaned.quality["passed"] is True
    names = {turn.speaker_name for turn in cleaned.turns}
    assert "Νικολαος Μιχαλολιακος" in names
    assert "Ευκλειδης Τσακαλωτος" in names
    combined = "\n".join(turn.text for turn in cleaned.turns)
    assert "ΠΡΑΚΤΙΚΑ ΒΟΥΛΗΣ" not in combined
    assert "ΠΙΝΑΚΑΣ ΠΕΡΙΕΧΟΜΕΝΩΝ" not in combined
    assert any("Χειροκροτήματα" in note
               for turn in cleaned.turns for note in turn.annotations)


@pytest.mark.skipif(shutil.which("soffice") is None,
                    reason="LibreOffice is not installed")
def test_clean_real_2015_doc_matches_the_pdf_speakers():
    pdf = documents.extract_document(PDF, ocr=False, pdf_mode="raw")
    doc = documents.extract_document(DOC, ocr=False)
    pdf_clean = clean_transcript(
        pdf.text, session_id="pdf", session_date="2015-07-15",
        source_format="pdf")
    doc_clean = clean_transcript(
        doc.text, session_id="doc", session_date="2015-07-15",
        source_format="doc")
    pdf_authors = {turn.author_id for turn in pdf_clean.turns
                   if turn.author_id}
    doc_authors = {turn.author_id for turn in doc_clean.turns
                   if turn.author_id}
    assert len(doc_authors) > 40
    assert len(pdf_authors & doc_authors) / len(
        pdf_authors | doc_authors) >= 0.8


def test_cleaning_is_deterministic():
    text = "\n".join([
        "Αθήνα, σήμερα στις 10.30΄",
        "ΠΡΟΕΔΡΕΥΩΝ (Νικήτας Κακλαμάνης): Κυρίες και κύριοι, αρχίζει η "
        "συνεδρίαση.",
        "ΕΥΚΛΕΙΔΗΣ ΤΣΑΚΑΛΩΤΟΣ (Υπουργός Οικονομικών): Η συζήτηση αφορά "
        "το νομοσχέδιο και τις τροπολογίες που κατατέθηκαν.",
    ])
    assert _clean(text).to_dict() == _clean(text).to_dict()
