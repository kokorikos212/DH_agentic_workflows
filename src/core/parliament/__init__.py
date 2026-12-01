"""Hellenic Parliament data clients used by the studio agent tools.

Two independent sources, because they cover different material:

* :mod:`.transparency` — the live Parliamentary Transparency Open Data API
  (decisions, acts, reports and their PDF attachments).
* :mod:`.sessions` — the plenary session archive (stenographic transcripts and
  broadcast links), adapted from
  ``src/core/discourse_graph/Experiment/parliament_scraper.py``.

:mod:`.documents` owns the disk side: safe filenames, atomic writes, SHA-256
verification against the API metadata, and text extraction (pdftotext for PDF,
the OOXML package for .docx). :mod:`.pdf_ocr` adds the page-level fallback for
scanned PDFs: low-text pages are rasterised with ``pdftoppm`` and transcribed
through the saved ``HF_TOKEN``, with a per-page cache for resuming.
"""

from .documents import (
    HashMismatchError,
    SavedDocument,
    extract_document,
    extract_text,
    safe_filename,
    safe_slug,
    save_document,
)
from .europarl_client import (
    EuroparlApiClient,
    EuroparlApiError,
    EuroparlDateError,
    display_name_for,
    normalize_agent_id,
    parse_xml_fragment,
)
from .nlp_analyzer import (
    EntitySpan,
    EntityTableRow,
    NlpAnalysisBundle,
    StylometryTableRow,
    analyse_items,
    analyze_query_slice_nlp,
    compare_speakers_nlp,
    extract_entities,
    inspect_speech_nlp,
    render_annotated_html,
    resolve_overlaps,
)
from .sessions import (
    ParliamentParseError,
    ParliamentSessionRecord,
    ParliamentUnavailable,
    PlenarySessionClient,
    SearchSummary,
    SessionSearchPage,
    parse_session_search_page,
    parse_session_search_summary,
)
from .transparency import (
    SOURCE,
    TransparencyClient,
    ParliamentAPIError,
    format_api_date,
    normalize_date_range,
    normalize_for_match,
    parse_api_date,
)

__all__ = [
    "SOURCE",
    "EuroparlApiClient",
    "EuroparlApiError",
    "EuroparlDateError",
    "display_name_for",
    "normalize_agent_id",
    "parse_xml_fragment",
    "EntitySpan",
    "EntityTableRow",
    "NlpAnalysisBundle",
    "StylometryTableRow",
    "analyse_items",
    "analyze_query_slice_nlp",
    "compare_speakers_nlp",
    "extract_entities",
    "inspect_speech_nlp",
    "render_annotated_html",
    "resolve_overlaps",
    "TransparencyClient",
    "ParliamentAPIError",
    "format_api_date",
    "normalize_date_range",
    "normalize_for_match",
    "parse_api_date",
    "HashMismatchError",
    "SavedDocument",
    "extract_document",
    "extract_text",
    "safe_filename",
    "safe_slug",
    "save_document",
    "ParliamentParseError",
    "ParliamentSessionRecord",
    "ParliamentUnavailable",
    "PlenarySessionClient",
    "SearchSummary",
    "SessionSearchPage",
    "parse_session_search_page",
    "parse_session_search_summary",
]
