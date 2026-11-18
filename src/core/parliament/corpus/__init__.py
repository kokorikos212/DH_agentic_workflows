"""Bulk corpus pipeline for Hellenic Parliament plenary transcripts.

The package is deliberately split into small, mostly pure modules so the
transformation from an archive row to a fine-tuning example can be tested
without network access:

``models``
    Dataclasses and date/schema helpers shared by every stage.
``state``
    Durable, atomic JSON/JSONL state and the single-writer lock.
``discovery``
    Year-window pagination over the plenary archive and the session catalog.
``extract``
    Byte-signature sniffing and extraction quality scoring.
``store``
    Download orchestration, format fallback, provenance and resume.
``speakers``
    Official-*praktika* speaker headers, roles, nicknames and canonical IDs.
``clean``
    Text normalisation, page-furniture/TOC removal and turn segmentation.
``quality``
    Session-level metrics, flags and the export quality gate.
``export``
    Turns/authors/style/SFT/RAG JSONL, session-level splits and leakage checks.
``cli``
    The argparse surface used by ``scripts/parliament_corpus.py``.
"""

from .models import (
    PIPELINE_VERSION,
    SCHEMA_VERSION,
    CleanedSession,
    SessionRef,
    TranscriptCandidate,
    Turn,
    normalize_session_date,
)

__all__ = [
    "PIPELINE_VERSION",
    "SCHEMA_VERSION",
    "CleanedSession",
    "SessionRef",
    "TranscriptCandidate",
    "Turn",
    "normalize_session_date",
]
