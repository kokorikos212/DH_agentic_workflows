"""Session-level quality metrics and flags for the corpus.

The score is deliberately simple and explainable: a sitting is useful for
style training when it has enough text, enough distinct speakers and most of
its characters attributed to explicit headers. Flagged sittings are still
written; the exporter applies the gate.
"""

from __future__ import annotations

import re
from typing import Any, Dict, Iterable, Sequence

from .models import Turn

_GREEK_RE = re.compile(r"[Α-Ωα-ωΆ-Ώά-ώΪΫϊϋΐΰ]")
_TOC_RE = re.compile(r"ΠΙΝΑΚΑΣ\s+ΠΕΡΙΕΧΟΜΕΝΩΝ|ΠΕΡΙΕΧΟΜΕΝΑ", re.IGNORECASE)
_PAGE_REF_RE = re.compile(r"σελ\.\s*\d", re.IGNORECASE)
_VOTE_RE = re.compile(
    r"ΟΝΟΜΑΣΤΙΚΗ\s+ΨΗΦΟΦΟΡΙΑ|ΨΗΦΙΣΑΝ|ΥΠΕΡ\s*:|ΚΑΤΑ\s*:|ΛΕΥΚΟ\s*:|"
    r"ΠΑΡΩΝ\s*:",
    re.IGNORECASE)


def greek_ratio(text: str) -> float:
    letters = [char for char in text or "" if char.isalpha()]
    if not letters:
        return 0.0
    return len([char for char in letters if _GREEK_RE.match(char)]) / len(
        letters)


def is_vote_text(text: str) -> bool:
    """Whether a segment looks like a recorded vote rather than a speech."""
    return bool(_VOTE_RE.search(text or ""))


def _iter_speech_chars(turns: Sequence[Turn]) -> int:
    return sum(len(turn.text) for turn in turns
               if turn.segment_type == "speech")


def evaluate_session(text: str, turns: Sequence[Turn], *,
                     source_format: str = "",
                     ocr_pages: Iterable[int] = (),
                     ocr_skipped: Iterable[int] = (),
                     format_fallback: bool = False,
                     warnings: Iterable[str] = ()) -> Dict[str, Any]:
    """Return the quality block written into ``clean/<year>/<id>.json``."""
    body_chars = sum(len(turn.text) for turn in turns)
    speech_chars = _iter_speech_chars(turns)
    speaker_ids = {turn.author_id for turn in turns if turn.author_id}
    speaker_count = len(speaker_ids)
    annotation_chars = sum(
        len(note) for turn in turns for note in turn.annotations)
    header_coverage = (speech_chars / body_chars) if body_chars else 0.0
    annotation_ratio = (annotation_chars / body_chars) if body_chars else 0.0
    ratio = greek_ratio(text)

    flags = set()
    if body_chars < 5_000:
        flags.add("low_text")
    if speaker_count < 5:
        flags.add("low_speaker_count")
    if header_coverage < 0.5:
        flags.add("low_header_coverage")
    if _TOC_RE.search(text or ""):
        flags.add("toc_residue")
    if annotation_ratio > 0.2:
        flags.add("high_annotation_ratio")
    if any("no body marker" in (warning or "").lower()
           for warning in warnings):
        flags.add("no_body_marker")
    if format_fallback:
        flags.add("format_fallback")
    if ocr_pages:
        flags.add("ocr_used")
    if ocr_skipped:
        flags.add("ocr_skipped")
    if ratio and ratio < 0.5:
        flags.add("ocr_suspect")

    score = (
        0.40 * min(1.0, body_chars / 100_000)
        + 0.30 * min(1.0, speaker_count / 30)
        + 0.30 * max(0.0, min(1.0, header_coverage))
    )
    passed = (score >= 0.6 and speaker_count >= 3
              and "toc_residue" not in flags)
    return {
        "body_chars": body_chars,
        "speech_chars": speech_chars,
        "speaker_count": speaker_count,
        "header_coverage": round(header_coverage, 4),
        "annotation_ratio": round(annotation_ratio, 4),
        "greek_ratio": round(ratio, 4),
        "page_ref_count": len(_PAGE_REF_RE.findall(text or "")),
        "score": round(score, 4),
        "passed": passed,
        "flags": sorted(flags),
        "source_format": source_format,
    }
