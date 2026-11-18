"""Normalise official *praktika* into speaker-attributed turns.

The cleaner is intentionally conservative about language and aggressive only
about document furniture. Page headers, bare page numbers, table-of-contents
pages and audience annotations are removed; punctuation, accentuation and
the speaker's wording are preserved because they are the style signal the
downstream model is meant to learn.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import replace
from typing import Dict, Iterable, List, Sequence, Tuple

from .models import CleanedSession, Turn
from .quality import evaluate_session, is_vote_text
from .speakers import (
    SpeakerHeader,
    assemble_header_lines,
    fold_name,
    is_procedural_text,
    parse_speaker_header,
)

_ANNOTATION_WORDS = (
    "χειροκροτημα", "χειροκροτηματα", "θορυβος", "γελια", "επικυρωση",
    "ανακοινωνεται", "ανακοινωνονται", "ανακοινωση", "ψηφοφορια",
    "διακοπη", "πτερυγα", "αιθουσα", "ζητειται", "επικροτηση",
    "ενταση", "συνομιλιες", "μουρμουρητα", "αποδοκιμασια", "κωδων",
    "ψηφος", "αποχωρηση", "προσελευση", "διαβουλευση", "χειροκροτουν",
    "χειροκροτησε", "εγερση", "σηκωνονται", "αποχωρουν",
)
_PAGE_NUMBER_RE = re.compile(r"^\s*\d{3,4}\s*$")
_AGENDA_RE = re.compile(r"^\s*(\d{1,3})[.)]\s+(.+)$")
_PAGE_TAIL_RE = re.compile(r",?\s*σελ\.\s*[\d,\s\-–—]+$", re.IGNORECASE)
_FURNITURE_RE = (
    re.compile(r"^\s*ΠΡΑΚΤΙΚΑ\s+ΒΟΥΛΗΣ.*$", re.IGNORECASE),
    re.compile(
        r"^\s*ΣΥΝΕΔΡΙΑΣΗ\s+[Α-ΩA-ZΆΈΉΊΌΎΏ].*?\d{1,2}\s+"
        r"[Α-ΩΆΈΉΊΌΎΏ]+\s+\d{4}\s*$", re.IGNORECASE),
    re.compile(r"^\s*[Α-ΩΆΈΉΊΌΎΏ]{1,4}[’'΄]?\s*ΠΕΡΙΟΔΟΣ\s*$",
               re.IGNORECASE),
    re.compile(r"^\s*ΣΥΝΟΔΟΣ\s+[Α-ΩΆΈΉΊΌΎΏ]{1,4}[’'΄]?\s*$",
               re.IGNORECASE),
    re.compile(
        r"^\s*ΠΡΟΕΔΡΕΥΟΜΕΝΗΣ\s+ΚΟΙΝΟΒΟΥΛΕΥΤΙΚΗΣ\s+ΔΗΜΟΚΡΑΤΙΑΣ\s*$",
        re.IGNORECASE),
)
_MARKER_RE = re.compile(r"ΑΘΗΝΑ.*ΣΗΜΕΡΑ", re.IGNORECASE)
_INLINE_FURNITURE_RE = (
    re.compile(
        r"(?:\b\d{3,4}\s+)?ΠΡΑΚΤΙΚΑ\s+ΒΟΥΛΗΣ"
        r"(?:\s*\(ΟΛΟΜΕΛΕΙΑ\))?\s*"),
    re.compile(
        r"(?:\b\d{3,4}\s+)?ΣΥΝΕΔΡΙΑΣΗ\s+[Α-ΩA-ZΆΈΉΊΌΎΏ]"
        r"[^\n]{0,80}?\d{4}\s*"),
    re.compile(r"\bΑΛΛΑΓΗ\s+ΣΕΛΙΔΑΣ\b\s*", re.IGNORECASE),
)


def normalize_text(raw: str) -> str:
    """Apply Unicode and whitespace normalization without rewriting style."""
    text = str(raw or "")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\x0c", "\n")
    text = text.replace("﻿", "")
    text = text.replace("­", "").replace("​", "")
    text = text.replace("‌", "").replace("‍", "")
    text = text.replace(" ", " ").replace("µ", "μ")
    text = unicodedata.normalize("NFC", text)
    cleaned_chars = []
    for char in text:
        if char in "\n\t":
            cleaned_chars.append(char)
        elif unicodedata.category(char).startswith("C"):
            continue
        else:
            cleaned_chars.append(char)
    text = "".join(cleaned_chars)
    lines = [line.rstrip() for line in text.split("\n")]
    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _is_furniture(line: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return False
    if _PAGE_NUMBER_RE.match(stripped):
        return True
    if re.match(r"^ΑΛΛΑΓΗ\s+ΣΕΛΙΔΑΣ\b", stripped, re.IGNORECASE):
        return True
    compact = "".join(stripped.split())
    if compact.upper().startswith("ΠΡΑΚΤΙΚΑΒΟΥΛΗΣ"):
        return True
    return any(pattern.match(stripped) for pattern in _FURNITURE_RE)


def remove_page_furniture(lines: Iterable[str]) -> List[str]:
    """Drop running headers, bare page numbers and chapter labels.

    PDF extraction sometimes fuses a page number and a running header with
    the last body line, so the inline patterns are applied to every line,
    not only to lines that consist entirely of furniture.
    """
    output: List[str] = []
    for line in lines:
        if _is_furniture(line):
            continue
        cleaned = line
        for pattern in _INLINE_FURNITURE_RE:
            cleaned = pattern.sub(" ", cleaned)
        if cleaned.strip():
            output.append(cleaned.rstrip())
    return output


def _join_balanced_parenthetical_blocks(lines: Iterable[str]) -> List[str]:
    """Join a parenthetical block that spans several extracted lines.

    Stage directions such as ``(Ανακοινώνονται προς το Σώμα ...`` can wrap
    over many paragraphs. Joining them before segmentation prevents the
    continuation from being attributed to the previous speaker.
    """
    output: List[str] = []
    buffer: List[str] = []
    depth = 0
    for line in lines:
        stripped = line.strip()
        if buffer:
            buffer.append(stripped)
            depth += stripped.count("(") - stripped.count(")")
            if depth <= 0:
                output.append(" ".join(buffer))
                buffer = []
                depth = 0
            continue
        if (stripped.startswith("(")
                and stripped.count("(") > stripped.count(")")):
            buffer = [stripped]
            depth = stripped.count("(") - stripped.count(")")
            continue
        output.append(line)
    if buffer:
        output.extend(buffer)
    return output


def find_body_start(lines: Sequence[str]) -> Tuple[int, str]:
    """Return ``(index, kind)`` where the stenographic body begins."""
    for index, line in enumerate(lines):
        if _MARKER_RE.search(fold_name(line).upper()):
            return index, "marker"
    for index, line in enumerate(lines):
        if parse_speaker_header(line):
            return index, "header"
    return 0, "none"


def extract_agenda(lines: Iterable[str]) -> List[str]:
    """Collect numbered agenda items from the table of contents."""
    items: List[str] = []
    for line in lines:
        match = _AGENDA_RE.match(line)
        if not match:
            continue
        text = _PAGE_TAIL_RE.sub("", match.group(2)).strip(" .·-")
        if len(text) >= 8:
            items.append(text)
    return items[:100]


def _join_body_lines(lines: Iterable[str]) -> str:
    """Join wrapped lines, undoing PDF hyphenation inside a turn."""
    parts: List[str] = []
    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        if not parts:
            parts.append(line)
            continue
        previous = parts[-1]
        if (previous.endswith("-") and len(previous) >= 2
                and re.match(r"[α-ωά-ώ]", previous[-2])
                and re.match(r"[α-ωά-ώ]", line[0])):
            parts[-1] = previous[:-1] + line
        elif previous.endswith("(") and line.startswith(")"):
            parts[-1] = previous + line
        else:
            parts.append(line)
    text = " ".join(parts)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _extract_annotations(text: str) -> Tuple[str, List[str]]:
    """Move stage directions out of the spoken text."""
    annotations: List[str] = []

    def replace_group(match: re.Match[str]) -> str:
        content = " ".join(match.group(1).split())
        folded = fold_name(content)
        if any(word in folded for word in _ANNOTATION_WORDS):
            annotations.append(content)
            return " "
        return match.group(0)

    cleaned = re.sub(r"\(([^()]*)\)", replace_group, text or "")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned, annotations


def _classify_turn(header: SpeakerHeader, text: str) -> str:
    if header.is_presiding:
        if len(text) < 500 or is_procedural_text(text):
            return "procedural"
        return "speech"
    if not text:
        return "procedural"
    if len(text) < 120:
        return "interjection"
    if is_vote_text(text):
        return "vote"
    return "speech"


def segment_turns(lines: Sequence[str]) -> Tuple[List[Turn], str]:
    """Segment a normalised body into turns and return ``(turns, preamble)``."""
    logical = assemble_header_lines(lines)
    turns: List[Turn] = []
    preamble_lines: List[str] = []
    current: Dict[str, object] | None = None
    current_presiding: SpeakerHeader | None = None
    annotation_lines: List[str] | None = None
    annotation_depth = 0

    def finalize() -> None:
        nonlocal current
        if current is None:
            return
        header = current["header"]
        assert isinstance(header, SpeakerHeader)
        body_text = _join_body_lines(current["lines"])  # type: ignore[arg-type]
        text, annotations = _extract_annotations(body_text)
        annotations = list(current.get("annotations") or []) + annotations
        current = None
        if not text and not annotations:
            return
        if not text and annotations:
            text = ""
        segment_type = _classify_turn(header, text)
        speaker_type = header.speaker_type
        author_id = header.author_id
        if speaker_type == "presiding":
            author_id = ""
        quality_flags: List[str] = []
        if segment_type == "interjection":
            quality_flags.append("short_turn")
        if header.speaker_type == "presiding":
            quality_flags.append("generic_presiding")
        turns.append(Turn(
            turn_index=len(turns),
            segment_type=segment_type,
            speaker_name=header.name,
            speaker_name_raw=header.name_raw,
            speaker_key=header.speaker_key,
            author_id=author_id,
            speaker_role=header.role,
            speaker_alias=header.alias,
            speaker_party=header.party,
            speaker_type=speaker_type,
            is_presiding=header.is_presiding,
            text=text,
            annotations=annotations,
            quality_flags=quality_flags,
        ))

    for line in logical:
        stripped = line.strip()
        if annotation_lines is not None:
            if parse_speaker_header(stripped) is None:
                annotation_lines.append(stripped)
                annotation_depth += stripped.count("(") - stripped.count(")")
                if annotation_depth <= 0:
                    block = " ".join(annotation_lines)
                    _, notes = _extract_annotations(block)
                    if current is not None:
                        if notes:
                            current["annotations"].extend(notes)  # type: ignore[union-attr]
                        else:
                            current["lines"].append(block)  # type: ignore[union-attr]
                    annotation_lines = None
                elif len(annotation_lines) >= 20:
                    if current is not None:
                        current["lines"].extend(annotation_lines)  # type: ignore[union-attr]
                    annotation_lines = None
                continue
            block = " ".join(annotation_lines)
            _, notes = _extract_annotations(block)
            if current is not None and notes:
                current["annotations"].extend(notes)  # type: ignore[union-attr]
            elif current is not None:
                current["lines"].append(block)  # type: ignore[union-attr]
            annotation_lines = None

        folded = fold_name(stripped)
        if (stripped.startswith("(")
                and stripped.count("(") > stripped.count(")")
                and any(word in folded for word in _ANNOTATION_WORDS)):
            annotation_lines = [stripped]
            annotation_depth = stripped.count("(") - stripped.count(")")
            continue

        header = parse_speaker_header(line)
        if header is not None:
            finalize()
            if (header.is_presiding and header.speaker_type == "person"
                    and header.author_id):
                current_presiding = header
            elif (header.is_presiding
                  and header.speaker_type == "presiding"
                  and current_presiding is not None):
                header = replace(
                    header,
                    name=current_presiding.name,
                    name_raw=current_presiding.name_raw,
                    speaker_key=current_presiding.speaker_key,
                    author_id=current_presiding.author_id,
                    speaker_type="person",
                )
            current = {
                "header": header,
                "lines": [header.body] if header.body.strip() else [],
                "annotations": [],
            }
            continue
        if current is None:
            preamble_lines.append(line)
        else:
            current["lines"].append(line)  # type: ignore[union-attr]
    finalize()
    preamble = _join_body_lines(preamble_lines)
    return turns, preamble


def clean_transcript(
    text: str, *,
    session_id: str,
    session_date: str,
    session_date_label: str = "",
    period: str = "",
    series: str = "",
    session_number: str = "",
    session_title: str = "",
    source_url: str = "",
    source_path: str = "",
    source_format: str = "",
    source_sha256: str = "",
    ocr_pages: Iterable[int] = (),
    ocr_skipped: Iterable[int] = (),
    format_fallback: bool = False,
    warnings: Iterable[str] = (),
) -> CleanedSession:
    """Clean one extracted transcript and return its speaker turns."""
    normalized = normalize_text(text)
    lines = remove_page_furniture(normalized.split("\n"))
    body_index, body_kind = find_body_start(lines)
    agenda = extract_agenda(lines[:body_index])
    turns, preamble = segment_turns(lines[body_index:])

    session_warnings = list(warnings)
    if body_kind == "none":
        session_warnings.append(
            "no body marker or speaker header was found; the whole "
            "document was treated as preamble")
    body_text = "\n".join(lines[body_index:])
    quality = evaluate_session(
        body_text, turns, source_format=source_format,
        ocr_pages=ocr_pages, ocr_skipped=ocr_skipped,
        format_fallback=format_fallback, warnings=session_warnings)
    return CleanedSession(
        session_id=session_id,
        session_date=session_date,
        session_date_label=session_date_label or session_date,
        period=period,
        series=series,
        session_number=session_number,
        session_title=session_title,
        source_url=source_url,
        source_path=source_path,
        source_format=source_format,
        source_sha256=source_sha256,
        agenda=agenda,
        preamble=preamble,
        turns=turns,
        quality=quality,
        warnings=session_warnings,
    )
