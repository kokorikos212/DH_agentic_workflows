"""Deterministic pre-flight discourse-genre classification.

No model call: the genre decides which extraction prompt is used and which
post-processing rules run, so it must be reproducible and free. The cues are
deliberately conservative — dialogue markers outrank institutional headers
because a resolution whose minutes quote speakers is still multi-speaker.
"""

from __future__ import annotations

import re
import unicodedata
from enum import Enum
from typing import NamedTuple, Optional


class DiscourseGenre(str, Enum):
    SINGLE_INSTITUTIONAL_RESOLUTION = "resolution"
    MULTI_SPEAKER_DELIBERATION = "deliberation"
    SINGLE_POSITION_STATEMENT = "statement"


#: Turn markers in the shapes transcripts actually use: `Turn 012:`,
#: `Turn 012 (Maria):`, `[Turn 012] Maria:`, `Turn 12 Maria:`. Matched against
#: accent-stripped text so Greek markers survive uppercase, which drops
#: accents. The trailing alternative accepts a letter directly after the
#: number, which is how a speaker name follows an unbracketed marker.
_TURN_BLOCK_RE = re.compile(
    r"(?im)^\s*\[?\s*(?:turn|round|speaker|ομιλητ[ηή]ς|στροφ[ηή]|"
    r"αγορευ[σς][ηή])\s*"
    r"\[?(\d+)\s*(?:[\])\(:.\-–]\s*|(?=[^\W\d_]))"
)

#: The speaker label at the start of a turn's first line: `Kostas: ...`,
#: `[Maria]: ...`, `Rep Alex: ...`. Digit-led labels are rejected so a
#: timestamp cannot become a speaker.
_TURN_SPEAKER_RE = re.compile(
    r"^\s*\[?\s*(?P<label>[^\W\d_][^:\n\[\]]{0,48}?)\s*\]?\s*:"
    r"[ \t]*(?P<body>.*)$",
    re.UNICODE,
)

#: A speaker label is a name, not a sentence. Longer labels are document
#: headers or prose that happens to contain a colon.
_MAX_SPEAKER_WORDS = 8


class SpeakingTurn(NamedTuple):
    """One turn parsed out of a transcript, with its speaker and body."""

    number: int
    speaker: str
    text: str


#: Turn markers in the shapes transcripts actually use: `Turn 012:`,
#: `Turn 012 (Maria):`, `[Turn 012] Maria:`. Matched against accent-stripped
#: text so Greek markers survive uppercase, which drops accents.
_TURN_LINE_RE = re.compile(
    r"(?im)^\s*\[?\s*(?:turn|round|speaker|ομιλητης|στροφη|αγορευση)\s*"
    r"\[?\d+\s*[\])\(:.\-–]"
)

#: A line beginning with a letter-led label and a colon followed by content.
#: `14:30` cannot match because the first character class excludes digits,
#: which is the point: timestamps are not speakers.
_SPEAKER_LINE_RE = re.compile(
    r"(?m)^\s*(?P<label>[^\W\d_][^:\n]{0,48}):[ \t]+\S",
    re.UNICODE,
)

#: Labels that announce a document section rather than a speaker. Matched
#: against accent-stripped text for the same reason as the header pattern:
#: uppercase Greek drops accents, so ΘΕΜΑ/ΑΠΟΦΑΣΗ must match θεμα/αποφαση.
_NON_SPEAKER_LABEL_RE = re.compile(
    r"(?i)^(?:https?|www|re|subject|θεμα|αποφαση|ανακοινωση|καταγγελια|"
    r"resolution|decision|joint\s+statement|κοινη\s+δηλωση)\b"
)

#: A colon at the end of a sentence-like line looks like a speaker label to
#: ``_SPEAKER_LINE_RE``: ``Let us now turn to the following:``.  Reject clause
#: and procedural openers (matched against accent-stripped lowercase text)
#: so they never become a Speaker, an IssueBrief actor, or a genre cue.
_NON_SPEAKER_PHRASE_RE = re.compile(
    r"(?i)^(?:"
    r"let\s+us|let's|let\s+me|we\s+(?:will|shall|can|should|must|are|were|"
    r"have|need|now|turn|move|begin|start)|"
    r"i\s+(?:will|shall|can|should|must|am|have|want|would|think|believe|"
    r"need|turn)|you\s+|they\s+|he\s+|she\s+|it\s+|there\s+|here\s+|"
    r"(?:now|next|first|second|third|fourth|finally|then|so|well|okay|ok)\b|"
    r"(?:in|on|at|for|with|by|from|to|after|before|during|regarding|"
    r"concerning)\s+(?:this|that|these|those|the|a|an|our|your|my|his|her|"
    r"their)\b|(?:the\s+following|following)\b|"
    r"(?:thank|thanks|please|good\s+(?:morning|evening|afternoon)|welcome|"
    r"greetings)\b|(?:moving|turning|looking|going)\s+(?:on|to|at|into)\b|"
    r"(?:as\s+(?:we|i|you|they|mentioned|noted|discussed)|however|therefore|"
    r"thus|moreover|furthermore|meanwhile|consequently|"
    r"in\s+(?:conclusion|summary|addition))\b|"
    r"(?:ας\s|να\s|θα\s|δεν\s|τωρα\s|στη\s+συνεχεια|πρωτον|δευτερον|"
    r"τριτον|τελος|συνοψιζοντας|σχετικα\s+με|οσον\s+αφορα)"
    r")"
)


def looks_like_speaker_label(label: str) -> bool:
    """True only for a person/role label, never a sentence or section header."""
    cleaned = " ".join(str(label or "").strip(" []()").split())
    if not cleaned or len(cleaned.split()) > _MAX_SPEAKER_WORDS:
        return False
    stripped = _strip_accents(cleaned)
    if _NON_SPEAKER_LABEL_RE.match(stripped):
        return False
    if _NON_SPEAKER_PHRASE_RE.match(stripped):
        return False
    return True

#: Institutional document headers, matched against accent-stripped lower-case
#: text so that Greek uppercase (which drops accents) still matches.
#: ``Απόφαση ΔΣ``, ``Καταγγελία`` and ``Ανακοίνωση`` are the collective
#: shapes: a single body speaking, never turn-taking.
_RESOLUTION_HEADER_RE = re.compile(
    r"(?m)^\s*(?:[#>*\-\s]*)"
    r"(?:resolution|decision(?:\s+(?:no\.?|number))?|joint\s+statement|"
    r"board\s+of\s+directors|general\s+assembly|council\s+resolution|"
    r"αποφαση|ψηφισμα|κοινη\s+δηλωση|διοικητικο\s+συμβουλιο|"
    r"γενικη\s+συνελευση|δ\.?\s?σ\.?|καταγγελια|ανακοινωση)"
)


def _strip_accents(text: str) -> str:
    """Lower-case and remove combining marks, preserving line structure."""
    decomposed = unicodedata.normalize("NFD", text.lower())
    return "".join(char for char in decomposed
                   if not unicodedata.combining(char))


def coerce_genre(value: DiscourseGenre | str | None) -> Optional[DiscourseGenre]:
    """Return a genre for an enum, short value or member name; else ``None``."""
    if value is None:
        return None
    if isinstance(value, DiscourseGenre):
        return value
    text = str(value).strip()
    if not text:
        return None
    try:
        return DiscourseGenre(text.lower())
    except ValueError:
        return DiscourseGenre.__members__.get(text.upper())


def _speaker_labels(text: str) -> tuple[list[str], set[str]]:
    matches = _SPEAKER_LINE_RE.findall(text)
    labels = {
        " ".join(label.lower().split())
        for label in matches
        if looks_like_speaker_label(label)
    }
    return matches, labels


def _split_speaker(segment: str) -> tuple[str, str]:
    """Return ``(speaker, body)`` for one turn block.

    Looks at the first two lines so `Turn 3:` followed by `Maria: …` still
    attributes the turn. A label that is a section header or a whole
    sentence is not a speaker.
    """
    lines = segment.splitlines()
    for index, line in enumerate(lines[:2]):
        match = _TURN_SPEAKER_RE.match(line)
        if not match:
            continue
        label = " ".join(match.group("label").strip(" []()").split())
        if not looks_like_speaker_label(label):
            continue
        body = " ".join([match.group("body"), *lines[index + 1:]]).strip()
        return label, body
    return "", " ".join(lines).strip()


def _parse_speaker_lines(text: str) -> list[SpeakingTurn]:
    """Split a transcript that labels turns only as ``Name: utterance``.

    Used when no explicit turn marker exists. Each speaker line opens a turn
    that runs until the next speaker line; headers and sentence-like labels
    are skipped, mirroring :func:`_split_speaker`. Numbering is document
    order, so the same transcript always yields the same turn IRIs.
    """
    matches = list(_SPEAKER_LINE_RE.finditer(text))
    turns: list[SpeakingTurn] = []
    for index, match in enumerate(matches):
        label = " ".join(match.group("label").strip(" []()").split())
        if not looks_like_speaker_label(label):
            continue
        end = (matches[index + 1].start()
               if index + 1 < len(matches) else len(text))
        # The label is the speaker, not the utterance. Carrying ``Maria:``
        # into ``text`` put the speaker's own name inside every claimText
        # and anchor derived from a plain ``Name: …`` transcript.
        body = text[match.start():end].split(":", 1)[1].strip()
        turns.append(SpeakingTurn(len(turns) + 1, label, body))
    return turns


def parse_speaking_turns(text: str) -> list[SpeakingTurn]:
    """Split a transcript into turns. Deterministic and model-free.

    Returns one :class:`SpeakingTurn` per turn, in document order. Explicit
    markers (``Turn 12 Maria:``) win; a dialogue written as plain
    ``Maria: …`` lines falls back to speaker-line splitting. The speaker is
    empty when the marker line carries no name; callers decide whether an
    unnamed turn can be attributed to an extracted Person.
    """
    if not text:
        return []
    matches = list(_TURN_BLOCK_RE.finditer(text))
    if not matches:
        return _parse_speaker_lines(text)
    turns = []
    for index, match in enumerate(matches):
        end = (matches[index + 1].start()
               if index + 1 < len(matches) else len(text))
        speaker, body = _split_speaker(text[match.end():end].strip("\n"))
        turns.append(SpeakingTurn(int(match.group(1)), speaker, body))
    return turns


def detect_discourse_genre(text: str) -> DiscourseGenre:
    """Classify a corpus before synthesis. Never calls a model, never raises."""
    if not text or not text.strip():
        return DiscourseGenre.SINGLE_POSITION_STATEMENT

    speaker_matches, labels = _speaker_labels(text)
    if len(speaker_matches) >= 2 and len(labels) >= 2:
        return DiscourseGenre.MULTI_SPEAKER_DELIBERATION
    if len(_TURN_LINE_RE.findall(_strip_accents(text))) >= 2:
        return DiscourseGenre.MULTI_SPEAKER_DELIBERATION
    if _RESOLUTION_HEADER_RE.search(_strip_accents(text)):
        return DiscourseGenre.SINGLE_INSTITUTIONAL_RESOLUTION
    return DiscourseGenre.SINGLE_POSITION_STATEMENT
