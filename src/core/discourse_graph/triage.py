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
from typing import Optional


class DiscourseGenre(str, Enum):
    SINGLE_INSTITUTIONAL_RESOLUTION = "resolution"
    MULTI_SPEAKER_DELIBERATION = "deliberation"
    SINGLE_POSITION_STATEMENT = "statement"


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
    r"(?i)^(?:https?|www|re|subject|θεμα|αποφαση|resolution|decision|"
    r"joint\s+statement|κοινη\s+δηλωση)\b"
)

#: Institutional document headers, matched against accent-stripped lower-case
#: text so that Greek uppercase (which drops accents) still matches.
_RESOLUTION_HEADER_RE = re.compile(
    r"(?m)^\s*(?:[#>*\-\s]*)"
    r"(?:resolution|decision(?:\s+(?:no\.?|number))?|joint\s+statement|"
    r"board\s+of\s+directors|general\s+assembly|council\s+resolution|"
    r"αποφαση|ψηφισμα|κοινη\s+δηλωση|διοικητικο\s+συμβουλιο|"
    r"γενικη\s+συνελευση|δ\.?\s?σ\.?)"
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
        if not _NON_SPEAKER_LABEL_RE.match(_strip_accents(label.strip()))
    }
    return matches, labels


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
