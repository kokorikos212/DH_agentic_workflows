"""Text normalisation shared by catalogue parsing, matching and file naming.

Classical titles arrive with accents, catalogue numbers ("M. 19"), opus
numbers and punctuation that vary between Wikipedia and YouTube. Matching
works to album tracks therefore compares a normalised form, while folder
names get a filesystem-safe slug.
"""

from __future__ import annotations

import re
import unicodedata
from typing import List, Set

#: Words that carry no identifying weight in a work title. Kept deliberately
#: small: over-filtering makes short titles match everything.
_STOPWORDS: Set[str] = {
    "a", "an", "the", "of", "for", "and", "in", "on", "to", "from", "with",
    "by", "at", "as", "no", "nos", "nr", "op", "opus", "de", "la", "le",
    "les", "des", "du", "et", "en", "pour", "sur", "dans", "au", "aux", "un",
    "une", "der", "die", "das", "und", "von", "zu", "il", "lo", "gli",
}


def strip_accents(text: str) -> str:
    """Fold accents to ASCII (Boléro → Bolero)."""
    decomposed = unicodedata.normalize("NFKD", text or "")
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def normalize(text: str) -> str:
    """Lowercase, accent-fold and reduce to alphanumeric words.

    Roman numerals are left alone; they distinguish "Piano Concerto No. 1"
    from "No. 2" after the punctuation is gone.
    """
    text = strip_accents(text or "").lower()
    text = text.replace("&", " and ")
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def tokens(text: str) -> List[str]:
    """Significant words of a title, stopwords removed.

    Single-character tokens ("g" in "Concerto in G") are kept only when they
    are not a stopword: they can be the key in a key signature.
    """
    return [word for word in normalize(text).split()
            if word not in _STOPWORDS]


def slugify(text: str, *, fallback: str = "untitled", max_length: int = 90) -> str:
    """Filesystem-safe name that keeps readable words.

    The result never contains a path separator, starts or ends with a dot, or
    is empty. Windows reserved device names are suffixed defensively; the
    Studio may run on a mounted share.
    """
    folded = strip_accents(text or "").strip()
    folded = re.sub(r"[^\w\s.-]+", "", folded, flags=re.UNICODE)
    folded = re.sub(r"[\s_]+", " ", folded)
    folded = folded.strip(" .-")
    if not folded:
        folded = fallback
    if len(folded) > max_length:
        folded = folded[:max_length].rstrip(" .-")
    reserved = {"con", "prn", "aux", "nul", *(f"com{i}" for i in range(1, 10)),
                *(f"lpt{i}" for i in range(1, 10))}
    if folded.lower() in reserved:
        folded = f"{folded}_"
    return folded or fallback


def human_duration(seconds: int | float | None) -> str:
    """Render seconds as ``H:MM:SS`` (or ``M:SS``), for reports and logs."""
    total = int(seconds or 0)
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    return (f"{hours}:{minutes:02d}:{secs:02d}" if hours
            else f"{minutes}:{secs:02d}")
