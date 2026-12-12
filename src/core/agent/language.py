"""Language policy shared by every persona turn surface.

The studio runs English-native and Greek-native personas side by side.  This
module is the one place that answers three questions for a turn:

* which prompt/display language a persona is using (``en`` or ``el``);
* whether a generated public text has leaked foreign Latin words;
* what seed a retry should use.

``TALOS_PROMPT_LANGUAGE`` may force ``en`` or ``el``.  Left unset (or set to
``auto``), the language is inferred from the persona system prompt, so a Greek
note gets Greek scaffolding without a global switch and English projects keep
byte-identical prompts.
"""

from __future__ import annotations

import os
import re
from typing import Iterable, Tuple

LANGUAGES = ("en", "el")
DEFAULT_LANGUAGE = "auto"

#: A prompt is treated as Greek when at least this share of its letters are
#: Greek.  The baseline personas are entirely Greek; mixed note metadata does
#: not move the ratio enough to matter.
GREEK_PROMPT_THRESHOLD = 0.15

_GREEK_RE = re.compile(r"[Ͱ-Ͽἀ-῿]")
_LETTER_RE = re.compile(r"[A-Za-zͰ-Ͽἀ-῿]")
#: Latin-script letters beyond ASCII (Latin-1 Supplement, Extended-A/B,
#: Additional Latin).  A multilingual model can bleed a Hungarian, German or
#: French word that an ASCII-only guard would miss (the 2026-12-08 smoke
#: produced "jövő").
_LATIN_CLASS = r"A-Za-zÀ-ɏḀ-ỿ"
_LATIN_LETTER_RE = re.compile(rf"[{_LATIN_CLASS}]")
#: Every run of letters in any script.  The general guard uses this so a CJK,
#: Cyrillic or Arabic token is caught too, not only Latin.
_ANY_WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)
_URL_OR_EMAIL_RE = re.compile(r"(?:https?://|www\.)\S+|\S+@\S+")
#: A stored-record id inside generated prose.  The prompt should never expose
#: these, but the sanitizer is a fail-safe before text enters the transcript.
_CHUNK_ID_RE = re.compile(r"\[(?:grpar|epar)-[^\]]*\]")

_TRUTHY = {"1", "true", "yes", "on"}
_FALSY = {"0", "false", "no", "off"}


def prompt_language_setting() -> str:
    """The configured policy: ``en``, ``el`` or ``auto``."""
    raw = os.environ.get("TALOS_PROMPT_LANGUAGE", "")
    value = raw.strip().lower()
    return value if value in (*LANGUAGES, "auto") else DEFAULT_LANGUAGE


def greek_ratio(text: str) -> float:
    """Share of letters in *text* that are Greek script, from 0 to 1."""
    value = str(text or "")
    letters = _LETTER_RE.findall(value)
    if not letters:
        return 0.0
    return len(_GREEK_RE.findall(value)) / len(letters)


def is_greek(text: str, *, threshold: float = GREEK_PROMPT_THRESHOLD) -> bool:
    """True when *text* is predominantly Greek script."""
    return greek_ratio(text) >= float(threshold)


def resolve_prompt_language(
    system_prompt: str = "", *, explicit: str | None = None,
) -> str:
    """Return ``en`` or ``el`` for one persona turn.

    An explicit language wins, then an explicit ``TALOS_PROMPT_LANGUAGE``;
    otherwise the persona prompt itself decides.  A blank prompt with no
    setting falls back to English, which keeps existing callers unchanged.
    """
    if explicit in LANGUAGES:
        return str(explicit)
    configured = prompt_language_setting()
    if configured in LANGUAGES:
        return configured
    return "el" if is_greek(system_prompt) else "en"


def foreign_script_words(
    text: str, *, allow: Iterable[str] = (),
) -> Tuple[str, ...]:
    """Words in *text* that are not pure Greek script.

    Uppercase Latin acronyms (RAG, NATO, EBRD) are allowed; URLs and e-mails
    are ignored.  Returned unique in first-seen order.  ``allow`` is a
    case-insensitive set of words the caller considers legitimate.
    """
    cleaned = _URL_OR_EMAIL_RE.sub(" ", str(text or ""))
    allowed = {str(word).casefold() for word in allow if str(word).strip()}
    found = []
    for match in _ANY_WORD_RE.finditer(cleaned):
        word = match.group(0)
        if word.casefold() in allowed:
            continue
        if not any(not _GREEK_RE.fullmatch(char) for char in word):
            continue  # pure Greek word
        if (_LATIN_LETTER_RE.search(word) and not _GREEK_RE.search(word)
                and word.isupper()):
            continue  # established Latin acronym
        if word not in found:
            found.append(word)
    return tuple(found)


def foreign_latin_words(
    text: str, *, allow: Iterable[str] = (),
) -> Tuple[str, ...]:
    """Latin-script words in *text*, excluding URLs and uppercase acronyms."""
    return tuple(
        word for word in foreign_script_words(text, allow=allow)
        if _LATIN_LETTER_RE.search(word))


def bleeds_foreign_script(
    text: str, *, allow: Iterable[str] = (),
) -> bool:
    """True when *text* contains any non-Greek word (acronyms allowed)."""
    return bool(foreign_script_words(text, allow=allow))


def bleeds_foreign_latin(
    text: str, *, allow: Iterable[str] = (),
) -> bool:
    """True when *text* contains at least one foreign lowercase Latin word."""
    return bool(foreign_latin_words(text, allow=allow))


def retry_seed(base_seed: int | None, attempt: int) -> int:
    """The seed for a deterministic retry: the base seed plus the attempt."""
    return int(base_seed or 0) + max(1, int(attempt))


def strip_chunk_ids(text: str) -> str:
    """Remove database chunk ids from generated prose.

    This is the last line of defence: even if an older prompt or a tool result
    exposes ``[grpar-…]``/``[epar-…]``, the id must never enter dialogue
    history, the log, or an evaluation metric.  Spacing left by the removal is
    tidied but paragraph breaks are preserved.
    """
    cleaned = _CHUNK_ID_RE.sub("", str(text or ""))
    cleaned = re.sub(r"\s+([,.;:!?])", r"\1", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    return cleaned.strip()


__all__ = [
    "DEFAULT_LANGUAGE",
    "GREEK_PROMPT_THRESHOLD",
    "LANGUAGES",
    "bleeds_foreign_latin",
    "bleeds_foreign_script",
    "foreign_latin_words",
    "foreign_script_words",
    "greek_ratio",
    "is_greek",
    "prompt_language_setting",
    "resolve_prompt_language",
    "retry_seed",
    "strip_chunk_ids",
]
