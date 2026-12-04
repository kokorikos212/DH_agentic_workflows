"""Greek-aware text folding for the corpus search index.

SQLite's ``unicode61`` tokenizer does not remove Greek accents and it treats
Greek final sigma as a distinct character. The index therefore stores a
pre-folded copy of every searchable field and folds the query the same way:

* NFD decomposition, then combining marks removed;
* ``casefold()``;
* final sigma ``ς`` → ``σ``.

Token boundaries matter. A substring search for ``σεξ`` finds ``προσέξτε``
("notice"), which is why the FTS query uses tokens and prefix expressions
rather than ``LIKE``.
"""

from __future__ import annotations

import re
import unicodedata
from typing import List, Tuple

_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)


def fold_text(text: str) -> str:
    """Accent-stripped, case-folded search text."""
    decomposed = unicodedata.normalize("NFD", str(text or "").casefold())
    stripped = "".join(
        char for char in decomposed if not unicodedata.combining(char))
    return stripped.replace("ς", "σ")


def fold_with_offsets(text: str) -> Tuple[str, List[int]]:
    """Fold *text* and map every folded character to its original index.

    Used only for result snippets, never for bulk indexing: a 2,000-char
    chunk is cheap to fold again, while storing an offset map for 395k
    chunks would dwarf the index itself.
    """
    folded: List[str] = []
    offsets: List[int] = []
    for index, raw in enumerate(str(text or "")):
        decomposed = unicodedata.normalize("NFD", raw.casefold())
        for char in decomposed:
            if unicodedata.combining(char):
                continue
            for piece in char:
                if piece == "ς":
                    piece = "σ"
                folded.append(piece)
                offsets.append(index)
    return "".join(folded), offsets


def tokens(text: str) -> List[str]:
    """Word tokens of already-folded text."""
    return _WORD_RE.findall(fold_text(text))


def token_prefixes(text: str, *, minimum: int = 3,
                   maximum_tokens: int = 8) -> List[str]:
    """FTS prefix terms for a free-text query.

    Generic vocabulary gets a prefix term, not a substring term. The
    dictionary-backed concepts in :mod:`concepts` supply curated Greek
    expansions where morphology would otherwise be unreliable.
    """
    found: List[str] = []
    seen = set()
    for token in _WORD_RE.findall(fold_text(text)):
        if len(token) < minimum:
            continue
        if token in seen:
            continue
        seen.add(token)
        found.append(token)
        if len(found) >= maximum_tokens:
            break
    return found


def _folded_matches(text: str, query_terms: Tuple[str, ...]
                    ) -> Tuple[str, List[int], List[Tuple[int, int]]]:
    folded, offsets = fold_with_offsets(text)
    matches: List[Tuple[int, int]] = []
    for term in query_terms:
        stem = str(term).rstrip("*").strip()
        if not stem:
            continue
        start = 0
        while True:
            index = folded.find(stem, start)
            if index < 0:
                break
            if index == 0 or not folded[index - 1].isalnum():
                end = index + len(stem)
                while end < len(folded) and folded[end].isalnum():
                    end += 1
                matches.append((index, end))
            start = index + 1
    return folded, offsets, sorted(set(matches))


def _merge_highlights(ranges: List[dict]) -> List[dict]:
    merged: List[dict] = []
    for range_item in sorted(ranges, key=lambda item: (item["start"],
                                                       item["end"])):
        if merged and range_item["start"] <= merged[-1]["end"]:
            merged[-1]["end"] = max(merged[-1]["end"], range_item["end"])
        else:
            merged.append(dict(range_item))
    return merged


def highlight_ranges(text: str, query_terms: Tuple[str, ...]) -> List[dict]:
    """Every relevant match in the full text, as original-text ranges."""
    original = str(text or "")
    if not original or not query_terms:
        return []
    _folded, offsets, matches = _folded_matches(original, query_terms)
    ranges: List[dict] = []
    for start_index, end_index in matches:
        start = offsets[start_index] if start_index < len(offsets) else 0
        end = (offsets[end_index] if end_index < len(offsets)
               else len(original))
        if end > start:
            ranges.append({"start": start, "end": end})
    return _merge_highlights(ranges)


def make_snippet(text: str, query_terms: Tuple[str, ...],
                 *, max_chars: int = 360) -> Tuple[str, List[dict]]:
    """A short original-text window and the match ranges inside it.

    The folded text finds every occurrence of the concept terms; the offset
    map converts those spans back to the original (accented) text. Only
    whole-token starts count, so ``σεξ`` cannot highlight the middle of
    ``προσέξτε``. The returned ranges are relative to the returned snippet
    and are what the UI renders as ``<mark>`` elements.
    """
    original = str(text or "")
    if not original:
        return "", []
    _folded, offsets, matches = _folded_matches(original, query_terms)
    if not matches:
        snippet = original[:max_chars]
        if len(original) > max_chars:
            snippet += "…"
        return snippet, []
    best_start, best_end = matches[0]
    original_start = offsets[best_start] if best_start < len(offsets) else 0
    original_end = (offsets[best_end] if best_end < len(offsets)
                    else len(original))
    left = max(0, original_start - max_chars // 3)
    right = min(len(original), original_end + (max_chars * 2) // 3)
    prefix = "…" if left else ""
    suffix = "…" if right < len(original) else ""
    snippet = prefix + original[left:right] + suffix
    highlights: List[dict] = []
    for start_index, end_index in matches:
        match_start = offsets[start_index] if start_index < len(offsets) else 0
        match_end = (offsets[end_index] if end_index < len(offsets)
                     else len(original))
        if match_end <= left or match_start >= right:
            continue
        start = max(0, match_start - left) + len(prefix)
        end = min(right, match_end) - left + len(prefix)
        if end > start:
            highlights.append({"start": start, "end": end})
    return snippet, _merge_highlights(highlights)
