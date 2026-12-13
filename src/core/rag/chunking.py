"""Sentence-aware fine chunking for persona memory.

Parliamentary speeches are long, multi-topic turns.  Embedding a whole
speech dilutes every argument into one vector, so retrieval returns a broad
"about this debate" match instead of the one passage that answers a query.
This module splits text at sentence boundaries and packs the sentences into
overlapping windows of roughly ``target_words`` words.

The splitter is deliberately Greek-and-English aware.  A plain
``(?<=[.!;·?])\\s+`` split would cut after the abbreviations that dominate
parliamentary prose (``κ.``, ``αρ.``, ``ν.``, ``π.χ.``, ``κ.λπ.``,
``Mr.``, ``Dr.``), producing sentence fragments that lose their subject.

Sub-chunk ids are deterministic: ``<parent-id>-s01``, ``<parent-id>-s02``,
...  Re-running the same source therefore upserts the same Qdrant points
instead of creating a second copy.  ``context_prefix`` adds a short speaker
and date header to the *indexed* text while the original metadata stays
untouched, so a retrieved passage is self-describing and still filterable.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence

from .schemas import MemoryChunk

#: Target size of one retrieved passage.  ~160 words is roughly 200-220
#: Greek or English tokens: large enough for an argument, small enough that
#: a single claim dominates the vector.
DEFAULT_TARGET_WORDS = 160
DEFAULT_OVERLAP_WORDS = 30
DEFAULT_MIN_WORDS = 35
DEFAULT_MAX_WORDS = 200

#: Qdrant/LlamaIndex cite ids may be at most 80 characters.
_MAX_CHUNK_ID = 80

_BOUNDARY = re.compile(r"(?<=[.!;·?])\s+")
_INITIALS = re.compile(r"^(?:[A-Za-zΑ-ΩΆ-Ώ]\.){1,3}$")
_MULTI_DOT = re.compile(r"^(?:[A-Za-zΑ-Ωα-ωΆ-Ώά-ώ]\.){2,}$")

#: Abbreviations whose final period is not a sentence boundary.  Comparison
#: is case-folded; Greek final sigma does not occur in these tokens.
_ABBREVIATIONS = frozenset({
    "κ.", "κα.", "καθηγ.", "δρ.", "δρα.", "κ.λπ.", "κ.λπ", "κ.ο.κ.",
    "αρ.", "αριθ.", "ν.", "π.χ.", "μ.χ.", "δηλ.", "σελ.", "παρ.", "εδ.",
    "βλ.", "πρβλ.", "εξ.", "π.δ.", "υ.α.", "α.π.", "ο.π.", "ε.π.",
    "mr.", "mrs.", "ms.", "dr.", "prof.", "st.", "vs.", "etc.",
    "e.g.", "i.e.", "cf.", "al.", "no.", "fig.", "approx.",
})

_LEADING_PUNCT = "«»\"'“‘([{"
_TRAILING_PUNCT = "»\"'”’)]}"

#: The stored ``[Speaker: … | Date: …]`` header.  It is metadata for the
#: reader, not prose, so chunk repair must never cut into it.
_CONTEXT_PREFIX = re.compile(r"^(\[[^\]]*:[^\]]*\])\s*")
_GREEK_LETTER = re.compile(r"[Ͱ-Ͽἀ-῿]")


@dataclass(frozen=True)
class TextChunk:
    """One packed passage and the sentence indices it covers."""

    text: str
    word_count: int
    sentence_start: int
    sentence_end: int


def _word_count(text: str) -> int:
    return len(text.split())


def _last_token(prefix: str) -> str:
    stripped = prefix.rstrip()
    if not stripped:
        return ""
    token = stripped.rsplit(None, 1)[-1]
    return token.lstrip(_LEADING_PUNCT).rstrip(_TRAILING_PUNCT)


def _is_abbreviation(prefix: str) -> bool:
    """True when the period ending *prefix* belongs to an abbreviation."""
    token = _last_token(prefix)
    if not token:
        return False
    lowered = token.casefold()
    if lowered in _ABBREVIATIONS:
        return True
    if _INITIALS.fullmatch(token):
        return True
    if _MULTI_DOT.fullmatch(token):
        return True
    # A numbered Greek article/law reference: "αρ. 5", "ν. 1234/2020".
    if re.fullmatch(r"(?:αρ|αριθ|ν|παρ|σελ)\.", lowered):
        return True
    return False


def split_sentences(text: str) -> List[str]:
    """Split Greek/English prose on sentence boundaries.

    Abbreviations keep their following token attached, so
    ``Ο κ. Μητσοτάκης μίλησε.`` is one sentence while a real full stop still
    splits.  Whitespace is normalised; an empty input returns ``[]``.
    """
    normalised = re.sub(r"\s+", " ", text or "").strip()
    if not normalised:
        return []

    sentences: List[str] = []
    start = 0
    for match in _BOUNDARY.finditer(normalised):
        candidate = normalised[start:match.start()].strip()
        if not candidate:
            start = match.end()
            continue
        if _is_abbreviation(candidate):
            continue
        sentences.append(candidate)
        start = match.end()
    tail = normalised[start:].strip()
    if tail:
        sentences.append(tail)
    return sentences


def split_context_prefix(text: str) -> tuple[str, str]:
    """Separate a stored ``[Speaker: … | Date: …]`` header from content."""
    match = _CONTEXT_PREFIX.match(text or "")
    if match is None:
        return "", str(text or "").strip()
    return match.group(1), text[match.end():].strip()


def first_word(text: str) -> str:
    """The first whitespace-delimited token of *text*, or ``""``."""
    stripped = (text or "").lstrip()
    return stripped.split(None, 1)[0] if stripped else ""


def starts_mid_word(text: str) -> bool:
    """True when *text* looks cut at a character, not a word boundary.

    Parliamentary prose starts a sentence with an uppercase letter, a digit
    or an opening quote followed by one of those.  A lowercase first token is
    a continuation from an overlapping split; a one- or two-character token
    is the tail of a word (``μεία``, ``ιδήποτε``, ``κο``, ``α``, ``υχώς``).
    """
    token = first_word(text).lstrip(_LEADING_PUNCT)
    core = token.rstrip(_TRAILING_PUNCT)
    if not core:
        return False
    if core[0].isdigit() or core[0].isupper():
        return False
    if not core[0].isalpha():
        return False
    # A one- or two-character token is a cut fragment in any language.  A
    # longer lowercase token is treated as a continuation only in Greek
    # prose; synthetic English fixtures and bullet points legitimately start
    # lowercase and must not lose their first word.
    return len(core) <= 2 or bool(_GREEK_LETTER.search(text or ""))


def drop_partial_prefix(text: str) -> str:
    """Drop the first token of a chunk known to start mid-word."""
    stripped = (text or "").lstrip()
    parts = stripped.split(None, 1)
    return parts[1].lstrip() if len(parts) == 2 else ""


@dataclass(frozen=True)
class LeadingRepair:
    """What a leading-fragment repair removed, for auditability."""

    body: str
    dropped_token: str = ""
    dropped_sentences: int = 0
    changed: bool = False


def repair_leading_text(text: str) -> LeadingRepair:
    """Snap a character-cut chunk to the next whole sentence.

    A corpus split that starts at an arbitrary character offset can begin in
    the middle of a word and therefore in the middle of a sentence.  The
    partial token is dropped first; when the remainder is still a lowercase
    continuation, the broken sentence is dropped too so every surviving
    chunk starts at a real sentence boundary.  A body that already starts a
    sentence is returned unchanged.
    """
    body = (text or "").strip()
    if not body or not starts_mid_word(body):
        return LeadingRepair(body=body)
    token = first_word(body)
    remainder = drop_partial_prefix(body)
    sentences = split_sentences(remainder)
    dropped_sentences = 0
    if len(sentences) > 1:
        dropped_sentences = 1
        remainder = " ".join(sentences[1:]).strip()
    if not remainder:
        # The chunk was one unfinished sentence; keep what remains rather
        # than returning an empty record.
        return LeadingRepair(body=body, dropped_token=token, changed=True)
    return LeadingRepair(
        body=remainder, dropped_token=token,
        dropped_sentences=dropped_sentences, changed=True)


def sanitize_and_chunk_text(
    text: str, *,
    target_words: int = DEFAULT_TARGET_WORDS,
    overlap_words: int = DEFAULT_OVERLAP_WORDS,
    min_words: int = DEFAULT_MIN_WORDS,
    max_words: int = DEFAULT_MAX_WORDS,
    include_prefix: bool = True,
) -> List[TextChunk]:
    """Repair a possibly character-cut passage and chunk it sentence-aware.

    This is the ingestion entry point that keeps raw or legacy text from
    leaking a mid-word fragment into the first embedded chunk.  A stored
    ``[Speaker: …]`` header is split off before repair and re-attached to
    every returned passage when ``include_prefix`` is true, so a retrieved
    record stays self-describing.

    The prefix consumes part of the word budget exactly as
    :func:`chunk_memory_chunk` does, so ``max_words`` remains an upper bound
    on the indexed text rather than on the body alone.
    """
    prefix, body = split_context_prefix(text)
    body = repair_leading_text(body).body
    if not body:
        return []

    prefix_words = _word_count(prefix) if (prefix and include_prefix) else 0
    content_max = max(1, int(max_words) - prefix_words)
    content_target = min(int(target_words), content_max)
    content_min = min(int(min_words), content_max)
    content_overlap = min(int(overlap_words), max(0, content_target - 1))
    pieces = chunk_text(
        body, target_words=content_target, overlap_words=content_overlap,
        min_words=content_min, max_words=content_max)
    if not pieces or not prefix or not include_prefix:
        return pieces
    return [
        TextChunk(
            text=f"{prefix} {piece.text}".strip(),
            word_count=piece.word_count + prefix_words,
            sentence_start=piece.sentence_start,
            sentence_end=piece.sentence_end,
        )
        for piece in pieces
    ]


def _split_long_sentences(sentences: Iterable[str], *, target_words: int,
                          max_words: int) -> List[str]:
    """Break a sentence longer than *max_words* into word-bounded pieces."""
    pieces: List[str] = []
    for sentence in sentences:
        words = sentence.split()
        if len(words) <= max_words:
            pieces.append(sentence)
            continue
        step = max(1, min(target_words, max_words))
        for offset in range(0, len(words), step):
            piece = " ".join(words[offset:offset + step]).strip()
            if piece:
                pieces.append(piece)
    return pieces


def _pack_ranges(pieces: Sequence[str], *, target_words: int,
                 overlap_words: int, min_words: int,
                 max_words: int) -> List[tuple[int, int]]:
    """Greedy sentence packing; returns ``(start, end)`` slice pairs."""
    if not pieces:
        return []
    total = len(pieces)
    ranges: List[tuple[int, int]] = []
    start = 0
    while start < total:
        end = start
        words = 0
        while end < total:
            candidate = _word_count(pieces[end])
            if end > start and words + candidate > max_words:
                break
            words += candidate
            end += 1
            if words >= target_words:
                break
        ranges.append((start, end))

        if end >= total:
            break

        # Carry the trailing sentence(s) of this window into the next one.
        overlap_start = end
        overlap_words_seen = 0
        cursor = end - 1
        while cursor >= start:
            candidate = _word_count(pieces[cursor])
            if overlap_words_seen + candidate > overlap_words:
                break
            overlap_words_seen += candidate
            overlap_start = cursor
            cursor -= 1
        if overlap_start == end and overlap_words > 0:
            # No sentence fits the overlap budget.  Carry the last sentence
            # when it is small enough to be a prefix of the next window.
            last = _word_count(pieces[end - 1])
            if end - 1 > start and last <= max_words:
                overlap_start = end - 1
        next_start = overlap_start if overlap_start < end else end
        if next_start <= start:
            next_start = start + 1
        start = next_start

    # A tiny trailing fragment is merged into the preceding window without
    # duplicating the overlap: both ranges are rebuilt from the same pieces.
    merged: List[tuple[int, int]] = []
    for start, end in ranges:
        if merged:
            prev_start, prev_end = merged[-1]
            unique_words = sum(_word_count(pieces[i])
                               for i in range(prev_start, end))
            if _word_count(" ".join(pieces[start:end])) < min_words \
                    and unique_words <= max_words:
                merged[-1] = (prev_start, end)
                continue
        merged.append((start, end))
    return merged


def chunk_text(text: str, *, target_words: int = DEFAULT_TARGET_WORDS,
               overlap_words: int = DEFAULT_OVERLAP_WORDS,
               min_words: int = DEFAULT_MIN_WORDS,
               max_words: int = DEFAULT_MAX_WORDS) -> List[TextChunk]:
    """Split *text* into overlapping sentence-aware passages.

    The defaults produce 160-word windows with 30 words of sentence overlap;
    a trailing fragment below ``min_words`` is folded into the previous
    window.  Every returned chunk is at most ``max_words`` words unless a
    single sentence after hard splitting still exceeds that bound.
    """
    if target_words < 1 or max_words < 1:
        raise ValueError("target_words and max_words must be positive")
    if overlap_words < 0:
        raise ValueError("overlap_words must not be negative")
    if min_words < 0:
        raise ValueError("min_words must not be negative")
    if min_words > max_words:
        raise ValueError("min_words must not exceed max_words")
    if overlap_words >= target_words:
        raise ValueError("overlap_words must be smaller than target_words")

    sentences = split_sentences(text)
    pieces = _split_long_sentences(
        sentences, target_words=target_words, max_words=max_words)
    if not pieces:
        return []

    chunks: List[TextChunk] = []
    for start, end in _pack_ranges(
            pieces, target_words=target_words, overlap_words=overlap_words,
            min_words=min_words, max_words=max_words):
        body = " ".join(pieces[start:end]).strip()
        if body:
            chunks.append(TextChunk(
                text=body, word_count=_word_count(body),
                sentence_start=start, sentence_end=end))
    return chunks


def sub_chunk_id(base_chunk_id: str, index: int) -> str:
    """``<parent>-sNN``, shortened with a stable digest if it would be too long."""
    base = base_chunk_id.strip()
    suffix = f"-s{index:02d}"
    candidate = f"{base}{suffix}"
    if len(candidate) <= _MAX_CHUNK_ID:
        return candidate
    digest = hashlib.sha1(base.encode("utf-8")).hexdigest()[:8]
    keep = _MAX_CHUNK_ID - len(suffix) - len(digest) - 1
    return f"{base[:max(1, keep)]}-{digest}{suffix}"


def _sitting_date(metadata: dict) -> str:
    for key in ("sitting_date", "session_date", "date"):
        value = metadata.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def context_prefix(agent_id: str, metadata: Optional[dict] = None) -> str:
    """The short header prepended to indexed text, when a date is known."""
    date = _sitting_date(dict(metadata or {}))
    if date:
        return f"[Speaker: {agent_id} | Date: {date}]"
    return f"[Speaker: {agent_id}]"


def chunk_memory_chunk(
    chunk: MemoryChunk, *,
    target_words: int = DEFAULT_TARGET_WORDS,
    overlap_words: int = DEFAULT_OVERLAP_WORDS,
    min_words: int = DEFAULT_MIN_WORDS,
    max_words: int = DEFAULT_MAX_WORDS,
    include_context: bool = True,
) -> List[MemoryChunk]:
    """Re-chunk one ``MemoryChunk`` into deterministic sub-chunks."""
    prefix = context_prefix(chunk.agent_id, chunk.metadata) \
        if include_context else ""
    prefix_words = _word_count(prefix)
    content_max = max(1, max_words - prefix_words)
    # The parent text is body, not a stored record: repair a leading
    # fragment but never reinterpret a bracketed aside as a context header.
    body = repair_leading_text(chunk.text).body
    pieces = chunk_text(
        body, target_words=target_words, overlap_words=overlap_words,
        min_words=min_words, max_words=content_max)
    if not pieces:
        return []

    parent_metadata = dict(chunk.metadata)
    date = _sitting_date(parent_metadata)
    if date and not str(parent_metadata.get("sitting_date") or "").strip():
        parent_metadata["sitting_date"] = date
    source_method = parent_metadata.get("chunk_method")
    if source_method and "source_chunk_method" not in parent_metadata:
        parent_metadata["source_chunk_method"] = source_method

    chunks: List[MemoryChunk] = []
    for index, piece in enumerate(pieces, start=1):
        indexed_text = f"{prefix} {piece.text}".strip() if prefix else piece.text
        metadata = {
            **parent_metadata,
            "parent_chunk_id": chunk.chunk_id,
            "sub_chunk_index": index,
            "sub_chunk_count": len(pieces),
            "word_count": piece.word_count,
            "indexed_word_count": _word_count(indexed_text),
            "chunk_method": "sentence-window-v1",
            "target_words": target_words,
            "overlap_words": overlap_words,
        }
        if prefix:
            metadata["context_prefix"] = prefix
        chunks.append(MemoryChunk(
            chunk_id=sub_chunk_id(chunk.chunk_id, index),
            agent_id=chunk.agent_id,
            topic=chunk.topic,
            stance=chunk.stance,
            text=indexed_text,
            metadata=metadata,
        ))
    return chunks


def chunk_memory_chunks(
    chunks: Sequence[MemoryChunk], *,
    target_words: int = DEFAULT_TARGET_WORDS,
    overlap_words: int = DEFAULT_OVERLAP_WORDS,
    min_words: int = DEFAULT_MIN_WORDS,
    max_words: int = DEFAULT_MAX_WORDS,
    include_context: bool = True,
) -> List[MemoryChunk]:
    """Re-chunk a sequence, refusing duplicate parent ids.

    A duplicate parent id would produce colliding sub-chunk ids and silently
    overwrite one source with another, so it is a data error rather than a
    deduplication opportunity.
    """
    seen = set()
    result: List[MemoryChunk] = []
    for chunk in chunks:
        if chunk.chunk_id in seen:
            raise ValueError(f"duplicate parent chunk_id: {chunk.chunk_id!r}")
        seen.add(chunk.chunk_id)
        result.extend(chunk_memory_chunk(
            chunk, target_words=target_words,
            overlap_words=overlap_words, min_words=min_words,
            max_words=max_words, include_context=include_context))
    return result
