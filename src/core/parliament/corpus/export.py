"""Export cleaned sittings as style, SFT and RAG datasets.

The split unit is always the **session**, never the turn. A sitting that is
used for validation contributes no training turn, no style text and no RAG
chunk to the training split, which prevents near-duplicate debate context
from leaking across the boundary.
"""

from __future__ import annotations

import hashlib
import re
import statistics
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from ...rag.schemas import MemoryChunk
from .models import (
    PIPELINE_VERSION,
    SCHEMA_VERSION,
    CleanedSession,
    Turn,
    utc_now,
)
from .state import (
    CorpusPaths,
    atomic_write_json,
    atomic_write_jsonl,
    ensure_layout,
    read_json,
)

LICENSE_NOTE = "public parliamentary record; verify source terms"
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!;·;])\s+")
_TEXT_HASH_RE = re.compile(r"\s+")


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest().upper()


def _normalized(text: str) -> str:
    return _TEXT_HASH_RE.sub(" ", text or "").strip()


def load_cleaned(paths: CorpusPaths, *,
                 years: Optional[Sequence[int]] = None,
                 session_ids: Optional[Sequence[str]] = None
                 ) -> List[CleanedSession]:
    """Load cleaned session JSON files in deterministic order."""
    wanted_years = {str(year) for year in years} if years else None
    wanted_ids = set(session_ids or [])
    sessions: List[CleanedSession] = []
    for path in sorted(paths.clean.glob("*/*.json")):
        year = path.parent.name
        if wanted_years and year not in wanted_years:
            continue
        if wanted_ids and path.stem not in wanted_ids:
            continue
        payload = read_json(path, {})
        if not isinstance(payload, dict) or not payload.get("session_id"):
            continue
        sessions.append(CleanedSession.from_dict(payload))
    sessions.sort(key=lambda item: (item.session_date, item.session_id))
    return sessions


def assign_splits(
    sessions: Sequence[CleanedSession], *,
    mode: str = "session",
    seed: int = 13,
    train_ratio: float = 0.90,
    validation_ratio: float = 0.05,
) -> Dict[str, str]:
    """Return ``session_id -> split`` with no session in two splits."""
    if mode not in ("session", "time"):
        raise ValueError("split mode must be 'session' or 'time'")
    if not sessions:
        return {}
    if train_ratio <= 0 or validation_ratio < 0:
        raise ValueError("split ratios must be positive")
    test_ratio = max(0.0, 1.0 - train_ratio - validation_ratio)
    if test_ratio < 0:
        raise ValueError("train + validation ratios must not exceed 1")
    if mode == "time":
        ordered = sorted(sessions,
                         key=lambda item: (item.session_date, item.session_id))
        total = len(ordered)
        test_count = max(1, int(total * test_ratio)) if total >= 3 else 0
        validation_count = (
            max(1, int(total * validation_ratio)) if total >= 3 else 0)
        train_end = max(0, total - test_count - validation_count)
        validation_end = train_end + validation_count
        splits: Dict[str, str] = {}
        for index, session in enumerate(ordered):
            if index < train_end:
                splits[session.session_id] = "train"
            elif index < validation_end:
                splits[session.session_id] = "validation"
            else:
                splits[session.session_id] = "test"
        return splits
    splits = {}
    for session in sessions:
        digest = hashlib.sha256(
            f"{seed}:{session.session_id}".encode("utf-8")).digest()
        fraction = int.from_bytes(digest[:8], "big") / float(2 ** 64)
        if fraction < train_ratio:
            splits[session.session_id] = "train"
        elif fraction < train_ratio + validation_ratio:
            splits[session.session_id] = "validation"
        else:
            splits[session.session_id] = "test"
    return splits


def _turn_payload(session: CleanedSession, turn: Turn,
                  split: str) -> Dict[str, Any]:
    clean_path = f"clean/{session.session_date[:4]}/{session.session_id}.json"
    return {
        "schema_version": SCHEMA_VERSION,
        "session_id": session.session_id,
        "session_date": session.session_date,
        "period": session.period,
        "series": session.series,
        "session_number": session.session_number,
        "session_title": session.session_title,
        "turn_index": turn.turn_index,
        "segment_type": turn.segment_type,
        "author_id": turn.author_id,
        "speaker_name": turn.speaker_name,
        "speaker_name_raw": turn.speaker_name_raw,
        "speaker_key": turn.speaker_key,
        "speaker_role": turn.speaker_role,
        "speaker_alias": turn.speaker_alias,
        "speaker_type": turn.speaker_type,
        "party": turn.speaker_party,
        "is_presiding": turn.is_presiding,
        "agenda_item": turn.agenda_item,
        "text": turn.text,
        "text_sha256": _sha256(_normalized(turn.text)),
        "char_count": len(turn.text),
        "word_count": len(turn.text.split()),
        "annotations": list(turn.annotations),
        "quality_flags": list(turn.quality_flags),
        "source_format": session.source_format,
        "source_url": session.source_url,
        "source_sha256": session.source_sha256,
        "source_path": session.source_path,
        "clean_path": clean_path,
        "split": split,
    }


def _author_index(turns: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for turn in turns:
        author_id = turn.get("author_id") or ""
        if author_id:
            grouped.setdefault(author_id, []).append(turn)
    authors: List[Dict[str, Any]] = []
    for author_id, items in grouped.items():
        display = max(
            {item.get("speaker_name") or "" for item in items},
            key=lambda value: sum(
                1 for item in items if item.get("speaker_name") == value))
        roles = sorted({item.get("speaker_role") or "" for item in items
                        if item.get("speaker_role")})
        aliases = sorted({item.get("speaker_alias") or "" for item in items
                          if item.get("speaker_alias")})
        party_counts: Dict[str, int] = {}
        for item in items:
            party = str(item.get("party") or "")
            if party:
                party_counts[party] = party_counts.get(party, 0) + 1
        speaker_types = sorted({item.get("speaker_type") or ""
                                for item in items})
        dates = sorted({item.get("session_date") or "" for item in items
                        if item.get("session_date")})
        chars = [int(item.get("char_count") or 0) for item in items]
        split_counts: Dict[str, int] = {}
        for item in items:
            split = str(item.get("split") or "")
            split_counts[split] = split_counts.get(split, 0) + 1
        quality_flags = []
        if len(items) < 5:
            quality_flags.append("few_turns")
        if any(item.get("speaker_type") == "collective" for item in items):
            quality_flags.append("collective_speaker")
        authors.append({
            "schema_version": SCHEMA_VERSION,
            "author_id": author_id,
            "display_name": display,
            "normalized_name": items[0].get("speaker_key") or "",
            "aliases": aliases,
            "roles": roles,
            "speaker_types": speaker_types,
            "turn_count": len(items),
            "speech_turn_count": sum(
                1 for item in items
                if item.get("segment_type") == "speech"),
            "total_chars": sum(chars),
            "mean_turn_chars": round(sum(chars) / len(chars), 1)
            if chars else 0.0,
            "median_turn_chars": statistics.median(chars) if chars else 0,
            "session_count": len({
                item.get("session_id") for item in items}),
            "first_session_date": dates[0] if dates else "",
            "last_session_date": dates[-1] if dates else "",
            "party_counts": dict(sorted(party_counts.items())),
            "split_turn_counts": dict(sorted(split_counts.items())),
            "quality_flags": quality_flags,
        })
    authors.sort(key=lambda item: item["author_id"])
    return authors


def _speaker_matches(author_id: str, display_name: str,
                     speaker_filter: str) -> bool:
    if not speaker_filter:
        return True
    needle = speaker_filter.strip().casefold()
    return (author_id.casefold() == needle
            or display_name.casefold() == needle)


def _style_candidates(turns: Sequence[Dict[str, Any]], *,
                      min_turn_chars: int,
                      include_collective: bool,
                      exclude_presiding: bool,
                      speaker_filter: str,
                      excluded_text_hashes: Optional[Set[str]] = None
                      ) -> Dict[Tuple[str, str], List[Dict[str, Any]]]:
    grouped: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for turn in turns:
        if turn.get("segment_type") != "speech":
            continue
        if (excluded_text_hashes
                and turn.get("text_sha256") in excluded_text_hashes):
            continue
        if not turn.get("author_id"):
            continue
        if turn.get("speaker_type") != "person" and not include_collective:
            continue
        if exclude_presiding and turn.get("is_presiding"):
            continue
        if int(turn.get("char_count") or 0) < min_turn_chars:
            continue
        if not _speaker_matches(
                str(turn.get("author_id")), str(turn.get("speaker_name")),
                speaker_filter):
            continue
        key = (str(turn["author_id"]), str(turn.get("split") or "train"))
        grouped.setdefault(key, []).append(turn)
    for items in grouped.values():
        items.sort(key=lambda item: (
            item.get("session_date") or "", item.get("turn_index") or 0))
    return grouped


def _write_style(
    out_dir: Path,
    style_groups: Dict[Tuple[str, str], List[Dict[str, Any]]],
    *,
    min_turns_per_author: int,
    dry_run: bool = False,
) -> List[Dict[str, Any]]:
    manifest: List[Dict[str, Any]] = []
    style_root = out_dir / "style"
    if not dry_run:
        style_root.mkdir(parents=True, exist_ok=True)
    for (author_id, split), items in sorted(style_groups.items()):
        if len(items) < min_turns_per_author:
            continue
        split_dir = style_root / split
        path = split_dir / f"{author_id}.txt"
        text = "\n\n".join(item["text"] for item in items if item.get("text"))
        content = text + "\n"
        if not dry_run:
            split_dir.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
        dates = [item.get("session_date") or "" for item in items]
        manifest.append({
            "schema_version": SCHEMA_VERSION,
            "author_id": author_id,
            "display_name": max(
                (item.get("speaker_name") or "" for item in items),
                key=lambda value: sum(
                    1 for item in items
                    if item.get("speaker_name") == value)),
            "split": split,
            "path": str(path.relative_to(out_dir)),
            "turns": len(items),
            "chars": len(content),
            "sha256": _sha256(content).lower(),
            "first_date": min(dates) if dates else "",
            "last_date": max(dates) if dates else "",
        })
    return manifest


def _word_bounded_overlap(text: str, overlap: int) -> str:
    """A trailing overlap that starts on a whole word, never mid-word.

    The old ``text[-overlap:]`` slice could start inside a Greek word, so
    every following chunk began with a fragment such as ``μεία`` or
    ``ιδήποτε``.  If the raw cut is not already at a space, advance to the
    next space and drop the partial token.
    """
    if overlap <= 0 or not text:
        return ""
    tail = text[-overlap:]
    boundary = len(text) - len(tail)
    if boundary == 0 or text[boundary - 1].isspace():
        return tail
    space = tail.find(" ")
    return tail[space + 1:] if space >= 0 else ""


def _split_long_text(text: str, *, min_chars: int = 1_500,
                     max_chars: int = 2_500,
                     overlap: int = 100) -> List[Tuple[str, int, int]]:
    """Split a long turn at sentence boundaries with a word-bounded overlap."""
    text = text or ""
    if len(text) <= max_chars:
        return [(text, 0, len(text))]
    sentences = [part for part in _SENTENCE_SPLIT_RE.split(text)
                 if part.strip()]
    chunks: List[Tuple[str, int, int]] = []
    start = 0
    current = ""
    for sentence in sentences:
        if current and len(current) + len(sentence) + 1 > max_chars:
            end = start + len(current)
            chunks.append((current.strip(), start, end))
            overlap_text = _word_bounded_overlap(current, overlap)
            start = max(0, end - len(overlap_text))
            current = overlap_text
        current = f"{current} {sentence}".strip() if current else sentence
        if len(current) >= max_chars:
            end = start + len(current)
            chunks.append((current.strip(), start, end))
            overlap_text = _word_bounded_overlap(current, overlap)
            start = max(0, end - len(overlap_text))
            current = overlap_text
    if current.strip():
        chunks.append((current.strip(), start, start + len(current)))
    return chunks


def _rag_topic(session: CleanedSession, turn: Turn) -> str:
    if turn.agenda_item:
        return turn.agenda_item[:200]
    if session.agenda:
        return session.agenda[0][:200]
    if session.session_title:
        return session.session_title[:200]
    return f"Κοινοβουλευτική συζήτηση {session.session_date}"


def _rag_stance(segment_type: str) -> str:
    if segment_type == "interjection":
        return "interjection"
    if segment_type in ("procedural", "vote"):
        return "procedural"
    return "speech"


def _rag_chunk_id(session: CleanedSession, turn: Turn, index: int) -> str:
    date = session.session_date.replace("-", "")
    session_part = re.sub(r"[^A-Za-z0-9]", "", session.session_id)[:8]
    return (f"grpar-{date}-{session_part}-t{turn.turn_index:04d}"
            f"-c{index:02d}")


def _write_rag(
    out_dir: Path,
    sessions: Sequence[CleanedSession],
    splits: Dict[str, str],
    *,
    include_procedural: bool,
    include_interjections: bool,
    partition: str,
    excluded_text_hashes: Optional[Set[str]] = None,
    dedupe: bool = False,
) -> Tuple[List[Dict[str, Any]], int, int, int]:
    rows: List[Dict[str, Any]] = []
    chunk_counter: Dict[Tuple[str, int], int] = {}
    seen_texts: Set[str] = set()
    duplicates_skipped = 0
    boilerplate_skipped = 0
    for session in sessions:
        split = splits.get(session.session_id, "train")
        for turn in session.turns:
            if turn.segment_type == "procedural" and not include_procedural:
                continue
            if turn.segment_type == "interjection" and not include_interjections:
                continue
            if turn.segment_type == "vote" and not include_procedural:
                continue
            if not turn.text.strip():
                continue
            chunks = [
                (text, start, end)
                for text, start, end in _split_long_text(turn.text)
                if len(text) >= 200
            ]
            for text, start, end in chunks:
                text_digest = _sha256(_normalized(text))
                if (excluded_text_hashes
                        and text_digest in excluded_text_hashes):
                    boilerplate_skipped += 1
                    continue
                if dedupe and text_digest in seen_texts:
                    duplicates_skipped += 1
                    continue
                seen_texts.add(text_digest)
                counter_key = (session.session_id, turn.turn_index)
                chunk_counter[counter_key] = (
                    chunk_counter.get(counter_key, 0) + 1)
                number = chunk_counter[counter_key]
                agent_id = (
                    f"speaker:{turn.author_id}"
                    if partition == "author" and turn.author_id
                    else "parliament-plenary")
                payload = {
                    "chunk_id": _rag_chunk_id(session, turn, number),
                    "agent_id": agent_id,
                    "topic": _rag_topic(session, turn),
                    "stance": _rag_stance(turn.segment_type),
                    "text": text,
                    "metadata": {
                        "source": "hellenic-parliament-plenary",
                        "session_id": session.session_id,
                        "session_date": session.session_date,
                        "period": session.period,
                        "series": session.series,
                        "session_number": session.session_number,
                        "session_title": session.session_title,
                        "speaker_id": turn.author_id,
                        "speaker_name": turn.speaker_name,
                        "speaker_role": turn.speaker_role,
                        "speaker_alias": turn.speaker_alias,
                        "speaker_party": turn.speaker_party,
                        "speaker_type": turn.speaker_type,
                        "is_presiding": turn.is_presiding,
                        "turn_index": turn.turn_index,
                        "chunk_index": number,
                        "chunk_count": len(chunks),
                        "char_start": start,
                        "char_end": end,
                        "chunk_method": (
                            "turn" if len(chunks) == 1 else "sentence"),
                        "overlap_chars": 0 if len(chunks) == 1 else 100,
                        "source_format": session.source_format,
                        "source_url": session.source_url,
                        "source_path": session.source_path,
                        "source_sha256": session.source_sha256,
                        "text_sha256": text_digest,
                        "split": split,
                        "pipeline_version": PIPELINE_VERSION,
                        "license": LICENSE_NOTE,
                    },
                }
                MemoryChunk.model_validate(payload)
                rows.append(payload)
    return rows, len(rows), duplicates_skipped, boilerplate_skipped


def _format_context(turns: Sequence[Turn]) -> str:
    lines = []
    for turn in turns:
        name = turn.speaker_name or "Ομιλητής"
        lines.append(f"{name}: {turn.text}")
    return "\n\n".join(lines)


def _write_sft(
    out_dir: Path,
    sessions: Sequence[CleanedSession],
    splits: Dict[str, str],
    *,
    speaker_filter: str,
    min_target_chars: int,
    max_target_chars: int,
    max_context_turns: int,
    max_context_chars: int,
    excluded_text_hashes: Optional[Set[str]] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], int, int]:
    rows: List[Dict[str, Any]] = []
    prompt_rows: List[Dict[str, Any]] = []
    seen_targets: Set[str] = set()
    skipped_duplicates = 0
    skipped_boilerplate = 0
    for session in sessions:
        split = splits.get(session.session_id, "train")
        for index, turn in enumerate(session.turns):
            if turn.segment_type != "speech":
                continue
            if turn.speaker_type != "person" or not turn.author_id:
                continue
            if not _speaker_matches(
                    turn.author_id, turn.speaker_name, speaker_filter):
                continue
            target = turn.text.strip()
            if not (min_target_chars <= len(target) <= max_target_chars):
                continue
            target_digest = _sha256(_normalized(target))
            target_key = f"{turn.author_id}:{target_digest}"
            if (excluded_text_hashes
                    and target_digest in excluded_text_hashes):
                skipped_boilerplate += 1
                continue
            if target_key in seen_targets:
                skipped_duplicates += 1
                continue
            context: List[Turn] = []
            for previous in reversed(session.turns[:index]):
                if previous.segment_type not in ("speech", "collective"):
                    continue
                if not previous.text.strip():
                    continue
                context.insert(0, previous)
                if len(context) >= max_context_turns:
                    break
            while context and sum(
                    len(item.text) for item in context) > max_context_chars:
                context.pop(0)
            context_text = _format_context(context)
            if not context_text:
                fallback = session.agenda[0] if session.agenda else (
                    session.session_title or session.preamble[:800])
                context_text = fallback[:max_context_chars]
            topic = (
                session.agenda[0] if session.agenda
                else (session.session_title or session.session_number
                      or session.session_date))
            prompt = (
                f"ΣΥΝΕΔΡΙΑΣΗ {session.session_date} — "
                f"{session.session_title or session.session_number}\n"
                f"ΘΕΜΑ: {topic}\n\n"
                f"ΠΡΟΗΓΟΥΜΕΝΗ ΣΥΖΗΤΗΣΗ:\n{context_text}\n\n"
                f"Συνέχισε ως {turn.speaker_name}.")
            if (len(target) >= 50
                    and _normalized(target) in _normalized(prompt)):
                continue
            system = (
                f"Προσομοιώνεις το κοινοβουλευτικό ύφος του/της "
                f"{turn.speaker_name}"
                + (f" ({turn.speaker_role})" if turn.speaker_role else "")
                + ". Απαντάς μόνο με βάση το πλαίσιο. "
                "Μην επινοείς γεγονότα ή αριθμούς· το κείμενο είναι "
                "προσομοίωση, όχι δήλωση του πραγματικού προσώπου.")
            record = {
                "id": f"sft-{session.session_id}-t{turn.turn_index:04d}",
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": target},
                ],
                "metadata": {
                    "session_id": session.session_id,
                    "session_date": session.session_date,
                    "turn_index": turn.turn_index,
                    "author_id": turn.author_id,
                    "author_name": turn.speaker_name,
                    "speaker_role": turn.speaker_role,
                    "context_turn_indices": [item.turn_index
                                             for item in context],
                    "context_chars": len(context_text),
                    "target_chars": len(target),
                    "split": split,
                    "source_url": session.source_url,
                    "source_sha256": session.source_sha256,
                    "text_sha256": target_digest,
                    "license": LICENSE_NOTE,
                },
            }
            rows.append(record)
            prompt_rows.append({
                "id": record["id"],
                "prompt": f"{system}\n\n{prompt}",
                "completion": target,
                "metadata": record["metadata"],
            })
            seen_targets.add(target_key)
    return rows, prompt_rows, skipped_duplicates, skipped_boilerplate


def _boilerplate_hashes(
    turns: Sequence[Dict[str, Any]], *,
    min_chars: int = 200,
    min_sessions: int = 2,
) -> Set[str]:
    """Hashes of exact texts repeated across multiple sittings."""
    sessions: Dict[str, Set[str]] = {}
    for turn in turns:
        if int(turn.get("char_count") or 0) < min_chars:
            continue
        digest = str(turn.get("text_sha256") or "")
        if not digest:
            continue
        sessions.setdefault(digest, set()).add(
            str(turn.get("session_id") or ""))
    return {
        digest for digest, session_ids in sessions.items()
        if len(session_ids) >= min_sessions
    }


def _leakage_report(
    turns: Sequence[Dict[str, Any]],
    sessions: Sequence[CleanedSession],
    splits: Dict[str, str],
    *,
    sft_rows: Sequence[Dict[str, Any]] = (),
    style_groups: Optional[Dict[Tuple[str, str],
                                List[Dict[str, Any]]]] = None,
) -> Dict[str, Any]:
    split_sessions: Dict[str, Set[str]] = {}
    for session in sessions:
        split = splits.get(session.session_id, "train")
        split_sessions.setdefault(split, set()).add(session.session_id)
    overlaps = {}
    names = sorted(split_sessions)
    for left_index, left in enumerate(names):
        for right in names[left_index + 1:]:
            shared = split_sessions[left] & split_sessions[right]
            if shared:
                overlaps[f"{left}:{right}"] = len(shared)

    # Informational: exact long texts repeated across splits, including
    # procedural formulas that never reach a training export.
    long_hashes: Dict[str, Set[str]] = {}
    for turn in turns:
        if int(turn.get("char_count") or 0) < 200:
            continue
        long_hashes.setdefault(str(turn.get("text_sha256")), set()).add(
            str(turn.get("split")))
    cross_split = {
        digest: sorted(values) for digest, values in long_hashes.items()
        if len(values) > 1
    }

    # Training-relevant leakage: the exact keys that can cross a split
    # boundary in the exported SFT targets and style corpora.
    sft_keys: Dict[str, Set[str]] = {}
    for row in sft_rows:
        metadata = row.get("metadata") or {}
        key = f"{metadata.get('author_id')}:{metadata.get('text_sha256')}"
        sft_keys.setdefault(key, set()).add(str(metadata.get("split")))
    sft_overlaps = {
        key: sorted(values) for key, values in sft_keys.items()
        if len(values) > 1
    }
    style_keys: Dict[str, Set[str]] = {}
    for (author_id, split), items in (style_groups or {}).items():
        for turn in items:
            key = f"{author_id}:{turn.get('text_sha256')}"
            style_keys.setdefault(key, set()).add(split)
    style_overlaps = {
        key: sorted(values) for key, values in style_keys.items()
        if len(values) > 1
    }
    return {
        "split_sessions": {key: len(value)
                           for key, value in sorted(split_sessions.items())},
        "session_overlaps": overlaps,
        "sft_target_overlaps": len(sft_overlaps),
        "sft_target_samples": sorted(sft_overlaps)[:10],
        "style_text_overlaps": len(style_overlaps),
        "style_text_samples": sorted(style_overlaps)[:10],
        "cross_split_long_texts": len(cross_split),
        "cross_split_samples": list(cross_split)[:10],
        "ok": not (overlaps or sft_overlaps or style_overlaps),
    }


def _dataset_card(
    sessions: Sequence[CleanedSession],
    authors: Sequence[Dict[str, Any]],
    style_manifest: Sequence[Dict[str, Any]],
    sft_count: int,
    rag_count: int,
    splits: Dict[str, str],
    leakage: Dict[str, Any],
    formats: Sequence[str],
    filters: Optional[Dict[str, Any]] = None,
) -> str:
    split_counts: Dict[str, int] = {}
    for split in splits.values():
        split_counts[split] = split_counts.get(split, 0) + 1
    dates = sorted({session.session_date for session in sessions
                    if session.session_date})
    source_formats: Dict[str, int] = {}
    for session in sessions:
        source_formats[session.source_format] = (
            source_formats.get(session.source_format, 0) + 1)
    lines = [
        "# Hellenic Parliament Plenary Corpus (2013+)",
        "",
        "Generated by `scripts/parliament_corpus.py`. Public parliamentary",
        "records; the repository does not grant redistribution rights.",
        "Verify the Hellenic Parliament's terms before publishing raw files.",
        "",
        "## Coverage",
        "",
        f"- Sessions: **{len(sessions)}**",
        f"- Date range: **{dates[0] if dates else '?'} → "
        f"{dates[-1] if dates else '?'}**",
        f"- Authors with at least one parsed turn: **{len(authors)}**",
        f"- Style slices written: **{len(style_manifest)}**",
        f"- SFT examples: **{sft_count}**",
        f"- RAG chunks: **{rag_count}**",
        (f"- Training/RAG sessions after quality filtering: "
         f"**{filters.get('training_sessions')}** "
         f"(excluded {filters.get('sessions_excluded')})"
         if filters else "- Training/RAG sessions: all"),
        f"- Splits (sessions): "
        + ", ".join(f"{key}={value}"
                    for key, value in sorted(split_counts.items())),
        f"- Source formats: "
        + ", ".join(f"{key}={value}"
                    for key, value in sorted(source_formats.items())),
        f"- Exported artifacts: {', '.join(formats)}",
        "",
        "## Training notes",
        "",
        "- Style files are per author and per split.",
        "- SFT rows have exactly one assistant message; mask all other tokens.",
        "- RAG chunks validate as `MemoryChunk` and can be ingested with",
        "  `scripts/rag_ingest.py`.",
        "- RAG grounding must supply facts; the style model must not be",
        "  treated as a factual source.",
        "",
        "## Leakage audit",
        "",
        f"- Session overlaps across splits: "
        f"**{len(leakage.get('session_overlaps') or {})}**",
        f"- SFT targets appearing in more than one split: "
        f"**{leakage.get('sft_target_overlaps', 0)}**",
        f"- Style texts appearing in more than one split: "
        f"**{leakage.get('style_text_overlaps', 0)}**",
        f"- Informational: long turn texts in more than one split "
        f"(includes procedural formulas not used for training): "
        f"**{leakage.get('cross_split_long_texts', 0)}**",
        "",
        "## Filtering",
        "",
        (f"- Quality flags excluded from SFT/style/RAG: "
         f"`{', '.join(filters.get('exclude_flags') or []) or 'none'}`"
         if filters else "- Quality filters: none"),
        (f"- Sessions excluded from training/RAG: "
         f"**{filters.get('sessions_excluded', 0)}**"
         if filters else "- Sessions excluded from training/RAG: 0"),
        (f"- Boilerplate texts dropped: "
         f"**{filters.get('boilerplate_texts', 0)}**"
         if filters else "- Boilerplate texts dropped: 0"),
        (f"- Duplicate RAG chunks removed: "
         f"**{filters.get('rag_duplicates_skipped', 0)}**"
         if filters else "- Duplicate RAG chunks removed: 0"),
        "",
        "## Attribution",
        "",
        "Source: Hellenic Parliament plenary archive,",
        "https://www.hellenicparliament.gr/Praktika/Synedriaseis-Olomeleias",
        "",
    ]
    return "\n".join(lines)


def export_corpus(
    root: Path,
    out_dir: Path,
    *,
    years: Optional[Sequence[int]] = None,
    session_ids: Optional[Sequence[str]] = None,
    formats: Sequence[str] = ("turns", "authors", "style", "sft", "rag"),
    split_mode: str = "session",
    seed: int = 13,
    train_ratio: float = 0.90,
    validation_ratio: float = 0.05,
    speaker_filter: str = "",
    include_collective: bool = False,
    exclude_presiding: bool = False,
    min_turn_chars: int = 300,
    min_turns_per_author: int = 5,
    min_target_chars: int = 200,
    max_target_chars: int = 4_000,
    max_context_turns: int = 6,
    max_context_chars: int = 3_000,
    include_procedural: bool = False,
    include_interjections: bool = False,
    rag_partition: str = "corpus",
    exclude_flags: Sequence[str] = (),
    drop_boilerplate: bool = False,
    dedupe_rag: bool = False,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Build the exported dataset and return its statistics."""
    paths = ensure_layout(Path(root))
    sessions = load_cleaned(paths, years=years, session_ids=session_ids)
    if not sessions:
        raise ValueError(f"no cleaned sessions found under {paths.clean}")
    wanted_formats = [fmt.strip() for fmt in formats if fmt.strip()]
    if "turns" not in wanted_formats:
        wanted_formats.insert(0, "turns")
    excluded_flags = {
        str(flag).strip() for flag in exclude_flags if str(flag).strip()}
    flagged_sessions = [
        session for session in sessions
        if excluded_flags
        & set((session.quality or {}).get("flags") or [])]
    excluded_ids = {session.session_id for session in flagged_sessions}
    training_sessions = [
        session for session in sessions
        if session.session_id not in excluded_ids]
    splits = assign_splits(
        sessions, mode=split_mode, seed=seed, train_ratio=train_ratio,
        validation_ratio=validation_ratio)
    turns: List[Dict[str, Any]] = []
    for session in sessions:
        split = splits.get(session.session_id, "train")
        for turn in session.turns:
            turns.append(_turn_payload(session, turn, split))
    authors = _author_index(turns)
    training_ids = {session.session_id for session in training_sessions}
    training_turns = [
        turn for turn in turns if turn.get("session_id") in training_ids]
    boilerplate = (
        _boilerplate_hashes(turns) if drop_boilerplate else set())
    style_manifest: List[Dict[str, Any]] = []
    style_groups: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    if "style" in wanted_formats:
        style_groups = _style_candidates(
            training_turns, min_turn_chars=min_turn_chars,
            include_collective=include_collective,
            exclude_presiding=exclude_presiding,
            speaker_filter=speaker_filter,
            excluded_text_hashes=boilerplate)
        style_manifest = _write_style(
            out_dir, style_groups,
            min_turns_per_author=min_turns_per_author, dry_run=dry_run)
    sft_rows: List[Dict[str, Any]] = []
    sft_prompt_rows: List[Dict[str, Any]] = []
    sft_count = 0
    sft_skipped = 0
    sft_boilerplate_skipped = 0
    if "sft" in wanted_formats:
        (sft_rows, sft_prompt_rows, sft_skipped,
         sft_boilerplate_skipped) = _write_sft(
            out_dir, training_sessions, splits,
            speaker_filter=speaker_filter,
            min_target_chars=min_target_chars,
            max_target_chars=max_target_chars,
            max_context_turns=max_context_turns,
            max_context_chars=max_context_chars,
            excluded_text_hashes=boilerplate)
        sft_count = len(sft_rows)
    rag_rows: List[Dict[str, Any]] = []
    rag_count = 0
    rag_duplicates_skipped = 0
    rag_boilerplate_skipped = 0
    if "rag" in wanted_formats:
        (rag_rows, rag_count, rag_duplicates_skipped,
         rag_boilerplate_skipped) = _write_rag(
            out_dir, training_sessions, splits,
            include_procedural=include_procedural,
            include_interjections=include_interjections,
            partition=rag_partition,
            excluded_text_hashes=boilerplate,
            dedupe=dedupe_rag)
    filters = {
        "exclude_flags": sorted(excluded_flags),
        "training_sessions": len(training_sessions),
        "sessions_excluded": len(flagged_sessions),
        "drop_boilerplate": bool(drop_boilerplate),
        "boilerplate_texts": len(boilerplate),
        "sft_boilerplate_skipped": sft_boilerplate_skipped,
        "dedupe_rag": bool(dedupe_rag),
        "rag_duplicates_skipped": rag_duplicates_skipped,
        "rag_boilerplate_skipped": rag_boilerplate_skipped,
    }
    leakage = _leakage_report(
        turns, sessions, splits,
        sft_rows=sft_rows, style_groups=style_groups)
    stats = {
        "generated_at": utc_now(),
        "sessions": len(sessions),
        "turns": len(turns),
        "authors": len(authors),
        "style_slices": len(style_manifest),
        "sft_examples": sft_count,
        "sft_duplicates_skipped": sft_skipped,
        "rag_chunks": rag_count,
        "splits": {key: sum(1 for value in splits.values() if value == key)
                   for key in sorted(set(splits.values()))},
        "formats": wanted_formats,
        "filters": filters,
        "leakage": leakage,
        "dry_run": dry_run,
    }
    if dry_run:
        return stats
    out_dir.mkdir(parents=True, exist_ok=True)
    if "turns" in wanted_formats:
        atomic_write_jsonl(out_dir / "turns.jsonl", turns)
    if "authors" in wanted_formats:
        atomic_write_jsonl(out_dir / "authors.jsonl", authors)
    if "style" in wanted_formats:
        atomic_write_jsonl(
            out_dir / "style_manifest.jsonl", style_manifest)
    if "sft" in wanted_formats:
        atomic_write_jsonl(out_dir / "sft" / "debate_sft.jsonl", sft_rows)
        atomic_write_jsonl(
            out_dir / "sft" / "debate_sft_prompt_completion.jsonl",
            sft_prompt_rows)
    if "rag" in wanted_formats:
        atomic_write_jsonl(out_dir / "rag" / "chunks.jsonl", rag_rows)
        atomic_write_json(out_dir / "rag" / "memory_chunks.json", rag_rows)
    atomic_write_json(out_dir / "splits.json", splits)
    atomic_write_json(out_dir / "export_stats.json", stats)
    card = _dataset_card(
        sessions, authors, style_manifest, sft_count, rag_count, splits,
        leakage, wanted_formats, filters)
    (out_dir / "dataset_card.md").write_text(card, encoding="utf-8")
    return stats
