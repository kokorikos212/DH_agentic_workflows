"""Evidence packs for one corpus politician.

A pack is deliberately bounded: a dozen representative speeches, a dozen
retrieved chunks, and deterministic style statistics. It is the only input
the persona author sees, so the generated note cannot invent biography that
the corpus does not contain.
"""

from __future__ import annotations

import hashlib
import heapq
import json
import re
import statistics
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

WORD_RE = re.compile(r"[α-ωΑ-Ωά-ώΆ-Ώϊΐϋΰ]+")
SENTENCE_RE = re.compile(r"[.!;·;]+")
ACCENT_MARKS = re.compile(r"[̀-ͯ]")
TOC_LINE_RE = re.compile(r"(?:σελ\.?\s*\d*|\.{4,})", re.IGNORECASE)


def _fold_token(token: str) -> str:
    decomposed = unicodedata.normalize("NFD", token.casefold())
    return ACCENT_MARKS.sub("", decomposed).replace("ς", "σ")


_RAW_FIRST_PERSON = {
    "εγω", "εμεις", "μου", "μας", "εμενα", "εμας", "εμου",
}
_RAW_SECOND_PERSON = {
    "εσυ", "εσεις", "σας", "σου", "εσενα", "εσας",
}
_RAW_RHETORICAL = {
    "κυριες", "κυριοι", "συναδελφοι", "συναδελφισσες", "παρακαλω",
    "ερωτω", "ερωτηση", "απαντηση", "προσοχη", "ενταξει", "μαλιστα",
}
_RAW_STOPWORDS = {
    "ακομα", "αλλα", "απο", "αυτα", "αυτες", "αυτη", "αυτο", "αυτοι",
    "αυτος", "αυτων", "βεβαια", "για", "γιατι", "γινεται", "γινονται",
    "δε", "δεν", "δηλαδη", "εαν", "εγω", "εδω", "ειμαι", "ειναι",
    "εισαι", "ειχε", "εκει", "εμεις", "ενα", "ενος", "εξω", "επειδη",
    "επισης", "εσεις", "εστω", "εφοσον", "εχει", "εχουμε", "εχουν",
    "εχω", "εχετε", "η", "ηδη", "ηταν", "θα", "θελετε", "θελουμε",
    "θελω", "ισως", "καθε", "και", "καμια", "κανεις", "κανει",
    "κανετε", "κανουμε", "κανω", "καποια", "καποιες", "καποιο",
    "καποιοι", "καποιος", "κατα", "κυρια", "κυριες", "κυριε",
    "κυριοι", "λεμε", "λετε", "λεω", "λιγο", "μαλλον", "μας", "με",
    "μεσα", "μετα", "μη", "μηπως", "μια", "μιας", "μου", "μπορει",
    "μπορειτε", "μπορουμε", "μπορω", "να", "ξερετε", "ξερω", "ο",
    "οι", "ολα", "ολες", "ολη", "ολοι", "ολος", "ομως", "οποια",
    "οποιο", "οποιοι", "οποιος", "οποτε", "οπως", "οσα", "οσες",
    "οσο", "οσοι", "οτι", "ουτε", "πανο", "παρα", "παρακαλω",
    "ποια", "ποιο", "ποιοι", "ποιος", "πολυ", "πρεπει", "προς",
    "που", "σαν", "σας", "σε", "στη", "στην", "στης", "στο", "στον",
    "στους", "στις", "σου", "συναδελφοι", "συναδελφισσες", "τα",
    "την", "της", "τι", "τις", "τιποτα", "το", "τον", "τος", "του",
    "τους", "των", "τωρα", "ως", "ωστε", "χωρις",
}
FIRST_PERSON = {_fold_token(word) for word in _RAW_FIRST_PERSON}
SECOND_PERSON = {_fold_token(word) for word in _RAW_SECOND_PERSON}
RHETORICAL = {_fold_token(word) for word in _RAW_RHETORICAL}
STOPWORDS = {_fold_token(word) for word in _RAW_STOPWORDS}


def _is_substantive_text(text: str) -> bool:
    """Reject tables of contents and fragments misclassified as speech."""
    folded = _fold_token(text or "")
    if ("πινακασ περιεχομενων" in folded
            or "επικυρωση πρακτικων" in folded):
        return False
    lines = [line.strip() for line in (text or "").splitlines()
             if line.strip()]
    if lines:
        toc_lines = sum(1 for line in lines if TOC_LINE_RE.search(line))
        if toc_lines / len(lines) > 0.3:
            return False
    return len(_tokens(text or "")) >= 20


def _tokens(text: str) -> List[str]:
    return WORD_RE.findall(text or "")


def _sentences(text: str) -> int:
    return max(1, len([part for part in SENTENCE_RE.split(text or "")
                       if part.strip()]))


@dataclass
class _Accumulator:
    chars: List[int] = field(default_factory=list)
    speech_count: int = 0
    words: int = 0
    sentences: int = 0
    questions: int = 0
    exclamations: int = 0
    first_person: int = 0
    second_person: int = 0
    rhetorical: int = 0
    sessions: set = field(default_factory=set)
    dates: List[str] = field(default_factory=list)
    topics: Counter = field(default_factory=Counter)
    speeches: List[Tuple[int, int, Dict[str, Any]]] = field(
        default_factory=list)
    chunks: List[Tuple[int, int, Dict[str, Any]]] = field(
        default_factory=list)
    chunk_hashes: set = field(default_factory=set)
    unique_chunks: int = 0


def _load_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    if not path.is_file():
        return
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def load_roster(path: Path) -> List[Dict[str, Any]]:
    return list(_load_jsonl(path))


def _style_manifest(path: Path) -> Dict[str, Dict[str, Any]]:
    best: Dict[str, Dict[str, Any]] = {}
    for row in _load_jsonl(path):
        author_id = str(row.get("author_id") or "")
        if not author_id:
            continue
        current = best.get(author_id)
        if current is None or int(row.get("turns") or 0) > int(
                current.get("turns") or 0):
            best[author_id] = dict(row)
    return best


def style_statistics(acc: _Accumulator,
                     sample_speeches: Sequence[Dict[str, Any]]
                     ) -> Dict[str, Any]:
    """Deterministic style profile from the accumulated speech turns."""
    chars = acc.chars or [0]
    total_words = acc.words or 0
    terms: Counter[str] = Counter()
    openings: Counter[str] = Counter()
    for speech in sample_speeches:
        tokens = _tokens(speech.get("text") or "")
        for token in tokens:
            folded = _fold_token(token)
            if len(folded) < 3 or folded in STOPWORDS:
                continue
            terms[folded] += 1
        if tokens:
            openings[" ".join(_fold_token(token) for token in tokens[:5])] += 1
    return {
        "speech_count": acc.speech_count,
        "mean_chars": round(sum(chars) / len(chars), 1),
        "median_chars": statistics.median(chars),
        "mean_words": round(total_words / max(1, acc.speech_count), 1),
        "mean_sentences": round(acc.sentences / max(1, acc.speech_count), 2),
        "mean_sentence_words": round(
            total_words / max(1, acc.sentences), 2),
        "question_rate_per_1000_chars": round(
            1000 * acc.questions / max(1, sum(chars)), 2),
        "exclamation_rate_per_1000_chars": round(
            1000 * acc.exclamations / max(1, sum(chars)), 2),
        "first_person_rate": round(
            acc.first_person / max(1, total_words), 4),
        "second_person_rate": round(
            acc.second_person / max(1, total_words), 4),
        "rhetorical_marker_rate": round(
            acc.rhetorical / max(1, total_words), 4),
        "top_terms": [
            {"term": term, "count": count}
            for term, count in terms.most_common(15)],
        "openings": [
            {"opening": text, "count": count}
            for text, count in openings.most_common(5)],
    }


def select_speeches(acc: _Accumulator, limit: int
                    ) -> List[Dict[str, Any]]:
    """Longest speeches, one per sitting where possible."""
    ordered = sorted(acc.speeches, key=lambda item: (-item[0], item[1]))
    selected: List[Dict[str, Any]] = []
    seen_sessions: set = set()
    for _, _, speech in ordered:
        session_id = str(speech.get("session_id") or "")
        if session_id in seen_sessions:
            continue
        selected.append(speech)
        seen_sessions.add(session_id)
        if len(selected) >= limit:
            return selected
    for _, _, speech in ordered:
        if speech in selected:
            continue
        selected.append(speech)
        if len(selected) >= limit:
            break
    return selected


def select_chunks(acc: _Accumulator, limit: int) -> List[Dict[str, Any]]:
    """Longest chunks, one per topic where possible."""
    ordered = sorted(acc.chunks, key=lambda item: (-item[0], item[1]))
    selected: List[Dict[str, Any]] = []
    seen_topics: set = set()
    for _, _, chunk in ordered:
        topic = str(chunk.get("topic") or "")
        if topic in seen_topics:
            continue
        selected.append(chunk)
        seen_topics.add(topic)
        if len(selected) >= limit:
            return selected
    for _, _, chunk in ordered:
        if chunk in selected:
            continue
        selected.append(chunk)
        if len(selected) >= limit:
            break
    return selected


def build_evidence(
    corpus_root: Path,
    roster: Sequence[Dict[str, Any]],
    *,
    agent_ids: Optional[Sequence[str]] = None,
    limit: Optional[int] = None,
    tiers: Sequence[str] = ("full",),
    max_speeches: int = 12,
    max_chunks: int = 12,
) -> Dict[str, Dict[str, Any]]:
    """Scan the exports once and return one evidence pack per persona."""
    wanted_ids = set(agent_ids or [])
    wanted_tiers = set(tiers)
    selected = [
        entry for entry in roster
        if entry.get("tier") in wanted_tiers
        and (not wanted_ids or entry.get("agent_id") in wanted_ids)
    ]
    selected.sort(key=lambda entry: (
        -int(entry.get("speech_turns") or 0),
        str(entry.get("display_name") or "")))
    if limit is not None:
        selected = selected[:max(0, int(limit))]
    by_agent = {str(entry.get("agent_id")): entry for entry in selected}
    author_to_agent: Dict[str, str] = {}
    for entry in selected:
        for author_id in entry.get("author_ids") or []:
            author_to_agent[str(author_id)] = str(entry.get("agent_id"))

    accumulators: Dict[str, _Accumulator] = {
        agent_id: _Accumulator() for agent_id in by_agent}
    sequence = 0
    speech_keep = max_speeches * 3
    chunk_keep = max_chunks * 3
    exports = Path(corpus_root) / "exports"

    for row in _load_jsonl(exports / "turns.jsonl"):
        agent_id = author_to_agent.get(str(row.get("author_id") or ""))
        if agent_id is None or row.get("segment_type") != "speech":
            continue
        text = str(row.get("text") or "")
        char_count = int(row.get("char_count") or len(text))
        if char_count < 200 or not _is_substantive_text(text):
            continue
        acc = accumulators[agent_id]
        sequence += 1
        tokens = _tokens(text)
        folded_tokens = [_fold_token(token) for token in tokens]
        acc.chars.append(char_count)
        acc.speech_count += 1
        acc.words += len(tokens)
        acc.sentences += _sentences(text)
        acc.questions += text.count("?") + text.count(";")
        acc.exclamations += text.count("!")
        acc.first_person += sum(
            1 for token in folded_tokens if token in FIRST_PERSON)
        acc.second_person += sum(
            1 for token in folded_tokens if token in SECOND_PERSON)
        acc.rhetorical += sum(
            1 for token in folded_tokens if token in RHETORICAL)
        session_id = str(row.get("session_id") or "")
        acc.sessions.add(session_id)
        date = str(row.get("session_date") or "")
        if date:
            acc.dates.append(date)
        topic = str(row.get("agenda_item") or row.get("session_title")
                    or "").strip()
        if topic:
            acc.topics[topic[:160]] += 1
        speech = {
            "session_id": session_id,
            "session_date": date,
            "session_title": str(row.get("session_title") or ""),
            "agenda_item": str(row.get("agenda_item") or ""),
            "turn_index": int(row.get("turn_index") or 0),
            "char_count": char_count,
            "text": text[:2500],
        }
        item = (char_count, sequence, speech)
        if len(acc.speeches) < speech_keep:
            heapq.heappush(acc.speeches, item)
        elif item[:2] > acc.speeches[0][:2]:
            heapq.heapreplace(acc.speeches, item)

    for row in _load_jsonl(exports / "rag" / "chunks.jsonl"):
        metadata = row.get("metadata") or {}
        agent_id = author_to_agent.get(str(metadata.get("speaker_id") or ""))
        if agent_id is None:
            continue
        text = str(row.get("text") or "")
        if len(text) < 200:
            continue
        if str(row.get("stance") or "") not in ("", "speech"):
            continue
        if not _is_substantive_text(text):
            continue
        digest = str(metadata.get("text_sha256") or hashlib.sha256(
            text.encode("utf-8")).hexdigest().upper())
        acc = accumulators[agent_id]
        if digest in acc.chunk_hashes:
            continue
        acc.chunk_hashes.add(digest)
        acc.unique_chunks += 1
        sequence += 1
        chunk = {
            "chunk_id": str(row.get("chunk_id") or ""),
            "topic": str(row.get("topic") or ""),
            "stance": str(row.get("stance") or ""),
            "session_date": str(metadata.get("session_date") or ""),
            "speaker_name": str(metadata.get("speaker_name") or ""),
            "text": text[:1200],
        }
        item = (len(text), sequence, chunk)
        if len(acc.chunks) < chunk_keep:
            heapq.heappush(acc.chunks, item)
        elif item[:2] > acc.chunks[0][:2]:
            heapq.heapreplace(acc.chunks, item)

    styles = _style_manifest(exports / "style_manifest.jsonl")
    packs: Dict[str, Dict[str, Any]] = {}
    for agent_id, entry in by_agent.items():
        acc = accumulators[agent_id]
        speeches = select_speeches(acc, max_speeches)
        chunks = select_chunks(acc, max_chunks)
        style_rows = [
            styles[author_id] for author_id in entry.get("author_ids") or []
            if author_id in styles]
        style_slice = max(
            style_rows, key=lambda row: int(row.get("turns") or 0),
            default=None)
        notes = [
            "No external biography was used; every claim must be traceable "
            "to the parliamentary evidence in this pack.",
        ]
        if not entry.get("party_counts"):
            notes.append(
                "Party affiliation is not recorded in the corpus for this "
                "speaker; do not infer one.")
        if style_slice is None:
            notes.append(
                "No style slice exists; the style profile is computed from "
                "the sampled speeches only.")
        dates = [date for date in acc.dates if date]
        packs[agent_id] = {
            "schema_version": "parliament-persona-evidence-v1",
            "agent_id": agent_id,
            "author_id": entry.get("author_id"),
            "author_ids": list(entry.get("author_ids") or []),
            "display_name": entry.get("display_name"),
            "aliases": list(entry.get("aliases") or []),
            "tier": entry.get("tier"),
            "speech_turns": int(entry.get("speech_turns") or 0),
            "session_count": len(acc.sessions),
            "first_session_date": min(dates) if dates else "",
            "last_session_date": max(dates) if dates else "",
            "party_counts": dict(entry.get("party_counts") or {}),
            "style_slice": ({
                "path": style_slice.get("path"),
                "split": style_slice.get("split"),
                "turns": style_slice.get("turns"),
                "chars": style_slice.get("chars"),
            } if style_slice else None),
            "style": style_statistics(acc, speeches),
            "topics": [
                {"topic": topic, "count": count}
                for topic, count in acc.topics.most_common(10)],
            "sample_speeches": speeches,
            "memory_chunks": chunks,
            "rag_chunks_available": acc.unique_chunks,
            "evidence_notes": notes,
        }
    return packs


def write_evidence(packs: Dict[str, Dict[str, Any]], out_dir: Path
                   ) -> Dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "evidence_manifest.jsonl"
    with manifest_path.open("w", encoding="utf-8") as manifest:
        for agent_id, pack in sorted(packs.items()):
            path = out_dir / f"{agent_id}.json"
            path.write_text(json.dumps(
                pack, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                encoding="utf-8")
            manifest.write(json.dumps({
                "agent_id": agent_id,
                "path": str(path),
                "sample_speeches": len(pack["sample_speeches"]),
                "memory_chunks": len(pack["memory_chunks"]),
                "speech_turns": pack["speech_turns"],
                "rag_chunks_available": pack["rag_chunks_available"],
            }, ensure_ascii=False, sort_keys=True) + "\n")
    return {
        "evidence_dir": str(out_dir),
        "manifest": str(manifest_path),
        "packs": len(packs),
    }
