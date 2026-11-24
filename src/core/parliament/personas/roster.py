"""Canonical roster of politicians represented in the parliamentary corpus.

The corpus parser assigns one ``author_id`` per folded speaker name, but OCR
and hand-typed headers produce several spellings of the same person
(``Δημητρioς`` vs ``Δημητριος``, ``Ζωηκωνσταντοπουλου`` vs
``Ζωη Κωνσταντοπουλου``). This module merges those variants, drops role
labels such as ``ΠΡΟΕΔΡΕΥΩΝ``, and assigns one stable agent id per person.

The roster is deliberately name-based. It is an upper bound on distinct
politicians: medium-confidence surname variants still need review.
"""

from __future__ import annotations

import difflib
import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import frontmatter

#: Tokens that mark a speaker header as a role or collective, not a person.
ARTIFACT_WORDS = {
    "αλλαγη", "αλαγη", "αντιπροεδρος", "βουλευτης", "βουλευτες",
    "βουλευτρια", "βουλευτριες", "γραμματεας", "γραμματεις",
    "γραμματεων", "καμια", "κανεις", "καποιοι", "κοσμητορας",
    "κοσμητορες", "κυριες", "κυριοι", "μερικοι", "ολα", "ολες",
    "ολοι", "ολος", "ολη", "πολλοι", "πρακτικα", "προεδρευον",
    "προεδρευουσα", "προεδρευων", "προεδρος", "προμετ", "σελιδα",
    "σελιδας", "σελιδες", "συνεδριαση",
}

_GREEK = re.compile(r"[α-ω]+")
_ACCENT_MARKS = re.compile(r"[̀-ͯ]")
_HOMOGLYPHS = str.maketrans({
    "a": "α", "c": "σ", "e": "ε", "h": "η", "i": "ι", "j": "ι",
    "k": "κ", "m": "μ", "o": "ο", "p": "ρ", "q": "θ", "t": "τ",
    "u": "υ", "v": "ν", "w": "ω", "x": "χ", "y": "γ",
})

#: Digraphs whose value does not depend on word position.
_DIGRAPHS = {
    "ου": "ou", "αι": "ai", "ει": "ei", "οι": "oi",
    "υι": "yi", "αυ": "av", "ευ": "ev", "ηυ": "iv",
    "τσ": "ts", "τζ": "tz",
}
#: Nasal clusters are voiced at the start of a word and retained inside it:
#: ``Ντίνος`` -> ``dinos``, ``Κωνσταντοπούλου`` -> ``konstantopoulou``.
_CLUSTERS = {
    "μπ": ("b", "mp"), "ντ": ("d", "nt"), "γκ": ("g", "ng"),
    "γγ": ("ng", "ng"),
}
_LETTERS = {
    "α": "a", "β": "v", "γ": "g", "δ": "d", "ε": "e", "ζ": "z",
    "η": "i", "θ": "th", "ι": "i", "κ": "k", "λ": "l", "μ": "m",
    "ν": "n", "ξ": "x", "ο": "o", "π": "p", "ρ": "r", "σ": "s",
    "ς": "s", "τ": "t", "υ": "y", "φ": "f", "χ": "ch", "ψ": "ps",
    "ω": "o",
}


def _strip_marks(value: str) -> str:
    decomposed = unicodedata.normalize("NFD", value.casefold())
    return _ACCENT_MARKS.sub("", decomposed)


def _words(name: str) -> List[str]:
    """Fold ``name`` to lower-case Greek words, repairing Latin lookalikes."""
    folded = _strip_marks(name or "").translate(_HOMOGLYPHS)
    return _GREEK.findall(folded)


def fold_name(name: str) -> str:
    """The dedupe key: accents, spacing and Latin lookalikes removed."""
    return "".join(_words(name))


def _transliterate_word(folded: str) -> str:
    output: List[str] = []
    index = 0
    while index < len(folded):
        pair = folded[index:index + 2]
        if pair in _DIGRAPHS:
            output.append(_DIGRAPHS[pair])
            index += 2
            continue
        if pair in _CLUSTERS:
            start, inside = _CLUSTERS[pair]
            output.append(start if index == 0 else inside)
            index += 2
            continue
        output.append(_LETTERS.get(folded[index], folded[index]))
        index += 1
    return "".join(output)


def transliterate(name: str) -> str:
    """Latin transliteration used for filesystem-safe agent ids."""
    folded = _strip_marks(name or "").strip()
    words = re.split(r"[^α-ωa-z0-9]+", folded)
    latin = " ".join(
        _transliterate_word(word) for word in words if word)
    ascii_text = unicodedata.normalize("NFKD", latin).encode(
        "ascii", "ignore").decode("ascii")
    return " ".join(re.sub(r"[^a-z0-9]+", " ", ascii_text).split())


def make_agent_id(display_name: str, used: Iterable[str] = ()
                  ) -> str:
    """A unique ``<slug>_agent`` id, stable for a display name."""
    usernames = set(used)
    base = transliterate(display_name).replace(" ", "_")
    base = re.sub(r"_+", "_", base).strip("_")[:70]
    if not base:
        base = "mp_" + hashlib.sha1(
            display_name.encode("utf-8")).hexdigest()[:8]
    if base.endswith("_agent"):
        base = base[:-6]
    candidate = f"{base}_agent"
    suffix = 2
    while candidate in usernames:
        candidate = f"{base}_{suffix}_agent"
        suffix += 1
    return candidate


def is_role_artifact(display_name: str) -> bool:
    """True when the header names a role or a group, not a person."""
    words = _words(display_name)
    if not words:
        return True
    for word in words:
        if word in ARTIFACT_WORDS:
            return True
        if word.startswith("προεδρ") or word.startswith("αντιπροεδρ"):
            return True
    return False


@dataclass
class RosterEntry:
    """One canonical politician identity."""

    agent_id: str
    author_id: str
    author_ids: List[str]
    display_name: str
    aliases: List[str]
    tier: str
    speech_turns: int
    turn_count: int
    total_chars: int
    session_count: int
    first_session_date: str
    last_session_date: str
    party_counts: Dict[str, int] = field(default_factory=dict)
    style_author_ids: List[str] = field(default_factory=list)
    rag_chunks: int = 0
    sft_examples: int = 0
    existing_agent_id: str = ""
    status: str = "new"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "agent_id": self.agent_id,
            "status": self.status,
            "existing_agent_id": self.existing_agent_id,
            "author_id": self.author_id,
            "author_ids": list(self.author_ids),
            "display_name": self.display_name,
            "aliases": list(self.aliases),
            "tier": self.tier,
            "speech_turns": self.speech_turns,
            "turn_count": self.turn_count,
            "total_chars": self.total_chars,
            "session_count": self.session_count,
            "first_session_date": self.first_session_date,
            "last_session_date": self.last_session_date,
            "party_counts": dict(sorted(self.party_counts.items())),
            "style_author_ids": list(self.style_author_ids),
            "rag_chunks": self.rag_chunks,
            "sft_examples": self.sft_examples,
        }


def tier_for(speech_turns: int) -> str:
    if speech_turns >= 5:
        return "full"
    if speech_turns >= 1:
        return "minimal"
    return "metadata"


def _read_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    if not path.is_file():
        return
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def _counts_by_metadata(path: Path, key: str) -> Dict[str, int]:
    counts: Counter[str] = Counter()
    for row in _read_jsonl(path):
        metadata = row.get("metadata") or {}
        value = str(metadata.get(key) or "")
        if value:
            counts[value] += 1
    return dict(counts)


def _style_author_ids(path: Path) -> set:
    return {
        str(row.get("author_id"))
        for row in _read_jsonl(path)
        if row.get("author_id")
    }


def _existing_agents(library_dir: Optional[Path]
                     ) -> List[Tuple[str, str]]:
    if library_dir is None or not library_dir.is_dir():
        return []
    found: List[Tuple[str, str]] = []
    for note in sorted(library_dir.glob("*/agent.md")):
        try:
            post = frontmatter.load(note)
        except Exception:  # noqa: BLE001 - one bad note must not fail roster
            continue
        metadata = post.metadata or {}
        title = str(metadata.get("label") or metadata.get("title")
                    or note.parent.name)
        found.append((
            str(metadata.get("agent_id") or note.parent.name), title))
    return found


def _match_existing(display_name: str,
                    existing: Sequence[Tuple[str, str]]) -> str:
    candidate = transliterate(display_name)
    best: Tuple[float, str] = (0.0, "")
    for agent_id, title in existing:
        score = difflib.SequenceMatcher(
            None, candidate, transliterate(title)).ratio()
        if score > best[0]:
            best = (score, agent_id)
    return best[1] if best[0] >= 0.85 else ""


def build_roster(
    corpus_root: Path,
    *,
    library_dir: Optional[Path] = None,
    with_export_counts: bool = True,
) -> Tuple[List[RosterEntry], Dict[str, Any]]:
    """Build canonical identities from ``exports/authors.jsonl``."""
    exports = Path(corpus_root) / "exports"
    authors_path = exports / "authors.jsonl"
    rows = list(_read_jsonl(authors_path))
    if not rows:
        raise ValueError(f"no author rows under {authors_path}")
    style_ids = _style_author_ids(exports / "style_manifest.jsonl")
    rag_counts = (
        _counts_by_metadata(exports / "rag" / "chunks.jsonl", "speaker_id")
        if with_export_counts else {})
    sft_counts = (
        _counts_by_metadata(
            exports / "sft" / "debate_sft.jsonl", "author_id")
        if with_export_counts else {})

    existing = _existing_agents(library_dir)
    used_ids = {agent_id for agent_id, _ in existing}
    groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    artifacts = 0
    person_rows = 0
    for row in rows:
        if row.get("speaker_types") != ["person"]:
            continue
        person_rows += 1
        display_name = str(row.get("display_name") or "").strip()
        if is_role_artifact(display_name):
            artifacts += 1
            continue
        key = fold_name(display_name)
        if not key:
            artifacts += 1
            continue
        groups[key].append(row)

    entries: List[RosterEntry] = []
    merged_rows = 0
    matched_existing = 0
    collisions = 0
    claimed_existing: set = set()
    ordered_groups = sorted(
        groups.items(),
        key=lambda item: -sum(
            int(row.get("speech_turn_count") or 0)
            for row in item[1]))
    for key, items in ordered_groups:
        merged_rows += max(0, len(items) - 1)
        canonical = max(
            items,
            key=lambda item: (
                int(item.get("speech_turn_count") or 0),
                int(item.get("total_chars") or 0),
                len(str(item.get("display_name") or "")),
            ))
        display_name = str(canonical.get("display_name") or "").strip()
        author_ids = sorted({
            str(item.get("author_id")) for item in items
            if item.get("author_id")})
        aliases: List[str] = []
        seen_aliases: set = set()
        for item in items:
            candidates = list(item.get("aliases") or [])
            candidate_name = str(item.get("display_name") or "").strip()
            if candidate_name:
                candidates.append(candidate_name)
            for alias in candidates:
                cleaned = str(alias).strip()
                key_alias = cleaned.casefold()
                if (not cleaned or key_alias == display_name.casefold()
                        or key_alias in seen_aliases):
                    continue
                seen_aliases.add(key_alias)
                aliases.append(cleaned)
        dates = sorted(
            str(item.get("first_session_date") or "")
            for item in items if item.get("first_session_date"))
        last_dates = sorted(
            str(item.get("last_session_date") or "")
            for item in items if item.get("last_session_date"))
        speech_turns = sum(
            int(item.get("speech_turn_count") or 0) for item in items)
        style_author_ids = sorted(set(author_ids) & style_ids)
        existing_agent_id = _match_existing(display_name, existing)
        if existing_agent_id and existing_agent_id in claimed_existing:
            existing_agent_id = ""
        if existing_agent_id:
            claimed_existing.add(existing_agent_id)
            matched_existing += 1
            agent_id = existing_agent_id
            status = "existing"
        else:
            agent_id = make_agent_id(display_name, used_ids)
            if agent_id != make_agent_id(display_name):
                collisions += 1
            used_ids.add(agent_id)
            status = "new"
        party_counts: Counter[str] = Counter()
        for item in items:
            party_counts.update(item.get("party_counts") or {})
        entries.append(RosterEntry(
            agent_id=agent_id,
            author_id=str(canonical.get("author_id") or author_ids[0]),
            author_ids=author_ids,
            display_name=display_name,
            aliases=sorted(aliases, key=str.casefold),
            tier=tier_for(speech_turns),
            speech_turns=speech_turns,
            turn_count=sum(int(item.get("turn_count") or 0)
                           for item in items),
            total_chars=sum(int(item.get("total_chars") or 0)
                            for item in items),
            session_count=max(
                int(item.get("session_count") or 0) for item in items),
            first_session_date=dates[0] if dates else "",
            last_session_date=last_dates[-1] if last_dates else "",
            party_counts=dict(party_counts),
            style_author_ids=style_author_ids,
            rag_chunks=sum(rag_counts.get(author_id, 0)
                           for author_id in author_ids),
            sft_examples=sum(sft_counts.get(author_id, 0)
                             for author_id in author_ids),
            existing_agent_id=existing_agent_id,
            status=status,
        ))

    seen_agent_ids: set = set()
    for entry in entries:
        if entry.agent_id not in seen_agent_ids:
            seen_agent_ids.add(entry.agent_id)
            continue
        entry.agent_id = make_agent_id(
            entry.display_name, seen_agent_ids | used_ids)
        entry.status = "new"
        entry.existing_agent_id = ""
        seen_agent_ids.add(entry.agent_id)

    order = {"full": 0, "minimal": 1, "metadata": 2}
    entries.sort(key=lambda entry: (
        order.get(entry.tier, 9), -entry.speech_turns,
        entry.display_name.casefold(), entry.agent_id))
    tiers = Counter(entry.tier for entry in entries)
    summary = {
        "author_rows": len(rows),
        "person_rows": person_rows,
        "role_artifacts_removed": artifacts,
        "canonical_identities": len(entries),
        "merged_author_rows": merged_rows,
        "tiers": dict(sorted(tiers.items())),
        "existing_personas_matched": matched_existing,
        "agent_id_collisions_resolved": collisions,
        "full_speech_turns": sum(
            entry.speech_turns for entry in entries
            if entry.tier == "full"),
        "full_rag_chunks": sum(
            entry.rag_chunks for entry in entries
            if entry.tier == "full"),
        "full_sft_examples": sum(
            entry.sft_examples for entry in entries
            if entry.tier == "full"),
        "full_total_chars": sum(
            entry.total_chars for entry in entries
            if entry.tier == "full"),
    }
    return entries, summary


def write_roster(entries: Sequence[RosterEntry], out_dir: Path,
                 summary: Dict[str, Any]) -> Dict[str, str]:
    """Write the roster, the full-tier subset and the author-id map."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    all_path = out_dir / "roster.jsonl"
    full_path = out_dir / "roster_full.jsonl"
    map_path = out_dir / "author_id_map.json"
    summary_path = out_dir / "roster_summary.json"
    with all_path.open("w", encoding="utf-8") as handle:
        for entry in entries:
            handle.write(json.dumps(
                entry.to_dict(), ensure_ascii=False, sort_keys=True) + "\n")
    with full_path.open("w", encoding="utf-8") as handle:
        for entry in entries:
            if entry.tier != "full":
                continue
            handle.write(json.dumps(
                entry.to_dict(), ensure_ascii=False, sort_keys=True) + "\n")
    mapping = {
        author_id: entry.agent_id
        for entry in entries
        for author_id in entry.author_ids
    }
    map_path.write_text(json.dumps(
        mapping, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")
    summary_path.write_text(json.dumps(
        summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")
    return {
        "roster": str(all_path),
        "roster_full": str(full_path),
        "author_id_map": str(map_path),
        "summary": str(summary_path),
    }
