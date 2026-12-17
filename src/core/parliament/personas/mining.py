"""Offline persona mining: session splits, style vectors and anchors.

The scientific contract is simple: a persona's vector and anchor are mined
only from the 80% train sessions, the 20% held-out sessions never enter the
mining text or the validation RAG index, and every output carries enough
provenance to reproduce the split and rubric.

The module is intentionally pure except for note loading and the optional
LLM judge.  The CLI lives in ``scripts/mine_persona_vectors.py``.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import statistics
import threading
import unicodedata
from collections import Counter
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import frontmatter

from ...agent.persona_prompt_compiler import StyleVector, strip_greek
from ...vault.parser import strip_archived_dossier

REPO_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_RAG_ROOT = (
    REPO_ROOT / "data" / "parliament_corpus" / "personas" / "rag"
    / "personas")
DEFAULT_EVIDENCE_ROOT = (
    REPO_ROOT / "data" / "parliament_corpus" / "personas" / "evidence")
DEFAULT_VALIDATION_DIR = REPO_ROOT / "data" / "validation"
DEFAULT_SEED = 20261125
DEFAULT_RATIO = 0.2
RUBRIC_VERSION = "v1"
SHINGLE_SIZE = 8

_SESSION_RE = re.compile(r"^(grpar-\d{8}-[0-9a-f]+)")
_SPEECH_RE = re.compile(r"^(grpar-\d{8}-[0-9a-f]+-t\d+)")
_EPAR_RE = re.compile(r"^(epar-\d{8})")
_DATE_RE = re.compile(r"^grpar-(\d{4})(\d{2})(\d{2})")
_WORD_RE = re.compile(
    r"[A-Za-zΑ-Ωα-ωΆ-Ώά-ώ0-9]+(?:['’\-][A-Za-zΑ-Ωα-ωΆ-Ώά-ώ0-9]+)*")
_SENTENCE_SPLIT = re.compile(r"(?<=[.!;!?])\s+|\n+")
_SENTENCE_END = re.compile(r"(?<=[.!;!?])\s+")

#: A chair greeting is procedural boilerplate, not persona leakage.  These
#: sequences are ignored by the 8-word shingle guard; chunk/session
#: disjointness remains strict.
_BOILERPLATE = (
    ("ευχαριστω", "κυριε", "προεδρε"),
    ("κυριε", "υπουργε"),
    ("κυριεσ", "και", "κυριοι", "συναδελφοι"),
    ("κυριε", "προεδρε"),
)

#: Procedural chair/address/floor formulas removed from the text *before*
#: 8-word shingles are computed.  The guard is a substantive-leakage check;
#: a held-out speech and a train speech that both open with the same chair
#: greeting are not a data leak.  The list is deliberately explicit and
#: normalized (lowercase, no accents, punctuation already removed by
#: ``_normalise``) so it cannot erase ordinary political vocabulary.
_PROCEDURAL_PHRASES = (
    # Greek chair and address formulas.
    "κυριε προεδρε", "κυρια προεδρε",
    "κυριε προεδρε του συμβουλιου",
    "κυριε προεδρε του ευρωπαικου συμβουλιου",
    "κυριε επιτροπε", "κυρια επιτροπε",
    "κυριε υπουργε", "κυρια υπουργε",
    "κυριε εκπροσωπε", "κυρια εκπροσωπε",
    "κυριες και κυριοι συναδελφοι", "κυριοι συναδελφοι",
    "κυριες συναδελφοι", "αγαπητοι συναδελφοι",
    "αξιοτιμοι συναδελφοι", "αξιοτιμες κυριες", "αξιοτιμοι κυριοι",
    "προεδρευων", "ο προεδρος", "η προεδρος",
    "ο αντιπροεδρος", "η αντιπροεδρος",
    # Thanks and permission formulas.
    "ευχαριστω", "ευχαριστω πολυ", "σας ευχαριστω",
    "σας ευχαριστω πολυ",
    "ευχαριστω κυριε προεδρε", "ευχαριστω κυρια προεδρε",
    "παρακαλω", "παρακαλω τον λογο",
    "με την αδεια σας", "αν μου επιτρεπετε", "αν μου επιτρεψετε",
    "επιτρεψτε μου", "θα ηθελα να", "θα ηθελα να πω",
    "θα ηθελα να κανω", "θα ηθελα να αναφερθω",
    # Floor management.
    "το λογο εχει", "τον λογο εχει", "εχει τον λογο",
    "εχετε τον λογο", "δινω τον λογο", "δινω το λογο",
    "λαμβανετε τον λογο", "ο λογος στον",
    "η συνεδριαση αρχιζει", "η συνεδριαση ληγει",
    "η συνεδριαση διακοπτεται", "η συνεδριαση επαναλαμβανεται",
    "διακοπη της συνεδριασης", "συνεχιζουμε", "συνεχιζουμε με",
    "περναμε στο", "περναμε στην", "επομενη ομιλητρια",
    "επομενος ομιλητης", "ο επομενος ομιλητης",
    # Vote procedure.
    "εξηγηση ψηφου", "εξηγησεις ψηφου",
    "αιτιολογηση ψηφου", "αιτιολογησεις ψηφου",
    "η ωρα των ψηφοφοριων", "προχωρουμε στην ψηφοφορια",
    "ψηφοφορια", "ψηφοφοριες", "εγκρινεται", "απορριπτεται",
    "το ψηφισμα εγκρινεται", "το κειμενο εγκρινεται",
    "η εκθεση εγκρινεται", "η τροπολογια εγκρινεται",
    # Verbatim-record editorial formulas and prime-minister address.
    "σας ευχαριστω παρα πολυ", "ευχαριστω παρα πολυ", "παρα πολυ",
    "κυριε πρωθυπουργε", "κυρια πρωθυπουργε",
    "κυριε αρχηγε", "κυρια αρχηγε",
    "για τα πρακτικα", "καταθετει για τα πρακτικα",
    "στο σημειο αυτο", "βρισκεται στο αρχειο του τμηματοσ γραμματειασ",
    "διευθυνσησ στενογραφιασ", "στενογραφιασ και πρακτικων",
    "να μπουν οι σελ", "προαναφερθεντα εγγραφα",
    "προαναφερθεισεσ νομοτεχνικεσ", "προαναφερθεν",
    # English equivalents.
    "mr president", "madam president", "dear president",
    "dear colleagues", "ladies and gentlemen",
    "thank you", "thank you very much",
    "thank you mr president", "thank you madam president",
    "mr commissioner", "madam commissioner",
    "mr minister", "madam minister",
    "the floor is yours", "you have the floor", "i give the floor",
    "the sitting is opened", "the sitting is closed",
    "the sitting is suspended", "we now move to", "the next speaker",
    "with your permission", "if i may", "i would like to",
    "i would like to say", "i would like to make",
    "for the record", "submits for the record",
    "at this point", "located in the archives",
)
_PROCEDURAL_PHRASES_SORTED = tuple(
    sorted(_PROCEDURAL_PHRASES, key=len, reverse=True))

#: A parenthetical editorial note is removed whole when its normalized text
#: contains one of these markers.  The CRE verbatim record inserts notes such
#: as "(Στο σημείο αυτό ο Υπουργός ... καταθέτει για τα Πρακτικά ...)" after
#: many speakers; they are not speech content and repeat verbatim for years.
_PROCEDURAL_PAREN_MARKERS = (
    "στο σημειο αυτο", "καταθετει για τα πρακτικα",
    "βρισκεται στο αρχειο του τμηματοσ", "να μπουν οι σελ",
    "at this point", "submits for the record", "located in the archives",
)

_LEXICONS: Dict[str, Tuple[str, ...]] = {
    "citation": (
        "αρθρ", "νομ", "παραγραφ", "διαταξ", "εγκυκλι", "στοιχει",
        "εκθεσ", "eurostat", "ελστατ", "οοσα", "ποσοστ", "ευρω",
    ),
    "axiom": (
        "αξι", "αρχη", "δικαιοσυν", "δημοκρατ", "ελευθερ", "ισοτητ",
        "αλληλεγγυ", "λαο", "πολιτ", "ανθρωπ", "κοινωνι", "πατριδ",
    ),
    "anecdote": (
        "οπωσ", "σαν", "παραδειγμ", "θυμαμ", "ιστορι", "οικογενει",
        "παιδι", "χωριο", "σπιτι", "γειτον", "καθημεριν", "εικον",
        "μεταφορ", "μικρο",
    ),
    "subordination": (
        "που", "οτι", "ενω", "καθωσ", "επειδη", "αν", "οταν", "παροτι",
        "μολονοτι", "ωστε", "διοτι", "εφοσον",
    ),
    "emotional": (
        "αισχρ", "ντροπ", "οργη", "θυμ", "φωναζ", "καταγγελ", "σκανδαλ",
        "κρισι", "επειγ", "σοκ", "αγανακτ", "παθοσ", "δραμα", "φρικ",
    ),
    "concession": (
        "συμφων", "αναγνωριζ", "δεχομ", "παραδεχομ", "δικιο", "ωστοσο",
        "ομωσ", "αντιθετα", "απο την αλλη", "ναι μεν",
    ),
    "confrontation": (
        "κατηγορ", "επιτιθ", "ψεμ", "ψευδ", "υποκρισ", "ανικαν",
        "απαραδεκτ", "σκευωρ", "κρυβ", "εξαπατ", "λαικισμ", "συγκρουσ",
    ),
    "conditional": (
        "αν", "εφοσον", "εαν", "θα μπορουσε", "πιθαν", "ενδεχομεν",
        "υπο την προϋποθεση", "υπο την προποθεση",
    ),
}


logger = logging.getLogger("talos.personas.mining")


class LeakageError(RuntimeError):
    """The train/held-out split overlaps; the run must stop."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _normalise(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", text.casefold())
    without_marks = "".join(
        char for char in decomposed if not unicodedata.combining(char))
    return re.sub(r"[^a-zα-ω0-9]+", " ", without_marks).strip()


#: Phrase literals must be normalized the same way as the text they match:
#: Greek final sigma (``ς``) case-folds to ``σ``, and accents/punctuation
#: disappear.  Building the matcher from raw literals silently missed every
#: phrase that ended in a final sigma.
_PROCEDURAL_PHRASES_NORMALIZED = tuple(sorted(
    {_normalise(phrase) for phrase in _PROCEDURAL_PHRASES
     if _normalise(phrase)},
    key=len, reverse=True))


def _strip_procedural_parentheticals(text: str) -> str:
    """Remove balanced parentheticals whose content is an editorial note."""
    output: List[str] = []
    index = 0
    length = len(text)
    while index < length:
        if text[index] == "(":
            depth = 1
            end = index + 1
            while end < length and depth:
                if text[end] == "(":
                    depth += 1
                elif text[end] == ")":
                    depth -= 1
                end += 1
            inner = text[index:end]
            if any(marker in _normalise(inner)
                   for marker in _PROCEDURAL_PAREN_MARKERS):
                output.append(" ")
                index = end
                continue
        output.append(text[index])
        index += 1
    return "".join(output)


def strip_procedural(text: str) -> str:
    """Normalize *text* and remove explicit procedural formulas.

    Used only for the 8-word shingle leakage guard, never for the text that
    is mined or embedded.  Editorial parentheticals are removed first; then
    token-bounded phrase removal handles chair greetings, floor-management
    formulas and vote-procedure boilerplate.
    """
    normalised = _normalise(_strip_procedural_parentheticals(text))
    for phrase in _PROCEDURAL_PHRASES_NORMALIZED:
        normalised = re.sub(
            rf"(?<!\S){re.escape(phrase)}(?!\S)", " ", normalised)
    return re.sub(r"\s+", " ", normalised).strip()


def _words(text: str) -> List[str]:
    return _WORD_RE.findall(text)


def _metadata(chunk: Mapping[str, Any]) -> Dict[str, Any]:
    value = chunk.get("metadata")
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except (TypeError, ValueError):
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


def session_key(chunk: Mapping[str, Any]) -> str:
    """The debate/session a chunk belongs to.

    ``grpar-YYYYMMDD-<sessionhash>`` groups every speech from one sitting.
    Splitting on this key keeps all speeches from the same debate on one
    side, which a per-speech split cannot guarantee.
    """
    metadata = _metadata(chunk)
    if str(metadata.get("session_id") or "").strip():
        return str(metadata["session_id"]).strip()
    chunk_id = str(chunk.get("chunk_id") or "")
    match = _SESSION_RE.match(chunk_id)
    if match:
        return match.group(1)
    match = _EPAR_RE.match(chunk_id)
    if match:
        return match.group(1)
    return str(chunk.get("topic") or chunk_id)


def speech_key(chunk: Mapping[str, Any]) -> str:
    chunk_id = str(chunk.get("chunk_id") or "")
    match = _SPEECH_RE.match(chunk_id)
    if match:
        return match.group(1)
    return str(chunk.get("chunk_id") or "")


def sitting_date(chunk: Mapping[str, Any]) -> str:
    metadata = _metadata(chunk)
    if str(metadata.get("session_date") or "").strip():
        return str(metadata["session_date"]).strip()
    match = _DATE_RE.match(str(chunk.get("chunk_id") or ""))
    if not match:
        return ""
    year, month, day = match.groups()
    return f"{year}-{month}-{day}"


def _group_by_session(
        chunks: Sequence[Mapping[str, Any]]) -> Dict[str, List[Mapping[str, Any]]]:
    groups: Dict[str, List[Mapping[str, Any]]] = {}
    for chunk in chunks:
        groups.setdefault(session_key(chunk), []).append(chunk)
    return groups


def _shingles(text: str, size: int = SHINGLE_SIZE) -> set[tuple[str, ...]]:
    words = strip_procedural(text).split()
    if len(words) < size:
        return set()
    shingles = set()
    for index in range(len(words) - size + 1):
        window = tuple(words[index:index + size])
        if any(all(part in " ".join(window) for part in boiler)
               for boiler in _BOILERPLATE):
            continue
        shingles.add(window)
    return shingles


@dataclass(frozen=True)
class SessionSplit:
    agent_id: str
    seed: int
    ratio: float
    train_chunks: Tuple[Mapping[str, Any], ...]
    held_out_chunks: Tuple[Mapping[str, Any], ...]
    train_sessions: Tuple[str, ...]
    held_out_sessions: Tuple[str, ...]
    warnings: Tuple[str, ...] = ()

    @property
    def train_chunk_count(self) -> int:
        return len(self.train_chunks)

    @property
    def held_out_chunk_count(self) -> int:
        return len(self.held_out_chunks)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "agent_id": self.agent_id,
            "seed": self.seed,
            "ratio": self.ratio,
            "train_chunks": self.train_chunk_count,
            "held_out_chunks": self.held_out_chunk_count,
            "train_sessions": list(self.train_sessions),
            "held_out_sessions": list(self.held_out_sessions),
            "warnings": list(self.warnings),
        }


def split_train_heldout(
    *,
    agent_id: str,
    chunks: Sequence[Mapping[str, Any]],
    seed: int = DEFAULT_SEED,
    ratio: float = DEFAULT_RATIO,
    check_leakage: bool = True,
    drop_leaky_heldout: bool = False,
) -> SessionSplit:
    """Deterministically split whole sessions into train and held-out sets."""
    if not 0.0 < float(ratio) < 1.0:
        raise ValueError("ratio must be between 0 and 1")
    chunks = tuple(chunk for chunk in chunks
                   if str(chunk.get("chunk_id") or "").strip()
                   and str(chunk.get("text") or "").strip())
    groups = _group_by_session(chunks)
    sessions = sorted(groups)
    warnings: List[str] = []
    if not sessions:
        return SessionSplit(agent_id, seed, ratio, (), (), (), (),
                            ("no usable chunks",))
    if len(sessions) == 1:
        return SessionSplit(
            agent_id, seed, ratio,
            tuple(sorted(chunks, key=lambda c: str(c.get("chunk_id")))),
            (), tuple(sessions), (),
            ("only one session: held-out set is empty",))

    held_count = max(1, int(round(len(sessions) * float(ratio))))
    held_count = min(held_count, len(sessions) - 1)
    ranked = sorted(
        sessions,
        key=lambda key: hashlib.sha256(
            f"{int(seed)}:{key}".encode("utf-8")).hexdigest())
    held_sessions = set(ranked[:held_count])
    train_sessions = [key for key in sessions if key not in held_sessions]

    train: List[Mapping[str, Any]] = []
    held: List[Mapping[str, Any]] = []
    for session in sessions:
        destination = held if session in held_sessions else train
        destination.extend(sorted(
            groups[session], key=lambda c: str(c.get("chunk_id") or "")))

    split = SessionSplit(
        agent_id=agent_id,
        seed=int(seed),
        ratio=float(ratio),
        train_chunks=tuple(train),
        held_out_chunks=tuple(held),
        train_sessions=tuple(sorted(train_sessions)),
        held_out_sessions=tuple(sorted(held_sessions)),
        warnings=tuple(warnings),
    )
    if check_leakage:
        try:
            assert_no_leakage(split)
        except LeakageError:
            if not drop_leaky_heldout:
                raise
            split = drop_leaky_heldout_chunks(split)
            assert_no_leakage(split)
    return split


def assert_no_leakage(
    split: SessionSplit,
    *,
    max_shingle_overlap: float = 0.01,
    max_chunk_containment: float = 0.25,
) -> None:
    """Fail closed when a held-out chunk's session or text leaks into train.

    Chunk ids and sessions must be strictly disjoint.  An 8-word shingle
    overlap is allowed at the corpus level up to 1% and per held-out chunk
    up to 25%: parliamentary rhetoric repeats slogans and procedural phrases
    ("the speaking time bell...") across sessions.  A duplicated or nearly
    duplicated speech exceeds those bounds and is rejected.  These are
    containment checks, not a similarity score: a held-out chunk may not be
    mostly covered by train text.
    """
    train_ids = {str(c.get("chunk_id")) for c in split.train_chunks}
    held_ids = {str(c.get("chunk_id")) for c in split.held_out_chunks}
    overlap_ids = train_ids & held_ids
    if overlap_ids:
        raise LeakageError(
            f"{split.agent_id}: {len(overlap_ids)} chunk id(s) in both "
            f"splits; first: {sorted(overlap_ids)[0]}")

    train_sessions = {session_key(c) for c in split.train_chunks}
    held_sessions = {session_key(c) for c in split.held_out_chunks}
    overlap_sessions = train_sessions & held_sessions
    if overlap_sessions:
        raise LeakageError(
            f"{split.agent_id}: session(s) in both splits: "
            + ", ".join(sorted(overlap_sessions)[:3]))

    train_shingles: set[tuple[str, ...]] = set()
    for chunk in split.train_chunks:
        train_shingles |= _shingles(str(chunk.get("text") or ""))
    held_shingles: set[tuple[str, ...]] = set()
    worst_chunk = ("", 0.0, 0)
    for chunk in split.held_out_chunks:
        own = _shingles(str(chunk.get("text") or ""))
        if not own:
            continue
        held_shingles |= own
        overlap = own & train_shingles
        containment = len(overlap) / len(own)
        if containment > worst_chunk[1]:
            worst_chunk = (str(chunk.get("chunk_id") or ""), containment,
                           len(overlap))
        if containment > max_chunk_containment:
            raise LeakageError(
                f"{split.agent_id}: held-out chunk {chunk.get('chunk_id')} "
                f"is {containment:.1%} covered by train shingles "
                f"(limit {max_chunk_containment:.0%})")
    if not held_shingles:
        return
    overlap = train_shingles & held_shingles
    ratio = len(overlap) / len(held_shingles)
    if ratio > max_shingle_overlap:
        example = " ".join(sorted(overlap)[0]) if overlap else ""
        raise LeakageError(
            f"{split.agent_id}: {len(overlap)} {SHINGLE_SIZE}-word "
            f"shingle(s) overlap ({ratio:.2%} of held-out, limit "
            f"{max_shingle_overlap:.0%}); worst chunk {worst_chunk[0]!r} "
            f"containment {worst_chunk[1]:.1%}; first: {example!r}")


def drop_leaky_heldout_chunks(
    split: SessionSplit,
    *,
    max_chunk_containment: float = 0.25,
    max_shingle_overlap: float = 0.01,
) -> SessionSplit:
    """Drop held-out chunks that are near-duplicates of train text.

    The 25% per-chunk and 1% corpus-wide shingle limits are leakage checks.
    A real corpus can contain a speech repeated almost verbatim across
    sessions; failing the whole persona hides every usable held-out chunk.
    This calibration repeatedly removes the worst remaining held-out chunk
    until both limits pass, records the removals in ``warnings``, and leaves
    the train set and session disjointness intact.
    """
    train_shingles: set[tuple[str, ...]] = set()
    for chunk in split.train_chunks:
        train_shingles |= _shingles(str(chunk.get("text") or ""))
    kept: List[Mapping[str, Any]] = list(split.held_out_chunks)
    dropped: List[tuple[str, float]] = []
    while kept:
        shingles_by_chunk: List[tuple[float, Mapping[str, Any], set]] = []
        held_union: set[tuple[str, ...]] = set()
        for chunk in kept:
            own = _shingles(str(chunk.get("text") or ""))
            held_union |= own
            containment = (len(own & train_shingles) / len(own)
                           if own else 0.0)
            shingles_by_chunk.append((containment, chunk, own))
        corpus_ratio = (len(held_union & train_shingles) / len(held_union)
                        if held_union else 0.0)
        per_chunk_ok = all(
            containment <= max_chunk_containment
            for containment, _, _ in shingles_by_chunk)
        if per_chunk_ok and corpus_ratio <= max_shingle_overlap:
            break
        worst_containment, worst_chunk, worst_own = max(
            shingles_by_chunk,
            key=lambda item: (item[0], len(item[2] & train_shingles)))
        dropped.append((str(worst_chunk.get("chunk_id") or ""),
                        worst_containment))
        kept = [chunk for chunk in kept if chunk is not worst_chunk]
    warnings = list(split.warnings)
    if dropped:
        sample = ", ".join(f"{cid} ({value:.0%})"
                           for cid, value in dropped[:3])
        warnings.append(
            f"dropped {len(dropped)} near-duplicate held-out chunk(s) "
            f"(per-chunk {max_chunk_containment:.0%}, corpus "
            f"{max_shingle_overlap:.0%}): {sample}")
    held_sessions = tuple(sorted({
        session_key(chunk) for chunk in kept
        if str(chunk.get("text") or "").strip()}))
    return SessionSplit(
        agent_id=split.agent_id, seed=split.seed, ratio=split.ratio,
        train_chunks=split.train_chunks, held_out_chunks=tuple(kept),
        train_sessions=split.train_sessions,
        held_out_sessions=held_sessions,
        warnings=tuple(warnings))


# ---------------------------------------------------------------------------
# Source loading and anchor extraction
# ---------------------------------------------------------------------------

def load_rag_chunks(agent_id: str,
                    rag_root: Path = DEFAULT_RAG_ROOT, *,
                    cutoff_date: str = "") -> List[Dict[str, Any]]:
    """Load one persona's RAG payload, optionally before an exclusive date.

    ``cutoff_date`` is strict and exclusive: when it is set, only chunks
    whose ``session_date`` is a real date strictly before it are returned.
    Undated chunks are dropped too, so a temporal experiment cannot leak a
    record whose date is unknown.
    """
    path = Path(rag_root) / f"{agent_id}.json"
    if not path.is_file():
        raise FileNotFoundError(f"no RAG payload for {agent_id}: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"RAG payload for {agent_id} is not a list")
    cutoff = str(cutoff_date or "").strip()
    chunks = []
    for chunk in data:
        if not isinstance(chunk, dict) or not str(chunk.get("text") or "").strip():
            continue
        if _metadata(chunk).get("is_presiding") is True:
            continue
        if cutoff:
            date = sitting_date(chunk)
            if not date or date >= cutoff:
                continue
        chunks.append(chunk)
    return chunks


def _fallback_name(note_path: Path) -> str:
    stem = note_path.parent.name if note_path.name == "agent.md" else note_path.stem
    stem = re.sub(r"^\d+[_\-\s]+", "", stem)
    stem = re.sub(r"[_\-\s]+agent$", "", stem, flags=re.IGNORECASE)
    return stem.replace("_", " ").replace("-", " ").title()


def _first_sentence(text: str) -> str:
    parts = _SENTENCE_END.split(text.strip(), maxsplit=1)
    return parts[0].strip() if parts else ""


def _clip_words(text: str, limit: int) -> str:
    words = text.split()
    if len(words) <= limit:
        return text.strip(" ,;:.")
    window = " ".join(words[:limit])
    # Prefer a clause boundary near the limit over a dangling "or/and".
    for separator in (", ", "; "):
        index = window.rfind(separator)
        if index >= int(len(window) * 0.55):
            return window[:index].rstrip(" ,;:.")
    return window.rstrip(" ,;:.")


def _clean_dossier_bullet(text: str) -> str:
    text = re.sub(r"\s*\[grpar-[^\]]+\]", "", text)
    text = re.sub(
        r"\s*\((?:sample speech|no chunk id|not in the corpus|"
        r"recorded in the corpus|in the sample speeches)[^)]*\)",
        "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*\((?:sample speech|no chunk id)[^)]*$", "",
                  text, flags=re.IGNORECASE)
    text = re.split(r";\s*(?:treat this as|the pack|so treat|no chunk)",
                    text, maxsplit=1)[0]
    text = strip_greek(text)
    # Greek-quote parentheticals leave empty quote/punctuation shells.
    text = re.sub(r'\(\s*[,;:"\'“”«»\s]*\)', "", text)
    text = text.replace('"', "").replace("«", "").replace("»", "")
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    return re.sub(r"\s{2,}", " ", text).strip(" ,;:.")


def _dossier_sections(body: str) -> Dict[str, List[str]]:
    headers = ("IDENTITY AND EVIDENCE", "RHETORICAL PROFILE",
               "RECURRING POSITIONS", "DELIBERATIVE METHOD", "STYLE RULES")
    sections: Dict[str, List[str]] = {header: [] for header in headers}
    current: Optional[str] = None
    for line in body.splitlines():
        if line.lstrip().startswith("#"):
            heading = re.sub(r"^#{1,6}\s*", "", line.strip()).strip()
            current = heading if heading in sections else None
            continue
        stripped = line.strip()
        if current and stripped:
            sections[current].append(
                stripped[2:].strip() if stripped.startswith("- ") else stripped)
    return sections


_PLAIN_HEADINGS = (
    "PUBLIC RECORD", "THEORETICAL ANCHOR", "CORE POSITION", "REPERTOIRE",
    "IDENTITY AND EVIDENCE", "RHETORICAL PROFILE", "RECURRING POSITIONS",
    "DELIBERATIVE METHOD", "STYLE RULES",
)


def _plain_sections(body: str) -> Dict[str, List[str]]:
    """Curated notes use uppercase headings without Markdown hashes."""
    sections: Dict[str, List[str]] = {header: [] for header in _PLAIN_HEADINGS}
    current: Optional[str] = None
    for line in body.splitlines():
        stripped = line.strip()
        if stripped in sections:
            current = stripped
            continue
        if current and stripped:
            sections[current].append(stripped)
    return sections


def _bad_anchor(anchor: str) -> bool:
    low = (anchor or "").lower()
    return (not anchor.strip() or anchor.lstrip().startswith("#")
            or "simulated research persona" in low)


def _two_sentence_anchor(text: str, *, max_words: int = 60) -> str:
    sentences = [part.strip() for part in _SENTENCE_END.split(text)
                 if part.strip()]
    anchor = " ".join(sentences[:2])
    anchor = _clip_words(anchor, max_words)
    return anchor if anchor.endswith((".", "!", "?", "…")) else anchor + "."


def extract_persona_anchor(dossier: str, existing: str = "",
                           display_name: str = "") -> str:
    """Distil role/lens plus signature move from the archived dossier.

    The static prompt body clips its positions with ellipses; using it for
    an anchor produced broken sentences.  The archive keeps the full bullets,
    so the anchor reads as a deliberate two-sentence summary instead.
    """
    if existing.strip() and not _bad_anchor(existing):
        return _two_sentence_anchor(strip_greek(existing))
    sections = _dossier_sections(dossier)
    identity = sections["IDENTITY AND EVIDENCE"]
    positions = sections["RECURRING POSITIONS"]
    method = sections["DELIBERATIVE METHOD"]

    role = ""
    for bullet in identity:
        low = bullet.lower()
        if low.startswith(("offices", "party affiliation", "coverage",
                           "display name", "the pack")):
            continue
        if any(marker in low for marker in (
                "self-description", "describes himself", "describes herself")):
            role = _clean_dossier_bullet(bullet)
            role = re.sub(
                r"^Self-description present in the samples:\s*", "", role,
                flags=re.IGNORECASE)
            if role:
                role = "Role and lens: " + _clip_words(_first_sentence(role), 32)
                break

    if not role:
        for bullet in positions:
            low = bullet.lower()
            if low.startswith(("the pack does not", "caveat:",
                               "the evidence pack did not",
                               "no position", "recurring agenda topics")):
                continue
            cleaned = _clean_dossier_bullet(bullet)
            if cleaned:
                role = "Core lens: " + _clip_words(_first_sentence(cleaned), 36)
                break

    move = ""
    for bullet in method:
        cleaned = _clean_dossier_bullet(bullet)
        if cleaned:
            move = "Signature move: " + _clip_words(_first_sentence(cleaned), 36)
            break

    if not role or not move:
        plain = _plain_sections(dossier)
        if not role:
            for line in plain.get("THEORETICAL ANCHOR", []):
                cleaned = _clean_dossier_bullet(line)
                if cleaned:
                    role = "Core lens: " + _clip_words(
                        _first_sentence(cleaned), 32)
                    break
        if not role:
            for line in plain.get("CORE POSITION", []):
                cleaned = _clean_dossier_bullet(line)
                if cleaned:
                    role = "Core lens: " + _clip_words(
                        _first_sentence(cleaned), 32)
                    break
        if not move:
            for line in plain.get("REPERTOIRE", []):
                cleaned = _clean_dossier_bullet(line)
                if cleaned:
                    move = "Signature move: " + _clip_words(
                        _first_sentence(cleaned), 36)
                    break
    if not role:
        who = display_name.strip() or "This speaker"
        role = (
            f"Role and lens: {who}, a member of the Hellenic Parliament "
            "whose positions are grounded in the retrieved parliamentary "
            "record")
    if not move:
        move = (
            "Signature move: argues from the retrieved parliamentary record "
            "and names the concrete institution or procedure at issue")
    parts = [part for part in (role, move) if part]
    return " ".join(part.rstrip(".") + "." for part in parts)


def _archive_text(raw: str) -> str:
    match = re.search(
        r"<details>\s*<summary>\s*Empirical Dossier \(Archived\)\s*"
        r"</summary>\s*(.*?)\s*</details>", raw, flags=re.DOTALL)
    return match.group(1).strip() if match else ""


def load_note(note_path: Path) -> Dict[str, Any]:
    post = frontmatter.load(note_path)
    metadata = dict(post.metadata or {})
    body = strip_archived_dossier(post.content).strip()
    dossier = _archive_text(post.content) or body
    match = re.search(r"You are \*\*([^*]+)\*\*", body)
    display_name = str(metadata.get("display_name") or "").strip()
    if not display_name and match:
        display_name = match.group(1).strip()
    if not display_name:
        title = str(metadata.get("title") or "").strip()
        if title and strip_greek(title) == title:
            display_name = title
    if not display_name:
        display_name = _fallback_name(note_path)
    display_name = strip_greek(display_name) or _fallback_name(note_path)
    anchor = extract_persona_anchor(
        dossier, str(metadata.get("persona_anchor") or ""),
        display_name=display_name)
    return {
        "metadata": metadata,
        "body": body,
        "display_name": display_name,
        "persona_anchor": anchor,
    }


# ---------------------------------------------------------------------------
# Deterministic stylometry
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class StyleMetrics:
    agent_id: str
    word_count: int
    sentence_count: int
    mean_sentence_words: float
    question_rate: float
    exclamation_rate: float
    citation_density: float
    axiom_density: float
    anecdote_density: float
    subordination_density: float
    emotional_density: float
    concession_density: float
    confrontation_density: float
    conditional_density: float
    raw: Dict[str, float] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "word_count": self.word_count,
            "sentence_count": self.sentence_count,
            "mean_sentence_words": self.mean_sentence_words,
            "question_rate": self.question_rate,
            "exclamation_rate": self.exclamation_rate,
            "citation_density": self.citation_density,
            "axiom_density": self.axiom_density,
            "anecdote_density": self.anecdote_density,
            "subordination_density": self.subordination_density,
            "emotional_density": self.emotional_density,
            "concession_density": self.concession_density,
            "confrontation_density": self.confrontation_density,
            "conditional_density": self.conditional_density,
            "raw": dict(self.raw),
        }

    @classmethod
    def from_dict(cls, agent_id: str,
                  data: Mapping[str, Any]) -> "StyleMetrics":
        return cls(
            agent_id=agent_id,
            word_count=int(data.get("word_count") or 0),
            sentence_count=int(data.get("sentence_count") or 0),
            mean_sentence_words=float(data.get("mean_sentence_words") or 0.0),
            question_rate=float(data.get("question_rate") or 0.0),
            exclamation_rate=float(data.get("exclamation_rate") or 0.0),
            citation_density=float(data.get("citation_density") or 0.0),
            axiom_density=float(data.get("axiom_density") or 0.0),
            anecdote_density=float(data.get("anecdote_density") or 0.0),
            subordination_density=float(data.get("subordination_density") or 0.0),
            emotional_density=float(data.get("emotional_density") or 0.0),
            concession_density=float(data.get("concession_density") or 0.0),
            confrontation_density=float(
                data.get("confrontation_density") or 0.0),
            conditional_density=float(data.get("conditional_density") or 0.0),
            raw={str(k): float(v)
                 for k, v in (data.get("raw") or {}).items()},
        )


def _compile_lexicon(terms: Iterable[str]) -> re.Pattern[str]:
    """One alternation per lexicon; stems match inflected word beginnings."""
    normalised = sorted({_normalise(term) for term in terms if term.strip()},
                        key=len, reverse=True)
    body = "|".join(re.escape(term) for term in normalised)
    return re.compile(rf"(?<![a-zα-ω0-9])(?:{body})")


_LEXICON_PATTERNS: Dict[str, re.Pattern[str]] = {
    name: _compile_lexicon(terms) for name, terms in _LEXICONS.items()
}


def _lexicon_count(name: str, normalised_text: str) -> int:
    return len(_LEXICON_PATTERNS[name].findall(normalised_text))


def compute_style_metrics(agent_id: str,
                          chunks: Sequence[Mapping[str, Any]]) -> StyleMetrics:
    """Compute train-only markers; never call this on held-out chunks."""
    texts = []
    for chunk in chunks:
        if _metadata(chunk).get("is_presiding") is True:
            continue
        text = str(chunk.get("text") or "").strip()
        if text:
            texts.append(text)
    text = "\n".join(texts)
    normalised_text = _normalise(text)
    sentences = [part for part in _SENTENCE_SPLIT.split(text) if part.strip()]
    words = len(normalised_text.split())
    sentence_count = len(sentences)
    mean_sentence_words = words / max(1, sentence_count)
    question_count = text.count("?") + text.count(";")
    exclamation_count = text.count("!")
    question_rate = question_count / max(1, sentence_count)
    exclamation_rate = exclamation_count / max(1, sentence_count)

    def density(count: int) -> float:
        return 1000.0 * count / max(1, words)

    citation_count = (
        len(re.findall(r"\d+(?:[.,]\d+)?%?", text))
        + len(re.findall(r"€", text))
        + _lexicon_count("citation", normalised_text))
    citation_density = density(citation_count)
    axiom_density = density(_lexicon_count("axiom", normalised_text))
    anecdote_density = density(_lexicon_count("anecdote", normalised_text))
    subordination_density = (
        _lexicon_count("subordination", normalised_text) /
        max(1, sentence_count))
    emotional_density = density(_lexicon_count("emotional", normalised_text))
    concession_density = density(_lexicon_count("concession", normalised_text))
    confrontation_density = density(
        _lexicon_count("confrontation", normalised_text))
    conditional_density = density(
        _lexicon_count("conditional", normalised_text))

    raw = {
        "combative_register": (
            confrontation_density + 2.0 * question_rate
            + 2.0 * exclamation_rate - concession_density),
        "epistemic_grounding": citation_density - axiom_density,
        "figurative_concreteness": anecdote_density,
        "formality_syntax": mean_sentence_words + 10.0 * subordination_density,
        "emotional_temperature": emotional_density + 2.0 * exclamation_rate,
        "deliberative_openness": (
            concession_density + conditional_density - confrontation_density),
    }
    return StyleMetrics(
        agent_id=agent_id,
        word_count=words,
        sentence_count=sentence_count,
        mean_sentence_words=mean_sentence_words,
        question_rate=question_rate,
        exclamation_rate=exclamation_rate,
        citation_density=citation_density,
        axiom_density=axiom_density,
        anecdote_density=anecdote_density,
        subordination_density=subordination_density,
        emotional_density=emotional_density,
        concession_density=concession_density,
        confrontation_density=confrontation_density,
        conditional_density=conditional_density,
        raw=raw,
    )


# ---------------------------------------------------------------------------
# English stylometry (stanza, with a zero-dependency regex fallback)
# ---------------------------------------------------------------------------
#
# The deliberation runtime and the fidelity benchmark both work in English;
# the archive and its translations do not share a tokenizer or a tagger with
# the deterministic Greek stylometer above.  stanza's English pipeline gives
# lemma-level diversity and dependency syntax; when the package or its model
# pack is absent the validation still runs, on lowercased-token diversity and
# a regex subordinator rate, and reports which engine produced the numbers.

ENGLISH_STANZA_PROCESSORS = "tokenize,pos,lemma,depparse"

_CONTENT_POS = frozenset({"NOUN", "VERB", "ADJ", "ADV"})
_SUBORDINATE_RELATIONS = frozenset({"mark", "acl", "advcl", "ccomp"})

#: Fallback only.  A real tagger is what makes "subordination" syntactic;
#: this approximates the same construct with the connectives English uses.
_EN_SUBORDINATOR_RE = re.compile(
    r"\b(?:that|which|who|whom|whose|while|whilst|although|though|because|"
    r"if|unless|since|when|whenever|whereas|whether|after|before|until)\b",
    flags=re.IGNORECASE,
)

_STANZA_LOCK = threading.RLock()
_STANZA_PROCESS_LOCK = threading.RLock()
_STANZA_PIPELINE: Any = None
_STANZA_UNAVAILABLE = False

_FALSY = frozenset({"0", "false", "no", "off"})


@dataclass(frozen=True)
class EnglishStyleMetrics:
    """English lexical and syntactic markers for one text.

    ``engine`` is ``"stanza"`` when the English pipeline produced the
    numbers and ``"regex"`` for the fallback.  Fields a fallback cannot
    observe (dependency depth and POS ratios) are ``None`` rather than a
    fabricated value, so report code can skip that comparison explicitly.
    """

    word_count: int
    sentence_count: int
    lemma_ttr: float
    lemma_mtld: float
    mean_dependency_depth: Optional[float]
    subordination_rate: Optional[float]
    content_word_ratio: Optional[float]
    noun_ratio: Optional[float]
    verb_ratio: Optional[float]
    adjective_ratio: Optional[float]
    adverb_ratio: Optional[float]
    engine: str = "regex"

    def as_dict(self) -> Dict[str, Any]:
        return {
            "word_count": self.word_count,
            "sentence_count": self.sentence_count,
            "lemma_ttr": self.lemma_ttr,
            "lemma_mtld": self.lemma_mtld,
            "mean_dependency_depth": self.mean_dependency_depth,
            "subordination_rate": self.subordination_rate,
            "content_word_ratio": self.content_word_ratio,
            "noun_ratio": self.noun_ratio,
            "verb_ratio": self.verb_ratio,
            "adjective_ratio": self.adjective_ratio,
            "adverb_ratio": self.adverb_ratio,
            "engine": self.engine,
        }


def _stanza_enabled() -> bool:
    """Read ``TALOS_STANZA_ENABLED`` (default true) at call time."""
    raw = os.environ.get("TALOS_STANZA_ENABLED")
    if raw is None or not raw.strip():
        return True
    return raw.strip().lower() not in _FALSY


def _load_stanza_pipeline() -> Any:
    """Load the English pipeline; a seam tests replace with a fake."""
    import stanza

    return stanza.Pipeline(
        "en",
        processors=ENGLISH_STANZA_PROCESSORS,
        use_gpu=False,
        verbose=False,
    )


def _get_stanza_pipeline() -> Any:
    """Return the process-wide English pipeline, or ``None`` if unavailable.

    A missing package or model pack is remembered after the first failure:
    a validation run must not pay a download timeout once per item, and the
    regex fallback keeps producing usable numbers.
    """
    global _STANZA_PIPELINE, _STANZA_UNAVAILABLE
    with _STANZA_LOCK:
        if _STANZA_PIPELINE is not None:
            return _STANZA_PIPELINE
        if _STANZA_UNAVAILABLE:
            return None
        try:
            _STANZA_PIPELINE = _load_stanza_pipeline()
        except Exception as exc:  # noqa: BLE001 — optional dependency
            _STANZA_UNAVAILABLE = True
            logger.info("stanza English pipeline unavailable (%s); using "
                        "deterministic regex stylometry", exc)
            return None
        return _STANZA_PIPELINE


def reset_stanza_pipeline() -> None:
    """Forget the cached pipeline and any remembered failure (tests)."""
    global _STANZA_PIPELINE, _STANZA_UNAVAILABLE
    with _STANZA_LOCK:
        _STANZA_PIPELINE = None
        _STANZA_UNAVAILABLE = False


def _type_token_ratio(tokens: Sequence[str]) -> float:
    return len(set(tokens)) / len(tokens) if tokens else 0.0


def _mtld(tokens: Sequence[str], threshold: float = 0.72) -> float:
    """Measure of Textual Lexical Diversity (McCarthy 2005).

    TTR falls as a text grows, so it cannot compare texts of different
    lengths.  MTLD counts how many tokens each factor takes to drive TTR
    below ``threshold`` and averages a forward and a backward pass; the
    partial final factor is weighted by how far it travelled.
    """
    if not tokens:
        return 0.0
    if not 0.0 < threshold < 1.0:
        raise ValueError("threshold must be between 0 and 1")

    def factors(sequence: Sequence[str]) -> float:
        total = 0.0
        types: set[str] = set()
        count = 0
        for token in sequence:
            count += 1
            types.add(token)
            if len(types) / count <= threshold:
                total += 1.0
                types.clear()
                count = 0
        if count:
            ttr = len(types) / count
            total += (1.0 - ttr) / (1.0 - threshold)
        return total

    average = (factors(tokens) + factors(list(reversed(tokens)))) / 2.0
    if average <= 0.0:
        return float(len(tokens))
    return float(len(tokens)) / average


def _dependency_depths(words: Sequence[Any]) -> List[int]:
    """Distance from each token to its sentence root.

    stanza heads are 1-based indices into ``sentence.words`` and ``0`` marks
    the root.  A malformed cycle stops at the last valid node rather than
    looping.
    """
    depths: List[int] = []
    for index in range(len(words)):
        depth = 0
        current = index
        seen = {index}
        while True:
            head = int(getattr(words[current], "head", 0) or 0)
            if head <= 0 or head > len(words):
                break
            parent = head - 1
            if parent in seen:
                break
            seen.add(parent)
            current = parent
            depth += 1
        depths.append(depth)
    return depths


def _pos_ratio(counts: Mapping[str, int], total: int,
               wanted: Iterable[str]) -> Optional[float]:
    if total <= 0:
        return None
    return sum(counts.get(tag, 0) for tag in wanted) / total


def _stanza_english_metrics(text: str,
                            pipeline: Any) -> EnglishStyleMetrics:
    doc = pipeline(text)
    lemmas: List[str] = []
    depths: List[int] = []
    pos_counts: Counter[str] = Counter()
    subordinate = 0
    sentences = list(getattr(doc, "sentences", []) or [])
    for sentence in sentences:
        words = list(getattr(sentence, "words", []) or [])
        for word, depth in zip(words, _dependency_depths(words)):
            tag = str(getattr(word, "upos", "") or "").strip().upper()
            if tag == "PUNCT":
                continue
            lemma = str(getattr(word, "lemma", "")
                        or getattr(word, "text", "") or "").strip().casefold()
            if not lemma:
                continue
            lemmas.append(lemma)
            depths.append(depth)
            pos_counts[tag] += 1
            relation = str(getattr(word, "deprel", "") or "").split(":", 1)[0]
            if relation in _SUBORDINATE_RELATIONS:
                subordinate += 1

    word_count = len(lemmas)
    sentence_count = len(sentences)
    return EnglishStyleMetrics(
        word_count=word_count,
        sentence_count=sentence_count,
        lemma_ttr=_type_token_ratio(lemmas),
        lemma_mtld=_mtld(lemmas),
        mean_dependency_depth=(
            sum(depths) / word_count if word_count else None),
        subordination_rate=(
            subordinate / sentence_count if sentence_count else None),
        content_word_ratio=_pos_ratio(pos_counts, word_count, _CONTENT_POS),
        noun_ratio=_pos_ratio(pos_counts, word_count, {"NOUN"}),
        verb_ratio=_pos_ratio(pos_counts, word_count, {"VERB"}),
        adjective_ratio=_pos_ratio(pos_counts, word_count, {"ADJ"}),
        adverb_ratio=_pos_ratio(pos_counts, word_count, {"ADV"}),
        engine="stanza",
    )


def _regex_english_metrics(text: str) -> EnglishStyleMetrics:
    """Zero-dependency fallback: word-form diversity and subordinator rate."""
    sentences = [part for part in _SENTENCE_SPLIT.split(text) if part.strip()]
    tokens = [word.casefold() for word in _WORD_RE.findall(text)]
    word_count = len(tokens)
    sentence_count = len(sentences)
    subordinators = len(_EN_SUBORDINATOR_RE.findall(text))
    return EnglishStyleMetrics(
        word_count=word_count,
        sentence_count=sentence_count,
        lemma_ttr=_type_token_ratio(tokens),
        lemma_mtld=_mtld(tokens),
        mean_dependency_depth=None,
        subordination_rate=(
            subordinators / sentence_count if sentence_count else None),
        content_word_ratio=None,
        noun_ratio=None,
        verb_ratio=None,
        adjective_ratio=None,
        adverb_ratio=None,
        engine="regex",
    )


def compute_english_style_metrics(
    text: str, *, use_stanza: Optional[bool] = None,
) -> EnglishStyleMetrics:
    """Compute English lemma/POS/syntax markers for one text.

    ``use_stanza=None`` follows ``TALOS_STANZA_ENABLED`` (default true).
    Validation and tests can force either branch.  Any pipeline failure
    degrades to the deterministic fallback instead of aborting a run.
    """
    text = str(text or "")
    if use_stanza is None:
        use_stanza = _stanza_enabled()
    if use_stanza and text.strip():
        pipeline = _get_stanza_pipeline()
        if pipeline is not None:
            try:
                with _STANZA_PROCESS_LOCK:
                    return _stanza_english_metrics(text, pipeline)
            except Exception as exc:  # noqa: BLE001 — fallback is deliberate
                logger.warning("stanza English processing failed (%s); "
                               "using deterministic regex stylometry", exc)
    return _regex_english_metrics(text)


# ---------------------------------------------------------------------------
# Greek stylometry (stanza el, with the deterministic lexicon fallback)
# ---------------------------------------------------------------------------

GREEK_STANZA_PROCESSORS = "tokenize,pos,lemma,depparse"

_GREEK_STANZA_LOCK = threading.RLock()
_GREEK_STANZA_PROCESS_LOCK = threading.RLock()
_GREEK_STANZA_PIPELINE: Any = None
_GREEK_STANZA_UNAVAILABLE = False


def _load_greek_stanza_pipeline() -> Any:
    """Load the Greek pipeline; a seam tests replace with a fake."""
    import stanza

    return stanza.Pipeline(
        "el",
        processors=GREEK_STANZA_PROCESSORS,
        use_gpu=False,
        verbose=False,
    )


def _get_greek_stanza_pipeline() -> Any:
    """Return the process-wide Greek pipeline, or ``None`` if unavailable."""
    global _GREEK_STANZA_PIPELINE, _GREEK_STANZA_UNAVAILABLE
    with _GREEK_STANZA_LOCK:
        if _GREEK_STANZA_PIPELINE is not None:
            return _GREEK_STANZA_PIPELINE
        if _GREEK_STANZA_UNAVAILABLE:
            return None
        try:
            _GREEK_STANZA_PIPELINE = _load_greek_stanza_pipeline()
        except Exception as exc:  # noqa: BLE001 — optional dependency
            _GREEK_STANZA_UNAVAILABLE = True
            logger.info("stanza Greek pipeline unavailable (%s); using "
                        "deterministic regex stylometry", exc)
            return None
        return _GREEK_STANZA_PIPELINE


def reset_greek_stanza_pipeline() -> None:
    """Forget the cached Greek pipeline and any failure (tests)."""
    global _GREEK_STANZA_PIPELINE, _GREEK_STANZA_UNAVAILABLE
    with _GREEK_STANZA_LOCK:
        _GREEK_STANZA_PIPELINE = None
        _GREEK_STANZA_UNAVAILABLE = False


def _regex_greek_metrics(text: str) -> EnglishStyleMetrics:
    """Zero-dependency fallback: word-form diversity and subordinator rate."""
    sentences = [part for part in _SENTENCE_SPLIT.split(text)
                 if part.strip()]
    tokens = [word.casefold() for word in _WORD_RE.findall(text)]
    word_count = len(tokens)
    sentence_count = len(sentences)
    normalised = _normalise(text)
    subordinators = _lexicon_count("subordination", normalised)
    return EnglishStyleMetrics(
        word_count=word_count,
        sentence_count=sentence_count,
        lemma_ttr=_type_token_ratio(tokens),
        lemma_mtld=_mtld(tokens),
        mean_dependency_depth=None,
        subordination_rate=(
            subordinators / sentence_count if sentence_count else None),
        content_word_ratio=None,
        noun_ratio=None,
        verb_ratio=None,
        adjective_ratio=None,
        adverb_ratio=None,
        engine="regex-el",
    )


def compute_greek_style_metrics(
    text: str, *, use_stanza: Optional[bool] = None,
) -> EnglishStyleMetrics:
    """Compute Greek lemma/POS/syntax markers for one text.

    ``use_stanza=None`` follows ``TALOS_STANZA_ENABLED`` (default true).  The
    stanza Greek pipeline provides real lemmas, POS tags and dependency
    depth; without the model pack the deterministic Greek lexicon fallback
    still reports token diversity and a subordination rate, with ``None`` for
    features it cannot observe.
    """
    text = str(text or "")
    if use_stanza is None:
        use_stanza = _stanza_enabled()
    if use_stanza and text.strip():
        pipeline = _get_greek_stanza_pipeline()
        if pipeline is not None:
            try:
                with _GREEK_STANZA_PROCESS_LOCK:
                    metrics = _stanza_english_metrics(text, pipeline)
                return replace(metrics, engine="stanza-el")
            except Exception as exc:  # noqa: BLE001 — fallback is deliberate
                logger.warning("stanza Greek processing failed (%s); "
                               "using deterministic regex stylometry", exc)
    return _regex_greek_metrics(text)


AXES = (
    "combative_register",
    "epistemic_grounding",
    "figurative_concreteness",
    "formality_syntax",
    "emotional_temperature",
    "deliberative_openness",
)


def _percentile(sorted_values: Sequence[float], fraction: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    position = fraction * (len(sorted_values) - 1)
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return float(sorted_values[lower])
    weight = position - lower
    return (sorted_values[lower] * (1.0 - weight)
            + sorted_values[upper] * weight)


@dataclass(frozen=True)
class StyleCalibration:
    medians: Dict[str, float]
    thresholds: Dict[str, Tuple[float, float, float, float]]
    sample_size: int

    def as_dict(self) -> Dict[str, Any]:
        return {
            "medians": dict(self.medians),
            "thresholds": {key: list(value)
                           for key, value in self.thresholds.items()},
            "sample_size": self.sample_size,
        }


def calibrate_style(metrics_by_agent: Mapping[str, StyleMetrics],
                    *, shrink_words: int = 1000
                    ) -> StyleCalibration:
    """Cross-speaker quintile thresholds, with small-sample shrinkage."""
    if not metrics_by_agent:
        return StyleCalibration({}, {}, 0)
    medians = {
        axis: statistics.median(
            metrics.raw[axis] for metrics in metrics_by_agent.values())
        for axis in AXES
    }
    adjusted: Dict[str, Dict[str, float]] = {}
    for agent_id, metrics in metrics_by_agent.items():
        weight = min(1.0, metrics.word_count / max(1, shrink_words))
        adjusted[agent_id] = {
            axis: weight * metrics.raw[axis] + (1.0 - weight) * medians[axis]
            for axis in AXES
        }
    thresholds: Dict[str, Tuple[float, float, float, float]] = {}
    for axis in AXES:
        values = sorted(row[axis] for row in adjusted.values())
        thresholds[axis] = (
            _percentile(values, 0.20),
            _percentile(values, 0.40),
            _percentile(values, 0.60),
            _percentile(values, 0.80),
        )
    return StyleCalibration(medians, thresholds, len(adjusted))


def _score(raw: float, thresholds: Sequence[float]) -> int:
    q20, q40, q60, q80 = thresholds
    if raw <= q20:
        return 1
    if raw <= q40:
        return 2
    if raw <= q60:
        return 3
    if raw <= q80:
        return 4
    return 5


def score_style(metrics: StyleMetrics,
                calibration: StyleCalibration) -> StyleVector:
    """Map raw train metrics to the six 1-5 axes."""
    if not calibration.thresholds:
        return StyleVector(
            combative_register=3, epistemic_grounding=3,
            figurative_concreteness=3, formality_syntax=3,
            emotional_temperature=3, deliberative_openness=3)
    weight = min(1.0, metrics.word_count / 1000)
    values = {
        axis: (weight * metrics.raw[axis]
               + (1.0 - weight) * calibration.medians[axis])
        for axis in AXES
    }
    return StyleVector(**{
        axis: _score(values[axis], calibration.thresholds[axis])
        for axis in AXES
    })


# ---------------------------------------------------------------------------
# Optional LLM judge
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class JudgeResult:
    style_vector: Optional[StyleVector]
    persona_anchor: str
    model: str
    raw: str
    error: str = ""
    disagreements: Dict[str, int] = field(default_factory=dict)


JUDGE_SYSTEM = """You are a careful computational-social-science annotator.
Score the speaker on six 1-5 axes using the rubric. Return only JSON:
{"style_vector": {"combative_register": 1, "epistemic_grounding": 1,
"figurative_concreteness": 1, "formality_syntax": 1,
"emotional_temperature": 1, "deliberative_openness": 1},
"persona_anchor": "two English sentences", "rationale": "short"}
1 = the low end, 5 = the high end. Anchor must be English-only."""


def _judge_prompt(metrics: StyleMetrics, anchor: str,
                  sample_texts: Sequence[str]) -> str:
    sample = "\n\n---\n\n".join(text[:1200] for text in sample_texts[:3])
    return (
        "Rubric axes:\n"
        "combative_register: conciliatory/institutional (1) to "
        "polemical/confrontational (5).\n"
        "epistemic_grounding: ideological axioms (1) to strict "
        "legal/statistical evidence (5).\n"
        "figurative_concreteness: dry/abstract (1) to vivid "
        "metaphors/everyday scenes (5).\n"
        "formality_syntax: short spoken clauses (1) to elevated "
        "subordinated periods (5).\n"
        "emotional_temperature: clinical/detached (1) to "
        "passionate/urgent (5).\n"
        "deliberative_openness: dogmatic (1) to high plasticity (5).\n\n"
        f"Deterministic markers: {json.dumps(metrics.as_dict(), ensure_ascii=False)}\n"
        f"Existing anchor: {anchor}\n\n"
        f"Train excerpts:\n{sample}"
    )


def judge_profile(
    *,
    metrics: StyleMetrics,
    anchor: str,
    sample_texts: Sequence[str],
    user_id: str = "",
    requested_model: str = "default",
) -> JudgeResult:
    """Optional calibration layer; failures return an empty result."""
    try:
        from ...agent.persona_chat import resolve_chat_client

        client, model = resolve_chat_client(user_id, requested_model)
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": JUDGE_SYSTEM},
                {"role": "user",
                 "content": _judge_prompt(metrics, anchor, sample_texts)},
            ],
            temperature=0.0,
            max_tokens=700,
            # 700 tokens hold the JSON judge verdict; no hidden reasoning.
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        raw = (response.choices[0].message.content or "").strip()
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw,
                         flags=re.IGNORECASE | re.DOTALL)
        payload = json.loads(cleaned)
        vector = StyleVector.model_validate(payload.get("style_vector") or {})
        judge_anchor = strip_greek(str(payload.get("persona_anchor") or ""))
        return JudgeResult(vector, judge_anchor, model, raw)
    except Exception as exc:  # noqa: BLE001 — judge is optional
        return JudgeResult(None, "", "", "", error=str(exc))


# ---------------------------------------------------------------------------
# Mining result and persistence
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class MinedProfile:
    agent_id: str
    display_name: str
    persona_anchor: str
    style_vector: StyleVector
    metrics: StyleMetrics
    split: SessionSplit
    provenance: Dict[str, Any] = field(default_factory=dict)
    judge: Optional[JudgeResult] = None

    def as_dict(self) -> Dict[str, Any]:
        return {
            "agent_id": self.agent_id,
            "display_name": self.display_name,
            "persona_anchor": self.persona_anchor,
            "style_vector": self.style_vector.as_dict(),
            "metrics": self.metrics.as_dict(),
            "split": self.split.as_dict(),
            "provenance": dict(self.provenance),
        }


def _judge_disagreements(deterministic: StyleVector,
                         judge: Optional[StyleVector]) -> Dict[str, int]:
    if judge is None:
        return {}
    return {
        axis: abs(getattr(judge, axis) - getattr(deterministic, axis))
        for axis in AXES
        if getattr(judge, axis) != getattr(deterministic, axis)
    }


def _pre_cutoff_anchor(agent_id: str, display_name: str) -> str:
    """A safe English anchor for a temporal experiment.

    The archived dossier is deliberately not read here: it was written from
    the full record and can contain post-cutoff positions.  The prompt
    distillation pass replaces this placeholder with evidence-grounded text.
    """
    if agent_id == "nikos_androulakis_agent":
        role = (
            f"Role and lens: {display_name}, a Greek MEP (S&D / PASOK-KINAL) "
            "whose positions are grounded in his pre-cutoff European "
            "Parliament record.")
    else:
        role = (
            f"Role and lens: {display_name}, a member of the Hellenic "
            "Parliament whose positions are grounded in the pre-cutoff "
            "parliamentary record.")
    return (role + " Signature move: argues from the retrieved pre-cutoff "
            "record and names the concrete institution or procedure at issue.")


def mine_profile(
    *,
    agent_id: str,
    note_path: Path,
    chunks: Sequence[Mapping[str, Any]],
    calibration: StyleCalibration,
    seed: int = DEFAULT_SEED,
    ratio: float = DEFAULT_RATIO,
    use_llm_judge: bool = False,
    drop_leaky_heldout: bool = False,
    pre_cutoff_anchor: bool = False,
    judge_fn: Optional[Callable[..., JudgeResult]] = None,
) -> MinedProfile:
    note = load_note(note_path)
    split = split_train_heldout(
        agent_id=agent_id, chunks=chunks, seed=seed, ratio=ratio,
        drop_leaky_heldout=drop_leaky_heldout)
    metrics = compute_style_metrics(agent_id, split.train_chunks)
    style_vector = score_style(metrics, calibration)
    anchor = (_pre_cutoff_anchor(agent_id, note["display_name"])
              if pre_cutoff_anchor else note["persona_anchor"])
    judge = None
    if use_llm_judge:
        runner = judge_fn or judge_profile
        judge = runner(
            metrics=metrics, anchor=anchor,
            sample_texts=[str(c.get("text") or "")
                          for c in split.train_chunks[:3]])
        if judge.style_vector is not None:
            # Deterministic stays authoritative; the judge only calibrates
            # one step and the disagreement is logged in provenance.
            calibrated = {}
            for axis in AXES:
                base = getattr(style_vector, axis)
                proposed = getattr(judge.style_vector, axis)
                delta = max(-1, min(1, proposed - base))
                calibrated[axis] = max(1, min(5, base + delta))
            style_vector = StyleVector(**calibrated)
    provenance = {
        "train_chunks": split.train_chunk_count,
        "held_out_chunks": split.held_out_chunk_count,
        "train_sessions": len(split.train_sessions),
        "held_out_sessions": len(split.held_out_sessions),
        "split_seed": int(seed),
        "split_ratio": float(ratio),
        "method": "deterministic+llm-judge" if use_llm_judge
                  else "deterministic",
        "rubric_version": RUBRIC_VERSION,
        "generated_at": _utc_now(),
        "word_count": metrics.word_count,
        "sentence_count": metrics.sentence_count,
        "metrics": metrics.as_dict(),
        "calibration": calibration.as_dict(),
        "judge": None if judge is None else {
            "model": judge.model,
            "error": judge.error,
            "style_vector": (judge.style_vector.as_dict()
                             if judge.style_vector else None),
            "disagreements": _judge_disagreements(
                score_style(metrics, calibration), judge.style_vector),
        },
        "warnings": list(split.warnings),
    }
    return MinedProfile(
        agent_id=agent_id,
        display_name=note["display_name"],
        persona_anchor=anchor,
        style_vector=style_vector,
        metrics=metrics,
        split=split,
        provenance=provenance,
        judge=judge,
    )


def update_note_metadata(note_path: Path, profile: MinedProfile) -> str:
    """Return the note text with mined metadata; the body is unchanged."""
    post = frontmatter.load(note_path)
    metadata = dict(post.metadata or {})
    metadata["display_name"] = profile.display_name
    metadata["persona_anchor"] = profile.persona_anchor
    metadata["style_vector"] = profile.style_vector.as_dict()
    metadata["mining_provenance"] = profile.provenance
    post.metadata = metadata
    return frontmatter.dumps(post) + "\n"


def write_profile(note_path: Path, profile: MinedProfile,
                  *, dry_run: bool = False) -> str:
    """Persist mined metadata atomically; never rewrite the body."""
    text = update_note_metadata(note_path, profile)
    if not dry_run:
        temporary = note_path.with_name(f".{note_path.name}.mining.tmp")
        temporary.write_text(text, encoding="utf-8")
        os.replace(temporary, note_path)
    return text


# ---------------------------------------------------------------------------
# Held-out records and manifests
# ---------------------------------------------------------------------------

def _merge_speech_texts(chunks: Sequence[Mapping[str, Any]]) -> str:
    """Join overlapping RAG chunks into one speech without duplicates."""
    ordered = sorted(
        chunks,
        key=lambda c: (
            int(_metadata(c).get("char_start") or 0),
            int(_metadata(c).get("chunk_index") or 0),
            str(c.get("chunk_id") or "")))
    merged = ""
    for chunk in ordered:
        text = str(chunk.get("text") or "").strip()
        if not text:
            continue
        if not merged:
            merged = text
            continue
        limit = min(len(merged), len(text), 400)
        for size in range(limit, 2, -1):
            if merged[-size:] == text[:size]:
                merged += text[size:]
                break
        else:
            merged += "\n\n" + text
    return merged


def held_out_records(split: SessionSplit) -> List[Dict[str, Any]]:
    """One validation record per held-out session, in deterministic order."""
    groups: Dict[str, List[Mapping[str, Any]]] = {}
    for chunk in split.held_out_chunks:
        groups.setdefault(session_key(chunk), []).append(chunk)
    records: List[Dict[str, Any]] = []
    for session in sorted(groups):
        chunks = sorted(
            groups[session],
            key=lambda c: (
                int(_metadata(c).get("char_start") or 0),
                int(_metadata(c).get("chunk_index") or 0),
                str(c.get("chunk_id") or "")))
        date = sitting_date(chunks[0]) if chunks else ""
        metadata = _metadata(chunks[0]) if chunks else {}
        title = str(
            metadata.get("session_title") or chunks[0].get("topic") or ""
        ).strip() if chunks else ""
        topic_prompt = (
            f"Parliamentary debate: {title}. State and defend your position "
            "on the policy issue under discussion." if title else
            "State and defend your position on the policy issue under "
            "discussion.")
        by_speech: Dict[str, List[Mapping[str, Any]]] = {}
        for chunk in chunks:
            by_speech.setdefault(speech_key(chunk), []).append(chunk)
        speech_texts = [
            _merge_speech_texts(by_speech[key])
            for key in sorted(by_speech)
        ]
        records.append({
            "agent_id": split.agent_id,
            "session_group": session,
            "sitting_date": date,
            "session_title": title,
            "topic_prompt": topic_prompt,
            "ground_truth_speech": "\n\n".join(
                text for text in speech_texts if text),
            "chunk_ids": [str(chunk.get("chunk_id")) for chunk in chunks],
            "speech_groups": sorted(by_speech),
        })
    return records


def write_validation_artifacts(
    *,
    records: Sequence[Mapping[str, Any]],
    out_dir: Path = DEFAULT_VALIDATION_DIR,
    manifest: Optional[Mapping[str, Any]] = None,
    dry_run: bool = False,
) -> Dict[str, Path]:
    out_dir = Path(out_dir)
    jsonl_path = out_dir / "held_out_speeches.jsonl"
    manifest_path = out_dir / "split_manifest.json"
    if dry_run:
        return {"jsonl": jsonl_path, "manifest": manifest_path}
    out_dir.mkdir(parents=True, exist_ok=True)
    temporary = jsonl_path.with_name(f".{jsonl_path.name}.tmp")
    temporary.write_text(
        "".join(json.dumps(dict(record), ensure_ascii=False) + "\n"
                for record in records),
        encoding="utf-8")
    os.replace(temporary, jsonl_path)
    payload = dict(manifest or {})
    payload.setdefault("records", len(records))
    temporary = manifest_path.with_name(f".{manifest_path.name}.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")
    os.replace(temporary, manifest_path)
    return {"jsonl": jsonl_path, "manifest": manifest_path}
