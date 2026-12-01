"""SQLite catalogue for the Greek parliamentary corpus.

The catalogue is deliberately separate from the persona-memory Qdrant
stores. It answers corpus-wide questions ("which speeches discuss sex and
immigration?") and keeps provenance, speaker identity, dates and the folded
Greek text in one queryable file.

Phase 1 is lexical: SQLite FTS5 over folded Greek text. The schema leaves
room for a dense index to be fused later, but the catalogue and the public
API do not depend on an embedding model.
"""

from __future__ import annotations

import json
import os
import sqlite3
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from ...paths import PROJECT_ROOT
from .concepts import Concept, fts_expression
from .text import fold_text

SCHEMA_VERSION = "corpus-search-v1"
DEFAULT_CORPUS_ROOT = PROJECT_ROOT / "data" / "parliament_corpus"
DEFAULT_INDEX_PATH = DEFAULT_CORPUS_ROOT / "search" / "catalog.sqlite"
DEFAULT_PARTY_PATH = DEFAULT_CORPUS_ROOT / "search" / "party_affiliations.json"


class SearchIndexError(ValueError):
    """The corpus search index is missing or unusable."""


def corpus_root() -> Path:
    return Path(os.environ.get("TALOS_CORPUS_ROOT", str(DEFAULT_CORPUS_ROOT)))


def index_path() -> Path:
    return Path(os.environ.get("TALOS_SEARCH_INDEX", str(DEFAULT_INDEX_PATH)))


def party_affiliations_path() -> Path:
    return Path(os.environ.get(
        "TALOS_PARTY_AFFILIATIONS", str(DEFAULT_PARTY_PATH)))


def load_party_table(path: Optional[Path] = None
                     ) -> Dict[str, List[Dict[str, Any]]]:
    """Load the generated author→party interval table, if present."""
    source = Path(path or party_affiliations_path())
    if not source.is_file():
        return {}
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    authors = payload.get("authors") if isinstance(payload, dict) else None
    if not isinstance(authors, dict):
        return {}
    table: Dict[str, List[Dict[str, Any]]] = {}
    for author_id, value in authors.items():
        if isinstance(value, dict):
            intervals = value.get("intervals") or []
        else:
            intervals = value
        if isinstance(intervals, list):
            table[str(author_id)] = [
                row for row in intervals if isinstance(row, dict)
            ]
    return table


def party_at(intervals: Sequence[Dict[str, Any]], date: str
             ) -> Optional[Dict[str, Any]]:
    """Best known party for one sitting date.

    Exact intervals win by source priority. A 2019-term MP whose final
    ParlaMint row is missing is carried through the end of that term, but
    never into the K' period, where the current composition is authoritative.
    """
    if not date or not intervals:
        return None
    priority = {"k_period": 3, "parlamint": 2, "greparl": 1}
    eligible = [row for row in intervals
                if str(row.get("from") or "") <= date
                <= str(row.get("to") or "")]
    if eligible:
        eligible.sort(key=lambda row: (
            priority.get(str(row.get("source") or ""), 0),
            str(row.get("from") or "")), reverse=True)
        return eligible[0]
    if "2019-07-07" <= date < "2023-07-03":
        prior = [
            row for row in intervals
            if str(row.get("to") or "") < date
            and str(row.get("to") or "") >= "2019-06-11"
        ]
        if prior:
            prior.sort(key=lambda row: (
                str(row.get("to") or ""), str(row.get("from") or ""),
                priority.get(str(row.get("source") or ""), 0)),
                reverse=True)
            return prior[0]
    return None


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _connect(path: Path, *, readonly: bool = True) -> sqlite3.Connection:
    path = Path(path)
    if readonly:
        if not path.is_file():
            raise SearchIndexError(
                f"search index not found at {path}; build it with "
                "scripts/build_parliament_search_index.py")
        uri = f"file:{path}?mode=ro"
        connection = sqlite3.connect(uri, uri=True, timeout=2.0)
    else:
        connection = sqlite3.connect(str(path), timeout=30.0)
    connection.row_factory = sqlite3.Row
    return connection


@dataclass(frozen=True)
class SearchFilters:
    date_from: str = ""
    date_to: str = ""
    year: Optional[int] = None
    speaker_id: str = ""
    session_id: str = ""
    party_id: str = ""
    chamber: str = ""
    include_presiding: bool = False


@dataclass
class SpeechHit:
    speech_id: str
    speaker: Dict[str, Any]
    session: Dict[str, Any]
    snippets: List[Dict[str, Any]]
    score: float
    coverage: List[str]
    source_url: str
    is_presiding: bool
    char_count: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "speech_id": self.speech_id,
            "speaker": self.speaker,
            "session": self.session,
            "snippets": self.snippets,
            "score": self.score,
            "coverage": self.coverage,
            "source_url": self.source_url,
            "is_presiding": self.is_presiding,
            "char_count": self.char_count,
        }


class CorpusCatalog:
    """Read-only query surface over one built catalogue."""

    def __init__(self, path: Optional[Path] = None,
                 corpus: Optional[Path] = None) -> None:
        self.path = Path(path or index_path())
        self.corpus_root = Path(corpus or corpus_root())
        self._connection: Optional[sqlite3.Connection] = None

    def __enter__(self) -> "CorpusCatalog":
        self._connection = _connect(self.path, readonly=True)
        meta = self.meta()
        if meta.get("schema_version") != SCHEMA_VERSION:
            self.close()
            raise SearchIndexError(
                f"search index schema {meta.get('schema_version')!r} is "
                f"not {SCHEMA_VERSION!r}; rebuild the index")
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def close(self) -> None:
        if self._connection is not None:
            self._connection.close()
            self._connection = None

    @property
    def connection(self) -> sqlite3.Connection:
        if self._connection is None:
            raise SearchIndexError("catalog connection is not open")
        return self._connection

    def meta(self) -> Dict[str, str]:
        connection = self._connection or _connect(self.path, readonly=True)
        close = self._connection is None
        try:
            try:
                rows = connection.execute("SELECT key, value FROM meta").fetchall()
            except sqlite3.Error:
                return {}
            return {str(row["key"]): str(row["value"]) for row in rows}
        finally:
            if close:
                connection.close()

    def status(self) -> Dict[str, Any]:
        try:
            connection = self._connection or _connect(self.path, readonly=True)
        except SearchIndexError as exc:
            return {"ready": False, "error": str(exc)}
        close = self._connection is None
        try:
            meta = {str(row["key"]): str(row["value"])
                    for row in connection.execute(
                        "SELECT key, value FROM meta").fetchall()}
            chunks = int(connection.execute(
                "SELECT count(*) FROM chunks").fetchone()[0])
            speeches = int(connection.execute(
                "SELECT count(DISTINCT speech_id) FROM chunks").fetchone()[0])
            party_chunks = int(meta.get("party_chunk_count", 0) or 0)
            party_speeches = int(meta.get("party_speech_count", 0) or 0)
            try:
                chamber_rows = connection.execute(
                    "SELECT COALESCE(chamber, 'Hellenic Parliament') AS chamber, "
                    "count(*) AS chunks, count(DISTINCT speech_id) AS speeches "
                    "FROM chunks GROUP BY chamber").fetchall()
            except sqlite3.Error:
                chamber_rows = []
            chambers = [
                {"id": row["chamber"], "label": row["chamber"],
                 "chunk_count": int(row["chunks"]),
                 "speech_count": int(row["speeches"])}
                for row in chamber_rows
            ]
            europarl = next(
                (row for row in chambers
                 if row["id"] == "European Parliament"), {})
            return {
                "ready": True,
                "schema_version": meta.get("schema_version"),
                "built_at": meta.get("built_at"),
                "chunk_count": chunks,
                "speech_count": speeches,
                "source": meta.get("source"),
                "party_chunk_count": party_chunks,
                "party_speech_count": party_speeches,
                "europarl_row_count": europarl.get("chunk_count", 0),
                "europarl_chunk_count": europarl.get("chunk_count", 0),
                "europarl_speech_count": europarl.get("speech_count", 0),
                "chambers": chambers,
                "party_coverage": (
                    round(100.0 * party_chunks / chunks, 1)
                    if chunks else 0.0),
                "model": meta.get("model", "sqlite-fts5"),
                "coverage": meta.get("coverage", ""),
                "path": str(self.path),
            }
        except sqlite3.Error as exc:
            return {"ready": False, "error": f"unreadable index: {exc}"}
        finally:
            if close:
                connection.close()

    # ── filters and FTS queries ──────────────────────────────────────────

    @staticmethod
    def _filter_sql(filters: SearchFilters) -> Tuple[List[str], List[Any]]:
        clauses: List[str] = []
        params: List[Any] = []
        if filters.date_from:
            clauses.append("c.session_date >= ?")
            params.append(filters.date_from)
        if filters.date_to:
            clauses.append("c.session_date <= ?")
            params.append(filters.date_to)
        if filters.year:
            clauses.append("c.year = ?")
            params.append(int(filters.year))
        if filters.speaker_id:
            value = fold_text(filters.speaker_id).strip()
            clauses.append("(c.speaker_id = ? OR c.speaker_folded LIKE ?)")
            params.extend([filters.speaker_id.strip(), f"%{value}%"])
        if filters.session_id:
            clauses.append("c.session_id = ?")
            params.append(filters.session_id)
        if filters.party_id:
            clauses.append("c.party_id = ?")
            params.append(filters.party_id.strip())
        if filters.chamber:
            clauses.append(
                "COALESCE(c.chamber, 'Hellenic Parliament') = ?")
            params.append(filters.chamber.strip())
        if not filters.include_presiding:
            clauses.append("COALESCE(c.is_presiding, 0) = 0")
        clauses.append("c.segment_type = 'speech'")
        return clauses, params

    def search_concept(self, concept: Concept, filters: SearchFilters,
                       limit: int = 120) -> List[Dict[str, Any]]:
        expression = fts_expression(concept)
        if not expression:
            return []
        clauses, params = self._filter_sql(filters)
        where = (" AND " + " AND ".join(clauses)) if clauses else ""
        sql = (
            "SELECT c.chunk_id, c.speech_id, c.session_id, c.turn_index, "
            "c.chunk_index, c.text, c.text_folded, c.speaker_id, "
            "c.speaker_name, c.speaker_role, c.speaker_party, "
            "c.party_id, c.party_label, "
            "c.session_date, c.year, c.session_title, c.topic, c.source_url, "
            "c.char_start, c.char_end, c.is_presiding, c.segment_type, "
            "c.chamber, c.source, "
            "bm25(chunks_fts) AS rank "
            "FROM chunks_fts JOIN chunks c ON c.rowid = chunks_fts.rowid "
            "WHERE chunks_fts MATCH ?" + where + " "
            "ORDER BY rank ASC LIMIT ?")
        try:
            rows = self.connection.execute(
                sql, [f"text_folded : ({expression})", *params,
                      max(1, int(limit))]).fetchall()
        except sqlite3.Error as exc:
            raise SearchIndexError(f"search query failed: {exc}") from exc
        return [dict(row) for row in rows]

    def _prepare_restricted(self, speech_ids: Iterable[str]) -> int:
        """Fill a temporary speech-id table for a constrained FTS query."""
        ids = [(str(speech_id),) for speech_id in speech_ids
               if str(speech_id).strip()]
        self.connection.execute(
            "CREATE TEMP TABLE IF NOT EXISTS _restricted_speeches "
            "(speech_id TEXT PRIMARY KEY)")
        self.connection.execute("DELETE FROM _restricted_speeches")
        if ids:
            self.connection.executemany(
                "INSERT OR IGNORE INTO _restricted_speeches(speech_id) "
                "VALUES (?)", ids)
        return len(ids)

    def best_chunks_for(self, concept: Concept, filters: SearchFilters,
                        speech_ids: Iterable[str],
                        limit: int = 20000) -> List[Dict[str, Any]]:
        """One best FTS passage per speech, restricted to a speech-id set.

        Intersection mode ("both concepts") cannot use the global top-N
        passages per concept: the top passages for each concept belong to
        different speeches, so the two lists may not overlap even when many
        speeches match both concepts. This query ranks *inside* the eligible
        speech set and returns one row per speech.
        """
        expression = fts_expression(concept)
        if not expression:
            return []
        if not self._prepare_restricted(speech_ids):
            return []
        clauses, params = self._filter_sql(filters)
        where = (" AND " + " AND ".join(clauses)) if clauses else ""
        # SQLite refuses bm25() inside a window function, so rank the
        # restricted rows directly and keep the first row per speech below.
        sql = (
            "SELECT c.*, bm25(chunks_fts) AS rank "
            "FROM chunks_fts "
            "JOIN chunks c ON c.rowid = chunks_fts.rowid "
            "JOIN _restricted_speeches r ON r.speech_id = c.speech_id "
            "WHERE chunks_fts MATCH ?" + where + " "
            "ORDER BY c.speech_id, rank ASC LIMIT ?")
        try:
            rows = self.connection.execute(
                sql, [f"text_folded : ({expression})", *params,
                      max(1, int(limit))]).fetchall()
        except sqlite3.Error as exc:
            raise SearchIndexError(f"restricted search failed: {exc}") from exc
        best: Dict[str, Dict[str, Any]] = {}
        for row in rows:
            payload = dict(row)
            speech_id = str(payload.get("speech_id") or "")
            if speech_id and speech_id not in best:
                best[speech_id] = payload
        return sorted(best.values(),
                      key=lambda payload: float(payload.get("rank") or 0.0))

    def speech_ids(self, concept: Concept,
                   filters: SearchFilters) -> set[str]:
        expression = fts_expression(concept)
        if not expression:
            return set()
        clauses, params = self._filter_sql(filters)
        where = (" AND " + " AND ".join(clauses)) if clauses else ""
        sql = (
            "SELECT DISTINCT c.speech_id FROM chunks_fts "
            "JOIN chunks c ON c.rowid = chunks_fts.rowid "
            "WHERE chunks_fts MATCH ?" + where)
        try:
            rows = self.connection.execute(
                sql, [f"text_folded : ({expression})", *params]).fetchall()
        except sqlite3.Error as exc:
            raise SearchIndexError(f"count query failed: {exc}") from exc
        return {str(row["speech_id"]) for row in rows}

    def count_speeches(self, concept: Concept,
                       filters: SearchFilters) -> int:
        return len(self.speech_ids(concept, filters))

    def speech_rows_for_speaker_ids(
        self, speaker_ids: Sequence[str], *, limit: int = 50,
        offset: int = 0,
    ) -> List[Dict[str, Any]]:
        """One representative row per speech for a set of catalogue speakers.

        This is the "Agent" scope: every recorded turn by the selected
        persona(s), independent of a topic query.  The caller still loads the
        authoritative full text through :meth:`full_speech`.
        """
        ids = [str(item).strip() for item in speaker_ids if str(item).strip()]
        if not ids:
            return []
        placeholders = ",".join("?" for _ in ids)
        sql = (
            "SELECT c.* FROM chunks c "
            "JOIN (SELECT speech_id, MIN(rowid) AS first_rowid "
            "      FROM chunks WHERE speaker_id IN (" + placeholders + ") "
            "      GROUP BY speech_id) first "
            "ON c.rowid = first.first_rowid "
            "ORDER BY c.session_date DESC, c.speech_id "
            "LIMIT ? OFFSET ?")
        try:
            rows = self.connection.execute(
                sql, [*ids, max(1, int(limit)), max(0, int(offset))]).fetchall()
        except sqlite3.Error as exc:
            raise SearchIndexError(f"agent speech lookup failed: {exc}") from exc
        return [dict(row) for row in rows]

    # ── speech detail ────────────────────────────────────────────────────

    def chunks_for_speech(self, speech_id: str) -> List[Dict[str, Any]]:
        try:
            rows = self.connection.execute(
                "SELECT * FROM chunks WHERE speech_id = ? "
                "ORDER BY COALESCE(chunk_index, 0), rowid",
                (speech_id,)).fetchall()
        except sqlite3.Error as exc:
            raise SearchIndexError(f"speech lookup failed: {exc}") from exc
        return [dict(row) for row in rows]

    def full_speech(self, speech_id: str) -> Optional[Dict[str, Any]]:
        """Load one full turn from the cleaned corpus, with a safe fallback.

        The exported chunks are windows of a turn. The clean session JSON is
        the authoritative full text and supplies the surrounding context; if
        that file has moved, reconstruct from the chunks rather than return a
        truncated card.
        """
        rows = self.chunks_for_speech(speech_id)
        if not rows:
            return None
        first = rows[0]
        session_id = str(first.get("session_id") or "")
        try:
            turn_index = int(first.get("turn_index") or 0)
        except (TypeError, ValueError):
            turn_index = 0
        year = str(first.get("session_date") or "")[:4]
        full_text = ""
        before: List[str] = []
        after: List[str] = []
        if session_id and year:
            clean_path = (self.corpus_root / "clean" / year
                          / f"{session_id}.json")
            try:
                payload = json.loads(clean_path.read_text(encoding="utf-8"))
                turns = payload.get("turns") or []
                if isinstance(turns, list):
                    for index, turn in enumerate(turns):
                        if not isinstance(turn, dict):
                            continue
                        if int(turn.get("turn_index", -1)) == turn_index:
                            full_text = str(turn.get("text") or "")
                            if index:
                                before.append(str(
                                    (turns[index - 1] or {}).get("text") or ""))
                            if index + 1 < len(turns):
                                after.append(str(
                                    (turns[index + 1] or {}).get("text") or ""))
                            break
            except (OSError, ValueError, TypeError, json.JSONDecodeError):
                full_text = ""
        if not full_text:
            # European Parliament rows record the project raw JSONL path;
            # read the authoritative speech rather than present one
            # overlapping chunk as the whole intervention.
            source_path = str(first.get("source_path") or "")
            if source_path and speech_id.startswith("epar-"):
                try:
                    with Path(source_path).open(encoding="utf-8") as handle:
                        for line in handle:
                            if not line.strip():
                                continue
                            record = json.loads(line)
                            record_id = (f"epar-{record.get('activity_id')}"
                                         if record.get("activity_id") else "")
                            if record_id == speech_id:
                                full_text = str(record.get("text") or "")
                                break
                except (OSError, ValueError, TypeError):
                    full_text = ""
        if not full_text:
            # A conservative fallback: use the widest chunk, which is better
            # than presenting overlapping windows as if they were one text.
            full_text = max((str(row.get("text") or "") for row in rows),
                            key=len, default="")
        return {
            "speech_id": speech_id,
            "session_id": session_id,
            "turn_index": turn_index,
            "full_text": full_text,
            "context_before": before,
            "context_after": after,
            "chunks": rows,
        }

    def facets(self, filters: SearchFilters) -> Dict[str, Any]:
        clauses, params = self._filter_sql(filters)
        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        try:
            years = self.connection.execute(
                "SELECT c.year, count(DISTINCT c.speech_id) AS count FROM chunks c"
                + where + " GROUP BY year ORDER BY year",
                params).fetchall()
            speakers = self.connection.execute(
                "SELECT c.speaker_id, c.speaker_name, "
                "count(DISTINCT c.speech_id) AS count FROM chunks c"
                + where + " AND c.speaker_id != '' "
                "GROUP BY c.speaker_id, c.speaker_name "
                "ORDER BY count DESC LIMIT 20", params).fetchall()
            party_filters = SearchFilters(
                date_from=filters.date_from,
                date_to=filters.date_to,
                year=filters.year,
                speaker_id=filters.speaker_id,
                session_id=filters.session_id,
                chamber=filters.chamber,
                include_presiding=filters.include_presiding,
            )
            party_clauses, party_params = self._filter_sql(party_filters)
            party_where = (" WHERE " + " AND ".join(party_clauses))
            parties = self.connection.execute(
                "SELECT c.party_id, c.party_label, "
                "count(DISTINCT c.speech_id) AS count FROM chunks c"
                + party_where + " AND c.party_id != '' "
                "GROUP BY c.party_id, c.party_label "
                "ORDER BY count DESC", party_params).fetchall()
            chamber_filters = SearchFilters(
                date_from=filters.date_from,
                date_to=filters.date_to,
                year=filters.year,
                speaker_id=filters.speaker_id,
                session_id=filters.session_id,
                party_id=filters.party_id,
                include_presiding=filters.include_presiding,
            )
            chamber_clauses, chamber_params = self._filter_sql(chamber_filters)
            chamber_where = (" WHERE " + " AND ".join(chamber_clauses))
            chambers = self.connection.execute(
                "SELECT COALESCE(c.chamber, 'Hellenic Parliament') AS chamber, "
                "count(DISTINCT c.speech_id) AS count FROM chunks c"
                + chamber_where + " GROUP BY chamber ORDER BY count DESC",
                chamber_params).fetchall()
        except sqlite3.Error as exc:
            raise SearchIndexError(f"facet query failed: {exc}") from exc
        return {
            "years": [{"value": row["year"], "count": int(row["count"])}
                      for row in years if row["year"] is not None],
            "speakers": [
                {"id": row["speaker_id"], "label": row["speaker_name"],
                 "count": int(row["count"])}
                for row in speakers
            ],
            "parties": [
                {"id": row["party_id"], "label": row["party_label"],
                 "count": int(row["count"])}
                for row in parties
            ],
            "chambers": [
                {"id": row["chamber"], "label": row["chamber"],
                 "count": int(row["count"])}
                for row in chambers
            ],
        }


# ── offline builder ──────────────────────────────────────────────────────

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS chunks (
    rowid INTEGER PRIMARY KEY,
    chunk_id TEXT NOT NULL UNIQUE,
    speech_id TEXT NOT NULL,
    session_id TEXT NOT NULL,
    turn_index INTEGER NOT NULL,
    chunk_index INTEGER,
    text TEXT NOT NULL,
    text_folded TEXT NOT NULL,
    speaker_id TEXT,
    speaker_name TEXT,
    speaker_folded TEXT,
    speaker_role TEXT,
    speaker_party TEXT,
    party_id TEXT,
    party_label TEXT,
    party_source TEXT,
    session_date TEXT,
    year INTEGER,
    session_title TEXT,
    topic TEXT,
    topic_folded TEXT,
    char_start INTEGER,
    char_end INTEGER,
    source_url TEXT,
    source_path TEXT,
    chamber TEXT,
    source TEXT,
    is_presiding INTEGER DEFAULT 0,
    segment_type TEXT DEFAULT 'speech',
    text_sha256 TEXT
);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    text_folded,
    speaker_folded,
    topic_folded,
    content='chunks',
    content_rowid='rowid',
    tokenize='unicode61'
);
"""

_INDEXES = """
CREATE INDEX IF NOT EXISTS idx_chunks_speech ON chunks(speech_id);
CREATE INDEX IF NOT EXISTS idx_chunks_session ON chunks(session_id);
CREATE INDEX IF NOT EXISTS idx_chunks_date ON chunks(session_date);
CREATE INDEX IF NOT EXISTS idx_chunks_year ON chunks(year);
CREATE INDEX IF NOT EXISTS idx_chunks_speaker ON chunks(speaker_id);
CREATE INDEX IF NOT EXISTS idx_chunks_party ON chunks(party_id);
CREATE INDEX IF NOT EXISTS idx_chunks_chamber ON chunks(chamber);
CREATE INDEX IF NOT EXISTS idx_chunks_source ON chunks(source);
"""


def _chunk_row(payload: Dict[str, Any],
               party_table: Optional[Dict[str, List[Dict[str, Any]]]] = None
               ) -> Optional[Tuple[Any, ...]]:
    metadata = payload.get("metadata") or {}
    text = str(payload.get("text") or "").strip()
    chunk_id = str(payload.get("chunk_id") or "").strip()
    session_id = str(metadata.get("session_id") or "").strip()
    speech_id = str(metadata.get("speech_id") or "").strip()
    turn_index = metadata.get("turn_index")
    try:
        turn_index_int = int(turn_index)
    except (TypeError, ValueError):
        turn_index_int = -1
    if not speech_id and session_id and turn_index_int >= 0:
        speech_id = f"{session_id}:t{turn_index_int}"
    if not text or not chunk_id or not speech_id:
        return None
    session_date = str(metadata.get("session_date") or "")
    year = int(session_date[:4]) if session_date[:4].isdigit() else None
    speaker_name = str(metadata.get("speaker_name") or "")
    topic = str(payload.get("topic") or "")
    speaker_id = str(metadata.get("speaker_id") or "")
    speaker_folded = fold_text(f"{speaker_name} {speaker_id}".strip())
    chamber = str(metadata.get("chamber") or "Hellenic Parliament").strip()
    source = str(metadata.get("source") or "hellenic-parliament-plenary").strip()
    explicit_party = (
        str(metadata.get("party") or metadata.get("political_party")
            or metadata.get("speaker_party") or "").strip())
    explicit_party_id = str(metadata.get("party_id") or "").strip()
    party = party_at(
        (party_table or {}).get(speaker_id, []), session_date)
    party_id = explicit_party_id or (
        str(party.get("party_id") or "") if party else "")
    party_label = explicit_party or (
        str(party.get("party") or "") if party else "")
    party_source = (
        str(metadata.get("party_source") or "").strip()
        or ("europarl" if chamber == "European Parliament" else "")
        or (str(party.get("source") or "") if party else ""))
    return (
        chunk_id,
        speech_id,
        session_id,
        turn_index_int,
        metadata.get("chunk_index"),
        text,
        fold_text(text),
        speaker_id,
        speaker_name,
        speaker_folded,
        str(metadata.get("speaker_role") or ""),
        str(metadata.get("speaker_party") or ""),
        party_id,
        party_label,
        party_source,
        session_date,
        year,
        str(metadata.get("session_title") or ""),
        topic,
        fold_text(f"{topic} {session_id}".strip()),
        metadata.get("char_start"),
        metadata.get("char_end"),
        str(metadata.get("source_url") or ""),
        str(metadata.get("source_path") or ""),
        chamber,
        source,
        1 if metadata.get("is_presiding") else 0,
        str(metadata.get("segment_type") or "speech"),
        str(metadata.get("text_sha256") or ""),
    )


def build_catalog(chunks_path: Path, out_path: Path, *,
                  force: bool = False,
                  party_path: Optional[Path] = None,
                  extra_chunks_path: Optional[Path] = None,
                  progress: Optional[Any] = None) -> Dict[str, Any]:
    """Build a fresh catalogue from the corpus RAG JSONL export.

    The build is offline and atomic: rows land in a sibling ``.tmp`` file
    and only replace the live catalogue after the FTS index has been
    populated and committed. A running server keeps its old read-only file
    descriptor until the next request opens the new path.
    """
    chunks_path = Path(chunks_path)
    out_path = Path(out_path)
    if not chunks_path.is_file():
        raise SearchIndexError(f"chunks export not found: {chunks_path}")
    if out_path.exists() and not force:
        raise SearchIndexError(
            f"index already exists at {out_path}; pass force=True to rebuild")
    party_table = load_party_table(party_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = out_path.with_name(f".{out_path.name}.tmp")
    if temporary.exists():
        temporary.unlink()
    connection = sqlite3.connect(str(temporary))
    try:
        connection.executescript(
            "PRAGMA journal_mode=OFF;"
            "PRAGMA synchronous=OFF;"
            "PRAGMA temp_store=MEMORY;"
            "PRAGMA cache_size=-200000;"
            "PRAGMA locking_mode=EXCLUSIVE;")
        connection.executescript(_SCHEMA)
        insert_sql = (
            "INSERT OR REPLACE INTO chunks ("
            "chunk_id, speech_id, session_id, turn_index, chunk_index, "
            "text, text_folded, speaker_id, speaker_name, speaker_folded, "
            "speaker_role, speaker_party, party_id, party_label, "
            "party_source, session_date, year, session_title, "
            "topic, topic_folded, char_start, char_end, source_url, "
            "source_path, chamber, source, is_presiding, segment_type, "
            "text_sha256) "
            "VALUES (" + ",".join("?" for _ in range(29)) + ")")
        batch: List[Tuple[Any, ...]] = []
        read = 0
        inserted = 0
        started = time.perf_counter()
        with chunks_path.open(encoding="utf-8") as handle:
            for line in handle:
                read += 1
                try:
                    payload = json.loads(line)
                except json.JSONDecodeError:
                    continue
                row = _chunk_row(payload, party_table)
                if row is None:
                    continue
                batch.append(row)
                if len(batch) >= 1000:
                    connection.executemany(insert_sql, batch)
                    inserted += len(batch)
                    batch.clear()
                    if progress is not None:
                        progress(inserted, read, started)
                if read % 10000 == 0 and progress is not None:
                    progress(inserted, read, started)
        if batch:
            connection.executemany(insert_sql, batch)
            inserted += len(batch)
            batch.clear()
        extra_read = 0
        if extra_chunks_path is not None:
            extra_path = Path(extra_chunks_path)
            if extra_path.is_file():
                with extra_path.open(encoding="utf-8") as handle:
                    for line in handle:
                        extra_read += 1
                        try:
                            payload = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        row = _chunk_row(payload, party_table)
                        if row is None:
                            continue
                        batch.append(row)
                        if len(batch) >= 1000:
                            connection.executemany(insert_sql, batch)
                            inserted += len(batch)
                            batch.clear()
                            if progress is not None:
                                progress(inserted, read + extra_read, started)
                if batch:
                    connection.executemany(insert_sql, batch)
                    inserted += len(batch)
                    batch.clear()
                read += extra_read
        connection.commit()
        # Populate the external-content FTS index once, after all chunk
        # rows have stable rowids.
        connection.execute(
            "INSERT INTO chunks_fts(rowid, text_folded, speaker_folded, "
            "topic_folded) SELECT rowid, text_folded, speaker_folded, "
            "topic_folded FROM chunks")
        connection.executescript(_INDEXES)
        stored_count = int(connection.execute(
            "SELECT count(*) FROM chunks").fetchone()[0])
        speech_count = int(connection.execute(
            "SELECT count(DISTINCT speech_id) FROM chunks").fetchone()[0])
        party_chunks = int(connection.execute(
            "SELECT count(*) FROM chunks WHERE party_id != ''").fetchone()[0])
        party_speeches = int(connection.execute(
            "SELECT count(DISTINCT speech_id) FROM chunks "
            "WHERE party_id != ''").fetchone()[0])
        europarl_chunks = int(connection.execute(
            "SELECT count(*) FROM chunks WHERE chamber = "
            "'European Parliament'").fetchone()[0])
        europarl_speeches = int(connection.execute(
            "SELECT count(DISTINCT speech_id) FROM chunks WHERE chamber = "
            "'European Parliament'").fetchone()[0])
        meta = {
            "schema_version": SCHEMA_VERSION,
            "built_at": _utc_now(),
            "source": "parliament-corpus-rag-chunks",
            "source_path": str(chunks_path),
            "party_source_path": str(party_path or party_affiliations_path()),
            "model": "sqlite-fts5",
            "coverage": "2013-2026",
            "chunk_count": str(stored_count),
            "speech_count": str(speech_count),
            "party_chunk_count": str(party_chunks),
            "party_speech_count": str(party_speeches),
            "europarl_row_count": str(europarl_chunks),
            "europarl_chunk_count": str(europarl_chunks),
            "europarl_speech_count": str(europarl_speeches),
            "extra_chunks_path": (str(extra_chunks_path)
                                  if extra_chunks_path else ""),
        }
        connection.executemany(
            "INSERT OR REPLACE INTO meta(key, value) VALUES(?, ?)",
            list(meta.items()))
        connection.commit()
        connection.close()
        os.replace(temporary, out_path)
        return {
            "ok": True,
            "path": str(out_path),
            "chunks": stored_count,
            "speeches": speech_count,
            "europarl_chunks": europarl_chunks,
            "europarl_speeches": europarl_speeches,
            "read": read,
            "elapsed_s": round(time.perf_counter() - started, 1),
        }
    except Exception:
        connection.close()
        if temporary.exists():
            temporary.unlink()
        raise
