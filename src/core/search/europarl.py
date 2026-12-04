"""Index full European Parliament speeches in the Screen-2 FTS catalogue.

Persona memory is chunked for retrieval. The corpus search surface is not:
Screen 2 should search the **full speech** as one document, not a 160-word
passage. This module therefore converts each normalized EP speech to one
full-text row (``<speech_id>-full``), appends it idempotently to the live
``catalog.sqlite`` and keeps a durable full-speech export.

The older implementation appended RAG chunks. :func:`reset_europarl_search`
removes those legacy EP rows (and their FTS entries) so a one-time migration
can replace them with full speeches. Future ingests use
:func:`append_europarl_speeches` only.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

from .catalog import (
    DEFAULT_CORPUS_ROOT,
    SCHEMA_VERSION,
    SearchIndexError,
    _chunk_row,
    index_path,
)

DEFAULT_EUROPARL_SPEECHES_PATH = (
    DEFAULT_CORPUS_ROOT / "search" / "europarl_speeches.jsonl")

_INSERT_COLUMNS = (
    "chunk_id, speech_id, session_id, turn_index, chunk_index, "
    "text, text_folded, speaker_id, speaker_name, speaker_folded, "
    "speaker_role, speaker_party, party_id, party_label, party_source, "
    "session_date, year, session_title, topic, topic_folded, char_start, "
    "char_end, source_url, source_path, chamber, source, is_presiding, "
    "segment_type, text_sha256"
)
_INSERT_SQL = (
    f"INSERT INTO chunks ({_INSERT_COLUMNS}) "
    f"VALUES ({','.join('?' for _ in range(29))})"
)
_FTS_SQL = (
    "INSERT INTO chunks_fts(rowid, text_folded, speaker_folded, "
    "topic_folded) VALUES (?, ?, ?, ?)"
)
_FTS_DELETE_SQL = (
    "INSERT INTO chunks_fts(chunks_fts, rowid, text_folded, "
    "speaker_folded, topic_folded) VALUES('delete', ?, ?, ?, ?)"
)


def europarl_speeches_path() -> Path:
    return Path(os.environ.get(
        "TALOS_EUROPARL_SEARCH_SPEECHES",
        str(DEFAULT_EUROPARL_SPEECHES_PATH)))


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _write_jsonl_atomic(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp",
        text=True)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise


def _load_export(path: Path) -> Dict[str, Dict[str, Any]]:
    rows: Dict[str, Dict[str, Any]] = {}
    if not path.is_file():
        return rows
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if isinstance(row, dict) and row.get("chunk_id"):
                rows[str(row["chunk_id"])] = row
    except (OSError, ValueError):
        return rows
    return rows


def _columns(connection: sqlite3.Connection, table: str) -> set[str]:
    return {str(row[1]) for row in connection.execute(
        f"PRAGMA table_info({table})").fetchall()}


def ensure_catalog_schema(connection: sqlite3.Connection) -> None:
    """Add `chamber`/`source` columns and indexes to a pre-EP catalogue."""
    columns = _columns(connection, "chunks")
    if not columns:
        raise SearchIndexError(
            "the search catalogue has no chunks table; build it first")
    if "chamber" not in columns:
        connection.execute(
            "ALTER TABLE chunks ADD COLUMN chamber TEXT "
            "DEFAULT 'Hellenic Parliament'")
    if "source" not in columns:
        connection.execute(
            "ALTER TABLE chunks ADD COLUMN source TEXT "
            "DEFAULT 'hellenic-parliament-plenary'")
    connection.executescript(
        "CREATE INDEX IF NOT EXISTS idx_chunks_chamber ON chunks(chamber);"
        "CREATE INDEX IF NOT EXISTS idx_chunks_source ON chunks(source);")
    connection.commit()


def _party_slug(party: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", party.casefold()).strip("-")
    return f"ep-{slug}" if slug else ""


def speech_search_payload(
    speech: Dict[str, Any], *, agent_id: str = "",
    source_path: str = "",
) -> Dict[str, Any]:
    """One full-speech row in the shape ``catalog._chunk_row`` consumes."""
    activity_id = str(speech.get("activity_id") or "").strip()
    text = str(speech.get("text") or "").strip()
    if not activity_id or not text:
        raise SearchIndexError("EP speech is missing activity_id/text")
    speech_id = f"epar-{activity_id}"
    title = str(speech.get("debate_title") or "European Parliament debate")
    date = str(speech.get("sitting_date") or "")
    party = str(speech.get("party") or "").strip()
    source_url = str(speech.get("source_url")
                     or speech.get("source_uri") or "")
    source_path = str(source_path or speech.get("source_path") or "")
    metadata = {
        "speech_id": speech_id,
        "session_id": f"europarl-{activity_id}",
        "turn_index": 0,
        "chunk_index": 1,
        "sitting_date": date,
        "session_date": date,
        "session_title": title,
        "speaker_id": f"ep-{speech.get('person_id', '')}",
        "speaker_name": str(speech.get("speaker_name") or ""),
        "speaker_role": "MEP",
        "speaker_party": party,
        "party": party,
        "party_id": _party_slug(party),
        "party_source": "europarl" if party else "",
        "chamber": "European Parliament",
        "source": "europarl-api-v2",
        "source_url": source_url,
        "source_path": source_path,
        "activity_id": activity_id,
        "original_language": str(speech.get("original_language") or ""),
        "text_language": str(speech.get("text_language") or ""),
        "segment_type": "speech",
        "is_presiding": False,
        "char_start": 0,
        "char_end": len(text),
        "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "agent_id": agent_id,
    }
    return {
        "chunk_id": f"{speech_id}-full",
        "topic": title,
        "stance": str(speech.get("stance") or "speech"),
        "text": text,
        "metadata": metadata,
    }


def _delete_speech_rows(connection: sqlite3.Connection,
                        speech_id: str) -> int:
    """Delete every catalogue row (and its FTS entry) for one speech."""
    rows = connection.execute(
        "SELECT rowid, text_folded, speaker_folded, topic_folded "
        "FROM chunks WHERE speech_id = ?", (speech_id,)).fetchall()
    for row in rows:
        connection.execute(
            _FTS_DELETE_SQL,
            (int(row["rowid"]), row["text_folded"],
             row["speaker_folded"], row["topic_folded"]))
    connection.execute("DELETE FROM chunks WHERE speech_id = ?", (speech_id,))
    return len(rows)


def _refresh_meta(connection: sqlite3.Connection, export: Path) -> Dict[str, int]:
    total_chunks = int(connection.execute(
        "SELECT count(*) FROM chunks").fetchone()[0])
    total_speeches = int(connection.execute(
        "SELECT count(DISTINCT speech_id) FROM chunks").fetchone()[0])
    party_chunks = int(connection.execute(
        "SELECT count(*) FROM chunks WHERE party_id != ''").fetchone()[0])
    party_speeches = int(connection.execute(
        "SELECT count(DISTINCT speech_id) FROM chunks "
        "WHERE party_id != ''").fetchone()[0])
    ep_chunks = int(connection.execute(
        "SELECT count(*) FROM chunks WHERE chamber = "
        "'European Parliament'").fetchone()[0])
    ep_speeches = int(connection.execute(
        "SELECT count(DISTINCT speech_id) FROM chunks WHERE chamber = "
        "'European Parliament'").fetchone()[0])
    connection.executemany(
        "INSERT OR REPLACE INTO meta(key, value) VALUES(?, ?)",
        [
            ("schema_version", SCHEMA_VERSION),
            ("updated_at", _now()),
            ("europarl_updated_at", _now()),
            ("europarl_export_path", str(export)),
            ("chunk_count", str(total_chunks)),
            ("speech_count", str(total_speeches)),
            ("party_chunk_count", str(party_chunks)),
            ("party_speech_count", str(party_speeches)),
            ("europarl_row_count", str(ep_chunks)),
            ("europarl_chunk_count", str(ep_chunks)),
            ("europarl_speech_count", str(ep_speeches)),
        ])
    return {
        "chunk_count": total_chunks,
        "speech_count": total_speeches,
        "europarl_row_count": ep_chunks,
        "europarl_chunk_count": ep_chunks,
        "europarl_speech_count": ep_speeches,
    }


def append_europarl_speeches(
    speeches: Iterable[Dict[str, Any]], *,
    agent_id: str = "",
    source_path: str = "",
    catalog_path: Optional[Path] = None,
    export_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Upsert one full-speech row per EP speech and update the durable export."""
    catalog = Path(catalog_path or index_path())
    export = Path(export_path or europarl_speeches_path())
    payloads = [
        speech_search_payload(speech, agent_id=agent_id,
                              source_path=source_path)
        for speech in speeches
    ]
    if not payloads:
        return {"ok": True, "indexed": 0, "replaced": 0,
                "export": str(export), "catalog": str(catalog)}

    by_id = _load_export(export)
    for payload in payloads:
        by_id[str(payload["chunk_id"])] = payload
    ordered = sorted(
        by_id.values(),
        key=lambda row: (
            str((row.get("metadata") or {}).get("sitting_date") or ""),
            str(row.get("chunk_id") or "")))
    _write_jsonl_atomic(export, ordered)

    result: Dict[str, Any] = {
        "ok": True,
        "indexed": 0,
        "replaced": 0,
        "export": str(export),
        "catalog": str(catalog),
        "export_speeches": len(ordered),
    }
    if not catalog.is_file():
        result["catalog_missing"] = True
        return result

    connection = sqlite3.connect(str(catalog), timeout=30.0)
    connection.row_factory = sqlite3.Row
    try:
        ensure_catalog_schema(connection)
        connection.execute("BEGIN IMMEDIATE")
        indexed = 0
        replaced = 0
        for payload in payloads:
            row = _chunk_row(payload)
            if row is None:
                continue
            speech_id = str(row[1])
            replaced += _delete_speech_rows(connection, speech_id)
            cursor = connection.execute(_INSERT_SQL, row)
            connection.execute(
                _FTS_SQL, (int(cursor.lastrowid), row[6], row[9], row[19]))
            indexed += 1
        connection.commit()
        counts = _refresh_meta(connection, export)
        connection.commit()
        result.update({
            "indexed": indexed,
            "replaced": replaced,
            **counts,
        })
        return result
    except BaseException:
        try:
            connection.rollback()
        except sqlite3.Error:
            pass
        raise
    finally:
        connection.close()


def reset_europarl_search(
    *, catalog_path: Optional[Path] = None,
    export_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Remove legacy EP chunk rows and the old export before re-indexing."""
    catalog = Path(catalog_path or index_path())
    export = Path(export_path or europarl_speeches_path())
    removed = 0
    if catalog.is_file():
        connection = sqlite3.connect(str(catalog), timeout=30.0)
        connection.row_factory = sqlite3.Row
        try:
            ensure_catalog_schema(connection)
            connection.execute("BEGIN IMMEDIATE")
            rows = connection.execute(
                "SELECT rowid, text_folded, speaker_folded, topic_folded "
                "FROM chunks WHERE COALESCE(chamber, 'Hellenic Parliament') "
                "= 'European Parliament'").fetchall()
            for row in rows:
                connection.execute(
                    _FTS_DELETE_SQL,
                    (int(row["rowid"]), row["text_folded"],
                     row["speaker_folded"], row["topic_folded"]))
            connection.execute(
                "DELETE FROM chunks WHERE COALESCE(chamber, "
                "'Hellenic Parliament') = 'European Parliament'")
            removed = len(rows)
            connection.commit()
            _refresh_meta(connection, export)
            connection.commit()
        except BaseException:
            try:
                connection.rollback()
            except sqlite3.Error:
                pass
            raise
        finally:
            connection.close()
    export.unlink(missing_ok=True)
    return {"ok": True, "removed": removed, "catalog": str(catalog),
            "export": str(export)}


def migrate_catalog(catalog_path: Optional[Path] = None) -> Dict[str, Any]:
    """Apply the chamber/source migration without adding EP rows."""
    catalog = Path(catalog_path or index_path())
    if not catalog.is_file():
        raise SearchIndexError(f"search catalogue not found: {catalog}")
    connection = sqlite3.connect(str(catalog), timeout=30.0)
    try:
        ensure_catalog_schema(connection)
        meta = {
            str(row[0]): str(row[1])
            for row in connection.execute(
                "SELECT key, value FROM meta").fetchall()
        }
        return {"ok": True, "catalog": str(catalog),
                "schema_version": meta.get("schema_version")}
    finally:
        connection.close()
