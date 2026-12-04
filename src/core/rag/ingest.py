"""Ingest validated persona stances into per-agent archives.

The file is a JSON array of ``MemoryChunk`` objects. Validation is complete
before any store is touched: a malformed entry or a duplicate ``chunk_id``
aborts the whole import, so a partial run can never leave one persona half
written.

Merge is the default: records are upserted by ``(agent_id, chunk_id)`` and
every other source stays intact. ``replace``, ``remove_source`` and
``remove_chunk`` are explicit modes, and a targeted removal that matches
zero records refuses instead of reporting a quiet success.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from pydantic import ValidationError

from .schemas import MemoryChunk
from .settings import RagSettings
from .vector_store import (
    agent_stances_path,
    agent_store_path,
    get_store,
    reset_stores,
)

logger = logging.getLogger(__name__)

MODES = frozenset({"merge", "replace", "remove_source", "remove_chunk"})
_UNSAFE_FILENAME = re.compile(r"[^A-Za-z0-9._-]+")

#: Hard ceiling for one ingested chunk.  The persona payload builder targets
#: ~2,500 characters, but a handful of malformed exports carry whole 50k-85k
#: character speeches.  Those make the local embedder attempt a multi-
#: gigabyte tensor (a 40 GiB allocation was observed) and kill the process.
#: Truncating keeps the record and its citable id; the corpus export remains
#: the full source, and the truncation length is recorded in metadata.
MAX_INGEST_CHUNK_CHARS = 8000


class IngestError(ValueError):
    """The ingestion input is not usable."""


def load_chunks(path: Path | str,
                source: str = "") -> List[MemoryChunk]:
    """Read and validate a stance file; raises ``IngestError`` when unusable.

    ``metadata.source`` is stamped from *source* (or the file stem) unless
    the record already carries one: provenance already recorded on disk is
    never silently rewritten.
    """
    file_path = Path(path)
    if not file_path.is_file():
        raise IngestError(f"stance file not found: {file_path}")
    try:
        payload = json.loads(file_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise IngestError(f"could not read {file_path}: {exc}") from exc
    if not isinstance(payload, list) or not payload:
        raise IngestError(f"{file_path} must be a non-empty JSON array")

    stamp = source.strip() or file_path.stem
    chunks: List[MemoryChunk] = []
    seen = set()
    for index, item in enumerate(payload, start=1):
        if isinstance(item, dict):
            metadata = dict(item.get("metadata") or {})
            if not str(metadata.get("source") or "").strip():
                metadata["source"] = stamp
            item = {**item, "metadata": metadata}
        try:
            chunk = MemoryChunk.model_validate(item)
        except ValidationError as exc:
            raise IngestError(
                f"entry {index} of {file_path} is invalid: {exc}") from exc
        if chunk.chunk_id in seen:
            raise IngestError(
                f"duplicate chunk_id '{chunk.chunk_id}' in {file_path}")
        seen.add(chunk.chunk_id)
        if len(chunk.text) > MAX_INGEST_CHUNK_CHARS:
            original_length = len(chunk.text)
            logger.warning(
                "[ingest] truncating chunk %s from %d to %d chars "
                "(file %s)", chunk.chunk_id, original_length,
                MAX_INGEST_CHUNK_CHARS, file_path.name)
            metadata = dict(chunk.metadata or {})
            metadata["ingest_truncated_from_chars"] = original_length
            chunk = chunk.model_copy(update={
                "text": chunk.text[:MAX_INGEST_CHUNK_CHARS],
                "metadata": metadata,
            })
        chunks.append(chunk)
    return chunks


def ingest_file(
    *,
    user_id: str,
    path: Optional[Path | str] = None,
    source: str = "",
    mode: str = "merge",
    agent_id: str = "",
    replace_agent_id: str = "",
    remove_source_slug: str = "",
    remove_chunk_id: str = "",
    settings: Optional[RagSettings] = None,
    batch_size: int = 64,
    progress: Optional[Callable[[str, int, int], None]] = None,
) -> Dict[str, Any]:
    """Write, replace or remove records; returns one JSON-ready result.

    ``path`` is required by ``merge`` and ``replace``; a removal addresses an
    existing archive and needs only ``agent_id`` plus the source or chunk id.
    ``progress(agent_id, done, total)`` is called after each embedded batch.
    """
    if mode not in MODES:
        raise IngestError(f"unknown ingest mode: {mode!r}")

    if mode == "remove_source":
        return _remove(user_id, mode, agent_id, remove_source_slug, settings)
    if mode == "remove_chunk":
        return _remove(user_id, mode, agent_id, remove_chunk_id, settings)

    if path is None:
        raise IngestError(f"--file is required for mode '{mode}'.")
    chunks = load_chunks(path, source)
    stamp = source.strip() or Path(path).stem

    if mode == "replace":
        agent_id = replace_agent_id.strip()
        if not agent_id:
            raise IngestError("replace requires an agent_id.")
        owned = [chunk for chunk in chunks if chunk.agent_id == agent_id]
        if not owned:
            raise IngestError(
                f"the file has no records for agent '{agent_id}'.")
        store = _store_for(user_id, agent_id, settings)
        written = store.replace_agent(
            agent_id, owned, batch_size=batch_size,
            progress=(lambda done, total: progress(agent_id, done, total))
            if progress is not None else None)
        stance = _replace_stance(user_id, agent_id, stamp, owned)
        return _result("replace", written, {agent_id: written},
                       {agent_id: store.untargeted_count(agent_id)},
                       {agent_id: str(stance)})

    by_agent: Dict[str, List[MemoryChunk]] = {}
    for chunk in chunks:
        by_agent.setdefault(chunk.agent_id, []).append(chunk)

    counts: Dict[str, int] = {}
    untargeted: Dict[str, int] = {}
    stances: Dict[str, str] = {}
    for agent_id, owned in sorted(by_agent.items()):
        store = _store_for(user_id, agent_id, settings)
        counts[agent_id] = store.merge_agent(
            agent_id, owned, batch_size=batch_size,
            progress=(lambda done, total, aid=agent_id:
                      progress(aid, done, total))
            if progress is not None else None)
        untargeted[agent_id] = store.untargeted_count(agent_id)
        stances[agent_id] = str(
            _write_stance(user_id, agent_id, stamp, owned))
    return _result("merge", sum(counts.values()), counts, untargeted,
                   stances)


def _store_for(user_id: str, agent_id: str,
               settings: Optional[RagSettings]):
    store = get_store(agent_store_path(user_id, agent_id))
    if settings is not None:
        store.settings = settings
    return store


def _remove(user_id: str, mode: str, agent_id: str, value: str,
            settings: Optional[RagSettings]) -> Dict[str, Any]:
    agent_id = agent_id.strip()
    if not agent_id:
        raise IngestError(f"{mode} requires an agent_id.")
    value = value.strip()
    if not value:
        raise IngestError(f"{mode} requires a value.")
    store = _store_for(user_id, agent_id, settings)
    if mode == "remove_source":
        def matches(chunk: MemoryChunk) -> bool:
            return str(chunk.metadata.get("source") or "") == value
        what = f"source '{value}'"
    else:
        def matches(chunk: MemoryChunk) -> bool:
            return chunk.chunk_id == value
        what = f"chunk '{value}'"
    # Read every archive before the store changes: an unreadable archive
    # refuses the removal instead of staying behind to resurrect the record.
    planned = _pruned_archives(user_id, agent_id, matches)
    if mode == "remove_source":
        removed = store.remove_source(agent_id, value)
    else:
        removed = store.remove_chunk(agent_id, value)
    if removed == 0:
        raise IngestError(
            f"{what} matched 0 records for agent '{agent_id}'.")
    _apply_archives(planned)
    return _result(mode, 0, {}, {agent_id: store.untargeted_count(agent_id)},
                   {}, removed=removed)


def _result(mode: str, chunks: int, agents: Dict[str, int],
            untargeted: Dict[str, int], stances: Dict[str, str],
            *, removed: int = 0) -> Dict[str, Any]:
    return {
        "ok": True,
        "mode": mode,
        "chunks": chunks,
        "agents": agents,
        "removed": removed,
        "untargeted": untargeted,
        "stances": stances,
    }


def _safe_source(value: str) -> str:
    """A filename that is also collision-free for distinct source labels.

    Sanitising alone maps ``a/b`` and ``a_b`` to the same file, which would
    merge two sources' recovery archives. When sanitising changed the label,
    the file name carries a short digest of the original, so two distinct
    labels can never share one archive.
    """
    name = value.strip()
    cleaned = _UNSAFE_FILENAME.sub("_", name).strip("._") or "stance"
    if cleaned != name:
        digest = hashlib.sha1(name.encode("utf-8")).hexdigest()[:8]
        cleaned = f"{cleaned}-{digest}"
    return cleaned


def _read_stance_records(path: Path) -> List[MemoryChunk]:
    """The archived records of one source; refuses an unusable archive.

    The archive is the recovery copy for a model change, so a malformed file
    is reported instead of being silently replaced by the next ingest.
    """
    if not path.is_file():
        return []
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise IngestError(
            f"stance archive {path} could not be read: {exc}") from exc
    if not isinstance(payload, list):
        raise IngestError(f"stance archive {path} is not a JSON array")
    records: List[MemoryChunk] = []
    for index, item in enumerate(payload, start=1):
        try:
            records.append(MemoryChunk.model_validate(item))
        except ValidationError as exc:
            raise IngestError(
                f"record {index} of stance archive {path} is invalid: "
                f"{exc}") from exc
    return records


def _write_records(target: Path, chunks: List[MemoryChunk]) -> None:
    """Write one archive atomically."""
    folder = target.parent
    folder.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps([chunk.model_dump() for chunk in chunks],
                          ensure_ascii=False, indent=2) + "\n"
    descriptor, temporary = tempfile.mkstemp(
        dir=str(folder), prefix=f".{target.name}.", suffix=".tmp", text=True)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(rendered)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, target)
    except BaseException:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise


def _write_stance(user_id: str, agent_id: str, source: str,
                  chunks: List[MemoryChunk], *, merge: bool = True) -> Path:
    """Archive the ingested records beside the agent's store.

    Merge unions by ``chunk_id`` with the records already archived for this
    source, so re-ingesting a batch never drops records another batch
    contributed. Replace starts from an empty folder (the store was replaced
    too), and a removal prunes its archives separately.
    """
    target = (agent_stances_path(user_id, agent_id)
              / f"{_safe_source(source)}.json")
    records = list(chunks)
    if merge:
        by_id = {chunk.chunk_id: chunk
                 for chunk in _read_stance_records(target)}
        for chunk in records:
            by_id[chunk.chunk_id] = chunk
        records = list(by_id.values())
    _write_records(target, records)
    return target


def _replace_stance(user_id: str, agent_id: str, source: str,
                    chunks: List[MemoryChunk]) -> Path:
    """Archive a replacement and drop every stale source file for that agent.

    ``replace_agent`` deleted the agent's other records from the store, so an
    archive left behind would resurrect them on the next recovery re-ingest.
    """
    folder = agent_stances_path(user_id, agent_id)
    if folder.is_dir():
        for stale in folder.glob("*.json"):
            stale.unlink()
    return _write_stance(user_id, agent_id, source, chunks, merge=False)


def _pruned_archives(
        user_id: str, agent_id: str, matches) -> List[Tuple[Path, List[MemoryChunk]]]:
    """Plan the archive rewrite a targeted removal implies.

    Every archive is read before the store changes, so an unreadable archive
    aborts the removal instead of leaving a stale file that a recovery would
    re-ingest.
    """
    folder = agent_stances_path(user_id, agent_id)
    if not folder.is_dir():
        return []
    planned: List[Tuple[Path, List[MemoryChunk]]] = []
    for path in sorted(folder.glob("*.json")):
        records = _read_stance_records(path)
        kept = [chunk for chunk in records if not matches(chunk)]
        if len(kept) != len(records):
            planned.append((path, kept))
    return planned


def _apply_archives(planned: List[Tuple[Path, List[MemoryChunk]]]) -> None:
    for path, records in planned:
        if records:
            _write_records(path, records)
        else:
            path.unlink(missing_ok=True)


def main(argv: Optional[List[str]] = None) -> int:
    """CLI: one ingest or removal, one JSON object, exit 0 (ok) or 2 (error)."""
    parser = argparse.ArgumentParser(
        prog="rag_ingest",
        description="Ingest persona stance chunks into per-agent embedded "
                    "Qdrant stores. Merge is the default mode.",
    )
    parser.add_argument("--user", required=True, help="user id")
    parser.add_argument("--project", default="",
                        help="deprecated and ignored; archives are per agent")
    parser.add_argument("--file", default="",
                        help="JSON array of MemoryChunk objects")
    parser.add_argument("--source", default="",
                        help="provenance stamped on the records (default: file stem)")
    parser.add_argument("--replace-agent", default="",
                        help="replace this agent's archive from --file")
    parser.add_argument("--remove-source", default="",
                        help="delete every record stamped with this source")
    parser.add_argument("--remove-chunk", default="",
                        help="delete one record by chunk id")
    parser.add_argument("--agent-id", default="",
                        help="the agent a replace/remove addresses")
    args = parser.parse_args(argv)

    removals = [bool(args.remove_source), bool(args.remove_chunk)]
    warning = ""
    if args.project:
        warning = ("--project is ignored; an agent archive is user-scoped "
                   "and shared by every project.")
    try:
        if sum(removals) > 1:
            raise IngestError("use one removal mode at a time.")
        if args.replace_agent and any(removals):
            raise IngestError(
                "--replace-agent cannot be combined with a removal; "
                "run the replacement and the removal separately.")
        if any(removals) and not args.agent_id.strip():
            raise IngestError("an agent_id is required for a removal.")
        if args.remove_source:
            result = ingest_file(
                user_id=args.user, mode="remove_source",
                agent_id=args.agent_id,
                remove_source_slug=args.remove_source)
        elif args.remove_chunk:
            result = ingest_file(
                user_id=args.user, mode="remove_chunk",
                agent_id=args.agent_id,
                remove_chunk_id=args.remove_chunk)
        elif args.replace_agent:
            result = ingest_file(
                user_id=args.user, path=args.file or None, source=args.source,
                mode="replace", replace_agent_id=args.replace_agent)
        else:
            result = ingest_file(
                user_id=args.user, path=args.file or None,
                source=args.source, mode="merge")
    except Exception as exc:  # noqa: BLE001 — the CLI reports, never traces
        print(json.dumps({"ok": False, "error": str(exc)}))
        return 2
    finally:
        # Close the embedded client before interpreter teardown; otherwise
        # qdrant's finalizer prints an ImportError traceback on exit.
        reset_stores()

    if warning:
        result["warning"] = warning
    print(json.dumps(result))
    return 0


if __name__ == "__main__":  # pragma: no cover — the shim is the entrypoint
    sys.exit(main())
