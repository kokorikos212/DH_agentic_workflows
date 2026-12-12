"""Turn European Parliament speeches into searchable persona-memory chunks.

The EP client fetches public records.  This module owns the bridge to the
Studio's existing persona-memory schema:

* sentence-aware chunks from :mod:`talos_src.core.rag.chunking`,
* stable ids ``epar-YYYYMMDD-<hash>-c<idx>``,
* ``MemoryChunk`` metadata (chamber, sitting date, debate title, EP person),
* a raw JSONL cache under ``<project>/raw/europarl/``,
* a project-scoped Qdrant store at ``<project>/rag/qdrant``,
* a per-agent embedded Qdrant store used by ``search_persona_memory``,
* generated persona cards at ``<project>/personas/<agent_id>.md`` and
  ``data/users/<user>/agents/<agent_id>/agent.md``.

New speakers do not need to exist in the local roster first.  The ingest
normalizes a Greek/human-readable name to a stable ``<latin_snake>_agent`` id,
keeps the original string as ``display_name``, scaffolds the persona cards,
and makes the records addressable by the Studio's agent selector and memory
search.

When an embedded Qdrant directory is held open by the running Studio, that
store's chunks are written to a ``*_staged.jsonl`` file and a ready-to-run
follow-up command is returned instead of risking a second writer.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import tempfile
import threading
from datetime import datetime, timezone
import logging
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import yaml

from ..rag.chunking import chunk_text
from ..rag.schemas import MemoryChunk
from ..rag.settings import RagSettings
from ..rag.vector_store import PersonaMemoryStore, is_store_locked
from .europarl_client import (
    EuroparlApiClient,
    display_name_for,
    normalize_agent_id,
)

logger = logging.getLogger("talos.parliament.europarl_ingest")


def _persist_ingest(event: str, data: Dict[str, Any], *,
                    level: str = "info") -> None:
    """Write one EP ingestion event without failing the ingest."""
    try:
        from ..telemetry import log_rag_nlp

        log_rag_nlp(event, data, level=level)
    except Exception:  # noqa: BLE001 — telemetry must not break ingestion
        logger.debug("could not persist EP ingestion telemetry",
                     exc_info=True)


CHAMBER = "European Parliament"
SOURCE = "europarl-api-v2"
PIPELINE_VERSION = "europarl-api-v2"

_SAFE_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}\Z")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

#: The stance archive is read-modify-written (merge with existing chunks).
#: Two ingests for the same agent in one process must not lose each other's
#: additions; a per-file lock serialises that critical section.
_ARCHIVE_LOCKS: Dict[str, threading.RLock] = {}
_ARCHIVE_LOCKS_GUARD = threading.Lock()


def _archive_lock(path: Path) -> threading.RLock:
    key = str(Path(path).resolve())
    with _ARCHIVE_LOCKS_GUARD:
        lock = _ARCHIVE_LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _ARCHIVE_LOCKS[key] = lock
        return lock


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(
        timespec="seconds").replace("+00:00", "Z")


def _validate_id(value: str, label: str) -> str:
    text = str(value or "").strip()
    if not text or not _SAFE_ID_RE.fullmatch(text):
        raise ValueError(
            f"{label} must be 1-128 characters of letters, digits, '.', "
            "'_' or '-'")
    return text


def _write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp",
        text=True)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise


def _write_jsonl_atomic(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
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


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    rows: List[Dict[str, Any]] = []
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                if isinstance(row, dict):
                    rows.append(row)
    except (OSError, ValueError):
        return []
    return rows


def _user_library_dir(project_dir: Path, user_id: str) -> Path:
    """Find ``<root>/data/users/<user>/agents`` around the project path.

    A project can live in the repository checkout or in an isolated research
    root that mirrors the same ``data/users/...`` layout.  Walking the
    existing suffix keeps both cases working without importing the vendored
    ``src.config`` singleton.
    """
    parts = project_dir.resolve().parts
    marker = ("data", "users", user_id)
    for index in range(0, max(0, len(parts) - 2)):
        if tuple(parts[index:index + 3]) == marker:
            return Path(*parts[:index + 3]) / "agents"
    root = Path(os.environ.get("TALOS_OPERATOR_ROOT")
                or os.environ.get("TALOS_PROJECT_ROOT") or ".")
    return root.resolve() / "data" / "users" / user_id / "agents"


def resolve_user_id(project_dir: Path, user_id: str = "") -> str:
    """Resolve the owner of the agent library.

    An explicit ``user_id`` wins.  Otherwise the first ``data/users/<id>``
    component of *project_dir* is used; that is why a pilot should use
    ``data/users/Panos/projects/<name>`` rather than an unowned
    ``data/projects/<name>``.  ``TALOS_EP_USER`` is the final hint before the
    single-user-library fallback.
    """
    if str(user_id or "").strip():
        return _validate_id(user_id, "user_id")
    parts = project_dir.resolve().parts
    for index in range(0, max(0, len(parts) - 2)):
        if parts[index] == "data" and parts[index + 1] == "users":
            candidate = parts[index + 2]
            if candidate and candidate not in {".", ".."}:
                return _validate_id(candidate, "user_id")
    for variable in ("TALOS_EP_USER", "TALOS_OPERATOR_USER"):
        candidate = os.environ.get(variable, "").strip()
        if candidate:
            return _validate_id(candidate, "user_id")
    root = Path(os.environ.get("TALOS_OPERATOR_ROOT")
                or os.environ.get("TALOS_PROJECT_ROOT") or ".")
    users = root.resolve() / "data" / "users"
    if users.is_dir():
        # A user directory is an owner only when it actually has an agent
        # library; scratch users such as ``u`` must not win the fallback.
        candidates = [
            path.name for path in users.iterdir()
            if path.is_dir() and (path / "agents").is_dir()
            and not path.name.startswith(".")
        ]
        if len(candidates) == 1:
            return _validate_id(candidates[0], "user_id")
    raise ValueError(
        "could not infer user_id; pass user_id explicitly or use a "
        "project_dir under data/users/<user>/")


def _workspace_root() -> Path:
    return Path(os.environ.get("TALOS_OPERATOR_ROOT")
                or os.environ.get("TALOS_PROJECT_ROOT") or ".").resolve()


def _default_user_id(user_id: str = "") -> str:
    """Resolve the agent-library owner without requiring a project path."""
    if str(user_id or "").strip():
        return _validate_id(user_id, "user_id")
    for variable in ("TALOS_EP_USER", "TALOS_OPERATOR_USER"):
        candidate = os.environ.get(variable, "").strip()
        if candidate:
            return _validate_id(candidate, "user_id")
    users = _workspace_root() / "data" / "users"
    if users.is_dir():
        candidates = [
            path.name for path in users.iterdir()
            if path.is_dir() and (path / "agents").is_dir()
            and not path.name.startswith(".")
        ]
        if len(candidates) == 1:
            return _validate_id(candidates[0], "user_id")
    raise ValueError(
        "could not infer user_id; pass user_id or set TALOS_EP_USER")


def default_project_dir(user_id: str = "") -> Path:
    """Default raw/staging project when the caller omits ``project_dir``.

    ``TALOS_EP_PROJECT_DIR`` wins for a deployment that wants a fixed
    workspace; otherwise the only user with an agent library gets
    ``data/users/<user>/projects/europarl_ingest``.  The result is created on
    demand by the normal write paths.
    """
    configured = os.environ.get("TALOS_EP_PROJECT_DIR", "").strip()
    if configured:
        return Path(configured).expanduser().resolve()
    owner = _default_user_id(user_id)
    return (_workspace_root() / "data" / "users" / owner
            / "projects" / "europarl_ingest")


def project_store_path_for(project_dir: Path) -> Path:
    """The project-scoped embedded Qdrant root required by the ingest API."""
    return Path(project_dir).resolve() / "rag" / "qdrant"


def agent_store_path_for(project_dir: Path, user_id: str,
                         agent_id: str) -> Path:
    agent_id = _validate_id(agent_id, "agent_id")
    return _user_library_dir(project_dir, user_id) / agent_id / "rag" / "qdrant"


def store_is_locked(store_path: Path) -> bool:
    """True when another process holds Qdrant's local ``.lock`` file.

    The probe lives with the store itself (:func:`is_store_locked`) so the
    MCP server and this ingestion path share one definition.
    """
    return is_store_locked(store_path)


def _chunk_id(base: str, index: int) -> str:
    candidate = f"{base}-c{index:03d}"
    if len(candidate) <= 80:
        return candidate
    # The EP base is normally 22 characters, so this is defensive only.
    import hashlib

    digest = hashlib.sha1(base.encode("utf-8")).hexdigest()[:8]
    suffix = f"-{digest}-c{index:03d}"
    return f"{base[:80 - len(suffix)]}{suffix}"


def _context_prefix(speech: Dict[str, Any]) -> str:
    speaker = str(speech.get("speaker_name") or "MEP").strip()
    party = str(speech.get("party") or "").strip()
    date = str(speech.get("sitting_date") or "").strip()
    title = str(speech.get("debate_title") or "").strip()
    role = f"MEP ({party})" if party else "MEP"
    bits = [f"Speaker: {speaker}", f"Role: {role}", f"Date: {date}"]
    if title:
        bits.append(f"Debate: {title}")
    return "[" + " | ".join(bits) + "]"


def chunks_for_speech(
    speech: Dict[str, Any], agent_id: str, *,
    target_words: int = 160, overlap_words: int = 30,
    min_words: int = 35, max_words: int = 200,
) -> List[MemoryChunk]:
    """Convert one normalized EP speech to stable sub-chunks."""
    text = str(speech.get("text") or "").strip()
    if not text:
        return []
    prefix = _context_prefix(speech)
    prefix_words = len(prefix.split())
    content_max = max(40, int(max_words) - prefix_words)
    effective_min = min(int(min_words), content_max)
    pieces = chunk_text(
        text, target_words=target_words, overlap_words=overlap_words,
        min_words=effective_min, max_words=content_max)
    pieces = [piece for piece in pieces if piece.word_count > 0]
    if not pieces:
        return []

    base = str(speech.get("record_id")
               or speech.get("base_chunk_id") or "").strip()
    if not base:
        raise ValueError("speech is missing record_id/base_chunk_id")
    sitting_date = str(speech.get("sitting_date") or "").strip()
    if not _DATE_RE.fullmatch(sitting_date):
        raise ValueError(f"speech has invalid sitting_date: {sitting_date!r}")
    title = str(speech.get("debate_title") or "European Parliament debate")
    stance = str(speech.get("stance") or "speech")
    activity_id = str(speech.get("activity_id") or "")
    party = str(speech.get("party") or "").strip()
    party_slug = re.sub(r"[^a-z0-9]+", "-", party.casefold()).strip("-")
    party_id = f"ep-{party_slug}" if party_slug else ""
    chunks: List[MemoryChunk] = []
    for index, piece in enumerate(pieces, start=1):
        indexed_text = f"{prefix} {piece.text}".strip()
        metadata = {
            "chamber": CHAMBER,
            "sitting_date": sitting_date,
            "session_date": sitting_date,
            "session_id": f"europarl-{sitting_date}",
            "speech_id": f"epar-{activity_id}" if activity_id else "",
            "turn_index": 0,
            "session_title": title,
            "source": SOURCE,
            "source_url": str(speech.get("source_url")
                              or speech.get("source_uri") or ""),
            "activity_id": str(speech.get("activity_id") or ""),
            "debate_title": title,
            "original_language": str(
                speech.get("original_language") or ""),
            "text_language": str(
                speech.get("text_language")
                or speech.get("original_language") or ""),
            "preferred_language": str(
                speech.get("preferred_language") or ""),
            "speaker_name": str(speech.get("speaker_name") or ""),
            "speaker_role": "MEP",
            "speaker_id": f"ep-{speech.get('person_id', '')}",
            "party": party,
            "party_id": party_id,
            "party_source": "europarl" if party else "",
            # Both spellings are used by existing archives and the bound
            # ``search_persona_memory`` filter, so keep them in sync.
            "political_party": party,
            "speaker_party": party,
            "ep_person_id": str(speech.get("person_id") or ""),
            "is_presiding": False,
            "parent_chunk_id": base,
            "sub_chunk_index": index,
            "sub_chunk_count": len(pieces),
            "word_count": piece.word_count,
            "indexed_word_count": len(indexed_text.split()),
            "chunk_method": "sentence-window-v1",
            "target_words": int(target_words),
            "overlap_words": int(overlap_words),
            "context_prefix": prefix,
            "pipeline_version": PIPELINE_VERSION,
            "corpus_schema": PIPELINE_VERSION,
        }
        chunks.append(MemoryChunk(
            chunk_id=_chunk_id(base, index),
            agent_id=agent_id,
            topic=title,
            stance=stance,
            text=indexed_text,
            metadata=metadata,
        ))
    return chunks


def chunks_for_speeches(
    speeches: Sequence[Dict[str, Any]], agent_id: str, *,
    target_words: int = 160, overlap_words: int = 30,
    min_words: int = 35, max_words: int = 200,
) -> List[MemoryChunk]:
    chunks: List[MemoryChunk] = []
    seen: set[str] = set()
    for speech in speeches:
        for chunk in chunks_for_speech(
                speech, agent_id, target_words=target_words,
                overlap_words=overlap_words, min_words=min_words,
                max_words=max_words):
            if chunk.chunk_id in seen:
                raise ValueError(
                    f"duplicate chunk_id generated: {chunk.chunk_id!r}")
            seen.add(chunk.chunk_id)
            chunks.append(chunk)
    return chunks


def _write_stance_archive(store_path: Path, chunks: Sequence[MemoryChunk]) -> Path:
    """Keep a recovery copy beside the agent's Qdrant store."""
    stance_dir = store_path.parent / "stances"
    target = stance_dir / "europarl-api-v2.json"
    with _archive_lock(target):
        existing: Dict[str, Dict[str, Any]] = {}
        if target.is_file():
            try:
                payload = json.loads(target.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                payload = []
            for item in payload if isinstance(payload, list) else []:
                if isinstance(item, dict) and item.get("chunk_id"):
                    existing[str(item["chunk_id"])] = item
        for chunk in chunks:
            existing[chunk.chunk_id] = chunk.model_dump()
        _write_json_atomic(target, list(existing.values()))
    return target


def _persona_anchor(display_name: str, party: str, first_date: str,
                    last_date: str) -> str:
    group = f" ({party})" if party else ""
    span = (f" from {first_date} to {last_date}"
            if first_date and last_date else "")
    return (f"{display_name} is a Member of the European Parliament{group}; "
            f"speaks from their official EP record{span}.")


def _persona_metadata(agent_id: str, display_name: str, person_id: str,
                      party: str, speech_count: int, first_date: str,
                      last_date: str) -> Dict[str, Any]:
    return {
        "type": "agent-workflow-node",
        "agent_id": agent_id,
        "display_name": display_name,
        "title": display_name,
        "role": "MEP",
        "pipeline": "europarl",
        "model": "default",
        "temperature": 0.6,
        "tags": ["persona", "persona/politician", "corpus/europarl"],
        "source": SOURCE,
        "ep_person_id": person_id,
        "chamber": CHAMBER,
        "speech_count": int(speech_count),
        "date_range": (f"{first_date}..{last_date}"
                       if first_date and last_date else ""),
        "persona_anchor": _persona_anchor(
            display_name, party, first_date, last_date),
        "generated_at": _now(),
    }


def _persona_body(display_name: str, person_id: str, party: str,
                  first_date: str, last_date: str) -> str:
    group = f" ({party})" if party else ""
    span = (f" from {first_date} to {last_date}"
            if first_date and last_date else "")
    return (
        f"You are **{display_name}**, speaking in the first person as a "
        f"Member of the European Parliament{group}. Your official European "
        f"Parliament record for this workspace covers speeches{span} "
        f"(EP person id {person_id}).\n\n"
        "Use your retrieved `epar-*` records as evidence: quote the "
        "substance, date and debate when relevant, and never invent a "
        "speech, vote, date or position that the retrieved record does not "
        "state. You may answer in the language of the topic; translate "
        "Greek records when the conversation is in English. Do not claim "
        "to be the real person or present generated text as an official "
        "statement."
    )


def _write_markdown_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp",
        text=True)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise


def _split_frontmatter(text: str) -> Tuple[Dict[str, Any], str, bool]:
    lines = text.splitlines(keepends=True)
    if not lines or lines[0].strip() != "---":
        return {}, text, False
    for index in range(1, len(lines)):
        if lines[index].strip() == "---":
            raw = "".join(lines[1:index])
            body = "".join(lines[index + 1:]).lstrip("\n")
            try:
                metadata = yaml.safe_load(raw) or {}
            except yaml.YAMLError:
                metadata = {}
            return (metadata if isinstance(metadata, dict) else {},
                    body, True)
    return {}, text, False


def _write_persona_card(path: Path, metadata: Dict[str, Any], body: str,
                        *, preserve_body: bool = False) -> Path:
    """Write a frontmatter persona card; preserve a curated body if asked."""
    final_metadata = dict(metadata)
    final_body = body
    if preserve_body and path.is_file():
        try:
            existing_text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            existing_text = ""
        existing_meta, existing_body, has_frontmatter = _split_frontmatter(
            existing_text)
        if has_frontmatter:
            final_metadata = {**existing_meta, **final_metadata}
            if existing_body.strip():
                final_body = existing_body
    frontmatter = yaml.safe_dump(
        final_metadata, sort_keys=False, allow_unicode=True).rstrip()
    text = f"---\n{frontmatter}\n---\n\n{final_body.strip()}\n"
    _write_markdown_atomic(path, text)
    return path


def _write_project_sidecar(project: Path, result: Dict[str, Any],
                           chunks: Sequence[MemoryChunk]) -> Path:
    """Write the project's JSON provenance inventory."""
    path = project / "personas" / f"{result.get('agent_id', 'agent')}.json"
    payload = {
        "schema": "europarl-ingest/v1",
        "generated_at": _now(),
        "agent_id": result.get("agent_id"),
        "display_name": result.get("display_name"),
        "user_id": result.get("user_id"),
        "person_id": result.get("person_id"),
        "project_dir": str(project),
        "raw_jsonl": result.get("raw_jsonl"),
        "store": result.get("store"),
        "project_store": result.get("project_store"),
        "project_stored": result.get("project_stored"),
        "project_staged": result.get("project_staged"),
        "embedding_model": result.get("embedding_model"),
        "collection": result.get("collection"),
        "speeches": result.get("speeches"),
        "chunks": result.get("chunks"),
        "chunks_indexed": result.get("chunks_indexed"),
        "stored": result.get("stored"),
        "staged": result.get("staged"),
        "searchable": result.get("searchable"),
        "date_range": [result.get("first_date"), result.get("last_date")],
        "languages": result.get("languages") or [],
        "persona_md": result.get("persona_md"),
        "agent_md": result.get("agent_md"),
        "persona_anchor": result.get("persona_anchor"),
        "chunk_ids": [chunk.chunk_id for chunk in chunks[:100]],
        "chunk_ids_truncated": len(chunks) > 100,
    }
    _write_json_atomic(path, payload)
    return path


def _next_staged_command(user_id: str, agent_id: str,
                         staged_path: Path) -> str:
    return (
        "venv/bin/python scripts/ingest_europarl_staged.py "
        f"--user {shlex.quote(user_id)} --agent {shlex.quote(agent_id)} "
        f"--chunks {shlex.quote(staged_path.as_posix())}")


def _merge_chunks_into_store(
    store_path: Path, agent_id: str, chunks: Sequence[MemoryChunk],
    settings: RagSettings, batch_size: int,
) -> Tuple[int, int]:
    """Merge chunks into one embedded store and return (merged, total)."""
    store = PersonaMemoryStore(store_path, settings=settings)
    try:
        merged = store.merge_agent(
            agent_id, chunks, batch_size=max(1, int(batch_size)))
        total = store.count(agent_id=agent_id)
    finally:
        store.close()
    return int(merged), int(total)


def ingest_europarl_speaker(
    *,
    agent_id: str,
    person_id: str,
    project_dir: Path | str = "",
    user_id: str = "",
    date_start: str = "",
    date_end: str = "",
    original_language: str = "",
    prefer_language: str = "el",
    display_name: str = "",
    refresh: bool = False,
    batch_size: int = 64,
    max_speeches: int = 0,
    client: Optional[EuroparlApiClient] = None,
    store: Optional[PersonaMemoryStore] = None,
    settings: Optional[RagSettings] = None,
    write_store: bool = True,
    write_project_store: bool = True,
    index_for_search: bool = True,
    search_catalog_path: Optional[Path] = None,
    search_export_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Fetch, cache, chunk and index one MEP's EP speeches.

    A human/Greek name is accepted as ``agent_id`` and normalized to a stable
    ``<latin_snake>_agent`` id; the original is kept as ``display_name``.
    New speakers get project and canonical persona cards, a project store at
    ``<project>/rag/qdrant`` and the per-agent store read by
    ``search_persona_memory``.
    """
    raw_agent_id = str(agent_id or "").strip()
    if not raw_agent_id:
        raise ValueError("agent_id must not be blank")
    normalized_agent = normalize_agent_id(raw_agent_id)
    agent_id = _validate_id(normalized_agent, "agent_id")
    display = (display_name_for(raw_agent_id, display_name)
               or agent_id)
    person_id = str(person_id or "").strip()
    if not person_id.isdigit():
        raise ValueError("person_id must be the numeric EP person id")
    preferred = str(prefer_language or "").strip().lower()
    strict_language = str(original_language or "").strip().lower()
    _persist_ingest("europarl_ingest_start", {
        "agent_id": agent_id,
        "display_name": display,
        "person_id": person_id,
        "user_id": user_id,
        "date_start": date_start,
        "date_end": date_end,
        "prefer_language": preferred,
        "max_speeches": max_speeches,
    })

    project_text = str(project_dir or "").strip()
    project = (Path(project_text).expanduser().resolve()
               if project_text else default_project_dir(user_id))
    raw_dir = project / "raw" / "europarl"
    raw_dir.mkdir(parents=True, exist_ok=True)
    raw_name = (f"{agent_id}_sample.jsonl" if max_speeches
                else f"{agent_id}.jsonl")
    raw_path = raw_dir / raw_name
    manifest_path = raw_dir / f"{agent_id}_ingest.json"

    owns_client = client is None
    client = client or EuroparlApiClient(cache_dir=raw_dir)
    try:
        cache_key = f"{agent_id}_cache"
        if strict_language:
            cache_key = f"{cache_key}_orig_{strict_language}"
        if preferred:
            cache_key = f"{cache_key}_pref_{preferred}"
        speeches = list(client.iter_speeches(
            person_id, date_start=date_start, date_end=date_end,
            original_language=strict_language,
            prefer_language=preferred,
            # Keep the reusable cache separate from the raw export below so
            # a date-scoped ingest cannot truncate the cache.
            cache_key=cache_key,
            refresh=refresh, max_speeches=max_speeches))
    finally:
        if owns_client:
            client.close()

    if not speeches:
        _persist_ingest("europarl_ingest_complete", {
            "agent_id": agent_id, "person_id": person_id,
            "speeches": 0, "chunks": 0, "searchable": False,
            "user_id": user_id,
        })
        return {
            "ok": True,
            "agent_id": agent_id,
            "display_name": display,
            "person_id": person_id,
            "speeches": 0,
            "speeches_downloaded": 0,
            "chunks": 0,
            "chunks_indexed": 0,
            "oldest_date": "",
            "newest_date": "",
            "searchable": False,
            "staged": False,
            "raw_jsonl": str(raw_path),
            "message": "No dated European Parliament speeches matched.",
        }

    chunks = chunks_for_speeches(speeches, agent_id)
    # The Screen-2 detail pane can read the full EP speech from this durable
    # raw file; the FTS row itself only carries an overlapping chunk.
    for chunk in chunks:
        chunk.metadata["source_path"] = str(raw_path)
    _write_jsonl_atomic(raw_path, speeches)

    resolved_user = resolve_user_id(project, user_id)
    store_path = agent_store_path_for(project, resolved_user, agent_id)
    project_store = project_store_path_for(project)
    settings = settings or RagSettings.from_env()
    first_date = min(str(row.get("sitting_date") or "")
                     for row in speeches)
    last_date = max(str(row.get("sitting_date") or "")
                    for row in speeches)
    party = next((str(row.get("party") or "").strip()
                  for row in speeches if str(row.get("party") or "").strip()),
                 "")
    anchor = _persona_anchor(display, party, first_date, last_date)
    metadata = _persona_metadata(
        agent_id, display, person_id, party, len(speeches),
        first_date, last_date)
    body = _persona_body(display, person_id, party, first_date, last_date)

    project_md = project / "personas" / f"{agent_id}.md"
    project_json = project / "personas" / f"{agent_id}.json"
    agent_md = (_user_library_dir(project, resolved_user)
                / agent_id / "agent.md")
    _write_persona_card(project_md, metadata, body)
    agent_md_created = False
    agent_md_updated = False
    if not agent_md.exists():
        _write_persona_card(agent_md, metadata, body)
        agent_md_created = True
    else:
        # Update a card this pipeline created on an earlier partial ingest,
        # but never rewrite a curated persona from another corpus.
        try:
            existing_meta, _existing_body, has_frontmatter = (
                _split_frontmatter(
                    agent_md.read_text(encoding="utf-8", errors="replace")))
        except OSError:
            existing_meta, has_frontmatter = {}, False
        if has_frontmatter and (
                existing_meta.get("source") == SOURCE
                or existing_meta.get("pipeline") == "europarl"):
            # This card is generated EP scaffolding, not a curated persona
            # from another corpus; update its body with the full date range.
            _write_persona_card(agent_md, metadata, body)
            agent_md_updated = True

    base_result: Dict[str, Any] = {
        "ok": True,
        "agent_id": agent_id,
        "display_name": display,
        "user_id": resolved_user,
        "person_id": person_id,
        "project_dir": str(project),
        "raw_jsonl": str(raw_path),
        "speeches": len(speeches),
        "speeches_downloaded": len(speeches),
        "chunks": len(chunks),
        "chunks_indexed": 0,
        "first_date": first_date,
        "last_date": last_date,
        "oldest_date": first_date,
        "newest_date": last_date,
        "date_range": f"{first_date}..{last_date}",
        "languages": sorted({
            str(row.get("original_language") or "")
            for row in speeches if row.get("original_language")}),
        "text_languages": sorted({
            str(row.get("text_language") or "")
            for row in speeches if row.get("text_language")}),
        "preferred_language": preferred,
        "original_language_filter": strict_language,
        "store": str(store_path),
        "project_store": str(project_store),
        "embedding_model": settings.embedding_model,
        "collection": settings.collection,
        "persona_md": str(project_md),
        "agent_md": str(agent_md),
        "agent_md_created": agent_md_created,
        "agent_md_updated": agent_md_updated,
        "persona_anchor": anchor,
        "searchable": False,
        "stored": 0,
        "staged": False,
        "project_stored": 0,
        "project_staged": False,
        "search_indexed": False,
        "search_export": "",
        "search_catalog": "",
        "search_indexed_speeches": 0,
    }

    if index_for_search:
        try:
            from ..search.europarl import append_europarl_speeches
            search_result = append_europarl_speeches(
                speeches,
                agent_id=agent_id,
                source_path=str(raw_path),
                catalog_path=search_catalog_path,
                export_path=search_export_path,
            )
            base_result.update({
                "search_indexed": bool(
                    search_result.get("ok")
                    and not search_result.get("catalog_missing")),
                "search_export": search_result.get("export", ""),
                "search_catalog": search_result.get("catalog", ""),
                "search_indexed_speeches": int(
                    search_result.get("indexed") or 0),
                "search_chunk_count": search_result.get("chunk_count"),
                "search_speech_count": search_result.get("speech_count"),
            })
            if search_result.get("catalog_missing"):
                base_result["search_error"] = (
                    "search catalogue not found; EP rows were written to "
                    "the durable export for the next index build")
        except Exception as exc:  # noqa: BLE001 — Qdrant result still valid
            base_result["search_error"] = f"{type(exc).__name__}: {exc}"

    def finish() -> Dict[str, Any]:
        base_result["chunks_indexed"] = int(base_result.get("stored") or 0)
        base_result["project_sidecar"] = str(
            _write_project_sidecar(project, base_result, chunks))
        base_result["persona_json"] = str(project_json)
        _write_json_atomic(manifest_path, base_result)
        _persist_ingest("europarl_ingest_complete", {
            "agent_id": agent_id,
            "person_id": person_id,
            "user_id": user_id,
            "speeches": base_result.get("speeches"),
            "speeches_downloaded": base_result.get("speeches_downloaded"),
            "chunks": len(chunks),
            "stored": base_result.get("stored"),
            "staged": base_result.get("staged", False),
            "searchable": base_result.get("searchable"),
            "search_indexed": base_result.get("search_indexed"),
            "reason": base_result.get("reason", ""),
            "raw_jsonl": str(raw_path),
        })
        return base_result

    if not write_store or not chunks:
        return finish()

    # Project-scoped store: the artifact required by the research project.
    if write_project_store and project_store.resolve() != store_path.resolve():
        if store_is_locked(project_store):
            project_staged = raw_dir / f"{agent_id}_project_staged.jsonl"
            _write_jsonl_atomic(
                project_staged, [chunk.model_dump() for chunk in chunks])
            base_result.update({
                "project_staged": True,
                "project_staged_chunks": str(project_staged),
                "project_reason": (
                    "the project Qdrant store is open in another process"),
            })
        else:
            project_merged, project_total = _merge_chunks_into_store(
                project_store, agent_id, chunks, settings, batch_size)
            project_stance = _write_stance_archive(project_store, chunks)
            base_result.update({
                "project_stored": project_merged,
                "project_stored_total": project_total,
                "project_staged": False,
                "project_stance_archive": str(project_stance),
            })

    # Per-agent store: what search_persona_memory and the Studio read.
    if store is None and store_is_locked(store_path):
        staged_path = raw_dir / f"{agent_id}_staged.jsonl"
        _write_jsonl_atomic(staged_path,
                            [chunk.model_dump() for chunk in chunks])
        base_result.update({
            "stored": 0,
            "staged": True,
            "staged_chunks": str(staged_path),
            "searchable": False,
            "reason": "the embedded Qdrant store is open in another process",
            "next_command": _next_staged_command(
                resolved_user, agent_id, staged_path),
            "hint": ("Stop the Studio process holding this agent's store, "
                     "then run next_command.  Raw records, persona cards and "
                     "the project artifacts are already saved."),
        })
        return finish()

    if store is None:
        merged, stored = _merge_chunks_into_store(
            store_path, agent_id, chunks, settings, batch_size)
        stance_path = _write_stance_archive(store_path, chunks)
    else:
        merged = store.merge_agent(
            agent_id, chunks, batch_size=max(1, int(batch_size)))
        stored = store.count(agent_id=agent_id)
        stance_path = _write_stance_archive(store_path, chunks)
    base_result.update({
        "stored": int(merged),
        "stored_total": int(stored),
        "staged": False,
        "searchable": bool(int(stored) > 0),
        "stance_archive": str(stance_path),
    })
    if project_store.resolve() == store_path.resolve():
        base_result["project_stored"] = int(merged)
        base_result["project_stored_total"] = int(stored)
    return finish()
