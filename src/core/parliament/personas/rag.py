"""Prepare one private RAG payload per corpus persona.

The corpus RAG export assigns every chunk to ``parliament-plenary`` or to
``speaker:<author_id>``. A persona may only retrieve its own record, so this
module rewrites each chunk's ``agent_id`` to the persona id, validates the
result as a ``MemoryChunk``, and writes one JSON array per persona plus
batched ingestion files. Nothing is shared between personas.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

from ...rag.schemas import MemoryChunk
from ..corpus.models import utc_now

SCHEMA_VERSION = "persona-rag-v1"


def _load_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    if not path.is_file():
        return
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def load_json(path: Path, default: Any = None) -> Any:
    if not Path(path).is_file():
        return default
    return json.loads(Path(path).read_text(encoding="utf-8"))


def prepare_persona_rag(
    corpus_root: Path,
    roster: Sequence[Dict[str, Any]],
    author_map: Dict[str, str],
    *,
    out_dir: Path,
    agent_ids: Optional[Sequence[str]] = None,
    limit: Optional[int] = None,
    batch_size: int = 20000,
    max_chunks_per_persona: int = 0,
) -> Dict[str, Any]:
    """Write private per-persona RAG arrays and ingestion batches."""
    wanted = set(agent_ids or [])
    selected = [
        entry for entry in roster
        if entry.get("tier") == "full"
        and (not wanted or entry.get("agent_id") in wanted)
    ]
    selected.sort(key=lambda entry: (
        -int(entry.get("rag_chunks") or 0),
        -int(entry.get("speech_turns") or 0),
        str(entry.get("agent_id"))))
    if limit is not None:
        selected = selected[:max(0, int(limit))]
    by_agent = {
        str(entry.get("agent_id")): entry for entry in selected}
    author_to_agent = {
        str(author_id): str(agent_id)
        for author_id, agent_id in author_map.items()
        if str(agent_id) in by_agent
    }
    per_persona: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    seen_hashes: Dict[str, set] = defaultdict(set)
    skipped_unknown = skipped_duplicate = skipped_invalid = 0
    batch_rows: List[Dict[str, Any]] = []
    batches: List[Dict[str, Any]] = []
    batch_agents: Counter = Counter()
    out_dir = Path(out_dir)
    batches_dir = out_dir / "batches"
    personas_dir = out_dir / "personas"
    batches_dir.mkdir(parents=True, exist_ok=True)
    personas_dir.mkdir(parents=True, exist_ok=True)
    batch_index = 0

    def flush_batch() -> None:
        nonlocal batch_index, batch_rows, batch_agents
        if not batch_rows:
            return
        batch_index += 1
        path = batches_dir / f"batch_{batch_index:04d}.json"
        path.write_text(json.dumps(
            batch_rows, ensure_ascii=False, separators=(",", ":")) + "\n",
            encoding="utf-8")
        batches.append({
            "path": str(path),
            "chunks": len(batch_rows),
            "agents": len(batch_agents),
        })
        batch_rows = []
        batch_agents = Counter()

    for row in _load_jsonl(Path(corpus_root) / "exports" / "rag"
                           / "chunks.jsonl"):
        metadata = dict(row.get("metadata") or {})
        speaker_id = str(metadata.get("speaker_id") or "")
        agent_id = author_to_agent.get(speaker_id)
        if agent_id is None:
            skipped_unknown += 1
            continue
        text = str(row.get("text") or "")
        if not text:
            skipped_invalid += 1
            continue
        digest = str(metadata.get("text_sha256") or hashlib.sha256(
            text.encode("utf-8")).hexdigest().upper())
        if digest in seen_hashes[agent_id]:
            skipped_duplicate += 1
            continue
        seen_hashes[agent_id].add(digest)
        payload = {
            "chunk_id": str(row.get("chunk_id") or ""),
            "agent_id": agent_id,
            "topic": str(row.get("topic") or "Κοινοβουλευτική συζήτηση"),
            "stance": str(row.get("stance") or "speech"),
            "text": text,
            "metadata": {
                **metadata,
                "source": metadata.get("source")
                or "hellenic-parliament-plenary",
                "canonical_author_id": str(
                    (by_agent[agent_id].get("author_id")) or ""),
                "source_author_id": speaker_id,
                "corpus_schema": "parliament-corpus-v1",
            },
        }
        try:
            MemoryChunk.model_validate(payload)
        except Exception:  # noqa: BLE001 — invalid corpus rows are skipped
            skipped_invalid += 1
            continue
        per_persona[agent_id].append(payload)

    for agent_id, rows in per_persona.items():
        if max_chunks_per_persona > 0:
            rows = rows[:max_chunks_per_persona]
            per_persona[agent_id] = rows
        path = personas_dir / f"{agent_id}.json"
        path.write_text(json.dumps(
            rows, ensure_ascii=False, separators=(",", ":")) + "\n",
            encoding="utf-8")
        for row in rows:
            batch_rows.append(row)
            batch_agents[agent_id] += 1
            if len(batch_rows) >= batch_size:
                flush_batch()
    flush_batch()

    personas = []
    for entry in selected:
        agent_id = str(entry.get("agent_id"))
        rows = per_persona.get(agent_id, [])
        personas.append({
            "agent_id": agent_id,
            "display_name": entry.get("display_name"),
            "speech_turns": int(entry.get("speech_turns") or 0),
            "expected_chunks": int(entry.get("rag_chunks") or 0),
            "chunks": len(rows),
            "path": str(personas_dir / f"{agent_id}.json"),
        })
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": utc_now(),
        "corpus_root": str(Path(corpus_root)),
        "personas": personas,
        "batches": batches,
        "total_personas": len(personas),
        "total_chunks": sum(item["chunks"] for item in personas),
        "skipped_unknown_speaker": skipped_unknown,
        "skipped_duplicate": skipped_duplicate,
        "skipped_invalid": skipped_invalid,
        "isolation": {
            "mode": "per-persona",
            "agent_id_rewritten": True,
            "shared_chunks": 0,
        },
    }
    (out_dir / "manifest.json").write_text(json.dumps(
        manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")
    return manifest
