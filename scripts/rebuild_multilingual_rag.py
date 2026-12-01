#!/usr/bin/env python
"""Rebuild persona memory with bge-m3 and sentence-aware fine chunks.

The old stores were built for MiniLM (384-d) or Granite (768-d) and contain
whole-speech chunks that dilute retrieval.  This CLI:

1. refuses to run while the studio holds the embedded-Qdrant lock on 7860;
2. backs up each selected agent's ``rag/qdrant`` and ``rag/stances`` by
   moving them aside (the backup stays on disk; nothing is deleted);
3. re-chunks every persona transcript source with the sentence-aware
   packer in ``talos_src.core.rag.chunking``;
4. ingests the sub-chunks into a fresh per-agent store with
   ``BAAI/bge-m3`` and prints chunks/sec progress;
5. runs an English cross-lingual query against two or three Greek MP
   collections and reports the top passages, scores and word counts.

The store is per agent, not per project: ``data/users/<user>/agents/<id>/
rag/qdrant``.  The script therefore rebuilds the collections of the agents
bound to the active project's research vault, while preserving the
``agent_id`` isolation boundary.

Usage:
    venv/bin/python scripts/rebuild_multilingual_rag.py --user Panos \
        --project assembly_deliberation
    venv/bin/python scripts/rebuild_multilingual_rag.py --user Panos \
        --agents kyriakos_mitsotakis_agent,alexis_tsipras_agent --limit 2
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import os
import shutil
import socket
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

PROJECT_ROOT = Path(__file__).resolve().parent.parent

_spec = importlib.util.spec_from_file_location(
    "talos_src", PROJECT_ROOT / "src" / "__init__.py",
    submodule_search_locations=[str(PROJECT_ROOT / "src")],
)
talos_src = importlib.util.module_from_spec(_spec)
sys.modules["talos_src"] = talos_src
_spec.loader.exec_module(talos_src)

from talos_src import paths  # noqa: E402

paths.bind_engine_paths()

try:  # .env holds the LLM/HF keys; a missing file is not fatal for this CLI.
    from src.config import config as engine_config  # noqa: E402

    engine_config.load_env()
except Exception:  # noqa: BLE001
    engine_config = None

from talos_src.core.rag.chunking import (  # noqa: E402
    DEFAULT_MAX_WORDS,
    DEFAULT_MIN_WORDS,
    DEFAULT_OVERLAP_WORDS,
    DEFAULT_TARGET_WORDS,
    chunk_memory_chunks,
)
from talos_src.core.rag.embeddings import embedding_dimension  # noqa: E402
from talos_src.core.rag.ingest import IngestError, ingest_file  # noqa: E402
from talos_src.core.rag.schemas import MemoryChunk  # noqa: E402
from talos_src.core.rag.service import consult  # noqa: E402
from talos_src.core.rag.settings import RagSettings  # noqa: E402
from talos_src.core.rag.vector_store import (  # noqa: E402
    agent_stances_path,
    agent_store_path,
    get_store,
    reset_stores,
)

LOG = logging.getLogger("rebuild_multilingual_rag")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _export_rag_env(env_file: Path) -> None:
    """Mirror app.py: export TALOS_RAG_* from .env without overriding shell."""
    try:
        lines = env_file.read_text(encoding="utf-8").splitlines()
    except OSError:
        return
    for line in lines:
        line = line.strip()
        if not line.startswith("TALOS_RAG_") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip())


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")
    os.replace(temporary, path)


def _atomic_chunks(path: Path, chunks: Sequence[MemoryChunk]) -> None:
    """Compact per-agent payload; these files can hold tens of thousands."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps([chunk.model_dump() for chunk in chunks],
                   ensure_ascii=False, separators=(",", ":")) + "\n",
        encoding="utf-8")
    os.replace(temporary, path)


def _port_open(host: str, port: int, timeout: float = 1.0) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _resolve_project_vault(user: str, project: str) -> Path:
    if engine_config is None:
        raise RuntimeError("the engine configuration could not be loaded")
    from src.config import resolve_project_dir

    return (resolve_project_dir(user, project)
            / "Verse" / "02.research_vault")


def _project_agent_ids(vault: Path) -> List[str]:
    from talos_src.core.vault.agents import load_agents

    return sorted(agent.agent_id for agent in load_agents(vault))


def _split_ids(raw: str) -> List[str]:
    return [item.strip() for item in (raw or "").split(",") if item.strip()]


def _select_agents(args: argparse.Namespace,
                   source_files: Dict[str, Path]) -> List[str]:
    if getattr(args, "agents_file", ""):
        path = Path(args.agents_file).expanduser()
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except OSError as exc:
            raise ValueError(f"cannot read --agents-file {path}: {exc}")
        selected: List[str] = []
        for line in lines:
            agent_id = line.strip()
            if agent_id and not agent_id.startswith("#") \
                    and agent_id not in selected:
                selected.append(agent_id)
        missing = [agent for agent in selected
                   if agent not in source_files]
        if missing:
            raise ValueError(
                "no persona source for: " + ", ".join(sorted(missing)))
        if not selected:
            raise ValueError(f"--agents-file is empty: {path}")
    elif args.agents:
        selected = _split_ids(args.agents)
        missing = [agent for agent in selected
                   if agent not in source_files]
        if missing:
            raise ValueError(
                "no persona source for: " + ", ".join(sorted(missing)))
    elif args.all_personas:
        selected = sorted(source_files)
    else:
        vault = _resolve_project_vault(args.user, args.project)
        if not vault.is_dir():
            raise ValueError(f"project vault not found: {vault}")
        selected = [agent for agent in _project_agent_ids(vault)
                    if agent in source_files]
        if not selected:
            raise ValueError(
                f"no persona sources for the agents bound to {vault}; "
                "use --agents or --all-personas")

    excluded = set(_split_ids(args.exclude))
    selected = [agent for agent in selected if agent not in excluded]
    if args.limit:
        selected = selected[:max(0, int(args.limit))]
    if not selected:
        raise ValueError("no agents selected")
    return selected


def _load_source_chunks(path: Path) -> List[MemoryChunk]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise IngestError(f"could not read {path}: {exc}") from exc
    if not isinstance(payload, list) or not payload:
        raise IngestError(f"{path} must be a non-empty JSON array")
    return [MemoryChunk.model_validate(item) for item in payload]


def _backup_agent(user: str, agent_id: str, backup_root: Path,
                  *, dry_run: bool) -> Dict[str, Any]:
    """Move the old store and stance archive out of the active path.

    ``shutil.move`` is used rather than copy+delete: the backup lives on the
    same filesystem, so the old vectors leave the active path atomically and
    remain recoverable.  When a previous failed run already created this
    agent's backup, the current (possibly partial) store gets a timestamped
    sibling instead of overwriting the good backup.
    """
    destination_root = backup_root / "agents" / agent_id
    moved: List[Dict[str, str]] = []
    for label, source in (("qdrant", agent_store_path(user, agent_id)),
                          ("stances", agent_stances_path(user, agent_id))):
        if not source.exists():
            continue
        destination = destination_root / label
        if destination.exists():
            destination = destination_root / f"{label}-{int(time.time())}"
        moved.append({
            "label": label,
            "source": str(source),
            "destination": str(destination),
        })
        if not dry_run:
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(source), str(destination))
    LOG.info("[backup] %s: %s", agent_id,
             ", ".join(item["label"] for item in moved) or "nothing to move")
    return {"root": str(destination_root), "moved": moved}


class _ChunkProgress:
    """Log chunks/sec and an ETA at most every five seconds."""

    def __init__(self, agent_id: str, total: int) -> None:
        self.agent_id = agent_id
        self.total = total
        self.started = time.perf_counter()
        self.last = 0.0

    def __call__(self, agent_id: str, done: int, total: int) -> None:
        now = time.perf_counter()
        if done < total and now - self.last < 5.0:
            return
        elapsed = max(now - self.started, 1e-9)
        rate = done / elapsed
        eta = (total - done) / rate if rate > 0 else 0.0
        LOG.info("[ingest] %s %d/%d chunks  %.2f chunks/s  ETA %.0fs",
                 agent_id, done, total, rate, eta)
        self.last = now


def _word_stats(chunks: Sequence[MemoryChunk]) -> Dict[str, Any]:
    counts = sorted(len(chunk.text.split()) for chunk in chunks)
    content = sorted(int(chunk.metadata.get("word_count")
                         or len(chunk.text.split())) for chunk in chunks)
    if not counts:
        return {"count": 0}
    return {
        "count": len(counts),
        "min": counts[0],
        "median": counts[len(counts) // 2],
        "max": counts[-1],
        "content_min": content[0],
        "content_median": content[len(content) // 2],
        "content_max": content[-1],
    }


def _verify_agent(user: str, agent_id: str, query: str,
                  settings: RagSettings) -> Dict[str, Any]:
    store = get_store(agent_store_path(user, agent_id))
    context = consult(user_id=user, agent_id=agent_id, query=query,
                      settings=settings)
    chunks = [{
        "chunk_id": chunk.chunk_id,
        "score": round(float(chunk.score), 4),
        "word_count": len(chunk.text.split()),
        "text": chunk.text[:500],
    } for chunk in context.chunks[:2]]
    return {
        "agent_id": agent_id,
        "used": context.used,
        "reason": context.reason,
        "memory_count": context.memory_count,
        "scores": [chunk["score"] for chunk in chunks],
        "chunks": chunks,
        "store": store.stats(),
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rebuild_multilingual_rag",
        description="Rebuild per-agent persona memory with BAAI/bge-m3 and "
                    "sentence-aware 160-word chunks.")
    parser.add_argument("--user", required=True, help="user id, e.g. Panos")
    parser.add_argument("--project", default="assembly_deliberation",
                        help="active project whose vault binds the personas")
    parser.add_argument("--agents", default="",
                        help="comma-separated agent ids (default: project-bound)")
    parser.add_argument("--agents-file", default="",
                        help="file with one agent id per line; overrides "
                             "--agents and --all-personas")
    parser.add_argument("--all-personas", action="store_true",
                        help="rebuild every persona payload, not just the project")
    parser.add_argument("--exclude", default="",
                        help="comma-separated agent ids to skip")
    parser.add_argument("--limit", type=int, default=0,
                        help="keep only the first N selected agents")
    parser.add_argument("--source-root", default="",
                        help="persona JSON directory "
                             "(default: data/parliament_corpus/personas/rag/personas)")
    parser.add_argument("--out-root", default="",
                        help="where re-chunked payloads and state are written "
                             "(default: data/parliament_corpus/personas/rag/bge_m3)")
    parser.add_argument("--backup-root", default="",
                        help="where old stores are moved "
                             "(default: data/backups/rag_bge_m3_<timestamp>)")
    parser.add_argument("--model", default="BAAI/bge-m3")
    parser.add_argument("--collection", default="persona_memory")
    parser.add_argument("--embedding-dim", type=int, default=0,
                        help="override the detected dimension (default: model table)")
    parser.add_argument("--min-score", type=float, default=0.35,
                        help="consult relevance floor (default: 0.35)")
    parser.add_argument("--target-words", type=int,
                        default=DEFAULT_TARGET_WORDS)
    parser.add_argument("--overlap-words", type=int,
                        default=DEFAULT_OVERLAP_WORDS)
    parser.add_argument("--min-words", type=int, default=DEFAULT_MIN_WORDS)
    parser.add_argument("--max-words", type=int, default=DEFAULT_MAX_WORDS)
    parser.add_argument("--batch-size", type=int, default=32,
                        help="chunks embedded per batch (default: 32)")
    parser.add_argument("--query", default=(
        "school heating deficit and public infrastructure delays"))
    parser.add_argument("--verify-agents", default="",
                        help="comma-separated agents for the English query "
                             "(default: first 3 selected)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument(
        "--skip-server-check", action="store_true",
        help="staging only: the store root is separate from the studio's; "
             "the single-writer check is skipped")
    parser.add_argument("--dry-run", action="store_true",
                        help="chunk and report, but do not move or ingest")
    parser.add_argument("--force", action="store_true",
                        help="rebuild agents already marked indexed")
    parser.add_argument("--no-context-prefix", action="store_true",
                        help="do not prepend [Speaker: ... | Date: ...]")
    parser.add_argument("--strict", action="store_true",
                        help="exit 1 when a verification query is not retrieved")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        stream=sys.stderr,
    )

    if args.skip_server_check:
        LOG.warning("server check skipped; ingest only into a separate "
                    "staging store root")
    elif _port_open(args.host, args.port):
        LOG.error("port %d is open: stop the studio before rebuilding "
                  "(embedded Qdrant is single-writer)", args.port)
        print(json.dumps({
            "ok": False,
            "error": f"studio is listening on {args.host}:{args.port}; "
                     "stop it before rebuilding",
        }))
        return 2

    source_root = Path(args.source_root) if args.source_root else (
        PROJECT_ROOT / "data" / "parliament_corpus" / "personas" / "rag"
        / "personas")
    source_files = {path.stem: path for path in source_root.glob("*.json")}
    if not source_files:
        print(json.dumps({"ok": False,
                          "error": f"no persona payloads under {source_root}"}))
        return 2

    try:
        selected = _select_agents(args, source_files)
    except Exception as exc:  # noqa: BLE001 — CLI reports, never traces
        print(json.dumps({"ok": False, "error": str(exc)}))
        return 2

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_root = Path(args.out_root) if args.out_root else (
        PROJECT_ROOT / "data" / "parliament_corpus" / "personas" / "rag"
        / "bge_m3")
    backup_root = Path(args.backup_root) if args.backup_root else (
        PROJECT_ROOT / "data" / "backups" / f"rag_bge_m3_{timestamp}")
    state_path = out_root / "rebuild_state.json"
    manifest_path = out_root / "rebuild_manifest.json"
    build_dir = out_root / "personas"
    out_root.mkdir(parents=True, exist_ok=True)

    previous_state: Dict[str, Any] = {}
    if state_path.is_file():
        try:
            previous_state = json.loads(state_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            previous_state = {}

    os.environ["TALOS_RAG_EMBEDDING_MODEL"] = args.model
    os.environ["TALOS_RAG_COLLECTION"] = args.collection
    os.environ["TALOS_RAG_MIN_SCORE"] = str(args.min_score)
    if args.embedding_dim:
        os.environ["TALOS_RAG_EMBEDDING_DIM"] = str(args.embedding_dim)
    else:
        os.environ.pop("TALOS_RAG_EMBEDDING_DIM", None)
    _export_rag_env(PROJECT_ROOT / ".env")
    # The explicit CLI values must win over a developer .env that still
    # selects the Granite collection.
    os.environ["TALOS_RAG_EMBEDDING_MODEL"] = args.model
    os.environ["TALOS_RAG_COLLECTION"] = args.collection
    os.environ["TALOS_RAG_MIN_SCORE"] = str(args.min_score)
    settings = RagSettings.from_env()
    expected_dimension = embedding_dimension(
        args.model, override=args.embedding_dim or None)

    state: Dict[str, Any] = {
        "schema_version": "multilingual-rag-rebuild-v1",
        "started_at": _utc_now(),
        "user": args.user,
        "project": args.project,
        "model": args.model,
        "collection": args.collection,
        "embedding_dim": expected_dimension,
        "chunking": {
            "target_words": args.target_words,
            "overlap_words": args.overlap_words,
            "min_words": args.min_words,
            "max_words": args.max_words,
            "context_prefix": not args.no_context_prefix,
        },
        "source_root": str(source_root),
        "out_root": str(out_root),
        "backup_root": str(backup_root),
        "agents": {},
    }
    if previous_state.get("model") == state["model"] \
            and previous_state.get("collection") == state["collection"] \
            and previous_state.get("chunking") == state["chunking"]:
        state["agents"] = dict(previous_state.get("agents") or {})

    verify_ids = _split_ids(args.verify_agents)
    if not verify_ids:
        verify_ids = selected[:3]
    missing_verify = [agent for agent in verify_ids
                      if agent not in selected]
    if missing_verify:
        print(json.dumps({
            "ok": False,
            "error": "verification agents not selected: "
                     + ", ".join(sorted(missing_verify)),
        }))
        return 2

    LOG.info("rebuilding %d agents with %s into collection %s",
             len(selected), args.model, args.collection)
    LOG.info("source=%s out=%s backup=%s", source_root, out_root, backup_root)

    failures = 0
    word_violations = 0
    for index, agent_id in enumerate(selected, start=1):
        prior = state["agents"].get(agent_id) or {}
        if prior.get("status") == "indexed" and not args.force:
            LOG.info("[%d/%d] %s already indexed; skipping",
                     index, len(selected), agent_id)
            continue

        started = time.perf_counter()
        record: Dict[str, Any] = {
            "agent_id": agent_id,
            "status": "chunking",
            "started_at": _utc_now(),
        }
        state["agents"][agent_id] = record
        _atomic_json(state_path, state)
        try:
            source_chunks = _load_source_chunks(source_files[agent_id])
            agent_ids = {chunk.agent_id for chunk in source_chunks}
            if agent_ids != {agent_id}:
                raise IngestError(
                    f"source {source_files[agent_id]} contains "
                    f"{sorted(agent_ids)}, expected only {agent_id!r}")
            sub_chunks = chunk_memory_chunks(
                source_chunks,
                target_words=args.target_words,
                overlap_words=args.overlap_words,
                min_words=args.min_words,
                max_words=args.max_words,
                include_context=not args.no_context_prefix,
            )
            if not sub_chunks:
                raise IngestError(f"chunking {agent_id} produced no chunks")
            build_path = build_dir / f"{agent_id}.json"
            _atomic_chunks(build_path, sub_chunks)
            record.update({
                "source_chunks": len(source_chunks),
                "sub_chunks": len(sub_chunks),
                "build_path": str(build_path),
                "status": "backing_up",
            })
            _atomic_json(state_path, state)

            if not args.dry_run:
                reset_stores()
                backup = _backup_agent(
                    args.user, agent_id, backup_root, dry_run=False)
                record["backup"] = backup
                record["status"] = "ingesting"
                _atomic_json(state_path, state)

                result = ingest_file(
                    user_id=args.user,
                    path=build_path,
                    source="parliament-persona-bge-m3",
                    mode="replace",
                    replace_agent_id=agent_id,
                    settings=settings,
                    batch_size=max(1, args.batch_size),
                    progress=_ChunkProgress(agent_id, len(sub_chunks)),
                )
                store = get_store(agent_store_path(args.user, agent_id))
                stored = store.count(agent_id)
                store_stats = store.stats()
                stored_chunks = store.list_chunks(agent_id)
                word_stats = _word_stats(stored_chunks)
                over_max = sum(
                    1 for chunk in stored_chunks
                    if len(chunk.text.split()) > args.max_words)
                below_min = sum(
                    1 for chunk in stored_chunks
                    if int(chunk.metadata.get("word_count") or 0)
                    < args.min_words)
                word_violations += over_max
                record.update({
                    "status": "indexed",
                    "stored": stored,
                    "stats": store_stats,
                    "word_stats": word_stats,
                    "over_max": over_max,
                    "below_min": below_min,
                    "ingest": result,
                })
                if over_max:
                    LOG.warning(
                        "[%s] %d chunks exceed %d words", agent_id,
                        over_max, args.max_words)
                if below_min:
                    LOG.warning(
                        "[%s] %d chunks are below the %d-word minimum "
                        "(short parent passages)", agent_id, below_min,
                        args.min_words)
                reset_stores()
            else:
                record["status"] = "dry-run"
                record["word_stats"] = _word_stats(sub_chunks)
                record["dry_run"] = True

            record["elapsed_s"] = round(time.perf_counter() - started, 2)
            record["finished_at"] = _utc_now()
            LOG.info("[%d/%d] %s %s: %d -> %d chunks in %.1fs",
                     index, len(selected), agent_id, record["status"],
                     len(source_chunks), len(sub_chunks),
                     record["elapsed_s"])
        except Exception as exc:  # noqa: BLE001 — one persona must not stop the run
            failures += 1
            record.update({
                "status": "failed",
                "error": f"{type(exc).__name__}: {exc}",
                "elapsed_s": round(time.perf_counter() - started, 2),
                "finished_at": _utc_now(),
            })
            LOG.exception("[%d/%d] %s failed", index, len(selected), agent_id)
            reset_stores()
        _atomic_json(state_path, state)

    verification: List[Dict[str, Any]] = []
    if not args.dry_run:
        for agent_id in verify_ids:
            try:
                result = _verify_agent(
                    args.user, agent_id, args.query, settings)
                verification.append(result)
                LOG.info(
                    "[verify] %s used=%s reason=%s count=%s scores=%s",
                    agent_id, result["used"], result["reason"],
                    result["memory_count"], result["scores"])
                for chunk in result["chunks"]:
                    LOG.info("  %.4f %s (%d words): %s",
                             chunk["score"], chunk["chunk_id"],
                             chunk["word_count"], chunk["text"][:240])
            except Exception as exc:  # noqa: BLE001
                verification.append({
                    "agent_id": agent_id,
                    "used": False,
                    "reason": "error",
                    "error": f"{type(exc).__name__}: {exc}",
                })
                LOG.exception("[verify] %s failed", agent_id)

    indexed = [agent for agent in selected
               if (state["agents"].get(agent) or {}).get("status")
               == "indexed"]
    totals = {
        "selected": len(selected),
        "indexed": len(indexed),
        "failed": failures,
        "dry_run": args.dry_run,
        "source_chunks": sum(
            int(state["agents"].get(agent, {}).get("source_chunks") or 0)
            for agent in selected),
        "sub_chunks": sum(
            int(state["agents"].get(agent, {}).get("sub_chunks") or 0)
            for agent in selected),
        "stored": sum(
            int(state["agents"].get(agent, {}).get("stored") or 0)
            for agent in selected),
        "word_violations": word_violations,
        "verification_used": sum(1 for item in verification if item["used"]),
    }
    # Close every embedded client before interpreter teardown; qdrant's
    # finalizer otherwise prints an ImportError traceback on exit.
    reset_stores()
    manifest = {
        "schema_version": "multilingual-rag-rebuild-v1",
        "finished_at": _utc_now(),
        "settings": {
            "model": args.model,
            "collection": args.collection,
            "min_score": args.min_score,
            "embedding_dim": expected_dimension,
            "batch_size": args.batch_size,
            "chunking": state["chunking"],
        },
        "paths": {
            "source_root": str(source_root),
            "out_root": str(out_root),
            "backup_root": str(backup_root),
            "state_path": str(state_path),
        },
        "agents": state["agents"],
        "verification": {
            "query": args.query,
            "results": verification,
        },
        "totals": totals,
        "ok": failures == 0 and word_violations == 0,
    }
    _atomic_json(manifest_path, manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True))

    if failures:
        return 1
    if args.strict and any(not item["used"] for item in verification):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
