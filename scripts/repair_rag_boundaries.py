#!/usr/bin/env python3
"""Repair mid-word chunk starts across persona-memory collections.

The legacy corpus exporter split long turns with a *character* overlap
(``text[-overlap:]``), so the first sub-chunk of a continuation parent could
start in the middle of a Greek word (``μεία``, ``ιδήποτε``, ``α αξιολόγησης``).
``src/core/rag/chunking.py`` now repairs such a leading fragment and chunks
on sentence boundaries; this CLI applies that pipeline to already-stored
collections without needing the raw corpus.

For each selected agent:

1. read every stored chunk;
2. repair a leading partial word/sentence;
3. re-chunk the repaired body on sentence boundaries;
4. write a backup and replace (or merge) the agent's points, re-embedding
   with bge-m3.

Embedded Qdrant is single-writer: stop Studio on the ports that serve the
agent before a write run.  The script probes ``qdrant/.lock`` and refuses a
locked store instead of failing halfway through a batch.  ``--dry-run``
audits without mutating anything, but still needs an unlocked store to read.

Examples:
    venv/bin/python scripts/repair_rag_boundaries.py --dry-run --all-agents
    venv/bin/python scripts/repair_rag_boundaries.py \
        --agent-id baseline_kyriakos_mitsotakis_agent \
        --agent-id baseline_alexis_tsipras_agent --dry-run
    venv/bin/python scripts/repair_rag_boundaries.py \
        --agent-id baseline_gianis_varoufakis_agent
    # Live batch across the remaining indexed MP stores; resumes from the
    # report after an interruption.
    venv/bin/python scripts/repair_rag_boundaries.py \
        --all-agents --changed-only --merge --exclude-done \
        --report runs/rag_boundary_repair_live.json
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402,F401 — binds talos_src

from talos_src.core.agent.identity import agent_library_dir  # noqa: E402
from talos_src.core.rag.chunking import (  # noqa: E402
    first_word,
    repair_leading_text,
    sanitize_and_chunk_text,
    split_context_prefix,
)
from talos_src.core.rag.schemas import MemoryChunk  # noqa: E402
from talos_src.core.rag.settings import RagSettings  # noqa: E402
from talos_src.core.rag.vector_store import (  # noqa: E402
    agent_store_path,
    get_store,
    reset_stores,
)

DEFAULT_USER = "Panos"
DEFAULT_AGENT = "baseline_gianis_varoufakis_agent"
_S01 = "-s01"

#: The fragments the Varoufakis audit found at chunk starts.  They are only
#: reported, not used to decide repair: the shared detector also catches new
#: fragments from other collections.
KNOWN_FRAGMENTS = ("α", "ην", "ιδήποτε", "κο", "μεία", "υχώς")


def _unique_id(base: str, index: int) -> str:
    suffix = f"-r{index:02d}"
    candidate = f"{base}{suffix}"
    if len(candidate) <= 80:
        return candidate
    digest = hashlib.sha1(base.encode("utf-8")).hexdigest()[:8]
    keep = 80 - len(suffix) - len(digest) - 1
    return f"{base[:max(1, keep)]}-{digest}{suffix}"


def _known_fragment(body: str) -> str:
    # The audit fragments are lowercase tails of words (μεία, ιδήποτε…).
    # Do not casefold: an uppercase «Α, λέω» is a legitimate interjection,
    # not the one-letter fragment the exporter produced.
    token = first_word(body).strip(" ,;:·…!?.\"'“”«»()[]{}")
    return token if token in KNOWN_FRAGMENTS else ""


def _store_lock_held(store_path: Path) -> bool:
    """True when another process holds the embedded Qdrant writer lock."""
    lock_path = store_path / ".lock"
    if not lock_path.is_file():
        return False
    try:
        with open(lock_path, "a+") as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                return True
            fcntl.flock(handle, fcntl.LOCK_UN)
            return False
    except OSError:
        return True


def repair_chunks(chunks: Sequence[MemoryChunk],
                  settings: RagSettings, *,
                  only_s01: bool = False,
                  changed_only: bool = False,
                  ) -> tuple[List[MemoryChunk], Dict[str, Any]]:
    """Return repaired chunks and an audit of what the repair changed.

    ``changed_only`` emits only chunks whose leading text actually changed
    (and which still re-chunk to a single passage).  Paired with ``--merge``
    that re-embeds the damaged minority instead of every point in the
    collection.
    """
    repaired: List[MemoryChunk] = []
    repaired_count = 0
    skipped_unchanged = 0
    dropped_tokens = 0
    dropped_sentences = 0
    before_fragments = 0
    after_fragments = 0
    before_samples: List[str] = []
    after_samples: List[str] = []
    for chunk in chunks:
        _prefix, body = split_context_prefix(chunk.text)
        is_s01 = chunk.chunk_id.endswith(_S01)
        if only_s01 and not is_s01:
            continue
        before_fragment = _known_fragment(body)
        if before_fragment:
            before_fragments += 1
            if len(before_samples) < 12:
                before_samples.append(
                    f"{chunk.chunk_id}: {body[:60]!r}")
        repair = repair_leading_text(body)
        if repair.changed:
            repaired_count += 1
            dropped_tokens += 1 if repair.dropped_token else 0
            dropped_sentences += repair.dropped_sentences
        pieces = sanitize_and_chunk_text(
            chunk.text,
            target_words=settings.chunk_target_words,
            overlap_words=settings.chunk_overlap_words,
            min_words=settings.chunk_min_words,
            max_words=settings.chunk_max_words,
            include_prefix=True,
        )
        if (changed_only and not repair.changed and len(pieces) == 1
                and pieces[0].text == chunk.text.strip()):
            skipped_unchanged += 1
            continue
        for index, piece in enumerate(pieces):
            chunk_id = (chunk.chunk_id if index == 0
                        else _unique_id(chunk.chunk_id, index + 1))
            _piece_prefix, piece_body = split_context_prefix(piece.text)
            fragment = _known_fragment(piece_body)
            if fragment:
                after_fragments += 1
            if len(after_samples) < 12:
                after_samples.append(
                    f"{chunk_id}: {piece_body[:60]!r}")
            repaired.append(MemoryChunk(
                chunk_id=chunk_id,
                agent_id=chunk.agent_id,
                topic=chunk.topic,
                stance=chunk.stance,
                text=piece.text,
                metadata=dict(chunk.metadata),
            ))
    return repaired, {
        "chunks_before": len(chunks),
        "chunks_after": len(repaired),
        "chunks_skipped_unchanged": skipped_unchanged,
        "repaired_chunks": repaired_count,
        "dropped_partial_tokens": dropped_tokens,
        "dropped_partial_sentences": dropped_sentences,
        "known_fragments_before": before_fragments,
        "known_fragments_after": after_fragments,
        "before_samples": before_samples,
        "after_samples": after_samples,
    }


def _agent_store_dirs(user: str) -> List[tuple[str, Path]]:
    """Every agent collection in the user's library, sorted by agent id."""
    root = agent_library_dir(user)
    found: List[tuple[str, Path]] = []
    if not root.is_dir():
        return found
    for entry in sorted(root.iterdir()):
        store = entry / "rag" / "qdrant"
        if entry.is_dir() and (store / "meta.json").is_file():
            found.append((entry.name, store))
    return found


def _repair_one(*, agent_id: str, store_path: Path,
                settings: RagSettings, args: argparse.Namespace,
                ) -> Dict[str, Any]:
    record: Dict[str, Any] = {
        "agent_id": agent_id,
        "store": str(store_path.resolve()),
    }
    if not store_path.is_dir():
        record.update(ok=False, error=f"store not found: {store_path}")
        return record
    if _store_lock_held(store_path):
        record.update(
            ok=False,
            error=("store is locked by another process; stop the Studio "
                   "serving this agent and retry"))
        return record

    store = None
    try:
        store = get_store(store_path)
        chunks = store.list_chunks(agent_id)
        if not chunks:
            record.update(ok=False, error=f"no chunks for {agent_id}")
            return record
        repaired, stats = repair_chunks(
            chunks, settings, only_s01=bool(args.only_s01),
            changed_only=bool(args.changed_only))
        record.update(ok=True, dry_run=bool(args.dry_run), stats=stats)
        if args.dry_run:
            return record

        # Close the embedded client before copying so the backup is a clean
        # on-disk snapshot with no lock held by this process.
        store.close()
        backup_path = (Path(args.backup) if args.backup else
                       store_path.with_name(
                           f"{store_path.name}.bak_"
                           f"{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"))
        if not backup_path.exists():
            shutil.copytree(store_path, backup_path)
        record["backup"] = str(backup_path)

        write = store.merge_agent if args.merge else store.replace_agent
        written = write(
            agent_id, repaired,
            progress=lambda done, total: print(
                f"  reindexed {done}/{total}", file=sys.stderr))
        record["written"] = written
        record["mode"] = "merge" if args.merge else "replace"
        record["changed_only"] = bool(args.changed_only)
        if args.merge:
            # Legacy stores used point ids that predate the stable uuid5
            # scheme, so an upsert adds beside the old point.  Remove those
            # stale duplicates before auditing what persisted.
            record["stale_points_deleted"] = store.dedupe_agent(agent_id)
        # Read the points back so the report proves what actually persisted,
        # not only what the repair pass intended to write.
        persisted = store.list_chunks(agent_id)
        persisted_fragments = sum(
            1 for chunk in persisted
            if _known_fragment(split_context_prefix(chunk.text)[1]))
        record["persisted"] = {
            "chunks": len(persisted),
            "known_fragments": persisted_fragments,
        }
        record["stats"]["persisted_known_fragments"] = persisted_fragments
        record["ok"] = persisted_fragments == 0
        if not record["ok"]:
            record["error"] = (
                f"{persisted_fragments} known fragment(s) remain in the "
                "stored collection")
        return record
    except Exception as exc:  # noqa: BLE001 — one bad agent must not abort
        record.update(ok=False, error=f"repair failed: {exc}")
        return record
    finally:
        if store is not None:
            try:
                store.close()
            except Exception:  # noqa: BLE001 — already closed or failed load
                pass
        reset_stores()


def _build_report(records: Sequence[Dict[str, Any]],
                  args: argparse.Namespace,
                  settings: RagSettings,
                  previously_done: Sequence[Dict[str, Any]] = (),
                  ) -> Dict[str, Any]:
    ok = all(record.get("ok") for record in records)
    totals = {
        "agents": len(records),
        "ok": sum(1 for record in records if record.get("ok")),
        "locked": sum(1 for record in records
                      if "locked" in str(record.get("error", ""))),
        "chunks_before": sum(
            int((record.get("stats") or {}).get("chunks_before", 0))
            for record in records),
        "chunks_after": sum(
            int((record.get("stats") or {}).get("chunks_after", 0))
            for record in records),
        "repaired_chunks": sum(
            int((record.get("stats") or {}).get("repaired_chunks", 0))
            for record in records),
        "known_fragments_before": sum(
            int((record.get("stats") or {}).get(
                "known_fragments_before", 0)) for record in records),
        "known_fragments_after": sum(
            int((record.get("stats") or {}).get(
                "known_fragments_after", 0)) for record in records),
        "persisted_known_fragments": sum(
            int((record.get("persisted") or {}).get(
                "known_fragments", 0)) for record in records),
    }
    report = {
        "ok": ok,
        "generated_at": datetime.now(timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"),
        "user": args.user,
        "dry_run": bool(args.dry_run),
        "changed_only": bool(args.changed_only),
        "settings": {
            "chunk_target_words": settings.chunk_target_words,
            "chunk_overlap_words": settings.chunk_overlap_words,
            "chunk_min_words": settings.chunk_min_words,
            "chunk_max_words": settings.chunk_max_words,
        },
        "totals": totals,
        "agents": list(records),
    }
    if previously_done:
        report["previously_done"] = list(previously_done)
    return report


def _write_report(path: Path, report: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")


def main(argv: Optional[Sequence[str]] = None,
         default_agent: str = "") -> int:
    parser = argparse.ArgumentParser(
        prog="repair_rag_boundaries",
        description="Repair mid-word chunk starts in persona collections.")
    parser.add_argument("--user", default=DEFAULT_USER)
    parser.add_argument("--agent-id", action="append", default=[],
                        help="agent collection to repair; repeatable")
    parser.add_argument("--all-agents", action="store_true",
                        help="iterate every collection in the agent library")
    parser.add_argument("--store", default="",
                        help="explicit Qdrant store path (single agent only)")
    parser.add_argument("--backup", default="",
                        help="backup directory (single agent only; default "
                             "<store>.bak_<utc>)")
    parser.add_argument("--dry-run", action="store_true",
                        help="audit mid-word starts without mutating Qdrant")
    parser.add_argument("--only-s01", action="store_true",
                        help="process only -s01 chunks (legacy merge path)")
    parser.add_argument("--merge", action="store_true",
                        help="upsert repaired chunks instead of replacing "
                             "the whole agent collection")
    parser.add_argument(
        "--changed-only", action="store_true",
        help="write only chunks whose leading text changed (requires "
             "--merge); re-embeds the damaged minority instead of every "
             "point")
    parser.add_argument(
        "--exclude-done", action="store_true",
        help="skip agents a previous non-dry-run report already repaired "
             "with zero persisted fragments")
    parser.add_argument(
        "--report", default="runs/rag_boundary_repair.json",
        help="where to write the JSON audit; also the resume ledger for "
             "--exclude-done")
    args = parser.parse_args(argv)

    agents = [str(value).strip() for value in args.agent_id if value]
    if not agents and default_agent:
        agents = [default_agent]
    if args.all_agents and agents:
        parser.error("--all-agents cannot be combined with --agent-id")
    if not agents and not args.all_agents:
        parser.error("select at least one --agent-id or --all-agents")
    if args.store and (args.all_agents or len(agents) != 1):
        parser.error("--store applies to exactly one --agent-id")
    if args.backup and (args.all_agents or len(agents) != 1):
        parser.error("--backup applies to exactly one --agent-id")
    if args.only_s01 and not args.merge and not args.dry_run:
        parser.error("--only-s01 requires --merge when mutating a store")
    if args.changed_only and not args.merge and not args.dry_run:
        parser.error("--changed-only requires --merge when mutating a store")

    settings = RagSettings.from_env()
    report_path = Path(args.report)
    targets: List[tuple[str, Path]] = []
    if args.all_agents:
        targets = _agent_store_dirs(args.user)
        if not targets:
            print(json.dumps({
                "ok": False,
                "error": f"no agent collections under "
                         f"{agent_library_dir(args.user)}"}))
            return 2
    else:
        for agent_id in agents:
            store_path = (Path(args.store) if args.store
                          else agent_store_path(args.user, agent_id))
            targets.append((agent_id, store_path))

    done_agents = set()
    previous_done: List[Dict[str, Any]] = []
    if args.exclude_done and report_path.is_file():
        try:
            previous = json.loads(report_path.read_text(encoding="utf-8"))
            prior_records = (list(previous.get("agents") or [])
                             + list(previous.get("previously_done") or []))
            for record in prior_records:
                persisted = record.get("persisted") or {}
                agent_id = str(record.get("agent_id") or "")
                if (record.get("ok") and not record.get("dry_run")
                        and persisted.get("known_fragments") == 0
                        and agent_id not in done_agents):
                    done_agents.add(agent_id)
                    previous_done.append(record)
        except (OSError, ValueError):
            done_agents = set()
            previous_done = []
        before = len(targets)
        targets = [target for target in targets
                   if target[0] not in done_agents]
        if done_agents:
            print(f"skipping {before - len(targets)} already-repaired "
                  f"agent(s) from {report_path}", file=sys.stderr)

    if not targets:
        # Nothing to do: leave the existing report/ledger untouched instead
        # of overwriting it with an empty run.
        print(json.dumps({
            "ok": True,
            "skipped": len(done_agents),
            "report": str(report_path),
            "agents": [],
        }, ensure_ascii=False))
        return 0

    records: List[Dict[str, Any]] = []
    for index, (agent_id, store_path) in enumerate(targets, start=1):
        print(f"[{index}/{len(targets)}] {agent_id}: {store_path}",
              file=sys.stderr)
        records.append(_repair_one(
            agent_id=agent_id, store_path=store_path,
            settings=settings, args=args))
        # Write after every agent so an interrupted batch is resumable with
        # --exclude-done instead of restarting the whole library.
        _write_report(report_path, _build_report(
            records, args, settings, previously_done=previous_done))

    report = _build_report(
        records, args, settings, previously_done=previous_done)
    _write_report(report_path, report)
    print(json.dumps(report, ensure_ascii=False))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
