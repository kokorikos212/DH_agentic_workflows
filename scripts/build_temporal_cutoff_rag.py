#!/usr/bin/env python3
"""Build strict pre-cutoff persona RAG stores from existing bge-m3 stores.

The source stores already contain bge-m3 embeddings and a ``sitting_date``
(and ``session_date``) on every point.  This script copies only the points
strictly before ``--cutoff-date`` into a new embedded Qdrant store; it never
re-embeds and never mutates the source.  Undated points are dropped, so the
cutoff is fail-closed.

Example (the May 2023 leaders' debate cutoff)::

    venv/bin/python scripts/build_temporal_cutoff_rag.py \
        --agents kyriakos_mitsotakis_agent,alexis_tsipras_agent,... \
        --cutoff-date 2023-05-10 \
        --out-root data/temporal_cutoff_20230509

The output root is a self-contained trial root: the agent library, a minimal
project vault with binding notes, copied credentials and the app ``.env``.
Run a cutoff Studio from the repository with::

    TALOS_PROJECT_ROOT="$PWD/data/temporal_cutoff_20230509" \
    TALOS_RAG_EMBEDDING_MODEL=BAAI/bge-m3 \
    TALOS_RAG_COLLECTION=persona_memory \
    venv/bin/python -c 'import app, uvicorn; uvicorn.run(app.app, host="0.0.0.0", port=7861)'
"""

from __future__ import annotations

import argparse
import json
import pickle
import re
import shutil
import sqlite3
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence

import frontmatter
from qdrant_client import QdrantClient
from qdrant_client.http import models

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _payload_date(payload: Dict[str, Any]) -> str:
    for key in ("sitting_date", "session_date"):
        value = payload.get(key)
        if isinstance(value, str) and DATE_RE.fullmatch(value.strip()):
            return value.strip()
    return ""


def _iter_points(db_path: Path) -> Iterator[Any]:
    """Yield PointStruct rows from a local Qdrant SQLite file, read-only."""
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        for (blob,) in con.execute("select point from points"):
            yield pickle.loads(blob)
    finally:
        con.close()


def _vector(value: Any) -> List[float]:
    if isinstance(value, dict):
        if "" in value:
            value = value[""]
        elif value:
            value = next(iter(value.values()))
        else:
            raise ValueError("empty named-vector map")
    return [float(item) for item in value]


def _source_store(source_root: Path, agent_id: str,
                  collection: str) -> Optional[Path]:
    store = source_root / agent_id / "rag" / "qdrant"
    database = store / "collection" / collection / "storage.sqlite"
    return store if database.is_file() else None


def _binding_note(note: Path, agent_id: str, target: Path) -> None:
    canonical = frontmatter.load(note)
    metadata = dict(canonical.metadata or {})
    metadata["type"] = "agent-workflow-node"
    metadata["agent_id"] = agent_id
    post = frontmatter.Post(
        f"Canonical record: agents/{agent_id}/agent.md", **metadata)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(frontmatter.dumps(post) + "\n", encoding="utf-8")


def _canvas(agent_ids: Sequence[str], project: str) -> Dict[str, Any]:
    nodes: List[Dict[str, Any]] = [{
        "id": "cutoff_group", "type": "group",
        "x": -40, "y": -80, "width": 1640, "height": 720,
        "label": "May 2023 temporal cutoff — pre-2023-05-10 only",
    }]
    for index, agent_id in enumerate(agent_ids):
        column, row = index % 4, index // 4
        nodes.append({
            "id": agent_id, "type": "file",
            "file": (f"02.research_vault/Workflows/personas/"
                     f"{agent_id}.md"),
            "x": column * 400, "y": row * 300,
            "width": 360, "height": 260,
        })
    return {"nodes": nodes, "edges": []}


def _write_project(out_root: Path, user: str, project: str,
                   agent_ids: Sequence[str], notes_root: Path) -> None:
    vault = (out_root / "data" / "users" / user / "projects" / project
             / "Verse" / "02.research_vault")
    storage = vault / "Workflows" / "personas"
    storage.mkdir(parents=True, exist_ok=True)
    (vault / "EXPERIMENTS").mkdir(parents=True, exist_ok=True)
    for agent_id in agent_ids:
        source = notes_root / agent_id / "agent.md"
        if not source.is_file():
            raise FileNotFoundError(f"missing canonical note: {source}")
        _binding_note(source, agent_id, storage / f"{agent_id}.md")
    (storage / f"{project}.canvas").write_text(
        json.dumps(_canvas(agent_ids, project), ensure_ascii=False, indent="\t")
        + "\n", encoding="utf-8")
    (vault / "README.md").write_text(
        "# Temporal cutoff project (2023-05-10)\n\n"
        "All six leader RAG stores under this trial root contain only\n"
        "records whose `sitting_date` is strictly before 2023-05-10.\n"
        "Undated records were dropped. No live store was modified.\n\n"
        "See `AUDIT.md` at the trial root for per-agent counts.\n",
        encoding="utf-8")


def _copy_user_scaffold(out_root: Path, live_root: Path, user: str) -> None:
    user_dir = out_root / "data" / "users" / user
    for name in ("input", "documents", "graphs", "notes"):
        (user_dir / name).mkdir(parents=True, exist_ok=True)
    for name in (".credentials.json", "settings.json"):
        source = live_root / "data" / "users" / user / name
        if source.is_file():
            shutil.copy2(source, user_dir / name)
    env_source = PROJECT_ROOT / ".env"
    if env_source.is_file():
        shutil.copy2(env_source, out_root / ".env")


def build_agent(*, agent_id: str, source_root: Path, notes_root: Path,
                out_root: Path, user: str, collection: str, cutoff: str,
                vector_size: int, batch_size: int,
                dry_run: bool) -> Dict[str, Any]:
    store = _source_store(source_root, agent_id, collection)
    if store is None:
        raise FileNotFoundError(
            f"{agent_id}: no {collection} store under {source_root}")
    source_db = store / "collection" / collection / "storage.sqlite"

    kept: List[models.PointStruct] = []
    total = 0
    undated = 0
    excluded = 0
    first_kept = ""
    last_kept = ""
    for point in _iter_points(source_db):
        total += 1
        payload = dict(point.payload or {})
        date = _payload_date(payload)
        if not date:
            undated += 1
            continue
        if date >= cutoff:
            excluded += 1
            continue
        first_kept = date if not first_kept or date < first_kept else first_kept
        last_kept = date if not last_kept or date > last_kept else last_kept
        payload["sitting_date_int"] = int(date.replace("-", ""))
        kept.append(models.PointStruct(
            id=point.id, vector=_vector(point.vector), payload=payload))

    result: Dict[str, Any] = {
        "agent_id": agent_id,
        "source": str(store),
        "cutoff_date": cutoff,
        "total_points": total,
        "kept_points": len(kept),
        "excluded_points": excluded,
        "undated_points": undated,
        "first_kept_date": first_kept,
        "last_kept_date": last_kept,
    }
    if dry_run:
        return result

    out_store = out_root / "data" / "users" / user / "agents" / agent_id \
        / "rag" / "qdrant"
    if out_store.exists():
        shutil.rmtree(out_store)
    out_store.mkdir(parents=True)
    client = QdrantClient(path=str(out_store))
    try:
        client.recreate_collection(
            collection_name=collection,
            vectors_config=models.VectorParams(
                size=vector_size, distance=models.Distance.COSINE),
        )
        for start in range(0, len(kept), batch_size):
            client.upsert(collection_name=collection,
                          points=kept[start:start + batch_size])
        info = client.get_collection(collection)
        result["stored_points"] = int(info.points_count or 0)
    finally:
        client.close()
    if result["stored_points"] != len(kept):
        raise RuntimeError(
            f"{agent_id}: stored {result['stored_points']} != kept {len(kept)}")

    # Copy the canonical note and filter the stance archive to kept ids.
    note_source = notes_root / agent_id / "agent.md"
    note_target = out_store.parent.parent / "agent.md"
    shutil.copy2(note_source, note_target)
    kept_ids = {str(point.payload.get("chunk_id") or "") for point in kept}
    for stance in sorted((source_root / agent_id / "rag" / "stances").glob("*.json")):
        try:
            rows = json.loads(stance.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(rows, list):
            continue
        filtered = [row for row in rows
                    if isinstance(row, dict)
                    and str(row.get("chunk_id") or "") in kept_ids]
        if filtered:
            target = out_store.parent.parent / "rag" / "stances" / stance.name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(
                json.dumps(filtered, ensure_ascii=False) + "\n",
                encoding="utf-8")
            result["stance_records"] = len(filtered)
    return result


def _audit(out_root: Path, rows: Sequence[Dict[str, Any]],
           cutoff: str) -> None:
    payload = {"cutoff_date": cutoff, "agents": list(rows)}
    (out_root / "AUDIT.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    lines = [
        f"# Temporal cutoff audit — {cutoff}",
        "",
        f"Strict rule: keep points whose `sitting_date` is **strictly before** "
        f"{cutoff}; drop post-cutoff and undated points. Embeddings were "
        "copied from the existing bge-m3 stores; nothing was re-embedded.",
        "",
        "| Agent | Total | Kept | Excluded | Undated | Kept date range | Store points |",
        "|---|---:|---:|---:|---:|---|---:|",
    ]
    for row in rows:
        lines.append(
            f"| `{row['agent_id']}` | {row['total_points']:,} | "
            f"{row['kept_points']:,} | {row['excluded_points']:,} | "
            f"{row['undated_points']:,} | "
            f"{row['first_kept_date'] or '—'} .. {row['last_kept_date'] or '—'} | "
            f"{row.get('stored_points', '—')} |")
    lines.append("")
    (out_root / "AUDIT.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Copy pre-cutoff persona RAG points into an isolated root.")
    parser.add_argument("--agents", required=True,
                        help="Comma-separated agent ids")
    parser.add_argument("--cutoff-date", default="2023-05-10",
                        help="Exclusive cutoff; keep dates strictly before it")
    parser.add_argument("--source-root", action="append", default=[],
                        help="Agent library root to read from; repeatable "
                             "(default: data/users/Panos/agents)")
    parser.add_argument("--notes-root", default="data/users/Panos/agents",
                        help="Canonical agent.md library (default: live root)")
    parser.add_argument("--out-root",
                        default="data/temporal_cutoff_20230509",
                        help="Trial root to write")
    parser.add_argument("--user", default="Panos")
    parser.add_argument("--project", default="temporal_cutoff_20230509")
    parser.add_argument("--collection", default="persona_memory")
    parser.add_argument("--vector-size", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    cutoff = str(args.cutoff_date).strip()
    if not DATE_RE.fullmatch(cutoff):
        raise SystemExit(f"cutoff must be YYYY-MM-DD: {cutoff!r}")
    agent_ids = [item.strip() for item in args.agents.split(",")
                 if item.strip()]
    if not agent_ids:
        raise SystemExit("no agents selected")
    source_roots = [Path(item).expanduser().resolve()
                    for item in (args.source_root
                                 or ["data/users/Panos/agents"])]
    notes_root = Path(args.notes_root).expanduser().resolve()
    out_root = Path(args.out_root).expanduser().resolve()
    if out_root == PROJECT_ROOT or out_root.is_relative_to(
            PROJECT_ROOT / "data" / "users"):
        raise SystemExit(f"refusing to write a cutoff root at {out_root}")

    resolved: Dict[str, Path] = {}
    for agent_id in agent_ids:
        for root in source_roots:
            if _source_store(root, agent_id, args.collection):
                resolved[agent_id] = root
                break
        else:
            raise SystemExit(f"{agent_id}: no source store in {source_roots}")

    rows = []
    for agent_id in agent_ids:
        row = build_agent(
            agent_id=agent_id, source_root=resolved[agent_id],
            notes_root=notes_root,
            out_root=out_root, user=args.user,
            collection=args.collection, cutoff=cutoff,
            vector_size=args.vector_size, batch_size=args.batch_size,
            dry_run=args.dry_run)
        rows.append(row)
        print(f"{agent_id}: kept {row['kept_points']:,}/"
              f"{row['total_points']:,} (excluded {row['excluded_points']:,}, "
              f"undated {row['undated_points']:,}; "
              f"{row['first_kept_date'] or '—'} .. {row['last_kept_date'] or '—'})")

    if args.dry_run:
        return

    live_root = PROJECT_ROOT
    _copy_user_scaffold(out_root, live_root, args.user)
    _write_project(out_root, args.user, args.project, agent_ids, notes_root)
    _audit(out_root, rows, cutoff)
    print(f"\nCutoff root: {out_root}")
    print(f"Project: {args.project}")
    print(f"Audit: {out_root / 'AUDIT.md'}")


if __name__ == "__main__":
    main()
