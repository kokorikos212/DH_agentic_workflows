#!/usr/bin/env python3
"""Merge staged European Parliament chunks after the Studio releases a store.

``ingest_europarl_speaker`` writes ``<agent_id>_staged.jsonl`` when the target
embedded Qdrant directory is already open in another process.  This CLI is the
ready-to-run follow-up it returns: stop the Studio (or close the chat that
holds the agent's store), then run this script.  It refuses to touch a locked
store, so a forgotten Studio cannot corrupt the collection.

    venv/bin/python scripts/ingest_europarl_staged.py \
        --user Panos --agent nikolaos_androulakis_agent \
        --chunks data/users/Panos/projects/ep_pilot_test/raw/europarl/nikolaos_androulakis_agent_staged.jsonl
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location(
    "talos_src", PROJECT_ROOT / "src" / "__init__.py",
    submodule_search_locations=[str(PROJECT_ROOT / "src")],
)
talos_src = importlib.util.module_from_spec(_spec)
sys.modules["talos_src"] = talos_src
_spec.loader.exec_module(talos_src)

from talos_src.core.parliament.europarl_ingest import (  # noqa: E402
    _write_json_atomic,
    _write_stance_archive,
    agent_store_path_for,
    store_is_locked,
)
from talos_src.core.rag.schemas import MemoryChunk  # noqa: E402
from talos_src.core.rag.settings import RagSettings  # noqa: E402
from talos_src.core.rag.vector_store import PersonaMemoryStore  # noqa: E402


def _export_rag_env(env_file: Path) -> None:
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


def _load_chunks(path: Path) -> list[MemoryChunk]:
    chunks: list[MemoryChunk] = []
    seen: set[str] = set()
    for number, line in enumerate(
            path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
            chunk = MemoryChunk.model_validate(item)
        except Exception as exc:  # noqa: BLE001 — one line is a data error
            raise ValueError(
                f"{path}:{number} is not a valid MemoryChunk: {exc}") from exc
        if chunk.chunk_id in seen:
            raise ValueError(f"duplicate chunk_id in {path}: {chunk.chunk_id}")
        seen.add(chunk.chunk_id)
        chunks.append(chunk)
    if not chunks:
        raise ValueError(f"no chunks found in {path}")
    return chunks


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--user", required=True)
    parser.add_argument("--agent", required=True)
    parser.add_argument("--chunks", required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args(argv)

    chunks_path = Path(args.chunks).expanduser().resolve()
    if not chunks_path.is_file():
        print(json.dumps({"ok": False,
                          "error": f"staged chunks not found: {chunks_path}"}))
        return 2
    try:
        chunks = _load_chunks(chunks_path)
        store_path = agent_store_path_for(
            chunks_path.parent, args.user, args.agent)
        if store_is_locked(store_path):
            print(json.dumps({
                "ok": False,
                "error": ("the target Qdrant store is still locked by "
                          "another process; stop the Studio and retry"),
                "store": str(store_path),
            }))
            return 2

        _export_rag_env(PROJECT_ROOT / ".env")
        settings = RagSettings.from_env()
        store = PersonaMemoryStore(store_path, settings=settings)
        try:
            merged = store.merge_agent(
                args.agent, chunks,
                batch_size=max(1, min(int(args.batch_size), 256)))
            total = store.count(agent_id=args.agent)
        finally:
            store.close()
        stance_path = _write_stance_archive(store_path, chunks)
        project = (chunks_path.parents[2]
                   if len(chunks_path.parents) >= 3
                   else chunks_path.parent)
        manifest_path = chunks_path.parent / f"{args.agent}_ingest.json"
        if manifest_path.is_file():
            try:
                manifest = json.loads(
                    manifest_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                manifest = {}
            if isinstance(manifest, dict):
                manifest.update({
                    "stored": merged,
                    "stored_total": total,
                    "staged": False,
                    "staged_chunks": str(chunks_path),
                    "stance_archive": str(stance_path),
                })
                _write_json_atomic(manifest_path, manifest)
        sidecar_path = project / "personas" / f"{args.agent}.json"
        if sidecar_path.is_file():
            try:
                sidecar = json.loads(
                    sidecar_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                sidecar = {}
            if isinstance(sidecar, dict):
                sidecar.update({
                    "stored": merged,
                    "staged": False,
                    "stance_archive": str(stance_path),
                })
                _write_json_atomic(sidecar_path, sidecar)
        print(json.dumps({
            "ok": True,
            "agent_id": args.agent,
            "user_id": args.user,
            "chunks": len(chunks),
            "stored": merged,
            "stored_total": total,
            "store": str(store_path),
            "stance_archive": str(stance_path),
            "manifest": str(manifest_path) if manifest_path.is_file() else "",
            "sidecar": str(sidecar_path) if sidecar_path.is_file() else "",
            "embedding_model": settings.embedding_model,
            "collection": settings.collection,
        }, ensure_ascii=False))
        return 0
    except Exception as exc:  # noqa: BLE001 — CLI reports, never traces
        print(json.dumps({"ok": False,
                          "error": f"{type(exc).__name__}: {exc}"},
                         ensure_ascii=False))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
