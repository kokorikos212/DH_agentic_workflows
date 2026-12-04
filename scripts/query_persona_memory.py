#!/usr/bin/env python3
"""Query one persona's stored memory exactly as ``search_persona_memory`` does.

This is the verification seam for an EP ingest: it opens the same per-agent
Qdrant store, applies the same filters, and prints the chunk ids, scores and
provenance that a persona turn would see.  It is deliberately read-only.

    venv/bin/python scripts/query_persona_memory.py \
        --user Panos --agent nikolaos_androulakis_agent \
        --query 'Eastern Mediterranean and EU civil protection' --top-k 5
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402,F401 — binds talos_src and the engine roots

from talos_src.core.rag.service import search_memory  # noqa: E402
from talos_src.core.rag.vector_store import reset_stores  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--user", required=True)
    parser.add_argument("--agent", required=True)
    parser.add_argument("--query", required=True)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--party", default="")
    parser.add_argument("--sitting-date", default="")
    args = parser.parse_args(argv)
    try:
        context = search_memory(
            user_id=args.user,
            agent_id=args.agent,
            query=args.query,
            top_k=max(1, min(int(args.top_k), 10)),
            political_party=args.party.strip(),
            sitting_date=args.sitting_date.strip(),
        )
        payload = {
            "ok": context.used,
            "used": context.used,
            "reason": context.reason,
            "agent_id": context.agent_id,
            "query": context.query,
            "count": len(context.chunks),
            "chunks": [{
                "chunk_id": chunk.chunk_id,
                "score": round(chunk.score, 6),
                "topic": chunk.topic,
                "sitting_date": chunk.metadata.get("sitting_date"),
                "chamber": chunk.metadata.get("chamber"),
                "party": chunk.metadata.get("political_party")
                         or chunk.metadata.get("party"),
                "source": chunk.metadata.get("source"),
                "text": chunk.text[:500],
            } for chunk in context.chunks],
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0
    except Exception as exc:  # noqa: BLE001 — CLI reports, never traces
        print(json.dumps({"ok": False,
                          "error": f"{type(exc).__name__}: {exc}"},
                         ensure_ascii=False))
        return 2
    finally:
        reset_stores()


if __name__ == "__main__":
    raise SystemExit(main())
