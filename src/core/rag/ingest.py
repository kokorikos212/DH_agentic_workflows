"""Ingest validated persona stances from a JSON file.

The file is a JSON array of ``MemoryChunk`` objects. Validation is complete
before the store is touched: a malformed entry or a duplicate ``chunk_id``
aborts the whole import, so a partial run can never leave one persona half
replaced. Re-running the same file is a no-op in effect — ``replace_agent``
deletes the agent's chunks first.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

from pydantic import ValidationError

from .schemas import MemoryChunk
from .settings import RagSettings
from .vector_store import get_store, rag_store_path, reset_stores


class IngestError(ValueError):
    """The ingestion input is not usable."""


def load_chunks(path: Path | str) -> List[MemoryChunk]:
    """Read and validate a stance file; raises ``IngestError`` when unusable."""
    file_path = Path(path)
    if not file_path.is_file():
        raise IngestError(f"stance file not found: {file_path}")
    try:
        payload = json.loads(file_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise IngestError(f"could not read {file_path}: {exc}") from exc
    if not isinstance(payload, list) or not payload:
        raise IngestError(f"{file_path} must be a non-empty JSON array")

    chunks: List[MemoryChunk] = []
    seen = set()
    for index, item in enumerate(payload, start=1):
        try:
            chunk = MemoryChunk.model_validate(item)
        except ValidationError as exc:
            raise IngestError(
                f"entry {index} of {file_path} is invalid: {exc}") from exc
        if chunk.chunk_id in seen:
            raise IngestError(
                f"duplicate chunk_id '{chunk.chunk_id}' in {file_path}")
        seen.add(chunk.chunk_id)
        chunks.append(chunk)
    return chunks


def ingest_file(*, user_id: str, project_id: str, path: Path | str,
                settings: Optional[RagSettings] = None) -> Dict[str, int]:
    """Replace each persona named in ``path``; returns ``{agent_id: count}``."""
    chunks = load_chunks(path)
    by_agent: Dict[str, List[MemoryChunk]] = {}
    for chunk in chunks:
        by_agent.setdefault(chunk.agent_id, []).append(chunk)

    store = get_store(rag_store_path(user_id, project_id))
    if settings is not None:
        store.settings = settings
    return {agent_id: store.replace_agent(agent_id, items)
            for agent_id, items in by_agent.items()}


def main(argv: Optional[List[str]] = None) -> int:
    """CLI: ingest one file, print one JSON object, exit 0 (ok) or 2 (error)."""
    parser = argparse.ArgumentParser(
        prog="rag_ingest",
        description="Ingest persona stance chunks into the project's "
                    "embedded Qdrant store.",
    )
    parser.add_argument("--user", required=True, help="user id")
    parser.add_argument("--project", required=True, help="project id")
    parser.add_argument("--file", required=True,
                        help="JSON array of MemoryChunk objects")
    args = parser.parse_args(argv)

    try:
        counts = ingest_file(user_id=args.user, project_id=args.project,
                             path=args.file)
    except Exception as exc:  # noqa: BLE001 — the CLI reports, never traces
        print(json.dumps({"ok": False, "error": str(exc)}))
        return 2
    finally:
        # Close the embedded client before interpreter teardown; otherwise
        # qdrant's finalizer prints an ImportError traceback on exit.
        reset_stores()

    print(json.dumps({
        "ok": True,
        "total": sum(counts.values()),
        "agents": counts,
    }))
    return 0


if __name__ == "__main__":  # pragma: no cover — the shim is the entrypoint
    sys.exit(main())
