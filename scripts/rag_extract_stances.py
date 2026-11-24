#!/usr/bin/env python3
"""Extract persona stance chunks from a numbered parliamentary transcript.

Two steps on purpose: this CLI produces the ``MemoryChunk`` JSON that
``scripts/rag_ingest.py`` validates and stores. The distiller is the
configured chat provider at temperature 0, so the output is reproducible
for a given provider and passage.

Usage:
    venv/bin/python scripts/rag_extract_stances.py --user Panos \\
        --project branching_experiment --agent-id zoe_konstantopoulou_agent \\
        --file data/users/Panos/projects/assembly_deliberation/sources/\\
parliament/zoe_konstantopoulu/test_konstantopoulu.txt \\
        --sitting-date 2025-03-07 --political-party "Course of Freedom" \\
        --output data/users/Panos/projects/branching_experiment/rag/stances/zoe.json
"""

from __future__ import annotations

import argparse
import importlib.util
import json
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

from talos_src import paths  # noqa: E402

paths.bind_engine_paths()

# Mirrors app.py: the engine's .env carries LLM_API_KEY (or DEEPSEEK_KEY)/HF_TOKEN, and the
# provider resolution falls back to config.llm_api_key when the user's
# enclave has no saved key.
try:
    from src.config import config as engine_config  # noqa: E402

    engine_config.load_env()
except Exception:  # noqa: BLE001 — a missing .env leaves the environment
    pass


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="rag_extract_stances",
        description="Distil a numbered parliamentary transcript into "
                    "MemoryChunk JSON via the configured chat provider.")
    parser.add_argument("--user", required=True, help="user id")
    parser.add_argument("--project", required=True, help="project id")
    parser.add_argument("--agent-id", required=True,
                        help="agent_id the chunks belong to")
    parser.add_argument("--file", required=True,
                        help="numbered speech transcript (.txt)")
    parser.add_argument("--output", required=True,
                        help="path to write the MemoryChunk JSON array")
    parser.add_argument("--sitting-date", default="",
                        help="ISO date stored as chunk provenance")
    parser.add_argument("--political-party", default="",
                        help="party stored as chunk provenance")
    parser.add_argument("--chunk-prefix", default="",
                        help="chunk id prefix (default: agent id)")
    parser.add_argument("--min-chars", type=int, default=300,
                        help="speech blocks shorter than this are skipped")
    parser.add_argument("--max-passage-chars", type=int, default=4000,
                        help="distiller input is split at this size")
    args = parser.parse_args(argv)

    try:
        from talos_src.core.agent.persona_chat import resolve_chat_client
        from talos_src.core.rag.transcript_stances import extract_stances

        client, model = resolve_chat_client(args.user, "default")

        def complete(system: str, user: str) -> str:
            response = client.chat.completions.create(
                model=model,
                messages=[{"role": "system", "content": system},
                          {"role": "user", "content": user}],
                temperature=0.0, stream=False)
            return response.choices[0].message.content or ""

        chunks = extract_stances(
            args.file, agent_id=args.agent_id, complete=complete,
            chunk_prefix=args.chunk_prefix or args.agent_id,
            min_chars=args.min_chars,
            max_passage_chars=args.max_passage_chars,
            sitting_date=args.sitting_date,
            political_party=args.political_party)
    except Exception as exc:  # noqa: BLE001 — the CLI reports, never traces
        print(json.dumps({"ok": False, "error": str(exc)}))
        return 2

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(
        [chunk.model_dump() for chunk in chunks], ensure_ascii=False,
        indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "ok": True, "agent_id": args.agent_id, "chunks": len(chunks),
        "output": str(output)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
