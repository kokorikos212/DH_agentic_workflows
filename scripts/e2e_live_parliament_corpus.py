#!/usr/bin/env python
"""Live end-to-end check for the parliamentary corpus pipeline.

Not part of pytest. The script runs discover → download → clean → export on
one real year and a small number of sittings, using a temporary corpus root
unless ``--corpus-root`` is supplied. A 504/402 outage is reported as an
environmental skip, never as a success.

Examples:
    python scripts/e2e_live_parliament_corpus.py --year 2013 --limit 1
    python scripts/e2e_live_parliament_corpus.py --year 2017 --limit 1
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location(
    "talos_src", PROJECT_ROOT / "src" / "__init__.py",
    submodule_search_locations=[str(PROJECT_ROOT / "src")],
)
_module = importlib.util.module_from_spec(_spec)
sys.modules["talos_src"] = _module
_spec.loader.exec_module(_module)

from talos_src.core.parliament.corpus import cli  # noqa: E402


def _run(argv: list[str]) -> int:
    print(f"$ parliament_corpus {' '.join(argv)}", flush=True)
    return cli.main(argv)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--year", type=int, default=2013)
    parser.add_argument("--limit", type=int, default=1)
    parser.add_argument("--corpus-root", default="")
    parser.add_argument("--rps", type=float, default=2.0)
    args = parser.parse_args()

    root = Path(args.corpus_root) if args.corpus_root else Path(
        tempfile.mkdtemp(prefix="parliament-corpus-e2e-"))
    common = ["--corpus-root", str(root)]
    commands = [
        ["discover", "--year", str(args.year), "--rps", str(args.rps),
         *common],
        ["download", "--year", str(args.year), "--limit", str(args.limit),
         "--rps", str(args.rps), *common],
        ["clean", "--year", str(args.year), "--limit", str(args.limit),
         *common],
        ["export", "--year", str(args.year), "--formats",
         "turns,authors,style,sft,rag", *common],
        ["verify", "--year", str(args.year), "--deep", *common],
    ]
    codes = {}
    for command in commands:
        code = _run(command)
        codes[command[0]] = code
        if code == 2:
            print(json.dumps({
                "status": "environmental_skip",
                "command": command[0],
                "root": str(root),
            }, ensure_ascii=False, indent=2))
            return 2
        if code not in (0, 3):
            return code

    exports = root / "exports"
    report = {
        "status": "ok",
        "root": str(root),
        "year": args.year,
        "commands": codes,
        "catalog": str(root / "catalog" / "sessions.jsonl"),
        "clean_files": len(list((root / "clean").glob("*/*.json"))),
        "turns": sum(
            1 for _ in open(exports / "turns.jsonl", encoding="utf-8")
        ) if (exports / "turns.jsonl").is_file() else 0,
        "sft": sum(
            1 for _ in open(exports / "sft" / "debate_sft.jsonl",
                            encoding="utf-8")
        ) if (exports / "sft" / "debate_sft.jsonl").is_file() else 0,
        "rag_chunks": sum(
            1 for _ in open(exports / "rag" / "chunks.jsonl",
                            encoding="utf-8")
        ) if (exports / "rag" / "chunks.jsonl").is_file() else 0,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["clean_files"] and report["rag_chunks"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
