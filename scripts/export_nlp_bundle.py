#!/usr/bin/env python3
"""Export a Screen-2 NER/stylometry bundle and its CSV tables.

Examples::

    # Explicit Screen-2 speech ids
    venv/bin/python scripts/export_nlp_bundle.py --user-id Panos \
        --speech-id epar-... --speech-id epar-...

    # One persona's retrieved topic slice
    venv/bin/python scripts/export_nlp_bundle.py --user-id Panos \
        --agent-id afroditi_latinopoulou_agent \
        --query "border security and migration"

    # Compare the same topic across speakers
    venv/bin/python scripts/export_nlp_bundle.py --user-id Panos \
        --agent-id nikolaos_androulakis_agent \
        --agent-id afroditi_latinopoulou_agent \
        --query "border security and migration" --compare

The output directory contains ``talos-nlp-bundle.json``,
``talos-entities.csv`` and ``talos-stylometry.csv``.  This is the same
bundle the workbench downloads, produced without opening a browser.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402,F401 — binds talos_src and the engine roots

from talos_src.core.parliament.nlp_analyzer import (  # noqa: E402
    NlpAnalysisBundle,
    analyze_query_slice_nlp,
    compare_speakers_nlp,
    inspect_speech_nlp,
)


def write_csv(path: Path, header: list[str], rows: list[list[object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def export_bundle(bundle: NlpAnalysisBundle, out_dir: Path) -> dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle_path = out_dir / "talos-nlp-bundle.json"
    entity_path = out_dir / "talos-entities.csv"
    style_path = out_dir / "talos-stylometry.csv"

    bundle_path.write_text(
        json.dumps(bundle.model_dump(mode="json"), ensure_ascii=False,
                   indent=2) + "\n",
        encoding="utf-8",
    )
    write_csv(
        entity_path,
        ["entity", "label", "count", "speakers", "speech_ids", "sources"],
        [
            [row.text, row.label, row.count,
             " | ".join(row.speakers), " | ".join(row.speech_ids),
             " | ".join(row.sources)]
            for row in bundle.entity_table
        ],
    )
    write_csv(
        style_path,
        ["metric", "label", "speaker_id", "display_name", "value",
         "baseline", "delta", "baseline_scope", "engine"],
        [
            [row.metric, row.label, cell.speaker_id, cell.display_name,
             cell.value, "" if cell.baseline is None else cell.baseline,
             "" if cell.delta is None else cell.delta,
             cell.baseline_scope, row.engine]
            for row in bundle.stylometry
            for cell in row.values
        ],
    )
    return {
        "bundle": str(bundle_path),
        "entities": str(entity_path),
        "stylometry": str(style_path),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--user-id", default="",
                        help="Persona library owner for baseline lookup.")
    parser.add_argument("--project-id", default="")
    parser.add_argument("--speech-id", action="append", default=[],
                        help="Screen-2 speech id; repeat for a multi-speech bundle.")
    parser.add_argument("--agent-id", action="append", default=[],
                        help="Persona id for a topic slice; repeat with --compare.")
    parser.add_argument("--query", default="",
                        help="Topic query for a slice or comparison.")
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--compare", action="store_true",
                        help="Compare two or more --agent-id values on --query.")
    parser.add_argument("--out-dir", default="artifacts/nlp-lab")
    parser.add_argument("--no-stanza", action="store_true",
                        help="Force the deterministic regex path.")
    args = parser.parse_args(argv)

    use_stanza = False if args.no_stanza else None
    if args.speech_id:
        bundle = inspect_speech_nlp(
            args.speech_id,
            user_id=args.user_id,
            project_id=args.project_id,
            agent_id=args.agent_id[0] if args.agent_id else "",
            use_stanza=use_stanza,
        )
    elif args.compare:
        bundle = compare_speakers_nlp(
            args.agent_id,
            args.query,
            user_id=args.user_id,
            project_id=args.project_id,
            top_k=args.top_k,
            use_stanza=use_stanza,
        )
    elif args.agent_id and args.query:
        bundle = analyze_query_slice_nlp(
            args.agent_id[0],
            args.query,
            user_id=args.user_id,
            project_id=args.project_id,
            top_k=args.top_k,
            use_stanza=use_stanza,
        )
    else:
        parser.error(
            "pass --speech-id, or --agent-id with --query "
            "(and optionally --compare)")
        return 2

    paths = export_bundle(bundle, Path(args.out_dir))
    print(json.dumps({
        "ok": bundle.ok,
        "scope": bundle.scope,
        "speech_count": bundle.speech_count,
        "speaker_count": len({
            cell.speaker_id
            for row in bundle.stylometry for cell in row.values
        }),
        "entity_rows": len(bundle.entity_table),
        "stylometry_rows": len(bundle.stylometry),
        "engine": bundle.engine,
        "warnings": bundle.warnings,
        **paths,
    }, ensure_ascii=False, indent=2))
    return 0 if bundle.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
