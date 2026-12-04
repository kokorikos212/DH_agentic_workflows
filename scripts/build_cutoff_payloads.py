#!/usr/bin/env python3
"""Build the pre-cutoff RAG payload root used by mining and prompt distillation.

For every agent payload under ``--source-root`` keep only chunks whose
``metadata.session_date`` (or ``sitting_date``) is a real date strictly
before ``--cutoff-date``.  Undated chunks are dropped.  The Hellenic
Androulakis payload is replaced by his harvested European Parliament
records, which are the only pre-cutoff parliamentary evidence for him.

The output root can be passed to ``mine_persona_vectors.py --rag-root`` and
is also the evidence source for ``distill_temporal_prompts.py``.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence

AGENT_ID = "nikos_androulakis_agent"
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _date(chunk: Dict[str, Any]) -> str:
    metadata = chunk.get("metadata") or {}
    for key in ("session_date", "sitting_date", "date"):
        value = metadata.get(key) if isinstance(metadata, dict) else None
        if isinstance(value, str) and DATE_RE.fullmatch(value.strip()):
            return value.strip()
    return ""


def _ep_payload(raw_path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for line in raw_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        rows.append({
            "chunk_id": record["record_id"],
            "agent_id": AGENT_ID,
            "topic": record["debate_title"],
            "stance": record["stance"],
            "text": record["text"],
            "metadata": {
                "sitting_date": record["sitting_date"],
                "session_date": record["sitting_date"],
                "session_id": f"europarl-{record['sitting_date']}",
                "source": record["source"],
                "source_url": record["source_url"],
                "document_id": record["document_id"],
                "debate_title": record["debate_title"],
                "original_language": record["original_language"],
                "speaker_role": record["speaker_role"],
                "speaker_name": record["speaker_name"],
                "speaker_id": f"ep-{record['ep_person_id']}",
                "party": record["party"],
                "intervention_index": record["intervention_index"],
                "delivery": record.get("delivery", ""),
                "is_presiding": False,
                "chunk_method": "sentence",
                "pipeline_version": "europarl-cre-v1",
                "corpus_schema": "europarl-cre-v1",
            },
        })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Filter RAG payloads by an exclusive cutoff date.")
    parser.add_argument(
        "--source-root",
        default="data/parliament_corpus/personas/rag/personas")
    parser.add_argument(
        "--out-root", default="data/temporal_cutoff_20230509/rag/personas")
    parser.add_argument("--cutoff-date", default="2023-05-10")
    parser.add_argument(
        "--ep-raw",
        default="data/temporal_cutoff_20230509/raw/"
                "nikos_androulakis_europarl.jsonl")
    parser.add_argument("--agents", default="",
                        help="Optional comma-separated agent ids")
    args = parser.parse_args()

    source_root = Path(args.source_root).expanduser().resolve()
    out_root = Path(args.out_root).expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    cutoff = args.cutoff_date
    selected = {item.strip() for item in args.agents.split(",") if item.strip()}
    if selected:
        paths = [source_root / f"{agent_id}.json" for agent_id in selected]
    else:
        paths = sorted(source_root.glob("*.json"))

    written = skipped = removed = total = 0
    agents = []
    for path in paths:
        if not path.is_file():
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, list):
            continue
        kept = []
        for chunk in payload:
            total += 1
            date = _date(chunk)
            if date and date < cutoff:
                kept.append(chunk)
            else:
                removed += 1
        if not kept:
            skipped += 1
            continue
        (out_root / path.name).write_text(
            json.dumps(kept, ensure_ascii=False) + "\n", encoding="utf-8")
        written += 1
        agents.append({"agent_id": path.stem, "chunks": len(kept)})

    ep_raw = Path(args.ep_raw).expanduser().resolve()
    ep_records = 0
    if ep_raw.is_file():
        ep_payload = _ep_payload(ep_raw)
        (out_root / f"{AGENT_ID}.json").write_text(
            json.dumps(ep_payload, ensure_ascii=False) + "\n",
            encoding="utf-8")
        ep_records = len(ep_payload)
        if not any(row["agent_id"] == AGENT_ID for row in agents):
            agents.append({"agent_id": AGENT_ID, "chunks": ep_records})
        else:
            for row in agents:
                if row["agent_id"] == AGENT_ID:
                    row["chunks"] = ep_records

    summary = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "cutoff_date": cutoff,
        "source_root": str(source_root),
        "out_root": str(out_root),
        "source_payloads": len(paths),
        "agents_written": written,
        "empty_after_cutoff": skipped,
        "chunks_scanned": total,
        "chunks_removed": removed,
        "androulakis_ep_records": ep_records,
        "agents": sorted(agents, key=lambda row: row["agent_id"]),
    }
    (out_root.parent / "payload_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    print(json.dumps({key: value for key, value in summary.items()
                      if key != "agents"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
