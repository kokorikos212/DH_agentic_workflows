#!/usr/bin/env python3
"""Audit the isolated temporal-cutoff persona stores.

Reads each agent's embedded Qdrant SQLite points read-only and writes
``AUDIT.json`` / ``AUDIT.md`` with the verification keys the experiment
manifest expects: ``kept_points``, ``post_cutoff_points`` and
``undated_points``.  Exit status is non-zero when any agent fails.

Example::

    venv/bin/python scripts/audit_temporal_cutoff.py --root data/temporal_cutoff_20230509
"""

from __future__ import annotations

import argparse
import collections
import json
import pickle
import re
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_AGENTS = (
    "kyriakos_mitsotakis_agent",
    "alexis_tsipras_agent",
    "nikos_androulakis_agent",
    "dimitrios_koutsoumpas_agent",
    "kyriakos_velopoulos_agent",
    "gianis_varoufakis_agent",
)
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _payload_date(payload: Dict[str, Any]) -> str:
    for key in ("sitting_date", "session_date"):
        value = payload.get(key)
        if isinstance(value, str) and DATE_RE.fullmatch(value.strip()):
            return value.strip()
    return ""


def audit_agent(root: Path, user: str, agent_id: str,
                cutoff: str) -> Dict[str, Any]:
    database = (root / "data" / "users" / user / "agents" / agent_id
                / "rag" / "qdrant" / "collection" / "persona_memory"
                / "storage.sqlite")
    if not database.is_file():
        return {
            "agent_id": agent_id,
            "error": f"missing store: {database}",
            "total_points": 0, "kept_points": 0,
            "post_cutoff_points": 0, "undated_points": 0,
            "foreign_agent_points": 0, "passes": False,
        }
    con = sqlite3.connect(f"file:{database}?mode=ro", uri=True)
    total = kept = post = undated = foreign = 0
    first_date = ""
    last_date = ""
    stances: collections.Counter = collections.Counter()
    sources: collections.Counter = collections.Counter()
    try:
        for (blob,) in con.execute("select point from points"):
            total += 1
            point = pickle.loads(blob)
            payload = dict(point.payload or {})
            if str(payload.get("agent_id") or "") != agent_id:
                foreign += 1
            date = _payload_date(payload)
            if not date:
                undated += 1
            elif date >= cutoff:
                post += 1
            else:
                kept += 1
                first_date = date if not first_date or date < first_date else first_date
                last_date = date if not last_date or date > last_date else last_date
            stances[str(payload.get("stance") or "")] += 1
            sources[str(payload.get("source") or "")] += 1
    finally:
        con.close()
    return {
        "agent_id": agent_id,
        "store": str(database),
        "total_points": total,
        "kept_points": kept,
        "post_cutoff_points": post,
        "undated_points": undated,
        "foreign_agent_points": foreign,
        "first_kept_date": first_date,
        "last_kept_date": last_date,
        "stances": dict(sorted(stances.items())),
        "sources": dict(sorted(sources.items())),
        "passes": (kept > 0 and post == 0 and undated == 0
                   and foreign == 0),
    }


def _markdown(report: Dict[str, Any]) -> str:
    lines = [
        f"# Temporal cutoff audit — {report['cutoff_date']}",
        "",
        "Strict rule: `sitting_date` must be a real date strictly before "
        f"{report['cutoff_date']}. Post-cutoff and undated points fail.",
        "",
        "| Agent | Total | Kept | Post-cutoff | Undated | Kept range | Sources | Pass |",
        "|---|---:|---:|---:|---:|---|---|---|",
    ]
    for agent_id, row in report["agents"].items():
        source = ", ".join(row.get("sources") or {}) or "—"
        lines.append(
            f"| `{agent_id}` | {row.get('total_points', 0):,} | "
            f"{row.get('kept_points', 0):,} | "
            f"{row.get('post_cutoff_points', 0):,} | "
            f"{row.get('undated_points', 0):,} | "
            f"{row.get('first_kept_date') or '—'} .. "
            f"{row.get('last_kept_date') or '—'} | {source} | "
            f"{'yes' if row.get('passes') else '**NO**'} |")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Audit pre-cutoff Qdrant stores.")
    parser.add_argument("--root", default="data/temporal_cutoff_20230509")
    parser.add_argument("--user", default="Panos")
    parser.add_argument("--cutoff-date", default="2023-05-10")
    parser.add_argument("--agents", default=",".join(DEFAULT_AGENTS))
    parser.add_argument("--json-out", default="")
    parser.add_argument("--md-out", default="")
    args = parser.parse_args()

    root = Path(args.root).expanduser().resolve()
    agent_ids = [item.strip() for item in args.agents.split(",")
                 if item.strip()]
    agents = {agent_id: audit_agent(
        root, args.user, agent_id, args.cutoff_date)
        for agent_id in agent_ids}
    report = {
        "cutoff_date": args.cutoff_date,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "store_root": str(root),
        "agents": agents,
        "passes": all(row["passes"] for row in agents.values()),
    }
    json_path = Path(args.json_out) if args.json_out else root / "AUDIT.json"
    md_path = Path(args.md_out) if args.md_out else root / "AUDIT.md"
    json_path.write_text(json.dumps(
        report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(_markdown(report), encoding="utf-8")
    for agent_id, row in agents.items():
        print(f"{agent_id}: total={row.get('total_points', 0)} "
              f"kept={row.get('kept_points', 0)} "
              f"post={row.get('post_cutoff_points', 0)} "
              f"undated={row.get('undated_points', 0)} "
              f"foreign={row.get('foreign_agent_points', 0)} "
              f"pass={row.get('passes')}")
    print(f"wrote {json_path} and {md_path}")
    if not report["passes"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
