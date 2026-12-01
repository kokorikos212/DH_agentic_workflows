#!/usr/bin/env python3
"""Scan the six active runtime prompts for post-cutoff leakage.

The active prompt is the note body before the stripped ``<details>`` archive;
YAML frontmatter is metadata, not a runtime prompt.  Hard failures:

* an ISO date on/after 2023-05-10,
* any 2024, 2025 or 2026 year,
* explicit June/May 2023 election phrases, post-2023 phrases or Tempe
  inquiry/trial phrases,
* any Greek character (the experiment prompts are English-only),
* a prompt hash that no longer matches ``EXPERIMENT_MANIFEST.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import frontmatter

DEFAULT_AGENTS = (
    "kyriakos_mitsotakis_agent",
    "alexis_tsipras_agent",
    "nikos_androulakis_agent",
    "dimitrios_koutsoumpas_agent",
    "kyriakos_velopoulos_agent",
    "gianis_varoufakis_agent",
)
DATE_RE = re.compile(r"\b20\d{2}-\d{2}-\d{2}\b")
YEAR_RE = re.compile(r"\b(2024|2025|2026)\b")
GREEK_RE = re.compile(r"[Ͱ-Ͽἀ-῿]")
BARE_2023_RE = re.compile(r"\b2023\b")
HARD_PHRASES = (
    "june 2023", "may 2023", "2023 election", "2023 elections",
    "after 2023", "post-2023", "since 2023",
    "tempe inquiry", "tempe investigation", "tempe trial",
)


def active_body(content: str) -> str:
    return content.split("<details>")[0].strip()


def digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def scan_agent(note_path: Path, cutoff: str,
               manifest: Dict[str, Any]) -> Dict[str, Any]:
    post = frontmatter.load(note_path)
    body = active_body(post.content)
    lowered = body.lower()
    hard: List[str] = []
    warnings: List[str] = []
    for match in DATE_RE.finditer(body):
        if match.group(0) >= cutoff:
            hard.append(f"date {match.group(0)}")
    for match in YEAR_RE.finditer(body):
        hard.append(f"year {match.group(0)}")
    for phrase in HARD_PHRASES:
        if phrase in lowered:
            hard.append(f"phrase {phrase!r}")
    if GREEK_RE.search(body):
        hard.append("Greek characters in an English-only prompt")
    if BARE_2023_RE.search(body) and "2023-" not in body:
        warnings.append("bare 2023 mention; review manually")
    if "tempe" in lowered and not any(
            phrase in lowered for phrase in HARD_PHRASES):
        warnings.append("tempe mention without inquiry/trial phrase; "
                        "review manually")
    current_hash = digest(body)
    expected = (manifest.get("agents", {}).get(note_path.parent.name, {})
                or {}).get("prompt_sha256")
    hash_matches = bool(expected) and expected == current_hash
    if expected and not hash_matches:
        hard.append("prompt hash does not match the locked manifest")
    return {
        "agent_id": note_path.parent.name,
        "prompt_chars": len(body),
        "prompt_sha256": current_hash,
        "manifest_sha256": expected or "",
        "hash_matches": hash_matches,
        "hard_flags": hard,
        "warnings": warnings,
        "passes": not hard,
        "active_body": body,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Scan active prompts for post-cutoff leakage.")
    parser.add_argument("--root", default="data/temporal_cutoff_20230509")
    parser.add_argument("--cutoff-date", default="2023-05-10")
    parser.add_argument("--agents", default=",".join(DEFAULT_AGENTS))
    parser.add_argument("--manifest", default="")
    parser.add_argument("--json-out", default="")
    parser.add_argument("--md-out", default="")
    args = parser.parse_args()

    root = Path(args.root).expanduser().resolve()
    manifest_path = Path(args.manifest) if args.manifest else (
        root / "EXPERIMENT_MANIFEST.json")
    manifest = (json.loads(manifest_path.read_text(encoding="utf-8"))
                if manifest_path.is_file() else {})
    agent_ids = [item.strip() for item in args.agents.split(",")
                 if item.strip()]
    rows = {}
    for agent_id in agent_ids:
        note = root / "data/users/Panos/agents" / agent_id / "agent.md"
        rows[agent_id] = scan_agent(note, args.cutoff_date, manifest)
    report = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "cutoff_date": args.cutoff_date,
        "manifest": str(manifest_path),
        "agents": rows,
        "passes": all(row["passes"] for row in rows.values()),
    }
    json_path = Path(args.json_out) if args.json_out else (
        root / "PROMPT_LEAKAGE_SCAN.json")
    md_path = Path(args.md_out) if args.md_out else (
        root / "PROMPT_LEAKAGE_SCAN.md")
    json_path.write_text(json.dumps({
        key: value for key, value in report.items() if key != "agents"
    } | {"agents": {
        agent_id: {key: value for key, value in row.items()
                   if key != "active_body"}
        for agent_id, row in rows.items()
    }}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = [
        f"# Prompt leakage scan — {args.cutoff_date}",
        "",
        "Active body only (frontmatter and `<details>` archive excluded).",
        "",
        "| Agent | Chars | SHA-256 | Hash locked | Hard flags | Warnings | Pass |",
        "|---|---:|---|---|---|---|---|",
    ]
    for agent_id, row in rows.items():
        lines.append(
            f"| `{agent_id}` | {row['prompt_chars']} | "
            f"`{row['prompt_sha256'][:12]}…` | "
            f"{'yes' if row['hash_matches'] else '**NO**'} | "
            f"{'; '.join(row['hard_flags']) or '—'} | "
            f"{'; '.join(row['warnings']) or '—'} | "
            f"{'yes' if row['passes'] else '**NO**'} |")
    lines.append("")
    md_path.write_text("\n".join(lines), encoding="utf-8")
    for agent_id, row in rows.items():
        print(f"{agent_id}: pass={row['passes']} "
              f"hash_locked={row['hash_matches']} "
              f"hard={row['hard_flags']} warnings={row['warnings']}")
    print(f"wrote {json_path} and {md_path}")
    if not report["passes"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
