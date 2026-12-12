#!/usr/bin/env python3
"""Scan the Greek-native baseline prompts for post-cutoff leakage.

Same cutoff rule as ``scan_temporal_prompt_leakage.py`` (strictly before
2023-05-10), but Greek is the expected prompt language, not a failure. Hard
flags are dates/years on or after the cutoff, explicit post-cutoff election
or Tempe inquiry/trial phrases, and a prompt hash that does not match the
Greek manifest.

    venv/bin/python scripts/scan_temporal_prompt_leakage_greek.py
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path

import frontmatter

ROOT = Path("data/temporal_cutoff_20230509")
AGENTS = (
    "kyriakos_mitsotakis_agent",
    "alexis_tsipras_agent",
    "nikos_androulakis_agent",
    "dimitrios_koutsoumpas_agent",
    "kyriakos_velopoulos_agent",
    "gianis_varoufakis_agent",
)
CUTOFF = "2023-05-10"

DATE_RE = re.compile(r"\b20\d{2}-\d{2}-\d{2}\b")
GREEK_DATE_RE = re.compile(r"\b\d{1,2}[/.-]\d{1,2}[/.-]20\d{2}\b")
YEAR_RE = re.compile(r"\b(2024|2025|2026)\b")
BARE_2023_RE = re.compile(r"\b2023\b")
GREEK_HARD_PHRASES = (
    "ιούνιος 2023", "ιούνιου 2023", "ιουνίου 2023",
    "μάιος 2023", "μαΐου 2023", "μαϊου 2023",
    "εκλογές 2023", "εκλογών 2023", "εκλογές του 2023",
    "μετά το 2023", "από το 2023", "το 2024", "το 2025", "το 2026",
    "έρευνα για τα τέμπη", "δίκη για τα τέμπη", "υπόθεση τεμπών",
)


def active_body(content: str) -> str:
    return content.split("<details>")[0].strip()


def digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def scan(agent_id: str, manifest: dict) -> dict:
    note = ROOT / "data/users/Panos/agents" / agent_id / "agent.md"
    body = active_body(frontmatter.load(note).content)
    lowered = body.casefold()
    hard: list[str] = []
    warnings: list[str] = []
    for match in DATE_RE.finditer(body):
        if match.group(0) >= CUTOFF:
            hard.append(f"date {match.group(0)}")
    for match in GREEK_DATE_RE.finditer(body):
        parts = re.split(r"[/.-]", match.group(0))
        iso = f"{parts[2]}-{int(parts[1]):02d}-{int(parts[0]):02d}"
        if iso >= CUTOFF:
            hard.append(f"date {match.group(0)}")
    for match in YEAR_RE.finditer(body):
        hard.append(f"year {match.group(0)}")
    for phrase in GREEK_HARD_PHRASES:
        if phrase in lowered:
            hard.append(f"phrase {phrase!r}")
    if BARE_2023_RE.search(body) and "2023-" not in body:
        warnings.append("bare 2023 mention; review manually")
    current = digest(body)
    expected = (manifest.get("agents", {}).get(agent_id, {})
                or {}).get("prompt_sha256", "")
    if expected and expected != current:
        hard.append("prompt hash does not match the Greek manifest")
    latin = sum(1 for c in body if c.isascii() and c.isalpha())
    return {
        "agent_id": agent_id,
        "prompt_chars": len(body),
        "prompt_sha256": current,
        "manifest_sha256": expected,
        "hash_matches": bool(expected) and expected == current,
        "latin_letters": latin,
        "hard_flags": hard,
        "warnings": warnings,
        "passes": not hard,
        "active_body": body,
    }


def main() -> None:
    manifest = json.loads(
        (ROOT / "EXPERIMENT_MANIFEST.json").read_text(encoding="utf-8"))
    rows = {agent_id: scan(agent_id, manifest) for agent_id in AGENTS}
    report = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "cutoff_date": CUTOFF,
        "prompt_language": "el",
        "passes": all(row["passes"] for row in rows.values()),
        "agents": rows,
    }
    (ROOT / "PROMPT_LEAKAGE_SCAN_GREEK.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")

    lines = [
        "# Prompt leakage scan — Greek-native baseline (2023-05-10)",
        "",
        "Active body only (frontmatter and `<details>` archive excluded). "
        "Greek is the expected prompt language; the scan checks cutoff "
        "leakage and manifest hashes.",
        "",
        "| Agent | Chars | SHA-256 | Hash locked | Latin letters | Hard flags | Warnings | Pass |",
        "|---|---:|---|---|---:|---|---|---|",
    ]
    for agent_id, row in rows.items():
        flags = "; ".join(row["hard_flags"]) or "—"
        warnings = "; ".join(row["warnings"]) or "—"
        lines.append(
            f"| `{agent_id}` | {row['prompt_chars']} | "
            f"`{row['prompt_sha256'][:12]}…` | "
            f"{'yes' if row['hash_matches'] else 'no'} | "
            f"{row['latin_letters']} | {flags} | {warnings} | "
            f"{'yes' if row['passes'] else 'no'} |")
    (ROOT / "PROMPT_LEAKAGE_SCAN_GREEK.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8")
    print("passes:", report["passes"])
    for agent_id, row in rows.items():
        print(agent_id, "passes" if row["passes"] else "FAILS",
              row["hard_flags"] or "", row["warnings"] or "")


if __name__ == "__main__":
    main()
