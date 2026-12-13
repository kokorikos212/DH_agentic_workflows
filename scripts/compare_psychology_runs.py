#!/usr/bin/env python3
"""Side-by-side comparison of two psychology-probe runs.

Reports per-probe RAG cosine, latency/token deltas, sentence-length variance
and rhetorical cadence, the known mid-word chunk starts from the audit, and a
small factual/coverage checklist for Q01, Q04 and Q05.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence

_SENTENCE_SPLIT = re.compile(r"(?<=[.!;·?])\s+")
_KNOWN_FRAGMENTS = {"μεία", "ιδήποτε", "κο", "α", "υχώς", "ην"}


def _load(path: str) -> Dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _by_probe(run: Mapping[str, Any]) -> Dict[str, Dict[str, Any]]:
    return {row["probe_id"]: row for row in run.get("probes") or []}


def _sentences(text: str) -> List[str]:
    return [part.strip() for part in _SENTENCE_SPLIT.split(text or "")
            if part.strip()]


def _cadence(text: str) -> Dict[str, float]:
    sentences = _sentences(text)
    lengths = [len(sentence.split()) for sentence in sentences]
    if not lengths:
        return {"sentences": 0, "mean_words": 0.0, "std_words": 0.0,
                "cv": 0.0, "questions": 0, "commas_per_sentence": 0.0,
                "subordinators": 0}
    mean = statistics.mean(lengths)
    std = statistics.pstdev(lengths) if len(lengths) > 1 else 0.0
    subordinators = sum(
        1 for word in ("ενώ", "ότι", "διότι", "καθώς", "επειδή", "όταν",
                       "αν", "μολονότι", "παρότι", "ώστε", "εφόσον")
        if word in (text or "").lower())
    return {
        "sentences": len(sentences),
        "mean_words": round(mean, 2),
        "std_words": round(std, 2),
        "cv": round(std / mean, 3) if mean else 0.0,
        "questions": (text or "").count(";"),
        "commas_per_sentence": round(
            (text or "").count(",") / len(sentences), 2),
        "subordinators": subordinators,
    }


def _first_body_token(text: str) -> str:
    body = re.sub(r"^\[[^\]]*\]\s*", "", text or "").strip()
    return body.split()[0] if body.split() else ""


def _boundary_hits(row: Mapping[str, Any]) -> int:
    hits = 0
    for chunk in row.get("retrieved_chunks") or []:
        token = _first_body_token(str(chunk.get("text") or ""))
        if token.casefold().strip(".,;:·…!?") in _KNOWN_FRAGMENTS:
            hits += 1
    return hits


def _coverage(row: Mapping[str, Any]) -> Dict[str, bool]:
    text = str(row.get("agent_response") or "").lower()
    return {
        "mentions_npl": "κόκκινα δάνεια" in text,
        "mentions_contingent": "εξαρτώμεν" in text or "contingent" in text,
        "mentions_health": "υγεία" in text or "υγείας" in text,
        "mentions_universities": "πανεπιστήμ" in text,
        "mentions_diaskep": "διασκεπ" in text or "διαβουλευτικ" in text,
        "mentions_accountability": "λογοδοτ" in text,
        "mentions_ppc_or_banks": "δεη" in text or "τράπεζ" in text,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="compare_psychology_runs")
    parser.add_argument("old")
    parser.add_argument("new")
    parser.add_argument("--output", default="")
    args = parser.parse_args(argv)
    old, new = _load(args.old), _load(args.new)
    old_rows, new_rows = _by_probe(old), _by_probe(new)
    lines = [
        "# Varoufakis probe — before/after pipeline comparison",
        "",
        f"- **Before:** `{args.old}`",
        f"- **After:** `{args.new}`",
        "",
        "## Retrieval and generation",
        "",
        "| Probe | Top cosine old | Top cosine new | Δ cosine | "
        "Latency old/new ms | Completion tok old/new |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for probe in sorted(old_rows):
        a, b = old_rows[probe], new_rows.get(probe, {})
        old_score = float(a.get("top_cosine_score") or 0.0)
        new_score = float(b.get("top_cosine_score") or 0.0)
        old_stats = a.get("generation_stats") or {}
        new_stats = b.get("generation_stats") or {}
        lines.append(
            f"| {probe} | {old_score:.4f} | {new_score:.4f} | "
            f"{new_score - old_score:+.4f} | "
            f"{old_stats.get('latency_ms', 0)} / "
            f"{new_stats.get('latency_ms', 0)} | "
            f"{old_stats.get('completion_tokens', 0)} / "
            f"{new_stats.get('completion_tokens', 0)} |")
    lines.extend([
        "",
        "## Sentence length and rhetorical cadence",
        "",
        "| Probe | Mean words old/new | Sentence SD old/new | "
        "CV old/new | Questions old/new | Commas/sentence old/new |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for probe in sorted(old_rows):
        a = _cadence(str(old_rows[probe].get("agent_response") or ""))
        b = _cadence(str(new_rows.get(probe, {}).get("agent_response") or ""))
        lines.append(
            f"| {probe} | {a['mean_words']} / {b['mean_words']} | "
            f"{a['std_words']} / {b['std_words']} | "
            f"{a['cv']} / {b['cv']} | "
            f"{a['questions']} / {b['questions']} | "
            f"{a['commas_per_sentence']} / "
            f"{b['commas_per_sentence']} |")
    lines.extend([
        "",
        "## Chunk boundaries (known audit fragments at body start)",
        "",
        "| Probe | Before | After |",
        "|---|---:|---:|",
    ])
    for probe in sorted(old_rows):
        lines.append(
            f"| {probe} | {_boundary_hits(old_rows[probe])} | "
            f"{_boundary_hits(new_rows.get(probe, {}))} |")
    lines.extend([
        "",
        "Known fragments checked: " + ", ".join(sorted(_KNOWN_FRAGMENTS)),
        "",
        "## Q01 / Q04 / Q05 coverage checklist",
        "",
        "| Probe | Check | Before | After |",
        "|---|---|---|---|",
    ])
    for probe in ("Q01", "Q04", "Q05"):
        a = _coverage(old_rows.get(probe, {}))
        b = _coverage(new_rows.get(probe, {}))
        for key in a:
            lines.append(
                f"| {probe} | {key} | {'yes' if a[key] else 'no'} | "
                f"{'yes' if b.get(key) else 'no'} |")
    lines.extend([
        "",
        "## Answers side by side",
        "",
    ])
    for probe in sorted(old_rows):
        lines.extend([
            f"### {probe}",
            "",
            "**Before:**",
            "",
            "> " + str(old_rows[probe].get("agent_response") or "").replace(
                "\n", "\n> "),
            "",
            "**After:**",
            "",
            "> " + str(new_rows.get(probe, {}).get(
                "agent_response") or "").replace("\n", "\n> "),
            "",
        ])
    markdown = "\n".join(lines)
    print(markdown)
    if args.output:
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(markdown + "\n", encoding="utf-8")
        print(f"\nSaved comparison to {path.resolve()}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
