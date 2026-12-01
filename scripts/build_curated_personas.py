#!/usr/bin/env python3
"""Build the curated complete-persona registry.

A persona is **complete** only when all four pieces exist:

1. a valid six-axis ``style_vector`` (all axes 1-5);
2. a non-empty ``persona_anchor``;
3. an archived empirical dossier (``<details>``) in the note body;
4. a non-empty per-persona RAG payload under
   ``data/parliament_corpus/personas/rag/personas/<agent_id>.json``.

The registry has two tiers:

* ``curated``  - the anchor is a real person-specific lens (``Core lens:``)
  or the note was bio-enriched;
* ``fallback`` - the anchor is the generic ``Role and lens:`` fallback, but
  the dossier, vector and payload are complete.

Outputs are intentionally small: a JSONL registry, a SQLite database, a
summary, and one-agent-per-line selection files for the RAG CLI.  The
payloads themselves are not copied.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_VAULT = PROJECT_ROOT / "data" / "users" / "Panos" / "agents"
DEFAULT_RAG_ROOT = (
    PROJECT_ROOT / "data" / "parliament_corpus" / "personas" / "rag"
    / "personas")
DEFAULT_OUT_DIR = (
    PROJECT_ROOT / "data" / "parliament_corpus" / "personas" / "curated")

AXES = (
    "combative_register",
    "epistemic_grounding",
    "figurative_concreteness",
    "formality_syntax",
    "emotional_temperature",
    "deliberative_openness",
)
TIER_CURATED = "curated"
TIER_FALLBACK = "fallback"
_ARCHIVE_MARKER = "<details>"
_DOSSIER_TITLE = "Empirical Dossier (Archived)"
_DISPLAY_NAME = re.compile(r"You are \*\*([^*]+)\*\*")


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def _atomic_json(path: Path, payload: Any) -> None:
    _atomic_text(
        path, json.dumps(payload, ensure_ascii=False, indent=2,
                         sort_keys=True) + "\n")


def _valid_vector(value: Any) -> bool:
    if not isinstance(value, Mapping):
        return False
    for axis in AXES:
        value_axis = value.get(axis)
        if isinstance(value_axis, bool) or not isinstance(
                value_axis, (int, float)):
            return False
        if not 1 <= int(value_axis) <= 5:
            return False
    return True


def _provenance(metadata: Mapping[str, Any]) -> Dict[str, Any]:
    raw = metadata.get("mining_provenance")
    if isinstance(raw, Mapping):
        return dict(raw)
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except ValueError:
            return {}
        return dict(parsed) if isinstance(parsed, Mapping) else {}
    return {}


def _payload_chunks(path: Path) -> int:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return 0
    if isinstance(payload, list):
        return len(payload)
    if isinstance(payload, Mapping):
        chunks = payload.get("chunks") or payload.get("records") or []
        return len(chunks) if isinstance(chunks, list) else 0
    return 0


def _dossier_kind(body: str) -> str:
    # All archived packs contain a ## SIMULATION disclaimer; the useful
    # distinction is whether the pack actually yielded positions.
    if "did not support automated position extraction" in body:
        return "fallback_pack"
    if "## RECURRING POSITIONS" in body:
        return "authored"
    return "archive"


def _archive_chars(body: str) -> int:
    start = body.find(_ARCHIVE_MARKER)
    return len(body[start:]) if start >= 0 else 0


def _display_name(metadata: Mapping[str, Any], body: str,
                  agent_id: str) -> str:
    value = str(metadata.get("display_name") or "").strip()
    if value:
        return value
    match = _DISPLAY_NAME.search(body)
    return match.group(1).strip() if match else agent_id


def _tier(anchor: str, bio_enriched: bool) -> str:
    if anchor.startswith("Core lens:") or bio_enriched:
        return TIER_CURATED
    return TIER_FALLBACK


def _row(agent_id: str, note_path: Path, body: str,
         metadata: Mapping[str, Any], rag_path: Path, rag_chunks: int,
         vector: Mapping[str, Any], anchor: str) -> Dict[str, Any]:
    provenance = _provenance(metadata)
    bio_enriched = metadata.get("bio_enriched") is True
    style = {axis: int(vector[axis]) for axis in AXES}
    return {
        "agent_id": agent_id,
        "display_name": _display_name(metadata, body, agent_id),
        "tier": _tier(anchor, bio_enriched),
        "persona_anchor": anchor,
        "style_vector": style,
        "bio_enriched": bio_enriched,
        "bio_source": str(metadata.get("bio_source") or ""),
        "dossier_kind": _dossier_kind(body),
        "dossier_archive_chars": _archive_chars(body),
        "note_path": str(note_path.resolve()),
        "rag_payload": str(rag_path.resolve()),
        "rag_chunks": rag_chunks,
        "train_sessions": provenance.get("train_sessions"),
        "held_out_sessions": provenance.get("held_out_sessions"),
        "mining_provenance": provenance,
        "ready_for_rag": True,
    }


def _create_database(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    if temporary.exists():
        temporary.unlink()
    connection = sqlite3.connect(temporary)
    try:
        connection.executescript(
            """
            CREATE TABLE personas (
                agent_id TEXT PRIMARY KEY,
                display_name TEXT NOT NULL,
                tier TEXT NOT NULL,
                persona_anchor TEXT NOT NULL,
                style_vector_json TEXT NOT NULL,
                combative_register INTEGER NOT NULL,
                epistemic_grounding INTEGER NOT NULL,
                figurative_concreteness INTEGER NOT NULL,
                formality_syntax INTEGER NOT NULL,
                emotional_temperature INTEGER NOT NULL,
                deliberative_openness INTEGER NOT NULL,
                bio_enriched INTEGER NOT NULL,
                bio_source TEXT,
                dossier_kind TEXT NOT NULL,
                dossier_archive_chars INTEGER NOT NULL,
                note_path TEXT NOT NULL,
                rag_payload TEXT NOT NULL,
                rag_chunks INTEGER NOT NULL,
                train_sessions INTEGER,
                held_out_sessions INTEGER,
                ready_for_rag INTEGER NOT NULL
            );
            CREATE INDEX personas_tier ON personas(tier);
            CREATE INDEX personas_rag_chunks ON personas(rag_chunks);
            """
        )
        for row in rows:
            style = row["style_vector"]
            connection.execute(
                """
                INSERT INTO personas (
                    agent_id, display_name, tier, persona_anchor,
                    style_vector_json, combative_register,
                    epistemic_grounding, figurative_concreteness,
                    formality_syntax, emotional_temperature,
                    deliberative_openness, bio_enriched, bio_source,
                    dossier_kind, dossier_archive_chars, note_path,
                    rag_payload, rag_chunks, train_sessions,
                    held_out_sessions, ready_for_rag
                ) VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?
                )
                """,
                (
                    row["agent_id"], row["display_name"], row["tier"],
                    row["persona_anchor"],
                    json.dumps(style, sort_keys=True),
                    *(style[axis] for axis in AXES),
                    int(row["bio_enriched"]), row["bio_source"],
                    row["dossier_kind"], row["dossier_archive_chars"],
                    row["note_path"], row["rag_payload"], row["rag_chunks"],
                    row["train_sessions"], row["held_out_sessions"],
                    int(row["ready_for_rag"]),
                ),
            )
        connection.commit()
    finally:
        connection.close()
    os.replace(temporary, path)


def _summary(rows: Sequence[Mapping[str, Any]],
             incomplete: Sequence[Mapping[str, Any]],
             total_notes: int, vault: Path, rag_root: Path) -> Dict[str, Any]:
    tiers = Counter(row["tier"] for row in rows)
    kinds = Counter(row["dossier_kind"] for row in rows)
    reasons = Counter(
        reason for row in incomplete for reason in row["reasons"])
    return {
        "generated_at": _utc_now(),
        "vault": str(vault.resolve()),
        "rag_root": str(rag_root.resolve()),
        "criteria": {
            "style_vector": "all six axes present and in 1..5",
            "persona_anchor": "non-empty",
            "dossier": f"{_ARCHIVE_MARKER} with {_DOSSIER_TITLE}",
            "rag_payload": "non-empty JSON list",
        },
        "counts": {
            "total_notes": total_notes,
            "complete": len(rows),
            "curated": tiers.get(TIER_CURATED, 0),
            "fallback": tiers.get(TIER_FALLBACK, 0),
            "incomplete": len(incomplete),
        },
        "dossier_kinds": dict(sorted(kinds.items())),
        "incomplete_reasons": dict(sorted(reasons.items())),
        "rag_chunks": {
            "complete": sum(int(row["rag_chunks"]) for row in rows),
            "curated": sum(int(row["rag_chunks"]) for row in rows
                           if row["tier"] == TIER_CURATED),
            "fallback": sum(int(row["rag_chunks"]) for row in rows
                            if row["tier"] == TIER_FALLBACK),
        },
        "outputs": {
            "jsonl": "complete_personas.jsonl",
            "sqlite": "complete_personas.db",
            "summary": "complete_personas_summary.json",
            "rag_agents_all": "rag_agents.txt",
            "rag_agents_curated": "rag_agents_curated.txt",
            "rag_agents_fallback": "rag_agents_fallback.txt",
            "incomplete": "incomplete_personas.jsonl",
        },
    }


def build(vault: Path = DEFAULT_VAULT, rag_root: Path = DEFAULT_RAG_ROOT,
          out_dir: Path = DEFAULT_OUT_DIR, *, dry_run: bool = False
          ) -> Dict[str, Any]:
    if not vault.is_dir():
        raise SystemExit(f"vault not found: {vault}")
    if not rag_root.is_dir():
        raise SystemExit(f"RAG payload root not found: {rag_root}")

    complete: List[Dict[str, Any]] = []
    incomplete: List[Dict[str, Any]] = []
    notes = sorted(vault.glob("*/agent.md"), key=lambda p: p.parent.name)
    for note_path in notes:
        agent_id = note_path.parent.name
        import frontmatter

        post = frontmatter.load(note_path)
        metadata = dict(post.metadata or {})
        body = post.content or ""
        vector = metadata.get("style_vector")
        anchor = str(metadata.get("persona_anchor") or "").strip()
        rag_path = rag_root / f"{agent_id}.json"
        rag_chunks = _payload_chunks(rag_path) if rag_path.is_file() else 0
        reasons = []
        if not _valid_vector(vector):
            reasons.append("no_style_vector")
        if not anchor:
            reasons.append("no_persona_anchor")
        if _ARCHIVE_MARKER not in body or _DOSSIER_TITLE not in body:
            reasons.append("no_dossier_archive")
        if not rag_path.is_file():
            reasons.append("no_rag_payload")
        elif rag_chunks <= 0:
            reasons.append("empty_rag_payload")
        if reasons:
            incomplete.append({
                "agent_id": agent_id,
                "reasons": reasons,
                "has_style_vector": _valid_vector(vector),
                "has_persona_anchor": bool(anchor),
                "has_dossier_archive": (
                    _ARCHIVE_MARKER in body and _DOSSIER_TITLE in body),
                "has_rag_payload": rag_path.is_file(),
                "rag_chunks": rag_chunks,
            })
            continue
        complete.append(_row(
            agent_id, note_path, body, metadata, rag_path, rag_chunks,
            vector, anchor))

    complete.sort(key=lambda row: (row["tier"], row["agent_id"]))
    incomplete.sort(key=lambda row: row["agent_id"])
    summary = _summary(complete, incomplete, len(notes), vault, rag_root)

    if dry_run:
        return summary

    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl = "".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
        for row in complete)
    _atomic_text(out_dir / "complete_personas.jsonl", jsonl)
    _create_database(out_dir / "complete_personas.db", complete)
    _atomic_text(
        out_dir / "incomplete_personas.jsonl",
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
                for row in incomplete))
    _atomic_text(
        out_dir / "rag_agents.txt",
        "\n".join(row["agent_id"] for row in complete) + "\n")
    _atomic_text(
        out_dir / "rag_agents_curated.txt",
        "\n".join(row["agent_id"] for row in complete
                  if row["tier"] == TIER_CURATED) + "\n")
    _atomic_text(
        out_dir / "rag_agents_fallback.txt",
        "\n".join(row["agent_id"] for row in complete
                  if row["tier"] == TIER_FALLBACK) + "\n")
    _atomic_json(out_dir / "complete_personas_summary.json", summary)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build the complete-persona registry for curated RAG.")
    parser.add_argument("--vault-dir", default=str(DEFAULT_VAULT))
    parser.add_argument("--rag-root", default=str(DEFAULT_RAG_ROOT))
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    summary = build(
        Path(args.vault_dir).expanduser().resolve(),
        Path(args.rag_root).expanduser().resolve(),
        Path(args.out_dir).expanduser().resolve(),
        dry_run=args.dry_run)
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
