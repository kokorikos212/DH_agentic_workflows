#!/usr/bin/env python3
"""Localize persona anchors into Greek without touching note bodies.

The parametric prompt compiler renders ``persona_anchor`` at the top of a
compiled prompt.  An English anchor therefore primes Latin-script tokens in an
otherwise Greek prompt.  This tool rewrites only the ``persona_anchor`` YAML
value; the note body, ``<details>`` archive and every other key stay
byte-identical.

It is mapping-driven and deliberately does not machine-translate the whole
library: pass a JSON object of ``agent_id -> Greek anchor`` for the agents in
the run.  Re-running is idempotent; an unchanged anchor is left alone.

    venv/bin/python scripts/localize_persona_anchors_el.py \
        --mapping data/temporal_cutoff_20230509/persona_anchors_el.json
"""

from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path


def _yaml_quote(value: str) -> str:
    """A single-quoted YAML scalar; embedded quotes are doubled."""
    return "'" + value.replace("'", "''") + "'"


def _replace_anchor(text: str, anchor: str) -> str:
    """Replace the top-level persona_anchor value, preserving everything else."""
    if not text.startswith("---\n"):
        raise ValueError("note does not start with YAML frontmatter")
    end = text.find("\n---\n", 4)
    if end < 0:
        raise ValueError("note has no closing frontmatter fence")
    front = text[: end + 1].splitlines(keepends=True)
    body = text[end + 1:]
    out: list[str] = []
    replaced = False
    index = 0
    while index < len(front):
        line = front[index]
        if line.startswith("persona_anchor:"):
            if replaced:
                raise ValueError("duplicate persona_anchor key")
            # A plain scalar may continue on indented lines; a block scalar
            # does too. Replace the whole value with one quoted line and
            # skip its continuation lines.
            index += 1
            while index < len(front) and front[index].startswith((" ", "\t")):
                index += 1
            out.append(f"persona_anchor: {_yaml_quote(anchor)}\n")
            replaced = True
            continue
        out.append(line)
        index += 1
    if not replaced:
        # Insert before the closing fence in an otherwise valid frontmatter.
        out.append(f"persona_anchor: {_yaml_quote(anchor)}\n")
    return "".join(out) + body


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Rewrite persona_anchor values into Greek.")
    parser.add_argument(
        "--root", default="data/temporal_cutoff_20230509",
        help="Project root containing data/users/<user>/agents")
    parser.add_argument("--user", default="Panos")
    parser.add_argument("--mapping", required=True,
                        help="JSON object mapping agent_id to Greek anchor")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    root = Path(args.root).expanduser().resolve()
    mapping = json.loads(Path(args.mapping).expanduser().read_text(
        encoding="utf-8"))
    if not isinstance(mapping, dict):
        raise SystemExit("mapping must be a JSON object")
    agents = root / "data" / "users" / args.user / "agents"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    backup = root / "backups" / f"agent_md_anchors_prev_{stamp}"
    if not args.dry_run:
        backup.mkdir(parents=True, exist_ok=True)

    for agent_id, anchor in mapping.items():
        agent_id = str(agent_id).strip()
        anchor = str(anchor).strip()
        if not agent_id or not anchor:
            print(f"skip blank entry: {agent_id!r}")
            continue
        note = agents / agent_id / "agent.md"
        if not note.is_file():
            print(f"skip {agent_id}: note not found")
            continue
        original = note.read_text(encoding="utf-8")
        try:
            updated = _replace_anchor(original, anchor)
        except ValueError as exc:
            print(f"skip {agent_id}: {exc}")
            continue
        if updated == original:
            print(f"already localized: {agent_id}")
            continue
        print(f"{agent_id}: {len(anchor)} Greek chars")
        if args.dry_run:
            continue
        shutil.copy2(note, backup / f"{agent_id}.agent.md")
        note.write_text(updated, encoding="utf-8")
    if not args.dry_run:
        print(f"backup: {backup}")


if __name__ == "__main__":
    main()
