#!/usr/bin/env python
"""Build corpus-grounded politician personas for the studio.

The pipeline has four stages:

1. ``roster`` canonicalises the speaker names in ``authors.jsonl`` and assigns
   one stable agent id per politician.
2. ``evidence`` packs the representative speeches, RAG chunks and style
   statistics for one or more roster entries.
3. ``author`` asks the configured chat provider to write the agent note from
   an evidence pack. Notes are staged; nothing enters the agent library until
   ``install`` is run.
4. ``install`` validates and copies the staged notes into
   ``data/users/<user>/agents/<agent_id>/agent.md``.

Examples:
    python scripts/parliament_personas.py roster --user Panos
    python scripts/parliament_personas.py evidence --limit 5
    python scripts/parliament_personas.py author --limit 5
    python scripts/parliament_personas.py install --limit 5
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Optional

import frontmatter

PROJECT_ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location(
    "talos_src", PROJECT_ROOT / "src" / "__init__.py",
    submodule_search_locations=[str(PROJECT_ROOT / "src")],
)
_module = importlib.util.module_from_spec(_spec)
sys.modules["talos_src"] = _module
_spec.loader.exec_module(_module)

from talos_src import paths as talos_paths  # noqa: E402

talos_paths.bind_engine_paths()
try:
    from src.config import config as engine_config  # noqa: E402

    engine_config.load_env()
except Exception:  # noqa: BLE001 — a missing .env is reported by the client
    pass

from talos_src.core.parliament.personas.author import (  # noqa: E402
    author_pack,
    build_prompt,
    load_pack,
)
from talos_src.core.parliament.personas.evidence import (  # noqa: E402
    build_evidence,
    load_roster,
    write_evidence,
)
from talos_src.core.parliament.personas.rag import (  # noqa: E402
    load_json,
    prepare_persona_rag,
)
from talos_src.core.parliament.personas.roster import (  # noqa: E402
    build_roster,
    write_roster,
)
from talos_src.core.vault.prompt_writer import (  # noqa: E402
    write_agent_note,
)


def _default_out(corpus_root: str) -> str:
    return str(Path(corpus_root) / "personas")


def _command_roster(args: argparse.Namespace) -> int:
    entries, summary = build_roster(
        Path(args.corpus_root),
        library_dir=Path(args.library) if args.library else None,
        with_export_counts=not args.no_export_counts,
    )
    paths = write_roster(entries, Path(args.out), summary)
    payload = {"command": "roster", **summary, "paths": paths}
    print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


def _command_evidence(args: argparse.Namespace) -> int:
    roster_path = Path(args.roster) if args.roster else (
        Path(args.out) / "roster.jsonl")
    roster = load_roster(roster_path)
    packs = build_evidence(
        Path(args.corpus_root), roster,
        agent_ids=args.agent_id or None,
        limit=args.limit,
        tiers=args.tiers.split(","),
        max_speeches=args.max_speeches,
        max_chunks=args.max_chunks,
    )
    paths = write_evidence(packs, Path(args.out) / "evidence")
    payload = {
        "command": "evidence",
        "packs": len(packs),
        "roster": str(roster_path),
        "paths": paths,
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


def _command_author(args: argparse.Namespace) -> int:
    evidence_dir = (
        Path(args.evidence_dir) if args.evidence_dir
        else Path(args.out) / "evidence")
    notes_dir = (
        Path(args.notes_dir) if args.notes_dir
        else Path(args.out) / "agents")
    roster_path = (
        Path(args.roster) if args.roster
        else Path(args.out) / "roster.jsonl")
    roster = {
        row.get("agent_id"): row for row in load_roster(roster_path)}
    wanted = set(args.agent_id or [])
    selected = []
    skipped_existing = 0
    skipped_resume = 0
    for path in sorted(evidence_dir.glob("*.json")):
        agent_id = path.stem
        if wanted and agent_id not in wanted:
            continue
        entry = roster.get(agent_id) or {}
        if (entry.get("status") == "existing"
                and not args.include_existing):
            skipped_existing += 1
            continue
        note_path = notes_dir / agent_id / "agent.md"
        if note_path.is_file() and not args.force and not args.no_resume:
            skipped_resume += 1
            continue
        selected.append((agent_id, path, note_path))
    if args.limit is not None:
        selected = selected[:max(0, int(args.limit))]

    if args.dry_run:
        prompts_dir = Path(args.out) / "prompts"
        prompts_dir.mkdir(parents=True, exist_ok=True)
        for agent_id, path, _ in selected:
            system, user = build_prompt(load_pack(path))
            (prompts_dir / f"{agent_id}.json").write_text(
                json.dumps({"system": system, "user": user},
                           ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8")
        payload = {
            "command": "author",
            "dry_run": True,
            "prompts": len(selected),
            "prompts_dir": str(prompts_dir),
            "skipped_existing": skipped_existing,
            "skipped_resume": skipped_resume,
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2,
                         sort_keys=True))
        return 0

    from talos_src.core.agent.persona_chat import resolve_chat_client
    try:
        client, model = resolve_chat_client(args.user, args.model)
    except Exception as exc:  # noqa: BLE001 — reported as a CLI failure
        print(json.dumps({"error": str(exc)}, ensure_ascii=False))
        return 2

    usage = {"prompt_tokens": 0, "completion_tokens": 0}
    provider_errors = 0

    def complete(system: str, user: str) -> str:
        nonlocal provider_errors
        last: Optional[BaseException] = None
        for attempt in range(3):
            try:
                response = client.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                    temperature=args.temperature,
                    max_tokens=args.max_output_tokens,
                    stream=False,
                )
                counted = getattr(response, "usage", None)
                if counted is not None:
                    usage["prompt_tokens"] += int(
                        getattr(counted, "prompt_tokens", 0) or 0)
                    usage["completion_tokens"] += int(
                        getattr(counted, "completion_tokens", 0) or 0)
                return response.choices[0].message.content or ""
            except Exception as exc:  # noqa: BLE001 — retried, then logged
                last = exc
                if attempt < 2:
                    time.sleep(min(30.0, 2 ** (attempt + 1)))
        provider_errors += 1
        print(f"provider error for a persona: {last}", file=sys.stderr)
        return ""

    log_path = Path(args.out) / "authoring_log.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    generated = fallbacks = failed = 0
    with log_path.open("a", encoding="utf-8") as log:
        for index, (agent_id, path, note_path) in enumerate(selected, 1):
            pack = load_pack(path)
            try:
                result = author_pack(
                    pack, note_path, complete=complete,
                    pack_path=str(path), max_attempts=args.max_attempts)
            except Exception as exc:  # noqa: BLE001 — one bad pack must not stop the batch
                result = {"status": "failed", "attempts": 0,
                          "errors": [str(exc)]}
            status = result["status"]
            if status == "llm":
                generated += 1
            elif status == "fallback":
                fallbacks += 1
            else:
                failed += 1
            log.write(json.dumps({
                "agent_id": agent_id,
                "status": status,
                "attempts": result.get("attempts"),
                "errors": result.get("errors") or [],
                "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }, ensure_ascii=False) + "\n")
            log.flush()
            print(f"[{index}/{len(selected)}] {agent_id}: {status}",
                  file=sys.stderr, flush=True)
            if args.rps > 0:
                time.sleep(1.0 / args.rps)

    payload = {
        "command": "author",
        "selected": len(selected),
        "generated": generated,
        "fallback": fallbacks,
        "failed": failed,
        "skipped_existing": skipped_existing,
        "skipped_resume": skipped_resume,
        "provider_errors": provider_errors,
        "model": model,
        **usage,
        "notes_dir": str(notes_dir),
        "log": str(log_path),
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if failed == 0 else 3


def _command_install(args: argparse.Namespace) -> int:
    notes_root = (
        Path(args.notes_dir) if args.notes_dir
        else Path(args.out) / "agents")
    roster_path = (
        Path(args.roster) if args.roster
        else Path(args.out) / "roster.jsonl")
    roster = {
        row.get("agent_id"): row for row in load_roster(roster_path)}
    library = Path(args.library)
    wanted = set(args.agent_id or [])
    selected = []
    skipped_curated = skipped_same = skipped_exists = 0
    for note_path in sorted(notes_root.glob("*/agent.md")):
        agent_id = note_path.parent.name
        if wanted and agent_id not in wanted:
            continue
        entry = roster.get(agent_id) or {}
        if (entry.get("status") == "existing"
                and not args.force_curated):
            skipped_curated += 1
            continue
        target = library / agent_id / "agent.md"
        if target.exists() and not args.force:
            if target.read_bytes() == note_path.read_bytes():
                skipped_same += 1
            else:
                skipped_exists += 1
            continue
        selected.append((agent_id, note_path, target))
    if args.limit is not None:
        selected = selected[:max(0, int(args.limit))]

    if args.dry_run:
        payload = {
            "command": "install",
            "dry_run": True,
            "selected": len(selected),
            "skipped_curated": skipped_curated,
            "skipped_same": skipped_same,
            "skipped_exists": skipped_exists,
            "library": str(library),
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2,
                         sort_keys=True))
        return 0

    log_path = Path(args.out) / "install_log.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    installed = failed = 0
    with log_path.open("a", encoding="utf-8") as log:
        for index, (agent_id, note_path, target) in enumerate(selected, 1):
            try:
                post = frontmatter.load(note_path)
                declared = str(
                    (post.metadata or {}).get("agent_id") or agent_id)
                if declared != agent_id:
                    raise ValueError(
                        f"{note_path} declares agent_id {declared!r}")
                write_agent_note(
                    target, metadata=dict(post.metadata or {}),
                    system_prompt=post.content)
                installed += 1
                status = "installed"
            except Exception as exc:  # noqa: BLE001 — one bad note is logged
                failed += 1
                status = f"failed: {exc}"
            log.write(json.dumps({
                "agent_id": agent_id,
                "status": status,
                "target": str(target),
                "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }, ensure_ascii=False) + "\n")
            log.flush()
            print(f"[{index}/{len(selected)}] {agent_id}: {status}",
                  file=sys.stderr, flush=True)
    payload = {
        "command": "install",
        "installed": installed,
        "failed": failed,
        "skipped_curated": skipped_curated,
        "skipped_same": skipped_same,
        "skipped_exists": skipped_exists,
        "library": str(library),
        "log": str(log_path),
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if failed == 0 else 3


def _command_rag(args: argparse.Namespace) -> int:
    roster_path = (
        Path(args.roster) if args.roster
        else Path(args.out) / "roster.jsonl")
    author_map_path = (
        Path(args.author_map) if args.author_map
        else Path(args.out) / "author_id_map.json")
    rag_out = (
        Path(args.rag_out) if args.rag_out
        else Path(args.out) / "rag")
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive")
    roster = load_roster(roster_path)
    author_map = load_json(author_map_path, {})
    if not isinstance(author_map, dict) or not author_map:
        raise ValueError(
            f"author id map is missing or empty: {author_map_path}")
    manifest = prepare_persona_rag(
        Path(args.corpus_root), roster, author_map,
        out_dir=rag_out,
        agent_ids=args.agent_id or None,
        limit=args.limit,
        batch_size=args.batch_size,
        max_chunks_per_persona=args.max_chunks_per_persona,
    )
    payload = {
        "command": "rag",
        "personas": manifest["total_personas"],
        "chunks": manifest["total_chunks"],
        "batches": len(manifest["batches"]),
        "skipped_unknown_speaker": manifest["skipped_unknown_speaker"],
        "skipped_duplicate": manifest["skipped_duplicate"],
        "skipped_invalid": manifest["skipped_invalid"],
        "out": str(rag_out),
        "manifest": str(rag_out / "manifest.json"),
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="parliament_personas",
        description="Build corpus-grounded politician personas.")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--corpus-root", default="data/parliament_corpus")
    common.add_argument("--out", default="")
    common.add_argument("--user", default="Panos")
    common.add_argument("--library", default="",
                        help="agent library root (default: "
                             "data/users/<user>/agents)")
    common.add_argument("--json", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)
    roster = sub.add_parser("roster", parents=[common],
                            help="canonicalise speaker names")
    roster.add_argument("--no-export-counts", action="store_true",
                        help="skip the RAG/SFT count scan")
    roster.set_defaults(handler=_command_roster)
    evidence = sub.add_parser(
        "evidence", parents=[common],
        help="build bounded evidence packs for persona authoring")
    evidence.add_argument("--roster", default="",
                          help="roster JSONL (default: <out>/roster.jsonl)")
    evidence.add_argument("--agent-id", action="append", default=[])
    evidence.add_argument("--limit", type=int, default=None)
    evidence.add_argument("--tiers", default="full",
                          help="comma-separated roster tiers")
    evidence.add_argument("--max-speeches", type=int, default=12)
    evidence.add_argument("--max-chunks", type=int, default=12)
    evidence.set_defaults(handler=_command_evidence)
    author = sub.add_parser(
        "author", parents=[common],
        help="author staged agent notes from evidence packs")
    author.add_argument("--evidence-dir", default="")
    author.add_argument("--roster", default="")
    author.add_argument("--notes-dir", default="")
    author.add_argument("--agent-id", action="append", default=[])
    author.add_argument("--limit", type=int, default=None)
    author.add_argument("--model", default="default")
    author.add_argument("--temperature", type=float, default=0.3)
    author.add_argument("--max-output-tokens", type=int, default=2500)
    author.add_argument("--rps", type=float, default=1.0)
    author.add_argument("--max-attempts", type=int, default=2)
    author.add_argument("--include-existing", action="store_true")
    author.add_argument("--force", action="store_true")
    author.add_argument("--no-resume", action="store_true")
    author.add_argument("--dry-run", action="store_true")
    author.set_defaults(handler=_command_author)
    install = sub.add_parser(
        "install", parents=[common],
        help="copy validated staged notes into the agent library")
    install.add_argument("--notes-dir", default="")
    install.add_argument("--roster", default="")
    install.add_argument("--agent-id", action="append", default=[])
    install.add_argument("--limit", type=int, default=None)
    install.add_argument("--force", action="store_true")
    install.add_argument("--force-curated", action="store_true",
                         help="allow overwriting a hand-curated persona")
    install.add_argument("--dry-run", action="store_true")
    install.set_defaults(handler=_command_install)
    rag = sub.add_parser(
        "rag", parents=[common],
        help="build private per-persona RAG payloads and ingest batches")
    rag.add_argument("--roster", default="")
    rag.add_argument("--author-map", default="")
    rag.add_argument("--rag-out", default="")
    rag.add_argument("--agent-id", action="append", default=[])
    rag.add_argument("--limit", type=int, default=None)
    rag.add_argument("--batch-size", type=int, default=20000)
    rag.add_argument("--max-chunks-per-persona", type=int, default=0)
    rag.set_defaults(handler=_command_rag)
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.out:
        args.out = _default_out(args.corpus_root)
    if not args.library:
        args.library = str(
            PROJECT_ROOT / "data" / "users" / args.user / "agents")
    try:
        return args.handler(args)
    except (ValueError, OSError, RuntimeError) as exc:
        if args.json:
            print(json.dumps({"error": str(exc)}, ensure_ascii=False))
        else:
            print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
