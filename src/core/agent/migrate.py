"""Migrate project-scoped personas and archives into the agent library.

The library is the unit: one canonical ``agents/<id>/agent.md`` and one
``agents/<id>/rag`` per agent, shared by every project. This one-shot tool
copies a project's agent notes into that library and merges the project's
legacy stance files into the agent stores by ``chunk_id``.

It never deletes a legacy store and never resolves a difference by
silently choosing a winner: a canonical record or stance archive that
already holds different content is reported as a conflict and left
untouched unless ``--force`` is given. Re-running is safe — an identical
note or archive is left as it is.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set

import frontmatter

from .identity import AgentIdError, agent_library_dir, validate_agent_id, validate_user_id
from ..rag.ingest import IngestError, load_chunks
from ..rag.schemas import MemoryChunk
from ..rag.vector_store import (
    agent_stances_path,
    agent_store_path,
    get_store,
    reset_stores,
)
from ..vault.agents import load_agents
from ..vault.prompt_writer import AgentPromptError, find_agent_note, write_agent_note

AGENT_TYPE = "agent-workflow-node"


def _pointer(agent_id: str) -> str:
    return f"Canonical record: agents/{agent_id}/agent.md"


def migrate(user_id: str, project_ids: Sequence[str], *,
            rewrite_bindings: bool = False,
            force: bool = False) -> Dict[str, Any]:
    """Copy notes and merge archives for each project; return one JSON-ready report."""
    from src.config import resolve_project_dir  # Digital_Humanities

    user = validate_user_id(user_id)
    result: Dict[str, Any] = {
        "ok": True,
        "user_id": user,
        "projects": [],
        "agents_migrated": [],
        "notes_copied": [],
        "notes_rewritten": [],
        "chunks_ingested": {},
        "conflicts": [],
        "legacy_stores_left_in_place": [],
    }
    migrated: Set[str] = set()

    for project_id in dict.fromkeys(
            value.strip() for value in project_ids if value.strip()):
        project = resolve_project_dir(user, project_id)
        vault = project / "Verse" / "02.research_vault"
        if not vault.is_dir():
            result["conflicts"].append({
                "kind": "project", "project": project_id,
                "reason": f"vault not found: {vault}",
            })
            continue
        result["projects"].append(project_id)

        _migrate_notes(user, project_id, vault, rewrite_bindings, force,
                       result, migrated)
        _migrate_stances(user, project_id, project, result)

        if (project / "rag" / "qdrant").exists():
            result["legacy_stores_left_in_place"].append(project_id)

    result["agents_migrated"] = sorted(migrated)
    return result


def _migrate_notes(user_id: str, project_id: str, vault: Path,
                   rewrite_bindings: bool, force: bool,
                   result: Dict[str, Any], migrated: Set[str]) -> None:
    try:
        agents = load_agents(vault, user_id=user_id)
    except Exception as exc:  # noqa: BLE001 — one bad vault must not stop the run
        result["conflicts"].append({
            "kind": "vault", "project": project_id, "path": str(vault),
            "reason": str(exc),
        })
        return

    for agent in agents:
        raw_id = agent.agent_id
        try:
            agent_id = validate_agent_id(raw_id)
        except AgentIdError as exc:
            result["conflicts"].append({
                "kind": "note", "project": project_id, "agent_id": raw_id,
                "reason": str(exc),
            })
            continue
        try:
            source_note = find_agent_note(vault, agent_id)
        except AgentPromptError as exc:
            result["conflicts"].append({
                "kind": "note", "project": project_id, "agent_id": agent_id,
                "reason": str(exc),
            })
            continue
        if source_note is None:
            # A library-only agent has no project note to migrate.
            continue
        try:
            post = frontmatter.load(source_note)
        except Exception as exc:  # noqa: BLE001
            result["conflicts"].append({
                "kind": "note", "project": project_id, "agent_id": agent_id,
                "path": str(source_note), "reason": str(exc),
            })
            continue

        canonical = agent_library_dir(user_id) / agent_id / "agent.md"
        pointer = _pointer(agent_id)
        is_binding = post.content.strip() == pointer
        metadata = {**dict(post.metadata), "agent_id": agent_id,
                    "type": AGENT_TYPE}

        if is_binding and not canonical.is_file():
            # A pointer with no record behind it has no prompt to copy.
            result["conflicts"].append({
                "kind": "note", "project": project_id, "agent_id": agent_id,
                "path": str(source_note),
                "reason": "binding note points at a missing canonical record",
            })
            continue

        if canonical.is_symlink():
            result["conflicts"].append({
                "kind": "note", "project": project_id, "agent_id": agent_id,
                "path": str(canonical),
                "reason": "canonical record is a symlink",
            })
            continue

        if canonical.is_file():
            # A binding note carries no prompt, so there is nothing to compare
            # once its canonical record exists: the first run already did the
            # copying, and a re-run must stay clean.
            matches = is_binding
            if not is_binding:
                try:
                    existing = frontmatter.load(canonical)
                except Exception:  # noqa: BLE001
                    existing = None
                matches = (
                    existing is not None
                    and dict(existing.metadata) == metadata
                    and existing.content.strip() == post.content.strip())
            if not matches:
                if not force:
                    result["conflicts"].append({
                        "kind": "note", "project": project_id,
                        "agent_id": agent_id, "path": str(canonical),
                        "source": str(source_note),
                        "reason": "canonical record already holds different content",
                    })
                    continue
                write_agent_note(canonical, metadata=metadata,
                                 system_prompt=post.content)
                result["notes_copied"].append(str(canonical))
        else:
            write_agent_note(canonical, metadata=metadata,
                             system_prompt=post.content)
            result["notes_copied"].append(str(canonical))

        migrated.add(agent_id)

        if rewrite_bindings and post.content.strip() != pointer:
            write_agent_note(source_note, metadata=dict(post.metadata),
                             system_prompt=pointer)
            result["notes_rewritten"].append(str(source_note))


def _migrate_stances(user_id: str, project_id: str, project: Path,
                     result: Dict[str, Any]) -> None:
    folder = project / "rag" / "stances"
    if not folder.is_dir():
        return

    for path in sorted(folder.glob("*.json")):
        if path.is_symlink() or not path.is_file():
            continue
        stamp = f"{project_id}__{path.stem}"
        try:
            chunks = load_chunks(path)
        except IngestError as exc:
            result["conflicts"].append({
                "kind": "stance", "project": project_id, "path": str(path),
                "reason": str(exc),
            })
            continue

        by_agent: Dict[str, List[MemoryChunk]] = {}
        for chunk in chunks:
            stamped = chunk.model_copy(update={
                "metadata": {**chunk.metadata, "source": stamp}})
            by_agent.setdefault(stamped.agent_id, []).append(stamped)

        for agent_id, owned in sorted(by_agent.items()):
            try:
                store = get_store(agent_store_path(user_id, agent_id))
                written = store.merge_agent(agent_id, owned)
            except (AgentIdError, ValueError) as exc:
                result["conflicts"].append({
                    "kind": "stance", "project": project_id,
                    "agent_id": agent_id, "path": str(path),
                    "reason": str(exc),
                })
                continue
            counts = result["chunks_ingested"]
            counts[agent_id] = counts.get(agent_id, 0) + written

            try:
                target = (agent_stances_path(user_id, agent_id)
                          / f"{stamp}.json")
            except AgentIdError as exc:
                result["conflicts"].append({
                    "kind": "stance", "project": project_id,
                    "agent_id": agent_id, "path": str(path),
                    "reason": str(exc),
                })
                continue
            _archive(target, owned, project_id, path, agent_id, result)


def _archive(target: Path, chunks: List[MemoryChunk], project_id: str,
             source: Path, agent_id: str, result: Dict[str, Any]) -> None:
    """Write the per-agent stance archive unless it already holds other bytes."""
    rendered = json.dumps([chunk.model_dump() for chunk in chunks],
                          ensure_ascii=False, indent=2) + "\n"
    if target.is_symlink():
        result["conflicts"].append({
            "kind": "stance", "project": project_id, "agent_id": agent_id,
            "path": str(target), "source": str(source),
            "reason": "stance archive is a symlink",
        })
        return
    if target.exists():
        try:
            current = target.read_text(encoding="utf-8")
        except OSError:
            current = None
        if current != rendered:
            result["conflicts"].append({
                "kind": "stance", "project": project_id, "agent_id": agent_id,
                "path": str(target), "source": str(source),
                "reason": "stance archive already holds different content",
            })
        return

    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        dir=str(target.parent), prefix=f".{target.name}.", suffix=".tmp",
        text=True)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8",
                       newline="\n") as handle:
            handle.write(rendered)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, target)
    except BaseException:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise


def main(argv: Optional[List[str]] = None) -> int:
    """CLI: one migration, one JSON object, exit 0 (ok) or 2 (error)."""
    parser = argparse.ArgumentParser(
        prog="agents_migrate",
        description="Migrate project agent notes and stance archives into "
                    "the user's agent library. Legacy stores are left in place.",
    )
    parser.add_argument("--user", required=True, help="user id")
    parser.add_argument("--project", action="append", required=True,
                        dest="projects", help="project id (repeatable)")
    parser.add_argument("--rewrite-bindings", action="store_true",
                        help="replace migrated vault note bodies with a pointer")
    parser.add_argument("--force", action="store_true",
                        help="overwrite a canonical record that differs")
    args = parser.parse_args(argv)

    try:
        result = migrate(args.user, args.projects,
                         rewrite_bindings=args.rewrite_bindings,
                         force=args.force)
    except Exception as exc:  # noqa: BLE001 — the CLI reports, never traces
        print(json.dumps({"ok": False, "error": str(exc)}))
        return 2
    finally:
        # Close the embedded client before interpreter teardown; otherwise
        # qdrant's finalizer prints an ImportError traceback on exit.
        reset_stores()

    print(json.dumps(result))
    return 0


if __name__ == "__main__":  # pragma: no cover — the shim is the entrypoint
    import sys

    sys.exit(main())
