#!/usr/bin/env python3
"""One-shot preparation of a shared topic workspace for a research session.

This is the pre-session step for a multi-researcher session (for example the
"gender and immigration" workshop):

1. it resolves the named speakers to European Parliament person ids,
2. it ingests their speeches into a shared baseline project using the same
   160-word/30-word sentence-aware chunks as the Studio (:mod:`europarl_ingest`),
3. it loads ``BAAI/bge-m3``, ``BAAI/bge-reranker-v2-m3`` and the Greek/English
   stanza NER pipelines once, so the first live query has no cold start.

Run it while the Studio is stopped for the fastest path; if the Studio is
live, the per-agent stores it holds are detected and the ingest returns
``staged`` chunks plus the exact merge command instead of corrupting them.

Examples::

    venv/bin/python scripts/prepare_topic_workspace.py --dry-run
    venv/bin/python scripts/prepare_topic_workspace.py --warm-only
    venv/bin/python scripts/prepare_topic_workspace.py --max-speeches 40
    venv/bin/python scripts/prepare_topic_workspace.py \\
        --speaker "Afroditi Latinopoulou=256954" \\
        --speaker "Nikos Androulakis=125110"

The shared baseline defaults to ``data/projects/gender_immigration_shared``
and its manifest is written to ``workspace.json`` with ``read_only: true``
for clients.  Researcher session folders are created separately by the MCP
tool ``create_or_select_researcher_workspace``.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("TALOS_PROJECT_ROOT", str(PROJECT_ROOT))

_spec = importlib.util.spec_from_file_location(
    "talos_src", PROJECT_ROOT / "src" / "__init__.py",
    submodule_search_locations=[str(PROJECT_ROOT / "src")],
)
talos_src = importlib.util.module_from_spec(_spec)
sys.modules["talos_src"] = talos_src
_spec.loader.exec_module(talos_src)

# The per-agent store path resolves through the vendored Digital_Humanities
# config; bind its roots before any RAG helper imports ``src.config``.
from talos_src import paths  # noqa: E402

paths.bind_engine_paths()

#: The speakers whose records seed the session.  ``Name=person_id`` skips the
#: MEP-name lookup (the API has no server-side name search and a full MEP scan
#: is hundreds of requests).  Bare names are resolved live and reported.
DEFAULT_SPEAKERS: Tuple[str, ...] = (
    "Afroditi Latinopoulou=256954",
    "Zoe Konstantopoulou",
    "Afroditi Ktena",
    "Nikos Androulakis=125110",
)

DEFAULT_WORKSPACE = "gender_immigration_shared"


def _export_rag_env(env_file: Path) -> None:
    try:
        lines = env_file.read_text(encoding="utf-8").splitlines()
    except OSError:
        return
    for line in lines:
        line = line.strip()
        if not line.startswith("TALOS_RAG_") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip())


_export_rag_env(PROJECT_ROOT / ".env")


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workspace", default=DEFAULT_WORKSPACE,
                        help="baseline project name under data/projects")
    parser.add_argument("--project-dir", default="",
                        help="explicit baseline project directory")
    parser.add_argument("--user", default="",
                        help="owner of the shared agent library")
    parser.add_argument("--speaker", action="append", default=None,
                        metavar="NAME[=PERSON_ID]",
                        help="speaker to ingest; repeatable "
                             "(default: the session's four speakers)")
    parser.add_argument("--max-speeches", type=int, default=0,
                        help="cap per speaker for a pilot (0 = all)")
    parser.add_argument("--batch-size", type=int, default=64,
                        help="embedding/upsert batch size (1-256)")
    parser.add_argument("--date-start", default="")
    parser.add_argument("--date-end", default="")
    parser.add_argument("--prefer-language", default="el")
    parser.add_argument("--refresh", action="store_true",
                        help="ignore the local EP speech cache")
    parser.add_argument("--skip-warm", action="store_true",
                        help="do not load the embedding/reranker/NER models")
    parser.add_argument("--warm-only", action="store_true",
                        help="pre-warm models and exit")
    parser.add_argument("--skip-ingest", action="store_true",
                        help="resolve speakers only; do not download/embed")
    parser.add_argument("--dry-run", action="store_true",
                        help="print the plan without network or model loads")
    return parser.parse_args()


def _parse_speaker(spec: str) -> Tuple[str, str]:
    """``"Name=123"`` -> ``("Name", "123")``; a bare name has an empty id."""
    text = str(spec or "").strip()
    if not text:
        raise ValueError("speaker spec must not be blank")
    name, separator, tail = text.rpartition("=")
    if separator and tail.strip().isdigit() and name.strip():
        return name.strip(), tail.strip()
    return text, ""


def _default_user(project_dir: Path, explicit: str,
                  specs: Sequence[str]) -> str:
    """Pick the agent-library owner for the session.

    An explicit ``--user`` wins.  Otherwise prefer the library that already
    contains the first speaker's persona (the session is about those people),
    which makes the script work in a checkout with several libraries.  Only
    then fall back to the generic single-library resolution.
    """
    from talos_src.core.parliament.europarl_client import normalize_agent_id
    from talos_src.core.parliament.europarl_ingest import resolve_user_id

    if str(explicit or "").strip():
        return resolve_user_id(project_dir, explicit)
    first_name = _parse_speaker(specs[0])[0] if specs else ""
    agent_id = normalize_agent_id(first_name) if first_name else ""
    users = PROJECT_ROOT / "data" / "users"
    matches = []
    if agent_id and users.is_dir():
        matches = [
            path for path in users.iterdir()
            if (path / "agents" / agent_id).is_dir()
            and not path.name.startswith(".")
        ]
    if len(matches) == 1:
        return matches[0].name
    if len(matches) > 1:
        # A throwaway test library can contain the same seed agent; the
        # session owner is the library that actually holds the roster.
        ranked = sorted(
            matches,
            key=lambda path: (-sum(1 for _ in (path / "agents").iterdir()),
                              path.name))
        if len(ranked) == 1 or (
                sum(1 for _ in (ranked[0] / "agents").iterdir())
                > sum(1 for _ in (ranked[1] / "agents").iterdir())):
            return ranked[0].name
    return resolve_user_id(project_dir, explicit)


def _warm_models() -> Dict[str, Any]:
    from talos_src.core.parliament import nlp_analyzer
    from talos_src.core.rag.embeddings import get_embedding_model
    from talos_src.core.rag.reranker import (
        RerankerUnavailable,
        get_cross_encoder,
    )
    from talos_src.core.rag.settings import RagSettings

    settings = RagSettings.from_env()
    report: Dict[str, Any] = {
        "embedding_model": settings.embedding_model,
        "rerank_model": settings.rerank_model,
        "stanza": {},
        "warnings": [],
    }

    started = time.perf_counter()
    model = get_embedding_model(settings.embedding_model)
    report["embedding_loaded"] = True
    report["embedding_seconds"] = round(time.perf_counter() - started, 2)
    report["embedding_id"] = id(model)

    started = time.perf_counter()
    try:
        reranker = get_cross_encoder(settings.rerank_model)
        report["reranker_loaded"] = True
        report["reranker_id"] = id(reranker)
    except RerankerUnavailable as exc:
        report["reranker_loaded"] = False
        report["warnings"].append(str(exc))
    report["reranker_seconds"] = round(time.perf_counter() - started, 2)

    for language in ("el", "en"):
        started = time.perf_counter()
        pipeline = nlp_analyzer._get_stanza_pipeline(language)  # noqa: SLF001
        report["stanza"][language] = pipeline is not None
        report["stanza"][f"{language}_seconds"] = round(
            time.perf_counter() - started, 2)
        if pipeline is None:
            report["warnings"].append(
                f"stanza NER ({language}) unavailable; regex fallback will "
                "be used")
    return report


def _resolve_speakers(
    specs: Sequence[str], *, cache_dir: Path, refresh: bool,
    dry_run: bool,
) -> Tuple[List[Dict[str, str]], List[str]]:
    """Resolve EP ids where possible; a Hellenic-only persona is a warning.

    The EP MEP list covers current members; former members and Hellenic
    Parliament personas have no entry.  Those speakers keep their existing
    per-agent store (often already mined from the Hellenic corpus) and are
    reported instead of aborting the whole preparation run.
    """
    from talos_src.core.parliament.europarl_client import EuroparlApiClient

    parsed = [(_parse_speaker(spec)) for spec in specs]
    unresolved = [name for name, person_id in parsed if not person_id]
    resolved_ids: Dict[str, str] = {}
    warnings: List[str] = []
    if unresolved and not dry_run:
        client = EuroparlApiClient(cache_dir=cache_dir)
        try:
            for name in unresolved:
                try:
                    candidates = client.resolve_mep(
                        name, limit=5, refresh=refresh)
                except Exception as exc:  # noqa: BLE001 — one name, not all
                    warnings.append(
                        f"could not resolve {name!r}: "
                        f"{type(exc).__name__}: {exc}")
                    continue
                if not candidates:
                    warnings.append(
                        f"no current European Parliament person found for "
                        f"{name!r}; pass Name=person_id explicitly if the "
                        "person served in the EP")
                    continue
                chosen = candidates[0]
                resolved_ids[name] = str(chosen["person_id"])
                print(f"[prepare] resolved {name!r} -> "
                      f"{chosen['person_id']} ({chosen.get('label', '')})")
        finally:
            client.close()

    speakers: List[Dict[str, str]] = []
    for name, person_id in parsed:
        speakers.append({
            "name": name,
            "person_id": person_id or resolved_ids.get(name, ""),
        })
    return speakers, warnings


def _existing_agent_memory(user_id: str,
                           speakers: Sequence[Dict[str, str]]) -> Dict[str, Any]:
    """Read-only point counts for the speakers' shared per-agent stores.

    Uses the SQLite probe rather than opening Qdrant, so a running Studio's
    locks are irrelevant and this stays safe during preparation.
    """
    from talos_src.core.parliament.europarl_client import normalize_agent_id
    from talos_src.core.rag.vector_store import memory_count_hint

    counts: Dict[str, Any] = {}
    for speaker in speakers:
        try:
            agent_id = normalize_agent_id(speaker["name"])
            counts[agent_id] = memory_count_hint(user_id, agent_id)
        except Exception as exc:  # noqa: BLE001 — a count is diagnostic only
            counts[str(speaker.get("name"))] = f"unavailable: {exc}"
    return counts


def _ingest_speaker(
    speaker: Dict[str, str], *, project_dir: Path, user_id: str,
    args: argparse.Namespace, settings: Any,
) -> Dict[str, Any]:
    from talos_src.core.parliament.europarl_ingest import (
        ingest_europarl_speaker,
    )

    person_id = speaker.get("person_id", "")
    if not person_id:
        raise ValueError(
            f"speaker {speaker['name']!r} has no person_id (dry-run result)")
    started = time.perf_counter()
    result = ingest_europarl_speaker(
        agent_id=speaker["name"],
        person_id=person_id,
        project_dir=project_dir,
        user_id=user_id,
        date_start=args.date_start,
        date_end=args.date_end,
        prefer_language=args.prefer_language,
        refresh=bool(args.refresh),
        max_speeches=max(0, int(args.max_speeches)),
        batch_size=max(1, min(int(args.batch_size), 256)),
        settings=settings,
        index_for_search=True,
    )
    return {
        "name": speaker["name"],
        "person_id": person_id,
        "agent_id": result.get("agent_id"),
        "display_name": result.get("display_name"),
        "speeches": result.get("speeches"),
        "chunks": result.get("chunks"),
        "stored": result.get("stored"),
        "staged": result.get("staged"),
        "searchable": result.get("searchable"),
        "date_range": result.get("date_range"),
        "next_command": result.get("next_command"),
        "seconds": round(time.perf_counter() - started, 1),
    }


def main() -> int:
    args = _args()
    from talos_src.core.parliament.workspaces import (
        create_shared_baseline,
        safe_workspace_name,
        workspaces_root,
    )
    from talos_src.core.rag.settings import RagSettings

    workspace_name = safe_workspace_name(args.workspace)
    project_dir = (Path(args.project_dir).expanduser().resolve()
                   if args.project_dir.strip()
                   else workspaces_root(PROJECT_ROOT) / workspace_name)
    specs = args.speaker or list(DEFAULT_SPEAKERS)
    user_id = _default_user(project_dir, args.user, specs)
    settings = RagSettings.from_env()

    print(f"[prepare] workspace={project_dir}")
    print(f"[prepare] user={user_id}")
    print(f"[prepare] embedding={settings.embedding_model} "
          f"collection={settings.collection}")

    if args.dry_run:
        speakers, warnings = _resolve_speakers(
            specs, cache_dir=project_dir / "raw" / "europarl",
            refresh=False, dry_run=True)
        print(json.dumps({
            "ok": True,
            "dry_run": True,
            "workspace": str(project_dir),
            "user_id": user_id,
            "speakers": speakers,
            "warnings": warnings,
            "existing_agent_memory": _existing_agent_memory(user_id, speakers),
            "max_speeches": args.max_speeches,
        }, indent=2, ensure_ascii=False))
        return 0

    started = time.perf_counter()
    warmup: Optional[Dict[str, Any]] = None
    if not args.skip_warm:
        print("[prepare] warming embedding, reranker and stanza pipelines")
        warmup = _warm_models()
        for warning in warmup["warnings"]:
            print(f"[prepare] warning: {warning}")
        print(f"[prepare] models ready in "
              f"{round(time.perf_counter() - started, 1)}s")

    if args.warm_only:
        manifest = create_shared_baseline(
            workspace_name, user_id=user_id, root=PROJECT_ROOT,
            metadata={"warmup": warmup, "speakers": []})
        print(json.dumps({
            "ok": True, "warmup": warmup, "workspace": manifest,
            "elapsed_seconds": round(time.perf_counter() - started, 1),
        }, indent=2, ensure_ascii=False, default=str))
        return 0

    speakers, resolve_warnings = _resolve_speakers(
        specs, cache_dir=project_dir / "raw" / "europarl",
        refresh=args.refresh, dry_run=False)
    existing_memory = _existing_agent_memory(user_id, speakers)
    results: List[Dict[str, Any]] = []
    errors: List[Dict[str, Any]] = []
    if not args.skip_ingest:
        for speaker in speakers:
            if not speaker["person_id"]:
                # A Hellenic-only persona: its pre-indexed store is still
                # visible to the shared agent library, it simply has no EP
                # endpoint to ingest from.
                errors.append({
                    "name": speaker["name"],
                    "person_id": "",
                    "error": "no European Parliament person id; kept the "
                             "existing pre-indexed per-agent store",
                })
                continue
            print(f"[prepare] ingesting {speaker['name']!r} "
                  f"(person_id {speaker['person_id']})")
            try:
                results.append(_ingest_speaker(
                    speaker, project_dir=project_dir, user_id=user_id,
                    args=args, settings=settings))
            except Exception as exc:  # noqa: BLE001 — continue other speakers
                errors.append({
                    "name": speaker["name"],
                    "person_id": speaker["person_id"],
                    "error": f"{type(exc).__name__}: {exc}",
                })
                print(f"[prepare] failed: {errors[-1]['error']}")

    manifest = create_shared_baseline(
        workspace_name, user_id=user_id, root=PROJECT_ROOT,
        metadata={
            "speakers": results or speakers,
            "errors": errors,
            "warnings": resolve_warnings,
            "existing_agent_memory": existing_memory,
            "embedding_model": settings.embedding_model,
            "collection": settings.collection,
            "warmup": warmup,
            "prepared_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        })
    summary = {
        "ok": bool(results) or args.skip_ingest,
        "workspace": str(project_dir),
        "manifest": str(Path(manifest["project_dir"]) / "workspace.json"),
        "user_id": user_id,
        "speakers": results,
        "errors": errors,
        "warnings": resolve_warnings,
        "existing_agent_memory": existing_memory,
        "warmup": warmup,
        "elapsed_seconds": round(time.perf_counter() - started, 1),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False, default=str))
    if results and all(item.get("staged") for item in results):
        print("[prepare] note: one or more per-agent stores were locked by a "
              "running process; run the returned next_command after stopping "
              "it.")
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
