#!/usr/bin/env python3
"""Mine persona style vectors and anchors with a leakage-free 80/20 split.

The deterministic scorer is authoritative.  ``--use-llm-judge`` only adds an
optional calibration/sensitivity record; it does not replace the rubric.

Examples
--------
    venv/bin/python scripts/mine_persona_vectors.py \
        data/users/Panos/agents --dry-run

    venv/bin/python scripts/mine_persona_vectors.py \
        data/users/Panos/agents --split-validation \
        --agents afroditi_ktena_agent,adamantios_karanastasis_agent
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

import frontmatter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402,F401 — binds talos_src and loads .env

from talos_src.core.parliament.personas import mining  # noqa: E402

CACHE_VERSION = 2


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")
    os.replace(temporary, path)


def _agent_index(vault: Path) -> Dict[str, Path]:
    """Map canonical agent ids to their ``agent.md`` (or legacy) notes."""
    index: Dict[str, Path] = {}
    candidates = sorted(vault.rglob("agent.md"))
    if not candidates:
        candidates = sorted(vault.rglob("*.md"))
    for note in candidates:
        if note.is_symlink():
            continue
        try:
            post = frontmatter.load(note)
        except Exception:  # noqa: BLE001 — an unreadable note is skipped
            continue
        metadata = post.metadata or {}
        if metadata.get("type") != "agent-workflow-node":
            continue
        agent_id = str(metadata.get("agent_id") or "").strip()
        if not agent_id:
            agent_id = (note.parent.name if note.name == "agent.md"
                        else note.stem)
        if agent_id and agent_id not in index:
            index[agent_id] = note
    return index


def _select_agents(index: Dict[str, Path], raw: str,
                   limit: Optional[int]) -> List[str]:
    if raw.strip():
        requested = [item.strip() for item in raw.split(",") if item.strip()]
        missing = [item for item in requested if item not in index]
        if missing:
            raise SystemExit(
                "unknown agent id(s): " + ", ".join(sorted(missing)))
        selected = requested
    else:
        selected = sorted(index)
    if limit is not None:
        selected = selected[:max(0, int(limit))]
    return selected


def _calibration_ids(index: Dict[str, Path], selected: Sequence[str],
                     mode: str, limit: Optional[int],
                     rag_root: Path, seed: int) -> List[str]:
    if mode == "selected":
        candidates = list(selected)
    else:
        candidates = [agent_id for agent_id in sorted(index)
                      if (rag_root / f"{agent_id}.json").is_file()]
    if limit is not None and limit < len(candidates):
        candidates = sorted(
            candidates,
            key=lambda agent_id: hashlib.sha256(
                f"{seed}:calibration:{agent_id}".encode()).hexdigest())
        candidates = candidates[:max(1, int(limit))]
    return candidates


def _cache_entry(chunks_path: Path, seed: int, ratio: float,
                 metrics: mining.StyleMetrics, *,
                 cutoff_date: str = "") -> Dict[str, Any]:
    stat = chunks_path.stat()
    return {
        "rag_mtime_ns": stat.st_mtime_ns,
        "rag_size": stat.st_size,
        "seed": int(seed),
        "ratio": float(ratio),
        "cutoff_date": str(cutoff_date or ""),
        "metrics": metrics.as_dict(),
    }


def _metrics_for(
    agent_id: str,
    *,
    rag_root: Path,
    seed: int,
    ratio: float,
    cache: Dict[str, Any],
    cutoff_date: str = "",
) -> mining.StyleMetrics:
    chunks_path = rag_root / f"{agent_id}.json"
    cached = cache.get(agent_id) or {}
    if cached:
        try:
            stat = chunks_path.stat()
            if (cached.get("seed") == int(seed)
                    and cached.get("ratio") == float(ratio)
                    and cached.get("cutoff_date", "") == str(cutoff_date or "")
                    and cached.get("rag_mtime_ns") == stat.st_mtime_ns
                    and cached.get("rag_size") == stat.st_size):
                return mining.StyleMetrics.from_dict(
                    agent_id, cached["metrics"])
        except (OSError, KeyError, TypeError, ValueError):
            pass
    chunks = mining.load_rag_chunks(
        agent_id, rag_root, cutoff_date=cutoff_date)
    if not chunks:
        label = " before cutoff" if cutoff_date else ""
        raise ValueError(f"no chunks{label}")
    # Calibration only needs the train split's metrics.  Leakage checks run
    # on the selected agents that are actually mined/written below.
    split = mining.split_train_heldout(
        agent_id=agent_id, chunks=chunks, seed=seed, ratio=ratio,
        check_leakage=False)
    metrics = mining.compute_style_metrics(agent_id, split.train_chunks)
    cache[agent_id] = _cache_entry(
        chunks_path, seed, ratio, metrics, cutoff_date=cutoff_date)
    return metrics


def _cache_load(path: Path, seed: int, ratio: float,
                cutoff_date: str = "") -> Dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if (payload.get("version") != CACHE_VERSION
            or payload.get("seed") != int(seed)
            or payload.get("ratio") != float(ratio)
            or payload.get("cutoff_date", "") != str(cutoff_date or "")):
        return {}
    agents = payload.get("agents")
    return agents if isinstance(agents, dict) else {}


def _cache_save(path: Path, seed: int, ratio: float,
                agents: Dict[str, Any], cutoff_date: str = "") -> None:
    _atomic_json(path, {
        "version": CACHE_VERSION,
        "seed": int(seed),
        "ratio": float(ratio),
        "cutoff_date": str(cutoff_date or ""),
        "updated_at": _utc_now(),
        "agents": agents,
    })


def _print_table(rows: Sequence[mining.MinedProfile], skipped: Sequence[str],
                 calibration_size: int, seed: int, ratio: float,
                 dry_run: bool) -> None:
    mode = "DRY RUN" if dry_run else "APPLIED"
    print(f"=== Persona Mining ({mode}) ===")
    print(f"Calibration: {calibration_size} agent(s) | "
          f"seed={seed} ratio={ratio}")
    print(f"Mined: {len(rows)} | Skipped: {len(skipped)}\n")
    header = (
        f"{'agent':34} {'train':>10} {'held':>9} "
        f"{'comb':>4} {'epi':>4} {'fig':>4} {'form':>5} "
        f"{'emo':>4} {'open':>4}  anchor")
    print(header)
    print("-" * len(header))
    for profile in rows:
        split = profile.split
        train = f"{len(split.train_sessions)}s/{split.train_chunk_count}c"
        held = f"{len(split.held_out_sessions)}s/{split.held_out_chunk_count}c"
        vector = profile.style_vector
        anchor = " ".join(profile.persona_anchor.split())[:64]
        note = " [small-n]" if len(split.train_sessions) < 10 else ""
        print(
            f"{profile.agent_id:34} {train:>10} {held:>9} "
            f"{vector.combative_register:>4} "
            f"{vector.epistemic_grounding:>4} "
            f"{vector.figurative_concreteness:>4} "
            f"{vector.formality_syntax:>5} "
            f"{vector.emotional_temperature:>4} "
            f"{vector.deliberative_openness:>4}  {anchor}{note}")
    if skipped:
        print("\nSkipped: " + ", ".join(skipped))


def _report(rows: Sequence[mining.MinedProfile], *,
            vault: Path, seed: int, ratio: float,
            calibration: mining.StyleCalibration,
            held_out_records: Sequence[Dict[str, Any]],
            skipped: Sequence[str], cutoff_date: str = "") -> Dict[str, Any]:
    return {
        "generated_at": _utc_now(),
        "vault": str(vault),
        "seed": int(seed),
        "ratio": float(ratio),
        "cutoff_date": str(cutoff_date or ""),
        "rubric_version": mining.RUBRIC_VERSION,
        "calibration": calibration.as_dict(),
        "agents": [profile.as_dict() for profile in rows],
        "held_out_records": list(held_out_records),
        "skipped": list(skipped),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Mine persona style vectors and persona anchors.")
    parser.add_argument(
        "vault_path", nargs="?", default="data/users/Panos/agents",
        help="Canonical persona library (default: data/users/Panos/agents)")
    parser.add_argument(
        "--agents", default="",
        help="Comma-separated agent ids to mine; default is all in the vault")
    parser.add_argument(
        "--limit", type=int, default=None,
        help="Limit selected agents after selection")
    parser.add_argument(
        "--seed", type=int, default=mining.DEFAULT_SEED,
        help="Deterministic split seed")
    parser.add_argument(
        "--ratio", type=float, default=mining.DEFAULT_RATIO,
        help="Held-out fraction (default 0.2)")
    parser.add_argument(
        "--cutoff-date", default="",
        help="Exclusive temporal cutoff (YYYY-MM-DD): keep only chunks "
             "whose session_date is strictly before it; undated chunks "
             "are dropped")
    parser.add_argument(
        "--drop-leaky-heldout", action="store_true",
        help="Drop held-out chunks that remain >25%% covered by train "
             "shingles after procedural stripping; recorded in warnings")
    parser.add_argument(
        "--pre-cutoff-anchor", action="store_true",
        help="Do not read the archived dossier for the persona anchor; use "
             "a safe English placeholder for the cutoff distillation pass")
    parser.add_argument(
        "--split-validation", action="store_true",
        help="Write held-out JSONL and split manifest")
    parser.add_argument(
        "--use-llm-judge", action="store_true",
        help="Optional Qwen judge calibration; deterministic stays primary")
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Compute and print without writing notes or split artifacts")
    parser.add_argument(
        "--calibration", choices=("all", "selected"), default="all",
        help="Calibrate quintiles on all RAG-ready agents or just selected")
    parser.add_argument(
        "--calibration-limit", type=int, default=None,
        help="Deterministic subset size for a faster calibration pass")
    parser.add_argument(
        "--calibration-vault", default="",
        help="Vault used for --calibration all; defaults to the write vault. "
             "Use the full agent library when writing only a few cutoff notes")
    parser.add_argument(
        "--refresh-cache", action="store_true",
        help="Ignore the metrics cache and re-read RAG payloads")
    parser.add_argument(
        "--rebuild-heldout-only", action="store_true",
        help="Regenerate held_out_speeches.jsonl from the existing manifest "
             "without rewriting persona notes (applies overlap merges)")
    parser.add_argument(
        "--rag-root", default=str(mining.DEFAULT_RAG_ROOT),
        help="Per-persona RAG payload directory")
    parser.add_argument(
        "--out-dir", default=str(mining.DEFAULT_VALIDATION_DIR),
        help="Validation artifact directory")
    parser.add_argument(
        "--report", default="",
        help="Optional JSON report path (written even in dry-run)")
    args = parser.parse_args()

    vault = Path(args.vault_path).expanduser().resolve()
    if not vault.is_dir():
        raise SystemExit(f"vault does not exist: {vault}")
    rag_root = Path(args.rag_root).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()

    if args.rebuild_heldout_only:
        manifest_path = out_dir / "split_manifest.json"
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise SystemExit(
                f"split manifest is not readable: {manifest_path} ({exc})")
        records = []
        agents = manifest.get("agents") or {}
        cutoff_date = args.cutoff_date or str(
            manifest.get("cutoff_date") or "")
        for position, agent_id in enumerate(sorted(agents), start=1):
            try:
                chunks = mining.load_rag_chunks(
                    agent_id, rag_root, cutoff_date=cutoff_date)
                split = mining.split_train_heldout(
                    agent_id=agent_id, chunks=chunks,
                    seed=int(manifest.get("seed") or args.seed),
                    ratio=float(manifest.get("ratio") or args.ratio),
                    check_leakage=False)
                records.extend(mining.held_out_records(split))
            except (OSError, ValueError) as exc:
                print(f"warning: held-out rebuild skipped {agent_id}: {exc}",
                      file=sys.stderr)
            if position % 100 == 0:
                print(f"  {position}/{len(agents)}", flush=True)
        mining.write_validation_artifacts(
            records=records, out_dir=out_dir, manifest=manifest)
        print(f"Rebuilt {len(records)} held-out records in {out_dir}")
        return

    index = _agent_index(vault)
    if not index:
        raise SystemExit(f"no persona notes found under {vault}")
    selected = _select_agents(index, args.agents, args.limit)
    calibration_vault = (
        Path(args.calibration_vault).expanduser().resolve()
        if args.calibration_vault else vault)
    calibration_index = (
        _agent_index(calibration_vault)
        if calibration_vault != vault else index)
    if not calibration_index:
        raise SystemExit(
            f"no persona notes found under calibration vault "
            f"{calibration_vault}")
    calibration_ids = _calibration_ids(
        calibration_index, selected, args.calibration,
        args.calibration_limit, rag_root, args.seed)
    if not calibration_ids:
        raise SystemExit("no agents with RAG payloads for calibration")

    cache_path = out_dir / "corpus_metrics.json"
    cache = ({} if args.refresh_cache
             else _cache_load(cache_path, args.seed, args.ratio,
                              args.cutoff_date))
    metrics_by_agent: Dict[str, mining.StyleMetrics] = {}
    print(f"Calibrating on {len(calibration_ids)} agent(s)...", flush=True)
    for position, agent_id in enumerate(calibration_ids, start=1):
        try:
            metrics_by_agent[agent_id] = _metrics_for(
                agent_id, rag_root=rag_root, seed=args.seed,
                ratio=args.ratio, cache=cache,
                cutoff_date=args.cutoff_date)
        except (OSError, ValueError) as exc:
            print(f"warning: calibration skipped {agent_id}: {exc}",
                  file=sys.stderr)
        if position % 100 == 0:
            print(f"  {position}/{len(calibration_ids)}", flush=True)
    if not metrics_by_agent:
        raise SystemExit("calibration produced no metrics")
    calibration = mining.calibrate_style(metrics_by_agent)

    rows: List[mining.MinedProfile] = []
    all_held_out: List[Dict[str, Any]] = []
    skipped: List[str] = []
    for agent_id in selected:
        note_path = index[agent_id]
        chunks_path = rag_root / f"{agent_id}.json"
        if not chunks_path.is_file():
            skipped.append(f"{agent_id} (no RAG payload)")
            continue
        try:
            chunks = mining.load_rag_chunks(
                agent_id, rag_root, cutoff_date=args.cutoff_date)
            if not chunks:
                skipped.append(
                    f"{agent_id} (no chunks before {args.cutoff_date})"
                    if args.cutoff_date else f"{agent_id} (no chunks)")
                continue
            profile = mining.mine_profile(
                agent_id=agent_id,
                note_path=note_path,
                chunks=chunks,
                calibration=calibration,
                seed=args.seed,
                ratio=args.ratio,
                use_llm_judge=args.use_llm_judge,
                drop_leaky_heldout=args.drop_leaky_heldout,
                pre_cutoff_anchor=args.pre_cutoff_anchor,
            )
            rows.append(profile)
            all_held_out.extend(mining.held_out_records(profile.split))
            if not args.dry_run:
                mining.write_profile(note_path, profile)
        except Exception as exc:  # noqa: BLE001 — one bad agent is data
            skipped.append(f"{agent_id} ({type(exc).__name__}: {exc})")

    _print_table(rows, skipped, len(metrics_by_agent), args.seed,
                 args.ratio, args.dry_run)

    if args.split_validation:
        manifest = {
            "created_at": _utc_now(),
            "vault": str(vault),
            "seed": int(args.seed),
            "ratio": float(args.ratio),
            "cutoff_date": str(args.cutoff_date or ""),
            "rubric_version": mining.RUBRIC_VERSION,
            "agents": {
                profile.agent_id: profile.split.as_dict()
                for profile in rows
            },
        }
        paths = mining.write_validation_artifacts(
            records=all_held_out, out_dir=out_dir, manifest=manifest,
            dry_run=args.dry_run)
        print(f"\nHeld-out records: {len(all_held_out)} "
              f"({paths['jsonl']})")
        if args.dry_run:
            print("Dry run: no validation artifacts were written.")

    if not args.dry_run:
        _cache_save(cache_path, args.seed, args.ratio, cache,
                    args.cutoff_date)

    if args.report:
        report_path = Path(args.report).expanduser().resolve()
        _atomic_json(report_path, _report(
            rows, vault=vault, seed=args.seed, ratio=args.ratio,
            calibration=calibration, held_out_records=all_held_out,
            skipped=skipped, cutoff_date=args.cutoff_date))
        print(f"Report: {report_path}")


if __name__ == "__main__":
    main()
