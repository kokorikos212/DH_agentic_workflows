"""Command-line surface for the parliamentary corpus pipeline."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from ...rag.schemas import MemoryChunk
from ..sessions import PlenarySessionClient
from .clean import clean_transcript
from .discovery import (
    RateLimiter,
    discover_range,
    discovery_summary,
    persist_discovery,
)
from .export import export_corpus
from .models import CleanedSession, SessionRef, utc_now
from .state import (
    CorpusPaths,
    FileLock,
    append_event,
    atomic_write_json,
    ensure_layout,
    load_catalog,
    load_state,
    read_json,
    read_jsonl,
    save_state,
)
from .store import run_download

DEFAULT_FROM_YEAR = 2013
DEFAULT_FORMATS = "turns,authors,style,sft,rag"


def _current_year() -> int:
    return datetime.now(timezone.utc).year


def _year_of(row: Dict[str, Any]) -> int:
    try:
        return int(str(row.get("session_date") or "")[:4])
    except ValueError:
        return 0


def _load_refs(
    paths: CorpusPaths,
    *,
    years: Optional[Sequence[int]] = None,
    session_ids: Optional[Sequence[str]] = None,
) -> List[SessionRef]:
    catalog = load_catalog(paths)
    wanted_years = set(int(year) for year in years) if years else None
    wanted_ids = set(session_ids or [])
    refs: List[SessionRef] = []
    for row in catalog.values():
        if wanted_years is not None and _year_of(row) not in wanted_years:
            continue
        if wanted_ids and row.get("session_id") not in wanted_ids:
            continue
        refs.append(SessionRef.from_record(row))
    refs.sort(key=lambda item: (item.session_date, item.session_id))
    return refs


def _selected_years(args: argparse.Namespace) -> Optional[List[int]]:
    if args.year:
        return sorted(set(int(year) for year in args.year))
    if args.from_year or args.to_year:
        start = int(args.from_year or DEFAULT_FROM_YEAR)
        end = int(args.to_year or _current_year())
        if start > end:
            raise ValueError("--from-year must not be after --to-year")
        return list(range(start, end + 1))
    return None


def _emit(payload: Dict[str, Any], *, as_json: bool,
          human: Optional[str] = None) -> None:
    if as_json:
        print(json.dumps(payload, ensure_ascii=False, indent=2,
                         sort_keys=True))
    else:
        print(human or json.dumps(payload, ensure_ascii=False, indent=2))


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------

def command_discover(args: argparse.Namespace) -> int:
    paths = ensure_layout(Path(args.corpus_root))
    state = load_state(paths, "discovery", {})
    previous_years = dict(state.get("years") or {})
    if args.year:
        from_year, to_year = min(args.year), max(args.year)
    else:
        from_year, to_year = int(args.from_year), int(args.to_year)
    client = PlenarySessionClient(timeout=45.0)
    throttle = RateLimiter(args.rps)
    report = discover_range(
        client, from_year, to_year,
        refresh=args.refresh, max_age_days=args.max_age_days,
        throttle=throttle, previous_years=previous_years)
    years_scanned = list(range(from_year, to_year + 1))
    merged = {
        ref.session_id: ref
        for ref in _load_refs(paths, years=years_scanned)
    }
    for ref in report["refs"]:
        merged[ref.session_id] = ref
    merged_refs = sorted(
        merged.values(), key=lambda item: (item.session_date, item.session_id))
    summary = discovery_summary(merged_refs, report["years"])
    catalog_totals = {
        "sessions": len(merged_refs),
        "years": len(report["years"]),
        "missing_rows": int(report["totals"].get("missing_rows") or 0),
    }
    if not args.dry_run:
        counts = persist_discovery(
            paths, refs=report["refs"], years=report["years"],
            totals=catalog_totals)
        summary["catalog"] = counts
        atomic_write_json(paths.qa / "discovery_summary.json", summary)
    parsed_now = len(report["refs"])
    missing = int(report["totals"].get("missing_rows") or 0)
    reported_total = parsed_now + missing
    coverage = (parsed_now / reported_total) if reported_total else 1.0
    coverage_failed = bool(
        args.strict_coverage > 0 and coverage < args.strict_coverage)
    payload = {
        "command": "discover",
        "dry_run": bool(args.dry_run),
        **summary,
        "totals": catalog_totals,
        "newly_parsed": parsed_now,
        "coverage": round(coverage, 4),
        "coverage_failed": coverage_failed,
    }
    human = (
        f"Discovered {summary['total_sessions']} sittings in "
        f"{from_year}-{to_year}; formats: "
        f"{summary['by_format']}; without transcript: "
        f"{summary['sessions_without_transcript']}; coverage: "
        f"{coverage:.1%}")
    _emit(payload, as_json=args.json, human=human)
    return 3 if coverage_failed else 0


def command_download(args: argparse.Namespace) -> int:
    paths = ensure_layout(Path(args.corpus_root))
    years = _selected_years(args)
    refs = _load_refs(paths, years=years, session_ids=args.session_id)
    if not refs:
        raise ValueError(
            "the catalog has no matching sittings; run `discover` first")
    if args.dry_run:
        payload = {
            "command": "download",
            "dry_run": True,
            "sessions": len(refs),
            "formats": {
                fmt: sum(
                    1 for ref in refs
                    if any(candidate.format == fmt
                           for candidate in ref.candidates))
                for fmt in ("docx", "txt", "doc", "pdf")
            },
        }
        _emit(payload, as_json=args.json)
        return 0
    report = run_download(
        refs, paths.root, limit=args.limit,
        force=bool(args.force or not args.resume),
        check_space=not args.no_check_space, rps=args.rps,
        max_attempts=args.max_attempts, wayback=args.wayback,
        ocr=args.ocr, pdf_mode=args.pdf_mode)
    atomic_write_json(paths.qa / "download_failures.json", [
        item for item in report.get("outcomes") or []
        if item.get("status") in ("failed", "needs_review")])
    payload = {"command": "download", **report}
    human = (
        f"Downloaded/processed {report.get('processed', 0)}; "
        f"skipped {report.get('skipped', 0)}; "
        f"failed {report.get('failed', 0)}; "
        f"needs review {report.get('needs_review', 0)}")
    _emit(payload, as_json=args.json, human=human)
    return 0 if not report.get("failed") else 3


def _clean_ref(paths: CorpusPaths, ref: SessionRef, *,
               force: bool) -> bool:
    year = ref.session_date[:4]
    clean_path = paths.clean_file(year, ref.session_id)
    if clean_path.exists() and not force:
        return False
    directory = paths.session_dir(year, ref.session_id)
    session_payload = read_json(directory / "session.json", {})
    text_path = directory / "document.txt"
    if not isinstance(session_payload, dict) or not text_path.is_file():
        return False
    metadata = read_json(directory / "metadata.json", {})
    if not isinstance(metadata, dict):
        metadata = {}
    ocr = metadata.get("ocr") or {}
    extraction = session_payload.get("extraction") or {}
    alternates = session_payload.get("alternate_urls") or {}
    selected = str(session_payload.get("selected_format") or "")
    format_fallback = (
        selected == "pdf"
        and any(key in alternates for key in ("docx", "doc", "txt")))
    text = text_path.read_text(encoding="utf-8")
    cleaned = clean_transcript(
        text,
        session_id=ref.session_id,
        session_date=ref.session_date,
        session_date_label=ref.session_date_label,
        period=ref.period,
        series=ref.series,
        session_number=ref.session_number,
        session_title=ref.session_title,
        source_url=str(session_payload.get("selected_url") or ""),
        source_path=str(text_path.relative_to(paths.root)),
        source_format=selected,
        source_sha256=str(
            (session_payload.get("parts") or [{}])[0].get("sha256") or ""),
        ocr_pages=ocr.get("pages") or (),
        ocr_skipped=ocr.get("skipped_pages") or (),
        format_fallback=format_fallback,
        warnings=[
            str(item) for item in session_payload.get("warnings") or []
            if item
        ] + ([str(extraction.get("warning"))]
             if extraction.get("warning") else []),
    )
    atomic_write_json(clean_path, cleaned.to_dict())
    append_event(paths.root, {
        "phase": "clean",
        "session_id": ref.session_id,
        "status": "ok",
        "turns": len(cleaned.turns),
        "score": cleaned.quality.get("score"),
        "passed": cleaned.quality.get("passed"),
    })
    return True


def command_clean(args: argparse.Namespace) -> int:
    paths = ensure_layout(Path(args.corpus_root))
    years = _selected_years(args)
    refs = _load_refs(paths, years=years, session_ids=args.session_id)
    if not refs:
        raise ValueError(
            "the catalog has no matching sittings; run `discover` first")
    if args.dry_run:
        ready = sum(
            1 for ref in refs
            if (paths.session_dir(ref.session_date[:4], ref.session_id)
                / "document.txt").is_file())
        payload = {
            "command": "clean",
            "dry_run": True,
            "sessions": len(refs),
            "ready_to_clean": ready,
            "already_clean": sum(
                1 for ref in refs
                if paths.clean_file(
                    ref.session_date[:4], ref.session_id).exists()),
        }
        _emit(payload, as_json=args.json)
        return 0
    processed = skipped = failed = 0
    for ref in refs:
        if args.limit is not None and processed >= args.limit:
            break
        changed = _clean_ref(paths, ref, force=args.force)
        if changed:
            processed += 1
        else:
            year = ref.session_date[:4]
            if paths.clean_file(year, ref.session_id).exists():
                skipped += 1
            else:
                failed += 1
    state = {
        "processed": processed,
        "skipped": skipped,
        "failed": failed,
        "last_run_at": utc_now(),
    }
    save_state(paths, "clean", state)
    payload = {"command": "clean", **state}
    human = (
        f"Cleaned {processed}; skipped {skipped}; "
        f"missing extracted text {failed}")
    _emit(payload, as_json=args.json, human=human)
    return 0 if not failed else 3


def command_export(args: argparse.Namespace) -> int:
    paths = ensure_layout(Path(args.corpus_root))
    years = _selected_years(args)
    formats = [item.strip() for item in args.formats.split(",")
               if item.strip()]
    exclude_flags = [
        item.strip() for item in args.exclude_flags.split(",")
        if item.strip()]
    out_dir = Path(args.out) if args.out else paths.exports
    stats = export_corpus(
        paths.root, out_dir,
        years=years, session_ids=args.session_id, formats=formats,
        split_mode=args.split_mode, seed=args.seed,
        train_ratio=args.train_ratio,
        validation_ratio=args.validation_ratio,
        speaker_filter=args.speaker,
        include_collective=args.include_collective,
        exclude_presiding=args.exclude_presiding,
        min_turn_chars=args.min_turn_chars,
        min_turns_per_author=args.min_turns_per_author,
        min_target_chars=args.min_target_chars,
        max_target_chars=args.max_target_chars,
        max_context_turns=args.max_context_turns,
        max_context_chars=args.max_context_chars,
        include_procedural=args.include_procedural,
        include_interjections=args.include_interjections,
        rag_partition=args.rag_partition,
        exclude_flags=exclude_flags,
        drop_boilerplate=args.drop_boilerplate,
        dedupe_rag=args.dedupe_rag,
        dry_run=args.dry_run)
    if not args.dry_run:
        atomic_write_json(paths.qa / "export_stats.json", stats)
    payload = {"command": "export", **stats}
    human = (
        f"Exported {stats['sessions']} sessions, {stats['turns']} turns, "
        f"{stats['authors']} authors, {stats['sft_examples']} SFT examples, "
        f"{stats['rag_chunks']} RAG chunks")
    _emit(payload, as_json=args.json, human=human)
    return 0


def command_status(args: argparse.Namespace) -> int:
    paths = ensure_layout(Path(args.corpus_root))
    catalog = load_catalog(paths)
    downloads = load_state(paths, "downloads", {})
    clean_files = list(paths.clean.glob("*/*.json"))
    discovery = load_state(paths, "discovery", {})
    export_root = Path(args.out) if args.out else paths.exports
    export_stats = read_json(export_root / "export_stats.json", {})
    statuses: Dict[str, int] = {}
    for item in downloads.values():
        if not isinstance(item, dict):
            continue
        key = str(item.get("status") or "unknown")
        statuses[key] = statuses.get(key, 0) + 1
    usage = shutil.disk_usage(paths.root)
    payload = {
        "command": "status",
        "corpus_root": str(paths.root),
        "catalog_sessions": len(catalog),
        "discovery_years": len(discovery.get("years") or {}),
        "download_statuses": dict(sorted(statuses.items())),
        "clean_sessions": len(clean_files),
        "export": export_stats,
        "disk_free_gb": round(usage.free / 1024 ** 3, 2),
    }
    human = (
        f"Catalog: {len(catalog)} | downloaded: {statuses} | "
        f"cleaned: {len(clean_files)} | free: "
        f"{usage.free / 1024 ** 3:.1f} GiB")
    _emit(payload, as_json=args.json, human=human)
    return 0


def command_verify(args: argparse.Namespace) -> int:
    paths = ensure_layout(Path(args.corpus_root))
    catalog = load_catalog(paths)
    missing_downloads = []
    missing_text = []
    for session_id, row in catalog.items():
        year = str(row.get("session_date") or "")[:4] or "unknown"
        directory = paths.session_dir(year, session_id)
        if not (directory / "session.json").is_file():
            missing_downloads.append(session_id)
        if not (directory / "document.txt").is_file():
            missing_text.append(session_id)
    clean_errors = []
    clean_sessions = 0
    turns = 0
    flags: Dict[str, int] = {}
    for path in sorted(paths.clean.glob("*/*.json")):
        payload = read_json(path, {})
        try:
            cleaned = CleanedSession.from_dict(payload)
        except Exception as exc:  # noqa: BLE001 - report, never crash
            clean_errors.append({"path": str(path), "error": str(exc)})
            continue
        clean_sessions += 1
        turns += len(cleaned.turns)
        for flag in cleaned.quality.get("flags") or []:
            flags[flag] = flags.get(flag, 0) + 1
    export_root = Path(args.out) if args.out else paths.exports
    rag_errors = []
    rag_chunks = 0
    if args.deep:
        rag_dir = export_root / "rag"
        jsonl_path = rag_dir / "chunks.jsonl"
        json_path = rag_dir / "memory_chunks.json"
        if jsonl_path.is_file():
            rows = read_jsonl(jsonl_path)
            checked_path = jsonl_path
        elif json_path.is_file():
            payload = read_json(json_path, [])
            rows = payload if isinstance(payload, list) else []
            checked_path = json_path
        else:
            rows, checked_path = [], None
        for row in rows:
            rag_chunks += 1
            try:
                MemoryChunk.model_validate(row)
            except Exception as exc:  # noqa: BLE001
                rag_errors.append(
                    {"path": str(checked_path), "error": str(exc)})
    export_stats = read_json(export_root / "export_stats.json", {})
    leakage = (export_stats.get("leakage") or {}
               if isinstance(export_stats, dict) else {})
    if "ok" in leakage:
        leakage_ok = bool(leakage.get("ok"))
    else:
        # Older export_stats have no training-aware verdict.
        leakage_ok = (
            not leakage.get("session_overlaps")
            and not leakage.get("cross_split_long_texts"))
    payload = {
        "command": "verify",
        "catalog_sessions": len(catalog),
        "missing_downloads": len(missing_downloads),
        "missing_text": len(missing_text),
        "clean_sessions": clean_sessions,
        "turns": turns,
        "quality_flags": dict(sorted(flags.items())),
        "clean_errors": clean_errors,
        "rag_chunks_checked": rag_chunks,
        "rag_errors": rag_errors,
        "leakage": leakage,
        "leakage_ok": leakage_ok,
        "ok": not (missing_downloads or clean_errors or rag_errors
                   or not leakage_ok),
    }
    _emit(payload, as_json=args.json)
    return 0 if payload["ok"] else 3


def command_all(args: argparse.Namespace) -> int:
    if args.dry_run:
        return command_discover(args)
    for name, handler in (
            ("discover", command_discover),
            ("download", command_download),
            ("clean", command_clean),
            ("export", command_export)):
        print(f"== {name} ==", file=sys.stderr)
        code = handler(args)
        if code not in (0, 3):
            return code
    return 0


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--corpus-root", default="data/parliament_corpus")
    common.add_argument("--json", action="store_true")
    common.add_argument("--year", type=int, action="append", default=[])
    common.add_argument("--session-id", action="append", default=[])
    common.add_argument("--limit", type=int, default=None)
    common.add_argument("--dry-run", action="store_true")
    common.add_argument("--rps", type=float, default=0.5)
    common.add_argument("--max-attempts", type=int, default=3)
    common.add_argument("--wayback", choices=("auto", "always", "never"),
                        default="auto")
    common.add_argument("--ocr", choices=("off", "auto", "force"),
                        default="off")
    common.add_argument("--pdf-mode", choices=("raw", "layout"),
                        default="raw")
    common.add_argument("--force", action="store_true")
    common.add_argument("--resume", dest="resume", action="store_true",
                        default=True,
                        help="skip complete sittings (default)")
    common.add_argument("--no-resume", dest="resume", action="store_false",
                        help="re-download even complete sittings")
    common.add_argument("--no-check-space", action="store_true")
    common.add_argument("--from-year", type=int, default=DEFAULT_FROM_YEAR)
    common.add_argument("--to-year", type=int, default=_current_year())
    common.add_argument("--refresh", choices=("auto", "always", "never"),
                        default="auto")
    common.add_argument("--max-age-days", type=int, default=30)
    common.add_argument("--split-mode", choices=("session", "time"),
                        default="session")
    common.add_argument("--seed", type=int, default=13)
    common.add_argument("--train-ratio", type=float, default=0.90)
    common.add_argument("--validation-ratio", type=float, default=0.05)
    common.add_argument("--formats", default=DEFAULT_FORMATS)
    common.add_argument("--out", default="",
                        help="export directory (default: <root>/exports)")
    common.add_argument("--strict-coverage", type=float, default=0.0,
                        help="fail discovery below this parsed/reported ratio")
    common.add_argument("--speaker", default="")
    common.add_argument("--include-collective", action="store_true")
    common.add_argument("--exclude-presiding", action="store_true")
    common.add_argument("--min-turn-chars", type=int, default=300)
    common.add_argument("--min-turns-per-author", type=int, default=5)
    common.add_argument("--min-target-chars", type=int, default=200)
    common.add_argument("--max-target-chars", type=int, default=4000)
    common.add_argument("--max-context-turns", type=int, default=6)
    common.add_argument("--max-context-chars", type=int, default=3000)
    common.add_argument("--include-procedural", action="store_true")
    common.add_argument("--include-interjections", action="store_true")
    common.add_argument("--rag-partition", choices=("corpus", "author"),
                        default="corpus")
    common.add_argument(
        "--exclude-flags", default="",
        help="comma-separated session quality flags excluded from the "
             "SFT, style and RAG exports (turns/authors stay complete)")
    common.add_argument(
        "--drop-boilerplate", action="store_true",
        help="drop exact texts repeated across sittings from the SFT, "
             "style and RAG exports")
    common.add_argument(
        "--dedupe-rag", action="store_true",
        help="keep one RAG chunk per normalized text")
    common.add_argument("--deep", action="store_true")

    parser = argparse.ArgumentParser(
        prog="parliament_corpus",
        description="Harvest, clean and export Hellenic Parliament "
                    "plenary transcripts.")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("discover", parents=[common],
                   help="discover sittings for a year range")
    sub.add_parser("download", parents=[common],
                   help="download and extract discovered sittings")
    sub.add_parser("clean", parents=[common],
                   help="segment extracted transcripts into speaker turns")
    sub.add_parser("export", parents=[common],
                   help="build turns/authors/style/SFT/RAG exports")
    sub.add_parser("status", parents=[common], help="show pipeline status")
    sub.add_parser("verify", parents=[common],
                   help="check catalog, clean files and RAG chunks")
    sub.add_parser("all", parents=[common],
                   help="discover, download, clean and export in sequence")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    handlers = {
        "discover": command_discover,
        "download": command_download,
        "clean": command_clean,
        "export": command_export,
        "status": command_status,
        "verify": command_verify,
        "all": command_all,
    }
    try:
        mutating = args.command in {
            "discover", "download", "clean", "export", "all"}
        if mutating and not getattr(args, "dry_run", False):
            paths = ensure_layout(Path(args.corpus_root))
            with FileLock(paths.lock_file):
                return handlers[args.command](args)
        return handlers[args.command](args)
    except (ValueError, OSError, RuntimeError) as exc:
        if getattr(args, "json", False):
            print(json.dumps({"error": str(exc)}, ensure_ascii=False))
        else:
            print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
