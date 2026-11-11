#!/usr/bin/env python3
"""Repeatable efficiency benchmark for the multi-agent deliberation engine.

This is a first-class tool, not a throwaway helper (design §15.5). A dry run
is the default: it validates the request, resolves the vault roster, prints
the planned turn and provider-call counts and exits without constructing a
provider client or creating a run folder. ``--run`` is required to spend
tokens; each repetition then drains the real :func:`run_deliberation`
generator and the report is built from the ``timings.json`` files those runs
actually wrote to disk.

``--base-url``/``--api-key`` point the same tool at a real OpenAI-compatible
endpoint (including the tests' loopback server); without them the engine
resolves the saved provider exactly as the studio does. ``--model`` overrides
every note's model for this benchmark only and is recorded as the effective
model in each run's calls.

The report is sizes, counts and timings only: no prompt text, reply text or
API key ever enters it. Token totals follow the run-level ``tokens_complete``
policy and are ``null`` rather than guessed.

Usage::

    venv/bin/python scripts/benchmark_deliberation.py \
        --user alice --project thesis --topic "Legitimacy?" \
        --scheme 04_Workflows/parliamentary_deliberation/scheme.md

    venv/bin/python scripts/benchmark_deliberation.py ... --run --repeat 3 \
        --base-url http://127.0.0.1:8000/v1 --api-key local \
        --json /tmp/benchmark.json
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]

#: Default file name used when only ``--out`` names a directory.
DEFAULT_REPORT_NAME = "deliberation-benchmark.json"

#: Bumped when the report shape changes incompatibly.
REPORT_VERSION = 1


def _bootstrap_backend() -> None:
    """Bind the vendored engines and this repository's ``talos_src`` alias.

    ``app.py`` does this at server start and ``tests/conftest.py`` does it for
    the suite; a standalone script run must do it too, because the engine
    reaches Digital_Humanities through the bare name ``src``.
    """
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.append(str(PROJECT_ROOT))
    if "talos_src" not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            "talos_src", PROJECT_ROOT / "src" / "__init__.py",
            submodule_search_locations=[str(PROJECT_ROOT / "src")])
        if spec is None or spec.loader is None:  # pragma: no cover — packaging bug
            raise RuntimeError("cannot locate the talos_src backend package")
        module = importlib.util.module_from_spec(spec)
        sys.modules["talos_src"] = module
        spec.loader.exec_module(module)
    from talos_src import paths  # noqa: E402 — bound just above

    paths.bind_engine_paths()


_bootstrap_backend()

from talos_src.core.deliberation.engine import (  # noqa: E402
    preview_deliberation,
    run_deliberation,
)
from talos_src.core.deliberation.types import (  # noqa: E402
    DEFAULT_MAX_CHARS,
    ROSTER_MODES,
    TOKEN_ACCOUNTING_MODES,
    DeliberationError,
    DeliberationOptions,
)

#: The aggregate metrics of §15.5, in table order.
_METRICS: Tuple[Tuple[str, Callable[[Dict[str, Any]], Any]], ...] = (
    ("duration_ms", lambda timing: timing.get("duration_ms")),
    ("active_ms", lambda timing: _nested(timing, "phase_totals", "active_ms")),
    ("observer_wall_ms",
     lambda timing: _nested(timing, "phase_totals", "observer_wall_ms")),
    ("observer_compute_ms",
     lambda timing: _nested(timing, "phase_totals", "observer_compute_ms")),
    ("provider_calls",
     lambda timing: _nested(timing, "counts", "provider_calls")),
    ("turns_per_minute",
     lambda timing: _nested(timing, "efficiency", "turns_per_minute")),
    ("chars_per_active_second",
     lambda timing: _nested(timing, "efficiency", "chars_per_active_second")),
    ("observer_parallelism",
     lambda timing: _nested(timing, "efficiency", "observer_parallelism")),
)


def _nested(mapping: Dict[str, Any], *keys: str) -> Any:
    """Walk nested dictionaries, returning ``None`` for any missing level."""
    current: Any = mapping
    for key in keys:
        if not isinstance(current, dict):
            return None
        current = current.get(key)
    return current


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ── argument parsing ────────────────────────────────────────────────────────

def _positive_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"expected a positive integer, got {text!r}") from exc
    if value < 1:
        raise argparse.ArgumentTypeError(
            f"expected an integer of at least 1, got {value}")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="benchmark_deliberation.py",
        description=(
            "Repeatable efficiency benchmark for the deliberation engine. "
            "The default is a dry run; pass --run to execute and spend "
            "tokens."),
    )
    parser.add_argument("--user", required=True,
                        help="vault user id (required)")
    parser.add_argument("--project", required=True,
                        help="vault project id (required)")
    parser.add_argument("--topic", default="",
                        help="deliberation topic (required with --run)")
    parser.add_argument("--scheme", default="",
                        help="vault-relative scheme .md path "
                             "(empty = the default scheme)")
    parser.add_argument("--max-chars", type=int, default=DEFAULT_MAX_CHARS,
                        help=f"turn character ceiling (default "
                             f"{DEFAULT_MAX_CHARS})")
    parser.add_argument("--repeat", type=_positive_int, default=1,
                        help="number of real runs to execute (default 1)")
    parser.add_argument("--out", default=None,
                        help="directory for the JSON report when --json is "
                             f"omitted (file name {DEFAULT_REPORT_NAME})")
    parser.add_argument("--base-url", default=None,
                        help="OpenAI-compatible base URL; requires --api-key")
    parser.add_argument("--api-key", default=None,
                        help="API key for --base-url (never written to the "
                             "report)")
    parser.add_argument("--model", default=None,
                        help="override every note's model for this benchmark")
    parser.add_argument("--observer-roster", choices=ROSTER_MODES,
                        default="scheme",
                        help="observer roster mode (default scheme)")
    parser.add_argument("--token-accounting", choices=TOKEN_ACCOUNTING_MODES,
                        default="strict",
                        help="token accounting mode (default strict)")
    parser.add_argument("--json", dest="json_path", default=None,
                        help="write the JSON report to this path (with --run)")
    parser.add_argument("--run", action="store_true",
                        help="execute the runs; without it this is a dry run")
    return parser


# ── entry point ─────────────────────────────────────────────────────────────

def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if (args.base_url is None) != (args.api_key is None):
        print("benchmark error: --base-url and --api-key must be given "
              "together", file=sys.stderr)
        return 2
    try:
        return _benchmark(args)
    except DeliberationError as exc:
        print(f"benchmark error: {exc}", file=sys.stderr)
        return 1


def _benchmark(args: argparse.Namespace) -> int:
    options = DeliberationOptions(
        observer_roster=args.observer_roster,
        token_accounting=args.token_accounting,
    )
    plan = preview_deliberation(
        user_id=args.user,
        project_id=args.project,
        topic=args.topic,
        scheme=args.scheme,
        max_chars=args.max_chars,
        options=options,
    )
    print(_render_plan(args, plan))

    if not args.run:
        print()
        print("Dry run: no provider client was constructed, no provider call "
              "was made and no run folder was written.")
        print("Re-run with --run to execute the benchmark (this spends "
              "tokens).")
        return 0

    report_path = _report_path(args)
    client = _build_client(args)
    runs: List[Dict[str, Any]] = []
    for repetition in range(1, args.repeat + 1):
        if repetition > 1:
            print()
        runs.append(_execute_run(args, options, client, repetition))
        _print_run(runs[-1])

    report = _build_report(args, plan, runs)
    print()
    _print_aggregate(report["aggregate"])

    if report_path is None:
        print("\nNo --json or --out path given; the report was not saved.")
    else:
        _write_report(report_path, report)
        print(f"\nReport written to {report_path}")
    return 0


def _report_path(args: argparse.Namespace) -> Optional[Path]:
    if args.json_path:
        return Path(args.json_path)
    if args.out:
        return Path(args.out) / DEFAULT_REPORT_NAME
    return None


def _build_client(args: argparse.Namespace):
    """A real client for --base-url, else ``None`` for saved-provider lookup."""
    if args.base_url is None:
        return None
    import openai

    return openai.OpenAI(base_url=args.base_url, api_key=args.api_key)


# ── one real run ────────────────────────────────────────────────────────────

def _execute_run(args: argparse.Namespace, options: DeliberationOptions,
                 client: Any, repetition: int) -> Dict[str, Any]:
    """Drain the real engine once and read the ``timings.json`` it wrote."""
    start: Optional[Dict[str, Any]] = None
    final: Optional[Dict[str, Any]] = None
    for event in run_deliberation(
            user_id=args.user,
            project_id=args.project,
            topic=args.topic,
            scheme=args.scheme,
            max_chars=args.max_chars,
            options=options,
            client=client,
            model_override=args.model):
        event_type = event.get("type")
        if event_type == "start":
            start = event
        elif event_type == "final":
            final = event

    if final is None:
        raise DeliberationError(
            "the engine ended without a final envelope")
    if not final.get("ok"):
        label = final.get("run_id") or "preflight"
        error = final.get("error") or "unknown error"
        raise DeliberationError(f"run {label} failed: {error}")

    artifacts = final.get("artifacts") or {}
    timings_rel = artifacts.get("timings")
    if not timings_rel:
        raise DeliberationError(
            "the final envelope carries no timings artifact")
    timings = _read_timings(args.user, args.project, timings_rel)

    return {
        "repetition": repetition,
        "run_id": final.get("run_id"),
        "run_dir": (start or {}).get("run_dir"),
        "status": final.get("status"),
        "timings": timings,
        "effective_models": _effective_models(timings),
    }


def _vault_root(user_id: str, project_id: str) -> Path:
    # Function-local: ``src.config`` is Digital_Humanities, bound by the
    # backend bootstrap above, exactly as the engine resolves it.
    from src.config import resolve_project_dir

    return resolve_project_dir(user_id, project_id) / "Verse" / (
        "02.research_vault")


def _read_timings(user_id: str, project_id: str,
                  timings_rel: Any) -> Dict[str, Any]:
    relative = Path(str(timings_rel))
    if relative.is_absolute() or ".." in relative.parts:
        raise DeliberationError(
            "the timings artifact path must be vault-relative and "
            "contain no '..'")
    path = _vault_root(user_id, project_id) / relative
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise DeliberationError(
            f"cannot read the run's timings.json: "
            f"{exc.strerror or exc}") from exc
    try:
        data = json.loads(text)
    except ValueError as exc:
        raise DeliberationError(
            f"the run's timings.json is not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise DeliberationError(
            "the run's timings.json is not a JSON object")
    return data


def _effective_models(timings: Dict[str, Any]) -> List[str]:
    models = set()
    for turn in timings.get("turns") or []:
        if not isinstance(turn, dict):
            continue
        for key in ("active_attempts", "observer_calls"):
            for call in turn.get(key) or []:
                model = call.get("model") if isinstance(call, dict) else None
                if model:
                    models.add(str(model))
    return sorted(models)


# ── the report ──────────────────────────────────────────────────────────────

def _build_report(args: argparse.Namespace, plan: Dict[str, Any],
                  runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    turns = plan.get("turns") or []
    # ``preview_deliberation`` already returns the effective provider-call
    # total: turns * observers. Every turn costs one active call plus one
    # observer call per other observer, and the active speaker's own observer
    # slot is skipped, so the total is exact. The passive part is the total
    # minus the active calls.
    provider_calls = int(plan.get("provider_calls") or 0)
    observer_calls = max(0, provider_calls - len(turns))
    return {
        "tool": "benchmark_deliberation",
        "version": REPORT_VERSION,
        "generated_at": _utc_now(),
        "dry_run": False,
        "config": {
            "user_id": args.user,
            "project_id": args.project,
            "topic": args.topic,
            "scheme": plan.get("scheme_path"),
            "max_chars": args.max_chars,
            "repeat": args.repeat,
            "observer_roster": args.observer_roster,
            "token_accounting": args.token_accounting,
            "model_override": args.model,
            "endpoint": args.base_url,
        },
        "plan": {
            "turns": len(turns),
            "participants": list(plan.get("participants") or []),
            "observers": list(plan.get("observers") or []),
            "agents": [
                {
                    "agent_id": agent.get("agent_id"),
                    "role": agent.get("role"),
                    "model": agent.get("model"),
                    "temperature": agent.get("temperature"),
                    "stage": agent.get("stage"),
                    "note_path": agent.get("note_path"),
                }
                for agent in plan.get("agents") or []
            ],
            "skipped": [dict(item) for item in plan.get("skipped") or []],
            "warnings": list(plan.get("warnings") or []),
            "observer_calls": observer_calls,
            "provider_calls": provider_calls,
        },
        "runs": runs,
        "aggregate": _aggregate(runs, args.token_accounting),
    }


def _aggregate(runs: List[Dict[str, Any]],
               token_accounting: str) -> Dict[str, Any]:
    timings = [run["timings"] for run in runs]
    aggregate: Dict[str, Any] = {
        "runs": len(runs),
        "completed_runs": sum(
            1 for run in runs if run.get("status") == "completed"),
        "turns_per_run": (
            len(timings[0].get("turns") or []) if timings else 0),
    }
    for name, getter in _METRICS:
        aggregate[name] = _metric_stats([getter(timing) for timing in timings])
    aggregate["tokens"] = _aggregate_tokens(timings, token_accounting)
    return aggregate


def _metric_stats(values: Sequence[Any]) -> Dict[str, Any]:
    """``min``/``median``/``max`` over the values that exist, never guessed."""
    present = [value for value in values if value is not None]
    if not present:
        return {"min": None, "median": None, "max": None}
    return {
        "min": min(present),
        "median": statistics.median(present),
        "max": max(present),
    }


def _aggregate_tokens(timings: Sequence[Dict[str, Any]],
                      token_accounting: str) -> Dict[str, Any]:
    """Aggregate the per-run token blocks under the run-level policy.

    Strict publishes sums only when every run's usage is complete; partial
    sums the runs that reported a total and stays visibly incomplete. Both
    return ``None`` instead of inventing a value.
    """
    per_run = []
    for timing in timings:
        tokens = timing.get("tokens")
        per_run.append(tokens if isinstance(tokens, dict) else {})

    complete_runs = sum(1 for tokens in per_run
                        if tokens.get("complete") is True)
    if token_accounting == "strict":
        complete = (
            bool(per_run)
            and complete_runs == len(per_run)
            and all(tokens.get("total") is not None for tokens in per_run))
        reported = list(per_run) if complete else []
    else:  # partial
        reported = [tokens for tokens in per_run
                    if tokens.get("total") is not None]
        complete = (
            bool(per_run) and complete_runs == len(per_run)
            and len(reported) == len(per_run))

    if not reported:
        return {
            "prompt": None,
            "completion": None,
            "total": None,
            "tokens_complete": False,
            "reported_runs": 0,
            "runs": len(per_run),
        }
    return {
        "prompt": _sum_token_field(reported, "prompt"),
        "completion": _sum_token_field(reported, "completion"),
        "total": sum(tokens["total"] for tokens in reported),
        "tokens_complete": bool(complete),
        "reported_runs": len(reported),
        "runs": len(per_run),
    }


def _sum_token_field(reported: Sequence[Dict[str, Any]],
                     field: str) -> Optional[int]:
    if any(tokens.get(field) is None for tokens in reported):
        return None
    return sum(tokens[field] for tokens in reported)


def _write_report(path: Path, report: Dict[str, Any]) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8")
    except OSError as exc:
        raise DeliberationError(
            f"cannot write the report to {path}: "
            f"{exc.strerror or exc}") from exc


# ── table output ────────────────────────────────────────────────────────────

def _render_plan(args: argparse.Namespace, plan: Dict[str, Any]) -> str:
    turns = plan.get("turns") or []
    # ``preview_deliberation`` returns the effective provider-call total: every
    # turn costs one active call plus one observer call per other observer,
    # so turns * observers is exact. The passive share is total - turns.
    provider_calls = int(plan.get("provider_calls") or 0)
    observer_calls = max(0, provider_calls - len(turns))
    lines = [
        "Deliberation benchmark - plan",
        f"  user/project     : {args.user}/{args.project}",
        f"  scheme           : {plan.get('scheme_path', '')}",
        f"  topic            : {args.topic or '(empty)'}",
        f"  max chars        : {args.max_chars}",
        f"  observer roster  : {args.observer_roster}",
        f"  token accounting : {args.token_accounting}",
        f"  model override   : {args.model or '(note models)'}",
        f"  turns            : {len(turns)}",
        f"  participants     : {', '.join(plan.get('participants') or []) or '(none)'}",
        f"  observers        : {', '.join(plan.get('observers') or []) or '(none)'}",
        f"  observer calls   : {observer_calls}",
        f"  provider calls   : {provider_calls}"
        f"  ({len(turns)} active + {observer_calls} observer calls)",
        "  note             : each turn calls every observer except the active "
        "speaker,",
        "                     whose observer slot is skipped; the total is "
        "turns x observers.",
    ]
    skipped = plan.get("skipped") or []
    if skipped:
        lines.append("  skipped observers: " + ", ".join(
            f"{item.get('agent_id')} ({item.get('reason')})"
            for item in skipped))
    warnings = plan.get("warnings") or []
    if warnings:
        lines.append("  warnings         :")
        lines.extend(f"    - {warning}" for warning in warnings)
    return "\n".join(lines)


def _print_run(run: Dict[str, Any]) -> None:
    timings = run["timings"]
    models = ", ".join(run.get("effective_models") or []) or "(none)"
    print(f"Run {run['repetition']}: {run['run_id']}  "
          f"status={run['status']}  models={models}")
    print(f"  duration_ms={_number(timings.get('duration_ms'))}"
          f"  active_ms={_number(_nested(timings, 'phase_totals', 'active_ms'))}"
          f"  observer_wall_ms="
          f"{_number(_nested(timings, 'phase_totals', 'observer_wall_ms'))}"
          f"  observer_compute_ms="
          f"{_number(_nested(timings, 'phase_totals', 'observer_compute_ms'))}")
    print(f"  provider_calls="
          f"{_number(_nested(timings, 'counts', 'provider_calls'))}"
          f"  tokens={_token_text(timings.get('tokens') or {})}")
    print(f"  turns_per_minute="
          f"{_number(_nested(timings, 'efficiency', 'turns_per_minute'))}"
          f"  chars_per_active_second="
          f"{_number(_nested(timings, 'efficiency', 'chars_per_active_second'))}"
          f"  observer_parallelism="
          f"{_number(_nested(timings, 'efficiency', 'observer_parallelism'))}")


def _print_aggregate(aggregate: Dict[str, Any]) -> None:
    print(f"Aggregate ({aggregate['runs']} run(s), "
          f"{aggregate['completed_runs']} completed)")
    print(f"  {'metric':<26}{'min':>12}{'median':>12}{'max':>12}")
    print("  " + "-" * 62)
    for name, _getter in _METRICS:
        stats = aggregate[name]
        print(f"  {name:<26}{_number(stats['min']):>12}"
              f"{_number(stats['median']):>12}{_number(stats['max']):>12}")
    tokens = aggregate["tokens"]
    if tokens["total"] is None:
        token_text = "not reported (no run supplied a usable usage total)"
    else:
        state = "complete" if tokens["tokens_complete"] else "partial"
        token_text = (f"prompt={tokens['prompt']} "
                      f"completion={tokens['completion']} "
                      f"total={tokens['total']} ({state}, "
                      f"{tokens['reported_runs']} of {tokens['runs']} runs)")
    print(f"  tokens: {token_text}")


def _token_text(tokens: Dict[str, Any]) -> str:
    if tokens.get("complete"):
        return f"{tokens.get('total')} total (complete)"
    if tokens.get("total") is not None:
        total_calls = (int(tokens.get("reported_calls") or 0)
                       + int(tokens.get("missing_calls") or 0))
        return (f"{tokens['total']} partial "
                f"({tokens.get('reported_calls')} of {total_calls} calls)")
    return "not reported"


def _number(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, int):
        return str(value)
    return f"{float(value):.2f}"


if __name__ == "__main__":  # pragma: no cover — CLI entry point
    raise SystemExit(main())
