#!/usr/bin/env python3
"""Validate an experiment scenario + schema pair through the real planner.

Read-only: this tool loads the pair exactly as a run would and reports the
derived chain or the planner's own refusal. It never writes to the vault and
never repairs anything, so the author sees the same verdict the engine would
give. Exit codes: ``0`` valid, ``1`` invalid, ``2`` bootstrap/usage failure.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _bootstrap_backend() -> None:
    """Bind the vendored engines and this repository's ``talos_src`` alias.

    Mirrors ``scripts/benchmark_deliberation.py`` and ``tests/conftest.py``:
    the engine reaches Digital_Humanities through the bare name ``src``, so
    this repository's package is loaded under ``talos_src`` instead.
    """
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.append(str(PROJECT_ROOT))
    if "talos_src" not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            "talos_src", PROJECT_ROOT / "src" / "__init__.py",
            submodule_search_locations=[str(PROJECT_ROOT / "src")])
        if spec is None or spec.loader is None:  # pragma: no cover
            raise RuntimeError("cannot locate the talos_src backend package")
        module = importlib.util.module_from_spec(spec)
        sys.modules["talos_src"] = module
        spec.loader.exec_module(module)
    from talos_src import paths

    paths.bind_engine_paths()


def _report(plan: Any) -> Dict[str, Any]:
    """The validator's machine-readable verdict for one planned lap."""
    return {
        "ok": True,
        "scenario": {
            "title": plan.scenario.title,
            "path": plan.scenario.path,
            "max_chars": plan.scenario.max_chars,
            "topic_chars": len(plan.scenario.topic),
        },
        "schema": {
            "name": plan.schema.name,
            "path": plan.schema.path,
            "agents": len(plan.schema.agents),
            "edges": len(plan.schema.edges),
        },
        "cast": [agent.agent_id for agent in plan.cast],
        "turns": [
            {
                "index": turn.index,
                "speaker": turn.speaker.agent_id,
                "target": (turn.target.agent_id
                           if turn.target is not None else None),
                "closes_loop": turn.closes_loop,
            }
            for turn in plan.turns
        ],
        "closed_loop": plan.closed_loop,
        "warnings": list(plan.warnings),
    }


def _human(report: Dict[str, Any]) -> str:
    """The same verdict as ``_report`` in the author-facing form."""
    scenario = report["scenario"]
    schema = report["schema"]
    chain = " → ".join(report["cast"])
    if report["closed_loop"]:
        chain += f" → {report['cast'][0]}"
    warnings = ", ".join(report["warnings"]) or "none"
    return "\n".join([
        "OK",
        f"scenario: {scenario['title']} (max_chars={scenario['max_chars']}, "
        f"topic_chars={scenario['topic_chars']})",
        f"schema: {schema['name']} (agents={schema['agents']}, "
        f"edges={schema['edges']})",
        f"cast: {chain}",
        f"turns: {len(report['turns'])}",
        f"closed_loop: {str(report['closed_loop']).lower()}",
        f"warnings: {warnings}",
    ])


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="validate_experiment.py",
        description=(
            "Validate an experiment scenario and schema canvas through the "
            "real planner. Read-only."))
    parser.add_argument("--vault", required=True,
                        help="research vault path (02.research_vault)")
    parser.add_argument("--scenario", required=True,
                        help="scenario note path or bare stem")
    parser.add_argument("--schema", required=True,
                        help="schema canvas path or bare stem")
    parser.add_argument("--json", action="store_true",
                        help="print one machine-readable JSON line")
    args = parser.parse_args(argv)

    try:
        _bootstrap_backend()
        from talos_src.core.experiment.types import ExperimentError
        from talos_src.core.experiment.vault import (
            build_plan,
            load_scenario,
            load_schema,
        )
        from talos_src.core.vault.canvas_parser import CanvasParseError
    except Exception as exc:  # noqa: BLE001 — process boundary
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    try:
        scenario = load_scenario(Path(args.vault), args.scenario)
        schema = load_schema(Path(args.vault), args.schema)
        plan = build_plan(scenario, schema)
    except (ExperimentError, CanvasParseError,
            FileNotFoundError, OSError) as exc:
        if args.json:
            print(json.dumps({"ok": False, "error": str(exc)},
                             ensure_ascii=False))
        else:
            print(f"INVALID: {exc}", file=sys.stderr)
        return 1

    report = _report(plan)
    if args.json:
        print(json.dumps(report, ensure_ascii=False))
    else:
        print(_human(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
