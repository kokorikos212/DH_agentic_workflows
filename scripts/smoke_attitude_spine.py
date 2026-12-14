#!/usr/bin/env python3
"""Gated live smoke for the pre/post attitude spine.

This is deliberately not part of the offline suite. It requires a real
provider, a real project vault and the production embedding/reranker stack.
Embedded Qdrant is single-writer, so the script refuses to run while Studio is
listening on 7860 or 7862; stop the relevant Studio first.

Example (cutoff root, after stopping 7862):

    TALOS_PROJECT_ROOT="$PWD/data/temporal_cutoff_20230509" \
      venv/bin/python scripts/smoke_attitude_spine.py --live

The run is a standard scenario/schema lap with ``measure_attitudes=True``.
It writes the usual log, an ``*.attitude.json`` audit, an ``*.report.json``
and an ``*.envelopes.jsonl`` sidecar. The terminal summary is JSON.
"""

from __future__ import annotations

import argparse
import json
import socket
import sys
import uuid
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402,F401 — binds talos_src and loads the engine .env

from talos_src.core.experiment.config import ExperimentConfig  # noqa: E402
from talos_src.core.experiment.runner import (  # noqa: E402
    ActiveExperiments,
    ExperimentControl,
    run_experiment,
)

DEFAULT_SCENARIO = "EXPERIMENTS/Senarios/01-oikonomia-anaptyxi-apascholisi.md"
DEFAULT_SCHEMA = "EXPERIMENTS/Schemas/baseline_debate_2023.canvas"
STUDIO_PORTS = (7860, 7862)


def _listening(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.25)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="smoke_attitude_spine.py",
        description="Run one live pre/post attitude survey lap.")
    parser.add_argument(
        "--live", action="store_true",
        help="required: acknowledge that this spends provider tokens")
    parser.add_argument("--user", default="Panos")
    parser.add_argument("--project", default="00.basline_experiment")
    parser.add_argument("--scenario", default=DEFAULT_SCENARIO)
    parser.add_argument("--schema", default=DEFAULT_SCHEMA)
    parser.add_argument("--max-chars", type=int, default=600)
    parser.add_argument(
        "--allow-studio", action="store_true",
        help="override the port guard (only if you know the stores are safe)")
    args = parser.parse_args(argv)

    if not args.live:
        print(
            "Refusing to run: pass --live to acknowledge provider token "
            "spend. The offline suite covers the same code with a loopback "
            "provider.", file=sys.stderr)
        return 2
    if not args.allow_studio:
        busy = [port for port in STUDIO_PORTS if _listening(port)]
        if busy:
            print(
                "Refusing to run: Studio is listening on "
                f"{', '.join(str(port) for port in busy)}. Embedded Qdrant "
                "is single-writer; stop the Studio (or pass --allow-studio "
                "only when you are certain the stores are not locked).",
                file=sys.stderr)
            return 2

    run_id = f"attitude-smoke-{uuid.uuid4().hex[:8]}"
    control = ExperimentControl()
    active = ActiveExperiments()
    if not active.register(run_id, control):
        print("Refusing to run: too many live experiments.", file=sys.stderr)
        return 2
    config = ExperimentConfig.for_run(measure_attitudes=True)
    final = None
    try:
        for event in run_experiment(
                user_id=args.user, project_id=args.project,
                scenario=args.scenario, schema=args.schema,
                max_chars=args.max_chars, run_id=run_id,
                control=control, active=active,
                experiment_config=config):
            if event.get("type") == "final":
                final = event
            elif event.get("type") == "attitude":
                print(
                    f"[attitude] {event['stage']} {event['agent_id']}",
                    file=sys.stderr)
            elif event.get("type") == "phase":
                print(f"[phase] {event.get('phase')}", file=sys.stderr)
    finally:
        active.release(run_id)

    if not final or not final.get("ok"):
        print(json.dumps(final or {"ok": False, "error": "no final event"},
                         ensure_ascii=False, indent=2))
        return 1
    audit = final.get("attitude_audit") or {}
    questionnaire = audit.get("questionnaire") or {}
    print(json.dumps({
        "ok": True,
        "run_id": run_id,
        "log_path": final.get("log_path"),
        "artifacts": final.get("artifacts"),
        "agents": len(questionnaire.get(
            "pre_deliberation_survey") or {}),
        "mean_abs_stance_shift": questionnaire.get(
            "mean_abs_stance_shift"),
        "polarization_variance_delta": questionnaire.get(
            "polarization_variance_delta"),
        "prospect_loss_framed": (audit.get("prospect") or {}).get(
            "loss_framed_agents"),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
