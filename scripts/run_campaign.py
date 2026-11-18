#!/usr/bin/env python3
"""Run a headless factorial deliberation campaign from a YAML/JSON config."""

from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402,F401 — binds talos_src and the engine roots

from talos_src.core.experiment.campaign import (  # noqa: E402
    ApopsisCampaignConfig,
    CampaignError,
    CampaignConfig,
    load_campaign_config,
    run_campaign,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run a sequential factorial deliberation campaign.")
    parser.add_argument(
        "--config", required=True,
        help="YAML or JSON campaign config path")
    parser.add_argument(
        "--output", default=None,
        help="Override output_dir from the config")
    parser.add_argument(
        "--user-id", default=None, help="Override user_id")
    parser.add_argument(
        "--project-id", default=None, help="Override project_id")
    parser.add_argument(
        "--project-root", default=None,
        help="Source project root (defaults to the studio config)")
    parser.add_argument(
        "--apopsis-base-url", default=None,
        help="Apopsis deployment root; enables the score round-trip")
    parser.add_argument(
        "--apopsis-transport", default=None,
        choices=("http", "servlet"),
        help="Apopsis transport (default http)")
    parser.add_argument(
        "--apopsis-category", default=None,
        help="Category used by the servlet adapter")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        config = load_campaign_config(args.config)
        overrides = {}
        if args.output:
            overrides["output_dir"] = Path(args.output).resolve()
        if args.user_id:
            overrides["user_id"] = args.user_id
        if args.project_id:
            overrides["project_id"] = args.project_id
        apopsis_overrides = {}
        if args.apopsis_base_url is not None:
            apopsis_overrides["base_url"] = args.apopsis_base_url
        if args.apopsis_transport is not None:
            apopsis_overrides["transport"] = args.apopsis_transport
        if args.apopsis_category is not None:
            apopsis_overrides["category"] = args.apopsis_category
        if apopsis_overrides:
            base = config.apopsis or ApopsisCampaignConfig(base_url="")
            apopsis = dataclasses.replace(base, **apopsis_overrides)
            if not apopsis.base_url:
                raise CampaignError("apopsis base URL is required")
            overrides["apopsis"] = apopsis
        if overrides:
            config = dataclasses.replace(config, **overrides)
        if not isinstance(config, CampaignConfig):
            raise CampaignError("campaign config did not resolve")
        result = run_campaign(
            config, project_root=args.project_root)
    except CampaignError as exc:
        print(f"campaign error: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001 — the CLI reports, never crashes
        print(f"campaign failed: {exc}", file=sys.stderr)
        return 1

    print(f"attempted: {result.runs_attempted}")
    print(f"succeeded: {result.runs_succeeded}")
    print(f"failed: {result.runs_failed}")
    print(f"summary: {result.summary_csv}")
    if result.summary_parquet is not None:
        print(f"parquet: {result.summary_parquet}")
    print(f"log: {result.log_path}")
    return 0 if result.runs_succeeded > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
