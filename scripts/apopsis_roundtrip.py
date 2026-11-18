#!/usr/bin/env python3
"""Submit one completed Talos run to Apopsis and attach the fetched scores."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402,F401 — binds talos_src and the engine roots

from talos_src.core.apopsis_bridge.client import (  # noqa: E402
    APOPSIS_RECEIPT_NAME,
    ApopsisClientError,
    ApopsisConfig,
    ApopsisReceipt,
    client_from_config,
    fetch_and_attach_scores,
    roundtrip_run,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Submit one Talos run to Apopsis and attach its scores.")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--transport", default=None,
                        help="http (canonical contract) or servlet")
    parser.add_argument("--base-url", default=None,
                        help="Apopsis deployment root; defaults to APOPSIS_BASE_URL")
    parser.add_argument("--category", default=None, help="servlet category")
    parser.add_argument("--scores-only", action="store_true",
                        help="reuse the existing receipt; do not submit")
    parser.add_argument("--force", action="store_true",
                        help="resubmit even when a receipt matches")
    parser.add_argument("--user-id", default="",
                        help="payload username inference override")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    overrides = {}
    for name, value in (
            ("base_url", args.base_url),
            ("transport", args.transport),
            ("category", args.category)):
        if value is not None:
            overrides[name] = value
    try:
        config = ApopsisConfig.from_env(**overrides)
        client = client_from_config(config)
        run_dir = Path(args.run_dir).resolve()
        if args.scores_only:
            path = fetch_and_attach_scores(
                run_dir, client, user_id=args.user_id)
            receipt = ApopsisReceipt.read(run_dir)
            scores_count = unmatched = 0
            if path is not None:
                data = json.loads(Path(path).read_text(encoding="utf-8"))
                scores_count = len(data.get("scores") or ())
                unmatched = len(data.get("unmatched") or ())
            print(f"import_id: {receipt.import_id if receipt else ''}")
            print(f"scores: {scores_count}")
            print(f"unmatched: {unmatched}")
            print(f"receipt: {run_dir / APOPSIS_RECEIPT_NAME}")
            if path is not None:
                print(f"scores_path: {path}")
            return 0

        result = roundtrip_run(
            run_dir, client, user_id=args.user_id, force=args.force)
    except ApopsisClientError as exc:
        print(f"apopsis error: {exc}", file=sys.stderr)
        return 1

    print(f"import_id: {result.receipt.import_id}")
    print(f"scores: {result.scores_count}")
    print(f"unmatched: {result.unmatched_count}")
    print(f"receipt: {run_dir / APOPSIS_RECEIPT_NAME}")
    if result.scores_path is not None:
        print(f"scores_path: {result.scores_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
