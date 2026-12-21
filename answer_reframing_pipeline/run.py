#!/usr/bin/env python3
"""answer_reframing_pipeline CLI: Reverse-Question Framing with Plurals agents.

Transforms free-form political answers (default: Gianis Varoufakis's answer
from the 2023-05-10 ERT leaders' debate) into a table of atomic reverse-question
sub-axes with stance scores in [-1, 1], evidence quotes and automated quality
checks (polarity flip, round-trip reconstruction, nuance coverage, duplicate
and atomicity audits, plus optional cross-model inter-persona agreement).

Usage::

    # deterministic offline smoke run (no network)
    venv/bin/python -m answer_reframing_pipeline.run --dry-run

    # live run against local lab vLLM endpoints only
    venv/bin/python -m answer_reframing_pipeline.run --live

The runner refuses non-local/non-lab endpoints (``pangaia.ics.forth.gr/llm``
or loopback/private hosts) and never opens Qdrant.  Artifacts are written
under ``answer_reframing_pipeline/runs/`` by default.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from answer_reframing_pipeline import PIPELINE_NAME, ensure_talos_src  # noqa: E402

ensure_talos_src()

from talos_src import paths  # noqa: E402

paths.bind_engine_paths()

from answer_reframing_pipeline.endpoints import (  # noqa: E402
    DEFAULT_AGREEMENT_PROFILE,
    DEFAULT_PRIMARY_PROFILE,
    NETWORK_POLICY,
    is_local_llm_endpoint,
    resolve_lab_backend,
)
from answer_reframing_pipeline.pipeline import (  # noqa: E402
    DEFAULT_SEED,
    PanelResult,
    STAGE_SPECS,
    build_dry_run_backend,
    compute_agreement,
    experiment_to_dict,
    render_audit_report,
    run_panel,
)
from answer_reframing_pipeline.question import (  # noqa: E402
    DUPLICATE_QUESTION_THRESHOLD,
    INTER_PERSONA_MATCH_THRESHOLD,
    POLARITY_TOLERANCE,
    ROLE_INSTRUCTIONS,
    ROLE_LABELS,
    ROLE_ORDER,
)

DEFAULT_INPUT = PACKAGE_DIR / "fixtures" / "varoufakis_2023_05_10.json"
DEFAULT_RUNS_DIR = PACKAGE_DIR / "runs"


def _sha256(text: str) -> str:
    return hashlib.sha256(str(text).encode("utf-8")).hexdigest()


def _package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def _load_input(args: argparse.Namespace):  # type: ignore[no-untyped-def]
    if args.text:
        return args.text.strip(), {"source": "cli_text"}
    path = Path(args.input_file)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, str):
        return data.strip(), {"source": str(path)}
    text = str(data.get("text") or "").strip()
    meta = {key: value for key, value in data.items() if key != "text"}
    meta["source_file"] = str(path)
    return text, meta


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")


def _write_panel_artifacts(panel: PanelResult, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    _write_json(directory / "reframer_a.json", panel.reframer_a.model_dump())
    _write_json(directory / "reframer_b.json", panel.reframer_b.model_dump())
    _write_json(directory / "questions.json", panel.architecture.model_dump())
    _write_json(directory / "stance_coding.json", panel.coding.model_dump())
    _write_json(directory / "audit.json", panel.auditor.model_dump())
    _write_json(directory / "checks.json", panel.checks)
    (directory / "reconstruction.txt").write_text(
        panel.reconstruction + "\n", encoding="utf-8")
    raw_dir = directory / "raw"
    raw_dir.mkdir(exist_ok=True)
    for role, text in panel.raw_outputs.items():
        (raw_dir / f"{role}.txt").write_text(text, encoding="utf-8")


def _render_report(answer: str, input_meta: Dict[str, Any],
                   primary: PanelResult,
                   manifest: Dict[str, Any],
                   agreement: Optional[Dict[str, Any]]) -> str:
    audit_report = render_audit_report(primary, agreement)
    lines = [
        "# Answer Reframing Pipeline — Plurals Reverse-Question Framing",
        "",
        f"**Answer source:** {input_meta.get('speaker', 'unknown')} — "
        f"{input_meta.get('event', '')} "
        f"({input_meta.get('date', '')})",
        f"**Mode:** {manifest['mode']} · **Served model:** "
        f"{manifest['primary']['served_model']} "
        f"({manifest['primary']['profile']})",
        "",
        "## Final Table",
        "",
        primary.table_markdown,
        "",
        audit_report,
        "",
        "## Model / Reproducibility",
        "",
        f"- Seed: `{manifest['seed']}` · answer chars: `{manifest['answer_chars']}`",
        f"- Primary endpoint: `{manifest['primary']['base_url']}`",
    ]
    secondary = manifest.get("secondary")
    if secondary:
        lines.append(
            f"- Agreement endpoint: `{secondary['base_url']}` · served: "
            f"`{secondary['served_model']}`")
    lines.extend([
        f"- Plurals version: `{manifest['versions']['plurals']}` · "
        f"Qdrant accessed: `false` · network policy: local-only",
        f"- Instruction hashes: "
        + ", ".join(f"{role}={manifest['instruction_sha256'][role][:12]}"
                    for role in ROLE_ORDER),
        "",
    ])
    return "\n".join(lines)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true",
                      help="deterministic offline run (no network; default)")
    mode.add_argument("--live", action="store_true",
                      help="run against local lab vLLM endpoints")
    parser.add_argument("--input-file",
                        default=str(DEFAULT_INPUT.relative_to(PROJECT_ROOT)),
                        help="JSON fixture or text file with the answer")
    parser.add_argument("--text", default="", help="answer text directly")
    parser.add_argument("--profile", default=DEFAULT_PRIMARY_PROFILE,
                        help="primary local LLM profile (qwen|gemma)")
    parser.add_argument("--model", default="",
                        help="optional explicit served model id")
    parser.add_argument("--agreement-profile",
                        default=DEFAULT_AGREEMENT_PROFILE,
                        help="secondary local profile for inter-persona agreement")
    parser.add_argument("--agreement-model", default="",
                        help="optional model id for agreement panel")
    parser.add_argument("--no-agreement", action="store_true",
                        help="skip secondary panel / inter-persona agreement")
    parser.add_argument("--output-dir", default="", help="artifact directory")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--max-attempts", type=int, default=2)
    args = parser.parse_args(argv)
    live = bool(args.live)
    if not args.dry_run and not args.live:
        args.dry_run = True
    answer, input_meta = _load_input(args)
    if not answer:
        print("error: input answer is empty", file=sys.stderr)
        return 2

    default_out = ("varoufakis_2023_05_10_live" if live else "dry_run")
    output_dir = (Path(args.output_dir) if args.output_dir
                  else DEFAULT_RUNS_DIR / default_out)
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest: Dict[str, Any] = {
        "schema": "answer_reframing_pipeline-manifest-v1",
        "system": PIPELINE_NAME,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "live" if live else "dry-run",
        "seed": args.seed,
        "max_attempts": args.max_attempts,
        "answer_chars": len(answer),
        "answer_sha256": _sha256(answer),
        "input": input_meta,
        "settings": {
            "polarity_tolerance": POLARITY_TOLERANCE,
            "duplicate_question_threshold": DUPLICATE_QUESTION_THRESHOLD,
            "inter_persona_match_threshold": INTER_PERSONA_MATCH_THRESHOLD,
            "roles": list(ROLE_ORDER),
            "network_policy": NETWORK_POLICY,
            "qdrant_accessed": False,
        },
        "roles": {role: ROLE_LABELS[role] for role in ROLE_ORDER},
        "instruction_sha256": {
            role: _sha256(ROLE_INSTRUCTIONS[role]) for role in ROLE_ORDER},
        "stage_settings": {
            role: {
                "temperature": spec.temperature,
                "max_tokens": spec.max_tokens,
            }
            for role, spec in STAGE_SPECS.items()},
        "versions": {
            "plurals": _package_version("plurals"),
            "python": sys.version.split()[0],
        },
    }

    agreement: Optional[Dict[str, Any]] = None
    secondary: Optional[PanelResult] = None
    if live:
        primary_backend, primary_info = resolve_lab_backend(
            args.profile, args.model)
        manifest["primary"] = primary_info
        print(
            f"[live] primary panel: profile={primary_info['profile']} "
            f"served={primary_info['served_model']} "
            f"endpoint={primary_info['base_url']}", flush=True)
        primary = run_panel(
            answer, backend=primary_backend,
            model=primary_info["served_model"], seed=args.seed,
            max_attempts=args.max_attempts, backend_info=primary_info,
            debug_dir=output_dir / "primary" / "raw_attempts")
    else:
        primary_info = {
            "profile": "dry-run", "provider": "offline",
            "base_url": "offline://dry-run",
            "profile_model": "dry-run-reverse-question",
            "served_model": "dry-run-reverse-question",
            "advertised_models": ["dry-run-reverse-question"],
        }
        manifest["primary"] = primary_info
        primary = run_panel(
            answer,
            backend=build_dry_run_backend(answer, variant="primary"),
            model=primary_info["served_model"], seed=args.seed,
            max_attempts=args.max_attempts, backend_info=primary_info,
            debug_dir=output_dir / "primary" / "raw_attempts")

    if not args.no_agreement:
        try:
            if live:
                secondary_backend, secondary_info = resolve_lab_backend(
                    args.agreement_profile, args.agreement_model)
                manifest["secondary"] = secondary_info
                print(
                    f"[live] agreement panel: profile={secondary_info['profile']} "
                    f"served={secondary_info['served_model']} "
                    f"endpoint={secondary_info['base_url']}", flush=True)
                secondary = run_panel(
                    answer, backend=secondary_backend,
                    model=secondary_info["served_model"], seed=args.seed,
                    max_attempts=args.max_attempts,
                    backend_info=secondary_info,
                    debug_dir=output_dir / "secondary" / "raw_attempts")
            else:
                secondary_info = {
                    "profile": "dry-run-secondary", "provider": "offline",
                    "base_url": "offline://dry-run-secondary",
                    "profile_model": "dry-run-reverse-question",
                    "served_model": "dry-run-reverse-question",
                    "advertised_models": ["dry-run-reverse-question"],
                }
                manifest["secondary"] = secondary_info
                secondary = run_panel(
                    answer,
                    backend=build_dry_run_backend(answer, variant="secondary"),
                    model=secondary_info["served_model"], seed=args.seed,
                    max_attempts=args.max_attempts,
                    backend_info=secondary_info,
                    debug_dir=output_dir / "secondary" / "raw_attempts")
            agreement = compute_agreement(primary, secondary)
        except Exception as exc:  # noqa: BLE001 - keep primary result usable
            agreement = {
                "unavailable": True,
                "error_type": type(exc).__name__,
                "error": str(exc)[:600],
            }
            print(f"[warning] agreement panel failed: {exc}", file=sys.stderr)

    _write_panel_artifacts(primary, output_dir / "primary")
    if secondary is not None:
        _write_panel_artifacts(secondary, output_dir / "secondary")
    manifest["status"] = "complete"
    manifest["artifacts"] = {
        "final_table": "final_table.md",
        "audit_report": "audit_report.md",
        "report": "REPORT.md",
        "results": "results.json",
    }
    _write_json(output_dir / "manifest.json", manifest)
    results = experiment_to_dict(
        answer=answer, primary=primary, secondary=secondary,
        agreement=agreement, manifest=manifest)
    _write_json(output_dir / "results.json", results)
    (output_dir / "final_table.md").write_text(
        primary.table_markdown + "\n", encoding="utf-8")
    audit_report = render_audit_report(primary, agreement)
    (output_dir / "audit_report.md").write_text(
        audit_report + "\n", encoding="utf-8")
    report = _render_report(answer, input_meta, primary, manifest, agreement)
    (output_dir / "REPORT.md").write_text(report + "\n", encoding="utf-8")

    print(f"\nArtifacts written to {output_dir}")
    print("\n" + primary.table_markdown + "\n")
    print(audit_report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
