#!/usr/bin/env python3
"""Build the queryable raw Q&A audit log for the ARSM factorial grid.

For every condition ``G_<ARSM>`` the exporter reads the per-split prediction
checkpoints and ``eval_metrics.json`` and writes one self-contained JSON object
per turn:

* verbatim journalist question, generated answer and ground-truth answer;
* the exact rendered system/user prompts;
* RAG chunk ids, scores and the exact injected chunk texts;
* the chronological prior-turn ids used by the M factor;
* decoding settings and the six per-turn metrics.

Outputs are idempotent and crash-safe (temporary file + atomic replace):

    runs/grid_analysis/all_cells_raw_qa_log.jsonl
    runs/grid_analysis/all_cells_raw_qa_index.json
    runs/<condition>/raw_qa_log.jsonl

When an older prediction lacks chunk scores, the exporter recovers them from
the Studio's ``rag_nlp.jsonl`` telemetry by matching
``(agent_id, chunk_ids, prompt prefix)``.  It never invents a score: unmatched
entries are written as ``null``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

NOTES_DIR = Path(__file__).resolve().parent
if str(NOTES_DIR) not in sys.path:
    sys.path.insert(0, str(NOTES_DIR))

import debate_factor_composer as factor  # noqa: E402
import debate_pipeline_common as common  # noqa: E402

METRIC_KEYS = (
    "sim_target", "sim_question", "delta_gain", "cos_residual",
    "mech_f1", "length_ratio",
)
_ENTRY_RE = re.compile(
    r'^\s*\d+\.\s*(?:\[πηγή:[^\]]*\]\s*)?"(.*)"\s*$'
)


def condition_runs(runs_dir: Path) -> Dict[str, Path]:
    runs_dir = Path(runs_dir)
    output: Dict[str, Path] = {}
    for value in range(16):
        bits = f"{value:04b}"
        name = factor.condition_for_bits(bits)
        candidate = runs_dir / name
        if candidate.is_dir():
            output[name] = candidate
    return output


def _prediction_path(run_dir: Path, split: str) -> Path:
    return Path(run_dir) / f"predictions_{split}.jsonl"


def _load_predictions(run_dir: Path, split: str) -> List[Dict[str, Any]]:
    path = _prediction_path(run_dir, split)
    if not path.is_file():
        return []
    return common.read_jsonl(path)


def _turn_metrics(run_dir: Path, split: str) -> Dict[str, Dict[str, Any]]:
    path = Path(run_dir) / "eval_metrics.json"
    if not path.is_file():
        return {}
    payload = common.read_json(path)
    rows = (payload.get("splits") or {}).get(split, {}).get("per_turn") or []
    return {str(row.get("turn_id")): row for row in rows}


def _parse_injected_texts(rag_context: str) -> List[str]:
    texts: List[str] = []
    for line in str(rag_context or "").splitlines():
        match = _ENTRY_RE.match(line)
        if match:
            texts.append(match.group(1))
    return texts


def _telemetry_rows(paths: Iterable[Path]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for path in paths:
        if not Path(path).is_file():
            continue
        try:
            for line in Path(path).read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                data = record.get("data") or {}
                if record.get("event") != "persona_memory_retrieval":
                    continue
                rows.append({
                    "ts": record.get("ts", ""),
                    "agent_id": str(data.get("agent_id") or ""),
                    "query_prefix": str(data.get("query") or "")[:200],
                    "chunk_ids": [str(value) for value in
                                  data.get("chunk_ids") or []],
                    "scores": list(data.get("scores") or []),
                    "retrieval_query": str(data.get("retrieval_query") or ""),
                })
        except OSError:
            continue
    return rows


def _telemetry_paths() -> List[Path]:
    roots: List[Path] = []
    try:
        roots.append(common.find_cutoff_root() / "logs")
    except common.PipelineError:
        pass
    roots.append(common.find_repo_root() / "logs")
    paths: List[Path] = []
    for root in roots:
        if root.is_dir():
            paths.extend(root.glob("*/rag_nlp.jsonl"))
    return sorted(paths)


def _telemetry_index(
    rows: Sequence[Mapping[str, Any]],
) -> Dict[Tuple[str, Tuple[str, ...]], List[Mapping[str, Any]]]:
    index: Dict[Tuple[str, Tuple[str, ...]], List[Mapping[str, Any]]] = {}
    for row in rows:
        key = (str(row["agent_id"]), tuple(row["chunk_ids"]))
        index.setdefault(key, []).append(row)
    return index


def _recover_scores(
    prediction: Mapping[str, Any],
    index: Mapping[Tuple[str, Tuple[str, ...]],
                   Sequence[Mapping[str, Any]]],
) -> List[Optional[float]]:
    chunk_ids = [str(value) for value in
                 prediction.get("retrieved_chunk_ids") or []]
    agent_id = str(prediction.get("cutoff_agent_id") or "")
    if not chunk_ids:
        return []
    prompt_prefix = str(prediction.get("prompt_el") or "")[:200]
    candidates = list(index.get((agent_id, tuple(chunk_ids)), ()))
    if not candidates:
        return [None] * len(chunk_ids)
    exact = [
        row for row in candidates
        if str(row.get("query_prefix") or "") == prompt_prefix
    ]
    chosen = (exact or candidates)[-1]
    scores = list(chosen.get("scores") or [])
    return [
        float(value) if isinstance(value, (int, float)) else None
        for value in scores[:len(chunk_ids)]
    ] + [None] * max(0, len(chunk_ids) - len(scores))


def _factor_map(bits: str) -> Dict[str, bool]:
    return {
        name: bool(int(bits[index]))
        for index, name in enumerate(("A", "R", "S", "M"))
    }


def _clean_metric_row(row: Mapping[str, Any]) -> Dict[str, Optional[float]]:
    output: Dict[str, Optional[float]] = {}
    for key in METRIC_KEYS:
        value = row.get(key)
        output[key] = float(value) if isinstance(value, (int, float)) else None
    return output


def build_cell_records(
    *,
    condition: str,
    run_dir: Path,
    telemetry_index: Mapping[
        Tuple[str, Tuple[str, ...]], Sequence[Mapping[str, Any]]
    ],
) -> List[Dict[str, Any]]:
    bits = factor.bits_for_condition(condition)
    arsm_cell = f"G_{bits}"
    factors = _factor_map(bits)
    records: List[Dict[str, Any]] = []
    for split in ("train", "test"):
        metrics_by_turn = _turn_metrics(run_dir, split)
        for prediction in _load_predictions(run_dir, split):
            turn_id = str(prediction["turn_id"])
            chunk_ids = [str(value) for value in
                         prediction.get("retrieved_chunk_ids") or []]
            chunk_scores = prediction.get("rag_chunk_scores")
            if not isinstance(chunk_scores, list):
                chunk_scores = _recover_scores(prediction, telemetry_index)
            chunk_texts = prediction.get("rag_chunk_texts_injected")
            if not isinstance(chunk_texts, list):
                chunk_texts = _parse_injected_texts(
                    str(prediction.get("rag_context") or "")
                )
            system_prompt = str(
                prediction.get("system_prompt_rendered")
                or prediction.get("system_prompt") or ""
            )
            user_prompt = str(
                prediction.get("user_prompt_rendered")
                or prediction.get("user_prompt")
                or prediction.get("prompt_el") or ""
            )
            metric_row = metrics_by_turn.get(turn_id, {})
            records.append({
                "record_id": f"{arsm_cell}:{split}:{turn_id}",
                "condition": condition,
                "arsm_cell": arsm_cell,
                "factor_bits": bits,
                "factors": factors,
                "split": split,
                "turn_id": turn_id,
                "round": prediction.get("round"),
                "theme": prediction.get("theme", ""),
                "turn_type": prediction.get("turn_type"),
                "stratum": prediction.get("stratum"),
                "speaker_el": prediction.get("speaker_el"),
                "cutoff_agent_id": prediction.get("cutoff_agent_id"),
                "journalist": prediction.get("journalist"),
                "question_raw_el": str(
                    prediction.get("question_raw_el")
                    or prediction.get("prompt_el") or ""
                ),
                "answer_generated_el": str(
                    prediction.get("answer_generated_el")
                    or prediction.get("generated_el") or ""
                ),
                "answer_ground_truth_el": str(
                    prediction.get("answer_ground_truth_el")
                    or prediction.get("ground_truth_el") or ""
                ),
                "system_prompt_rendered": system_prompt,
                "user_prompt_rendered": user_prompt,
                "rag_telemetry": {
                    "enabled": bool(
                        prediction.get("rag_enabled", factors["R"])
                    ),
                    "used": bool(prediction.get("rag_used", False)),
                    "reason": str(prediction.get("rag_reason", "")),
                    "distilled_query": str(
                        prediction.get("rag_query", "")
                    ),
                    "chunk_ids": chunk_ids,
                    "scores": chunk_scores,
                    "chunk_texts_injected": chunk_texts,
                },
                "prior_round_turns_used": list(
                    prediction.get("prior_round_turns_used") or []
                ),
                "decoding": prediction.get("decoding") or {
                    "model": prediction.get("model"),
                    "temperature": prediction.get("temperature"),
                    "max_tokens": prediction.get("max_tokens"),
                    "seed": prediction.get("seed"),
                },
                "turn_metrics": _clean_metric_row(metric_row),
                "elapsed_ms": prediction.get("elapsed_ms"),
                "attempts": prediction.get("attempts"),
                "generated_word_count": prediction.get(
                    "generated_word_count"
                ),
                "ground_truth_word_count": prediction.get(
                    "ground_truth_word_count"
                ),
            })
    records.sort(key=lambda row: (
        0 if row["split"] == "train" else 1,
        str(row["turn_id"]),
    ))
    return records


def _write_atomic(path: Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def _jsonl(records: Sequence[Mapping[str, Any]]) -> str:
    return "".join(
        json.dumps(record, ensure_ascii=False, sort_keys=False) + "\n"
        for record in records
    )


def export_raw_qa_log(
    runs_dir: Path,
    *,
    out_dir: Optional[Path] = None,
    telemetry_paths: Optional[Sequence[Path]] = None,
) -> Dict[str, Any]:
    runs_dir = Path(runs_dir)
    out_dir = Path(out_dir) if out_dir is not None else (
        runs_dir / "grid_analysis"
    )
    paths = list(telemetry_paths) if telemetry_paths is not None else (
        _telemetry_paths()
    )
    telemetry_index = _telemetry_index(_telemetry_rows(paths))
    cells = condition_runs(runs_dir)
    all_records: List[Dict[str, Any]] = []
    counts: Dict[str, Dict[str, int]] = {}
    for condition, run_dir in cells.items():
        records = build_cell_records(
            condition=condition, run_dir=run_dir,
            telemetry_index=telemetry_index,
        )
        if not records:
            continue
        _write_atomic(run_dir / "raw_qa_log.jsonl", _jsonl(records))
        counts[condition] = {
            split: sum(1 for record in records
                       if record["split"] == split)
            for split in ("train", "test")
        }
        all_records.extend(records)
    all_records.sort(key=lambda row: (
        row["factor_bits"], 0 if row["split"] == "train" else 1,
        str(row["turn_id"]),
    ))
    log_path = out_dir / "all_cells_raw_qa_log.jsonl"
    _write_atomic(log_path, _jsonl(all_records))
    digest = hashlib.sha256(log_path.read_bytes()).hexdigest()
    expected_cells = {
        factor.condition_for_bits(f"{value:04b}")
        for value in range(16)
    }
    missing = sorted(expected_cells - set(counts))
    index = {
        "schema_version": "grid-raw-qa-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "runs_dir": str(runs_dir),
        "log_file": log_path.name,
        "log_sha256": digest,
        "record_count": len(all_records),
        "expected_record_count": 16 * 41,
        "condition_count": len(counts),
        "expected_condition_count": 16,
        "missing_conditions": missing,
        "counts": counts,
        "telemetry_logs": [str(path) for path in paths],
    }
    index_path = out_dir / "all_cells_raw_qa_index.json"
    _write_atomic(
        index_path,
        json.dumps(index, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
    )
    return index


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, default=common.RUNS_DIR)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--telemetry-log", type=Path, action="append",
                        default=None,
                        help="Optional rag_nlp.jsonl path (repeatable)")
    args = parser.parse_args(argv)
    try:
        index = export_raw_qa_log(
            args.runs_dir,
            out_dir=args.out_dir,
            telemetry_paths=args.telemetry_log,
        )
    except (common.PipelineError, OSError, ValueError) as exc:
        print(f"raw Q&A export failed: {exc}", file=sys.stderr)
        return 1
    print(
        f"raw Q&A log: {index['record_count']} records, "
        f"{index['condition_count']}/16 cells, "
        f"missing={index['missing_conditions'] or 'none'}"
    )
    print(
        "log: "
        f"{Path(args.out_dir or Path(args.runs_dir) / 'grid_analysis') / index['log_file']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
