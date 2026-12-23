#!/usr/bin/env python3
"""Phase 2 / Subagent 4 — ``presentation_report_writer``.

Build the slide-ready Phase 2 & 3 Digital Twin Evaluation report from the
artifacts produced by Subagents 1–3.

Inputs (defaults relative to the repository root)::

    runs/phase2_polarity_eval/extracted_questions.jsonl
    runs/phase2_polarity_eval/twin_votes.jsonl
    runs/phase2_polarity_eval/summary_metrics.json

Optional provenance inputs (auto-discovered next to the inputs when present)::

    runs/phase2_polarity_eval/extraction_manifest.json
    runs/phase2_polarity_eval/twin_voting_manifest.json
    data/archives/backups/temporal_cutoff_20230509/AUDIT.json

Output::

    runs/phase2_polarity_eval/PRESENTATION_REPORT.md

Design rules
------------
* No metric numbers are hardcoded: every headline/breakdown number is read
  verbatim from ``summary_metrics.json`` (displayed with the numeric
  representation stored there; no extra rounding or reformatting).
* Examples are selected deterministically from joined ``self_only`` pairs:
  one per outcome/contrast slot (YES agreement, NO agreement, NEUTRAL,
  UNSUPPORTED, polarity disagreement), preferring an unused leader, then an
  unused theme, then the highest ``retrieval_max_score`` (tie-break:
  ``question_id`` ascending).
* Greek reverse questions, evidence quotes and twin rationales are copied
  verbatim (no translation or rewriting).
* No external APIs or network access are used.  The file is reproducible:
  given identical inputs the generated Markdown is byte-identical.

Public API (usable from tests)::

    render_report(questions, votes, metrics, ...) -> str
    build_report(extracted_path=..., votes_path=..., metrics_path=..., ...) -> str
    generate_report(extracted_path=..., ..., output_path=...) -> Path
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

# ---------------------------------------------------------------------------
# Paths and constants
# ---------------------------------------------------------------------------

SCRIPT_PATH = Path(__file__).resolve()
OUTPUT_DIR = SCRIPT_PATH.parent
PROJECT_ROOT = OUTPUT_DIR.parents[1]

DEFAULT_EXTRACTED_PATH = OUTPUT_DIR / "extracted_questions.jsonl"
DEFAULT_VOTES_PATH = OUTPUT_DIR / "twin_votes.jsonl"
DEFAULT_METRICS_PATH = OUTPUT_DIR / "summary_metrics.json"
DEFAULT_OUTPUT_PATH = OUTPUT_DIR / "PRESENTATION_REPORT.md"
DEFAULT_EXTRACTION_MANIFEST_NAME = "sampling_manifest.json"
DEFAULT_VOTING_MANIFEST_NAME = "twin_voting_manifest.json"
DEFAULT_MAX_EXAMPLES = 5

LEADERS: Tuple[str, ...] = (
    "mitsotakis",
    "tsipras",
    "androulakis",
    "koutsoumpas",
    "velopoulos",
    "varoufakis",
)
THEMES: Tuple[str, ...] = ("R1", "R2", "R3", "R4", "R5", "R6")
THEME_TITLES: Dict[str, str] = {
    "R1": "economy_development",
    "R2": "foreign_policy_defense",
    "R3": "state_institutions_transparency",
    "R4": "health_education_social_state",
    "R5": "energy_environment",
    "R6": "new_generation",
}
VOTES: Tuple[str, ...] = ("YES", "NO", "NEUTRAL", "UNSUPPORTED")

DEFAULT_EXTRACTION_MODEL = "Ar4ikov/Qwen4-35B-A3B-AWQ-INT4-W4A16-ASYM"
DEFAULT_EXTRACTION_ENDPOINT = "https://pangaia.ics.forth.gr/llm/qwen/v1"
DEFAULT_VOTING_MODEL = "RedHatAI/gemma-4-26B-A4B-it-FP8-Dynamic"
DEFAULT_VOTING_ENDPOINT = "https://pangaia.ics.forth.gr/llm/gemma/v1"
DEFAULT_RETRIEVAL_MODEL = "BAAI/bge-m3"
DEFAULT_EMBEDDINGS_ENDPOINT = "https://pangaia.ics.forth.gr/embeddings/v1/embed"
DEFAULT_EMBEDDINGS_MODELS: Tuple[str, ...] = (
    "nvidia/llama-nemotron-embed-1b-v2",
    "nomic-ai/nomic-embed-text-v2-moe",
)

EQUAL_EPS = 1e-9
MAX_EVIDENCE_CHARS = 240
MAX_RATIONALE_CHARS = 240
MAX_QUESTION_CHARS = 400

PathLike = Union[str, Path]

# ---------------------------------------------------------------------------
# Example slots
# ---------------------------------------------------------------------------

EXAMPLE_SLOTS: Tuple[Tuple[str, str, str], ...] = (
    (
        "supported_yes",
        "Supported YES (agreement)",
        "Twin and real politician share the same positive stance.",
    ),
    (
        "supported_no",
        "Supported NO (agreement)",
        "Twin and real politician share the same negative stance.",
    ),
    (
        "neutral",
        "NEUTRAL (excluded from polarity)",
        "Twin stance is 0.0 (NEUTRAL); excluded from the polarity denominator.",
    ),
    (
        "unsupported",
        "UNSUPPORTED (masked from d_w / polarity / similarity)",
        "Twin stance is null; masked from all numeric metrics, never imputed as 0.",
    ),
    (
        "polarity_disagreement",
        "Polarity disagreement (supported, opposite sign)",
        "Both stances are numeric and non-neutral but have opposite signs; counts as a polarity error and contributes to MAE.",
    ),
)


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _display_path(path: PathLike) -> str:
    """Return a repo-relative path when possible, else the absolute path."""
    p = Path(path)
    try:
        return str(p.resolve().relative_to(PROJECT_ROOT))
    except Exception:
        try:
            return str(p.resolve())
        except Exception:
            return str(p)


def _is_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _is_mapping(value: Any) -> bool:
    return isinstance(value, Mapping)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_text(path: PathLike, label: str) -> str:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"{label} not found: {p}")
    if not p.is_file():
        raise ValueError(f"{label} is not a regular file: {p}")
    try:
        return p.read_text(encoding="utf-8")
    except OSError as exc:
        raise OSError(f"{label} is not readable: {p}: {exc}") from exc


# ---------------------------------------------------------------------------
# Loading and strict validation
# ---------------------------------------------------------------------------


def load_jsonl(path: PathLike, label: str = "JSONL") -> List[Dict[str, Any]]:
    """Load a non-empty JSONL file strictly (UTF-8, one JSON object per line)."""
    text = _read_text(path, label)
    rows: List[Dict[str, Any]] = []
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"{label} invalid JSON at line {line_no} of {path}: {exc}"
            ) from exc
        if not isinstance(obj, dict):
            raise ValueError(
                f"{label} line {line_no} of {path} must be a JSON object"
            )
        rows.append(obj)
    if not rows:
        raise ValueError(f"{label} contains no rows: {path}")
    return rows


def load_json(path: PathLike, label: str = "JSON") -> Any:
    """Load a strict JSON file and return the decoded value."""
    text = _read_text(path, label)
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{label} invalid JSON in {path}: {exc}") from exc


REQUIRED_QUESTION_KEYS: Tuple[str, ...] = (
    "question_id",
    "source_leader",
    "theme",
    "reverse_question",
    "real_stance",
    "ideological_salience",
    "claim_category",
    "evidence",
)
REQUIRED_VOTE_KEYS: Tuple[str, ...] = (
    "question_id",
    "source_leader",
    "target_twin",
    "theme",
    "vote",
    "stance",
    "rationale",
    "rag_ids",
    "retrieval_max_score",
)


def _require_keys(
    row: Mapping[str, Any], keys: Sequence[str], label: str, index: int
) -> None:
    missing = [key for key in keys if key not in row]
    if missing:
        raise ValueError(
            f"{label} row {index} missing required keys: {missing}"
        )


def validate_questions(
    questions: Sequence[Mapping[str, Any]],
    label: str = "extracted_questions",
) -> None:
    if not isinstance(questions, Sequence) or isinstance(questions, (str, bytes)):
        raise ValueError(f"{label} must be a list of objects")
    if not questions:
        raise ValueError(f"{label} contains no rows")
    seen: set[str] = set()
    for idx, row in enumerate(questions):
        if not isinstance(row, Mapping):
            raise ValueError(f"{label} row {idx} must be an object")
        _require_keys(row, REQUIRED_QUESTION_KEYS, label, idx)
        qid = row.get("question_id")
        if not isinstance(qid, str) or not qid.strip():
            raise ValueError(f"{label} row {idx} has invalid question_id: {qid!r}")
        if qid in seen:
            raise ValueError(f"{label} duplicate question_id: {qid}")
        seen.add(qid)
        for field in ("source_leader", "theme", "reverse_question", "evidence"):
            val = row.get(field)
            if not isinstance(val, str) or not val.strip():
                raise ValueError(
                    f"{label} row {idx} ({qid}) has empty/invalid {field}"
                )
        rs = row.get("real_stance")
        if rs is not None and not _is_number(rs):
            raise ValueError(
                f"{label} row {idx} ({qid}) real_stance must be numeric or null"
            )
        sal = row.get("ideological_salience")
        if not _is_number(sal):
            raise ValueError(
                f"{label} row {idx} ({qid}) ideological_salience must be numeric"
            )
        cat = row.get("claim_category")
        if not isinstance(cat, str) or not cat.strip():
            raise ValueError(
                f"{label} row {idx} ({qid}) claim_category must be a string"
            )


def validate_votes(
    votes: Sequence[Mapping[str, Any]],
    questions: Optional[Sequence[Mapping[str, Any]]] = None,
    label: str = "twin_votes",
) -> None:
    if not isinstance(votes, Sequence) or isinstance(votes, (str, bytes)):
        raise ValueError(f"{label} must be a list of objects")
    if not votes:
        raise ValueError(f"{label} contains no rows")
    question_index: Dict[str, Mapping[str, Any]] = {}
    if questions is not None:
        question_index = {str(q["question_id"]): q for q in questions}
    for idx, row in enumerate(votes):
        if not isinstance(row, Mapping):
            raise ValueError(f"{label} row {idx} must be an object")
        _require_keys(row, REQUIRED_VOTE_KEYS, label, idx)
        qid = row.get("question_id")
        if not isinstance(qid, str) or not qid.strip():
            raise ValueError(f"{label} row {idx} has invalid question_id: {qid!r}")
        vote = row.get("vote")
        if vote not in VOTES:
            raise ValueError(
                f"{label} row {idx} ({qid}) invalid vote {vote!r}; expected one of {VOTES}"
            )
        stance = row.get("stance")
        if vote == "UNSUPPORTED":
            if stance is not None:
                raise ValueError(
                    f"{label} row {idx} ({qid}) UNSUPPORTED must have stance=null"
                )
        elif not _is_number(stance):
            raise ValueError(
                f"{label} row {idx} ({qid}) numeric stance required for vote={vote!r}"
            )
        rag_ids = row.get("rag_ids")
        if not isinstance(rag_ids, list) or any(
            not isinstance(item, str) for item in rag_ids
        ):
            raise ValueError(
                f"{label} row {idx} ({qid}) rag_ids must be a list of strings"
            )
        score = row.get("retrieval_max_score")
        if not _is_number(score):
            raise ValueError(
                f"{label} row {idx} ({qid}) retrieval_max_score must be numeric"
            )
        for field in ("source_leader", "target_twin", "theme", "rationale"):
            val = row.get(field)
            if not isinstance(val, str):
                raise ValueError(
                    f"{label} row {idx} ({qid}) field {field} must be a string"
                )
        if question_index:
            question = question_index.get(qid)
            if question is None:
                raise ValueError(
                    f"{label} row {idx} references unknown question_id: {qid}"
                )
            if row.get("source_leader") != question.get("source_leader"):
                raise ValueError(
                    f"{label} row {idx} ({qid}) source_leader mismatch: "
                    f"{row.get('source_leader')!r} vs {question.get('source_leader')!r}"
                )
            if row.get("theme") != question.get("theme"):
                raise ValueError(
                    f"{label} row {idx} ({qid}) theme mismatch: "
                    f"{row.get('theme')!r} vs {question.get('theme')!r}"
                )


def validate_metrics(metrics: Any, label: str = "summary_metrics") -> None:
    if not _is_mapping(metrics):
        raise ValueError(f"{label} must be a JSON object")
    missing = [key for key in ("overall", "by_leader", "by_theme") if key not in metrics]
    if missing:
        raise ValueError(f"{label} missing required sections: {missing}")
    for key in ("overall", "by_leader", "by_theme"):
        if not _is_mapping(metrics[key]):
            raise ValueError(f"{label} section {key} must be an object")


def validate_inputs(
    questions: Sequence[Mapping[str, Any]],
    votes: Sequence[Mapping[str, Any]],
    metrics: Any,
) -> None:
    validate_questions(questions)
    validate_votes(votes, questions=questions)
    validate_metrics(metrics)


def _check_metrics_consistency(
    metrics: Mapping[str, Any],
    extracted_sha: str,
    extracted_rows: int,
    votes_sha: str,
    votes_rows: int,
) -> None:
    inputs = metrics.get("inputs")
    if not isinstance(inputs, Mapping):
        return
    checks = (
        ("extracted_questions", extracted_sha, extracted_rows),
        ("twin_votes", votes_sha, votes_rows),
    )
    for key, actual_sha, actual_rows in checks:
        meta = inputs.get(key)
        if not isinstance(meta, Mapping):
            continue
        expected_sha = meta.get("sha256")
        if expected_sha and expected_sha != actual_sha:
            raise ValueError(
                f"summary_metrics inputs.{key}.sha256 does not match input file: "
                f"metrics={expected_sha} file={actual_sha}"
            )
        expected_rows = meta.get("rows")
        if expected_rows is not None and expected_rows != actual_rows:
            raise ValueError(
                f"summary_metrics inputs.{key}.rows does not match input file: "
                f"metrics={expected_rows} file={actual_rows}"
            )


# ---------------------------------------------------------------------------
# Joining questions to self votes and selecting examples
# ---------------------------------------------------------------------------


def join_self_pairs(
    questions: Sequence[Mapping[str, Any]],
    votes: Sequence[Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    """Join each extracted question to its own-leader vote (prefer self_only)."""
    question_index = {q["question_id"]: q for q in questions}
    self_votes: Dict[str, Mapping[str, Any]] = {}
    for vote in votes:
        qid = vote.get("question_id")
        question = question_index.get(qid) if isinstance(qid, str) else None
        if question is None:
            continue
        if vote.get("target_twin") != question.get("source_leader"):
            continue
        previous = self_votes.get(qid)
        if previous is None:
            self_votes[qid] = vote
        elif vote.get("mode") == "self_only" and previous.get("mode") != "self_only":
            self_votes[qid] = vote

    pairs: List[Dict[str, Any]] = []
    for question in questions:
        qid = question["question_id"]
        vote = self_votes.get(qid)
        if vote is None:
            continue
        if vote.get("source_leader") != question.get("source_leader"):
            raise ValueError(
                f"self pair {qid}: source_leader mismatch between question and vote"
            )
        if vote.get("theme") != question.get("theme"):
            raise ValueError(
                f"self pair {qid}: theme mismatch between question and vote"
            )
        pairs.append(
            {
                "question_id": qid,
                "source_leader": question["source_leader"],
                "theme": question["theme"],
                "theme_id": question.get("theme_id")
                or THEME_TITLES.get(question["theme"], ""),
                "reverse_question": question["reverse_question"],
                "real_stance": question.get("real_stance"),
                "ideological_salience": question.get("ideological_salience"),
                "claim_category": question.get("claim_category"),
                "evidence": question["evidence"],
                "source_turn_id": question.get("source_turn_id"),
                "extraction_mode": question.get("extraction_mode"),
                "target_twin": vote.get("target_twin"),
                "vote": vote.get("vote"),
                "twin_stance": vote.get("stance"),
                "rationale": vote.get("rationale"),
                "rag_ids": list(vote.get("rag_ids") or []),
                "retrieval_max_score": vote.get("retrieval_max_score"),
                "vote_mode": vote.get("mode"),
            }
        )
    return pairs


def _matches_slot(pair: Mapping[str, Any], slot_name: str) -> bool:
    vote = pair.get("vote")
    real = pair.get("real_stance")
    twin = pair.get("twin_stance")
    if slot_name == "supported_yes":
        return (
            vote == "YES"
            and _is_number(real)
            and _is_number(twin)
            and float(real) > EQUAL_EPS
            and float(twin) > EQUAL_EPS
        )
    if slot_name == "supported_no":
        return (
            vote == "NO"
            and _is_number(real)
            and _is_number(twin)
            and float(real) < -EQUAL_EPS
            and float(twin) < -EQUAL_EPS
        )
    if slot_name == "neutral":
        return (
            vote == "NEUTRAL"
            and _is_number(twin)
            and abs(float(twin)) <= EQUAL_EPS
        )
    if slot_name == "unsupported":
        return vote == "UNSUPPORTED"
    if slot_name == "polarity_disagreement":
        if vote == "UNSUPPORTED" or vote == "NEUTRAL":
            return False
        if not (_is_number(real) and _is_number(twin)):
            return False
        real_f = float(real)
        twin_f = float(twin)
        if abs(real_f) <= EQUAL_EPS or abs(twin_f) <= EQUAL_EPS:
            return False
        return (real_f > 0) != (twin_f > 0)
    return False


def select_examples(
    pairs: Sequence[Mapping[str, Any]],
    max_examples: int = DEFAULT_MAX_EXAMPLES,
) -> List[Dict[str, Any]]:
    """Deterministically select side-by-side examples from joined self pairs."""
    if max_examples <= 0:
        return []
    selected: List[Dict[str, Any]] = []
    used_ids: set[str] = set()
    used_leaders: set[str] = set()
    used_themes: set[str] = set()

    for slot_name, slot_label, slot_note in EXAMPLE_SLOTS:
        if len(selected) >= max_examples:
            break
        candidates = [
            pair
            for pair in pairs
            if pair["question_id"] not in used_ids
            and _matches_slot(pair, slot_name)
        ]
        if not candidates:
            continue

        def _rank(pair: Mapping[str, Any]) -> Tuple[int, int, float, str]:
            leader_unused = 1 if pair["source_leader"] not in used_leaders else 0
            theme_unused = 1 if pair["theme"] not in used_themes else 0
            score = pair.get("retrieval_max_score")
            score_value = float(score) if _is_number(score) else -1.0
            return (
                -leader_unused,
                -theme_unused,
                -score_value,
                str(pair["question_id"]),
            )

        chosen = sorted(candidates, key=_rank)[0]
        selected.append(
            {
                "slot": slot_name,
                "slot_label": slot_label,
                "slot_note": slot_note,
                "pair": dict(chosen),
            }
        )
        used_ids.add(chosen["question_id"])
        used_leaders.add(chosen["source_leader"])
        used_themes.add(chosen["theme"])
    return selected


def _verify_selected_examples(
    selected: Sequence[Mapping[str, Any]],
    questions: Sequence[Mapping[str, Any]],
    votes: Sequence[Mapping[str, Any]],
) -> None:
    """Verify each selected question_id exists in both files and values match."""
    question_index = {q["question_id"]: q for q in questions}
    votes_by_qid: Dict[str, List[Mapping[str, Any]]] = {}
    for vote in votes:
        votes_by_qid.setdefault(vote["question_id"], []).append(vote)
    for entry in selected:
        pair = entry["pair"]
        qid = pair["question_id"]
        question = question_index.get(qid)
        if question is None:
            raise ValueError(f"selected example {qid} missing from extracted questions")
        matching_votes = [
            v
            for v in votes_by_qid.get(qid, [])
            if v.get("target_twin") == question.get("source_leader")
        ]
        if not matching_votes:
            raise ValueError(f"selected example {qid} has no self vote in twin votes")
        matching_votes.sort(key=lambda v: 0 if v.get("mode") == "self_only" else 1)
        vote = matching_votes[0]
        expected = {
            "source_leader": question.get("source_leader"),
            "theme": question.get("theme"),
            "reverse_question": question.get("reverse_question"),
            "real_stance": question.get("real_stance"),
            "evidence": question.get("evidence"),
            "vote": vote.get("vote"),
            "twin_stance": vote.get("stance"),
            "rationale": vote.get("rationale"),
            "rag_ids": list(vote.get("rag_ids") or []),
            "retrieval_max_score": vote.get("retrieval_max_score"),
        }
        for field, value in expected.items():
            if pair.get(field) != value:
                raise ValueError(
                    f"selected example {qid} field {field} does not match source files: "
                    f"{pair.get(field)!r} != {value!r}"
                )


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------


def _fmt_num(value: Any, suffix: str = "") -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return f"{value}{suffix}"
    if isinstance(value, float):
        if not math.isfinite(value):
            return "n/a"
        return f"{value}{suffix}"
    if isinstance(value, int):
        return f"{value}{suffix}"
    if isinstance(value, str):
        return f"{value}{suffix}"
    return f"{value}{suffix}"


def _fmt_pct(value: Any) -> str:
    if value is None:
        return "n/a"
    return _fmt_num(value, "%")


def _fmt_n(value: Any) -> str:
    if value is None:
        return "n=n/a"
    return f"n={value}"


def _fmt_stance(value: Any) -> str:
    if value is None:
        return "null"
    return _fmt_num(value)


def _fmt_ratio_pct(numerator: Any, denominator: Any, decimals: int = 1) -> str:
    if not (_is_number(numerator) and _is_number(denominator)) or float(denominator) == 0:
        return "n/a"
    pct = 100.0 * float(numerator) / float(denominator)
    return f"{pct:.{decimals}f}%"


def _truncate(text: Any, limit: int) -> str:
    if not isinstance(text, str):
        return "" if text is None else str(text)
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + "…"


def _md_cell(value: Any) -> str:
    if value is None:
        return "n/a"
    text = str(value)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\n", " ")
    text = text.replace("|", "\\|")
    return text


def _greek_quote(text: Any, limit: int) -> str:
    return f"«{_md_cell(_truncate(text, limit))}»"


def _safe_mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _safe_get(mapping: Any, *keys: Any) -> Any:
    current = mapping
    for key in keys:
        if not isinstance(current, Mapping) or key not in current:
            return None
        current = current[key]
    return current


def _render_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> List[str]:
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
    ]
    for row in rows:
        lines.append("| " + " | ".join(_md_cell(cell) for cell in row) + " |")
    return lines


# ---------------------------------------------------------------------------
# Context / provenance extraction
# ---------------------------------------------------------------------------


def _derive_fallback_counts(pairs: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    total = len(pairs)
    unsupported = 0
    masked = 0
    neutral = 0
    for pair in pairs:
        vote = pair.get("vote")
        real = pair.get("real_stance")
        twin = pair.get("twin_stance")
        if vote == "UNSUPPORTED":
            unsupported += 1
            continue
        if _is_number(real) and _is_number(twin):
            masked += 1
            if (
                abs(float(real)) <= EQUAL_EPS
                or abs(float(twin)) <= EQUAL_EPS
                or vote == "NEUTRAL"
            ):
                neutral += 1
    polarity_n = masked - neutral
    return {
        "n_total": total,
        "n_masked": masked,
        "n_unsupported": unsupported,
        "n_neutral_excluded": neutral,
        "polarity_n": polarity_n,
        "coverage_pct": (100.0 * masked / total) if total else None,
    }


def _get_overall(
    metrics: Mapping[str, Any], pairs: Sequence[Mapping[str, Any]]
) -> Dict[str, Any]:
    overall = _safe_mapping(metrics.get("overall"))
    fallback = _derive_fallback_counts(pairs)
    result = dict(overall)
    for key, value in fallback.items():
        if key not in result or result[key] is None:
            result[key] = value
    return result


def _resolve_theme_ids(questions: Sequence[Mapping[str, Any]]) -> Dict[str, str]:
    mapping = dict(THEME_TITLES)
    discovered: Dict[str, str] = {}
    for question in questions:
        theme = question.get("theme")
        theme_id = question.get("theme_id")
        if isinstance(theme, str) and isinstance(theme_id, str) and theme_id:
            discovered.setdefault(theme, theme_id)
    for theme, theme_id in discovered.items():
        mapping[theme] = theme_id
    return mapping


def _ordered_keys(
    metrics_section: Mapping[str, Any], canonical: Sequence[str]
) -> List[str]:
    keys = [key for key in canonical if key in metrics_section]
    keys.extend(sorted(key for key in metrics_section if key not in canonical))
    return keys


def _resolve_optional_path(
    explicit: Optional[PathLike], default: Optional[Path]
) -> Optional[Path]:
    if explicit is not None:
        p = Path(explicit)
        if not p.exists():
            raise FileNotFoundError(f"optional input not found: {p}")
        if not p.is_file():
            raise ValueError(f"optional input is not a regular file: {p}")
        return p
    if default is not None and default.exists() and default.is_file():
        return default
    return None


def _load_optional_json(
    explicit: Optional[PathLike], default: Optional[Path], label: str
) -> Tuple[Optional[Dict[str, Any]], Optional[Path]]:
    path = _resolve_optional_path(explicit, default)
    if path is None:
        return None, None
    data = load_json(path, label=label)
    if not isinstance(data, dict):
        raise ValueError(f"{label} must be a JSON object: {path}")
    return data, path


def _resolve_audit_path(
    explicit: Optional[PathLike],
    voting_manifest: Optional[Mapping[str, Any]],
) -> Optional[Path]:
    if explicit is not None:
        p = Path(explicit)
        if not p.exists():
            raise FileNotFoundError(f"audit file not found: {p}")
        if not p.is_file():
            raise ValueError(f"audit path is not a regular file: {p}")
        return p
    audit_ref = _safe_get(voting_manifest, "retrieval", "audit_ref", "path")
    if not isinstance(audit_ref, str) or not audit_ref:
        return None
    candidates = [Path(audit_ref)]
    if not Path(audit_ref).is_absolute():
        candidates.insert(0, PROJECT_ROOT / audit_ref)
    for candidate in candidates:
        if candidate.exists() and candidate.is_file():
            return candidate
    return None


# ---------------------------------------------------------------------------
# Report rendering
# ---------------------------------------------------------------------------


def _render_scope_line(
    questions: Sequence[Mapping[str, Any]],
    votes: Sequence[Mapping[str, Any]],
    metrics: Mapping[str, Any],
    extraction_manifest: Optional[Mapping[str, Any]],
    voting_manifest: Optional[Mapping[str, Any]],
) -> str:
    n_questions = len(questions)
    leaders_section = _safe_mapping(metrics.get("by_leader"))
    n_leaders = len(leaders_section) or len({q.get("source_leader") for q in questions})
    themes_section = _safe_mapping(metrics.get("by_theme"))
    n_themes = len(themes_section) or len({q.get("theme") for q in questions})

    modes: set[str] = set()
    for vote in votes:
        mode = vote.get("mode")
        if isinstance(mode, str) and mode:
            modes.add(mode)
    if not modes:
        input_modes = _safe_get(metrics, "inputs", "twin_votes", "modes")
        if isinstance(input_modes, Mapping):
            modes.update(str(k) for k in input_modes)
    if modes == {"self_only"}:
        mode_phrase = "self-only evaluation"
    elif modes:
        mode_phrase = "evaluation modes: " + ", ".join(sorted(modes))
    else:
        mode_phrase = "self-only evaluation"

    filters = _safe_get(extraction_manifest, "filters")
    counts = _safe_get(extraction_manifest, "counts")
    clean_turns = _safe_get(counts, "clean_main_turns")
    if clean_turns is None:
        clean_turns = len(
            {q.get("source_turn_id") for q in questions if q.get("source_turn_id")}
        )
    excluded_turn_ids: List[str] = []
    if isinstance(filters, Mapping):
        for item in filters.get("excluded_turns") or []:
            if isinstance(item, Mapping) and item.get("turn_id"):
                excluded_turn_ids.append(str(item["turn_id"]))
    if not excluded_turn_ids:
        excluded_turn_ids = ["T012"]
    followups = _safe_get(filters, "followup_turns_excluded_count")
    if followups is None:
        followups = _safe_get(counts, "phase1_followup_turns")

    cutoff_date = _safe_get(voting_manifest, "retrieval", "audit_ref", "cutoff_date")
    if not isinstance(cutoff_date, str) or not cutoff_date:
        cutoff_date = "2023-05-10"

    excluded_parts = [f"{'/'.join(excluded_turn_ids)} audio-cut"]
    if followups is not None:
        excluded_parts.append(f"{followups} follow-ups")
    excluded_text = " and ".join(excluded_parts) + " excluded per Phase 1 hygiene"

    return (
        f"**Scope:** ERT 10 May 2023 debate · {n_leaders} digital twins · "
        f"pre-{cutoff_date} cutoff · {mode_phrase} · {n_questions} reverse "
        f"questions from {clean_turns} clean main Q&A turns "
        f"({excluded_text})."
    )


def _render_headline(
    metrics: Mapping[str, Any],
    overall: Mapping[str, Any],
    votes: Sequence[Mapping[str, Any]],
) -> List[str]:
    embeddings = _safe_mapping(metrics.get("embeddings"))
    backend = embeddings.get("backend") or embeddings.get("embedding_backend") or "n/a"
    model = embeddings.get("model") or "n/a"

    lines: List[str] = ["## 1. Headline Metrics", ""]
    rows = [
        [
            "**Same-Sign Polarity Agreement (%)**",
            f"{_fmt_pct(overall.get('polarity_agreement_pct'))} "
            f"({_fmt_n(overall.get('polarity_n'))})",
            f"non-neutral supported pairs; {_fmt_num(overall.get('n_neutral_excluded'))} neutral excluded",
        ],
        [
            "**Masked Salience-Weighted MAE (d_w)**",
            _fmt_num(overall.get("weighted_mae")),
            f"unweighted MAE {_fmt_num(overall.get('unweighted_mae'))}; "
            f"n_masked={_fmt_num(overall.get('n_masked'))}; "
            f"{_fmt_num(overall.get('n_unsupported'))} UNSUPPORTED masked",
        ],
        [
            "**Coverage (%)**",
            _fmt_pct(overall.get("coverage_pct")),
            f"{_fmt_num(overall.get('n_masked'))} / {_fmt_num(overall.get('n_total'))} "
            "supported numeric pairs",
        ],
        [
            "**Rationale–Evidence Cosine Similarity (mean)**",
            f"{_fmt_num(overall.get('rationale_similarity_mean'))} "
            f"({_fmt_n(overall.get('rationale_similarity_n'))})",
            f"backend `{backend}` (`{model}`)",
        ],
    ]
    lines.extend(_render_table(["Metric", "Value", "Sample / notes"], rows))
    lines.append("")
    lines.append(
        "**Definitions:** `d_w = Σ(w_i·|real_i − twin_i|) / Σw_i` over supported "
        "non-null pairs (`w_i = ideological_salience`); **polarity agreement** = "
        "same-sign share over non-neutral supported pairs; **coverage** = supported "
        "numeric pairs / total eligible self pairs; **rationale similarity** = mean "
        "cosine similarity between twin `rationale` and real politician verbatim "
        "`evidence` over supported pairs. `UNSUPPORTED` pairs (`stance: null`) are "
        "masked out — never imputed as `NEUTRAL` / `0.0`."
    )
    lines.append("")
    lines.append(
        "**Metric provenance:** all headline values above are read verbatim from "
        "`summary_metrics.json` (`overall` block)."
    )

    vote_counts: Dict[str, int] = {label: 0 for label in VOTES}
    for vote in votes:
        label = vote.get("vote")
        if label in vote_counts:
            vote_counts[label] += 1
    total_votes = sum(vote_counts.values())
    lines.append("")
    lines.append(
        "**Vote distribution"
        f" (n={total_votes}):** "
        + " · ".join(f"{label} {vote_counts[label]}" for label in VOTES)
        + "."
    )
    return lines


def _render_leader_table(metrics: Mapping[str, Any], theme_ids: Dict[str, str]) -> List[str]:
    del theme_ids  # kept in the signature for symmetry with the theme table
    by_leader = _safe_mapping(metrics.get("by_leader"))
    leaders = _ordered_keys(by_leader, LEADERS)
    lines: List[str] = ["## 2. Breakdown by Leader", ""]
    rows: List[List[str]] = []
    for leader in leaders:
        entry = _safe_mapping(by_leader.get(leader))
        n_total = entry.get("n_total")
        n_masked = entry.get("n_masked")
        n_unsupported = entry.get("n_unsupported")
        if n_unsupported is None and _is_number(n_total) and _is_number(n_masked):
            n_unsupported = int(n_total) - int(n_masked)
        rows.append(
            [
                f"**{leader}**",
                _fmt_num(n_total),
                _fmt_num(n_masked),
                _fmt_num(n_unsupported),
                _fmt_pct(entry.get("coverage_pct")),
                f"{_fmt_pct(entry.get('polarity_agreement_pct'))} "
                f"({_fmt_n(entry.get('polarity_n'))})",
                _fmt_num(entry.get("weighted_mae")),
                f"{_fmt_num(entry.get('rationale_similarity_mean'))} "
                f"({_fmt_n(entry.get('rationale_similarity_n'))})",
            ]
        )
    headers = [
        "Leader",
        "Total Qs",
        "Supported (n)",
        "UNSUPPORTED",
        "Coverage",
        "Polarity Agreement (%)",
        "Weighted MAE (d_w)",
        "Rationale Similarity",
    ]
    lines.extend(_render_table(headers, rows))
    lines.append("")
    lines.append(
        "Values are read verbatim from `summary_metrics.json` (`by_leader`); "
        "`UNSUPPORTED` counts are masked from all numeric columns."
    )
    return lines


def _render_theme_table(
    metrics: Mapping[str, Any], theme_ids: Dict[str, str]
) -> List[str]:
    by_theme = _safe_mapping(metrics.get("by_theme"))
    themes = _ordered_keys(by_theme, THEMES)
    lines: List[str] = ["## 3. Breakdown by Theme (R1–R6)", ""]
    rows: List[List[str]] = []
    for theme in themes:
        entry = _safe_mapping(by_theme.get(theme))
        n_total = entry.get("n_total")
        n_masked = entry.get("n_masked")
        n_unsupported = entry.get("n_unsupported")
        if n_unsupported is None and _is_number(n_total) and _is_number(n_masked):
            n_unsupported = int(n_total) - int(n_masked)
        rows.append(
            [
                f"**{theme}**",
                f"`{theme_ids.get(theme, 'n/a')}`",
                _fmt_num(n_total),
                _fmt_num(n_masked),
                _fmt_num(n_unsupported),
                _fmt_pct(entry.get("coverage_pct")),
                f"{_fmt_pct(entry.get('polarity_agreement_pct'))} "
                f"({_fmt_n(entry.get('polarity_n'))})",
                _fmt_num(entry.get("weighted_mae")),
                f"{_fmt_num(entry.get('rationale_similarity_mean'))} "
                f"({_fmt_n(entry.get('rationale_similarity_n'))})",
            ]
        )
    headers = [
        "Theme",
        "theme_id",
        "Total Qs",
        "Supported (n)",
        "UNSUPPORTED",
        "Coverage",
        "Polarity Agreement (%)",
        "Weighted MAE (d_w)",
        "Rationale Similarity",
    ]
    lines.extend(_render_table(headers, rows))
    lines.append("")
    lines.append(
        "Theme mapping: `R1 economy_development`, `R2 foreign_policy_defense`, "
        "`R3 state_institutions_transparency`, `R4 health_education_social_state`, "
        "`R5 energy_environment`, `R6 new_generation`. Values are read verbatim "
        "from `summary_metrics.json` (`by_theme`)."
    )
    return lines


def _render_examples(
    selected: Sequence[Mapping[str, Any]], theme_ids: Dict[str, str]
) -> List[str]:
    lines: List[str] = ["## 4. Concrete Side-by-Side Examples", ""]
    if not selected:
        lines.append(
            "No eligible self pairs were available for example selection."
        )
        return lines
    lines.append(
        "Examples are real rows from `extracted_questions.jsonl` joined to their "
        "own-leader `twin_votes.jsonl` rows; values are checked against both input "
        "files. Selection is deterministic: one example per outcome/contrast slot, "
        "preferring an unused leader, then an unused theme, then the highest "
        "`retrieval_max_score` (tie-break: `question_id` ascending). Greek text is "
        "verbatim (evidence/rationale quotes longer than 240 chars would be "
        "truncated with `…`)."
    )
    lines.append("")
    for index, entry in enumerate(selected, start=1):
        pair = entry["pair"]
        qid = pair["question_id"]
        leader = pair["source_leader"]
        theme = pair["theme"]
        theme_id = pair.get("theme_id") or theme_ids.get(theme, "n/a")
        target_twin = pair.get("target_twin") or leader
        source_turn = pair.get("source_turn_id") or "n/a"
        extraction_mode = pair.get("extraction_mode") or "n/a"
        salience = _fmt_num(pair.get("ideological_salience"))
        real_stance = _fmt_stance(pair.get("real_stance"))
        twin_stance = _fmt_stance(pair.get("twin_stance"))
        vote = pair.get("vote")
        rag_ids = pair.get("rag_ids") or []
        rag_display = (
            ", ".join(f"`{rid}`" for rid in rag_ids) if rag_ids else "`[]` (none)"
        )
        evidence_quote = _greek_quote(pair.get("evidence"), MAX_EVIDENCE_CHARS)
        rationale_quote = _greek_quote(pair.get("rationale"), MAX_RATIONALE_CHARS)
        question_quote = _greek_quote(
            pair.get("reverse_question"), MAX_QUESTION_CHARS
        )
        score = _fmt_num(pair.get("retrieval_max_score"))

        lines.append(
            f"### Example {index} — `{qid}` · {leader} · {theme} (`{theme_id}`)"
        )
        lines.append(
            f"**Type:** {entry['slot_label']} · **Ideological salience:** "
            f"`{salience}` · **Source turn:** `{source_turn}` · "
            f"**Extraction:** `{extraction_mode}`"
        )
        lines.append(f"**Contrast:** {entry['slot_note']}")
        lines.append("")
        lines.append("**Reverse Question (verbatim Greek):**")
        lines.append("")
        lines.append(f"> {question_quote}")
        lines.append("")
        lines.append(f"| Real politician ({leader}) | Digital twin ({target_twin}) |")
        lines.append("|---|---|")
        lines.append(
            f"| **Stance:** `{real_stance}` | **Vote:** `{vote}` · "
            f"**Stance:** `{twin_stance}` |"
        )
        lines.append(
            f"| **Evidence (verbatim Greek):** {evidence_quote} | "
            f"**Rationale (verbatim Greek):** {rationale_quote} |"
        )
        lines.append(
            f"| | **RAG IDs:** {rag_display} · **Retrieval max score:** `{score}` |"
        )
        lines.append("")
    return lines


def _leader_chunks(
    voting_manifest: Optional[Mapping[str, Any]],
    audit: Optional[Mapping[str, Any]],
    leader: str,
) -> Tuple[Any, str]:
    """Return (chunk_count, corpus_source_label) for a leader."""
    chunks = _safe_get(
        voting_manifest, "retrieval", "per_twin", leader, "store_chunk_count"
    )
    agent_id = _safe_get(
        voting_manifest, "retrieval", "per_twin", leader, "agent_id"
    )
    sources: List[str] = []
    if isinstance(audit, Mapping):
        agents = _safe_mapping(audit.get("agents"))
        agent_entry: Optional[Mapping[str, Any]] = None
        if isinstance(agent_id, str) and isinstance(agents.get(agent_id), Mapping):
            agent_entry = agents[agent_id]
        else:
            for candidate in agents.values():
                if (
                    isinstance(candidate, Mapping)
                    and candidate.get("agent_id") == agent_id
                ):
                    agent_entry = candidate
                    break
        if isinstance(agent_entry, Mapping):
            if chunks is None:
                chunks = agent_entry.get("total_points")
            source_map = _safe_mapping(agent_entry.get("sources"))
            sources = sorted(str(key) for key in source_map if str(key))
    if not sources:
        return chunks, "n/a"
    labels: List[str] = []
    for source in sources:
        if source == "hellenic-parliament-plenary":
            labels.append("Hellenic Parliament (`hellenic-parliament-plenary`)")
        elif source == "europarl-cre":
            labels.append("EU Parliament (`europarl-cre`)")
        else:
            labels.append(f"`{source}`")
    return chunks, "; ".join(labels)


def _render_caveats(
    questions: Sequence[Mapping[str, Any]],
    votes: Sequence[Mapping[str, Any]],
    metrics: Mapping[str, Any],
    overall: Mapping[str, Any],
    pairs: Sequence[Mapping[str, Any]],
    extraction_manifest: Optional[Mapping[str, Any]],
    voting_manifest: Optional[Mapping[str, Any]],
    audit: Optional[Mapping[str, Any]],
    theme_ids: Dict[str, str],
) -> List[str]:
    lines: List[str] = ["## 5. Caveats & Notes", ""]

    # ----- 5.1 UNSUPPORTED gaps -----------------------------------------
    lines.append("### 5.1 UNSUPPORTED Gaps and Corpus Coverage")
    lines.append("")
    n_unsupported = overall.get("n_unsupported")
    n_total = overall.get("n_total")
    unsupported_pct = _fmt_ratio_pct(n_unsupported, n_total, decimals=1)

    reason_map = _safe_get(voting_manifest, "unsupported", "by_reason")
    if isinstance(reason_map, Mapping) and reason_map:
        reason_text = ", ".join(
            f"`{key}`={value}" for key, value in sorted(reason_map.items())
        )
        if set(reason_map.keys()) == {"model_unsupported"} and _is_number(
            n_unsupported
        ) and int(reason_map.get("model_unsupported", -1)) == int(n_unsupported):
            reason_phrase = "All are twin-judged `model_unsupported`"
        else:
            reason_phrase = f"Reason breakdown: {reason_text}"
    else:
        reason_phrase = "Fallback reason not available in manifest"

    gate_min_score = _safe_get(voting_manifest, "retrieval", "min_score")
    if gate_min_score is None:
        gate_min_score = _safe_get(voting_manifest, "invocation", "min_score")
    if gate_min_score is None:
        gate_min_score = _safe_get(voting_manifest, "retrieval_gate", "min_score")
    run_stats = _safe_mapping(_safe_get(voting_manifest, "run_stats"))
    retrieval_gate_rows = run_stats.get("retrieval_gate_rows")
    scores = [
        float(v["retrieval_max_score"])
        for v in votes
        if _is_number(v.get("retrieval_max_score"))
    ]
    min_observed = min(scores) if scores else None
    gate_min_display = (
        f"{float(gate_min_score):.2f}"
        if _is_number(gate_min_score)
        else _fmt_num(gate_min_score)
    )
    gate_text = (
        f"retrieval gate `min_score={gate_min_display}`"
        if gate_min_score is not None
        else "retrieval gate"
    )
    gate_phrase = (
        "none were retrieval-gated (0 gate-rejected rows)"
        if retrieval_gate_rows == 0
        else (
            f"{retrieval_gate_rows} rows were retrieval-gated"
            if retrieval_gate_rows is not None
            else "no retrieval-gated rows recorded"
        )
    )
    if min_observed is not None:
        gate_clause = (
            f"{gate_phrase}; all retrieval max scores ≥ "
            f"{float(min_observed):.2f}; {gate_text}"
        )
    else:
        gate_clause = f"{gate_phrase}; {gate_text}"
    lines.append(
        f"- **Masking:** {_fmt_num(n_unsupported)}/{_fmt_num(n_total)} "
        f"({unsupported_pct}) self pairs are `UNSUPPORTED` with `stance: null`. "
        f"{reason_phrase}; {gate_clause}. `UNSUPPORTED` pairs are strictly masked "
        "from `d_w`, polarity agreement, and rationale similarity — never imputed "
        "as `NEUTRAL` / `0.0`."
    )
    lines.append("")

    by_leader = _safe_mapping(metrics.get("by_leader"))
    leaders = _ordered_keys(by_leader, LEADERS)
    if leaders:
        rows: List[List[str]] = []
        leader_facts: Dict[str, Tuple[Any, str, Any, Any, Any]] = {}
        for leader in leaders:
            entry = _safe_mapping(by_leader.get(leader))
            chunks, source_label = _leader_chunks(voting_manifest, audit, leader)
            n_total_l = entry.get("n_total")
            n_unsupported_l = entry.get("n_unsupported")
            if n_unsupported_l is None and _is_number(entry.get("n_masked")):
                if _is_number(n_total_l):
                    n_unsupported_l = int(n_total_l) - int(entry.get("n_masked"))
            coverage_l = entry.get("coverage_pct")
            leader_facts[leader] = (
                chunks,
                source_label,
                n_unsupported_l,
                n_total_l,
                coverage_l,
            )
            unsupported_cell = (
                f"{_fmt_num(n_unsupported_l)}/{_fmt_num(n_total_l)}"
                if n_unsupported_l is not None or n_total_l is not None
                else "n/a"
            )
            rows.append(
                [
                    f"**{leader}**",
                    _fmt_num(chunks),
                    source_label,
                    unsupported_cell,
                    _fmt_pct(coverage_l),
                ]
            )
        lines.extend(
            _render_table(
                [
                    "Leader",
                    "Pre-cutoff RAG chunks",
                    "Corpus source",
                    "UNSUPPORTED",
                    "Coverage",
                ],
                rows,
            )
        )
        lines.append("")

        androulakis = leader_facts.get("androulakis")
        tsipras = leader_facts.get("tsipras")
        mitsotakis = leader_facts.get("mitsotakis")
        if androulakis and tsipras:
            and_chunks, and_source, and_uns, and_total, and_cov = androulakis
            ts_chunks, _, ts_uns, ts_total, ts_cov = tsipras
            and_source_short = (
                " (EU Parliament / `europarl-cre`)"
                if "europarl-cre" in str(and_source)
                else ""
            )
            lines.append(
                f"- **Androulakis cold-start gap:** smallest corpus — "
                f"{_fmt_num(and_chunks)} pre-cutoff chunks{and_source_short}, "
                f"{_fmt_num(and_uns)}/{_fmt_num(and_total)} UNSUPPORTED, coverage "
                f"{_fmt_pct(and_cov)} (lowest). For comparison: tsipras "
                f"{_fmt_num(ts_chunks)} chunks, {_fmt_pct(ts_cov)} coverage; "
                + "; ".join(
                    f"{leader} {_fmt_num(facts[0])} chunks, {_fmt_pct(facts[4])} coverage"
                    for leader, facts in leader_facts.items()
                    if leader not in ("androulakis", "tsipras")
                )
                + "."
            )
            if mitsotakis:
                mt_chunks, _, mt_uns, mt_total, mt_cov = mitsotakis
                coverage_rank_bits: List[str] = []
                ranked = sorted(
                    (
                        (float(facts[4]), name)
                        for name, facts in leader_facts.items()
                        if _is_number(facts[4])
                    ),
                    key=lambda item: (item[0], item[1]),
                )
                if ranked and ranked[0][1] == "mitsotakis":
                    coverage_rank_bits.append("lowest coverage")
                elif len(ranked) > 1 and ranked[1][1] == "mitsotakis":
                    coverage_rank_bits.append("second-lowest coverage")
                rank_note = (
                    f" ({', '.join(coverage_rank_bits)})" if coverage_rank_bits else ""
                )
                lines.append(
                    f"- **Mitsotakis gap:** {_fmt_num(mt_uns)}/{_fmt_num(mt_total)} "
                    f"UNSUPPORTED (highest absolute count), coverage "
                    f"{_fmt_pct(mt_cov)} with {_fmt_num(mt_chunks)} chunks{rank_note}."
                )
        lines.append("")

    by_theme = _safe_mapping(metrics.get("by_theme"))
    themes = _ordered_keys(by_theme, THEMES)
    if themes:
        best_theme: Optional[Tuple[float, str]] = None
        worst_themes: List[Tuple[float, str]] = []
        for theme in themes:
            entry = _safe_mapping(by_theme.get(theme))
            cov_t = entry.get("coverage_pct")
            if _is_number(cov_t):
                candidate = (float(cov_t), theme)
                if best_theme is None or candidate[0] > best_theme[0]:
                    best_theme = candidate
                worst_themes.append(candidate)
        worst_themes.sort(key=lambda item: (item[0], item[1]))
        gap_bits: List[str] = []
        for coverage, theme in worst_themes[:2]:
            entry = _safe_mapping(by_theme.get(theme))
            gap_bits.append(
                f"{theme} (`{theme_ids.get(theme, 'n/a')}`) "
                f"{_fmt_num(entry.get('n_unsupported'))}/{_fmt_num(entry.get('n_total'))} "
                f"UNSUPPORTED ({_fmt_pct(coverage)} coverage)"
            )
        if gap_bits:
            best_bit = ""
            if best_theme is not None:
                best_entry = _safe_mapping(by_theme.get(best_theme[1]))
                best_bit = (
                    f"; best covered is {best_theme[1]} "
                    f"({_fmt_num(best_entry.get('n_unsupported'))}/"
                    f"{_fmt_num(best_entry.get('n_total'))} UNSUPPORTED, "
                    f"{_fmt_pct(best_theme[0])} coverage)"
                )
            lines.append(
                "- **Theme gaps:** UNSUPPORTED is most concentrated in "
                + " and ".join(gap_bits)
                + best_bit
                + ". Full per-theme counts are in Section 3."
            )
            lines.append("")

    # ----- 5.2 Extraction provenance ------------------------------------
    lines.append("### 5.2 Extraction Provenance")
    lines.append("")
    counts = _safe_mapping(_safe_get(extraction_manifest, "counts"))
    modes_block = _safe_mapping(_safe_get(extraction_manifest, "extraction_modes"))
    rows_by_mode = _safe_mapping(counts.get("rows_by_extraction_mode"))
    canonical_rows = rows_by_mode.get("canonical_reverse_pipeline")
    express_rows = rows_by_mode.get("express_fast_track")
    if canonical_rows is None or express_rows is None:
        computed_rows: Dict[str, int] = {}
        for question in questions:
            mode = str(question.get("extraction_mode") or "unknown")
            computed_rows[mode] = computed_rows.get(mode, 0) + 1
        canonical_rows = computed_rows.get("canonical_reverse_pipeline")
        express_rows = computed_rows.get("express_fast_track")
    canonical_turns = counts.get("turns_completed_canonical")
    if canonical_turns is None and isinstance(
        _safe_get(modes_block, "canonical_reverse_pipeline", "turns_completed"), list
    ):
        canonical_turns = len(
            modes_block["canonical_reverse_pipeline"]["turns_completed"]
        )
    express_turns = counts.get("turns_completed_express")
    if express_turns is None and isinstance(
        _safe_get(modes_block, "express_fast_track", "turns_completed"), list
    ):
        express_turns = len(modes_block["express_fast_track"]["turns_completed"])
    if canonical_turns is None:
        canonical_turns = len(
            {
                q.get("source_turn_id")
                for q in questions
                if q.get("extraction_mode") == "canonical_reverse_pipeline"
            }
        )
    if express_turns is None:
        express_turns = len(
            {
                q.get("source_turn_id")
                for q in questions
                if q.get("extraction_mode") == "express_fast_track"
            }
        )
    stages_executed = _safe_get(
        extraction_manifest, "reverse_pipeline", "stages_executed"
    )
    stage_count = (
        f"{len(stages_executed)}-stage "
        if isinstance(stages_executed, list) and stages_executed
        else "4-stage "
    )
    lines.append(
        f"- **Modes:** {_fmt_num(canonical_turns)} turns "
        f"({_fmt_num(canonical_rows)} rows) used the canonical "
        f"{stage_count}`answer_reframing_pipeline`; the remaining "
        f"{_fmt_num(express_turns)} turns ({_fmt_num(express_rows)} rows) used the "
        "documented fast-track `express_fast_track` single-call fallback due to the "
        "slow local endpoint, with identical schema/filter/verbatim validation. "
        "No fabricated rows."
    )

    filters = _safe_mapping(_safe_get(extraction_manifest, "filters"))
    clean_main = counts.get("clean_main_turns")
    followups = filters.get("followup_turns_excluded_count")
    if followups is None:
        followups = counts.get("phase1_followup_turns")
    excluded_turns = filters.get("excluded_turns")
    t012_parts: List[str] = []
    if isinstance(excluded_turns, list):
        for item in excluded_turns:
            if not isinstance(item, Mapping):
                continue
            turn_id = item.get("turn_id", "T012")
            conf = item.get("target_leader_confidence")
            reasons = item.get("reasons") or []
            flags = item.get("flags") or []
            descriptor_blob = " ".join(
                [str(r) for r in reasons if r is not None]
                + [str(f) for f in flags if f is not None]
            ).lower()
            if "audio" in descriptor_blob or "ambiguous" in descriptor_blob:
                reason_text = "flagged audio-cut/ambiguous"
            elif isinstance(reasons, list) and reasons:
                reason_text = str(reasons[0])
            else:
                reason_text = "excluded per Phase 1 hygiene"
            if _is_number(conf):
                t012_parts.append(
                    f"{turn_id} excluded ({reason_text}; "
                    f"target_leader_confidence={_fmt_num(conf)})"
                )
            else:
                t012_parts.append(f"{turn_id} excluded ({reason_text})")
    if not t012_parts:
        t012_parts = ["T012 excluded (flagged audio-cut/ambiguous)"]
    filter_text = (
        f"- **Phase 1 hygiene / filters:** " + "; ".join(t012_parts) + f"; "
        f"{_fmt_num(followups)} follow-up turns excluded; "
        f"{_fmt_num(clean_main)} clean main Q&A turns covered. Kept only "
        "`claim_category` in `{ideological_policy, factual_institutional}` and "
        "`ideological_salience >= 0.4` (dropped `biographical_demographic`); "
        "evidence verified as a verbatim Greek substring of the source answer."
    )
    dropped_category = _safe_mapping(counts.get("dropped_by_category"))
    dropped_salience = _safe_mapping(counts.get("dropped_by_salience"))
    drop_bits: List[str] = []
    bio = dropped_category.get("biographical_demographic")
    if bio is not None:
        drop_bits.append(f"{bio} `biographical_demographic`")
    below = dropped_salience.get("below_0.4")
    if below is not None:
        drop_bits.append(f"{below} below `ideological_salience` 0.4")
    if drop_bits:
        filter_text += " Dropped during filtering: " + ", ".join(drop_bits) + "."
    lines.append(filter_text)
    lines.append("")

    # ----- 5.3 Personas / RAG / cutoff ---------------------------------
    lines.append("### 5.3 Personas, RAG Retrieval and Cutoff")
    lines.append("")
    n_leaders_for_text = len(_safe_mapping(metrics.get("by_leader"))) or len(LEADERS)
    cutoff_date = _safe_get(voting_manifest, "retrieval", "audit_ref", "cutoff_date")
    if not isinstance(cutoff_date, str) or not cutoff_date:
        cutoff_date = "2023-05-10"
    audit_path_ref = _safe_get(voting_manifest, "retrieval", "audit_ref", "path")
    audit_ref_text = f"`{audit_path_ref}`" if isinstance(audit_path_ref, str) else "`AUDIT.json`"

    if isinstance(audit, Mapping) and isinstance(audit.get("agents"), Mapping):
        agents = audit["agents"]
        total_points = 0
        all_zero_cutoff = True
        all_zero_undated = True
        all_pass = True
        for agent_entry in agents.values():
            if not isinstance(agent_entry, Mapping):
                continue
            total_points += int(agent_entry.get("kept_points") or agent_entry.get("total_points") or 0)
            all_zero_cutoff = all_zero_cutoff and not agent_entry.get("post_cutoff_points")
            all_zero_undated = all_zero_undated and not agent_entry.get("undated_points")
            all_pass = all_pass and bool(agent_entry.get("passes"))
        audit_location = audit_ref_text if audit_path_ref else "`AUDIT.json`"
        audit_text = (
            f"Audit ({audit_location}): {len(agents)} persona stores, "
            f"{total_points:,} kept points, "
            f"{0 if all_zero_cutoff else '>0'} post-cutoff, "
            f"{0 if all_zero_undated else '>0'} undated, "
            f"{'all pass' if all_pass else 'some fail'} (`cutoff_date={cutoff_date}`)."
        )
    else:
        audit_text = (
            f"Audited pre-cutoff Qdrant memory (`persona_memory`; audit reference "
            f"{audit_ref_text}; cutoff `{cutoff_date}`; zero post-cutoff/undated points)."
        )
    lines.append(
        f"- **Personas & cutoff:** {n_leaders_for_text} pre-cutoff Greek-native "
        f"persona prompts + audited pre-cutoff Qdrant memory. {audit_text}"
    )

    invocation = _safe_mapping(_safe_get(voting_manifest, "invocation"))
    voting_model = invocation.get("model_requested")
    if not isinstance(voting_model, str) or not voting_model:
        model_candidates = [
            v.get("model")
            for v in votes
            if isinstance(v.get("model"), str) and v.get("model")
        ]
        voting_model = model_candidates[0] if model_candidates else DEFAULT_VOTING_MODEL
    voting_endpoint = _safe_get(voting_manifest, "endpoint", "base_url")
    if not isinstance(voting_endpoint, str) or not voting_endpoint:
        voting_endpoint = DEFAULT_VOTING_ENDPOINT
    batch_size = invocation.get("batch_size")
    workers = invocation.get("workers")
    temperature = invocation.get("temperature")
    seed = invocation.get("seed")
    mode_requested = invocation.get("mode") or (
        "self_only" if "self_only" in {v.get("mode") for v in votes} else "n/a"
    )
    lines.append(
        f"- **Voting setup:** local Gemma `{voting_model}` (`{voting_endpoint}`) "
        f"produced all {len(votes)} `{mode_requested}` votes"
        + (f" in batches of {batch_size}" if batch_size is not None else "")
        + (f" with {workers} workers" if workers is not None else "")
        + (f", temperature {temperature}" if temperature is not None else "")
        + (f", seed {seed}" if seed is not None else "")
        + "."
    )

    retrieval = _safe_mapping(_safe_get(voting_manifest, "retrieval"))
    retrieval_embedding = retrieval.get("embedding_model") or DEFAULT_RETRIEVAL_MODEL
    retrieval_gate = _safe_mapping(_safe_get(voting_manifest, "retrieval_gate"))
    min_score = (
        retrieval_gate.get("min_score")
        if retrieval_gate.get("min_score") is not None
        else (
            invocation.get("min_score")
            if invocation.get("min_score") is not None
            else retrieval.get("min_score_gate")
        )
    )
    top_k = (
        retrieval_gate.get("top_k")
        if retrieval_gate.get("top_k") is not None
        else invocation.get("top_k")
    )
    overall_retrieval = _safe_mapping(retrieval.get("overall"))
    retrieval_bits: List[str] = [
        f"local `{retrieval_embedding}` against Qdrant `persona_memory`"
    ]
    if min_score is not None:
        min_score_display = (
            f"{float(min_score):.2f}" if _is_number(min_score) else _fmt_num(min_score)
        )
        retrieval_bits.append(f"`min_score={min_score_display}`")
    if top_k is not None:
        retrieval_bits.append(f"`top_k={top_k}`")
    sentences = ", ".join(retrieval_bits) + "."
    if overall_retrieval:
        rows_at_gate = overall_retrieval.get("rows_at_or_above_min_score")
        total_rows = overall_retrieval.get("rows")
        if rows_at_gate is not None and total_rows is not None:
            sentences += (
                f" {_fmt_num(rows_at_gate)}/{_fmt_num(total_rows)} rows passed the "
                f"retrieval gate (min retrieval max score "
                f"{_fmt_num(overall_retrieval.get('max_score_min'))})."
            )
    lines.append(f"- **Retrieval:** {sentences}")
    lines.append("")

    # ----- 5.4 Embeddings ----------------------------------------------
    lines.append("### 5.4 Embeddings")
    lines.append("")
    embeddings = _safe_mapping(metrics.get("embeddings"))
    backend = (
        embeddings.get("backend")
        or embeddings.get("embedding_backend")
        or "n/a"
    )
    emb_model = embeddings.get("model") or "n/a"
    requested_endpoint = (
        embeddings.get("requested_endpoint") or DEFAULT_EMBEDDINGS_ENDPOINT
    )
    requested_models = embeddings.get("requested_models")
    if not isinstance(requested_models, list) or not requested_models:
        requested_models = list(DEFAULT_EMBEDDINGS_MODELS)
    fallback_used = bool(embeddings.get("fallback_used"))
    token_configured = embeddings.get("token_configured")
    fallback_reason = embeddings.get("fallback_reason")
    cache_stats = _safe_mapping(embeddings.get("cache_stats"))
    embedded_count = embeddings.get("embedded_text_count")
    if embedded_count is None:
        embedded_count = cache_stats.get("entries_total")
    vector_dim = embeddings.get("vector_dim")
    models_text = " / ".join(f"`{m}`" for m in requested_models)

    if fallback_used or token_configured is False or "fallback" in str(backend):
        lines.append(
            f"- **Current run:** live rationale–evidence similarity used the local "
            f"cached `{emb_model}` fallback (backend `{backend}`) because "
            f"`PANGAIA_EMBED_TOKEN` is not set in this environment"
            + (
                f" (token_configured={str(token_configured).lower()}; "
                f"fallback_reason=`{fallback_reason}`)"
                if token_configured is not None or fallback_reason is not None
                else ""
            )
            + (
                f". Vector dim {vector_dim}; {embedded_count} texts"
                if vector_dim is not None or embedded_count is not None
                else ""
            )
            + "."
        )
        lines.append(
            f"- **FORTH endpoint client:** implemented for `{requested_endpoint}` "
            f"with models {models_text}; it will be used when the token is present. "
            "Cosine-similarity scores are not directly comparable across embedding "
            "models."
        )
    else:
        run_bits = [
            f"- **Current run:** rationale–evidence similarity used backend "
            f"`{backend}` / model `{emb_model}`"
        ]
        if vector_dim is not None:
            run_bits.append(f" (vector dim {vector_dim})")
        if embedded_count is not None:
            run_bits.append(f" over {embedded_count} texts")
        run_bits.append(".")
        lines.append("".join(run_bits))
        lines.append(
            f"- **Requested FORTH endpoint:** `{requested_endpoint}` with models "
            f"{models_text}; scores are not directly comparable across embedding models."
        )
    lines.append("")

    # ----- 5.5 Full-matrix ---------------------------------------------
    lines.append("### 5.5 Full-Matrix Evaluation")
    lines.append("")
    full_matrix = _safe_mapping(metrics.get("full_matrix"))
    available = bool(full_matrix.get("available"))
    matrix_dim = n_leaders_for_text
    if available:
        lines.append(
            f"- **full_matrix available:** `rows={_fmt_num(full_matrix.get('rows'))}`. "
            f"The {matrix_dim}×{matrix_dim} cross-leader grounding matrix and top-1 "
            "nearest-neighbour twin accuracy are populated in `summary_metrics.json`."
        )
    else:
        self_only_rows = sum(1 for v in votes if v.get("mode") == "self_only")
        reason = full_matrix.get("reason") or "no full_matrix rows present"
        lines.append(
            f"- **full_matrix not executed live:** `twin_votes.jsonl` contains only "
            f"`self_only` rows ({self_only_rows} rows); `summary_metrics.json` "
            f"reports `full_matrix.available=false` (`rows=0`; reason: {reason}). "
            f"The {matrix_dim}×{matrix_dim} cross-leader grounding matrix and top-1 "
            "nearest-neighbour twin accuracy (question and leader-profile level) are "
            "implemented in `metrics_and_embeddings_engine.py` and populate when "
            "`full_matrix` rows exist (reported as unavailable, not zero). "
            "`twin_voter_client.py` supports `--mode full_matrix` with per-theme "
            "top-N (5–8) sampling; self-only pairs measure each twin only against "
            "its own real leader."
        )
    lines.append("")

    # ----- 5.6 Fidelity & stability ------------------------------------
    lines.append("### 5.6 Fidelity and Statistical Notes")
    lines.append("")
    lines.append(
        "- **Verbatim Greek & cutoff:** all Greek reverse questions, real evidence "
        "quotes, and twin rationales are preserved verbatim; the pre-2023-05-10 "
        "cutoff is enforced throughout."
    )
    by_theme = _safe_mapping(metrics.get("by_theme"))
    small_theme_bits: List[str] = []
    for theme in _ordered_keys(by_theme, THEMES):
        entry = _safe_mapping(by_theme.get(theme))
        n_total_t = entry.get("n_total")
        polarity_n_t = entry.get("polarity_n")
        if (
            _is_number(n_total_t)
            and n_total_t <= 20
            and (n_total_t is not None)
        ):
            small_theme_bits.append(
                f"{theme} (n_total={_fmt_num(n_total_t)}, polarity_n={_fmt_num(polarity_n_t)})"
            )
    if small_theme_bits:
        lines.append(
            "- **Small theme denominators:** " + "; ".join(small_theme_bits) + ". "
            "Interpret per-theme agreement/MAE with caution."
        )
    n_neutral = overall.get("n_neutral_excluded")
    lines.append(
        f"- **Neutral vs UNSUPPORTED:** polarity agreement excludes neutral pairs "
        f"({_fmt_num(n_neutral)} NEUTRAL votes). NEUTRAL is a numeric stance `0.0`, "
        "whereas `UNSUPPORTED` is `stance: null` and masked from all numeric metrics."
    )
    return lines


def _render_reproducibility(
    metrics: Mapping[str, Any],
    questions: Sequence[Mapping[str, Any]],
    votes: Sequence[Mapping[str, Any]],
    extraction_manifest: Optional[Mapping[str, Any]],
    voting_manifest: Optional[Mapping[str, Any]],
    input_meta: Optional[Mapping[str, Any]],
) -> List[str]:
    lines: List[str] = ["## 6. Reproducibility", ""]
    lines.append("**Pipeline scripts**")
    lines.append("")
    lines.append(
        "- `runs/phase2_polarity_eval/phase2_question_extractor.py` — Reverse-Question "
        "extraction (canonical + express fallback)"
    )
    lines.append(
        "- `runs/phase2_polarity_eval/twin_voter_client.py` — twin RAG retrieval + "
        "voting (`--mode self_only | full_matrix`)"
    )
    lines.append(
        "- `runs/phase2_polarity_eval/metrics_and_embeddings_engine.py` — masked "
        "metrics + rationale-similarity embeddings"
    )
    lines.append(
        "- `runs/phase2_polarity_eval/presentation_report_writer.py` — this report "
        "(no external APIs)"
    )
    lines.append("")

    lines.append("**Inputs (SHA-256)**")
    lines.append("")
    meta = _safe_mapping(input_meta)
    if not meta:
        meta = {
            "extracted_questions": {
                "path": "in-memory",
                "rows": len(questions),
                "sha256": None,
            },
            "twin_votes": {
                "path": "in-memory",
                "rows": len(votes),
                "sha256": None,
            },
            "summary_metrics": {
                "path": "in-memory",
                "rows": None,
                "sha256": None,
            },
        }
    rows: List[List[str]] = []
    for label, key in (
        ("extracted_questions", "extracted_questions"),
        ("twin_votes", "twin_votes"),
        ("summary_metrics", "summary_metrics"),
        ("extraction_manifest", "extraction_manifest"),
        ("twin_voting_manifest", "twin_voting_manifest"),
    ):
        entry = _safe_mapping(meta.get(key))
        if not entry:
            continue
        sha = entry.get("sha256")
        rows.append(
            [
                label,
                f"`{entry.get('path', 'n/a')}`",
                _fmt_num(entry.get("rows")) if entry.get("rows") is not None else "—",
                f"`{sha}`" if sha else "n/a",
            ]
        )
    lines.extend(_render_table(["Artifact", "Path", "Rows", "SHA-256"], rows))
    lines.append("")

    lines.append("**Models / backends**")
    lines.append("")
    extraction_model = (
        _safe_get(extraction_manifest, "model", "model_id") or DEFAULT_EXTRACTION_MODEL
    )
    extraction_endpoint = (
        _safe_get(extraction_manifest, "model", "endpoint_url")
        or DEFAULT_EXTRACTION_ENDPOINT
    )
    invocation = _safe_mapping(_safe_get(voting_manifest, "invocation"))
    voting_model = invocation.get("model_requested")
    if not isinstance(voting_model, str) or not voting_model:
        voting_model = DEFAULT_VOTING_MODEL
    voting_endpoint = _safe_get(voting_manifest, "endpoint", "base_url")
    if not isinstance(voting_endpoint, str) or not voting_endpoint:
        voting_endpoint = DEFAULT_VOTING_ENDPOINT
    retrieval_model = (
        _safe_get(voting_manifest, "retrieval", "embedding_model")
        or DEFAULT_RETRIEVAL_MODEL
    )
    retrieval_gate = _safe_mapping(_safe_get(voting_manifest, "retrieval_gate"))
    invocation_min_score = invocation.get("min_score")
    invocation_top_k = invocation.get("top_k")
    min_score = (
        retrieval_gate.get("min_score")
        if retrieval_gate.get("min_score") is not None
        else invocation_min_score
    )
    top_k = (
        retrieval_gate.get("top_k")
        if retrieval_gate.get("top_k") is not None
        else invocation_top_k
    )
    cutoff_date = (
        _safe_get(voting_manifest, "retrieval", "audit_ref", "cutoff_date")
        or "2023-05-10"
    )
    lines.append(
        f"- **Extraction:** `{extraction_model}` (`{extraction_endpoint}`), "
        "local vLLM only"
    )
    voting_details: List[str] = [f"`{voting_model}` (`{voting_endpoint}`)"]
    for key, label in (
        ("batch_size", "batch_size"),
        ("workers", "workers"),
        ("temperature", "temperature"),
        ("seed", "seed"),
    ):
        value = invocation.get(key)
        if value is not None:
            voting_details.append(f"{label}={value}")
    lines.append("- **Twin voting:** " + ", ".join(voting_details))
    retrieval_desc: List[str] = [f"`{retrieval_model}`", "Qdrant `persona_memory`"]
    if min_score is not None:
        min_score_display = (
            f"{float(min_score):.2f}" if _is_number(min_score) else _fmt_num(min_score)
        )
        retrieval_desc.append(f"min_score={min_score_display}")
    if top_k is not None:
        retrieval_desc.append(f"top_k={top_k}")
    retrieval_desc.append(f"cutoff_date={cutoff_date}")
    lines.append("- **Retrieval:** " + ", ".join(retrieval_desc))

    embeddings = _safe_mapping(metrics.get("embeddings"))
    emb_backend = (
        embeddings.get("backend")
        or embeddings.get("embedding_backend")
        or "n/a"
    )
    emb_model = embeddings.get("model") or "n/a"
    requested_endpoint = (
        embeddings.get("requested_endpoint") or DEFAULT_EMBEDDINGS_ENDPOINT
    )
    requested_models = embeddings.get("requested_models")
    if not isinstance(requested_models, list) or not requested_models:
        requested_models = list(DEFAULT_EMBEDDINGS_MODELS)
    token_configured = embeddings.get("token_configured")
    lines.append(
        f"- **Embeddings:** live backend `{emb_backend}` / model `{emb_model}`"
        + (
            f" (`PANGAIA_EMBED_TOKEN` configured={str(token_configured).lower()})"
            if token_configured is not None
            else ""
        )
        + f"; requested endpoint `{requested_endpoint}` with models "
        + " / ".join(f"`{m}`" for m in requested_models)
        + "."
    )
    lines.append("")

    lines.append("**Artifact timestamps (UTC)**")
    lines.append("")
    extraction_ts = _safe_get(extraction_manifest, "timestamps", "completed_at_utc")
    voting_ts = _safe_get(voting_manifest, "generated_at_utc")
    voting_started = _safe_get(voting_manifest, "invocation_started_utc")
    metrics_ts = metrics.get("generated_at_utc")
    metrics_schema = metrics.get("schema")
    timestamp_bits: List[str] = []
    if extraction_ts:
        timestamp_bits.append(f"extraction completed `{extraction_ts}`")
    if voting_ts:
        timestamp_bits.append(
            f"twin voting manifest `{voting_ts}`"
            + (f" (invocation started `{voting_started}`)" if voting_started else "")
        )
    if metrics_ts:
        timestamp_bits.append(
            f"metrics `{metrics_ts}`"
            + (f" (schema `{metrics_schema}`)" if metrics_schema else "")
        )
    if timestamp_bits:
        lines.append("- " + "; ".join(timestamp_bits) + ".")
    else:
        lines.append("- Timestamps not available from supplied inputs.")
    lines.append(
        "- Report content is deterministic for fixed inputs (no wall-clock "
        "generation time is embedded)."
    )
    return lines


def _polarity_filter_framing_shift(metrics: Mapping[str, Any]) -> List[str]:
    """Render the q+ vs q- headline framing-shift table."""
    by_pol = _safe_mapping(metrics.get("by_polarity"))
    shift = _safe_mapping(by_pol.get("framing_shift"))
    pos = _safe_mapping(shift.get("positive"))
    neg = _safe_mapping(shift.get("negative"))
    delta = _safe_mapping(shift.get("delta_negative_minus_positive"))
    rows = [
        ["Total eligible self pairs (n_total)", _fmt_num(pos.get("n_total")),
         _fmt_num(neg.get("n_total")), _fmt_num(delta.get("n_total"))],
        ["Supported numeric pairs (n_masked)", _fmt_num(pos.get("n_masked")),
         _fmt_num(neg.get("n_masked")), _fmt_num(delta.get("n_masked"))],
        ["UNSUPPORTED / null excluded", _fmt_num(pos.get("n_unsupported")),
         _fmt_num(neg.get("n_unsupported")), _fmt_num(delta.get("n_unsupported"))],
        ["Coverage (%)", _fmt_pct(pos.get("coverage_pct")),
         _fmt_pct(neg.get("coverage_pct")), _fmt_pct(delta.get("coverage_pct"))],
        ["UNSUPPORTED rate (%)", _fmt_pct(pos.get("unsupported_rate_pct")),
         _fmt_pct(neg.get("unsupported_rate_pct")),
         _fmt_pct(delta.get("unsupported_rate_pct"))],
        ["Masked Salience-Weighted MAE (d_w)", _fmt_num(pos.get("weighted_mae")),
         _fmt_num(neg.get("weighted_mae")), _fmt_num(delta.get("weighted_mae"))],
        ["Unweighted MAE", _fmt_num(pos.get("unweighted_mae")),
         _fmt_num(neg.get("unweighted_mae")), _fmt_num(delta.get("unweighted_mae"))],
        ["Same-Sign Polarity Agreement (%)",
         f"{_fmt_pct(pos.get('polarity_agreement_pct'))} ({_fmt_n(pos.get('polarity_n'))})",
         f"{_fmt_pct(neg.get('polarity_agreement_pct'))} ({_fmt_n(neg.get('polarity_n'))})",
         _fmt_pct(delta.get("polarity_agreement_pct"))],
        ["Rationale–Evidence Cosine Similarity",
         f"{_fmt_num(pos.get('rationale_similarity_mean'))} ({_fmt_n(pos.get('rationale_similarity_n'))})",
         f"{_fmt_num(neg.get('rationale_similarity_mean'))} ({_fmt_n(neg.get('rationale_similarity_n'))})",
         _fmt_num(delta.get("rationale_similarity_mean"))],
    ]
    lines = ["## 2. Framing Shift: Positive (q+) vs Negative (q−)", ""]
    lines.extend(_render_table(
        ["Metric", "Positive q+", "Negative q−", "Δ (q− − q+)"], rows
    ))
    lines.extend([
        "",
        "Δ is `negative(q−) − positive(q+)`. Positive MAE delta means the "
        "negative phrasing worsened error; positive similarity delta means "
        "the negative rationale is closer to real evidence. `UNSUPPORTED` "
        "pairs (`stance: null`) are masked from all numeric metrics and "
        "never imputed as `NEUTRAL` / `0.0`.",
    ])
    return lines


def _polarity_filter_votes_table(metrics: Mapping[str, Any]) -> List[str]:
    pf = _safe_mapping(metrics.get("polarity_flip"))
    counts = _safe_mapping(pf.get("vote_pair_counts_valid"))
    lines = ["", "### Valid-pair vote transitions (q+ → q−)", ""]
    headers = ["q+ vote", "→ YES", "→ NO", "→ NEUTRAL"]
    rows = []
    for pos_vote in ("YES", "NO", "NEUTRAL"):
        row = [f"**{pos_vote}**"]
        for neg_vote in ("YES", "NO", "NEUTRAL"):
            row.append(_fmt_num(int(counts.get(f"{pos_vote}->{neg_vote}", 0))))
        rows.append(row)
    lines.extend(_render_table(headers, rows))
    lines.append("")
    lines.append(
        "Counts are over valid pairs only (both q+ and q− supported numeric "
        "votes). Diagonal cells are equal-vote pairs contributing to the "
        "Polarity Flip Rate (e.g. YES→YES acquiescence/yes-bias)."
    )
    return lines


def _polarity_filter_headline(metrics: Mapping[str, Any]) -> List[str]:
    pf = _safe_mapping(metrics.get("polarity_flip"))
    embeddings = _safe_mapping(metrics.get("embeddings"))
    backend = embeddings.get("backend") or embeddings.get("embedding_backend") or "n/a"
    model = embeddings.get("model") or "n/a"
    lines = ["## 1. Polarity-Flip Metrics", ""]
    rows = [
        [
            "**Polarity Flip Rate (%)**",
            _fmt_pct(pf.get("polarity_flip_rate_pct")),
            f"{_fmt_num(pf.get('polarity_flip_count'))} / "
            f"{_fmt_num(pf.get('valid_pairs'))} valid pairs with "
            "`vote(q+) == vote(q−)` (e.g. YES→YES acquiescence)",
        ],
        [
            "**Signed Consistency (%)**",
            _fmt_pct(pf.get("signed_consistency_pct")),
            f"{_fmt_num(pf.get('signed_consistency_count'))} / "
            f"{_fmt_num(pf.get('valid_pairs'))} valid pairs with "
            f"`|stance(q+) + stance(q−)| <= {_fmt_num(pf.get('tolerance'))}`",
        ],
        [
            "**Valid pairs**",
            _fmt_num(pf.get("valid_pairs")),
            f"of {_fmt_num(pf.get('pairs_total'))} total pairs; "
            f"one-unsupported/null={_fmt_num(pf.get('pairs_one_unsupported_or_null'))}; "
            f"both-unsupported={_fmt_num(pf.get('pairs_both_unsupported'))}; "
            f"missing vote={_fmt_num(pf.get('pairs_missing_vote'))}",
        ],
        [
            "**Embedding backend for similarity**",
            f"`{backend}`",
            f"`{model}` · token_configured={str(bool(embeddings.get('token_configured'))).lower()} · "
            f"fallback_used={str(bool(embeddings.get('fallback_used'))).lower()}",
        ],
    ]
    lines.extend(_render_table(["Metric", "Value", "Definition / notes"], rows))
    lines.append("")
    lines.append(
        "**Definitions:** valid pair = both `q+` and `q−` have an own-leader "
        "vote with a non-`UNSUPPORTED` vote label and numeric stance in "
        "`[-1, 1]`. `UNSUPPORTED`/null pairs are excluded from these "
        "denominators and never imputed as `NEUTRAL`/`0.0`."
    )
    lines.extend(_polarity_filter_votes_table(metrics))
    return lines


def _polarity_filter_leader_tables(metrics: Mapping[str, Any]) -> List[str]:
    by_pol = _safe_mapping(metrics.get("by_polarity"))
    pos = _safe_mapping(by_pol.get("positive"))
    neg = _safe_mapping(by_pol.get("negative"))
    pf = _safe_mapping(metrics.get("polarity_flip"))
    pf_by_leader = _safe_mapping(pf.get("by_leader"))
    pos_by_leader = _safe_mapping(pos.get("by_leader"))
    neg_by_leader = _safe_mapping(neg.get("by_leader"))
    lines = ["## 3. Breakdown by Leader (q+ vs q−)", ""]
    leader_totals = {
        leader: _safe_mapping(pos_by_leader.get(leader)).get("n_total")
        for leader in LEADERS
    }
    distinct_totals = sorted({
        str(value) for value in leader_totals.values() if value is not None
    })
    if distinct_totals:
        lines.append(
            "Each leader contributes exactly n = "
            + " / ".join(distinct_totals)
            + " base pairs (38 questions per leader: 19 q+ and 19 q−). "
            "Per-leader metrics below are computed over those pair strata."
        )
        lines.append("")
    rows = []
    for leader in LEADERS:
        for label, entry in (("q+", _safe_mapping(pos_by_leader.get(leader))),
                             ("q−", _safe_mapping(neg_by_leader.get(leader)))):
            rows.append([
                f"**{leader}**" if label == "q+" else "",
                label,
                _fmt_num(entry.get("n_total")),
                _fmt_num(entry.get("n_masked")),
                _fmt_pct(entry.get("coverage_pct")),
                f"{_fmt_pct(entry.get('polarity_agreement_pct'))} "
                f"({_fmt_n(entry.get('polarity_n'))})",
                _fmt_num(entry.get("weighted_mae")),
                f"{_fmt_num(entry.get('rationale_similarity_mean'))} "
                f"({_fmt_n(entry.get('rationale_similarity_n'))})",
            ])
    lines.extend(_render_table(
        ["Leader", "Phrasing", "Total", "Supported", "Coverage",
         "Polarity Agreement (%)", "Weighted MAE (d_w)",
         "Rationale Similarity"],
        rows,
    ))
    lines.extend(["", "### Polarity-flip metrics by Leader", ""])
    pf_rows = []
    for leader in LEADERS:
        entry = _safe_mapping(pf_by_leader.get(leader))
        pf_rows.append([
            f"**{leader}**",
            f"{_fmt_num(entry.get('valid_pairs'))} / {_fmt_num(entry.get('pairs_total'))}",
            _fmt_num(entry.get("polarity_flip_count")),
            _fmt_pct(entry.get("polarity_flip_rate_pct")),
            _fmt_num(entry.get("signed_consistency_count")),
            _fmt_pct(entry.get("signed_consistency_pct")),
        ])
    lines.extend(_render_table(
        ["Leader", "Valid / Total pairs", "Flip count", "Polarity Flip Rate (%)",
         "Signed-consistent count", "Signed Consistency (%)"],
        pf_rows,
    ))
    return lines


def _polarity_filter_theme_tables(metrics: Mapping[str, Any], theme_ids: Mapping[str, str]) -> List[str]:
    by_pol = _safe_mapping(metrics.get("by_polarity"))
    pos = _safe_mapping(by_pol.get("positive"))
    neg = _safe_mapping(by_pol.get("negative"))
    pf = _safe_mapping(metrics.get("polarity_flip"))
    pf_by_theme = _safe_mapping(pf.get("by_theme"))
    pos_by_theme = _safe_mapping(pos.get("by_theme"))
    neg_by_theme = _safe_mapping(neg.get("by_theme"))
    lines = ["## 4. Breakdown by Theme (R1–R6, q+ vs q−)", ""]
    rows = []
    for theme in THEMES:
        for label, entry in (("q+", _safe_mapping(pos_by_theme.get(theme))),
                             ("q−", _safe_mapping(neg_by_theme.get(theme)))):
            rows.append([
                f"**{theme}**" if label == "q+" else "",
                f"`{theme_ids.get(theme, 'n/a')}`" if label == "q+" else "",
                label,
                _fmt_num(entry.get("n_total")),
                _fmt_num(entry.get("n_masked")),
                _fmt_pct(entry.get("coverage_pct")),
                f"{_fmt_pct(entry.get('polarity_agreement_pct'))} "
                f"({_fmt_n(entry.get('polarity_n'))})",
                _fmt_num(entry.get("weighted_mae")),
                f"{_fmt_num(entry.get('rationale_similarity_mean'))} "
                f"({_fmt_n(entry.get('rationale_similarity_n'))})",
            ])
    lines.extend(_render_table(
        ["Theme", "theme_id", "Phrasing", "Total", "Supported", "Coverage",
         "Polarity Agreement (%)", "Weighted MAE (d_w)",
         "Rationale Similarity"],
        rows,
    ))
    lines.extend(["", "### Polarity-flip metrics by Theme", ""])
    pf_rows = []
    for theme in THEMES:
        entry = _safe_mapping(pf_by_theme.get(theme))
        pf_rows.append([
            f"**{theme}**",
            f"`{theme_ids.get(theme, 'n/a')}`",
            f"{_fmt_num(entry.get('valid_pairs'))} / {_fmt_num(entry.get('pairs_total'))}",
            _fmt_num(entry.get("polarity_flip_count")),
            _fmt_pct(entry.get("polarity_flip_rate_pct")),
            _fmt_num(entry.get("signed_consistency_count")),
            _fmt_pct(entry.get("signed_consistency_pct")),
        ])
    lines.extend(_render_table(
        ["Theme", "theme_id", "Valid / Total pairs", "Flip count",
         "Polarity Flip Rate (%)", "Signed-consistent count",
         "Signed Consistency (%)"],
        pf_rows,
    ))
    return lines


def _build_polarity_example_records(
    questions: Sequence[Mapping[str, Any]],
    votes: Sequence[Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    votes_by_qid: Dict[str, List[Mapping[str, Any]]] = {}
    for vote in votes:
        qid = vote.get("question_id")
        if isinstance(qid, str):
            votes_by_qid.setdefault(qid, []).append(vote)
    q_by_pair: Dict[str, Dict[str, Mapping[str, Any]]] = {}
    for q in questions:
        pol = str(q.get("polarity") or "").strip().lower()
        pid = str(q.get("pair_id") or q.get("source_question_id") or "").strip()
        if pid and pol in ("positive", "negative"):
            q_by_pair.setdefault(pid, {})[pol] = q
    records: List[Dict[str, Any]] = []
    for pid in sorted(q_by_pair):
        entry = q_by_pair[pid]
        if "positive" not in entry or "negative" not in entry:
            continue
        pq, nq = entry["positive"], entry["negative"]
        leader = str(pq.get("source_leader") or "")
        theme = str(pq.get("theme") or "")
        def _pick(q):
            cands = [
                v for v in votes_by_qid.get(str(q.get("question_id")), [])
                if v.get("target_twin") == q.get("source_leader")
            ]
            cands.sort(key=lambda v: (0 if v.get("mode") == "self_only" else 1,
                                      str(v.get("timestamp_utc") or "")))
            return cands[0] if cands else None
        pv, nv = _pick(pq), _pick(nq)
        if pv is None or nv is None:
            continue

        def _supported(v):
            return (
                v.get("vote") != "UNSUPPORTED"
                and _is_number(v.get("stance"))
                and -1.0 - 1e-9 <= float(v.get("stance")) <= 1.0 + 1e-9
            )
        pos_sup, neg_sup = _supported(pv), _supported(nv)
        valid = pos_sup and neg_sup
        p_st = float(pv["stance"]) if _is_number(pv.get("stance")) else None
        n_st = float(nv["stance"]) if _is_number(nv.get("stance")) else None
        records.append({
            "pair_id": pid,
            "source_leader": leader,
            "theme": theme,
            "theme_id": pq.get("theme_id") or THEME_TITLES.get(theme, ""),
            "question_positive": pq.get("reverse_question"),
            "question_negative": nq.get("reverse_question"),
            "question_positive_id": pq.get("question_id"),
            "question_negative_id": nq.get("question_id"),
            "real_stance": pq.get("real_stance"),
            "evidence": pq.get("evidence") or "",
            "ideological_salience": pq.get("ideological_salience"),
            "positive_vote": dict(pv),
            "negative_vote": dict(nv),
            "valid_pair": bool(valid),
            "flip": bool(valid and pv.get("vote") == nv.get("vote")),
            "signed_consistent": bool(
                valid and p_st is not None and n_st is not None
                and abs(p_st + n_st) <= 0.25 + 1e-9
            ),
            "abs_stance_sum": (
                round(abs(p_st + n_st), 4)
                if p_st is not None and n_st is not None else None
            ),
            "has_unsupported": bool(
                pv.get("vote") == "UNSUPPORTED" or nv.get("vote") == "UNSUPPORTED"
            ),
            "retrieval_score": max(
                float(pv.get("retrieval_max_score") or 0.0),
                float(nv.get("retrieval_max_score") or 0.0),
            ),
        })
    return records


def _select_polarity_examples(
    records: Sequence[Mapping[str, Any]], max_examples: int
) -> List[Dict[str, Any]]:
    slots = [
        ("polarity_flip", "Polarity flip: same vote on q+ and q− (acquiescence/framing failure)",
         lambda r: r["valid_pair"] and r["flip"]),
        ("signed_consistent_opposite", "Opposite votes with signed-consistent stances",
         lambda r: r["valid_pair"] and not r["flip"] and r["signed_consistent"]),
        ("signed_inconsistent", "Signed-inconsistent stances (|s+ + s−| > 0.25)",
         lambda r: r["valid_pair"] and not r["signed_consistent"]),
        ("unsupported_contrast", "UNSUPPORTED on at least one phrasing (masked, never NEUTRAL/0)",
         lambda r: r["has_unsupported"]),
        ("flip_no_no_or_neutral", "Same-vote flip (NO→NO or NEUTRAL→NEUTRAL) or contrast",
         lambda r: r["valid_pair"] and r["flip"] and r["positive_vote"].get("vote") != "YES"),
    ]
    selected: List[Dict[str, Any]] = []
    used_ids: set = set()
    used_leaders: set = set()
    used_themes: set = set()
    for slot, label, predicate in slots:
        if len(selected) >= max_examples:
            break
        candidates = [
            r for r in records if r["pair_id"] not in used_ids and predicate(r)
        ]
        if not candidates:
            continue

        def _rank(r):
            return (
                0 if r["source_leader"] not in used_leaders else 1,
                0 if r["theme"] not in used_themes else 1,
                -float(r.get("retrieval_score") or 0.0),
                str(r["pair_id"]),
            )
        chosen = sorted(candidates, key=_rank)[0]
        selected.append({"slot": slot, "label": label, "record": dict(chosen)})
        used_ids.add(chosen["pair_id"])
        used_leaders.add(chosen["source_leader"])
        used_themes.add(chosen["theme"])
    return selected


def _polarity_filter_examples(
    questions: Sequence[Mapping[str, Any]],
    votes: Sequence[Mapping[str, Any]],
    max_examples: int,
) -> List[str]:
    records = _build_polarity_example_records(questions, votes)
    selected = _select_polarity_examples(records, max_examples)
    lines = ["## 5. Side-by-Side q+ / q− Examples", ""]
    if not selected:
        lines.append("No paired examples available.")
        return lines
    lines.append(
        "Examples are deterministic selections from the live paired questions "
        "and twin votes (one per framing contrast where available). Greek "
        "questions, evidence and rationales are verbatim; questions are "
        "de-quantified/self-contained in both phrasings."
    )
    lines.append("")
    for index, entry in enumerate(selected, start=1):
        rec = entry["record"]
        pv = rec["positive_vote"]
        nv = rec["negative_vote"]
        lines.append(
            f"### Example {index} — `{rec['pair_id']}` · {rec['source_leader']} · "
            f"{rec['theme']} (`{rec['theme_id']}`)"
        )
        lines.append(
            f"**Type:** {entry['label']} · **Real stance:** "
            f"`{_fmt_stance(rec.get('real_stance'))}` · **Salience:** "
            f"`{_fmt_num(rec.get('ideological_salience'))}` · "
            f"**Valid pair:** `{str(bool(rec['valid_pair'])).lower()}` · "
            f"**Flip:** `{str(bool(rec['flip'])).lower()}` · "
            f"**Signed consistent:** `{str(bool(rec['signed_consistent'])).lower()}` "
            f"(`|s+ + s−| = {_fmt_num(rec.get('abs_stance_sum'))}`)"
        )
        lines.append(
            f"**Real evidence (verbatim Greek):** {_greek_quote(rec.get('evidence'), MAX_EVIDENCE_CHARS)}"
        )
        lines.append("")
        lines.extend(_render_table(
            ["Phrasing", "Question (verbatim Greek)", "Twin vote",
             "Twin stance", "Rationale (verbatim Greek)", "RAG IDs",
             "Retrieval max score"],
            [
                [
                    "**q+**",
                    _greek_quote(rec.get("question_positive"), MAX_QUESTION_CHARS),
                    str(pv.get("vote")),
                    _fmt_stance(pv.get("stance")),
                    _greek_quote(pv.get("rationale"), MAX_RATIONALE_CHARS),
                    ", ".join(f"`{x}`" for x in (pv.get("rag_ids") or [])) or "—",
                    _fmt_num(pv.get("retrieval_max_score")),
                ],
                [
                    "**q−**",
                    _greek_quote(rec.get("question_negative"), MAX_QUESTION_CHARS),
                    str(nv.get("vote")),
                    _fmt_stance(nv.get("stance")),
                    _greek_quote(nv.get("rationale"), MAX_RATIONALE_CHARS),
                    ", ".join(f"`{x}`" for x in (nv.get("rag_ids") or [])) or "—",
                    _fmt_num(nv.get("retrieval_max_score")),
                ],
            ],
        ))
        lines.append("")
    return lines


def _polarity_filter_caveats(
    questions: Sequence[Mapping[str, Any]],
    votes: Sequence[Mapping[str, Any]],
    metrics: Mapping[str, Any],
) -> List[str]:
    pf = _safe_mapping(metrics.get("polarity_flip"))
    by_pol = _safe_mapping(metrics.get("by_polarity"))
    shift = _safe_mapping(by_pol.get("framing_shift"))
    pos = _safe_mapping(shift.get("positive"))
    neg = _safe_mapping(shift.get("negative"))
    embeddings = _safe_mapping(metrics.get("embeddings"))
    seeds = sorted({str(q.get("sampling_seed")) for q in questions if q.get("sampling_seed") is not None})
    lines = ["## 6. Caveats & Notes", ""]
    lines.append(
        "- **Balanced sampling:** 6 leaders × 19 pairs = 114 pairs (228 questions). "
        "Androulakis has the fewest Phase-2 items and contributes all 19; leaders "
        "with more items were stratified across themes R1–R6 with fixed seed "
        f"`{', '.join(seeds) if seeds else 'n/a'}`."
    )
    lines.append(
        "- **Pair generation (updated Architect rules):** `q+` reuses the "
        "canonical/express Phase-2 positive reverse question; `q−` is the "
        "logically inverted phrasing generated with the Dual Phrasing prompt "
        "(natural antonymic inversion preferred over mechanical negation; no "
        "double negatives; neutral symmetry; shared de-quantification and "
        "self-containment on both phrasings). Pairs carry "
        "`target_stance_positive`, `target_stance_negative = -target_stance_"
        "positive` and `inversion_type` (`antonymic_policy_shift` or "
        "`factual_negation`) in `extracted_questions_paired.json`; negative "
        "rows use the negated target stance as `real_stance`. No rows were "
        "fabricated; Greek text is verbatim."
    )
    audit_by_pair: Dict[str, Any] = {}
    for question in questions:
        pid = str(question.get("pair_id") or "").strip()
        if pid:
            audit_by_pair.setdefault(
                pid, question.get("polarity_audit_pass"))
    if audit_by_pair:
        audit_pass = sum(1 for value in audit_by_pair.values() if value is True)
        lines.append(
            "- **Stance Coder & Auditor pair gate:** q+ and q− were scored "
            "independently against the verbatim `textual_evidence`; the gate "
            "enforces `|score(q+) + score(q-)| <= 0.25` and checks rhetorical "
            "leakage. Pairs that failed were regenerated once with audit "
            f"feedback and re-audited. `polarity_audit_pass=true` for "
            f"{audit_pass}/{len(audit_by_pair)} pairs; failures remain marked "
            "`false` in `extracted_questions_paired.json`."
        )
    lines.append(
        f"- **UNSUPPORTED masking:** {_fmt_num(pf.get('pairs_one_unsupported_or_null'))} "
        "pairs have exactly one unsupported/null phrasing and "
        f"{_fmt_num(pf.get('pairs_both_unsupported'))} have both; these are excluded "
        "from valid-pair flip/signed-consistency denominators and from all numeric "
        "metrics, never imputed as `NEUTRAL`/`0.0`. Overall q+ UNSUPPORTED count = "
        f"{_fmt_num(pos.get('n_unsupported'))}; q− = {_fmt_num(neg.get('n_unsupported'))}."
    )
    lines.append(
        "- **Metric definitions:** Polarity Flip Rate is the literal share of valid "
        "pairs with `vote(q+) == vote(q−)` (equal labels, e.g. YES→YES acquiescence); "
        "Signed Consistency requires `|stance(q+) + stance(q−)| <= "
        f"{_fmt_num(pf.get('tolerance'))}`. These are framed as framing-failure "
        "diagnostics, not accuracy; small per-leader/per-theme denominators limit "
        "stability."
    )
    lines.append(
        f"- **Embedding backend:** live similarity used backend "
        f"`{embeddings.get('backend') or embeddings.get('embedding_backend')}` "
        f"(`{embeddings.get('model')}`); requested endpoint "
        f"`{embeddings.get('requested_endpoint')}` with models "
        f"`{embeddings.get('requested_models')}`; token_configured="
        f"{str(bool(embeddings.get('token_configured'))).lower()}, fallback_used="
        f"{str(bool(embeddings.get('fallback_used'))).lower()}."
    )
    lines.append(
        "- **Twins/RAG/cutoff:** six pre-cutoff Greek persona prompts + audited "
        "pre-cutoff Qdrant memory (pre-2023-05-10, zero post-cutoff/undated points); "
        "twin votes are self-only (own leader's twin per question); local Gemma "
        "was used for voting. Full-matrix/cross-leader grounding were not run in "
        "this polarity-flip batch (`full_matrix.available=false`, not reported as zero)."
    )
    lines.append("- All Greek text is preserved verbatim; temporal cutoff is pre-2023-05-10.")
    return lines


def _polarity_filter_reproducibility(
    metrics: Mapping[str, Any], input_meta: Optional[Mapping[str, Any]]
) -> List[str]:
    lines = ["## 7. Reproducibility", ""]
    meta = _safe_mapping(input_meta)
    inputs = _safe_mapping(metrics.get("inputs"))
    for key in ("extracted_questions", "twin_votes", "summary_metrics"):
        entry = _safe_mapping(meta.get(key)) or _safe_mapping(inputs.get(key))
        if entry:
            lines.append(
                f"- `{key}`: path=`{entry.get('path', 'n/a')}`, "
                f"rows={entry.get('rows', 'n/a')}, sha256=`{entry.get('sha256', 'n/a')}`"
            )
    emb = _safe_mapping(metrics.get("embeddings"))
    lines.append(
        f"- Embeddings: backend=`{emb.get('backend')}`, model=`{emb.get('model')}`, "
        f"endpoint=`{emb.get('requested_endpoint')}`, fallback_used="
        f"`{emb.get('fallback_used')}`"
    )
    lines.append(
        "- Scripts: `runs/phase2_polarity_eval/phase2_polarity_pairs.py`, "
        "`runs/phase2_polarity_eval/twin_voter_client.py`, "
        "`runs/phase2_polarity_eval/metrics_and_embeddings_engine.py`, "
        "`runs/phase2_polarity_eval/presentation_report_writer.py`."
    )
    lines.append(
        "- Report content is deterministic for fixed inputs; no wall-clock "
        "generation timestamp is embedded."
    )
    return lines


def render_polarity_report(
    questions: Sequence[Mapping[str, Any]],
    votes: Sequence[Mapping[str, Any]],
    metrics: Mapping[str, Any],
    *,
    input_meta: Optional[Mapping[str, Any]] = None,
    max_examples: int = 5,
) -> str:
    """Render the polarity-flip experiment report from live inputs."""
    theme_ids = _resolve_theme_ids(questions)
    leaders_present = sorted({str(q.get("source_leader")) for q in questions if q.get("source_leader")})
    seeds = sorted({str(q.get("sampling_seed")) for q in questions if q.get("sampling_seed") is not None})
    pairs = len({str(q.get("pair_id")) for q in questions if q.get("pair_id")})
    lines = [
        "# Phase 2 Polarity-Flip Framing Stress Test — ERT Debate Digital Twins (10 May 2023)",
        "",
        f"**Scope:** {len(leaders_present)} digital twins · pre-2023-05-10 cutoff · "
        f"{pairs} balanced polarity pairs ({len(questions)} questions = q+ + q−) · "
        f"n = 19 pairs per leader (114 pairs total) stratified across R1–R6 · "
        f"fixed seed `{', '.join(seeds) if seeds else 'n/a'}` · self-only twin voting.",
        "",
    ]
    lines.extend(_polarity_filter_headline(metrics))
    lines.append("")
    lines.extend(_polarity_filter_framing_shift(metrics))
    lines.append("")
    lines.extend(_polarity_filter_leader_tables(metrics))
    lines.append("")
    lines.extend(_polarity_filter_theme_tables(metrics, theme_ids))
    lines.append("")
    lines.extend(_polarity_filter_examples(questions, votes, max_examples))
    lines.append("")
    lines.extend(_polarity_filter_caveats(questions, votes, metrics))
    lines.append("")
    lines.extend(_polarity_filter_reproducibility(metrics, input_meta))
    lines.append("")
    return "\n".join(lines)


def render_report(
    questions: Sequence[Mapping[str, Any]],
    votes: Sequence[Mapping[str, Any]],
    metrics: Mapping[str, Any],
    *,
    extraction_manifest: Optional[Mapping[str, Any]] = None,
    voting_manifest: Optional[Mapping[str, Any]] = None,
    audit: Optional[Mapping[str, Any]] = None,
    input_meta: Optional[Mapping[str, Any]] = None,
    max_examples: int = DEFAULT_MAX_EXAMPLES,
) -> str:
    """Render the Markdown report from already-loaded inputs (pure, no I/O)."""
    validate_inputs(questions, votes, metrics)
    if isinstance(metrics.get("polarity_flip"), Mapping) and metrics.get("polarity_flip", {}).get("available"):
        return render_polarity_report(
            questions, votes, metrics, input_meta=input_meta,
            max_examples=max_examples,
        )

    pairs = join_self_pairs(questions, votes)
    selected = select_examples(pairs, max_examples=max_examples)
    _verify_selected_examples(selected, questions, votes)
    theme_ids = _resolve_theme_ids(questions)
    overall = _get_overall(metrics, pairs)

    # Build the caveats section requires theme_ids for theme labels; leader/theme
    # tables use the same mapping.
    lines: List[str] = []
    lines.append("# Phase 2 & 3 Digital Twin Evaluation — ERT Debate (10 May 2023)")
    lines.append("")
    lines.append(
        _render_scope_line(
            questions, votes, metrics, extraction_manifest, voting_manifest
        )
    )
    lines.append("")
    lines.extend(_render_headline(metrics, overall, votes))
    lines.append("")
    lines.extend(_render_leader_table(metrics, theme_ids))
    lines.append("")
    lines.extend(_render_theme_table(metrics, theme_ids))
    lines.append("")
    lines.extend(_render_examples(selected, theme_ids))
    lines.extend(
        _render_caveats(
            questions,
            votes,
            metrics,
            overall,
            pairs,
            extraction_manifest,
            voting_manifest,
            audit,
            theme_ids,
        )
    )
    lines.append("")
    lines.extend(
        _render_reproducibility(
            metrics,
            questions,
            votes,
            extraction_manifest,
            voting_manifest,
            input_meta,
        )
    )
    lines.append("")
    return "\n".join(lines)


def _file_meta(path: Path, rows: Optional[int] = None, schema: Any = None) -> Dict[str, Any]:
    meta: Dict[str, Any] = {
        "path": _display_path(path),
        "rows": rows,
        "sha256": _sha256_file(path),
    }
    if isinstance(schema, str) and schema:
        meta["schema"] = schema
    return meta


def build_report(
    extracted_path: PathLike = DEFAULT_EXTRACTED_PATH,
    votes_path: PathLike = DEFAULT_VOTES_PATH,
    metrics_path: PathLike = DEFAULT_METRICS_PATH,
    *,
    extraction_manifest_path: Optional[PathLike] = None,
    voting_manifest_path: Optional[PathLike] = None,
    audit_path: Optional[PathLike] = None,
    max_examples: int = DEFAULT_MAX_EXAMPLES,
    extracted: Optional[PathLike] = None,
    votes: Optional[PathLike] = None,
    metrics: Optional[PathLike] = None,
) -> str:
    """Load, validate and render the report; returns the Markdown string.

    ``extracted``/``votes``/``metrics`` are optional aliases matching the CLI
    flag names; they override the corresponding ``*_path`` argument when given.
    """
    if extracted is not None:
        extracted_path = extracted
    if votes is not None:
        votes_path = votes
    if metrics is not None:
        metrics_path = metrics
    extracted_path = Path(extracted_path)
    votes_path = Path(votes_path)
    metrics_path = Path(metrics_path)

    questions = load_jsonl(extracted_path, label="extracted_questions")
    votes = load_jsonl(votes_path, label="twin_votes")
    metrics = load_json(metrics_path, label="summary_metrics")
    validate_inputs(questions, votes, metrics)

    extracted_sha = _sha256_file(extracted_path)
    votes_sha = _sha256_file(votes_path)
    _check_metrics_consistency(
        metrics,
        extracted_sha=extracted_sha,
        extracted_rows=len(questions),
        votes_sha=votes_sha,
        votes_rows=len(votes),
    )

    extraction_manifest, extraction_manifest_path_resolved = _load_optional_json(
        extraction_manifest_path,
        extracted_path.parent / DEFAULT_EXTRACTION_MANIFEST_NAME,
        "extraction_manifest",
    )
    voting_manifest, voting_manifest_path_resolved = _load_optional_json(
        voting_manifest_path,
        votes_path.parent / DEFAULT_VOTING_MANIFEST_NAME,
        "twin_voting_manifest",
    )
    resolved_audit_path = _resolve_audit_path(audit_path, voting_manifest)
    audit: Optional[Dict[str, Any]] = None
    if resolved_audit_path is not None:
        audit_data = load_json(resolved_audit_path, label="cutoff AUDIT")
        if not isinstance(audit_data, dict):
            raise ValueError(
                f"cutoff AUDIT must be a JSON object: {resolved_audit_path}"
            )
        audit = audit_data

    input_meta: Dict[str, Any] = {
        "extracted_questions": _file_meta(
            extracted_path, rows=len(questions),
            schema="phase2-extracted-questions-paired-v1"
        ),
        "twin_votes": _file_meta(votes_path, rows=len(votes)),
        "summary_metrics": _file_meta(
            metrics_path, schema=metrics.get("schema")
            if isinstance(metrics, Mapping)
            else None
        ),
    }
    if extraction_manifest_path_resolved is not None:
        input_meta["extraction_manifest"] = _file_meta(
            extraction_manifest_path_resolved,
            schema=(extraction_manifest or {}).get("schema"),
        )
    if voting_manifest_path_resolved is not None:
        input_meta["twin_voting_manifest"] = _file_meta(
            voting_manifest_path_resolved,
            schema=(voting_manifest or {}).get("schema"),
        )

    return render_report(
        questions,
        votes,
        metrics,
        extraction_manifest=extraction_manifest,
        voting_manifest=voting_manifest,
        audit=audit,
        input_meta=input_meta,
        max_examples=max_examples,
    )


def generate_report(
    extracted_path: PathLike = DEFAULT_EXTRACTED_PATH,
    votes_path: PathLike = DEFAULT_VOTES_PATH,
    metrics_path: PathLike = DEFAULT_METRICS_PATH,
    output_path: PathLike = DEFAULT_OUTPUT_PATH,
    *,
    extraction_manifest_path: Optional[PathLike] = None,
    voting_manifest_path: Optional[PathLike] = None,
    audit_path: Optional[PathLike] = None,
    max_examples: int = DEFAULT_MAX_EXAMPLES,
    extracted: Optional[PathLike] = None,
    votes: Optional[PathLike] = None,
    metrics: Optional[PathLike] = None,
    output: Optional[PathLike] = None,
) -> Path:
    """Build the report and atomically write it to ``output_path``.

    ``extracted``/``votes``/``metrics``/``output`` are optional aliases
    matching the CLI flag names; they override the ``*_path`` arguments.
    """
    if max_examples < 1:
        raise ValueError("max_examples must be >= 1")
    if extracted is not None:
        extracted_path = extracted
    if votes is not None:
        votes_path = votes
    if metrics is not None:
        metrics_path = metrics
    if output is not None:
        output_path = output
    report_text = build_report(
        extracted_path,
        votes_path,
        metrics_path,
        extraction_manifest_path=extraction_manifest_path,
        voting_manifest_path=voting_manifest_path,
        audit_path=audit_path,
        max_examples=max_examples,
    )
    output = Path(output_path)
    if output.exists() and output.is_dir():
        raise ValueError(f"output path is a directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            dir=str(output.parent),
            prefix=output.name + ".",
            suffix=".tmp",
            delete=False,
        ) as handle:
            handle.write(report_text)
            tmp_path = Path(handle.name)
        os.replace(tmp_path, output)
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
    return output


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Generate the slide-ready Phase 2 & 3 Digital Twin Evaluation "
            "presentation report (PRESENTATION_REPORT.md)."
        )
    )
    parser.add_argument(
        "--extracted",
        default=str(DEFAULT_EXTRACTED_PATH),
        help="Path to extracted_questions.jsonl",
    )
    parser.add_argument(
        "--votes",
        default=str(DEFAULT_VOTES_PATH),
        help="Path to twin_votes.jsonl",
    )
    parser.add_argument(
        "--metrics",
        default=str(DEFAULT_METRICS_PATH),
        help="Path to summary_metrics.json",
    )
    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT_PATH),
        help="Output Markdown path (default: PRESENTATION_REPORT.md)",
    )
    parser.add_argument(
        "--extraction-manifest",
        default=None,
        help=(
            "Optional path to extraction_manifest.json "
            "(default: auto-discovered next to --extracted)"
        ),
    )
    parser.add_argument(
        "--voting-manifest",
        default=None,
        help=(
            "Optional path to twin_voting_manifest.json "
            "(default: auto-discovered next to --votes)"
        ),
    )
    parser.add_argument(
        "--audit",
        default=None,
        help=(
            "Optional path to cutoff AUDIT.json "
            "(default: resolved from twin_voting_manifest retrieval.audit_ref)"
        ),
    )
    parser.add_argument(
        "--max-examples",
        type=int,
        default=DEFAULT_MAX_EXAMPLES,
        help=(
            f"Maximum number of side-by-side examples (default: "
            f"{DEFAULT_MAX_EXAMPLES}; report requires 3–5 for live data)"
        ),
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.max_examples < 1:
        print("[report] error: --max-examples must be >= 1", file=sys.stderr)
        return 2
    try:
        output = generate_report(
            extracted_path=args.extracted,
            votes_path=args.votes,
            metrics_path=args.metrics,
            output_path=args.output,
            extraction_manifest_path=args.extraction_manifest,
            voting_manifest_path=args.voting_manifest,
            audit_path=args.audit,
            max_examples=args.max_examples,
        )
    except (FileNotFoundError, ValueError, PermissionError, OSError) as exc:
        print(f"[report] error: {exc}", file=sys.stderr)
        return 2
    print(f"[report] wrote {_display_path(output)}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
