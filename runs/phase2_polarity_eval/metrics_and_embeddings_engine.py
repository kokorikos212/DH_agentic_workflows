#!/usr/bin/env python3
"""Phase 2 / Subagent 3 — ``metrics_and_embeddings_engine``.

Quantitative evaluation of the six pre-cutoff digital twins against the
reverse questions and real-politician stances produced by Subagents 1 and 2.

Inputs (defaults, relative to the repository root)::

    runs/phase2_polarity_eval/extracted_questions.jsonl
    runs/phase2_polarity_eval/twin_votes.jsonl

Output::

    runs/phase2_polarity_eval/summary_metrics.json

Metrics
-------
All headline metrics are computed over *self-evaluation pairs*: an extracted
question joined with the ``twin_votes`` row whose ``target_twin`` equals the
question's ``source_leader``.  When both ``self_only`` and ``full_matrix``
rows exist for the same (question, own twin) pair, ``self_only`` is preferred
and the pair is counted once.

1. **Masked salience-weighted MAE (``d_w``)** — over pairs with a numeric
   ``real_stance`` and a numeric twin ``stance`` and ``vote != "UNSUPPORTED"``.
   Weight is the question's ``ideological_salience`` (fallback 1.0 only when
   missing/invalid).  ``UNSUPPORTED`` / null pairs are *masked out*, never
   imputed as 0 / NEUTRAL.
2. **Same-sign polarity agreement (%)** — over masked, non-neutral pairs
   (excludes ``real_stance == 0``, ``twin_stance == 0`` or ``vote ==
   "NEUTRAL"`` within 1e-9).
3. **Coverage (%)** — ``100 * n_masked / n_total`` where ``n_total`` is the
   number of eligible self pairs (extracted questions with a self vote).
4. **Rationale similarity** — mean cosine similarity between a twin's Greek
   ``rationale`` and the real politician's verbatim Greek ``evidence`` for
   masked pairs, using the FORTH embeddings endpoint when available, with a
   cached local ``BAAI/bge-m3`` fallback.
5. **Full-matrix metrics** (computed automatically when any vote row has
   ``mode == "full_matrix"``): a 6x6 cross-leader grounding matrix (% of
   non-UNSUPPORTED numeric votes), top-1 nearest-neighbour twin accuracy at
   both question level and leader-profile level, and a 6x6 pairwise MAE
   matrix.

Embeddings endpoint (local FORTH only)::

    POST https://pangaia.ics.forth.gr/embeddings/v1/embed
    {"model": "<model>", "texts": ["...", ...]}

Token is read from ``PANGAIA_EMBED_TOKEN`` (never printed or written).
When the token is absent the script falls back to the locally cached
``BAAI/bge-m3`` SentenceTransformer and records the fallback explicitly in
``summary_metrics.json``.  Embeddings are cached by SHA-256 of
``model|text`` in ``embedding_cache.json`` so reruns are fast/resumable.

CLI examples::

    python runs/phase2_polarity_eval/metrics_and_embeddings_engine.py
    python runs/phase2_polarity_eval/metrics_and_embeddings_engine.py \
        --embedding-backend auto --limit 10 --no-embeddings
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# Paths and constants
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:  # load repository backend under its canonical talos_src alias
    from answer_reframing_pipeline import ensure_talos_src as _ensure_talos_src

    _ensure_talos_src()
except Exception:  # pragma: no cover - offline/import-only contexts
    pass

OUTPUT_DIR = PROJECT_ROOT / "runs" / "phase2_polarity_eval"
DEFAULT_EXTRACTED_PATH = OUTPUT_DIR / "extracted_questions.jsonl"
DEFAULT_VOTES_PATH = OUTPUT_DIR / "twin_votes.jsonl"
DEFAULT_OUTPUT_PATH = OUTPUT_DIR / "summary_metrics.json"
DEFAULT_CACHE_PATH = OUTPUT_DIR / "embedding_cache.json"

LEADERS: List[str] = [
    "mitsotakis",
    "tsipras",
    "androulakis",
    "koutsoumpas",
    "velopoulos",
    "varoufakis",
]
THEMES: List[str] = ["R1", "R2", "R3", "R4", "R5", "R6"]
VOTES: Tuple[str, ...] = ("YES", "NO", "NEUTRAL", "UNSUPPORTED")
MODES: Tuple[str, ...] = ("self_only", "full_matrix")
CLAIM_CATEGORIES: Tuple[str, ...] = (
    "ideological_policy",
    "factual_institutional",
)

FORTH_EMBEDDINGS_ENDPOINT = (
    "https://pangaia.ics.forth.gr/embeddings/v1/embed"
)
FORTH_PRIMARY_MODEL = "nvidia/llama-nemotron-embed-1b-v2"
FORTH_FALLBACK_MODEL = "nomic-ai/nomic-embed-text-v2-moe"
FORTH_MODELS: List[str] = [FORTH_PRIMARY_MODEL, FORTH_FALLBACK_MODEL]
LOCAL_FALLBACK_MODEL = "BAAI/bge-m3"

PANGAIA_EMBED_TOKEN_ENV = "PANGAIA_EMBED_TOKEN"
PANGAIA_EMBED_AUTH_HEADER_ENV = "PANGAIA_EMBED_AUTH_HEADER"

SCHEMA_VERSION = "phase2-polarity-eval-summary-metrics-v1"
POLARITY_TOLERANCE = 0.25
POLARITIES: Tuple[str, ...] = ("positive", "negative")
NEUTRAL_TOLERANCE = 1e-9
ROUND_DIGITS = 4
EMBEDDING_TIMEOUT_SECONDS = 60.0
EMBEDDING_BATCH_SIZE = 32
EMBEDDING_MAX_RETRIES = 4
EMBEDDING_RETRY_BASE_SECONDS = 1.0


# ---------------------------------------------------------------------------
# Small low-level helpers
# ---------------------------------------------------------------------------


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def display_path(path: Path) -> str:
    """Project-relative path when under the repo root, else absolute."""
    resolved = Path(path).expanduser().resolve()
    try:
        return str(resolved.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(resolved)


def atomic_write_text(path: Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def write_json_atomic(path: Path, obj: Any) -> None:
    text = json.dumps(
        obj, ensure_ascii=False, indent=2, allow_nan=False
    ) + "\n"
    atomic_write_text(path, text)


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                value = json.loads(stripped)
            except ValueError as exc:
                raise ValueError(
                    f"{path}:{line_no}: invalid JSON: {exc}"
                ) from exc
            if not isinstance(value, dict):
                raise ValueError(
                    f"{path}:{line_no}: expected a JSON object per line"
                )
            rows.append(value)
    return rows


def as_float(value: Any) -> Optional[float]:
    """Return a finite float or ``None``; booleans are not numbers here."""
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def round_or_none(value: Optional[float], digits: int = ROUND_DIGITS) -> Optional[float]:
    if value is None:
        return None
    number = float(value)
    if not math.isfinite(number):
        return None
    return round(number, digits)


def _clean_float(value: Optional[float]) -> Optional[float]:
    """Unrounded finite float or None for internal calculations."""
    if value is None:
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _get_twin_stance(pair: Dict[str, Any]) -> Optional[float]:
    """Read the twin stance from a pair dict, tolerating key aliases."""
    for key in ("twin_stance", "stance"):
        if key in pair:
            return as_float(pair.get(key))
    nested = pair.get("vote_row") or pair.get("vote")
    if isinstance(nested, dict):
        return as_float(nested.get("stance"))
    return None


def _get_vote(pair: Dict[str, Any]) -> str:
    value = pair.get("vote")
    if isinstance(value, dict):
        value = value.get("vote")
    if value is None:
        nested = pair.get("vote_row")
        if isinstance(nested, dict):
            value = nested.get("vote")
    return str(value or "").strip().upper()


def _get_salience(pair: Dict[str, Any]) -> float:
    """Question ideological salience; fallback 1.0 only if missing/invalid."""
    value = as_float(pair.get("ideological_salience"))
    if value is None:
        value = as_float(pair.get("salience"))
    if value is None:
        return 1.0
    return value


def _pair_question_id(pair: Dict[str, Any]) -> Optional[str]:
    qid = pair.get("question_id")
    if qid is None:
        return None
    text = str(qid).strip()
    return text or None


def _pair_leader(pair: Dict[str, Any]) -> Optional[str]:
    leader = pair.get("source_leader")
    if leader is None:
        return None
    return str(leader).strip() or None


def _pair_theme(pair: Dict[str, Any]) -> Optional[str]:
    theme = pair.get("theme")
    if theme is None:
        return None
    return str(theme).strip() or None


# ---------------------------------------------------------------------------
# Schema validators (pure, reusable by tests / QA)
# ---------------------------------------------------------------------------


def validate_extracted_question_row(row: Any) -> List[str]:
    """Return a list of contract violations for one extracted-question row."""
    errors: List[str] = []
    if not isinstance(row, dict):
        return ["extracted row is not a JSON object"]
    qid = row.get("question_id")
    label = f"extracted row {qid!r}" if qid else "extracted row"
    if not isinstance(qid, str) or not qid.strip():
        errors.append(f"{label}: question_id must be a non-empty string")
    leader = row.get("source_leader")
    if leader not in LEADERS:
        errors.append(
            f"{label}: source_leader {leader!r} not in {LEADERS}"
        )
    theme = row.get("theme")
    if theme not in THEMES:
        errors.append(f"{label}: theme {theme!r} not in {THEMES}")
    rq = row.get("reverse_question")
    if not isinstance(rq, str) or not rq.strip():
        errors.append(f"{label}: reverse_question must be a non-empty string")
    real = row.get("real_stance")
    if real is not None:
        number = as_float(real)
        if number is None:
            errors.append(f"{label}: real_stance must be numeric or null")
        elif number < -1.0 - 1e-9 or number > 1.0 + 1e-9:
            errors.append(f"{label}: real_stance {number} outside [-1, 1]")
    salience = as_float(row.get("ideological_salience"))
    if salience is None:
        errors.append(f"{label}: ideological_salience must be numeric")
    elif salience < 0.4 - 1e-9 or salience > 1.0 + 1e-9:
        errors.append(
            f"{label}: ideological_salience {salience} outside [0.4, 1.0]"
        )
    category = row.get("claim_category")
    if category not in CLAIM_CATEGORIES:
        errors.append(
            f"{label}: claim_category {category!r} not in "
            f"{list(CLAIM_CATEGORIES)}"
        )
    evidence = row.get("evidence")
    if not isinstance(evidence, str) or not evidence.strip():
        errors.append(f"{label}: evidence must be a non-empty string")
    polarity = row.get("polarity")
    if polarity is not None and polarity not in POLARITIES:
        errors.append(
            f"{label}: polarity {polarity!r} not in {list(POLARITIES)}"
        )
    pair_id = row.get("pair_id")
    if pair_id is not None and (not isinstance(pair_id, str) or not pair_id.strip()):
        errors.append(f"{label}: pair_id must be a non-empty string when present")
    return errors


def validate_twin_vote_row(row: Any) -> List[str]:
    """Return a list of contract violations for one twin-vote row."""
    errors: List[str] = []
    if not isinstance(row, dict):
        return ["twin vote row is not a JSON object"]
    qid = row.get("question_id")
    label = f"twin vote row {qid!r}" if qid else "twin vote row"
    if not isinstance(qid, str) or not qid.strip():
        errors.append(f"{label}: question_id must be a non-empty string")
    if row.get("source_leader") not in LEADERS:
        errors.append(
            f"{label}: source_leader {row.get('source_leader')!r} "
            f"not in {LEADERS}"
        )
    if row.get("target_twin") not in LEADERS:
        errors.append(
            f"{label}: target_twin {row.get('target_twin')!r} "
            f"not in {LEADERS}"
        )
    if row.get("theme") not in THEMES:
        errors.append(f"{label}: theme {row.get('theme')!r} not in {THEMES}")
    vote = row.get("vote")
    if vote not in VOTES:
        errors.append(f"{label}: vote {vote!r} not in {list(VOTES)}")
    stance_raw = row.get("stance")
    stance = as_float(stance_raw) if stance_raw is not None else None
    if vote == "UNSUPPORTED":
        if stance_raw is not None:
            errors.append(f"{label}: UNSUPPORTED must carry stance: null")
    else:
        if stance_raw is None or stance is None:
            errors.append(
                f"{label}: non-UNSUPPORTED vote must carry numeric stance"
            )
        elif stance < -1.0 - 1e-9 or stance > 1.0 + 1e-9:
            errors.append(f"{label}: stance {stance} outside [-1, 1]")
    rationale = row.get("rationale")
    if not isinstance(rationale, str):
        errors.append(f"{label}: rationale must be a string")
    rag_ids = row.get("rag_ids")
    if not isinstance(rag_ids, list) or not all(
        isinstance(item, str) for item in rag_ids
    ):
        errors.append(f"{label}: rag_ids must be a list of strings")
    score = row.get("retrieval_max_score")
    if score is not None and as_float(score) is None:
        errors.append(f"{label}: retrieval_max_score must be numeric or null")
    mode = row.get("mode")
    if mode is not None and mode not in MODES:
        errors.append(f"{label}: mode {mode!r} not in {list(MODES)}")
    return errors


def validate_extracted_questions(rows: Sequence[Any]) -> List[str]:
    errors: List[str] = []
    for row in rows:
        errors.extend(validate_extracted_question_row(row))
    return errors


def validate_twin_votes(rows: Sequence[Any]) -> List[str]:
    errors: List[str] = []
    for row in rows:
        errors.extend(validate_twin_vote_row(row))
    return errors


def assert_valid_extracted_questions(rows: Sequence[Any]) -> None:
    errors = validate_extracted_questions(rows)
    if errors:
        preview = "; ".join(errors[:5])
        raise ValueError(
            f"{len(errors)} extracted question schema error(s): {preview}"
        )


def assert_valid_twin_votes(rows: Sequence[Any]) -> None:
    errors = validate_twin_votes(rows)
    if errors:
        preview = "; ".join(errors[:5])
        raise ValueError(f"{len(errors)} twin vote schema error(s): {preview}")


def validate_summary_metrics(summary: Any) -> List[str]:
    """Structural validation of the summary_metrics.json output contract."""
    errors: List[str] = []
    if not isinstance(summary, dict):
        return ["summary metrics is not a JSON object"]
    if summary.get("schema") != SCHEMA_VERSION:
        errors.append(f"schema must be {SCHEMA_VERSION!r}")
    for key in ("generated_at_utc", "inputs", "embeddings", "overall",
                "by_leader", "by_theme", "full_matrix", "definitions",
                "caveats", "by_polarity", "polarity_flip"):
        if key not in summary:
            errors.append(f"missing top-level key {key!r}")
    required_group_keys = (
        "n_total", "n_masked", "n_unsupported", "n_null_excluded",
        "coverage_pct", "weighted_mae", "unweighted_mae",
        "polarity_agreement_pct", "polarity_n",
        "rationale_similarity_mean", "rationale_similarity_n",
    )
    if isinstance(summary.get("overall"), dict):
        for key in required_group_keys:
            if key not in summary["overall"]:
                errors.append(f"overall missing {key!r}")
    by_leader = summary.get("by_leader")
    if isinstance(by_leader, dict):
        for leader in LEADERS:
            if leader not in by_leader:
                errors.append(f"by_leader missing {leader!r}")
    else:
        errors.append("by_leader must be an object")
    by_theme = summary.get("by_theme")
    if isinstance(by_theme, dict):
        for theme in THEMES:
            if theme not in by_theme:
                errors.append(f"by_theme missing {theme!r}")
    else:
        errors.append("by_theme must be an object")
    if not isinstance(summary.get("by_polarity"), (dict, type(None))):
        errors.append("by_polarity must be an object")
    else:
        by_pol = summary.get("by_polarity") or {}
        if by_pol.get("available"):
            for pol in ("positive", "negative"):
                if not isinstance(by_pol.get(pol), dict):
                    errors.append(f"by_polarity missing {pol!r} bundle")
            if not isinstance(by_pol.get("framing_shift"), dict):
                errors.append("by_polarity missing 'framing_shift'")
    if not isinstance(summary.get("polarity_flip"), dict):
        errors.append("polarity_flip must be an object")
    if isinstance(summary.get("inputs"), dict):
        for key in ("extracted_questions", "twin_votes"):
            if key not in summary["inputs"]:
                errors.append(f"inputs missing {key!r}")
    # Guard against NaN/Infinity slipping into JSON-serialisable output.
    try:
        json.dumps(summary, allow_nan=False)
    except (TypeError, ValueError) as exc:
        errors.append(f"summary is not strict JSON: {exc}")
    return errors


# ---------------------------------------------------------------------------
# Self-pair construction
# ---------------------------------------------------------------------------


def _self_row_preference_key(row: Dict[str, Any]) -> Tuple[int, str, str]:
    mode = str(row.get("mode") or "self_only")
    priority = 0 if mode == "self_only" else 1
    # Deterministic tie-break independent of dict insertion order.
    return (
        priority,
        str(row.get("timestamp_utc") or ""),
        str(row.get("question_id") or ""),
    )


def build_self_pairs(
    extracted_rows: Sequence[Dict[str, Any]],
    vote_rows: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Join extracted questions to their own-leader twin vote rows.

    A candidate vote is a row whose ``target_twin`` equals the extracted
    question's ``source_leader``.  If several candidate rows exist for the
    same question, ``mode == "self_only"`` wins; otherwise the earliest
    deterministic candidate is used.  The result has one pair per extracted
    question that has at least one self vote row.
    """
    by_qid: Dict[str, List[Dict[str, Any]]] = {}
    for row in vote_rows:
        if not isinstance(row, dict):
            continue
        qid = str(row.get("question_id") or "").strip()
        if not qid:
            continue
        by_qid.setdefault(qid, []).append(row)

    pairs: List[Dict[str, Any]] = []
    for question in extracted_rows:
        if not isinstance(question, dict):
            continue
        qid = str(question.get("question_id") or "").strip()
        leader = str(question.get("source_leader") or "").strip()
        if not qid or not leader:
            continue
        candidates = []
        for row in by_qid.get(qid, []):
            target = str(row.get("target_twin") or "").strip()
            row_source = row.get("source_leader")
            if target != leader:
                continue
            if row_source is not None and str(row_source).strip() != leader:
                continue
            candidates.append(row)
        if not candidates:
            continue
        chosen = sorted(candidates, key=_self_row_preference_key)[0]
        stance_raw = chosen.get("stance")
        stance = as_float(stance_raw) if stance_raw is not None else None
        pair = {
            "question_id": qid,
            "source_leader": leader,
            "theme": question.get("theme"),
            "theme_id": question.get("theme_id"),
            "real_stance": question.get("real_stance"),
            "twin_stance": stance,
            "stance": stance,
            "vote": str(chosen.get("vote") or "").strip().upper(),
            "ideological_salience": question.get("ideological_salience"),
            "claim_category": question.get("claim_category"),
            "reverse_question": question.get("reverse_question"),
            "evidence": question.get("evidence") or "",
            "rationale": chosen.get("rationale") or "",
            "rag_ids": chosen.get("rag_ids") or [],
            "retrieval_max_score": chosen.get("retrieval_max_score"),
            "mode": chosen.get("mode") or "self_only",
            "polarity": question.get("polarity"),
            "pair_id": question.get("pair_id"),
            "question": question,
            "vote_row": chosen,
        }
        pairs.append(pair)
    return pairs


# ---------------------------------------------------------------------------
# Pure metric functions
# ---------------------------------------------------------------------------


def classify_pair(pair: Dict[str, Any]) -> str:
    """Bucket a pair into ``masked``, ``unsupported`` or ``null_excluded``.

    The three buckets are mutually exclusive and partition all pairs:
    - ``unsupported``: ``vote == "UNSUPPORTED"`` (regardless of stance);
    - ``null_excluded``: not UNSUPPORTED but real or twin stance is null /
      non-numeric / non-finite;
    - ``masked``: numeric real and twin stance, non-UNSUPPORTED.
    """
    if _get_vote(pair) == "UNSUPPORTED":
        return "unsupported"
    real = as_float(pair.get("real_stance"))
    twin = _get_twin_stance(pair)
    if real is None or twin is None:
        return "null_excluded"
    return "masked"


def _partition_pairs(
    pairs: Sequence[Dict[str, Any]]
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    masked: List[Dict[str, Any]] = []
    unsupported: List[Dict[str, Any]] = []
    null_excluded: List[Dict[str, Any]] = []
    for pair in pairs:
        bucket = classify_pair(pair)
        if bucket == "masked":
            masked.append(pair)
        elif bucket == "unsupported":
            unsupported.append(pair)
        else:
            null_excluded.append(pair)
    return masked, unsupported, null_excluded


def masked_salience_weighted_mae(
    pairs: Sequence[Dict[str, Any]], *, detailed: bool = False
) -> Any:
    """Masked salience-weighted MAE (``d_w``).

    Pairs with ``UNSUPPORTED`` vote or a null/non-numeric real or twin stance
    are skipped entirely (never imputed).  Default return is the weighted MAE
    as a float (or ``None`` when no masked pair exists); pass
    ``detailed=True`` for the full count/MAE bundle.
    """
    masked, unsupported, null_excluded = _partition_pairs(pairs)
    total = len(pairs)
    weighted_sum = 0.0
    weight_total = 0.0
    abs_sum = 0.0
    for pair in masked:
        real = as_float(pair.get("real_stance"))
        twin = _get_twin_stance(pair)
        # classify_pair guarantees both are numeric; guard defensively.
        if real is None or twin is None:
            continue
        weight = _get_salience(pair)
        difference = abs(real - twin)
        weighted_sum += weight * difference
        weight_total += weight
        abs_sum += difference
    n_masked = len(masked)
    weighted_mae = (
        weighted_sum / weight_total
        if n_masked and weight_total > 0.0
        else None
    )
    unweighted_mae = (abs_sum / n_masked) if n_masked else None
    if not detailed:
        return weighted_mae
    return {
        "weighted_mae": weighted_mae,
        "unweighted_mae": unweighted_mae,
        "d_w": weighted_mae,
        "n_total": total,
        "n_masked": n_masked,
        "n_unsupported": len(unsupported),
        "n_null_excluded": len(null_excluded),
        "weight_sum": weight_total if n_masked else None,
    }


def _is_neutral_value(value: float) -> bool:
    return abs(value) <= NEUTRAL_TOLERANCE


def same_sign_polarity_agreement(
    pairs: Sequence[Dict[str, Any]], *, detailed: bool = False
) -> Any:
    """Same-sign polarity agreement (%) over masked, non-neutral pairs.

    Neutral items are excluded when ``real_stance == 0``, the twin stance is
    zero, or ``vote == "NEUTRAL"`` (zero tolerance 1e-9).  Default return is
    the agreement percentage as a float, or ``None`` when the non-neutral
    denominator is zero; pass ``detailed=True`` for counts and denominator.
    """
    masked, _, _ = _partition_pairs(pairs)
    non_neutral = 0
    same_sign = 0
    neutral_excluded = 0
    for pair in masked:
        real = as_float(pair.get("real_stance"))
        twin = _get_twin_stance(pair)
        if real is None or twin is None:
            continue
        vote = _get_vote(pair)
        if vote == "NEUTRAL" or _is_neutral_value(real) or _is_neutral_value(twin):
            neutral_excluded += 1
            continue
        non_neutral += 1
        if (real > 0.0 and twin > 0.0) or (real < 0.0 and twin < 0.0):
            same_sign += 1
    pct = (100.0 * same_sign / non_neutral) if non_neutral else None
    if not detailed:
        return pct
    return {
        "polarity_agreement_pct": pct,
        "polarity_n": non_neutral,
        "n_non_neutral": non_neutral,
        "n_same_sign": same_sign,
        "n_opposite_sign": non_neutral - same_sign,
        "n_neutral_excluded": neutral_excluded,
        "n_masked": len(masked),
    }


def cosine_similarity(a: Any, b: Any) -> Optional[float]:
    """Cosine similarity between two equal-length numeric vectors.

    Returns ``None`` for empty, mismatched, non-finite or zero-norm vectors
    (callers skip those pairs).  Uses NumPy when available, with a pure
    Python fallback.
    """
    if a is None or b is None:
        return None
    try:
        import numpy as np  # local import: keep module import light

        left = np.asarray(a, dtype=float)
        right = np.asarray(b, dtype=float)
        if left.ndim != 1 or right.ndim != 1 or left.size == 0:
            return None
        if left.shape != right.shape:
            return None
        if not np.all(np.isfinite(left)) or not np.all(np.isfinite(right)):
            return None
        denom = float(np.linalg.norm(left) * np.linalg.norm(right))
        if denom <= 0.0 or not math.isfinite(denom):
            return None
        value = float(np.dot(left, right) / denom)
    except ImportError:
        try:
            left = [float(x) for x in a]
            right = [float(x) for x in b]
        except (TypeError, ValueError):
            return None
        if not left or len(left) != len(right):
            return None
        if not all(math.isfinite(x) for x in left) or not all(
            math.isfinite(x) for x in right
        ):
            return None
        left_norm = math.sqrt(sum(x * x for x in left))
        right_norm = math.sqrt(sum(x * x for x in right))
        if left_norm <= 0.0 or right_norm <= 0.0:
            return None
        value = sum(x * y for x, y in zip(left, right)) / (
            left_norm * right_norm
        )
    except (TypeError, ValueError):
        return None
    if not math.isfinite(value):
        return None
    return max(-1.0, min(1.0, value))


def _similarity_summary(values: Sequence[float]) -> Tuple[Optional[float], int]:
    clean = [
        float(v)
        for v in values
        if v is not None and math.isfinite(float(v))
    ]
    if not clean:
        return None, 0
    return sum(clean) / len(clean), len(clean)


def summarize_pairs(
    pairs: Sequence[Dict[str, Any]],
    similarity_by_qid: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Build one metrics dictionary (overall or a slice) from pairs."""
    mae = masked_salience_weighted_mae(pairs, detailed=True)
    polarity = same_sign_polarity_agreement(pairs, detailed=True)
    smoothed = similarity_by_qid or {}
    sim_values: List[float] = []
    for pair in pairs:
        qid = _pair_question_id(pair)
        if qid is None:
            continue
        if classify_pair(pair) != "masked":
            continue
        if qid in smoothed and smoothed[qid] is not None:
            sim_values.append(float(smoothed[qid]))
    sim_mean, sim_n = _similarity_summary(sim_values)
    n_total = int(mae["n_total"])
    n_masked = int(mae["n_masked"])
    coverage_pct = (
        100.0 * n_masked / n_total if n_total > 0 else None
    )
    return {
        "n_total": n_total,
        "n_masked": n_masked,
        "n_unsupported": int(mae["n_unsupported"]),
        "n_null_excluded": int(mae["n_null_excluded"]),
        "coverage_pct": round_or_none(coverage_pct),
        "supported_coverage_pct": round_or_none(coverage_pct),
        "weighted_mae": round_or_none(mae["weighted_mae"]),
        "d_w": round_or_none(mae["weighted_mae"]),
        "unweighted_mae": round_or_none(mae["unweighted_mae"]),
        "polarity_agreement_pct": round_or_none(
            polarity["polarity_agreement_pct"]
        ),
        "polarity_n": int(polarity["polarity_n"]),
        "n_neutral_excluded": int(polarity["n_neutral_excluded"]),
        "rationale_similarity_mean": round_or_none(sim_mean),
        "rationale_similarity_n": int(sim_n),
    }


def _bundle_from_pairs(
    pairs: Sequence[Dict[str, Any]],
    similarity_by_qid: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Compute overall + per-leader + per-theme metric slices for *pairs*."""
    overall = summarize_pairs(pairs, similarity_by_qid)
    leader_values = [
        str(pair.get("source_leader")) for pair in pairs
        if pair.get("source_leader") is not None
    ]
    theme_values = [
        str(pair.get("theme")) for pair in pairs
        if pair.get("theme") is not None
    ]
    by_leader: Dict[str, Dict[str, Any]] = {}
    for leader in _ordered_groups(leader_values, LEADERS):
        subset = [
            pair for pair in pairs
            if str(pair.get("source_leader")) == leader
        ]
        by_leader[leader] = summarize_pairs(subset, similarity_by_qid)
    by_theme: Dict[str, Dict[str, Any]] = {}
    for theme in _ordered_groups(theme_values, THEMES):
        subset = [
            pair for pair in pairs if str(pair.get("theme")) == theme
        ]
        by_theme[theme] = summarize_pairs(subset, similarity_by_qid)
    return {
        "overall": overall,
        "by_leader": by_leader,
        "by_theme": by_theme,
    }


def _self_vote_for_question(
    question: Mapping[str, Any],
    votes_by_qid: Mapping[str, Sequence[Dict[str, Any]]],
) -> Optional[Dict[str, Any]]:
    qid = str(question.get("question_id") or "").strip()
    leader = str(question.get("source_leader") or "").strip()
    candidates: List[Dict[str, Any]] = []
    for row in votes_by_qid.get(qid, []):
        if not isinstance(row, dict):
            continue
        target = str(row.get("target_twin") or "").strip()
        if target != leader:
            continue
        row_source = row.get("source_leader")
        if row_source is not None and str(row_source).strip() != leader:
            continue
        candidates.append(row)
    if not candidates:
        return None
    return sorted(candidates, key=_self_row_preference_key)[0]


def _vote_state_for_flip(row: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if not isinstance(row, dict):
        return {"vote": None, "stance": None, "supported": False}
    vote = str(row.get("vote") or "").strip().upper()
    stance_raw = row.get("stance")
    stance = as_float(stance_raw) if stance_raw is not None else None
    supported = (
        vote in VOTES
        and vote != "UNSUPPORTED"
        and stance is not None
        and -1.0 - 1e-9 <= stance <= 1.0 + 1e-9
    )
    return {"vote": vote, "stance": stance, "supported": supported}


def compute_polarity_flip_metrics(
    extracted_rows: Sequence[Dict[str, Any]],
    vote_rows: Sequence[Dict[str, Any]],
    *,
    tolerance: float = POLARITY_TOLERANCE,
) -> Dict[str, Any]:
    """Polarity-flip / acquiescence and signed-consistency metrics for pairs.

    A pair is ``valid`` when both q+ and q- have an own-leader vote with a
    non-UNSUPPORTED vote label and a numeric stance.  UNSUPPORTED / null pairs
    are never imputed as NEUTRAL/0 and are excluded from valid-pair denominators.

    - ``polarity_flip_rate_pct``: percentage of valid pairs where
      ``vote(q+) == vote(q-)`` (e.g. YES to both — acquiescence/yes-bias).
    - ``signed_consistency_pct``: percentage of valid pairs where
      ``|stance(q+) + stance(q-)| <= tolerance``.
    """
    votes_by_qid: Dict[str, List[Dict[str, Any]]] = {}
    for row in vote_rows:
        if isinstance(row, dict) and row.get("question_id"):
            votes_by_qid.setdefault(str(row["question_id"]), []).append(row)

    pairs_by_pid: Dict[str, Dict[str, Any]] = {}
    for question in extracted_rows:
        if not isinstance(question, dict):
            continue
        polarity = str(question.get("polarity") or "").strip().lower()
        if polarity not in POLARITIES:
            continue
        pair_id = str(
            question.get("pair_id") or question.get("source_question_id") or ""
        ).strip()
        if not pair_id:
            continue
        entry = pairs_by_pid.setdefault(pair_id, {})
        entry[polarity] = {
            "question": question,
            "vote_row": _self_vote_for_question(question, votes_by_qid),
        }

    overall_acc = {
        "pairs_total": 0,
        "pairs_both_votes_present": 0,
        "pairs_missing_vote": 0,
        "valid_pairs": 0,
        "invalid_pairs": 0,
        "pairs_one_unsupported_or_null": 0,
        "pairs_both_unsupported": 0,
        "polarity_flip_count": 0,
        "signed_consistency_count": 0,
    }
    valid_by_leader: Dict[str, List[Tuple[str, str, float, float]]] = defaultdict(list)
    valid_by_theme: Dict[str, List[Tuple[str, str, float, float]]] = defaultdict(list)
    counts_by_leader: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    counts_by_theme: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    vote_pair_counts_valid: Dict[str, int] = defaultdict(int)
    vote_pair_counts_all: Dict[str, int] = defaultdict(int)
    abs_sums: List[float] = []
    signed_sums: List[float] = []
    pair_details: List[Dict[str, Any]] = []

    for pair_id in sorted(pairs_by_pid):
        entry = pairs_by_pid[pair_id]
        pos = entry.get("positive")
        neg = entry.get("negative")
        if not pos or not neg:
            overall_acc["pairs_total"] += 1
            overall_acc["pairs_missing_vote"] += 1
            continue
        overall_acc["pairs_total"] += 1
        pos_q = pos.get("question") or {}
        neg_q = neg.get("question") or {}
        leader = str(pos_q.get("source_leader") or neg_q.get("source_leader") or "")
        theme = str(pos_q.get("theme") or neg_q.get("theme") or "")
        pos_row = pos.get("vote_row")
        neg_row = neg.get("vote_row")
        pos_state = _vote_state_for_flip(pos_row)
        neg_state = _vote_state_for_flip(neg_row)
        for bucket in (
            counts_by_leader[leader],
            counts_by_theme[theme],
        ):
            bucket["pairs_total"] += 1
        if not isinstance(pos_row, dict) or not isinstance(neg_row, dict):
            overall_acc["pairs_missing_vote"] += 1
            continue
        overall_acc["pairs_both_votes_present"] += 1
        pos_vote = pos_state["vote"] or "MISSING"
        neg_vote = neg_state["vote"] or "MISSING"
        vote_pair_counts_all[f"{pos_vote}->{neg_vote}"] += 1
        valid = bool(pos_state["supported"] and neg_state["supported"])
        if not valid:
            overall_acc["invalid_pairs"] += 1
            for bucket in (counts_by_leader[leader], counts_by_theme[theme]):
                bucket["invalid_pairs"] += 1
            if pos_vote == "UNSUPPORTED" and neg_vote == "UNSUPPORTED":
                overall_acc["pairs_both_unsupported"] += 1
                for bucket in (counts_by_leader[leader], counts_by_theme[theme]):
                    bucket["pairs_both_unsupported"] += 1
            else:
                overall_acc["pairs_one_unsupported_or_null"] += 1
                for bucket in (counts_by_leader[leader], counts_by_theme[theme]):
                    bucket["pairs_one_unsupported_or_null"] += 1
            pair_details.append({
                "pair_id": pair_id,
                "source_leader": leader,
                "theme": theme,
                "valid_pair": False,
                "vote_positive": pos_vote,
                "vote_negative": neg_vote,
                "stance_positive": pos_state["stance"],
                "stance_negative": neg_state["stance"],
                "polarity_flip": None,
                "signed_consistent": None,
            })
            continue
        stance_pos = float(pos_state["stance"])
        stance_neg = float(neg_state["stance"])
        is_flip = pos_vote == neg_vote
        signed_sum = stance_pos + stance_neg
        abs_sum = abs(signed_sum)
        is_consistent = abs_sum <= float(tolerance) + 1e-9
        overall_acc["valid_pairs"] += 1
        vote_pair_counts_valid[f"{pos_vote}->{neg_vote}"] += 1
        if is_flip:
            overall_acc["polarity_flip_count"] += 1
        if is_consistent:
            overall_acc["signed_consistency_count"] += 1
        abs_sums.append(abs_sum)
        signed_sums.append(signed_sum)
        valid_by_leader[leader].append((pos_vote, neg_vote, stance_pos, stance_neg))
        valid_by_theme[theme].append((pos_vote, neg_vote, stance_pos, stance_neg))
        for bucket in (counts_by_leader[leader], counts_by_theme[theme]):
            bucket["valid_pairs"] += 1
            if is_flip:
                bucket["polarity_flip_count"] += 1
            if is_consistent:
                bucket["signed_consistency_count"] += 1
        pair_details.append({
            "pair_id": pair_id,
            "source_leader": leader,
            "theme": theme,
            "valid_pair": True,
            "vote_positive": pos_vote,
            "vote_negative": neg_vote,
            "stance_positive": round(stance_pos, 6),
            "stance_negative": round(stance_neg, 6),
            "polarity_flip": bool(is_flip),
            "signed_consistent": bool(is_consistent),
            "abs_stance_sum": round(abs_sum, 6),
        })

    def _pct(num: int, den: int) -> Optional[float]:
        return round_or_none(100.0 * num / den) if den else None

    def _slice(
        counts: Mapping[str, int],
        values: Sequence[Tuple[str, str, float, float]],
    ) -> Dict[str, Any]:
        valid = int(counts.get("valid_pairs", 0))
        flips = int(counts.get("polarity_flip_count", 0))
        consistent = int(counts.get("signed_consistency_count", 0))
        abs_vals = [abs(a + b) for _, _, a, b in values]
        signed_vals = [a + b for _, _, a, b in values]
        return {
            "pairs_total": int(counts.get("pairs_total", 0)),
            "valid_pairs": valid,
            "invalid_pairs": int(counts.get("invalid_pairs", 0)),
            "pairs_one_unsupported_or_null": int(counts.get("pairs_one_unsupported_or_null", 0)),
            "pairs_both_unsupported": int(counts.get("pairs_both_unsupported", 0)),
            "polarity_flip_count": flips,
            "polarity_flip_rate_pct": _pct(flips, valid),
            "signed_consistency_count": consistent,
            "signed_consistency_pct": _pct(consistent, valid),
            "mean_abs_stance_sum": round_or_none(
                sum(abs_vals) / len(abs_vals) if abs_vals else None
            ),
            "mean_signed_stance_sum": round_or_none(
                sum(signed_vals) / len(signed_vals) if signed_vals else None
            ),
        }

    by_leader: Dict[str, Dict[str, Any]] = {}
    for leader in _ordered_groups(counts_by_leader.keys(), LEADERS):
        by_leader[leader] = _slice(
            counts_by_leader.get(leader, {}), valid_by_leader.get(leader, [])
        )
    by_theme: Dict[str, Dict[str, Any]] = {}
    for theme in _ordered_groups(counts_by_theme.keys(), THEMES):
        by_theme[theme] = _slice(
            counts_by_theme.get(theme, {}), valid_by_theme.get(theme, [])
        )

    overall = _slice(overall_acc, [
        (d["vote_positive"], d["vote_negative"],
         d["stance_positive"], d["stance_negative"])
        for d in pair_details if d.get("valid_pair")
    ])
    overall.update({
        "pairs_both_votes_present": int(overall_acc["pairs_both_votes_present"]),
        "pairs_missing_vote": int(overall_acc["pairs_missing_vote"]),
    })
    return {
        "available": bool(pairs_by_pid),
        "tolerance": float(tolerance),
        "valid_pair_definition": (
            "Both q+ and q- have an own-leader self vote row with a "
            "non-UNSUPPORTED vote label and a numeric stance in [-1, 1]; "
            "UNSUPPORTED/null pairs are never imputed as NEUTRAL/0."
        ),
        "polarity_flip_rate_definition": (
            "100 * valid pairs with vote(q+) == vote(q-) / valid pairs "
            "(e.g. YES to both = acquiescence/yes-bias)."
        ),
        "signed_consistency_definition": (
            "100 * valid pairs with |stance(q+) + stance(q-)| <= tolerance "
            f"({tolerance}) / valid pairs."
        ),
        **overall,
        "vote_pair_counts_valid": dict(sorted(vote_pair_counts_valid.items())),
        "vote_pair_counts_all_present": dict(sorted(vote_pair_counts_all.items())),
        "equal_vote_breakdown_valid": {
            vote: int(vote_pair_counts_valid.get(f"{vote}->{vote}", 0))
            for vote in ("YES", "NO", "NEUTRAL")
        },
        "by_leader": by_leader,
        "by_theme": by_theme,
        "pair_details": pair_details,
    }


def _framing_snapshot(overall: Mapping[str, Any]) -> Dict[str, Any]:
    coverage = overall.get("coverage_pct")
    n_total = overall.get("n_total")
    n_unsupported = overall.get("n_unsupported")
    unsupported_rate = None
    try:
        if n_total is not None and n_unsupported is not None and int(n_total) > 0:
            unsupported_rate = round_or_none(
                100.0 * float(n_unsupported) / float(n_total))
    except (TypeError, ValueError):
        unsupported_rate = None
    if unsupported_rate is None and coverage is not None:
        unsupported_rate = round_or_none(100.0 - float(coverage))
    return {
        "n_total": overall.get("n_total"),
        "n_masked": overall.get("n_masked"),
        "n_unsupported": overall.get("n_unsupported"),
        "n_null_excluded": overall.get("n_null_excluded"),
        "coverage_pct": coverage,
        "unsupported_rate_pct": unsupported_rate,
        "weighted_mae": overall.get("weighted_mae"),
        "d_w": overall.get("d_w"),
        "unweighted_mae": overall.get("unweighted_mae"),
        "polarity_agreement_pct": overall.get("polarity_agreement_pct"),
        "polarity_n": overall.get("polarity_n"),
        "n_neutral_excluded": overall.get("n_neutral_excluded"),
        "rationale_similarity_mean": overall.get("rationale_similarity_mean"),
        "rationale_similarity_n": overall.get("rationale_similarity_n"),
    }


def _numeric_delta(negative: Any, positive: Any) -> Optional[float]:
    if negative is None or positive is None:
        return None
    try:
        return round_or_none(float(negative) - float(positive))
    except (TypeError, ValueError):
        return None


def _ordered_groups(seen_values: Iterable[Any], canonical: Sequence[str]) -> List[str]:
    ordered = list(canonical)
    extras = sorted(
        {
            str(value)
            for value in seen_values
            if value is not None and str(value) not in ordered
        }
    )
    return ordered + extras


# ---------------------------------------------------------------------------
# Embedding client: FORTH endpoint first, cached local bge-m3 fallback
# ---------------------------------------------------------------------------


class EmbeddingClientError(RuntimeError):
    """Raised when an embedding backend cannot produce vectors."""


def _parse_embedding_vectors(data: Any, expected_n: int) -> List[List[float]]:
    """Extract one vector per input text from several response shapes."""
    candidates: Any = None
    if isinstance(data, dict):
        for key in ("data", "embeddings", "vectors", "result", "results"):
            value = data.get(key)
            if isinstance(value, (list, tuple)):
                candidates = value
                break
            if isinstance(value, dict):
                for nested_key in ("embeddings", "vectors", "data"):
                    nested = value.get(nested_key)
                    if isinstance(nested, (list, tuple)):
                        candidates = nested
                        break
                if candidates is not None:
                    break
        if candidates is None and all(
            k in data for k in ("embedding", "vector")
        ):
            candidates = [data]
    elif isinstance(data, (list, tuple)):
        candidates = data
    if not isinstance(candidates, (list, tuple)):
        raise EmbeddingClientError(
            "embedding response did not contain a recognised vector list"
        )
    vectors: List[List[float]] = []
    for item in candidates:
        raw = item
        if isinstance(item, dict):
            raw = None
            for key in ("embedding", "vector", "values", "embeddings"):
                if key in item:
                    raw = item.get(key)
                    break
            if raw is None:
                raise EmbeddingClientError(
                    "embedding response item has no vector field"
                )
        if hasattr(raw, "tolist"):
            raw = raw.tolist()
        if not isinstance(raw, (list, tuple)):
            raise EmbeddingClientError(
                "embedding response vector is not a list of numbers"
            )
        try:
            numbers = [float(x) for x in raw]
        except (TypeError, ValueError) as exc:
            raise EmbeddingClientError(
                "embedding response vector contains non-numeric values"
            ) from exc
        if not numbers or not all(math.isfinite(x) for x in numbers):
            raise EmbeddingClientError(
                "embedding response vector is empty or non-finite"
            )
        vectors.append(numbers)
    if len(vectors) != expected_n:
        raise EmbeddingClientError(
            f"embedding response returned {len(vectors)} vectors for "
            f"{expected_n} texts"
        )
    dims = {len(v) for v in vectors}
    if len(dims) != 1:
        raise EmbeddingClientError(
            "embedding response vectors have inconsistent dimensions"
        )
    return vectors


class EmbeddingClient:
    """Cached embedding provider with endpoint-first, local-fallback logic.

    ``backend`` is one of ``auto``, ``forth`` or ``local_bge_m3``.  The
    resolved backend is stored in ``resolved_backend`` as
    ``"forth_embeddings_endpoint"`` or ``"local_bge_m3_fallback"``.
    Secrets are read from the environment and are never logged or returned.
    """

    def __init__(
        self,
        *,
        backend: str = "auto",
        model: Optional[str] = None,
        cache_path: Optional[Path] = None,
        batch_size: int = EMBEDDING_BATCH_SIZE,
        timeout: float = EMBEDDING_TIMEOUT_SECONDS,
        max_retries: int = EMBEDDING_MAX_RETRIES,
        workers: int = 1,
    ) -> None:
        backend = (backend or "auto").strip().lower()
        if backend not in ("auto", "forth", "local_bge_m3"):
            raise ValueError(
                "--embedding-backend must be auto, forth or local_bge_m3"
            )
        self.requested_backend = backend
        self.model_override = (model or "").strip() or None
        self.endpoint = FORTH_EMBEDDINGS_ENDPOINT
        if backend == "local_bge_m3":
            self.requested_models: List[str] = [
                self.model_override or LOCAL_FALLBACK_MODEL
            ]
            self.local_model_name = self.model_override or LOCAL_FALLBACK_MODEL
        else:
            self.requested_models = (
                [self.model_override]
                if self.model_override
                else list(FORTH_MODELS)
            )
            # For an auto/forth client the local fallback is always bge-m3.
            self.local_model_name = LOCAL_FALLBACK_MODEL
        self.cache_path = Path(cache_path) if cache_path else DEFAULT_CACHE_PATH
        self.batch_size = max(1, int(batch_size))
        self.timeout = float(timeout)
        self.max_retries = max(1, int(max_retries))
        self.workers = max(1, int(workers))

        self.token_configured = bool(
            os.environ.get(PANGAIA_EMBED_TOKEN_ENV, "").strip()
        )
        self.resolved_backend: Optional[str] = None
        self.resolved_model: Optional[str] = None
        self.fallback_reason: Optional[str] = None
        self.vector_dim: Optional[int] = None
        self._local_model: Any = None
        self._cache_lock = threading.RLock()
        self._cache: Dict[str, List[float]] = {}
        self._cache_entries_loaded = 0
        self._cache_load_error: Optional[str] = None
        self._stats = {
            "hits": 0,
            "misses": 0,
            "unique_texts": 0,
            "embedded_now": 0,
            "from_cache": 0,
            "cache_saves": 0,
            "remote_requests": 0,
            "remote_errors": 0,
        }
        self._load_cache()

    # -- cache ---------------------------------------------------------

    def _cache_key(self, model: str, text: str) -> str:
        return sha256_text(f"{model}|{text}")

    def _load_cache(self) -> None:
        path = self.cache_path
        if not path.exists():
            return
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            self._cache_load_error = f"{type(exc).__name__}: {exc}"
            return
        entries = raw.get("entries") if isinstance(raw, dict) else None
        if entries is None and isinstance(raw, dict):
            entries = raw  # tolerate a flat key -> vector file
        if not isinstance(entries, dict):
            self._cache_load_error = "cache entries are not a JSON object"
            return
        loaded = 0
        for key, value in entries.items():
            vector = value
            if isinstance(value, dict):
                vector = value.get("vector")
            if not isinstance(vector, list) or not vector:
                continue
            try:
                numbers = [float(x) for x in vector]
            except (TypeError, ValueError):
                continue
            if not all(math.isfinite(x) for x in numbers):
                continue
            dims = len(numbers)
            if self.vector_dim is None:
                self.vector_dim = dims
            elif self.vector_dim != dims:
                continue
            if len(self._cache) >= 200000:  # pragmatic memory guard
                break
            self._cache[str(key)] = numbers
            loaded += 1
        self._cache_entries_loaded = loaded

    def _save_cache(self) -> None:
        with self._cache_lock:
            # Keys are SHA-256(model|text), so the model is already bound to
            # each entry; values are plain vectors to keep the file compact.
            entries = dict(self._cache)
            payload = {
                "schema": "phase2-embedding-cache-v1",
                "updated_at_utc": utc_now_iso(),
                "entries": entries,
            }
            try:
                write_json_atomic(self.cache_path, payload)
                self._stats["cache_saves"] += 1
            except OSError:
                # Cache persistence is an optimisation; never fail metrics.
                pass

    # -- backend resolution -------------------------------------------

    def _get_local_model(self) -> Any:
        if self._local_model is not None:
            return self._local_model
        try:
            from talos_src.core.rag.embeddings import get_embedding_model
        except Exception as exc:  # pragma: no cover - environment-specific
            raise EmbeddingClientError(
                f"could not import local embedding module: {type(exc).__name__}: {exc}"
            ) from exc
        try:
            self._local_model = get_embedding_model(self.local_model_name)
        except Exception as exc:
            raise EmbeddingClientError(
                f"could not load local embedding model "
                f"{self.local_model_name!r}: {type(exc).__name__}: {exc}"
            ) from exc
        return self._local_model

    def _resolve_local(self, reason: Optional[str]) -> None:
        self.resolved_backend = "local_bge_m3_fallback"
        self.resolved_model = self.local_model_name
        self.fallback_reason = reason
        if self.vector_dim is None:
            try:
                from talos_src.core.rag.embeddings import (
                    known_embedding_dimension,
                )

                self.vector_dim = known_embedding_dimension(
                    self.local_model_name
                )
            except Exception:
                self.vector_dim = None

    # -- local embedding ----------------------------------------------

    @staticmethod
    def _validate_local_vectors(
        vectors: Any, texts: Sequence[str]
    ) -> List[List[float]]:
        if hasattr(vectors, "tolist"):
            vectors = vectors.tolist()
        if not isinstance(vectors, (list, tuple)) or len(vectors) != len(texts):
            raise EmbeddingClientError(
                "local embedding model returned an unexpected shape"
            )
        output: List[List[float]] = []
        for raw in vectors:
            if hasattr(raw, "tolist"):
                raw = raw.tolist()
            if not isinstance(raw, (list, tuple)) and not hasattr(raw, "__iter__"):
                raise EmbeddingClientError("local embedding vector is invalid")
            try:
                numbers = [float(x) for x in raw]
            except (TypeError, ValueError) as exc:
                raise EmbeddingClientError(
                    "local embedding vector contains non-numeric values"
                ) from exc
            if not numbers or not all(math.isfinite(x) for x in numbers):
                raise EmbeddingClientError(
                    "local embedding vector is empty or non-finite"
                )
            output.append(numbers)
        dims = {len(v) for v in output}
        if len(dims) > 1:
            raise EmbeddingClientError(
                "local embedding vectors have inconsistent dimensions"
            )
        return output

    def _embed_local_batch(self, texts: Sequence[str]) -> List[List[float]]:
        model = self._get_local_model()
        values = [str(text) for text in texts]
        try:
            if hasattr(model, "get_text_embedding_batch"):
                vectors = model.get_text_embedding_batch(
                    values, show_progress=False
                )
            else:
                vectors = [model.get_text_embedding(v) for v in values]
            return self._validate_local_vectors(vectors, values)
        except EmbeddingClientError:
            raise
        except Exception:
            # Fall back to one-at-a-time calls for models without batching.
            output: List[List[float]] = []
            for value in values:
                try:
                    vector = model.get_text_embedding(value)
                except Exception as exc:
                    raise EmbeddingClientError(
                        f"local embedding failed: {type(exc).__name__}: {exc}"
                    ) from exc
                output.extend(self._validate_local_vectors([vector], [value]))
            return output

    # -- remote embedding ---------------------------------------------

    @staticmethod
    def _auth_header_candidates(token: str) -> List[Tuple[str, str]]:
        candidates: List[Tuple[str, str]] = []
        spec = os.environ.get(PANGAIA_EMBED_AUTH_HEADER_ENV, "").strip()
        if spec:
            if ":" in spec:
                name, _, value = spec.partition(":")
                name = name.strip()
                value = value.strip()
                if "{token}" in value:
                    value = value.replace("{token}", token)
                elif name.lower() == "authorization":
                    if not value or value.lower() in ("bearer", "token"):
                        value = f"Bearer {token}"
                elif not value:
                    value = token
                if name:
                    candidates.append((name, value))
            else:
                name = spec
                value = f"Bearer {token}" if name.lower() == "authorization" else token
                candidates.append((name, value))
        for pair in (
            ("Authorization", f"Bearer {token}"),
            ("X-API-Key", token),
            ("api-key", token),
        ):
            if pair not in candidates:
                candidates.append(pair)
        return candidates

    def _http_post_json(
        self, payload: Dict[str, Any], headers: Dict[str, str]
    ) -> Tuple[int, str, Dict[str, str]]:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request_headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "talos-phase2-metrics-embedder/1.0",
        }
        request_headers.update(headers)
        request = urllib.request.Request(
            self.endpoint,
            data=body,
            headers=request_headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(
                request, timeout=self.timeout
            ) as response:
                text = response.read().decode("utf-8", errors="replace")
                return int(response.status), text, dict(response.headers)
        except urllib.error.HTTPError as exc:
            try:
                text = exc.read().decode("utf-8", errors="replace")
            except Exception:
                text = ""
            return int(exc.code), text, dict(exc.headers or {})

    @staticmethod
    def _retry_after_seconds(headers: Dict[str, str]) -> Optional[float]:
        for key, value in headers.items():
            if key.lower() == "retry-after":
                try:
                    seconds = float(value)
                    return max(0.0, min(seconds, 30.0))
                except (TypeError, ValueError):
                    return None
        return None

    def _request_remote_batch(
        self, model: str, texts: Sequence[str]
    ) -> List[List[float]]:
        token = os.environ.get(PANGAIA_EMBED_TOKEN_ENV, "").strip()
        if not token:
            raise EmbeddingClientError("PANGAIA_EMBED_TOKEN not set")
        payload = {"model": model, "texts": list(texts)}
        last_auth_error = "no auth header tried"
        for header_name, header_value in self._auth_header_candidates(token):
            last_status: Optional[int] = None
            for attempt in range(self.max_retries):
                try:
                    status, body, headers = self._http_post_json(
                        payload,
                        {header_name: header_value},
                    )
                except (urllib.error.URLError, TimeoutError, OSError) as exc:
                    last_status = None
                    reason = type(exc).__name__
                    if attempt + 1 < self.max_retries:
                        time.sleep(
                            EMBEDDING_RETRY_BASE_SECONDS * (2 ** attempt)
                        )
                        continue
                    raise EmbeddingClientError(
                        f"embedding endpoint network error: {reason}"
                    ) from exc
                if status == 200:
                    try:
                        data = json.loads(body)
                    except ValueError as exc:
                        raise EmbeddingClientError(
                            "embedding endpoint returned invalid JSON"
                        ) from exc
                    return _parse_embedding_vectors(data, len(texts))
                if status in (401, 403):
                    last_auth_error = f"HTTP {status}: {body[:200]}"
                    last_status = status
                    break  # try the next header format
                if status == 429 or 500 <= status < 600:
                    if attempt + 1 < self.max_retries:
                        wait = self._retry_after_seconds(headers)
                        if wait is None:
                            wait = EMBEDDING_RETRY_BASE_SECONDS * (2 ** attempt)
                        time.sleep(wait)
                        continue
                    raise EmbeddingClientError(
                        f"embedding endpoint HTTP {status} after "
                        f"{self.max_retries} attempts: {body[:200]}"
                    )
                raise EmbeddingClientError(
                    f"embedding endpoint HTTP {status}: {body[:200]}"
                )
            if last_status in (401, 403):
                continue
        raise EmbeddingClientError(
            f"embedding endpoint authentication failed ({last_auth_error})"
        )

    def _embed_remote_model(
        self, model: str, texts: Sequence[str]
    ) -> List[List[float]]:
        """Embed all ``texts`` with one remote model (resumable cache)."""
        results: Dict[str, List[float]] = {}
        missing: List[str] = []
        keys: Dict[str, str] = {}
        with self._cache_lock:
            for text in texts:
                key = self._cache_key(model, text)
                keys[text] = key
                cached = self._cache.get(key)
                if cached is not None:
                    results[text] = cached
                    self._stats["hits"] += 1
                else:
                    missing.append(text)
                    self._stats["misses"] += 1
        self._stats["from_cache"] += len(results)

        # Deduplicate missing texts while preserving order.
        unique_missing = list(dict.fromkeys(missing))
        if unique_missing:
            self._stats["unique_texts"] += len(unique_missing)
            batches = [
                unique_missing[i : i + self.batch_size]
                for i in range(0, len(unique_missing), self.batch_size)
            ]

            def handle_batch(batch: Sequence[str]) -> Tuple[List[str], List[List[float]]]:
                self._stats["remote_requests"] += 1
                vectors = self._request_remote_batch(model, batch)
                return list(batch), vectors

            batch_results: List[Tuple[List[str], List[List[float]]]] = []
            if self.workers > 1 and len(batches) > 1:
                with ThreadPoolExecutor(max_workers=self.workers) as pool:
                    futures = [pool.submit(handle_batch, b) for b in batches]
                    for future in as_completed(futures):
                        try:
                            batch_results.append(future.result())
                        except Exception:
                            self._stats["remote_errors"] += 1
                            raise
            else:
                try:
                    for batch in batches:
                        batch_results.append(handle_batch(batch))
                except Exception:
                    self._stats["remote_errors"] += 1
                    raise

            with self._cache_lock:
                for batch, vectors in batch_results:
                    for text, vector in zip(batch, vectors):
                        key = keys[text]
                        self._cache[key] = vector
                        results[text] = vector
                        self._stats["embedded_now"] += 1
                        if self.vector_dim is None:
                            self.vector_dim = len(vector)
                self._save_cache()
        if self.vector_dim is None:
            for vector in results.values():
                if vector:
                    self.vector_dim = len(vector)
                    break
        return [results[text] for text in texts]

    def _embed_remote(
        self, texts: Sequence[str]
    ) -> List[List[float]]:
        errors: List[str] = []
        for model in self.requested_models:
            try:
                vectors = self._embed_remote_model(model, texts)
                self.resolved_backend = "forth_embeddings_endpoint"
                self.resolved_model = model
                self.fallback_reason = None
                if self.vector_dim is None and vectors:
                    self.vector_dim = len(vectors[0])
                return vectors
            except EmbeddingClientError as exc:
                errors.append(f"{model}: {type(exc).__name__}: {exc}")
                continue
        raise EmbeddingClientError("; ".join(errors) or "no FORTH model tried")

    # -- public API ----------------------------------------------------

    def ensure_resolved(self) -> None:
        """Resolve the backend without embedding any text yet."""
        if self.resolved_backend is not None:
            return
        backend = self.requested_backend
        if backend == "local_bge_m3":
            self._resolve_local("--embedding-backend local_bge_m3 selected")
            return
        if backend == "forth":
            if not self.token_configured:
                raise EmbeddingClientError(
                    "PANGAIA_EMBED_TOKEN is not set; cannot use FORTH endpoint"
                )
            # Actual model resolution happens on first request; mark intent.
            return
        # auto
        if not self.token_configured:
            self._resolve_local("PANGAIA_EMBED_TOKEN not set")

    def _embed_local(
        self, texts: Sequence[str]
    ) -> List[List[float]]:
        model_name = self.local_model_name
        results: Dict[str, List[float]] = {}
        missing: List[str] = []
        keys: Dict[str, str] = {}
        with self._cache_lock:
            for text in texts:
                key = self._cache_key(model_name, text)
                keys[text] = key
                cached = self._cache.get(key)
                if cached is not None:
                    results[text] = cached
                    self._stats["hits"] += 1
                else:
                    missing.append(text)
                    self._stats["misses"] += 1
        self._stats["from_cache"] += len(results)
        unique_missing = list(dict.fromkeys(missing))
        if unique_missing:
            self._stats["unique_texts"] += len(unique_missing)
            batches = [
                unique_missing[i : i + self.batch_size]
                for i in range(0, len(unique_missing), self.batch_size)
            ]
            for batch in batches:
                vectors = self._embed_local_batch(batch)
                with self._cache_lock:
                    for text, vector in zip(batch, vectors):
                        self._cache[keys[text]] = vector
                        results[text] = vector
                        self._stats["embedded_now"] += 1
                        if self.vector_dim is None:
                            self.vector_dim = len(vector)
                    self._save_cache()
        if self.vector_dim is None:
            for vector in results.values():
                if vector:
                    self.vector_dim = len(vector)
                    break
        return [results[text] for text in texts]

    def embed_texts(self, texts: Sequence[str]) -> List[List[float]]:
        values = [str(text) for text in texts]
        if not values:
            return []
        self.ensure_resolved()
        if self.resolved_backend == "local_bge_m3_fallback":
            try:
                return self._embed_local(values)
            except EmbeddingClientError:
                raise
            except Exception as exc:
                raise EmbeddingClientError(
                    f"local embedding failed: {type(exc).__name__}: {exc}"
                ) from exc
        if self.requested_backend == "forth":
            if not self.token_configured:
                raise EmbeddingClientError(
                    "PANGAIA_EMBED_TOKEN is not set; cannot use FORTH endpoint"
                )
            try:
                return self._embed_remote(values)
            except EmbeddingClientError:
                raise
        # auto with a token: try the FORTH endpoint, then fall back locally.
        try:
            return self._embed_remote(values)
        except EmbeddingClientError as exc:
            self._resolve_local(
                "FORTH embeddings endpoint failed: "
                f"{type(exc).__name__}: {str(exc)[:300]}"
            )
            return self._embed_local(values)

    def embed_text(self, text: str) -> List[float]:
        vectors = self.embed_texts([text])
        return vectors[0] if vectors else []

    def cache_stats(self) -> Dict[str, Any]:
        return {
            "path": display_path(self.cache_path),
            "entries_loaded": self._cache_entries_loaded,
            "hits": self._stats["hits"],
            "misses": self._stats["misses"],
            "unique_texts": self._stats["unique_texts"],
            "embedded_now": self._stats["embedded_now"],
            "from_cache": self._stats["from_cache"],
            "entries_total": len(self._cache),
            "cache_saves": self._stats["cache_saves"],
            "remote_requests": self._stats["remote_requests"],
            "remote_errors": self._stats["remote_errors"],
            "load_error": self._cache_load_error,
        }

    def describe(self) -> Dict[str, Any]:
        backend = self.resolved_backend or (
            "local_bge_m3_fallback"
            if self.requested_backend == "local_bge_m3"
            or (self.requested_backend == "auto" and not self.token_configured)
            else "forth_embeddings_endpoint_pending"
        )
        model = self.resolved_model
        if model is None:
            if backend == "local_bge_m3_fallback":
                model = self.local_model_name
            elif self.requested_models:
                model = self.requested_models[0]
        return {
            "backend": backend,
            "embedding_backend": backend,
            "model": model,
            "requested_backend": self.requested_backend,
            "requested_endpoint": self.endpoint,
            "requested_models": list(self.requested_models),
            "token_configured": bool(self.token_configured),
            "fallback_reason": self.fallback_reason,
            "fallback_used": backend == "local_bge_m3_fallback",
            "vector_dim": self.vector_dim,
            "cache_stats": self.cache_stats(),
        }


class CallableEmbeddingProvider:
    """Adapt a user-supplied ``embed_fn`` (batch or single-text) for metrics."""

    def __init__(self, fn: Callable[..., Any]) -> None:
        self.fn = fn
        self._memo: Dict[str, List[float]] = {}

    @staticmethod
    def _normalize(result: Any, expected: int) -> Optional[List[List[float]]]:
        if hasattr(result, "tolist"):
            result = result.tolist()
        if not isinstance(result, (list, tuple)):
            return None
        if expected == 1 and result and isinstance(result[0], (int, float)):
            result = [result]
        if len(result) != expected:
            return None
        output: List[List[float]] = []
        for item in result:
            if hasattr(item, "tolist"):
                item = item.tolist()
            if not isinstance(item, (list, tuple)):
                return None
            try:
                numbers = [float(x) for x in item]
            except (TypeError, ValueError):
                return None
            if not numbers or not all(math.isfinite(x) for x in numbers):
                return None
            output.append(numbers)
        dims = {len(v) for v in output}
        if len(dims) != 1:
            return None
        return output

    def _call_single(self, text: str) -> List[float]:
        if text in self._memo:
            return self._memo[text]
        result = self.fn(text)
        normalized = self._normalize(result, 1)
        if normalized is None:
            raise ValueError("embed_fn returned an invalid vector for one text")
        self._memo[text] = normalized[0]
        return normalized[0]

    def embed_texts(self, texts: Sequence[str]) -> List[List[float]]:
        values = [str(text) for text in texts]
        if not values:
            return []
        if all(value in self._memo for value in values):
            return [self._memo[value] for value in values]
        batch_result: Optional[List[List[float]]] = None
        try:
            batch_result = self._normalize(self.fn(list(values)), len(values))
        except Exception:
            batch_result = None
        if batch_result is not None:
            for value, vector in zip(values, batch_result):
                self._memo[value] = vector
            return batch_result
        return [self._call_single(value) for value in values]

    def embed_text(self, text: str) -> List[float]:
        return self.embed_texts([text])[0]

    def describe(self) -> Dict[str, Any]:
        model = getattr(self.fn, "model", None) or getattr(
            self.fn, "__name__", "custom_embed_fn"
        )
        vector_dim = None
        for vector in self._memo.values():
            vector_dim = len(vector)
            break
        return {
            "backend": "custom_embed_fn",
            "embedding_backend": "custom_embed_fn",
            "model": str(model),
            "requested_backend": "custom_embed_fn",
            "requested_endpoint": None,
            "requested_models": [],
            "token_configured": False,
            "fallback_reason": None,
            "fallback_used": False,
            "vector_dim": vector_dim,
            "cache_stats": {
                "path": None,
                "entries_loaded": 0,
                "hits": 0,
                "misses": 0,
                "unique_texts": len(self._memo),
                "embedded_now": len(self._memo),
                "from_cache": 0,
                "entries_total": len(self._memo),
                "cache_saves": 0,
                "remote_requests": 0,
                "remote_errors": 0,
                "load_error": None,
            },
        }


def _coerce_provider(
    embed_fn: Any = None,
    embeddings: Any = None,
    embedding_client: Any = None,
) -> Optional[Any]:
    candidate = None
    if embed_fn is not None:
        candidate = embed_fn
    elif embeddings is not None:
        candidate = embeddings
    elif embedding_client is not None:
        candidate = embedding_client
    if candidate is None:
        return None
    if hasattr(candidate, "embed_texts"):
        return candidate
    if hasattr(candidate, "embed_text"):
        class _SingleTextAdapter:
            def __init__(self, obj: Any) -> None:
                self.obj = obj

            def embed_texts(self, texts: Sequence[str]) -> List[List[float]]:
                return [list(self.obj.embed_text(t)) for t in texts]

            def describe(self) -> Dict[str, Any]:
                if hasattr(self.obj, "describe"):
                    return self.obj.describe()
                return {
                    "backend": "custom_embedding_object",
                    "embedding_backend": "custom_embedding_object",
                    "model": getattr(self.obj, "model", None),
                    "requested_endpoint": None,
                    "requested_models": [],
                    "token_configured": False,
                    "fallback_reason": None,
                    "vector_dim": None,
                    "cache_stats": {},
                }

        return _SingleTextAdapter(candidate)
    if callable(candidate):
        return CallableEmbeddingProvider(candidate)
    raise TypeError(
        "embed_fn/embeddings must be callable or expose embed_texts/embed_text"
    )


def compute_rationale_similarities(
    masked_pairs: Sequence[Dict[str, Any]],
    provider: Any,
) -> Tuple[Dict[str, float], Optional[str], int]:
    """Return ``({question_id: cosine}, error_or_none, n_texts)``."""
    targets: List[Tuple[str, str, str]] = []
    texts: List[str] = []
    for pair in masked_pairs:
        qid = _pair_question_id(pair)
        rationale = str(pair.get("rationale") or "").strip()
        evidence = str(pair.get("evidence") or "").strip()
        if qid is None or not rationale or not evidence:
            continue
        targets.append((qid, rationale, evidence))
        texts.append(rationale)
        texts.append(evidence)
    if not targets:
        return {}, None, 0
    unique_texts = list(dict.fromkeys(texts))
    try:
        vectors = provider.embed_texts(unique_texts)
        if not isinstance(vectors, (list, tuple)) or len(vectors) != len(unique_texts):
            raise ValueError(
                "embedding provider returned a mismatched number of vectors"
            )
    except Exception as exc:  # noqa: BLE001 - metrics must stay robust
        return {}, f"{type(exc).__name__}: {str(exc)[:300]}", len(unique_texts)
    vector_by_text: Dict[str, List[float]] = {}
    for text, vector in zip(unique_texts, vectors):
        normalized = vector
        if hasattr(normalized, "tolist"):
            normalized = normalized.tolist()
        vector_by_text[text] = list(normalized)
    similarities: Dict[str, float] = {}
    for qid, rationale, evidence in targets:
        sim = cosine_similarity(
            vector_by_text.get(rationale), vector_by_text.get(evidence)
        )
        if sim is not None:
            similarities[qid] = sim
    return similarities, None, len(unique_texts)


# ---------------------------------------------------------------------------
# Full-matrix metrics (only when mode == "full_matrix" rows exist)
# ---------------------------------------------------------------------------


def _dedupe_full_matrix_rows(
    full_rows: Sequence[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], int]:
    seen: set = set()
    out: List[Dict[str, Any]] = []
    duplicates = 0
    for row in full_rows:
        qid = row.get("question_id")
        source = row.get("source_leader")
        target = row.get("target_twin")
        key = (str(qid), str(source), str(target))
        if key in seen:
            duplicates += 1
            continue
        seen.add(key)
        out.append(row)
    return out, duplicates


def _full_row_supported(row: Dict[str, Any]) -> Tuple[bool, Optional[float]]:
    vote = str(row.get("vote") or "").strip().upper()
    stance_raw = row.get("stance")
    stance = as_float(stance_raw) if stance_raw is not None else None
    supported = vote != "UNSUPPORTED" and stance is not None
    return supported, stance


def compute_full_matrix_metrics(
    extracted_rows: Sequence[Dict[str, Any]],
    vote_rows: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Compute the 6x6 grounding matrix, top-1 nearest-neighbour accuracy and
    pairwise MAE matrix when ``full_matrix`` vote rows are present.

    Definitions:
    - Grounding cell ``(source, target)`` = 100 * supported / total over
      full-matrix rows with that source leader and target twin, where
      supported means ``vote != "UNSUPPORTED"`` and a numeric stance.
    - Question-level top-1: for each sampled question with a numeric
      ``real_stance``, the nearest twin is the supported twin with the smallest
      ``|twin_stance - real_stance|`` (ties broken by LEADERS order);
      accuracy is the fraction of questions where the nearest twin is the
      source leader.
    - Profile-level top-1: for each source leader, mean absolute error to each
      target twin across supported sampled pairs; nearest twin is the argmin
      (ties broken by LEADERS order); accuracy is the fraction of source
      leaders whose nearest twin is themselves.
    """
    full_rows = [
        row
        for row in vote_rows
        if isinstance(row, dict)
        and str(row.get("mode") or "").strip() == "full_matrix"
    ]
    if not full_rows:
        return {
            "available": False,
            "rows": 0,
            "reason": (
                "no full_matrix vote rows present in twin_votes.jsonl "
                "(self_only only was executed)"
            ),
        }

    extracted_by_qid: Dict[str, Dict[str, Any]] = {}
    for row in extracted_rows:
        if isinstance(row, dict) and row.get("question_id") is not None:
            extracted_by_qid[str(row["question_id"])] = row

    full_rows, duplicate_count = _dedupe_full_matrix_rows(full_rows)
    row_order = list(LEADERS)
    col_order = list(LEADERS)

    # -- 6x6 cross-leader grounding matrix -----------------------------
    cell_rows: Dict[Tuple[str, str], List[Dict[str, Any]]] = {
        (source, target): []
        for source in row_order
        for target in col_order
    }
    extra_sources: set = set()
    extra_targets: set = set()
    for row in full_rows:
        source = str(row.get("source_leader") or "")
        target = str(row.get("target_twin") or "")
        if source not in LEADERS:
            extra_sources.add(source)
        if target not in LEADERS:
            extra_targets.add(target)
        if (source, target) in cell_rows:
            cell_rows[(source, target)].append(row)
    if extra_sources:
        row_order.extend(sorted(extra_sources))
    if extra_targets:
        col_order.extend(sorted(extra_targets))

    matrix_pct: Dict[str, Dict[str, Optional[float]]] = {}
    matrix_counts: Dict[str, Dict[str, Dict[str, int]]] = {}
    total_counts: Dict[str, Dict[str, int]] = {}
    supported_counts: Dict[str, Dict[str, int]] = {}
    for source in row_order:
        matrix_pct[source] = {}
        matrix_counts[source] = {}
        total_counts[source] = {}
        supported_counts[source] = {}
        for target in col_order:
            rows = cell_rows.get((source, target), [])
            total = len(rows)
            supported = 0
            vote_unsupported = 0
            null_stance = 0
            for row in rows:
                ok, stance = _full_row_supported(row)
                if ok:
                    supported += 1
                else:
                    if str(row.get("vote") or "").strip().upper() == "UNSUPPORTED":
                        vote_unsupported += 1
                    if stance is None and str(
                        row.get("vote") or ""
                    ).strip().upper() != "UNSUPPORTED":
                        null_stance += 1
            pct = round_or_none(100.0 * supported / total) if total else None
            matrix_pct[source][target] = pct
            matrix_counts[source][target] = {
                "total": total,
                "supported": supported,
                "unsupported": total - supported,
                "vote_unsupported": vote_unsupported,
                "null_stance": null_stance,
            }
            total_counts[source][target] = total
            supported_counts[source][target] = supported

    # -- Question-level top-1 nearest-neighbour twin -------------------
    rows_by_qid: Dict[str, List[Dict[str, Any]]] = {}
    for row in full_rows:
        qid = str(row.get("question_id") or "")
        rows_by_qid.setdefault(qid, []).append(row)
    sampled_qids = sorted(rows_by_qid)

    question_details: Dict[str, Dict[str, Any]] = {}
    question_correct = 0
    question_scored = 0
    per_source_question: Dict[str, Dict[str, Any]] = {
        leader: {"n_questions": 0, "n_correct": 0}
        for leader in LEADERS
    }
    for qid in sampled_qids:
        rows = rows_by_qid[qid]
        question = extracted_by_qid.get(qid) or {}
        source = str(
            question.get("source_leader")
            or rows[0].get("source_leader")
            or ""
        )
        real = as_float(question.get("real_stance"))
        if real is None:
            for row in rows:
                candidate = as_float(row.get("real_stance"))
                if candidate is not None:
                    real = candidate
                    break
        if real is None:
            question_details[qid] = {
                "source_leader": source,
                "real_stance": None,
                "nearest_twin": None,
                "nearest_distance": None,
                "correct": None,
                "reason": "missing real_stance",
            }
            continue
        stances_by_target: Dict[str, float] = {}
        for row in rows:
            target = str(row.get("target_twin") or "")
            ok, stance = _full_row_supported(row)
            if ok and stance is not None and target not in stances_by_target:
                stances_by_target[target] = stance
        targets_in_order = [t for t in LEADERS if t in stances_by_target]
        targets_in_order.extend(
            sorted(t for t in stances_by_target if t not in LEADERS)
        )
        if not targets_in_order:
            question_details[qid] = {
                "source_leader": source,
                "real_stance": real,
                "nearest_twin": None,
                "nearest_distance": None,
                "correct": None,
                "reason": "no supported twin stances",
            }
            continue
        nearest: Optional[str] = None
        nearest_distance: Optional[float] = None
        for target in targets_in_order:
            distance = abs(stances_by_target[target] - real)
            if nearest is None or (
                nearest_distance is not None and distance < nearest_distance
            ):
                nearest = target
                nearest_distance = distance
        correct = nearest == source
        question_scored += 1
        if correct:
            question_correct += 1
        per_source_question.setdefault(
            source, {"n_questions": 0, "n_correct": 0}
        )
        per_source_question[source]["n_questions"] += 1
        if correct:
            per_source_question[source]["n_correct"] += 1
        question_details[qid] = {
            "source_leader": source,
            "theme": question.get("theme") or rows[0].get("theme"),
            "real_stance": round_or_none(real, 6),
            "nearest_twin": nearest,
            "nearest_distance": round_or_none(nearest_distance, 6),
            "correct": bool(correct),
            "n_supported_twins": len(stances_by_target),
        }

    question_accuracy = (
        question_correct / question_scored if question_scored else None
    )
    per_source_question_out: Dict[str, Dict[str, Any]] = {}
    for leader in _ordered_groups(per_source_question, LEADERS):
        stats = per_source_question.get(leader, {"n_questions": 0, "n_correct": 0})
        n_q = int(stats["n_questions"])
        n_c = int(stats["n_correct"])
        per_source_question_out[leader] = {
            "n_questions": n_q,
            "n_correct": n_c,
            "accuracy": round_or_none(n_c / n_q) if n_q else None,
            "accuracy_pct": round_or_none(100.0 * n_c / n_q) if n_q else None,
        }

    # -- Profile-level top-1 nearest-neighbour twin --------------------
    profile_mae: Dict[str, Dict[str, Optional[float]]] = {}
    profile_counts: Dict[str, Dict[str, int]] = {}
    profile_supported_sum: Dict[str, Dict[str, float]] = {}
    nearest_twin_by_source: Dict[str, Optional[str]] = {}
    profile_per_source: Dict[str, Dict[str, Any]] = {}
    profile_correct = 0
    profile_evaluated = 0
    for source in LEADERS:
        profile_mae[source] = {}
        profile_counts[source] = {}
        profile_supported_sum[source] = {}
        for target in LEADERS:
            abs_sum = 0.0
            count = 0
            for row in full_rows:
                if str(row.get("source_leader") or "") != source:
                    continue
                if str(row.get("target_twin") or "") != target:
                    continue
                qid = str(row.get("question_id") or "")
                question = extracted_by_qid.get(qid) or {}
                real = as_float(question.get("real_stance"))
                if real is None:
                    real = as_float(row.get("real_stance"))
                ok, stance = _full_row_supported(row)
                if real is None or not ok or stance is None:
                    continue
                abs_sum += abs(real - stance)
                count += 1
            profile_counts[source][target] = count
            profile_supported_sum[source][target] = abs_sum
            profile_mae[source][target] = (
                round_or_none(abs_sum / count) if count else None
            )
            # Make the raw value available for rank selection below.
            profile_supported_sum[source][target] = abs_sum
        nearest: Optional[str] = None
        nearest_mae: Optional[float] = None
        for target in LEADERS:
            count = profile_counts[source][target]
            if not count:
                continue
            mae_value = profile_supported_sum[source][target] / count
            if nearest is None or (
                nearest_mae is not None and mae_value < nearest_mae
            ):
                nearest = target
                nearest_mae = mae_value
        nearest_twin_by_source[source] = nearest
        correct = nearest == source if nearest is not None else None
        if nearest is not None:
            profile_evaluated += 1
            if correct:
                profile_correct += 1
        total_pairs = sum(profile_counts[source].values())
        profile_per_source[source] = {
            "nearest_twin": nearest,
            "correct": correct,
            "mean_abs_error": round_or_none(nearest_mae),
            "n_supported_pairs": int(total_pairs),
            "per_target_mae": profile_mae[source],
            "per_target_counts": profile_counts[source],
        }
    profile_accuracy = (
        profile_correct / profile_evaluated if profile_evaluated else None
    )

    return {
        "available": True,
        "rows": len(full_rows),
        "duplicate_rows_skipped": duplicate_count,
        "n_sampled_questions": len(sampled_qids),
        "row_order": row_order,
        "col_order": col_order,
        "cross_leader_grounding_pct": matrix_pct,
        "cross_leader_counts": matrix_counts,
        "matrix_pct": matrix_pct,
        "matrix_counts": matrix_counts,
        "cross_leader_total_counts": total_counts,
        "cross_leader_supported_counts": supported_counts,
        "top1_nearest_neighbor": {
            "definition": (
                "Question-level: fraction of sampled questions whose nearest "
                "supported twin (argmin |twin_stance - real_stance|, ties by "
                "row_order) is the source leader. Profile-level: fraction of "
                "source leaders whose argmin mean-absolute-error twin across "
                "supported sampled pairs is themselves."
            ),
            "top1_question_accuracy": round_or_none(question_accuracy),
            "top1_question_accuracy_pct": round_or_none(
                100.0 * question_accuracy
            )
            if question_accuracy is not None
            else None,
            "n_questions": question_scored,
            "n_questions_correct": question_correct,
            "question_level": {
                "accuracy": round_or_none(question_accuracy),
                "accuracy_pct": round_or_none(100.0 * question_accuracy)
                if question_accuracy is not None
                else None,
                "n_questions": question_scored,
                "n_correct": question_correct,
                "per_source_leader": per_source_question_out,
                "details": question_details,
            },
            "top1_profile_accuracy": round_or_none(profile_accuracy),
            "top1_profile_accuracy_pct": round_or_none(
                100.0 * profile_accuracy
            )
            if profile_accuracy is not None
            else None,
            "n_leaders": profile_evaluated,
            "n_leaders_correct": profile_correct,
            "nearest_twin_by_source": nearest_twin_by_source,
            "profile_level": {
                "accuracy": round_or_none(profile_accuracy),
                "accuracy_pct": round_or_none(100.0 * profile_accuracy)
                if profile_accuracy is not None
                else None,
                "n_leaders": profile_evaluated,
                "n_correct": profile_correct,
                "nearest_twin_by_source": nearest_twin_by_source,
                "per_source": profile_per_source,
            },
        },
        "pairwise_mae": profile_mae,
        "pairwise_mae_counts": profile_counts,
    }


# ---------------------------------------------------------------------------
# Orchestrating compute_metrics
# ---------------------------------------------------------------------------


def compute_metrics(
    extracted_rows: Sequence[Dict[str, Any]],
    vote_rows: Sequence[Dict[str, Any]],
    embed_fn: Any = None,
    *,
    embeddings: Any = None,
    embedding_client: Any = None,
    limit: Optional[int] = None,
) -> Dict[str, Any]:
    """Compute all self-evaluation metrics (and full-matrix if present).

    ``embed_fn`` may be a callable (batch list-of-texts or single text) or an
    object exposing ``embed_texts`` / ``embed_text``.  ``embeddings`` and
    ``embedding_client`` are keyword aliases.  When no embedding provider is
    supplied, rationale similarity is skipped (null mean, n=0) rather than
    loading a model implicitly.  The CLI passes an :class:`EmbeddingClient`.
    """
    extracted = [row for row in extracted_rows if isinstance(row, dict)]
    votes = [row for row in vote_rows if isinstance(row, dict)]
    limit_applied = None
    if limit is not None:
        try:
            limit_int = int(limit)
        except (TypeError, ValueError):
            limit_int = None
        if limit_int is not None and limit_int >= 0:
            extracted = extracted[:limit_int]
            limit_applied = limit_int
            allowed_qids = {
                str(row.get("question_id") or "").strip()
                for row in extracted
            }
            votes = [
                row
                for row in votes
                if str(row.get("question_id") or "").strip() in allowed_qids
            ]

    provider = _coerce_provider(
        embed_fn=embed_fn,
        embeddings=embeddings,
        embedding_client=embedding_client,
    )

    pairs = build_self_pairs(extracted, votes)
    masked_pairs = [
        pair for pair in pairs if classify_pair(pair) == "masked"
    ]

    similarity_by_qid: Dict[str, float] = {}
    similarity_error: Optional[str] = None
    embedded_text_count = 0
    if provider is not None:
        (
            similarity_by_qid,
            similarity_error,
            embedded_text_count,
        ) = compute_rationale_similarities(masked_pairs, provider)
    else:
        similarity_error = None

    all_bundle = _bundle_from_pairs(pairs, similarity_by_qid)
    polarity_present = any(
        str(row.get("polarity") or "").strip().lower() in POLARITIES
        for row in extracted
    )
    if polarity_present:
        positive_pairs = [
            pair for pair in pairs
            if str(pair.get("polarity") or "").strip().lower() == "positive"
        ]
        negative_pairs = [
            pair for pair in pairs
            if str(pair.get("polarity") or "").strip().lower() == "negative"
        ]
        positive_bundle = _bundle_from_pairs(positive_pairs, similarity_by_qid)
        negative_bundle = _bundle_from_pairs(negative_pairs, similarity_by_qid)
        positive_snapshot = _framing_snapshot(positive_bundle["overall"])
        negative_snapshot = _framing_snapshot(negative_bundle["overall"])
        delta_keys = (
            "weighted_mae", "d_w", "unweighted_mae",
            "polarity_agreement_pct", "coverage_pct",
            "unsupported_rate_pct", "rationale_similarity_mean",
        )
        framing_shift = {
            "positive": positive_snapshot,
            "negative": negative_snapshot,
            "delta_negative_minus_positive": {
                key: _numeric_delta(
                    negative_snapshot.get(key), positive_snapshot.get(key)
                )
                for key in delta_keys
            },
            "delta_definition": (
                "delta_negative_minus_positive = negative(q-) value minus "
                "positive(q+) value; positive MAE delta means the negative "
                "phrasing worsened error; positive similarity delta means "
                "the negative rationale is closer to real evidence."
            ),
        }
        by_polarity: Dict[str, Any] = {
            "available": True,
            "positive": positive_bundle,
            "negative": negative_bundle,
            "framing_shift": framing_shift,
        }
        polarity_flip = compute_polarity_flip_metrics(extracted, votes)
        # Backward-compatible top-level blocks describe the positive (q+)
        # battery; by_polarity carries both batteries and their shift.
        overall = positive_bundle["overall"]
        by_leader = positive_bundle["by_leader"]
        by_theme = positive_bundle["by_theme"]
    else:
        overall = all_bundle["overall"]
        by_leader = all_bundle["by_leader"]
        by_theme = all_bundle["by_theme"]
        by_polarity = {"available": False, "reason": "no polarity-tagged rows"}
        polarity_flip = {
            "available": False,
            "reason": "no polarity-tagged rows",
        }

    full_matrix = compute_full_matrix_metrics(extracted, votes)

    if provider is None:
        embedding_meta: Dict[str, Any] = {
            "backend": "disabled",
            "embedding_backend": "disabled",
            "model": None,
            "requested_backend": "disabled",
            "requested_endpoint": FORTH_EMBEDDINGS_ENDPOINT,
            "requested_models": list(FORTH_MODELS),
            "token_configured": bool(
                os.environ.get(PANGAIA_EMBED_TOKEN_ENV, "").strip()
            ),
            "fallback_reason": (
                "embeddings disabled (--no-embeddings or no embed_fn provided)"
            ),
            "fallback_used": False,
            "vector_dim": None,
            "cache_stats": {},
        }
    elif hasattr(provider, "describe"):
        embedding_meta = provider.describe()
    else:
        embedding_meta = {
            "backend": "custom_embedding_object",
            "embedding_backend": "custom_embedding_object",
            "model": None,
            "requested_endpoint": None,
            "requested_models": [],
            "token_configured": False,
            "fallback_reason": None,
            "fallback_used": False,
            "vector_dim": None,
            "cache_stats": {},
        }
    embedding_meta = dict(embedding_meta)
    embedding_meta["rationale_similarity_error"] = similarity_error
    embedding_meta["embedded_text_count"] = int(embedded_text_count)

    return {
        "overall": overall,
        "by_leader": by_leader,
        "by_theme": by_theme,
        "by_polarity": by_polarity,
        "polarity_flip": polarity_flip,
        "full_matrix": full_matrix,
        "embeddings": embedding_meta,
        "pair_counts": {
            "extracted_rows_evaluated": len(extracted),
            "vote_rows_evaluated": len(votes),
            "self_pairs": len(pairs),
            "masked_pairs": len(masked_pairs),
            "extracted_without_self_vote": len(extracted) - len(pairs),
            "limit_applied": limit_applied,
            "polarity_rows": sum(
                1 for row in extracted
                if str(row.get("polarity") or "").strip().lower() in POLARITIES
            ),
        },
    }


# ---------------------------------------------------------------------------
# Definitions, caveats and summary assembly
# ---------------------------------------------------------------------------


def build_definitions() -> Dict[str, Any]:
    return {
        "self_pair": (
            "An extracted question joined with the twin_votes row whose "
            "target_twin equals the question's source_leader. When both "
            "self_only and full_matrix own-twin rows exist, self_only is "
            "preferred; each question contributes at most one pair."
        ),
        "eligible_denominator": (
            "n_total is the number of eligible self pairs: extracted "
            "questions that have a self vote row. For the live run every "
            "extracted question has a self_only vote, so n_total equals the "
            "173 extracted questions."
        ),
        "coverage_pct": (
            "100 * n_masked / n_total, where n_masked counts pairs with a "
            "non-UNSUPPORTED vote and numeric real and twin stances."
        ),
        "supported_coverage_pct": (
            "Alias of coverage_pct (the share of eligible self pairs that "
            "have a supported numeric twin stance)."
        ),
        "masking": (
            "Pairs where vote == 'UNSUPPORTED' OR real_stance is null OR "
            "twin_stance is null are masked out and never imputed as 0 or "
            "NEUTRAL. Counts are partitioned into n_masked, n_unsupported "
            "(vote == UNSUPPORTED) and n_null_excluded (not UNSUPPORTED but "
            "a missing/non-numeric stance); the three sum to n_total."
        ),
        "weighted_mae": (
            "d_w = sum_i(w_i * |real_stance_i - twin_stance_i|) / sum_i(w_i) "
            "over masked pairs; w_i = ideological_salience from the "
            "extracted question (fallback 1.0 only if missing/invalid). "
            "Null when no masked pair exists."
        ),
        "unweighted_mae": (
            "Mean absolute stance error over masked pairs without salience "
            "weighting."
        ),
        "polarity_agreement_pct": (
            "100 * same_sign / polarity_n over masked pairs excluding "
            "neutral items (real_stance == 0, twin_stance == 0, or vote == "
            "'NEUTRAL' within tolerance 1e-9). Same-sign means both stances "
            "are strictly positive or both strictly negative. Null when "
            "polarity_n == 0."
        ),
        "polarity_n": "Number of masked, non-neutral pairs in the polarity denominator.",
        "rationale_similarity_mean": (
            "Mean cosine similarity between the twin's rationale and the real "
            "politician's verbatim evidence over masked pairs with non-empty "
            "both texts and non-zero embedding vectors. Skipped pairs are not "
            "counted; rationale_similarity_n is the number of scored pairs."
        ),
        "embeddings": (
            "Requested local FORTH endpoint "
            f"{FORTH_EMBEDDINGS_ENDPOINT} with models {FORTH_MODELS}. "
            "Token is read from PANGAIA_EMBED_TOKEN (never logged). When the "
            "token is absent or the endpoint is unavailable, the client falls "
            "back to local BAAI/bge-m3 via src.core.rag.embeddings and records "
            "the fallback in the embeddings block."
        ),
        "full_matrix_grounding_pct": (
            "When full_matrix rows exist: for each (source_leader, "
            "target_twin) cell, 100 * supported / total where supported "
            "means vote != 'UNSUPPORTED' and numeric stance. Null if the "
            "cell has zero observations."
        ),
        "full_matrix_top1_question_accuracy": (
            "Fraction of sampled full-matrix questions (with numeric real "
            "stance and at least one supported twin stance) whose nearest "
            "twin by |twin_stance - real_stance| equals the source leader. "
            "Ties are broken deterministically by LEADERS row order."
        ),
        "full_matrix_top1_profile_accuracy": (
            "Fraction of source leaders whose profile-level nearest twin "
            "(argmin mean absolute error across supported sampled pairs, "
            "ties broken by LEADERS order) equals the source leader."
        ),
        "polarity_flip_rate_pct": (
            "Polarity-Flip experiment metric: percentage of VALID pairs where "
            "vote(q+) == vote(q-), e.g. voting YES to both phrasings "
            "(acquiescence/yes-bias). A valid pair requires both q+ and q- to "
            "have an own-leader vote with a non-UNSUPPORTED vote and numeric "
            "stance; UNSUPPORTED/null pairs are excluded, never imputed as "
            "NEUTRAL/0. See polarity_flip section."
        ),
        "signed_consistency_pct": (
            "Percentage of valid pairs where |stance(q+) + stance(q-)| <= "
            f"{POLARITY_TOLERANCE} (signed consistency tolerance)."
        ),
        "framing_shift": (
            "Side-by-side positive (q+) vs negative (q-) battery metrics "
            "(MAE d_w, same-sign polarity agreement, coverage/UNSUPPORTED "
            "rate, rationale-evidence cosine similarity) and delta "
            "negative-minus-positive. by_leader/by_theme/overall at top "
            "level describe the positive (q+) battery when polarity-tagged "
            "rows are present; by_polarity holds both batteries."
        ),
        "top_level_scope": (
            "positive (q+) battery when polarity-tagged rows are present "
            "(by_polarity.positive/negative hold both)."
        ),
        "rounding": f"Floats rounded to {ROUND_DIGITS} decimal places.",
    }


def build_caveats(
    overall: Dict[str, Any],
    by_leader: Dict[str, Dict[str, Any]],
    by_theme: Dict[str, Dict[str, Any]],
    full_matrix: Dict[str, Any],
    embedding_meta: Dict[str, Any],
) -> List[str]:
    caveats: List[str] = []
    backend = embedding_meta.get("backend")
    if backend == "local_bge_m3_fallback":
        reason = embedding_meta.get("fallback_reason") or "token not configured"
        caveats.append(
            "Embeddings backend is local_bge_m3_fallback (BAAI/bge-m3), not "
            f"the requested FORTH endpoint models {FORTH_MODELS}; reason: "
            f"{reason}. Rationale similarity values therefore reflect "
            "bge-m3, not nvidia/llama-nemotron-embed-1b-v2 or "
            "nomic-ai/nomic-embed-text-v2-moe."
        )
    elif backend == "disabled":
        caveats.append(
            "Rationale similarity was disabled (no embedding provider); "
            "rationale_similarity_mean is null and rationale_similarity_n is 0."
        )
    elif embedding_meta.get("rationale_similarity_error"):
        caveats.append(
            "Rationale similarity embedding failed: "
            f"{embedding_meta['rationale_similarity_error']}; similarity "
            "metrics are null/partial."
        )
    if not full_matrix.get("available"):
        caveats.append(
            "twin_votes.jsonl contains only self_only rows; full_matrix "
            "metrics (6x6 cross-leader grounding, top-1 nearest-neighbour "
            "twin accuracy, pairwise MAE) are unavailable and not reported "
            "as zero."
        )
    n_unsupported = overall.get("n_unsupported", 0)
    n_total = overall.get("n_total", 0)
    if n_unsupported:
        caveats.append(
            f"{n_unsupported}/{n_total} self pairs are UNSUPPORTED (null "
            f"stance) and are excluded from d_w, polarity and similarity; "
            f"effective coverage is {overall.get('coverage_pct')}%."
        )
    low_coverage = [
        f"{leader} ({stats.get('n_masked')}/{stats.get('n_total')}, "
        f"{stats.get('n_unsupported')} unsupported)"
        for leader, stats in by_leader.items()
        if stats.get("n_total") and stats.get("coverage_pct") is not None
        and stats["coverage_pct"] < 75.0
    ]
    if low_coverage:
        caveats.append(
            "Lower-coverage leader slices (smaller RAG evidence or stricter "
            "retrieval gate): " + "; ".join(low_coverage) + "."
        )
    small_n = [
        f"{theme} (n_total={stats.get('n_total')}, "
        f"polarity_n={stats.get('polarity_n')})"
        for theme, stats in by_theme.items()
        if stats.get("n_total", 0) and stats.get("n_total", 0) < 20
    ]
    if small_n:
        caveats.append(
            "Small theme denominators limit stability: " + "; ".join(small_n)
            + "."
        )
    caveats.append(
        "UNSUPPORTED is a distinct outcome (insufficient pre-cutoff RAG "
        "evidence) and is never imputed as NEUTRAL or 0; polarity agreement "
        "excludes neutral items and uses only the remaining overlap."
    )
    caveats.append(
        "Self-evaluation pairs compare each twin only against its own real "
        "leader's stance (self_only); they do not measure cross-leader "
        "discrimination unless full_matrix rows are present."
    )
    caveats.append(
        "All texts are preserved verbatim in Greek; cutoff is pre-2023-05-10."
    )
    caveats.append(
        "Polarity-flip experiment: top-level overall/by_leader/by_theme "
        "describe the positive (q+) battery; by_polarity contains both q+ "
        "and q- batteries and the framing-shift deltas. UNSUPPORTED/null "
        "pairs are excluded from valid-pair polarity-flip and signed-"
        "consistency denominators, never treated as NEUTRAL/0."
    )
    return caveats


def build_summary(
    metrics: Dict[str, Any],
    *,
    extracted_path: Path,
    votes_path: Path,
    extracted_rows_loaded: int,
    extracted_sha256: str,
    votes_rows_loaded: int,
    votes_sha256: str,
    votes_modes_loaded: Dict[str, int],
    limit: Optional[int],
) -> Dict[str, Any]:
    full_matrix = metrics["full_matrix"]
    summary: Dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "generated_at_utc": utc_now_iso(),
        "inputs": {
            "extracted_questions": {
                "path": display_path(extracted_path),
                "sha256": extracted_sha256,
                "rows": int(extracted_rows_loaded),
                "rows_evaluated": int(
                    metrics.get("pair_counts", {}).get(
                        "extracted_rows_evaluated", extracted_rows_loaded
                    )
                ),
            },
            "twin_votes": {
                "path": display_path(votes_path),
                "sha256": votes_sha256,
                "rows": int(votes_rows_loaded),
                "modes": dict(votes_modes_loaded),
                "rows_evaluated": int(
                    metrics.get("pair_counts", {}).get(
                        "vote_rows_evaluated", votes_rows_loaded
                    )
                ),
            },
            "limit_applied": limit,
            "pair_counts": metrics.get("pair_counts", {}),
        },
        "embeddings": metrics["embeddings"],
        "overall": metrics["overall"],
        "by_leader": metrics["by_leader"],
        "by_theme": metrics["by_theme"],
        "top_level_scope": (
            "positive" if metrics.get("by_polarity", {}).get("available")
            else "all_rows"
        ),
        "by_polarity": metrics.get("by_polarity"),
        "polarity_flip": metrics.get("polarity_flip"),
        "full_matrix": full_matrix,
        "definitions": build_definitions(),
        "caveats": build_caveats(
            metrics["overall"],
            metrics["by_leader"],
            metrics["by_theme"],
            full_matrix,
            metrics["embeddings"],
        ),
    }
    errors = validate_summary_metrics(summary)
    if errors:
        raise ValueError("summary validation failed: " + "; ".join(errors[:5]))
    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Phase 2/3 digital-twin evaluation metrics engine: masked "
            "salience-weighted MAE, same-sign polarity agreement, coverage, "
            "rationale-evidence similarity and optional full-matrix metrics."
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
        "--output",
        default=str(DEFAULT_OUTPUT_PATH),
        help="Path for summary_metrics.json",
    )
    parser.add_argument(
        "--embedding-backend",
        choices=("auto", "forth", "local_bge_m3"),
        default="auto",
        help=(
            "auto: use FORTH endpoint if PANGAIA_EMBED_TOKEN is set, else "
            "local bge-m3; forth: require endpoint; local_bge_m3: local only"
        ),
    )
    parser.add_argument(
        "--embedding-model",
        default=None,
        help=(
            "Override embedding model (FORTH primary model, or local model "
            "when --embedding-backend local_bge_m3)"
        ),
    )
    parser.add_argument(
        "--cache",
        default=str(DEFAULT_CACHE_PATH),
        help="Path to embedding_cache.json",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Parallel workers for remote embedding batches (default 1)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional limit on extracted questions (smoke runs)",
    )
    parser.add_argument(
        "--no-embeddings",
        action="store_true",
        help="Skip rationale-evidence similarity embeddings",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parse_args(argv)
    extracted_path = Path(args.extracted).expanduser()
    if not extracted_path.is_absolute():
        extracted_path = (PROJECT_ROOT / extracted_path).resolve()
    votes_path = Path(args.votes).expanduser()
    if not votes_path.is_absolute():
        votes_path = (PROJECT_ROOT / votes_path).resolve()
    output_path = Path(args.output).expanduser()
    if not output_path.is_absolute():
        output_path = (PROJECT_ROOT / output_path).resolve()
    cache_path = Path(args.cache).expanduser()
    if not cache_path.is_absolute():
        cache_path = (PROJECT_ROOT / cache_path).resolve()

    extracted_rows = load_jsonl(extracted_path)
    vote_rows = load_jsonl(votes_path)
    extracted_sha = sha256_file(extracted_path)
    votes_sha = sha256_file(votes_path)
    modes: Dict[str, int] = {}
    for row in vote_rows:
        mode = str(row.get("mode") or "self_only")
        modes[mode] = modes.get(mode, 0) + 1

    validation_warnings: List[str] = []
    ext_errors = validate_extracted_questions(extracted_rows)
    vote_errors = validate_twin_votes(vote_rows)
    validation_warnings.extend(ext_errors[:10])
    validation_warnings.extend(vote_errors[:10])
    if validation_warnings:
        print(
            f"[metrics] input schema warnings: {len(ext_errors)} extracted, "
            f"{len(vote_errors)} twin_votes (showing up to 10 each)",
            file=sys.stderr,
        )
        for warning in validation_warnings:
            print(f"  - {warning}", file=sys.stderr)

    provider: Any = None
    if not args.no_embeddings:
        provider = EmbeddingClient(
            backend=args.embedding_backend,
            model=args.embedding_model,
            cache_path=cache_path,
            workers=max(1, args.workers),
        )
        if args.embedding_backend == "forth" and not provider.token_configured:
            print(
                "[metrics] --embedding-backend forth requires "
                "PANGAIA_EMBED_TOKEN; aborting.",
                file=sys.stderr,
            )
            return 2

    metrics = compute_metrics(
        extracted_rows,
        vote_rows,
        embeddings=provider,
        limit=args.limit,
    )
    summary = build_summary(
        metrics,
        extracted_path=extracted_path,
        votes_path=votes_path,
        extracted_rows_loaded=len(extracted_rows),
        extracted_sha256=extracted_sha,
        votes_rows_loaded=len(vote_rows),
        votes_sha256=votes_sha,
        votes_modes_loaded=modes,
        limit=args.limit,
    )
    if validation_warnings:
        summary["inputs"]["schema_warnings"] = validation_warnings
    write_json_atomic(output_path, summary)

    overall = summary["overall"]
    emb = summary["embeddings"]
    print(
        f"[metrics] wrote {display_path(output_path)} "
        f"(schema={summary['schema']})",
        file=sys.stderr,
    )
    print(
        f"[metrics] pairs n_total={overall['n_total']} "
        f"n_masked={overall['n_masked']} "
        f"n_unsupported={overall['n_unsupported']} "
        f"n_null_excluded={overall['n_null_excluded']} "
        f"coverage_pct={overall['coverage_pct']} "
        f"weighted_mae={overall['weighted_mae']} "
        f"polarity_pct={overall['polarity_agreement_pct']} "
        f"polarity_n={overall['polarity_n']} "
        f"sim_mean={overall['rationale_similarity_mean']} "
        f"sim_n={overall['rationale_similarity_n']}",
        file=sys.stderr,
    )
    print(
        f"[metrics] embeddings backend={emb.get('backend')} "
        f"model={emb.get('model')} token_configured="
        f"{emb.get('token_configured')} fallback_reason="
        f"{emb.get('fallback_reason')}",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
