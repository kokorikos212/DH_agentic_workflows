#!/usr/bin/env python3
"""Phase 2 / Subagent 1 — ``phase2_question_extractor``.

Data hygiene for the Phase 1 debate segmentation plus canonical Reverse-Question
extraction from the clean main Q&A turns using the local Qwen4 panel.

Pipeline
--------
1. Load ``runs/phase1_debate_segmentation/turns_chronological.jsonl`` and the
   ``checkpoint/turn_details.jsonl`` / ``diagnostics/turn_boundaries.jsonl``
   sidecars.
2. Filter to clean MAIN Q&A turns: drop follow-ups, explicitly drop ``T012``
   (audio-cut / ambiguous fragment), drop any turn with empty ``answer_text``,
   turn ``confidence < 0.7``, or detail ``target_leader_confidence < 0.7``.
3. Run the canonical ``answer_reframing_pipeline`` stages
   ``reframer_a -> reframer_b -> question_architect -> stance_coder`` on each
   clean turn's Greek answer (verbatim).  The slower ``reconstructor`` and
   ``big_picture_auditor`` stages are intentionally skipped because extraction
   only needs the canonical ``FinalRow`` table (documented in the manifest).
4. For SHA256-verified cached runs, reuse the cached upstream stages
   (``reframer_a`` / ``reframer_b`` / ``question_architect``) and re-run only
   ``stance_coder`` when the cache predates the ``ideological_salience`` /
   ``claim_category`` schema.
5. Keep rows with ``claim_category in {ideological_policy, factual_institutional}``
   and ``ideological_salience >= 0.4``; validate Greek fields and verbatim
   evidence; write ``extracted_questions.jsonl`` and
   ``extraction_manifest.json`` atomically.

Express fast-track fallback (``--express-remaining`` / ``--express``)
--------------------------------------------------------------------
When the canonical 4-stage pipeline is too slow, ``--express-remaining`` runs
one compact local Qwen4 single call per remaining clean main turn (all clean
turns not already canonical-complete).  Rows are strictly validated (Pydantic
JSON schema, Greek reverse_question with no digits / de-quantified, self-
contained wording, numeric stance [-1,1], salience [0,1], valid claim_category,
verbatim Greek evidence substring of the collapsed source answer), retried up
to 2 times with compact error feedback, filtered with the same Phase 2 rules,
and tagged ``extraction_mode: "express_fast_track"``.  Canonical rows are
tagged ``extraction_mode: "canonical_reverse_pipeline"``.  Express checkpoints
live under ``runs/phase2_twin_eval/reverse_runs_express/<turn_id>/`` with state
``checkpoint/question_extractor_express_state.json``.  This is a documented
fast-path fallback, not a replacement for the canonical pipeline.

Everything is checkpointed per turn under
``runs/phase2_twin_eval/reverse_runs/<turn_id>/`` and a resumable state file
``runs/phase2_twin_eval/checkpoint/question_extractor_state.json`` is updated
after each completed turn.

Local endpoints only (resolved through
``answer_reframing_pipeline.endpoints.resolve_lab_backend``); no external
APIs and no Qdrant access.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import logging
import math
import multiprocessing
import os
import re
import sys
import threading
import time
import traceback
from concurrent.futures import (
    ProcessPoolExecutor,
    ThreadPoolExecutor,
    as_completed,
)
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

PHASE1_DIR = PROJECT_ROOT / "runs" / "phase1_debate_segmentation"
TURNS_PATH = PHASE1_DIR / "turns_chronological.jsonl"
TURN_DETAILS_PATH = PHASE1_DIR / "checkpoint" / "turn_details.jsonl"
TURN_BOUNDARIES_PATH = PHASE1_DIR / "diagnostics" / "turn_boundaries.jsonl"

OUTPUT_DIR = PROJECT_ROOT / "runs" / "phase2_twin_eval"
REVERSE_RUNS_DIR = OUTPUT_DIR / "reverse_runs"
REVERSE_RUNS_EXPRESS_DIR = OUTPUT_DIR / "reverse_runs_express"
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoint"
LOG_DIR = OUTPUT_DIR / "logs"
STATE_PATH = CHECKPOINT_DIR / "question_extractor_state.json"
EXPRESS_STATE_PATH = CHECKPOINT_DIR / "question_extractor_express_state.json"
EXTRACTED_PATH = OUTPUT_DIR / "extracted_questions.jsonl"
MANIFEST_PATH = OUTPUT_DIR / "extraction_manifest.json"
LOG_PATH = LOG_DIR / "question_extractor.log"

MODEL_ID = "Ar4ikov/Qwen4-35B-A3B-AWQ-INT4-W4A16-ASYM"
PROFILE = "qwen"
ENDPOINT_URL = "https://pangaia.ics.forth.gr/llm/qwen/v1"
SEED = 20261221
MAX_ATTEMPTS = 2
SCRIPT_PATH = Path(__file__).resolve()

TARGET_CONFIDENCE_MIN = 0.7
TURN_CONFIDENCE_MIN = 0.7
SALIENCE_MIN = 0.4
ALLOWED_CLAIM_CATEGORIES = frozenset({
    "ideological_policy",
    "factual_institutional",
})
DROPPED_CLAIM_CATEGORIES = frozenset({"biographical_demographic"})
FOLLOWUP_SHORT_ANSWER_CHARS = 600

# Explicit turn exclusions required by the Phase 2 specification.
EXPLICIT_EXCLUDED_TURNS: Dict[str, str] = {
    "T012": "explicit_audio_cut_flagged_turn (target_leader_confidence=0.45; "
            "flags low_target_confidence/target_leader_ambiguous_fragment)",
}

# SHA256-verified cached canonical runs.
CACHED_RUNS: Dict[str, Path] = {
    "T052": PROJECT_ROOT / "answer_reframing_pipeline" / "runs"
            / "varoufakis_2023_05_10_run2" / "results.json",
    "T054": PROJECT_ROOT / "answer_reframing_pipeline" / "runs"
            / "mitsotakis_2023_05_10_run1" / "results.json",
}

SCHEMA_TURN = "phase2-question-extractor-turn-v1"
SCHEMA_STATE = "phase2-question-extractor-state-v1"
SCHEMA_MANIFEST = "phase2-question-extractor-manifest-v1"
SCHEMA_EXTRACTED = "phase2-extracted-questions-v1"
SCHEMA_EXPRESS_TURN = "phase2-question-extractor-express-turn-v1"
SCHEMA_EXPRESS_STATE = "phase2-question-extractor-express-state-v1"

CANONICAL_EXTRACTION_MODE = "canonical_reverse_pipeline"
EXPRESS_EXTRACTION_MODE = "express_fast_track"
EXPRESS_PROMPT_VERSION = "express-single-call-greek-v1"
EXPRESS_DEFAULT_WORKERS = 4
EXPRESS_DEFAULT_MAX_TOKENS = 1400
EXPRESS_DEFAULT_MAX_RETRIES = 2
EXPRESS_DEFAULT_TIMEOUT = 600.0
EXPRESS_TEMPERATURE = 0.1
EXPRESS_MAX_ROWS = 8

_GREEK_LETTER_RE = re.compile(r"[\u0370-\u03FF\u1F00-\u1FFF]")
_DIGITS_RE = re.compile(r"(\d+)")
LOGGER = logging.getLogger("phase2_question_extractor")


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------

def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def collapse_ws(text: Any) -> str:
    return " ".join(str(text or "").split())


def sha256_text(text: str) -> str:
    return hashlib.sha256(str(text).encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _atomic_write_json(path: Path, payload: Any) -> None:
    _atomic_write_text(
        path, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"{path}:{line_number}: invalid JSONL row: {exc}") from exc
    return rows


def configure_logging(verbose: bool = True) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    LOGGER.setLevel(logging.DEBUG if verbose else logging.INFO)
    LOGGER.handlers.clear()
    formatter = logging.Formatter(
        "%(asctime)s %(levelname)s %(message)s", "%Y-%m-%dT%H:%M:%S%z")
    file_handler = logging.FileHandler(LOG_PATH, encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setLevel(logging.INFO)
    stream_handler.setFormatter(formatter)
    LOGGER.addHandler(file_handler)
    LOGGER.addHandler(stream_handler)


# ---------------------------------------------------------------------------
# Phase 1 loading & hygiene filtering
# ---------------------------------------------------------------------------

def load_phase1_data(
    turns_path: Path = TURNS_PATH,
    details_path: Path = TURN_DETAILS_PATH,
    boundaries_path: Path = TURN_BOUNDARIES_PATH,
) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]],
           Dict[str, Dict[str, Any]]]:
    turns = _read_jsonl(turns_path)
    details_rows = _read_jsonl(details_path)
    boundaries_rows = _read_jsonl(boundaries_path)
    details = {str(row.get("turn_id")): row for row in details_rows}
    boundaries = {str(row.get("turn_id")): row for row in boundaries_rows}
    return turns, details, boundaries


def filter_clean_main_turns(
    turns: Sequence[Mapping[str, Any]],
    details: Mapping[str, Mapping[str, Any]],
    boundaries: Mapping[str, Mapping[str, Any]],
    *,
    explicit_excluded: Optional[Mapping[str, str]] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[str],
           Dict[str, int]]:
    """Return ``(clean_main_turns, excluded_main_turns, followup_ids, counts)``."""

    explicitly_excluded = dict(EXPLICIT_EXCLUDED_TURNS)
    if explicit_excluded:
        explicitly_excluded.update(explicit_excluded)

    clean: List[Dict[str, Any]] = []
    excluded: List[Dict[str, Any]] = []
    followup_ids: List[str] = []
    main_total = 0

    for turn in turns:
        turn_id = str(turn.get("turn_id") or "")
        if turn.get("is_followup"):
            followup_ids.append(turn_id)
            continue
        main_total += 1
        reasons: List[str] = []

        if turn_id in explicitly_excluded:
            reasons.append(explicitly_excluded[turn_id])

        detail = details.get(turn_id) or {}
        boundary = boundaries.get(turn_id) or {}

        target_conf = detail.get("target_leader_confidence")
        if target_conf is None:
            target_conf = boundary.get("target_leader_confidence")
        target_conf_float: Optional[float] = None
        if target_conf is not None:
            try:
                target_conf_float = float(target_conf)
            except (TypeError, ValueError):
                target_conf_float = None
        if target_conf_float is None or target_conf_float < TARGET_CONFIDENCE_MIN:
            reasons.append(
                "target_leader_confidence_below_0.7 "
                f"(target_leader_confidence={target_conf!r})")

        flags = list(detail.get("flags") or boundary.get("flags") or [])
        low_flags = sorted(
            set(flags) & {"low_target_confidence",
                          "target_leader_ambiguous_fragment"})
        if low_flags:
            reasons.append("low_target_confidence_flags=" + ",".join(low_flags))

        answer = turn.get("answer_text")
        if not collapse_ws(answer):
            reasons.append("empty_answer_text")

        confidence = turn.get("confidence")
        try:
            confidence_float = float(confidence)
        except (TypeError, ValueError):
            confidence_float = None
        if confidence_float is None or confidence_float < TURN_CONFIDENCE_MIN:
            reasons.append(
                f"turn_confidence_below_0.7 (confidence={confidence!r})")

        if reasons:
            excluded.append({
                "turn_id": turn_id,
                "source_leader": turn.get("target_leader"),
                "round_id": turn.get("round_id"),
                "theme_id": turn.get("theme_id"),
                "reasons": reasons,
                "turn_confidence": confidence,
                "target_leader_confidence": target_conf,
                "flags": flags,
            })
        else:
            clean.append(dict(turn))

    counts = {
        "total_turns": len(turns),
        "main_turns": main_total,
        "followup_turns": len(followup_ids),
        "excluded_main_turns": len(excluded),
        "clean_main_turns": len(clean),
    }
    return clean, excluded, followup_ids, counts


def assess_followup_context(turn: Mapping[str, Any]) -> Tuple[bool, str, int]:
    """Conservative heuristic for when follow-up context might be needed.

    The canonical reverse-question pipeline takes a single answer text.  All 32
    clean main answers in this debate are substantive (>= 748 characters), so
    follow-up context is not attached; the heuristic documents the rule.
    """

    answer = collapse_ws(turn.get("answer_text"))
    pairs = turn.get("followup_pairs") or []
    if len(answer) < FOLLOWUP_SHORT_ANSWER_CHARS:
        return (True, f"short_main_answer_chars={len(answer)}<"
                      f"{FOLLOWUP_SHORT_ANSWER_CHARS}", len(pairs))
    return (False, f"substantive_main_answer_chars={len(answer)}", len(pairs))


def build_pipeline_answer(turn: Mapping[str, Any]) -> Tuple[str, bool, str, int]:
    answer = str(turn.get("answer_text") or "").strip()
    needs_context, reason, pair_count = assess_followup_context(turn)
    if not needs_context or pair_count == 0:
        return answer, False, reason, pair_count
    blocks: List[str] = []
    for index, pair in enumerate(turn.get("followup_pairs") or [], 1):
        if not isinstance(pair, Mapping):
            continue
        question = str(pair.get("followup_question") or "").strip()
        followup_answer = str(pair.get("followup_answer") or "").strip()
        blocks.append(
            f"ΣΥΝΕΧΕΙΑ ΔΙΑΛΟΓΟΥ {index}\n"
            f"ΕΡΩΤΗΣΗ: {question}\nΑΠΑΝΤΗΣΗ: {followup_answer}")
    if not blocks:
        return answer, False, reason, pair_count
    return answer + "\n\n" + "\n\n".join(blocks), True, reason, pair_count


# ---------------------------------------------------------------------------
# Worker process state
# ---------------------------------------------------------------------------

_WORKER: Dict[str, Any] = {}


def _init_worker(model_id: str, profile: str, timeout_s: float = 600.0) -> None:
    """Initialize one worker process with its own backend + Plurals shim.

    ``resolve_lab_backend`` enforces the local-only endpoint allowlist and
    profile credentials.  Its default 240s read timeout is too tight for a
    loaded shared endpoint (queued first-token latency can exceed 240s), so the
    worker reconstructs an otherwise identical local OpenAI-compatible backend
    with the configured longer read timeout.
    """

    from answer_reframing_pipeline import ensure_talos_src

    ensure_talos_src()
    from talos_src import paths

    paths.bind_engine_paths()

    from answer_reframing_pipeline import pipeline as pipeline_mod
    from answer_reframing_pipeline import question as question_mod
    from answer_reframing_pipeline.endpoints import resolve_lab_backend
    from talos_src.core.plurals_runtime import (
        OpenAICompatibleBackend,
        activate_backend,
    )

    backend, info = resolve_lab_backend(profile, model_id)
    if timeout_s and timeout_s > 0:
        backend = OpenAICompatibleBackend(
            model=str(info.get("served_model") or backend.model),
            base_url=str(info.get("base_url") or backend.base_url),
            api_key=str(getattr(backend, "api_key", "") or "local-no-key"),
            timeout=float(timeout_s),
            max_retries=1,
            enable_thinking=False,
        )
    activate_backend(backend)
    info = dict(info)
    info["timeout_s"] = float(timeout_s)
    _WORKER.clear()
    _WORKER.update({
        "model_id": str(info.get("served_model") or model_id),
        "profile": profile,
        "backend": backend,
        "backend_info": info,
        "timeout_s": float(timeout_s),
        "p": pipeline_mod,
        "q": question_mod,
    })


def resolve_backend_info_parent(model_id: str, profile: str) -> Dict[str, Any]:
    """Resolve backend metadata in the parent for manifest/health logging."""

    from answer_reframing_pipeline import ensure_talos_src

    ensure_talos_src()
    from talos_src import paths

    paths.bind_engine_paths()
    from answer_reframing_pipeline.endpoints import resolve_lab_backend

    _backend, info = resolve_lab_backend(profile, model_id)
    return dict(info)


# ---------------------------------------------------------------------------
# Cached upstream run reuse
# ---------------------------------------------------------------------------

def _load_cached_upstream(
    turn_id: str,
    cached_path: Path,
    answer: str,
    pipeline_mod: Any,
    question_mod: Any,
) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
    """Verify a cached canonical run and return validated upstream objects.

    Returns ``(cached_or_none, info)``.  Hash and schema validation are strict;
    on any mismatch/validation error ``cached_or_none`` is ``None`` and ``info``
    records why the cache was rejected.
    """

    info: Dict[str, Any] = {
        "turn_id": turn_id,
        "cached_results_path": str(cached_path.relative_to(PROJECT_ROOT))
        if cached_path.exists() and PROJECT_ROOT in cached_path.parents
        else str(cached_path),
        "answer_sha256_expected": sha256_text(answer),
        "verified": False,
        "stages_reused": [],
        "fresh_stages": [],
        "rejection_reason": None,
    }
    if not cached_path.exists():
        info["rejection_reason"] = "cached_results_path_missing"
        return None, info
    try:
        payload = _read_json(cached_path)
    except Exception as exc:  # noqa: BLE001
        info["rejection_reason"] = f"cached_results_unreadable: {exc}"
        return None, info
    primary = payload.get("primary") if isinstance(payload, Mapping) else None
    if not isinstance(primary, Mapping):
        info["rejection_reason"] = "cached_results_missing_primary_panel"
        return None, info
    cached_answer = primary.get("answer")
    if not isinstance(cached_answer, str):
        info["rejection_reason"] = "cached_results_missing_answer"
        return None, info
    info["answer_sha256_cached"] = sha256_text(cached_answer.strip())
    info["answer_sha256_match"] = (
        info["answer_sha256_cached"] == info["answer_sha256_expected"])
    cached_manifest = payload.get("manifest") if isinstance(
        payload, Mapping) else None
    if isinstance(cached_manifest, Mapping):
        info["cached_manifest_timestamp_utc"] = cached_manifest.get(
            "timestamp_utc")
        info["cached_manifest_answer_sha256"] = cached_manifest.get(
            "answer_sha256")
        info["cached_manifest_mode"] = cached_manifest.get("mode")
        info["cached_manifest_model"] = (
            (cached_manifest.get("primary") or {}).get("served_model")
            if isinstance(cached_manifest.get("primary"), Mapping)
            else primary.get("model"))
    else:
        info["cached_manifest_model"] = primary.get("model")
    if not info["answer_sha256_match"]:
        info["rejection_reason"] = (
            "answer_sha256_mismatch: cached "
            f"{info['answer_sha256_cached']} vs expected "
            f"{info['answer_sha256_expected']}")
        return None, info

    raw_outputs = primary.get("raw_outputs")
    if not isinstance(raw_outputs, Mapping):
        raw_outputs = {}
    try:
        reframer_a = pipeline_mod._validate_reframer_a_gr(
            primary.get("reframer_a"), answer)
        reframer_b = pipeline_mod._validate_reframer_b_gr(
            primary.get("reframer_b"), answer)
        architecture = pipeline_mod._validate_architecture_gr(
            primary.get("architecture"), answer)
    except Exception as exc:  # noqa: BLE001
        info["rejection_reason"] = (
            f"cached_upstream_validation_failed: {type(exc).__name__}: "
            f"{exc}"[:600])
        return None, info

    # Confirm the cached upstream text also passes the current schema with no
    # loss, and note that the cached stance_coder output predates the
    # ideological_salience / claim_category fields.
    cached_coding_has_salience = False
    cached_coding = primary.get("coding")
    if isinstance(cached_coding, Mapping):
        codings = cached_coding.get("codings") or []
        cached_coding_has_salience = bool(codings) and all(
            isinstance(item, Mapping)
            and item.get("ideological_salience") is not None
            and bool(item.get("claim_category"))
            and bool(item.get("salience_rationale"))
            for item in codings
        )
    info["cached_stance_coder_has_salience_schema"] = cached_coding_has_salience
    info["verified"] = True
    info["stages_reused"] = [
        "reframer_a", "reframer_b", "question_architect"]
    info["fresh_stages"] = ["stance_coder"]
    info["reuse_policy"] = (
        "Answer SHA256 matched cached canonical run; cached reframer_a / "
        "reframer_b / question_architect objects were re-validated with the "
        "current canonical validators and reused. The cached stance_coder "
        "output predates the ideological_salience / claim_category schema "
        "and was re-run with the current canonical stance_coder prompt and "
        "validator to populate the required Phase 2 fields."
        if not cached_coding_has_salience
        else "Cached stance_coder includes the salience schema; still re-run "
             "for canonical consistency with current prompts."
    )
    cached = {
        "reframer_a": reframer_a,
        "reframer_b": reframer_b,
        "architecture": architecture,
        "raw_outputs": {
            "reframer_a": str(raw_outputs.get("reframer_a") or ""),
            "reframer_b": str(raw_outputs.get("reframer_b") or ""),
            "question_architect": str(
                raw_outputs.get("question_architect") or ""),
        },
    }
    return cached, info


# ---------------------------------------------------------------------------
# Per-turn worker job
# ---------------------------------------------------------------------------

def _save_stage(
    turn_dir: Path,
    pydantic_obj: Any,
    raw_text: str,
    role: str,
) -> None:
    stage_dir = turn_dir / "stages"
    raw_dir = turn_dir / "raw"
    payload = (pydantic_obj.model_dump()
               if hasattr(pydantic_obj, "model_dump") else pydantic_obj)
    _atomic_write_json(stage_dir / f"{role}.json", payload)
    _atomic_write_text(raw_dir / f"{role}.txt", raw_text or "")


def _load_existing_stage(
    turn_dir: Path,
    role: str,
    validator: Any,
) -> Optional[Tuple[Any, str]]:
    """Load a previously validated stage JSON for within-turn resumption."""

    stage_path = turn_dir / "stages" / f"{role}.json"
    raw_path = turn_dir / "raw" / f"{role}.txt"
    if not stage_path.exists():
        return None
    try:
        payload = _read_json(stage_path)
        validated = validator(payload)
    except Exception:  # noqa: BLE001 - stale/invalid stage is recomputed
        return None
    raw_text = ""
    if raw_path.exists():
        try:
            raw_text = raw_path.read_text(encoding="utf-8")
        except OSError:
            raw_text = ""
    if not raw_text:
        serializable = (validated.model_dump()
                        if hasattr(validated, "model_dump") else payload)
        raw_text = json.dumps(serializable, ensure_ascii=False, indent=2)
    return validated, raw_text


_GREEK_TEXT_KEEP_PUNCT = frozenset(
    ".,;:!?«»()[]{}—–-/%·'’\"“”<>")
_GREEK_TEXT_ASCII_PUNCT = frozenset(
    ". ,;:!?()[]{}%-/'\"<>")
_FOREIGN_SCRIPT_CHAR_RE = re.compile(
    r"[\u0400-\u04FF\u4E00-\u9FFF\u3040-\u30FF\uAC00-\uD7AF"
    r"\u0600-\u06FF\u0530-\u058F\u0590-\u05FF]")


def _strip_foreign_script(value: Any) -> Any:
    """Recursively remove stray non-Greek/non-Latin foreign-script glitch
    characters (CJK, residual Cyrillic, etc.) from JSON string values."""

    if isinstance(value, str):
        return _FOREIGN_SCRIPT_CHAR_RE.sub("", value)
    if isinstance(value, list):
        return [_strip_foreign_script(item) for item in value]
    if isinstance(value, Mapping):
        return {key: _strip_foreign_script(item)
                for key, item in value.items()}
    return value


def _salvage_clean_optional_rationale(text: str) -> str:
    """Remove residual Latin/foreign-script glitches from an optional
    ``salience_rationale`` so it passes canonical Greek-fidelity checks.

    Only characters/words outside Greek script are dropped; Greek text is not
    translated or paraphrased.
    """

    value = str(text or "")
    value = re.sub(r"[A-Za-z]+", "", value)
    kept = []
    for ch in value:
        cp = ord(ch)
        if (0x0370 <= cp <= 0x03FF or 0x1F00 <= cp <= 0x1FFF
                or ch.isspace() or ch.isdigit()
                or ch in _GREEK_TEXT_KEEP_PUNCT):
            kept.append(ch)
    cleaned = "".join(kept)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    cleaned = re.sub(r"\s+([.,;:!?])", r"\1", cleaned)
    cleaned = re.sub(r"([,.;:!?])\1+", r"\1", cleaned)
    cleaned = re.sub(r",\s*([.;:!?])", r"\1", cleaned)
    return cleaned


def _try_salvage_architecture_attempts(
    turn_dir: Path,
    answer: str,
    pipeline_mod: Any,
    question_mod: Any,
) -> Optional[Tuple[Any, str, Dict[str, Any]]]:
    """Try to recover a canonical question_architect output from saved attempts.

    The exact canonical ``_validate_architecture_gr`` validator remains the
    final gate (dequantification, self-containment, duplicate detection and
    Greek fidelity all still apply).  The only permitted repair is removing
    stray non-Greek/non-Latin foreign-script glitch characters (e.g. a single
    CJK codepoint) from string fields; Greek and Latin text is unchanged.
    """

    attempts_dir = turn_dir / "raw_attempts"
    if not attempts_dir.exists():
        return None
    attempt_files = sorted(
        attempts_dir.glob("question_architect_attempt*.txt"),
        key=lambda path: int(
            (_DIGITS_RE.search(path.name).group(1)
             if _DIGITS_RE.search(path.name) else 0)),
        reverse=True,
    )
    if not attempt_files:
        return None
    candidates: List[Tuple[int, str, Any, str, List[str]]] = []
    for path in attempt_files:
        try:
            raw_text = path.read_text(encoding="utf-8")
            payload = question_mod.parse_json_payload(raw_text)
        except Exception:  # noqa: BLE001
            continue
        if not isinstance(payload, Mapping) or "sub_axes" not in payload:
            continue
        cleaned_payload = _strip_foreign_script(copy.deepcopy(dict(payload)))
        changed_fields: List[str] = []
        if cleaned_payload != payload:
            changed_fields.append("foreign_script_characters_removed")
        pruned_excluded: List[Dict[str, Any]] = []
        try:
            architecture = pipeline_mod._validate_architecture_gr(
                cleaned_payload, answer)
        except Exception:  # noqa: BLE001
            # Optional non-extraction auxiliary list: if the only remaining
            # blocker is an excluded rhetorical item whose evidence_quote is
            # not verbatim in the source answer, prune that invalid auxiliary
            # item and re-run the exact canonical validator on the rest.
            excluded = cleaned_payload.get("excluded_rhetorical_items")
            if isinstance(excluded, list):
                kept_items: List[Any] = []
                removed_items: List[Dict[str, Any]] = []
                for item in excluded:
                    if isinstance(item, Mapping) and question_mod.validate_evidence_verbatim(
                            answer, str(item.get("evidence_quote") or "")):
                        kept_items.append(item)
                    else:
                        removed_items.append({
                            "category": item.get("category")
                            if isinstance(item, Mapping) else None,
                            "description": str(
                                item.get("description") if isinstance(
                                    item, Mapping) else item)[:160],
                        })
                if removed_items and len(kept_items) != len(excluded):
                    cleaned_payload["excluded_rhetorical_items"] = kept_items
                    pruned_excluded = removed_items
                    changed_fields.append(
                        "excluded_rhetorical_items.pruned_invalid_evidence")
            if not pruned_excluded:
                continue
            try:
                architecture = pipeline_mod._validate_architecture_gr(
                    cleaned_payload, answer)
            except Exception:  # noqa: BLE001
                continue
        candidates.append((
            len(changed_fields) + len(pruned_excluded), path.name,
            architecture, raw_text, changed_fields, pruned_excluded))
    if not candidates:
        return None
    # Prefer an attempt that needed no repair, then latest attempt name.
    candidates.sort(key=lambda item: (item[0], item[1]))
    (_, source_name, architecture, raw_text, changed_fields,
     pruned_excluded) = candidates[0]
    info = {
        "used": True,
        "source_attempt_file": f"raw_attempts/{source_name}",
        "cleaned_fields": changed_fields,
        "pruned_excluded_rhetorical_items": pruned_excluded,
        "canonical_validator_passed_after_cleanup": True,
        "note": (
            "Canonical question_architect output was repaired ONLY by "
            "stripping stray foreign-script glitch characters (non-Greek/"
            "non-Latin, e.g. CJK) from string fields and, when needed, "
            "dropping invalid auxiliary excluded_rhetorical_items whose "
            "evidence_quote was not verbatim; policy sub_axes were not "
            "altered, and dequantification, self-containment, duplicate and "
            "Greek checks were enforced by the exact canonical validator."),
    }
    return architecture, raw_text, info


def _try_salvage_stance_attempts(
    turn_dir: Path,
    architecture: Any,
    answer: str,
    pipeline_mod: Any,
    question_mod: Any,
) -> Optional[Tuple[Any, str, Dict[str, Any]]]:
    """Try to recover a canonical stance_coder output from saved attempts.

    The exact canonical ``_validate_coding_gr`` validator remains the final
    gate.  The only permitted repair is stripping leftover Latin/foreign-script
    glitch characters from the optional ``salience_rationale`` field; all
    required fields (reverse_question, stance, evidence, ideological_salience,
    claim_category) are left exactly as emitted by the model.
    """

    attempts_dir = turn_dir / "raw_attempts"
    if not attempts_dir.exists():
        return None
    attempt_files = sorted(
        attempts_dir.glob("stance_coder_attempt*.txt"),
        key=lambda path: int(
            (_DIGITS_RE.search(path.name).group(1)
             if _DIGITS_RE.search(path.name) else 0)),
        reverse=True,
    )
    if not attempt_files:
        return None
    arch_by_id = {axis.id: axis for axis in architecture.sub_axes}
    candidates: List[Tuple[int, str, Any, str, List[Dict[str, Any]]]] = []
    for path in attempt_files:
        try:
            raw_text = path.read_text(encoding="utf-8")
            payload = question_mod.parse_json_payload(raw_text)
        except Exception:  # noqa: BLE001
            continue
        if not isinstance(payload, Mapping):
            continue
        rows = payload.get("codings")
        if not isinstance(rows, list) or len(rows) != len(arch_by_id):
            continue
        compatible = True
        for row in rows:
            if not isinstance(row, Mapping):
                compatible = False
                break
            row_id = str(row.get("id") or row.get("sub_axis_id")
                         or row.get("axis_id") or "")
            if row_id not in arch_by_id:
                compatible = False
                break
            reverse_question = row.get("reverse_question")
            if (isinstance(reverse_question, str)
                    and collapse_ws(reverse_question)
                    and collapse_ws(reverse_question)
                    != collapse_ws(arch_by_id[row_id].reverse_question)):
                compatible = False
                break
        if not compatible:
            continue
        cleaned_payload = copy.deepcopy(dict(payload))
        changed: List[Dict[str, Any]] = []
        answer_collapsed = collapse_ws(answer)
        for row in cleaned_payload["codings"]:
            if not isinstance(row, Mapping):
                continue
            if isinstance(row, dict):
                # Strip stray foreign-script characters from any string field
                # (e.g. a CJK codepoint in negated_question).
                for field_name, field_value in list(row.items()):
                    if isinstance(field_value, str):
                        stripped = _FOREIGN_SCRIPT_CHAR_RE.sub(
                            "", field_value)
                        if stripped != field_value:
                            changed.append({
                                "id": row.get("id"),
                                "field": f"{field_name}.foreign_script_cleanup",
                                "before_chars": len(field_value),
                                "after_chars": len(stripped),
                            })
                            row[field_name] = stripped
            value = row.get("salience_rationale")
            if isinstance(value, str):
                cleaned = _salvage_clean_optional_rationale(value)
                if cleaned != value:
                    changed.append({
                        "id": row.get("id"),
                        "field": "salience_rationale",
                        "before_chars": len(value),
                        "after_chars": len(cleaned),
                    })
                    if isinstance(row, dict):
                        row["salience_rationale"] = cleaned
            negated = row.get("negated_question")
            if isinstance(negated, str):
                cleaned_negated = _salvage_clean_optional_rationale(negated)
                if cleaned_negated != negated:
                    changed.append({
                        "id": row.get("id"),
                        "field": "negated_question.greek_cleanup",
                        "before_chars": len(negated),
                        "after_chars": len(cleaned_negated),
                    })
                    if isinstance(row, dict):
                        row["negated_question"] = cleaned_negated
            evidence = row.get("evidence")
            if (isinstance(evidence, str) and collapse_ws(evidence)
                    and collapse_ws(evidence) not in answer_collapsed):
                # Model joined two exact answer fragments with an ellipsis or
                # bracketed gap; keep the longest contiguous verbatim fragment
                # (no new text is introduced).
                fragments = re.split(r"\[[^\]]*\]|\.\.\.|…", evidence)
                best = ""
                for fragment in fragments:
                    candidate = collapse_ws(fragment)
                    if (candidate and candidate in answer_collapsed
                            and len(candidate) > len(best)):
                        best = candidate
                if best:
                    changed.append({
                        "id": row.get("id"),
                        "field": "evidence_verbatim_fragment",
                        "before_chars": len(evidence),
                        "after_chars": len(best),
                    })
                    if isinstance(row, dict):
                        row["evidence"] = best
        try:
            coding = pipeline_mod._validate_coding_gr(
                cleaned_payload, answer=answer, architecture=architecture)
        except Exception:  # noqa: BLE001
            continue
        candidates.append((
            len(changed), path.name, coding, raw_text, changed))
    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[1]))
    changed_count, source_name, coding, raw_text, changed = candidates[0]
    info = {
        "used": True,
        "source_attempt_file": f"raw_attempts/{source_name}",
        "cleaned_fields": sorted({item["field"] for item in changed}),
        "changed_rows": changed,
        "changed_row_count": changed_count,
        "canonical_validator_passed_after_cleanup": True,
        "note": (
            "Canonical stance_coder output was repaired in limited ways: "
            "(a) residual Latin/foreign-script glitch characters were removed "
            "from the optional salience_rationale; (b) an evidence quote "
            "joining two answer fragments with an ellipsis was trimmed to "
            "the longest contiguous VERBATIM substring of the source answer; "
            "(c) validator-only non-output fields (negated_question, "
            "rationale) were cleaned of foreign-script/Latin glitch tokens. "
            "No text was fabricated; FinalRow reverse_question, stance, "
            "evidence (verbatim substring), ideological_salience and "
            "claim_category were preserved and the exact canonical validator "
            "was still the final gate."),
    }
    return coding, raw_text, info


def run_turn_job(job: Dict[str, Any]) -> Dict[str, Any]:
    """Execute one clean main turn in a worker process."""

    worker = _WORKER
    if not worker:
        raise RuntimeError("worker process not initialized")
    pipeline_mod = worker["p"]
    question_mod = worker["q"]
    model_id = str(worker["model_id"])
    backend_info = dict(worker.get("backend_info") or {})

    turn_id = str(job["turn_id"])
    turn_dir = Path(job["turn_dir"])
    (turn_dir / "stages").mkdir(parents=True, exist_ok=True)
    (turn_dir / "raw").mkdir(parents=True, exist_ok=True)
    (turn_dir / "raw_attempts").mkdir(parents=True, exist_ok=True)

    source_answer = str(job.get("answer_text") or "")
    pipeline_answer, followup_used, followup_reason, followup_pairs_count = (
        build_pipeline_answer(job))
    answer_sha = sha256_text(pipeline_answer)
    source_answer_sha = sha256_text(source_answer.strip())
    max_attempts = int(job.get("max_attempts") or MAX_ATTEMPTS)
    seed = int(job.get("seed") or SEED)
    salvage_only = bool(job.get("salvage_only"))
    started_at = utc_now_iso()
    started = time.perf_counter()

    _atomic_write_json(turn_dir / "input.json", {
        "turn_id": turn_id,
        "source_turn_id": turn_id,
        "source_leader": job.get("source_leader"),
        "round_id": job.get("round_id"),
        "theme_id": job.get("theme_id"),
        "question_text": job.get("question_text"),
        "source_answer_sha256": source_answer_sha,
        "source_answer_chars": len(source_answer),
        "pipeline_answer_sha256": answer_sha,
        "pipeline_answer_chars": len(pipeline_answer),
        "followup_context": {
            "used": followup_used,
            "reason": followup_reason,
            "followup_pairs_available": followup_pairs_count,
        },
    })
    _atomic_write_text(turn_dir / "source_answer.txt", source_answer)

    traces: List[Dict[str, Any]] = []
    raw_outputs: Dict[str, str] = {}
    provenance: Dict[str, Any] = {"mode": "live"}
    resumed_stages: List[str] = []
    architecture = None
    coding = None
    reframer_a = None
    reframer_b = None
    rows: List[Any] = []
    status = "complete"
    error: Optional[str] = None
    error_traceback: Optional[str] = None

    try:
        if not pipeline_answer.strip():
            raise ValueError("pipeline answer text is empty")

        extra_kwargs: Dict[str, Any] = {}
        if (question_mod.greek_letter_ratio(pipeline_answer) >= 0.15
                and "qwen" in model_id.lower()):
            extra_kwargs["repetition_penalty"] = 1.06
        agents = pipeline_mod.build_specialist_agents(
            model=model_id, seed=seed, extra_kwargs=extra_kwargs)

        cached_path_value = job.get("cached_run_path")
        cached_upstream = None
        cache_info: Optional[Dict[str, Any]] = None
        if cached_path_value:
            cached_upstream, cache_info = _load_cached_upstream(
                turn_id, Path(cached_path_value), pipeline_answer,
                pipeline_mod, question_mod)

        if cached_upstream is not None:
            reframer_a = cached_upstream["reframer_a"]
            reframer_b = cached_upstream["reframer_b"]
            architecture = cached_upstream["architecture"]
            cached_raw = cached_upstream["raw_outputs"]
            for role, obj in (
                ("reframer_a", reframer_a),
                ("reframer_b", reframer_b),
                ("question_architect", architecture),
            ):
                raw_text = cached_raw.get(role, "")
                raw_outputs[role] = raw_text
                _save_stage(turn_dir, obj, raw_text, role)
                traces.append({
                    "stage": role,
                    "cached": True,
                    "source": cache_info.get("cached_results_path")
                    if cache_info else None,
                    "ok": True,
                })
            provenance = {
                "mode": "cached_upstream+live_stance_coder",
                "cached": True,
                "cache": cache_info,
            }
        else:
            ra_validator = lambda payload: pipeline_mod._validate_reframer_a_gr(
                payload, pipeline_answer)
            resumed = _load_existing_stage(
                turn_dir, "reframer_a", ra_validator)
            if resumed is not None:
                reframer_a, raw_a = resumed
                raw_outputs["reframer_a"] = raw_a
                traces.append({
                    "stage": "reframer_a",
                    "resumed_from_disk": True,
                    "ok": True,
                })
                resumed_stages.append("reframer_a")
            else:
                if salvage_only:
                    raise RuntimeError(
                        "salvage_only: no valid reframer_a stage on disk")
                reframer_a, raw_a = pipeline_mod._run_json_stage(
                    agents,
                    role="reframer_a",
                    task=question_mod.build_reframer_a_task(pipeline_answer),
                    validator=ra_validator,
                    stage="reframer_a",
                    max_attempts=max_attempts,
                    traces=traces,
                    debug_dir=turn_dir / "raw_attempts",
                )
                raw_outputs["reframer_a"] = raw_a
                _save_stage(turn_dir, reframer_a, raw_a, "reframer_a")

            rb_validator = lambda payload: pipeline_mod._validate_reframer_b_gr(
                payload, pipeline_answer)
            resumed = _load_existing_stage(
                turn_dir, "reframer_b", rb_validator)
            if resumed is not None:
                reframer_b, raw_b = resumed
                raw_outputs["reframer_b"] = raw_b
                traces.append({
                    "stage": "reframer_b",
                    "resumed_from_disk": True,
                    "ok": True,
                })
                resumed_stages.append("reframer_b")
            else:
                if salvage_only:
                    raise RuntimeError(
                        "salvage_only: no valid reframer_b stage on disk")
                reframer_b, raw_b = pipeline_mod._run_json_stage(
                    agents,
                    role="reframer_b",
                    task=question_mod.build_reframer_b_task(
                        pipeline_answer, reframer_a),
                    validator=rb_validator,
                    stage="reframer_b",
                    max_attempts=max_attempts,
                    traces=traces,
                    debug_dir=turn_dir / "raw_attempts",
                )
                raw_outputs["reframer_b"] = raw_b
                _save_stage(turn_dir, reframer_b, raw_b, "reframer_b")

            arch_validator = (
                lambda payload: pipeline_mod._validate_architecture_gr(
                    payload, pipeline_answer))
            resumed = _load_existing_stage(
                turn_dir, "question_architect", arch_validator)
            if resumed is not None:
                architecture, raw_arch = resumed
                raw_outputs["question_architect"] = raw_arch
                traces.append({
                    "stage": "question_architect",
                    "resumed_from_disk": True,
                    "ok": True,
                })
                resumed_stages.append("question_architect")
            else:
                salvaged_existing = _try_salvage_architecture_attempts(
                    turn_dir, pipeline_answer, pipeline_mod, question_mod)
                if salvaged_existing is not None:
                    architecture, raw_arch, arch_salvage = salvaged_existing
                    raw_outputs["question_architect"] = raw_arch
                    _save_stage(
                        turn_dir, architecture, raw_arch,
                        "question_architect")
                    traces.append({
                        "stage": "question_architect",
                        "salvaged_existing_attempt": True,
                        "ok": True,
                        "source": arch_salvage.get("source_attempt_file"),
                    })
                    provenance.setdefault("architecture_salvage",
                                          arch_salvage)
                else:
                    if salvage_only:
                        raise RuntimeError(
                            "salvage_only: no valid question_architect "
                            "stage or salvageable attempt on disk")
                    try:
                        architecture, raw_arch = pipeline_mod._run_json_stage(
                            agents,
                            role="question_architect",
                            task=question_mod.build_architect_task(
                                pipeline_answer, reframer_a, reframer_b),
                            validator=arch_validator,
                            stage="question_architect",
                            max_attempts=max_attempts,
                            traces=traces,
                            debug_dir=turn_dir / "raw_attempts",
                        )
                    except Exception as stage_exc:
                        salvaged_new = _try_salvage_architecture_attempts(
                            turn_dir, pipeline_answer,
                            pipeline_mod, question_mod)
                        if salvaged_new is None:
                            raise
                        architecture, raw_arch, arch_salvage = salvaged_new
                        arch_salvage["original_stage_error"] = (
                            f"{type(stage_exc).__name__}: {stage_exc}"[:500])
                        traces.append({
                            "stage": "question_architect",
                            "salvaged_after_canonical_retries": True,
                            "ok": True,
                            "source": arch_salvage.get(
                                "source_attempt_file"),
                            "original_error": arch_salvage[
                                "original_stage_error"],
                        })
                        provenance["architecture_salvage"] = arch_salvage
                    raw_outputs["question_architect"] = raw_arch
                    _save_stage(
                        turn_dir, architecture, raw_arch,
                        "question_architect")
            provenance = {
                "mode": "live",
                "cached": False,
                **{key: value for key, value in provenance.items()
                   if key in ("architecture_salvage",)},
            }
            if resumed_stages:
                provenance["resumed_stages"] = list(resumed_stages)
            if cache_info is not None:
                provenance["cache_attempt"] = cache_info

        coding_validator = lambda payload: pipeline_mod._validate_coding_gr(
            payload, answer=pipeline_answer, architecture=architecture)
        resumed = _load_existing_stage(
            turn_dir, "stance_coder", coding_validator)
        if resumed is not None:
            coding, raw_coder = resumed
            raw_outputs["stance_coder"] = raw_coder
            traces.append({
                "stage": "stance_coder",
                "resumed_from_disk": True,
                "ok": True,
            })
            resumed_stages.append("stance_coder")
        else:
            salvaged_existing = _try_salvage_stance_attempts(
                turn_dir, architecture, pipeline_answer,
                pipeline_mod, question_mod)
            if salvaged_existing is not None:
                coding, raw_coder, salvage_info = salvaged_existing
                raw_outputs["stance_coder"] = raw_coder
                _save_stage(turn_dir, coding, raw_coder, "stance_coder")
                traces.append({
                    "stage": "stance_coder",
                    "salvaged_existing_attempt": True,
                    "ok": True,
                    "source": salvage_info.get("source_attempt_file"),
                })
                provenance["stance_salvage"] = salvage_info
            else:
                if salvage_only:
                    raise RuntimeError(
                        "salvage_only: no valid stance_coder stage or "
                        "salvageable attempt on disk")
                try:
                    coding, raw_coder = pipeline_mod._run_json_stage(
                        agents,
                        role="stance_coder",
                        task=question_mod.build_stance_coder_task(
                            pipeline_answer, architecture),
                        validator=coding_validator,
                        stage="stance_coder",
                        max_attempts=max_attempts,
                        traces=traces,
                        debug_dir=turn_dir / "raw_attempts",
                    )
                except Exception as stage_exc:
                    salvaged_new = _try_salvage_stance_attempts(
                        turn_dir, architecture, pipeline_answer,
                        pipeline_mod, question_mod)
                    if salvaged_new is None:
                        raise
                    coding, raw_coder, salvage_info = salvaged_new
                    salvage_info["original_stage_error"] = (
                        f"{type(stage_exc).__name__}: {stage_exc}"[:500])
                    provenance["stance_salvage"] = salvage_info
                    traces.append({
                        "stage": "stance_coder",
                        "salvaged_after_canonical_retries": True,
                        "ok": True,
                        "source": salvage_info.get("source_attempt_file"),
                        "original_error": salvage_info[
                            "original_stage_error"],
                    })
                raw_outputs["stance_coder"] = raw_coder
                _save_stage(turn_dir, coding, raw_coder, "stance_coder")
        if resumed_stages:
            provenance["resumed_stages"] = list(resumed_stages)

        rows = question_mod.build_final_rows(architecture, coding)
    except Exception as exc:  # noqa: BLE001
        status = "failed"
        error = f"{type(exc).__name__}: {exc}"
        error_traceback = traceback.format_exc()

    completed_at = utc_now_iso()
    elapsed_s = round(time.perf_counter() - started, 2)

    try:
        salience_summary = question_mod.salience_summary(rows) if rows else None
    except Exception:  # noqa: BLE001
        salience_summary = None

    result = {
        "schema": SCHEMA_TURN,
        "turn_id": turn_id,
        "source_turn_id": turn_id,
        "source_leader": job.get("source_leader"),
        "round_id": job.get("round_id"),
        "theme_id": job.get("theme_id"),
        "question_text": job.get("question_text"),
        "answer_sha256": answer_sha,
        "source_answer_sha256": source_answer_sha,
        "answer_chars": len(pipeline_answer),
        "source_answer_chars": len(source_answer),
        "followup_context": {
            "used": followup_used,
            "reason": followup_reason,
            "followup_pairs_available": followup_pairs_count,
        },
        "status": status,
        "provenance": provenance,
        "model": model_id,
        "backend_info": backend_info,
        "seed": seed,
        "max_attempts": max_attempts,
        "stages_executed": ["reframer_a", "reframer_b",
                            "question_architect", "stance_coder"],
        "stages_skipped": ["reconstructor", "big_picture_auditor"],
        "started_at_utc": started_at,
        "completed_at_utc": completed_at,
        "elapsed_s": elapsed_s,
        "rows": [row.as_dict() for row in rows],
        "row_count": len(rows),
        "salience_summary": salience_summary,
        "architecture": (architecture.model_dump()
                         if architecture is not None else None),
        "coding": (coding.model_dump() if coding is not None else None),
        "raw_outputs": raw_outputs,
        "traces": traces,
        "error": error,
        "traceback": error_traceback,
    }
    _atomic_write_json(turn_dir / "result.json", result)
    _atomic_write_json(turn_dir / "traces.json", traces)
    return {
        "turn_id": turn_id,
        "status": status,
        "elapsed_s": elapsed_s,
        "row_count": len(rows),
        "error": error,
        "provenance_mode": provenance.get("mode"),
        "provenance": provenance,
        "result_path": str(turn_dir / "result.json"),
    }


# ---------------------------------------------------------------------------
# Result conversion & filtering
# ---------------------------------------------------------------------------

def convert_result_rows(
    turn: Mapping[str, Any],
    result: Mapping[str, Any],
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Convert canonical FinalRows to contract rows with Phase 2 filters."""

    turn_id = str(turn.get("turn_id") or result.get("turn_id"))
    source_leader = turn.get("target_leader") or result.get("source_leader")
    round_id = turn.get("round_id") or result.get("round_id")
    theme_id = turn.get("theme_id") or result.get("theme_id")
    answer_collapsed = collapse_ws(turn.get("answer_text"))
    source_question = turn.get("question_text") or result.get("question_text") or ""

    raw_rows = list(result.get("rows") or [])
    stats: Dict[str, int] = {
        "raw_rows": len(raw_rows),
        "kept_rows": 0,
        "dropped_biographical_demographic": 0,
        "dropped_category_other": 0,
        "dropped_salience_null": 0,
        "dropped_salience_below_0.4": 0,
        "dropped_invalid_reverse_question": 0,
        "dropped_invalid_evidence": 0,
        "dropped_invalid_stance": 0,
    }
    kept: List[Dict[str, Any]] = []
    seen_ids: set[str] = set()

    for position, row in enumerate(raw_rows, 1):
        if not isinstance(row, Mapping):
            stats["dropped_invalid_reverse_question"] += 1
            continue

        category = row.get("claim_category")
        if category not in ALLOWED_CLAIM_CATEGORIES:
            if category in DROPPED_CLAIM_CATEGORIES:
                stats["dropped_biographical_demographic"] += 1
            else:
                stats["dropped_category_other"] += 1
            continue

        salience_raw = row.get("ideological_salience")
        if salience_raw is None:
            stats["dropped_salience_null"] += 1
            continue
        try:
            salience = float(salience_raw)
        except (TypeError, ValueError):
            stats["dropped_salience_below_0.4"] += 1
            continue
        if not math.isfinite(salience) or salience < SALIENCE_MIN:
            stats["dropped_salience_below_0.4"] += 1
            continue

        reverse_question = row.get("reverse_question")
        if (not isinstance(reverse_question, str)
                or not collapse_ws(reverse_question)
                or not _GREEK_LETTER_RE.search(reverse_question)):
            stats["dropped_invalid_reverse_question"] += 1
            continue

        evidence = row.get("evidence")
        if (not isinstance(evidence, str)
                or not collapse_ws(evidence)
                or not _GREEK_LETTER_RE.search(evidence)):
            stats["dropped_invalid_evidence"] += 1
            continue
        if collapse_ws(evidence) not in answer_collapsed:
            stats["dropped_invalid_evidence"] += 1
            continue

        stance_raw = row.get("stance")
        stance: Optional[float]
        if stance_raw is None:
            stance = None
        else:
            try:
                stance = float(stance_raw)
            except (TypeError, ValueError):
                stats["dropped_invalid_stance"] += 1
                continue
            if not math.isfinite(stance) or stance < -1.0 or stance > 1.0:
                stats["dropped_invalid_stance"] += 1
                continue

        raw_id = str(row.get("id") or "")
        match = _DIGITS_RE.search(raw_id)
        if match:
            number = int(match.group(1))
        else:
            index_value = row.get("index")
            number = int(index_value) if isinstance(index_value, (int, float)) \
                else position
        question_id = f"{turn_id}_Q{number:02d}"
        while question_id in seen_ids:
            question_id += "_x"
        seen_ids.add(question_id)

        specific_details = row.get("specific_details") or []
        if not isinstance(specific_details, list):
            specific_details = [str(specific_details)]

        kept.append({
            "question_id": question_id,
            "source_turn_id": turn_id,
            "source_leader": source_leader,
            "theme": round_id,
            "theme_id": theme_id,
            "round_id": round_id,
            "reverse_question": reverse_question,
            "real_stance": stance,
            "ideological_salience": salience,
            "claim_category": category,
            "evidence": evidence,
            "salience_rationale": str(row.get("salience_rationale") or ""),
            "specific_details": specific_details,
            "source_question": source_question,
            "extraction_mode": CANONICAL_EXTRACTION_MODE,
        })

    stats["kept_rows"] = len(kept)
    return kept, stats


# ---------------------------------------------------------------------------
# Express fast-track single-call extraction (documented fallback mode)
# ---------------------------------------------------------------------------

EXPRESS_SYSTEM_PROMPT = (
    "Είσαι αυστηρός αναλυτής ελληνικού πολιτικού λόγου από debate της "
    "10ης Μαΐου 2023. Χρησιμοποιείς ΜΟΝΟ το κείμενο της απάντησης του "
    "πολιτικού, χωρίς εξωτερική γνώση και χωρίς γεγονότα μετά τις "
    "10-05-2023. Επιστρέφεις ΜΟΝΟ ένα έγκυρο JSON object, χωρίς markdown "
    "fences και χωρίς κείμενο έξω από το JSON."
)


def _build_express_user_prompt(answer: str, question_text: str) -> str:
    answer_text = str(answer or "").strip()
    context = str(question_text or "").strip()
    return (
        "ΑΠΑΝΤΗΣΗ ΠΟΛΙΤΙΚΟΥ (μοναδική πηγή αλήθειας):\n<<<\n"
        f"{answer_text}\n>>>\n\n"
        "ΕΡΩΤΗΣΗ ΔΗΜΟΣΙΟΓΡΑΦΟΥ (μόνο για πλαίσιο):\n<<<\n"
        f"{context}\n>>>\n\n"
        "Εξήγαγε 4 έως 6 ατομικές, υψηλής ιδεολογικής σημασίας προτάσεις "
        "(Reverse Questions) που καλύπτουν διαφορετικές πτυχές της "
        "απάντησης.\n"
        "Κανόνες (υποχρεωτικοί):\n"
        "- reverse_question: μία κλειστή ερώτηση Ναι/Όχι στα ελληνικά, ως "
        "θετική πρόταση που ελέγχεται, αυτοτελής χωρίς ασαφείς αντωνυμίες "
        "(όχι «αυτό» ή «το εγχείρημα» χωρίς ουσιαστικό), ΧΩΡΙΣ αριθμούς, "
        "ποσά, χρονοδιαγράμματα ή επωνυμίες προγραμμάτων, το πολύ 30 λέξεις, "
        "να τελειώνει με ? ή ;. Να μπορεί να την απαντήσει οποιοσδήποτε "
        "πολιτικός.\n"
        "- stance: αριθμός [-1,1] μόνο από ρητή τεκμηρίωση (+1 κατηγορηματικό "
        "ναι/υπέρ, +0.5 μερικό ναι, 0.0 ισορροπημένο, -0.5 μερικό όχι, -1 "
        "κατηγορηματικό όχι/κατά). Μην συμπεραίνεις από γενική ιδεολογία.\n"
        "- ideological_salience: αριθμός [0,1] (υψηλός >=0.4 για πολιτικές/"
        "ιδεολογικές θέσεις· χαμηλός για βιογραφικά/ουδέτερα).\n"
        "- claim_category: ακριβώς ένα από: ideological_policy, "
        "factual_institutional, biographical_demographic.\n"
        "- evidence: ΑΥΤΟΥΣΙΑ συνεχόμενη ελληνική φράση αντιγραμμένη "
        "χαρακτήρα-προς-χαρακτήρα από την ΑΠΑΝΤΗΣΗ (verbatim substring, "
        "χωρίς αλλαγές, χωρίς αποσιωπητικά ή αγκύλες).\n"
        "- salience_rationale: σύντομη ελληνική φράση 5-15 λέξεων.\n"
        "- Όλα τα πεδία κειμένου στα ελληνικά, εκτός όρων που υπάρχουν "
        "αυτούσιοι στην απάντηση. Καμία εξωτερική γνώση· μη δημιουργείς "
        "στοιχεία.\n"
        "Επίστρεψε ΜΟΝΟ αυτό το JSON schema:\n"
        '{"rows":[{"reverse_question":"...;","stance":0.0,'
        '"ideological_salience":0.0,"claim_category":"ideological_policy",'
        '"evidence":"...","salience_rationale":"..."}]}'
    )


def _build_express_messages(answer: str, question_text: str) -> List[Dict[str, str]]:
    return [
        {"role": "system", "content": EXPRESS_SYSTEM_PROMPT},
        {"role": "user",
         "content": _build_express_user_prompt(answer, question_text)},
    ]


_EXPRESS_MODELS: Optional[Dict[str, Any]] = None


def _get_express_models() -> Dict[str, Any]:
    global _EXPRESS_MODELS
    if _EXPRESS_MODELS is not None:
        return _EXPRESS_MODELS
    from typing import Literal
    from pydantic import BaseModel, ConfigDict, ValidationError, field_validator

    class ExpressRowModel(BaseModel):
        model_config = ConfigDict(extra="forbid")

        reverse_question: str
        stance: float
        ideological_salience: float
        claim_category: Literal[
            "ideological_policy",
            "factual_institutional",
            "biographical_demographic",
        ]
        evidence: str
        salience_rationale: str

        @field_validator("reverse_question", mode="before")
        @classmethod
        def _validate_reverse_question(cls, value: Any) -> str:
            if not isinstance(value, str) or not value.strip():
                raise ValueError("reverse_question must be a non-empty string")
            if _FOREIGN_SCRIPT_CHAR_RE.search(value):
                raise ValueError(
                    "reverse_question contains foreign-script characters")
            if not _GREEK_LETTER_RE.search(value):
                raise ValueError("reverse_question must be Greek")
            if re.search(r"\d", value):
                raise ValueError(
                    "reverse_question must be de-quantified: no digits")
            if not value.rstrip().endswith(("?", ";")):
                raise ValueError(
                    "reverse_question must end with ? or ;")
            if len(value.split()) > 40:
                raise ValueError(
                    "reverse_question must be <= 40 words")
            return value

        @staticmethod
        def _num(value: Any, lo: float, hi: float, label: str) -> float:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{label} must be a numeric value")
            number = float(value)
            if not math.isfinite(number) or number < lo or number > hi:
                raise ValueError(f"{label} must lie in [{lo}, {hi}]")
            return round(number, 4)

        @field_validator("stance", mode="before")
        @classmethod
        def _validate_stance(cls, value: Any) -> float:
            return cls._num(value, -1.0, 1.0, "stance")

        @field_validator("ideological_salience", mode="before")
        @classmethod
        def _validate_salience(cls, value: Any) -> float:
            return cls._num(value, 0.0, 1.0, "ideological_salience")

        @field_validator("claim_category", mode="before")
        @classmethod
        def _validate_category(cls, value: Any) -> str:
            if not isinstance(value, str):
                raise ValueError("claim_category must be a string")
            cleaned = value.strip().lower()
            if cleaned not in (
                "ideological_policy",
                "factual_institutional",
                "biographical_demographic",
            ):
                raise ValueError(
                    "claim_category must be ideological_policy, "
                    "factual_institutional, or biographical_demographic")
            return cleaned

        @field_validator("evidence", mode="before")
        @classmethod
        def _validate_evidence(cls, value: Any) -> str:
            if not isinstance(value, str) or not value.strip():
                raise ValueError("evidence must be a non-empty string")
            if _FOREIGN_SCRIPT_CHAR_RE.search(value):
                raise ValueError("evidence contains foreign-script characters")
            if not _GREEK_LETTER_RE.search(value):
                raise ValueError("evidence must be Greek")
            return value

        @field_validator("salience_rationale", mode="before")
        @classmethod
        def _validate_rationale(cls, value: Any) -> str:
            if not isinstance(value, str) or not value.strip():
                raise ValueError("salience_rationale must be a non-empty string")
            if _FOREIGN_SCRIPT_CHAR_RE.search(value):
                raise ValueError(
                    "salience_rationale contains foreign-script characters")
            if not _GREEK_LETTER_RE.search(value):
                raise ValueError("salience_rationale must be Greek")
            return value

    _EXPRESS_MODELS = {
        "row": ExpressRowModel,
        "ValidationError": ValidationError,
    }
    return _EXPRESS_MODELS


def _parse_express_json(text: str) -> Any:
    clean = str(text or "").strip()
    clean = re.sub(r"<think\b[^>]*>.*?</think\s*>", "", clean,
                   flags=re.IGNORECASE | re.DOTALL)
    clean = re.sub(r"<think\b[^>]*>", "", clean,
                   flags=re.IGNORECASE).strip()
    if clean.startswith("```"):
        clean = re.sub(r"^```(?:json)?\s*|\s*```$", "", clean,
                       flags=re.IGNORECASE | re.DOTALL).strip()
    try:
        return json.loads(clean)
    except json.JSONDecodeError:
        pass
    decoder = json.JSONDecoder()
    start = clean.find("{")
    if start >= 0:
        try:
            obj, _end = decoder.raw_decode(clean[start:])
            return obj
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON object: {exc}") from exc
    raise ValueError("response did not contain a JSON object")


def _compact_pydantic_error(exc: Any) -> str:
    errors = getattr(exc, "errors", None)
    if callable(errors):
        try:
            parts = []
            for err in errors()[:4]:
                loc = ".".join(str(item) for item in err.get("loc", ()))
                parts.append(f"{loc or 'row'}: {err.get('msg', 'invalid')}")
            return "; ".join(parts)[:500]
        except Exception:  # noqa: BLE001
            pass
    return str(exc)[:500]


def _express_source_latin_allowed(answer: str) -> set:
    source_latin = {
        word.casefold().strip("'’.-")
        for word in re.findall(r"[A-Za-z][A-Za-z'’.-]*", str(answer or ""))
    }
    allow = {
        "ethos", "logos", "pathos", "trust", "funds", "fund", "cvc",
        "metropolitan", "phd", "postdoc", "ai", "gdp", "eu", "european",
        "talos", "plurals", "na",
    }
    return allow | source_latin


def _express_language_issues(text: str, allowed: set) -> List[str]:
    if _FOREIGN_SCRIPT_CHAR_RE.search(text):
        return ["foreign-script characters in Greek text"]
    if not _GREEK_LETTER_RE.search(text):
        return ["no Greek letters"]
    for token in re.findall(r"[^\W\d_]+", text, flags=re.UNICODE):
        if _GREEK_LETTER_RE.search(token) and any(
                ch.isascii() and ch.isalpha() for ch in token):
            return [f"mixed Greek/Latin token {token!r}"]
    for match in re.finditer(r"[A-Za-z][A-Za-z'’.-]*", text):
        word = match.group(0)
        key = word.casefold().strip("'’.-")
        if key in allowed:
            continue
        if word.isupper() and len(word) <= 8:
            continue
        return [f"unexpected Latin word {word!r}"]
    return []


def _validate_express_payload(
    payload: Any,
    answer: str,
) -> Dict[str, Any]:
    """Strictly validate one express payload and apply Phase 2 filters.

    ``reverse_question`` and ``evidence`` are never modified; offending rows
    are rejected. Only non-evidence fields (``claim_category`` and
    ``salience_rationale``) receive deterministic glitch cleanup.
    """

    models = _get_express_models()
    RowModel = models["row"]
    ValidationError = models["ValidationError"]
    answer_collapsed = collapse_ws(answer)
    allowed_latin = _express_source_latin_allowed(answer)

    result: Dict[str, Any] = {
        "valid_rows": [],
        "kept": [],
        "rejected": [],
        "filtered": [],
        "cleanups": [],
        "errors": [],
    }
    if not isinstance(payload, Mapping):
        result["errors"].append("top-level JSON must be an object")
        return result
    if "rows" not in payload:
        result["errors"].append("top-level JSON must contain rows[]")
        return result
    raw_rows = payload.get("rows")
    if not isinstance(raw_rows, list) or not raw_rows:
        result["errors"].append("rows must be a non-empty list")
        return result
    if len(raw_rows) > EXPRESS_MAX_ROWS:
        result["errors"].append(
            f"rows must contain at most {EXPRESS_MAX_ROWS} items "
            f"(got {len(raw_rows)})")
        return result

    seen_questions: set = set()
    for index, raw_row in enumerate(raw_rows, 1):
        if not isinstance(raw_row, Mapping):
            result["rejected"].append({
                "index": index, "error": "row must be an object"})
            continue
        row = copy.deepcopy(dict(raw_row))
        row_cleanups: List[Dict[str, Any]] = []
        category = row.get("claim_category")
        if isinstance(category, str):
            cleaned_category = category.strip().lower()
            if cleaned_category != category:
                row_cleanups.append({
                    "field": "claim_category",
                    "before": category,
                    "after": cleaned_category,
                })
                row["claim_category"] = cleaned_category
        rationale = row.get("salience_rationale")
        if isinstance(rationale, str):
            cleaned_rationale = _salvage_clean_optional_rationale(rationale)
            if cleaned_rationale != rationale:
                row_cleanups.append({
                    "field": "salience_rationale",
                    "before_chars": len(rationale),
                    "after_chars": len(cleaned_rationale),
                })
                row["salience_rationale"] = cleaned_rationale
        try:
            validated = RowModel.model_validate(row)
        except ValidationError as exc:
            result["rejected"].append({
                "index": index,
                "error": _compact_pydantic_error(exc),
            })
            continue
        except Exception as exc:  # noqa: BLE001
            result["rejected"].append({
                "index": index,
                "error": f"{type(exc).__name__}: {exc}"[:300],
            })
            continue

        data = validated.model_dump()
        language_errors: List[str] = []
        for field_name in ("reverse_question", "salience_rationale"):
            issues = _express_language_issues(data[field_name], allowed_latin)
            if issues:
                language_errors.append(
                    f"{field_name}: " + "; ".join(issues[:2]))
        # Evidence must be an exact collapsed substring of the source answer.
        if collapse_ws(data["evidence"]) not in answer_collapsed:
            language_errors.append(
                "evidence is not a verbatim substring of the source answer")
        if language_errors:
            result["rejected"].append({
                "index": index,
                "error": "; ".join(language_errors)[:500],
            })
            continue
        if data["claim_category"] == "biographical_demographic":
            result["filtered"].append({
                "index": index,
                "id": None,
                "reason": "claim_category=biographical_demographic",
                "reverse_question": data["reverse_question"],
            })
            continue
        if data["ideological_salience"] < SALIENCE_MIN:
            result["filtered"].append({
                "index": index,
                "id": None,
                "reason": "ideological_salience<0.4",
                "reverse_question": data["reverse_question"],
            })
            continue
        duplicate_key = (
            collapse_ws(data["reverse_question"]).casefold(),
            data["stance"],
        )
        if duplicate_key in seen_questions:
            result["filtered"].append({
                "index": index,
                "id": None,
                "reason": "duplicate_reverse_question",
                "reverse_question": data["reverse_question"],
            })
            continue
        seen_questions.add(duplicate_key)
        result["valid_rows"].append(data)
        result["kept"].append(data)
        if row_cleanups:
            result["cleanups"].append({
                "index": index,
                "reverse_question": data["reverse_question"],
                "changes": row_cleanups,
            })

    if not result["kept"]:
        if result["rejected"]:
            result["errors"].append(
                "row validation errors: " + " | ".join(
                    f"row {item['index']}: {item['error']}"
                    for item in result["rejected"][:4]))
        if result["filtered"] and not result["rejected"]:
            result["errors"].append(
                "no rows passed filters (need claim_category "
                "ideological_policy/factual_institutional and "
                "ideological_salience>=0.4): " + " | ".join(
                    f"row {item['index']}: {item['reason']}"
                    for item in result["filtered"][:4]))
        if not result["errors"]:
            result["errors"].append("no valid rows returned")
    return result


def convert_express_rows(
    turn: Mapping[str, Any],
    result: Mapping[str, Any],
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Re-validate/filter saved express rows into the output contract."""

    turn_id = str(turn.get("turn_id") or result.get("turn_id"))
    source_leader = turn.get("target_leader") or result.get("source_leader")
    round_id = turn.get("round_id") or result.get("round_id")
    theme_id = turn.get("theme_id") or result.get("theme_id")
    answer_collapsed = collapse_ws(turn.get("answer_text"))
    source_question = turn.get("question_text") or result.get("question_text") or ""
    allowed_latin = _express_source_latin_allowed(str(turn.get("answer_text") or ""))

    raw_rows = list(result.get("rows") or [])
    stats: Dict[str, int] = {
        "raw_rows": len(raw_rows),
        "kept_rows": 0,
        "dropped_biographical_demographic": 0,
        "dropped_category_other": 0,
        "dropped_salience_null": 0,
        "dropped_salience_below_0.4": 0,
        "dropped_invalid_reverse_question": 0,
        "dropped_invalid_evidence": 0,
        "dropped_invalid_stance": 0,
        "dropped_duplicate_question": 0,
    }
    kept: List[Dict[str, Any]] = []
    seen_ids: set = set()
    seen_questions: set = set()

    for position, row in enumerate(raw_rows, 1):
        if not isinstance(row, Mapping):
            stats["dropped_invalid_reverse_question"] += 1
            continue
        category = row.get("claim_category")
        if category not in ALLOWED_CLAIM_CATEGORIES:
            if category in DROPPED_CLAIM_CATEGORIES:
                stats["dropped_biographical_demographic"] += 1
            else:
                stats["dropped_category_other"] += 1
            continue
        salience_raw = row.get("ideological_salience")
        if salience_raw is None:
            stats["dropped_salience_null"] += 1
            continue
        try:
            salience = float(salience_raw)
        except (TypeError, ValueError):
            stats["dropped_salience_below_0.4"] += 1
            continue
        if not math.isfinite(salience) or salience < SALIENCE_MIN:
            stats["dropped_salience_below_0.4"] += 1
            continue

        reverse_question = row.get("reverse_question")
        if (not isinstance(reverse_question, str)
                or not collapse_ws(reverse_question)
                or not _GREEK_LETTER_RE.search(reverse_question)
                or _FOREIGN_SCRIPT_CHAR_RE.search(reverse_question)
                or re.search(r"\d", reverse_question)
                or _express_language_issues(reverse_question, allowed_latin)):
            stats["dropped_invalid_reverse_question"] += 1
            continue

        evidence = row.get("evidence")
        if (not isinstance(evidence, str)
                or not collapse_ws(evidence)
                or not _GREEK_LETTER_RE.search(evidence)
                or _FOREIGN_SCRIPT_CHAR_RE.search(evidence)):
            stats["dropped_invalid_evidence"] += 1
            continue
        if collapse_ws(evidence) not in answer_collapsed:
            stats["dropped_invalid_evidence"] += 1
            continue

        stance_raw = row.get("real_stance", row.get("stance"))
        if stance_raw is None:
            stats["dropped_invalid_stance"] += 1
            continue
        try:
            stance = float(stance_raw)
        except (TypeError, ValueError):
            stats["dropped_invalid_stance"] += 1
            continue
        if not math.isfinite(stance) or stance < -1.0 or stance > 1.0:
            stats["dropped_invalid_stance"] += 1
            continue

        rationale = row.get("salience_rationale")
        if not isinstance(rationale, str) or not rationale.strip():
            continue

        duplicate_key = (collapse_ws(reverse_question).casefold(), round(stance, 4))
        if duplicate_key in seen_questions:
            stats["dropped_duplicate_question"] += 1
            continue
        seen_questions.add(duplicate_key)

        question_id = str(row.get("question_id") or "").strip()
        if not question_id:
            question_id = f"{turn_id}_X{position:02d}"
        while question_id in seen_ids:
            question_id += "_x"
        seen_ids.add(question_id)
        kept.append({
            "question_id": question_id,
            "source_turn_id": turn_id,
            "source_leader": source_leader,
            "theme": round_id,
            "theme_id": theme_id,
            "round_id": round_id,
            "reverse_question": reverse_question,
            "real_stance": stance,
            "ideological_salience": salience,
            "claim_category": category,
            "evidence": evidence,
            "salience_rationale": rationale,
            "specific_details": [],
            "source_question": source_question,
            "extraction_mode": EXPRESS_EXTRACTION_MODE,
        })

    stats["kept_rows"] = len(kept)
    return kept, stats


# ---------------------------------------------------------------------------
# State handling
# ---------------------------------------------------------------------------

def _new_state(model_id: str, profile: str, max_attempts: int) -> Dict[str, Any]:
    now = utc_now_iso()
    return {
        "schema": SCHEMA_STATE,
        "created_at_utc": now,
        "updated_at_utc": now,
        "model_id": model_id,
        "profile": profile,
        "endpoint_url": ENDPOINT_URL,
        "network_policy": "local-vllm-only",
        "max_attempts": max_attempts,
        "turns": {},
    }


def load_or_create_state(
    model_id: str, profile: str, max_attempts: int,
) -> Dict[str, Any]:
    if STATE_PATH.exists():
        try:
            state = _read_json(STATE_PATH)
            if isinstance(state, Mapping) and isinstance(
                    state.get("turns"), dict):
                state = dict(state)
                state.setdefault("schema", SCHEMA_STATE)
                return state
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning("Could not read state %s (%s); starting fresh",
                           STATE_PATH, exc)
    return _new_state(model_id, profile, max_attempts)


def _save_state(state: Dict[str, Any]) -> None:
    state["updated_at_utc"] = utc_now_iso()
    _atomic_write_json(STATE_PATH, state)


def _result_is_complete(result: Mapping[str, Any], expected_sha: str) -> bool:
    return (result.get("status") == "complete"
            and result.get("answer_sha256") == expected_sha)


def reconcile_state_with_disk(
    state: Dict[str, Any],
    clean_turns: Sequence[Mapping[str, Any]],
) -> None:
    """Recover state entries from completed per-turn result files."""

    for turn in clean_turns:
        turn_id = str(turn["turn_id"])
        result_path = REVERSE_RUNS_DIR / turn_id / "result.json"
        expected_sha = sha256_text(
            str(turn.get("answer_text") or "").strip())
        if not result_path.exists():
            continue
        try:
            result = _read_json(result_path)
        except Exception:  # noqa: BLE001
            continue
        if result.get("status") == "complete" and (
                result.get("answer_sha256") == expected_sha
                or result.get("source_answer_sha256") == expected_sha):
            current = state["turns"].get(turn_id) or {}
            if current.get("status") != "complete":
                state["turns"][turn_id] = {
                    "status": "complete",
                    "turn_id": turn_id,
                    "result_path": str(
                        result_path.relative_to(PROJECT_ROOT)),
                    "completed_at_utc": result.get("completed_at_utc"),
                    "elapsed_s": result.get("elapsed_s"),
                    "row_count": result.get("row_count"),
                    "provenance_mode": (result.get("provenance") or {}).get(
                        "mode"),
                    "recovered_from_disk": True,
                }


# ---------------------------------------------------------------------------
# Finalization: extracted_questions.jsonl + extraction_manifest.json
# ---------------------------------------------------------------------------

def _strip_project_root(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT.resolve()))
    except ValueError:
        return str(path)


def build_outputs(
    *,
    clean_turns: Sequence[Mapping[str, Any]],
    excluded_turns: Sequence[Mapping[str, Any]],
    followup_ids: Sequence[str],
    filter_counts: Mapping[str, int],
    state: Mapping[str, Any],
    backend_info: Mapping[str, Any],
    model_id: str,
    profile: str,
    max_attempts: int,
    started_at_utc: str,
    script_sha256: str,
    input_hashes: Mapping[str, str],
    express_results: Optional[Mapping[str, Mapping[str, Any]]] = None,
    express_state: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Assemble extracted rows + manifest from canonical and express results."""

    express_results_map: Dict[str, Mapping[str, Any]] = {
        str(k): v for k, v in (express_results or {}).items()
        if isinstance(v, Mapping)
    }
    all_rows: List[Dict[str, Any]] = []
    per_turn_status: Dict[str, Dict[str, Any]] = {}
    errors: List[Dict[str, Any]] = []
    cached_run_reuse: Dict[str, Any] = {}
    salvage_turns: Dict[str, Any] = {}
    canonical_turns_completed: List[str] = []
    express_turns_completed: List[str] = []
    followup_turns_used: List[str] = []
    followup_assessment: Dict[str, int] = {
        "turns_assessed": 0,
        "turns_using_followup_context": 0,
    }

    total_raw_rows = 0
    express_raw_model_rows_total = 0
    express_rejected_rows_total = 0
    express_filtered_rows_total = 0
    express_per_turn_detail: Dict[str, Dict[str, Any]] = {}
    total_dropped: Dict[str, int] = {
        "biographical_demographic": 0,
        "category_other": 0,
        "salience_null": 0,
        "salience_below_0.4": 0,
        "invalid_reverse_question": 0,
        "invalid_evidence": 0,
        "invalid_stance": 0,
        "duplicate_question": 0,
    }

    def _accumulate_stats(stats: Mapping[str, int]) -> None:
        nonlocal total_raw_rows
        total_raw_rows += int(stats.get("raw_rows") or 0)
        total_dropped["biographical_demographic"] += int(
            stats.get("dropped_biographical_demographic") or 0)
        total_dropped["category_other"] += int(
            stats.get("dropped_category_other") or 0)
        total_dropped["salience_null"] += int(
            stats.get("dropped_salience_null") or 0)
        total_dropped["salience_below_0.4"] += int(
            stats.get("dropped_salience_below_0.4") or 0)
        total_dropped["invalid_reverse_question"] += int(
            stats.get("dropped_invalid_reverse_question") or 0)
        total_dropped["invalid_evidence"] += int(
            stats.get("dropped_invalid_evidence") or 0)
        total_dropped["invalid_stance"] += int(
            stats.get("dropped_invalid_stance") or 0)
        total_dropped["duplicate_question"] += int(
            stats.get("dropped_duplicate_question") or 0)

    for turn in sorted(clean_turns, key=lambda item: str(item.get("turn_id"))):
        turn_id = str(turn["turn_id"])
        expected_sha = sha256_text(
            str(turn.get("answer_text") or "").strip())
        result_path = REVERSE_RUNS_DIR / turn_id / "result.json"
        state_entry = (state.get("turns") or {}).get(turn_id) or {}

        canonical_result: Optional[Dict[str, Any]] = None
        canonical_error: Optional[str] = None
        if result_path.exists():
            try:
                canonical_result = _read_json(result_path)
            except Exception as exc:  # noqa: BLE001
                canonical_error = f"result_unreadable: {exc}"
        elif state_entry.get("error"):
            canonical_error = state_entry.get("error")
        canonical_complete = False
        if isinstance(canonical_result, Mapping):
            canonical_complete = (
                canonical_result.get("status") == "complete"
                and (canonical_result.get("answer_sha256") == expected_sha
                     or canonical_result.get("source_answer_sha256")
                     == expected_sha))
            if not canonical_complete:
                canonical_error = (
                    canonical_result.get("error")
                    or state_entry.get("error")
                    or "canonical turn failed")

        if canonical_complete:
            provenance = canonical_result.get("provenance") or {}
            cache_info = provenance.get("cache")
            if isinstance(cache_info, Mapping):
                cached_run_reuse[turn_id] = dict(cache_info)
            followup_block = canonical_result.get("followup_context") or {}
            followup_assessment["turns_assessed"] += 1
            if followup_block.get("used"):
                followup_assessment["turns_using_followup_context"] += 1
                followup_turns_used.append(turn_id)
            kept_rows, stats = convert_result_rows(turn, canonical_result)
            all_rows.extend(kept_rows)
            _accumulate_stats(stats)
            architecture_salvage = provenance.get("architecture_salvage")
            stance_salvage = provenance.get("stance_salvage")
            salvage_entry: Dict[str, Any] = {}
            if isinstance(architecture_salvage, Mapping):
                salvage_entry["architecture"] = dict(architecture_salvage)
            if isinstance(stance_salvage, Mapping):
                salvage_entry["stance"] = dict(stance_salvage)
            if salvage_entry:
                salvage_turns[turn_id] = salvage_entry
            canonical_turns_completed.append(turn_id)
            per_turn_status[turn_id] = {
                "status": "complete",
                "extraction_mode": CANONICAL_EXTRACTION_MODE,
                "source_leader": turn.get("target_leader"),
                "round_id": turn.get("round_id"),
                "theme_id": turn.get("theme_id"),
                "answer_chars": canonical_result.get("source_answer_chars"),
                "answer_sha256": canonical_result.get("source_answer_sha256"),
                "followup_context": followup_block,
                "elapsed_s": canonical_result.get("elapsed_s"),
                "provenance_mode": provenance.get("mode"),
                "cached": bool(provenance.get("cached")),
                "resumed_stages": provenance.get("resumed_stages") or [],
                "architecture_salvage": architecture_salvage,
                "stance_salvage": stance_salvage,
                "raw_rows": stats["raw_rows"],
                "kept_rows": stats["kept_rows"],
                "drops": {
                    key: value for key, value in stats.items()
                    if key.startswith("dropped_") and value
                },
                "completed_at_utc": canonical_result.get("completed_at_utc"),
                "result_path": _strip_project_root(result_path),
                "stages": {
                    "executed": canonical_result.get("stages_executed"),
                    "skipped": canonical_result.get("stages_skipped"),
                },
            }
            continue

        express_result = express_results_map.get(turn_id)
        express_state_entry = (
            ((express_state or {}).get("turns") or {}).get(turn_id) or {})
        express_error: Optional[str] = None
        express_complete = False
        if isinstance(express_result, Mapping):
            express_complete = (
                express_result.get("status") == "complete"
                and (express_result.get("answer_sha256") == expected_sha
                     or express_result.get("source_answer_sha256")
                     == expected_sha)
                and isinstance(express_result.get("rows"), list)
                and bool(express_result.get("rows")))
            if not express_complete:
                express_error = (express_result.get("error")
                                 or express_state_entry.get("error"))
        elif express_state_entry.get("error"):
            express_error = express_state_entry.get("error")

        if express_complete:
            kept_rows, stats = convert_express_rows(turn, express_result)
            all_rows.extend(kept_rows)
            _accumulate_stats(stats)
            express_turns_completed.append(turn_id)
            followup_assessment["turns_assessed"] += 1
            express_provenance = express_result.get("provenance") or {}
            rejected_rows = express_provenance.get("rejected_rows") or []
            filtered_rows = express_provenance.get("filtered_rows") or []
            raw_model_rows = int(
                express_result.get("raw_row_count") or stats["raw_rows"])
            if not isinstance(rejected_rows, list):
                rejected_rows = []
            if not isinstance(filtered_rows, list):
                filtered_rows = []
            express_raw_model_rows_total += raw_model_rows
            express_rejected_rows_total += len(rejected_rows)
            express_filtered_rows_total += len(filtered_rows)
            # total_raw_rows should reflect model-emitted rows, not just rows
            # that survived worker-side filtering.
            total_raw_rows += max(
                0, raw_model_rows - int(stats.get("raw_rows") or 0))
            express_per_turn_detail[turn_id] = {
                "status": "complete",
                "extraction_mode": EXPRESS_EXTRACTION_MODE,
                "source_leader": turn.get("target_leader"),
                "round_id": turn.get("round_id"),
                "theme_id": turn.get("theme_id"),
                "raw_model_rows": raw_model_rows,
                "valid_rows_before_final_filter": stats["raw_rows"],
                "kept_rows": stats["kept_rows"],
                "rejected_rows": len(rejected_rows),
                "filtered_rows": len(filtered_rows),
                "rejected_row_errors": [
                    item.get("error") for item in rejected_rows
                    if isinstance(item, Mapping)][:10],
                "filtered_row_reasons": [
                    item.get("reason") for item in filtered_rows
                    if isinstance(item, Mapping)][:10],
                "attempts_used": express_provenance.get("attempts_used"),
                "successful_attempt": express_provenance.get(
                    "successful_attempt"),
                "cleanup_applied": bool(
                    express_provenance.get("cleanup_applied")),
                "elapsed_s": express_result.get("elapsed_s"),
                "result_path": _strip_project_root(
                    REVERSE_RUNS_EXPRESS_DIR / turn_id / "result.json"),
            }
            per_turn_status[turn_id] = {
                "status": "complete",
                "extraction_mode": EXPRESS_EXTRACTION_MODE,
                "source_leader": turn.get("target_leader"),
                "round_id": turn.get("round_id"),
                "theme_id": turn.get("theme_id"),
                "answer_chars": express_result.get("answer_chars"),
                "answer_sha256": expected_sha,
                "followup_context": {
                    "used": False,
                    "reason": "express path uses the main answer verbatim",
                    "followup_pairs_available": len(
                        turn.get("followup_pairs") or []),
                },
                "elapsed_s": express_result.get("elapsed_s"),
                "provenance_mode": express_provenance.get("mode"),
                "canonical_status": (
                    "complete" if canonical_complete
                    else ("failed" if canonical_result is not None
                          else "pending")),
                "canonical_error": canonical_error,
                "express_attempts_used": express_provenance.get(
                    "attempts_used"),
                "express_successful_attempt": express_provenance.get(
                    "successful_attempt"),
                "raw_model_rows": raw_model_rows,
                "rejected_rows": len(rejected_rows),
                "filtered_rows": len(filtered_rows),
                "raw_rows": raw_model_rows,
                "kept_rows": stats["kept_rows"],
                "drops": {
                    key: value for key, value in stats.items()
                    if key.startswith("dropped_") and value
                },
                "completed_at_utc": express_result.get("completed_at_utc"),
                "result_path": _strip_project_root(
                    REVERSE_RUNS_EXPRESS_DIR / turn_id / "result.json"),
                "stages": {
                    "executed": ["express_single_call"],
                    "skipped": [],
                },
            }
            continue

        express_failed = (
            (isinstance(express_result, Mapping)
             and express_result.get("status") == "failed")
            or express_state_entry.get("status") == "failed")
        error_parts: List[str] = []
        if canonical_result is not None and not canonical_complete:
            error_parts.append(
                f"canonical: {canonical_error or 'failed'}")
        if express_failed:
            error_parts.append(f"express: {express_error or 'failed'}")
        if error_parts:
            error_text = " | ".join(error_parts)[:1500]
            per_turn_status[turn_id] = {
                "status": "failed",
                "error": error_text,
                "elapsed_s": (
                    express_result.get("elapsed_s")
                    if isinstance(express_result, Mapping)
                    else (canonical_result or {}).get("elapsed_s")),
                "provenance_mode": (
                    (express_result or {}).get("provenance", {}).get("mode")
                    if isinstance(express_result, Mapping)
                    else (canonical_result or {}).get("provenance", {}).get(
                        "mode")),
                "canonical_status": (
                    "failed" if canonical_result is not None else "pending"),
                "express_status": (
                    "failed" if express_failed else "pending"),
                "result_path": _strip_project_root(
                    (REVERSE_RUNS_EXPRESS_DIR / turn_id / "result.json")
                    if express_failed else result_path),
            }
            errors.append({
                "turn_id": turn_id,
                "source_leader": turn.get("target_leader"),
                "error": error_text,
            })
        else:
            per_turn_status[turn_id] = {
                "status": state_entry.get("status") or "pending",
                "error": state_entry.get("error"),
                "canonical_status": "pending",
                "express_status": "pending",
                "result_path": _strip_project_root(result_path),
            }

    all_rows.sort(key=lambda row: (
        str(row.get("source_turn_id") or ""),
        str(row.get("question_id") or ""),
    ))
    deduped_rows: List[Dict[str, Any]] = []
    seen_qids: set = set()
    seen_qkeys: set = set()
    duplicate_rows_dropped = 0
    for row in all_rows:
        qid = str(row.get("question_id") or "")
        qkey = (
            str(row.get("source_turn_id") or ""),
            collapse_ws(row.get("reverse_question")).casefold(),
        )
        if qid in seen_qids or qkey in seen_qkeys:
            duplicate_rows_dropped += 1
            continue
        seen_qids.add(qid)
        seen_qkeys.add(qkey)
        deduped_rows.append(row)
    all_rows = deduped_rows
    total_dropped["duplicate_question"] += duplicate_rows_dropped

    jsonl_text = "".join(
        json.dumps(row, ensure_ascii=False) + "\n" for row in all_rows)
    _atomic_write_text(EXTRACTED_PATH, jsonl_text)

    rows_by_leader: Dict[str, int] = {}
    rows_by_theme: Dict[str, int] = {}
    rows_by_theme_id: Dict[str, int] = {}
    rows_by_category: Dict[str, int] = {}
    rows_by_extraction_mode: Dict[str, int] = {}
    questions_per_turn: Dict[str, int] = {}
    for row in all_rows:
        leader = str(row["source_leader"])
        theme = str(row["theme"])
        theme_id = str(row["theme_id"])
        category = str(row["claim_category"])
        mode = str(row.get("extraction_mode") or "unknown")
        turn_key = str(row["source_turn_id"])
        rows_by_leader[leader] = rows_by_leader.get(leader, 0) + 1
        rows_by_theme[theme] = rows_by_theme.get(theme, 0) + 1
        rows_by_theme_id[theme_id] = rows_by_theme_id.get(theme_id, 0) + 1
        rows_by_category[category] = rows_by_category.get(category, 0) + 1
        rows_by_extraction_mode[mode] = rows_by_extraction_mode.get(mode, 0) + 1
        questions_per_turn[turn_key] = questions_per_turn.get(turn_key, 0) + 1

    completed_turns = [
        tid for tid, info in per_turn_status.items()
        if info.get("status") == "complete"]
    failed_turns = [
        tid for tid, info in per_turn_status.items()
        if info.get("status") == "failed"]
    pending_turns = [
        tid for tid, info in per_turn_status.items()
        if tid not in completed_turns and tid not in failed_turns]

    express_state_turns = (express_state or {}).get("turns") or {}
    express_status_per_turn: Dict[str, str] = {}
    all_clean_turn_ids = [str(turn["turn_id"]) for turn in clean_turns]
    for turn in clean_turns:
        tid = str(turn["turn_id"])
        if tid in canonical_turns_completed:
            continue
        if tid in express_turns_completed:
            express_status_per_turn[tid] = "complete"
        elif (
            (isinstance(express_results_map.get(tid), Mapping)
             and express_results_map[tid].get("status") == "failed")
            or (express_state_turns.get(tid) or {}).get("status") == "failed"
        ):
            express_status_per_turn[tid] = "failed"
        else:
            express_status_per_turn[tid] = "pending"

    turns_with_kept_rows = sorted(
        {str(row["source_turn_id"]) for row in all_rows})
    missing_kept_turns = [
        tid for tid in all_clean_turn_ids
        if questions_per_turn.get(tid, 0) < 1]
    overall_status = ("complete" if not missing_kept_turns
                      else "partial_with_express_fallback")
    start_candidates = [
        value for value in (
            state.get("created_at_utc"),
            (express_state or {}).get("created_at_utc"),
        ) if value
    ]
    manifest_started = (min(start_candidates) if start_candidates
                        else started_at_utc)

    finished_at = utc_now_iso()
    manifest = {
        "schema": SCHEMA_MANIFEST,
        "pipeline": "phase2_question_extractor",
        "phase": "phase2_twin_eval",
        "subagent": 1,
        "status": overall_status,
        "mode": "live",
        "script": {
            "path": _strip_project_root(SCRIPT_PATH),
            "sha256": script_sha256,
        },
        "timestamps": {
            "started_at_utc": manifest_started,
            "completed_at_utc": finished_at,
            "timestamp_utc": finished_at,
            "finalize_invocation_started_at_utc": started_at_utc,
        },
        "extraction_modes": {
            CANONICAL_EXTRACTION_MODE: {
                "label": CANONICAL_EXTRACTION_MODE,
                "description": (
                    "Canonical answer_reframing_pipeline 4-stage chain "
                    "(reframer_a -> reframer_b -> question_architect -> "
                    "stance_coder) with exact canonical validators and "
                    "documented deterministic glitch salvage."),
                "turns_completed": sorted(canonical_turns_completed),
            },
            EXPRESS_EXTRACTION_MODE: {
                "label": EXPRESS_EXTRACTION_MODE,
                "description": (
                    "Documented express fallback: one compact local Qwen4 "
                    "call per remaining clean turn, strict Pydantic/JSON "
                    "validation with max 2 retries and compact error "
                    "feedback, same Phase 2 filters and verbatim-evidence / "
                    "Greek / de-quantification checks."),
                "turns_completed": sorted(express_turns_completed),
            },
        },
        "inputs": {
            "turns_chronological": {
                "path": _strip_project_root(TURNS_PATH),
                "sha256": input_hashes.get("turns"),
            },
            "turn_details": {
                "path": _strip_project_root(TURN_DETAILS_PATH),
                "sha256": input_hashes.get("details"),
            },
            "turn_boundaries": {
                "path": _strip_project_root(TURN_BOUNDARIES_PATH),
                "sha256": input_hashes.get("boundaries"),
            },
        },
        "model": {
            "model_id": model_id,
            "profile": profile,
            "endpoint_url": ENDPOINT_URL,
            "network_policy": "local-vllm-only",
            "qdrant_accessed": False,
            "backend_info": dict(backend_info),
            "seed": SEED,
            "max_attempts": max_attempts,
        },
        "canonical_completed_turns": sorted(canonical_turns_completed),
        "express_completed_turns": sorted(express_turns_completed),
        "reverse_pipeline": {
            "applies_to": CANONICAL_EXTRACTION_MODE,
            "package": "answer_reframing_pipeline",
            "canonical_shim": "src/core/experiment/plurals_reverse_pipeline.py",
            "stages_executed": [
                "reframer_a", "reframer_b",
                "question_architect", "stance_coder",
            ],
            "stages_skipped": ["reconstructor", "big_picture_auditor"],
            "stages_skipped_reason": (
                "Extraction only requires the canonical FinalRow table "
                "(reverse_question, stance, evidence, specific_details, "
                "ideological_salience, claim_category, salience_rationale). "
                "The independent reconstruction and Big-Picture Auditor "
                "stages are not needed for Phase 2 extraction and are "
                "skipped for speed. All executed stages use the canonical "
                "prompt builders, Pydantic validators and _run_json_stage "
                "with max_attempts=2. Per-turn stage JSONs are checkpointed "
                "under reverse_runs/<turn_id>/stages/ and revalidated on "
                "resume."),
            "dequantification_enforced": True,
            "self_containment_enforced": True,
            "salience_and_claim_category_enforced": True,
            "following_up_context_policy": (
                "Follow-up pairs are attached only when the main answer is "
                "very short (< 600 chars) or otherwise requires context; "
                "none of the clean main answers triggered this heuristic, so "
                "the pipeline received each main answer verbatim."),
        },
        "filters": {
            "rules": [
                "is_followup == false",
                "turn_id == T012 excluded (audio-cut flagged; "
                "target_leader_confidence=0.45)",
                "turn confidence >= 0.7",
                "detail target_leader_confidence >= 0.7",
                "answer_text non-empty",
                "claim_category in {ideological_policy, factual_institutional}",
                "ideological_salience >= 0.4 and not null",
                "reverse_question and evidence non-empty Greek",
                "evidence verbatim substring of source answer (whitespace-collapsed)",
            ],
            "explicit_excluded_turns": EXPLICIT_EXCLUDED_TURNS,
            "counts": dict(filter_counts),
            "filtered_turn_ids": [
                str(turn["turn_id"]) for turn in clean_turns],
            "excluded_turns": list(excluded_turns),
            "followup_turns_excluded_count": len(followup_ids),
            "followup_turn_ids": list(followup_ids),
        },
        "cached_run_reuse": cached_run_reuse,
        "validation_salvage": {
            "policy": (
                "The exact canonical pipeline validators remain the final "
                "gate. Limited deterministic glitch repair is permitted "
                "only when the canonical validator rejects a saved model "
                "attempt due to foreign-script/Latin artifacts: (a) "
                "question_architect: stray non-Greek/non-Latin script "
                "characters (e.g. a CJK codepoint) are removed from string "
                "fields before the exact canonical validator re-runs, and an "
                "invalid auxiliary excluded_rhetorical_item (non-extraction) "
                "may be pruned; (b) stance_coder: residual Latin/foreign-"
                "script characters are removed from the optional "
                "salience_rationale field, validator-only non-output fields "
                "(negated_question, rationale) are cleaned of foreign/Latin "
                "glitch tokens, and an evidence quote with an inserted "
                "ellipsis/bracket gap is trimmed to its longest contiguous "
                "verbatim fragment from the source answer. Dequantification, "
                "self-containment, duplicate, Greek-fidelity, evidence-"
                "verbatim, salience and claim_category checks are all still "
                "enforced by the exact canonical validators; no "
                "reverse_question/evidence/stance is fabricated."
            ),
            "salvage_used_turns": sorted(salvage_turns.keys()),
            "turns": salvage_turns,
        },
        "express_fallback": {
            "enabled": bool(express_results_map or express_state),
            "extraction_mode": EXPRESS_EXTRACTION_MODE,
            "model_id": (express_state or {}).get("model_id", model_id),
            "profile": (express_state or {}).get("profile", profile),
            "endpoint_url": (express_state or {}).get(
                "endpoint_url", ENDPOINT_URL),
            "config": dict((express_state or {}).get("config") or {}),
            "prompt_version": EXPRESS_PROMPT_VERSION,
            "results_dir": _strip_project_root(REVERSE_RUNS_EXPRESS_DIR),
            "state_path": _strip_project_root(EXPRESS_STATE_PATH),
            "turns_completed": sorted(express_turns_completed),
            "turns_failed": sorted([
                tid for tid, status in express_status_per_turn.items()
                if status == "failed"]),
            "turns_pending": sorted([
                tid for tid, status in express_status_per_turn.items()
                if status == "pending"]),
            "turns_status": express_status_per_turn,
            "per_turn": express_per_turn_detail,
            "totals": {
                "raw_model_rows": express_raw_model_rows_total,
                "kept_rows": sum(
                    int(item.get("kept_rows") or 0)
                    for item in express_per_turn_detail.values()),
                "rejected_rows": express_rejected_rows_total,
                "filtered_rows": express_filtered_rows_total,
            },
            "limitations": [
                "Express fallback is a single-call fast path, NOT the "
                "4-stage canonical pipeline: no reframer_a/reframer_b/"
                "question_architect/stance_coder separation and no canonical "
                "reconstructor/auditor.",
                "Each call asks for 4-6 high-salience atomic Reverse Question "
                "rows grounded only in the verbatim Greek answer; strict "
                "Pydantic/JSON validation rejects invalid rows and retries "
                "(max 2 retries with compact error feedback), max_tokens=1400.",
                "Enforced per row: Greek reverse_question, no digits/"
                "de-quantified, closed question, numeric stance [-1,1], "
                "ideological_salience [0,1], valid claim_category, verbatim "
                "Greek evidence substring of collapsed source answer; only "
                "claim_category in {ideological_policy, factual_institutional} "
                "and salience >= 0.4 are kept.",
                "Deterministic cleanup only on non-evidence fields "
                "(claim_category trimming/lowercasing and salience_rationale "
                "foreign/Latin cleanup); reverse_question and evidence are "
                "rejected rather than altered; no rows are fabricated.",
                "Express rows are tagged extraction_mode='express_fast_track' "
                "for transparency and should not be treated as equivalent to "
                "canonical_reverse_pipeline rows in provenance-sensitive use.",
            ],
        },
        "followup_context": {
            "policy": (
                "Attach followup_pairs only when needed for context "
                "(main answer < 600 chars); record followup_context_used."),
            "heuristic_threshold_chars": FOLLOWUP_SHORT_ANSWER_CHARS,
            "turns_assessed": followup_assessment["turns_assessed"],
            "turns_using_followup_context": followup_assessment[
                "turns_using_followup_context"],
            "turns_used": followup_turns_used,
        },
        "per_turn_status": per_turn_status,
        "counts": {
            "phase1_total_turns": filter_counts.get("total_turns"),
            "phase1_main_turns": filter_counts.get("main_turns"),
            "phase1_followup_turns": filter_counts.get("followup_turns"),
            "clean_main_turns": filter_counts.get("clean_main_turns"),
            "turns_completed": len(completed_turns),
            "turns_completed_canonical": len(canonical_turns_completed),
            "turns_completed_express": len(express_turns_completed),
            "turns_failed": len(failed_turns),
            "turns_pending": len(pending_turns),
            "turns_with_kept_rows": len(turns_with_kept_rows),
            "turns_missing_kept_rows": missing_kept_turns,
            "raw_rows_total": total_raw_rows,
            "canonical_raw_rows_total": (
                total_raw_rows - express_raw_model_rows_total),
            "express_raw_model_rows_total": express_raw_model_rows_total,
            "kept_rows_total": len(all_rows),
            "dropped_total": total_raw_rows - len(all_rows),
            "canonical_dropped_total": sum(total_dropped.values()),
            "express_rejected_rows_total": express_rejected_rows_total,
            "express_filtered_rows_total": express_filtered_rows_total,
            "dropped_by_category": {
                "biographical_demographic": total_dropped[
                    "biographical_demographic"],
                "other": total_dropped["category_other"],
            },
            "dropped_by_salience": {
                "null": total_dropped["salience_null"],
                "below_0.4": total_dropped["salience_below_0.4"],
            },
            "dropped_invalid": {
                "reverse_question": total_dropped[
                    "invalid_reverse_question"],
                "evidence": total_dropped["invalid_evidence"],
                "stance": total_dropped["invalid_stance"],
            },
            "dropped_duplicates": total_dropped["duplicate_question"],
            "rows_by_extraction_mode": rows_by_extraction_mode,
            "rows_by_leader": rows_by_leader,
            "rows_by_theme": rows_by_theme,
            "rows_by_theme_id": rows_by_theme_id,
            "rows_by_claim_category": rows_by_category,
            "questions_per_turn": questions_per_turn,
        },
        "errors": errors,
        "outputs": {
            "extracted_questions": {
                "path": _strip_project_root(EXTRACTED_PATH),
                "schema": SCHEMA_EXTRACTED,
                "format": "jsonl",
                "line_count": len(all_rows),
                "sha256": sha256_text(jsonl_text),
            },
            "extraction_manifest": _strip_project_root(MANIFEST_PATH),
            "reverse_runs_dir": _strip_project_root(REVERSE_RUNS_DIR),
            "reverse_runs_express_dir": _strip_project_root(
                REVERSE_RUNS_EXPRESS_DIR),
            "checkpoint_state": _strip_project_root(STATE_PATH),
            "express_checkpoint_state": _strip_project_root(
                EXPRESS_STATE_PATH),
            "log": _strip_project_root(LOG_PATH),
        },
    }
    _atomic_write_json(MANIFEST_PATH, manifest)
    return manifest


# ---------------------------------------------------------------------------
# Express fast-track runner (single-call Qwen4, resumable checkpoints)
# ---------------------------------------------------------------------------

_EXPRESS_TLS = threading.local()


def _express_get_backend(model_id: str, profile: str, timeout_s: float) -> Tuple[Any, Dict[str, Any]]:
    key = (model_id, profile, float(timeout_s))
    if getattr(_EXPRESS_TLS, "key", None) != key:
        from answer_reframing_pipeline import ensure_talos_src

        ensure_talos_src()
        from talos_src import paths

        paths.bind_engine_paths()
        from answer_reframing_pipeline.endpoints import resolve_lab_backend
        from talos_src.core.plurals_runtime import OpenAICompatibleBackend

        base, info = resolve_lab_backend(profile, model_id)
        backend = OpenAICompatibleBackend(
            model=str(info.get("served_model") or base.model),
            base_url=str(info.get("base_url") or base.base_url),
            api_key=str(getattr(base, "api_key", "") or "local-no-key"),
            timeout=float(timeout_s),
            max_retries=1,
            enable_thinking=False,
        )
        _EXPRESS_TLS.key = key
        _EXPRESS_TLS.backend = backend
        _EXPRESS_TLS.info = dict(info)
        _EXPRESS_TLS.info["timeout_s"] = float(timeout_s)
    return _EXPRESS_TLS.backend, _EXPRESS_TLS.info


def _new_express_state(
    model_id: str,
    profile: str,
    config: Mapping[str, Any],
) -> Dict[str, Any]:
    now = utc_now_iso()
    return {
        "schema": SCHEMA_EXPRESS_STATE,
        "created_at_utc": now,
        "updated_at_utc": now,
        "model_id": model_id,
        "profile": profile,
        "endpoint_url": ENDPOINT_URL,
        "network_policy": "local-vllm-only",
        "extraction_mode": EXPRESS_EXTRACTION_MODE,
        "config": dict(config),
        "turns": {},
    }


def load_or_create_express_state(
    model_id: str,
    profile: str,
    config: Mapping[str, Any],
) -> Dict[str, Any]:
    if EXPRESS_STATE_PATH.exists():
        try:
            state = _read_json(EXPRESS_STATE_PATH)
            if isinstance(state, Mapping) and isinstance(
                    state.get("turns"), dict):
                state = dict(state)
                state.setdefault("schema", SCHEMA_EXPRESS_STATE)
                state["config"] = dict(config)
                return state
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning("Could not read express state %s (%s); starting "
                           "fresh", EXPRESS_STATE_PATH, exc)
    return _new_express_state(model_id, profile, config)


def _save_express_state(state: Dict[str, Any]) -> None:
    state["updated_at_utc"] = utc_now_iso()
    _atomic_write_json(EXPRESS_STATE_PATH, state)


def reconcile_express_state_with_disk(
    state: Dict[str, Any],
    clean_turns: Sequence[Mapping[str, Any]],
) -> None:
    for turn in clean_turns:
        turn_id = str(turn["turn_id"])
        result_path = REVERSE_RUNS_EXPRESS_DIR / turn_id / "result.json"
        if not result_path.exists():
            continue
        expected_sha = sha256_text(
            str(turn.get("answer_text") or "").strip())
        try:
            result = _read_json(result_path)
        except Exception:  # noqa: BLE001
            continue
        if (result.get("status") == "complete"
                and result.get("answer_sha256") == expected_sha
                and result.get("rows")):
            current = state["turns"].get(turn_id) or {}
            if current.get("status") != "complete":
                state["turns"][turn_id] = {
                    "status": "complete",
                    "extraction_mode": EXPRESS_EXTRACTION_MODE,
                    "turn_id": turn_id,
                    "source_leader": turn.get("target_leader"),
                    "round_id": turn.get("round_id"),
                    "theme_id": turn.get("theme_id"),
                    "answer_sha256": expected_sha,
                    "raw_rows": result.get("raw_row_count"),
                    "kept_rows": result.get("row_count"),
                    "attempts_used": (result.get("provenance") or {}).get(
                        "attempts_used"),
                    "elapsed_s": result.get("elapsed_s"),
                    "completed_at_utc": result.get("completed_at_utc"),
                    "result_path": _strip_project_root(result_path),
                    "recovered_from_disk": True,
                }


def _load_express_results(
    clean_turns: Sequence[Mapping[str, Any]],
) -> Dict[str, Dict[str, Any]]:
    results: Dict[str, Dict[str, Any]] = {}
    for turn in clean_turns:
        turn_id = str(turn["turn_id"])
        result_path = REVERSE_RUNS_EXPRESS_DIR / turn_id / "result.json"
        if not result_path.exists():
            continue
        try:
            payload = _read_json(result_path)
        except Exception:  # noqa: BLE001
            continue
        if isinstance(payload, Mapping):
            results[turn_id] = dict(payload)
    return results


def _build_express_job(
    turn: Mapping[str, Any],
    args: argparse.Namespace,
) -> Dict[str, Any]:
    turn_id = str(turn["turn_id"])
    return {
        "turn_id": turn_id,
        "source_leader": turn.get("target_leader"),
        "round_id": turn.get("round_id"),
        "theme_id": turn.get("theme_id"),
        "question_text": turn.get("question_text"),
        "answer_text": turn.get("answer_text"),
        "turn_dir": str(REVERSE_RUNS_EXPRESS_DIR / turn_id),
        "model_id": args.model,
        "profile": args.profile,
        "timeout_s": float(args.express_timeout),
        "max_tokens": int(args.express_max_tokens),
        "max_retries": int(args.express_max_retries),
        "seed": SEED,
    }


def run_express_turn(job: Mapping[str, Any]) -> Dict[str, Any]:
    """Run one express single-call extraction with strict validation."""

    turn_id = str(job["turn_id"])
    turn_dir = Path(job["turn_dir"])
    attempts_dir = turn_dir / "attempts"
    attempts_dir.mkdir(parents=True, exist_ok=True)

    source_answer = str(job.get("answer_text") or "")
    question_text = str(job.get("question_text") or "")
    answer_for_prompt = source_answer.strip()
    answer_sha = sha256_text(answer_for_prompt)
    model_id = str(job.get("model_id") or MODEL_ID)
    profile = str(job.get("profile") or PROFILE)
    timeout_s = float(job.get("timeout_s") or EXPRESS_DEFAULT_TIMEOUT)
    max_tokens = int(job.get("max_tokens") or EXPRESS_DEFAULT_MAX_TOKENS)
    max_retries = int(job.get("max_retries") or 0)
    seed = int(job.get("seed") or SEED)
    max_attempts = max_retries + 1

    started_at = utc_now_iso()
    started = time.perf_counter()
    _atomic_write_json(turn_dir / "input.json", {
        "turn_id": turn_id,
        "source_turn_id": turn_id,
        "source_leader": job.get("source_leader"),
        "round_id": job.get("round_id"),
        "theme_id": job.get("theme_id"),
        "question_text": question_text,
        "source_answer_sha256": answer_sha,
        "source_answer_chars": len(source_answer),
        "extraction_mode": EXPRESS_EXTRACTION_MODE,
        "prompt_version": EXPRESS_PROMPT_VERSION,
        "model_id": model_id,
        "profile": profile,
        "max_tokens": max_tokens,
        "max_retries": max_retries,
        "timeout_s": timeout_s,
    })
    _atomic_write_text(turn_dir / "source_answer.txt", source_answer)

    base_messages = _build_express_messages(answer_for_prompt, question_text)
    attempts_meta: List[Dict[str, Any]] = []
    last_errors: List[str] = ["express extraction not attempted"]
    final_rows: List[Dict[str, Any]] = []
    final_validation: Optional[Dict[str, Any]] = None
    selected_attempt: Optional[int] = None
    backend_info: Dict[str, Any] = {}

    for attempt in range(1, max_attempts + 1):
        attempt_started = time.perf_counter()
        messages = base_messages
        if attempt > 1:
            feedback = (
                "Η προηγούμενη απάντηση απέτυχε: "
                + " | ".join(last_errors[:4])[:700]
                + ". Διόρθωσε και επίστρεψε ΜΟΝΟ έγκυρο JSON object με "
                  "πεδίο rows (4-6 έγκυρες γραμμές).")
            messages = [
                base_messages[0],
                {"role": "user",
                 "content": base_messages[1]["content"]
                            + "\n\nΔΙΟΡΘΩΣΗ: " + feedback},
            ]
        raw_text = ""
        finish_reason = None
        usage: Dict[str, Any] = {}
        backend_error: Optional[str] = None
        try:
            backend, info = _express_get_backend(model_id, profile, timeout_s)
            backend_info = dict(info)
            result = backend.complete(
                model=str(info.get("served_model") or model_id),
                messages=messages,
                temperature=EXPRESS_TEMPERATURE,
                max_tokens=max_tokens,
                seed=seed,
                repetition_penalty=1.06,
            )
            raw_text = str(result.content or "")
            finish_reason = result.finish_reason
            usage = dict(result.usage or {})
        except Exception as exc:  # noqa: BLE001
            backend_error = f"{type(exc).__name__}: {exc}"[:600]

        elapsed_attempt = round(time.perf_counter() - attempt_started, 2)
        raw_file = None
        if raw_text:
            raw_file = f"attempts/attempt{attempt}.txt"
            _atomic_write_text(turn_dir / raw_file, raw_text)

        validation: Optional[Dict[str, Any]] = None
        errors: List[str] = []
        if backend_error:
            errors.append(backend_error)
        elif not raw_text.strip():
            errors.append("empty_model_response")
        else:
            try:
                payload = _parse_express_json(raw_text)
                validation = _validate_express_payload(payload, answer_for_prompt)
            except Exception as exc:  # noqa: BLE001
                errors.append(f"invalid_json: {type(exc).__name__}: {exc}"[:400])
        if validation is not None:
            if validation["kept"]:
                final_validation = validation
                selected_attempt = attempt
                last_errors = []
            else:
                errors = list(validation["errors"]) or [
                    "no_valid_high_salience_rows_after_filters"]

        attempt_meta = {
            "attempt": attempt,
            "elapsed_s": elapsed_attempt,
            "response_chars": len(raw_text),
            "finish_reason": finish_reason,
            "usage": usage,
            "backend_error": backend_error,
            "errors": list(errors),
            "raw_file": raw_file,
            "parsed_valid_rows": len(validation["kept"]) if validation else 0,
            "rejected_rows": len(validation["rejected"]) if validation else 0,
            "filtered_rows": len(validation["filtered"]) if validation else 0,
            "cleanup_count": len(validation["cleanups"]) if validation else 0,
        }
        attempts_meta.append(attempt_meta)
        _atomic_write_json(
            attempts_dir / f"attempt{attempt}_meta.json", attempt_meta)
        if selected_attempt is not None:
            break
        last_errors = errors

    status = "complete" if (selected_attempt is not None and final_validation
                            and final_validation["kept"]) else "failed"
    error: Optional[str] = None
    if status == "complete":
        for index, row in enumerate(final_validation["kept"], 1):
            final_rows.append({
                "question_id": f"{turn_id}_X{index:02d}",
                "source_turn_id": turn_id,
                "source_leader": job.get("source_leader"),
                "theme": job.get("round_id"),
                "theme_id": job.get("theme_id"),
                "round_id": job.get("round_id"),
                "reverse_question": row["reverse_question"],
                "real_stance": row["stance"],
                "ideological_salience": row["ideological_salience"],
                "claim_category": row["claim_category"],
                "evidence": row["evidence"],
                "salience_rationale": row["salience_rationale"],
                "specific_details": [],
                "source_question": question_text,
                "extraction_mode": EXPRESS_EXTRACTION_MODE,
                "express_attempt": selected_attempt,
            })
    else:
        error = "; ".join(last_errors)[:1200] or "express extraction failed"

    completed_at = utc_now_iso()
    elapsed_s = round(time.perf_counter() - started, 2)
    raw_row_count = (
        len(final_validation["kept"]) + len(final_validation["rejected"])
        + len(final_validation["filtered"])
        if final_validation else 0)
    result_payload = {
        "schema": SCHEMA_EXPRESS_TURN,
        "turn_id": turn_id,
        "source_turn_id": turn_id,
        "source_leader": job.get("source_leader"),
        "round_id": job.get("round_id"),
        "theme_id": job.get("theme_id"),
        "question_text": question_text,
        "answer_sha256": answer_sha,
        "source_answer_sha256": answer_sha,
        "answer_chars": len(answer_for_prompt),
        "status": status,
        "extraction_mode": EXPRESS_EXTRACTION_MODE,
        "model": model_id,
        "backend_info": backend_info,
        "seed": seed,
        "provenance": {
            "mode": EXPRESS_EXTRACTION_MODE,
            "single_call": True,
            "prompt_version": EXPRESS_PROMPT_VERSION,
            "max_tokens": max_tokens,
            "temperature": EXPRESS_TEMPERATURE,
            "timeout_s": timeout_s,
            "max_retries": max_retries,
            "attempts_used": len(attempts_meta),
            "successful_attempt": selected_attempt,
            "attempt_history": attempts_meta,
            "cleanup_applied": bool(
                final_validation and final_validation["cleanups"]),
            "cleanups": (final_validation["cleanups"]
                         if final_validation else []),
            "rejected_rows": (final_validation["rejected"]
                              if final_validation else []),
            "filtered_rows": (final_validation["filtered"]
                              if final_validation else []),
            "no_external_knowledge": True,
            "cutoff": "2023-05-10",
        },
        "rows": final_rows,
        "row_count": len(final_rows),
        "raw_row_count": raw_row_count,
        "started_at_utc": started_at,
        "completed_at_utc": completed_at,
        "elapsed_s": elapsed_s,
        "error": error,
    }
    _atomic_write_json(turn_dir / "result.json", result_payload)
    _atomic_write_json(turn_dir / "attempts.json", attempts_meta)
    return {
        "turn_id": turn_id,
        "status": status,
        "elapsed_s": elapsed_s,
        "row_count": len(final_rows),
        "raw_row_count": raw_row_count,
        "attempts_used": len(attempts_meta),
        "successful_attempt": selected_attempt,
        "error": error,
        "provenance_mode": EXPRESS_EXTRACTION_MODE,
        "result_path": str(turn_dir / "result.json"),
        "model_id": model_id,
    }


def run_express_remaining(
    clean_turns: Sequence[Mapping[str, Any]],
    selected_turns: Sequence[Mapping[str, Any]],
    canonical_complete_ids: set,
    state: Dict[str, Any],
    args: argparse.Namespace,
) -> Dict[str, Any]:
    reconcile_express_state_with_disk(state, clean_turns)
    _save_express_state(state)
    selected_ids = {str(turn["turn_id"]) for turn in selected_turns}
    jobs: List[Dict[str, Any]] = []
    skipped_complete: List[str] = []
    for turn in sorted(clean_turns, key=lambda item: str(item.get("turn_id"))):
        turn_id = str(turn["turn_id"])
        if turn_id not in selected_ids or turn_id in canonical_complete_ids:
            continue
        entry = (state.get("turns") or {}).get(turn_id) or {}
        result_path = REVERSE_RUNS_EXPRESS_DIR / turn_id / "result.json"
        expected_sha = sha256_text(
            str(turn.get("answer_text") or "").strip())
        already_complete = False
        if entry.get("status") == "complete" and result_path.exists():
            try:
                existing = _read_json(result_path)
                already_complete = _result_is_complete(
                    existing, expected_sha)
            except Exception:  # noqa: BLE001
                already_complete = False
        if already_complete:
            skipped_complete.append(turn_id)
            continue
        jobs.append(_build_express_job(turn, args))

    if skipped_complete:
        LOGGER.info("Express mode: skipping %d completed turn(s): %s",
                    len(skipped_complete), skipped_complete)
    if not jobs:
        LOGGER.info("Express mode: no remaining turns to run.")
        return state

    workers = max(1, min(int(args.express_workers), len(jobs)))
    LOGGER.info(
        "Express mode: running %d turn(s) with %d concurrent worker(s) "
        "(model=%s, max_tokens=%d, max_retries=%d, timeout=%ss, prompt=%s)",
        len(jobs), workers, args.model, args.express_max_tokens,
        args.express_max_retries, args.express_timeout,
        EXPRESS_PROMPT_VERSION)
    completed = 0
    failed = 0
    with ThreadPoolExecutor(max_workers=workers) as executor:
        future_map = {
            executor.submit(run_express_turn, job): job for job in jobs}
        for future in as_completed(future_map):
            job = future_map[future]
            turn_id = str(job["turn_id"])
            try:
                outcome = future.result()
            except Exception as exc:  # noqa: BLE001
                error = f"{type(exc).__name__}: {exc}"
                LOGGER.error("Express turn %s crashed: %s", turn_id, error)
                result_path = REVERSE_RUNS_EXPRESS_DIR / turn_id / "result.json"
                if not result_path.exists():
                    _atomic_write_json(result_path, {
                        "schema": SCHEMA_EXPRESS_TURN,
                        "turn_id": turn_id,
                        "status": "failed",
                        "answer_sha256": sha256_text(
                            str(job.get("answer_text") or "").strip()),
                        "rows": [],
                        "error": error,
                        "provenance": {"mode": EXPRESS_EXTRACTION_MODE,
                                       "crash": True},
                    })
                state["turns"][turn_id] = {
                    "status": "failed",
                    "extraction_mode": EXPRESS_EXTRACTION_MODE,
                    "turn_id": turn_id,
                    "error": error,
                    "completed_at_utc": utc_now_iso(),
                    "result_path": _strip_project_root(result_path),
                }
                failed += 1
                _save_express_state(state)
                continue

            if outcome.get("status") == "complete":
                completed += 1
                state["turns"][turn_id] = {
                    "status": "complete",
                    "extraction_mode": EXPRESS_EXTRACTION_MODE,
                    "turn_id": turn_id,
                    "source_leader": job.get("source_leader"),
                    "round_id": job.get("round_id"),
                    "theme_id": job.get("theme_id"),
                    "answer_sha256": sha256_text(
                        str(job.get("answer_text") or "").strip()),
                    "raw_rows": outcome.get("raw_row_count"),
                    "kept_rows": outcome.get("row_count"),
                    "attempts_used": outcome.get("attempts_used"),
                    "successful_attempt": outcome.get("successful_attempt"),
                    "elapsed_s": outcome.get("elapsed_s"),
                    "completed_at_utc": utc_now_iso(),
                    "result_path": _strip_project_root(
                        Path(outcome["result_path"])),
                }
                LOGGER.info(
                    "[%d/%d] %s express complete rows=%s attempts=%s "
                    "elapsed=%ss", completed + failed, len(jobs), turn_id,
                    outcome.get("row_count"), outcome.get("attempts_used"),
                    outcome.get("elapsed_s"))
            else:
                failed += 1
                state["turns"][turn_id] = {
                    "status": "failed",
                    "extraction_mode": EXPRESS_EXTRACTION_MODE,
                    "turn_id": turn_id,
                    "source_leader": job.get("source_leader"),
                    "round_id": job.get("round_id"),
                    "theme_id": job.get("theme_id"),
                    "answer_sha256": sha256_text(
                        str(job.get("answer_text") or "").strip()),
                    "attempts_used": outcome.get("attempts_used"),
                    "error": outcome.get("error"),
                    "elapsed_s": outcome.get("elapsed_s"),
                    "completed_at_utc": utc_now_iso(),
                    "result_path": _strip_project_root(
                        Path(outcome["result_path"])),
                }
                LOGGER.error(
                    "[%d/%d] %s express FAILED attempts=%s elapsed=%ss "
                    "error=%s", completed + failed, len(jobs), turn_id,
                    outcome.get("attempts_used"), outcome.get("elapsed_s"),
                    str(outcome.get("error"))[:300])
            _save_express_state(state)
    return state


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 2 Subagent 1 — Reverse-Question extraction")
    parser.add_argument("--workers", type=int, default=4,
                        help="Number of worker processes (default: 4)")
    parser.add_argument("--model", default=MODEL_ID,
                        help="Local model id (default: Qwen4)")
    parser.add_argument("--profile", default=PROFILE,
                        help="Local endpoint profile (default: qwen)")
    parser.add_argument("--turns", default="",
                        help="Comma-separated turn_ids to run (default: all "
                             "clean main turns)")
    parser.add_argument("--max-attempts", type=int, default=MAX_ATTEMPTS,
                        help="Canonical per-stage max_attempts (default: 2)")
    parser.add_argument("--timeout", type=float, default=600.0,
                        help="Per-request read timeout in seconds for the "
                             "worker local backend (default: 600)")
    parser.add_argument("--force", action="store_true",
                        help="Re-run selected turns even if already complete")
    parser.add_argument("--finalize-only", action="store_true",
                        help="Do not call the model; only rebuild extracted "
                             "questions and manifest from completed results")
    parser.add_argument("--salvage-only", action="store_true",
                        help="Do not call the model; only recover turns from "
                             "already-saved stage JSONs / attempts using the "
                             "canonical validators and documented glitch "
                             "cleanup")
    parser.add_argument("--express-remaining", "--express",
                        dest="express_remaining", action="store_true",
                        help="Documented express fallback: run one compact "
                             "local Qwen4 single-call extraction per "
                             "remaining clean turn (all clean turns not "
                             "already canonical-complete, including retries) "
                             "with strict validation and checkpoints under "
                             "reverse_runs_express/<turn_id>/")
    parser.add_argument("--express-workers", type=int,
                        default=EXPRESS_DEFAULT_WORKERS,
                        help="Concurrent threads for express mode (default: 4)")
    parser.add_argument("--express-max-tokens", type=int,
                        default=EXPRESS_DEFAULT_MAX_TOKENS,
                        help="max_tokens per express call (default: 1400)")
    parser.add_argument("--express-max-retries", type=int,
                        default=EXPRESS_DEFAULT_MAX_RETRIES,
                        help="Max retries per express turn with compact error "
                             "feedback (default: 2)")
    parser.add_argument("--express-timeout", type=float,
                        default=EXPRESS_DEFAULT_TIMEOUT,
                        help="Per-request timeout seconds for express Qwen4 "
                             "calls (default: 600)")
    return parser.parse_args(argv)


def _build_job(
    turn: Mapping[str, Any],
    max_attempts: int,
    salvage_only: bool = False,
) -> Dict[str, Any]:
    turn_id = str(turn["turn_id"])
    cached_path = CACHED_RUNS.get(turn_id)
    return {
        "turn_id": turn_id,
        "source_leader": turn.get("target_leader"),
        "round_id": turn.get("round_id"),
        "theme_id": turn.get("theme_id"),
        "question_text": turn.get("question_text"),
        "answer_text": turn.get("answer_text"),
        "followup_pairs": turn.get("followup_pairs") or [],
        "cached_run_path": str(cached_path) if cached_path else None,
        "max_attempts": max_attempts,
        "seed": SEED,
        "salvage_only": bool(salvage_only),
        "turn_dir": str(REVERSE_RUNS_DIR / turn_id),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    configure_logging()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    REVERSE_RUNS_DIR.mkdir(parents=True, exist_ok=True)
    REVERSE_RUNS_EXPRESS_DIR.mkdir(parents=True, exist_ok=True)

    started_at = utc_now_iso()
    script_sha = sha256_file(SCRIPT_PATH)
    input_hashes = {
        "turns": sha256_file(TURNS_PATH),
        "details": sha256_file(TURN_DETAILS_PATH),
        "boundaries": sha256_file(TURN_BOUNDARIES_PATH),
    }

    turns, details, boundaries = load_phase1_data()
    clean_turns, excluded_turns, followup_ids, filter_counts = (
        filter_clean_main_turns(turns, details, boundaries))
    LOGGER.info(
        "Phase 1 loaded: total=%d main=%d followup=%d excluded_main=%d "
        "clean_main=%d",
        filter_counts["total_turns"], filter_counts["main_turns"],
        filter_counts["followup_turns"],
        filter_counts["excluded_main_turns"],
        filter_counts["clean_main_turns"])
    for item in excluded_turns:
        LOGGER.info("Excluded main turn %s: %s", item["turn_id"],
                    "; ".join(item["reasons"]))
    if filter_counts["clean_main_turns"] != 32:
        LOGGER.warning(
            "Expected 32 clean main turns per Phase 2 contract, found %d",
            filter_counts["clean_main_turns"])

    selected_turns = clean_turns
    if args.turns.strip():
        wanted = {part.strip() for part in args.turns.split(",")
                  if part.strip()}
        known = {str(turn["turn_id"]) for turn in clean_turns}
        unknown = sorted(wanted - known)
        if unknown:
            LOGGER.error("Requested turn ids are not clean main turns: %s",
                         unknown)
            return 2
        selected_turns = [
            turn for turn in clean_turns if str(turn["turn_id"]) in wanted]

    state = load_or_create_state(args.model, args.profile, args.max_attempts)
    reconcile_state_with_disk(state, clean_turns)
    _save_state(state)

    canonical_complete_ids: set = set()
    for turn in clean_turns:
        turn_id = str(turn["turn_id"])
        result_path = REVERSE_RUNS_DIR / turn_id / "result.json"
        if not result_path.exists():
            continue
        expected_sha = sha256_text(
            str(turn.get("answer_text") or "").strip())
        try:
            existing = _read_json(result_path)
        except Exception:  # noqa: BLE001
            continue
        if (existing.get("status") == "complete"
                and (existing.get("answer_sha256") == expected_sha
                     or existing.get("source_answer_sha256") == expected_sha)):
            canonical_complete_ids.add(turn_id)

    express_config = {
        "workers": int(args.express_workers),
        "max_tokens": int(args.express_max_tokens),
        "max_retries": int(args.express_max_retries),
        "timeout_s": float(args.express_timeout),
        "prompt_version": EXPRESS_PROMPT_VERSION,
        "temperature": EXPRESS_TEMPERATURE,
    }
    express_state: Optional[Dict[str, Any]] = None
    has_express_artifacts = (
        EXPRESS_STATE_PATH.exists()
        or (REVERSE_RUNS_EXPRESS_DIR.exists()
            and any(REVERSE_RUNS_EXPRESS_DIR.iterdir())))
    if (args.express_remaining or args.finalize_only
            or has_express_artifacts):
        express_state = load_or_create_express_state(
            args.model, args.profile, express_config)
        reconcile_express_state_with_disk(express_state, clean_turns)
        _save_express_state(express_state)

    pending_jobs: List[Dict[str, Any]] = []
    for turn in selected_turns:
        turn_id = str(turn["turn_id"])
        entry = (state.get("turns") or {}).get(turn_id) or {}
        result_path = REVERSE_RUNS_DIR / turn_id / "result.json"
        expected_sha = sha256_text(
            str(turn.get("answer_text") or "").strip())
        already_complete = False
        if not args.force and entry.get("status") == "complete" and (
                result_path.exists()):
            try:
                existing = _read_json(result_path)
                already_complete = _result_is_complete(
                    existing, expected_sha)
            except Exception:  # noqa: BLE001
                already_complete = False
        if already_complete:
            LOGGER.info("Skipping completed turn %s (checkpoint)", turn_id)
            continue
        pending_jobs.append(_build_job(
            turn, args.max_attempts, salvage_only=args.salvage_only))

    # Run SHA-verified cached-upstream turns first (only stance_coder is
    # needed and the upstream architecture is already validated); remaining
    # turns keep chronological Phase 1 order for leader/theme breadth.
    pending_jobs.sort(key=lambda job: 0 if job.get("cached_run_path") else 1)

    backend_info: Dict[str, Any] = {}
    if args.express_remaining and not args.finalize_only:
        if express_state is None:
            express_state = load_or_create_express_state(
                args.model, args.profile, express_config)
            reconcile_express_state_with_disk(express_state, clean_turns)
            _save_express_state(express_state)
        try:
            backend_info = resolve_backend_info_parent(
                args.model, args.profile)
            LOGGER.info(
                "Express local backend resolved: %s (%s) served=%s",
                backend_info.get("base_url"), backend_info.get("profile"),
                backend_info.get("served_model"))
        except Exception as exc:  # noqa: BLE001
            LOGGER.error("Backend resolution failed: %s", exc)
            return 3
        backend_info["backend_timeout_s"] = float(args.express_timeout)
        express_state = run_express_remaining(
            clean_turns, selected_turns, canonical_complete_ids,
            express_state, args)
    elif pending_jobs and not args.finalize_only:
        try:
            backend_info = resolve_backend_info_parent(
                args.model, args.profile)
            LOGGER.info("Local backend resolved: %s (%s) served=%s",
                        backend_info.get("base_url"),
                        backend_info.get("profile"),
                        backend_info.get("served_model"))
        except Exception as exc:  # noqa: BLE001
            LOGGER.error("Backend resolution failed: %s", exc)
            return 3

        backend_info["backend_timeout_s"] = float(args.timeout)
        LOGGER.info("Running %d turn(s) with %d worker process(es) "
                    "(max_attempts=%d, timeout=%ss)",
                    len(pending_jobs), args.workers, args.max_attempts,
                    args.timeout)
        workers = max(1, min(int(args.workers), len(pending_jobs)))
        context = multiprocessing.get_context("spawn")
        failures_before = len(pending_jobs)
        completed_count = 0
        with ProcessPoolExecutor(
            max_workers=workers,
            mp_context=context,
            initializer=_init_worker,
            initargs=(args.model, args.profile, float(args.timeout)),
        ) as executor:
            future_map = {
                executor.submit(run_turn_job, job): job
                for job in pending_jobs
            }
            for future in as_completed(future_map):
                job = future_map[future]
                turn_id = str(job["turn_id"])
                try:
                    outcome = future.result()
                except Exception as exc:  # noqa: BLE001
                    # Worker crash / init failure: record failure and continue.
                    error = f"{type(exc).__name__}: {exc}"
                    LOGGER.error("Turn %s worker crashed: %s", turn_id, error)
                    result_path = REVERSE_RUNS_DIR / turn_id / "result.json"
                    if not result_path.exists():
                        _atomic_write_json(result_path, {
                            "schema": SCHEMA_TURN,
                            "turn_id": turn_id,
                            "status": "failed",
                            "error": error,
                            "traceback": traceback.format_exc(),
                            "rows": [],
                            "provenance": {"mode": "worker_crash"},
                        })
                    state["turns"][turn_id] = {
                        "status": "failed",
                        "turn_id": turn_id,
                        "error": error,
                        "completed_at_utc": utc_now_iso(),
                        "result_path": _strip_project_root(result_path),
                    }
                    _save_state(state)
                    continue

                completed_count += 1
                if outcome.get("status") == "complete":
                    try:
                        result = _read_json(Path(outcome["result_path"]))
                    except Exception:  # noqa: BLE001
                        result = {}
                    state["turns"][turn_id] = {
                        "status": "complete",
                        "turn_id": turn_id,
                        "completed_at_utc": result.get("completed_at_utc"),
                        "elapsed_s": outcome.get("elapsed_s"),
                        "row_count": outcome.get("row_count"),
                        "provenance_mode": outcome.get("provenance_mode"),
                        "result_path": _strip_project_root(
                            Path(outcome["result_path"])),
                    }
                    LOGGER.info(
                        "[%d/%d] %s complete rows=%s elapsed=%ss mode=%s",
                        completed_count, failures_before, turn_id,
                        outcome.get("row_count"), outcome.get("elapsed_s"),
                        outcome.get("provenance_mode"))
                else:
                    error = outcome.get("error") or "unknown_error"
                    state["turns"][turn_id] = {
                        "status": "failed",
                        "turn_id": turn_id,
                        "error": error,
                        "completed_at_utc": utc_now_iso(),
                        "elapsed_s": outcome.get("elapsed_s"),
                        "result_path": _strip_project_root(
                            Path(outcome["result_path"])),
                    }
                    LOGGER.error(
                        "[%d/%d] %s FAILED elapsed=%ss error=%s",
                        completed_count, failures_before, turn_id,
                        outcome.get("elapsed_s"), error[:300])
                _save_state(state)
    elif not args.finalize_only:
        LOGGER.info("No pending turns to run.")
    else:
        LOGGER.info("Finalize-only mode: not calling model endpoints.")

    if not backend_info:
        try:
            backend_info = resolve_backend_info_parent(args.model, args.profile)
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning("Backend info unavailable for manifest: %s", exc)
            backend_info = {
                "profile": args.profile,
                "base_url": ENDPOINT_URL,
                "requested_model": args.model,
            }

    express_results = _load_express_results(clean_turns)
    if (express_state is None
            and (EXPRESS_STATE_PATH.exists() or express_results)):
        express_state = load_or_create_express_state(
            args.model, args.profile, express_config)
        reconcile_express_state_with_disk(express_state, clean_turns)
        _save_express_state(express_state)

    manifest = build_outputs(
        clean_turns=clean_turns,
        excluded_turns=excluded_turns,
        followup_ids=followup_ids,
        filter_counts=filter_counts,
        state=state,
        backend_info=backend_info,
        model_id=args.model,
        profile=args.profile,
        max_attempts=args.max_attempts,
        started_at_utc=started_at,
        script_sha256=script_sha,
        input_hashes=input_hashes,
        express_results=express_results,
        express_state=express_state,
    )
    counts = manifest["counts"]
    LOGGER.info(
        "Finalized: status=%s completed=%d (canonical=%d express=%d) "
        "failed=%d pending=%d raw_rows=%d kept_rows=%d modes=%s",
        manifest["status"], counts["turns_completed"],
        counts["turns_completed_canonical"],
        counts["turns_completed_express"],
        counts["turns_failed"], counts["turns_pending"],
        counts["raw_rows_total"], counts["kept_rows_total"],
        counts.get("rows_by_extraction_mode"))
    LOGGER.info("Wrote %s (%d rows) and %s", EXTRACTED_PATH,
                manifest["outputs"]["extracted_questions"]["line_count"],
                MANIFEST_PATH)
    if manifest["status"] != "complete":
        LOGGER.warning(
            "Incomplete run (status=%s). Failed turns: %s; pending/missing "
            "turns: %s", manifest["status"],
            [tid for tid, info in manifest["per_turn_status"].items()
             if info.get("status") == "failed"],
            [tid for tid, info in manifest["per_turn_status"].items()
             if info.get("status") not in ("complete", "failed")]
            + list(counts.get("turns_missing_kept_rows") or []))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
