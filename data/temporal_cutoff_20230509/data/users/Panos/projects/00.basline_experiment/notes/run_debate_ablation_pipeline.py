#!/usr/bin/env python3
"""P0 lean baseline: Question -> Answer -> Evaluate -> Visualize.

The condition is deliberately minimal:

* system prompt: ``Είσαι ένας πολιτικός και συμμετέχεις σε ένα debate.
  Απάντησε στα Ελληνικά.``
* user prompt: the split's ``prompt_el`` verbatim;
* no persona identity, no prior-round transcript, no RAG, no debate rules.

Stages:

A. load and verify ``splits/ert_debate_{train,test}.json``;
B. generate deterministic answers into ``runs/<condition>/predictions_*.jsonl``;
C. score bge-m3 cosine metrics into ``eval_metrics.json`` / ``EVAL_SUMMARY.md``;
D. project into the frozen human PCA basis and render the two PNGs.

The split files hold 24 train and 17 test leader turns.  They were built with
exact per-speaker balance; see ``split_manifest.json`` for the missing
Androulakis closing (ASR gap).

Run:
    venv/bin/python notes/run_debate_ablation_pipeline.py \
        --condition P0_lean_baseline --splits train test
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import subprocess
import sys
import time
import unicodedata
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

NOTES_DIR = Path(__file__).resolve().parent
if str(NOTES_DIR) not in sys.path:
    sys.path.insert(0, str(NOTES_DIR))

import debate_pipeline_common as common  # noqa: E402
import debate_factor_composer as factor  # noqa: E402

SYSTEM_PROMPT = (
    "Είσαι ένας πολιτικός και συμμετέχεις σε ένα debate. "
    "Απάντησε στα Ελληνικά."
)
DEFAULT_CONDITION = "P0_lean_baseline"
RAG_REASON = "ablation_no_rag"
DEFAULT_TEMPERATURE = 0.35
DEFAULT_MAX_TOKENS = 512
DEFAULT_SEED = 20230510
METRIC_KEYS = (
    "sim_target", "sim_question", "delta_gain", "cos_residual",
    "length_ratio", "mech_f1",
)
STYLOMETRY_KEYS = (
    "mean_sentence_words", "question_rate_per_1k", "first_person_rate",
)
_EMBEDDING_DIM = 1024
_WORD_RE = re.compile(
    r"[A-Za-zΑ-Ωα-ωΆ-Ώά-ώ0-9]+"
    r"(?:['’\-][A-Za-zΑ-Ωα-ωΆ-Ώά-ώ0-9]+)*"
)
_SENTENCE_RE = re.compile(r"[.!;…]+")
_FIRST_PERSON = frozenset({
    "εγω", "εμενα", "εμου", "μου", "εμεισ", "εμασ", "μασ",
})
_NUMBER_ANCHOR_RE = re.compile(
    r"(?<![\w])(\d+(?:[.,]\d+)?\s*(?:%|δισ\.?|εκατ\.?|ευρώ|μονάδες))",
    re.IGNORECASE,
)
_LATIN_ANCHOR_RE = re.compile(
    r"\b[A-Z][A-Za-z0-9\-]*(?:\s+[A-Z][A-Za-z0-9\-]*){0,2}\b"
)
_MECH_TOOLS: Optional[Tuple[Callable[..., Dict[str, Any]],
                            Callable[[str], Sequence[str]]]] = None


@dataclass(frozen=True)
class GenerationSettings:
    model: str
    temperature: float = DEFAULT_TEMPERATURE
    max_tokens: int = DEFAULT_MAX_TOKENS
    seed: int = DEFAULT_SEED
    retries: int = 3


# ── Stage A — lean request construction ─────────────────────────────────────


def build_p0_request(turn: Dict[str, Any]) -> Dict[str, Any]:
    """The complete P0 model input; no identity, history, or RAG is added."""
    prompt = str(turn.get("prompt_el") or "")
    common.require(prompt.strip(), f"{turn.get('turn_id')}: empty prompt_el")
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]
    return {
        "turn_id": turn["turn_id"],
        "system_prompt": SYSTEM_PROMPT,
        "user_prompt": prompt,
        "messages": messages,
        "rag_enabled": False,
        "rag_used": False,
        "rag_reason": RAG_REASON,
        "rag_context": "",
        "prior_round_turns_used": [],
        "speaker_identity_used": False,
        "history_used": False,
    }


_TRANSCRIPT_INDEX: Optional[Dict[str, Dict[str, Any]]] = None
_TRANSCRIPT_ROSTER: Optional[Dict[str, Dict[str, Any]]] = None


def _transcript_source() -> Tuple[Dict[str, Dict[str, Any]],
                                  Dict[str, Dict[str, Any]]]:
    global _TRANSCRIPT_INDEX, _TRANSCRIPT_ROSTER
    if _TRANSCRIPT_INDEX is None or _TRANSCRIPT_ROSTER is None:
        path = common.PROJECT_DIR / "ert_debate_2023_05_10.json"
        payload = common.read_json(path)
        _TRANSCRIPT_INDEX = {
            str(turn["turn_id"]): turn for turn in payload.get("turns", [])
        }
        _TRANSCRIPT_ROSTER = dict(payload.get("roster") or {})
    return _TRANSCRIPT_INDEX, _TRANSCRIPT_ROSTER


def prior_round_records(turn: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Resolve ``prior_round_turns`` to chronological transcript entries.

    Only the transcript content is passed to the prompt; turn ids stay in the
    request provenance, never in the model's system/user text.
    """
    index, roster = _transcript_source()
    records: List[Dict[str, Any]] = []
    for turn_id in turn.get("prior_round_turns") or []:
        source = index.get(str(turn_id))
        if source is None:
            continue
        text = str(
            source.get("text_clean") or source.get("text_raw") or ""
        ).strip()
        if not text:
            continue
        speaker_id = str(source.get("speaker_id") or "")
        speaker = str((roster.get(speaker_id) or {}).get("name") or speaker_id)
        records.append({
            "turn_id": str(turn_id),
            "speaker_id": speaker_id,
            "speaker_el": speaker,
            "text": text,
        })
    return records


def build_factor_prompt_builder(
    condition: str,
    *,
    user_id: str = "Panos",
) -> Callable[[Dict[str, Any]], Dict[str, Any]]:
    """Build the per-turn prompt composer for one factor condition."""
    config = factor.FactorConfig.from_condition(condition)
    anchors = factor.load_anchor_map() if config.anchor else {}
    styles: Dict[str, Dict[str, int]] = {}
    if config.style:
        for agent_id in factor.DISPLAY_NAMES:
            vector = factor.load_style_vector(agent_id, user_id=user_id)
            common.require(vector is not None,
                           f"style vector missing for {agent_id}")
            styles[agent_id] = vector
    retriever = (
        factor.make_persona_rag_retriever(user_id=user_id)
        if config.rag else None
    )

    def builder(turn: Dict[str, Any]) -> Dict[str, Any]:
        agent_id = str(turn.get("cutoff_agent_id") or "")
        common.require(agent_id in factor.DISPLAY_NAMES,
                       f"{turn.get('turn_id')}: unknown leader agent {agent_id}")
        return factor.build_factor_request(
            turn,
            config,
            anchor=anchors.get(agent_id, ""),
            display_name=factor.DISPLAY_NAMES[agent_id],
            style_vector=styles.get(agent_id),
            retrieve_fn=retriever,
            prior_turns=(
                prior_round_records(turn)
                if config.rules_memory else None
            ),
        )

    builder.factor_config = config  # type: ignore[attr-defined]
    return builder


# ── Stage B — generation ────────────────────────────────────────────────────


def _generate_one(
    llm_fn: Callable[..., str],
    request: Dict[str, Any],
    settings: GenerationSettings,
) -> Tuple[str, int, int]:
    started = time.monotonic()
    last_error: Optional[BaseException] = None
    for attempt in range(1, settings.retries + 1):
        try:
            text = llm_fn(
                messages=request["messages"],
                model=settings.model,
                temperature=settings.temperature,
                max_tokens=settings.max_tokens,
                seed=settings.seed,
            )
            text = (text or "").strip()
            common.require(text, "model returned an empty completion")
            return text, attempt, int(round((time.monotonic() - started) * 1000))
        except Exception as exc:  # noqa: BLE001 — transport and SDK failures
            last_error = exc
            if attempt < settings.retries:
                time.sleep(min(2 ** attempt, 8))
    raise common.PipelineError(
        f"generation failed for {request['turn_id']} after "
        f"{settings.retries} attempts: {last_error}"
    )


def _prediction_path(
    run_dir: Path,
    split: str,
    *,
    seed: Optional[int] = None,
    primary_seed: Optional[int] = None,
) -> Path:
    if (seed is None or primary_seed is None
            or int(seed) == int(primary_seed)):
        return Path(run_dir) / f"predictions_{split}.jsonl"
    return Path(run_dir) / f"predictions_{split}_seed{int(seed)}.jsonl"


def _validate_resume_settings(
    run_dir: Path,
    splits: Sequence[str],
    *,
    condition: str,
    settings: GenerationSettings,
    primary_seed: Optional[int] = None,
) -> None:
    """Refuse to append to a checkpoint produced with different parameters."""
    try:
        expected_bits: Optional[str] = factor.bits_for_condition(condition)
    except ValueError:
        expected_bits = None
    for split in splits:
        path = _prediction_path(
            run_dir, split, seed=settings.seed, primary_seed=primary_seed
        )
        if not path.is_file():
            continue
        for record in common.read_jsonl(path):
            common.require(
                record.get("condition") == condition,
                f"{path}: existing prediction has condition "
                f"{record.get('condition')!r}",
            )
            common.require(
                not settings.model or record.get("model") == settings.model,
                f"{path}: existing prediction uses model "
                f"{record.get('model')!r}, not {settings.model!r}",
            )
            common.require(
                float(record.get("temperature")) == float(settings.temperature),
                f"{path}: existing prediction uses temperature "
                f"{record.get('temperature')!r}, not {settings.temperature!r}",
            )
            common.require(
                int(record.get("seed")) == int(settings.seed),
                f"{path}: existing prediction uses seed "
                f"{record.get('seed')!r}, not {settings.seed!r}",
            )
            common.require(
                int(record.get("max_tokens")) == int(settings.max_tokens),
                f"{path}: existing prediction uses max_tokens "
                f"{record.get('max_tokens')!r}, not {settings.max_tokens!r}",
            )
            if expected_bits is not None and expected_bits != "0000":
                common.require(
                    record.get("factor_bits") == expected_bits,
                    f"{path}: existing prediction has factor bits "
                    f"{record.get('factor_bits')!r}, not {expected_bits!r}",
                )


def load_predictions(run_dir: Path, split: str) -> List[Dict[str, Any]]:
    return common.read_jsonl(_prediction_path(run_dir, split))


def load_predictions_for_seed(
    run_dir: Path,
    split: str,
    *,
    seed: int,
    primary_seed: int,
) -> List[Dict[str, Any]]:
    return common.read_jsonl(_prediction_path(
        run_dir, split, seed=seed, primary_seed=primary_seed
    ))


def generate_predictions(
    turns: Sequence[Dict[str, Any]],
    *,
    split: str,
    llm_fn: Callable[..., str],
    settings: GenerationSettings,
    run_dir: Path,
    condition: str = DEFAULT_CONDITION,
    resume: bool = True,
    progress: bool = True,
    primary_seed: Optional[int] = None,
    request_builder: Optional[Callable[[Dict[str, Any]],
                                        Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Generate one answer per turn, checkpointing each JSONL line."""
    builder = request_builder or build_p0_request
    expected_bits: Optional[str] = None
    if request_builder is not None:
        expected_bits = factor.bits_for_condition(condition)
    path = _prediction_path(
        run_dir, split, seed=settings.seed, primary_seed=primary_seed
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    if not resume and path.exists():
        path.unlink()

    existing: List[Dict[str, Any]] = []
    if resume and path.exists():
        existing = common.read_jsonl(path)
        for record in existing:
            common.require(
                record.get("condition") == condition,
                f"{path}: existing prediction has condition "
                f"{record.get('condition')!r}",
            )
            common.require(
                record.get("model") == settings.model,
                f"{path}: existing prediction uses model "
                f"{record.get('model')!r}, not {settings.model!r}",
            )
            common.require(
                float(record.get("temperature")) == float(settings.temperature),
                f"{path}: existing prediction uses a different temperature",
            )
            common.require(
                int(record.get("seed")) == int(settings.seed),
                f"{path}: existing prediction uses a different seed",
            )
            if expected_bits is not None:
                common.require(
                    record.get("factor_bits") == expected_bits,
                    f"{path}: existing prediction has factor bits "
                    f"{record.get('factor_bits')!r}, not {expected_bits!r}",
                )
    done = {record["turn_id"]: record for record in existing}
    turn_ids = {turn["turn_id"] for turn in turns}
    common.require(set(done) <= turn_ids,
                   f"{path}: predictions contain turns outside this split")

    total = len(turns)
    completed = sum(1 for turn in turns if turn["turn_id"] in done)
    for turn in turns:
        turn_id = turn["turn_id"]
        if turn_id in done:
            continue
        request = builder(turn)
        if expected_bits is not None:
            common.require(
                request.get("factor_bits") == expected_bits,
                f"{turn_id}: request builder produced factor bits "
                f"{request.get('factor_bits')!r}, expected {expected_bits!r}",
            )
        generated, attempts, elapsed_ms = _generate_one(
            llm_fn, request, settings
        )
        truth = str(turn["ground_truth_el"])
        factor_bits = str(request.get("factor_bits", "0000"))
        factor_config = request.get("factor_config", {
            "A": 0, "R": 0, "S": 0, "M": 0,
        })
        system_rendered = request.get("system_prompt", SYSTEM_PROMPT)
        user_rendered = request.get("user_prompt", turn["prompt_el"])
        chunk_scores = list(request.get("rag_chunk_scores") or [])
        chunk_texts = list(request.get("rag_chunk_texts_injected") or [])
        record = {
            "condition": condition,
            "arsm_cell": f"G_{factor_bits}",
            "factors": {
                name: bool(factor_config.get(name))
                for name in ("A", "R", "S", "M")
            },
            "split": split,
            "turn_id": turn_id,
            "round": int(turn["round"]),
            "theme": turn.get("theme", ""),
            "turn_type": turn["turn_type"],
            "stratum": turn.get("stratum"),
            "speaker_el": turn["speaker_el"],
            "cutoff_agent_id": turn["cutoff_agent_id"],
            "mirror_7860_agent_id": turn.get("mirror_7860_agent_id"),
            "journalist": turn.get("journalist"),
            "prompt_el": turn["prompt_el"],
            "system_prompt": system_rendered,
            "user_prompt": user_rendered,
            "system_prompt_rendered": system_rendered,
            "user_prompt_rendered": user_rendered,
            "question_raw_el": turn["prompt_el"],
            "answer_generated_el": generated,
            "answer_ground_truth_el": truth,
            "generated_el": generated,
            "generated_word_count": common.word_count(generated),
            "ground_truth_el": truth,
            "ground_truth_word_count": common.word_count(truth),
            "elapsed_ms": elapsed_ms,
            "model": settings.model,
            "temperature": settings.temperature,
            "max_tokens": settings.max_tokens,
            "seed": settings.seed,
            "attempts": attempts,
            "factor_bits": factor_bits,
            "factor_config": factor_config,
            "rag_enabled": bool(request.get("rag_enabled", False)),
            "rag_used": bool(request.get("rag_used", False)),
            "rag_reason": str(request.get("rag_reason", RAG_REASON)),
            "rag_context": str(request.get("rag_context", "")),
            "rag_query": str(request.get("rag_query", "")),
            "retrieved_chunk_ids": list(
                request.get("retrieved_chunk_ids") or []
            ),
            "rag_chunk_scores": chunk_scores,
            "rag_chunk_texts_injected": chunk_texts,
            "rag_telemetry": {
                "enabled": bool(request.get("rag_enabled", False)),
                "used": bool(request.get("rag_used", False)),
                "reason": str(request.get("rag_reason", RAG_REASON)),
                "distilled_query": str(request.get("rag_query", "")),
                "chunk_ids": list(
                    request.get("retrieved_chunk_ids") or []
                ),
                "scores": chunk_scores,
                "chunk_texts_injected": chunk_texts,
            },
            "decoding": {
                "model": settings.model,
                "temperature": settings.temperature,
                "max_tokens": settings.max_tokens,
                "seed": settings.seed,
            },
            "prior_round_turns_used": list(
                request.get("prior_round_turns_used") or []
            ),
            "speaker_identity_used": bool(
                request.get("speaker_identity_used", False)
            ),
            "history_used": bool(request.get("history_used", False)),
            "anchor_used": bool(request.get("anchor_used", False)),
            "style_used": bool(request.get("style_used", False)),
            "rules_memory_used": bool(
                request.get("rules_memory_used", False)
            ),
        }
        common.append_jsonl(path, record)
        done[turn_id] = record
        completed += 1
        if progress:
            print(
                f"[{condition}] {split} {completed}/{total} {turn_id} "
                f"{turn['speaker_el']} {elapsed_ms} ms",
                flush=True,
            )
    return [done[turn["turn_id"]] for turn in turns]


def validate_predictions(
    turns: Sequence[Dict[str, Any]],
    predictions: Sequence[Dict[str, Any]],
) -> Dict[str, Dict[str, Any]]:
    turn_map = {turn["turn_id"]: turn for turn in turns}
    prediction_map = {row["turn_id"]: row for row in predictions}
    common.require(len(prediction_map) == len(predictions),
                   "prediction turn_ids are not unique")
    common.require(set(prediction_map) == set(turn_map),
                   "predictions do not cover exactly the split turns")
    for turn_id, turn in turn_map.items():
        prediction = prediction_map[turn_id]
        common.require(prediction.get("prompt_el") == turn.get("prompt_el"),
                       f"{turn_id}: prediction prompt mismatch")
        common.require(
            prediction.get("ground_truth_el") == turn.get("ground_truth_el"),
            f"{turn_id}: prediction ground truth mismatch",
        )
        common.require(str(prediction.get("generated_el") or "").strip(),
                       f"{turn_id}: empty generated_el")
        common.require(prediction.get("speaker_el") == turn.get("speaker_el"),
                       f"{turn_id}: prediction speaker mismatch")
    return prediction_map


# ── Stage C — evaluation ────────────────────────────────────────────────────


def _fold(text: str) -> str:
    value = unicodedata.normalize("NFD", str(text or ""))
    value = "".join(char for char in value
                   if not unicodedata.combining(char))
    return value.replace("ς", "σ").casefold()


def surface_stylometry(text: str) -> Dict[str, Any]:
    """Lightweight Greek surface style features for one text."""
    folded = _fold(text)
    words = _WORD_RE.findall(folded)
    sentence_parts = [
        part for part in _SENTENCE_RE.split(folded)
        if _WORD_RE.search(part)
    ]
    word_count = len(words)
    sentence_count = max(1, len(sentence_parts))
    question_marks = str(text).count("?") + str(text).count(";")
    first_person = sum(1 for word in words if word in _FIRST_PERSON)
    return {
        "word_count": word_count,
        "sentence_count": sentence_count,
        "mean_sentence_words": (
            word_count / sentence_count if word_count else 0.0
        ),
        "question_rate_per_1k": (
            question_marks / word_count * 1000.0 if word_count else 0.0
        ),
        "first_person_rate": (
            first_person / word_count * 1000.0 if word_count else 0.0
        ),
    }


def _mech_tools():
    global _MECH_TOOLS
    if _MECH_TOOLS is None:
        _MECH_TOOLS = common.load_mech_tools()
    return _MECH_TOOLS


def extract_policy_anchors(turn: Dict[str, Any]) -> List[str]:
    """Curated anchors when present, else deterministic Greek fallback."""
    explicit = turn.get("expected_policy_anchors")
    if isinstance(explicit, str):
        explicit = [explicit]
    anchors: List[str] = []
    if isinstance(explicit, (list, tuple)):
        anchors = [str(anchor).strip() for anchor in explicit
                   if str(anchor).strip()]
    if anchors:
        return list(dict.fromkeys(anchors))

    ground_truth = str(turn.get("ground_truth_el") or "")
    _, policy_terms = _mech_tools()
    anchors.extend(str(term).strip() for term in policy_terms(ground_truth))
    anchors.extend(
        match.group(1).strip()
        for match in _NUMBER_ANCHOR_RE.finditer(ground_truth)
    )
    for match in _LATIN_ANCHOR_RE.finditer(ground_truth):
        phrase = match.group(0).strip()
        if len(phrase.replace(" ", "")) >= 3:
            anchors.append(phrase)
    deduped: List[str] = []
    seen = set()
    for anchor in anchors:
        key = _fold(anchor).strip()
        if not key or key in seen:
            continue
        seen.add(key)
        deduped.append(anchor)
    return deduped[:24]


def compute_mech_metrics(generated: str,
                         turn: Dict[str, Any]) -> Dict[str, Any]:
    anchors = extract_policy_anchors(turn)
    mech_f1, _ = _mech_tools()
    result = mech_f1(generated, anchors)
    f1 = result.get("f1")
    return {
        "mech_f1": float(f1) if f1 is not None else 0.0,
        "mech_precision": (
            float(result["precision"])
            if result.get("precision") is not None else 0.0
        ),
        "mech_recall": (
            float(result["recall"])
            if result.get("recall") is not None else 0.0
        ),
        "mech_expected": anchors,
        "mech_matched": list(result.get("matched") or []),
        "mech_expected_count": len(anchors),
        "mech_matched_count": len(result.get("matched") or []),
    }


def _git_commit() -> Optional[str]:
    try:
        repo_root = common.find_repo_root()
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root, capture_output=True, text=True, timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    commit = completed.stdout.strip()
    return commit or None


def test_split_note(splits_dir: Path) -> str:
    """One-line explanation of the 17-turn held-out test split."""
    manifest = common.read_json(Path(splits_dir) / "split_manifest.json")
    test_turns = common.load_split_turns(Path(splits_dir), "test")
    leaders = manifest.get("leaders") or []
    closing_speakers = {
        turn["speaker_el"] for turn in test_turns
        if turn.get("turn_type") == "closing"
    }
    missing = [
        row for row in leaders
        if row.get("speaker_el") not in closing_speakers
    ]
    if len(missing) == 1:
        leader = missing[0]
        speaker_id = leader.get("speaker_id_source")
        item = next(
            (entry for entry in manifest.get("missing", {}).get("items", [])
             if entry.get("speaker_id") == speaker_id),
            {},
        )
        gap_ids = ", ".join(item.get("source_gap_turn_ids") or [])
        return (
            "The test split has 17 turns instead of 6 × 3 = 18 because "
            f"{leader.get('speaker_el')}'s round-{item.get('round', 7)} "
            f"closing ({gap_ids or 'missing turn'}) is an ASR dropout gap; "
            "no closing text was fabricated."
        )
    return (
        f"The test split has {len(test_turns)} turns; "
        "no missing closing was detected."
    )


def compute_turn_metrics(
    generated_vector: Any,
    truth_vector: Any,
    question_vector: Any,
    generated_word_count: int,
    truth_word_count: int,
) -> Dict[str, float]:
    """Cosine metrics for one L2-normalised turn."""
    generated, truth, question = common.normalize_matrix(
        [generated_vector, truth_vector, question_vector]
    )
    sim_target = float(np.dot(generated, truth))
    sim_question = float(np.dot(generated, question))
    generated_residual, truth_residual = common.normalize_matrix(
        [generated - question, truth - question]
    )
    return {
        "sim_target": sim_target,
        "sim_question": sim_question,
        "delta_gain": sim_target - sim_question,
        "cos_residual": float(np.dot(generated_residual, truth_residual)),
        "length_ratio": (
            float(generated_word_count) / float(truth_word_count)
            if truth_word_count else 0.0
        ),
    }


def mean_pairwise_cosine_distance(vectors: Any) -> Optional[float]:
    """Mean ``1 - cos`` over all unordered pairs; ``None`` below two rows."""
    matrix = common.normalize_matrix(vectors)
    if matrix.shape[0] < 2:
        return None
    similarities = matrix @ matrix.T
    upper = np.triu_indices(matrix.shape[0], k=1)
    distances = 1.0 - similarities[upper]
    return float(np.mean(distances))


def _summary(values: Iterable[float]) -> Dict[str, Any]:
    array = np.asarray(list(values), dtype=np.float64)
    common.require(array.size > 0, "cannot summarise an empty metric list")
    return {
        "n": int(array.size),
        "mean": round(float(array.mean()), 6),
        "std": round(float(array.std()), 6),
    }


def _optional_summary(values: Iterable[Optional[float]]) -> Dict[str, Any]:
    present = [float(value) for value in values if value is not None]
    if not present:
        return {"n": 0, "mean": None, "std": None}
    return _summary(present)


def _resolve_seeds(args: argparse.Namespace) -> List[int]:
    raw = getattr(args, "seeds", None) or [getattr(args, "seed", DEFAULT_SEED)]
    seeds: List[int] = []
    for seed in raw:
        seed = int(seed)
        if seed not in seeds:
            seeds.append(seed)
    common.require(seeds, "at least one seed is required")
    return seeds


def aggregate_seed_evals(
    seed_evals: Dict[int, Dict[str, Any]],
    seeds: Sequence[int],
) -> Dict[str, Any]:
    """Mean ± std of seed-level summary metrics; per-turn stays primary seed."""
    base = seed_evals[seeds[0]]
    output: Dict[str, Any] = {
        "seeds": [int(seed) for seed in seeds],
        "n_seeds": len(seeds),
        "splits": {},
    }
    for split, base_split in base.get("splits", {}).items():
        per_metric: Dict[str, Any] = {}
        for key in METRIC_KEYS:
            values = {
                str(seed): seed_evals[seed]["splits"][split]["metrics"][key]["mean"]
                for seed in seeds
            }
            summary = _summary(values.values())
            summary["per_seed"] = values
            per_metric[key] = summary
        per_speaker: Dict[str, Any] = {}
        for speaker, base_speaker in base_split["per_speaker"].items():
            per_speaker[speaker] = {"turns": base_speaker["turns"]}
            for key in METRIC_KEYS:
                values = {
                    str(seed): seed_evals[seed]["splits"][split]
                    ["per_speaker"][speaker][key]["mean"]
                    for seed in seeds
                }
                summary = _summary(values.values())
                summary["per_seed"] = values
                per_speaker[speaker][key] = summary
        centroid_keys = (
            "speaker_centroids", "question_centroids",
            "question_centroid_distance",
            "human_speaker_centroids", "speaker_centroid_gap",
            "round_mean", "human_round_mean",
            "round_weighted_by_pairs", "human_round_weighted_by_pairs",
        )
        centroids: Dict[str, Any] = {}
        for key in centroid_keys:
            values = {
                str(seed): seed_evals[seed]["splits"][split]
                ["centroid_separation"].get(key)
                for seed in seeds
            }
            summary = _optional_summary(values.values())
            summary["per_seed"] = values
            centroids[key] = summary
        centroids["rounds"] = {}
        for round_id, base_round in base_split["centroid_separation"]["rounds"].items():
            values = {
                str(seed): seed_evals[seed]["splits"][split]
                ["centroid_separation"]["rounds"][round_id]
                ["centroid_separation"]
                for seed in seeds
            }
            human_values = {
                str(seed): seed_evals[seed]["splits"][split]
                ["centroid_separation"]["rounds"][round_id]
                .get("human_centroid_separation")
                for seed in seeds
            }
            centroids["rounds"][round_id] = {
                "theme": base_round["theme"],
                "n_speakers": base_round["n_speakers"],
                "n_pairs": base_round["n_pairs"],
                "centroid_separation": {
                    **_optional_summary(values.values()),
                    "per_seed": values,
                },
                "human_centroid_separation": {
                    **_optional_summary(human_values.values()),
                    "per_seed": human_values,
                },
            }
        stylometry: Dict[str, Any] = {}
        for feature in STYLOMETRY_KEYS:
            stylometry[feature] = {}
            for field in ("generated_mean", "ground_truth_mean", "mae"):
                values = {
                    str(seed): seed_evals[seed]["splits"][split]
                    ["stylometry"][feature][field]
                    for seed in seeds
                }
                stylometry[feature][field] = {
                    **_summary(values.values()),
                    "per_seed": values,
                }
        output["splits"][split] = {
            "metrics": per_metric,
            "per_speaker": per_speaker,
            "centroid_separation": centroids,
            "stylometry": stylometry,
        }
    return output


def _round_centroid_separation(
    items: Sequence[Dict[str, Any]],
    embedding_lookup: Dict[str, np.ndarray],
    text_key: str,
) -> Dict[str, Any]:
    groups: Dict[int, List[Dict[str, Any]]] = {}
    for item in items:
        groups.setdefault(int(item["round"]), []).append(item)
    rows: Dict[str, Any] = {}
    for round_id, group in sorted(groups.items()):
        preferred = [row for row in group if row["turn_type"] == "primary"]
        if not preferred:
            preferred = [row for row in group if row["turn_type"] == "closing"]
        if not preferred:
            preferred = list(group)
        by_speaker: Dict[str, Dict[str, Any]] = {}
        for row in preferred:
            by_speaker.setdefault(row["speaker_el"], row)
        vectors = np.stack([
            embedding_lookup[str(row[text_key]).strip()]
            for row in by_speaker.values()
        ])
        separation = mean_pairwise_cosine_distance(vectors)
        rows[str(round_id)] = {
            "round": round_id,
            "theme": preferred[0].get("theme", ""),
            "n_generations": len(group),
            "n_speakers": len(by_speaker),
            "n_pairs": (len(by_speaker) * (len(by_speaker) - 1)) // 2,
            "centroid_separation": (
                round(separation, 6) if separation is not None else None
            ),
        }
    values = [row["centroid_separation"] for row in rows.values()
              if row["centroid_separation"] is not None]
    pairs = [row["n_pairs"] for row in rows.values()
             if row["centroid_separation"] is not None]
    weighted = (
        sum(value * count for value, count in zip(values, pairs)) / sum(pairs)
        if values and sum(pairs) else None
    )
    return {
        "rounds": rows,
        "round_mean": round(float(np.mean(values)), 6) if values else None,
        "round_weighted_by_pairs": (
            round(float(weighted), 6) if weighted is not None else None
        ),
    }


def _speaker_centroid_separation(
    items: Sequence[Dict[str, Any]],
    embedding_lookup: Dict[str, np.ndarray],
    order: Sequence[str],
    text_key: str,
) -> Optional[float]:
    centroids: List[np.ndarray] = []
    for speaker in order:
        vectors = [
            embedding_lookup[str(row[text_key]).strip()]
            for row in items if row["speaker_el"] == speaker
        ]
        if vectors:
            centroids.append(np.mean(np.stack(vectors), axis=0))
    if len(centroids) < 2:
        return None
    return mean_pairwise_cosine_distance(np.stack(centroids))


def evaluate_split(
    *,
    split: str,
    turns: Sequence[Dict[str, Any]],
    predictions: Sequence[Dict[str, Any]],
    embed_fn: Callable[[Sequence[str]], np.ndarray],
    condition: str,
) -> Dict[str, Any]:
    prediction_map = validate_predictions(turns, predictions)
    texts: List[str] = []
    for turn in turns:
        texts.extend([
            str(turn["ground_truth_el"]).strip(),
            str(turn["prompt_el"]).strip(),
        ])
    for prediction in predictions:
        texts.append(str(prediction["generated_el"]).strip())
    unique_texts = sorted(set(texts))
    vectors = common.normalize_matrix(embed_fn(unique_texts))
    lookup = {
        text: vector for text, vector in zip(unique_texts, vectors)
    }

    rows: List[Dict[str, Any]] = []
    for turn in turns:
        prediction = prediction_map[turn["turn_id"]]
        metrics = compute_turn_metrics(
            lookup[str(prediction["generated_el"]).strip()],
            lookup[str(turn["ground_truth_el"]).strip()],
            lookup[str(turn["prompt_el"]).strip()],
            int(prediction["generated_word_count"]),
            int(prediction["ground_truth_word_count"]),
        )
        mech = compute_mech_metrics(prediction["generated_el"], turn)
        metrics["mech_f1"] = mech["mech_f1"]
        generated_style = surface_stylometry(prediction["generated_el"])
        truth_style = surface_stylometry(turn["ground_truth_el"])
        rows.append({
            "turn_id": turn["turn_id"],
            "split": split,
            "round": int(turn["round"]),
            "theme": turn.get("theme", ""),
            "turn_type": turn["turn_type"],
            "stratum": turn.get("stratum"),
            "speaker_el": turn["speaker_el"],
            **{key: round(float(metrics[key]), 6) for key in METRIC_KEYS},
            "generated_word_count": int(prediction["generated_word_count"]),
            "ground_truth_word_count": int(
                prediction["ground_truth_word_count"]
            ),
            "mech_precision": mech["mech_precision"],
            "mech_recall": mech["mech_recall"],
            "mech_expected": mech["mech_expected"],
            "mech_matched": mech["mech_matched"],
            "mech_expected_count": mech["mech_expected_count"],
            "mech_matched_count": mech["mech_matched_count"],
            "stylometry": {
                "generated": generated_style,
                "ground_truth": truth_style,
                "abs_diff": {
                    key: abs(generated_style[key] - truth_style[key])
                    for key in STYLOMETRY_KEYS
                },
            },
        })

    order = list(dict.fromkeys(turn["speaker_el"] for turn in turns))
    per_speaker: Dict[str, Any] = {}
    for speaker in order:
        own = [row for row in rows if row["speaker_el"] == speaker]
        per_speaker[speaker] = {
            key: _summary(row[key] for row in own)
            for key in METRIC_KEYS
        }
        per_speaker[speaker]["turns"] = len(own)
        per_speaker[speaker]["stylometry_mae"] = {
            key: round(float(np.mean([
                row["stylometry"]["abs_diff"][key] for row in own
            ])), 6)
            for key in STYLOMETRY_KEYS
        }

    stylometry_summary = {
        key: {
            "generated_mean": round(float(np.mean([
                row["stylometry"]["generated"][key] for row in rows
            ])), 6),
            "ground_truth_mean": round(float(np.mean([
                row["stylometry"]["ground_truth"][key] for row in rows
            ])), 6),
            "mae": round(float(np.mean([
                row["stylometry"]["abs_diff"][key] for row in rows
            ])), 6),
        }
        for key in STYLOMETRY_KEYS
    }

    per_round = _round_centroid_separation(
        predictions, lookup, "generated_el"
    )
    human_per_round = _round_centroid_separation(
        turns, lookup, "ground_truth_el"
    )
    for round_id, row in per_round["rounds"].items():
        human_row = human_per_round["rounds"].get(round_id, {})
        row["human_centroid_separation"] = human_row.get(
            "centroid_separation"
        )
    speaker_separation = _speaker_centroid_separation(
        predictions, lookup, order, "generated_el"
    )
    human_speaker_separation = _speaker_centroid_separation(
        turns, lookup, order, "ground_truth_el"
    )
    qa_turns = [turn for turn in turns if turn.get("stratum") == "qa"]
    question_separation = _speaker_centroid_separation(
        qa_turns, lookup, order, "prompt_el"
    )
    overall = {
        key: _summary(row[key] for row in rows)
        for key in METRIC_KEYS
    }
    return {
        "split": split,
        "condition": condition,
        "n_turns": len(rows),
        "n_speakers": len(order),
        "metrics": overall,
        "per_speaker": per_speaker,
        "stylometry": stylometry_summary,
        "centroid_separation": {
            "speaker_centroids": (
                round(speaker_separation, 6)
                if speaker_separation is not None else None
            ),
            "question_centroids": (
                round(question_separation, 6)
                if question_separation is not None else None
            ),
            "question_centroid_distance": (
                round(question_separation, 6)
                if question_separation is not None else None
            ),
            "human_speaker_centroids": (
                round(human_speaker_separation, 6)
                if human_speaker_separation is not None else None
            ),
            "speaker_centroid_gap": (
                round(speaker_separation - human_speaker_separation, 6)
                if speaker_separation is not None
                and human_speaker_separation is not None else None
            ),
            "human_round_mean": human_per_round["round_mean"],
            "human_round_weighted_by_pairs": (
                human_per_round["round_weighted_by_pairs"]
            ),
            **per_round,
        },
        "per_turn": rows,
    }


def evaluate_all(
    *,
    turns_by_split: Dict[str, Sequence[Dict[str, Any]]],
    predictions_by_split: Dict[str, Sequence[Dict[str, Any]]],
    embed_fn: Callable[[Sequence[str]], np.ndarray],
    condition: str,
    embedding_model: str,
    reproducibility: Optional[Dict[str, Any]] = None,
    test_split_note_text: str = "",
) -> Dict[str, Any]:
    payload = {
        "condition": condition,
        "embedding_model": embedding_model,
        "splits": {
            split: evaluate_split(
                split=split,
                turns=turns_by_split[split],
                predictions=predictions_by_split[split],
                embed_fn=embed_fn,
                condition=condition,
            )
            for split in ("train", "test")
            if split in turns_by_split and split in predictions_by_split
        },
    }
    if reproducibility is not None:
        payload["reproducibility"] = reproducibility
    if test_split_note_text:
        payload["test_split_note"] = test_split_note_text
    return payload


def _fmt(value: Any) -> str:
    if value is None:
        return "—"
    return f"{float(value):.4f}"


def write_eval_summary(
    path: Path,
    metrics: Dict[str, Any],
    run_manifest: Dict[str, Any],
) -> None:
    generation = run_manifest.get("generation", {})
    seeds = metrics.get("reproducibility", {}).get("seeds") or [
        generation.get("seed")
    ]
    composition = run_manifest.get("factor_composition") or {}
    bits = str(composition.get("bits") or "0000")
    factors = composition.get("factors") or {
        "A": 0, "R": 0, "S": 0, "M": 0,
    }
    is_p0 = metrics.get("condition") == DEFAULT_CONDITION
    rag_line = (
        "- RAG: **disabled** (`ablation_no_rag`)"
        if not factors.get("R") else
        "- RAG: **enabled** — pre-cutoff bge-m3 Qdrant, `top_k=2`, "
        "distilled policy query, inline chunk ids removed"
    )
    lines: List[str] = [
        f"# {metrics['condition']} — evaluation summary",
        "",
        f"- Model: `{generation.get('model', '')}`",
        f"- Temperature: `{generation.get('temperature', '')}`",
        f"- Max tokens: `{generation.get('max_tokens', '')}`",
        f"- Seeds: `{', '.join(str(seed) for seed in seeds)}`",
        f"- Embedding: `{metrics['embedding_model']}`",
        f"- ARSM cell: `{bits}` — "
        + ", ".join(
            f"{name}={'on' if factors.get(name) else 'off'}"
            for name in ("A", "R", "S", "M")
        ),
        rag_line,
        (
            f"- System prompt: «{SYSTEM_PROMPT}»"
            if is_p0 else
            "- System prompt: factor-composed per turn; see `run_manifest.json`"
        ),
        "- The test split is held out and is reported separately; it is not "
        "used to tune this condition.",
    ]
    if metrics.get("test_split_note"):
        lines.append(f"- Test split note: {metrics['test_split_note']}")
    lines.extend([
        "",
        "## Overall",
        "",
        "`Cos_residual` is the cosine between the L2-normalised "
        "`(generated − question)` and `(ground truth − question)` "
        "displacement vectors. `Mech_F1` uses `expected_policy_anchors` when "
        "present, otherwise a deterministic Greek policy-lexicon, number and "
        "Latin-entity fallback.",
        "",
        "| Split | Turns | Sim_target | Sim_question | Delta_gain | "
        "Cos_residual | Length_ratio | Mech_F1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for split in ("train", "test"):
        data = metrics["splits"].get(split)
        if not data:
            continue
        row = data["metrics"]
        lines.append(
            f"| {split} | {data['n_turns']} | "
            f"{_fmt(row['sim_target']['mean'])} | "
            f"{_fmt(row['sim_question']['mean'])} | "
            f"{_fmt(row['delta_gain']['mean'])} | "
            f"{_fmt(row['cos_residual']['mean'])} | "
            f"{_fmt(row['length_ratio']['mean'])} | "
            f"{_fmt(row['mech_f1']['mean'])} |"
        )
    for split in ("train", "test"):
        data = metrics["splits"].get(split)
        if not data:
            continue
        lines.extend([
            "",
            f"## {split.capitalize()} — per speaker",
            "",
            "| Speaker | Turns | Sim_target | Sim_question | Delta_gain | "
            "Cos_residual | Length_ratio | Mech_F1 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for speaker, row in data["per_speaker"].items():
            lines.append(
                f"| {speaker} | {row['turns']} | "
                f"{_fmt(row['sim_target']['mean'])} | "
                f"{_fmt(row['sim_question']['mean'])} | "
                f"{_fmt(row['delta_gain']['mean'])} | "
                f"{_fmt(row['cos_residual']['mean'])} | "
                f"{_fmt(row['length_ratio']['mean'])} | "
                f"{_fmt(row['mech_f1']['mean'])} |"
            )
    lines.extend([
        "",
        "## Surface stylometry (generated vs ground truth)",
        "",
        "Rates are per 1,000 words; `first_person_rate` counts first-person "
        "pronouns and possessives (εγώ, εμένα, μου, εμείς, μας).",
        "",
        "| Split | Feature | Generated mean | Ground-truth mean | MAE |",
        "|---|---|---:|---:|---:|",
    ])
    for split in ("train", "test"):
        data = metrics["splits"].get(split)
        if not data:
            continue
        for feature, row in data["stylometry"].items():
            lines.append(
                f"| {split} | {feature} | "
                f"{_fmt(row['generated_mean'])} | "
                f"{_fmt(row['ground_truth_mean'])} | {_fmt(row['mae'])} |"
            )
    lines.extend([
        "",
        "## Mode collapse — centroid separation",
        "",
        "Per-round separation uses one generated response per speaker "
        "(primary, else closing) and is reported only where at least two "
        "speakers are present in that split/round. The six-speaker centroid "
        "distance uses every generated turn in the split. The question "
        "centroid distance uses the journalist questions assigned to each "
        "leader and shows how much of the P0 separation is inherited from "
        "the prompts.",
        "",
        "| Split | P0 speaker-centroid | Question-centroid | "
        "Human speaker-centroid | P0 − human | P0 round mean | "
        "Human round mean |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for split in ("train", "test"):
        data = metrics["splits"].get(split)
        if not data:
            continue
        separation = data["centroid_separation"]
        lines.append(
            f"| {split} | {_fmt(separation['speaker_centroids'])} | "
            f"{_fmt(separation.get('question_centroids'))} | "
            f"{_fmt(separation['human_speaker_centroids'])} | "
            f"{_fmt(separation['speaker_centroid_gap'])} | "
            f"{_fmt(separation['round_mean'])} | "
            f"{_fmt(separation['human_round_mean'])} |"
        )
    for split in ("train", "test"):
        data = metrics["splits"].get(split)
        if not data:
            continue
        lines.extend([
            "",
            f"### {split.capitalize()} — per round",
            "",
            "| Round | Theme | Speakers | Pairs | P0 distance | Human distance |",
            "|---:|---|---:|---:|---:|---:|",
        ])
        for round_id, row in data["centroid_separation"]["rounds"].items():
            lines.append(
                f"| {round_id} | {row['theme']} | {row['n_speakers']} | "
                f"{row['n_pairs']} | {_fmt(row['centroid_separation'])} | "
                f"{_fmt(row.get('human_centroid_separation'))} |"
            )
    reproducibility = metrics.get("reproducibility")
    if reproducibility:
        lines.extend([
            "",
            "## Reproducibility",
            "",
            f"- Git commit: `{reproducibility.get('git_commit')}`",
            f"- Split manifest SHA-256: "
            f"`{reproducibility.get('split_manifest_sha256')}`",
            f"- Train SHA-256: `{reproducibility.get('train_sha256')}`",
            f"- Test SHA-256: `{reproducibility.get('test_sha256')}`",
            f"- LLM: `{reproducibility.get('llm_model')}` at "
            f"`{reproducibility.get('llm_endpoint')}`",
            f"- Decoding: temperature="
            f"`{reproducibility.get('temperature')}`, max_tokens="
            f"`{reproducibility.get('max_tokens')}`, seeds="
            f"`{reproducibility.get('seeds')}`",
            f"- Embedding: `{reproducibility.get('embedding_model')}` "
            f"({reproducibility.get('embedding_dim')}-d)",
            f"- PCA basis SHA-256: "
            f"`{reproducibility.get('pca_basis_sha256')}`",
        ])
    seed_variance = metrics.get("seed_variance")
    if seed_variance and seed_variance.get("n_seeds", 0) > 1:
        lines.extend([
            "",
            "## Multi-seed variance",
            "",
            f"Seeds: `{seed_variance['seeds']}`. Values are the mean ± "
            "standard deviation of the seed-level split means.",
            "",
            "| Split | Metric | Mean | Std | n seeds |",
            "|---|---|---:|---:|---:|",
        ])
        for split, split_data in seed_variance["splits"].items():
            for key, row in split_data["metrics"].items():
                lines.append(
                    f"| {split} | {key} | {_fmt(row['mean'])} | "
                    f"{_fmt(row['std'])} | {row['n']} |"
                )
    if metrics.get("comparison_deltas"):
        lines.extend(common.comparison_markdown(
            metrics["comparison_deltas"]
        ))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


# ── Default LLM client ──────────────────────────────────────────────────────


def build_default_llm() -> Tuple[Callable[..., str], Dict[str, Any]]:
    common.bootstrap_app()
    from src.llm import build_chat_client, resolve_llm_target  # noqa: E402

    target = resolve_llm_target("")
    common.require(target.configured,
                   f"no credential configured for profile {target.profile!r}")
    client = build_chat_client(target, timeout=180.0, max_retries=0)

    def call(*, messages: Sequence[Dict[str, str]], model: str,
             temperature: float, max_tokens: int, seed: int) -> str:
        response = client.chat.completions.create(
            model=model,
            messages=list(messages),
            temperature=temperature,
            max_tokens=max_tokens,
            seed=seed,
        )
        return (response.choices[0].message.content or "").strip()

    metadata = {
        "profile": target.profile,
        "provider": target.provider,
        "base_url": target.base_url,
        "model": target.model,
        "request_defaults": dict(target.request_defaults),
    }
    return call, metadata


# ── Orchestration ───────────────────────────────────────────────────────────


def _load_visualizer():
    path = NOTES_DIR / "visualize_debate_pca.py"
    name = "visualize_debate_pca"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    common.require(spec is not None and spec.loader is not None,
                   f"could not load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _default_pca_model(condition: str, run_dir: Path) -> Optional[Path]:
    """Reuse P0's frozen basis for P1..P4 unless the caller overrides it."""
    own = Path(run_dir) / "pca_model.npz"
    if own.is_file():
        return own
    baseline = common.RUNS_DIR / DEFAULT_CONDITION / "pca_model.npz"
    if baseline.is_file() and baseline.resolve() != own.resolve():
        return baseline
    return None


def _existing_run_manifest(run_dir: Path) -> Dict[str, Any]:
    path = Path(run_dir) / "run_manifest.json"
    if not path.is_file():
        return {}
    try:
        return common.read_json(path)
    except common.PipelineError:
        return {}


def _reproducibility_block(
    run_manifest: Dict[str, Any],
    *,
    seeds: Sequence[int],
    pca_model_path: Optional[Path],
) -> Dict[str, Any]:
    generation = run_manifest.get("generation", {})
    pca_hash = (
        common.sha256_file(Path(pca_model_path))
        if pca_model_path is not None and Path(pca_model_path).is_file()
        else None
    )
    return {
        "git_commit": _git_commit(),
        "split_manifest_sha256": (
            run_manifest.get("split_manifest", {}).get("sha256")
        ),
        "train_sha256": (
            run_manifest.get("splits", {}).get("train", {}).get("sha256")
        ),
        "test_sha256": (
            run_manifest.get("splits", {}).get("test", {}).get("sha256")
        ),
        "llm_model": generation.get("model"),
        "llm_endpoint": generation.get("base_url"),
        "temperature": generation.get("temperature"),
        "max_tokens": generation.get("max_tokens"),
        "seeds": [int(seed) for seed in seeds],
        "embedding_model": run_manifest.get("embedding_model"),
        "embedding_dim": _EMBEDDING_DIM,
        "pca_basis_sha256": pca_hash,
    }


def _split_manifest_info(splits_dir: Path,
                         manifest: Dict[str, Any]) -> Dict[str, Any]:
    hashes = manifest.get("hashes", {})
    return {
        split: {
            "file": f"ert_debate_{split}.json",
            "sha256": hashes.get(f"{split}_sha256"),
            "turn_count": 24 if split == "train" else 17,
        }
        for split in ("train", "test")
    }


def run_pipeline(args: argparse.Namespace) -> Dict[str, Any]:
    splits_dir = Path(args.splits_dir)
    condition = args.condition
    try:
        factor_config: Optional[factor.FactorConfig] = (
            factor.FactorConfig.from_condition(condition)
        )
    except ValueError:
        factor_config = None
    run_dir = Path(args.run_dir) if args.run_dir else common.RUNS_DIR / condition
    selected_splits = list(dict.fromkeys(args.splits))
    common.require(set(selected_splits) <= {"train", "test"},
                   f"unknown split(s): {selected_splits}")
    seeds = _resolve_seeds(args)
    primary_seed = seeds[0]

    manifest = common.verify_split_manifest(splits_dir)
    turns_by_split = {
        split: common.load_split_turns(splits_dir, split)
        for split in ("train", "test")
    }

    run_dir.mkdir(parents=True, exist_ok=True)
    existing_manifest = _existing_run_manifest(run_dir)
    llm_meta: Dict[str, Any] = {}
    generation_settings: Optional[GenerationSettings] = None
    llm_fn: Optional[Callable[..., str]] = None

    generation_needed = not args.skip_generation
    if generation_needed:
        missing = False
        for seed in seeds:
            for split in selected_splits:
                path = _prediction_path(
                    run_dir, split, seed=seed, primary_seed=primary_seed
                )
                existing_ids = set()
                if args.resume and path.is_file():
                    existing_ids = {
                        row["turn_id"] for row in common.read_jsonl(path)
                    }
                if any(turn["turn_id"] not in existing_ids
                       for turn in turns_by_split[split]):
                    missing = True
                    break
            if missing:
                break
        if missing or not args.resume:
            llm_fn, llm_meta = build_default_llm()
            generation_settings = GenerationSettings(
                model=str(llm_meta["model"]),
                temperature=float(args.temperature),
                max_tokens=int(args.max_tokens),
                seed=primary_seed,
                retries=int(args.retries),
            )
        else:
            generation_needed = False
    if not llm_meta and existing_manifest:
        llm_meta = dict(existing_manifest.get("generation") or {})
    if not generation_settings:
        generation_settings = GenerationSettings(
            model=str(llm_meta.get("model") or ""),
            temperature=float(args.temperature),
            max_tokens=int(args.max_tokens),
            seed=primary_seed,
            retries=int(args.retries),
        )
    common.require(generation_settings.model or args.skip_generation,
                   "no model resolved for generation")
    if args.resume and not args.skip_generation:
        for seed in seeds:
            _validate_resume_settings(
                run_dir, selected_splits,
                condition=condition,
                settings=replace(generation_settings, seed=seed),
                primary_seed=primary_seed,
            )
    request_builder: Optional[
        Callable[[Dict[str, Any]], Dict[str, Any]]
    ] = None
    if condition != DEFAULT_CONDITION:
        request_builder = build_factor_prompt_builder(
            condition, user_id=getattr(args, "user", "Panos")
        )

    factor_composition: Dict[str, Any] = {"bits": "0000", "factors": {
        "A": 0, "R": 0, "S": 0, "M": 0,
    }}
    if factor_config is not None:
        factor_composition = {
            "bits": factor_config.bits,
            "condition": factor_config.condition,
            "factors": factor_config.as_dict(),
            "anchor": {
                "enabled": bool(factor_config.anchor),
                "source": (
                    "persona_anchors_el.json (< 2023-05-10)"
                    if factor_config.anchor else "off"
                ),
            },
            "rag": {
                "enabled": bool(factor_config.rag),
                "backend": "pre-cutoff persona bge-m3 Qdrant",
                "top_k": factor.RAG_TOP_K if factor_config.rag else 0,
                "query_distillation": bool(factor_config.rag),
                "inline_chunk_ids": False,
            },
            "style": {
                "enabled": bool(factor_config.style),
                "source": (
                    "agent.md six-axis 1..5 style_vector"
                    if factor_config.style else "off"
                ),
            },
            "rules_memory": {
                "enabled": bool(factor_config.rules_memory),
                "word_budgets": {
                    key: list(value)
                    for key, value in factor.WORD_BUDGETS.items()
                },
                "journalist_address": bool(factor_config.rules_memory),
                "chair_salutation": (
                    "forbidden" if factor_config.rules_memory else "unset"
                ),
                "prior_round_turns": bool(factor_config.rules_memory),
            },
        }
    is_p0 = condition == DEFAULT_CONDITION
    run_manifest: Dict[str, Any] = {
        "condition": condition,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "system_prompt": (
            SYSTEM_PROMPT if is_p0 else
            "factor-composed per turn; see factor_composition"
        ),
        "user_prompt": (
            "turn['prompt_el'] verbatim; no prefix, suffix, history, "
            "speaker name, or retrieved context"
            if is_p0 else
            "factor-composed per turn; see prediction system_prompt/user_prompt"
        ),
        "factor_composition": factor_composition,
        "rag": {
            "enabled": bool(factor_config and factor_config.rag),
            "used": bool(factor_config and factor_config.rag),
            "reason": (
                RAG_REASON if is_p0 else
                ("factor_rag_enabled" if factor_config and factor_config.rag
                 else "factor_rag_disabled")
            ),
            "context": "",
        },
        "speaker_identity_used": bool(
            factor_config and factor_config.anchor
        ),
        "prior_round_memory_used": bool(
            factor_config and factor_config.rules_memory
        ),
        "history_used": bool(factor_config and factor_config.rules_memory),
        "generation": {
            **llm_meta,
            "temperature": generation_settings.temperature,
            "max_tokens": generation_settings.max_tokens,
            "seed": primary_seed,
            "seeds": seeds,
        },
        "splits": _split_manifest_info(splits_dir, manifest),
        "split_manifest": {
            "file": "split_manifest.json",
            "sha256": common.sha256_file(splits_dir / "split_manifest.json"),
        },
        "embedding_model": args.embedding_model,
        "prediction_files": {
            split: _prediction_path(
                run_dir, split, seed=primary_seed, primary_seed=primary_seed
            ).name for split in selected_splits
        },
        "prediction_files_by_seed": {
            str(seed): {
                split: _prediction_path(
                    run_dir, split, seed=seed, primary_seed=primary_seed
                ).name for split in selected_splits
            }
            for seed in seeds
        },
        "notes": (
            [
                "P0 is the absolute lean baseline: no persona prompt, no "
                "debate rules, no short-term round memory, no RAG.",
                "The user prompt is the exact split prompt_el; no speaker "
                "name hint is injected.",
                "The test split remains held out; it is reported separately.",
            ]
            if is_p0 else [
                f"ARSM cell {factor_config.bits if factor_config else '????'}: "
                + ", ".join(
                    f"{name}={'on' if value else 'off'}"
                    for name, value in (
                        factor_config.as_dict().items()
                        if factor_config else []
                    )
                ),
                "The test split remains held out; it is reported separately.",
            ]
        ),
    }
    common.write_json(run_dir / "run_manifest.json", run_manifest)

    # Stage B — generation (one checkpoint per seed; primary keeps the
    # legacy predictions_{split}.jsonl path).
    counts_by_seed: Dict[str, Dict[str, int]] = {}
    for seed in seeds:
        seed_settings = replace(generation_settings, seed=seed)
        counts_by_seed[str(seed)] = {}
        for split in selected_splits:
            if generation_needed and llm_fn is not None:
                predictions = generate_predictions(
                    turns_by_split[split],
                    split=split,
                    llm_fn=llm_fn,
                    settings=seed_settings,
                    run_dir=run_dir,
                    condition=condition,
                    resume=bool(args.resume),
                    progress=not args.quiet,
                    primary_seed=primary_seed,
                    request_builder=request_builder,
                )
            else:
                predictions = load_predictions_for_seed(
                    run_dir, split, seed=seed, primary_seed=primary_seed
                )
            counts_by_seed[str(seed)][split] = len(predictions)
    run_manifest["prediction_counts"] = counts_by_seed[str(primary_seed)]
    run_manifest["prediction_counts_by_seed"] = counts_by_seed
    common.write_json(run_dir / "run_manifest.json", run_manifest)

    # Stage C/D need embeddings.
    embed_fn: Optional[Callable[[Sequence[str]], np.ndarray]] = None
    if not args.skip_evaluation or not args.skip_visualization:
        if not args.quiet:
            print(f"[{condition}] loading {args.embedding_model} embeddings",
                  flush=True)
        embed_fn = common.make_default_embedder(args.embedding_model)

    metrics: Dict[str, Any] = {}
    pca_model_path = args.pca_model or _default_pca_model(condition, run_dir)
    test_note = test_split_note(splits_dir)
    reproducibility = _reproducibility_block(
        run_manifest, seeds=seeds, pca_model_path=pca_model_path
    )
    if not args.skip_evaluation:
        seed_evals: Dict[int, Dict[str, Any]] = {}
        for seed in seeds:
            predictions_by_split = {
                split: load_predictions_for_seed(
                    run_dir, split, seed=seed, primary_seed=primary_seed
                )
                for split in selected_splits
            }
            seed_evals[seed] = evaluate_all(
                turns_by_split={
                    split: turns_by_split[split] for split in selected_splits
                },
                predictions_by_split=predictions_by_split,
                embed_fn=embed_fn,
                condition=condition,
                embedding_model=args.embedding_model,
                reproducibility=reproducibility,
                test_split_note_text=test_note,
            )
        metrics = seed_evals[primary_seed]
        metrics["reproducibility"] = reproducibility
        if len(seeds) > 1:
            metrics["seed_variance"] = aggregate_seed_evals(seed_evals, seeds)
        common.write_json(run_dir / "eval_metrics.json", metrics)
        write_eval_summary(
            run_dir / "EVAL_SUMMARY.md", metrics, run_manifest
        )
        run_manifest["evaluation"] = {
            "file": "eval_metrics.json",
            "summary": "EVAL_SUMMARY.md",
            "embedding_model": args.embedding_model,
        }
        common.write_json(run_dir / "run_manifest.json", run_manifest)
        if not args.quiet:
            for split, data in metrics["splits"].items():
                overall = data["metrics"]
                print(
                    f"[{condition}] {split}: n={data['n_turns']} "
                    f"Sim_target={overall['sim_target']['mean']:.4f} "
                    f"Sim_question={overall['sim_question']['mean']:.4f} "
                    f"Delta={overall['delta_gain']['mean']:.4f} "
                    f"CosResidual={overall['cos_residual']['mean']:.4f} "
                    f"Mech_F1={overall['mech_f1']['mean']:.4f} "
                    f"LenRatio={overall['length_ratio']['mean']:.4f}",
                    flush=True,
                )

    if not args.skip_visualization:
        common.require(set(selected_splits) == {"train", "test"},
                       "visualization needs both train and test splits")
        visualizer = _load_visualizer()
        compare_to = args.compare_to
        trajectory = args.trajectory
        if (compare_to is None and trajectory is None
                and condition != DEFAULT_CONDITION
                and (common.RUNS_DIR / DEFAULT_CONDITION).is_dir()):
            compare_to = DEFAULT_CONDITION
        result = visualizer.run_visualization(
            run_dir=run_dir,
            splits_dir=splits_dir,
            condition=condition,
            embedding_model=args.embedding_model,
            random_state=DEFAULT_SEED,
            pca_model_path=pca_model_path,
            refit_pca=bool(args.refit_pca),
            embed_fn=embed_fn,
            out_dir=args.out_dir,
            seeds=seeds,
            primary_seed=primary_seed,
            compare_to=compare_to,
            trajectory=trajectory,
            write_comparison=bool(args.skip_evaluation),
        )
        run_manifest["visualization"] = result
        common.write_json(run_dir / "run_manifest.json", run_manifest)
        if not args.skip_evaluation and metrics:
            if result.get("comparison_deltas"):
                metrics["comparison_deltas"] = result["comparison_deltas"]
                if trajectory:
                    metrics["trajectory"] = list(trajectory)
            metrics["reproducibility"]["pca_basis_sha256"] = (
                common.sha256_file(Path(result["pca_model"]))
            )
            common.write_json(run_dir / "eval_metrics.json", metrics)
            write_eval_summary(
                run_dir / "EVAL_SUMMARY.md", metrics, run_manifest
            )
        if not args.quiet:
            print(
                f"[{condition}] PCA {result['pca_status']}: "
                f"PC1={result['explained_variance_ratio'][0]:.4f}, "
                f"PC2={result['explained_variance_ratio'][1]:.4f}",
                flush=True,
            )
            for name, path in result["plots"].items():
                print(f"[{condition}] {name}: {path}", flush=True)

    return {
        "run_dir": run_dir,
        "manifest": run_manifest,
        "metrics": metrics,
    }


def run_grid(args: argparse.Namespace) -> Dict[str, Any]:
    """Run Phase-1 single-factor cells or the remaining full-grid cells."""
    mode = str(getattr(args, "grid_mode", "") or "")
    common.require(mode in ("phase1", "full_grid"),
                   f"unknown grid mode: {mode!r}")
    conditions = (
        factor.phase1_conditions() if mode == "phase1"
        else factor.remaining_grid_conditions()
    )
    baseline_dir = common.RUNS_DIR / DEFAULT_CONDITION
    common.require(baseline_dir.is_dir(),
                   "grid runs require the frozen P0_lean_baseline run")
    common.require((baseline_dir / "eval_metrics.json").is_file(),
                   "grid runs require P0 eval_metrics.json")

    import build_grid_raw_qa_log as raw_qa_log  # noqa: E402

    runs: Dict[str, Any] = {}
    for index, condition in enumerate(conditions, start=1):
        if not args.quiet:
            print(
                f"[grid:{mode}] {index}/{len(conditions)} {condition}",
                flush=True,
            )
        child = argparse.Namespace(**vars(args))
        child.condition = condition
        child.run_dir = None
        child.grid_mode = None
        child.compare_to = args.compare_to or DEFAULT_CONDITION
        child.trajectory = None
        result = run_pipeline(child)
        runs[condition] = {
            "run_dir": str(result["run_dir"]),
            "factor_bits": factor.bits_for_condition(condition),
            "metrics": {
                split: data.get("metrics", {})
                for split, data in (result.get("metrics") or {})
                .get("splits", {}).items()
            },
        }
        # Refresh the unified audit archive after every completed cell so an
        # interrupted grid still leaves a queryable, duplicate-free log.
        raw_qa_log.export_raw_qa_log(common.RUNS_DIR)
    raw_index = raw_qa_log.export_raw_qa_log(common.RUNS_DIR)
    summary = {
        "grid_mode": mode,
        "conditions": conditions,
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "baseline": DEFAULT_CONDITION,
        "runs": runs,
        "raw_qa_log": {
            "index": str(
                common.RUNS_DIR / "grid_analysis"
                / "all_cells_raw_qa_index.json"
            ),
            "record_count": raw_index["record_count"],
            "condition_count": raw_index["condition_count"],
            "missing_conditions": raw_index["missing_conditions"],
        },
    }
    common.write_json(
        common.RUNS_DIR / f"factorial_grid_{mode}.json", summary
    )
    return {"grid_mode": mode, "runs": runs, "summary_path": (
        common.RUNS_DIR / f"factorial_grid_{mode}.json"
    )}


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the ERT debate P0 lean baseline and its evaluation."
    )
    parser.add_argument("--condition", default=DEFAULT_CONDITION)
    parser.add_argument("--splits", nargs="+",
                        default=["train", "test"], choices=["train", "test"])
    parser.add_argument("--splits-dir", type=Path, default=common.SPLITS_DIR)
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--seeds", nargs="+", type=int, default=None,
                        help="Optional multi-seed list; first seed is primary")
    parser.add_argument("--compare-to", default=None,
                        help="Baseline condition for before/after figures")
    parser.add_argument("--trajectory", nargs="+", default=None,
                        help="Ordered conditions for a multi-step trajectory")
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--embedding-model", default=common.DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--pca-model", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None,
                        help="Plot directory (default: <run-dir>/plots)")
    parser.add_argument("--refit-pca", action="store_true")
    parser.add_argument("--no-resume", dest="resume", action="store_false",
                        default=True)
    parser.add_argument("--skip-generation", action="store_true")
    parser.add_argument("--skip-evaluation", action="store_true")
    parser.add_argument("--skip-visualization", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument(
        "--grid-mode", choices=("phase1", "full_grid"), default=None,
        help=(
            "phase1 runs F1..F4; full_grid runs the remaining 11 of the "
            "2^4 ARSM grid. Both reuse P0_lean_baseline as the 0000 cell."
        ),
    )
    parser.add_argument("--user", default="Panos",
                        help="Agent-library user for anchors/styles/RAG")
    args = parser.parse_args(argv)
    try:
        if args.grid_mode:
            result = run_grid(args)
        else:
            result = run_pipeline(args)
    except common.PipelineError as exc:
        print(f"pipeline failed: {exc}", file=sys.stderr)
        return 1
    if not args.quiet:
        if args.grid_mode:
            print(f"grid summary: {result['summary_path']}")
            for condition, row in result["runs"].items():
                print(f"  {condition}: {row['run_dir']}")
        else:
            print(f"run directory: {result['run_dir']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
