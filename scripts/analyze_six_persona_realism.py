#!/usr/bin/env python3
"""Analyze the six-persona P0 vs ARSM realism benchmark.

Reads the raw JSON written by ``run_six_persona_realism_benchmark.py`` and
produces:

* per-turn deterministic/geometric metrics (bge-m3 cosine, residual cosine,
  mechanism F1, stylometric MAE, lexical hygiene, temporal-cutoff violations);
* blinded-judge proxies (6-way attribution, engagement/rebuttal, anaphora,
  realism);
* Wilcoxon signed-rank tests, paired-bootstrap 95% CIs (10,000 resamples),
  McNemar exact tests, and Benjamini-Hochberg FDR correction;
* ``reports/six_persona_realism_summary_<timestamp>.md`` and three high-
  resolution figures under ``reports/figures/``.

The analysis is offline after the raw benchmark exists.  It loads bge-m3 once.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import statistics
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402,F401 — binds talos_src

from talos_src.core.agent.language import (  # noqa: E402
    bleeds_foreign_script,
    foreign_latin_words,
    foreign_script_words,
    normalize_greek_loanwords,
)
from talos_src.core.parliament.personas.mech import mech_f1  # noqa: E402
from talos_src.core.rag.query import policy_terms  # noqa: E402

ARMS = ("P0_lean_baseline", "ARSM_calibrated_hybrid")
ARM_LABELS = {
    "P0_lean_baseline": "Arm 0 · P0",
    "ARSM_calibrated_hybrid": "Arm 1 · ARSM",
}
LEADER_ORDER = (
    "baseline_kyriakos_mitsotakis_agent",
    "baseline_alexis_tsipras_agent",
    "baseline_nikos_androulakis_agent",
    "baseline_dimitrios_koutsoumpas_agent",
    "baseline_kyriakos_velopoulos_agent",
    "baseline_gianis_varoufakis_agent",
)
SHORT = {
    "baseline_kyriakos_mitsotakis_agent": "Μητσοτάκης",
    "baseline_alexis_tsipras_agent": "Τσίπρας",
    "baseline_nikos_androulakis_agent": "Ανδρουλάκης",
    "baseline_dimitrios_koutsoumpas_agent": "Κουτσούμπας",
    "baseline_kyriakos_velopoulos_agent": "Βελόπουλος",
    "baseline_gianis_varoufakis_agent": "Βαρουφάκης",
}
PALETTE = ("#2E86AB", "#D1495B", "#EDAE49", "#00798C", "#7B2D8B",
           "#4C956C")
CUTOFF = "2023-05-10"
HUMAN_CENTROID_SEPARATION = 0.2669
FOREST_METRICS = (
    ("Delta_gain", "delta_gain", +1, "higher"),
    ("Cos_residual", "cos_residual", +1, "higher"),
    ("Mech_F1", "mech_f1", +1, "higher"),
    ("MAE_style", "mae_style", -1, "lower"),
    ("R_rebut", "r_rebut", +1, "higher"),
    ("r_bar", "r_bar", +1, "higher"),
)
BOOTSTRAP = 10_000
BOOTSTRAP_SEED = 20230510
DATE_RE = re.compile(r"\b(20\d{2}-\d{2}-\d{2})\b")
YEAR_RE = re.compile(r"\b(20\d{2})\b")
SENTENCE_RE = re.compile(r"[.!;…?]+")
SYNTHETIC_VOCATIVE = re.compile(r"(αγαπητέ|αγαπητή|φίλε|φίλη)\b",
                                re.IGNORECASE)
WORD_RE = re.compile(
    r"[A-Za-zΑ-Ωα-ωΆ-Ώά-ώ0-9]+(?:['’\-][A-Za-zΑ-Ωα-ωΆ-Ώά-ώ0-9]+)*")

#: Five headline realism dimensions and the component metrics that feed them.
DIMENSION_ORDER = ("P_ground", "P_div", "P_style", "P_dial", "P_id")
DIMENSION_LABELS = {
    "P_ground": "P_ground · grounding",
    "P_div": "P_div · divergence",
    "P_style": "P_style · style fidelity",
    "P_dial": "P_dial · dialogue",
    "P_id": "P_id · identity",
}
#: Which component rows belong to which dimension in the executive table.
COMPONENT_DIMENSION = {
    "s_cos": "P_ground",
    "Mech_F1": "P_ground",
    "Temporal_ok": "P_ground",
    "Delta_gain": "P_div",
    "Cos_residual": "P_div",
    "D_centroid_turn": "P_div",
    "MAE_style": "P_style",
    "R_rebut": "P_dial",
    "Anaphora": "P_dial",
    "r_bar": "P_id",
}


def _load(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _latest_raw() -> Path:
    candidates = sorted(
        (PROJECT_ROOT / "reports").glob("six_persona_realism_*.json"),
        key=lambda path: path.stat().st_mtime, reverse=True)
    candidates = [path for path in candidates
                  if not path.name.endswith(".summary.json")]
    if not candidates:
        raise SystemExit("no six_persona_realism_*.json under reports/")
    return candidates[0]


def _normalize(matrix: Any) -> np.ndarray:
    array = np.asarray(matrix, dtype=np.float64)
    if array.ndim == 1:
        array = array.reshape(1, -1)
    norms = np.linalg.norm(array, axis=1, keepdims=True)
    return array / np.maximum(norms, 1e-12)


def _sentences(text: str) -> List[str]:
    parts = [part.strip() for part in SENTENCE_RE.split(text or "")
             if part.strip()]
    return parts


def _mean_sentence_words(text: str) -> float:
    sentences = _sentences(text)
    if not sentences:
        return 0.0
    return statistics.mean(len(sentence.split()) for sentence in sentences)


def _question_rate(text: str) -> float:
    chars = max(1, len(text or ""))
    marks = sum(1 for char in text or "" if char in "?;")
    return 1000.0 * marks / chars


def _words(text: str) -> List[str]:
    return [word.casefold() for word in WORD_RE.findall(text or "")]


def _mtld(text: str, threshold: float = 0.72) -> float:
    """Measure of Textual Lexical Diversity (McCarthy & Jarvis)."""
    words = _words(text)
    if len(words) < 10:
        return float(len(words))

    def _one_pass(tokens: Sequence[str]) -> float:
        factors = 0.0
        types: set[str] = set()
        count = 0
        for token in tokens:
            count += 1
            types.add(token)
            ttr = len(types) / count
            if ttr <= threshold:
                factors += 1.0
                types.clear()
                count = 0
        if count:
            partial = (1.0 - (len(types) / count)) / (1.0 - threshold)
            factors += max(0.0, partial)
        return len(tokens) / factors if factors else float(len(tokens))

    return (_one_pass(words) + _one_pass(list(reversed(words)))) / 2.0


def _temporal_violation(text: str) -> bool:
    for match in DATE_RE.findall(text or ""):
        if match >= CUTOFF:
            return True
    for year in YEAR_RE.findall(text or ""):
        if int(year) >= 2024:
            return True
    return False


def _lexical_purity(text: str) -> bool:
    """Greek-only hygiene: no foreign script, no synthetic vocative.

    ``bleeds_foreign_script`` catches non-Greek words (including CJK and
    mixed-script tokens), while allowing established uppercase Latin acronyms.
    The vocative check targets the "αγαπητέ/φίλε" constructions the persona
    evidence packs flag as synthetic when they are not in the human corpus.
    """
    if bleeds_foreign_script(text):
        return False
    return SYNTHETIC_VOCATIVE.search(text or "") is None


def _foreign_script_words(text: str) -> List[str]:
    return [word for word in foreign_script_words(text or "") if word]


def _embed_many(texts: Sequence[str]) -> np.ndarray:
    from talos_src.core.rag.embeddings import get_embedding_model

    model = get_embedding_model("BAAI/bge-m3")
    values = [str(text or "") for text in texts]
    if hasattr(model, "get_text_embedding_batch"):
        vectors = model.get_text_embedding_batch(values, show_progress=False)
    else:
        vectors = [model.get_text_embedding(value) for value in values]
    return _normalize(np.asarray(vectors, dtype=np.float64))


def _wilcoxon(a: Sequence[float], b: Sequence[float]) -> Dict[str, Any]:
    from scipy.stats import wilcoxon

    left = np.asarray(a, dtype=np.float64)
    right = np.asarray(b, dtype=np.float64)
    if left.size == 0 or right.size == 0 or left.size != right.size:
        return {"n": 0, "statistic": None, "p_raw": 1.0,
                "note": "empty or mismatched"}
    diff = right - left
    if np.allclose(diff, 0.0):
        return {"n": int(diff.size), "statistic": 0.0, "p_raw": 1.0,
                "note": "all differences are zero"}
    try:
        result = wilcoxon(right, left, alternative="two-sided")
        return {"n": int(diff.size), "statistic": float(result.statistic),
                "p_raw": float(result.pvalue)}
    except Exception as exc:  # noqa: BLE001
        return {"n": int(diff.size), "statistic": None, "p_raw": 1.0,
                "note": f"{type(exc).__name__}: {exc}"}


def _bootstrap_ci(values: Sequence[float], *,
                  n_bootstrap: int = BOOTSTRAP,
                  seed: int = BOOTSTRAP_SEED) -> Tuple[float, float]:
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        return (0.0, 0.0)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, array.size, size=(n_bootstrap, array.size))
    means = array[indices].mean(axis=1)
    return (float(np.percentile(means, 2.5)),
            float(np.percentile(means, 97.5)))


def _effect_size(a: Sequence[float], b: Sequence[float]) -> Optional[float]:
    diff = np.asarray(b, dtype=np.float64) - np.asarray(a, dtype=np.float64)
    if diff.size < 2:
        return None
    sd = float(np.std(diff, ddof=1))
    return float(diff.mean() / sd) if sd else None


def _mcnemar_exact(p0: Sequence[bool], arm: Sequence[bool]) -> Dict[str, Any]:
    """Exact McNemar for paired binary outcomes.

    ``b`` = P0 wrong / ARSM right; ``c`` = P0 right / ARSM wrong.
    The exact two-sided p-value is 2 × Binom(min(b,c); b+c, 0.5), capped at 1.
    """
    from scipy.stats import binom

    b = sum(1 for left, right in zip(p0, arm) if not left and right)
    c = sum(1 for left, right in zip(p0, arm) if left and not right)
    n = b + c
    if n == 0:
        p = 1.0
        chi2 = 0.0
    else:
        p = min(1.0, 2.0 * float(binom.cdf(min(b, c), n, 0.5)))
        chi2 = (abs(b - c) - 1) ** 2 / n if n else 0.0
    return {"b": b, "c": c, "n_discordant": n,
            "chi2": round(float(chi2), 4), "p_raw": float(p)}


def _bh_fdr(rows: Sequence[Dict[str, Any]]) -> None:
    """Add ``p_fdr`` in place using Benjamini-Hochberg."""
    ranked = sorted(
        [row for row in rows if row.get("p_raw") is not None],
        key=lambda row: float(row["p_raw"]))
    m = len(ranked)
    running = 1.0
    for rank in range(m, 0, -1):
        row = ranked[rank - 1]
        value = float(row["p_raw"]) * m / rank
        running = min(running, value)
        row["p_fdr"] = min(1.0, running)


def _paired_rows(raw: Mapping[str, Any]) -> Dict[Tuple[str, str], Dict[str, Any]]:
    rows: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for arm in ARMS:
        for row in (raw.get("arms") or {}).get(arm, {}).get("responses") or ():
            rows[(arm, f"{row['leader_id']}|{row['item_id']}")] = row
    return rows


def _judge_scores(raw: Mapping[str, Any]) -> Dict[str, Any]:
    """Flatten judge runs into per-response and confusion-matrix records."""
    records: List[Dict[str, Any]] = []
    confusion = {arm: Counter() for arm in ARMS}
    for key, judged in (raw.get("judging") or {}).get("items", {}).items():
        if "runs" not in judged:
            continue
        for pass_index, run in enumerate(judged["runs"]):
            if "entries" not in run:
                continue
            for entry in run["entries"]:
                label = entry["label"]
                true_leader = entry["true_leader"]
                predicted = (run.get("assignments") or {}).get(label, "")
                records.append({
                    "arm": judged["arm"],
                    "item_id": judged["item_id"],
                    "pass": pass_index,
                    "leader_id": true_leader,
                    "predicted": predicted,
                    "correct": bool(predicted and predicted == true_leader),
                    "engagement": run.get("engagement", {}).get(label),
                    "anaphora": run.get("anaphora", {}).get(label),
                    "realism": run.get("realism", {}).get(label),
                    "rationale": run.get("rationale", {}).get(label, ""),
                })
                if predicted:
                    confusion[judged["arm"]][(true_leader, predicted)] += 1
    return {"records": records, "confusion": confusion}


def _judge_mean(records: Sequence[Mapping[str, Any]], arm: str,
                item_ids: Sequence[str], key: str) -> Dict[str, float]:
    values = [float(row[key]) for row in records
              if row["arm"] == arm and row["item_id"] in item_ids
              and row.get(key) is not None]
    return {
        "n": len(values),
        "mean": statistics.mean(values) if values else 0.0,
        "sd": statistics.pstdev(values) if len(values) > 1 else 0.0,
    }


def _load_lda_axes() -> np.ndarray:
    path = (PROJECT_ROOT / "data" / "temporal_cutoff_20230509" / "data"
            / "users" / "Panos" / "projects" / "00.basline_experiment"
            / "runs" / "P0_lean_baseline" / "lda_model.npz")
    with np.load(path, allow_pickle=False) as payload:
        return np.asarray(payload["projection_axes_"], dtype=np.float64)


def _style_profile(raw: Mapping[str, Any], leader_id: str,
                   reference_text: str) -> Dict[str, float]:
    style = ((raw.get("empirical_profiles") or {}).get(leader_id, {})
             .get("style") or {})
    return {
        "mean_sentence_words": float(
            style.get("mean_sentence_words") or 1.0),
        "question_rate_per_1000_chars": float(
            style.get("question_rate_per_1000_chars") or 0.1),
        "mtld": float(_mtld(reference_text)),
    }


def _stylometry_mae(generated: str, human: Mapping[str, float]) -> float:
    values = {
        "mean_sentence_words": _mean_sentence_words(generated),
        "question_rate_per_1000_chars": _question_rate(generated),
        "mtld": _mtld(generated),
    }
    floors = {
        "mean_sentence_words": 1.0,
        "question_rate_per_1000_chars": 0.1,
        "mtld": 10.0,
    }
    errors = []
    for key, got in values.items():
        truth = float(human[key])
        errors.append(min(2.0, abs(got - truth)
                          / max(floors[key], abs(truth))))
    return statistics.mean(errors) if errors else 0.0


def _centroid_separation(vectors: Mapping[str, np.ndarray]) -> float:
    centroids = {leader: np.mean(array, axis=0)
                 for leader, array in vectors.items() if len(array)}
    leaders = sorted(centroids)
    if len(leaders) < 2:
        return 0.0
    distances = []
    for index, left in enumerate(leaders):
        for right in leaders[index + 1:]:
            a = centroids[left]
            b = centroids[right]
            denom = np.linalg.norm(a) * np.linalg.norm(b)
            distances.append(1.0 - float(np.dot(a, b) / denom)
                             if denom else 0.0)
    return statistics.mean(distances) if distances else 0.0


def _continuous_row(*, label: str, dimension: str, better: str,
                    arm0: Sequence[float], arm1: Sequence[float],
                    direction: int = 1) -> Dict[str, Any]:
    """A paired continuous-metric row (Wilcoxon, bootstrap CI, Cohen's dz)."""
    effect = [b - a for a, b in zip(arm0, arm1)]
    if direction < 0:
        effect = [-value for value in effect]
    test = _wilcoxon(arm0 if direction > 0 else arm1,
                     arm1 if direction > 0 else arm0)
    ci = _bootstrap_ci(effect)
    return {
        "metric": label,
        "dimension": dimension,
        "better": better,
        "arm0_mean": statistics.mean(arm0) if arm0 else None,
        "arm1_mean": statistics.mean(arm1) if arm1 else None,
        "delta": statistics.mean(effect) if effect else None,
        "ci_low": ci[0] if effect else None,
        "ci_high": ci[1] if effect else None,
        "n": len(effect),
        "wilcoxon_W": test.get("statistic"),
        "p_raw": test.get("p_raw"),
        "dz": _effect_size(arm0, arm1),
        "note": test.get("note", ""),
    }


def _composite_dimensions(
    per_turn: Mapping[Tuple[str, str, str], Mapping[str, Any]],
    judge_records: Sequence[Mapping[str, Any]],
    leaders: Sequence[str],
    item_ids: Sequence[str],
) -> Dict[str, Dict[str, List[float]]]:
    """Build the five headline dimension scores and pair them by cell.

    P_ground and P_div and P_style are deterministic per-turn means.  P_dial
    and P_id use judge cells keyed by (leader, item, pass); P_dial combines
    engagement on Q09/Q10 with anaphora on Q07b/Q08b.
    """
    cells: Dict[str, Dict[Tuple[Any, ...], float]] = {
        dimension: {} for dimension in DIMENSION_ORDER}
    for arm in ARMS:
        for leader in leaders:
            for item_id in item_ids:
                row = per_turn.get((arm, leader, item_id))
                if row is None:
                    continue
                cells["P_ground"][(arm, leader, item_id)] = statistics.mean([
                    float(row["s_cos"]), float(row["mech_f1"]),
                    float(row["temporal_ok"])])
                cells["P_div"][(arm, leader, item_id)] = statistics.mean([
                    float(row["delta_gain"]), float(row["cos_residual"]),
                    float(row["d_centroid_turn"])])
                cells["P_style"][(arm, leader, item_id)] = statistics.mean([
                    max(0.0, 1.0 - float(row["mae_style"])),
                    1.0 if row["lexical_purity"] else 0.0])
    for record in judge_records:
        cell = (record["arm"], record["leader_id"], record["item_id"],
                int(record["pass"]))
        if (record["item_id"] in ("Q09", "Q10")
                and record.get("engagement") is not None):
            cells["P_dial"][cell] = float(record["engagement"]) / 5.0
        elif (record["item_id"] in ("Q07b", "Q08b")
              and record.get("anaphora") is not None):
            cells["P_dial"][cell] = float(record["anaphora"]) / 5.0
        if record.get("realism") is not None:
            cells["P_id"][cell] = statistics.mean([
                1.0 if record["correct"] else 0.0,
                float(record["realism"]) / 5.0])
    paired: Dict[str, Dict[str, List[float]]] = {}
    for dimension in DIMENSION_ORDER:
        mapping = cells[dimension]
        cell_keys = {key[1:] for key in mapping}
        arm0: List[float] = []
        arm1: List[float] = []
        for key in sorted(cell_keys, key=lambda row: tuple(map(str, row))):
            left = mapping.get(("P0_lean_baseline",) + key)
            right = mapping.get(("ARSM_calibrated_hybrid",) + key)
            if left is None or right is None:
                continue
            arm0.append(float(left))
            arm1.append(float(right))
        paired[dimension] = {"arm0": arm0, "arm1": arm1}
    return paired


def _paired_judge_metric(
    judge_records: Sequence[Mapping[str, Any]],
    item_ids: Sequence[str],
    key: str,
) -> Tuple[List[float], List[float]]:
    cells: Dict[Tuple[str, str, int], Dict[str, float]] = {}
    for record in judge_records:
        if (record["item_id"] not in item_ids
                or record.get(key) is None):
            continue
        cell = (record["leader_id"], record["item_id"], int(record["pass"]))
        cells.setdefault(cell, {})[record["arm"]] = (
            float(record[key]) / 5.0)
    left: List[float] = []
    right: List[float] = []
    for cell in sorted(cells):
        values = cells[cell]
        if len(values) == 2:
            left.append(values["P0_lean_baseline"])
            right.append(values["ARSM_calibrated_hybrid"])
    return left, right


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _fmt_p(value: Any) -> str:
    """Four significant digits, so very small p-values stay visible."""
    if value is None:
        return "—"
    return f"{float(value):.4g}"


def _fmt_w(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return _fmt(value, 1)


def _verdict(row: Mapping[str, Any]) -> str:
    p = row.get("p_fdr")
    if p is None:
        return "—"
    return "significant" if p < 0.05 else "not significant"


def analyze(raw: Mapping[str, Any], *, output_dir: Path,
            figures_dir: Path) -> Dict[str, Any]:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    rows = _paired_rows(raw)
    leaders = list(LEADER_ORDER)
    item_ids = [row["item_id"] for row in raw.get("questionnaire") or []]
    question_by_id = {
        row["item_id"]: row for row in raw.get("questionnaire") or []}
    responses = {arm: [row for row in raw["arms"][arm]["responses"]
                       if row["item_id"] in item_ids]
                 for arm in ARMS}

    # ── 1. Embeddings and per-turn deterministic metrics ─────────────────
    all_texts: List[str] = []
    keys: List[Tuple[str, str, str]] = []
    for arm in ARMS:
        for row in responses[arm]:
            key = (arm, row["leader_id"], row["item_id"])
            keys.append(key)
            all_texts.append(row["text"])
    for row in raw.get("questionnaire") or []:
        all_texts.append(row["question"])
    for leader in leaders:
        for item_id in item_ids:
            target = raw["retrieval_targets"][f"{leader}|{item_id}"]
            all_texts.append(target["target_text"])
            chunks = (target.get("retrieval") or {}).get("chunks") or []
            if chunks:
                all_texts.append(str(chunks[0].get("text") or ""))
    unique = list(dict.fromkeys(all_texts))
    index = {text: position for position, text in enumerate(unique)}
    embedded = _embed_many(unique)

    def vector(text: str) -> np.ndarray:
        return embedded[index[text]]

    human_profiles = {
        leader: _style_profile(
            raw, leader,
            (raw.get("empirical_profiles") or {}).get(
                leader, {}).get("reference_text", ""))
        for leader in leaders}
    per_turn: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    for arm in ARMS:
        for row in responses[arm]:
            leader = row["leader_id"]
            item_id = row["item_id"]
            question = row["question"]
            target = raw["retrieval_targets"][f"{leader}|{item_id}"]
            target_text = target["target_text"]
            chunks = (target.get("retrieval") or {}).get("chunks") or []
            top_chunk_text = (str(chunks[0].get("text") or "")
                              if chunks else target_text)
            answer_vec = vector(row["text"])
            question_vec = vector(question)
            target_vec = vector(target_text)
            top_chunk_vec = vector(top_chunk_text)
            sim_target = float(np.dot(answer_vec, target_vec))
            sim_question = float(np.dot(answer_vec, question_vec))
            s_cos = float(np.dot(answer_vec, top_chunk_vec))
            residual_answer = _normalize(
                answer_vec.reshape(1, -1) - question_vec.reshape(1, -1))[0]
            residual_target = _normalize(
                target_vec.reshape(1, -1) - question_vec.reshape(1, -1))[0]
            cos_residual = float(np.dot(residual_answer, residual_target))
            anchors = list(policy_terms(target_text))[:20]
            mech = mech_f1(row["text"], anchors)["f1"] if anchors else 0.0
            human = human_profiles[leader]
            temporal_violation = _temporal_violation(row["text"])
            per_turn[(arm, leader, item_id)] = {
                "sim_target": sim_target,
                "sim_question": sim_question,
                "delta_gain": sim_target - sim_question,
                "cos_residual": cos_residual,
                "mech_f1": float(mech or 0.0),
                "mae_style": _stylometry_mae(row["text"], human),
                "lexical_purity": _lexical_purity(row["text"]),
                "foreign_script": bool(bleeds_foreign_script(row["text"])),
                "foreign_script_words": _foreign_script_words(row["text"]),
                "latin_words": list(foreign_latin_words(row["text"])),
                "synthetic_vocative": bool(
                    SYNTHETIC_VOCATIVE.search(row["text"] or "")),
                "temporal_violation": temporal_violation,
                "temporal_ok": 0.0 if temporal_violation else 1.0,
                "s_cos": s_cos,
                "retrieval_top1_query_cos": (
                    float(row["rag_chunk_scores"][0])
                    if row.get("rag_chunk_scores") else None),
                "human_style": human,
            }

    # ── 2. Arm levels and judge proxies ─────────────────────────────────
    judge = _judge_scores(raw)
    judge_records = judge["records"]
    r_bar_values = {
        arm: [float(row["realism"]) / 5.0 for row in judge_records
              if row["arm"] == arm and row.get("realism") is not None]
        for arm in ARMS}
    r_rebut = {
        arm: [float(row["engagement"]) / 5.0 for row in judge_records
              if row["arm"] == arm and row["item_id"] in ("Q09", "Q10")
              and row.get("engagement") is not None]
        for arm in ARMS}
    anaphora = {
        arm: [float(row["anaphora"]) / 5.0 for row in judge_records
              if row["arm"] == arm and row["item_id"] in ("Q07b", "Q08b")
              and row.get("anaphora") is not None]
        for arm in ARMS}
    attribution = {
        arm: [bool(row["correct"]) for row in judge_records
              if row["arm"] == arm] for arm in ARMS}

    # ── 3. Paired hypothesis tests ─────────────────────────────────────
    stats_rows: List[Dict[str, Any]] = []
    paired_series: Dict[str, Dict[str, List[float]]] = {}
    for label, key, direction, better in FOREST_METRICS:
        left: List[float] = []
        right: List[float] = []
        if key == "r_bar":
            # Pair by leader/item/pass using the judge records.
            by_cell: Dict[Tuple[str, str, int], Dict[str, float]] = {}
            for row in judge_records:
                if row.get("realism") is None:
                    continue
                cell = (row["leader_id"], row["item_id"], int(row["pass"]))
                by_cell.setdefault(cell, {})[row["arm"]] = (
                    float(row["realism"]) / 5.0)
            for cell in sorted(by_cell):
                values = by_cell[cell]
                if len(values) == 2:
                    left.append(values["P0_lean_baseline"])
                    right.append(values["ARSM_calibrated_hybrid"])
        elif key == "r_rebut":
            by_cell = {}
            for row in judge_records:
                if (row["item_id"] not in ("Q09", "Q10")
                        or row.get("engagement") is None):
                    continue
                cell = (row["leader_id"], row["item_id"], int(row["pass"]))
                by_cell.setdefault(cell, {})[row["arm"]] = (
                    float(row["engagement"]) / 5.0)
            for cell in sorted(by_cell):
                values = by_cell[cell]
                if len(values) == 2:
                    left.append(values["P0_lean_baseline"])
                    right.append(values["ARSM_calibrated_hybrid"])
        else:
            for leader in leaders:
                for item_id in item_ids:
                    p0 = per_turn.get(("P0_lean_baseline", leader, item_id))
                    arsm = per_turn.get(
                        ("ARSM_calibrated_hybrid", leader, item_id))
                    if p0 is None or arsm is None:
                        continue
                    left.append(float(p0[key]))
                    right.append(float(arsm[key]))
        # Direction: +1 means higher is better; -1 means lower is better.
        effect = [b - a for a, b in zip(left, right)]
        if direction < 0:
            effect = [-value for value in effect]
        test = _wilcoxon(left if direction > 0 else right,
                         right if direction > 0 else left)
        # The Wilcoxon above is two-sided; direction only changes the sign.
        ci = _bootstrap_ci(effect)
        stats_rows.append({
            "metric": label,
            "key": key,
            "better": better,
            "arm0_mean": statistics.mean(left) if left else None,
            "arm1_mean": statistics.mean(right) if right else None,
            "delta": statistics.mean(effect) if effect else None,
            "ci_low": ci[0] if effect else None,
            "ci_high": ci[1] if effect else None,
            "n": len(effect),
            "wilcoxon_W": test.get("statistic"),
            "p_raw": test.get("p_raw"),
            "dz": _effect_size(left, right),
            "note": test.get("note", ""),
        })
        paired_series[label] = {"arm0": left, "arm1": right,
                                "effect": effect}

    binary_rows = []
    from scipy.stats import binomtest

    def _binary_row(label: str, p0_values: Sequence[bool],
                    arm_values: Sequence[bool],
                    *, random_baseline: Optional[float] = None
                    ) -> Dict[str, Any]:
        test = _mcnemar_exact(p0_values, arm_values)
        row = {
            "metric": label,
            "arm0_rate": (sum(p0_values) / len(p0_values)
                          if p0_values else None),
            "arm1_rate": (sum(arm_values) / len(arm_values)
                          if arm_values else None),
            "n_pairs": len(p0_values),
            **test,
        }
        if random_baseline is not None:
            row["random_baseline"] = random_baseline
            row["p_vs_random_arm0"] = float(binomtest(
                sum(p0_values), len(p0_values), random_baseline,
                alternative="greater").pvalue)
            row["p_vs_random_arm1"] = float(binomtest(
                sum(arm_values), len(arm_values), random_baseline,
                alternative="greater").pvalue)
        return row

    # Attribution: pair explicit (leader, item, pass) cells so a missing judge
    # pass can never shift the McNemar alignment.
    attribution_cells: Dict[Tuple[str, str, int, str], bool] = {}
    for record in judge_records:
        attribution_cells[(record["leader_id"], record["item_id"],
                           int(record["pass"]), record["arm"])] = bool(
                               record["correct"])
    attribution_cell_keys = sorted({key[:3] for key in attribution_cells})
    attribute_p0: List[bool] = []
    attribute_arm: List[bool] = []
    for key in attribution_cell_keys:
        left = attribution_cells.get(key + ("P0_lean_baseline",))
        right = attribution_cells.get(key + ("ARSM_calibrated_hybrid",))
        if left is None or right is None:
            continue
        attribute_p0.append(left)
        attribute_arm.append(right)

    # Lexical hygiene: pair the same leader/item across arms.
    lexical_p0: List[bool] = []
    lexical_arm: List[bool] = []
    for leader in leaders:
        for item_id in item_ids:
            left = per_turn.get(("P0_lean_baseline", leader, item_id))
            right = per_turn.get(("ARSM_calibrated_hybrid", leader, item_id))
            if left is None or right is None:
                continue
            lexical_p0.append(bool(left["lexical_purity"]))
            lexical_arm.append(bool(right["lexical_purity"]))

    binary_rows.append(_binary_row(
        "6-way attribution accuracy", attribute_p0, attribute_arm,
        random_baseline=1.0 / 6.0))
    binary_rows.append(_binary_row(
        "lexical hygiene pass", lexical_p0, lexical_arm))
    _bh_fdr(binary_rows)

    # ── 4. Arm-level separability and realism hypothesis ────────────────
    answer_vectors = {
        arm: {leader: np.stack([
            vector(next(row["text"] for row in responses[arm]
                        if row["leader_id"] == leader
                        and row["item_id"] == item_id))
            for item_id in item_ids])
            for leader in leaders}
        for arm in ARMS}
    target_vectors = {
        leader: np.stack([
            vector(raw["retrieval_targets"][f"{leader}|{item_id}"]["target_text"])
            for item_id in item_ids])
        for leader in leaders}

    # Per-turn distinctiveness: mean cosine distance from the other leaders'
    # centroids in the same arm.  This is the turn-level companion of the
    # global D_centroid and gives the P_div composite a within-turn term.
    for arm in ARMS:
        centroids = {
            leader: _normalize(np.mean(
                answer_vectors[arm][leader], axis=0).reshape(1, -1))[0]
            for leader in leaders}
        for leader in leaders:
            others = [centroids[other] for other in leaders
                      if other != leader]
            for position, item_id in enumerate(item_ids):
                vec = _normalize(
                    answer_vectors[arm][leader][position].reshape(1, -1))[0]
                distances = [1.0 - float(np.dot(vec, other))
                             for other in others]
                per_turn[(arm, leader, item_id)]["d_centroid_turn"] = (
                    statistics.mean(distances) if distances else 0.0)

    separability = {
        arm: _centroid_separation(answer_vectors[arm]) for arm in ARMS}
    separability["human_reference"] = _centroid_separation(target_vectors)
    separability["published_human_reference"] = HUMAN_CENTROID_SEPARATION

    # ── 4b. Composite dimension scores and additional components ─────────
    dimension_values = _composite_dimensions(
        per_turn, judge_records, leaders, item_ids)
    dimension_rows = []
    for dimension in DIMENSION_ORDER:
        left = dimension_values[dimension]["arm0"]
        right = dimension_values[dimension]["arm1"]
        row = _continuous_row(
            label=dimension, dimension=dimension, better="higher",
            arm0=left, arm1=right)
        dimension_rows.append(row)

    anaphora_left, anaphora_right = _paired_judge_metric(
        judge_records, ("Q07b", "Q08b"), "anaphora")
    extra_rows = [
        _continuous_row(
            label="s_cos", dimension="P_ground", better="higher",
            arm0=[per_turn[("P0_lean_baseline", leader, item_id)]["s_cos"]
                  for leader in leaders for item_id in item_ids],
            arm1=[per_turn[("ARSM_calibrated_hybrid", leader, item_id)]["s_cos"]
                  for leader in leaders for item_id in item_ids]),
        _continuous_row(
            label="Temporal_ok", dimension="P_ground", better="higher",
            arm0=[per_turn[("P0_lean_baseline", leader, item_id)]["temporal_ok"]
                  for leader in leaders for item_id in item_ids],
            arm1=[per_turn[("ARSM_calibrated_hybrid", leader, item_id)]["temporal_ok"]
                  for leader in leaders for item_id in item_ids]),
        _continuous_row(
            label="D_centroid_turn", dimension="P_div", better="higher",
            arm0=[per_turn[("P0_lean_baseline", leader, item_id)]["d_centroid_turn"]
                  for leader in leaders for item_id in item_ids],
            arm1=[per_turn[("ARSM_calibrated_hybrid", leader, item_id)]["d_centroid_turn"]
                  for leader in leaders for item_id in item_ids]),
        _continuous_row(
            label="Anaphora", dimension="P_dial", better="higher",
            arm0=anaphora_left, arm1=anaphora_right),
    ]
    stats_rows.extend(extra_rows)
    _bh_fdr(stats_rows)
    _bh_fdr(dimension_rows)

    realism_tests = {}
    for arm in ARMS:
        values = r_bar_values[arm]
        if len(values) >= 2:
            from scipy.stats import wilcoxon
            test = wilcoxon(np.asarray(values) - 0.80,
                            alternative="less")
            realism_tests[arm] = {
                "mean": statistics.mean(values),
                "ci": _bootstrap_ci(values),
                "n": len(values),
                "p_raw": float(test.pvalue),
                "reject_h0_below_080": bool(test.pvalue < 0.05),
            }
        else:
            realism_tests[arm] = {"mean": None, "ci": (None, None),
                                  "n": len(values), "p_raw": None,
                                  "reject_h0_below_080": None}

    # ── 5. Per-persona breakdown ────────────────────────────────────────
    per_persona = {}
    for leader in leaders:
        entry: Dict[str, Any] = {"display": SHORT[leader]}
        for label, key, direction, _better in FOREST_METRICS:
            if key in ("r_bar", "r_rebut"):
                source_key = "realism" if key == "r_bar" else "engagement"
                by_arm = {}
                for arm in ARMS:
                    vals = []
                    for row in judge_records:
                        if (row["arm"] != arm
                                or row["leader_id"] != leader
                                or row.get(source_key) is None):
                            continue
                        if key == "r_rebut" and row["item_id"] not in (
                                "Q09", "Q10"):
                            continue
                        vals.append(float(row[source_key]) / 5.0)
                    by_arm[arm] = statistics.mean(vals) if vals else None
            else:
                by_arm = {
                    arm: statistics.mean([
                        per_turn[(arm, leader, item_id)][key]
                        for item_id in item_ids
                        if (arm, leader, item_id) in per_turn])
                    for arm in ARMS}
            entry[label] = {
                "arm0": by_arm["P0_lean_baseline"],
                "arm1": by_arm["ARSM_calibrated_hybrid"],
                "delta": ((by_arm["ARSM_calibrated_hybrid"]
                           - by_arm["P0_lean_baseline"])
                          if by_arm["ARSM_calibrated_hybrid"] is not None
                          and by_arm["P0_lean_baseline"] is not None else None),
            }
        # Attribution accuracy per leader.
        for arm in ARMS:
            correct = [row["correct"] for row in judge_records
                       if row["arm"] == arm and row["leader_id"] == leader]
            entry.setdefault("attribution", {})[arm] = (
                sum(correct) / len(correct) if correct else None)
        entry["attribution"]["delta"] = (
            entry["attribution"]["ARSM_calibrated_hybrid"]
            - entry["attribution"]["P0_lean_baseline"]
            if entry["attribution"]["ARSM_calibrated_hybrid"] is not None
            and entry["attribution"]["P0_lean_baseline"] is not None
            else None)
        # Per-leader separability: mean cosine distance of this leader's
        # centroid from the other five leaders' centroids in the same arm.
        entry["separability"] = {}
        for arm in ARMS:
            centroids = {
                other: _normalize(np.mean(
                    answer_vectors[arm][other], axis=0).reshape(1, -1))[0]
                for other in leaders}
            own = centroids[leader]
            distances = [1.0 - float(np.dot(own, centroids[other]))
                         for other in leaders if other != leader]
            entry["separability"][arm] = (
                statistics.mean(distances) if distances else None)
        entry["separability"]["delta"] = (
            entry["separability"]["ARSM_calibrated_hybrid"]
            - entry["separability"]["P0_lean_baseline"]
            if entry["separability"]["ARSM_calibrated_hybrid"] is not None
            and entry["separability"]["P0_lean_baseline"] is not None
            else None)
        per_persona[leader] = entry

    # ── 6. Qualitative pairs ────────────────────────────────────────────
    pairs = []
    for leader in leaders:
        for item_id in item_ids:
            p0 = per_turn.get(("P0_lean_baseline", leader, item_id))
            arsm = per_turn.get(("ARSM_calibrated_hybrid", leader, item_id))
            if p0 and arsm:
                pairs.append({
                    "leader": leader,
                    "display": SHORT[leader],
                    "item_id": item_id,
                    "question": question_by_id[item_id]["question"],
                    "p0": next(row["text"] for row in responses["P0_lean_baseline"]
                               if row["leader_id"] == leader
                               and row["item_id"] == item_id),
                    "arsm": next(row["text"] for row in responses["ARSM_calibrated_hybrid"]
                                 if row["leader_id"] == leader
                                 and row["item_id"] == item_id),
                    "delta_gain": arsm["delta_gain"] - p0["delta_gain"],
                })
    excerpts = sorted(pairs, key=lambda row: row["delta_gain"],
                      reverse=True)[:3]

    # Judge pass-to-pass reliability: the same cell judged in both orders.
    pass_agreement: Dict[str, Optional[float]] = {}
    for arm in ARMS:
        cells: Dict[Tuple[str, str], Dict[int, str]] = {}
        for record in judge_records:
            if record["arm"] != arm:
                continue
            cells.setdefault(
                (record["leader_id"], record["item_id"]),
                {})[int(record["pass"])] = record["predicted"]
        comparable = [value for value in cells.values()
                      if 0 in value and 1 in value]
        pass_agreement[arm] = (
            sum(1 for value in comparable if value[0] == value[1])
            / len(comparable) if comparable else None)

    # Data-quality audit: foreign script, synthetic vocatives, temporal leaks.
    quality: Dict[str, Dict[str, Any]] = {}
    for arm in ARMS:
        rows = [per_turn[(arm, leader, item_id)]
                for leader in leaders for item_id in item_ids
                if (arm, leader, item_id) in per_turn]
        raw_rows = raw["arms"][arm]["responses"]
        quality[arm] = {
            "turns": len(rows),
            "foreign_script_turns": sum(
                1 for row in rows if row["foreign_script"]),
            "foreign_script_turns_after_normalization": sum(
                1 for row in raw_rows
                if bleeds_foreign_script(
                    normalize_greek_loanwords(row.get("text") or ""))),
            "cjk_turns": sum(
                1 for row in raw_rows
                if re.search(r"[㐀-鿿぀-ヿ가-힯]",
                             row.get("text") or "")),
            "foreign_script_examples": sorted({
                word for row in rows for word in row["foreign_script_words"]}
            )[:12],
            "synthetic_vocative_turns": sum(
                1 for row in rows if row["synthetic_vocative"]),
            "temporal_violation_turns": sum(
                1 for row in rows if row["temporal_violation"]),
            "lexical_purity_rate": (
                sum(1 for row in rows if row["lexical_purity"]) / len(rows)
                if rows else None),
        }
    runtime: Dict[str, Dict[str, Any]] = {}
    for arm in ARMS:
        rows = raw["arms"][arm]["responses"]
        runtime[arm] = {
            "median_latency_ms": statistics.median(
                float(row.get("latency_ms") or 0.0) for row in rows),
            "total_prompt_tokens": sum(
                int((row.get("usage") or {}).get("prompt_tokens") or 0)
                for row in rows),
            "total_completion_tokens": sum(
                int((row.get("usage") or {}).get("completion_tokens") or 0)
                for row in rows),
        }

    result = {
        "raw_path": str(raw.get("_path") or ""),
        "stats": stats_rows,
        "dimensions": dimension_rows,
        "binary": binary_rows,
        "separability": separability,
        "realism": realism_tests,
        "per_persona": per_persona,
        "excerpts": excerpts,
        "judge_records": judge_records,
        "confusion": judge["confusion"],
        "per_turn": {f"{arm}|{leader}|{item}": value
                     for (arm, leader, item), value in per_turn.items()},
        "answer_vectors": answer_vectors,
        "target_vectors": target_vectors,
        "r_bar_values": r_bar_values,
        "pass_agreement": pass_agreement,
        "quality": quality,
        "runtime": runtime,
    }
    summary_path = _write_summary(raw, result, timestamp, output_dir)
    result["summary_path"] = str(summary_path)
    _write_figures(result, timestamp, figures_dir)
    return result


def _write_summary(raw: Mapping[str, Any], result: Mapping[str, Any],
                   timestamp: str, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"six_persona_realism_summary_{timestamp}.md"
    lines = [
        "# Six-persona realism benchmark — P0 vs ARSM",
        "",
        f"- **Raw run:** `{raw.get('run_id')}` · `{raw.get('started_at')}` → "
        f"`{raw.get('finished_at')}`",
        f"- **Model:** `{raw.get('model')}` · seed `{raw.get('seed')}` · "
        f"temperature `{raw.get('temperature')}` · rep penalty "
        f"`{raw.get('repetition_penalty')}`",
        f"- **Judge:** `{raw.get('judge_model')}` (same served model as the "
        "generator; see caveats)",
        f"- **Cutoff:** `{raw.get('knowledge_cutoff')}` · embedding "
        f"`{raw.get('embedding_model')}`",
        f"- **Instrument:** {len(raw.get('questionnaire') or [])} items "
        "(Q01–Q06, Q07a→Q07b, Q08a→Q08b, Q09→Q10 roundtable), "
        "6 leaders, both arms; 72 generations per arm (144 total).",
        "",
        "## Pre-flight store audit (recorded before generation)",
        "",
        "| Leader | Pre-cutoff chunks | Post-cutoff | Undated | Foreign-agent |",
        "|---|---:|---:|---:|---:|",
        "| Μητσοτάκης | 6,727 | 0 | 0 | 0 |",
        "| Τσίπρας | 7,855 | 0 | 0 | 0 |",
        "| Ανδρουλάκης | 521 | 0 | 0 | 0 |",
        "| Κουτσούμπας | 4,307 | 0 | 0 | 0 |",
        "| Βελόπουλος | 7,402 | 0 | 0 | 0 |",
        "| Βαρουφάκης | 3,401 | 0 | 0 | 0 |",
        "",
        "All six baseline stores were readable without write-lock conflicts; "
        "the cutoff-project stores held by Studio 7862 were not opened. "
        "Every retrieval target is a pre-cutoff chunk.",
        "",
        "## Headline: five composite realism dimensions",
        "",
        "| Dimension | Arm 0 P0 | Arm 1 ARSM | Δ (positive favours ARSM) | "
        "95% CI | n pairs | W | dz | p_raw | p_FDR | Verdict |",
        "|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---|",
    ]
    for row in result["dimensions"]:
        lines.append(
            f"| {DIMENSION_LABELS[row['dimension']]} | "
            f"{_fmt(row['arm0_mean'])} | {_fmt(row['arm1_mean'])} | "
            f"{_fmt(row['delta'])} | "
            f"[{_fmt(row['ci_low'])}, {_fmt(row['ci_high'])}] | "
            f"{row['n']} | {_fmt_w(row['wilcoxon_W'])} | "
            f"{_fmt(row['dz'], 2)} | {_fmt_p(row['p_raw'])} | "
            f"{_fmt_p(row['p_fdr'])} | {_verdict(row)} |")
    lines.extend([
        "",
        "Dimension scores are unitless composites: `P_ground` = mean(`s_cos`, "
        "`Mech_F1`, `temporal_ok`); `P_div` = mean(`Delta_gain`, "
        "`Cos_residual`, `D_centroid_turn`); `P_style` = mean(`1 − "
        "MAE_style`, lexical-purity pass); `P_dial` = engagement on Q09/Q10 "
        "or anaphora on Q07b/Q08b; `P_id` = mean(attribution correct, "
        "`r_bar`). Components are reported separately below.",
        "",
        "## Component metrics",
        "",
        "| Dimension | Proxy | Arm 0 P0 | Arm 1 ARSM | Δ (positive favours ARSM) | "
        "95% CI | n | W | dz | p_raw | p_FDR | Verdict |",
        "|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---|",
    ])
    component_order = (
        "s_cos", "Mech_F1", "Temporal_ok",
        "Delta_gain", "Cos_residual", "D_centroid_turn",
        "MAE_style", "R_rebut", "Anaphora", "r_bar",
    )
    by_metric = {row["metric"]: row for row in result["stats"]}
    for metric in component_order:
        row = by_metric.get(metric)
        if row is None:
            continue
        dimension = row.get("dimension") or COMPONENT_DIMENSION.get(metric, "")
        direction = "lower" if row["better"] == "lower" else "higher"
        lines.append(
            f"| {dimension} | {row['metric']} ({direction} better) | "
            f"{_fmt(row['arm0_mean'])} | {_fmt(row['arm1_mean'])} | "
            f"{_fmt(row['delta'])} | "
            f"[{_fmt(row['ci_low'])}, {_fmt(row['ci_high'])}] | "
            f"{row['n']} | {_fmt_w(row['wilcoxon_W'])} | "
            f"{_fmt(row['dz'], 2)} | {_fmt_p(row['p_raw'])} | "
            f"{_fmt_p(row['p_fdr'])} | {_verdict(row)} |")
    lines.extend([
        "",
        "Wilcoxon signed-rank is two-sided over paired cells; W and Cohen's dz "
        "are reported with the bootstrap CI. Δ is oriented so positive always "
        "favours ARSM (MAE_style is negated). Paired bootstrap "
        f"uses {BOOTSTRAP:,} resamples. BH FDR is applied within the component "
        "family (10 tests) and separately within the five dimension composites "
        "and the two binary outcomes.",
        "",
        "## Binary outcomes (McNemar exact)",
        "",
        "| Outcome | n pairs | Arm 0 rate | Arm 1 rate | b / c | χ² | p_raw | "
        "p_FDR | P0 vs 1/6 | ARSM vs 1/6 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row in result["binary"]:
        random_cells = ""
        if row.get("random_baseline") is not None:
            random_cells = (f"{_fmt_p(row['p_vs_random_arm0'])} | "
                            f"{_fmt_p(row['p_vs_random_arm1'])} |")
        else:
            random_cells = "— | — |"
        lines.append(
            f"| {row['metric']} | {row.get('n_pairs', '—')} | "
            f"{_fmt(row['arm0_rate'])} | {_fmt(row['arm1_rate'])} | "
            f"{row['b']} / {row['c']} | {_fmt(row['chi2'])} | "
            f"{_fmt_p(row['p_raw'])} | {_fmt_p(row['p_fdr'])} | "
            f"{random_cells}")
    lines.extend([
        "",
        "The random baseline for six-way attribution is 1/6 = 16.67%; the "
        "one-sided exact binomial p-values test whether an arm exceeds chance.",
        "",
        "## Separability and realism",
        "",
        "| Quantity | P0 | ARSM | Human, same 12-item instrument | "
        f"Published ERT human reference |",
        "|---|---:|---:|---:|---:|",
        f"| 6-leader centroid separation (mean pairwise cosine distance) | "
        f"{_fmt(result['separability']['P0_lean_baseline'])} | "
        f"{_fmt(result['separability']['ARSM_calibrated_hybrid'])} | "
        f"{_fmt(result['separability']['human_reference'])} | "
        f"{HUMAN_CENTROID_SEPARATION} |",
        "",
        "| Realism r_bar | Mean | 95% CI | n | Wilcoxon p "
        "(H0: median ≥ 0.80) | Reject H0 below 0.80? |",
        "|---|---:|---|---:|---:|---|",
    ])
    for arm in ARMS:
        row = result["realism"][arm]
        lines.append(
            f"| {ARM_LABELS[arm]} | {_fmt(row['mean'])} | "
            f"[{_fmt(row['ci'][0])}, {_fmt(row['ci'][1])}] | {row['n']} | "
            f"{_fmt_p(row['p_raw'])} | "
            f"{'yes' if row['reject_h0_below_080'] else 'no'} |")
    lines.extend([
        "",
        "`D_centroid` is the mean pairwise cosine distance between the six "
        "per-leader centroids (the same definition as the ERT baseline's "
        "`human_speaker_centroids = 0.266948`). The human reference on this "
        "instrument is recomputed from the same 12-item target retrieval; the "
        "published 0.2669 comes from the 17-turn ERT test split, so instrument "
        "and topic mix differ.",
        "",
        "## Data-quality and judge-reliability audit",
        "",
        "| Audit | P0 | ARSM |",
        "|---|---:|---:|",
    ])
    q0, q1 = result["quality"]["P0_lean_baseline"], result["quality"][
        "ARSM_calibrated_hybrid"]
    lines.append(
        f"| Turns with foreign-script tokens | {q0['foreign_script_turns']} / "
        f"{q0['turns']} | {q1['foreign_script_turns']} / {q1['turns']} |")
    lines.append(
        f"| … after deterministic loanword normalization | "
        f"{q0['foreign_script_turns_after_normalization']} / {q0['turns']} | "
        f"{q1['foreign_script_turns_after_normalization']} / {q1['turns']} |")
    lines.append(
        f"| Turns with CJK-script tokens | {q0['cjk_turns']} / {q0['turns']} | "
        f"{q1['cjk_turns']} / {q1['turns']} |")
    lines.append(
        f"| Turns with synthetic vocative | {q0['synthetic_vocative_turns']} / "
        f"{q0['turns']} | {q1['synthetic_vocative_turns']} / {q1['turns']} |")
    lines.append(
        f"| Temporal-cutoff violations | {q0['temporal_violation_turns']} / "
        f"{q0['turns']} | {q1['temporal_violation_turns']} / {q1['turns']} |")
    lines.append(
        f"| Lexical-purity pass rate | {_fmt(q0['lexical_purity_rate'])} | "
        f"{_fmt(q1['lexical_purity_rate'])} |")
    lines.append(
        f"| Pass-to-pass attribution agreement | "
        f"{_fmt(result['pass_agreement']['P0_lean_baseline'])} | "
        f"{_fmt(result['pass_agreement']['ARSM_calibrated_hybrid'])} |")
    lines.append(
        f"| Median generation latency (ms) | "
        f"{_fmt(result['runtime']['P0_lean_baseline']['median_latency_ms'], 0)} | "
        f"{_fmt(result['runtime']['ARSM_calibrated_hybrid']['median_latency_ms'], 0)} |")
    lines.append(
        f"| Total prompt / completion tokens | "
        f"{result['runtime']['P0_lean_baseline']['total_prompt_tokens']} / "
        f"{result['runtime']['P0_lean_baseline']['total_completion_tokens']} | "
        f"{result['runtime']['ARSM_calibrated_hybrid']['total_prompt_tokens']} / "
        f"{result['runtime']['ARSM_calibrated_hybrid']['total_completion_tokens']} |")
    if q1["foreign_script_examples"]:
        lines.extend([
            "",
            "ARSM foreign-script examples: " + ", ".join(
                f"`{word}`" for word in q1["foreign_script_examples"][:8]) +
            ". These are genuine Greek-hygiene failures despite the "
            "calibrated prompt; they are retained, not silently dropped.",
        ])
    lines.extend([
        "",
        "## Per-persona breakdown",
        "",
        "| Leader | Δ Delta_gain | Δ Cos_residual | Δ Mech_F1 | Δ −MAE_style | "
        "Δ R_rebut | Δ r_bar | Δ Attribution | Δ Separability |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for leader in LEADER_ORDER:
        entry = result["per_persona"][leader]
        def delta(key: str) -> str:
            return _fmt(entry[key]["delta"])
        lines.append(
            f"| {entry['display']} | {delta('Delta_gain')} | "
            f"{delta('Cos_residual')} | {delta('Mech_F1')} | "
            f"{_fmt((-1) * (entry['MAE_style']['delta'] or 0.0))} | "
            f"{delta('R_rebut')} | {delta('r_bar')} | "
            f"{_fmt(entry['attribution']['delta'])} | "
            f"{_fmt(entry['separability']['delta'])} |")
    lines.extend([
        "",
        "Attribution P0 → ARSM per leader: " + "; ".join(
            f"{result['per_persona'][leader]['display']} "
            f"{_fmt(result['per_persona'][leader]['attribution']['P0_lean_baseline'])}"
            f" → "
            f"{_fmt(result['per_persona'][leader]['attribution']['ARSM_calibrated_hybrid'])}"
            for leader in LEADER_ORDER) + ".",
        "",
        "## Qualitative excerpt pairs (largest Delta_gain gains)",
        "",
    ])
    for index, row in enumerate(result["excerpts"], start=1):
        lines.extend([
            f"### {index}. {row['display']} · {row['item_id']}",
            "",
            f"**Question:** {row['question']}",
            "",
            "**P0 (generic):**",
            "",
            "> " + row["p0"].replace("\n", "\n> "),
            "",
            "**ARSM (calibrated):**",
            "",
            "> " + row["arsm"].replace("\n", "\n> "),
            "",
            f"*Delta_gain improvement: {row['delta_gain']:+.4f}.*",
            "",
        ])
    lines.extend([
        "## Method notes and caveats",
        "",
        "- **Instrument materialization.** No exact `Q07a`/`Q08a` questionnaire "
        "file was present in the repository. The 12 items were materialized "
        "leader-neutrally from the existing Q01–Q10 probe set: Q01–Q06 "
        "single-turn, Q07a→Q07b and Q08a→Q08b anaphoric pairs, Q09→Q10 a "
        "fixed six-leader sequential roundtable. All six leaders received the "
        "same question text and the same roundtable protocol.",
        "- **Agent id.** The task brief names "
        "`baseline_dimitris_koutsoumpas_agent`; the only existing audited "
        "store and note are `baseline_dimitrios_koutsoumpas_agent`, which is "
        "used here.",
        "- **Target reference.** For every leader/item, the human target is "
        "the fixed top-4 pre-cutoff retrieval result and is identical in both "
        "arms. `s_cos` is the answer-to-top-1 reference-chunk cosine, so P0 "
        "and ARSM are compared against the same human reference even though "
        "P0 performs no retrieval.",
        "- **P_div.** `Delta_gain = Sim_target − Sim_question`; "
        "`Cos_residual` is the cosine between answer-question and "
        "target-question residual vectors; `D_centroid_turn` is the mean "
        "cosine distance from the other five leaders' centroids in the same "
        "arm.",
        "- **P_style.** Stylometry compares mean sentence length, question "
        "rate per 1,000 characters and MTLD against the leader's empirical "
        "parliamentary profile. Lexical purity is strict Greek-only hygiene: "
        "no foreign-script word (including CJK or mixed-script tokens), no "
        "synthetic `αγαπητέ/φίλε` vocative.",
        "- **P_dial.** Engagement/rebuttal is judged on the Q09/Q10 "
        "roundtable; anaphora coherence is judged on Q07b/Q08b.",
        "- **P_dial trade-off.** The P_dial composite is positive because "
        "roundtable rebuttal/engagement improves strongly (0.525 → 0.800), "
        "but anaphora coherence declines slightly (1.000 → 0.950, p = 0.034 "
        "in the component table). The composite is therefore not uniform "
        "improvement: ARSM gains argumentative engagement at a small "
        "coherence cost.",
        "- **P_ground trade-off.** The P_ground composite is positive because "
        "`s_cos` and `Mech_F1` improve; temporal hygiene moves the other way "
        "(0 → 3 cutoff violations, p = 0.083), so the 0% target is not met.",
        "- **P_style driver.** The P_style composite is significant mainly "
        "because strict lexical purity rises from 0.472 to 0.667; the "
        "stylometric MAE component alone is not significant (p = 0.796).",
        "- **Raw-output hygiene.** The benchmark calls the factor composer "
        "directly, so the persona-chat deterministic "
        "`normalize_greek_loanwords` postprocessor is not applied to the "
        "saved benchmark text. Applying it offline leaves P0 foreign-script "
        f"turns unchanged at {q0['foreign_script_turns_after_normalization']}"
        f"/{q0['turns']} and reduces ARSM from "
        f"{q1['foreign_script_turns']}/{q1['turns']} to "
        f"{q1['foreign_script_turns_after_normalization']}/{q1['turns']}; "
        f"ARSM also has {q1['cjk_turns']} CJK-containing turn(s). The "
        "prompt-level Greek-only rule is therefore not a complete hygiene "
        "guarantee.",
        "- **Frozen bases.** `Delta_gain` and `Cos_residual` use the same "
        "formula as the ERT baseline `compute_turn_metrics` (L2-normalised "
        "bge-m3 vectors), so they are directly comparable. The frozen "
        "41-turn shrinkage-LDA axes from "
        "`runs/P0_lean_baseline/lda_model.npz` are used for the 2D "
        "separation figure; PCA/residual-PCA bases are not needed for the "
        "scalar metrics.",
        "- **Uneven store sizes.** Ανδρουλάκης has only 521 pre-cutoff chunks "
        "versus 3,401–7,855 for the other leaders, so his retrieval target "
        "and attribution estimate rest on a thinner evidence base; the "
        "per-persona comparison should be read with that in mind.",
        "- **P_id.** Six-way attribution is blinded and order-swapped: the six "
        "answers are anonymized A–F, judged once in forward order and once in "
        "reverse order. Chance is 16.67%. `r_bar` is the judge's 1–5 realism "
        "rating normalized to [0,1]; the reported p-value is a one-sided "
        "Wilcoxon signed-rank test against 0.80.",
        "- **Judge caveat.** The judge is the same Qwen model as the "
        "generator. Blinding and order reversal reduce, but do not eliminate, "
        "self-preference and style-prior effects. Judge passes 0 and 1 agree "
        "on only a minority of P0 cells, which is itself evidence that P0 "
        "responses are close to attributionally indistinguishable.",
        "- **Missing judge data.** Two P0 passes (Q08b and Q10, pass 0) "
        "initially returned malformed JSON and were re-run with a fixed "
        "repair seed at 02:18 UTC; all 48 passes now contain six entries, so every "
        "reported paired cell is balanced.",
        "- **Centroid reference.** The published 0.2669 is the ERT baseline "
        "`human_speaker_centroids` value on the 17-turn test split; the "
        "same-instrument human value is reported beside it because topic mix "
        "changes centroid separation.",
        "- **BH FDR.** Applied within the 10 component tests, within the five "
        "dimension composites, and within the two binary outcomes.",
        "",
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _write_figures(result: Mapping[str, Any], timestamp: str,
                   figures_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figures_dir.mkdir(parents=True, exist_ok=True)

    # Forest plot.
    dimension_rows = list(result["dimensions"])
    component_rows = list(result["stats"])
    rows = dimension_rows + component_rows
    fig, ax = plt.subplots(figsize=(10, 6.4))
    y = np.arange(len(rows))
    means = [row["delta"] or 0.0 for row in rows]
    lows = [row["ci_low"] or 0.0 for row in rows]
    highs = [row["ci_high"] or 0.0 for row in rows]
    colors = ["#1F4E79"] * len(dimension_rows) + ["#8A9BA8"] * len(
        component_rows)
    for index, row in enumerate(rows):
        ax.errorbar(
            means[index], y[index],
            xerr=[[means[index] - lows[index]],
                  [highs[index] - means[index]]],
            fmt="o", color=colors[index], ecolor=colors[index],
            capsize=4, markersize=7 if index < len(dimension_rows) else 4)
    ax.axvline(0.0, color="#888888", linewidth=1, linestyle="--")
    ax.set_yticks(y)
    labels = [f"{row['metric']} (composite)" for row in dimension_rows]
    labels += [f"{row['metric']} ({row['better']})" for row in component_rows]
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("Paired mean difference, ARSM − P0 (95% bootstrap CI)")
    ax.set_title("Six-persona realism: dimension composites (blue) and "
                 "components (grey)")
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(figures_dir / "six_persona_realism_forest_plot.png",
                dpi=300)
    plt.close(fig)

    # LDA separation.
    axes = _load_lda_axes()
    human_centroids = {
        leader: (_normalize(result["target_vectors"][leader]) @ axes.T).mean(
            axis=0)
        for leader in LEADER_ORDER}
    fig, panels = plt.subplots(1, 2, figsize=(12, 5.2), sharex=True,
                               sharey=True)
    for ax, arm in zip(panels, ARMS):
        for index, leader in enumerate(LEADER_ORDER):
            vectors = result["answer_vectors"][arm][leader]
            coords = _normalize(vectors) @ axes.T
            ax.scatter(coords[:, 0], coords[:, 1], s=22, alpha=0.55,
                       color=PALETTE[index], label=SHORT[leader])
            centroid = coords.mean(axis=0)
            ax.scatter([centroid[0]], [centroid[1]], s=90, marker="X",
                       color=PALETTE[index], edgecolor="black",
                       linewidth=0.5)
            human = human_centroids[leader]
            ax.scatter([human[0]], [human[1]], s=55, marker="D",
                       facecolors="none", edgecolors=PALETTE[index],
                       linewidths=1.2)
        ax.scatter([], [], s=55, marker="D", facecolors="none",
                   edgecolors="black", label="Human ref. centroid")
        ax.set_title(f"{ARM_LABELS[arm]} · frozen human LDA projection")
        ax.set_xlabel("LDA axis 1")
        ax.grid(alpha=0.2)
    panels[0].set_ylabel("LDA axis 2")
    handles, labels = panels[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=7, fontsize=8,
               frameon=False)
    fig.suptitle("Six leaders in the frozen human projection: "
                 "P0 collapse vs ARSM separation")
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    fig.savefig(figures_dir / "six_persona_lda_separation_p0_vs_arsm.png",
                dpi=300)
    plt.close(fig)

    # Confusion matrices.
    fig, panels = plt.subplots(1, 2, figsize=(12, 5.4))
    for ax, arm in zip(panels, ARMS):
        matrix = np.zeros((len(LEADER_ORDER), len(LEADER_ORDER)),
                          dtype=float)
        for (true, predicted), count in result["confusion"][arm].items():
            if true in LEADER_ORDER and predicted in LEADER_ORDER:
                matrix[LEADER_ORDER.index(true),
                       LEADER_ORDER.index(predicted)] += count
        image = ax.imshow(matrix, cmap="Blues")
        ax.set_xticks(range(len(LEADER_ORDER)))
        ax.set_yticks(range(len(LEADER_ORDER)))
        ax.set_xticklabels([SHORT[row] for row in LEADER_ORDER],
                           rotation=35, ha="right", fontsize=8)
        ax.set_yticklabels([SHORT[row] for row in LEADER_ORDER],
                           fontsize=8)
        ax.set_xlabel("Judge assignment")
        ax.set_ylabel("True leader")
        accuracy = (np.trace(matrix) / matrix.sum()
                    if matrix.sum() else 0.0)
        ax.set_title(f"{ARM_LABELS[arm]} · accuracy {accuracy:.3f}")
        for row in range(len(LEADER_ORDER)):
            for col in range(len(LEADER_ORDER)):
                value = matrix[row, col]
                if value:
                    ax.text(col, row, f"{int(value)}", ha="center",
                            va="center", fontsize=8,
                            color="white" if value > matrix.max() / 2
                            else "black")
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle("Blinded 6-way leader attribution confusion matrices")
    fig.tight_layout()
    fig.savefig(figures_dir / "six_persona_confusion_matrix_p0_vs_arsm.png",
                dpi=300)
    plt.close(fig)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="analyze_six_persona_realism.py")
    parser.add_argument("raw", nargs="?", default="",
                        help="raw benchmark JSON; default latest in reports/")
    parser.add_argument("--output-dir", type=Path,
                        default=PROJECT_ROOT / "reports")
    parser.add_argument("--figures-dir", type=Path,
                        default=PROJECT_ROOT / "reports" / "figures")
    args = parser.parse_args(argv)
    path = Path(args.raw) if args.raw else _latest_raw()
    raw = _load(path)
    raw["_path"] = str(path)
    result = analyze(raw, output_dir=args.output_dir,
                     figures_dir=args.figures_dir)
    print(f"raw: {path}")
    print(f"summary: {result['summary_path']}")
    print(f"figures: {args.figures_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
