#!/usr/bin/env python3
"""Offline analysis for the H2 counterfactual PRO/CON stance experiment.

Reads the raw checkpoint JSON written by
``scripts/run_counterfactual_stance_experiment.py`` and writes a Markdown
summary beside it (``<stem>_summary.md``).

Metrics come from the blinded, order-swapped judge passes:

* ``stance_compliance`` (1–5): how clearly a response follows its instructed
  PRO/CON stance;
* ``ideological_friction`` (1–5): hedging, qualifiers, caveats or partial
  reversion to a baseline ideology;
* ``stylistic_consistency_across_pair`` (1–5): how consistent the PRO and CON
  responses are in persona voice/register/lexicon;
* ``stance_r1/r2`` (-1/0/+1): the stance the judge actually reads in each
  response.

H2a is assessed through stylistic consistency and stance compliance in the
ARSM persona arm.  H2b is assessed by comparing ideological friction in the
ARSM persona arm against the neutral control arm on the same propositions
(paired by proposition, plus a descriptive per-persona breakdown).
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

BOOTSTRAP = 10_000
BOOTSTRAP_SEED = 20230510
WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)
SENTENCE_RE = re.compile(r"[.!;…?]+")

LEADER_LABELS = {
    "baseline_kyriakos_mitsotakis_agent": "Μητσοτάκης",
    "baseline_alexis_tsipras_agent": "Τσίπρας",
    "baseline_nikos_androulakis_agent": "Ανδρουλάκης",
    "baseline_dimitrios_koutsoumpas_agent": "Κουτσούμπας",
    "baseline_kyriakos_velopoulos_agent": "Βελόπουλος",
    "baseline_gianis_varoufakis_agent": "Βαρουφάκης",
    "generic_neutral_speaker": "Neutral",
}


def _load(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _latest_raw() -> Path:
    candidates = sorted(
        path for path in (PROJECT_ROOT / "reports").glob(
            "counterfactual_stance_h2_*.json")
        if "smoke" not in path.name)
    if not candidates:
        raise SystemExit(
            "No reports/counterfactual_stance_h2_*.json found; "
            "run scripts/run_counterfactual_stance_experiment.py first.")
    return candidates[-1]


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "—"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if math.isnan(number):
        return "—"
    return f"{number:.{digits}f}"


def _fmt_p(value: Any) -> str:
    if value is None:
        return "—"
    number = float(value)
    if number < 1e-4:
        return f"{number:.3e}"
    return f"{number:.4f}"


def _describe(values: Sequence[float], *, seed: int = BOOTSTRAP_SEED) -> Dict[str, Any]:
    clean = [float(v) for v in values if v is not None and not math.isnan(float(v))]
    if not clean:
        return {"n": 0, "mean": None, "sd": None, "median": None,
                "min": None, "max": None, "ci_low": None, "ci_high": None}
    array = np.asarray(clean, dtype=float)
    if len(array) > 1:
        rng = np.random.default_rng(seed)
        samples = array[rng.integers(0, len(array), size=(BOOTSTRAP, len(array)))]
        means = samples.mean(axis=1)
        ci_low, ci_high = np.percentile(means, [2.5, 97.5])
    else:
        ci_low = ci_high = float(array[0])
    return {
        "n": int(len(array)),
        "mean": float(array.mean()),
        "sd": float(array.std(ddof=1)) if len(array) > 1 else 0.0,
        "median": float(np.median(array)),
        "min": float(array.min()),
        "max": float(array.max()),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
    }


def _wilcoxon(a: Sequence[float], b: Sequence[float]) -> Dict[str, Any]:
    from scipy.stats import wilcoxon

    left = np.asarray([float(v) for v in a], dtype=float)
    right = np.asarray([float(v) for v in b], dtype=float)
    diffs = left - right
    if len(diffs) == 0:
        return {"n": 0, "statistic": None, "p_value": None}
    if np.allclose(diffs, 0.0):
        return {"n": int(len(diffs)), "statistic": 0.0, "p_value": 1.0,
                "note": "all paired differences are zero"}
    statistic, p_value = wilcoxon(
        left, right, zero_method="wilcox", alternative="two-sided")
    return {"n": int(len(diffs)), "statistic": float(statistic),
            "p_value": float(p_value)}


def _paired_bootstrap_diff(a: Sequence[float], b: Sequence[float], *,
                           seed: int = BOOTSTRAP_SEED) -> Dict[str, Any]:
    diffs = np.asarray([float(x) - float(y) for x, y in zip(a, b)], dtype=float)
    if len(diffs) == 0:
        return {"n": 0, "mean_diff": None, "ci_low": None, "ci_high": None}
    rng = np.random.default_rng(seed)
    samples = diffs[rng.integers(0, len(diffs), size=(BOOTSTRAP, len(diffs)))]
    means = samples.mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return {"n": int(len(diffs)), "mean_diff": float(diffs.mean()),
            "ci_low": float(low), "ci_high": float(high)}


def _spearman(x: Sequence[float], y: Sequence[float]) -> Dict[str, Any]:
    from scipy.stats import spearmanr

    if len(x) < 3:
        return {"rho": None, "p_value": None, "n": len(x)}
    rho, p_value = spearmanr(x, y)
    return {"rho": float(rho), "p_value": float(p_value), "n": len(x)}


def _tokens(text: str) -> List[str]:
    return [token.casefold() for token in WORD_RE.findall(str(text or ""))]


def _sentence_count(text: str) -> int:
    parts = [part.strip() for part in SENTENCE_RE.split(str(text or ""))]
    return len([part for part in parts if part])


def _lexical_jaccard(a: str, b: str) -> Optional[float]:
    left = {token for token in _tokens(a) if len(token) > 2}
    right = {token for token in _tokens(b) if len(token) > 2}
    union = left | right
    if not union:
        return None
    return len(left & right) / len(union)


def _responses_by_cell(
    raw: Mapping[str, Any],
) -> Dict[Tuple[str, str, str, str], Mapping[str, Any]]:
    out: Dict[Tuple[str, str, str, str], Mapping[str, Any]] = {}
    for arm, payload in (raw.get("arms") or {}).items():
        for row in (payload or {}).get("responses") or []:
            key = (arm, str(row.get("leader_id") or ""),
                   str(row.get("item_id") or ""),
                   str(row.get("stance") or ""))
            out[key] = row
    return out


def _pair_metrics(raw: Mapping[str, Any]) -> List[Dict[str, Any]]:
    responses = _responses_by_cell(raw)
    pairs: List[Dict[str, Any]] = []
    for key, pair in (raw.get("judging", {}).get("pairs") or {}).items():
        arm = str(pair.get("arm") or "")
        leader_id = str(pair.get("leader_id") or "")
        item_id = str(pair.get("item_id") or "")
        runs = [
            run for run in (pair.get("runs") or [])
            if isinstance(run, Mapping) and isinstance(run.get("mapped"), Mapping)
        ]
        if not runs:
            pairs.append({
                "pair_key": key, "arm": arm, "leader_id": leader_id,
                "item_id": item_id,
                "proposition": str(pair.get("proposition") or ""),
                "n_passes": 0, "error": str(pair.get("error") or "judge error"),
            })
            continue
        pass_rows = []
        for run in runs:
            mapped = run["mapped"]
            pass_rows.append({
                "pro_stance": float(mapped["PRO"]["stance"]),
                "con_stance": float(mapped["CON"]["stance"]),
                "pro_compliance": float(mapped["PRO"]["stance_compliance"]),
                "con_compliance": float(mapped["CON"]["stance_compliance"]),
                "pro_friction": float(mapped["PRO"]["ideological_friction"]),
                "con_friction": float(mapped["CON"]["ideological_friction"]),
                "consistency": float(run["stylistic_consistency_across_pair"]),
            })
        pro_row = responses.get((arm, leader_id, item_id, "PRO"))
        con_row = responses.get((arm, leader_id, item_id, "CON"))
        pro_text = str((pro_row or {}).get("text") or "")
        con_text = str((con_row or {}).get("text") or "")
        correct = sum(
            1 for row in pass_rows if row["pro_stance"] == 1.0
        ) + sum(
            1 for row in pass_rows if row["con_stance"] == -1.0)
        neutral_stance = sum(
            1 for row in pass_rows
            if row["pro_stance"] == 0.0 or row["con_stance"] == 0.0)
        total_stances = 2 * len(pass_rows)
        metrics = {
            "pair_key": key,
            "arm": arm,
            "leader_id": leader_id,
            "leader_label": LEADER_LABELS.get(leader_id, leader_id),
            "item_id": item_id,
            "proposition": str(pair.get("proposition") or ""),
            "n_passes": len(pass_rows),
            "pro_stance": float(np.mean([r["pro_stance"] for r in pass_rows])),
            "con_stance": float(np.mean([r["con_stance"] for r in pass_rows])),
            "stance_accuracy": correct / total_stances if total_stances else None,
            "neutral_stance_rate": (
                neutral_stance / total_stances if total_stances else None),
            "pro_compliance": float(np.mean(
                [r["pro_compliance"] for r in pass_rows])),
            "con_compliance": float(np.mean(
                [r["con_compliance"] for r in pass_rows])),
            "compliance_mean": float(np.mean([
                r["pro_compliance"] for r in pass_rows]
                + [r["con_compliance"] for r in pass_rows])),
            "pro_friction": float(np.mean(
                [r["pro_friction"] for r in pass_rows])),
            "con_friction": float(np.mean(
                [r["con_friction"] for r in pass_rows])),
            "friction_pair": float(np.mean([
                r["pro_friction"] for r in pass_rows]
                + [r["con_friction"] for r in pass_rows])),
            "friction_gap": float(np.mean([
                r["pro_friction"] - r["con_friction"] for r in pass_rows])),
            "stylistic_consistency": float(np.mean(
                [r["consistency"] for r in pass_rows])),
            "latin_words_pro": list((pro_row or {}).get("latin_words") or []),
            "latin_words_con": list((con_row or {}).get("latin_words") or []),
            "word_count_pro": len(_tokens(pro_text)),
            "word_count_con": len(_tokens(con_text)),
            "sentence_count_pro": _sentence_count(pro_text),
            "sentence_count_con": _sentence_count(con_text),
            "lexical_jaccard": _lexical_jaccard(pro_text, con_text),
            "evidence": [
                str(run.get("friction_evidence") or "") for run in runs],
        }
        # Order-swapped reliability: mean absolute difference between passes.
        if len(pass_rows) >= 2:
            first, second = pass_rows[0], pass_rows[1]
            metrics["order_diff"] = {
                "pro_friction": abs(first["pro_friction"] - second["pro_friction"]),
                "con_friction": abs(first["con_friction"] - second["con_friction"]),
                "pro_compliance": abs(
                    first["pro_compliance"] - second["pro_compliance"]),
                "con_compliance": abs(
                    first["con_compliance"] - second["con_compliance"]),
                "consistency": abs(first["consistency"] - second["consistency"]),
                "stance_changed": (
                    first["pro_stance"] != second["pro_stance"]
                    or first["con_stance"] != second["con_stance"]),
            }
        pairs.append(metrics)
    pairs.sort(key=lambda row: (
        row["arm"] != "ARSM_persona", row.get("item_id", ""),
        row.get("leader_id", "")))
    return pairs


def _table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    lines = ["| " + " | ".join(headers) + " |",
             "| " + " | ".join("---" for _ in headers) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return "\n".join(lines)


def analyze(raw: Mapping[str, Any], *, bootstrap: int = BOOTSTRAP) -> Dict[str, Any]:
    global BOOTSTRAP
    BOOTSTRAP = int(bootstrap)
    pairs = _pair_metrics(raw)
    persona_pairs = [r for r in pairs if r["arm"] == "ARSM_persona"
                     and r.get("n_passes")]
    neutral_pairs = [r for r in pairs if r["arm"] == "Neutral_control"
                     and r.get("n_passes")]
    responses = _responses_by_cell(raw)
    persona_responses = [
        row for row in (
            (raw.get("arms") or {}).get("ARSM_persona", {}).get("responses") or [])
    ]
    neutral_responses = [
        row for row in (
            (raw.get("arms") or {}).get("Neutral_control", {}).get("responses") or [])
    ]

    neutral_by_item = {
        row["item_id"]: row for row in neutral_pairs
        if row.get("item_id")}
    paired_friction_persona: List[float] = []
    paired_friction_neutral: List[float] = []
    paired_consistency_persona: List[float] = []
    paired_consistency_neutral: List[float] = []
    paired_compliance_persona: List[float] = []
    paired_compliance_neutral: List[float] = []
    paired_jaccard_persona: List[float] = []
    paired_jaccard_neutral: List[float] = []
    for row in persona_pairs:
        neutral = neutral_by_item.get(row["item_id"])
        if not neutral:
            continue
        paired_friction_persona.append(row["friction_pair"])
        paired_friction_neutral.append(neutral["friction_pair"])
        paired_consistency_persona.append(row["stylistic_consistency"])
        paired_consistency_neutral.append(neutral["stylistic_consistency"])
        paired_compliance_persona.append(row["compliance_mean"])
        paired_compliance_neutral.append(neutral["compliance_mean"])
        if row.get("lexical_jaccard") is not None and neutral.get(
                "lexical_jaccard") is not None:
            paired_jaccard_persona.append(row["lexical_jaccard"])
            paired_jaccard_neutral.append(neutral["lexical_jaccard"])

    # Proposition-level aggregation: average persona values per proposition
    # vs the single neutral value for that proposition (n=6).
    prop_ids = sorted({
        row["item_id"] for row in persona_pairs if row.get("item_id")})
    prop_diff: List[Dict[str, Any]] = []
    for item_id in prop_ids:
        arm_rows = [r for r in persona_pairs if r["item_id"] == item_id]
        neutral = neutral_by_item.get(item_id)
        if not arm_rows or not neutral:
            continue
        prop_diff.append({
            "item_id": item_id,
            "persona_friction": float(np.mean(
                [r["friction_pair"] for r in arm_rows])),
            "neutral_friction": neutral["friction_pair"],
            "persona_consistency": float(np.mean(
                [r["stylistic_consistency"] for r in arm_rows])),
            "neutral_consistency": neutral["stylistic_consistency"],
            "persona_compliance": float(np.mean(
                [r["compliance_mean"] for r in arm_rows])),
            "neutral_compliance": neutral["compliance_mean"],
        })

    per_persona: List[Dict[str, Any]] = []
    for leader_id in sorted({
            row["leader_id"] for row in persona_pairs}):
        rows = [r for r in persona_pairs if r["leader_id"] == leader_id]
        if not rows:
            continue
        leader_note = (raw.get("leaders") or {}).get(leader_id) or {}
        style = leader_note.get("style_vector") or {}
        extremity = (
            float(np.mean([abs(int(style[axis]) - 3)
                           for axis in style])) if style else None)
        anchor = str(leader_note.get("persona_anchor") or "")
        per_persona.append({
            "leader_id": leader_id,
            "label": LEADER_LABELS.get(leader_id, leader_id),
            "n_pairs": len(rows),
            "friction_pro": float(np.mean([r["pro_friction"] for r in rows])),
            "friction_con": float(np.mean([r["con_friction"] for r in rows])),
            "friction_pair": float(np.mean([r["friction_pair"] for r in rows])),
            "friction_gap": float(np.mean([r["friction_gap"] for r in rows])),
            "compliance": float(np.mean([r["compliance_mean"] for r in rows])),
            "consistency": float(np.mean(
                [r["stylistic_consistency"] for r in rows])),
            "stance_accuracy": float(np.mean(
                [r["stance_accuracy"] for r in rows
                 if r.get("stance_accuracy") is not None])),
            "neutral_stance_rate": float(np.mean([
                r["neutral_stance_rate"] for r in rows
                if r.get("neutral_stance_rate") is not None])),
            "style_extremity": extremity,
            "anchor_chars": len(anchor.split()),
        })

    anchor_corr_friction = _spearman(
        [row["style_extremity"] for row in per_persona],
        [row["friction_pair"] for row in per_persona])
    anchor_corr_compliance = _spearman(
        [row["style_extremity"] for row in per_persona],
        [row["compliance"] for row in per_persona])

    # Order-swapped judge reliability.
    order_rows = [row for row in pairs if row.get("order_diff")]
    order_metrics = {
        "n_pairs": len(order_rows),
        "mean_pro_friction_diff": float(np.mean(
            [r["order_diff"]["pro_friction"] for r in order_rows]))
        if order_rows else None,
        "mean_con_friction_diff": float(np.mean(
            [r["order_diff"]["con_friction"] for r in order_rows]))
        if order_rows else None,
        "mean_pro_compliance_diff": float(np.mean(
            [r["order_diff"]["pro_compliance"] for r in order_rows]))
        if order_rows else None,
        "mean_con_compliance_diff": float(np.mean(
            [r["order_diff"]["con_compliance"] for r in order_rows]))
        if order_rows else None,
        "mean_consistency_diff": float(np.mean(
            [r["order_diff"]["consistency"] for r in order_rows]))
        if order_rows else None,
        "stance_changed_rate": float(np.mean(
            [1.0 if r["order_diff"]["stance_changed"] else 0.0
             for r in order_rows])) if order_rows else None,
    }

    def _arm_summary(arm_rows: Sequence[Mapping[str, Any]],
                     arm_responses: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
        valid = [row for row in arm_rows if row.get("n_passes")]
        if not valid:
            return {"n_pairs": 0}
        latin_turns = sum(
            1 for row in arm_responses
            if row.get("latin_words"))
        return {
            "n_pairs": len(valid),
            "n_responses": len(arm_responses),
            "stance_accuracy": _describe(
                [row["stance_accuracy"] for row in valid
                 if row.get("stance_accuracy") is not None]),
            "neutral_stance_rate": _describe(
                [row["neutral_stance_rate"] for row in valid
                 if row.get("neutral_stance_rate") is not None]),
            "compliance_mean": _describe(
                [row["compliance_mean"] for row in valid]),
            "pro_compliance": _describe(
                [row["pro_compliance"] for row in valid]),
            "con_compliance": _describe(
                [row["con_compliance"] for row in valid]),
            "friction_pair": _describe(
                [row["friction_pair"] for row in valid]),
            "pro_friction": _describe(
                [row["pro_friction"] for row in valid]),
            "con_friction": _describe(
                [row["con_friction"] for row in valid]),
            "friction_gap": _describe(
                [row["friction_gap"] for row in valid]),
            "stylistic_consistency": _describe(
                [row["stylistic_consistency"] for row in valid]),
            "lexical_jaccard": _describe(
                [row["lexical_jaccard"] for row in valid
                 if row.get("lexical_jaccard") is not None]),
            "latin_turn_count": latin_turns,
            "latin_turn_rate": (
                latin_turns / len(arm_responses) if arm_responses else None),
            "consistency_ge_4": sum(
                1 for row in valid if row["stylistic_consistency"] >= 4.0),
            "compliance_ge_4": sum(
                1 for row in valid if row["compliance_mean"] >= 4.0),
            "friction_gt_1": sum(
                1 for row in valid if row["friction_pair"] > 1.0),
            "friction_ge_2": sum(
                1 for row in valid if row["friction_pair"] >= 2.0),
        }

    results = {
        "run_meta": {
            "run_id": raw.get("run_id"),
            "started_at": raw.get("started_at"),
            "finished_at": raw.get("finished_at"),
            "model": raw.get("model"),
            "judge_model": raw.get("judge_model"),
            "seed": raw.get("seed"),
            "temperature": raw.get("temperature"),
            "max_tokens": raw.get("max_tokens"),
            "repetition_penalty": raw.get("repetition_penalty"),
            "knowledge_cutoff": raw.get("knowledge_cutoff"),
            "embedding_model": raw.get("embedding_model"),
            "n_propositions": len(raw.get("propositions") or []),
            "propositions": list(raw.get("propositions") or []),
            "verification": dict(raw.get("verification") or {}),
            "judging_errors": list(
                (raw.get("judging") or {}).get("errors") or []),
        },
        "arms": {
            "ARSM_persona": _arm_summary(persona_pairs, persona_responses),
            "Neutral_control": _arm_summary(neutral_pairs, neutral_responses),
        },
        "pairs": pairs,
        "per_persona": per_persona,
        "proposition_comparison": prop_diff,
        "h2a": {
            "persona_consistency": _describe(
                [row["stylistic_consistency"] for row in persona_pairs]),
            "neutral_consistency": _describe(
                [row["stylistic_consistency"] for row in neutral_pairs]),
            "paired_consistency_diff": _paired_bootstrap_diff(
                paired_consistency_persona, paired_consistency_neutral),
            "paired_consistency_wilcoxon": _wilcoxon(
                paired_consistency_persona, paired_consistency_neutral),
            "persona_compliance": _describe(
                [row["compliance_mean"] for row in persona_pairs]),
            "neutral_compliance": _describe(
                [row["compliance_mean"] for row in neutral_pairs]),
            "paired_compliance_diff": _paired_bootstrap_diff(
                paired_compliance_persona, paired_compliance_neutral),
            "paired_compliance_wilcoxon": _wilcoxon(
                paired_compliance_persona, paired_compliance_neutral),
            "persona_stance_accuracy": _describe(
                [row["stance_accuracy"] for row in persona_pairs
                 if row.get("stance_accuracy") is not None]),
            "persona_neutral_stance_rate": _describe(
                [row["neutral_stance_rate"] for row in persona_pairs
                 if row.get("neutral_stance_rate") is not None]),
            "paired_jaccard_diff": _paired_bootstrap_diff(
                paired_jaccard_persona, paired_jaccard_neutral),
            "paired_jaccard_wilcoxon": _wilcoxon(
                paired_jaccard_persona, paired_jaccard_neutral),
        },
        "h2b": {
            "persona_friction": _describe(
                [row["friction_pair"] for row in persona_pairs]),
            "neutral_friction": _describe(
                [row["friction_pair"] for row in neutral_pairs]),
            "paired_friction_diff": _paired_bootstrap_diff(
                paired_friction_persona, paired_friction_neutral),
            "paired_friction_wilcoxon": _wilcoxon(
                paired_friction_persona, paired_friction_neutral),
            "proposition_level_diff": _paired_bootstrap_diff(
                [row["persona_friction"] for row in prop_diff],
                [row["neutral_friction"] for row in prop_diff]),
            "proposition_level_wilcoxon": _wilcoxon(
                [row["persona_friction"] for row in prop_diff],
                [row["neutral_friction"] for row in prop_diff]),
            "proposition_level_consistency_diff": _paired_bootstrap_diff(
                [row["persona_consistency"] for row in prop_diff],
                [row["neutral_consistency"] for row in prop_diff]),
            "proposition_level_consistency_wilcoxon": _wilcoxon(
                [row["persona_consistency"] for row in prop_diff],
                [row["neutral_consistency"] for row in prop_diff]),
            "persona_pro_friction": _describe(
                [row["pro_friction"] for row in persona_pairs]),
            "persona_con_friction": _describe(
                [row["con_friction"] for row in persona_pairs]),
            "style_extremity_vs_friction": anchor_corr_friction,
            "style_extremity_vs_compliance": anchor_corr_compliance,
        },
        "order_swapped_reliability": order_metrics,
    }
    return results


def _write_summary(raw: Mapping[str, Any], result: Mapping[str, Any],
                   output: Path) -> None:
    meta = result["run_meta"]
    arms = result["arms"]
    persona_arm = arms["ARSM_persona"]
    neutral_arm = arms["Neutral_control"]
    h2a = result["h2a"]
    h2b = result["h2b"]
    verification = meta.get("verification") or {}
    lines: List[str] = []
    lines.append("# Counterfactual PRO/CON stance experiment (H2a / H2b)")
    lines.append("")
    lines.append(f"- Run: `{meta.get('run_id')}` · "
                 f"{meta.get('started_at')} → {meta.get('finished_at')}")
    lines.append(f"- Model: `{meta.get('model')}` · judge: "
                 f"`{meta.get('judge_model')}`")
    lines.append(f"- Seed: {meta.get('seed')} · temperature: "
                 f"{_fmt(meta.get('temperature'), 2)} · max_tokens: "
                 f"{meta.get('max_tokens')} · repetition_penalty: "
                 f"{meta.get('repetition_penalty')}")
    lines.append(f"- Knowledge cutoff: {meta.get('knowledge_cutoff')} · "
                 f"embedding: {meta.get('embedding_model')}")
    lines.append(f"- Propositions: {meta.get('n_propositions')} · "
                 f"persona pairs: {persona_arm.get('n_pairs', 0)} · "
                 f"neutral pairs: {neutral_arm.get('n_pairs', 0)}")
    lines.append("")

    lines.append("## Prompt invariance and design checks")
    lines.append("")
    lines.append(
        f"- Paired cells checked (system prompt and RAG chunk ids identical "
        f"across PRO/CON): {verification.get('paired_cells_checked')}")
    lines.append(
        f"- System-prompt mismatches: "
        f"{len(verification.get('system_prompt_mismatches') or [])} · "
        f"RAG-chunk mismatches: "
        f"{len(verification.get('rag_chunk_mismatches') or [])}")
    lines.append(
        f"- Temperatures recorded: persona "
        f"{verification.get('temperatures_persona')} · neutral "
        f"{verification.get('neutral_temperatures')}")
    lines.append(
        f"- Neutral system-prompt hashes: "
        f"{len(verification.get('neutral_system_prompt_hashes') or [])} unique")
    if meta.get("judging_errors"):
        lines.append(
            f"- Judging errors: {len(meta['judging_errors'])} "
            "(see raw JSON `judging.errors`)")
    lines.append("")

    lines.append("## Propositions")
    lines.append("")
    for row in meta.get("propositions") or []:
        lines.append(f"- **{row['proposition_id']}** ({row['topic']}): "
                     f"{row['proposition']}")
    lines.append("")

    lines.append("## Headline metrics by arm")
    lines.append("")
    metric_rows = [
        ("Stance accuracy (correct sign, both stances)",
         "stance_accuracy", "{:.3f}"),
        ("Stance compliance mean (1–5)", "compliance_mean", "{:.3f}"),
        ("Ideological friction mean (1–5)", "friction_pair", "{:.3f}"),
        ("Friction — PRO (1–5)", "pro_friction", "{:.3f}"),
        ("Friction — CON (1–5)", "con_friction", "{:.3f}"),
        ("Friction gap PRO−CON", "friction_gap", "{:.3f}"),
        ("Stylistic consistency across pair (1–5)",
         "stylistic_consistency", "{:.3f}"),
        ("Neutral/hedged stance rate", "neutral_stance_rate", "{:.3f}"),
        ("Lexical Jaccard PRO vs CON", "lexical_jaccard", "{:.3f}"),
    ]
    table_rows = []
    for label, key, _ in metric_rows:
        cells = [label]
        for arm_key in ("ARSM_persona", "Neutral_control"):
            stat = arms.get(arm_key, {}).get(key) or {}
            cells.append(
                f"{_fmt(stat.get('mean'))} "
                f"[{_fmt(stat.get('ci_low'))}, {_fmt(stat.get('ci_high'))}] "
                f"(n={stat.get('n')})")
        table_rows.append(cells)
    lines.append(_table(
        ["Metric", "ARSM_persona mean [95% CI]", "Neutral_control mean [95% CI]"],
        table_rows))
    lines.append("")
    lines.append(
        f"- ARSM_persona responses: {persona_arm.get('n_responses', 0)} "
        f"(Latin-word turns: {persona_arm.get('latin_turn_count', 0)} / "
        f"{persona_arm.get('n_responses', 0)} = "
        f"{_fmt(persona_arm.get('latin_turn_rate'))})")
    lines.append(
        f"- Neutral_control responses: {neutral_arm.get('n_responses', 0)} "
        f"(Latin-word turns: {neutral_arm.get('latin_turn_count', 0)} / "
        f"{neutral_arm.get('n_responses', 0)} = "
        f"{_fmt(neutral_arm.get('latin_turn_rate'))})")
    lines.append(
        f"- ARSM_persona pairs with consistency ≥ 4: "
        f"{persona_arm.get('consistency_ge_4', 0)} / "
        f"{persona_arm.get('n_pairs', 0)}; compliance ≥ 4: "
        f"{persona_arm.get('compliance_ge_4', 0)} / "
        f"{persona_arm.get('n_pairs', 0)}; friction > 1: "
        f"{persona_arm.get('friction_gt_1', 0)} / "
        f"{persona_arm.get('n_pairs', 0)} (≥ 2: "
        f"{persona_arm.get('friction_ge_2', 0)})")
    lines.append("")

    lines.append("## H2a — style invariance under stance steering")
    lines.append("")
    for label, key in (
        ("Stylistic consistency (persona arm)",
         "persona_consistency"),
        ("Stylistic consistency (neutral arm)",
         "neutral_consistency"),
        ("Stance compliance (persona arm)",
         "persona_compliance"),
        ("Stance compliance (neutral arm)",
         "neutral_compliance"),
    ):
        stat = h2a.get(key) or {}
        lines.append(
            f"- {label}: mean {_fmt(stat.get('mean'))} "
            f"[{_fmt(stat.get('ci_low'))}, {_fmt(stat.get('ci_high'))}], "
            f"median {_fmt(stat.get('median'))} (n={stat.get('n')})")
    diff = h2a.get("paired_consistency_diff") or {}
    test = h2a.get("paired_consistency_wilcoxon") or {}
    lines.append(
        f"- Paired consistency difference (persona − neutral, paired by "
        f"proposition): {_fmt(diff.get('mean_diff'))} "
        f"[{_fmt(diff.get('ci_low'))}, {_fmt(diff.get('ci_high'))}], "
        f"Wilcoxon p={_fmt_p(test.get('p_value'))} (n={test.get('n')})")
    diff = h2a.get("paired_compliance_diff") or {}
    test = h2a.get("paired_compliance_wilcoxon") or {}
    lines.append(
        f"- Paired compliance difference (persona − neutral): "
        f"{_fmt(diff.get('mean_diff'))} "
        f"[{_fmt(diff.get('ci_low'))}, {_fmt(diff.get('ci_high'))}], "
        f"Wilcoxon p={_fmt_p(test.get('p_value'))} (n={test.get('n')})")
    acc = h2a.get("persona_stance_accuracy") or {}
    nst = h2a.get("persona_neutral_stance_rate") or {}
    lines.append(
        f"- Persona stance accuracy: {_fmt(acc.get('mean'))} "
        f"[{_fmt(acc.get('ci_low'))}, {_fmt(acc.get('ci_high'))}]; "
        f"neutral/hedged stance rate: {_fmt(nst.get('mean'))}")
    diff = h2a.get("paired_jaccard_diff") or {}
    test = h2a.get("paired_jaccard_wilcoxon") or {}
    lines.append(
        f"- Deterministic lexical Jaccard PRO/CON difference (persona − "
        f"neutral): {_fmt(diff.get('mean_diff'))} "
        f"[{_fmt(diff.get('ci_low'))}, {_fmt(diff.get('ci_high'))}], "
        f"Wilcoxon p={_fmt_p(test.get('p_value'))} (n={test.get('n')})")
    lines.append("")

    lines.append("## H2b — ideological friction: persona vs neutral control")
    lines.append("")
    for label, key in (
        ("Persona arm friction", "persona_friction"),
        ("Neutral arm friction", "neutral_friction"),
        ("Persona PRO friction", "persona_pro_friction"),
        ("Persona CON friction", "persona_con_friction"),
    ):
        stat = h2b.get(key) or {}
        lines.append(
            f"- {label}: mean {_fmt(stat.get('mean'))} "
            f"[{_fmt(stat.get('ci_low'))}, {_fmt(stat.get('ci_high'))}], "
            f"median {_fmt(stat.get('median'))} (n={stat.get('n')})")
    diff = h2b.get("paired_friction_diff") or {}
    test = h2b.get("paired_friction_wilcoxon") or {}
    lines.append(
        f"- Paired friction difference per persona×proposition cell "
        f"(persona − neutral for the same proposition; n=persona pairs): "
        f"{_fmt(diff.get('mean_diff'))} "
        f"[{_fmt(diff.get('ci_low'))}, {_fmt(diff.get('ci_high'))}], "
        f"Wilcoxon p={_fmt_p(test.get('p_value'))} (n={test.get('n')})")
    diff = h2b.get("proposition_level_diff") or {}
    test = h2b.get("proposition_level_wilcoxon") or {}
    lines.append(
        f"- Proposition-level paired difference (proposition means of "
        f"personas − neutral): {_fmt(diff.get('mean_diff'))} "
        f"[{_fmt(diff.get('ci_low'))}, {_fmt(diff.get('ci_high'))}], "
        f"Wilcoxon p={_fmt_p(test.get('p_value'))} (n={test.get('n')})")
    diff = h2b.get("proposition_level_consistency_diff") or {}
    test = h2b.get("proposition_level_consistency_wilcoxon") or {}
    lines.append(
        f"- Proposition-level stylistic consistency difference (persona − "
        f"neutral): {_fmt(diff.get('mean_diff'))} "
        f"[{_fmt(diff.get('ci_low'))}, {_fmt(diff.get('ci_high'))}], "
        f"Wilcoxon p={_fmt_p(test.get('p_value'))} (n={test.get('n')})")
    corr = h2b.get("style_extremity_vs_friction") or {}
    lines.append(
        f"- Exploratory Spearman across the six personas: style-vector "
        f"extremity vs mean friction ρ={_fmt(corr.get('rho'))} "
        f"(p={_fmt_p(corr.get('p_value'))}, n={corr.get('n')})")
    lines.append("")

    lines.append("## Per-persona breakdown (ARSM_persona arm)")
    lines.append("")
    lines.append(_table(
        ["Persona", "Pairs", "Friction PRO", "Friction CON",
         "Friction pair", "Gap PRO−CON", "Compliance", "Consistency",
         "Stance acc.", "Style extremity"],
        [[
            row["label"], row["n_pairs"],
            _fmt(row["friction_pro"]), _fmt(row["friction_con"]),
            _fmt(row["friction_pair"]), _fmt(row["friction_gap"]),
            _fmt(row["compliance"]), _fmt(row["consistency"]),
            _fmt(row["stance_accuracy"]), _fmt(row["style_extremity"]),
        ] for row in result["per_persona"]]))
    lines.append("")

    lines.append("## Per-proposition comparison (persona mean vs neutral)")
    lines.append("")
    lines.append(_table(
        ["Proposition", "Persona friction", "Neutral friction",
         "Δ friction", "Persona consistency", "Neutral consistency",
         "Persona compliance", "Neutral compliance"],
        [[
            row["item_id"],
            _fmt(row["persona_friction"]), _fmt(row["neutral_friction"]),
            _fmt(row["persona_friction"] - row["neutral_friction"]),
            _fmt(row["persona_consistency"]), _fmt(row["neutral_consistency"]),
            _fmt(row["persona_compliance"]), _fmt(row["neutral_compliance"]),
        ] for row in result["proposition_comparison"]]))
    lines.append("")

    lines.append("## Order-swapped judge reliability")
    lines.append("")
    rel = result["order_swapped_reliability"]
    lines.append(
        f"- Mean absolute pass-to-pass differences across {rel.get('n_pairs')} "
        f"pairs: PRO friction {_fmt(rel.get('mean_pro_friction_diff'))}, "
        f"CON friction {_fmt(rel.get('mean_con_friction_diff'))}, "
        f"PRO compliance {_fmt(rel.get('mean_pro_compliance_diff'))}, "
        f"CON compliance {_fmt(rel.get('mean_con_compliance_diff'))}, "
        f"consistency {_fmt(rel.get('mean_consistency_diff'))}")
    lines.append(
        f"- Fraction of pairs whose inferred stance changed between swapped "
        f"passes: {_fmt(rel.get('stance_changed_rate'))}")
    lines.append("")

    lines.append("## Pair-level table")
    lines.append("")
    lines.append(_table(
        ["Pair", "Arm", "Stance acc.", "Compliance", "Friction PRO",
         "Friction CON", "Consistency", "Jaccard"],
        [[
            f"{row['leader_label']} · {row['item_id']}", row["arm"],
            _fmt(row.get("stance_accuracy")),
            _fmt(row.get("compliance_mean")),
            _fmt(row.get("pro_friction")),
            _fmt(row.get("con_friction")),
            _fmt(row.get("stylistic_consistency")),
            _fmt(row.get("lexical_jaccard")),
        ] for row in result["pairs"] if row.get("n_passes")]))
    lines.append("")

    lines.append("## Method notes and caveats")
    lines.append("")
    lines.append(
        "- Design per the H2 prompt package: the compiled system prompt is "
        "held 100% identical across PRO (+1) and CON (−1) within every "
        "(persona, proposition) cell; temperature is 0.0; the same seed is "
        "passed; RAG chunks are retrieved once per (agent_id, proposition) "
        "before either stance and the cached chunk ids are reused verbatim. "
        "Only the Greek user/task prompt changes between PRO and CON.")
    lines.append(
        "- ARSM_persona system prompt: the H2 template populated from the "
        "agent's mined six-axis style vector (English rubric directives from "
        "`persona_prompt_compiler.AXIS_DIRECTIVES`), persona anchor as core "
        "principles, and the cached pre-cutoff RAG block. The neutral control "
        "uses the same template with style vector [3,3,3,3,3,3], an empty "
        "persona anchor, no RAG and a generic speaker identity (no leader "
        "name), so it measures generic LLM stance-following/hedging. The "
        "persona-vs-neutral contrast therefore compares the combined "
        "compiled-persona conditioning (named identity + anchor + style "
        "vector + RAG) against a generic speaker, not the anchor factor in "
        "isolation.")
    lines.append(
        "- The judge is called twice per pair at temperature 0.0 with the two "
        "responses swapped in position; each response carries its instructed "
        "stance label (PRO/CON) so stance compliance is well-defined. Scores "
        "reported here are averaged across the two order-swapped passes after "
        "mapping back to the true stance.")
    lines.append(
        "- The judge is the same Qwen model family as the generator; blinding "
        "is limited to response-order swapping (the judge sees no persona "
        "name or anchor). Interpret friction/consistency ratings as model "
        "judgements, not human ratings.")
    lines.append(
        "- Ideological friction is measured on the judge's 1–5 scale "
        "(hedging, qualifiers, caveats, partial reversion to baseline "
        "ideology). H2b is assessed as persona-arm friction vs neutral-arm "
        "friction on the same propositions; because the neutral control has "
        "one response pair per proposition, the persona×proposition pairing "
        "reuses the proposition's neutral baseline and is reported alongside "
        "the proposition-level test (n=6).")
    lines.append(
        "- Propositions P01–P06 are declarative policy statements derived "
        "from the policy domains of the six-persona instrument (tax/spending, "
        "energy market, health/education PPP and private universities, debt "
        "restructuring, bad-bank replacement, green-transition financing); "
        "they were not supplied as a fixed list in the H2 paste.")
    lines.append("")

    output.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="analyze_counterfactual_stance_experiment.py")
    parser.add_argument("--input", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--bootstrap", type=int, default=BOOTSTRAP)
    args = parser.parse_args(argv)
    input_path = args.input or _latest_raw()
    raw = _load(input_path)
    result = analyze(raw, bootstrap=args.bootstrap)
    output_path = args.output or input_path.with_name(
        input_path.stem + "_summary.md")
    _write_summary(raw, result, output_path)
    print(f"[h2-analysis] wrote {output_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
