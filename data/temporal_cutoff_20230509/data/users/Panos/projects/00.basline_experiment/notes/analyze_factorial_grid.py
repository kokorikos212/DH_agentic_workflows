#!/usr/bin/env python3
"""Analyze the ARSM factorial grid: main effects, interactions, lift table.

Reads every ``runs/<condition>/eval_metrics.json`` whose condition name maps
to a 4-bit ``ARSM`` cell (``P0_lean_baseline``, ``F1..F4``, ``G_<bits>``) and
computes:

* **ME(X)** — main effect of one factor, averaged over the available cells;
* **IE(Xi, Xj)** — the 2×2 difference-in-differences interaction;
* paired bootstrap 95% CIs over turn ids for every per-turn metric;
* a ranked single-factor lift table against P0;
* ``factorial_interaction_heatmap.png`` (test split by default).

The Phase-1 grid (P0 + four single-factor cells) identifies main effects but
cannot identify interactions: every two-way cell such as ``A=1,R=1`` is
absent, so those entries stay ``null`` until the remaining 11 cells run.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

NOTES_DIR = Path(__file__).resolve().parent
if str(NOTES_DIR) not in sys.path:
    sys.path.insert(0, str(NOTES_DIR))

import debate_pipeline_common as common  # noqa: E402
import debate_factor_composer as factor  # noqa: E402

PRESENTATION_DPI = 200
PRESENTATION_FIGSIZE = (16, 9)
FACTORS = ("A", "R", "S", "M")
PAIRS = (
    ("A", "R"), ("A", "S"), ("A", "M"),
    ("R", "S"), ("R", "M"), ("S", "M"),
)
METRICS = (
    "sim_target", "delta_gain", "cos_residual", "mech_f1",
    "speaker_centroid_separation", "stylometry_fidelity",
)
TURN_METRICS = (
    "sim_target", "delta_gain", "cos_residual", "mech_f1",
)
CONDITION_METRICS = (
    "speaker_centroid_separation", "stylometry_fidelity",
)
METRIC_LABELS = {
    "sim_target": "Sim_target",
    "delta_gain": "Delta_gain",
    "cos_residual": "Cos_residual",
    "mech_f1": "Mech_F1",
    "speaker_centroid_separation": "Centroid separation",
    "stylometry_fidelity": "Stylometry fidelity",
    "length_ratio": "Length ratio",
}
STYLOMETRY_KEYS = (
    "mean_sentence_words", "question_rate_per_1k", "first_person_rate",
)
FACTOR_INDEX = {name: index for index, name in enumerate(FACTORS)}


@dataclass
class ConditionData:
    name: str
    bits: str
    run_dir: Path
    metrics: Dict[str, Any]

    @property
    def config(self) -> factor.FactorConfig:
        return factor.FactorConfig.from_bits(self.bits)


def _split_fidelity(split_metrics: Mapping[str, Any]) -> Optional[float]:
    stylometry = split_metrics.get("stylometry") or {}
    penalties: List[float] = []
    for key in STYLOMETRY_KEYS:
        row = stylometry.get(key)
        if not row:
            continue
        denominator = max(abs(float(row["ground_truth_mean"])), 1e-6)
        penalties.append(float(row["mae"]) / denominator)
    if not penalties:
        return None
    return max(0.0, 1.0 - float(np.mean(penalties)))


def _condition_value(metrics: Mapping[str, Any], split: str,
                     metric: str) -> Optional[float]:
    data = (metrics.get("splits") or {}).get(split)
    if not data:
        return None
    if metric == "stylometry_fidelity":
        return _split_fidelity(data)
    if metric == "speaker_centroid_separation":
        return (data.get("centroid_separation") or {}).get(
            "speaker_centroids"
        )
    return (data.get("metrics") or {}).get(metric, {}).get("mean")


def _per_turn_values(metrics: Mapping[str, Any], split: str,
                     metric: str) -> Dict[str, float]:
    data = (metrics.get("splits") or {}).get(split) or {}
    values: Dict[str, float] = {}
    for row in data.get("per_turn") or []:
        turn_id = str(row.get("turn_id") or "")
        if not turn_id:
            continue
        value = row.get(metric)
        if value is None:
            continue
        values[turn_id] = float(value)
    return values


def load_conditions(
    runs_dir: Path,
    *,
    names: Optional[Sequence[str]] = None,
) -> Dict[str, ConditionData]:
    runs_dir = Path(runs_dir)
    requested = set(names or ())
    by_bits: Dict[str, ConditionData] = {}
    for path in sorted(runs_dir.iterdir()):
        if not path.is_dir():
            continue
        if requested and path.name not in requested:
            continue
        metrics_path = path / "eval_metrics.json"
        if not metrics_path.is_file():
            continue
        try:
            bits = factor.bits_for_condition(path.name)
        except ValueError:
            continue
        metrics = common.read_json(metrics_path)
        if not {"train", "test"} <= set((metrics.get("splits") or {})):
            continue
        candidate = ConditionData(
            name=path.name, bits=bits, run_dir=path, metrics=metrics,
        )
        current = by_bits.get(bits)
        if current is None or path.name == factor.condition_for_bits(bits):
            by_bits[bits] = candidate
    if requested:
        missing = requested - {
            item.name for item in by_bits.values()
        }
        common.require(not missing, f"conditions not found: {sorted(missing)}")
    return by_bits


def _common_turn_ids(
    cells: Sequence[ConditionData],
    split: str,
    metric: str,
) -> List[str]:
    sets: Optional[set[str]] = None
    for cell in cells:
        ids = set(_per_turn_values(cell.metrics, split, metric))
        sets = ids if sets is None else sets & ids
    return sorted(sets or set())


def _bootstrap_ci(
    values: Sequence[float],
    *,
    n_bootstrap: int,
    seed: int,
) -> Optional[List[float]]:
    if len(values) < 2:
        return None
    rng = np.random.default_rng(seed)
    matrix = np.asarray(values, dtype=np.float64)
    indices = rng.integers(0, matrix.size, size=(n_bootstrap, matrix.size))
    means = matrix[indices].mean(axis=1)
    return [
        float(np.percentile(means, 2.5)),
        float(np.percentile(means, 97.5)),
    ]


def _effect_seed(label: str, base_seed: int) -> int:
    digest = hashlib.sha256(label.encode("utf-8")).digest()
    return base_seed + int.from_bytes(digest[:4], "big") % 1_000_000


def _estimate_turn_effect(
    cells_on: Sequence[ConditionData],
    cells_off: Sequence[ConditionData],
    *,
    split: str,
    metric: str,
) -> Tuple[Optional[float], Optional[List[float]], int]:
    all_cells = list(cells_on) + list(cells_off)
    if not cells_on or not cells_off:
        return None, None, 0
    turn_ids = _common_turn_ids(all_cells, split, metric)
    effects: List[float] = []
    for turn_id in turn_ids:
        on_values = [
            _per_turn_values(cell.metrics, split, metric)[turn_id]
            for cell in cells_on
        ]
        off_values = [
            _per_turn_values(cell.metrics, split, metric)[turn_id]
            for cell in cells_off
        ]
        effects.append(
            float(np.mean(on_values) - np.mean(off_values))
        )
    if not effects:
        return None, None, 0
    return float(np.mean(effects)), None, len(effects)


def main_effect(
    conditions: Mapping[str, ConditionData],
    factor_name: str,
    metric: str,
    *,
    split: str,
    n_bootstrap: int,
    seed: int,
    isolation: bool = False,
) -> Optional[Dict[str, Any]]:
    index = FACTOR_INDEX[factor_name]
    if isolation:
        bits_on = ["0", "0", "0", "0"]
        bits_on[index] = "1"
        on = [
            cell for bits in ("".join(bits_on),)
            if (cell := conditions.get(bits)) is not None
        ]
        off = [
            cell for bits in ("0000",)
            if (cell := conditions.get(bits)) is not None
        ]
    else:
        on = [cell for cell in conditions.values()
              if cell.bits[index] == "1"]
        off = [cell for cell in conditions.values()
               if cell.bits[index] == "0"]
    if not on or not off:
        return None
    if metric in TURN_METRICS:
        estimate, _ci, n_turns = _estimate_turn_effect(
            on, off, split=split, metric=metric,
        )
        if estimate is None:
            return None
        effects: List[float] = []
        turn_ids = _common_turn_ids(on + off, split, metric)
        for turn_id in turn_ids:
            on_values = [
                _per_turn_values(cell.metrics, split, metric)[turn_id]
                for cell in on
            ]
            off_values = [
                _per_turn_values(cell.metrics, split, metric)[turn_id]
                for cell in off
            ]
            effects.append(float(np.mean(on_values) - np.mean(off_values)))
        ci = _bootstrap_ci(
            effects, n_bootstrap=n_bootstrap,
            seed=_effect_seed(f"ME:{factor_name}:{metric}:{split}", seed),
        )
        return {
            "estimate": estimate,
            "ci95": ci,
            "n_turns": n_turns,
            "n_cells_on": len(on),
            "n_cells_off": len(off),
        }
    on_values = [
        value for cell in on
        if (value := _condition_value(cell.metrics, split, metric))
        is not None
    ]
    off_values = [
        value for cell in off
        if (value := _condition_value(cell.metrics, split, metric))
        is not None
    ]
    if not on_values or not off_values:
        return None
    return {
        "estimate": float(np.mean(on_values) - np.mean(off_values)),
        "ci95": None,
        "n_turns": None,
        "n_cells_on": len(on_values),
        "n_cells_off": len(off_values),
        "note": "condition-level metric; paired turn bootstrap not defined",
    }


def interaction_effect(
    conditions: Mapping[str, ConditionData],
    pair: Tuple[str, str],
    metric: str,
    *,
    split: str,
    n_bootstrap: int,
    seed: int,
) -> Optional[Dict[str, Any]]:
    first, second = (FACTOR_INDEX[name] for name in pair)
    cells: Dict[str, ConditionData] = {}
    for left, right, prefix in (
        ("0", "0", "0000"),
        ("1", "0", ""),
        ("0", "1", ""),
        ("1", "1", ""),
    ):
        bits = ["0", "0", "0", "0"]
        bits[first] = left
        bits[second] = right
        cell = conditions.get("".join(bits))
        if cell is None:
            return None
        cells[f"{left}{right}"] = cell
    if metric in TURN_METRICS:
        turn_ids = _common_turn_ids(list(cells.values()), split, metric)
        effects: List[float] = []
        for turn_id in turn_ids:
            values = {
                key: _per_turn_values(cell.metrics, split, metric)[turn_id]
                for key, cell in cells.items()
            }
            effects.append(
                values["11"] - values["10"] - values["01"] + values["00"]
            )
        if not effects:
            return None
        estimate = float(np.mean(effects))
        ci = _bootstrap_ci(
            effects, n_bootstrap=n_bootstrap,
            seed=_effect_seed(
                f"IE:{pair[0]}{pair[1]}:{metric}:{split}", seed
            ),
        )
        return {
            "estimate": estimate,
            "ci95": ci,
            "n_turns": len(effects),
        }
    values: Dict[str, float] = {}
    for key, cell in cells.items():
        value = _condition_value(cell.metrics, split, metric)
        if value is None:
            return None
        values[key] = value
    return {
        "estimate": values["11"] - values["10"] - values["01"] + values["00"],
        "ci95": None,
        "n_turns": None,
        "note": "condition-level metric; paired turn bootstrap not defined",
    }


def ranked_single_factor_lift(
    conditions: Mapping[str, ConditionData],
    *,
    split: str = "test",
) -> List[Dict[str, Any]]:
    baseline = conditions.get("0000")
    if baseline is None:
        return []
    rows: List[Dict[str, Any]] = []
    for factor_name in FACTORS:
        bits = ["0", "0", "0", "0"]
        bits[FACTOR_INDEX[factor_name]] = "1"
        cell = conditions.get("".join(bits))
        if cell is None:
            continue
        row: Dict[str, Any] = {
            "factor": factor_name,
            "condition": cell.name,
            "bits": cell.bits,
        }
        for metric in METRICS:
            base = _condition_value(baseline.metrics, split, metric)
            after = _condition_value(cell.metrics, split, metric)
            row[metric] = (
                None if base is None or after is None
                else float(after - base)
            )
        base_length = _condition_value(
            baseline.metrics, split, "length_ratio"
        )
        after_length = _condition_value(cell.metrics, split, "length_ratio")
        row["length_ratio"] = (
            None if base_length is None or after_length is None
            else float(after_length - base_length)
        )
        train = {
            metric: (
                None
                if _condition_value(baseline.metrics, "train", metric) is None
                or _condition_value(cell.metrics, "train", metric) is None
                else float(
                    _condition_value(cell.metrics, "train", metric)
                    - _condition_value(baseline.metrics, "train", metric)
                )
            )
            for metric in METRICS
        }
        train["length_ratio"] = (
            None
            if _condition_value(baseline.metrics, "train", "length_ratio") is None
            or _condition_value(cell.metrics, "train", "length_ratio") is None
            else float(
                _condition_value(cell.metrics, "train", "length_ratio")
                - _condition_value(baseline.metrics, "train", "length_ratio")
            )
        )
        row["train"] = train
        row["rank_score"] = float(np.mean([
            value for value in (
                row.get("sim_target"),
                train.get("sim_target"),
            ) if value is not None
        ]))
        rows.append(row)
    rows.sort(key=lambda item: item["rank_score"], reverse=True)
    for rank, row in enumerate(rows, start=1):
        row["rank"] = rank
    return rows


def analyze(
    conditions: Mapping[str, ConditionData],
    *,
    n_bootstrap: int = 2000,
    seed: int = 20230510,
) -> Dict[str, Any]:
    phase1_cells = {"0000", "1000", "0100", "0010", "0001"}
    isolation = set(conditions) <= phase1_cells
    splits: Dict[str, Any] = {}
    for split in ("train", "test"):
        main_effects: Dict[str, Any] = {}
        for factor_name in FACTORS:
            main_effects[factor_name] = {}
            for metric in METRICS:
                effect = main_effect(
                    conditions, factor_name, metric, split=split,
                    n_bootstrap=n_bootstrap, seed=seed,
                    isolation=isolation,
                )
                if effect is not None:
                    main_effects[factor_name][metric] = effect
        interactions: Dict[str, Any] = {}
        for pair in PAIRS:
            key = f"{pair[0]}*{pair[1]}"
            interactions[key] = {}
            for metric in METRICS:
                effect = interaction_effect(
                    conditions, pair, metric, split=split,
                    n_bootstrap=n_bootstrap, seed=seed,
                )
                if effect is not None:
                    interactions[key][metric] = effect
        splits[split] = {
            "main_effects": main_effects,
            "interactions": interactions,
        }
    return {
        "schema_version": "factorial-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "analysis_mode": (
            "phase1_isolation" if isolation
            else "full_or_partial_factorial"
        ),
        "cutoff_date": factor.CUTOFF_DATE,
        "metrics": list(METRICS),
        "factors": list(FACTORS),
        "conditions": [
            {
                "condition": cell.name,
                "bits": cell.bits,
                "run_dir": str(cell.run_dir),
            }
            for cell in sorted(conditions.values(), key=lambda c: c.bits)
        ],
        "missing_conditions": [
            factor.condition_for_bits(f"{value:04b}")
            for value in range(16)
            if f"{value:04b}" not in conditions
        ],
        "ranked_single_factor_lift": ranked_single_factor_lift(conditions),
        "splits": splits,
    }


def _fmt(value: Optional[float], digits: int = 4) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "—"
    return f"{value:+.{digits}f}"


def _fmt_plain(value: Optional[float], digits: int = 4) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "—"
    return f"{value:.{digits}f}"


def _stars(effect: Optional[Mapping[str, Any]]) -> str:
    if not effect:
        return ""
    ci = effect.get("ci95")
    if not ci:
        return ""
    return "*" if (ci[0] > 0 or ci[1] < 0) else "ns"


def lift_markdown(rows: Sequence[Mapping[str, Any]]) -> List[str]:
    lines = [
        "## Ranked single-factor lift vs P0",
        "",
        "Ranked by the mean train/test `Sim_target` lift.",
        "",
        "| Rank | Factor | Condition | Sim_target (test) | Sim_target (train) | "
        "Delta_gain | Cos_residual | Mech_F1 | Centroid sep | Stylometry | "
        "Length_ratio |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['rank']} | {row['factor']} | `{row['condition']}` | "
            f"{_fmt(row.get('sim_target'))} | "
            f"{_fmt((row.get('train') or {}).get('sim_target'))} | "
            f"{_fmt(row.get('delta_gain'))} | "
            f"{_fmt(row.get('cos_residual'))} | "
            f"{_fmt(row.get('mech_f1'))} | "
            f"{_fmt(row.get('speaker_centroid_separation'))} | "
            f"{_fmt(row.get('stylometry_fidelity'))} | "
            f"{_fmt(row.get('length_ratio'))} |"
        )
    lines.extend([
        "",
        "`Length_ratio` is shown because the M factor's ERT word budgets "
        "deliberately shorten answers; a Sim_target gain that coincides with "
        "a large negative Length_ratio shift is not a pure style gain.",
        "",
    ])
    return lines


def main_effect_markdown(result: Mapping[str, Any],
                         split: str) -> List[str]:
    isolation = result.get("analysis_mode") == "phase1_isolation"
    lines = [
        f"## Main effects — {split}",
        "",
        (
            "Phase-1 isolation: each estimate is the single-factor cell "
            "minus P0."
            if isolation else
            "Factorial main effect: mean(condition | factor=1) − "
            "mean(factor=0) over the available grid cells."
        ),
        "`*` marks a paired-bootstrap 95% CI that excludes zero.",
        "",
        "| Factor | Metric | Estimate | 95% CI | Turns | Cells on/off |",
        "|---|---|---:|---|---:|---|",
    ]
    for factor_name in FACTORS:
        for metric in METRICS:
            effect = (result["splits"][split]["main_effects"]
                      .get(factor_name, {}).get(metric))
            if not effect:
                continue
            ci = effect.get("ci95")
            ci_text = (
                f"[{_fmt(ci[0])}, {_fmt(ci[1])}]" if ci else "—"
            )
            lines.append(
                f"| {factor_name} | {METRIC_LABELS[metric]} | "
                f"{_fmt(effect['estimate'])} | {ci_text} | "
                f"{effect.get('n_turns') or '—'} | "
                f"{effect.get('n_cells_on')}/{effect.get('n_cells_off')} |"
            )
    lines.append("")
    return lines


def interaction_markdown(result: Mapping[str, Any],
                         split: str) -> List[str]:
    lines = [
        f"## Two-way interactions — {split}",
        "",
        "Interaction = (11 − 10 − 01 + 00); `*` marks a paired-bootstrap "
        "95% CI that excludes zero. Blank entries are cells the loaded grid "
        "cannot identify.",
        "",
        "| Pair | Metric | Estimate | 95% CI |",
        "|---|---|---:|---|",
    ]
    for pair in PAIRS:
        key = f"{pair[0]}*{pair[1]}"
        for metric in METRICS:
            effect = (result["splits"][split]["interactions"]
                      .get(key, {}).get(metric))
            if not effect:
                lines.append(
                    f"| {key} | {METRIC_LABELS[metric]} | — | — |"
                )
                continue
            ci = effect.get("ci95")
            ci_text = (
                f"[{_fmt(ci[0])}, {_fmt(ci[1])}]" if ci else "—"
            )
            lines.append(
                f"| {key} | {METRIC_LABELS[metric]} | "
                f"{_fmt(effect['estimate'])} | {ci_text} |"
            )
    lines.append("")
    return lines


def summary_markdown(result: Mapping[str, Any], split: str) -> str:
    lines = [
        "# ARSM factorial analysis",
        "",
        f"- Conditions loaded: **{len(result['conditions'])} / 16**",
        f"- Analysis mode: `{result.get('analysis_mode')}`",
        f"- Missing cells: {', '.join(result['missing_conditions']) or 'none'}",
        f"- Primary split: `{split}`",
        f"- Bootstrap: paired over turn ids (95% percentile CI)",
        "",
    ]
    lines.extend(lift_markdown(result["ranked_single_factor_lift"]))
    lines.extend(main_effect_markdown(result, split))
    lines.extend(interaction_markdown(result, split))
    return "\n".join(lines).rstrip() + "\n"


def _matplotlib():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def render_interaction_heatmap(
    result: Mapping[str, Any],
    path: Path,
    *,
    split: str = "test",
) -> Path:
    plt = _matplotlib()
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 12,
        "figure.titlesize": 16,
        "savefig.dpi": PRESENTATION_DPI,
    })
    figure, axis = plt.subplots(figsize=PRESENTATION_FIGSIZE)
    rows = [f"{pair[0]}×{pair[1]}" for pair in PAIRS]
    columns = [METRIC_LABELS[metric] for metric in METRICS]
    values = np.full((len(PAIRS), len(METRICS)), np.nan)
    stars: List[List[str]] = [["" for _ in METRICS] for _ in PAIRS]
    for row_index, pair in enumerate(PAIRS):
        key = f"{pair[0]}*{pair[1]}"
        for column_index, metric in enumerate(METRICS):
            effect = (result["splits"][split]["interactions"]
                      .get(key, {}).get(metric))
            if not effect:
                continue
            values[row_index, column_index] = float(effect["estimate"])
            stars[row_index][column_index] = _stars(effect)
    column_scale = np.ones(len(METRICS), dtype=np.float64)
    for column_index in range(len(METRICS)):
        column = values[:, column_index]
        finite = column[np.isfinite(column)]
        if finite.size:
            column_scale[column_index] = max(
                float(np.max(np.abs(finite))), 1e-9
            )
    scaled = values / column_scale[np.newaxis, :]
    image = axis.imshow(
        scaled, cmap="RdBu_r", vmin=-1.0, vmax=1.0, aspect="auto",
    )
    axis.set_xticks(np.arange(len(columns)))
    axis.set_xticklabels(columns, rotation=22, ha="right", fontsize=8)
    axis.set_yticks(np.arange(len(rows)))
    axis.set_yticklabels(rows, fontsize=8.5)
    axis.set_title(
        f"Two-way interaction effects ({split}) — annotations in metric "
        "units, colour normalized per metric column"
    )
    for row_index in range(len(PAIRS)):
        for column_index in range(len(METRICS)):
            value = values[row_index, column_index]
            if not np.isfinite(value):
                axis.text(
                    column_index, row_index, "n/a", ha="center",
                    va="center", fontsize=7, color="#78909C",
                )
                continue
            text_color = (
                "white" if abs(scaled[row_index, column_index]) > 0.55
                else "#212121"
            )
            label = f"{value:+.3f}"
            if stars[row_index][column_index]:
                label += "\n" + stars[row_index][column_index]
            axis.text(
                column_index, row_index, label, ha="center", va="center",
                fontsize=7.1, color=text_color, fontweight="bold",
            )
    colorbar = figure.colorbar(image, ax=axis, fraction=0.025, pad=0.02)
    colorbar.set_label("Interaction estimate (column-normalized)", fontsize=8)
    colorbar.ax.tick_params(labelsize=7)
    missing_double = any(
        not result["splits"][split]["interactions"].get(
            f"{pair[0]}*{pair[1]}", {}
        )
        for pair in PAIRS
    )
    note = (
        "Phase-1 grid lacks the double-on cells: run `--grid-mode full_grid` "
        "for the remaining 11 cells to identify interactions."
        if missing_double else
        "All 16 cells present; each interaction is identified from its 2×2."
    )
    figure.text(0.5, 0.035, note, ha="center", fontsize=9, color="#455A64")
    figure.suptitle(
        "ARSM factorial interaction heatmap", fontsize=16, fontweight="bold",
    )
    figure.tight_layout(rect=(0, 0.06, 1, 0.94))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=PRESENTATION_DPI)
    plt.close(figure)
    return path


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, default=common.RUNS_DIR)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--split", choices=("train", "test"), default="test")
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20230510)
    parser.add_argument("--conditions", nargs="+", default=None)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    try:
        conditions = load_conditions(
            args.runs_dir, names=args.conditions,
        )
        common.require(conditions, "no factorial conditions found")
        result = analyze(
            conditions, n_bootstrap=args.bootstrap, seed=args.seed,
        )
        out_dir = Path(args.out_dir or args.runs_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        # The test split keeps the canonical names; train gets a suffix so
        # the two requested analyses can coexist without overwriting.
        suffix = "" if args.split == "test" else f"_{args.split}"
        json_path = out_dir / f"factorial_analysis{suffix}.json"
        common.write_json(json_path, result)
        summary_path = out_dir / f"FACTORIAL_SUMMARY{suffix}.md"
        summary_path.write_text(
            summary_markdown(result, args.split), encoding="utf-8",
        )
        heatmap_path = render_interaction_heatmap(
            result,
            out_dir / f"factorial_interaction_heatmap{suffix}.png",
            split=args.split,
        )
    except (common.PipelineError, ValueError) as exc:
        print(f"factorial analysis failed: {exc}", file=sys.stderr)
        return 1
    if not args.quiet:
        print(summary_markdown(result, args.split))
        print(f"analysis: {json_path}")
        print(f"summary:  {summary_path}")
        print(f"heatmap:  {heatmap_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
