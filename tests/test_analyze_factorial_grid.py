"""Tests for the ARSM factorial main-effect / interaction analyzer."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
NOTES_DIR = (
    REPO_ROOT / "data" / "temporal_cutoff_20230509" / "data" / "users"
    / "Panos" / "projects" / "00.basline_experiment" / "notes"
)
COMMON_PATH = NOTES_DIR / "debate_pipeline_common.py"
COMPOSER_PATH = NOTES_DIR / "debate_factor_composer.py"
ANALYZER_PATH = NOTES_DIR / "analyze_factorial_grid.py"

pytestmark = pytest.mark.skipif(
    not (COMMON_PATH.is_file() and COMPOSER_PATH.is_file()
         and ANALYZER_PATH.is_file()),
    reason="ERT factorial analyzer is not present in this checkout",
)

if str(NOTES_DIR) not in sys.path:
    sys.path.insert(0, str(NOTES_DIR))


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def modules():
    common = _load_module("debate_pipeline_common", COMMON_PATH)
    composer = _load_module("debate_factor_composer", COMPOSER_PATH)
    analyzer = _load_module("analyze_factorial_grid", ANALYZER_PATH)
    return common, composer, analyzer


TURNS = [f"turn{i:02d}" for i in range(8)]


def _bits(value: int) -> str:
    return f"{value:04b}"


def _factor_values(bits: str) -> dict:
    A, R, S, M = (int(char) for char in bits)
    sim_target = (
        0.50 + 0.10 * A + 0.02 * R + 0.03 * S + 0.01 * M
        + 0.05 * (A * R) + 0.02 * (S * M)
    )
    centroid = 0.20 + 0.03 * A + 0.01 * R + 0.005 * S + 0.004 * M
    return {
        "sim_target": sim_target,
        "delta_gain": -0.08 + 0.04 * A + 0.01 * R,
        "cos_residual": 0.46 + 0.02 * A + 0.01 * S,
        "mech_f1": 0.18 + 0.03 * A + 0.02 * R + 0.01 * M,
        "speaker_centroid_separation": centroid,
    }


def _eval_metrics(condition: str) -> dict:
    values = _factor_values(condition)
    splits = {}
    for split in ("train", "test"):
        per_turn = []
        for index, turn_id in enumerate(TURNS):
            offset = index * 0.001
            per_turn.append({
                "turn_id": turn_id,
                "sim_target": values["sim_target"] + offset,
                "delta_gain": values["delta_gain"] + offset,
                "cos_residual": values["cos_residual"] + offset,
                "mech_f1": values["mech_f1"] + offset,
                "stylometry": {
                    "abs_diff": {
                        "mean_sentence_words": 0.0,
                        "question_rate_per_1k": 0.0,
                        "first_person_rate": 0.0,
                    },
                    "ground_truth": {
                        "mean_sentence_words": 18.0,
                        "question_rate_per_1k": 2.0,
                        "first_person_rate": 10.0,
                    },
                },
            })
        splits[split] = {
            "per_turn": per_turn,
            "metrics": {
                key: {"mean": value}
                for key, value in values.items()
                if key != "speaker_centroid_separation"
            },
            "centroid_separation": {
                "speaker_centroids": values[
                    "speaker_centroid_separation"
                ],
            },
            "stylometry": {
                "mean_sentence_words": {
                    "ground_truth_mean": 18.0, "mae": 0.0,
                },
                "question_rate_per_1k": {
                    "ground_truth_mean": 2.0, "mae": 0.0,
                },
                "first_person_rate": {
                    "ground_truth_mean": 10.0, "mae": 0.0,
                },
            },
        }
    return {
        "condition": condition,
        "splits": splits,
        "reproducibility": {},
    }


def _write_runs(root: Path, composer, bits_list):
    runs = root / "runs"
    for bits in bits_list:
        condition = composer.condition_for_bits(bits)
        run_dir = runs / condition
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "eval_metrics.json").write_text(
            json.dumps(_eval_metrics(bits)), encoding="utf-8",
        )
    return runs


def test_full_grid_recovers_known_main_and_interaction_effects(
    tmp_path, modules
):
    common, composer, analyzer = modules
    bits_list = [_bits(value) for value in range(16)]
    runs = _write_runs(tmp_path, composer, bits_list)
    conditions = analyzer.load_conditions(runs)
    assert len(conditions) == 16
    result = analyzer.analyze(conditions, n_bootstrap=200, seed=1)
    assert result["analysis_mode"] == "full_or_partial_factorial"
    assert result["missing_conditions"] == []

    test = result["splits"]["test"]
    assert test["main_effects"]["A"]["sim_target"]["estimate"] == (
        pytest.approx(0.125, abs=1e-9)
    )
    assert test["main_effects"]["R"]["sim_target"]["estimate"] == (
        pytest.approx(0.045, abs=1e-9)
    )
    assert test["interactions"]["A*R"]["sim_target"]["estimate"] == (
        pytest.approx(0.05, abs=1e-9)
    )
    assert test["interactions"]["S*M"]["sim_target"]["estimate"] == (
        pytest.approx(0.02, abs=1e-9)
    )
    interaction = test["interactions"]["A*R"]["sim_target"]
    assert interaction["ci95"] is not None
    assert interaction["ci95"][0] <= interaction["estimate"] <= (
        interaction["ci95"][1]
    )
    assert test["main_effects"]["A"]["speaker_centroid_separation"][
        "estimate"
    ] == pytest.approx(0.03, abs=1e-9)
    assert test["main_effects"]["A"][
        "speaker_centroid_separation"
    ]["ci95"] is None

    ranked = result["ranked_single_factor_lift"]
    assert [row["factor"] for row in ranked] == ["A", "S", "R", "M"]
    assert ranked[0]["rank"] == 1
    assert ranked[0]["sim_target"] == pytest.approx(0.10, abs=1e-9)


def test_phase1_grid_is_isolation_without_interactions(tmp_path, modules):
    common, composer, analyzer = modules
    bits_list = ["0000", "1000", "0100", "0010", "0001"]
    runs = _write_runs(tmp_path, composer, bits_list)
    conditions = analyzer.load_conditions(runs)
    assert len(conditions) == 5
    result = analyzer.analyze(conditions, n_bootstrap=100, seed=1)
    assert result["analysis_mode"] == "phase1_isolation"
    assert len(result["missing_conditions"]) == 11
    test = result["splits"]["test"]
    assert test["main_effects"]["A"]["sim_target"]["estimate"] == (
        pytest.approx(0.10, abs=1e-9)
    )
    assert test["main_effects"]["R"]["sim_target"]["estimate"] == (
        pytest.approx(0.02, abs=1e-9)
    )
    assert all(not pair for pair in test["interactions"].values())


def test_interaction_heatmap_is_presentation_sized(tmp_path, modules):
    common, composer, analyzer = modules
    bits_list = [_bits(value) for value in range(16)]
    runs = _write_runs(tmp_path, composer, bits_list)
    result = analyzer.analyze(
        analyzer.load_conditions(runs), n_bootstrap=50, seed=1,
    )
    path = analyzer.render_interaction_heatmap(
        result, tmp_path / "factorial_interaction_heatmap.png",
        split="test",
    )
    image = Image.open(path)
    assert image.size == (3200, 1800)
    assert image.info["dpi"][0] == pytest.approx(200, abs=0.1)


def test_summary_contains_ranked_lift_and_interactions(tmp_path, modules):
    common, composer, analyzer = modules
    bits_list = [_bits(value) for value in range(16)]
    runs = _write_runs(tmp_path, composer, bits_list)
    result = analyzer.analyze(
        analyzer.load_conditions(runs), n_bootstrap=50, seed=1,
    )
    text = analyzer.summary_markdown(result, "test")
    assert "Ranked single-factor lift vs P0" in text
    assert "Two-way interactions — test" in text
    assert "A*R" in text
    assert "phase1" not in text
