"""Tests for the unified ARSM raw Q&A audit exporter."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
NOTES_DIR = (
    REPO_ROOT / "data" / "temporal_cutoff_20230509" / "data" / "users"
    / "Panos" / "projects" / "00.basline_experiment" / "notes"
)
COMMON_PATH = NOTES_DIR / "debate_pipeline_common.py"
COMPOSER_PATH = NOTES_DIR / "debate_factor_composer.py"
EXPORTER_PATH = NOTES_DIR / "build_grid_raw_qa_log.py"

pytestmark = pytest.mark.skipif(
    not (COMMON_PATH.is_file() and COMPOSER_PATH.is_file()
         and EXPORTER_PATH.is_file()),
    reason="ERT raw Q&A exporter is not present in this checkout",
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
    _load_module("debate_pipeline_common", COMMON_PATH)
    composer = _load_module("debate_factor_composer", COMPOSER_PATH)
    exporter = _load_module("build_grid_raw_qa_log", EXPORTER_PATH)
    return composer, exporter


def _prediction(condition: str, split: str, **overrides) -> dict:
    row = {
        "condition": condition,
        "split": split,
        "turn_id": "ert2023_r01_t002",
        "round": 1,
        "theme": "Economy",
        "turn_type": "primary",
        "stratum": "qa",
        "speaker_el": "Κυριάκος Μητσοτάκης",
        "cutoff_agent_id": "kyriakos_mitsotakis_agent",
        "journalist": "Σία Κοσιώνη",
        "prompt_el": "Πώς θα μειώσετε τις τιμές;",
        "generated_el": "Η απάντηση είναι συγκεκριμένη.",
        "ground_truth_el": "Η ανθρώπινη απάντηση.",
        "system_prompt": "SYSTEM",
        "user_prompt": "Πώς θα μειώσετε τις τιμές;",
        "model": "fake-model",
        "temperature": 0.35,
        "max_tokens": 512,
        "seed": 20230510,
        "rag_enabled": False,
        "rag_used": False,
        "rag_reason": "ablation_no_rag",
        "retrieved_chunk_ids": [],
        "prior_round_turns_used": [],
        "elapsed_ms": 12,
        "attempts": 1,
        "generated_word_count": 4,
        "ground_truth_word_count": 3,
    }
    row.update(overrides)
    return row


def _metrics(condition: str, split: str) -> dict:
    return {
        "condition": condition,
        "splits": {
            split: {
                "per_turn": [
                    {
                        "turn_id": "ert2023_r01_t002",
                        "sim_target": 0.61,
                        "sim_question": 0.72,
                        "delta_gain": -0.11,
                        "cos_residual": 0.45,
                        "mech_f1": 0.20,
                        "length_ratio": 0.9,
                    }
                ]
            }
        },
    }


def _write(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(payload, list):
        text = "".join(
            json.dumps(row) + "\n" for row in payload
        )
    else:
        text = json.dumps(payload)
    path.write_text(text, encoding="utf-8")


def test_export_backfills_raw_qa_prompts_metrics_and_scores(
    tmp_path, modules
):
    composer, exporter = modules
    runs = tmp_path / "runs"
    p0 = runs / "P0_lean_baseline"
    _write(p0 / "predictions_train.jsonl", [_prediction(
        "P0_lean_baseline", "train"
    )])
    _write(p0 / "eval_metrics.json", _metrics("P0_lean_baseline", "train"))

    rag = runs / "G_1100"
    rag_context = (
        'ΑΝΑΚΤΗΜΕΝΑ ΤΕΚΜΗΡΙΑ:\n'
        '1. [πηγή: Οικονομία · 2022-01-01] "πρώτο τεκμήριο"\n'
        '2. [πηγή: Ενέργεια · 2022-02-02] "δεύτερο τεκμήριο"\n'
    )
    _write(rag / "predictions_test.jsonl", [_prediction(
        "G_1100", "test",
        system_prompt="SYSTEM WITH RAG",
        user_prompt="Πώς θα μειώσετε τις τιμές;",
        rag_enabled=True,
        rag_used=True,
        rag_reason="rag_retrieved",
        rag_query="τιμές τρόφιμα",
        retrieved_chunk_ids=["grpar-a", "grpar-b"],
        rag_context=rag_context,
        prior_round_turns_used=["ert2023_r01_t001"],
    )])
    _write(rag / "eval_metrics.json", _metrics("G_1100", "test"))

    telemetry = tmp_path / "rag_nlp.jsonl"
    telemetry.write_text(
        json.dumps({
            "event": "persona_memory_retrieval",
            "data": {
                "agent_id": "kyriakos_mitsotakis_agent",
                "query": "Πώς θα μειώσετε τις τιμές;",
                "retrieval_query": "τιμές τρόφιμα",
                "chunk_ids": ["grpar-a", "grpar-b"],
                "scores": [0.71, 0.63],
            },
        }) + "\n",
        encoding="utf-8",
    )

    index = exporter.export_raw_qa_log(
        runs, telemetry_paths=[telemetry],
    )
    assert index["record_count"] == 2
    assert index["condition_count"] == 2
    assert index["log_sha256"]
    rows = [
        json.loads(line) for line in (
            runs / "grid_analysis" / "all_cells_raw_qa_log.jsonl"
        ).read_text(encoding="utf-8").splitlines()
    ]
    by_cell = {row["arsm_cell"]: row for row in rows}
    assert set(by_cell) == {"G_0000", "G_1100"}

    p0_row = by_cell["G_0000"]
    assert p0_row["condition"] == "P0_lean_baseline"
    assert p0_row["factors"] == {
        "A": False, "R": False, "S": False, "M": False,
    }
    assert p0_row["question_raw_el"] == "Πώς θα μειώσετε τις τιμές;"
    assert p0_row["answer_generated_el"] == "Η απάντηση είναι συγκεκριμένη."
    assert p0_row["answer_ground_truth_el"] == "Η ανθρώπινη απάντηση."
    assert p0_row["system_prompt_rendered"] == "SYSTEM"
    assert p0_row["user_prompt_rendered"] == "Πώς θα μειώσετε τις τιμές;"
    assert p0_row["turn_metrics"]["sim_target"] == pytest.approx(0.61)
    assert p0_row["decoding"]["model"] == "fake-model"
    assert p0_row["rag_telemetry"]["enabled"] is False

    rag_row = by_cell["G_1100"]
    assert rag_row["factors"] == {
        "A": True, "R": True, "S": False, "M": False,
    }
    assert rag_row["system_prompt_rendered"] == "SYSTEM WITH RAG"
    assert rag_row["rag_telemetry"]["scores"] == [0.71, 0.63]
    assert rag_row["rag_telemetry"]["chunk_texts_injected"] == [
        "πρώτο τεκμήριο", "δεύτερο τεκμήριο",
    ]
    assert rag_row["rag_telemetry"]["distilled_query"] == "τιμές τρόφιμα"
    assert rag_row["prior_round_turns_used"] == ["ert2023_r01_t001"]
    assert rag_row["turn_metrics"]["mech_f1"] == pytest.approx(0.20)

    # Each cell also has its own self-contained audit stream.
    cell_rows = [
        json.loads(line) for line in (
            rag / "raw_qa_log.jsonl"
        ).read_text(encoding="utf-8").splitlines()
    ]
    assert len(cell_rows) == 1
    assert cell_rows[0]["record_id"] == "G_1100:test:ert2023_r01_t002"


def test_export_is_idempotent_and_preserves_new_fields(tmp_path, modules):
    composer, exporter = modules
    runs = tmp_path / "runs"
    run = runs / "G_1111"
    row = _prediction(
        "G_1111", "train",
        arsm_cell="G_1111",
        factors={"A": True, "R": True, "S": True, "M": True},
        question_raw_el="Q raw",
        answer_generated_el="A generated",
        answer_ground_truth_el="A truth",
        system_prompt_rendered="S rendered",
        user_prompt_rendered="U rendered",
        rag_chunk_scores=[0.9],
        rag_chunk_texts_injected=["chunk text"],
        rag_telemetry={
            "enabled": True, "used": True, "reason": "rag_retrieved",
            "distilled_query": "q", "chunk_ids": ["id"],
            "scores": [0.9], "chunk_texts_injected": ["chunk text"],
        },
        decoding={
            "model": "m", "temperature": 0.35, "max_tokens": 512,
            "seed": 20230510,
        },
    )
    row["retrieved_chunk_ids"] = ["id"]
    _write(run / "predictions_train.jsonl", [row])
    _write(run / "eval_metrics.json", _metrics("G_1111", "train"))
    first = exporter.export_raw_qa_log(runs, telemetry_paths=[])
    second = exporter.export_raw_qa_log(runs, telemetry_paths=[])
    assert first["record_count"] == 1
    assert second["record_count"] == 1
    rows = [
        json.loads(line) for line in (
            runs / "grid_analysis" / "all_cells_raw_qa_log.jsonl"
        ).read_text(encoding="utf-8").splitlines()
    ]
    assert len(rows) == 1
    assert rows[0]["question_raw_el"] == "Q raw"
    assert rows[0]["system_prompt_rendered"] == "S rendered"
    assert rows[0]["rag_telemetry"]["scores"] == [0.9]
