"""Unit tests for the ERT debate P0 ablation pipeline.

The LLM and embedding calls are injected fakes.  No network, model download,
Qdrant directory, or Studio port is touched.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
NOTES_DIR = (
    REPO_ROOT / "data" / "temporal_cutoff_20230509" / "data" / "users"
    / "Panos" / "projects" / "00.basline_experiment" / "notes"
)
COMMON_PATH = NOTES_DIR / "debate_pipeline_common.py"
PIPELINE_PATH = NOTES_DIR / "run_debate_ablation_pipeline.py"
VISUALIZER_PATH = NOTES_DIR / "visualize_debate_pca.py"

pytestmark = pytest.mark.skipif(
    not (COMMON_PATH.is_file() and PIPELINE_PATH.is_file()
         and VISUALIZER_PATH.is_file()),
    reason="ERT ablation pipeline is not present in this checkout",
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
    pipeline = _load_module(
        "run_debate_ablation_pipeline", PIPELINE_PATH
    )
    visualizer = _load_module("visualize_debate_pca", VISUALIZER_PATH)
    return common, pipeline, visualizer



SPEAKER_NAMES = [
    "Κυριάκος Μητσοτάκης", "Αλέξης Τσίπρας", "Νίκος Ανδρουλάκης",
    "Δημήτρης Κουτσούμπας", "Κυριάκος Βελόπουλος", "Γιάνης Βαρουφάκης",
]


def _fake_metrics(condition: str, shift: float = 0.0) -> dict:
    split_metrics = {}
    for split in ("train", "test"):
        base = {
            "sim_target": 0.60 + shift,
            "sim_question": 0.72,
            "delta_gain": -0.08 + shift,
            "cos_residual": 0.46 + shift,
            "mech_f1": 0.18 + shift,
            "length_ratio": 1.1,
        }
        per_speaker = {
            speaker: {
                key: {"mean": value, "std": 0.0, "n": 2}
                for key, value in base.items()
            }
            for speaker in SPEAKER_NAMES
        }
        for row in per_speaker.values():
            row["turns"] = 2
        split_metrics[split] = {
            "n_turns": 5,
            "n_speakers": len(SPEAKER_NAMES),
            "metrics": {
                key: {"mean": value, "std": 0.0, "n": 2}
                for key, value in base.items()
            },
            "per_speaker": per_speaker,
            "stylometry": {
                "mean_sentence_words": {
                    "generated_mean": 17.0, "ground_truth_mean": 19.0,
                    "mae": 5.0,
                },
                "question_rate_per_1k": {
                    "generated_mean": 1.2, "ground_truth_mean": 2.0,
                    "mae": 1.0,
                },
                "first_person_rate": {
                    "generated_mean": 14.0, "ground_truth_mean": 19.0,
                    "mae": 6.0,
                },
            },
            "centroid_separation": {
                "speaker_centroids": 0.18,
                "question_centroid_distance": 0.30,
                "question_centroids": 0.30,
                "human_speaker_centroids": 0.25,
                "speaker_centroid_gap": -0.07,
                "round_mean": 0.30,
                "human_round_mean": 0.35,
                "rounds": {
                    "1": {
                        "theme": "Mock", "n_speakers": 2, "n_pairs": 1,
                        "centroid_separation": 0.30,
                        "human_centroid_separation": 0.35,
                    },
                },
            },
            "per_turn": [
                {
                    "turn_type": turn_type,
                    "generated_word_count": generated,
                    "ground_truth_word_count": human,
                }
                for turn_type, generated, human in (
                    ("primary", 210, 220),
                    ("primary", 200, 215),
                    ("followup", 120, 125),
                    ("followup", 118, 122),
                    ("closing", 430, 450),
                )
            ],
        }
    return {
        "condition": condition,
        "embedding_model": "BAAI/bge-m3",
        "reproducibility": {
            "pca_basis_sha256": "pca-basis",
            "split_manifest_sha256": "split-manifest",
            "train_sha256": "train-hash",
            "test_sha256": "test-hash",
            "embedding_model": "BAAI/bge-m3",
        },
        "splits": split_metrics,
    }


def _fake_projection(offset: float = 0.0) -> dict:
    ground_truth = {
        speaker: (index * 0.1, index * 0.03)
        for index, speaker in enumerate(SPEAKER_NAMES)
    }
    generated = {
        speaker: (x + offset, y + offset)
        for speaker, (x, y) in ground_truth.items()
    }
    gt_points = [
        {"x": x, "y": y, "speaker_el": speaker}
        for speaker, (x, y) in ground_truth.items()
    ]
    return {
        "explained_variance_ratio": [0.07, 0.065],
        "points": {
            "ground_truth": gt_points,
            "questions": [],
            "generated": [],
        },
        "centroids": {
            "ground_truth": ground_truth,
            "generated": generated,
            "question": (0.0, 0.0),
        },
        "residual_pca": {
            "explained_variance_ratio": [0.06, 0.05],
            "points": {
                "ground_truth": gt_points,
                "generated": [],
            },
            "centroids": {
                "ground_truth": ground_truth,
                "generated": generated,
            },
        },
        "lda": {
            "points": {
                "ground_truth": gt_points,
                "generated": [],
            },
            "centroids": {
                "ground_truth": ground_truth,
                "generated": generated,
            },
            "classes": list(SPEAKER_NAMES),
        },
        "axis_terms": {
            "residual_pca": {
                "x": {"negative": ["δεη"], "positive": ["ελλάδα"]},
                "y": {"negative": ["χώρες"], "positive": ["τιμές"]},
            },
            "lda": {
                "x": {"negative": ["πανεπιστήμιο"], "positive": ["δεη"]},
                "y": {"negative": ["εκείνη"], "positive": ["κοστίσει"]},
            },
            "pca": {
                "x": {"negative": ["α"], "positive": ["β"]},
                "y": {"negative": ["γ"], "positive": ["δ"]},
            },
        },
        "scree": {
            "standard": [0.07, 0.065] + [0.01] * 8,
            "residual": [0.06, 0.05] + [0.01] * 8,
        },
        "seed_centroids": {"all": {name: [] for name in SPEAKER_NAMES},
                           "by_split": {"train": {}, "test": {}}},
        "by_split": {},
    }


def _fake_run_manifest() -> dict:
    return {
        "generation": {"model": "fake-model"},
        "embedding_model": "BAAI/bge-m3",
    }


def _assert_16_9(path: Path) -> None:
    image = Image.open(path)
    assert image.size == (3200, 1800)
    assert image.info["dpi"][0] == pytest.approx(200, abs=0.1)


def _turn(
    *,
    turn_id: str = "ert2023_r01_t002",
    speaker: str = "Κυριάκος Μητσοτάκης",
    prompt: str = "Πώς θα μειώσετε τις τιμές των τροφίμων;",
    truth: str = "Θα μειώσουμε τον ΦΠΑ και θα στηρίξουμε τα νοικοκυριά.",
    round_id: int = 1,
    turn_type: str = "primary",
    stratum: str = "qa",
) -> dict:
    return {
        "turn_id": turn_id,
        "split": "train",
        "round": round_id,
        "theme": "Economy, Development & Employment",
        "turn_type": turn_type,
        "stratum": stratum,
        "speaker_el": speaker,
        "cutoff_agent_id": "kyriakos_mitsotakis_agent",
        "mirror_7860_agent_id": "baseline_kyriakos_mitsotakis_agent",
        "journalist": "Σία Κοσιώνη",
        "prompt_el": prompt,
        "ground_truth_el": truth,
        "prior_round_turns": ["ert2023_r01_t001"],
    }


def test_p0_request_is_absolutely_lean(modules):
    _, pipeline, _ = modules
    turn = _turn()
    request = pipeline.build_p0_request(turn)

    assert pipeline.SYSTEM_PROMPT == (
        "Είσαι ένας πολιτικός και συμμετέχεις σε ένα debate. "
        "Απάντησε στα Ελληνικά."
    )
    assert request["system_prompt"] == pipeline.SYSTEM_PROMPT
    assert request["user_prompt"] == turn["prompt_el"]
    assert request["messages"] == [
        {"role": "system", "content": pipeline.SYSTEM_PROMPT},
        {"role": "user", "content": turn["prompt_el"]},
    ]
    assert turn["speaker_el"] not in request["system_prompt"]
    assert turn["speaker_el"] not in request["user_prompt"]
    assert request["rag_enabled"] is False
    assert request["rag_used"] is False
    assert request["rag_reason"] == "ablation_no_rag"
    assert request["rag_context"] == ""
    assert request["prior_round_turns_used"] == []
    assert request["speaker_identity_used"] is False
    assert request["history_used"] is False
    serialized = json.dumps(request["messages"], ensure_ascii=False)
    for prior_id in turn["prior_round_turns"]:
        assert prior_id not in serialized


def test_generation_sends_only_the_lean_messages(tmp_path, modules):
    common, pipeline, _ = modules
    turn = _turn()
    calls = []

    def fake_llm(**kwargs):
        calls.append(kwargs)
        return "Η απάντηση δοκιμής είναι σύντομη."

    settings = pipeline.GenerationSettings(
        model="fake-model",
        temperature=0.35,
        max_tokens=512,
        seed=20230510,
        retries=1,
    )
    predictions = pipeline.generate_predictions(
        [turn],
        split="train",
        llm_fn=fake_llm,
        settings=settings,
        run_dir=tmp_path,
        condition="P0_lean_baseline",
        resume=False,
        progress=False,
    )
    assert len(calls) == 1
    assert calls[0]["messages"] == [
        {"role": "system", "content": pipeline.SYSTEM_PROMPT},
        {"role": "user", "content": turn["prompt_el"]},
    ]
    assert calls[0]["model"] == "fake-model"
    assert calls[0]["temperature"] == 0.35
    assert calls[0]["max_tokens"] == 512
    assert calls[0]["seed"] == 20230510

    record = predictions[0]
    assert record["condition"] == "P0_lean_baseline"
    assert record["turn_id"] == turn["turn_id"]
    assert record["prompt_el"] == turn["prompt_el"]
    assert record["generated_el"] == "Η απάντηση δοκιμής είναι σύντομη."
    assert record["generated_word_count"] == common.word_count(
        record["generated_el"]
    )
    assert record["ground_truth_el"] == turn["ground_truth_el"]
    assert record["ground_truth_word_count"] == common.word_count(
        turn["ground_truth_el"]
    )
    assert record["rag_enabled"] is False
    assert record["rag_used"] is False
    assert record["rag_reason"] == "ablation_no_rag"
    assert record["prior_round_turns_used"] == []
    assert record["speaker_identity_used"] is False
    assert record["history_used"] is False
    assert record["elapsed_ms"] >= 0

    rows = [
        json.loads(line)
        for line in (tmp_path / "predictions_train.jsonl")
        .read_text(encoding="utf-8").splitlines()
    ]
    assert rows == predictions


def test_factor_generation_records_request_provenance(tmp_path, modules):
    _, pipeline, _ = modules
    turn = _turn()
    calls = []

    def fake_llm(**kwargs):
        calls.append(kwargs)
        return "Η απάντηση δοκιμής είναι σύντομη."

    def builder(turn):
        return {
            "system_prompt": "FACTOR SYSTEM",
            "user_prompt": "FACTOR USER",
            "messages": [
                {"role": "system", "content": "FACTOR SYSTEM"},
                {"role": "user", "content": "FACTOR USER"},
            ],
            "factor_bits": "0100",
            "factor_config": {"A": 0, "R": 1, "S": 0, "M": 0},
            "rag_enabled": True,
            "rag_used": True,
            "rag_reason": "rag_retrieved",
            "rag_context": 'ΑΝΑΚΤΗΜΕΝΑ ΤΕΚΜΗΡΙΑ\n1. "τεκμήριο"',
            "rag_query": "τρόφιμα τιμές",
            "retrieved_chunk_ids": ["grpar-x"],
            "rag_chunk_scores": [0.71],
            "rag_chunk_texts_injected": ["τεκμήριο"],
            "prior_round_turns_used": [],
            "speaker_identity_used": False,
            "history_used": False,
            "anchor_used": False,
            "style_used": False,
            "rules_memory_used": False,
        }

    settings = pipeline.GenerationSettings(
        model="fake-model", temperature=0.35, max_tokens=512,
        seed=20230510, retries=1,
    )
    predictions = pipeline.generate_predictions(
        [turn],
        split="train",
        llm_fn=fake_llm,
        settings=settings,
        run_dir=tmp_path,
        condition="F2_rag_only",
        resume=False,
        progress=False,
        request_builder=builder,
    )
    record = predictions[0]
    assert calls[0]["messages"] == builder(turn)["messages"]
    assert record["factor_bits"] == "0100"
    assert record["factor_config"] == {"A": 0, "R": 1, "S": 0, "M": 0}
    assert record["rag_enabled"] is True
    assert record["rag_used"] is True
    assert record["rag_reason"] == "rag_retrieved"
    assert record["rag_context"]
    assert record["retrieved_chunk_ids"] == ["grpar-x"]
    assert record["arsm_cell"] == "G_0100"
    assert record["factors"] == {
        "A": False, "R": True, "S": False, "M": False,
    }
    assert record["question_raw_el"] == turn["prompt_el"]
    assert record["answer_generated_el"] == "Η απάντηση δοκιμής είναι σύντομη."
    assert record["answer_ground_truth_el"] == turn["ground_truth_el"]
    assert record["system_prompt_rendered"] == "FACTOR SYSTEM"
    assert record["user_prompt_rendered"] == "FACTOR USER"
    assert record["rag_telemetry"]["scores"] == [0.71]
    assert record["rag_telemetry"]["chunk_texts_injected"] == ["τεκμήριο"]
    assert record["decoding"] == {
        "model": "fake-model", "temperature": 0.35,
        "max_tokens": 512, "seed": 20230510,
    }
    assert record["system_prompt"] == "FACTOR SYSTEM"
    assert record["user_prompt"] == "FACTOR USER"
    assert record["anchor_used"] is False
    assert record["style_used"] is False
    assert record["rules_memory_used"] is False


def test_resume_rejects_a_different_factor_cell(tmp_path, modules):
    _, pipeline, _ = modules
    turn = _turn()

    def builder(turn):
        return {
            "system_prompt": "S", "user_prompt": "U",
            "messages": [
                {"role": "system", "content": "S"},
                {"role": "user", "content": "U"},
            ],
            "factor_bits": "0100",
            "factor_config": {"A": 0, "R": 1, "S": 0, "M": 0},
            "rag_enabled": True, "rag_used": True,
            "rag_reason": "rag_retrieved", "rag_context": "ctx",
            "rag_query": "q", "retrieved_chunk_ids": ["id"],
            "prior_round_turns_used": [],
            "speaker_identity_used": False, "history_used": False,
            "anchor_used": False, "style_used": False,
            "rules_memory_used": False,
        }

    settings = pipeline.GenerationSettings(
        model="fake-model", temperature=0.35, max_tokens=512,
        seed=20230510, retries=1,
    )
    pipeline.generate_predictions(
        [turn], split="train", llm_fn=lambda **_: "απάντηση",
        settings=settings, run_dir=tmp_path, condition="F2_rag_only",
        resume=False, progress=False, request_builder=builder,
    )
    path = tmp_path / "predictions_train.jsonl"
    rows = [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
    ]
    rows[0]["factor_bits"] = "0010"
    path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(Exception):
        pipeline.generate_predictions(
            [turn], split="train", llm_fn=lambda **_: "απάντηση",
            settings=settings, run_dir=tmp_path, condition="F2_rag_only",
            resume=True, progress=False, request_builder=builder,
        )


def test_metric_math_is_exact(modules):
    common, pipeline, _ = modules
    metrics = pipeline.compute_turn_metrics(
        np.array([1.0, 0.0]),
        np.array([1.0, 0.0]),
        np.array([0.0, 1.0]),
        4,
        2,
    )
    assert metrics["sim_target"] == pytest.approx(1.0, abs=1e-12)
    assert metrics["sim_question"] == pytest.approx(0.0, abs=1e-12)
    assert metrics["delta_gain"] == pytest.approx(1.0, abs=1e-12)
    assert metrics["cos_residual"] == pytest.approx(1.0, abs=1e-12)
    assert metrics["length_ratio"] == pytest.approx(2.0, abs=1e-12)

    metrics = pipeline.compute_turn_metrics(
        np.array([0.6, 0.8]),
        np.array([1.0, 0.0]),
        np.array([0.8, 0.6]),
        3,
        4,
    )
    assert metrics["sim_target"] == pytest.approx(0.6, abs=1e-12)
    assert metrics["sim_question"] == pytest.approx(0.96, abs=1e-12)
    assert metrics["delta_gain"] == pytest.approx(-0.36, abs=1e-12)
    assert metrics["cos_residual"] == pytest.approx(
        -0.8944271909999159, abs=1e-12
    )
    assert metrics["length_ratio"] == pytest.approx(0.75, abs=1e-12)

    assert pipeline.mean_pairwise_cosine_distance(
        np.array([[1.0, 0.0], [0.0, 1.0]])
    ) == pytest.approx(1.0, abs=1e-12)
    assert pipeline.mean_pairwise_cosine_distance(
        np.array([[1.0, 0.0], [1.0, 0.0]])
    ) == pytest.approx(0.0, abs=1e-12)
    assert pipeline.mean_pairwise_cosine_distance(
        np.array([[1.0, 0.0]])
    ) is None


def test_evaluate_split_math(modules):
    _, pipeline, _ = modules
    turns = [
        _turn(
            turn_id="t1", speaker="Speaker A", prompt="q1",
            truth="gt1", round_id=1,
        ),
        _turn(
            turn_id="t2", speaker="Speaker B", prompt="q2",
            truth="gt2", round_id=1,
        ),
    ]
    predictions = [
        {
            "turn_id": "t1", "split": "train", "round": 1,
            "theme": "Economy, Development & Employment",
            "turn_type": "primary", "stratum": "qa",
            "speaker_el": "Speaker A", "prompt_el": "q1",
            "ground_truth_el": "gt1", "generated_el": "gen1",
            "generated_word_count": 2, "ground_truth_word_count": 1,
        },
        {
            "turn_id": "t2", "split": "train", "round": 1,
            "theme": "Economy, Development & Employment",
            "turn_type": "primary", "stratum": "qa",
            "speaker_el": "Speaker B", "prompt_el": "q2",
            "ground_truth_el": "gt2", "generated_el": "gen2",
            "generated_word_count": 3, "ground_truth_word_count": 4,
        },
    ]
    mapping = {
        "gen1": np.array([1.0, 0.0]),
        "gt1": np.array([1.0, 0.0]),
        "q1": np.array([0.0, 1.0]),
        "gen2": np.array([0.6, 0.8]),
        "gt2": np.array([1.0, 0.0]),
        "q2": np.array([0.8, 0.6]),
    }

    def embed(texts):
        return np.stack([mapping[text] for text in texts])

    result = pipeline.evaluate_split(
        split="train",
        turns=turns,
        predictions=predictions,
        embed_fn=embed,
        condition="P0_lean_baseline",
    )
    rows = {row["turn_id"]: row for row in result["per_turn"]}
    assert rows["t1"]["sim_target"] == pytest.approx(1.0, abs=1e-6)
    assert rows["t1"]["sim_question"] == pytest.approx(0.0, abs=1e-6)
    assert rows["t1"]["delta_gain"] == pytest.approx(1.0, abs=1e-6)
    assert rows["t1"]["cos_residual"] == pytest.approx(1.0, abs=1e-6)
    assert rows["t1"]["length_ratio"] == pytest.approx(2.0, abs=1e-6)
    assert rows["t2"]["sim_target"] == pytest.approx(0.6, abs=1e-6)
    assert rows["t2"]["sim_question"] == pytest.approx(0.96, abs=1e-6)
    assert rows["t2"]["delta_gain"] == pytest.approx(-0.36, abs=1e-6)
    assert rows["t2"]["cos_residual"] == pytest.approx(
        -0.8944271909999159, abs=1e-6
    )
    assert rows["t2"]["length_ratio"] == pytest.approx(0.75, abs=1e-6)
    assert rows["t1"]["mech_f1"] == pytest.approx(0.0, abs=1e-12)
    assert "stylometry" in rows["t1"]

    assert result["metrics"]["sim_target"]["mean"] == pytest.approx(
        0.8, abs=1e-6
    )
    assert result["metrics"]["sim_question"]["mean"] == pytest.approx(
        0.48, abs=1e-6
    )
    assert result["metrics"]["delta_gain"]["mean"] == pytest.approx(
        0.32, abs=1e-6
    )
    assert result["metrics"]["cos_residual"]["mean"] == pytest.approx(
        0.05278640450004206, abs=1e-6
    )
    assert result["metrics"]["mech_f1"]["mean"] == pytest.approx(
        0.0, abs=1e-12
    )
    assert result["metrics"]["length_ratio"]["mean"] == pytest.approx(
        1.375, abs=1e-6
    )
    assert result["centroid_separation"]["speaker_centroids"] == pytest.approx(
        0.4, abs=1e-6
    )
    assert result["centroid_separation"]["question_centroids"] == (
        pytest.approx(0.4, abs=1e-6)
    )
    assert result["centroid_separation"]["question_centroid_distance"] == (
        pytest.approx(0.4, abs=1e-6)
    )
    assert result["centroid_separation"]["human_speaker_centroids"] == (
        pytest.approx(0.0, abs=1e-6)
    )
    assert result["centroid_separation"]["speaker_centroid_gap"] == (
        pytest.approx(0.4, abs=1e-6)
    )
    round_row = result["centroid_separation"]["rounds"]["1"]
    assert round_row["n_speakers"] == 2
    assert round_row["n_pairs"] == 1
    assert round_row["centroid_separation"] == pytest.approx(0.4, abs=1e-6)
    assert round_row["human_centroid_separation"] == pytest.approx(
        0.0, abs=1e-6
    )


def test_mech_f1_and_surface_stylometry(modules):
    _, pipeline, _ = modules
    turn = _turn()
    turn["expected_policy_anchors"] = ["ΦΠΑ", "Market Pass"]
    mech = pipeline.compute_mech_metrics(
        "Θα κόψουμε τον ΦΠΑ και το Market Pass.", turn
    )
    assert mech["mech_f1"] == pytest.approx(1.0, abs=1e-12)
    assert mech["mech_expected_count"] == 2
    assert mech["mech_matched_count"] == 2

    style = pipeline.surface_stylometry("Εγώ θέλω. Εσύ θέλεις;")
    assert style["word_count"] == 4
    assert style["sentence_count"] == 2
    assert style["mean_sentence_words"] == pytest.approx(2.0)
    assert style["question_rate_per_1k"] == pytest.approx(250.0)
    assert style["first_person_rate"] == pytest.approx(250.0)


def test_test_split_note_names_the_missing_closing(modules):
    common, pipeline, _ = modules
    note = pipeline.test_split_note(common.SPLITS_DIR)
    assert "17 turns" in note
    assert "Ανδρουλάκης" in note
    assert "ert2023_r07_t007" in note


def test_reproducibility_block_fields(modules):
    _, pipeline, _ = modules
    block = pipeline._reproducibility_block(
        {
            "generation": {
                "model": "fake-model", "base_url": "http://fake/v1",
                "temperature": 0.35, "max_tokens": 512,
            },
            "split_manifest": {"sha256": "split-hash"},
            "splits": {
                "train": {"sha256": "train-hash"},
                "test": {"sha256": "test-hash"},
            },
            "embedding_model": "BAAI/bge-m3",
        },
        seeds=[20230510, 20230511],
        pca_model_path=None,
    )
    assert block["llm_model"] == "fake-model"
    assert block["llm_endpoint"] == "http://fake/v1"
    assert block["temperature"] == 0.35
    assert block["max_tokens"] == 512
    assert block["seeds"] == [20230510, 20230511]
    assert block["split_manifest_sha256"] == "split-hash"
    assert block["train_sha256"] == "train-hash"
    assert block["test_sha256"] == "test-hash"
    assert block["embedding_model"] == "BAAI/bge-m3"
    assert block["embedding_dim"] == 1024
    assert block["pca_basis_sha256"] is None
    assert "git_commit" in block


def test_frozen_pca_fits_only_the_41_ground_truth_turns(modules):
    common, _, visualizer = modules
    turns_by_split = common.load_all_splits()
    fit_texts = visualizer.collect_pca_fit_texts(turns_by_split)
    ground_truth = {
        turn["ground_truth_el"].strip()
        for turns in turns_by_split.values() for turn in turns
    }
    assert len(fit_texts) == 41
    assert set(fit_texts) == ground_truth
    assert all(text in ground_truth for text in fit_texts)


def test_multi_seed_paths_are_deterministic(tmp_path, modules):
    _, pipeline, _ = modules
    class Args:
        seed = 20230510
        seeds = [20230510, 20230511, 20230512]
    assert pipeline._resolve_seeds(Args()) == [
        20230510, 20230511, 20230512,
    ]
    assert pipeline._prediction_path(
        tmp_path, "train", seed=20230510, primary_seed=20230510
    ).name == "predictions_train.jsonl"
    assert pipeline._prediction_path(
        tmp_path, "train", seed=20230511, primary_seed=20230510
    ).name == "predictions_train_seed20230511.jsonl"


def test_pca_fit_is_human_only_and_transform_does_not_refit(modules, monkeypatch):
    _, _, visualizer = modules
    turns_by_split = {
        "train": [
            _turn(turn_id="t1", prompt="question one", truth="truth one"),
            _turn(
                turn_id="t2", prompt="closing cue", truth="truth two",
                turn_type="closing", stratum="closing",
            ),
            _turn(turn_id="t3", prompt="question two", truth="truth three"),
        ],
        "test": [
            _turn(turn_id="t4", prompt="question three", truth="truth four"),
        ],
    }
    fit_texts = visualizer.collect_pca_fit_texts(turns_by_split)
    assert set(fit_texts) == {
        "truth one", "truth two", "truth three", "truth four",
    }
    assert "closing cue" not in fit_texts
    assert not any(text.startswith("question") for text in fit_texts)

    class SpyPCA:
        def __init__(self, n_components=2, random_state=None):
            self.n_components = n_components
            self.random_state = random_state
            self.fit_calls = 0
            self.transform_calls = 0
            self.fit_input = None
            self.transform_input = None

        def fit(self, matrix):
            self.fit_calls += 1
            self.fit_input = np.array(matrix, copy=True)
            self.mean_ = self.fit_input.mean(axis=0)
            self.components_ = np.array([[1.0, 0.0], [0.0, 1.0]])
            self.explained_variance_ratio_ = np.array([0.6, 0.4])
            self.singular_values_ = np.array([1.0, 0.5])
            self.n_samples_ = len(matrix)
            return self

        def transform(self, matrix):
            self.transform_calls += 1
            self.transform_input = np.array(matrix, copy=True)
            return (self.transform_input - self.mean_) @ self.components_.T

    monkeypatch.setattr(visualizer, "PCA", SpyPCA)
    ground_truth_vectors = np.array([
        [1.0, 0.0], [0.0, 1.0], [0.6, 0.8],
    ])
    model = visualizer.fit_pca(ground_truth_vectors, random_state=20230510)
    assert isinstance(model, SpyPCA)
    assert model.fit_calls == 1
    assert np.allclose(model.fit_input, ground_truth_vectors)

    synthetic_vectors = np.array([[0.8, 0.6], [1.0, 0.0]])
    projected = visualizer.project_pca(model, synthetic_vectors)
    assert projected.shape == (2, 2)
    assert model.fit_calls == 1
    assert model.transform_calls == 1
    assert np.allclose(model.transform_input, synthetic_vectors)


def test_pca_model_roundtrip_and_frozen_hash(tmp_path, modules):
    _, _, visualizer = modules
    vectors = np.array([
        [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.6, 0.8, 0.0],
        [0.0, 0.0, 1.0],
    ])
    fit_texts = ["truth one", "truth two", "question one", "question two"]
    model = visualizer.fit_pca(vectors, random_state=20230510)
    path = tmp_path / "pca_model.npz"
    metadata = visualizer.save_pca_model(
        path, model, fit_texts=fit_texts,
        embedding_model="BAAI/bge-m3", random_state=20230510,
    )
    assert metadata["fit_text_sha256"] == visualizer.fit_text_sha256(fit_texts)
    assert metadata["n_fit_samples"] == 4
    assert metadata["fit_source"] == visualizer.FIT_SOURCE
    loaded, loaded_metadata = visualizer.load_pca_model(path)
    assert loaded_metadata["fit_text_sha256"] == metadata["fit_text_sha256"]
    assert loaded_metadata["n_fit_samples"] == 4
    assert loaded_metadata["fit_source"] == visualizer.FIT_SOURCE
    assert np.allclose(
        visualizer.project_pca(model, vectors),
        visualizer.project_pca(loaded, vectors),
        atol=1e-8,
    )

    with pytest.raises(Exception):
        visualizer.ensure_pca_model(
            path, vectors, ["different text", "other text", "third text"],
            embedding_model="BAAI/bge-m3", random_state=20230510,
        )


def test_residual_pca_and_shrinkage_lda_freeze_on_41_ground_truth_turns(
    tmp_path, modules, monkeypatch
):
    _, _, visualizer = modules
    rng = np.random.default_rng(20230510)
    records = []
    vectors = []
    for index in range(41):
        speaker = SPEAKER_NAMES[index % len(SPEAKER_NAMES)]
        signal = np.zeros(8)
        signal[index % len(SPEAKER_NAMES)] = 3.0
        vectors.append(signal + rng.normal(0.0, 0.25, 8))
        records.append({
            "split": "train" if index < 24 else "test",
            "turn_id": f"t{index:02d}",
            "speaker_el": speaker,
            "round": 1,
            "turn_type": "primary",
            "stratum": "qa",
            "text": f"ομιλία αριθμός {index}",
            "question": f"ερώτηση αριθμός {index}",
        })
    vectors = np.stack(vectors)
    labels = [record["speaker_el"] for record in records]
    residual_path = tmp_path / visualizer.RESIDUAL_MODEL_FILENAME
    lda_path = tmp_path / visualizer.LDA_MODEL_FILENAME

    residual_model, residual_meta, scree, status = (
        visualizer.ensure_residual_model(
            residual_path, vectors, records,
            embedding_model="fake-embedder", random_state=20230510,
        )
    )
    assert status == "fitted"
    assert residual_meta["fit_source"] == visualizer.RESIDUAL_FIT_SOURCE
    assert residual_meta["n_fit_samples"] == 41
    assert residual_path.is_file()
    assert len(scree) >= 2
    assert visualizer.project_pca(
        residual_model, vectors[:7]
    ).shape == (7, 2)

    lda_model, lda_meta, lda_status = visualizer.ensure_lda_model(
        lda_path, vectors, labels, records,
        embedding_model="fake-embedder", random_state=20230510,
    )
    assert lda_status == "fitted"
    assert lda_meta["fit_source"] == visualizer.LDA_FIT_SOURCE
    assert lda_meta["n_fit_samples"] == 41
    assert lda_meta["solver"] == "lsqr"
    assert lda_meta["shrinkage"] == "auto"
    assert lda_model.solver == "lsqr"
    assert set(lda_meta["classes"]) == set(SPEAKER_NAMES)
    assert lda_path.is_file()
    assert lda_path.with_suffix(".npz").is_file()
    axes_before = np.asarray(lda_model.projection_axes_, copy=True)
    generated = vectors[:11] + 0.05
    assert visualizer.project_lda(lda_model, generated).shape == (11, 2)
    assert np.allclose(lda_model.projection_axes_, axes_before)

    def _no_refit(*args, **kwargs):
        raise AssertionError("frozen model must not be refitted")

    monkeypatch.setattr(visualizer, "fit_residual_pca", _no_refit)
    monkeypatch.setattr(visualizer, "_fit_scree", _no_refit)
    monkeypatch.setattr(visualizer, "fit_lda", _no_refit)
    loaded_residual, loaded_residual_meta, _scree, loaded_status = (
        visualizer.ensure_residual_model(
            residual_path, vectors, records,
            embedding_model="fake-embedder", random_state=20230510,
        )
    )
    assert loaded_status == "loaded"
    assert loaded_residual_meta["n_fit_samples"] == 41
    assert np.allclose(
        visualizer.project_pca(residual_model, vectors[:5]),
        visualizer.project_pca(loaded_residual, vectors[:5]),
    )
    loaded_lda, loaded_lda_meta, loaded_lda_status = (
        visualizer.ensure_lda_model(
            lda_path, vectors, labels, records,
            embedding_model="fake-embedder", random_state=20230510,
        )
    )
    assert loaded_lda_status == "loaded"
    assert loaded_lda_meta["n_fit_samples"] == 41
    assert np.allclose(
        visualizer.project_lda(lda_model, generated),
        visualizer.project_lda(loaded_lda, generated),
    )
    with np.load(lda_path.with_suffix(".npz"), allow_pickle=False) as payload:
        assert payload["projection_axes_"].shape == (2, 8)


def test_later_conditions_reuse_the_p0_pca_basis(tmp_path, modules, monkeypatch):
    common, pipeline, _ = modules
    monkeypatch.setattr(common, "RUNS_DIR", tmp_path)
    p0_dir = tmp_path / "P0_lean_baseline"
    p0_dir.mkdir()
    p0_model = p0_dir / "pca_model.npz"
    p0_model.write_bytes(b"frozen-basis")
    p1_dir = tmp_path / "P1_identity"
    p1_dir.mkdir()

    assert pipeline._default_pca_model("P1_identity", p1_dir) == p0_model
    assert pipeline._default_pca_model("P0_lean_baseline", p0_dir) == p0_model



def test_single_condition_presentation_plots_render(tmp_path, modules):
    _, _, visualizer = modules
    metrics = _fake_metrics("P0_lean_baseline")
    metadata = {"explained_variance_ratio": [0.07, 0.065]}
    overview = visualizer.render_metric_overview(
        metrics,
        tmp_path / "p0_lean_baseline_metric_overview.png",
        condition="P0_lean_baseline",
        run_manifest=_fake_run_manifest(),
        pca_metadata=metadata,
        pca_hash="abcdef123456",
    )
    stylometry = visualizer.render_stylometry_comparison(
        metrics,
        tmp_path / "p0_lean_baseline_stylometry_comparison.png",
        condition="P0_lean_baseline",
        run_manifest=_fake_run_manifest(),
        pca_metadata=metadata,
        pca_hash="abcdef123456",
    )
    _assert_16_9(overview)
    _assert_16_9(stylometry)


def test_comparison_deltas_and_plots(tmp_path, modules):
    _, _, visualizer = modules
    base = _fake_metrics("P0_lean_baseline", shift=0.0)
    target = _fake_metrics("P1_mock", shift=0.05)
    visualizer.validate_comparison_compatibility(base, target)
    comparison = visualizer.compute_comparison_deltas(
        base, target,
        base_condition="P0_lean_baseline",
        target_condition="P1_mock",
    )
    assert comparison["splits"]["train"]["metrics"]["sim_target"][
        "delta"
    ] == pytest.approx(0.05, abs=1e-12)
    assert comparison["splits"]["test"]["metrics"]["mech_f1"][
        "delta"
    ] == pytest.approx(0.05, abs=1e-12)
    assert comparison["splits"]["test"]["per_speaker"]["Αλέξης Τσίπρας"][
        "delta_gain"
    ]["delta"] == pytest.approx(0.05, abs=1e-12)

    bad_target = copy.deepcopy(target)
    bad_target["reproducibility"]["pca_basis_sha256"] = "different-basis"
    with pytest.raises(Exception):
        visualizer.validate_comparison_compatibility(base, bad_target)

    pca_path = visualizer.render_comparison_pca(
        before_data=_fake_projection(0.0),
        after_data=_fake_projection(0.02),
        comparison=comparison,
        out_path=tmp_path / "comparison_P0_lean_baseline_to_P1_mock_pca.png",
        condition="P1_mock",
        order=SPEAKER_NAMES,
        run_manifest=_fake_run_manifest(),
        pca_metadata={"explained_variance_ratio": [0.07, 0.065]},
        pca_hash="abcdef123456",
    )
    deltas_path = visualizer.render_comparison_deltas(
        comparison=comparison,
        out_path=tmp_path / "comparison_P0_lean_baseline_to_P1_mock_deltas.png",
        condition="P1_mock",
        order=SPEAKER_NAMES,
        run_manifest=_fake_run_manifest(),
        pca_metadata={"explained_variance_ratio": [0.07, 0.065]},
        pca_hash="abcdef123456",
    )
    empowered_path = visualizer.render_empowered_comparison(
        before_data=_fake_projection(0.0),
        after_data=_fake_projection(0.02),
        comparison=comparison,
        out_path=tmp_path / (
            "comparison_P0_lean_baseline_to_P1_mock_empowered_2d.png"
        ),
        condition="P1_mock",
        order=SPEAKER_NAMES,
        run_manifest=_fake_run_manifest(),
        pca_metadata={"explained_variance_ratio": [0.07, 0.065]},
        pca_hash="abcdef123456",
    )
    profile_path = visualizer.render_factor_attribution_profile(
        comparison=comparison,
        out_path=tmp_path / "factor_attribution_profile.png",
        condition="P1_mock",
        run_manifest=_fake_run_manifest(),
        pca_metadata={"explained_variance_ratio": [0.07, 0.065]},
        pca_hash="abcdef123456",
    )
    factorial_path = visualizer.render_factor_attribution_profile(
        comparison=comparison,
        out_path=tmp_path / "factor_attribution_profile_factorial.png",
        condition="P1_mock",
        run_manifest=_fake_run_manifest(),
        pca_metadata={"explained_variance_ratio": [0.07, 0.065]},
        pca_hash="abcdef123456",
        effects={
            "main": {"sim_target": 0.05, "delta_gain": -0.02},
            "interaction": {"sim_target": -0.01, "delta_gain": 0.015},
        },
    )
    _assert_16_9(pca_path)
    _assert_16_9(deltas_path)
    _assert_16_9(empowered_path)
    _assert_16_9(profile_path)
    _assert_16_9(factorial_path)

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "eval_metrics.json").write_text(
        json.dumps(target), encoding="utf-8"
    )
    (run_dir / "EVAL_SUMMARY.md").write_text(
        "# Mock\n", encoding="utf-8"
    )
    visualizer.update_comparison_artifacts(run_dir, comparison)
    updated = json.loads(
        (run_dir / "eval_metrics.json").read_text(encoding="utf-8")
    )
    assert updated["comparison_deltas"]["base_condition"] == (
        "P0_lean_baseline"
    )
    summary = (run_dir / "EVAL_SUMMARY.md").read_text(encoding="utf-8")
    assert "## Comparison vs. P0_lean_baseline" in summary



def test_eval_summary_reports_factor_composition(tmp_path, modules):
    _, pipeline, _ = modules
    metrics = _fake_metrics("F2_rag_only")
    manifest = {
        "generation": {"model": "fake-model"},
        "embedding_model": "BAAI/bge-m3",
        "factor_composition": {
            "bits": "0100",
            "factors": {"A": 0, "R": 1, "S": 0, "M": 0},
        },
    }
    path = tmp_path / "EVAL_SUMMARY.md"
    pipeline.write_eval_summary(path, metrics, manifest)
    text = path.read_text(encoding="utf-8")
    assert "ARSM cell: `0100`" in text
    assert "RAG: **enabled**" in text
    assert "pre-cutoff bge-m3 Qdrant" in text
    assert "factor-composed per turn" in text
    assert "RAG: **disabled**" not in text


def test_eval_summary_includes_comparison_table(tmp_path, modules):
    _, pipeline, visualizer = modules
    base = _fake_metrics("P0_lean_baseline", shift=0.0)
    target = _fake_metrics("P1_mock", shift=0.05)
    comparison = visualizer.compute_comparison_deltas(
        base, target,
        base_condition="P0_lean_baseline",
        target_condition="P1_mock",
    )
    target["comparison_deltas"] = comparison
    path = tmp_path / "EVAL_SUMMARY.md"
    pipeline.write_eval_summary(path, target, _fake_run_manifest())
    text = path.read_text(encoding="utf-8")
    assert "## Comparison vs. P0_lean_baseline" in text
    assert "sim_target" in text
    assert "Per-leader — test" in text
