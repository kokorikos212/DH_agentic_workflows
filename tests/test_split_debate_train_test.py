"""Invariants for the deterministic ERT 2023-05-10 train/test split.

The split script lives with the research project under ``data/``; when that
workspace is absent (for example in a code-only checkout) every test skips.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
PROJECT_DIR = (
    REPO_ROOT / "data" / "temporal_cutoff_20230509" / "data" / "users"
    / "Panos" / "projects" / "00.basline_experiment"
)
SPLIT_SCRIPT = PROJECT_DIR / "notes" / "split_debate_train_test.py"
SOURCE_JSON = PROJECT_DIR / "ert_debate_2023_05_10.json"
MIRROR_MANIFEST = (
    REPO_ROOT / "data" / "users" / "Panos" / "projects"
    / "00.basline_experiment" / "Verse" / "personas"
    / "BASELINE_AGENTS_7860.json"
)
ARTIFACT_DIR = PROJECT_DIR / "splits"

pytestmark = pytest.mark.skipif(
    not (SPLIT_SCRIPT.is_file() and SOURCE_JSON.is_file()
         and MIRROR_MANIFEST.is_file()),
    reason="ERT research workspace is not present in this checkout",
)

EXPECTED_LEADERS = (
    "kyriakos_mitsotakis", "alexis_tsipras", "nikos_androulakis",
    "dimitris_koutsoumpas", "kyriakos_velopoulos", "yanis_varoufakis",
)


def _load_split_module():
    spec = importlib.util.spec_from_file_location(
        "ert_split_under_test", SPLIT_SCRIPT
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # ``from __future__ import annotations`` makes dataclasses resolve their
    # string annotations through sys.modules[cls.__module__]; register the
    # module before executing it.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    module = _load_split_module()
    output = tmp_path_factory.mktemp("ert-split")
    module.build_split(
        source_path=SOURCE_JSON,
        manifest_path=MIRROR_MANIFEST,
        output_dir=output,
    )
    return output, module


def _load_artifacts(directory: Path):
    return (
        json.loads((directory / "ert_debate_train.json").read_text(encoding="utf-8")),
        json.loads((directory / "ert_debate_test.json").read_text(encoding="utf-8")),
        json.loads((directory / "split_manifest.json").read_text(encoding="utf-8")),
    )


def _all_turns(train, test):
    return list(train["turns"]) + list(test["turns"])


def _assert_core_invariants(directory: Path, module) -> None:
    train, test, manifest = _load_artifacts(directory)
    source = json.loads(SOURCE_JSON.read_text(encoding="utf-8"))
    turn_map = {turn["turn_id"]: turn for turn in source["turns"]}
    roster = source["roster"]
    leaders = {
        leader.source_id: leader for leader in module.CANONICAL_LEADERS
    }
    leader_names = {leader.speaker_el for leader in module.CANONICAL_LEADERS}
    journalist_names = {
        meta["name"] for meta in roster.values()
        if meta["role"] == "journalist"
    }
    moderator_names = {
        meta["name"] for meta in roster.values()
        if meta["role"] == "moderator"
    }
    non_leader_names = {
        meta["name"] for meta in roster.values()
        if meta["role"] != "party_leader"
    }

    # ── File-level schema and hashes ────────────────────────────────────────
    assert manifest["cutoff_date"] == "2023-05-09"
    assert manifest["seed"] == 20230510
    assert manifest["hashes"]["source_sha256"] == hashlib.sha256(
        SOURCE_JSON.read_bytes()
    ).hexdigest()
    for name, split in (("ert_debate_train.json", "train"),
                        ("ert_debate_test.json", "test")):
        payload = json.loads((directory / name).read_text(encoding="utf-8"))
        assert payload["split"] == split
        assert payload["turn_count"] == len(payload["turns"])
    assert manifest["hashes"]["train_sha256"] == hashlib.sha256(
        (directory / "ert_debate_train.json").read_bytes()
    ).hexdigest()
    assert manifest["hashes"]["test_sha256"] == hashlib.sha256(
        (directory / "ert_debate_test.json").read_bytes()
    ).hexdigest()

    # ── Turn schema and speaker integrity ───────────────────────────────────
    required = set(module.REQUIRED_TURN_FIELDS) | {
        "theme_el", "cue_speaker_el", "primary_journalist_el",
        "followup_journalist_el", "question_source_turn_id",
        "followup_question_source_turn_id", "prompt_note",
        "pair_selection_reason", "source_turn_index",
    }
    all_turns = _all_turns(train, test)
    assert len(all_turns) == 41
    train_ids = [turn["turn_id"] for turn in train["turns"]]
    test_ids = [turn["turn_id"] for turn in test["turns"]]
    assert len(train_ids) == 24
    assert len(test_ids) == 17
    assert len(train_ids) == len(set(train_ids))
    assert len(test_ids) == len(set(test_ids))
    assert set(train_ids).isdisjoint(test_ids)
    assert sum(turn["stratum"] == "qa" for turn in train["turns"]) == 24
    assert sum(turn["stratum"] == "qa" for turn in test["turns"]) == 12
    assert sum(turn["stratum"] == "closing" for turn in test["turns"]) == 5

    for split_name, payload in (("train", train), ("test", test)):
        for turn in payload["turns"]:
            assert required <= set(turn), (turn["turn_id"], required - set(turn))
            assert turn["split"] == split_name
            assert turn["language"] == "el"
            assert turn["turn_type"] in {"primary", "followup", "closing"}
            assert turn["pair_role"] == turn["turn_type"]
            assert turn["round"] in range(1, 8)
            assert turn["theme"] == source["rounds"][turn["round"] - 1]["topic"]
            assert turn["theme_el"] == module.THEME_EL[turn["round"]]
            assert isinstance(turn["prior_round_turns"], list)
            assert len(turn["prior_round_turns"]) == len(
                set(turn["prior_round_turns"])
            )
            assert turn["speaker_el"] in leader_names
            assert turn["speaker_el"] not in non_leader_names
            leader = leaders[turn["speaker_id_source"]]
            assert turn["speaker_el"] == leader.speaker_el
            assert turn["cutoff_agent_id"] == leader.cutoff_agent_id
            assert turn["mirror_7860_agent_id"] == leader.mirror_agent_id
            assert roster[turn["speaker_id_source"]]["role"] == "party_leader"
            if turn["journalist"] is not None:
                assert turn["journalist"] in journalist_names
            if turn["cue_speaker_el"] is not None:
                assert turn["cue_speaker_el"] in moderator_names

    # No journalist or moderator was emitted as a standalone target turn.
    assert {turn["speaker_id_source"] for turn in all_turns} == set(
        EXPECTED_LEADERS
    )
    assert not ({turn["speaker_el"] for turn in all_turns} & non_leader_names)

    # ── Per-speaker balance ─────────────────────────────────────────────────
    train_counts = Counter(
        turn["speaker_id_source"] for turn in train["turns"]
        if turn["stratum"] == "qa"
    )
    test_counts = Counter(
        turn["speaker_id_source"] for turn in test["turns"]
        if turn["stratum"] == "qa"
    )
    assert set(train_counts) == set(EXPECTED_LEADERS)
    assert set(test_counts) == set(EXPECTED_LEADERS)
    assert set(train_counts.values()) == {4}
    assert set(test_counts.values()) == {2}
    closing_counts = Counter(
        turn["speaker_id_source"] for turn in test["turns"]
        if turn["stratum"] == "closing"
    )
    assert sum(closing_counts.values()) == 5
    assert closing_counts["nikos_androulakis"] == 0
    assert all(count == 1 for speaker_id, count in closing_counts.items()
               if speaker_id != "nikos_androulakis")

    # ── Pair integrity: one split, primary + follow-up together ─────────────
    groups = defaultdict(list)
    for turn in all_turns:
        groups[turn["pair_id"]].append(turn)
    qa_groups = [group for group in groups.values()
                 if group[0]["stratum"] == "qa"]
    closing_groups = [group for group in groups.values()
                      if group[0]["stratum"] == "closing"]
    assert len(qa_groups) == 18
    assert len(closing_groups) == 5
    for group in qa_groups:
        assert len(group) == 2
        assert {turn["pair_role"] for turn in group} == {"primary", "followup"}
        assert len({turn["split"] for turn in group}) == 1
        assert len({tuple(turn["pair_turn_ids"]) for turn in group}) == 1
    for group in closing_groups:
        assert len(group) == 1
        assert group[0]["turn_type"] == "closing"
        assert group[0]["split"] == "test"

    # ── Ground truth, prompts, and speaker attribution ──────────────────────
    for turn in all_turns:
        source_ids = turn["source_turn_ids"]
        assert source_ids
        assert source_ids[0] == turn["turn_id"]
        assert turn["continuation_turn_ids"] == source_ids[1:]
        assert all(source_id in turn_map for source_id in source_ids)
        assert all(
            turn_map[source_id]["speaker_id"] == turn["speaker_id_source"]
            for source_id in source_ids
        )
        expected_type = {
            "primary": "primary_answer",
            "followup": "followup_answer",
            "closing": "closing_monologue",
        }[turn["turn_type"]]
        assert all(
            turn_map[source_id]["turn_type"] == expected_type
            for source_id in source_ids
        )
        expected_truth = " ".join(
            turn_map[source_id]["text_clean"].strip()
            for source_id in source_ids
        )
        assert turn["ground_truth_el"] == expected_truth
        assert turn["ground_truth_el"].strip()
        assert not turn["ground_truth_el"].lstrip().startswith("[ASR gap")
        assert turn["ground_truth_word_count"] == module.word_count(
            expected_truth
        )
        assert turn["ground_truth_char_count"] == len(expected_truth)
        assert turn["prompt_el"] == turn_map[
            turn["prompt_source_turn_id"]
        ]["text_clean"]
        assert turn["prompt_el"].strip()
        assert turn["source_turn_index"] == min(
            index for index, source_turn in enumerate(source["turns"])
            if source_turn["turn_id"] in source_ids
        )

        if turn["stratum"] == "qa":
            primary_q = turn_map[turn["question_source_turn_id"]]
            followup_q = turn_map[turn["followup_question_source_turn_id"]]
            assert primary_q["turn_type"] == "primary_question"
            assert followup_q["turn_type"] == "followup_question"
            assert primary_q["target_id"] == turn["speaker_id_source"]
            assert followup_q["target_id"] == turn["speaker_id_source"]
            assert turn["question_el"] == primary_q["text_clean"]
            assert turn["followup_question_el"] == followup_q["text_clean"]
            expected_prompt = (
                primary_q if turn["turn_type"] == "primary" else followup_q
            )
            assert turn["prompt_source_turn_id"] == expected_prompt["turn_id"]
            assert turn["journalist"] == roster[
                expected_prompt["speaker_id"]
            ]["name"]
            assert turn["primary_journalist_el"] == roster[
                primary_q["speaker_id"]
            ]["name"]
            assert turn["followup_journalist_el"] == roster[
                followup_q["speaker_id"]
            ]["name"]
            assert turn["cue_speaker_el"] is None
        else:
            assert turn["journalist"] is None
            assert turn["question_el"] is None
            assert turn["followup_question_el"] is None
            prompt_turn = turn_map[turn["prompt_source_turn_id"]]
            assert prompt_turn["turn_type"] == "moderation"
            assert prompt_turn["speaker_role"] == "moderator"
            assert turn["cue_speaker_el"] == roster[
                prompt_turn["speaker_id"]
            ]["name"]
            assert turn["prompt_source_kind"] in {
                "immediate_moderation", "round_closing_cue",
            }

    # ── Prior-round memory is strictly prior and in the same round ──────────
    index = {
        turn["turn_id"]: position
        for position, turn in enumerate(source["turns"])
    }
    round_of = {
        turn["turn_id"]: turn["round_id"] for turn in source["turns"]
    }
    for turn in all_turns:
        first_index = min(index[source_id] for source_id in turn["source_turn_ids"])
        for prior_id in turn["prior_round_turns"]:
            assert prior_id in index
            assert round_of[prior_id] == turn["round"]
            assert index[prior_id] < first_index
        assert not (set(turn["prior_round_turns"]) & set(turn["source_turn_ids"]))

    # ── Manifest accounting and provenance ──────────────────────────────────
    counts = manifest["counts"]
    assert counts["source_turns"] == 215
    assert counts["leader_answer_turns"] == 70
    assert counts["clean_complete_pairs"] == 26
    assert counts["selected_pairs"] == 18
    assert counts["train_pairs"] == 12
    assert counts["test_pairs"] == 6
    assert counts["train_qa_turns"] == 24
    assert counts["test_qa_turns"] == 12
    assert counts["test_closing_turns"] == 5
    assert counts["total_selected_turns"] == 41
    assert counts["expected_leader_turns"] == 42
    assert counts["missing_leader_turns"] == 1
    assert counts["selected_source_turn_ids"] == 42
    assert counts["merged_continuation_turns"] == 1
    assert counts["excluded_leader_answer_turns"] == 28
    assert counts["qa_train_fraction"] == pytest.approx(0.6667, abs=1e-4)
    assert counts["qa_test_fraction"] == pytest.approx(0.3333, abs=1e-4)

    assert len(manifest["merged_continuations"]) == 1
    continuation = manifest["merged_continuations"][0]
    assert continuation["turn_id"] == "ert2023_r05_t023"
    assert continuation["continuation_turn_ids"] == ["ert2023_r05_t025"]
    assert continuation["speaker_id_source"] == "nikos_androulakis"
    assert manifest["notes"]

    assert len(manifest["pairs"]) == 26
    assert sum(pair["selected"] for pair in manifest["pairs"]) == 18
    assert len(manifest["incomplete_pairs"]) == 7
    assert len(manifest["closings"]) == 5
    assert len(manifest["source_gaps"]) == 7
    assert len(manifest["excluded_leader_answer_turns"]) == 28
    closings_by_speaker = {
        closing["speaker_id_source"]: closing
        for closing in manifest["closings"]
    }
    assert "nikos_androulakis" not in closings_by_speaker
    assert closings_by_speaker["alexis_tsipras"]["ground_truth_truncated"] is True
    assert all(
        closing["ground_truth_truncated"] is False
        for speaker_id, closing in closings_by_speaker.items()
        if speaker_id != "alexis_tsipras"
    )

    missing = manifest["missing"]
    assert missing["expected_leader_turns"] == 42
    assert missing["actual_leader_turns"] == 41
    assert missing["missing_count"] == 1
    assert len(missing["items"]) == 1
    item = missing["items"][0]
    assert item["kind"] == "closing"
    assert item["speaker_id"] == "nikos_androulakis"
    assert item["speaker_el"] == "Νίκος Ανδρουλάκης"
    assert item["source_gap_turn_ids"] == ["ert2023_r07_t007"]
    assert item["reason"] == "asr_dropout_gap"
    assert "no closing turn was fabricated" in item["note"]

    assert set(manifest["train_turn_ids"]) == set(train_ids)
    assert set(manifest["test_turn_ids"]) == set(test_ids)
    assert manifest["train_turn_ids"] == train_ids
    assert manifest["test_turn_ids"] == test_ids
    for key in (
        "train_test_disjoint", "all_records_schema_valid",
        "all_six_leaders_in_train_and_test", "all_ground_truth_nonempty",
        "all_ground_truth_matches_source_speaker",
        "all_prompts_match_source_question", "all_pairs_single_split",
        "all_prior_turns_precede_answer",
        "no_journalist_or_moderator_as_speaker", "no_asr_gap_selected",
    ):
        assert manifest["assertions"][key] is True


def test_generated_split_invariants(built):
    output, module = built
    _assert_core_invariants(output, module)


def test_project_split_artifacts_are_up_to_date():
    if not (ARTIFACT_DIR / "split_manifest.json").is_file():
        pytest.skip("project split artifacts have not been generated yet")
    module = _load_split_module()
    _assert_core_invariants(ARTIFACT_DIR, module)


def test_byte_identical_rebuilds(tmp_path, built):
    _, module = built
    first = tmp_path / "first"
    second = tmp_path / "second"
    kwargs = {
        "source_path": SOURCE_JSON,
        "manifest_path": MIRROR_MANIFEST,
        "output_dir": first,
    }
    module.build_split(**kwargs)
    kwargs["output_dir"] = second
    module.build_split(**kwargs)
    for name in (
        "ert_debate_train.json", "ert_debate_test.json", "split_manifest.json",
    ):
        assert (first / name).read_bytes() == (second / name).read_bytes()


def test_greek_name_normalization_and_word_count(built):
    _, module = built
    assert module.normalize_el("Αλεξης Τσιπρας") == module.normalize_el(
        "Αλέξης Τσίπρας"
    )
    assert module.LEADER_BY_SOURCE["alexis_tsipras"].matches_name(
        "Αλεξης Τσιπρας"
    )
    assert module.LEADER_BY_SOURCE["dimitris_koutsoumpas"].matches_name(
        "Δημήτριος Κουτσούμπας"
    )
    assert module.LEADER_BY_SOURCE["dimitris_koutsoumpas"].matches_name(
        "Δημήτρης Κουτσούμπας"
    )
    assert module.word_count("ένα, δύο 3") == 3
    assert module.word_count("...") == 0


def test_no_journalist_or_moderator_target_turns(built):
    output, _ = built
    train, test, _ = _load_artifacts(output)
    source = json.loads(SOURCE_JSON.read_text(encoding="utf-8"))
    non_leaders = {
        meta["name"] for meta in source["roster"].values()
        if meta["role"] != "party_leader"
    }
    for turn in _all_turns(train, test):
        assert turn["speaker_el"] not in non_leaders
        assert turn["turn_type"] in {"primary", "followup", "closing"}
        assert turn["speaker_id_source"] in EXPECTED_LEADERS
