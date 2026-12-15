"""Offline tests for the Plurals hybrid deliberation experiment."""

from __future__ import annotations

import csv
import importlib
import importlib.util
import json
import sys
import time
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]


def _load_script():
    name = "run_plurals_hybrid_deliberation"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(
        name, _ROOT / "scripts" / "run_plurals_hybrid_deliberation.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


script = _load_script()
pure = importlib.import_module("talos_src.core.experiment.plurals_hybrid")


VALID_PERIGRAFI = {
    "titlos_rolos": "Μικρομεσαίος αγρότης Θεσσαλίας",
    "perigrafi_el": (
        "Δουλεύει τη γη με την οικογένειά του και υπολογίζει προσεκτικά κάθε "
        "έξοδο. Δυσπιστεί στις μεγάλες υποσχέσεις και ζητά πρακτικά μέτρα."),
    "vasikes_aksies": [
        "ζητά σταθερότητα τιμών",
        "ελέγχει αν τα χρήματα φτάνουν στον δικαιούχο",
        "δίνει βάρος στη διαφάνεια",
    ],
    "rhetorical_register": "προφορικό, άμεσο και επιφυλακτικό",
}


def test_perigrafi_schema_accepts_valid_and_rejects_wrong_shape():
    parsed = pure.CitizenPerigrafi.model_validate(VALID_PERIGRAFI)
    assert parsed.titlos_rolos == VALID_PERIGRAFI["titlos_rolos"]

    too_short = dict(VALID_PERIGRAFI, perigrafi_el="Μία μόνο πρόταση στα ελληνικά.")
    with pytest.raises(Exception):
        pure.CitizenPerigrafi.model_validate(too_short)

    latin = dict(
        VALID_PERIGRAFI,
        perigrafi_el="This is a Latin sentence. This is another Latin sentence.")
    with pytest.raises(Exception):
        pure.CitizenPerigrafi.model_validate(latin)

    mixed_action = dict(
        VALID_PERIGRAFI,
        vasikes_aksies=[
            "ζητά σταθερότητα τιμών",
            "καχυποψία towards κάθε κόμματος",
            "δίνει βάρος στη διαφάνεια",
        ])
    with pytest.raises(Exception):
        pure.CitizenPerigrafi.model_validate(mixed_action)

    mixed_register = dict(
        VALID_PERIGRAFI, rhetorical_register="άμεσο ύφος frente στα μικρά")
    with pytest.raises(Exception):
        pure.CitizenPerigrafi.model_validate(mixed_register)

    wrapped = json.dumps(VALID_PERIGRAFI, ensure_ascii=False)
    assert pure.parse_perigrafi(
        f"<think>εσωτερική σκέψη</think>{wrapped}"
    ).titlos_rolos == VALID_PERIGRAFI["titlos_rolos"]


def test_foreign_script_runs_are_detected_and_replaced():
    text = "καχυποψία towards κάθε κόμματος, frente στα一次的"
    assert pure.foreign_script_runs(text) == ["towards", "frente", "一次的"]
    repaired = pure.replace_foreign_runs(text, {
        "towards": "προς",
        "frente": "έναντι",
        "一次的": "μιας",
    })
    assert pure.foreign_script_runs(repaired) == []
    assert pure.is_greek_only(repaired)
    with pytest.raises(Exception):
        pure.replace_foreign_runs(text, {"towards": "προς"})


class _RewriteBackend:
    def __init__(self, clean_payload):
        self.clean_payload = clean_payload
        self.calls = 0

    def complete(self, **kwargs):
        self.calls += 1
        return script.CompletionResult(
            content=json.dumps(self.clean_payload, ensure_ascii=False),
            reasoning="", finish_reason="stop", usage={}, call_id=1)


def test_foreign_glitch_triggers_full_greek_rewrite():
    glitched = dict(
        VALID_PERIGRAFI,
        perigrafi_el=(
            "Δουλεύει τη γη και ζει με άγχος για τα έξοδα. "
            "Θέλει πρακτικά μέτρα και λέει συχνά «towards» χωρίς λόγο."))
    backend = _RewriteBackend(VALID_PERIGRAFI)
    perigrafi, rewrite_raw, attempts, foreign = script.extract_clean_perigrafi(
        raw=json.dumps(glitched, ensure_ascii=False),
        backend=backend, model="rewrite-test")
    assert foreign == ["towards"]
    assert attempts == 1
    assert backend.calls == 1
    assert rewrite_raw
    assert perigrafi.perigrafi_el == VALID_PERIGRAFI["perigrafi_el"]


def test_greek_casefold_order_and_final_sigma_consistency():
    # Σ/σ/ς, upper case and tonos must collapse to the same token stream.
    left = "Ο κόσμος φοράει ΣΟΦΟΣ φόρος"
    right = "ο κοσμος φοραει σοφος φορος"
    assert pure.word_tokens(left) == pure.word_tokens(right)
    assert pure.count_words(left) == pure.count_words(right)
    assert pure.normalize_greek_text("ΌΣΟΣ") == "οσοσ"
    assert pure.normalize_greek_text("οσος") == "οσοσ"
    assert pure.jaccard_ngrams(left, right) == 1.0
    assert pure.argument_novelty(left, [right]) == 0.0


def test_pi_nov_bounds_and_independent_of_context_size():
    base = " ".join(["λέξη"] * 90)
    candidate = " ".join(["άλλη"] * 90)
    unrelated = " ".join(["τρίτη"] * 90)
    assert pure.argument_novelty(candidate, []) == 1.0
    assert pure.argument_novelty(candidate, [base]) == 1.0
    # Adding unrelated previous turns must not mechanically lower novelty.
    assert pure.argument_novelty(candidate, [base, unrelated]) == 1.0
    assert pure.argument_novelty(base, [base]) == 0.0
    value = pure.argument_novelty(candidate, [base])
    assert 0.0 <= value <= 1.0


def test_selector_chooses_novel_in_window_and_flags_fallback():
    previous = [" ".join(["γάμμα"] * 90)]
    parrot = " ".join(["γάμμα"] * 90)
    novel = " ".join(["βήτα"] * 90)
    too_short_but_novel = " ".join(["δέλτα"] * 30)
    decision = pure.select_candidate(
        [parrot, too_short_but_novel, novel], previous)
    assert decision.selected_text == novel
    assert decision.selected_index == 2
    assert decision.fallback is False
    assert decision.selected_pi_nov == pytest.approx(1.0)
    assert decision.candidates[1].valid_length is False

    fallback = pure.select_candidate(
        [too_short_but_novel, " ".join(["ωμέγα"] * 121)], [])
    assert fallback.fallback is True
    assert fallback.reason == "no_candidate_within_word_window_fallback"
    # 121 words is 1 above the upper bound; 30 is 35 below the lower bound.
    assert fallback.selected_index == 1


def test_stance_mapping_shift_and_variance_delta():
    assert pure.likert_to_pi(1) == -1.0
    assert pure.likert_to_pi(3) == 0.0
    assert pure.likert_to_pi(5) == 1.0

    converging = pure.summarize_scores(
        {"a": 1, "b": 5, "c": 3}, {"a": 3, "b": 5, "c": 3})
    assert converging["mean_abs_pi_shift"] == pytest.approx(1.0 / 3.0)
    assert converging["pre_variance"] == pytest.approx(2.0 / 3.0)
    assert converging["post_variance"] == pytest.approx(2.0 / 9.0)
    assert converging["delta_variance"] == pytest.approx(-4.0 / 9.0)

    polarizing = pure.summarize_scores(
        {"a": 3, "b": 3, "c": 3}, {"a": 1, "b": 5, "c": 3})
    assert polarizing["delta_variance"] == pytest.approx(2.0 / 3.0)
    assert pure.minority_positions({"a": -1.0, "b": 1.0, "c": 1.0}) == ["a"]


def test_loop_saturation_waits_for_two_cycles():
    monitor = pure.LoopSaturationMonitor(
        n_agents=2, threshold=0.30, min_cycles=2)
    repeated = " ".join(["λέξη"] * 90)
    assert monitor([repeated, repeated]) is False  # cycle 1 only
    assert monitor([repeated, repeated, repeated, repeated]) is True
    assert len(monitor.rounds) == 2
    assert monitor.rounds[1]["mean_pi_nov"] == pytest.approx(0.0)


class _RepeatBackend(script.BaseBackend):
    def __init__(self, text: str):
        super().__init__(model="repeat-model", max_concurrency=2)
        self.text = text

    def _generate(self, *, model, messages, params, variant):
        return self.text, "", "stop", {"total_tokens": 100}, {}


def test_real_plurals_loop_stops_early_and_keeps_all_turns():
    text = " ".join(["λέξη"] * 90)
    backend = _RepeatBackend(text)
    script.set_backend(backend)
    trace = script.ArmTrace("test-loop")
    participants = [
        script.Participant("p1", "test", "P1", "Είσαι ο πρώτος συμμετέχων."),
        script.Participant("p2", "test", "P2", "Είσαι ο δεύτερος συμμετέχων."),
    ]
    agents = [
        script.make_agent(
            participant=participants[index], arm="test-loop", trace=trace,
            node_id=f"n{index}", node_role="loop", layer="loop", layer_rank=0,
            model="repeat-model", seed=1)
        for index in range(2)
    ]
    monitor = pure.LoopSaturationMonitor(
        n_agents=2, threshold=0.30, min_cycles=2)
    loop = script.Loop(
        agents=agents,
        task=script.deliberation_task(),
        stop_condition=monitor,
        cycles=3,
        min_cycles=2,
        moderator=None,
        shuffle=False,
    )
    loop.process()
    assert loop.moderated is False
    assert loop.stop_reason == "stop_condition"
    assert loop.cycles_completed == 2
    assert len(loop.responses) == 4  # two full rounds, none discarded
    assert len(trace.entries) == 4


class _ThinkBackend(script.BaseBackend):
    def __init__(self, visible_text: str):
        super().__init__(model="think-model", max_concurrency=2)
        self.visible_text = visible_text

    def _generate(self, *, model, messages, params, variant):
        raw = (
            "<think>μυστική συλλογιστική διαδρομή</think>\n"
            + self.visible_text)
        return raw, "", "stop", {"total_tokens": 120}, {}


def test_think_blocks_stripped_before_scoring_and_reasoning_recorded():
    visible = " ".join(["λόγος"] * 90)
    backend = _ThinkBackend(visible)
    script.set_backend(backend)
    trace = script.ArmTrace("test-think")
    participant = script.Participant(
        "p1", "test", "P1", "Είσαι συμμετέχων.")
    agent = script.make_agent(
        participant=participant, arm="test-think", trace=trace,
        node_id="n1", node_role="solo", layer="solo", layer_rank=0,
        model="think-model", seed=1)
    answer = agent.process()
    assert answer == visible
    assert "<think>" not in answer
    assert pure.count_words(answer) == 90
    assert trace.entries
    assert trace.entries[0].response == visible
    assert all(
        "μυστική συλλογιστική διαδρομή" in record["reasoning_trace"]
        for record in trace.entries[0].call_records)
    assert all("<think>" not in record["content"]
               for record in trace.entries[0].call_records)

    clean, reasoning = pure.strip_think_blocks(
        "πριν <think>κρυφό</think> μετά <think>κομμένο")
    assert clean == "πριν  μετά".replace("  ", " ")
    assert "κρυφό" in reasoning and "κομμένο" in reasoning


def test_dry_run_end_to_end_artifacts_offline(tmp_path, capsys):
    output_dir = tmp_path / "dry"
    started = time.perf_counter()
    exit_code = script.main([
        "--dry-run", "--fresh", "--output-dir", str(output_dir),
        "--max-concurrency", "4",
    ])
    elapsed = time.perf_counter() - started
    assert exit_code == 0
    assert elapsed < 2.0, f"dry run took {elapsed:.2f}s"
    stdout = capsys.readouterr().out
    assert "DRY RUN" in stdout
    assert "moderator_used == False" in stdout

    expected = {
        "citizen_perigrafes.json", "stance_audits.json",
        "turns_all_arms.json", "turns_all_arms.csv",
        "selection_audit.jsonl", "apopsis_dimensional_summary.json",
        "REPORT.md", "manifest.json", "call_ledger.jsonl",
    }
    for name in expected:
        assert (output_dir / name).exists(), name

    summary = json.loads(
        (output_dir / "apopsis_dimensional_summary.json").read_text("utf-8"))
    assert summary["audit"]["moderator_used"] is False
    assert summary["audit"]["minority_voice_collapse"] is False
    assert summary["audit"]["all_arms_checks_pass"] is True
    for arm in script.ARM_ORDER:
        item = summary["arms"][arm]
        assert item["moderator_used"] is False
        assert item["individual_post_audits"] == 6
        assert item["audit_checks"]["individual_trajectories_preserved"] is True
        assert all(item["audit_checks"].values())

    loop_summary = summary["arms"]["loop_reciprocal_apopsis"]
    assert loop_summary["stop_reason"] in {"stop_condition", "max_cycles"}
    assert 2 <= loop_summary["cycles_completed"] <= 3
    assert len(loop_summary["loop_rounds"]) == loop_summary["cycles_completed"]

    turns = json.loads((output_dir / "turns_all_arms.json").read_text("utf-8"))
    assert len(turns) == sum(
        summary["arms"][arm]["turn_count"] for arm in script.ARM_ORDER)
    assert {turn["participant_id"] for turn in turns} == set(
        script.PARTICIPANT_ORDER)
    for turn in turns:
        assert 65 <= turn["word_count"] <= 120
        # Exact same visible list feeds the retained Pi_nov score.
        assert turn["pi_nov_visible"] == pytest.approx(
            pure.argument_novelty(
                turn["response"], turn["visible_previous_responses"]),
            abs=1e-6)
        assert "visible_context_sha256" in turn

    graph = [t for t in turns if t["arm"] == "modular_bridge_dag"]
    by_role = {}
    for turn in graph:
        by_role.setdefault(turn["node_role"], []).append(turn)
    assert all(len(t["visible_previous_responses"]) == 0
               for t in by_role["dag_source"])
    assert all(len(t["visible_previous_responses"]) == 4
               for t in by_role["dag_bridge"])
    assert all(len(t["visible_previous_responses"]) in (2, 3)
               for t in by_role["dag_final"])

    selection_rows = [
        json.loads(line) for line in
        (output_dir / "selection_audit.jsonl").read_text("utf-8").splitlines()
        if line.strip()
    ]
    assert len(selection_rows) == len(turns)
    for row in selection_rows:
        assert len(row["candidate_completions"]) == 3
        assert row["visible_context_exact"] == row["visible_context_exact"]
        for completion in row["candidate_completions"]:
            assert "<think>" not in (completion["content"] or "")
        assert "reasoning_traces" in row

    audits = json.loads(
        (output_dir / "stance_audits.json").read_text("utf-8"))
    assert len(audits["pre_shared_t_minus_1"]) == 6
    for pre in audits["pre_shared_t_minus_1"].values():
        assert 1 <= pre["score"] <= 5
        assert "exposure_exact" not in pre
    for arm in script.ARM_ORDER:
        assert len(audits["post"][arm]) == 6
        for post in audits["post"][arm].values():
            assert 1 <= post["score"] <= 5
            assert post["exposure_exact"]
            assert post["exposure_sha256"]

    manifest = json.loads(
        (output_dir / "manifest.json").read_text("utf-8"))
    assert manifest["mode"] == "dry-run"
    assert manifest["model_served"] == "dry-run-responder"
    assert manifest["settings"]["moderator"] is None
    assert manifest["settings"]["turn_max_tokens"] >= 700
    assert manifest["settings"]["audit_max_tokens"] >= 450
    assert manifest["settings"]["shared_pre_audit"] is True
    assert manifest["storage_policy"]["qdrant_accessed"] is False
    assert manifest["cutoff_provenance"]

    with (output_dir / "turns_all_arms.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == len(turns)
    assert "pi_nov" in rows[0] and "word_count" in rows[0]

    ledger = [
        json.loads(line) for line in
        (output_dir / "call_ledger.jsonl").read_text("utf-8").splitlines()
        if line.strip()
    ]
    assert any((entry.get("params") or {}).get("max_tokens") == 900
               for entry in ledger)
    assert any((entry.get("params") or {}).get("max_tokens") == 500
               for entry in ledger)
    assert all(entry.get("error") is None for entry in ledger)
