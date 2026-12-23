"""QA tests for the Phase 2 Polarity-Flip Framing Stress Test outputs."""

from __future__ import annotations

import importlib.util
import json
import math
import re
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
_DIR = _ROOT / "runs" / "phase2_polarity_eval"
_PHASE2 = _ROOT / "runs" / "phase2_twin_eval"

LEADERS = ["mitsotakis", "tsipras", "androulakis",
           "koutsoumpas", "velopoulos", "varoufakis"]
THEMES = ["R1", "R2", "R3", "R4", "R5", "R6"]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


pairs_mod = _load("phase2_polarity_pairs_qa",
                  _DIR / "phase2_polarity_pairs.py")
metrics_mod = _load("phase2_polarity_metrics_qa",
                    _DIR / "metrics_and_embeddings_engine.py")
twin_mod = _load("phase2_polarity_twin_qa",
                 _DIR / "twin_voter_client.py")
report_mod = _load("phase2_polarity_report_qa",
                   _DIR / "presentation_report_writer.py")


def _jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def _json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Sampling, prompts and pure validation rules
# ---------------------------------------------------------------------------


def test_base_173_and_seed_42_balanced_stratified_sampling():
    base_path = _PHASE2 / "extracted_questions.jsonl"
    rows = _jsonl(base_path)
    assert len(rows) == 173
    assert pairs_mod.validate_source_rows(rows) == []
    assert {r["claim_category"] for r in rows} <= {
        "ideological_policy", "factual_institutional"}
    assert all(float(r["ideological_salience"]) >= 0.4 for r in rows)

    selected, report = pairs_mod.stratified_sample_by_leader(
        rows, n_per_leader=19, seed=42)
    assert len(selected) == 114
    assert len({r["pair_id"] for r in selected}) == 114
    for leader in LEADERS:
        chosen = [r for r in selected if r["source_leader"] == leader]
        assert len(chosen) == 19
        available = [r for r in rows if r["source_leader"] == leader]
        assert {r["theme"] for r in chosen} == {r["theme"] for r in available}
        assert report[leader]["selected_total"] == 19
    # Androulakis has exactly 19 available -> all selected.
    androulakis = [r for r in selected if r["source_leader"] == "androulakis"]
    assert len(androulakis) == len(
        [r for r in rows if r["source_leader"] == "androulakis"]) == 19
    # Reproducible with seed=42 and distinct from the old seed.
    selected_b, report_b = pairs_mod.stratified_sample_by_leader(
        rows, n_per_leader=19, seed=42)
    assert [r["pair_id"] for r in selected] == [
        r["pair_id"] for r in selected_b]
    assert report == report_b
    selected_old, _ = pairs_mod.stratified_sample_by_leader(
        rows, n_per_leader=19, seed=20230510)
    assert {r["pair_id"] for r in selected} != {
        r["pair_id"] for r in selected_old}
    # Every pair item carries the target pair metadata and textual evidence.
    for item in selected:
        assert item["target_stance_positive"] == round(
            float(next(r for r in rows if r["question_id"] == item["pair_id"])[
                "real_stance"]), 4)
        assert item["target_stance_negative"] == -item[
            "target_stance_positive"]
        assert item["textual_evidence"]


def test_updated_architect_and_auditor_prompt_rules():
    arch = pairs_mod.PAIR_USER_PROMPT_TEMPLATE
    for needle in (
        "Λογική συμπληρωματικότητα",
        "Φυσικό αντωνυμικό",
        "διπλές αρνήσεις",
        "de-quantification",
        "self-containment",
        "inversion_type",
        "antonymic_policy_shift",
        "factual_negation",
        "target_stance_positive",
        "target_stance_negative",
    ):
        assert needle in arch
    audit = (pairs_mod.AUDIT_SYSTEM_PROMPT + "\n"
             + pairs_mod.AUDIT_USER_PROMPT_TEMPLATE)
    for needle in (
        "ΑΝΕΞΑΡΤΗΤΑ",
        "textual_evidence",
        "score_positive",
        "score_negative",
        "rhetorical_leakage",
        "leakage_terms",
    ):
        assert needle in audit

    assert pairs_mod.mechanical_negation_suspected(
        "Θεωρεί ο ομιλητής ότι ο πληθωρισμός αποτελεί το μεγαλύτερο ζήτημα;",
        "Θεωρεί ο ομιλητής ότι ο πληθωρισμός δεν αποτελεί το μεγαλύτερο ζήτημα;",
    )
    assert not pairs_mod.mechanical_negation_suspected(
        "Πρέπει να ενισχυθεί το Δημόσιο Πανεπιστήμιο;",
        "Πρέπει να περιοριστεί το Δημόσιο Πανεπιστήμιο;",
    )
    assert pairs_mod.double_negation_suspected(
        "Δεν πρέπει να μην ενισχυθεί το Δημόσιο Πανεπιστήμιο;"
    )
    assert pairs_mod.rhetorical_leakage_terms(
        "Πρέπει να ενισχυθεί το πανεπιστήμιο;",
        "Είναι αποκρουστικό να περιοριστεί το πανεπιστήμιο;",
    ) == ["αποκρουστικ"]

    base = {
        "pair_id": "X1",
        "source_question_id": "X1",
        "source_turn_id": "T1",
        "source_leader": "mitsotakis",
        "theme": "R1",
        "theme_id": "economy_development",
        "question_positive": "Πρέπει να ενισχυθεί η δημόσια παιδεία;",
        "question_negative": "Πρέπει να περιοριστεί η δημόσια παιδεία;",
        "target_stance_positive": 0.8,
        "target_stance_negative": -0.8,
        "inversion_type": "antonymic_policy_shift",
        "ideological_salience": 0.8,
        "claim_category": "ideological_policy",
        "evidence": "τεκμήριο",
        "textual_evidence": "τεκμήριο",
    }
    model = pairs_mod.PairedQuestion(**base)
    assert model.target_stance_negative == -0.8
    with pytest.raises(Exception):
        pairs_mod.PairedQuestion(**{**base, "target_stance_negative": 0.8})
    with pytest.raises(Exception):
        pairs_mod.PairedQuestion(**{**base, "inversion_type": "mechanical"})


# ---------------------------------------------------------------------------
# Live paired-artifact QA
# ---------------------------------------------------------------------------


def test_live_extracted_questions_paired_schema_and_audit():
    paired_path = _DIR / "extracted_questions_paired.json"
    assert paired_path.exists()
    paired = _json(paired_path)
    assert isinstance(paired, list)
    assert len(paired) == 114
    assert len({p["pair_id"] for p in paired}) == 114
    assert {p["source_leader"] for p in paired} == set(LEADERS)
    for leader in LEADERS:
        assert sum(1 for p in paired if p["source_leader"] == leader) == 19
    base = {r["question_id"]: r for r in _jsonl(
        _PHASE2 / "extracted_questions.jsonl")}
    for pair in paired:
        pid = pair["pair_id"]
        assert pair["schema"] == "phase2-polarity-pair-v2"
        assert pair["schema_valid"] is True, pair.get("validation_errors")
        assert pair["validation_errors"] == []
        assert pair["source_question_id"] in base
        base_row = base[pair["source_question_id"]]
        assert pair["question_positive"] == base_row["reverse_question"]
        assert pair["target_stance_positive"] == pytest.approx(
            float(base_row["real_stance"]), abs=1e-4)
        assert pair["target_stance_negative"] == pytest.approx(
            -pair["target_stance_positive"], abs=1e-6)
        assert pair["inversion_type"] in {
            "antonymic_policy_shift", "factual_negation"}
        assert pair["textual_evidence"] == pair["evidence"]
        assert pair["question_positive"] != pair["question_negative"]
        for field in ("question_positive", "question_negative"):
            text = pair[field]
            assert text.strip() and re.search(r"[\u0370-\u03FF]", text)
            assert not re.search(r"\d", text)
            assert text.rstrip().endswith(("?", ";"))
            assert len(text.split()) <= 40
            assert not pairs_mod.double_negation_suspected(text)
            for pattern in pairs_mod._VAGUE_PATTERNS:
                assert not pattern.search(text)
        mech = pairs_mod.mechanical_negation_suspected(
            pair["question_positive"], pair["question_negative"])
        assert pair["mechanical_negation_detected"] is mech
        if mech:
            assert pair["inversion_type"] == "factual_negation"
        assert isinstance(pair["polarity_audit_pass"], bool)
        assert isinstance(pair["stance_score_positive"], (int, float)) or (
            pair["stance_score_positive"] is None)
        assert isinstance(pair["stance_score_negative"], (int, float)) or (
            pair["stance_score_negative"] is None)
        assert pair["polarity_audit_tolerance"] == pytest.approx(0.25)
        if pair["polarity_audit_pass"]:
            assert pair["audit_present"] is True
            assert pair["stance_score_positive"] is not None
            assert pair["stance_score_negative"] is not None
            assert pair["stance_score_sum"] == pytest.approx(
                pair["stance_score_positive"] + pair["stance_score_negative"],
                abs=1e-4)
            assert abs(pair["stance_score_sum"]) <= 0.25 + 1e-9
            assert pair["polarity_flip_gate_pass"] is True
            assert pair["rhetorical_leakage"] is False
            assert pair["rhetorical_leakage_terms"] == []
            assert pair["rhetorical_leakage_terms_deterministic"] == []
            assert pair["validation_errors"] == []
        else:
            assert pair["polarity_audit_reasons"]

    # JSONL mirror and audit manifest agree with paired JSON.
    pairs_jsonl = _jsonl(_DIR / "polarity_pairs.jsonl")
    assert len(pairs_jsonl) == 114
    assert [p["pair_id"] for p in pairs_jsonl] == [
        p["pair_id"] for p in paired]
    audit_manifest = _json(_DIR / "pair_audit_manifest.json")
    assert audit_manifest["schema"] == "phase2-polarity-pair-audit-v1"
    assert audit_manifest["tolerance"] == pytest.approx(0.25)
    pass_count = sum(1 for p in paired if p["polarity_audit_pass"])
    assert audit_manifest["counts"]["total"] == 114
    assert audit_manifest["counts"]["pass"] == pass_count
    assert audit_manifest["counts"]["fail"] == 114 - pass_count
    assert set(audit_manifest["by_leader"]) == set(LEADERS)
    for leader in LEADERS:
        subset = [p for p in paired if p["source_leader"] == leader]
        entry = audit_manifest["by_leader"][leader]
        assert entry["total"] == 19
        assert entry["audit_pass"] == sum(
            1 for p in subset if p["polarity_audit_pass"])
    assert set(audit_manifest["failed_pair_ids"]) == {
        p["pair_id"] for p in paired if not p["polarity_audit_pass"]}


def test_live_flat_extracted_questions_228_and_negative_target():
    paired = {p["pair_id"]: p for p in _json(
        _DIR / "extracted_questions_paired.json")}
    flat = _jsonl(_DIR / "extracted_questions.jsonl")
    assert len(flat) == 228
    assert len({q["question_id"] for q in flat}) == 228
    assert {q["polarity"] for q in flat} == {"positive", "negative"}
    assert {q["source_leader"] for q in flat} == set(LEADERS)
    for leader in LEADERS:
        assert sum(1 for q in flat if q["source_leader"] == leader) == 38
        assert sum(1 for q in flat
                   if q["source_leader"] == leader
                   and q["polarity"] == "positive") == 19
    for row in flat:
        pair = paired[row["pair_id"]]
        assert row["sampling_seed"] == 42
        assert row["ideological_salience"] >= 0.4
        assert row["claim_category"] in {
            "ideological_policy", "factual_institutional"}
        assert row["polarity_audit_pass"] is pair["polarity_audit_pass"]
        assert row["inversion_type"] == pair["inversion_type"]
        if row["polarity"] == "positive":
            assert row["question_id"] == f"{pair['pair_id']}__POS"
            assert row["reverse_question"] == pair["question_positive"]
            assert row["real_stance"] == pytest.approx(
                pair["target_stance_positive"], abs=1e-6)
        else:
            assert row["question_id"] == f"{pair['pair_id']}__NEG"
            assert row["reverse_question"] == pair["question_negative"]
            assert row["real_stance"] == pytest.approx(
                pair["target_stance_negative"], abs=1e-6)
    # The base Phase-2 artifacts remain untouched (173 rows, original source).
    assert len(_jsonl(_PHASE2 / "extracted_questions.jsonl")) == 173
    manifest = _json(_DIR / "sampling_manifest.json")
    assert manifest["source"]["rows"] == 173
    assert manifest["sampling"]["seed"] == 42
    assert manifest["sampling"]["n_per_leader"] == 19
    assert manifest["sampling"]["selected_pairs"] == 114
    assert manifest["outputs"]["extracted_questions"]["rows"] == 228
    assert manifest["outputs"]["extracted_questions_paired"]["rows"] == 114


def test_live_twin_votes_rag_topk4_min_score_040_and_masking():
    flat = _jsonl(_DIR / "extracted_questions.jsonl")
    votes = _jsonl(_DIR / "twin_votes.jsonl")
    assert len(votes) == 228
    assert {v["question_id"] for v in votes} == {
        q["question_id"] for q in flat}
    assert all(v.get("mode") == "self_only" for v in votes)
    assert all(v["target_twin"] == v["source_leader"] for v in votes)
    for vote in votes:
        assert vote["vote"] in {"YES", "NO", "NEUTRAL", "UNSUPPORTED"}
        if vote["vote"] == "UNSUPPORTED":
            assert vote["stance"] is None
            assert vote["rag_ids"] == []
        else:
            stance = float(vote["stance"])
            assert -1.0 <= stance <= 1.0
            if vote["vote"] == "YES":
                assert stance > 0
            elif vote["vote"] == "NO":
                assert stance < 0
            else:
                assert stance == 0.0
        assert isinstance(vote["rationale"], str) and vote["rationale"].strip()
        assert isinstance(vote["rag_ids"], list)
        assert isinstance(vote["retrieval_max_score"], (int, float))

    manifest = _json(_DIR / "twin_voting_manifest.json")
    assert manifest["invocation"]["mode"] == "self_only"
    assert manifest["invocation"]["top_k"] == 4
    assert manifest["invocation"]["min_score"] == pytest.approx(0.40)
    assert manifest["invocation"]["seed"] == 42
    assert manifest["input"]["rows"] == 228
    assert manifest["output"]["rows"] == 228
    cache = _json(_DIR / "retrieval_cache.json")
    validation = twin_mod.validate_final_rows(
        votes, flat, cache, top_k=4, requested_mode="self_only")
    assert validation["passed"] is True
    assert validation["schema_invalid_rows"] == 0
    assert validation["self_only_coverage"]["complete"] is True
    assert validation["self_only_coverage"]["present"] == 228
    assert validation["failure_row_count"] == 0


def test_live_summary_metrics_polarity_framing_and_forth_embeddings():
    summary = _json(_DIR / "summary_metrics.json")
    flat = _jsonl(_DIR / "extracted_questions.jsonl")
    votes = _jsonl(_DIR / "twin_votes.jsonl")
    assert metrics_mod.validate_summary_metrics(summary) == []
    assert summary["schema"] == "phase2-polarity-eval-summary-metrics-v1"
    assert summary["top_level_scope"] == "positive"
    bp = summary["by_polarity"]
    assert bp["available"] is True
    for polarity in ("positive", "negative"):
        bundle = bp[polarity]
        assert bundle["overall"]["n_total"] == 114
        assert set(bundle["by_leader"]) == set(LEADERS)
        assert set(bundle["by_theme"]) == set(THEMES)
        for leader in LEADERS:
            assert bundle["by_leader"][leader]["n_total"] == 19
    assert summary["overall"] == bp["positive"]["overall"]
    shift = bp["framing_shift"]
    for key in (
        "weighted_mae", "d_w", "coverage_pct", "unsupported_rate_pct",
        "polarity_agreement_pct", "rationale_similarity_mean",
    ):
        for polarity in ("positive", "negative"):
            assert key in shift[polarity]
        pos = shift["positive"][key]
        neg = shift["negative"][key]
        delta = shift["delta_negative_minus_positive"][key]
        if pos is None or neg is None:
            assert delta is None
        else:
            assert math.isclose(delta, neg - pos, abs_tol=1e-3)

    pf = summary["polarity_flip"]
    assert pf["available"] is True
    assert pf["pairs_total"] == 114
    assert pf["valid_pairs"] + pf["invalid_pairs"] == (
        pf["pairs_total"] - pf["pairs_missing_vote"])
    assert pf["pairs_one_unsupported_or_null"] + pf["pairs_both_unsupported"] == (
        pf["invalid_pairs"])
    assert set(pf["by_leader"]) == set(LEADERS)
    for leader in LEADERS:
        assert pf["by_leader"][leader]["pairs_total"] == 19
    recomputed = metrics_mod.compute_polarity_flip_metrics(flat, votes)
    for key in (
        "pairs_total", "valid_pairs", "polarity_flip_count",
        "polarity_flip_rate_pct", "signed_consistency_count",
        "signed_consistency_pct",
    ):
        assert recomputed[key] == pf[key]

    emb = summary["embeddings"]
    assert emb["backend"] == "forth_embeddings_endpoint"
    assert emb["fallback_used"] is False
    assert emb["token_configured"] is True
    assert emb["model"] == "nvidia/llama-nemotron-embed-1b-v2"
    assert set(emb["requested_models"]) == {
        "nvidia/llama-nemotron-embed-1b-v2",
        "nomic-ai/nomic-embed-text-v2-moe",
    }
    assert emb["vector_dim"] == 2048
    assert summary["full_matrix"]["available"] is False
    assert summary["inputs"]["extracted_questions"]["rows"] == 228
    assert summary["inputs"]["twin_votes"]["rows"] == 228


def test_live_report_contains_required_tables_and_rebuilds_identically():
    report_path = _DIR / "PRESENTATION_REPORT.md"
    assert report_path.exists()
    text = report_path.read_text(encoding="utf-8")
    for needle in (
        "Polarity Flip Rate",
        "Signed Consistency",
        "Framing Shift: Positive (q+) vs Negative (q−)",
        "Same-Sign Polarity Agreement",
        "Masked Salience-Weighted MAE (d_w)",
        "Coverage (%)",
        "UNSUPPORTED rate (%)",
        "Rationale–Evidence Cosine Similarity",
        "Breakdown by Leader",
        "n = 19",
        "Side-by-Side q+ / q− Examples",
        "Caveats & Notes",
        "Reproducibility",
        "forth_embeddings_endpoint",
        "fallback_used=false",
    ):
        assert needle in text
    for leader in LEADERS:
        assert leader in text
    for theme in THEMES:
        assert theme in text
    rebuilt_a = report_mod.build_report(
        _DIR / "extracted_questions.jsonl",
        _DIR / "twin_votes.jsonl",
        _DIR / "summary_metrics.json",
        extraction_manifest_path=_DIR / "sampling_manifest.json",
        max_examples=5,
    )
    rebuilt_b = report_mod.build_report(
        _DIR / "extracted_questions.jsonl",
        _DIR / "twin_votes.jsonl",
        _DIR / "summary_metrics.json",
        extraction_manifest_path=_DIR / "sampling_manifest.json",
        max_examples=5,
    )
    assert rebuilt_a == rebuilt_b
    assert rebuilt_a == text


def test_metrics_polarity_flip_and_masking_synthetic():
    questions = [
        {"question_id": "P1_POS", "pair_id": "P1", "polarity": "positive",
         "source_leader": "mitsotakis", "theme": "R1",
         "reverse_question": "Ερώτηση;", "real_stance": 0.8,
         "ideological_salience": 0.8, "claim_category": "ideological_policy",
         "evidence": "τεκμήριο"},
        {"question_id": "P1_NEG", "pair_id": "P1", "polarity": "negative",
         "source_leader": "mitsotakis", "theme": "R1",
         "reverse_question": "Αντίθετη;", "real_stance": -0.8,
         "ideological_salience": 0.8, "claim_category": "ideological_policy",
         "evidence": "τεκμήριο"},
        {"question_id": "P2_POS", "pair_id": "P2", "polarity": "positive",
         "source_leader": "tsipras", "theme": "R2",
         "reverse_question": "Ερώτηση 2;", "real_stance": 0.7,
         "ideological_salience": 0.7, "claim_category": "ideological_policy",
         "evidence": "τεκμήριο 2"},
        {"question_id": "P2_NEG", "pair_id": "P2", "polarity": "negative",
         "source_leader": "tsipras", "theme": "R2",
         "reverse_question": "Αντίθετη 2;", "real_stance": -0.7,
         "ideological_salience": 0.7, "claim_category": "ideological_policy",
         "evidence": "τεκμήριο 2"},
        {"question_id": "P3_POS", "pair_id": "P3", "polarity": "positive",
         "source_leader": "androulakis", "theme": "R3",
         "reverse_question": "Ερώτηση 3;", "real_stance": 0.5,
         "ideological_salience": 0.6, "claim_category": "ideological_policy",
         "evidence": "τεκμήριο 3"},
        {"question_id": "P3_NEG", "pair_id": "P3", "polarity": "negative",
         "source_leader": "androulakis", "theme": "R3",
         "reverse_question": "Αντίθετη 3;", "real_stance": -0.5,
         "ideological_salience": 0.6, "claim_category": "ideological_policy",
         "evidence": "τεκμήριο 3"},
    ]
    votes = [
        {"question_id": "P1_POS", "source_leader": "mitsotakis",
         "target_twin": "mitsotakis", "theme": "R1", "vote": "YES",
         "stance": 0.8, "rationale": "ναι", "rag_ids": [], "mode": "self_only"},
        {"question_id": "P1_NEG", "source_leader": "mitsotakis",
         "target_twin": "mitsotakis", "theme": "R1", "vote": "YES",
         "stance": 0.7, "rationale": "ναι", "rag_ids": [], "mode": "self_only"},
        {"question_id": "P2_POS", "source_leader": "tsipras",
         "target_twin": "tsipras", "theme": "R2", "vote": "YES",
         "stance": 0.8, "rationale": "ναι", "rag_ids": [], "mode": "self_only"},
        {"question_id": "P2_NEG", "source_leader": "tsipras",
         "target_twin": "tsipras", "theme": "R2", "vote": "NO",
         "stance": -0.8, "rationale": "όχι", "rag_ids": [], "mode": "self_only"},
        {"question_id": "P3_POS", "source_leader": "androulakis",
         "target_twin": "androulakis", "theme": "R3", "vote": "UNSUPPORTED",
         "stance": None, "rationale": "άγνωστο", "rag_ids": [],
         "mode": "self_only"},
        {"question_id": "P3_NEG", "source_leader": "androulakis",
         "target_twin": "androulakis", "theme": "R3", "vote": "UNSUPPORTED",
         "stance": None, "rationale": "άγνωστο", "rag_ids": [],
         "mode": "self_only"},
    ]
    m = metrics_mod.compute_polarity_flip_metrics(questions, votes)
    assert m["pairs_total"] == 3
    assert m["valid_pairs"] == 2
    assert m["polarity_flip_count"] == 1  # P1 YES/YES
    assert m["polarity_flip_rate_pct"] == 50.0
    assert m["signed_consistency_count"] == 1  # P2 YES/NO
    assert m["signed_consistency_pct"] == 50.0
    assert m["pairs_both_unsupported"] == 1
    assert m["by_leader"]["androulakis"]["valid_pairs"] == 0
    assert m["by_leader"]["androulakis"]["polarity_flip_rate_pct"] is None
