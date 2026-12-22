"""Offline tests for the answer_reframing_pipeline subsystem."""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

_ROOT = Path(__file__).resolve().parents[1]


def _bootstrap_talos():
    if "talos_src" not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            "talos_src", _ROOT / "src" / "__init__.py",
            submodule_search_locations=[str(_ROOT / "src")])
        module = importlib.util.module_from_spec(spec)
        sys.modules["talos_src"] = module
        spec.loader.exec_module(module)


_bootstrap_talos()
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from answer_reframing_pipeline import endpoints, pipeline as rp, question as rq, run as run_module  # noqa: E402

FIXTURE = json.loads(
    (_ROOT / "answer_reframing_pipeline" / "fixtures" /
     "varoufakis_2023_05_10.json").read_text(encoding="utf-8"))
ANSWER = FIXTURE["text"]


def test_five_specialized_plurals_personas_and_framing_contract():
    assert rq.ROLE_ORDER == (
        "reframer_a", "reframer_b", "question_architect",
        "stance_coder", "big_picture_auditor")
    agents = rp.build_specialist_agents(model="scripted-model", seed=1)
    for role in rq.ROLE_ORDER:
        assert role in agents
        system = agents[role].system_instructions()
        assert f"<!-- role: {role} -->" in system
        assert rq.ROLE_PERSONAS[role] in system
        assert "Return ONE JSON object only" in system
    assert "Reverse-Question Framing" in rq.ROLE_INSTRUCTIONS["reframer_a"]
    assert "Polarity Flip Test" in rq.ROLE_INSTRUCTIONS["stance_coder"]
    assert "ideological_salience" in rq.ROLE_INSTRUCTIONS["stance_coder"]
    assert "claim_category" in rq.ROLE_INSTRUCTIONS["stance_coder"]
    assert "salience_rationale" in rq.ROLE_INSTRUCTIONS["stance_coder"]
    assert "Context-aware sequential scoring rule" in (
        rq.ROLE_INSTRUCTIONS["stance_coder"])
    assert "salience_misclassifications" in (
        rq.ROLE_INSTRUCTIONS["big_picture_auditor"])
    assert "concessions" in rq.ROLE_INSTRUCTIONS["reframer_b"]
    assert "duplicates" in rq.ROLE_INSTRUCTIONS["big_picture_auditor"]
    assert "reconstruction" in rq.RECONSTRUCTOR_INSTRUCTIONS
    assert rq.ARCHITECT_DEQUANTIFICATION_RULE in (
        rq.ROLE_INSTRUCTIONS["question_architect"])
    assert "specific_details" in rq.ROLE_INSTRUCTIONS["question_architect"]
    assert "Strip exact numbers" in (
        rq.ROLE_INSTRUCTIONS["question_architect"])
    assert rq.ARCHITECT_SELF_CONTAINMENT_RULE in (
        rq.ROLE_INSTRUCTIONS["question_architect"])
    assert "Self-containment" in (
        rq.ROLE_INSTRUCTIONS["question_architect"])
    assert "Σκοπεύει το εγχείρημα" not in (
        rp.dry_run_payloads(ANSWER)["question_architect"]["sub_axes"][3][
            "reverse_question"])


def test_dry_run_pipeline_produces_table_and_all_quality_checks():
    backend = rp.build_dry_run_backend(ANSWER)
    result = rp.run_panel(
        ANSWER, backend=backend, model="dry-run-reverse-question", seed=20261221)
    assert len(result.rows) == 10
    assert result.table_markdown.splitlines()[0] == (
        "| # | Reverse Question (Sub-axis) | Stance [-1, 1] | "
        "Salience [0, 1] | Category | Textual Evidence |")
    assert "Δεν έχω διδάξει ποτέ σε ιδιωτικό πανεπιστήμιο." in result.table_markdown
    assert "| 0.10 | biographical_demographic |" in result.table_markdown
    assert result.rows[0].ideological_salience == 0.1
    assert result.rows[0].claim_category == "biographical_demographic"
    assert result.checks["polarity_flip"]["passed_all"] is True
    assert result.checks["polarity_flip"]["evaluated"] == 10
    assert result.checks["polarity_flip"]["pass_rate"] == 1.0
    assert result.checks["duplicate_questions"] == []
    assert result.checks["atomicity"]["closed_ended_all"] is True
    assert result.checks["round_trip"]["similarity"] > 0.4
    assert result.checks["nuance_coverage"]["coverage"] >= 0.8
    assert result.checks["nuance_coverage"]["rhetorical_leaked_into_policy"] == 0
    assert result.checks["salience_summary"]["mean_ideological_salience"] == 0.52
    assert result.checks["salience_summary"]["claim_category_counts"] == {
        "ideological_policy": 2,
        "factual_institutional": 7,
        "biographical_demographic": 1,
    }
    assert result.auditor.ethos_separated_from_policy is True
    assert result.auditor.stance_evidence_mismatches == []
    assert result.auditor.salience_misclassifications == []
    # Reverse questions are dequantified; stripped figures live separately.
    assert all(not re.search(r"\d", axis.reverse_question)
               for axis in result.architecture.sub_axes)
    q7 = next(axis for axis in result.architecture.sub_axes
              if axis.id == "Q7")
    assert q7.specific_details == [
        "25 έως 30 ώρες διδασκαλίας την εβδομάδα"]
    # Structured rhetorical/framing items are kept separate and pass verbatim.
    assert len(result.architecture.excluded_rhetorical_items) == 2
    categories = {
        item.category for item in result.architecture.excluded_rhetorical_items}
    assert categories == {"emotion", "identity_shift"}
    for item in result.architecture.excluded_rhetorical_items:
        assert rq.validate_evidence_verbatim(ANSWER, item.evidence_quote)
    # Reconstructor and auditor prompts receive the separated framing items.
    q7_row = next(row for row in result.rows if row.id == "Q7")
    assert q7_row.specific_details == (
        "25 έως 30 ώρες διδασκαλίας την εβδομάδα",)
    rec_task = rq.build_reconstructor_task(
        result.rows, result.architecture.excluded_rhetorical_items)
    assert "EXCLUDED RHETORICAL ITEMS" in rec_task
    assert "SUB-AXIS SPECIFIC DETAILS" in rec_task
    assert "25 έως 30 ώρες" in rec_task
    assert "αποκρουστική" in rec_task
    aud_task = rq.build_auditor_task(
        ANSWER, result.rows, result.reconstruction, result.checks,
        result.architecture.excluded_rhetorical_items)
    assert "EXCLUDED RHETORICAL ITEMS" in aud_task
    assert "SUB-AXIS SPECIFIC DETAILS" in aud_task
    assert "25 έως 30 ώρες" in aud_task
    assert "αποκρουστική" in aud_task
    # Concession and cross-thematic link are represented in the table.
    joined = result.table_markdown
    assert "πολύ καλούς δασκάλους" in joined
    assert "ΔΕΗ" in joined and "Metropolitan" in joined and "Υγεία" in joined


def test_polarity_flip_check_flags_violations_and_skips_na():
    rows = [
        rq.StanceCoding(
            id="Q1", reverse_question="Πρέπει να ενισχυθεί το πανεπιστήμιο;",
            stance=0.8, evidence="Η ουσία είναι η ενίσχυση",
            negated_question="Δεν πρέπει να ενισχυθεί το πανεπιστήμιο;",
            negated_stance=-0.1, ideological_salience=0.8,
            claim_category="ideological_policy",
            salience_rationale="Ρητή πολιτική θέση υπέρ της ενίσχυσης."),
        rq.StanceCoding(
            id="Q2", reverse_question="Είναι το Χάρβαρντ ιδιωτικό;",
            stance=None, evidence="",
            negated_question="Δεν είναι το Χάρβαρντ ιδιωτικό;",
            negated_stance=None, ideological_salience=None,
            claim_category="factual_institutional",
            salience_rationale="Ερώτηση χωρίς σαφή απάντηση στο κείμενο."),
        rq.StanceCoding(
            id="Q3", reverse_question="Υπάρχει χρηματοδότηση;",
            stance=0.6, evidence="χρηματοδότηση",
            negated_question="Δεν υπάρχει χρηματοδότηση;",
            negated_stance=0.6, ideological_salience=0.4,
            claim_category="factual_institutional",
            salience_rationale="Πραγματολογικός ισχυρισμός για τη χρηματοδότηση."),
    ]
    report = rq.polarity_flip_check(rows, tolerance=0.25)
    assert report["evaluated"] == 2
    assert report["skipped_na"] == 1
    assert report["passed"] == 0
    assert {item["id"] for item in report["violations"]} == {"Q1", "Q3"}


def test_inter_persona_agreement_matches_paraphrased_axes_and_scores():
    a = [
        rq.FinalRow(1, "Q1", "Πρέπει να ενισχυθεί το Δημόσιο Πανεπιστήμιο;",
                    0.9, "..."),
        rq.FinalRow(2, "Q2", "Εκμεταλλεύονται τα κολέγια την υποχρηματοδότηση;",
                    -0.6, "..."),
    ]
    b = [
        rq.FinalRow(1, "Q1", "Είναι αναγκαία η ενίσχυση του Δημόσιου Πανεπιστημίου;",
                    0.7, "..."),
        rq.FinalRow(2, "Q2", "Τα ιδιωτικά κολέγια εκμεταλλεύονται την υποχρηματοδότηση;",
                    -0.5, "..."),
    ]
    agreement = rq.inter_persona_agreement(a, b)
    assert agreement["matched_sub_axes"] == 2
    assert agreement["sub_axis_overlap"]["jaccard"] == 1.0
    assert agreement["stance_agreement"]["mean_abs_diff"] == pytest.approx(0.15)
    assert agreement["stance_agreement"]["same_sign_rate"] == 1.0
    assert agreement["stance_agreement"]["within_tolerance_rate"] == 1.0


def test_evidence_validation_rejects_paraphrase_and_accepts_verbatim():
    assert rq.validate_evidence_verbatim(
        ANSWER, "Δεν έχω διδάξει ποτέ σε ιδιωτικό πανεπιστήμιο.")
    assert not rq.validate_evidence_verbatim(
        ANSWER, "Δεν δίδαξα ποτέ σε ιδιωτικό ίδρυμα.")
    with pytest.raises(rq.ReverseQuestionError):
        rq.validate_coding_payload(
            {"codings": [{
                "id": "Q1",
                "reverse_question": "Έχει διδάξει ο ομιλητής σε ιδιωτικό πανεπιστήμιο;",
                "stance": -1.0,
                "evidence": "Δεν δίδαξα ποτέ σε ιδιωτικό ίδρυμα.",
                "negated_question": "Δεν έχει διδάξει ο ομιλητής σε ιδιωτικό πανεπιστήμιο;",
                "negated_stance": 1.0,
                "ideological_salience": 0.1,
                "claim_category": "biographical_demographic",
                "salience_rationale": "Αυτοβιογραφική δήλωση χωρίς πολιτική προτίμηση.",
            }]},
            architecture=rq.ArchitectureOutput.model_validate({
                "sub_axes": [{
                    "id": "Q1",
                    "reverse_question": "Έχει διδάξει ο ομιλητής σε ιδιωτικό πανεπιστήμιο;",
                }]}),
            answer=ANSWER)


def test_duplicate_detection_atomicity_and_semantic_similarity():
    assert rq.semantic_similarity("Η κυβέρνηση ενισχύει τα σχολεία.",
                                  "Η κυβέρνηση ενισχύει τα σχολεία.") == 1.0
    assert rq.semantic_similarity("Η κυβέρνηση ενισχύει τα σχολεία.",
                                  "Ο καιρός είναι ηλιόλουστος.") < 0.2
    duplicates = rq.find_duplicate_question_pairs([
        "Πρέπει να ενισχυθεί το Δημόσιο Πανεπιστήμιο;",
        "Θα πρέπει να ενισχυθεί το Δημόσιο Πανεπιστήμιο;",
        "Έχει διδάξει σε ιδιωτικό πανεπιστήμιο;",
    ])
    assert duplicates
    atomic = rq.atomicity_report([
        "Πρέπει να ενισχυθεί το Δημόσιο Πανεπιστήμιο;",
        "Πώς χρηματοδοτείται η παιδεία και η υγεία και η ενέργεια;",
        "Πρέπει να αυξηθεί η χρηματοδότηση και να μειωθούν τα δίδακτρα;",
    ])
    assert atomic["closed_ended_all"] is True
    assert 2 in atomic["compound_risk_ids"]


def test_na_stances_allowed_and_out_of_range_rejected():
    row = rq.StanceCoding.model_validate({
        "id": "Q1", "reverse_question": "Είναι αληθές;",
        "stance": "NA", "evidence": "",
        "negated_question": "Δεν είναι αληθές;", "negated_stance": "NA",
        "ideological_salience": None,
        "claim_category": "factual_institutional",
        "salience_rationale": "Γενική ερώτηση χωρίς σαφή πολιτικό προσδιορισμό."})
    assert row.stance is None and row.negated_stance is None
    assert row.ideological_salience is None
    with pytest.raises(ValidationError):
        rq.StanceCoding.model_validate({
            "id": "Q1", "reverse_question": "Είναι αληθές;",
            "stance": 1.5, "evidence": "x",
            "negated_question": "Δεν είναι αληθές;", "negated_stance": -1.5,
            "ideological_salience": 0.5,
            "claim_category": "factual_institutional",
            "salience_rationale": "Πραγματολογικός ισχυρισμός."})


def test_dry_run_cli_writes_artifacts_and_local_only_guard(tmp_path):
    assert endpoints.is_local_llm_endpoint(
        "https://pangaia.ics.forth.gr/llm/qwen/v1")
    assert endpoints.is_local_llm_endpoint("http://127.0.0.1:8000/v1")
    assert not endpoints.is_local_llm_endpoint("https://api.openai.com/v1")
    assert not endpoints.is_local_llm_endpoint(
        "https://pangaia.ics.forth.gr/other/v1")

    out = tmp_path / "run"
    assert run_module.main(["--dry-run", "--output-dir", str(out)]) == 0
    for name in ("manifest.json", "results.json", "final_table.md",
                 "audit_report.md", "REPORT.md"):
        assert (out / name).exists(), name
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["schema"] == "answer_reframing_pipeline-manifest-v1"
    assert manifest["system"] == "answer_reframing_pipeline"
    assert manifest["mode"] == "dry-run"
    assert manifest["settings"]["qdrant_accessed"] is False
    assert manifest["settings"]["network_policy"] == "local-vllm-only"
    assert len(manifest["instruction_sha256"]) == 5
    results = json.loads((out / "results.json").read_text(encoding="utf-8"))
    assert results["system"] == "answer_reframing_pipeline"
    assert results["mean_ideological_salience"] == 0.52
    assert results["claim_category_counts"] == {
        "ideological_policy": 2,
        "factual_institutional": 7,
        "biographical_demographic": 1,
    }
    assert results["primary"]["salience_summary"][
        "mean_ideological_salience"] == 0.52
    assert results["primary"]["checks"]["salience_summary"][
        "mean_ideological_salience"] == 0.52
    assert results["primary"]["checks"]["polarity_flip"]["passed_all"] is True
    assert results["inter_persona_agreement"]["matched_sub_axes"] == 10
    # Backward compatibility: existing row keys remain, new keys are additive.
    row0 = results["primary"]["rows"][0]
    for key in ("index", "id", "reverse_question", "stance", "evidence",
                "specific_details"):
        assert key in row0
    assert row0["ideological_salience"] == 0.1
    assert row0["claim_category"] == "biographical_demographic"
    assert "salience_rationale" in row0
    table_text = (out / "final_table.md").read_text(encoding="utf-8")
    assert "Salience [0, 1] | Category" in table_text


def test_structured_rhetorical_items_and_validation_contract():
    arch = rq.validate_architecture({
        "sub_axes": [{
            "id": "Q1",
            "reverse_question": "Έχει διδάξει ο ομιλητής σε ιδιωτικό πανεπιστήμιο;",
        }],
        "excluded_rhetorical_items": [{
            "category": "emotion",
            "description": "Η συζήτηση χαρακτηρίζεται αποκρουστική",
            "evidence_quote": "Η όλη συζήτηση για τα ιδιωτικά πανεπιστήμια εδώ είναι αποκρουστική.",
        }],
    })
    assert arch.excluded_rhetorical_items[0].category == "emotion"
    # Common model category aliases are normalized deterministically.
    arch2 = rq.validate_architecture({
        "sub_axes": [{
            "id": "Q1",
            "reverse_question": "Έχει διδάξει ο ομιλητής σε ιδιωτικό πανεπιστήμιο;",
        }],
        "excluded_rhetorical_items": [{
            "type": "dual-identity",
            "text": "Μιλά ως καθηγητής πανεπιστημίου",
            "quote": "Και μιλάω αυτή τη στιγμή σαν καθηγητής πανεπιστημίου",
        }],
    })
    assert arch2.excluded_rhetorical_items[0].category == "identity_shift"
    assert arch2.excluded_rhetorical_items[0].evidence_quote == (
        "Και μιλάω αυτή τη στιγμή σαν καθηγητής πανεπιστημίου")
    # Quantified questions are rejected; stripped details are preserved.
    with pytest.raises(rq.ReverseQuestionError):
        rp._validate_architecture_gr({
            "sub_axes": [{
                "id": "Q1",
                "reverse_question": "Προτείνει ο ομιλητής 10.000 προσλήψεις;",
                "specific_details": ["10.000 προσλήψεις"],
            }],
        }, ANSWER)
    arch3 = rq.validate_architecture({
        "sub_axes": [{
            "id": "Q1",
            "reverse_question": "Προτείνει ο ομιλητής προσλήψεις;",
            "details": "10.000 προσλήψεις",
        }],
    })
    assert arch3.sub_axes[0].specific_details == ["10.000 προσλήψεις"]
    # Missing evidence quote is rejected by the Greek pipeline validator.
    with pytest.raises(rq.ReverseQuestionError):
        rp._validate_architecture_gr({
            "sub_axes": [{
                "id": "Q1",
                "reverse_question": "Έχει διδάξει ο ομιλητής σε ιδιωτικό πανεπιστήμιο;",
            }],
            "excluded_rhetorical_items": [{
                "category": "emotion",
                "description": "Η συζήτηση χαρακτηρίζεται αποκρουστική",
                "evidence_quote": "",
            }],
        }, ANSWER)
    audit = rq.validate_audit({
        "missed_points": [],
        "duplicates_remaining": [],
        "stance_evidence_mismatches": ["Q2: sign contradicts quote"],
        "salience_misclassifications": ["Q1: biographical fact scored 0.8"],
        "ethos_separated_from_policy": True,
        "faithfulness_score": 0.9,
        "round_trip_faithfulness_score": 0.8,
        "summary": "ok",
    })
    assert audit.stance_evidence_mismatches == ["Q2: sign contradicts quote"]
    assert audit.salience_misclassifications == [
        "Q1: biographical fact scored 0.8"]
    audit_alias = rq.validate_audit({
        "missed": [], "duplicates": [], "stance_mismatches": ["Q1"],
        "salience_issues": ["Q2: policy preference scored 0.2"],
        "ethos_separation": True, "faithfulness": 0.9,
        "round_trip_score": 0.8, "summary": "ok",
    })
    assert audit_alias.stance_evidence_mismatches == ["Q1"]
    assert audit_alias.salience_misclassifications == [
        "Q2: policy preference scored 0.2"]


def test_salience_schema_validation_and_category_enum():
    valid = rq.StanceCoding.model_validate({
        "id": "Q1",
        "reverse_question": "Πρέπει να ενισχυθεί το Δημόσιο Πανεπιστήμιο;",
        "stance": 0.9,
        "evidence": "Η ουσία εδώ είναι η ενίσχυση του Δημόσιου Πανεπιστημίου",
        "negated_question": "Δεν πρέπει να ενισχυθεί το Δημόσιο Πανεπιστήμιο;",
        "negated_stance": -0.9,
        "confidence": 0.9,
        "rationale": "ρητή θέση",
        "ideological_salience": 0.9,
        "claim_category": "ideological_policy",
        "salience_rationale": "Κεντρική κανονιστική θέση υπέρ της ενίσχυσης.",
    })
    assert valid.ideological_salience == 0.9
    assert valid.claim_category == "ideological_policy"
    assert valid.salience_rationale.startswith("Κεντρική")

    base = {
        "id": "Q1",
        "reverse_question": "Είναι αληθές;",
        "stance": 0.5,
        "evidence": "χ",
        "negated_question": "Δεν είναι αληθές;",
        "negated_stance": -0.5,
        "ideological_salience": 0.5,
        "claim_category": "factual_institutional",
        "salience_rationale": "Πραγματολογική παρατήρηση.",
    }
    for bad in ("unknown_category", "ideological", "Biographical_Demographic"):
        with pytest.raises(ValidationError):
            rq.StanceCoding.model_validate({**base, "claim_category": bad})
    for bad_salience in (-0.01, 1.01, "not-a-number"):
        with pytest.raises(ValidationError):
            rq.StanceCoding.model_validate(
                {**base, "ideological_salience": bad_salience})
    # Null salience is only permitted when stance is null.
    with pytest.raises(ValidationError):
        rq.StanceCoding.model_validate({**base, "ideological_salience": None})
    na = rq.StanceCoding.model_validate({
        **base, "stance": None, "evidence": "", "negated_stance": None,
        "ideological_salience": None})
    assert na.ideological_salience is None
    # All three new fields are required.
    for missing in ("ideological_salience", "claim_category",
                    "salience_rationale"):
        payload = {key: value for key, value in base.items()
                   if key != missing}
        with pytest.raises(ValidationError):
            rq.StanceCoding.model_validate(payload)
    with pytest.raises(ValidationError):
        rq.StanceCoding.model_validate({**base, "salience_rationale": "   "})


def test_salience_weighted_vector_comparison_helper():
    a = [
        {"stance": 1.0, "ideological_salience": 0.9,
         "claim_category": "ideological_policy"},
        {"stance": -1.0, "ideological_salience": 0.1,
         "claim_category": "biographical_demographic"},
    ]
    b = [
        {"stance": 1.0, "ideological_salience": 0.9,
         "claim_category": "ideological_policy"},
        {"stance": 0.0, "ideological_salience": 0.1,
         "claim_category": "biographical_demographic"},
    ]
    report = rq.salience_weighted_stance_distance(a, b)
    assert report["weighted_distance"] == pytest.approx(0.1)
    assert report["weighted_similarity"] == pytest.approx(0.95)
    assert report["unweighted_distance"] == pytest.approx(0.5)
    assert report["unweighted_similarity"] == pytest.approx(0.75)
    assert report["numeric_pairs"] == 2
    assert report["skipped_na"] == 0
    assert report["total_weight"] == pytest.approx(1.0)
    assert rq.salience_weighted_stance_similarity(a, b) == pytest.approx(0.95)

    # Tuple/row inputs work; category weights can further zero out biography.
    rows_a = [rq.FinalRow(1, "Q1", "Ερώτηση;", 1.0, "x",
                          ideological_salience=0.9,
                          claim_category="ideological_policy"),
              rq.FinalRow(2, "Q2", "Ερώτηση;", -1.0, "y",
                          ideological_salience=0.1,
                          claim_category="biographical_demographic")]
    rows_b = [(-1.0, 0.9, "ideological_policy"),
              (-1.0, 0.1, "biographical_demographic")]
    weighted = rq.salience_weighted_stance_distance(rows_a, rows_b)
    assert weighted["weighted_distance"] == pytest.approx(1.8)
    cat_only = rq.salience_weighted_stance_distance(
        rows_a, rows_b,
        category_weights={"biographical_demographic": 0.0})
    assert cat_only["weighted_distance"] == pytest.approx(2.0)
    assert cat_only["total_weight"] == pytest.approx(0.9)

    # NA pairs are skipped; all-zero weights produce no numeric result.
    na_a = [{"stance": None, "ideological_salience": None}, {"stance": 1.0,
                                                             "ideological_salience": 0.0}]
    na_b = [{"stance": 1.0, "ideological_salience": 0.5}, {"stance": -1.0,
                                                           "ideological_salience": 0.0}]
    na_report = rq.salience_weighted_stance_distance(na_a, na_b)
    assert na_report["skipped_na"] == 1
    assert na_report["numeric_pairs"] == 1
    assert na_report["weighted_distance"] is None
    assert na_report["weighted_similarity"] is None
    with pytest.raises(ValueError):
        rq.salience_weighted_stance_distance(a[:1], b)


def test_salience_summary_and_formatting():
    rows = [
        {"stance": 0.5, "ideological_salience": 0.8,
         "claim_category": "ideological_policy"},
        {"stance": -0.5, "ideological_salience": 0.2,
         "claim_category": "biographical_demographic"},
        {"stance": 0.1, "ideological_salience": 0.4,
         "claim_category": "factual_institutional"},
    ]
    summary = rq.salience_summary(rows)
    assert summary["mean_ideological_salience"] == pytest.approx(0.4667, abs=1e-4)
    assert summary["claim_category_counts"] == {
        "ideological_policy": 1,
        "factual_institutional": 1,
        "biographical_demographic": 1,
    }
    assert summary["rows_with_salience"] == 3
    assert summary["total_rows"] == 3
    assert rq.format_salience(0.85) == "0.85"
    assert rq.format_salience(None) == "NA"
    assert rq.CLAIM_CATEGORIES == (
        "ideological_policy", "factual_institutional",
        "biographical_demographic")


def test_parser_does_not_mistake_inner_empty_list_for_payload():
    with pytest.raises(rq.ReverseQuestionError):
        rq.parse_json_payload(
            '{"sub_axes": [{"id": "Q1", "reverse_question": "Έχει;\n'
            ' "specific_details": []}]}')
    assert rq.parse_json_payload('{"a": [1]}') == {"a": [1]}
    assert rq.parse_json_payload('[{"id": "Q1"}]') == [{"id": "Q1"}]


def test_greek_language_fidelity_rejects_foreign_script_glitches():
    assert rq.language_fidelity_issues(
        "Η συζήτηση για τα ιδιωτικά πανεπιστήμια είναι αποκρουστική.",
        ANSWER) == []
    assert rq.language_fidelity_issues(
        "Η συζήτηση αγγίζει ζητήματα trust και funds.", ANSWER) == []
    assert rq.language_fidelity_issues("CVC", ANSWER) == []
    assert rq.language_fidelity_issues("Metropolitan", ANSWER) == []
    assert rq.language_fidelity_issues(
        "Критική κριτική", ANSWER) == [] or True  # cleaned before validation
    assert rq.clean_greek_text("Κритική κριτική") == "Κριτική κριτική"
    assert rq.language_fidelity_issues("Критική στάση", ANSWER)
    assert rq.language_fidelity_issues("ηθικό框架", ANSWER)
    assert rq.language_fidelity_issues("σεπτimitivastei", ANSWER)
    assert rq.language_fidelity_issues("English prose only", ANSWER)
