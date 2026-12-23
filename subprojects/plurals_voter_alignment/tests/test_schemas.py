"""Schema validation tests for the Plurals Voter Alignment sub-project."""

from __future__ import annotations

import json
from datetime import date, datetime, timezone

import pytest
from pydantic import ValidationError

from subprojects.plurals_voter_alignment.schemas import (
    AlignmentMetrics,
    ExcludedRhetoricalItem,
    Questionnaire,
    ReverseQuestion,
    SpeechChunk,
    UserAnswer,
)


def _question(**overrides):
    data = {
        "id": "Q1",
        "q_pos": "Έχει διδάξει ο ομιλητής σε ιδιωτικό πανεπιστήμιο;",
        "q_neg": "Δεν έχει διδάξει ο ομιλητής σε ιδιωτικό πανεπιστήμιο;",
        "politician_stance": -1.0,
        "ideological_salience": 0.1,
        "claim_category": "biographical_demographic",
        "textual_evidence": "Δεν έχω διδάξει ποτέ σε ιδιωτικό πανεπιστήμιο.",
    }
    data.update(overrides)
    return ReverseQuestion(**data)


def _questionnaire(**overrides):
    data = {
        "job_id": "va_test",
        "source_chunk_ids": ["chunk-1"],
        "speaker_id": "grpar-93cf97c1bf",
        "questions": [_question()],
        "excluded_rhetorical_items": [
            ExcludedRhetoricalItem(
                category="emotion",
                description="Έντονη απόρριψη",
                evidence_quote="Η συζήτηση είναι αποκρουστική.",
            )
        ],
        "auditor_faithfulness": 0.92,
    }
    data.update(overrides)
    return Questionnaire(**data)


# ── SpeechChunk ──────────────────────────────────────────────────────────


def test_speech_chunk_validates_and_normalizes_fields():
    chunk = SpeechChunk(
        chunk_id="  grpar-1  ",
        speaker_id=" grpar-93cf97c1bf ",
        speaker_name="Κυριάκος   Μητσοτάκης",
        text="  Κείμενο ομιλίας.  ",
        session_id="sess-1",
        date=date(2023, 5, 10),
        topic="Παιδεία",
        score="0.75",
    )
    assert chunk.chunk_id == "grpar-1"
    assert chunk.speaker_id == "grpar-93cf97c1bf"
    assert chunk.speaker_name == "Κυριάκος Μητσοτάκης"
    assert chunk.text == "Κείμενο ομιλίας."
    assert chunk.date == "2023-05-10"
    assert chunk.score == 0.75


@pytest.mark.parametrize("field", ["chunk_id", "speaker_id", "text"])
def test_speech_chunk_rejects_blank_required_fields(field):
    payload = {
        "chunk_id": "c1",
        "speaker_id": "s1",
        "text": "κείμενο",
    }
    payload[field] = "   "
    with pytest.raises(ValidationError):
        SpeechChunk(**payload)


def test_speech_chunk_rejects_nonfinite_score_and_extra_fields():
    with pytest.raises(ValidationError):
        SpeechChunk(
            chunk_id="c1", speaker_id="s1", text="x",
            score=float("nan"))
    with pytest.raises(ValidationError):
        SpeechChunk(
            chunk_id="c1", speaker_id="s1", text="x", unexpected=True)


# ── ReverseQuestion ──────────────────────────────────────────────────────


def test_reverse_question_valid_and_numeric_strings():
    question = _question(politician_stance="-0.8", ideological_salience="0,4")
    assert question.politician_stance == -0.8
    assert question.ideological_salience == 0.4
    assert question.claim_category == "biographical_demographic"


@pytest.mark.parametrize(
    "overrides",
    [
        {"politician_stance": 1.2},
        {"politician_stance": -1.1},
        {"ideological_salience": 1.5},
        {"ideological_salience": -0.1},
        {"claim_category": "other"},
        {"q_pos": "Δεν τελειώνει με σημείο ερώτησης"},
        {"q_neg": "Δεν τελειώνει με σημείο ερώτησης"},
        {"q_neg": "Έχει διδάξει ο ομιλητής σε ιδιωτικό πανεπιστήμιο;"},
        {"textual_evidence": "   "},
        {"id": "   "},
    ],
)
def test_reverse_question_rejects_invalid_values(overrides):
    with pytest.raises(ValidationError):
        _question(**overrides)


def test_reverse_question_requires_exact_fields():
    payload = _question().model_dump()
    payload["extra"] = "nope"
    with pytest.raises(ValidationError):
        ReverseQuestion(**payload)


# ── Questionnaire ────────────────────────────────────────────────────────


def test_questionnaire_roundtrip_and_timezone():
    questionnaire = _questionnaire()
    assert questionnaire.created_at.tzinfo is not None
    serialized = questionnaire.model_dump(mode="json")
    restored = Questionnaire.model_validate(json.loads(json.dumps(serialized)))
    assert restored == questionnaire
    assert restored.questions[0].q_pos.startswith("Έχει")
    assert restored.excluded_rhetorical_items[0].category == "emotion"


def test_questionnaire_rejects_duplicate_ids_and_bad_fields():
    with pytest.raises(ValidationError):
        _questionnaire(questions=[_question(), _question()])
    with pytest.raises(ValidationError):
        _questionnaire(source_chunk_ids=[])
    with pytest.raises(ValidationError):
        _questionnaire(source_chunk_ids=["c1", "c1"])
    with pytest.raises(ValidationError):
        _questionnaire(source_chunk_ids=["   "])
    with pytest.raises(ValidationError):
        _questionnaire(auditor_faithfulness=1.1)
    with pytest.raises(ValidationError):
        _questionnaire(job_id="  ")
    with pytest.raises(ValidationError):
        ExcludedRhetoricalItem(category="ethos", description="  ")


# ── UserAnswer masking ───────────────────────────────────────────────────


def test_user_answer_derives_stance_from_response_and_polarity():
    assert UserAnswer(question_id="Q1", response="yes").resolved_stance == 1.0
    assert UserAnswer(question_id="Q1", response="NO").resolved_stance == -1.0
    assert UserAnswer(question_id="Q1", response="neutral").resolved_stance == 0.0
    assert UserAnswer(
        question_id="Q1", polarity="negative", response="NO"
    ).polarity == "q_neg"
    assert UserAnswer(
        question_id="Q1", polarity="positive", response="YES"
    ).polarity == "q_pos"
    qualified = UserAnswer(
        question_id="Q1", response="YES", stance=0.6, rationale=" μάλλον ναι ")
    assert qualified.resolved_stance == 0.6
    assert qualified.rationale == "μάλλον ναι"


@pytest.mark.parametrize("response", ["SKIP", "skip", "UNSUPPORTED"])
def test_masked_responses_never_resolve_to_zero(response):
    answer = UserAnswer(question_id="Q1", response=response)
    assert answer.is_masked is True
    assert answer.resolved_stance is None
    assert answer.status in {"skip", "unsupported"}
    with pytest.raises(ValidationError):
        UserAnswer(question_id="Q1", response=response, stance=0.0)


def test_user_answer_rejects_inconsistent_stance_and_bad_response():
    with pytest.raises(ValidationError):
        UserAnswer(question_id="Q1", response="YES", stance=-0.2)
    with pytest.raises(ValidationError):
        UserAnswer(question_id="Q1", response="NO", stance=0.2)
    with pytest.raises(ValidationError):
        UserAnswer(question_id="Q1", response="NEUTRAL", stance=0.1)
    with pytest.raises(ValidationError):
        UserAnswer(question_id="Q1", response="MAYBE")
    with pytest.raises(ValidationError):
        UserAnswer(question_id="Q1", polarity="sideways", response="YES")
    with pytest.raises(ValidationError):
        UserAnswer(question_id="Q1", response="YES", stance=1.5)
    with pytest.raises(ValidationError):
        UserAnswer(question_id="  ", response="YES")


# ── AlignmentMetrics ─────────────────────────────────────────────────────


def _metrics(**overrides):
    data = {
        "n_total": 3,
        "n_answered": 2,
        "n_skipped": 1,
        "n_unsupported": 0,
        "n_missing": 0,
        "coverage": 0.6667,
        "coverage_pct": 66.67,
        "skip_rate": 0.3333,
        "unsupported_rate": 0.0,
        "missing_rate": 0.0,
        "masked_rate": 0.3333,
        "same_sign_polarity_agreement": 50.0,
        "polarity_n": 2,
        "mae_w": 0.4,
        "unweighted_mae": 0.7,
        "a_idx": 80.0,
        "intensity_gap": 0.5,
        "intensity_gap_abs": 0.5,
    }
    data.update(overrides)
    return AlignmentMetrics(**data)


def test_alignment_metrics_validates_bounds_and_roundtrips():
    metrics = _metrics()
    assert metrics.polarity_flip_rate_pct is None
    assert metrics.rationale_evidence_similarity is None
    restored = AlignmentMetrics.model_validate(
        json.loads(metrics.model_dump_json()))
    assert restored == metrics
    for bad in (
        {"a_idx": 100.1},
        {"mae_w": -0.01},
        {"coverage": 1.1},
        {"same_sign_polarity_agreement": 101.0},
        {"intensity_gap": 1.5},
        {"rationale_evidence_similarity": 1.2},
        {"extra_field": 1},
    ):
        with pytest.raises(ValidationError):
            _metrics(**bad)
