"""Tests for masked alignment metrics and the FORTH embedding hook."""

from __future__ import annotations

import json

import pytest

from subprojects.plurals_voter_alignment.metrics import alignment_engine
from subprojects.plurals_voter_alignment.metrics.alignment_engine import (
    EmbeddingConfigError,
    ForthEmbeddingClient,
    compute_alignment,
    compute_rationale_similarity,
    cosine_similarity,
)
from subprojects.plurals_voter_alignment.schemas import (
    Questionnaire,
    ReverseQuestion,
    UserAnswer,
)


def _question(qid, stance, salience, category="ideological_policy",
              evidence="τεκμήριο"):
    return ReverseQuestion(
        id=qid,
        q_pos=f"Ερώτηση {qid};",
        q_neg=f"Δεν ισχύει η ερώτηση {qid};",
        politician_stance=stance,
        ideological_salience=salience,
        claim_category=category,
        textual_evidence=evidence,
    )


def _questionnaire(questions):
    return Questionnaire(
        job_id="va_metrics",
        source_chunk_ids=["chunk-1"],
        speaker_id="grpar-93cf97c1bf",
        questions=questions,
        excluded_rhetorical_items=[],
        auditor_faithfulness=0.9,
    )


def test_alignment_metrics_exact_calculations():
    questionnaire = _questionnaire([
        _question("Q1", 0.8, 1.0, "ideological_policy", "evidence one"),
        _question("Q2", -0.4, 0.5, "factual_institutional", "evidence two"),
        _question("Q3", 0.2, 0.25, "biographical_demographic", "evidence three"),
    ])
    answers = [
        UserAnswer(question_id="Q1", response="YES"),
        UserAnswer(question_id="Q2", response="SKIP"),
        UserAnswer(question_id="Q3", response="NO"),
    ]
    metrics = compute_alignment(questionnaire, answers)
    assert metrics.n_total == 3
    assert metrics.n_answered == 2
    assert metrics.n_skipped == 1
    assert metrics.n_unsupported == 0
    assert metrics.n_missing == 0
    assert metrics.coverage == pytest.approx(2 / 3, abs=1e-4)
    assert metrics.coverage_pct == pytest.approx(66.6667, abs=1e-4)
    assert metrics.skip_rate == pytest.approx(1 / 3, abs=1e-4)
    assert metrics.unsupported_rate == 0.0
    assert metrics.missing_rate == 0.0
    assert metrics.masked_rate == pytest.approx(1 / 3, abs=1e-4)
    # Same-sign: Q1 +/+ agrees; Q3 -/+ disagrees.
    assert metrics.same_sign_polarity_agreement == 50.0
    assert metrics.polarity_n == 2
    # MAE_w = (1.0*|1-0.8| + 0.25*|-1-0.2|) / (1.0+0.25) = 0.5 / 1.25
    assert metrics.mae_w == pytest.approx(0.4, abs=1e-4)
    assert metrics.unweighted_mae == pytest.approx(0.7, abs=1e-4)
    assert metrics.a_idx == pytest.approx(80.0, abs=1e-4)
    # Intensity: (|1|-|0.8|)=0.2 and (|-1|-|0.2|)=0.8 -> mean 0.5
    assert metrics.intensity_gap == pytest.approx(0.5, abs=1e-4)
    assert metrics.intensity_gap_abs == pytest.approx(0.5, abs=1e-4)
    assert metrics.paired_total == 0
    assert metrics.polarity_flip_rate_pct is None
    assert metrics.signed_consistency_pct is None
    assert metrics.rationale_evidence_similarity is None
    assert metrics.rationale_similarity_n == 0


def test_skip_and_unsupported_are_masked_never_imputed_as_zero():
    questions = [
        _question("Q1", 0.8, 1.0),
        _question("Q2", -0.4, 0.5),
    ]
    answered_only = [
        UserAnswer(question_id="Q1", response="YES"),
        UserAnswer(question_id="Q2", response="NO"),
    ]
    baseline = compute_alignment(_questionnaire(questions), answered_only)
    assert baseline.mae_w == pytest.approx(1 / 3, abs=1e-4)
    assert baseline.a_idx == pytest.approx(83.3333, abs=1e-4)
    assert baseline.same_sign_polarity_agreement == 100.0
    assert baseline.coverage == 1.0

    extended_questions = questions + [
        _question("Q3", 0.9, 1.0),
        _question("Q4", -0.9, 1.0),
    ]
    masked_answers = answered_only + [
        UserAnswer(question_id="Q3", response="SKIP"),
        UserAnswer(question_id="Q4", response="UNSUPPORTED"),
    ]
    masked = compute_alignment(
        _questionnaire(extended_questions), masked_answers)
    # Values over answered items are unchanged: masked items are not 0.0.
    assert masked.mae_w == pytest.approx(baseline.mae_w, abs=1e-4)
    assert masked.unweighted_mae == pytest.approx(
        baseline.unweighted_mae, abs=1e-4)
    assert masked.a_idx == pytest.approx(baseline.a_idx, abs=1e-4)
    assert masked.same_sign_polarity_agreement == 100.0
    assert masked.polarity_n == 2
    assert masked.intensity_gap == pytest.approx(
        baseline.intensity_gap, abs=1e-4)
    assert masked.n_total == 4
    assert masked.n_answered == 2
    assert masked.n_skipped == 1
    assert masked.n_unsupported == 1
    assert masked.n_missing == 0
    assert masked.coverage == 0.5
    assert masked.skip_rate == 0.25
    assert masked.unsupported_rate == 0.25
    assert masked.masked_rate == 0.5


def test_all_masked_or_missing_answers_return_none_not_zero():
    questionnaire = _questionnaire([
        _question("Q1", 0.8, 1.0),
        _question("Q2", -0.4, 0.5),
    ])
    answers = [
        UserAnswer(question_id="Q1", response="SKIP"),
        UserAnswer(question_id="Q2", response="UNSUPPORTED"),
    ]
    metrics = compute_alignment(questionnaire, answers)
    assert metrics.n_answered == 0
    assert metrics.coverage == 0.0
    assert metrics.mae_w is None
    assert metrics.unweighted_mae is None
    assert metrics.a_idx is None
    assert metrics.intensity_gap is None
    assert metrics.same_sign_polarity_agreement is None
    assert metrics.polarity_n == 0

    missing = compute_alignment(questionnaire, [])
    assert missing.n_missing == 2
    assert missing.coverage == 0.0
    assert missing.missing_rate == 1.0
    assert missing.mae_w is None
    assert missing.a_idx is None


def test_all_zero_salience_has_no_weighted_mae_but_unweighted_exists():
    questionnaire = _questionnaire([_question("Q1", 0.5, 0.0)])
    metrics = compute_alignment(
        questionnaire, [UserAnswer(question_id="Q1", response="YES")])
    assert metrics.mae_w is None
    assert metrics.a_idx is None
    assert metrics.unweighted_mae == 0.5
    assert metrics.intensity_gap == 0.5


def test_polarity_flip_and_signed_consistency_with_masking():
    questionnaire = _questionnaire([
        _question("Q1", 0.8, 0.8),
        _question("Q2", 0.5, 0.7),
        _question("Q3", 0.2, 0.5),
    ])
    answers = [
        # Q1: YES/YES -> flip and signed inconsistent (1 + 1 = 2)
        UserAnswer(question_id="Q1", response="YES"),
        UserAnswer(question_id="Q1", polarity="q_neg", response="YES"),
        # Q2: qualified consistent pair (0.6 + -0.4 = 0.2 <= 0.25)
        UserAnswer(
            question_id="Q2", response="YES", stance=0.6),
        UserAnswer(
            question_id="Q2", polarity="q_neg", response="NO", stance=-0.4),
        # Q3: one UNSUPPORTED -> not a valid paired denominator
        UserAnswer(question_id="Q3", response="YES"),
        UserAnswer(
            question_id="Q3", polarity="q_neg", response="UNSUPPORTED"),
    ]
    metrics = compute_alignment(questionnaire, answers)
    assert metrics.paired_total == 3
    assert metrics.paired_valid_n == 2
    assert metrics.polarity_flip_count == 1
    assert metrics.signed_consistency_count == 1
    assert metrics.polarity_flip_rate_pct == 50.0
    assert metrics.signed_consistency_pct == 50.0

    strict = compute_alignment(
        questionnaire, answers, polarity_tolerance=0.1)
    assert strict.paired_valid_n == 2
    assert strict.polarity_flip_rate_pct == 50.0
    assert strict.signed_consistency_count == 0
    assert strict.signed_consistency_pct == 0.0


def test_negative_answer_converts_to_positive_proposition_for_alignment():
    questionnaire = _questionnaire([_question("Q1", -0.8, 0.9)])
    # NO to the negated question means +1 on the positive proposition.
    metrics = compute_alignment(questionnaire, [
        UserAnswer(question_id="Q1", polarity="q_neg", response="NO"),
    ])
    assert metrics.n_answered == 1
    assert metrics.same_sign_polarity_agreement == 0.0
    assert metrics.mae_w == pytest.approx(1.8, abs=1e-4)
    assert metrics.a_idx == pytest.approx(10.0, abs=1e-4)


def test_unknown_and_duplicate_answers_raise_value_error():
    questionnaire = _questionnaire([_question("Q1", 0.8, 1.0)])
    with pytest.raises(ValueError):
        compute_alignment(questionnaire, [
            UserAnswer(question_id="Q9", response="YES")])
    with pytest.raises(ValueError):
        compute_alignment(questionnaire, [
            UserAnswer(question_id="Q1", response="YES"),
            UserAnswer(question_id="Q1", response="NO"),
        ])


# ── Rationale-vs-evidence similarity hook ───────────────────────────────


class FakeEmbeddings:
    name = "fake-embeddings"

    def __init__(self, mapping):
        self.mapping = dict(mapping)
        self.calls = []

    def embed_texts(self, texts):
        self.calls.append(list(texts))
        return [self.mapping[text] for text in texts]


def test_rationale_similarity_hook_uses_injected_embeddings():
    questionnaire = _questionnaire([
        _question("Q1", 0.8, 1.0, evidence="evidence one"),
        _question("Q2", 0.5, 0.5, evidence="evidence two"),
        _question("Q3", 0.2, 0.5, evidence="evidence three"),
    ])
    answers = [
        UserAnswer(question_id="Q1", response="YES", rationale="rationale one"),
        UserAnswer(question_id="Q2", response="SKIP", rationale="ignored"),
        UserAnswer(question_id="Q3", response="NO", rationale="rationale three"),
    ]
    provider = FakeEmbeddings({
        "rationale one": [1.0, 0.0],
        "evidence one": [1.0, 0.0],
        "rationale three": [1.0, 0.0],
        "evidence three": [0.0, 1.0],
    })
    metrics = compute_alignment(
        questionnaire, answers, embeddings=provider)
    assert len(provider.calls) == 1
    assert "ignored" not in provider.calls[0]
    assert metrics.rationale_similarity_n == 2
    assert metrics.rationale_evidence_similarity == 0.5
    assert metrics.rationale_similarity_error is None


def test_rationale_similarity_is_disabled_without_token(
        monkeypatch):
    questionnaire = _questionnaire([_question("Q1", 0.8, 1.0)])
    answers = [UserAnswer(
        question_id="Q1", response="YES", rationale="rationale one")]
    monkeypatch.delenv("PANGAIA_EMBED_TOKEN", raising=False)

    def _boom(*args, **kwargs):
        raise AssertionError("FORTH client must not be constructed without token")

    monkeypatch.setattr(alignment_engine, "ForthEmbeddingClient", _boom)
    result = compute_rationale_similarity(questionnaire, answers)
    assert result.mean is None
    assert result.n == 0
    assert result.error is None
    metrics = compute_alignment(questionnaire, answers)
    assert metrics.rationale_evidence_similarity is None
    assert metrics.rationale_similarity_n == 0


def test_forth_hook_auto_uses_env_token_and_client(monkeypatch):
    questionnaire = _questionnaire([_question("Q1", 0.8, 1.0, evidence="ev")])
    answers = [UserAnswer(
        question_id="Q1", response="YES", rationale="why")]
    monkeypatch.setenv("PANGAIA_EMBED_TOKEN", "env-token")
    constructed = {}

    class FakeForth(FakeEmbeddings):
        def __init__(self, **kwargs):
            constructed.update(kwargs)
            super().__init__({"why": [1.0, 0.0], "ev": [0.5, 0.5]})

    monkeypatch.setattr(alignment_engine, "ForthEmbeddingClient", FakeForth)
    metrics = compute_alignment(questionnaire, answers)
    assert constructed["token"] == "env-token"
    assert constructed["endpoint"].startswith("https://pangaia.ics.forth.gr/")
    assert metrics.rationale_similarity_n == 1
    assert metrics.rationale_evidence_similarity == pytest.approx(
        0.7071, abs=1e-3)
    assert metrics.rationale_similarity_error is None


def test_forth_embedding_client_posts_json_and_parses_vectors(monkeypatch):
    captured = {}

    class FakeResponse:
        status = 200
        headers = {}

        def __init__(self, payload):
            self._payload = json.dumps(payload).encode("utf-8")

        def read(self):
            return self._payload

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def fake_urlopen(request, timeout=None):
        captured["url"] = request.full_url
        captured["data"] = json.loads(request.data.decode("utf-8"))
        captured["headers"] = {
            key.lower(): value for key, value in request.header_items()}
        return FakeResponse({
            "data": [
                {"embedding": [1.0, 0.0]},
                {"embedding": [0.0, 1.0]},
            ]
        })

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    client = ForthEmbeddingClient(
        token="secret-token", models=("test-model",), timeout=5.0)
    assert client.available is True
    vectors = client.embed_texts(["άλφα", "βήτα"])
    assert vectors == [[1.0, 0.0], [0.0, 1.0]]
    assert captured["url"] == alignment_engine.FORTH_EMBEDDINGS_ENDPOINT
    assert captured["data"] == {
        "model": "test-model",
        "texts": ["άλφα", "βήτα"],
    }
    assert captured["headers"]["authorization"] == "Bearer secret-token"


def test_forth_embedding_client_requires_token():
    client = ForthEmbeddingClient(token="", models=("m",))
    assert client.available is False
    with pytest.raises(EmbeddingConfigError):
        client.embed_texts(["text"])


def test_cosine_similarity_edge_cases():
    assert cosine_similarity([1.0, 0.0], [1.0, 0.0]) == pytest.approx(1.0)
    assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)
    assert cosine_similarity([1.0, 0.0], [-1.0, 0.0]) == pytest.approx(-1.0)
    assert cosine_similarity([0.0, 0.0], [1.0, 0.0]) is None
    assert cosine_similarity([1.0], [1.0, 0.0]) is None
    assert cosine_similarity([float("nan"), 1.0], [1.0, 1.0]) is None
    assert cosine_similarity(None, [1.0]) is None
