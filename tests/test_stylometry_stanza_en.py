"""English stanza stylometry: metrics, regex fallback and report wiring.

The stanza pipeline is replaced at the loader seam with a tiny document
graph, so the suite never imports stanza or downloads its English model.
"""

import importlib.util
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402,F401 — binds talos_src

from talos_src.core.parliament.personas import mining  # noqa: E402

_SCRIPT = PROJECT_ROOT / "scripts" / "validate_persona_fidelity.py"
_spec = importlib.util.spec_from_file_location(
    "validate_persona_fidelity_stanza", _SCRIPT)
fidelity = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(fidelity)


class _Word:
    def __init__(self, text, lemma, upos, head, deprel="dep"):
        self.text = text
        self.lemma = lemma
        self.upos = upos
        self.head = head
        self.deprel = deprel


class _Sentence:
    def __init__(self, words):
        self.words = list(words)


class _Document:
    def __init__(self, sentences):
        self.sentences = list(sentences)


class _FakePipeline:
    def __init__(self, document):
        self.document = document
        self.calls = 0

    def __call__(self, text):
        self.calls += 1
        return self.document


def _decision_document() -> _Document:
    """'The committee approved the bill that raised taxes.' as a UD tree.

    Content tokens: committee/NOUN, approved/VERB, bill/NOUN,
    that/SCONJ(mark), raised/VERB(acl), taxes/NOUN.  Depths: 2,1,0,2,1,3,2,3
    for the eight non-punctuation tokens.
    """
    words = [
        _Word("The", "the", "DET", 2, "det"),
        _Word("committee", "committee", "NOUN", 3, "nsubj"),
        _Word("approved", "approve", "VERB", 0, "root"),
        _Word("the", "the", "DET", 5, "det"),
        _Word("bill", "bill", "NOUN", 3, "obj"),
        _Word("that", "that", "SCONJ", 7, "mark"),
        _Word("raised", "raise", "VERB", 5, "acl:relcl"),
        _Word("taxes", "tax", "NOUN", 7, "obj"),
        _Word(".", ".", "PUNCT", 3, "punct"),
    ]
    return _Document([_Sentence(words)])


@pytest.fixture(autouse=True)
def _fresh_pipeline():
    mining.reset_stanza_pipeline()
    yield
    mining.reset_stanza_pipeline()


def test_stanza_metrics_compute_lemma_diversity_and_syntax(monkeypatch):
    pipeline = _FakePipeline(_decision_document())
    monkeypatch.setattr(mining, "_load_stanza_pipeline", lambda: pipeline)

    metrics = mining.compute_english_style_metrics(
        "The committee approved the bill that raised taxes.",
        use_stanza=True)

    assert metrics.engine == "stanza"
    assert metrics.word_count == 8
    assert metrics.sentence_count == 1
    assert metrics.lemma_ttr == pytest.approx(7 / 8)
    assert metrics.lemma_mtld >= 1.0
    assert metrics.mean_dependency_depth == pytest.approx(1.75)
    assert metrics.subordination_rate == pytest.approx(2.0)
    assert metrics.noun_ratio == pytest.approx(3 / 8)
    assert metrics.verb_ratio == pytest.approx(2 / 8)
    assert metrics.content_word_ratio == pytest.approx(5 / 8)


def test_pipeline_is_lazy_and_cached_across_calls(monkeypatch):
    loads = []
    pipeline = _FakePipeline(_decision_document())

    def loader():
        loads.append(True)
        return pipeline

    monkeypatch.setattr(mining, "_load_stanza_pipeline", loader)

    first = mining.compute_english_style_metrics("one", use_stanza=True)
    second = mining.compute_english_style_metrics("two", use_stanza=True)

    assert first.engine == second.engine == "stanza"
    assert len(loads) == 1
    assert pipeline.calls == 2

    mining.reset_stanza_pipeline()
    mining.compute_english_style_metrics("three", use_stanza=True)
    assert len(loads) == 2


def test_missing_stanza_falls_back_and_does_not_retry(monkeypatch):
    loads = []

    def missing():
        loads.append(True)
        raise ImportError("stanza is not installed")

    monkeypatch.setattr(mining, "_load_stanza_pipeline", missing)

    text = ("The committee approved the bill that raised taxes. "
            "Taxes are too high!")
    metrics = mining.compute_english_style_metrics(text, use_stanza=True)
    mining.compute_english_style_metrics(text, use_stanza=True)

    assert metrics.engine == "regex"
    assert metrics.word_count > 0
    assert 0.0 < metrics.lemma_ttr <= 1.0
    assert metrics.subordination_rate == pytest.approx(1 / 2)
    assert metrics.mean_dependency_depth is None
    assert metrics.content_word_ratio is None
    assert metrics.noun_ratio is None
    assert len(loads) == 1


def test_use_stanza_false_never_loads_the_pipeline(monkeypatch):
    monkeypatch.setattr(
        mining, "_load_stanza_pipeline",
        lambda: pytest.fail("use_stanza=False must not load stanza"))

    metrics = mining.compute_english_style_metrics(
        "The bill raised taxes.", use_stanza=False)

    assert metrics.engine == "regex"


def test_mtld_is_low_for_repetition_and_high_for_variety():
    assert mining._mtld([]) == 0.0
    assert mining._mtld(["a"]) == 1.0

    repetitive = mining._mtld(["a", "b"] * 60)
    varied = mining._mtld([f"w{index}" for index in range(120)])

    assert repetitive < varied
    assert repetitive < 10.0
    assert varied >= 100.0


# ── validation report integration ───────────────────────────────────────────

def test_english_markers_include_lemma_ttr_and_subordination(monkeypatch):
    pipeline = _FakePipeline(_decision_document())
    monkeypatch.setattr(mining, "_load_stanza_pipeline", lambda: pipeline)
    monkeypatch.setenv("TALOS_STANZA_ENABLED", "1")

    markers = fidelity._markers(
        "The committee approved the bill that raised taxes.", "en")

    assert markers["lemma_ttr"] == pytest.approx(7 / 8)
    assert markers["subordination_rate"] == pytest.approx(2.0)
    assert markers["mean_dependency_depth"] == pytest.approx(1.75)
    assert markers["content_word_ratio"] == pytest.approx(5 / 8)


def test_style_errors_and_mae_include_the_new_features():
    truth = {
        "mean_sentence_words": 10.0,
        "question_rate": 0.0,
        "exclamation_rate": 0.0,
        "citation_density": 0.0,
        "lemma_ttr": 0.70,
        "lemma_mtld": 40.0,
        "subordination_rate": 1.0,
        "mean_dependency_depth": 2.0,
        "content_word_ratio": 0.50,
        "noun_ratio": 0.25,
        "verb_ratio": 0.20,
        "adjective_ratio": 0.05,
        "adverb_ratio": 0.05,
    }
    generated = dict(truth, lemma_ttr=0.50, subordination_rate=2.0)

    errors = fidelity._style_errors(generated, truth)

    assert errors["mean_sentence_words"] == 0.0
    assert errors["lemma_ttr"] == pytest.approx(0.20 / 0.70)
    assert errors["subordination_rate"] == pytest.approx(1.0 / 1.0)
    assert set(errors) == set(fidelity._STYLE_FEATURE_ORDER)
    assert fidelity._normalized_mae(truth, truth) == 0.0
    assert fidelity._normalized_mae(
        generated, truth,
        features=fidelity._STYLE_AGGREGATE_FEATURES) > 0.0


def test_pool_stylometry_reports_per_feature_mae_and_delta():
    rows = [{
        "full": {
            "style_detail_en": {
                "mean_sentence_words": 0.10,
                "lemma_ttr": 0.10,
                "subordination_rate": 0.20,
            },
            "style_engine_en": "stanza",
        },
        "neutral": {
            "style_detail_en": {
                "mean_sentence_words": 0.40,
                "lemma_ttr": 0.30,
                "subordination_rate": 0.50,
            },
            "style_engine_en": "stanza",
        },
    }]

    pooled = fidelity._pool_stylometry(rows)

    assert pooled["engine"] == "stanza"
    assert pooled["features"] == [
        "mean_sentence_words", "lemma_ttr", "subordination_rate"]
    assert pooled["full"]["lemma_ttr"] == pytest.approx(0.10)
    assert pooled["neutral"]["lemma_ttr"] == pytest.approx(0.30)
    assert pooled["delta"]["lemma_ttr"] == pytest.approx(0.20)
    assert pooled["n"] == 1


def test_markdown_reports_english_stylometry_table():
    results = {
        "config": {"generated_at": "2026-11-25T00:00:00+00:00"},
        "personas": [
            {"agent_id": "a", "eligible": False, "reason": "no data"},
            {
                "agent_id": "b",
                "eligible": True,
                "aggregate": {"n": 2, "semantic": 0.1, "stance": 0.0,
                              "style_error_el": 0.2, "fidelity": 0.05},
                "bootstrap": {"fidelity": {"ci_low": 0.0, "ci_high": 0.1}},
                "rag_hit_rate": 1.0,
                "stylometry_en": {
                    "engine": "stanza",
                    "features": ["mean_sentence_words", "lemma_ttr",
                                 "subordination_rate"],
                    "full": {"mean_sentence_words": 0.10, "lemma_ttr": 0.20,
                             "subordination_rate": 0.30},
                    "neutral": {"mean_sentence_words": 0.40,
                                "lemma_ttr": 0.50,
                                "subordination_rate": 0.60},
                    "delta": {"mean_sentence_words": 0.30,
                              "lemma_ttr": 0.30,
                              "subordination_rate": 0.30},
                    "n": 2,
                },
            },
        ],
        "pooled": {},
        "stylometry_en": {
            "engine": "stanza",
            "features": ["mean_sentence_words", "lemma_ttr",
                         "subordination_rate"],
            "full": {"mean_sentence_words": 0.10, "lemma_ttr": 0.20,
                     "subordination_rate": 0.30},
            "neutral": {"mean_sentence_words": 0.40, "lemma_ttr": 0.50,
                        "subordination_rate": 0.60},
            "delta": {"mean_sentence_words": 0.30, "lemma_ttr": 0.30,
                      "subordination_rate": 0.30},
            "n": 1,
        },
        "eligible_personas": 0,
        "positive_personas": 0,
        "warnings": [],
    }

    markdown = fidelity._markdown(results)

    assert "## English stylometry" in markdown
    assert "Engine: stanza" in markdown
    assert "Lemma TTR" in markdown
    assert "Syntactic subordination" in markdown
    assert "Mean sentence length (words)" in markdown
    assert "### Per persona (full arm)" in markdown
    assert "| b | 2 | 0.100 | — | — | 0.200 | 0.300 |" in markdown
