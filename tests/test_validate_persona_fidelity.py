"""Phase 3 metric, selection and report helpers (no model calls)."""

import importlib.util
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402,F401 — binds talos_src

_SCRIPT = PROJECT_ROOT / "scripts" / "validate_persona_fidelity.py"
_spec = importlib.util.spec_from_file_location(
    "validate_persona_fidelity", _SCRIPT)
fidelity = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(fidelity)

from talos_src.core.agent.persona_prompt_compiler import StyleVector  # noqa: E402


class _Chunk:
    def __init__(self, text, chunk_id="grpar-20240101-aaaaaaaa-t0001-c01"):
        self.text = text
        self.chunk_id = chunk_id


def test_parse_json_recovers_an_embedded_object():
    payload = fidelity._parse_json(
        'The verdict is {"stance": 1, "confidence": 0.8, '
        '"rationale": "same direction"}.\n')

    assert payload is not None
    assert payload["stance"] == 1


def test_cross_language_markers_count_questions_and_citations():
    greek = "Το άρθρο 5 προβλέπει 12%; Γιατί; Ναι!"
    markers = fidelity._markers(greek, "el")

    assert markers["question_rate"] > 0
    assert markers["exclamation_rate"] > 0
    assert markers["citation_density"] > 0

    english = "Article 5 provides 12% of the budget. Why? Yes!"
    markers_en = fidelity._markers(english, "en")
    assert markers_en["question_rate"] > 0
    assert markers_en["citation_density"] > 0


def test_normalized_mae_is_zero_for_identical_markers():
    markers = {"mean_sentence_words": 12.0, "question_rate": 0.1,
               "exclamation_rate": 0.0, "citation_density": 4.0}

    assert fidelity._normalized_mae(markers, markers) == 0.0


def test_normalized_mae_is_positive_for_a_different_register():
    expected = {"mean_sentence_words": 20.0, "question_rate": 0.2,
                "exclamation_rate": 0.1, "citation_density": 10.0}
    generated = {"mean_sentence_words": 5.0, "question_rate": 0.0,
                 "exclamation_rate": 0.0, "citation_density": 0.0}

    assert fidelity._normalized_mae(generated, expected) > 0


def test_fidelity_is_bounded_and_rewards_agreement():
    good = fidelity._fidelity(semantic=0.9, stance=1.0, style_error=0.0)
    bad = fidelity._fidelity(semantic=0.1, stance=-1.0, style_error=2.0)

    assert 0.0 <= bad < good <= 1.0


def test_bootstrap_reports_ci_and_p_value():
    stats = fidelity._bootstrap([0.1, 0.2, 0.05, 0.3], n=500, seed=1)

    assert stats["n"] == 4
    assert stats["mean"] == pytest.approx(0.1625)
    assert stats["ci_low"] <= stats["mean"] <= stats["ci_high"]
    assert 0.0 <= stats["p_two_sided"] <= 1.0


def test_stratified_bootstrap_keeps_personas_balanced():
    rows = (
        [{"persona": "a", "deltas": {"fidelity": 0.2}}] * 5
        + [{"persona": "b", "deltas": {"fidelity": -0.1}}] * 2
    )
    stats = fidelity._stratified_bootstrap(rows, "fidelity", n=300, seed=2)

    assert stats["n"] == 7
    assert stats["ci_low"] <= stats["mean"] <= stats["ci_high"]


def test_memory_block_never_shows_corpus_ids():
    block = fidelity._memory_block([
        _Chunk("A retrieved passage [grpar-20240101-aaaaaaaa-t0001-c01]."),
    ])

    assert "A retrieved passage" in block
    assert "[grpar-" not in block


def test_index_chunks_are_truncated_to_the_prompt_facing_length():
    chunks = fidelity._memory_chunks([{
        "chunk_id": "c1",
        "agent_id": "a",
        "topic": "t",
        "stance": "s",
        "text": "λ" * 4000,
        "metadata": {},
    }])

    assert len(chunks[0].text) == fidelity.INDEX_CHUNK_CHARS


def test_chunk_hash_covers_text_not_only_ids():
    first = fidelity._chunk_hash([{"chunk_id": "c1", "text": "one"}])
    second = fidelity._chunk_hash([{"chunk_id": "c1", "text": "two"}])

    assert first != second
    assert fidelity._chunk_hash([_Chunk("one", "c1")]) == first


def test_select_personas_requires_ten_sessions_and_adds_fallbacks(tmp_path):
    (tmp_path / "a" / "agent.md").parent.mkdir(parents=True)
    (tmp_path / "a" / "agent.md").write_text("x", encoding="utf-8")
    (tmp_path / "b" / "agent.md").parent.mkdir(parents=True)
    (tmp_path / "b" / "agent.md").write_text("x", encoding="utf-8")
    (tmp_path / "c" / "agent.md").parent.mkdir(parents=True)
    (tmp_path / "c" / "agent.md").write_text("x", encoding="utf-8")
    manifest = {"agents": {
        "a": {"train_sessions": ["s"] * 10},
        "b": {"train_sessions": ["s"] * 4},
        "c": {"train_sessions": ["s"] * 12},
    }}

    selected = fidelity._select_personas(
        manifest, ["b"], tmp_path, count=2)

    assert "b" not in selected
    assert set(selected) == {"a", "c"}
    assert selected[0] == "c"  # ranked by train sessions descending


def test_compile_arm_uses_full_or_neutral_identity():
    full = fidelity._compile_arm(
        display_name="Test Speaker",
        anchor="Core lens: public services.",
        vector=StyleVector(
            combative_register=5, epistemic_grounding=5,
            figurative_concreteness=5, formality_syntax=5,
            emotional_temperature=5, deliberative_openness=5),
        token_capital=500, memory="")
    neutral = fidelity._compile_arm(
        display_name="Test Speaker", anchor="",
        vector=fidelity.NEUTRAL_VECTOR, token_capital=500, memory="")

    assert "Core lens: public services." in full
    assert "be openly polemical" in full
    assert "Core lens" not in neutral
    assert "balance institutional courtesy" in neutral


def test_note_metadata_reads_vector_and_anchor(tmp_path):
    note = tmp_path / "agent.md"
    note.write_text(
        "---\n"
        "type: agent-workflow-node\n"
        "agent_id: a\n"
        "display_name: Test Speaker\n"
        "persona_anchor: 'Core lens: public services.'\n"
        "style_vector:\n"
        "  combative_register: 4\n"
        "  epistemic_grounding: 3\n"
        "  figurative_concreteness: 2\n"
        "  formality_syntax: 5\n"
        "  emotional_temperature: 3\n"
        "  deliberative_openness: 2\n"
        "---\n\n"
        "You are **Test Speaker**, speaking.\n",
        encoding="utf-8")

    meta = fidelity._note_metadata(note)

    assert meta["display_name"] == "Test Speaker"
    assert meta["persona_anchor"] == "Core lens: public services."
    assert meta["style_vector"].combative_register == 4


def test_train_chunk_sample_is_deterministic_and_session_diverse():
    chunks = []
    for session in range(4):
        for index in range(10):
            chunks.append({
                "chunk_id": f"grpar-20240101-{session:08x}-t0001-c{index:02d}",
                "text": f"text {session} {index}",
                "metadata": {"session_id": f"s{session}"},
            })

    first = fidelity._sample_train_chunks(chunks, 8, seed=7)
    second = fidelity._sample_train_chunks(chunks, 8, seed=7)

    assert [c["chunk_id"] for c in first] == [
        c["chunk_id"] for c in second]
    assert len(first) == 8
    assert len({fidelity.mining.session_key(c) for c in first}) == 4


def test_greek_native_arm_uses_greek_compile_memory_and_prompt():
    vector = StyleVector(
        combative_register=2, epistemic_grounding=4,
        figurative_concreteness=3, formality_syntax=3,
        emotional_temperature=3, deliberative_openness=3)
    memory = fidelity._memory_block(
        [_Chunk("Αποθηκευμένη ομιλία.")], language="el")
    assert "[ΑΝΑΚΤΗΜΕΝΗ ΜΝΗΜΗ ΠΡΟΣΩΠΙΚΟΤΗΤΑΣ]" in memory
    assert "grpar-" not in memory
    prompt = fidelity._compile_arm(
        display_name="Δοκιμαστικός Ομιλητής",
        anchor="Μιλάει για τη δημοσιονομική σταθερότητα.",
        vector=vector, token_capital=500, memory=memory, language="el")
    assert "Απάντησε αποκλειστικά στα Ελληνικά" in prompt
    assert "ΑΓΚΥΡΑ ΠΡΟΣΩΠΙΚΟΤΗΤΑΣ" in prompt
    user_prompt = fidelity._user_prompt(
        {"topic_prompt": "Πληθωρισμός και μισθοί"}, language="el")
    assert user_prompt.startswith("Ζήτημα πολιτικής υπό συζήτηση:")
