"""Sentence-aware fine chunking for multilingual persona memory."""

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402,F401 — binds talos_src

from talos_src.core.rag.chunking import (  # noqa: E402
    chunk_memory_chunk,
    chunk_memory_chunks,
    chunk_text,
    split_sentences,
    sub_chunk_id,
)
from talos_src.core.rag.schemas import MemoryChunk  # noqa: E402


def _sentence(index: int, words: int = 20) -> str:
    tokens = [f"S{index:02d}"]
    tokens.extend(f"w{index:02d}_{position:02d}"
                  for position in range(words - 1))
    return " ".join(tokens) + "."


def _chunk(chunk_id: str = "base-01", *, text: str,
           metadata: dict | None = None) -> MemoryChunk:
    return MemoryChunk(
        chunk_id=chunk_id,
        agent_id="zoe_konstantopoulou_agent",
        topic="Education",
        stance="speech",
        text=text,
        metadata=metadata or {},
    )


def test_greek_abbreviations_do_not_create_sentence_boundaries():
    text = (
        "Ο κ. Μητσοτάκης μίλησε για το άρθρο 5 παρ. 2 του ν. 1234/2020. "
        "Η κ. Τσιπρά απάντησε· το σχέδιο π.χ. δεν άλλαξε. "
        "Τι κάνετε;"
    )

    sentences = split_sentences(text)

    assert len(sentences) == 4
    assert sentences[0].endswith("ν. 1234/2020.")
    assert sentences[1] == "Η κ. Τσιπρά απάντησε·"
    assert "π.χ." in sentences[2]
    assert sentences[3] == "Τι κάνετε;"


def test_english_abbreviations_and_initials_are_preserved():
    text = ("Mr. Smith met Dr. Jones in the U.S. Senate. "
            "They spoke about e.g. heating.")

    sentences = split_sentences(text)

    assert len(sentences) == 2
    assert sentences[0] == "Mr. Smith met Dr. Jones in the U.S. Senate."
    assert sentences[1].endswith("heating.")


def test_greek_question_mark_and_ano_teleia_split():
    assert split_sentences("Τι κάνετε; Καλά είμαι· ευχαριστώ.") == [
        "Τι κάνετε;", "Καλά είμαι·", "ευχαριστώ."]


def test_packing_targets_160_words_and_carries_sentence_overlap():
    text = " ".join(_sentence(index) for index in range(1, 13))

    chunks = chunk_text(text, target_words=160, overlap_words=30,
                        min_words=35, max_words=200)

    assert len(chunks) >= 2
    assert all(35 <= chunk.word_count <= 200 for chunk in chunks)
    # The first window ends with S08 at exactly 160 words; its last sentence
    # is the 20-word overlap that opens the second window.
    assert chunks[0].word_count == 160
    assert chunks[1].text.startswith("S08 ")


def test_overlap_can_be_disabled_without_duplicating_a_sentence():
    text = " ".join(_sentence(index) for index in range(1, 13))

    chunks = chunk_text(text, target_words=160, overlap_words=0,
                        min_words=35, max_words=200)

    assert len(chunks) == 2
    assert chunks[1].text.startswith("S09 ")


def test_a_tiny_trailing_fragment_merges_into_the_previous_window():
    # Sixteen 10-word sentences fill the first window exactly; the 4-word
    # tail plus the 30-word overlap is still below min_words, so it is folded
    # back into the preceding window without duplicating the overlap.
    text = " ".join(_sentence(index, words=10) for index in range(1, 17))
    text += " " + _sentence(17, words=4)

    chunks = chunk_text(text, target_words=160, overlap_words=30,
                        min_words=35, max_words=200)

    assert len(chunks) == 1
    assert chunks[0].word_count == 164


def test_a_sentence_longer_than_the_window_is_hard_split():
    text = " ".join(f"long{index:03d}" for index in range(500)) + "."

    chunks = chunk_text(text, target_words=160, overlap_words=30,
                        min_words=35, max_words=200)

    assert len(chunks) == 3
    assert all(35 <= chunk.word_count <= 200 for chunk in chunks)
    assert chunks[-1].word_count == 180


def test_short_text_is_a_single_chunk():
    chunks = chunk_text("Hello world.", target_words=160,
                        overlap_words=30, min_words=35, max_words=200)

    assert len(chunks) == 1
    assert chunks[0].text == "Hello world."
    assert chunks[0].word_count == 2


def test_sub_chunk_ids_are_deterministic_and_stay_citable():
    text = " ".join(_sentence(index) for index in range(1, 11))
    base = _chunk("grpar-20140722-63bbba92-t0011-c01", text=text)

    first = chunk_memory_chunk(base)
    second = chunk_memory_chunk(base)

    assert [chunk.chunk_id for chunk in first] == [
        f"{base.chunk_id}-s01", f"{base.chunk_id}-s02"]
    assert [chunk.model_dump() for chunk in first] == [
        chunk.model_dump() for chunk in second]
    assert all(len(chunk.chunk_id) <= 80 for chunk in first)


def test_a_long_parent_id_is_shortened_with_a_stable_digest():
    base = _chunk("a" * 78, text="one short sentence.")

    chunk = chunk_memory_chunk(base)[0]

    assert len(chunk.chunk_id) <= 80
    assert chunk.chunk_id.endswith("-s01")
    assert chunk.chunk_id == sub_chunk_id(base.chunk_id, 1)
    assert chunk.chunk_id == sub_chunk_id(base.chunk_id, 1)


def test_context_prefix_and_parent_metadata_are_preserved():
    base = _chunk(
        text=" ".join(f"word{index}" for index in range(100)) + ".",
        metadata={"session_date": "2014-07-22",
                  "speaker_party": "SYRIZA",
                  "source": "hellenic-parliament-plenary"},
    )

    chunks = chunk_memory_chunk(base)

    assert len(chunks) == 1
    assert chunks[0].text.startswith(
        "[Speaker: zoe_konstantopoulou_agent | Date: 2014-07-22] ")
    assert chunks[0].metadata["parent_chunk_id"] == base.chunk_id
    assert chunks[0].metadata["sitting_date"] == "2014-07-22"
    assert chunks[0].metadata["speaker_party"] == "SYRIZA"
    assert chunks[0].metadata["source"] == "hellenic-parliament-plenary"
    assert chunks[0].metadata["word_count"] == 100
    assert chunks[0].metadata["indexed_word_count"] > 100


def test_duplicate_parent_ids_are_refused_before_ids_collide():
    base = _chunk(text="one sentence.")

    with pytest.raises(ValueError, match="duplicate parent"):
        chunk_memory_chunks([base, base])


def test_chunk_ids_are_unique_after_rechunking_two_parents():
    first = _chunk("base-a", text="first sentence. second sentence.")
    second = _chunk("base-b", text="third sentence. fourth sentence.")

    chunks = chunk_memory_chunks([first, second])

    ids = [chunk.chunk_id for chunk in chunks]
    assert len(ids) == len(set(ids))
