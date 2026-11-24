"""Offline tests for persona authoring and validation."""

from __future__ import annotations

import sys
from pathlib import Path

import frontmatter

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402 — binds the engine roots and loads talos_src
from app import talos_src  # noqa: E402

from talos_src.core.parliament.personas.author import (  # noqa: E402
    author_pack,
    build_prompt,
    compact_evidence,
    fallback_note,
    validate_note,
)

CHUNKS = [
    {"chunk_id": "grpar-2024-aaa-t0001-c01", "topic": "Οικονομία",
     "stance": "speech", "session_date": "2024-01-01",
     "text": "Η κυβέρνηση οφείλει να παρουσιάσει στοιχεία. " * 20},
    {"chunk_id": "grpar-2024-bbb-t0002-c01", "topic": "Εργασία",
     "stance": "speech", "session_date": "2024-01-02",
     "text": "Οι μισθοί και οι συντάξεις πρέπει να στηριχθούν. " * 20},
    {"chunk_id": "grpar-2024-ccc-t0003-c01", "topic": "Δικαιοσύνη",
     "stance": "speech", "session_date": "2024-01-03",
     "text": "Η δικαιοσύνη δεν είναι διαπραγματεύσιμη. " * 20},
]


def _pack() -> dict:
    return {
        "agent_id": "alexis_tsipras_agent",
        "author_id": "a1",
        "author_ids": ["a1"],
        "display_name": "Αλέξης Τσίπρας",
        "aliases": [],
        "tier": "full",
        "speech_turns": 100,
        "session_count": 20,
        "first_session_date": "2013-01-01",
        "last_session_date": "2024-01-01",
        "party_counts": {},
        "style": {
            "speech_count": 100,
            "mean_chars": 1200.0,
            "median_chars": 1000,
            "mean_sentence_words": 14.0,
            "first_person_rate": 0.01,
            "second_person_rate": 0.002,
            "question_rate_per_1000_chars": 2.0,
            "top_terms": [{"term": "κυβερνηση", "count": 30}],
            "openings": [{"opening": "κυριε προεδρε", "count": 4}],
        },
        "topics": [{"topic": "Οικονομία", "count": 20}],
        "sample_speeches": [{
            "session_date": "2024-01-01",
            "session_title": "Συνεδρίαση",
            "agenda_item": "Οικονομία",
            "char_count": 1200,
            "text": "Κυρίες και κύριοι συνάδελφοι, " * 60,
        }],
        "memory_chunks": CHUNKS,
        "rag_chunks_available": 3,
        "evidence_notes": [
            "No external biography was used.",
            "Party affiliation is not recorded in the corpus.",
        ],
    }


def _valid_body() -> str:
    filler = "This is a corpus-grounded synthesis, not a quotation. " * 40
    return (
        "## SIMULATION\n"
        "This is a simulated research persona, not the real person.\n\n"
        "## IDENTITY AND EVIDENCE\n"
        "- Recorded name: Αλέξης Τσίπρας.\n"
        f"{filler}\n\n"
        "## RHETORICAL PROFILE\n"
        f"{filler}\n\n"
        "## RECURRING POSITIONS\n"
        "- Supports disclosure of budget data "
        "[grpar-2024-aaa-t0001-c01].\n"
        "- Links wages to social support "
        "[grpar-2024-bbb-t0002-c01].\n"
        "- Treats justice as non-negotiable "
        "[grpar-2024-ccc-t0003-c01].\n\n"
        "## DELIBERATIVE METHOD\n"
        f"{filler}\n\n"
        "## STYLE RULES\n"
        f"{filler}\n\n"
        "## EVIDENCE LIMITS\n"
        "- Party affiliation is not recorded in the corpus.\n"
    )


def test_compact_evidence_bounds_text():
    compact = compact_evidence(_pack(), max_speeches=1, max_chunks=2)
    assert len(compact["sample_speeches"]) == 1
    assert len(compact["sample_speeches"][0]["text"]) <= 2000
    assert len(compact["memory_chunks"]) == 2
    assert len(compact["memory_chunks"][0]["text"]) <= 800


def test_validate_note_requires_sections_and_known_citations():
    body = _valid_body()
    assert validate_note(body, [row["chunk_id"] for row in CHUNKS]) == []
    missing = body.replace("## STYLE RULES", "## STYLE")
    assert any("STYLE RULES" in error
               for error in validate_note(
                   missing, [row["chunk_id"] for row in CHUNKS]))
    unknown = body.replace(
        "grpar-2024-aaa-t0001-c01", "grpar-9999-zzz-t0001-c01")
    assert any("not in the pack" in error
               for error in validate_note(
                   unknown, [row["chunk_id"] for row in CHUNKS]))
    no_citations = body.replace("[grpar-2024-aaa-t0001-c01]", "")
    assert any("three distinct" in error
               for error in validate_note(
                   no_citations, [row["chunk_id"] for row in CHUNKS]))


def test_build_prompt_contains_evidence():
    system, user = build_prompt(_pack())
    assert "simulated persona" in system
    assert "grpar-2024-aaa-t0001-c01" in user
    assert "Αλέξης Τσίπρας" in user


def test_author_pack_writes_a_valid_note(tmp_path):
    pack = _pack()
    note_path = tmp_path / "agent.md"
    result = author_pack(
        pack, note_path,
        complete=lambda system, user: _valid_body(),
        pack_path="evidence/pack.json")
    assert result["status"] == "llm"
    post = frontmatter.load(note_path)
    assert post.metadata["agent_id"] == "alexis_tsipras_agent"
    assert post.metadata["generation_status"] == "llm"
    assert "## SIMULATION" in post.content


def test_author_pack_falls_back_after_invalid_outputs(tmp_path):
    pack = _pack()
    note_path = tmp_path / "agent.md"
    result = author_pack(
        pack, note_path,
        complete=lambda system, user: "not a persona note",
        pack_path="evidence/pack.json")
    assert result["status"] == "fallback"
    post = frontmatter.load(note_path)
    assert post.metadata["generation_status"] == "fallback"
    assert "## SIMULATION" in post.content


def test_fallback_note_never_invents_a_party():
    note = fallback_note(_pack())
    assert "not recorded in the corpus" in note
    assert "## RECURRING POSITIONS" in note
