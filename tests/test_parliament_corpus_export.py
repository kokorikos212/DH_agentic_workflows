"""Offline tests for style/SFT/RAG export and split leakage."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402 — binds the engine roots and loads talos_src
from app import talos_src  # noqa: E402

from talos_src.core.parliament.corpus.export import (  # noqa: E402
    assign_splits,
    export_corpus,
)
from talos_src.core.parliament.corpus.models import (  # noqa: E402
    CleanedSession,
    Turn,
)
from talos_src.core.parliament.corpus.speakers import (  # noqa: E402
    author_id_for,
    fold_name,
)
from talos_src.core.parliament.corpus.state import (  # noqa: E402
    atomic_write_json,
    ensure_layout,
)
from talos_src.core.rag.schemas import MemoryChunk  # noqa: E402

SPEAKERS = (
    "ΑΛΕΞΗΣ ΠΑΠΑΔΟΠΟΥΛΟΣ",
    "ΜΑΡΙΑ ΓΕΩΡΓΙΟΥ",
)
SPEECHES = {
    SPEAKERS[0]: (
        "Κυρίες και κύριοι Βουλευτές, η πρόταση του Υπουργείου Οικονομικών "
        "πρέπει να εξεταστεί με προσοχή, γιατί επηρεάζει τα εισοδήματα των "
        "νοικοκυριών και τη βιωσιμότητα των μικρών επιχειρήσεων. " * 4),
    SPEAKERS[1]: (
        "Κυρία Πρόεδρε, η τοποθέτησή μου αφορά τη διάταξη για την τοπική "
        "αυτοδιοίκηση, τις αρμοδιότητες των δήμων και τη χρηματοδότηση των "
        "περιφερειών. Η κυβέρνηση οφείλει να παρουσιάσει συγκεκριμένα "
        "στοιχεία και χρονοδιάγραμμα. " * 3),
}


BOILERPLATE = (
    "Κυρίες και κύριοι συνάδελφοι, παρακαλώ το Σώμα να εξουσιοδοτήσει "
    "το Προεδρείο για την υπ’ ευθύνη του επικύρωση των Πρακτικών της "
    "σημερινής συνεδρίασης ως προς την ψήφιση στο σύνολο των άρθρων "
    "του σχεδίου νόμου.")


def _turn(index: int, raw_speaker: str, text: str) -> Turn:
    name = raw_speaker.title()
    key = fold_name(name)
    return Turn(
        turn_index=index,
        segment_type="speech",
        speaker_name=name,
        speaker_name_raw=raw_speaker,
        speaker_key=key,
        author_id=author_id_for(key),
        speaker_role="Βουλευτής",
        speaker_type="person",
        is_presiding=False,
        text=text,
    )


def _session(session_id: str, date: str, *, turns: int = 6,
             quality=None, extra_turns=(), marker: str = ""
             ) -> CleanedSession:
    items = []
    for index in range(turns):
        raw = SPEAKERS[index % 2]
        items.append(_turn(
            index, raw,
            SPEECHES[raw] + f" Τοποθέτηση {index}." + marker))
    items.extend(extra_turns)
    return CleanedSession(
        session_id=session_id,
        session_date=date,
        session_date_label=date,
        session_title="Συνεδρίαση",
        session_number="Α΄",
        agenda=["Θέμα Α"],
        source_url="https://www.hellenicparliament.gr/x.docx",
        source_path=f"sources/parliament/raw/{date[:4]}/{session_id}/document.txt",
        source_format="docx",
        source_sha256="ABC123",
        turns=items,
        quality=quality or {"passed": True, "flags": []},
    )


def _write_sessions(root: Path, sessions) -> None:
    paths = ensure_layout(root)
    for session in sessions:
        atomic_write_json(
            paths.clean_file(session.session_date[:4], session.session_id),
            session.to_dict())


def _read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(
        encoding="utf-8").splitlines() if line.strip()]


def test_export_builds_all_artifacts(tmp_path):
    root = tmp_path / "corpus"
    out = tmp_path / "exports"
    _write_sessions(root, [
        _session("s1", "2013-01-01"),
        _session("s2", "2014-01-01"),
        _session("s3", "2023-01-01"),
    ])
    stats = export_corpus(
        root, out, split_mode="time", min_turns_per_author=2,
        min_turn_chars=100)
    assert stats["sessions"] == 3
    assert stats["turns"] == 18
    assert stats["authors"] == 2
    assert stats["style_slices"] >= 2
    assert stats["sft_examples"] > 0
    assert stats["rag_chunks"] > 0
    for name in (
            "turns.jsonl", "authors.jsonl", "style_manifest.jsonl",
            "sft/debate_sft.jsonl", "sft/debate_sft_prompt_completion.jsonl",
            "rag/chunks.jsonl", "rag/memory_chunks.json", "splits.json",
            "dataset_card.md", "export_stats.json"):
        assert (out / name).is_file(), name


def test_time_split_puts_the_latest_sessions_in_test(tmp_path):
    sessions = [_session(f"s{index}", f"20{13 + index}-01-01")
                for index in range(6)]
    splits = assign_splits(sessions, mode="time")
    assert splits["s5"] == "test"
    assert splits["s0"] == "train"


def test_session_split_has_no_session_overlap(tmp_path):
    sessions = [_session(f"s{index}", "2013-01-01")
                for index in range(12)]
    splits = assign_splits(sessions, mode="session")
    values = list(splits.values())
    assert set(values) <= {"train", "validation", "test"}
    assert len(splits) == len(sessions)


def test_style_files_contain_only_their_author(tmp_path):
    root = tmp_path / "corpus"
    out = tmp_path / "exports"
    _write_sessions(root, [_session("s1", "2013-01-01")])
    export_corpus(
        root, out, split_mode="session", min_turns_per_author=2,
        min_turn_chars=100)
    manifest = _read_jsonl(out / "style_manifest.jsonl")
    assert manifest
    for row in manifest:
        text = (out / row["path"]).read_text(encoding="utf-8")
        if row["author_id"] == author_id_for(fold_name(
                SPEAKERS[0].title())):
            assert SPEECHES[SPEAKERS[0]].split(".")[0] in text
            assert SPEECHES[SPEAKERS[1]].split(".")[0] not in text


def test_sft_has_one_assistant_and_never_puts_the_target_in_the_prompt(
        tmp_path):
    root = tmp_path / "corpus"
    out = tmp_path / "exports"
    _write_sessions(root, [_session("s1", "2013-01-01")])
    export_corpus(
        root, out, split_mode="session", min_turns_per_author=2,
        min_turn_chars=100)
    rows = _read_jsonl(out / "sft" / "debate_sft.jsonl")
    assert rows
    for row in rows:
        messages = row["messages"]
        assert [message["role"] for message in messages] == [
            "system", "user", "assistant"]
        assert sum(1 for message in messages
                   if message["role"] == "assistant") == 1
        prompt = f"{messages[0]['content']}\n{messages[1]['content']}"
        assert messages[2]["content"] not in prompt


def test_rag_chunks_validate_and_are_citable(tmp_path):
    root = tmp_path / "corpus"
    out = tmp_path / "exports"
    _write_sessions(root, [_session("s1", "2013-01-01")])
    export_corpus(
        root, out, split_mode="session", min_turns_per_author=2,
        min_turn_chars=100)
    rows = json.loads(
        (out / "rag" / "memory_chunks.json").read_text(encoding="utf-8"))
    assert rows
    ids = set()
    for row in rows:
        chunk = MemoryChunk.model_validate(row)
        assert chunk.chunk_id not in ids
        ids.add(chunk.chunk_id)
        assert chunk.topic
        assert chunk.stance
        assert not ({"chunk_id", "agent_id", "topic", "stance", "text"}
                    & set(chunk.metadata))


def test_export_dry_run_writes_nothing(tmp_path):
    root = tmp_path / "corpus"
    out = tmp_path / "exports"
    _write_sessions(root, [_session("s1", "2013-01-01")])
    stats = export_corpus(
        root, out, split_mode="session", min_turns_per_author=2,
        min_turn_chars=100, dry_run=True)
    assert stats["dry_run"] is True
    assert not out.exists()


def test_exclude_flags_drops_sessions_only_from_training_exports(tmp_path):
    root = tmp_path / "corpus"
    out = tmp_path / "exports"
    _write_sessions(root, [
        _session("s1", "2013-01-01", marker=" ΣΗΜΑ1"),
        _session("s2", "2014-01-01", marker=" ΣΗΜΑ2"),
        _session(
            "s3", "2015-01-01",
            quality={"passed": False, "flags": ["low_text"]},
            marker=" ΜΟΝΑΔΙΚΟ ΣΗΜΑ"),
    ])
    stats = export_corpus(
        root, out, split_mode="time", min_turns_per_author=1,
        min_turn_chars=100, exclude_flags=["low_text"])
    assert stats["filters"]["sessions_excluded"] == 1
    assert stats["filters"]["training_sessions"] == 2
    assert stats["leakage"]["ok"] is True

    turns = _read_jsonl(out / "turns.jsonl")
    assert any(row["session_id"] == "s3" for row in turns)
    assert any("ΜΟΝΑΔΙΚΟ ΣΗΜΑ" in row["text"] for row in turns)

    sft = _read_jsonl(out / "sft" / "debate_sft.jsonl")
    assert sft
    assert not any(row["metadata"]["session_id"] == "s3" for row in sft)
    rag = _read_jsonl(out / "rag" / "chunks.jsonl")
    assert rag
    assert not any(row["metadata"]["session_id"] == "s3" for row in rag)
    for row in _read_jsonl(out / "style_manifest.jsonl"):
        text = (out / row["path"]).read_text(encoding="utf-8")
        assert "ΜΟΝΑΔΙΚΟ ΣΗΜΑ" not in text


def test_drop_boilerplate_removes_cross_session_formulas(tmp_path):
    root = tmp_path / "corpus"
    plain = tmp_path / "exports-plain"
    filtered = tmp_path / "exports-filtered"
    _write_sessions(root, [
        _session("s1", "2013-01-01",
                 extra_turns=[_turn(100, SPEAKERS[0], BOILERPLATE)]),
        _session("s2", "2014-01-01",
                 extra_turns=[_turn(100, SPEAKERS[1], BOILERPLATE)]),
    ])
    export_corpus(
        root, plain, split_mode="time", min_turns_per_author=1,
        min_turn_chars=100)
    rag_plain = _read_jsonl(plain / "rag" / "chunks.jsonl")
    digest = next(
        row["metadata"]["text_sha256"] for row in rag_plain
        if row["text"].strip() == BOILERPLATE.strip())
    sft_plain = _read_jsonl(plain / "sft" / "debate_sft.jsonl")
    assert any(row["metadata"]["text_sha256"] == digest
               for row in sft_plain)

    stats = export_corpus(
        root, filtered, split_mode="time", min_turns_per_author=1,
        min_turn_chars=100, drop_boilerplate=True)
    assert stats["filters"]["boilerplate_texts"] >= 1
    sft = _read_jsonl(filtered / "sft" / "debate_sft.jsonl")
    assert not any(row["metadata"]["text_sha256"] == digest for row in sft)
    rag = _read_jsonl(filtered / "rag" / "chunks.jsonl")
    assert not any(row["metadata"]["text_sha256"] == digest for row in rag)


def test_dedupe_rag_keeps_one_chunk_per_text(tmp_path):
    root = tmp_path / "corpus"
    out = tmp_path / "exports"
    _write_sessions(root, [
        _session("s1", "2013-01-01",
                 extra_turns=[_turn(100, SPEAKERS[0], BOILERPLATE)]),
        _session("s2", "2014-01-01",
                 extra_turns=[_turn(100, SPEAKERS[1], BOILERPLATE)]),
    ])
    stats = export_corpus(
        root, out, split_mode="time", min_turns_per_author=1,
        min_turn_chars=100, dedupe_rag=True)
    rows = _read_jsonl(out / "rag" / "chunks.jsonl")
    hashes = [row["metadata"]["text_sha256"] for row in rows]
    assert stats["filters"]["rag_duplicates_skipped"] >= 1
    assert len(hashes) == len(set(hashes))
