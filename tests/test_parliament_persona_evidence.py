"""Offline tests for bounded persona evidence packs."""

from __future__ import annotations

import json
import hashlib
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402 — binds the engine roots and loads talos_src
from app import talos_src  # noqa: E402

from talos_src.core.parliament.personas.evidence import (  # noqa: E402
    build_evidence,
    write_evidence,
)

SPEECH = (
    "Κυρίες και κύριοι συνάδελφοι, η πολιτική μας θέση είναι σαφής: "
    "η κυβέρνηση οφείλει να παρουσιάσει στοιχεία για τα εισοδήματα, "
    "να στηρίξει τα νοικοκυριά και να ελέγξει τις δαπάνες. ")


def _entry(agent_id: str, author_id: str, speeches: int,
           tier: str = "full") -> dict:
    return {
        "agent_id": agent_id,
        "author_id": author_id,
        "author_ids": [author_id],
        "display_name": "Αλέξης Τσίπρας",
        "aliases": [],
        "tier": tier,
        "speech_turns": speeches,
        "session_count": 3,
        "party_counts": {},
    }


def _turn(index: int, text: str, session: int,
          segment_type: str = "speech") -> dict:
    return {
        "author_id": "a1",
        "segment_type": segment_type,
        "text": text,
        "char_count": len(text),
        "session_id": f"s{session}",
        "session_date": f"2024-01-0{session + 1}",
        "session_title": f"Συνεδρίαση {session}",
        "agenda_item": f"Θέμα {session}",
        "turn_index": index,
    }


def _write_corpus(root: Path) -> None:
    exports = root / "exports"
    (exports / "rag").mkdir(parents=True, exist_ok=True)
    turns = [
        _turn(0, SPEECH * 2 + f" Αριθμός {index}.", index % 4)
        for index in range(12)
    ]
    turns.append(_turn(99, SPEECH * 2, 0, segment_type="procedural"))
    turns.append(_turn(100, "Μικρό.", 0))
    with (exports / "turns.jsonl").open("w", encoding="utf-8") as handle:
        for row in turns:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    long_text = SPEECH * 5
    chunks = [
        {
            "chunk_id": "c1",
            "topic": "Οικονομία",
            "stance": "speech",
            "text": SPEECH * 2,
            "metadata": {
                "speaker_id": "a1",
                "session_date": "2024-01-01",
                "speaker_name": "Αλέξης Τσίπρας",
                "text_sha256": hashlib.sha256(
                    (SPEECH * 2).encode()).hexdigest().upper(),
            },
        },
        {
            "chunk_id": "c2",
            "topic": "Οικονομία",
            "stance": "speech",
            "text": SPEECH * 2,
            "metadata": {
                "speaker_id": "a1",
                "session_date": "2024-01-02",
                "speaker_name": "Αλέξης Τσίπρας",
                "text_sha256": hashlib.sha256(
                    (SPEECH * 2).encode()).hexdigest().upper(),
            },
        },
        {
            "chunk_id": "c3",
            "topic": "Εργασία",
            "stance": "speech",
            "text": long_text,
            "metadata": {
                "speaker_id": "a1",
                "session_date": "2024-01-03",
                "speaker_name": "Αλέξης Τσίπρας",
                "text_sha256": hashlib.sha256(
                    long_text.encode()).hexdigest().upper(),
            },
        },
    ]
    with (exports / "rag" / "chunks.jsonl").open(
            "w", encoding="utf-8") as handle:
        for row in chunks:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    with (exports / "style_manifest.jsonl").open(
            "w", encoding="utf-8") as handle:
        handle.write(json.dumps({
            "author_id": "a1",
            "path": "style/train/a1.txt",
            "split": "train",
            "turns": 12,
            "chars": 5000,
        }, ensure_ascii=False) + "\n")


def test_evidence_is_bounded_deduped_and_style_aware(tmp_path):
    root = tmp_path / "corpus"
    _write_corpus(root)
    packs = build_evidence(
        root, [_entry("alexis_tsipras_agent", "a1", 12)],
        max_speeches=3, max_chunks=2)
    assert set(packs) == {"alexis_tsipras_agent"}
    pack = packs["alexis_tsipras_agent"]
    assert len(pack["sample_speeches"]) == 3
    assert len({row["session_id"] for row in pack["sample_speeches"]}) == 3
    assert all(len(row["text"]) <= 2500 for row in pack["sample_speeches"])
    assert len(pack["memory_chunks"]) == 2
    assert pack["rag_chunks_available"] == 2  # c2 duplicates c1
    assert all(len(row["text"]) <= 1200 for row in pack["memory_chunks"])
    assert pack["style"]["speech_count"] == 12
    assert pack["style"]["mean_chars"] > 0
    assert pack["style"]["top_terms"]
    assert pack["style_slice"]["path"] == "style/train/a1.txt"
    assert pack["topics"]
    assert any("Party affiliation" in note
               for note in pack["evidence_notes"])


def test_evidence_tier_filter_and_limit(tmp_path):
    root = tmp_path / "corpus"
    _write_corpus(root)
    roster = [
        _entry("alexis_tsipras_agent", "a1", 12),
        _entry("thin_agent", "a2", 1, tier="minimal"),
    ]
    packs = build_evidence(root, roster, tiers=("full",))
    assert set(packs) == {"alexis_tsipras_agent"}
    assert build_evidence(root, roster, limit=0) == {}


def test_write_evidence_manifest(tmp_path):
    root = tmp_path / "corpus"
    _write_corpus(root)
    packs = build_evidence(
        root, [_entry("alexis_tsipras_agent", "a1", 12)],
        max_speeches=2, max_chunks=1)
    paths = write_evidence(packs, tmp_path / "evidence")
    manifest = Path(paths["manifest"]).read_text(
        encoding="utf-8").strip().splitlines()
    assert len(manifest) == 1
    row = json.loads(manifest[0])
    assert row["agent_id"] == "alexis_tsipras_agent"
    assert Path(row["path"]).is_file()
