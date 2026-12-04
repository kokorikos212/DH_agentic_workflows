"""Offline tests for per-persona RAG isolation."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402 — binds the engine roots and loads talos_src
from app import talos_src  # noqa: E402

from talos_src.core.parliament.personas.rag import (  # noqa: E402
    prepare_persona_rag,
)
from talos_src.core.rag.schemas import MemoryChunk  # noqa: E402


def _chunk(chunk_id: str, speaker: str, text: str) -> dict:
    return {
        "chunk_id": chunk_id,
        "agent_id": "parliament-plenary",
        "topic": "Οικονομία",
        "stance": "speech",
        "text": text,
        "metadata": {
            "source": "hellenic-parliament-plenary",
            "speaker_id": speaker,
            "session_id": f"s-{chunk_id}",
            "session_date": "2024-01-01",
            "speaker_name": speaker,
            "text_sha256": f"HASH-{chunk_id}",
        },
    }


def _write_corpus(root: Path) -> None:
    rag = root / "exports" / "rag"
    rag.mkdir(parents=True, exist_ok=True)
    duplicate = _chunk("c5", "a1", "Η πρώτη τοποθέτηση του ομιλητή. " * 20)
    duplicate["metadata"]["text_sha256"] = "HASH-c1"
    rows = [
        _chunk("c1", "a1", "Η πρώτη τοποθέτηση του ομιλητή. " * 20),
        _chunk("c2", "a1", "Η δεύτερη τοποθέτηση του ομιλητή. " * 20),
        _chunk("c3", "a2", "Η τοποθέτηση του δεύτερου ομιλητή. " * 20),
        _chunk("c4", "a3", "Ομιλητής εκτός επιλογής. " * 20),
        duplicate,
    ]
    with (rag / "chunks.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _roster() -> list:
    return [
        {"agent_id": "p1_agent", "display_name": "Πρώτος",
         "tier": "full", "author_id": "a1", "author_ids": ["a1"],
         "rag_chunks": 2, "speech_turns": 10},
        {"agent_id": "p2_agent", "display_name": "Δεύτερος",
         "tier": "full", "author_id": "a2", "author_ids": ["a2"],
         "rag_chunks": 1, "speech_turns": 6},
    ]


def test_prepare_persona_rag_isolates_and_rewrites_agent_id(tmp_path):
    root = tmp_path / "corpus"
    _write_corpus(root)
    manifest = prepare_persona_rag(
        root, _roster(), {"a1": "p1_agent", "a2": "p2_agent"},
        out_dir=tmp_path / "rag", limit=1)
    assert manifest["total_personas"] == 1
    assert manifest["total_chunks"] == 2
    assert manifest["skipped_duplicate"] == 1
    # a2 belongs to the unselected second persona, so its chunk and a3's are
    # both outside this one-persona run.
    assert manifest["skipped_unknown_speaker"] == 2
    assert manifest["isolation"]["shared_chunks"] == 0

    rows = json.loads(
        (tmp_path / "rag" / "personas" / "p1_agent.json").read_text(
            encoding="utf-8"))
    assert len(rows) == 2
    assert all(row["agent_id"] == "p1_agent" for row in rows)
    assert all(row["metadata"]["speaker_id"] == "a1" for row in rows)
    for row in rows:
        MemoryChunk.model_validate(row)

    batch_path = Path(manifest["batches"][0]["path"])
    batch = json.loads(batch_path.read_text(encoding="utf-8"))
    assert len(batch) == 2
    assert all(row["agent_id"] == "p1_agent" for row in batch)


def test_prepare_persona_rag_supports_multiple_private_personas(tmp_path):
    root = tmp_path / "corpus"
    _write_corpus(root)
    manifest = prepare_persona_rag(
        root, _roster(), {"a1": "p1_agent", "a2": "p2_agent"},
        out_dir=tmp_path / "rag", batch_size=2)
    assert manifest["total_personas"] == 2
    assert manifest["total_chunks"] == 3
    p1 = json.loads(
        (tmp_path / "rag" / "personas" / "p1_agent.json").read_text(
            encoding="utf-8"))
    p2 = json.loads(
        (tmp_path / "rag" / "personas" / "p2_agent.json").read_text(
            encoding="utf-8"))
    assert {row["chunk_id"] for row in p1} == {"c1", "c2"}
    assert {row["chunk_id"] for row in p2} == {"c3"}
    assert all(row["agent_id"] == "p2_agent" for row in p2)
    # Two 2-chunk batches: p1 fills the first, p2 lands in the second.
    assert len(manifest["batches"]) == 2
    for batch_info in manifest["batches"]:
        for row in json.loads(Path(batch_info["path"]).read_text(
                encoding="utf-8")):
            assert row["agent_id"] in {"p1_agent", "p2_agent"}
