"""Unit tests for the FORTH + refined-chunk Greek Parliament RAG rebuild."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def _load_rebuilder():
    name = "rebuild_forth_rag_test_module"
    spec = importlib.util.spec_from_file_location(
        name, PROJECT_ROOT / "scripts" / "rebuild_forth_rag.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


RF = _load_rebuilder()


def test_clean_procedural_text_strips_formulas_and_preserves_greek():
    raw = (
        "Σας ευχαριστώ. Κυρίες και κύριοι συνάδελφοι, κύριε Πρόεδρε, "
        "η στήριξη της θέρμανσης (Χειροκροτήματα) είναι αναγκαία· "
        "η επιδότηση ισχύει [grpar-20130110-49f9e659-t0094-c01] "
        "από τον Ιανουάριο. "
        "Στο σημείο αυτό κτυπάει το κουδούνι λήξεως. "
        "Το καταθέτω στα Πρακτικά."
    )

    cleaned = RF.clean_procedural_text(raw)

    assert cleaned.startswith("Η στήριξη της θέρμανσης")
    assert "στήριξη" in cleaned and "θέρμανσης" in cleaned
    assert "αναγκαία·" in cleaned  # ano teleia and diacritics preserved
    assert "Χειροκροτήματα" not in cleaned
    assert "κουδούνι" not in cleaned
    assert "grpar-" not in cleaned
    assert "ευχαριστώ" not in cleaned.lower()
    assert "καταθέτω" not in cleaned.lower()


def test_refine_chunks_prefix_is_embed_only_and_metadata_is_complete():
    parent = {
        "chunk_id": "grpar-20150210-9a217625-t0350-c01",
        "agent_id": "test_mp_agent",
        "topic": "Δημόσια υγεία",
        "stance": "speech",
        "text": " ".join(
            f"Η πρόταση {index} αφορά τα δημόσια νοσοκομεία και τις "
            "προσλήψεις γιατρών."
            for index in range(1, 40)),
        "metadata": {
            "speaker_name": "Δοκιμή Βουλευτής",
            "speaker_party": "",
            "canonical_author_id": "grpar-test01",
            "session_date": "2015-02-10",
            "source": "hellenic-parliament-plenary",
        },
    }
    parties = {"grpar-test01": [{
        "from": "2015-01-01", "to": "2015-12-31",
        "party": "Δοκιμαστικό Κόμμα",
    }]}

    first, stats = RF.refine_chunks(
        "test_mp_agent", [parent], params=RF.ChunkerParams(),
        parties=parties)
    second, _ = RF.refine_chunks(
        "test_mp_agent", [parent], params=RF.ChunkerParams(),
        parties=parties)

    assert stats["refined_chunks"] == len(first) >= 2
    assert [chunk.chunk_id for chunk in first] == [
        chunk.chunk_id for chunk in second]
    assert first[0].chunk_id == parent["chunk_id"] + "-s01"
    expected_prefix = (
        "[Speaker: Δοκιμή Βουλευτής | Party: Δοκιμαστικό Κόμμα | "
        "Date: 2015-02-10] ")
    for chunk in first:
        assert chunk.text.startswith("Η πρόταση")
        assert "[Speaker:" not in chunk.text
        assert "grpar-" not in chunk.text
        assert "epar-" not in chunk.text
        assert chunk.embed_text == expected_prefix + chunk.text
        assert chunk.metadata["session_key"] == "grpar-20150210-9a217625"
        assert chunk.metadata["member_name"] == "Δοκιμή Βουλευτής"
        assert chunk.metadata["political_party"] == "Δοκιμαστικό Κόμμα"
        assert chunk.metadata["sitting_date"] == "2015-02-10"
        assert chunk.metadata["word_count"] == len(chunk.text.split())
        assert chunk.metadata["topic"] == "Δημόσια υγεία"
        assert 0 < chunk.metadata["word_count"] <= 200
        assert not chunk.mid_word_start


def test_refine_chunks_repairs_ellipsis_prefixed_continuation():
    parent = {
        "chunk_id": "grpar-20140313-713cb912-t0148-c01",
        "agent_id": "test_mp_agent",
        "topic": "Οικονομία",
        "stance": "speech",
        "text": (
            "...θα επιτευχθεί πριν από το 2015. Επαναλαμβάνω ότι ο στόχος "
            "αφορά τις απολύσεις και τη δημοσιονομική πολιτική."),
        "metadata": {
            "speaker_name": "Δοκιμή Βουλευτής",
            "session_date": "2014-03-13",
        },
    }

    refined, _ = RF.refine_chunks(
        "test_mp_agent", [parent], params=RF.ChunkerParams())

    assert refined
    assert refined[0].text.startswith("Επαναλαμβάνω")
    assert not refined[0].mid_word_start
    audit = RF.audit_chunks(refined, params=RF.ChunkerParams())
    assert audit["mid_word_start_count"] == 0
    assert audit["inline_id_count"] == 0


def test_env_file_loading_does_not_override_existing(monkeypatch, tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text(
        'PANGAIA_EMBED_TOKEN="abc123"\n# comment\nOTHER=value\n',
        encoding="utf-8")
    monkeypatch.delenv("PANGAIA_EMBED_TOKEN", raising=False)
    monkeypatch.setenv("OTHER", "already-set")

    loaded = RF.load_env_file(env_file)

    assert "PANGAIA_EMBED_TOKEN" in loaded
    assert RF.os.environ["PANGAIA_EMBED_TOKEN"] == "abc123"
    assert RF.os.environ["OTHER"] == "already-set"
    assert "OTHER" not in loaded


def test_embedding_client_detects_dynamic_dimension_and_retries(monkeypatch):
    calls = []
    responses = [
        (429, "rate limited", {"Retry-After": "0"}),
        (200, json.dumps({"vectors": [[1.0, 2.0, 3.0, 4.0]]}), {}),
    ]

    client = RF.ForthEmbeddingClient(
        endpoint="http://example.invalid/embed",
        model="custom/model",
        token="test-token",
        batch_size=1,
        workers=1,
        max_retries=1,
        retry_base_seconds=0.0,
    )
    monkeypatch.setattr(RF.time, "sleep", lambda _seconds: None)

    def fake_post(texts):
        calls.append(list(texts))
        return responses.pop(0)

    client._post = fake_post

    vectors = client.embed_texts(["μία πρόταση"])

    assert len(vectors) == 1
    assert len(vectors[0]) == 4
    assert client.vector_dim == 4
    assert client.stats["retries"] == 1
    assert len(calls) == 2


def test_write_agent_store_payload_has_clean_text_and_model_dim(tmp_path):
    from qdrant_client import QdrantClient

    chunks = [
        RF.RefinedChunk(
            chunk_id="grpar-20150210-9a217625-t0350-c01-s01",
            agent_id="test_mp_agent",
            topic="Δημόσια υγεία",
            stance="speech",
            text="Η πρόταση αφορά τα δημόσια νοσοκομεία.",
            metadata={
                "session_key": "grpar-20150210-9a217625",
                "member_name": "Δοκιμή Βουλευτής",
                "political_party": "Δοκιμαστικό Κόμμα",
                "sitting_date": "2015-02-10",
                "word_count": 6,
            },
            embedding_prefix=(
                "[Speaker: Δοκιμή Βουλευτής | Party: Δοκιμαστικό Κόμμα | "
                "Date: 2015-02-10] "),
        )
    ]
    store_path = tmp_path / "qdrant" / "test_mp_agent"
    stats = RF.write_agent_store(
        store_path=store_path,
        collection="persona_memory_test",
        chunks=chunks,
        vectors=[[1.0, 0.0, 0.0, 0.0]],
        vector_dim=4,
    )

    assert stats["count"] == 1
    assert stats["size"] == 4
    client = QdrantClient(path=str(store_path))
    try:
        points, _ = client.scroll(
            "persona_memory_test", limit=10, with_payload=True,
            with_vectors=False)
    finally:
        client.close()
    assert len(points) == 1
    payload = points[0].payload
    assert payload["text"] == "Η πρόταση αφορά τα δημόσια νοσοκομεία."
    assert "[Speaker:" not in payload["text"]
    assert payload["session_key"] == "grpar-20150210-9a217625"
    assert payload["member_name"] == "Δοκιμή Βουλευτής"
    assert payload["political_party"] == "Δοκιμαστικό Κόμμα"
    assert payload["sitting_date"] == "2015-02-10"
    assert payload["word_count"] == 6
    node_content = json.loads(payload["_node_content"])
    assert node_content["text"] == payload["text"]


def test_staged_out_root_refuses_baseline_and_live_users():
    baseline = RF.DEFAULT_BGE_BASELINE
    with pytest.raises(ValueError):
        RF._safe_out_root(
            out_root=baseline, source_root=RF.DEFAULT_SOURCE_ROOT)
    live = PROJECT_ROOT / "data" / "users" / "Panos" / "agents"
    with pytest.raises(ValueError):
        RF._safe_out_root(
            out_root=live, source_root=RF.DEFAULT_SOURCE_ROOT)
