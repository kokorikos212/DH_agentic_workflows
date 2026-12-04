"""Full European Parliament speeches are searchable in the Screen-2 catalogue."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402,F401 — binds talos_src

from talos_src.core.search.catalog import (  # noqa: E402
    CorpusCatalog,
    SearchFilters,
    build_catalog,
)
from talos_src.core.search.concepts import concept_for  # noqa: E402
from talos_src.core.search.europarl import (  # noqa: E402
    append_europarl_speeches,
    reset_europarl_search,
)
from talos_src.core.search.service import (  # noqa: E402
    search_speeches,
    speech_detail,
)

ACTIVITY = "test-2024-10-09"
FULL_TEXT = (
    "Κυρία Πρόεδρε, η βία στα σύνορα απαιτεί μια ευρωπαϊκή απάντηση. "
    "Η Ελλάδα φυλάει τα εξωτερικά σύνορα της Ένωσης και χρειάζεται "
    "περισσότερη αλληλεγγύη, πόρους και κοινή πολιτική ασφάλειας. "
) * 8


def _hellenic_chunk() -> dict:
    return {
        "chunk_id": "grpar-test-c001",
        "agent_id": "test_agent",
        "topic": "Συνεδρίαση",
        "stance": "speech",
        "text": "Η οικονομία και η εκπαίδευση συζητήθηκαν στη Βουλή.",
        "metadata": {
            "session_id": "session-1",
            "turn_index": 1,
            "chunk_index": 1,
            "speaker_id": "grpar-test",
            "speaker_name": "Βουλευτής",
            "speaker_role": "Βουλευτής",
            "speaker_party": "",
            "session_date": "2024-01-01",
            "session_title": "Συνεδρίαση",
            "segment_type": "speech",
            "source_url": "https://example.test/hellenic",
            "char_start": 0,
            "char_end": 50,
        },
    }


def _ep_speech() -> dict:
    return {
        "record_id": f"epar-{ACTIVITY}",
        "activity_id": ACTIVITY,
        "person_id": "256954",
        "sitting_date": "2024-10-09",
        "debate_title": "Strengthening Europe's external borders",
        "text": FULL_TEXT,
        "source_url": "https://data.europarl.europa.eu/api/v2/speeches/test",
        "original_language": "el",
        "text_language": "el",
        "speaker_name": "Αφροδίτη Λατινοπούλου",
        "party": "PfE",
        "stance": "speech",
    }


def _catalog(tmp_path: Path) -> Path:
    chunks = tmp_path / "chunks.jsonl"
    chunks.write_text(json.dumps(_hellenic_chunk(), ensure_ascii=False) + "\n",
                      encoding="utf-8")
    index = tmp_path / "catalog.sqlite"
    build_catalog(chunks, index, force=True)
    return index


def test_full_speech_rows_are_searchable_and_reset(tmp_path, monkeypatch):
    index = _catalog(tmp_path)
    export = tmp_path / "europarl_speeches.jsonl"
    raw = tmp_path / "raw.jsonl"
    raw.write_text(json.dumps({
        "activity_id": ACTIVITY,
        "text": FULL_TEXT,
    }, ensure_ascii=False) + "\n", encoding="utf-8")

    first = append_europarl_speeches(
        [_ep_speech()], agent_id="afroditi_latinopoulou_agent",
        source_path=str(raw), catalog_path=index, export_path=export)
    assert first["ok"] is True
    assert first["indexed"] == 1
    assert first["europarl_chunk_count"] == 1
    assert first["europarl_speech_count"] == 1

    second = append_europarl_speeches(
        [_ep_speech()], agent_id="afroditi_latinopoulou_agent",
        source_path=str(raw), catalog_path=index, export_path=export)
    assert second["indexed"] == 1
    assert second["replaced"] == 1
    assert second["europarl_speech_count"] == 1

    speech_id = f"epar-{ACTIVITY}"
    with CorpusCatalog(index) as catalog:
        rows = catalog.search_concept(
            concept_for("Violence"),
            SearchFilters(chamber="European Parliament"), limit=10)
        assert len(rows) == 1
        assert rows[0]["chamber"] == "European Parliament"
        assert rows[0]["speaker_name"] == "Αφροδίτη Λατινοπούλου"
        assert rows[0]["party_label"] == "PfE"
        assert rows[0]["speech_id"] == speech_id
        assert rows[0]["chunk_id"] == f"{speech_id}-full"
        assert rows[0]["text"] == FULL_TEXT.strip()
        facets = catalog.facets(SearchFilters())
        chambers = {row["id"]: row for row in facets["chambers"]}
        assert chambers["European Parliament"]["count"] == 1
        assert chambers["Hellenic Parliament"]["count"] == 1
        status = catalog.status()
        assert status["europarl_chunk_count"] == 1
        assert status["europarl_speech_count"] == 1

    monkeypatch.setenv("TALOS_SEARCH_INDEX", str(index))
    monkeypatch.setenv("TALOS_CORPUS_ROOT", str(tmp_path))
    response = search_speeches({
        "query": "violence",
        "concepts": ["violence"],
        "mode": "any",
        "filters": {"chamber": "European Parliament"},
    })
    assert response["ok"] is True
    assert response["total"] == 1
    assert response["results"][0]["chamber"] == "European Parliament"
    assert response["results"][0]["speaker"]["name"] == "Αφροδίτη Λατινοπούλου"
    assert response["facets"]["chambers"]

    detail = speech_detail(speech_id)
    assert detail["ok"] is True
    assert detail["chamber"] == "European Parliament"
    assert detail["full_text"] == FULL_TEXT

    reset = reset_europarl_search(catalog_path=index, export_path=export)
    assert reset["removed"] == 1
    assert not export.exists()
    with CorpusCatalog(index) as catalog:
        assert catalog.status()["europarl_speech_count"] == 0
