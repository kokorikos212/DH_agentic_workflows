"""Phase 1 corpus search: folded Greek FTS, concept intersection and API."""

from __future__ import annotations

import io
import json
import sys
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app import app as fastapi_app  # noqa: E402

from talos_src.core.search.catalog import (  # noqa: E402
    SearchFilters,
    build_catalog,
)
from talos_src.core.search.service import (  # noqa: E402
    search_speeches,
    speech_detail,
)
from talos_src.core.search.text import fold_text  # noqa: E402

CLIENT = TestClient(fastapi_app)


def _chunk(chunk_id: str, session_id: str, turn: int, text: str,
           speaker: str, date: str, *,
           presiding: bool = False, source: str = "") -> dict:
    return {
        "chunk_id": chunk_id,
        "agent_id": "parliament-plenary",
        "topic": "Συνεδρίαση",
        "stance": "speech",
        "text": text,
        "metadata": {
            "session_id": session_id,
            "turn_index": turn,
            "chunk_index": 1,
            "speaker_id": f"spk-{turn}",
            "speaker_name": speaker,
            "speaker_role": "Βουλευτής",
            "speaker_party": "",
            "session_date": date,
            "session_title": f"Συνεδρίαση {turn}",
            "is_presiding": presiding,
            "segment_type": "speech",
            "source_url": source or f"https://example.test/{session_id}",
            "source_path": f"sources/{session_id}.txt",
            "char_start": 0,
            "char_end": len(text),
            "text_sha256": f"sha-{chunk_id}",
        },
    }


@pytest.fixture
def corpus(tmp_path, monkeypatch):
    root = tmp_path / "corpus"
    chunks = [
        _chunk("c1", "s1", 1,
               "Η σεξουαλική βία και ο σεξουαλικός προσανατολισμός "
               "απασχολούν τη Βουλή.", "Άλφα", "2013-03-05"),
        _chunk("c2", "s2", 2,
               "Οι μετανάστες και οι πρόσφυγες ζητούν άσυλο και άδεια "
               "διαμονής.", "Βήτα", "2020-01-01"),
        _chunk("c3", "s3", 3,
               "Οι μετανάστριες που καταγγέλλουν σεξουαλική βία "
               "χρειάζονται άσυλο.", "Γάμμα", "2024-01-01"),
        _chunk("c4", "s4", 4,
               "Προσέξτε την ημερήσια διάταξη της συνεδρίασης.",
               "Δέλτα", "2024-02-01"),
        _chunk("c5", "s5", 5,
               "Η σεξουαλική παρενόχληση στην εργασία απαγορεύεται.",
               "Πρόεδρος", "2024-03-01", presiding=True),
        _chunk("c6", "s6", 6,
               "Η βία και η κακοποίηση γυναικών καταγγέλλονται.",
               "Έψιλον", "2024-04-01"),
    ]
    chunks_path = root / "exports" / "chunks.jsonl"
    chunks_path.parent.mkdir(parents=True, exist_ok=True)
    chunks_path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in chunks)
        + "\n", encoding="utf-8")
    clean_dir = root / "clean" / "2024"
    clean_dir.mkdir(parents=True)
    (clean_dir / "s3.json").write_text(json.dumps({
        "session_id": "s3",
        "session_date": "2024-01-01",
        "turns": [
            {"turn_index": 2, "text": "Η προηγούμενη τοποθέτηση."},
            {"turn_index": 3, "text": chunks[2]["text"]},
            {"turn_index": 4, "text": "Η επόμενη τοποθέτηση."},
        ],
    }, ensure_ascii=False), encoding="utf-8")
    party_path = root / "search" / "party_affiliations.json"
    party_path.parent.mkdir(parents=True, exist_ok=True)
    party_path.write_text(json.dumps({
        "authors": {
            f"spk-{turn}": {
                "names": [speaker.casefold()],
                "intervals": [{
                    "from": "2012-01-01",
                    "to": "2026-12-31",
                    "party_id": party_id,
                    "party": party_label,
                    "source": "test",
                }],
            }
            for turn, speaker, party_id, party_label in [
                (1, "Άλφα", "nd", "Νέα Δημοκρατία"),
                (2, "Βήτα", "syriza", "ΣΥΡΙΖΑ – Προοδευτική Συμμαχία"),
                (3, "Γάμμα", "pasok-kinal", "ΠΑΣΟΚ – Κίνημα Αλλαγής"),
                (4, "Δέλτα", "nd", "Νέα Δημοκρατία"),
                (5, "Πρόεδρος", "independent", "Ανεξάρτητοι"),
                (6, "Έψιλον", "nd", "Νέα Δημοκρατία"),
            ]
        },
    }, ensure_ascii=False), encoding="utf-8")
    index = root / "search" / "catalog.sqlite"
    build_catalog(chunks_path, index, force=True, party_path=party_path)
    monkeypatch.setenv("TALOS_SEARCH_INDEX", str(index))
    monkeypatch.setenv("TALOS_CORPUS_ROOT", str(root))
    monkeypatch.setenv("TALOS_PARTY_AFFILIATIONS", str(party_path))
    return index


def test_folded_fts_does_not_match_sex_inside_prosexte(corpus):
    from talos_src.core.search.catalog import CorpusCatalog
    from talos_src.core.search.concepts import concept_for
    from talos_src.core.search.text import make_snippet

    with CorpusCatalog() as catalog:
        rows = catalog.search_concept(
            concept_for("Sex"), SearchFilters(), limit=20)
    texts = " ".join(str(row["text"]) for row in rows)
    assert "σεξουαλική" in texts
    assert "Προσέξτε" not in texts

    snippet, highlights = make_snippet(
        "Προσέξτε την ημερήσια διάταξη. Η σεξουαλική βία συζητείται.",
        ("σεξ*",))
    marked = "".join(snippet[item["start"]:item["end"]]
                     for item in highlights)
    assert "σεξ" in marked.casefold()
    assert "Προσέξ" not in marked


def test_result_snippets_expose_relevance_highlights(corpus):
    result = search_speeches({
        "query": "Sex",
        "concepts": ["Sex"],
        "mode": "any",
        "limit": 10,
    })
    hit = next(item for item in result["results"]
               if item["speaker"]["name"] == "Άλφα")
    snippet = hit["snippets"][0]
    assert snippet["highlights"]
    marked = "".join(
        snippet["text"][range_item["start"]:range_item["end"]]
        for range_item in snippet["highlights"])
    assert "σεξ" in marked.casefold()
    assert "Προσέξ" not in marked


def test_violence_query_and_highlights(corpus):
    result = search_speeches({
        "query": "violence",
        "concepts": ["violence"],
        "mode": "any",
        "limit": 10,
    })
    assert result["ok"] is True
    assert result["counts"]["Violence"] == 3
    hit = next(item for item in result["results"]
               if item["speaker"]["name"] == "Έψιλον")
    marks = [
        hit["snippets"][0]["text"][item["start"]:item["end"]]
        for item in hit["snippets"][0]["highlights"]
    ]
    assert any("βία" in mark.casefold() for mark in marks)
    assert any("κακοποίηση" in mark.casefold() for mark in marks)


def test_any_and_both_concept_search(corpus):
    any_result = search_speeches({
        "query": "Sex and Immigration",
        "concepts": ["Sex", "Immigration"],
        "mode": "any",
        "limit": 10,
    })
    assert any_result["ok"] is True
    assert any_result["counts"]["Sex"] == 2  # c1 and c3; c5 is presiding
    assert any_result["counts"]["Immigration"] == 2
    assert any_result["counts"]["Both"] == 1
    assert {hit["speaker"]["name"] for hit in any_result["results"]} >= {
        "Άλφα", "Βήτα", "Γάμμα"}

    both_result = search_speeches({
        "query": "Sex and Immigration",
        "concepts": ["Sex", "Immigration"],
        "mode": "all",
        "limit": 10,
    })
    assert both_result["ok"] is True
    assert [hit["speaker"]["name"] for hit in both_result["results"]] == [
        "Γάμμα"]

    with_presiding = search_speeches({
        "query": "Sex",
        "concepts": ["Sex"],
        "mode": "any",
        "limit": 10,
        "filters": {"include_presiding": True},
    })
    assert with_presiding["counts"]["Sex"] == 3


def test_detail_reads_full_turn_and_context(corpus):
    detail = speech_detail("s3:t3")
    assert detail["ok"] is True
    assert "σεξουαλική βία" in detail["full_text"]
    assert detail["context_before"] == ["Η προηγούμενη τοποθέτηση."]
    assert detail["context_after"] == ["Η επόμενη τοποθέτηση."]


def test_detail_highlights_the_same_query_terms(corpus):
    detail = speech_detail("s3:t3", ["σεξ*", "ασυλ*"])
    assert detail["ok"] is True
    assert detail["highlights"]
    marked = fold_text("".join(
        detail["full_text"][item["start"]:item["end"]]
        for item in detail["highlights"]))
    assert "σεξ" in marked
    assert "ασυλ" in marked


def test_search_api_and_status(corpus):
    response = CLIENT.post("/api/search/speeches", json={
        "query": "Sex and Immigration",
        "concepts": ["Sex", "Immigration"],
        "mode": "all",
        "limit": 5,
    })
    payload = response.json()
    assert response.status_code == 200
    assert payload["ok"] is True
    assert payload["preview"] is False
    assert payload["results"][0]["speaker"]["name"] == "Γάμμα"

    detail = CLIENT.get("/api/search/speeches/s3:t3",
                        params=[("terms", "σεξ*"), ("terms", "ασυλ*")])
    assert detail.status_code == 200
    assert detail.json()["ok"] is True
    assert "σεξουαλική βία" in detail.json()["full_text"]
    assert detail.json()["highlights"]

    status = CLIENT.get("/api/search/status")
    assert status.json()["ok"] is True
    assert status.json()["chunk_count"] == 6


def test_similar_search_excludes_the_selected_speech(corpus):
    response = CLIENT.post("/api/search/speeches", json={
        "query": "Sex",
        "concepts": ["Sex"],
        "mode": "any",
        "limit": 10,
        "similar_to": "s3:t3",
    })
    payload = response.json()
    assert payload["ok"] is True
    assert payload["query"] == "Similar speeches"
    assert all(hit["speech_id"] != "s3:t3" for hit in payload["results"])


def test_party_filter_and_facets(corpus):
    filtered = search_speeches({
        "query": "Sex and Immigration",
        "concepts": ["Sex", "Immigration"],
        "mode": "any",
        "limit": 10,
        "filters": {"party": "nd"},
    })
    assert filtered["ok"] is True
    assert filtered["counts"]["Sex"] == 1  # Άλφα; Γάμμα is PASOK
    assert filtered["counts"]["Immigration"] == 0  # no ND immigration match
    assert all(
        hit["speaker"]["party_id"] == "nd"
        for hit in filtered["results"]
    )
    parties = {row["id"]: row for row in filtered["facets"]["parties"]}
    assert parties["nd"]["count"] >= 1
    assert parties["nd"]["label"] == "Νέα Δημοκρατία"
    # Party facets stay complete while a party filter is active.
    assert {"nd", "syriza", "pasok-kinal"}.issubset(parties)

    response = CLIENT.post("/api/search/speeches", json={
        "query": "violence",
        "concepts": ["violence"],
        "mode": "any",
        "limit": 10,
        "filters": {"party": "nd"},
    })
    payload = response.json()
    assert payload["ok"] is True
    assert payload["results"]
    assert payload["results"][0]["speaker"]["party"] == "Νέα Δημοκρατία"


def test_workbench_query_returns_light_summaries_and_hydrates(corpus):
    from talos_src.core.parliament.workbench_service import (
        hydrate_speech,
        query_and_analyze,
    )

    payload = {
        "user_id": "reader",
        "project_id": "project",
        "query": "μετανάστες",
        "scope": "speech",
        "limit": 3,
    }
    result = query_and_analyze(payload)
    assert result["ok"] is True
    assert result["retrieval"]["speeches"]
    assert result["active_speech_id"]
    full = [row for row in result["retrieval"]["speeches"]
            if row["has_full_text"]]
    assert len(full) == 1
    assert full[0]["speech_id"] == result["active_speech_id"]
    assert result["active_speech"]["html"]
    assert "entities" in result["active_speech"]
    # Other summaries are intentionally light: no full text/html fields.
    for row in result["retrieval"]["speeches"]:
        assert "html" not in row
        assert "text" not in row

    other = next(
        row["speech_id"] for row in result["retrieval"]["speeches"]
        if not row["has_full_text"])
    hydrated = hydrate_speech({
        "user_id": "reader",
        "project_id": "project",
        "speech_id": other,
        "query": "μετανάστες",
    })
    assert hydrated["ok"] is True
    assert hydrated["active_speech"]["speech_id"] == other
    assert hydrated["active_speech"]["text"]
    assert hydrated["active_speech"]["html"]


def test_workbench_retrieval_only_skips_nlp_and_marks_retrieval_terms(corpus):
    from talos_src.core.parliament.workbench_service import (
        hydrate_speech,
        query_and_analyze,
    )

    result = query_and_analyze({
        "user_id": "reader",
        "project_id": "project",
        "query": "Sex",
        "scope": "speech",
        "limit": 3,
        "analyze": False,
    })
    assert result["ok"] is True
    assert result["analysis_enabled"] is False
    assert result["stylometry"] == []
    assert result["entities"] == []
    assert result["entity_table"] == []
    # The FTS concept expansion is the retrieval basis and therefore the
    # highlight vocabulary, not just the raw one-word query.
    assert result["highlight_terms"]
    assert any("σεξ" in term.casefold()
               for term in result["highlight_terms"])
    active = result["active_speech"]
    assert active["entities"] == []
    assert active["query_highlights"]
    assert "<mark" in active["html"]

    hydrated = hydrate_speech({
        "user_id": "reader",
        "project_id": "project",
        "speech_id": result["active_speech_id"],
        "terms": result["highlight_terms"],
        "analyze": False,
    })
    assert hydrated["ok"] is True
    assert hydrated["active_speech"]["entities"] == []
    assert hydrated["active_speech"]["query_highlights"]
    assert "<mark" in hydrated["active_speech"]["html"]


def test_workbench_all_mode_requires_every_concept(corpus):
    from talos_src.core.parliament.workbench_service import query_and_analyze

    both = query_and_analyze({
        "user_id": "reader",
        "project_id": "project",
        "query": "Sex and Immigration",
        "scope": "speech",
        "mode": "all",
        "limit": 10,
        "analyze": False,
    })
    assert both["ok"] is True
    assert both["match_mode"] == "all"
    assert both["retrieval"]["total"] == 1
    assert both["active_speech_id"] == "s3:t3"
    assert len(both["query_breakdown"]) == 2

    # Space-separated short terms are treated as separate concepts under
    # All terms, so "Sex Immigration" means both, not either.
    spaced = query_and_analyze({
        "user_id": "reader",
        "project_id": "project",
        "query": "Sex Immigration",
        "scope": "speech",
        "mode": "all",
        "limit": 10,
        "analyze": False,
    })
    assert spaced["ok"] is True
    assert spaced["retrieval"]["total"] == 1
    assert spaced["active_speech_id"] == "s3:t3"

    either = query_and_analyze({
        "user_id": "reader",
        "project_id": "project",
        "query": "Sex and Immigration",
        "scope": "speech",
        "mode": "any",
        "limit": 10,
        "analyze": False,
    })
    assert either["ok"] is True
    assert either["match_mode"] == "any"
    assert either["retrieval"]["total"] > both["retrieval"]["total"]


def test_workbench_analyzes_only_the_selected_speech(corpus):
    from talos_src.core.parliament.workbench_service import query_and_analyze

    baseline = query_and_analyze({
        "user_id": "reader",
        "project_id": "project",
        "query": "Sex",
        "scope": "speech",
        "limit": 3,
        "analyze": False,
    })
    active_id = baseline["active_speech_id"]
    analyzed = query_and_analyze({
        "user_id": "reader",
        "project_id": "project",
        "query": "Sex",
        "scope": "speech",
        "limit": 3,
        "analyze": True,
        "active_speech_id": active_id,
        "analyze_speech_ids": [active_id],
    })
    assert analyzed["ok"] is True
    assert analyzed["analysis_enabled"] is True
    assert analyzed["analyzed_speech_ids"] == [active_id]
    assert analyzed["entities"]
    assert analyzed["stylometry"]
    assert analyzed["active_speech"]["entities"]
    others = [
        row for row in analyzed["retrieval"]["speeches"]
        if row["speech_id"] != active_id
    ]
    assert all(not row["entity_counts"] for row in others)


def test_workbench_exposes_query_breakdown_and_colored_snippet_concepts(corpus):
    from talos_src.core.parliament.workbench_service import query_and_analyze

    result = query_and_analyze({
        "user_id": "reader",
        "project_id": "project",
        "query": "violence",
        "scope": "speech",
        "limit": 3,
        "analyze": False,
    })
    assert result["ok"] is True
    breakdown = result["query_breakdown"]
    assert breakdown
    assert all(group["label"] for group in breakdown)
    assert any(group["terms"] for group in breakdown)
    row = result["retrieval"]["speeches"][0]
    assert row["snippet_concept"]
    assert row["snippets"]
    assert row["snippets"][0]["concept"] == row["snippet_concept"]
    assert any(snippet["highlights"] for snippet in row["snippets"])


def test_workbench_template_query_is_cached_and_reused(
        tmp_path, monkeypatch):
    root = tmp_path / "template-corpus"
    chunks_path = root / "exports" / "chunks.jsonl"
    chunks_path.parent.mkdir(parents=True, exist_ok=True)
    chunks_path.write_text(
        json.dumps(_chunk(
            "c1", "s1", 1,
            "Η έμφυλη ισότητα και η μεταναστευτική πολιτική στη Βουλή.",
            "Άλφα", "2024-05-01"), ensure_ascii=False) + "\n",
        encoding="utf-8")
    index = root / "search" / "catalog.sqlite"
    build_catalog(chunks_path, index, force=True)
    monkeypatch.setenv("TALOS_SEARCH_INDEX", str(index))
    monkeypatch.setenv("TALOS_CORPUS_ROOT", str(root))
    monkeypatch.setenv("TALOS_PARTY_AFFILIATIONS",
                       str(root / "search" / "party_affiliations.json"))
    cache_dir = tmp_path / "workbench-cache"
    monkeypatch.setenv("TALOS_WORKBENCH_CACHE_DIR", str(cache_dir))

    response = CLIENT.get("/api/nlp/workbench/template")
    assert response.status_code == 200
    first = response.json()
    assert first["ok"] is True
    assert first["query"] == "Gender and Immigration"
    assert first["cached"] is False
    assert first["response"]["query"] == "Gender and Immigration"
    assert first["response"]["retrieval"]["total"] == 1
    assert first["response"]["active_speech"]["speaker"]["name"] == "Άλφα"

    cache_file = cache_dir / "gender-and-immigration.json"
    assert cache_file.is_file()

    second = CLIENT.get("/api/nlp/workbench/template").json()
    assert second["ok"] is True
    assert second["cached"] is True
    assert (second["response"]["active_speech_id"]
            == first["response"]["active_speech_id"])

    live = CLIENT.post("/api/nlp/query-and-analyze", json={
        "user_id": "reader",
        "project_id": "project",
        "query": "Gender and Immigration",
        "scope": "hybrid",
        "mode": "all",
        "agent_ids": [],
        "filters": {"include_presiding": False},
        "top_k": 8,
        "limit": 50,
        "analyze": False,
    }).json()
    assert live["ok"] is True
    assert live.get("cached") is True

    # Rebuilding the catalogue changes its fingerprint and invalidates the
    # saved entry instead of serving stale search results.
    entry = json.loads(cache_file.read_text(encoding="utf-8"))
    entry["index"]["mtime_ns"] = -1
    cache_file.write_text(json.dumps(entry), encoding="utf-8")
    refreshed = CLIENT.get("/api/nlp/workbench/template").json()
    assert refreshed["ok"] is True
    assert refreshed["cached"] is False


def test_complete_record_odt_contains_record_name_and_full_speech(corpus):
    from talos_src.core.parliament.workbench_service import export_speech_odt

    exported = export_speech_odt({
        "user_id": "reader",
        "project_id": "project",
        "speech_id": "s3:t3",
    })
    assert exported["ok"] is True
    assert exported["media_type"] == (
        "application/vnd.oasis.opendocument.text")
    assert exported["filename"].endswith(".odt")
    with zipfile.ZipFile(io.BytesIO(exported["content"])) as archive:
        names = archive.namelist()
        assert names[0] == "mimetype"
        assert archive.read("mimetype").decode() == (
            "application/vnd.oasis.opendocument.text")
        content = archive.read("content.xml").decode()
        manifest = archive.read("META-INF/manifest.xml").decode()
    assert "Record: Συνεδρίαση 3" in content
    assert "σεξουαλική βία" in content
    assert "content.xml" in manifest

    response = CLIENT.post("/api/nlp/export/odt", json={
        "user_id": "reader",
        "project_id": "project",
        "speech_id": "s3:t3",
    })
    assert response.status_code == 200
    assert response.headers["content-type"].startswith(
        "application/vnd.oasis.opendocument.text")
    assert "attachment" in response.headers["content-disposition"]


def test_workbench_merge_deduplicates_qdrant_and_fts_by_speech():
    from talos_src.core.parliament.workbench_service import (
        _chunk_speech_id,
        _merge_items,
    )

    class Chunk:
        chunk_id = "grpar-20240101-86d66dd3-t0003-c01"
        metadata = {"session_id": "86d66dd3-c5bf-4595-91a4-70c114fd905c"}

    assert _chunk_speech_id(Chunk()) == (
        "86d66dd3-c5bf-4595-91a4-70c114fd905c:t3")
    merged = _merge_items([
        {
            "speech_id": "s:t3", "text": "full speech", "snippet": "fts",
            "highlights": [], "score": 0.8, "sources": ["fts"],
            "speaker": {}, "session": {}, "chamber": "",
        },
        {
            "speech_id": "s:t3", "text": "chunk text", "snippet": "qdrant",
            "highlights": [], "score": 0.9, "sources": ["qdrant"],
            "speaker": {}, "session": {}, "chamber": "",
        },
    ])
    assert len(merged) == 1
    assert merged[0]["text"] == "full speech"
    assert merged[0]["sources"] == ["fts", "qdrant"]
    assert merged[0]["score"] == 0.9


# ── Chat-Gini / Screen-2 analyst corpus search tool ─────────────────────────


def test_agent_tool_searches_corpus_by_speaker_name(corpus):
    from talos_src.core.agent.registry import TOOL_REGISTRY

    raw = TOOL_REGISTRY.dispatch(
        "search_parliament_speeches", "reader", "project", {
            "query": "Sex",
            "speaker": "Γάμμα",
            "limit": 5,
        })
    payload = json.loads(raw)
    assert payload["ok"] is True
    assert payload["speaker_filter"] == "Γάμμα"
    assert payload["count"] == 1
    row = payload["results"][0]
    assert row["speech_id"] == "s3:t3"
    assert row["speaker"]["name"] == "Γάμμα"
    assert row["session"]["date"] == "2024-01-01"
    assert row["snippet"]
    assert len(raw) <= 4_000


def test_agent_tool_accepts_a_speaker_id_filter(corpus):
    from talos_src.core.agent.registry import TOOL_REGISTRY

    payload = json.loads(TOOL_REGISTRY.dispatch(
        "search_parliament_speeches", "reader", "project", {
            "query": "Sex",
            "speaker": "spk-3",
        }))
    assert payload["ok"] is True
    assert [row["speech_id"] for row in payload["results"]] == ["s3:t3"]


def test_agent_tool_reports_no_matches_without_failing(corpus):
    from talos_src.core.agent.registry import TOOL_REGISTRY

    payload = json.loads(TOOL_REGISTRY.dispatch(
        "search_parliament_speeches", "reader", "project", {
            "query": "Sex",
            "speaker": "Κανένας",
        }))
    assert payload["ok"] is True
    assert payload["count"] == 0
    assert payload["results"] == []
    assert payload["message"]


def test_agent_tool_requires_a_query_or_agent_ids(corpus):
    from talos_src.core.agent.registry import TOOL_REGISTRY

    payload = json.loads(TOOL_REGISTRY.dispatch(
        "search_parliament_speeches", "reader", "project", {}))
    assert payload["ok"] is False
    assert "topic query" in payload["error"]


def test_agent_tool_is_exposed_to_chat_gini_specialists(corpus):
    from talos_src.core.agent.registry import TOOL_REGISTRY
    from talos_src.core.agent.subagent_registry import allowed_tool_names

    assert "search_parliament_speeches" in TOOL_REGISTRY.names()
    assert "search_parliament_speeches" in allowed_tool_names(
        "gini_chat_analyst")
    assert "search_parliament_speeches" in allowed_tool_names(
        "gini_chat_curator")
