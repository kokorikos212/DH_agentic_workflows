"""Screen-2 NER/stylometry: extraction, overlap, escaping and bundles."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import frontmatter
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402,F401 — binds the talos_src alias

from talos_src.core.parliament import nlp_analyzer  # noqa: E402
from talos_src.core.parliament.nlp_analyzer import (  # noqa: E402
    EntitySpan,
    analyse_items,
    build_entity_table,
    extract_entities,
    inspect_speech_nlp,
    render_annotated_html,
    resolve_overlaps,
)


GREEK_TEXT = (
    "Ο κ. Γιώργος Παπανδρέου μίλησε στην Ευρωπαϊκή Ένωση για τον "
    "νόμο 1234/2020 και το 45% των πολιτών. Η Αθήνα απέχει από τις "
    "Βρυξέλλες."
)
ENGLISH_TEXT = (
    "Commissioner Jane Smith told the European Parliament that Article 17 "
    "of Regulation 2024/99 protects 62% of workers in Athens and Greece."
)


def _plain_extract(text: str):
    return extract_entities(text, use_stanza=False)


def test_greek_entities_cover_all_workbench_labels():
    spans = _plain_extract(GREEK_TEXT)
    labels = {span.label for span in spans}
    assert {"PER", "ORG", "LOC", "LAW", "NUM"}.issubset(labels)
    surfaces = {(span.label, span.text) for span in spans}
    assert ("PER", "Γιώργος Παπανδρέου") in surfaces
    assert ("ORG", "Ευρωπαϊκή Ένωση") in surfaces
    assert ("LAW", "νόμο 1234/2020") in surfaces
    assert ("NUM", "45%") in surfaces


def test_english_entities_are_not_cross_labelled():
    spans = _plain_extract(ENGLISH_TEXT)
    surfaces = {(span.label, span.text) for span in spans}
    assert ("PER", "Jane Smith") in surfaces
    assert ("ORG", "European Parliament") in surfaces
    assert ("LAW", "Article 17") in surfaces
    assert ("NUM", "62%") in surfaces


def test_greek_inflected_institutions_and_parties_are_orgs():
    text = (
        "Η Ελληνικής Αστυνομίας και το Κομμουνιστικού Κόμματος Ελλάδας "
        "και η Νέας Δημοκρατίας και η Ευρωπαϊκής Ένωσης. "
        "Το Υπουργείο Προστασίας του Πολίτη ανακοίνωσε μέτρα και η "
        "ΕΛ.ΑΣ. απάντησε."
    )
    spans = _plain_extract(text)
    by_surface = {span.text: span for span in spans}
    for surface in (
        "Ελληνικής Αστυνομίας",
        "Κομμουνιστικού Κόμματος Ελλάδας",
        "Νέας Δημοκρατίας",
        "Ευρωπαϊκής Ένωσης",
        "Υπουργείο Προστασίας του Πολίτη",
        "ΕΛ.ΑΣ.",
    ):
        assert surface in by_surface, surface
        assert by_surface[surface].label == "ORG"
        assert by_surface[surface].confidence == 0.9
    for span in spans:
        assert text[span.start:span.end] == span.text
        if span.text != "ΕΛ.ΑΣ.":
            assert not span.text.endswith((" ", "-", "–", ",", ".", ";", ":"))
    # The acronym keeps its final period; ordinary sentence punctuation does
    # not become part of a span.
    assert by_surface["ΕΛ.ΑΣ."].text == "ΕΛ.ΑΣ."


def test_stem_classifier_splits_a_place_prefix_from_a_party():
    text = (
        "Η Θεσσαλονίκης του Κομμουνιστικού Κόμματος Ελλάδας και το "
        "Υπουργείου Υγείας."
    )
    spans = _plain_extract(text)
    surfaces = {(span.label, span.text) for span in spans}
    assert ("LOC", "Θεσσαλονίκης") in surfaces
    assert ("ORG", "Κομμουνιστικού Κόμματος Ελλάδας") in surfaces
    assert ("ORG", "Υπουργείου Υγείας") in surfaces


def test_candidate_offsets_are_clean_for_trailing_punctuation():
    text = "Η Κλιματικής Αλλαγής- συζητήθηκε. Το Υπουργείο Προστασίας "
    spans = _plain_extract(text)
    assert all(text[span.start:span.end] == span.text for span in spans)
    assert not any(span.text.endswith("-") for span in spans)
    assert not any(span.text.endswith(" ") for span in spans)


def test_overlap_resolution_prefers_a_longer_specific_span():
    spans = [
        EntitySpan(speech_id="", label="PER", text="Γιώργος",
                   start=0, end=7),
        EntitySpan(speech_id="", label="PER", text="Γιώργος Παπανδρέου",
                   start=0, end=19),
        EntitySpan(speech_id="", label="ORG", text="Παπανδρέου",
                   start=8, end=19),
    ]
    kept = resolve_overlaps(spans)
    assert [(span.label, span.text) for span in kept] == [
        ("PER", "Γιώργος Παπανδρέου")]


def test_overlap_resolution_is_deterministic_and_non_overlapping():
    spans = [
        EntitySpan(speech_id="", label="NUM", text="2020", start=14, end=18),
        EntitySpan(speech_id="", label="LAW", text="νόμος 2020",
                   start=8, end=18),
        EntitySpan(speech_id="", label="ORG", text="Ευρωπαϊκή Ένωση",
                   start=40, end=55),
    ]
    first = resolve_overlaps(spans)
    second = resolve_overlaps(list(reversed(spans)))
    assert [span.text for span in first] == [span.text for span in second]
    for left, right in zip(first, first[1:]):
        assert left.end <= right.start


def test_annotated_html_escapes_speech_text():
    text = '<script>alert("x")</script> Ο Γιώργος Παπανδρέου μίλησε.'
    spans = _plain_extract(text)
    markup = render_annotated_html(text, spans)
    assert "<script>" not in markup
    assert "&lt;script&gt;" in markup
    assert '<mark class="nlp-entity nlp-entity-PER"' in markup
    assert "Γιώργος Παπανδρέου" in markup


def test_schema_accepts_the_entity_alias():
    from talos_src.core.parliament.nlp_analyzer import EntityTableRow

    row = EntityTableRow(entity="European Parliament", label="ORG", count=2)
    assert row.text == "European Parliament"
    assert row.entity == "European Parliament"


def test_entity_table_aggregates_counts_and_speakers():
    spans = [
        EntitySpan(speech_id="s1", label="ORG", text="European Parliament",
                   start=0, end=4),
        EntitySpan(speech_id="s2", label="ORG", text="European Parliament",
                   start=0, end=4),
        EntitySpan(speech_id="s2", label="PER", text="Jane Smith",
                   start=5, end=9),
    ]
    rows = build_entity_table(
        spans, speakers_by_speech={"s1": "A", "s2": "B"})
    assert rows[0].text == "European Parliament"
    assert rows[0].count == 2
    assert rows[0].speech_ids == ["s1", "s2"]
    assert rows[0].speakers == ["A", "B"]
    assert rows[1].label == "PER"


def test_analyse_items_builds_a_serialisable_bundle():
    bundle = analyse_items(
        [{
            "speech_id": "speech-1",
            "speaker_id": "speaker-x",
            "speaker_name": "Jane Smith",
            "session_date": "2025-02-03",
            "session_title": "Border security",
            "text": ENGLISH_TEXT,
        }],
        scope="speech",
        use_stanza=False,
    )
    assert bundle.ok is True
    assert bundle.speech_count == 1
    assert bundle.speech_ids == ["speech-1"]
    assert bundle.entity_table
    assert bundle.stylometry
    # No persona card exists for this fixture: the absence of a baseline is
    # explicit, never a zero delta.
    cell = bundle.stylometry[0].values[0]
    assert cell.baseline is None
    assert cell.delta is None
    assert cell.baseline_scope == "none"
    payload = json.loads(bundle.model_dump_json())
    annotated = payload["annotated_speeches"][0]["html"]
    assert "Commissioner" in annotated
    assert "nlp-entity-PER" in annotated


def test_stylometry_uses_the_persona_baseline(tmp_path, monkeypatch):
    monkeypatch.setattr(nlp_analyzer, "_repo_root", lambda: tmp_path)
    note = tmp_path / "data" / "users" / "analyst" / "agents" \
        / "jane_smith_agent" / "agent.md"
    note.parent.mkdir(parents=True)
    note.write_text(frontmatter.dumps(frontmatter.Post(
        "Persona body.",
        agent_id="jane_smith_agent",
        display_name="Jane Smith",
        mining_provenance={
            "metrics": {
                "mean_sentence_words": 30.0,
                "question_rate": 0.5,
                "citation_density": 99.0,
            },
        },
    )) + "\n", encoding="utf-8")

    bundle = analyse_items(
        [{
            "speech_id": "speech-1",
            "speaker_id": "speaker-x",
            "speaker_name": "Jane Smith",
            "text": ENGLISH_TEXT,
            "agent_id": "jane_smith_agent",
        }],
        scope="speech",
        agent_ids=["jane_smith_agent"],
        use_stanza=False,
    )
    metric = next(row for row in bundle.stylometry
                  if row.metric == "mean_sentence_words")
    cell = metric.values[0]
    assert cell.speaker_id == "jane_smith_agent"
    assert cell.display_name == "Jane Smith"
    assert cell.baseline == 30.0
    assert cell.delta == pytest.approx(cell.value - 30.0)
    assert cell.baseline_scope == "persona"


class _FakeCatalog:
    def __init__(self, speeches):
        self.speeches = speeches

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def full_speech(self, speech_id):
        return self.speeches.get(speech_id)


def test_inspect_speech_nlp_loads_full_speech_rows():
    catalog = _FakeCatalog({
        "speech-1": {
            "full_text": GREEK_TEXT,
            "chunks": [{
                "speaker_id": "grpar-1",
                "speaker_name": "Γιώργος Παπανδρέου",
                "session_date": "2024-03-04",
                "session_title": "Συζήτηση",
            }],
        },
    })
    bundle = inspect_speech_nlp(
        ["speech-1"], catalog=catalog, use_stanza=False)
    assert bundle.ok is True
    assert bundle.speech_count == 1
    assert bundle.annotated_speeches[0].session_date == "2024-03-04"
    assert any(row.label == "LAW" for row in bundle.entity_table)


def test_inspect_speech_nlp_reports_missing_speech():
    bundle = inspect_speech_nlp(
        ["missing"], catalog=_FakeCatalog({}), use_stanza=False)
    assert bundle.ok is False
    assert "No speech could be loaded" in (bundle.error or "")


def test_mcp_and_registry_expose_the_three_tools():
    from talos_src.core.agent.registry import TOOL_REGISTRY

    names = TOOL_REGISTRY.names()
    assert {"inspect_speech_nlp", "analyze_query_slice_nlp",
            "compare_speakers_nlp"}.issubset(names)


def test_subagent_registry_allows_only_analyst_tools():
    from talos_src.core.agent.registry import TOOL_REGISTRY
    from talos_src.core.agent.subagent_registry import (
        allowed_tool_names,
        catalogue,
        filter_definitions,
        resolve_subagent,
    )

    analyst = resolve_subagent("gini_chat_analyst")
    assert analyst is not None
    allowed = allowed_tool_names("gini_chat_analyst")
    assert {"inspect_speech_nlp", "analyze_query_slice_nlp",
            "compare_speakers_nlp"}.issubset(allowed)
    assert "ingest_europarl_speaker" not in allowed
    assert "project_write" not in allowed
    filtered = filter_definitions(
        TOOL_REGISTRY.get_definitions(), "gini_chat_analyst")
    names = {item["function"]["name"] for item in filtered}
    assert names == set(allowed)
    assert {item["agent_id"] for item in catalogue()} == {
        "gini_chat_analyst",
        "gini_chat_curator",
        "gini_chat_experimenter",
    }


def test_nlp_rest_endpoint_returns_the_bundle(monkeypatch):
    from fastapi.testclient import TestClient
    import talos_src.routers.search as search_router

    def fake_inspect(speech_ids, **kwargs):
        assert speech_ids == ["speech-1"]
        return nlp_analyzer.NlpAnalysisBundle(
            ok=True,
            scope="speech",
            speech_count=1,
            speech_ids=["speech-1"],
            generated_at=nlp_analyzer._now(),
        )

    monkeypatch.setattr(search_router, "inspect_speech_nlp", fake_inspect)
    with TestClient(app.app) as client:
        response = client.post("/api/search/nlp/inspect", json={
            "user_id": "tester",
            "project_id": "project",
            "speech_ids": ["speech-1"],
        })
    assert response.status_code == 200
    payload = response.json()
    assert payload["ok"] is True
    assert payload["speech_ids"] == ["speech-1"]
    assert payload["entity_table"] == []


def test_the_unknown_subagent_is_rejected_by_the_agent_stream():
    from fastapi.testclient import TestClient

    with TestClient(app.app) as client:
        response = client.post("/api/agent/stream", json={
            "message": "hello",
            "user_id": "tester",
            "project_id": "project",
            "subagent": "not_a_real_specialist",
        })
    assert response.status_code == 200
    lines = [json.loads(line) for line in response.text.splitlines()
             if line.strip()]
    final = next(line for line in lines if line.get("type") == "final")
    assert final["ok"] is False
    assert "Unknown sub-agent" in final["error"]


def test_greek_slice_adds_greek_stanza_style_rows(monkeypatch):
    monkeypatch.setenv("TALOS_STANZA_ENABLED", "0")
    bundle = analyse_items(
        [{
            "speech_id": "speech-el",
            "speaker_id": "speaker-el",
            "speaker_name": "Δοκιμαστικός Ομιλητής",
            "text": GREEK_TEXT * 2,
        }],
        scope="speech",
        use_stanza=False,
    )
    rows = {row.metric: row for row in bundle.stylometry}
    assert "lemma_ttr" in rows
    assert "lemma_mtld" in rows
    assert rows["lemma_ttr"].engine == "regex-el"
    assert rows["lemma_ttr"].values[0].value > 0


def test_greek_style_metrics_regex_fallback_reports_observed_features():
    from talos_src.core.parliament.personas import mining

    metrics = mining.compute_greek_style_metrics(
        GREEK_TEXT * 2, use_stanza=False)
    assert metrics.engine == "regex-el"
    assert metrics.word_count > 10
    assert metrics.lemma_ttr > 0
    assert metrics.mean_dependency_depth is None
