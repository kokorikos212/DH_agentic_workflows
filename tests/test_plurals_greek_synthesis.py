"""Regression checks for Greek graph synthesis reliability and fidelity."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

from rdflib import Graph, Literal, URIRef

_ROOT = Path(__file__).resolve().parents[1]


def _bootstrap_talos():
    if "talos_src" not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            "talos_src", _ROOT / "src" / "__init__.py",
            submodule_search_locations=[str(_ROOT / "src")])
        module = importlib.util.module_from_spec(spec)
        sys.modules["talos_src"] = module
        spec.loader.exec_module(module)


_bootstrap_talos()

from talos_src.core.discourse_graph import plurals_graph as pg  # noqa: E402
from talos_src.core.discourse_graph.ontology import (  # noqa: E402
    EX,
    IBIS,
    NIF,
    RDF,
    RDFS,
    SCHEMA,
)
from talos_src.core.plurals_runtime import BaseBackend, CompletionResult  # noqa: E402

GREEK_TEXT = (
    "Η κυβέρνηση προωθεί τη μεταρρύθμιση του εκπαιδευτικού συστήματος. "
    "Το Άρθρο 14 του Εθνικού Χάρτη Παιδείας απαιτεί δημόσια λογοδοσία για "
    "κάθε σχολική μονάδα. "
    "Θα διατεθούν 500 εκατομμύρια ευρώ για σύγχρονες αίθουσες και "
    "επιμόρφωση εκπαιδευτικών."
)
GREEK_METADATA = {"speaker_id": "speaker_greek",
                  "display_name": "Γιώργος Παπαδόπουλος"}
GREEK_BRIEF = {
    "genre": "statement",
    "root_issue": {
        "id": "Issue_Paideia",
        "label": "Μεταρρύθμιση Εκπαιδευτικού Συστήματος",
        "question_text": "Πώς θα μεταρρυθμιστεί το εκπαιδευτικό σύστημα;",
    },
    "actors": [{"id": "Person_Speaker",
                "label": "Γιώργος Παπαδόπουλος"}],
    "addressees": [],
    "concepts": [
        {"id": "Concept_Logodosia", "label": "Δημόσια Λογοδοσία"},
        {"id": "Concept_Sxolikes", "label": "Σχολικές Μονάδες"},
        {"id": "Concept_Epimorfisi", "label": "Επιμόρφωση Εκπαιδευτικών"},
    ],
}
GREEK_CLAIMS = [
    {
        "turn": 1,
        "actor_id": "Person_Speaker",
        "position_id": "Pos_Logodosia",
        "label": "Δημόσια λογοδοσία σχολικών μονάδων",
        "claim_text": "Η κυβέρνηση προωθεί τη μεταρρύθμιση του εκπαιδευτικού συστήματος.",
        "justification_weight": 0.8,
        "concept_ids": ["Concept_Logodosia", "Concept_Sxolikes"],
        "evidence": [{
            "id": "Evidence_Article14",
            "label": "Άρθρο 14 Εθνικού Χάρτη",
            "anchor_text": (
                "Το Άρθρο 14 του Εθνικού Χάρτη Παιδείας απαιτεί δημόσια "
                "λογοδοσία για κάθε σχολική μονάδα."),
            "comment": "Άρθρο 14 του Εθνικού Χάρτη Παιδείας",
        }],
        "policy_instruments": [{
            "id": "Instrument_Sxolikes",
            "label": "Πρόγραμμα Σχολικών Υποδομών",
            "mechanism_text": "σύγχρονες αίθουσες",
        }],
        "target_values": [],
        "funding_sources": [],
    },
    {
        "turn": 1,
        "actor_id": "Person_Speaker",
        "position_id": "Pos_Xrimatodotisi",
        "label": "Χρηματοδότηση σχολικών υποδομών",
        "claim_text": (
            "Θα διατεθούν 500 εκατομμύρια ευρώ για σύγχρονες αίθουσες και "
            "επιμόρφωση εκπαιδευτικών."),
        "justification_weight": 0.75,
        "concept_ids": ["Concept_Sxolikes", "Concept_Epimorfisi"],
        "evidence": [],
        "policy_instruments": [{
            "id": "Instrument_Sxolikes",
            "label": "Πρόγραμμα Σχολικών Υποδομών",
            "mechanism_text": "σύγχρονες αίθουσες",
        }],
        "target_values": ["500 εκατομμύρια ευρώ"],
        "funding_sources": [],
    },
]
GREEK_DELIBERATION = (
    "Turn 1:\nΑλέξης: Η κυβέρνηση πρέπει να χρηματοδοτήσει τα σχολεία. "
    "Το Άρθρο 14 απαιτεί διαφάνεια.\n\n"
    "Turn 2:\nΜαρία: Διαφωνώ με το σχέδιο· προτείνω στοχευμένη στήριξη "
    "στους μαθητές."
)
GREEK_DELIBERATION_BRIEF = {
    "genre": "deliberation",
    "root_issue": {
        "id": "Issue_Sxoleia",
        "label": "Χρηματοδότηση Σχολικών Μονάδων",
        "question_text": "Πώς πρέπει να χρηματοδοτηθούν τα σχολεία;",
    },
    "actors": [
        {"id": "Person_Alexis", "label": "Αλέξης"},
        {"id": "Person_Maria", "label": "Μαρία"},
    ],
    "addressees": [],
    "concepts": [
        {"id": "Concept_Xrimatodotisi", "label": "Χρηματοδότηση"},
        {"id": "Concept_Diafaneia", "label": "Διαφάνεια"},
    ],
}
GREEK_DELIBERATION_CLAIMS = {
    1: {
        "turn": 1,
        "actor_id": "Person_Alexis",
        "position_id": "Pos_Alexis",
        "label": "Χρηματοδότηση σχολικών μονάδων",
        "claim_text": "Η κυβέρνηση πρέπει να χρηματοδοτήσει τα σχολεία.",
        "justification_weight": 0.8,
        "concept_ids": ["Concept_Xrimatodotisi", "Concept_Diafaneia"],
        "evidence": [],
        "policy_instruments": [],
        "target_values": [],
        "funding_sources": [],
    },
    2: {
        "turn": 2,
        "actor_id": "Person_Maria",
        "position_id": "Pos_Maria",
        "label": "Στοχευμένη στήριξη μαθητών",
        "claim_text": "Διαφωνώ με το σχέδιο· προτείνω στοχευμένη στήριξη στους μαθητές.",
        "justification_weight": 0.85,
        "concept_ids": ["Concept_Xrimatodotisi"],
        "evidence": [],
        "policy_instruments": [],
        "target_values": [],
        "funding_sources": [],
    },
}


class GreekBackend(BaseBackend):
    def __init__(self):
        self.model = "qwen-greek-test"
        self.calls: list[dict] = []

    def complete(self, *, model=None, messages=None, **params):
        system = "\n".join(
            m["content"] for m in messages if m["role"] == "system")
        user = "\n".join(
            m["content"] for m in messages if m["role"] == "user")
        role = next(
            (name for name in ("issue_architect", "claim_extractor",
                               "relation_mapper")
             if f"<!-- role: {name} -->" in system), None)
        self.calls.append({"role": role, "params": dict(params),
                           "user": user})
        if role == "issue_architect":
            return CompletionResult(
                content=json.dumps(GREEK_BRIEF, ensure_ascii=False),
                finish_reason="stop")
        if role == "claim_extractor":
            # Some models answer with a bare JSON array of claims rather
            # than the {"claims": [...]} wrapper requested by the prompt.
            return CompletionResult(
                content=json.dumps(GREEK_CLAIMS, ensure_ascii=False),
                finish_reason="stop")
        return CompletionResult(content="[]", finish_reason="stop")


def test_greek_statement_uses_penalty_and_greek_fidelity(monkeypatch):
    events: list[tuple[str, dict]] = []

    def capture(event, data=None, *, level="info"):
        events.append((event, dict(data or {})))

    monkeypatch.setattr(pg, "log_pipeline", capture)
    backend = GreekBackend()
    result = pg.create_graph_from_text(
        GREEK_TEXT, model="qwen-greek-test", backend=backend,
        metadata=GREEK_METADATA, seed=20261217)

    assert result.issue_brief.root_issue.label == (
        "Μεταρρύθμιση Εκπαιδευτικού Συστήματος")
    assert all(
        call["params"].get("repetition_penalty") == pg.GREEK_REPETITION_PENALTY
        for call in backend.calls)
    claim_call = next(call for call in backend.calls
                      if call["role"] == "claim_extractor")
    assert claim_call["params"]["max_tokens"] >= 4096

    graph = Graph()
    graph.parse(data=result.ttl, format="turtle")
    assert result.claims.claims[0].claim_text in GREEK_TEXT
    assert (EX.Pos_Xrimatodotisi, RDF.type, IBIS.Position) in graph
    assert (EX.Pos_Logodosia, SCHEMA.mentions, EX.Instrument_Sxolikes) in graph
    assert (EX.Pos_Xrimatodotisi, SCHEMA.mentions,
            EX.Instrument_Sxolikes) in graph
    # Shared instrument id merges into one Greek-labelled node.
    instrument_labels = list(graph.objects(EX.Instrument_Sxolikes, RDFS.label))
    assert len(instrument_labels) == 1
    assert isinstance(instrument_labels[0], Literal)
    assert str(instrument_labels[0]) == "Πρόγραμμα Σχολικών Υποδομών"
    anchor = next(graph.objects(EX.Evidence_Article14, NIF.anchorOf))
    assert "Άρθρο 14" in str(anchor)
    assert result.report["annotation_audit"]["connectivity"]["passed"]
    assert any(event == "plurals_graph_prepared"
               and data.get("language") == "el" for event, data in events)
    request_event = next(data for event, data in events
                         if event == "plurals_graph_request")
    assert request_event["language"] == "el"
    assert request_event["max_single_pass_chars"] == (
        pg._single_pass_char_limit(GREEK_TEXT))
    assert request_event["chunk_max_chars"] == (
        pg._chunk_char_limit(GREEK_TEXT))


class GreekContinuationBackend(BaseBackend):
    def __init__(self):
        self.model = "qwen-greek-test"
        self.claim_calls = 0

    def complete(self, *, model=None, messages=None, **params):
        system = "\n".join(
            m["content"] for m in messages if m["role"] == "system")
        user = "\n".join(
            m["content"] for m in messages if m["role"] == "user")
        role = next(
            (name for name in ("issue_architect", "claim_extractor",
                               "relation_mapper")
             if f"<!-- role: {name} -->" in system), None)
        if role == "issue_architect":
            return CompletionResult(
                content=json.dumps(GREEK_DELIBERATION_BRIEF,
                                   ensure_ascii=False),
                finish_reason="stop")
        if role == "relation_mapper":
            return CompletionResult(content='{"relations": []}',
                                    finish_reason="stop")
        self.claim_calls += 1
        if "CONTINUATION/EXTENSION PASS" in user:
            return CompletionResult(
                content=json.dumps([GREEK_DELIBERATION_CLAIMS[2]],
                                   ensure_ascii=False),
                finish_reason="stop")
        # A truncated JSON array containing only Turn 1's complete object.
        truncated = json.dumps([GREEK_DELIBERATION_CLAIMS[1]],
                               ensure_ascii=False)[:-1] + ', {"turn": 2'
        return CompletionResult(content=truncated, finish_reason="length")


def test_truncated_greek_array_recovers_and_continues(monkeypatch):
    events: list[tuple[str, dict]] = []

    def capture(event, data=None, *, level="info"):
        events.append((event, dict(data or {})))

    monkeypatch.setattr(pg, "log_pipeline", capture)
    backend = GreekContinuationBackend()
    result = pg.create_graph_from_text(
        GREEK_DELIBERATION, model="qwen-greek-test", backend=backend,
        seed=20261217)
    assert backend.claim_calls >= 2
    assert {claim.turn for claim in result.claims.claims} == {1, 2}
    graph = Graph()
    graph.parse(data=result.ttl, format="turtle")
    assert (EX.Turn_2, IBIS.asserts, EX.Pos_Maria) in graph
    assert any(event == "plurals_graph_extension_start"
               for event, _data in events)
    assert result.report["turn_audit"]["act_coverage"] == 1.0


def test_greek_chunk_limits_are_tighter_than_english():
    greek = "Η ελληνική πολιτική ομιλία έχει πολλές λέξεις. " * 200
    english = "A policy speech has many words. " * 200
    assert pg._single_pass_char_limit(greek) <= pg.GREEK_MAX_SINGLE_PASS_CHARS
    assert pg._chunk_char_limit(greek) <= pg.GREEK_CHUNK_MAX_CHARS
    assert pg._single_pass_char_limit(english) == pg.MAX_SINGLE_PASS_CHARS
    assert pg._chunk_char_limit(english) == pg.CHUNK_MAX_CHARS
    from talos_src.core.discourse_graph.triage import SpeakingTurn
    turns = [
        SpeakingTurn(1, "Ομιλητής", "Η πρώτη παράγραφος. " * 200),
        SpeakingTurn(2, "Ομιλητής", "Η δεύτερη παράγραφος. " * 200),
    ]
    batch = pg._extension_batch(turns, [1, 2])
    assert [turn.number for turn in batch] == [1]


WORKBENCH_METADATA = {
    "speech_id": "speech-gr-workbench",
    "speaker_id": "speaker_greek",
    "display_name": "Γιώργος Παπαδόπουλος",
    "speaker_role": "Βουλευτής",
    "speaker_party": "Κόμμα",
    "session_title": "Ολομέλεια",
    "session_date": "2026-12-17",
    "chamber": "Βουλή",
    "source_url": "https://example.org/speech-gr-workbench",
}


def test_greek_statement_through_screen_integration_with_workbench_metadata(monkeypatch):
    from talos_src.core.discourse_graph import plurals_integration as pi

    monkeypatch.setattr(pi, "build_embedded_graph_html", lambda ttl: "<html/>")
    backend = GreekBackend()
    result = pi.build_screen_graph(
        GREEK_TEXT, "greek-screen-user", "greek-screen-project",
        genre="statement", engine="plurals", backend=backend,
        backend_info={"model": "qwen-greek-test", "profile": "scripted"},
        metadata=WORKBENCH_METADATA, audit_id="pg_greekscreen01")

    assert result.engine == "plurals"
    assert result.html == "<html/>"
    assert result.engine_info["annotation_audit"]["ok"] is True
    issue_call = next(call for call in backend.calls
                      if call["role"] == "issue_architect")
    assert "speech-gr-workbench" in issue_call["user"]
    assert "Γιώργος Παπαδόπουλος" in issue_call["user"]
    assert all(
        call["params"].get("repetition_penalty") == pg.GREEK_REPETITION_PENALTY
        for call in backend.calls)

    graph = Graph()
    graph.parse(data=result.ttl, format="turtle")
    speaker = next(graph.subjects(RDFS.label,
                                  Literal("Γιώργος Παπαδόπουλος")))
    assert (speaker, RDF.type, SCHEMA.Person) in graph
    assert (EX.Turn_1, SCHEMA.speaker, speaker) in graph
    assert not list(graph.subjects(RDFS.label, Literal("Unidentified Speaker")))


def test_screen_integration_explicit_legacy_forwards_metadata_and_greek_prompt(
        monkeypatch):
    from talos_src.core.discourse_graph import plurals_integration as pi

    seen: dict = {}

    def fake_legacy(text, user_id, project_id, **kwargs):
        seen.update(kwargs)
        return "legacy-ttl", "<html/>", "legacy-note"

    monkeypatch.setattr(pi, "build_discourse_graph", fake_legacy)
    result = pi.build_screen_graph(
        GREEK_TEXT, "greek-screen-user", "greek-screen-project",
        genre="statement", engine="legacy",
        metadata=WORKBENCH_METADATA)
    assert result.engine == "legacy"
    assert seen["metadata"] == WORKBENCH_METADATA

    from talos_src.core.discourse_graph import builder as legacy
    captured: dict = {}

    def fake_extract(user_prompt, system_prompt, user_id, project_id,
                     max_iterations=12):
        captured.update(user_prompt=user_prompt, system_prompt=system_prompt)
        return "", "test extraction"

    monkeypatch.setattr(legacy, "_extract_ttl", fake_extract)
    monkeypatch.setattr(legacy, "build_embedded_graph_html", lambda ttl: "<html/>")
    legacy.build_discourse_graph(
        GREEK_TEXT, "greek-screen-user", "greek-screen-project",
        genre="statement", metadata=WORKBENCH_METADATA)
    assert "Greek" in captured["user_prompt"]
    assert "Γιώργος Παπαδόπουλος" in captured["user_prompt"]
    assert "Unidentified Speaker" in captured["user_prompt"]
    assert captured["system_prompt"] == legacy.system_prompt_for(
        legacy.DiscourseGenre.SINGLE_POSITION_STATEMENT)


def test_synthesize_graph_endpoint_passes_greek_workbench_metadata(
        monkeypatch, wait_for_synthesis):
    from fastapi.testclient import TestClient
    import app as studio
    from talos_src.core.access import current_user
    from talos_src.core.discourse_graph import plurals_integration as pi

    backend = GreekBackend()
    monkeypatch.setattr(
        pi, "resolve_plurals_backend",
        lambda **kwargs: (backend, {
            "profile": "scripted", "provider": "test",
            "model": "qwen-greek-test"}))
    monkeypatch.setattr(
        pi, "build_embedded_graph_html", lambda ttl: "<html/>")
    studio.app.dependency_overrides[current_user] = (
        lambda: "greek-endpoint-user")
    try:
        client = TestClient(studio.app)
        response = client.post("/api/synthesize_graph", json={
            "text": GREEK_TEXT,
            "project_id": "greek-endpoint-project",
            "engine": "plurals",
            "metadata": WORKBENCH_METADATA,
        })
        assert response.status_code == 202
        job_id = response.json()["job_id"]
        body = wait_for_synthesis(client, job_id)
    finally:
        studio.app.dependency_overrides.pop(current_user, None)
    assert body["ok"] is True
    assert body["engine"] == "plurals"
    assert body["genre"] == "statement"
    graph = Graph()
    graph.parse(data=body["ttl"], format="turtle")
    assert list(graph.subjects(RDFS.label, Literal("Γιώργος Παπαδόπουλος")))
