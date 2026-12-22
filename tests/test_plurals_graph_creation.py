"""Offline proof that Plurals agents can build the Screen 3 discourse graph.

The test uses the real Screen 3 default corpus (case_1), real instruction
artifacts, real Plurals role-specialist agents, and the deterministic RDF
writer + invariant verifier.  Only the model completions are scripted.
"""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest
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
from talos_src.core.discourse_graph import plurals_integration as pi  # noqa: E402
from talos_src.core.discourse_graph.builder import CANONICAL_BUDGET_TTL  # noqa: E402
from talos_src.core.discourse_graph.invariants import verify_invariants  # noqa: E402
from talos_src.core.discourse_graph.ontology import (  # noqa: E402
    AIF,
    EX,
    IBIS,
    NIF,
    PREFIXES,
    PROV,
    RDF,
    RDFS,
    SCHEMA,
    SKOS,
    XSD,
)
from talos_src.core.plurals_runtime import BaseBackend, CompletionResult  # noqa: E402


def screen3_default_text() -> str:
    """Read case_1's corpusText from the Screen 3 source of truth."""

    source = (_ROOT / "frontend" / "src" / "App.tsx").read_text(encoding="utf-8")
    match = re.search(
        r"id:\s*'case_1',[\s\S]*?corpusText:\s*`([\s\S]*?)`,\s*\n\s*nodes:",
        source)
    assert match is not None, "could not locate case_1 corpusText in App.tsx"
    return match.group(1).strip()


ISSUE_BRIEF = {
    "genre": "deliberation",
    "root_issue": {
        "id": "Issue_Budget",
        "label": "Surplus Budget Allocation",
        "question_text": (
            "Should the university allocate the surplus budget to computing "
            "lab equipment or student housing subsidies?"),
    },
    "actors": [
        {"id": "Person_Alex", "label": "Representative Alex"},
        {"id": "Person_Maria", "label": "Representative Maria"},
        {"id": "Person_Chen", "label": "Representative Chen"},
    ],
    "concepts": [
        {"id": "Concept_ResearchRankings", "label": "Global Research Rankings"},
        {"id": "Concept_StudentWelfare", "label": "Student Basic Welfare"},
    ],
}

CLAIM_BUNDLE = {
    "claims": [
        {
            "turn": 2,
            "actor_id": "Person_Alex",
            "position_id": "Pos_LabFunding",
            "label": "Allocate surplus to computing labs",
            "claim_text": (
                "We must prioritize lab equipment. Modernizing our computing "
                "labs directly impacts academic output and global university "
                "research rankings."),
            "justification_weight": 0.82,
            "concept_ids": ["Concept_ResearchRankings"],
        },
        {
            "turn": 3,
            "actor_id": "Person_Maria",
            "position_id": "Pos_HousingSubsidies",
            "label": "Prioritize student housing subsidies",
            "claim_text": (
                "I disagree strongly. Computing labs are already functional, "
                "but over 40% of our student body faces acute housing "
                "insecurity. Housing subsidies must take top priority."),
            "justification_weight": 0.95,
            "concept_ids": ["Concept_StudentWelfare"],
        },
        {
            "turn": 4,
            "actor_id": "Person_Chen",
            "position_id": "Pos_RetentionImpact",
            "label": "Housing stabilizes student retention",
            "claim_text": (
                "While research is critical, emergency housing grants provide "
                "immediate human welfare and student retention."),
            "justification_weight": 0.88,
            "concept_ids": ["Concept_StudentWelfare"],
        },
    ]
}

RELATION_PLAN = {
    "relations": [
        {
            "source": "Pos_HousingSubsidies",
            "target": "Pos_LabFunding",
            "predicate": "ibis:rebuts",
            "evidence_text": "I disagree strongly.",
        },
        {
            "source": "Pos_RetentionImpact",
            "target": "Pos_HousingSubsidies",
            "predicate": "aif:supports",
            "evidence_text": "emergency housing grants provide immediate human welfare",
        },
    ]
}

_ROLE_RESPONSES = {
    "issue_architect": ISSUE_BRIEF,
    "claim_extractor": CLAIM_BUNDLE,
    "relation_mapper": RELATION_PLAN,
}


class ScriptedBackend(BaseBackend):
    """Role-routed deterministic completions for the three Plurals agents."""

    def __init__(self, fail_once: set[str] | None = None):
        self.model = "scripted-graph-model"
        self.calls: list[str] = []
        self.fail_once = set(fail_once or ())
        self._failed: set[str] = set()

    def complete(self, *, model=None, messages=None, **params):
        system = "\n".join(
            message["content"] for message in messages
            if message["role"] == "system")
        role = next(
            (candidate for candidate in _ROLE_RESPONSES
             if f"<!-- role: {candidate} -->" in system),
            None)
        if role is None:
            raise pg.GraphCreationError("unrecognized agent role in system prompt")
        self.calls.append(role)
        if role in self.fail_once and role not in self._failed:
            self._failed.add(role)
            return CompletionResult(content="{not valid json")
        return CompletionResult(
            content=json.dumps(_ROLE_RESPONSES[role], ensure_ascii=False),
            finish_reason="stop",
            usage={"prompt_tokens": 1, "completion_tokens": 1},
        )


def test_instruction_artifacts_are_complete_and_encode_the_ontology():
    manifest = pg.load_instruction_manifest()
    assert manifest["shared_contract"] == "ontology.md"
    assert set(manifest["roles"]) == {
        "issue_architect", "claim_extractor", "relation_mapper"}

    artifacts = pg.list_instruction_artifacts()
    assert [artifact.role for artifact in artifacts] == [
        "issue_architect", "claim_extractor", "relation_mapper"]
    for artifact in artifacts:
        assert artifact.file.exists()
        assert artifact.sha256
        for namespace in PREFIXES.values():
            assert str(namespace) in artifact.prompt
        assert "Invariant" in artifact.prompt or "invariants" in artifact.prompt
        assert "<!-- role:" in artifact.prompt


def test_role_specialist_personas_and_instruction_prompts_build_the_agents():
    roles = pg.build_role_agents(model="persona-test-model", seed=1234)
    assert set(roles) == {"issue_architect", "claim_extractor", "relation_mapper"}
    personas = []
    for role, entry in roles.items():
        assert entry.persona
        assert entry.persona == entry.artifact.persona
        assert "Your age is" not in entry.persona
        assert "random" not in entry.persona.lower()
        assert "ANES" not in entry.persona
        assert entry.persona in entry.agent.system_instructions
        assert entry.artifact.prompt in entry.agent.system_instructions
        assert "${persona}" not in entry.agent.system_instructions
        personas.append(entry.persona)
    assert len(set(personas)) == 3
    assert "ontolog" in roles["issue_architect"].persona.lower()
    assert "evidence" in roles["claim_extractor"].persona.lower()
    assert "argumentation" in roles["relation_mapper"].persona.lower()

    # The specialist personas are fixed by the manifest, not sampled.
    again = pg.build_role_agents(model="persona-test-model", seed=9999)
    assert {role: entry.persona for role, entry in again.items()} == {
        role: entry.persona for role, entry in roles.items()}


def test_creates_valid_graph_from_screen3_default_text():
    text = screen3_default_text()
    assert "Moderator: Should the university allocate the surplus budget" in text
    assert "Representative Alex:" in text
    assert "Representative Chen:" in text

    backend = ScriptedBackend()
    result = pg.create_graph_from_text(
        text, model="scripted-graph-model", backend=backend, seed=20261217)

    assert backend.calls == [
        "issue_architect", "claim_extractor", "relation_mapper"]
    assert [agent.role for agent in result.agents] == backend.calls
    assert all(agent.persona for agent in result.agents)

    assert result.report["ok"] is True, result.report
    assert result.report["failed"] == []
    assert result.report["turn_audit"]["missing_turns"] == []
    assert result.report["turn_audit"]["act_coverage"] == pytest.approx(1.0)
    assert result.report["turn_audit"]["phatic_turns"] == [1]

    graph = Graph()
    graph.parse(data=result.ttl, format="turtle")

    # Root issue and canonical issue typing.
    assert (EX.Issue_Budget, RDF.type, IBIS.Issue) in graph
    assert any(str(label) == "Surplus Budget Allocation"
               for label in graph.objects(EX.Issue_Budget, RDFS.label))

    # Three substantive speakers, each with one Position and one SpeechAct.
    positions = {
        EX.Pos_LabFunding: "Representative Alex",
        EX.Pos_HousingSubsidies: "Representative Maria",
        EX.Pos_RetentionImpact: "Representative Chen",
    }
    for index, (position, speaker) in enumerate(positions.items(), start=2):
        assert (position, RDF.type, IBIS.Position) in graph
        assert (position, RDF.type, AIF["I-node"]) in graph
        assert (position, IBIS.respondsTo, EX.Issue_Budget) in graph
        label = str(next(graph.objects(position, RDFS.label)))
        assert 3 <= len(label.split()) <= 7
        claim_text = str(next(graph.objects(position, AIF.claimText)))
        # The claim text is a verbatim substring of its source turn.
        source_turn = next(turn for turn in result.turns if turn.number == index)
        assert " ".join(claim_text.split()) in " ".join(source_turn.text.split())
        weights = list(graph.objects(position, EX.justificationWeight))
        assert len(weights) == 1 and isinstance(weights[0], Literal)
        assert weights[0].datatype == XSD.float
        assert 0.0 <= float(weights[0]) <= 1.0

        act = EX[f"Turn_{index}"]
        person = next(graph.objects(act, SCHEMA.speaker))
        assert (person, RDFS.label, Literal(speaker)) in graph
        assert (act, RDF.type, EX.SpeechAct) in graph
        assert (act, RDF.type, PROV.Activity) in graph
        assert any(graph.objects(act, RDFS.label))
        assert (act, SCHEMA.speaker, person) in graph
        assert (act, IBIS.asserts, position) in graph
        assert (person, RDF.type, SCHEMA.Person) in graph
        assert (person, IBIS.asserts, position) in graph
        duration = next(graph.objects(act, EX.durationSeconds))
        assert duration.datatype == XSD.float and float(duration) >= 1.0

    # Turn 1 is the Moderator's phatic opening: it has an assertion-free
    # SpeechAct attached to the root Issue (zero Position pollution).
    assert (EX.Turn_1, RDF.type, EX.SpeechAct) in graph
    assert list(graph.objects(EX.Turn_1, IBIS.asserts)) == []
    assert list(graph.objects(EX.Turn_1, EX.phatic))
    assert (EX.Turn_1, SCHEMA.about, EX.Issue_Budget) in graph

    # Grounded argument relations and topic links, with directed disagreement.
    assert (EX.Pos_HousingSubsidies, IBIS.rebuts, EX.Pos_LabFunding) in graph
    assert (EX.Pos_LabFunding, IBIS.rebuts, EX.Pos_HousingSubsidies) not in graph
    assert (EX.Pos_LabFunding, AIF.conflicts, EX.Pos_HousingSubsidies) not in graph
    assert (EX.Pos_RetentionImpact, AIF.supports, EX.Pos_HousingSubsidies) in graph
    assert (EX.Pos_LabFunding, SKOS.related, EX.Concept_ResearchRankings) in graph
    assert (EX.Pos_HousingSubsidies, SKOS.related, EX.Concept_StudentWelfare) in graph
    assert (EX.Concept_StudentWelfare, RDF.type, SKOS.Concept) in graph

    # The deterministic writer emitted only canonical namespaces.
    # rdflib prefixes are tuples (prefix, Namespace), values are namespace URIs.
    namespace_uris = {str(ns) for _prefix, ns in graph.namespaces()}
    for namespace in (IBIS, AIF, SKOS, PROV, SCHEMA, EX):
        assert str(namespace) in namespace_uris
    assert "http://schema.org/" not in namespace_uris
    assert "http://www.arg.dundee.ac.uk/aif#" not in namespace_uris
    assert verify_invariants(result.ttl, source_text=text)["ok"] is True


def test_invalid_stage_output_is_repaired_by_retry():
    text = screen3_default_text()
    backend = ScriptedBackend(fail_once={"issue_architect"})
    result = pg.create_graph_from_text(
        text, model="scripted-graph-model", backend=backend,
        seed=20261217, max_attempts=2)
    assert backend.calls == [
        "issue_architect", "issue_architect",
        "claim_extractor", "relation_mapper"]
    assert result.agents[0].attempts == 2
    assert result.report["ok"] is True


def test_screen3_integration_uses_plurals_for_deliberation():
    text = screen3_default_text()
    backend = ScriptedBackend()
    result = pi.build_screen_graph(
        text, "screen3-user", "screen3-project",
        genre="deliberation", engine="plurals", backend=backend,
        backend_info={"model": "scripted-graph-model", "profile": "scripted"})
    assert result.engine == "plurals"
    assert result.engine_info["agents"] == [
        "issue_architect", "claim_extractor", "relation_mapper"]
    assert result.engine_info["triples"] == 62
    assert "Plurals multi-agent graph" in result.note
    assert result.html
    assert verify_invariants(result.ttl, source_text=text)["ok"] is True


def test_screen3_integration_reports_failure_without_legacy_fallback(monkeypatch):
    text = screen3_default_text()

    def fail_resolver(**kwargs):
        raise pg.GraphCreationError("test endpoint unavailable")

    def must_not_run(*args, **kwargs):
        raise AssertionError("legacy pipeline must not run on Plurals failure")

    monkeypatch.setattr(pi, "resolve_plurals_backend", fail_resolver)
    monkeypatch.setattr(pi, "build_discourse_graph", must_not_run)

    result = pi.build_screen_graph(
        text, "screen3-user", "screen3-project",
        genre="deliberation", engine="plurals")
    assert result.engine == "plurals"
    assert result.ttl == ""
    assert result.html == ""
    assert result.engine_info["failed"] is True
    assert result.engine_info["fallback"] is False
    assert "test endpoint unavailable" in result.note
    assert "No graph was produced" in result.note


def test_screen3_integration_uses_legacy_for_non_deliberation(monkeypatch):
    text = "RESOLUTION 2026-17\nThe Board of Directors adopts the plan."
    monkeypatch.setattr(
        pi, "build_discourse_graph",
        lambda *args, **kwargs: ("legacy-ttl", "<html/>", "legacy-note"))
    result = pi.build_screen_graph(
        text, "screen3-user", "screen3-project",
        genre="resolution", engine="plurals")
    assert result.engine == "legacy"
    assert result.engine_info["reason"] == "plurals_supports_deliberation_only"
    assert "existing synthesis pipeline" in result.note


def test_screen3_endpoint_routes_plurals_engine(monkeypatch, wait_for_synthesis):
    from fastapi.testclient import TestClient
    import app as studio

    backend = ScriptedBackend()
    monkeypatch.setattr(
        pi, "resolve_plurals_backend",
        lambda **kwargs: (backend, {
            "profile": "scripted", "provider": "test",
            "model": "scripted-graph-model"}),
    )
    monkeypatch.setattr(
        pi, "build_embedded_graph_html", lambda ttl: "<html/>")
    from talos_src.core.access import current_user
    studio.app.dependency_overrides[current_user] = (
        lambda: "screen3-test-user")
    try:
        client = TestClient(studio.app)
        response = client.post("/api/synthesize_graph", json={
            "text": screen3_default_text(),
            "user_id": "screen3-test-user",
            "project_id": "screen3-test-project",
            "engine": "plurals",
        })
        assert response.status_code == 202
        submitted = response.json()
        job_id = submitted["job_id"]
        assert submitted["status"] in {"pending", "running"}
        body = wait_for_synthesis(client, job_id)
    finally:
        studio.app.dependency_overrides.pop(current_user, None)
    assert body["ok"] is True
    assert body["engine"] == "plurals"
    assert body["genre"] == "deliberation"
    assert body["engine_info"]["model"] == "scripted-graph-model"
    assert "Plurals multi-agent graph" in body["note"]
    assert body["nodes"] and body["edges"]
    assert (EX.Issue_Budget, RDF.type, IBIS.Issue) in _parse(body["ttl"])


def _parse(ttl: str) -> Graph:
    graph = Graph()
    graph.parse(data=ttl, format="turtle")
    return graph


def _capture_graph_logs(monkeypatch):
    events: list[tuple[str, dict, str]] = []

    def capture(event, data=None, *, level="info"):
        events.append((event, dict(data or {}), level))

    monkeypatch.setattr(pg, "log_pipeline", capture)
    monkeypatch.setattr(pi, "log_pipeline", capture)
    return events


def test_graph_creation_logs_audit_lifecycle_with_shared_audit_id(monkeypatch):
    events = _capture_graph_logs(monkeypatch)
    backend = ScriptedBackend()
    result = pg.create_graph_from_text(
        screen3_default_text(), model="scripted-graph-model",
        backend=backend, seed=20261217, audit_id="pg_testaudit0001")

    names = [event for event, _data, _level in events]
    assert names == [
        "plurals_graph_request",
        "plurals_graph_prepared",
        "plurals_graph_chunking",
        "plurals_graph_agents_ready",
        "plurals_graph_stage_start",
        "plurals_graph_stage_complete",
        "plurals_graph_stage_start",
        "plurals_graph_stage_complete",
        "plurals_graph_stage_start",
        "plurals_graph_stage_complete",
        "plurals_graph_written",
        "plurals_graph_constraints",
        "plurals_graph_invariants",
        "plurals_graph_annotation_audit",
        "plurals_graph_complete",
    ]
    assert {data["audit_id"] for _event, data, _level in events} == {
        "pg_testaudit0001"}
    by_name = {event: (data, level) for event, data, level in events}
    assert by_name["plurals_graph_prepared"][0]["turn_count"] == 4
    assert by_name["plurals_graph_agents_ready"][0]["agent_count"] == 3
    stages = [data["stage"] for event, data, _level in events
              if event == "plurals_graph_stage_complete"]
    assert stages == ["issue_brief", "claim_bundle", "relation_plan"]
    assert by_name["plurals_graph_invariants"][0]["ok"] is True
    assert by_name["plurals_graph_annotation_audit"][0]["ok"] is True
    assert by_name["plurals_graph_complete"][0]["triples"] == (
        result.report["triples"])
    assert by_name["plurals_graph_complete"][0]["warnings"] == []


def test_graph_creation_logs_stage_retry_and_validation_error(monkeypatch):
    events = _capture_graph_logs(monkeypatch)
    backend = ScriptedBackend(fail_once={"issue_architect"})
    pg.create_graph_from_text(
        screen3_default_text(), model="scripted-graph-model",
        backend=backend, seed=20261217, audit_id="pg_testretry0001")
    retries = [
        (data, level) for event, data, level in events
        if event == "plurals_graph_stage_retry"]
    assert len(retries) == 1
    data, level = retries[0]
    assert data["audit_id"] == "pg_testretry0001"
    assert data["stage"] == "issue_brief"
    assert data["attempt"] == 1
    assert level == "warn"
    assert "parseable json" in data["error"].lower()


def test_screen_route_and_fallback_logs_share_audit_id(monkeypatch):
    events = _capture_graph_logs(monkeypatch)
    backend = ScriptedBackend()
    result = pi.build_screen_graph(
        screen3_default_text(), "screen3-user", "screen3-project",
        genre="deliberation", engine="plurals", backend=backend,
        backend_info={"model": "scripted-graph-model", "profile": "scripted"})
    assert result.engine == "plurals"
    route_events = [
        (event, data) for event, data, _level in events
        if event in {"plurals_graph_route", "plurals_graph_backend_ready",
                     "plurals_graph_screen_complete"}]
    assert [event for event, _data in route_events] == [
        "plurals_graph_route",
        "plurals_graph_backend_ready",
        "plurals_graph_screen_complete",
    ]
    route_ids = {data["audit_id"] for _event, data in route_events}
    assert len(route_ids) == 1
    audit_id = next(iter(route_ids))
    assert audit_id.startswith("pg_")
    assert all(data["audit_id"] == audit_id
               for _event, data, _level in events)
    complete = route_events[-1][1]
    assert complete["engine"] == "plurals"
    assert complete["triples"] == result.engine_info["triples"]
    assert complete["annotation_audit_ok"] is True

    events.clear()

    def fail_resolver(**kwargs):
        raise pg.GraphCreationError("test endpoint unavailable")

    def must_not_run(*args, **kwargs):
        raise AssertionError("legacy pipeline must not run on Plurals failure")

    monkeypatch.setattr(pi, "resolve_plurals_backend", fail_resolver)
    monkeypatch.setattr(pi, "build_discourse_graph", must_not_run)
    failed = pi.build_screen_graph(
        screen3_default_text(), "screen3-user", "screen3-project",
        genre="deliberation", engine="plurals")
    assert failed.ttl == ""
    fallback_names = [event for event, _data, _level in events]
    assert "plurals_graph_backend_failed" in fallback_names
    assert "plurals_graph_failure" in fallback_names
    assert "plurals_graph_fallback" not in fallback_names
    assert fallback_names[-1] == "plurals_graph_screen_complete"
    failure_event = next(
        data for event, data, _level in events
        if event == "plurals_graph_failure")
    assert failure_event["action"] == "fail_without_legacy_fallback"
    assert "test endpoint unavailable" in failure_event["error"]
    final = events[-1][1]
    assert final["engine"] == "plurals_failed"
    assert final["ok"] is False
    assert final["fallback_reason"] == failure_event["error"]


def test_graph_logs_reach_the_log_dock_telemetry_stream(tmp_path, monkeypatch):
    from talos_src.core.telemetry import (
        init_run_telemetry,
        read_events,
        shutdown_run_telemetry,
    )

    monkeypatch.setattr(pi, "build_embedded_graph_html", lambda ttl: "<html/>")
    init_run_telemetry(tmp_path, active_model="scripted-graph-model",
                       force=True)
    try:
        backend = ScriptedBackend()
        result = pi.build_screen_graph(
            screen3_default_text(), "screen3-user", "screen3-project",
            genre="deliberation", engine="plurals", backend=backend,
            backend_info={"model": "scripted-graph-model",
                          "profile": "scripted"})
        assert result.engine == "plurals"
        rows = read_events(run_id="active", subsystem="pipeline", limit=200,
                           logs_root=tmp_path)
    finally:
        shutdown_run_telemetry()

    graph_rows = [row for row in rows
                  if str(row.get("event", "")).startswith("plurals_graph_")]
    assert graph_rows, "graph-creation audit rows did not reach pipeline.jsonl"
    assert all(row.get("subsystem") == "pipeline" for row in graph_rows)
    event_names = {row["event"] for row in graph_rows}
    assert {
        "plurals_graph_route",
        "plurals_graph_backend_ready",
        "plurals_graph_request",
        "plurals_graph_prepared",
        "plurals_graph_stage_complete",
        "plurals_graph_invariants",
        "plurals_graph_annotation_audit",
        "plurals_graph_complete",
        "plurals_graph_screen_complete",
    } <= event_names
    audit_ids = {row.get("data", {}).get("audit_id") for row in graph_rows}
    assert len(audit_ids) == 1
    assert next(iter(audit_ids)).startswith("pg_")


def test_screen3_endpoint_logs_request_and_shares_audit_id(
        monkeypatch, wait_for_synthesis):
    from fastapi.testclient import TestClient
    import app as studio

    events = _capture_graph_logs(monkeypatch)
    router_module = sys.modules["talos_src.routers.discourse"]

    def capture_router(event, data=None, *, level="info"):
        events.append((event, dict(data or {}), level))

    monkeypatch.setattr(router_module, "log_pipeline", capture_router)
    backend = ScriptedBackend()
    monkeypatch.setattr(
        pi, "resolve_plurals_backend",
        lambda **kwargs: (backend, {
            "profile": "scripted", "provider": "test",
            "model": "scripted-graph-model"}),
    )
    monkeypatch.setattr(
        pi, "build_embedded_graph_html", lambda ttl: "<html/>")
    from talos_src.core.access import current_user
    studio.app.dependency_overrides[current_user] = (
        lambda: "screen3-test-user")
    try:
        client = TestClient(studio.app)
        response = client.post("/api/synthesize_graph", json={
            "text": screen3_default_text(),
            "user_id": "screen3-test-user",
            "project_id": "screen3-test-project",
            "engine": "plurals",
        })
        assert response.status_code == 202
        job_id = response.json()["job_id"]
        status = wait_for_synthesis(client, job_id)
    finally:
        studio.app.dependency_overrides.pop(current_user, None)
    assert status["status"] == "completed"
    names = [event for event, _data, _level in events]
    assert names[0] == "plurals_graph_screen_request"
    assert "plurals_graph_screen_complete" in names
    assert names[-1] == "plurals_graph_screen_complete"
    request_event = events[0][1]
    assert request_event["engine"] == "plurals"
    assert request_event["project_id"] == "screen3-test-project"
    assert request_event["text_chars"] == len(screen3_default_text())
    audit_ids = {data.get("audit_id") for _event, data, _level in events}
    assert len(audit_ids) == 1
    assert next(iter(audit_ids)) == job_id
    assert job_id.startswith("pg_")
    assert all("audit_id" in data for _event, data, _level in events)


def test_screen3_endpoint_logs_validation_failure(monkeypatch):
    from fastapi.testclient import TestClient
    import app as studio

    events = _capture_graph_logs(monkeypatch)
    router_module = sys.modules["talos_src.routers.discourse"]

    def capture_router(event, data=None, *, level="info"):
        events.append((event, dict(data or {}), level))

    monkeypatch.setattr(router_module, "log_pipeline", capture_router)
    from talos_src.core.access import current_user
    studio.app.dependency_overrides[current_user] = (
        lambda: "screen3-test-user")
    try:
        client = TestClient(studio.app)
        response = client.post("/api/synthesize_graph", json={
            "text": "some text",
            "engine": "not-an-engine",
        })
    finally:
        studio.app.dependency_overrides.pop(current_user, None)
    assert response.status_code == 200
    assert response.json()["ok"] is False
    names = [event for event, _data, _level in events]
    assert names == [
        "plurals_graph_screen_request",
        "plurals_graph_screen_failed",
    ]
    failed_data, failed_level = events[1][1], events[1][2]
    assert failed_data["phase"] == "engine_validation"
    assert failed_level == "warn"
    assert events[0][1]["audit_id"] == failed_data["audit_id"]


# ── Part 1/2 regressions: quality defects and large-input adaptivity ────────

MUNICIPAL_TURNS = {
    1: ("Dr. Elena Papadakis",
        "Good evening, everyone. I call this meeting to order. Please note "
        "that the minutes will be recorded."),
    2: ("Councillor Maria Lopez",
        "We must fund the municipal surplus through a transparent capital "
        "charter. Article 14 of the Municipal Capital Charter requires a "
        "public audit before any transfer."),
    3: ("Councillor David Chen",
        "I support targeted infrastructure spending, but we need 15% of the "
        "surplus reserved for road maintenance and a citizen survey every "
        "year."),
    4: ("Councillor Sarah Okafor",
        "Housing subsidies should receive 20% of the surplus because the "
        "housing audit found severe shortages across three districts."),
    5: ("Councillor Maria Lopez",
        "The fiscal surplus is 4.2 million euros; a directive from the "
        "finance ministry allows allocation only after review."),
    6: ("Councillor David Chen",
        "Our infrastructure plan will create 300 jobs and an annual audit "
        "will protect taxpayers."),
    7: ("Councillor George Petrou",
        "Sorry I am late; the traffic was terrible. Let us continue the "
        "discussion."),
    8: ("Councillor Sarah Okafor",
        "The 15% road reserve is too small; I rebut that target and propose "
        "25% for roads while keeping housing at 20%."),
    9: ("Dr. Elena Papadakis",
        "The meeting is adjourned. Thank you all for attending."),
}
MUNICIPAL_TEXT = "\n\n".join(
    f"Turn {number}:\n{speaker}: {body}"
    for number, (speaker, body) in MUNICIPAL_TURNS.items()
)
MUNICIPAL_BRIEF = {
    "genre": "deliberation",
    "root_issue": {
        "id": "Issue_SurplusAllocation",
        "label": "Municipal Surplus Budget Allocation",
        "question_text": "How should the municipal surplus be allocated?",
    },
    "actors": [
        {"id": "Person_Maria", "label": "Councillor Maria Lopez"},
        {"id": "Person_David", "label": "Councillor David Chen"},
        {"id": "Person_Sarah", "label": "Councillor Sarah Okafor"},
    ],
    "addressees": [],
    "concepts": [
        {"id": "Concept_FiscalTransparency", "label": "Fiscal Transparency"},
        {"id": "Concept_Infrastructure", "label": "Infrastructure Investment"},
        {"id": "Concept_Housing", "label": "Housing Subsidies"},
    ],
}
_MUNICIPAL_CONCEPTS = {
    number: pair for number, pair in {
        2: ["Concept_FiscalTransparency", "Concept_Infrastructure"],
        3: ["Concept_Infrastructure", "Concept_Housing"],
        4: ["Concept_Housing", "Concept_FiscalTransparency"],
        5: ["Concept_FiscalTransparency", "Concept_Infrastructure"],
        6: ["Concept_Infrastructure", "Concept_Housing"],
        8: ["Concept_Housing", "Concept_FiscalTransparency"],
    }.items()
}
_MUNICIPAL_ACTOR = {
    "Councillor Maria Lopez": "Person_Maria",
    "Councillor David Chen": "Person_David",
    "Councillor Sarah Okafor": "Person_Sarah",
}


def _municipal_claim(number: int) -> dict:
    speaker, body = MUNICIPAL_TURNS[number]
    claim = {
        "turn": number,
        "actor_id": _MUNICIPAL_ACTOR[speaker],
        "position_id": f"Pos_Turn{number}",
        "label": f"Position on municipal turn {number}",
        "claim_text": body,
        "justification_weight": 0.8,
        "concept_ids": list(_MUNICIPAL_CONCEPTS[number]),
        "evidence": [],
        "policy_instruments": [],
        "target_values": [],
        "funding_sources": [],
    }
    if number == 2:
        claim["evidence"] = [{
            "id": "Evidence_Article14",
            "label": "Article 14 public audit requirement",
            "anchor_text": (
                "Article 14 of the Municipal Capital Charter requires a "
                "public audit before any transfer."),
            "comment": "Article 14 of the Municipal Capital Charter",
        }]
    return claim


def _prompt_turn_numbers(user: str) -> list[int]:
    for marker in ("NEW TURNS TO EXTRACT", "MISSING TURNS TO EXTRACT",
                   "DETERMINISTIC TURN INVENTORY"):
        position = user.rfind(marker)
        if position == -1:
            continue
        array_start = user.find("[", position)
        try:
            data, _ = json.JSONDecoder().raw_decode(user[array_start:])
        except Exception:
            return []
        return [int(item["turn"]) for item in data
                if isinstance(item, dict) and "turn" in item]
    return []


class MunicipalBackend(BaseBackend):
    """Chunk/extraction-aware scripted backend for the 9-turn debate."""

    def __init__(self, *, fail_large_turn8: bool = False,
                 omit_turns: set[int] | None = None,
                 fail_role: str | None = None,
                 truncate_role: str | None = None):
        self.model = "scripted-municipal-model"
        self.calls: list[str] = []
        self.fail_large_turn8 = fail_large_turn8
        self.omit_turns = set(omit_turns or ())
        self.fail_role = fail_role
        self.truncate_role = truncate_role

    def complete(self, *, model=None, messages=None, **params):
        system = "\n".join(
            m["content"] for m in messages if m["role"] == "system")
        user = "\n".join(
            m["content"] for m in messages if m["role"] == "user")
        role = next(
            (name for name in ("issue_architect", "claim_extractor",
                               "relation_mapper")
             if f"<!-- role: {name} -->" in system),
            None)
        if role is None:
            raise pg.GraphCreationError("unrecognized agent role")
        self.calls.append(role)
        if self.fail_role == role:
            raise TimeoutError("request timed out during synthesis")
        if self.truncate_role == role:
            return CompletionResult(
                content='{"claims": [{"turn": 2, "actor_id": "Person_Maria"',
                finish_reason="length")
        if role == "issue_architect":
            return CompletionResult(
                content=json.dumps(MUNICIPAL_BRIEF), finish_reason="stop")
        if role == "relation_mapper":
            relations = []
            if "Pos_Turn8" in user and "Pos_Turn3" in user:
                relations.append({
                    "source": "Pos_Turn8",
                    "target": "Pos_Turn3",
                    "predicate": "ibis:rebuts",
                    "evidence_text": "I rebut that target",
                })
            return CompletionResult(
                content=json.dumps({"relations": relations}),
                finish_reason="stop")
        numbers = _prompt_turn_numbers(user)
        substantive = [n for n in numbers if n in (2, 3, 4, 5, 6, 8)]
        if self.fail_large_turn8 and 8 in numbers and len(numbers) >= 3:
            return CompletionResult(content="{not valid json",
                                    finish_reason=None)
        claims = []
        for number in substantive:
            if number in self.omit_turns and "CONTINUATION/EXTENSION PASS" not in user:
                continue
            if ("CONTINUATION/EXTENSION PASS" in user
                    and number not in self.omit_turns):
                continue
            claims.append(_municipal_claim(number))
        if not claims:
            claims = [_municipal_claim(2)]
        return CompletionResult(
            content=json.dumps({"claims": claims}, ensure_ascii=False),
            finish_reason="stop")


def test_phatic_speech_acts_are_attached_without_position_pollution():
    backend = MunicipalBackend()
    result = pg.create_graph_from_text(
        MUNICIPAL_TEXT, model="scripted-municipal-model", backend=backend,
        seed=20261217)
    graph = Graph()
    graph.parse(data=result.ttl, format="turtle")
    audit = result.report["annotation_audit"]
    assert audit["connectivity"]["passed"] is True
    assert audit["speech_act_islands"]["passed"] is True
    assert audit["speech_act_islands"]["unattached"] == []
    assert audit["concept_hubs"]["warning"] is False
    assert audit["evidence_citation_recall"]["warning"] is False
    assert result.report["turn_audit"]["act_coverage"] == pytest.approx(1.0)
    assert result.report["turn_audit"]["phatic_turns"] == [1, 7, 9]
    positions = set(graph.subjects(RDF.type, IBIS.Position))
    for number in (1, 7, 9):
        act = EX[f"Turn_{number}"]
        assert (act, RDF.type, EX.SpeechAct) in graph
        assert list(graph.objects(act, IBIS.asserts)) == []
        assert list(graph.objects(act, EX.phatic))
        assert (act, SCHEMA.about, EX.Issue_SurplusAllocation) in graph
        assert not any(
            (act, IBIS.asserts, position) in graph for position in positions)
    # A named procedural speaker (not a generic Moderator label) keeps a
    # linked Person; the generic labels are not invented as actors.
    assert (EX.Turn_7, SCHEMA.speaker, EX.Person_Speaker_7) in graph
    assert any(str(label) == "Dr. Elena Papadakis"
               for label in graph.objects(EX.Person_Speaker_1, RDFS.label))
    assert not list(graph.triples((EX.Turn_7, IBIS.asserts, None)))
    # Evidence for Article 14 was extracted and grounded.
    assert (EX.Pos_Turn2, SCHEMA.isBasedOn, EX.Evidence_Article14) in graph
    assert any("Article 14" in str(text)
               for text in graph.objects(EX.Evidence_Article14, NIF.anchorOf))


def test_instruction_artifacts_cover_concepts_and_statutory_evidence():
    prompts = {
        artifact.role: artifact.prompt
        for artifact in pg.list_instruction_artifacts()
    }
    everything = "\n".join(prompts.values())
    assert "3–5 distinct" in everything
    assert "multiple `ibis:Position`" in everything
    assert "skos:related" in everything
    for term in ("statutes", "audits", "directives", "surveys",
                 "Article 14", "nif:anchorOf", "schema:isBasedOn"):
        assert term in everything
    assert "Evidence Auditor" in prompts["claim_extractor"]
    assert pg.extract_evidence_citations(
        "Article 14 of the Municipal Capital Charter") == [
        "Article 14", "Municipal Capital Charter"]


def test_continuation_extension_pass_fills_missing_late_turn(monkeypatch):
    events = _capture_graph_logs(monkeypatch)

    class PartialBackend(MunicipalBackend):
        def complete(self, *, model=None, messages=None, **params):
            system = "\n".join(
                m["content"] for m in messages if m["role"] == "system")
            user = "\n".join(
                m["content"] for m in messages if m["role"] == "user")
            role = next(
                (name for name in ("issue_architect", "claim_extractor",
                                   "relation_mapper")
                 if f"<!-- role: {name} -->" in system), None)
            self.calls.append(role)
            if role == "issue_architect":
                return CompletionResult(
                    content=json.dumps(MUNICIPAL_BRIEF),
                    finish_reason="stop")
            if role == "relation_mapper":
                return CompletionResult(
                    content=json.dumps({"relations": []}),
                    finish_reason="stop")
            numbers = _prompt_turn_numbers(user)
            if "CONTINUATION/EXTENSION PASS" in user:
                missing = [n for n in numbers if n == 8]
                return CompletionResult(
                    content=json.dumps({"claims": [
                        _municipal_claim(n) for n in missing]}),
                    finish_reason="stop")
            # First pass deliberately truncates coverage at Turn 6,
            # omitting the late closing fiscal rebuttal Turn 8.
            claims = [_municipal_claim(n) for n in numbers
                      if n in (2, 3, 4, 5, 6)]
            return CompletionResult(
                content=json.dumps({"claims": claims}),
                finish_reason="stop")

    backend = PartialBackend()
    result = pg.create_graph_from_text(
        MUNICIPAL_TEXT, model="scripted-municipal-model", backend=backend,
        seed=20261217)
    names = [event for event, _data, _level in events]
    assert "plurals_graph_extension_start" in names
    assert "plurals_graph_extension_complete" in names
    assert backend.calls.count("claim_extractor") >= 2
    assert any(position == "Pos_Turn8" for position in
               (claim.position_id for claim in result.claims.claims))
    assert result.report["turn_audit"]["act_coverage"] == pytest.approx(1.0)
    graph = Graph()
    graph.parse(data=result.ttl, format="turtle")
    assert (EX.Turn_8, RDF.type, EX.SpeechAct) in graph
    assert (EX.Turn_8, IBIS.asserts, EX.Pos_Turn8) in graph
    assert (EX.Turn_8, RDF.type, EX.SpeechAct) in graph
    extension_events = [
        data for event, data, _level in events
        if event == "plurals_graph_extension_start"]
    assert extension_events[0]["missing_turns"] == [8]


def test_adaptive_chunking_splits_large_input_and_merges(monkeypatch):
    monkeypatch.setattr(pg, "MAX_SINGLE_PASS_TURNS", 4)
    events = _capture_graph_logs(monkeypatch)
    backend = MunicipalBackend()
    result = pg.create_graph_from_text(
        MUNICIPAL_TEXT, model="scripted-municipal-model", backend=backend,
        seed=20261217)
    chunking = result.report["chunking"]
    assert chunking["mode"] == "turn_windows"
    assert chunking["chunk_count"] >= 3
    assert backend.calls.count("claim_extractor") >= 2
    names = [event for event, _data, _level in events]
    assert "plurals_graph_chunk_start" in names
    assert "plurals_graph_chunk_complete" in names
    assert "plurals_graph_chunk_merge" in names
    # Compact downstream contexts: the relation mapper is not re-sent the raw
    # corpus and predecessor reasoning; it sees a structured position index.
    assert result.report["annotation_audit"]["connectivity"]["passed"]
    assert result.report["turn_audit"]["act_coverage"] == pytest.approx(1.0)
    graph = Graph()
    graph.parse(data=result.ttl, format="turtle")
    for number in (2, 3, 4, 5, 6, 8):
        assert (EX[f"Turn_{number}"], IBIS.asserts,
                EX[f"Pos_Turn{number}"]) in graph
    assert (EX.Turn_8, SCHEMA.speaker, EX.Person_Sarah) in graph


def test_chunk_failure_retries_with_smaller_window(monkeypatch):
    monkeypatch.setattr(pg, "MAX_SINGLE_PASS_TURNS", 4)
    events = _capture_graph_logs(monkeypatch)
    backend = MunicipalBackend(fail_large_turn8=True)
    result = pg.create_graph_from_text(
        MUNICIPAL_TEXT, model="scripted-municipal-model", backend=backend,
        seed=20261217)
    names = [event for event, _data, _level in events]
    assert "plurals_graph_chunk_failed" in names
    assert "plurals_graph_chunk_retry_smaller" in names
    failed = [
        data for event, data, _level in events
        if event == "plurals_graph_chunk_failed"]
    assert all("chunk_index" in item for item in failed)
    smaller = [
        data for event, data, _level in events
        if event == "plurals_graph_chunk_retry_smaller"]
    assert smaller[0]["new_window_sizes"][0] < smaller[0]["previous_window_size"]
    graph = Graph()
    graph.parse(data=result.ttl, format="turtle")
    assert (EX.Pos_Turn8, RDF.type, IBIS.Position) in graph
    assert result.report["turn_audit"]["act_coverage"] == pytest.approx(1.0)


def test_truncated_output_fails_fast_with_reason_code(monkeypatch):
    events = _capture_graph_logs(monkeypatch)
    backend = MunicipalBackend(truncate_role="claim_extractor")
    with pytest.raises(pg.GraphCreationError) as excinfo:
        pg.create_graph_from_text(
            MUNICIPAL_TEXT, model="scripted-municipal-model",
            backend=backend, seed=20261217, max_attempts=2,
            audit_id="pg_truncated_test")
    assert excinfo.value.reason_code == "truncated_output"
    assert backend.calls.count("claim_extractor") == 1
    failed = [
        data for event, data, _level in events
        if event == "plurals_graph_stage_failed"
        and data.get("stage") == "claim_bundle"]
    assert failed and failed[0]["reason_code"] == "truncated_output"
    assert failed[0]["finish_reason"] == "length"


def test_timeout_fails_without_legacy_template_fallback(monkeypatch):
    events = _capture_graph_logs(monkeypatch)
    backend = MunicipalBackend(fail_role="claim_extractor")

    def must_not_run(*args, **kwargs):
        raise AssertionError("legacy pipeline must not run on timeout")

    monkeypatch.setattr(pi, "build_discourse_graph", must_not_run)
    result = pi.build_screen_graph(
        MUNICIPAL_TEXT, "screen3-user", "screen3-project",
        genre="deliberation", engine="plurals", backend=backend,
        backend_info={"model": "scripted-municipal-model",
                      "profile": "scripted"})
    assert result.engine == "plurals"
    assert result.ttl == ""
    assert result.html == ""
    assert result.engine_info["failed"] is True
    assert result.engine_info["fallback"] is False
    assert result.engine_info["failure_reason_code"] == "timeout"
    assert "[timeout]" in result.note
    assert "No graph was produced" in result.note
    names = [event for event, _data, _level in events]
    assert "plurals_graph_failure" in names
    assert "plurals_graph_fallback" not in names
    failure = [
        data for event, data, _level in events
        if event == "plurals_graph_failure"]
    assert failure and failure[0]["reason_code"] == "timeout"


def test_long_single_speaker_statement_is_chunked_by_paragraphs(monkeypatch):
    monkeypatch.setattr(pg, "MAX_SINGLE_PASS_CHARS", 500)
    statement = "\n\n".join(
        f"Section {index}. " + ("Housing support measures are essential. " * 14)
        for index in range(1, 5)
    )
    metadata = {"speaker_id": "test_speaker",
                "display_name": "Test Speaker"}

    class StatementBackend(BaseBackend):
        def __init__(self):
            self.model = "scripted-statement-model"
            self.calls = []

        def complete(self, *, model=None, messages=None, **params):
            system = "\n".join(
                m["content"] for m in messages if m["role"] == "system")
            user = "\n".join(
                m["content"] for m in messages if m["role"] == "user")
            role = next(
                (name for name in ("issue_architect", "claim_extractor",
                                   "relation_mapper")
                 if f"<!-- role: {name} -->" in system), None)
            self.calls.append(role)
            if role == "issue_architect":
                return CompletionResult(content=json.dumps({
                    "genre": "statement",
                    "root_issue": {
                        "id": "Issue_HousingSupport",
                        "label": "Housing Support Policy Measures",
                        "question_text": "What housing support is proposed?",
                    },
                    "actors": [{"id": "Person_Speaker",
                                "label": "Test Speaker"}],
                    "addressees": [],
                    "concepts": [
                        {"id": "Concept_Housing", "label": "Housing Support"},
                        {"id": "Concept_Welfare",
                         "label": "Household Welfare"},
                    ],
                }), finish_reason="stop")
            if role == "relation_mapper":
                return CompletionResult(
                    content=json.dumps({"relations": []}),
                    finish_reason="stop")
            numbers = _prompt_turn_numbers(user)
            turns = pg.split_statement_turns(
                statement, "Test Speaker", max_chars=500)
            by_number = {turn.number: turn for turn in turns}
            claims = []
            for number in numbers:
                turn = by_number.get(number)
                if turn is None:
                    continue
                claims.append({
                    "turn": number,
                    "actor_id": "Person_Speaker",
                    "position_id": f"Pos_Statement{number}",
                    "label": f"Housing commitment section {number}",
                    "claim_text": turn.text[:120],
                    "justification_weight": 0.7,
                    "concept_ids": ["Concept_Housing", "Concept_Welfare"],
                    "evidence": [],
                    "policy_instruments": [],
                    "target_values": [],
                    "funding_sources": [],
                })
            return CompletionResult(
                content=json.dumps({"claims": claims}),
                finish_reason="stop")

    backend = StatementBackend()
    result = pg.create_graph_from_text(
        statement, model="scripted-statement-model", backend=backend,
        metadata=metadata, seed=20261217)
    assert result.report["chunking"]["mode"] == "paragraph_sections"
    assert result.report["chunking"]["chunk_count"] >= 2
    assert result.issue_brief.actors[0].label == "Test Speaker"
    assert result.report["annotation_audit"]["connectivity"]["passed"]
    assert len(result.claims.claims) >= 2


def test_colon_ending_prose_sentence_is_not_a_speaker_label():
    from talos_src.core.discourse_graph.triage import (
        DiscourseGenre,
        parse_speaking_turns,
    )

    text = (
        "Let us now turn to the following:\n\n"
        "The government will protect the minimum income of families."
    )
    assert parse_speaking_turns(text) == []
    turns, single = pg._prepare_turns(
        text, DiscourseGenre.SINGLE_POSITION_STATEMENT)
    assert single is True
    assert turns[0].speaker == "Unidentified Speaker"
    assert pg._statement_speaker(text) == "Unidentified Speaker"

    brief = pg.IssueBriefOutput.model_validate({
        "genre": "statement",
        "root_issue": {
            "id": "Issue_FamilySupport",
            "label": "Family Support Policy",
            "question_text": "How should family support be protected?",
        },
        "actors": [{"id": "Person_Speaker",
                    "label": "Unidentified Speaker"}],
        "concepts": [{"id": "Concept_FamilySupport",
                      "label": "Family Support"}],
    })
    pg._validate_issue_brief(
        brief, turns, DiscourseGenre.SINGLE_POSITION_STATEMENT)
