"""Offline proof that Plurals agents can build the Screen 3 discourse graph.

The test uses the real Screen 3 default corpus (case_1), real instruction
artifacts, real Plurals random-persona agents, and the deterministic RDF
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


def test_plurals_random_personas_and_instruction_prompts_build_the_agents():
    roles = pg.build_role_agents(model="persona-test-model", seed=1234)
    assert set(roles) == {"issue_architect", "claim_extractor", "relation_mapper"}
    personas = []
    for role, entry in roles.items():
        assert entry.persona
        assert "Your age is" in entry.persona  # Plurals ANES persona shape
        assert entry.persona in entry.agent.system_instructions
        assert entry.artifact.prompt in entry.agent.system_instructions
        assert "${persona}" not in entry.agent.system_instructions
        personas.append(entry.persona)
    assert len(set(personas)) >= 2

    # Plurals' random sampler is seeded for reproducible panels.
    again = pg.build_role_agents(model="persona-test-model", seed=1234)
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
    assert result.report["turn_audit"]["missing_turns"] == [1]
    assert result.report["turn_audit"]["act_coverage"] == pytest.approx(0.75)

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

    assert (EX.Turn_1, RDF.type, EX.SpeechAct) not in graph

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
    assert result.engine_info["triples"] == 56
    assert "Plurals multi-agent graph" in result.note
    assert result.html
    assert verify_invariants(result.ttl, source_text=text)["ok"] is True


def test_screen3_integration_falls_back_when_plurals_fails(monkeypatch):
    text = screen3_default_text()

    def fail_resolver(**kwargs):
        raise pg.GraphCreationError("test endpoint unavailable")

    monkeypatch.setattr(pi, "resolve_plurals_backend", fail_resolver)
    monkeypatch.setattr(
        pi, "build_discourse_graph",
        lambda *args, **kwargs: ("legacy-ttl", "<html/>", "legacy-note"))

    result = pi.build_screen_graph(
        text, "screen3-user", "screen3-project",
        genre="deliberation", engine="plurals")
    assert result.engine == "legacy_fallback"
    assert result.ttl == "legacy-ttl"
    assert result.engine_info["fallback"] is True
    assert "test endpoint unavailable" in result.note
    assert "fell back" in result.note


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


def test_screen3_endpoint_routes_plurals_engine(monkeypatch):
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
    finally:
        studio.app.dependency_overrides.pop(current_user, None)
    assert response.status_code == 200
    body = response.json()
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
