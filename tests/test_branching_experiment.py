"""Counterfactual branching orchestration.

The provider and the retrieval gate are injected, so these tests pin the
mechanics that must hold no matter who answers: alternation, gate mapping,
event scoping, deep-copied isolation, and the report's per-turn contract.
"""

import copy
import sys
from dataclasses import asdict
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402,F401 — binds talos_src

from talos_src.core.experiment.branching import (  # noqa: E402
    SYSTEM_1,
    SYSTEM_2,
    Completion,
    EnvironmentState,
    divergence_series,
    fork_state,
    freeze_state,
    inject_event,
    render_report_markdown,
    run_experiment,
)
from talos_src.core.experiment.config import ExperimentConfig  # noqa: E402
from talos_src.core.rag.schemas import RetrievalContext  # noqa: E402
from talos_src.core.rag.settings import RagSettings  # noqa: E402
from talos_src.core.vault.agents import VaultAgent  # noqa: E402


def _agent(agent_id: str, prompt: str) -> VaultAgent:
    return VaultAgent(agent_id=agent_id, label=agent_id.upper(),
                      model="test-model", temperature=0.3,
                      system_prompt=prompt,
                      pipeline="dialogue_experiment")


class FakeProvider:
    def __init__(self) -> None:
        self.calls = []

    def complete_for(self, agent):
        def complete(system: str, user: str, temperature: float):
            self.calls.append({"agent": agent.agent_id, "system": system,
                               "user": user, "temperature": temperature})
            return Completion(text=f"reply-{agent.agent_id}-{len(self.calls)}",
                              prompt_tokens=10, completion_tokens=5)
        return complete

    def prompts_for(self, agent_id: str):
        return [call["user"] for call in self.calls
                if call["agent"] == agent_id]


def _consult(contexts):
    queries = []

    def consult(**kwargs):
        queries.append(kwargs)
        return contexts.get(
            kwargs["agent_id"],
            RetrievalContext(agent_id=kwargs["agent_id"],
                             reason="no-memory"))

    consult.queries = queries
    return consult


def _context(agent_id: str, *, used=True, chunks=("chunk-1",)):
    return RetrievalContext(
        agent_id=agent_id, query="q", used=used,
        reason="retrieved" if used else "no-memory",
        chunks=[{"chunk_id": chunk_id, "agent_id": agent_id, "topic": "t",
                 "stance": "s", "text": "belief", "score": 0.9}
                for chunk_id in chunks])


def _run(provider, consult, embed=None, **overrides):
    kwargs = dict(
        user_id="alice", project_id="thesis",
        topic="Public resource allocation",
        agents=[_agent("alpha", "You are Alpha."),
                _agent("beta", "You are Beta.")],
        turns_per_agent=2, branch_steps=2,
        event_a="EVENT-A: 15% cut to education.",
        event_b="EVENT-B: 50M grant for education.",
        temperature=0.0, settings=RagSettings(),
        complete_for=provider.complete_for, consult_memory=consult,
        embed=embed or (lambda text: [1.0, 0.0]),
        clock=lambda: 0.0)
    kwargs.update(overrides)
    return run_experiment(**kwargs)


def test_baseline_alternates_and_records_the_gate_decision():
    provider = FakeProvider()
    consult = _consult({
        "alpha": _context("alpha", chunks=("a-1", "a-2")),
        "beta": _context("beta", used=False, chunks=()),
    })

    report = _run(provider, consult)

    baseline = report["baseline"]["turns"]
    assert [turn["speaker"] for turn in baseline] == [
        "alpha", "beta", "alpha", "beta"]
    # Slow System 2 is enforced by default even when the gate returns no
    # memory for the second speaker.
    assert [turn["mode_used"] for turn in baseline] == [
        SYSTEM_2, SYSTEM_2, SYSTEM_2, SYSTEM_2]
    assert baseline[0]["rag_chunks_retrieved"] == ["a-1", "a-2"]
    assert baseline[1]["rag_reason"] == "no-memory"
    assert all(turn["token_capital_remaining"] >= 10_000
               for turn in baseline)
    assert all(turn["utterance_text"].startswith("reply-")
               for turn in baseline)
    assert report["baseline"]["mode_counts"] == {
        SYSTEM_1: 0, SYSTEM_2: 4}


def test_the_fatigue_ablation_is_the_only_way_to_downshift():
    provider = FakeProvider()
    consult = _consult({
        "alpha": _context("alpha", chunks=("a-1", "a-2")),
        "beta": _context("beta", used=False, chunks=()),
    })

    report = _run(
        provider, consult,
        experiment_config=ExperimentConfig.for_run(
            allow_system1_fatigue=True))

    baseline = report["baseline"]["turns"]
    assert [turn["mode_used"] for turn in baseline] == [
        SYSTEM_2, SYSTEM_1, SYSTEM_2, SYSTEM_1]
    assert report["baseline"]["mode_counts"] == {
        SYSTEM_1: 2, SYSTEM_2: 2}


def test_each_branch_sees_only_its_own_event():
    provider = FakeProvider()
    consult = _consult({})
    report = _run(provider, consult)

    for event, branch, other in (
            ("EVENT-A: 15% cut to education.", "Branch_A", "EVENT-B"),
            ("EVENT-B: 50M grant for education.", "Branch_B", "EVENT-A")):
        turns = report["branches"][branch]["turns"]
        assert turns
        assert all(turn["branch_id"] == branch for turn in turns)
        prompts = provider.prompts_for(turns[0]["speaker"])
        branch_prompts = [prompt for prompt in prompts if event in prompt]
        assert branch_prompts
        assert not any(other in prompt for prompt in branch_prompts)
    assert all(turn["branch_id"] == "Baseline"
               for turn in report["baseline"]["turns"])


def test_the_freeze_is_unchanged_and_branches_share_no_objects():
    provider = FakeProvider()
    consult = _consult({})
    report = _run(provider, consult)

    isolation = report["isolation"]
    assert isolation["frozen_unchanged"] is True
    assert isolation["distinct_histories"] is True
    assert isolation["shared_turn_objects"] == 0
    assert isolation["events_scoped"] is True
    assert isolation["isolation_verified"] is True


def test_freeze_and_fork_are_deep_copies():
    state = EnvironmentState(topic="t", agent_a="a", agent_b="b")
    state.append_turn("a", "first")
    frozen = freeze_state(state)
    branch_a, branch_b = fork_state(frozen)

    assert branch_a is not branch_b
    assert branch_a.agent_a_history is not branch_b.agent_a_history
    assert branch_a.agent_a_history[0] is not branch_b.agent_a_history[0]

    inject_event(branch_a, "cut")
    assert frozen.event == ""
    assert len(frozen.agent_a_history) == 1
    assert branch_b.event == ""
    assert len(branch_b.agent_a_history) == 1


def test_divergence_series_reports_cosine_distance_per_step():
    texts_a = ["a1", "a2", "a3"]
    texts_b = ["b1", "b2", "b3"]

    def embed(text: str):
        if text.endswith("1"):
            return [1.0, 0.0]
        if text == "a2":
            return [1.0, 0.0]
        if text == "b2":
            return [0.0, 1.0]
        return [1.0, 0.0] if text == "a3" else [-1.0, 0.0]

    series = divergence_series(texts_a, texts_b, embed=embed)
    assert series[0]["similarity"] == pytest.approx(1.0)
    assert series[0]["divergence"] == pytest.approx(0.0)
    assert series[1]["similarity"] == pytest.approx(0.0)
    assert series[1]["divergence"] == pytest.approx(1.0)
    assert series[2]["similarity"] == pytest.approx(-1.0)
    assert series[2]["divergence"] == pytest.approx(2.0)


def test_the_report_carries_the_required_turn_fields():
    provider = FakeProvider()
    consult = _consult({"alpha": _context("alpha")})
    report = _run(provider, consult)

    required = {"branch_id", "mode_used", "rag_chunks_retrieved",
                "token_capital_remaining", "utterance_text",
                "memory", "rag_query", "rag_used", "memory_count",
                "rag_chunks", "execution_envelope"}
    for section in [report["baseline"]["turns"]] + [
            branch["turns"] for branch in report["branches"].values()]:
        for turn in section:
            assert required.issubset(turn)
            assert turn["execution_envelope"]["system_prompt"]
            assert turn["execution_envelope"]["model_id"] == "test-model"
            assert turn["execution_envelope"]["cognitive_mode"] == SYSTEM_2
    assert report["divergence"]["steps"]
    assert report["config"]["temperature"] == 0.0


def test_the_report_records_the_retrieval_settings_it_ran_under():
    provider = FakeProvider()
    consult = _consult({})
    settings = RagSettings(top_k=2, min_score=0.25)

    report = _run(provider, consult, settings=settings)

    assert report["config"]["rag"] == asdict(settings)
    assert report["config"]["rag"]["top_k"] == 2


def test_the_retrieval_query_carries_the_event_and_the_incoming_turn():
    provider = FakeProvider()
    consult = _consult({})
    _run(provider, consult, turns_per_agent=1, branch_steps=1)

    queries = [query for query in consult.queries]
    baseline = [query for query in queries
                if query["query"].startswith("Public resource allocation")]
    assert baseline
    branch = [query for query in queries
              if "EVENT-A" in query["query"]]
    assert branch
    assert "reply-beta-2" in branch[0]["query"]


def test_every_turn_renders_its_memory_callout():
    provider = FakeProvider()
    consult = _consult({"alpha": _context("alpha", chunks=("a-1",))})
    report = _run(provider, consult)

    markdown = render_report_markdown(report)
    total = (len(report["baseline"]["turns"])
             + sum(len(branch["turns"])
                   for branch in report["branches"].values()))
    assert total == 8
    assert markdown.count("> [!note] Memory ·") == total
    assert markdown.count("Memory · automatic") == total
    # A single record reads as a record, not "1 records".
    assert "1 record above the floor: `a-1` (0.90, s)" in markdown
    # Beta's gate never found an archive; the log says so on every turn.
    assert markdown.count("no-memory") == 4


def test_the_renderer_writes_sections_agents_and_the_isolation_proof():
    provider = FakeProvider()
    report = _run(provider, _consult({}))

    markdown = render_report_markdown(report)
    assert markdown.startswith("# Branching deliberation log")
    assert "## Baseline" in markdown
    assert "## Branch a" in markdown and "## Branch b" in markdown
    assert "**Event:** EVENT-A: 15% cut to education." in markdown
    assert "**Event:** EVENT-B: 50M grant for education." in markdown
    assert "| `alpha` | ALPHA | test-model |" in markdown
    assert "- Frozen state unchanged: yes" in markdown
    assert "- Isolation verified: yes" in markdown
    assert markdown.count("### Turn ") == 8


def test_pre_deliberation_survey_is_part_of_the_frozen_snapshot():
    provider = FakeProvider()
    consult = _consult({})
    survey = {"alpha": {"scores": {"economic_redistribution": 3.0},
                        "rationales": {"economic_redistribution": "why"},
                        "stage": "pre"}}
    report = _run(
        provider, consult,
        pre_deliberation_survey=survey,
        value_anchors={"alpha": ["housing is a right"]},
        initial_reference_points={"alpha": 3.0},
        attitude_instrument={"instrument_id": "test", "axes": []})
    assert report["isolation"]["pre_survey_isolated"] is True
    assert report["attitude_audit"]["pre_deliberation_survey"] == survey
    assert report["attitude_audit"]["initial_reference_points"] == {
        "alpha": 3.0}
