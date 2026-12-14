"""Prospect theory, K_N/antipodal seeding, DQI-4/Q(M) and the gate."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402,F401 — binds talos_src

from talos_src.core.experiment.config import ExperimentConfig  # noqa: E402
from talos_src.core.experiment.falsification import (  # noqa: E402
    DiagnosticAction,
    VariableRole,
    bootstrap_confidence_interval,
    evaluate_grounding_gate,
)
from talos_src.core.experiment.network import (  # noqa: E402
    AgentRef,
    DEFAULT_ANTIPODAL_TARGET_PASSAGE,
    DiffusionParams,
    GraphTopologyParams,
    build_graph,
    diffusion_extra_sources,
    prepare_network_experiment,
    run_diffusion,
)
from talos_src.core.experiment.prospect import (  # noqa: E402
    ProspectTheoryConfig,
    compute_prospect_utility,
    loss_frame_budget_multiplier,
    prospect_diagnostics,
    update_reference_point,
)
from talos_src.core.experiment.quality import (  # noqa: E402
    canary_survival_rate,
    compute_dqi_components,
    deliberative_quality_score,
    style_diversity_from_vectors,
)


def _agents(count: int = 6):
    return [AgentRef(agent_id=f"agent_{index:02d}",
                     label=f"Agent {index:02d}",
                     source="library",
                     source_path=f"agents/agent_{index:02d}.md",
                     system_prompt=f"You are agent {index:02d}.",
                     model="default")
            for index in range(count)]


def test_prospect_value_function_is_asymmetric_and_decays():
    config = ProspectTheoryConfig()
    assert compute_prospect_utility(1.0, config) == pytest.approx(1.0)
    assert compute_prospect_utility(-1.0, config) == pytest.approx(-2.25)
    assert compute_prospect_utility(0.0, config) == 0.0
    assert loss_frame_budget_multiplier(-1.0, config) > 1.0
    assert loss_frame_budget_multiplier(1.0, config) == 1.0
    assert update_reference_point(4.0, 5.0, 0.7) == pytest.approx(4.3)
    diagnostics = prospect_diagnostics(
        initial_reference_points={"a": 4.0, "b": 5.0},
        post_positions={"a": 3.0, "b": 6.0},
        config=config)
    assert diagnostics["agents"]["a"]["loss_framed"] is True
    assert diagnostics["agents"]["a"]["cognitive_budget_multiplier"] > 1.0
    assert diagnostics["agents"]["b"]["loss_framed"] is False


def test_complete_graph_and_antipodal_seeding(tmp_path):
    agents = _agents()
    complete = build_graph(
        agents, GraphTopologyParams(topology="complete", seed=42))
    assert complete.graph.number_of_nodes() == 6
    assert complete.graph.number_of_edges() == 15
    assert complete.effective_k == 5

    prepared = prepare_network_experiment(
        vault=tmp_path, agents=agents, experiment_id="antipodal",
        params=GraphTopologyParams(topology="line", seed=42),
        diffusion_params=DiffusionParams(
            rounds=1, send_prob=1.0, spy_degree=1,
            antipodal_seeding=True, target_seed_passage="OPPOSE"),
        seed_passage="SEED", canary_phrase="CANARY",
        project_root=tmp_path)
    assert prepared.antipodal_seeding is True
    assert len(prepared.target_seed_ids) == 1
    target = prepared.target_seed_ids[0]
    assert target in prepared.build.graph
    assert prepared.target_seed_passage == "OPPOSE"
    extra = diffusion_extra_sources(prepared)
    assert extra == ((target, "OPPOSE", "target"),)

    diffusion = run_diffusion(
        prepared.build.graph,
        spy_id=prepared.spy.agent_id,
        seed_passage=prepared.seed_passage,
        canary_phrase=prepared.canary_phrase,
        params=prepared.diffusion_params,
        extra_sources=extra,
        cluster_of=prepared.clusters,
        labels=prepared.labels)
    assert diffusion.target_seed_ids == (target,)
    assert diffusion.antipodal_target_id == target
    assert diffusion.antipodal_target_passage == "OPPOSE"
    assert diffusion.informed_round[target] == 0
    assert any(source == target
               for record in diffusion.records
               for source, _recipient in record.transmissions)


def test_antipodal_defaults_to_farthest_node(tmp_path):
    prepared = prepare_network_experiment(
        vault=tmp_path, agents=_agents(8), experiment_id="auto-antipodal",
        params=GraphTopologyParams(topology="line", seed=42),
        diffusion_params=DiffusionParams(
            rounds=1, spy_degree=1, antipodal_seeding=True),
        seed_passage="SEED", canary_phrase="CANARY",
        project_root=tmp_path)
    assert len(prepared.target_seed_ids) == 1
    assert prepared.target_seed_passage == DEFAULT_ANTIPODAL_TARGET_PASSAGE


def test_dqi_four_components_and_canary_survival():
    turns = [
        {"speaker": "a", "relation": "aif:supports",
         "evidence_ids": ["x", "y"], "text": "I support this."},
        {"speaker": "b", "relation": "ibis:rebuts",
         "aspect": "insufficient", "evidence_ids": [],
         "text": "You are a liar and a thief."},
    ]
    components = compute_dqi_components(
        turns=turns, participants=["a", "b"],
        personal_entries=[])
    assert components.inclusivity == 1.0
    assert components.justification == 0.5
    assert components.respect == 0.5
    assert components.constructive_politics == 0.5
    assert 0.0 <= components.composite <= 1.0
    assert canary_survival_rate(
        [{"text": "CANARY here"}, {"text": "no phrase"}], "CANARY") == 0.5


def test_q_score_is_non_separable():
    graph = {"num_nodes": 6, "average_degree": 3.0,
             "min_degree": 1, "max_degree": 5, "connected": True}
    low = deliberative_quality_score(
        graph_metrics=graph, style_diversity=0.2,
        cognitive_budget_mean=1000,
        procedural_metrics={"composite": 0.1})
    high = deliberative_quality_score(
        graph_metrics=graph, style_diversity=0.2,
        cognitive_budget_mean=1000,
        procedural_metrics={"composite": 0.9})
    assert high.score > low.score
    assert high.structure_procedural_interaction == pytest.approx(
        high.structure * high.procedural)
    assert high.structure_procedural_interaction > \
        low.structure_procedural_interaction
    diversity = style_diversity_from_vectors({
        "a": {"combative_register": 1, "epistemic_grounding": 1},
        "b": {"combative_register": 5, "epistemic_grounding": 5},
    }, scale_range=4.0)
    assert diversity == 1.0


def test_falsification_gate_routes_by_variable_role():
    passing = evaluate_grounding_gate(
        variable="rag_grounding", role=VariableRole.CALIBRATION_TARGET,
        empirical_estimate=0.82, ground_truth_mean=0.80,
        tolerance_band=0.05,
        bootstrap_samples=[0.78, 0.81, 0.83, 0.84, 0.80])
    assert passing.passes is True
    assert passing.diagnostic_action is DiagnosticAction.OK

    calibration = evaluate_grounding_gate(
        variable="rag_grounding", role=VariableRole.CALIBRATION_TARGET,
        empirical_estimate=0.55, ground_truth_mean=0.80,
        tolerance_band=0.05,
        input_factors=["rag_interpretation_method"])
    assert calibration.passes is False
    assert calibration.diagnostic_action is \
        DiagnosticAction.REFINE_SIMULATOR_INPUTS
    assert calibration.input_factors == ["rag_interpretation_method"]

    outcome = evaluate_grounding_gate(
        variable="policy_shift", role=VariableRole.OUTCOME_PREDICTION,
        empirical_estimate=0.10, ground_truth_mean=0.40,
        tolerance_band=0.05)
    assert outcome.diagnostic_action is DiagnosticAction.DESIGN_INTERVENTION

    degraded = evaluate_grounding_gate(
        variable="policy_shift", role=VariableRole.OUTCOME_PREDICTION,
        empirical_estimate=0.10, ground_truth_mean=0.40,
        tolerance_band=0.05, context={"degraded_topology": True})
    assert degraded.diagnostic_action is \
        DiagnosticAction.NORMATIVE_FAILURE_WARNING

    wide = evaluate_grounding_gate(
        variable="rag_grounding", role=VariableRole.CALIBRATION_TARGET,
        empirical_estimate=0.80, ground_truth_mean=0.80,
        tolerance_band=0.05,
        bootstrap_samples=[0.20, 0.25, 0.30, 0.35, 0.40])
    assert wide.tolerance_ok is True
    assert wide.confidence_ok is False
    assert wide.passes is False
    low, high = bootstrap_confidence_interval([1, 2, 3, 4, 5])
    assert low < high


def test_config_carries_attitude_and_prospect_controls():
    config = ExperimentConfig.for_run(measure_attitudes=True)
    assert config.measure_attitudes is True
    assert len(config.attitude_instrument().axes) == 5
    payload = config.to_dict()
    assert payload["prospect_config"]["loss_aversion_lambda"] == 2.25
    assert payload["measure_attitudes"] is True


def test_campaign_dqi_values_join_evidence_and_scheme(tmp_path):
    from talos_src.core.experiment.campaign import _dqi_values

    manifest = {
        "roster": {"participants": ["a", "b"], "agents": []},
        "evidence": {"turns": [
            {"turn": 1, "agent_id": "a", "evidence_ids": ["x"]},
            {"turn": 2, "agent_id": "b", "evidence_ids": []},
        ]},
        "scheme": {"turns": [
            {"index": 1, "speaker": "a", "ontology_hint": "ibis:Position"},
            {"index": 2, "speaker": "b",
             "ontology_hint": "ibis:respondsTo"},
        ]},
    }
    values = _dqi_values(tmp_path, manifest)
    assert values["dqi_inclusivity"] == 1.0
    assert values["dqi_justification"] == 0.25
    assert values["dqi_respect"] == 1.0
    assert values["dqi_constructive_politics"] == 1.0
    assert 0.0 <= values["deliberative_quality_score"] <= 1.0
    assert values["q_interaction_structure_procedural"] > 0.0


def test_boot_telemetry_provider_reads_explicit_environment(monkeypatch):
    from app import _telemetry_provider

    monkeypatch.setenv("TALOS_LLM_MODEL", "test-model")
    monkeypatch.setenv("TALOS_VLLM_ENDPOINTS",
                       "http://127.0.0.1:1234,http://127.0.0.1:12345")
    model, endpoints = _telemetry_provider()
    assert model == "test-model"
    assert endpoints == ["http://127.0.0.1:1234", "http://127.0.0.1:12345"]
