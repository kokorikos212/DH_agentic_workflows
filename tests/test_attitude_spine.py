"""The attitude-measurement spine: schemas, math, runner hooks, isolation."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402,F401 — binds talos_src

from talos_src.core.experiment.attitude import (  # noqa: E402
    AttitudeError,
    AttitudeInstrument,
    AttitudeVector,
    LikertAxis,
    build_attitude_prompt,
    compute_questionnaire_result,
    default_attitude_instrument,
    parse_attitude_response,
    run_attitude_survey,
)
from talos_src.core.experiment.branching import (  # noqa: E402
    EnvironmentState,
    fork_state,
    freeze_state,
)
from talos_src.core.experiment.config import ExperimentConfig  # noqa: E402
from talos_src.core.experiment.runner import (  # noqa: E402
    ActiveExperiments,
    ExperimentControl,
    run_experiment,
)
from tests.deliberation_stub import LoopbackServer  # noqa: E402
from tests.test_experiment_vault import _seed  # noqa: E402


def _vector(stage: str, score: float = 3.0) -> AttitudeVector:
    instrument = default_attitude_instrument()
    return AttitudeVector(
        scores={axis.axis_id: score for axis in instrument.axes},
        rationales={axis.axis_id: "because the archive says so"
                    for axis in instrument.axes},
        stage=stage)


def _survey_json(score: float = 4.0) -> str:
    instrument = default_attitude_instrument()
    return json.dumps({
        "scores": {axis.axis_id: score for axis in instrument.axes},
        "rationales": {axis.axis_id: "one sentence rationale"
                       for axis in instrument.axes},
    })


def test_instrument_is_bilingual_and_requires_four_to_six_axes():
    instrument = default_attitude_instrument()
    assert len(instrument.axes) == 5
    prompt_en = build_attitude_prompt(
        instrument=instrument, stage="pre", agent_label="Alpha",
        topic="Housing", language="en")
    prompt_el = build_attitude_prompt(
        instrument=instrument, stage="pre", agent_label="Άλφα",
        topic="Στέγαση", language="el")
    assert "Return exactly one JSON object" in prompt_en
    assert "economic_redistribution" in prompt_en
    assert "Απάντησε" in prompt_el or "ερωτηματολόγιο" in prompt_el
    with pytest.raises(ValueError):
        AttitudeInstrument(axes=instrument.axes[:3])


def test_questionnaire_math_reports_shift_and_polarization():
    instrument = default_attitude_instrument()
    pre = {"a": _vector("pre", 3.0), "b": _vector("pre", 5.0)}
    post = {"a": _vector("post", 5.0), "b": _vector("post", 5.0)}
    result = compute_questionnaire_result(
        instrument=instrument,
        pre_deliberation_survey=pre,
        post_deliberation_survey=post,
        group_of={"a": "left", "b": "right"})
    assert result.mean_abs_stance_shift == 1.0
    assert result.stance_shift_vector["a"]["economic_redistribution"] == 2.0
    assert result.stance_shift_vector["b"]["economic_redistribution"] == 0.0
    assert result.pre_variance > 0.0
    assert result.post_variance == 0.0
    assert result.polarization_variance_delta < 0.0
    assert set(result.group_breakdowns) == {"left", "right"}
    assert result.initial_reference_points == {"a": 3.0, "b": 5.0}


def test_parser_retries_once_then_fails_closed():
    instrument = default_attitude_instrument()
    calls = []

    def complete(_prompt: str) -> str:
        calls.append("first")
        return "this is not JSON"

    def retry(_prompt: str, _bad: str) -> str:
        calls.append("retry")
        return _survey_json(4.5)

    vector = run_attitude_survey(
        instrument=instrument, stage="pre", agent_label="Alpha",
        topic="Housing", language="en", value_anchors=[],
        complete=complete, retry=retry)
    assert vector.scores["economic_redistribution"] == 4.5
    assert calls == ["first", "retry"]

    with pytest.raises(AttitudeError):
        run_attitude_survey(
            instrument=instrument, stage="pre", agent_label="Alpha",
            topic="Housing", language="en", value_anchors=[],
            complete=lambda _prompt: "still not JSON")
    with pytest.raises(AttitudeError):
        parse_attitude_response(
            json.dumps({
                "scores": {"economic_redistribution": 4},
                "rationales": {"economic_redistribution": "only one axis"},
            }),
            instrument=instrument, stage="pre")


def test_branching_freeze_deep_copies_pre_survey_state():
    survey = {"alpha": _vector("pre", 3.0).to_dict()}
    state = EnvironmentState(
        topic="Housing", agent_a="alpha", agent_b="beta",
        pre_deliberation_survey=survey,
        value_anchors={"alpha": ["housing is a right"]},
        initial_reference_points={"alpha": 3.0},
        attitude_instrument=default_attitude_instrument().model_dump(
            mode="json"))
    frozen = freeze_state(state)
    branch_a, branch_b = fork_state(frozen)
    assert branch_a.pre_deliberation_survey == frozen.pre_deliberation_survey
    assert branch_a.pre_deliberation_survey is not branch_b.pre_deliberation_survey
    branch_a.pre_deliberation_survey["alpha"]["scores"][
        "economic_redistribution"] = 7.0
    assert branch_b.pre_deliberation_survey["alpha"]["scores"][
        "economic_redistribution"] == 3.0


@pytest.fixture
def env(tmp_path, monkeypatch):
    from src.config import config as dh_config

    monkeypatch.setattr(dh_config, "project_root", tmp_path)
    monkeypatch.setenv("LLM_PROVIDER", "deepseek")
    monkeypatch.delenv("DEEPSEEK_KEY", raising=False)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setattr(dh_config, "llm_provider", "deepseek")
    monkeypatch.setattr(dh_config, "llm_api_key", "")
    monkeypatch.setattr(dh_config, "llm_model", "deepseek-chat")
    with LoopbackServer() as stub:
        monkeypatch.setattr(dh_config, "llm_api_key", "loopback-key")
        monkeypatch.setattr(dh_config, "llm_base_url", stub.base_url)
        vault = (tmp_path / "data" / "users" / "alice" / "projects"
                 / "thesis" / "Verse" / "02.research_vault")
        _seed(vault)
        yield stub, vault


def test_runner_writes_audit_and_per_turn_envelopes(env):
    stub, vault = env

    def reply(prompt: str, n: int) -> str:
        if '"scores"' in prompt and '"rationales"' in prompt:
            # The pre-survey is 4.0; the post-survey shifts to 5.0.
            return _survey_json(4.0 if "t-1" in prompt else 5.0)
        if "MODE: PRIVATE CONSIDERATION" in prompt:
            return f"PRIVATE-{n}"
        return f"PUBLIC-{n}"

    stub.state.active_reply = reply
    events = []
    for event in run_experiment(
            user_id="alice", project_id="thesis", scenario="Harbour",
            schema="triad", run_id="attitude-run",
            control=ExperimentControl(), active=ActiveExperiments(),
            experiment_config=ExperimentConfig(measure_attitudes=True)):
        events.append(event)

    final = next(event for event in events if event["type"] == "final")
    assert final["ok"] is True, final
    audit = final["attitude_audit"]
    assert set(audit["questionnaire"]["pre_deliberation_survey"]) == {
        "alpha", "beta", "gamma"}
    assert audit["questionnaire"]["mean_abs_stance_shift"] == 1.0
    assert audit["questionnaire"]["polarization_variance_delta"] == 0.0
    assert audit["prospect"]["agents"]["alpha"]["loss_framed"] is False

    attitude_events = [event for event in events
                       if event["type"] == "attitude"]
    assert len(attitude_events) == 6
    assert {event["stage"] for event in attitude_events} == {"pre", "post"}

    turn_events = [event for event in events if event["type"] == "turn"]
    assert turn_events
    assert all("execution_envelope" in event for event in turn_events)
    envelope = turn_events[0]["execution_envelope"]
    assert envelope["model_id"] == "deepseek-chat"
    assert envelope["system_prompt"]
    assert envelope["cognitive_mode"] == "SYSTEM_2"
    assert envelope["cognitive_budget"] >= 10_000
    assert envelope["retrieved_chunk_ids"] is not None

    artifacts = final["artifacts"]
    log_file = vault / final["log_path"]
    assert (log_file.parent / artifacts["attitude_audit"]).is_file()
    assert (log_file.parent / artifacts["report"]).is_file()
    assert (log_file.parent / artifacts["execution_envelopes"]).is_file()
    report = json.loads(
        (log_file.parent / artifacts["report"]).read_text(encoding="utf-8"))
    assert report["attitude_audit"]["enabled"] is True
    assert report["schema"] == "talos-experiment-report/v1"
