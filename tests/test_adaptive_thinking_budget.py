"""Adaptive thinking tiers and the stream ceiling watchdog.

The budget is a ceiling, not a target: trivial prompts bypass thinking,
standard questions get 1024 private tokens, and multi-constraint or
experiment prompts get 4000. Every thinking tier reserves at least 450 tokens
for the visible answer, and a trace that reaches the ceiling is cut off with
a direct-answer fallback rather than producing an empty bubble.
"""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app import app  # noqa: E402

import src.auth_keys  # noqa: E402,F401 — patched lookup target
import src.config  # noqa: E402,F401 — patched project root

from talos_src.core.agent.deepthought import (  # noqa: E402
    DeepThoughtConfig,
    deepthought_protocol,
)
from talos_src.core.agent.persona_prompt_compiler import (  # noqa: E402
    DELIBERATIVE_TIER,
    STANDARD_TIER,
    TRIVIAL_TIER,
    classify_thinking_tier,
)
from talos_src.core.experiment.config import ExperimentConfig  # noqa: E402

CLIENT = TestClient(app)
URL = "/api/discourse/canvas-agent-chat"
PROMPT = "You are Dr. Eleanor Vance, an education analyst."


def _note() -> str:
    return f"""---
type: agent-workflow-node
agent_id: dr_eleanor_vance
pipeline: parliamentary_deliberation
title: Eleanor Vance
model: test-model
temperature: 0.3
---

{PROMPT}
"""


@pytest.fixture
def project_root(tmp_path, monkeypatch):
    from src.config import config as dh_config

    monkeypatch.setattr(dh_config, "project_root", tmp_path)
    yield tmp_path


@pytest.fixture
def vault(project_root):
    path = (project_root / "data" / "users" / "alice" / "projects" / "thesis"
            / "Verse" / "02.research_vault")
    path.mkdir(parents=True)
    (path / "dr_eleanor_vance.md").write_text(_note(), encoding="utf-8")
    return path


class _Stream:
    def __init__(self, deltas):
        self.deltas = deltas

    def __iter__(self):
        return iter(self.deltas)

    def close(self):
        return None


class FakeOpenAI:
    """A queue of streaming responses, recording every request."""

    def __init__(self, streams):
        self.streams = list(streams)
        self.requests = []
        outer = self

        class _Completions:
            def create(self, **kwargs):
                outer.requests.append(kwargs)
                return _Stream(outer.streams.pop(0))

        self.chat = SimpleNamespace(completions=_Completions())


def _delta(content=None, reasoning=None):
    return SimpleNamespace(choices=[SimpleNamespace(
        delta=SimpleNamespace(content=content, reasoning_content=reasoning,
                              tool_calls=None))])


@pytest.fixture
def fake_llm(monkeypatch):
    def _install(streams):
        fake = FakeOpenAI(streams)
        monkeypatch.setattr("openai.OpenAI",
                            lambda api_key, base_url: fake)
        monkeypatch.setattr("src.auth_keys.resolve_api_key",
                            lambda *args, **kwargs: "test-key")
        monkeypatch.setattr("src.auth_keys.resolve_llm_provider",
                            lambda *args, **kwargs: "deepseek")
        return fake
    return _install


def _post(message, *, deep_thought=True, thinking_tier=None):
    response = CLIENT.post(URL, json={
        "user_id": "alice",
        "project_id": "thesis",
        "agent_id": "dr_eleanor_vance",
        "user_message": message,
        "history": [],
        "session_id": "tier-test",
        "deep_thought": deep_thought,
        **({"thinking_tier": thinking_tier} if thinking_tier else {}),
    })
    assert response.status_code == 200
    return [json.loads(line) for line in response.text.splitlines()
            if line.strip()]


# ── classifier ───────────────────────────────────────────────────────────


def test_short_and_flow_control_prompts_are_trivial():
    for text in ("continue", "Συνέχισε.", "Γεια σου!", "thanks"):
        tier = classify_thinking_tier(text, is_experiment=False)
        assert tier["tier"] == "trivial"
        assert tier["enable_thinking"] is False
        assert tier["thinking_budget"] == 0
        assert tier["max_tokens"] == 220


def test_short_policy_questions_are_standard():
    tier = classify_thinking_tier(
        "Ποια είναι η θέση σας για τη χρηματοδότηση των πανεπιστημίων;",
        is_experiment=False)
    assert tier["tier"] == "standard"
    assert tier["enable_thinking"] is True
    assert tier["thinking_budget"] == 1024
    assert tier["max_tokens"] - tier["thinking_budget"] >= 450


def test_a_short_experiment_topic_is_never_trivial():
    tier = classify_thinking_tier(
        "Decide the fate of the harbour.", is_experiment=True)
    assert tier["tier"] == "standard"
    assert tier["thinking_budget"] == 1024


def test_multi_constraint_experiment_prompts_are_deliberative():
    text = (
        "Σύγκρινε την πρόταση του ΜέΡΑ25 με το σχέδιο Ηρακλής: ποιο είναι "
        "το κόστος, ποιο το όφελος και ποιοι οι κίνδυνοι για τις τράπεζες; "
        "Ανάλυσε ταυτόχρονα την πολιτική ευθύνη και την κοινωνική επίπτωση "
        "σε τουλάχιστον τρεις παραγράφους με σαφή επιχειρήματα.")
    tier = classify_thinking_tier(text, is_experiment=True)
    assert tier["tier"] == "deliberative"
    assert tier["thinking_budget"] == 4000
    assert tier["max_tokens"] - tier["thinking_budget"] >= 450


def test_experiment_config_defaults_to_adaptive_auto():
    config = ExperimentConfig.for_run()
    assert config.thinking_tier == "auto"
    assert config.deep_thought is True


def test_tier_request_kwargs_force_thinking_off_and_on():
    trivial = DeepThoughtConfig.from_tier(TRIVIAL_TIER)
    standard = DeepThoughtConfig.from_tier(STANDARD_TIER)
    deliberative = DeepThoughtConfig.from_tier(DELIBERATIVE_TIER)

    assert trivial.request_kwargs()["extra_body"]["chat_template_kwargs"][
        "enable_thinking"] is False
    assert standard.request_kwargs()["extra_body"]["chat_template_kwargs"][
        "enable_thinking"] is True
    assert standard.request_kwargs()["max_tokens"] == 1474
    assert deliberative.request_kwargs()["max_tokens"] == 4450


def test_protocol_states_the_active_ceiling():
    text = deepthought_protocol("en", 1024)
    assert "B_think = 1024 tokens" in text
    assert "hard ceiling, NOT a target" in text
    greek = deepthought_protocol("el", 4000)
    assert "B_think = 4000 tokens" in greek


def test_probe_overrides_replace_the_prompt_and_set_decoding(
        vault, project_root, fake_llm):
    fake = fake_llm([_Stream([_delta(content="OK")])])
    response = CLIENT.post(URL, json={
        "user_id": "alice", "project_id": "thesis",
        "agent_id": "dr_eleanor_vance",
        "user_message": "Ποια είναι η θέση σας;",
        "history": [], "session_id": "override-test",
        "deep_thought": False,
        "temperature": 0.50,
        "repetition_penalty": 1.08,
        "max_tokens": 1024,
        "system_prompt_override": "CUSTOM PROBE PERSONA PROMPT",
        "rag_query": "Ποια είναι η θέση σας;",
    })
    assert response.status_code == 200
    final = [json.loads(line) for line in response.text.splitlines()
             if line.strip()][-1]
    assert final["ok"] is True
    request = fake.requests[0]
    assert request["messages"][0]["content"].startswith(
        "CUSTOM PROBE PERSONA PROMPT")
    assert request["temperature"] == 0.50
    assert request["extra_body"]["repetition_penalty"] == 1.08
    assert request["max_tokens"] == 1024


# ── end-to-end persona chat ──────────────────────────────────────────────


def test_a_greeting_bypasses_thinking(vault, project_root, fake_llm):
    fake = fake_llm([_Stream([_delta(content="Hello.")])])

    final = _post("Γεια σου!")[-1]

    assert final["ok"] is True
    assert final["reply"] == "Hello."
    request = fake.requests[0]
    assert request["max_tokens"] == 220
    assert request["extra_body"]["chat_template_kwargs"][
        "enable_thinking"] is False
    assert "DEEPTHOUGHT PROTOCOL" not in request["messages"][0]["content"]
    assert final["deep_thought"]["tier"] == "trivial"
    assert final["deep_thought"]["thinking_budget_cap"] == 0


def test_a_standard_question_gets_1024_thinking_tokens(
        vault, project_root, fake_llm):
    fake = fake_llm([_Stream([
        _delta(reasoning="three bullets"),
        _delta(content="The position is clear."),
    ])])

    final = _post(
        "Ποια είναι η θέση σας για τη χρηματοδότηση των πανεπιστημίων;")[-1]

    request = fake.requests[0]
    assert request["max_tokens"] == 1474
    assert request["extra_body"]["chat_template_kwargs"][
        "enable_thinking"] is True
    assert "B_think = 1024 tokens" in request["messages"][0]["content"]
    assert final["deep_thought"]["tier"] == "standard"
    assert final["deep_thought"]["thinking_budget_cap"] == 1024
    assert final["deep_thought"]["actual_reasoning_tokens"] >= 1


def test_the_stream_watchdog_answers_after_the_ceiling(
        vault, project_root, fake_llm):
    # First stream: a long trace with no spoken text. Second stream: the
    # direct-answer fallback with thinking disabled.
    long_trace = _delta(reasoning="word " * 900)
    fake = fake_llm([
        _Stream([long_trace]),
        _Stream([_delta(content="Direct answer after the ceiling.")]),
    ])

    final = _post(
        "Ποια είναι η θέση σας για τη χρηματοδότηση των πανεπιστημίων;")[-1]

    assert final["ok"] is True
    assert final["reply"] == "Direct answer after the ceiling."
    fallback = fake.requests[1]
    assert fallback["extra_body"]["chat_template_kwargs"][
        "enable_thinking"] is False
    assert fallback["max_tokens"] >= 450
    assert "THINKING CEILING REACHED" in fallback["messages"][0]["content"]
    trace = final["deep_thought"]
    assert "Thinking ceiling reached" in trace["reasoning_text"]
    assert trace["actual_reasoning_tokens"] > 1024


def test_streamed_reasoning_deltas_keep_word_boundaries(
        vault, project_root, fake_llm):
    # Providers emit the private trace one token-ish delta at a time.  The
    # audit view must join those deltas verbatim; inserting a newline per
    # delta turned «Kyriakos» into «Kyriak\nos» in saved conversations.
    fake = fake_llm([_Stream([
        _delta(reasoning="The user is "),
        _delta(reasoning="asking about "),
        _delta(reasoning="universities."),
        _delta(content="Η θέση είναι σαφής."),
    ])])

    final = _post(
        "Ποια είναι η θέση σας για τη χρηματοδότηση των πανεπιστημίων;")[-1]

    assert final["ok"] is True
    assert final["reply"] == "Η θέση είναι σαφής."
    assert final["deep_thought"]["reasoning_text"] == (
        "The user is asking about universities.")
