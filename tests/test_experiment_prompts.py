# tests/test_experiment_prompts.py
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402,F401

from talos_src.core.experiment.prompts import (  # noqa: E402
    PRIVATE_MARKER,
    PUBLIC_MARKER,
    build_consideration_prompt,
    build_shorten_prompt,
    build_statement_prompt,
)
from talos_src.core.experiment.types import Scenario, SchemaAgent  # noqa: E402

SCENARIO = Scenario(
    title="Harbour", path="EXPERIMENTS/Senarios/Harbour.md",
    schema="EXPERIMENTS/Schemas/triad.canvas", cast=(),
    max_chars=600, topic="Decide the fate of the harbour.", sha256="s" * 64)
ALPHA = SchemaAgent("alpha", "Alpha", "cast/alpha.md", "default", 0.3, "")
BETA = SchemaAgent("beta", "Beta", "cast/beta.md", "default", None, "")


def test_consideration_prompt_contains_only_the_topic():
    prompt = build_consideration_prompt(SCENARIO)
    assert PRIVATE_MARKER in prompt
    assert "Decide the fate of the harbour." in prompt
    assert "no other participant will read it" in prompt
    assert "Alpha" not in prompt


def test_statement_prompt_carries_private_view_and_incoming_only():
    prompt = build_statement_prompt(
        scenario=SCENARIO, speaker=BETA, target=ALPHA,
        private_view="Beta's private view.",
        incoming="Alpha's public claim.", max_chars=600,
        closes_loop=True)
    assert PUBLIC_MARKER in prompt
    assert "Beta's private view." in prompt
    assert "Alpha's public claim." in prompt
    assert "Alpha" in prompt and "Beta" in prompt
    assert "600" in prompt
    assert "Gamma's claim" not in prompt


def test_first_statement_has_no_incoming_section():
    prompt = build_statement_prompt(
        scenario=SCENARIO, speaker=ALPHA, target=BETA,
        private_view="Alpha's private view.", incoming=None,
        max_chars=600, closes_loop=True)
    assert "passed this statement to you" not in prompt
    assert "You open the deliberation." in prompt


def test_shorten_prompt_states_both_lengths():
    prompt = build_shorten_prompt("long text", 812, 600)
    assert "812" in prompt and "600" in prompt
    assert "long text" in prompt
