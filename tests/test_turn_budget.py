"""Turn output budget: one cap for the provider, prompt and validation."""

import hashlib
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402,F401 — binds talos_src

from talos_src.core.agent.turn_budget import (  # noqa: E402
    TurnBudget,
    derive_max_tokens,
    ends_in_complete_sentence,
)


def test_derived_cap_is_close_to_the_visible_ceiling():
    budget = TurnBudget.for_chars(600)

    assert budget.max_tokens == derive_max_tokens(600) == 198
    assert budget.max_words == 100
    assert budget.sentences == 3
    assert 15 <= budget.reserve_words <= 25
    # The old default allowed 1,800 tokens for a 600-character reply.
    assert budget.max_tokens < 600


def test_small_budget_uses_one_complete_sentence():
    budget = TurnBudget.for_chars(100)

    assert budget.sentences == 1
    contract = budget.contract()
    assert "one complete sentence" in contract
    assert "Do not add a second sentence" in contract


def test_contract_names_the_budget_and_style_precedence():
    budget = TurnBudget.for_chars(600)
    contract = budget.contract()

    assert "198 tokens" in contract
    assert "100 words" in contract
    assert "600 characters" in contract
    assert "your conclusion" in contract
    assert "contract wins" in contract
    assert budget.contract_sha256 == hashlib.sha256(
        contract.encode("utf-8")).hexdigest()


def test_explicit_token_cap_wins_but_the_character_ceiling_still_binds():
    budget = TurnBudget.for_chars(600, max_tokens=180)

    assert budget.max_tokens == 180
    assert budget.max_words == 100
    assert "180 tokens" in budget.contract()


def test_repair_reasons_follow_the_provider_and_the_visible_ceiling():
    budget = TurnBudget.for_chars(100)

    assert budget.repair_reasons("A complete sentence.", "stop") == ()
    assert budget.repair_reasons("A" * 101, "stop") == ("over_chars",)
    assert budget.repair_reasons("short", "length") == ("length",)
    assert budget.repair_reasons("A" * 101, "length") == (
        "length", "over_chars")
    # A reply that stops just under the ceiling without a terminal sentence
    # is treated as cut even when the provider says "stop".
    assert budget.repair_reasons("A" * 90, "stop") == ("unterminated",)
    assert budget.repair_reasons("A" * 79, "stop") == ()


def test_repair_prompt_restates_the_same_budget_and_the_claim():
    budget = TurnBudget.for_chars(600)
    prompt = budget.repair_prompt(
        "A previous reply that was cut", context="The incoming claim.")

    assert "198 tokens" in prompt
    assert "3 complete sentences" in prompt
    assert "conclusion" in prompt
    assert "A previous reply that was cut" in prompt
    assert "The incoming claim." in prompt


def test_bound_prefers_a_sentence_boundary_and_marks_the_fallback():
    budget = TurnBudget.for_chars(100)

    assert budget.bound(
        "A complete opening sentence. " + "word " * 100
    ) == "A complete opening sentence."

    bounded = budget.bound("word " * 100)
    assert len(bounded) <= 100
    assert bounded.endswith("…")


def test_bound_marks_an_under_cap_incomplete_reply():
    budget = TurnBudget.for_chars(100)
    bounded = budget.bound("A cut thought")

    assert bounded == "A cut thought …"
    assert len(bounded) <= 100


def test_complete_sentence_detection_ignores_a_trailing_citation():
    assert ends_in_complete_sentence("We fund it. [grpar-1]") is True
    assert ends_in_complete_sentence("We fund it [grpar-1]") is False
    assert ends_in_complete_sentence("We fund it!") is True
    assert ends_in_complete_sentence("") is False
