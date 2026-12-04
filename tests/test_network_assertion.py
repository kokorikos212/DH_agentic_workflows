"""The network receiver's argumentation assertion contract.

The live diffusion asks for a small JSON object instead of free prose so each
reaction can enter the Apopsis argument graph with the relation and attack
aspect the persona chose. These tests pin the parser, the prose fallback and
the schema text; the network payload tests use the same parser output.
"""

import json
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402,F401 — binds talos_src

from talos_src.core.agent.turn_budget import TurnBudget  # noqa: E402
from talos_src.core.deliberation.prompts import PromptParseError  # noqa: E402
from talos_src.core.experiment.assertion import (  # noqa: E402
    ASSERTION_ENVELOPE_TOKENS,
    ASSERTION_RETURN_SUFFIX,
    ASSERTION_SCHEMA,
    build_assertion_correction_prompt,
    build_assertion_repair_prompt,
    build_reaction_prompt,
    parse_reaction_assertion,
    plain_text_assertion,
)


def _assertion(**overrides):
    payload = {
        "claim": "The cost estimate is not the whole burden.",
        "relation": "ibis:rebuts",
        "aspect": "insufficient",
        "evidence_ids": [],
    }
    payload.update(overrides)
    return json.dumps(payload)


def test_a_structured_reply_is_parsed_onto_the_argument_vocabulary():
    parsed = parse_reaction_assertion(_assertion())
    assert parsed.structured is True
    assert parsed.fallback is False
    assert parsed.claim == "The cost estimate is not the whole burden."
    assert parsed.relation == "ibis:rebuts"
    assert parsed.aspect == "insufficient"
    assert parsed.stance == "conflict"
    assert parsed.attack is True
    assert parsed.warnings == ()


def test_relation_aliases_normalize_and_derive_the_stance():
    parsed = parse_reaction_assertion(_assertion(
        relation="supports", aspect=None))
    assert parsed.relation == "aif:supports"
    assert parsed.stance == "support"
    assert parsed.aspect is None


def test_an_unknown_relation_falls_back_neutrally_with_a_warning():
    parsed = parse_reaction_assertion(_assertion(relation="because"))
    assert parsed.relation == "ibis:respondsTo"
    assert parsed.stance == "neutral"
    assert any("unknown relation" in warning
               for warning in parsed.warnings)


def test_an_attack_without_an_aspect_is_flagged_not_fabricated():
    parsed = parse_reaction_assertion(_assertion(aspect=None))
    assert parsed.aspect is None
    assert parsed.stance == "conflict"
    assert "conflict stance has no aspect" in parsed.warnings


def test_a_non_attack_aspect_is_ignored():
    parsed = parse_reaction_assertion(_assertion(
        relation="aif:supports", aspect="incorrect"))
    assert parsed.aspect is None
    assert parsed.warnings == ()


def test_verified_evidence_ids_survive_and_unknown_ids_are_rejected():
    parsed = parse_reaction_assertion(
        _assertion(evidence_ids=["chunk-1", "invented", "chunk-1"]),
        allowed_evidence_ids=("chunk-1",))
    assert parsed.evidence_ids == ("chunk-1",)
    assert parsed.rejected_evidence_ids == ("invented",)
    assert any("evidence" in warning for warning in parsed.warnings)


def test_a_plain_prose_reaction_is_a_valid_unstructured_claim():
    parsed = parse_reaction_assertion("  The  proposal matters.  ")
    assert parsed.structured is False
    assert parsed.fallback is True
    assert parsed.claim == "The proposal matters."
    assert parsed.relation == "ibis:respondsTo"
    assert parsed.stance == "neutral"
    assert any("defaulted" in warning for warning in parsed.warnings)


def test_a_fenced_or_prose_wrapped_object_is_accepted():
    raw = (
        "Here is my assertion:\n```json\n"
        + _assertion(relation="ibis:reframes", aspect=None)
        + "\n```\nThank you.")
    parsed = parse_reaction_assertion(raw)
    assert parsed.structured is True
    assert parsed.relation == "ibis:reframes"
    assert parsed.stance == "reframe"


def test_a_json_object_without_a_claim_is_unusable():
    with pytest.raises(PromptParseError, match="claim"):
        parse_reaction_assertion('{"relation": "ibis:rebuts"}')


def test_empty_prose_is_unusable():
    with pytest.raises(PromptParseError):
        plain_text_assertion("   ")


def test_the_summary_is_the_schema_marker_stored_beside_a_message():
    parsed = parse_reaction_assertion(_assertion())
    summary = parsed.summary()
    assert summary["schema"] == ASSERTION_SCHEMA
    assert summary["structured"] is True
    assert summary["fallback"] is False


def test_the_reaction_prompt_names_the_whole_assertion_schema():
    prompt = build_reaction_prompt(
        agent_label="Anna",
        sender_label="Bruno",
        round_number=2,
        move="Response",
        target_concept="the cost",
        incoming="We must fund the retrofit.",
        max_chars=600,
    )
    for key in ("claim", "relation", "aspect", "evidence_ids"):
        assert f'"{key}"' in prompt
    for aspect in ("incorrect", "irrelevant", "insufficient"):
        assert aspect in prompt
    for relation in ("aif:supports", "ibis:rebuts", "ibis:reframes"):
        assert relation in prompt
    assert "600 characters" in prompt
    assert "OUTPUT CONTRACT" in prompt


def test_the_return_suffix_is_the_last_json_instruction():
    assert "entire response must be one JSON object" in ASSERTION_RETURN_SUFFIX
    for key in ("claim", "relation", "aspect", "evidence_ids"):
        assert f'"{key}"' in ASSERTION_RETURN_SUFFIX
    assert "only prose" in ASSERTION_RETURN_SUFFIX


def test_the_correction_prompt_requires_the_schema_again():
    prompt = build_assertion_correction_prompt('{"claim": "cut')
    for key in ("claim", "relation", "aspect", "evidence_ids"):
        assert f'"{key}"' in prompt
    assert "insufficient" in prompt


def test_the_repair_prompt_keeps_the_relation_and_rewrites_the_claim():
    budget = TurnBudget.for_chars(
        300, max_tokens=120)
    prompt = build_assertion_repair_prompt(
        _assertion(), budget=budget, context="The incoming claim.")
    assert "same relation, aspect" in prompt
    assert "300 characters" in prompt
    assert "The incoming claim." in prompt
    assert ASSERTION_ENVELOPE_TOKENS > 0
