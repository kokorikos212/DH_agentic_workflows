"""Parametric persona prompt compiler: deterministic, English, testable."""

import re
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402,F401 — binds talos_src

from talos_src.core.agent.persona_prompt_compiler import (  # noqa: E402
    AXIS_DIRECTIVES,
    DEFAULT_MODEL_CONTEXT_TOKENS,
    DEFAULT_SYSTEM2_THRESHOLD,
    PersonaProfile,
    StyleVector,
    compile_or_legacy_prompt,
    compile_parametric_system_prompt,
    estimate_cognitive_budget,
    strip_greek,
)

VECTOR = StyleVector(
    combative_register=1,
    epistemic_grounding=3,
    figurative_concreteness=5,
    formality_syntax=2,
    emotional_temperature=4,
    deliberative_openness=3,
)


def _profile(**overrides) -> PersonaProfile:
    values = {
        "agent_id": "test_agent",
        "display_name": "Test Speaker",
        "persona_anchor": "A social democrat who argues from lived experience.",
        "style_vector": VECTOR,
        "token_capital": 500,
    }
    values.update(overrides)
    return PersonaProfile(**values)


def test_style_vector_requires_six_scores_in_range():
    with pytest.raises(Exception):
        StyleVector(
            combative_register=0,
            epistemic_grounding=3,
            figurative_concreteness=3,
            formality_syntax=3,
            emotional_temperature=3,
            deliberative_openness=3,
        )
    with pytest.raises(Exception):
        StyleVector(
            combative_register=3,
            epistemic_grounding=3,
            figurative_concreteness=3,
            formality_syntax=3,
            emotional_temperature=3,
        )


def test_profile_strips_greek_from_name_and_anchor():
    profile = _profile(
        display_name="Αδαμαντιος Karanastasis",
        persona_anchor="Μιλά για δικαιοσύνη and public services.",
    )

    assert profile.display_name == "Karanastasis"
    assert "δικαιοσύνη" not in profile.persona_anchor
    assert "public services" in profile.persona_anchor


def test_profile_rejects_a_fully_greek_display_name():
    with pytest.raises(Exception):
        _profile(display_name="Αδαμαντιος Καραναστασης")


def test_system2_and_system1_gate_on_cognitive_budget():
    system2 = compile_parametric_system_prompt(
        _profile(token_capital=DEFAULT_SYSTEM2_THRESHOLD))
    system1 = compile_parametric_system_prompt(
        _profile(token_capital=DEFAULT_SYSTEM2_THRESHOLD - 1))

    assert "SYSTEM 2 (Reflective)" in system2
    assert "55-80 words" in system2
    assert "SYSTEM 1 (Heuristic)" in system1
    assert "30-50 words" in system1


def test_mode_override_wins_over_budget():
    prompt = compile_parametric_system_prompt(
        _profile(token_capital=5000, mode_override="system1"))

    assert "SYSTEM 1 (Heuristic)" in prompt


def test_max_chars_clamps_the_word_budget():
    prompt = compile_parametric_system_prompt(
        _profile(token_capital=5000, max_chars=180))

    assert "about 30 words" in prompt
    assert "55-80 words" not in prompt


def test_prompt_uses_axis_directives_and_no_raw_statistics():
    prompt = compile_parametric_system_prompt(_profile())

    assert AXIS_DIRECTIVES["combative_register"][1] in prompt
    assert AXIS_DIRECTIVES["figurative_concreteness"][5] in prompt
    assert "PERSONA ANCHOR: A social democrat" in prompt
    assert "0.0201" not in prompt
    assert "density" not in prompt.lower()
    assert "Mr. Speaker" in prompt  # the prohibition must be visible
    assert "not recorded in the corpus" in prompt
    assert not re.search("[Ͱ-Ͽἀ-῿]", prompt)


def test_empty_anchor_is_omitted():
    prompt = compile_parametric_system_prompt(_profile(persona_anchor=""))

    assert "PERSONA ANCHOR" not in prompt


def test_legacy_body_is_returned_when_no_vector_exists():
    body = "Legacy persona body."

    assert compile_or_legacy_prompt(
        agent_id="legacy",
        display_name="Legacy Speaker",
        persona_anchor="",
        style_vector=None,
        system_prompt=body,
        token_capital=500,
    ) == body


def test_malformed_vector_falls_back_to_the_legacy_body():
    body = "Legacy persona body."

    assert compile_or_legacy_prompt(
        agent_id="legacy",
        display_name="Legacy Speaker",
        persona_anchor="",
        style_vector={"combative_register": 9},
        system_prompt=body,
        token_capital=500,
    ) == body


def test_compile_or_legacy_prompt_compiles_a_mapping():
    prompt = compile_or_legacy_prompt(
        agent_id="test_agent",
        display_name="Test Speaker",
        persona_anchor="An anchor.",
        style_vector=VECTOR.as_dict(),
        system_prompt="Legacy body.",
        token_capital=500,
    )

    assert "You are **Test Speaker**" in prompt
    assert "SYSTEM 2 (Reflective)" in prompt


def test_cognitive_budget_subtracts_prompt_history_and_reserve():
    budget = estimate_cognitive_budget(
        system_prompt="x" * 400,
        history=[{"role": "assistant", "content": "y" * 400}],
        message="z" * 400,
        model_context_tokens=24576,
        reserved_output_tokens=1200,
    )

    assert budget == DEFAULT_MODEL_CONTEXT_TOKENS - 300 - 1200


def test_greek_compiler_requires_concrete_mechanisms_and_oral_register():
    profile = _profile(
        language="el",
        display_name="Δοκιμαστικός Ομιλητής",
        persona_anchor="Μιλάει για τη δημοσιονομική σταθερότητα.")
    prompt = compile_parametric_system_prompt(profile)
    assert "Ονόμασε 2–3 συγκεκριμένα μέτρα πολιτικής" in prompt
    assert "τηλεοπτικής αντιπαράθεσης" in prompt
    assert "συγκεκριμένη δέσμευση ή μέτρο" in prompt
    assert "αφηρημένη αρχή" in prompt


def test_greek_compiler_forbids_synthetic_vocatives():
    profile = _profile(
        language="el",
        display_name="Δοκιμαστικός Ομιλητής",
        persona_anchor="Μιλάει για τη δημοσιονομική σταθερότητα.")
    prompt = compile_parametric_system_prompt(profile)
    assert "φυσικό πληθυντικό" in prompt
    assert "Απαγορεύονται τεχνητές προσφωνήσεις" in prompt
    assert "Κύριε αντίπαλε" in prompt


def test_greek_compiler_enforces_lexical_hygiene_and_turn_novelty():
    profile = _profile(
        language="el",
        display_name="Δοκιμαστικός Ομιλητής",
        persona_anchor="Μιλάει για τη δημοσιονομική σταθερότητα.")
    prompt = compile_parametric_system_prompt(profile)

    assert "ΓΛΩΣΣΙΚΗ ΚΑΘΑΡΟΤΗΤΑ" in prompt
    assert "«Legitimacy» → «νομιμοποίηση»" in prompt
    assert "PSI" in prompt and "ESM" in prompt
    assert "μην επαναλαμβάνεις αυτολεξεί" in prompt


def test_compile_or_legacy_prompt_prepends_the_static_base_prompt():
    prompt = compile_or_legacy_prompt(
        agent_id="test_agent",
        display_name="Test Speaker",
        persona_anchor="An anchor.",
        style_vector=VECTOR.as_dict(),
        system_prompt="Legacy body.",
        base_prompt="LOCKED PERSONA RULES.",
        token_capital=500,
    )

    assert prompt.startswith("LOCKED PERSONA RULES.")
    assert "You are **Test Speaker**" in prompt


def test_core_rag_and_agent_modules_have_no_agent_specific_branch():
    core = PROJECT_ROOT / "src" / "core"
    paths = list((core / "rag").rglob("*.py")) + list(
        (core / "agent").rglob("*.py"))
    paths.append(core / "experiment" / "runner.py")
    offenders = [
        str(path.relative_to(PROJECT_ROOT)) for path in paths
        if "varoufakis" in path.read_text(
            encoding="utf-8", errors="ignore").casefold()
    ]
    assert offenders == []
