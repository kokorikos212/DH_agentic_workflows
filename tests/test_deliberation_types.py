"""Shared deliberation vocabulary: constants, dataclasses, options and errors.

These tests pin the contract every later deliberation task imports. They
exercise the real dataclasses — equality, frozen-ness, independent threading
events and the roster ordering property — with no doubles standing in.
"""

import dataclasses
import sys
import threading
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402,F401 — binds talos_src and the engine roots

from talos_src.core.deliberation import (  # noqa: E402
    AgentProfile,
    DeliberationOptions,
    DeliberationScheme,
    ObserverOutcome,
    PersonalEntry,
    RosterResolution,
    RunControl,
    SchemeTurn,
    TurnRecord,
)
from talos_src.core.deliberation.types import (  # noqa: E402
    ALLOWED_RELATIONS,
    DEFAULT_MAX_CHARS,
    DEFAULT_SCHEME_PATH,
    DISCONNECT_MODES,
    MAX_CONTEXT_CHARS,
    MAX_MAX_CHARS,
    MAX_PRIVATE_NOTE_CHARS,
    MAX_SCHEME_TURNS,
    MAX_TOPIC_CHARS,
    MIN_MAX_CHARS,
    RELATION_ALIASES,
    ROSTER_MODES,
    TOKEN_ACCOUNTING_MODES,
    ArtifactWriteError,
    DeliberationContextTooLarge,
    DeliberationError,
    PersonalLogParseError,
    PromptParseError,
    RegistryFull,
    RosterError,
    SchemeParseError,
    validate_options,
)


def _profile(agent_id: str) -> AgentProfile:
    return AgentProfile(
        agent_id=agent_id,
        label=agent_id.replace("_", " ").title(),
        note_path=f"03_Agents/{agent_id}.md",
        model="deepseek-chat",
        temperature=0.2,
        stage=None,
        system_prompt=f"You are {agent_id}.",
    )


# ── constants ────────────────────────────────────────────────────────────────

def test_constants_match_the_approved_contract():
    assert DEFAULT_SCHEME_PATH == (
        "04_Workflows/parliamentary_deliberation/deliberation_scheme1.md")
    assert MIN_MAX_CHARS == 20
    assert MAX_MAX_CHARS == 2000
    assert MAX_TOPIC_CHARS == 1000
    assert MAX_SCHEME_TURNS == 50
    assert MAX_PRIVATE_NOTE_CHARS == 400
    assert ROSTER_MODES == ("scheme", "vault")
    assert DISCONNECT_MODES == ("stop", "continue")
    assert TOKEN_ACCOUNTING_MODES == ("strict", "partial")
    assert ALLOWED_RELATIONS == (
        "ibis:rebuts", "aif:conflicts", "aif:supports", "ibis:endorses",
        "ibis:reframes", "ibis:respondsTo", "schema:isBasedOn",
    )


def test_relation_aliases_resolve_to_allowed_relations():
    assert RELATION_ALIASES["rebuts"] == "ibis:rebuts"
    assert RELATION_ALIASES["responds-to"] == "ibis:respondsTo"
    assert RELATION_ALIASES["is-based-on"] == "schema:isBasedOn"
    for canonical in RELATION_ALIASES.values():
        assert canonical in ALLOWED_RELATIONS


# ── options ──────────────────────────────────────────────────────────────────

def test_defaults_match_the_approved_contract():
    options = DeliberationOptions()
    assert options == DeliberationOptions("scheme", "stop", "strict")
    assert DEFAULT_MAX_CHARS == 100
    assert MAX_CONTEXT_CHARS == 120_000
    assert "schema:isBasedOn" in ALLOWED_RELATIONS


def test_memory_enabled_defaults_true_and_must_be_bool():
    assert DeliberationOptions().memory_enabled is True
    validate_options(DeliberationOptions(memory_enabled=False))
    with pytest.raises(ValueError, match="memory_enabled"):
        validate_options(DeliberationOptions(memory_enabled="yes"))


def test_apopsis_live_defaults_true_and_must_be_bool():
    assert DeliberationOptions().apopsis_live is True
    validate_options(DeliberationOptions(apopsis_live=False))
    with pytest.raises(ValueError, match="apopsis_live"):
        validate_options(DeliberationOptions(apopsis_live="yes"))


def test_evidence_link_weight_is_one_third():
    from talos_src.core.deliberation.types import EVIDENCE_LINK_WEIGHT
    assert EVIDENCE_LINK_WEIGHT == pytest.approx(1.0 / 3.0)


def test_options_are_positional_in_field_order():
    assert [f.name for f in dataclasses.fields(DeliberationOptions)] == [
        "observer_roster", "on_disconnect", "token_accounting",
        "memory_enabled", "apopsis_live"]
    options = DeliberationOptions("vault", "continue", "partial", False)
    assert options.observer_roster == "vault"
    assert options.on_disconnect == "continue"
    assert options.token_accounting == "partial"
    assert options.memory_enabled is False
    assert options.apopsis_live is True


@pytest.mark.parametrize("field, value", [
    ("observer_roster", "all"),
    ("on_disconnect", "ignore"),
    ("token_accounting", "estimated"),
])
def test_invalid_option_values_are_rejected(field, value):
    options = DeliberationOptions(**{field: value})
    with pytest.raises(ValueError, match=field):
        validate_options(options)


@pytest.mark.parametrize("options", [
    DeliberationOptions(),
    DeliberationOptions("scheme", "continue", "partial"),
    DeliberationOptions("vault", "stop", "strict"),
    DeliberationOptions("vault", "continue", "partial"),
])
def test_valid_options_return_none(options):
    assert validate_options(options) is None


# ── run control ──────────────────────────────────────────────────────────────

def test_run_control_events_are_independent():
    control = RunControl()
    control.cancel_event.set()
    assert control.cancel_event.is_set()
    assert not control.client_disconnected.is_set()


def test_run_control_instances_do_not_share_events():
    first = RunControl()
    second = RunControl()
    assert isinstance(first.cancel_event, threading.Event)
    assert isinstance(first.client_disconnected, threading.Event)
    first.cancel_event.set()
    assert first.cancel_event.is_set()
    assert not second.cancel_event.is_set()


def test_run_control_is_mutable():
    control = RunControl()
    replacement = threading.Event()
    control.cancel_event = replacement
    assert control.cancel_event is replacement


# ── dataclass behavior ───────────────────────────────────────────────────────

def test_dataclass_equality_is_value_based():
    assert SchemeTurn(0, "chair", "open", "topic", "hint") == SchemeTurn(
        0, "chair", "open", "topic", "hint")
    assert SchemeTurn(0, "chair", "open", "topic", "hint") != SchemeTurn(
        1, "chair", "open", "topic", "hint")
    assert DeliberationScheme(Path("scheme.md"), "abc", ()) == DeliberationScheme(
        Path("scheme.md"), "abc", ())
    assert _profile("critic") == _profile("critic")


def test_dataclasses_are_frozen():
    turn = SchemeTurn(0, "chair", "open", "topic", "hint")
    with pytest.raises(dataclasses.FrozenInstanceError):
        turn.speaker = "other"
    options = DeliberationOptions()
    with pytest.raises(dataclasses.FrozenInstanceError):
        options.observer_roster = "vault"
    with pytest.raises(dataclasses.FrozenInstanceError):
        _profile("critic").label = "Other"


def test_personal_entry_fallback_defaults_to_false():
    entry = PersonalEntry(
        1, "chair", "Chair", "claim", "ibis:rebuts", ("turn_000",),
        "opposed", "note")
    assert entry.fallback is False
    assert TurnRecord(
        1, "turn_001", "chair", "analyst", "Analyst", "open", "topic",
        "hint", "reply", (), "ibis:respondsTo", 5, 100, False,
    ).truncated is False
    assert ObserverOutcome("critic", "Critic", "opposed", False, 12.5, None)


# ── roster resolution ────────────────────────────────────────────────────────

def test_roster_agents_put_participants_first_then_observer_only():
    analyst = _profile("analyst")
    critic = _profile("critic")
    observer_one = _profile("observer_one")
    observer_two = _profile("observer_two")
    roster = RosterResolution(
        participants=(analyst, critic),
        observers=(observer_two, analyst, observer_one),
        skipped=({"agent_id": "ghost", "reason": "missing note"},),
        warnings=("duplicate observer skipped",),
    )
    assert roster.agents == (analyst, critic, observer_two, observer_one)


def test_roster_agents_deduplicate_by_agent_id_not_identity():
    analyst = _profile("analyst")
    analyst_copy = dataclasses.replace(analyst, label="Analyst Copy")
    roster = RosterResolution(
        participants=(analyst,),
        observers=(analyst_copy, _profile("observer_one")),
        skipped=(),
        warnings=(),
    )
    assert roster.agents == (analyst, _profile("observer_one"))


def test_roster_agents_without_participants_keep_observer_order():
    roster = RosterResolution(
        participants=(),
        observers=(_profile("observer_two"), _profile("observer_one")),
        skipped=(),
        warnings=(),
    )
    assert [agent.agent_id for agent in roster.agents] == [
        "observer_two", "observer_one"]


# ── errors ───────────────────────────────────────────────────────────────────

def test_errors_share_the_deliberation_base():
    assert issubclass(DeliberationError, Exception)
    for error in (
        SchemeParseError,
        RosterError,
        PromptParseError,
        PersonalLogParseError,
        DeliberationContextTooLarge,
        RegistryFull,
        ArtifactWriteError,
    ):
        assert issubclass(error, DeliberationError)


# ── package exports ──────────────────────────────────────────────────────────

def test_package_exports_only_the_public_dataclasses():
    import talos_src.core.deliberation as deliberation
    from talos_src.core.deliberation import DeliberationOptions as exported

    assert exported is DeliberationOptions
    assert list(deliberation.__all__) == [
        "SchemeTurn",
        "DeliberationScheme",
        "DeliberationOptions",
        "RunControl",
        "AgentProfile",
        "TurnRecord",
        "PersonalEntry",
        "ObserverOutcome",
        "RosterResolution",
    ]
    for name in deliberation.__all__:
        assert getattr(deliberation, name) is not None
    assert not hasattr(deliberation, "DEFAULT_MAX_CHARS")
    assert not hasattr(deliberation, "validate_options")
    assert not hasattr(deliberation, "DeliberationError")
