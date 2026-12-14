"""Shared vocabulary for multi-agent deliberation.

Every later deliberation task imports its constants, dataclasses, option
validation and errors from here. Standard library only — this module must stay
importable without rdflib, the OpenAI SDK or the vendored engines.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Literal, Optional

DEFAULT_SCHEME_PATH = "04_Workflows/parliamentary_deliberation/deliberation_scheme1.md"
DEFAULT_MAX_CHARS = 100
MIN_MAX_CHARS = 20
MAX_MAX_CHARS = 2000
MAX_TOPIC_CHARS = 1000
MAX_SCHEME_TURNS = 50
MAX_PRIVATE_NOTE_CHARS = 400
MAX_CONTEXT_CHARS = 120_000
ROSTER_MODES = ("scheme", "vault")
DISCONNECT_MODES = ("stop", "continue")
TOKEN_ACCOUNTING_MODES = ("strict", "partial")
#: One verified evidence link contributes a third of full justification; the
#: metric presets bound the resulting sum at 1.0.
EVIDENCE_LINK_WEIGHT = 1.0 / 3.0
ALLOWED_RELATIONS = (
    "ibis:rebuts", "aif:conflicts", "aif:supports", "ibis:endorses",
    "ibis:reframes", "ibis:respondsTo", "schema:isBasedOn",
)
RELATION_ALIASES = {
    "rebuts": "ibis:rebuts",
    "conflicts": "aif:conflicts",
    "supports": "aif:supports",
    "endorses": "ibis:endorses",
    "reframes": "ibis:reframes",
    "respondsto": "ibis:respondsTo",
    "responds-to": "ibis:respondsTo",
    "isbasedon": "schema:isBasedOn",
    "is-based-on": "schema:isBasedOn",
}


@dataclass(frozen=True)
class SchemeTurn:
    index: int
    speaker: str
    move: str
    target_concept: str
    ontology_hint: str


@dataclass(frozen=True)
class DeliberationScheme:
    source_path: Path
    source_sha256: str
    turns: tuple[SchemeTurn, ...]


@dataclass(frozen=True)
class DeliberationOptions:
    observer_roster: Literal["scheme", "vault"] = "scheme"
    on_disconnect: Literal["stop", "continue"] = "stop"
    token_accounting: Literal["strict", "partial"] = "strict"
    memory_enabled: bool = True
    #: Ask the run to stream per-turn Apopsis scores. A direct engine caller
    #: also passes a live session; the router builds one from ``APOPSIS_*``.
    apopsis_live: bool = True


@dataclass
class RunControl:
    cancel_event: threading.Event = field(default_factory=threading.Event)
    client_disconnected: threading.Event = field(default_factory=threading.Event)


@dataclass(frozen=True)
class AgentProfile:
    agent_id: str
    label: str
    note_path: str          # vault-relative, POSIX spelling
    model: str
    temperature: Optional[float]
    stage: Optional[str]
    system_prompt: str
    seed: Optional[int] = None
    top_p: Optional[float] = None
    max_tokens: Optional[int] = None
    #: Mined parametric metadata, when the persona note carries it.
    persona_anchor: str = ""
    style_vector: Optional[Any] = None


@dataclass(frozen=True)
class TurnRecord:
    index: int
    id: str                 # "turn_001"
    speaker: str            # scheme speaker / agent id
    agent_id: str
    label: str
    move: str
    target_concept: str
    ontology_hint: str
    reply: str
    responds_to: tuple[str, ...]
    relation: str
    char_count: int
    max_chars: int
    truncated: bool
    evidence_ids: tuple[str, ...] = ()
    rejected_evidence_ids: tuple[str, ...] = ()
    #: The aspect of an attack (``incorrect``/``irrelevant``/``insufficient``);
    #: None for every other relation and for an older log that lacks one.
    aspect: Optional[str] = None
    #: Replayable prompt/style/decoding provenance for this turn.
    execution_envelope: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PersonalEntry:
    turn: int
    speaker: str
    speaker_label: str
    public_claim: str
    relation: str
    targets: tuple[str, ...]
    stance: str
    note: str
    fallback: bool = False
    #: ``incorrect`` | ``irrelevant`` | ``insufficient`` for a conflict; None
    #: for other stances and for an older log that predates aspects.
    aspect: Optional[str] = None


@dataclass(frozen=True)
class ObserverOutcome:
    agent_id: str
    label: str
    stance: str
    fallback: bool
    ms: float
    total_tokens: Optional[int]


@dataclass(frozen=True)
class RosterResolution:
    participants: tuple[AgentProfile, ...]
    observers: tuple[AgentProfile, ...]
    skipped: tuple[Dict[str, str], ...]
    warnings: tuple[str, ...]

    @property
    def agents(self) -> tuple[AgentProfile, ...]:
        """Participants first, then observer-only agents in observer order."""
        participant_ids = {p.agent_id for p in self.participants}
        return self.participants + tuple(
            o for o in self.observers if o.agent_id not in participant_ids)


class DeliberationError(Exception): ...


class SchemeParseError(DeliberationError): ...


class RosterError(DeliberationError): ...


class PromptParseError(DeliberationError): ...


class PersonalLogParseError(DeliberationError): ...


class DeliberationContextTooLarge(DeliberationError): ...


class RegistryFull(DeliberationError): ...


class ArtifactWriteError(DeliberationError): ...


def validate_options(options: DeliberationOptions) -> None:
    """Raise ValueError naming the field for any value outside its mode tuple."""
    for name, modes in (
        ("observer_roster", ROSTER_MODES),
        ("on_disconnect", DISCONNECT_MODES),
        ("token_accounting", TOKEN_ACCOUNTING_MODES),
    ):
        if getattr(options, name) not in modes:
            raise ValueError(f"{name} must be one of {modes}")
    if not isinstance(options.memory_enabled, bool):
        raise ValueError("memory_enabled must be a bool")
    if not isinstance(options.apopsis_live, bool):
        raise ValueError("apopsis_live must be a bool")
