"""Plurals-powered multi-agent graph creation for the Screen 3 discourse graph.

The existing Screen 3 synthesis path sends the corpus to one agentic pipeline.
This module provides a Plurals-native alternative for multi-speaker
deliberation:

    IssueBrief (Ontology Architect)
        -> ClaimBundle (Claim Extractor)
        -> RelationPlan (Relation Mapper)
        -> deterministic RDF writer
        -> deterministic genre constraints + invariant verification

Each specialist is a ``plurals.agent.Agent`` instantiated with
``persona="random"`` (Plurals' ANES random-persona generator) and a custom
persona template that embeds its instruction artifact from
``agent_instructions/``.  The deterministic writer turns the validated JSON
into Turtle using the same canonical ontology, so the LLM never has to spell
namespaces or balance RDF syntax.
"""

from __future__ import annotations

import hashlib
import json
import logging
import random
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Literal, Mapping, Optional, Sequence, Tuple

import numpy as np
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)
from rdflib import Graph, Literal as RdfLiteral

from ..plurals_runtime import (
    BaseBackend,
    activate_backend,
    get_backend,
    install_plurals_shim,
)
from .constraints import enforce_genre_constraints
from .invariants import (
    PHATIC_TOKENS,
    check_connectivity,
    verify_invariants,
)
from .ontology import (
    ADDRESSED_TO,
    AIF,
    CONCEPT_CLASS,
    DURATION_SECONDS,
    EVIDENCE_CLASS,
    EVIDENCE_GROUNDING_PREDICATE,
    EX,
    FUNDING_SOURCE,
    HAS_PART,
    IBIS,
    IS_BASED_ON,
    JUSTIFICATION_WEIGHT,
    POLICY_INSTRUMENT_CLASS,
    PROV,
    RDF,
    RDFS,
    SCHEMA,
    SKOS,
    SPEECH_ACT_CLASS,
    SPEAKER_PREDICATE,
    TARGET_VALUE,
    XSD,
    bind_prefixes,
)
from .repair import clean_ttl, ttl_parses
from .triage import (
    DiscourseGenre,
    SpeakingTurn,
    detect_discourse_genre,
    parse_speaking_turns,
)

# Plurals imports LiteLLM at module import; install the in-process shim first.
install_plurals_shim()
from plurals.agent import Agent  # noqa: E402


logger = logging.getLogger("talos.core.discourse_graph.plurals_graph")

INSTRUCTIONS_DIR = Path(__file__).resolve().parent / "agent_instructions"
_MANIFEST_PATH = INSTRUCTIONS_DIR / "manifest.json"
DEFAULT_MODEL = "Ar4ikov/Qwen4-35B-A3B-AWQ-INT4-W4A16-ASYM"
DEFAULT_ENDPOINT = "http://139.91.183.23:12345/v1"
DEFAULT_SEED = 20261217


class GraphCreationError(ValueError):
    """The Plurals graph-creation pipeline could not produce a valid graph."""


# ---------------------------------------------------------------------------
# Instruction artifacts
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class InstructionArtifact:
    role: str
    label: str
    stage: int
    file: Path
    shared_contract: str
    prompt: str
    temperature: float
    max_tokens: int
    output: str
    sha256: str


def load_instruction_manifest() -> Dict[str, Any]:
    if not _MANIFEST_PATH.exists():
        raise GraphCreationError(
            f"instruction manifest missing: {_MANIFEST_PATH}")
    manifest = json.loads(_MANIFEST_PATH.read_text(encoding="utf-8"))
    if manifest.get("schema") != "talos-plurals-graph-instructions-v1":
        raise GraphCreationError("unexpected instruction manifest schema")
    if not isinstance(manifest.get("roles"), dict) or not manifest["roles"]:
        raise GraphCreationError("instruction manifest declares no roles")
    return manifest


def load_instruction_artifact(role: str) -> InstructionArtifact:
    """Load the shared ontology contract plus one role's task instructions."""

    manifest = load_instruction_manifest()
    entries = manifest["roles"]
    if role not in entries:
        raise GraphCreationError(
            f"unknown graph-creation role {role!r}; "
            f"available: {sorted(entries)}")
    entry = entries[role]
    shared_path = INSTRUCTIONS_DIR / str(manifest["shared_contract"])
    role_path = INSTRUCTIONS_DIR / str(entry["file"])
    for path in (shared_path, role_path):
        if not path.exists():
            raise GraphCreationError(f"instruction artifact missing: {path}")
    shared = shared_path.read_text(encoding="utf-8").strip()
    role_text = role_path.read_text(encoding="utf-8").strip()
    prompt = (
        f"INSTRUCTION ARTIFACT: {role} — {entry['label']}\n"
        "Follow the shared ontology contract and your role task exactly.\n\n"
        f"{shared}\n\n"
        "--- ROLE TASK ---\n\n"
        f"{role_text}"
    )
    return InstructionArtifact(
        role=role,
        label=str(entry["label"]),
        stage=int(entry["stage"]),
        file=role_path,
        shared_contract=str(shared_path),
        prompt=prompt,
        temperature=float(entry.get("temperature", 0.1)),
        max_tokens=int(entry.get("max_tokens", 1600)),
        output=str(entry.get("output", "")),
        sha256=hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
    )


def list_instruction_artifacts() -> List[InstructionArtifact]:
    manifest = load_instruction_manifest()
    roles = sorted(manifest["roles"].items(), key=lambda item: int(item[1]["stage"]))
    return [load_instruction_artifact(role) for role, _ in roles]


# ---------------------------------------------------------------------------
# Strict stage schemas
# ---------------------------------------------------------------------------

_LOCAL_ID_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]{1,63}$")
_ID_PREFIX = "ex:"


def _normalize_local_id(value: str) -> str:
    text = str(value or "").strip()
    if text.startswith(_ID_PREFIX):
        text = text[len(_ID_PREFIX):]
    if not _LOCAL_ID_RE.fullmatch(text):
        raise ValueError(
            "id must be a local ASCII id beginning with a letter "
            "(2–64 letters/digits/underscores), without a namespace prefix")
    if text.casefold().startswith(("turn_", "claim_")):
        raise ValueError(
            "Turn_<n> and Claim_<n>_<k> are reserved for ex:SpeechAct ids")
    return text


def _check_label(value: str, *, min_words: int, max_words: int = 7) -> str:
    text = " ".join(str(value or "").split())
    words = text.split()
    if not (min_words <= len(words) <= max_words):
        raise ValueError(
            f"label must be {min_words}–{max_words} words, got {len(words)}: {text!r}")
    return text


def _plain_text(value: str, field_name: str) -> str:
    text = str(value or "").strip()
    if not text:
        raise ValueError(f"{field_name} must not be blank")
    return text


class IssueDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    label: str
    question_text: str

    @field_validator("id")
    @classmethod
    def _id(cls, value: str) -> str:
        return _normalize_local_id(value)

    @field_validator("label")
    @classmethod
    def _label(cls, value: str) -> str:
        return _check_label(value, min_words=3)

    @field_validator("question_text")
    @classmethod
    def _question(cls, value: str) -> str:
        return _plain_text(value, "question_text")


class ActorDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    label: str

    @field_validator("id")
    @classmethod
    def _id(cls, value: str) -> str:
        return _normalize_local_id(value)

    @field_validator("label")
    @classmethod
    def _label(cls, value: str) -> str:
        return _check_label(value, min_words=1)


class ConceptDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    label: str

    @field_validator("id")
    @classmethod
    def _id(cls, value: str) -> str:
        return _normalize_local_id(value)

    @field_validator("label")
    @classmethod
    def _label(cls, value: str) -> str:
        return _check_label(value, min_words=1)


class AddresseeDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    label: str
    addressee_of: str

    @field_validator("id", "addressee_of")
    @classmethod
    def _id(cls, value: str) -> str:
        return _normalize_local_id(value)

    @field_validator("label")
    @classmethod
    def _label(cls, value: str) -> str:
        return _check_label(value, min_words=1)

    @model_validator(mode="after")
    def _distinct(self) -> "AddresseeDraft":
        if self.id == self.addressee_of:
            raise ValueError("an addressee cannot be the speaker addressing them")
        return self


class IssueBriefOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    genre: Literal["deliberation", "statement"] = "deliberation"
    root_issue: IssueDraft
    actors: List[ActorDraft] = Field(min_length=1, max_length=24)
    addressees: List[AddresseeDraft] = Field(default_factory=list)
    concepts: List[ConceptDraft] = Field(min_length=1, max_length=8)

    @model_validator(mode="after")
    def _unique_ids(self) -> "IssueBriefOutput":
        actor_ids = {actor.id for actor in self.actors}
        for addressee in self.addressees:
            if addressee.addressee_of not in actor_ids:
                raise ValueError(
                    f"addressee {addressee.id!r} names unknown speaker "
                    f"{addressee.addressee_of!r}")
        ids = [self.root_issue.id, *actor_ids]
        ids.extend(addressee.id for addressee in self.addressees
                   if addressee.id not in actor_ids)
        ids.extend(concept.id for concept in self.concepts)
        if len(ids) != len(set(ids)):
            raise ValueError(
                "issue, actor, addressee and concept ids must be unique")
        return self


class EvidenceDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    label: str
    anchor_text: str
    comment: str = ""

    @field_validator("id")
    @classmethod
    def _id(cls, value: str) -> str:
        return _normalize_local_id(value)

    @field_validator("label")
    @classmethod
    def _label(cls, value: str) -> str:
        return _check_label(value, min_words=1)

    @field_validator("anchor_text")
    @classmethod
    def _anchor(cls, value: str) -> str:
        return _plain_text(value, "anchor_text")

    @field_validator("comment")
    @classmethod
    def _comment(cls, value: str) -> str:
        return str(value or "").strip()


class InstrumentDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    label: str
    mechanism_text: str = ""

    @field_validator("id")
    @classmethod
    def _id(cls, value: str) -> str:
        return _normalize_local_id(value)

    @field_validator("label")
    @classmethod
    def _label(cls, value: str) -> str:
        return _check_label(value, min_words=1)

    @field_validator("mechanism_text")
    @classmethod
    def _mechanism(cls, value: str) -> str:
        return str(value or "").strip()


def _clean_literal_list(value: Any, field_name: str) -> List[str]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise ValueError(f"{field_name} must be a list of strings")
    cleaned: List[str] = []
    for item in value:
        text = _plain_text(item, field_name)
        if text not in cleaned:
            cleaned.append(text)
    return cleaned


class ClaimDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")

    turn: int = Field(ge=1)
    actor_id: str
    position_id: str
    label: str
    claim_text: str
    justification_weight: float = Field(ge=0.0, le=1.0)
    concept_ids: List[str] = Field(min_length=1)
    evidence: List[EvidenceDraft] = Field(default_factory=list)
    policy_instruments: List[InstrumentDraft] = Field(default_factory=list)
    target_values: List[str] = Field(default_factory=list)
    funding_sources: List[str] = Field(default_factory=list)

    @field_validator("actor_id", "position_id")
    @classmethod
    def _id(cls, value: str) -> str:
        return _normalize_local_id(value)

    @field_validator("concept_ids")
    @classmethod
    def _concept_ids(cls, value: List[str]) -> List[str]:
        cleaned = [_normalize_local_id(item) for item in value]
        if len(cleaned) != len(set(cleaned)):
            raise ValueError("concept_ids must not contain duplicates")
        return cleaned

    @field_validator("label")
    @classmethod
    def _label(cls, value: str) -> str:
        return _check_label(value, min_words=3)

    @field_validator("claim_text")
    @classmethod
    def _claim_text(cls, value: str) -> str:
        return _plain_text(value, "claim_text")

    @field_validator("target_values", "funding_sources", mode="before")
    @classmethod
    def _literals(cls, value: Any, info) -> List[str]:
        return _clean_literal_list(value, info.field_name)


class ClaimBundleOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    claims: List[ClaimDraft] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique(self) -> "ClaimBundleOutput":
        positions = [claim.position_id for claim in self.claims]
        if len(positions) != len(set(positions)):
            raise ValueError("position_id values must be unique")
        evidence_ids = [
            item.id for claim in self.claims for item in claim.evidence]
        if len(evidence_ids) != len(set(evidence_ids)):
            raise ValueError("evidence ids must be unique across claims")
        instrument_ids = [
            item.id for claim in self.claims for item in claim.policy_instruments]
        if len(instrument_ids) != len(set(instrument_ids)):
            raise ValueError(
                "policy_instrument ids must be unique across claims")
        return self


_ALLOWED_RELATIONS = (
    "ibis:rebuts", "aif:conflicts", "ibis:endorses",
    "aif:supports", "aif:reframes",
)


class RelationDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source: str
    target: str
    predicate: Literal[
        "ibis:rebuts", "aif:conflicts", "ibis:endorses",
        "aif:supports", "aif:reframes",
    ]
    evidence_text: str = ""

    @field_validator("source", "target")
    @classmethod
    def _id(cls, value: str) -> str:
        return _normalize_local_id(value)

    @model_validator(mode="after")
    def _not_self(self) -> "RelationDraft":
        if self.source == self.target:
            raise ValueError("a relation may not point from a Position to itself")
        return self


class RelationPlanOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    relations: List[RelationDraft] = []

    @model_validator(mode="after")
    def _unique(self) -> "RelationPlanOutput":
        seen = set()
        for relation in self.relations:
            key = (relation.source, relation.target, relation.predicate)
            if key in seen:
                raise ValueError("duplicate relation")
            seen.add(key)
        return self


# ---------------------------------------------------------------------------
# Parsing and semantic validation
# ---------------------------------------------------------------------------

def _strip_code_fences(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


def parse_json_object(text: str) -> Dict[str, Any]:
    clean = _strip_code_fences(str(text or ""))
    try:
        parsed = json.loads(clean)
    except json.JSONDecodeError:
        decoder = json.JSONDecoder()
        parsed = None
        for index, character in enumerate(clean):
            if character != "{":
                continue
            try:
                candidate, _ = decoder.raw_decode(clean[index:])
            except json.JSONDecodeError:
                continue
            if isinstance(candidate, dict):
                parsed = candidate
                break
        if parsed is None:
            raise GraphCreationError(
                "response did not contain a parseable JSON object")
    if not isinstance(parsed, dict):
        raise GraphCreationError("response JSON must be an object")
    return parsed


def _collapse(text: str) -> str:
    return " ".join(str(text or "").split())


def _key(text: str) -> str:
    return _collapse(text).casefold()


_FACILITATOR_LABELS = frozenset({
    "moderator", "moderator:", "chair", "chairperson", "chairman",
    "facilitator", "host", "πρόεδρος", "προεδρος", "συντονιστής",
    "συντονιστης", "συντονίστρια", "συντονιστρια",
})


def _is_facilitator_label(label: str) -> bool:
    key = _key(label).strip(": ")
    if key in _FACILITATOR_LABELS:
        return True
    first = key.split(" ", 1)[0].strip(": ")
    return first in _FACILITATOR_LABELS


def _is_phatic_turn(turn: SpeakingTurn) -> bool:
    cleaned = re.sub(r"[^\w\s-]", "", _key(turn.text)).strip()
    if not cleaned:
        return True
    return cleaned in PHATIC_TOKENS


def _substantive_turns(turns: Sequence[SpeakingTurn]) -> List[SpeakingTurn]:
    return [
        turn for turn in turns
        if not _is_facilitator_label(turn.speaker)
        and not _is_phatic_turn(turn)
    ]


def _validation_message(exc: Exception) -> str:
    if isinstance(exc, ValidationError):
        parts = []
        for error in exc.errors()[:8]:
            location = ".".join(str(part) for part in error.get("loc", ()))
            parts.append(f"{location}: {error.get('msg')}")
        return "; ".join(parts)
    return str(exc)


def _metadata_speaker_label(metadata: Optional[Mapping[str, Any]]) -> str:
    if not isinstance(metadata, Mapping):
        return ""
    for key in ("display_name", "speaker_display_name", "speaker_name",
                "speaker", "speaker_id"):
        value = metadata.get(key)
        if isinstance(value, str) and value.strip():
            return " ".join(value.split())
    return ""


def _metadata_target_label(metadata: Optional[Mapping[str, Any]]) -> str:
    if not isinstance(metadata, Mapping):
        return ""
    for key in ("target_display_name", "target_name", "addressee_display_name",
                "addressee_name", "target"):
        value = metadata.get(key)
        if isinstance(value, str) and value.strip():
            return " ".join(value.split())
    return ""


def _metadata_task_block(metadata: Optional[Mapping[str, Any]]) -> str:
    if not metadata:
        return "METADATA (none supplied)\n{}\n\n"
    return (
        "METADATA (authoritative headers; inspect before prose inference)\n"
        + json.dumps(metadata, ensure_ascii=False, indent=2)
        + "\n\n"
    )


def _validate_issue_brief(
    brief: IssueBriefOutput,
    turns: Sequence[SpeakingTurn],
    genre: DiscourseGenre,
    metadata: Optional[Mapping[str, Any]] = None,
) -> None:
    if genre not in (
        DiscourseGenre.MULTI_SPEAKER_DELIBERATION,
        DiscourseGenre.SINGLE_POSITION_STATEMENT,
    ):
        raise GraphCreationError(
            "the Plurals graph pipeline builds multi-speaker deliberation "
            "and single-speaker statement graphs; detected genre is "
            f"{genre.value!r}")
    expected_brief_genre = (
        "deliberation"
        if genre is DiscourseGenre.MULTI_SPEAKER_DELIBERATION
        else "statement"
    )
    if brief.genre != expected_brief_genre:
        raise GraphCreationError(
            f"IssueBrief genre must be {expected_brief_genre!r} for this corpus")
    expected_speakers = {
        _key(turn.speaker) for turn in _substantive_turns(turns)
        if turn.speaker
    }
    actor_keys = {_key(actor.label) for actor in brief.actors}
    if actor_keys != expected_speakers:
        missing = sorted(expected_speakers - actor_keys)
        extra = sorted(actor_keys - expected_speakers)
        raise GraphCreationError(
            "IssueBrief actors must be exactly the substantive participants "
            f"(missing={missing}, unexpected={extra})")
    for actor in brief.actors:
        if _is_facilitator_label(actor.label):
            raise GraphCreationError(
                f"facilitator/moderator {actor.label!r} must not be an actor")
        if (metadata and _metadata_speaker_label(metadata)
                and _key(actor.label) == "unidentified speaker"):
            raise GraphCreationError(
                "metadata identifies the speaker; do not use "
                "'Unidentified Speaker'")

    actor_by_id = {actor.id: actor for actor in brief.actors}
    actor_labels = {_key(actor.label): actor.id for actor in brief.actors}
    for addressee in brief.addressees:
        if addressee.addressee_of not in actor_by_id:
            raise GraphCreationError(
                f"addressee {addressee.id!r} names unknown speaker "
                f"{addressee.addressee_of!r}")
        if (addressee.id not in actor_by_id
                and _key(addressee.label) in actor_labels):
            raise GraphCreationError(
                f"addressee {addressee.label!r} is already an actor; reuse "
                f"actor id {actor_labels[_key(addressee.label)]!r}")

    target_label = _metadata_target_label(metadata)
    if target_label:
        matched = [
            addressee for addressee in brief.addressees
            if _key(addressee.label) == _key(target_label)
        ]
        if not matched:
            raise GraphCreationError(
                "metadata names an addressee/target "
                f"({target_label!r}); emit a distinct schema:Person addressee "
                "linked with addressee_of")
        if not any(item.addressee_of in actor_by_id for item in matched):
            raise GraphCreationError(
                f"addressee {target_label!r} must be linked to a speaker actor")


def _validate_claims(claims: ClaimBundleOutput, brief: IssueBriefOutput,
                     turns: Sequence[SpeakingTurn]) -> None:
    turn_by_number = {turn.number: turn for turn in turns}
    actor_by_id = {actor.id: actor for actor in brief.actors}
    concept_ids = {concept.id for concept in brief.concepts}
    used_ids = {brief.root_issue.id}
    used_ids.update(actor.id for actor in brief.actors)
    used_ids.update(addressee.id for addressee in brief.addressees)
    used_ids.update(concept_ids)

    substantive = _substantive_turns(turns)
    substantive_numbers = {turn.number for turn in substantive}
    claim_numbers = {claim.turn for claim in claims.claims}
    if claim_numbers != substantive_numbers:
        missing = sorted(substantive_numbers - claim_numbers)
        extra = sorted(claim_numbers - substantive_numbers)
        raise GraphCreationError(
            "ClaimBundle must cover every substantive turn with at least one "
            f"claim (missing_turns={missing}, unexpected_turns={extra})")

    for claim in claims.claims:
        turn = turn_by_number.get(claim.turn)
        if turn is None:
            raise GraphCreationError(f"claim references unknown turn {claim.turn}")
        actor = actor_by_id.get(claim.actor_id)
        if actor is None:
            raise GraphCreationError(
                f"claim actor_id {claim.actor_id!r} is not in IssueBrief")
        if _key(turn.speaker) != _key(actor.label):
            raise GraphCreationError(
                f"claim for turn {claim.turn} has actor {actor.label!r}, "
                f"but the turn speaker is {turn.speaker!r}")
        if _collapse(claim.claim_text) not in _collapse(turn.text):
            raise GraphCreationError(
                f"claim_text for turn {claim.turn} must be a verbatim substring "
                "of the turn text")
        unknown_concepts = [
            cid for cid in claim.concept_ids if cid not in concept_ids]
        if unknown_concepts:
            raise GraphCreationError(
                f"claim {claim.position_id!r} uses unknown concepts "
                f"{unknown_concepts}")
        if claim.position_id in used_ids:
            raise GraphCreationError(
                f"position_id {claim.position_id!r} collides with another id")
        used_ids.add(claim.position_id)
        for evidence in claim.evidence:
            if evidence.id in used_ids:
                raise GraphCreationError(
                    f"evidence id {evidence.id!r} collides with another id")
            used_ids.add(evidence.id)
            if _collapse(evidence.anchor_text) not in _collapse(turn.text):
                raise GraphCreationError(
                    f"evidence anchor_text for {evidence.id!r} must be a "
                    "verbatim substring of the turn text")
        for instrument in claim.policy_instruments:
            if instrument.id in used_ids:
                raise GraphCreationError(
                    f"policy_instrument id {instrument.id!r} collides with "
                    "another id")
            used_ids.add(instrument.id)


def _validate_relations(relations: RelationPlanOutput,
                        claims: ClaimBundleOutput) -> None:
    positions = {claim.position_id for claim in claims.claims}
    ordered_pairs: Dict[Tuple[str, str], str] = {}
    disagreement: set[Tuple[str, str]] = set()
    for relation in relations.relations:
        if relation.source not in positions or relation.target not in positions:
            raise GraphCreationError(
                "relation endpoints must be position_id values from the "
                f"ClaimBundle: {relation.source!r} -> {relation.target!r}")
        pair = (relation.source, relation.target)
        if pair in ordered_pairs:
            raise GraphCreationError(
                f"duplicate relation for {pair[0]} -> {pair[1]}")
        ordered_pairs[pair] = relation.predicate
        if relation.predicate in ("ibis:rebuts", "aif:conflicts"):
            disagreement.add(pair)
    for source, target in disagreement:
        if (target, source) in disagreement:
            raise GraphCreationError(
                f"disagreement must be directed, not bidirectional: "
                f"{source} <-> {target}")


# ---------------------------------------------------------------------------
# Deterministic RDF writer
# ---------------------------------------------------------------------------

_RELATION_URIS = {
    "ibis:rebuts": IBIS.rebuts,
    "aif:conflicts": AIF.conflicts,
    "ibis:endorses": IBIS.endorses,
    "aif:supports": AIF.supports,
    "aif:reframes": AIF.reframes,
}


def _estimate_duration(turn: SpeakingTurn) -> float:
    words = len(turn.text.split())
    return max(1.0, round(words / 2.5, 2))


def compile_graph_ttl(*, brief: IssueBriefOutput, claims: ClaimBundleOutput,
                      relations: RelationPlanOutput,
                      turns: Sequence[SpeakingTurn]) -> str:
    """Serialize a validated plan to Turtle with canonical ontology terms."""

    turn_by_number = {turn.number: turn for turn in turns}
    actor_by_id = {actor.id: actor for actor in brief.actors}
    concept_by_id = {concept.id: concept for concept in brief.concepts}
    used_concept_ids: List[str] = []
    for claim in claims.claims:
        for concept_id in claim.concept_ids:
            if concept_id not in used_concept_ids:
                used_concept_ids.append(concept_id)

    graph = Graph()
    bind_prefixes(graph)

    issue_uri = EX[brief.root_issue.id]
    graph.add((issue_uri, RDF.type, IBIS.Issue))
    graph.add((issue_uri, RDFS.label, RdfLiteral(brief.root_issue.label)))

    for actor in brief.actors:
        person = EX[actor.id]
        graph.add((person, RDF.type, SCHEMA.Person))
        graph.add((person, RDFS.label, RdfLiteral(actor.label)))

    for addressee in brief.addressees:
        node = EX[addressee.id]
        if addressee.id not in actor_by_id:
            graph.add((node, RDF.type, SCHEMA.Person))
            graph.add((node, RDFS.label, RdfLiteral(addressee.label)))
        graph.add((EX[addressee.addressee_of], ADDRESSED_TO, node))

    for concept_id in used_concept_ids:
        concept = concept_by_id[concept_id]
        node = EX[concept.id]
        graph.add((node, RDF.type, CONCEPT_CLASS))
        graph.add((node, RDFS.label, RdfLiteral(concept.label)))

    claims_by_turn: Dict[int, List[ClaimDraft]] = {}
    for claim in claims.claims:
        position = EX[claim.position_id]
        actor = actor_by_id[claim.actor_id]
        person = EX[actor.id]
        claims_by_turn.setdefault(claim.turn, []).append(claim)

        graph.add((position, RDF.type, IBIS.Position))
        graph.add((position, RDF.type, AIF["I-node"]))
        graph.add((position, RDFS.label, RdfLiteral(claim.label)))
        graph.add((position, AIF.claimText,
                   RdfLiteral(_collapse(claim.claim_text))))
        graph.add((position, JUSTIFICATION_WEIGHT,
                   RdfLiteral(float(claim.justification_weight),
                              datatype=XSD.float)))
        graph.add((position, IBIS.respondsTo, issue_uri))
        for concept_id in claim.concept_ids:
            graph.add((position, SKOS.related, EX[concept_id]))
        graph.add((person, IBIS.asserts, position))

        for target_value in claim.target_values:
            graph.add((position, TARGET_VALUE,
                       RdfLiteral(_collapse(target_value))))
        for funding_source in claim.funding_sources:
            graph.add((position, FUNDING_SOURCE,
                       RdfLiteral(_collapse(funding_source))))

        for instrument in claim.policy_instruments:
            node = EX[instrument.id]
            graph.add((node, RDF.type, POLICY_INSTRUMENT_CLASS))
            graph.add((node, RDFS.label, RdfLiteral(instrument.label)))
            if instrument.mechanism_text:
                graph.add((node, RDFS.comment,
                           RdfLiteral(_collapse(instrument.mechanism_text))))
            graph.add((position, SCHEMA.mentions, node))

        for evidence in claim.evidence:
            node = EX[evidence.id]
            graph.add((node, RDF.type, EVIDENCE_CLASS))
            graph.add((node, RDFS.label, RdfLiteral(evidence.label)))
            graph.add((node, EVIDENCE_GROUNDING_PREDICATE,
                       RdfLiteral(_collapse(evidence.anchor_text))))
            comment = _collapse(evidence.comment) or _collapse(
                evidence.anchor_text)
            graph.add((node, RDFS.comment, RdfLiteral(comment)))
            graph.add((position, IS_BASED_ON, node))
            graph.add((node, AIF.supports, position))

    for turn_number, turn_claims in claims_by_turn.items():
        turn = turn_by_number[turn_number]
        parent = EX[f"Turn_{turn_number}"]
        person = EX[actor_by_id[turn_claims[0].actor_id].id]
        graph.add((parent, RDF.type, SPEECH_ACT_CLASS))
        graph.add((parent, RDF.type, PROV.Activity))
        graph.add((parent, RDFS.label,
                   RdfLiteral(f"Turn {turn_number} Speech Act")))
        graph.add((parent, SPEAKER_PREDICATE, person))
        graph.add((parent, DURATION_SECONDS,
                   RdfLiteral(_estimate_duration(turn), datatype=XSD.float)))

        if len(turn_claims) == 1:
            graph.add((parent, IBIS.asserts, EX[turn_claims[0].position_id]))
        else:
            for part_index, claim in enumerate(turn_claims, start=1):
                child = EX[f"Claim_{turn_number}_{part_index}"]
                graph.add((child, RDF.type, SPEECH_ACT_CLASS))
                graph.add((child, RDF.type, PROV.Activity))
                graph.add((child, RDFS.label,
                           RdfLiteral(
                               f"Claim {turn_number}.{part_index} Speech Act")))
                graph.add((child, SPEAKER_PREDICATE, person))
                graph.add((child, IBIS.asserts, EX[claim.position_id]))
                graph.add((parent, HAS_PART, child))

    for relation in relations.relations:
        graph.add((
            EX[relation.source],
            _RELATION_URIS[relation.predicate],
            EX[relation.target],
        ))

    return graph.serialize(format="turtle")


# ---------------------------------------------------------------------------
# Post-generation annotation audit
# ---------------------------------------------------------------------------

_QUANTITATIVE_PATTERNS = (
    ("currency", re.compile(
        r"(?:€\s?\d[\d.,]*|\d[\d.,]*\s?(?:ευρώ|euro|EUR)\b)", re.IGNORECASE)),
    ("percent", re.compile(r"\d+(?:[.,]\d+)?\s?%")),
    ("ranking", re.compile(
        r"(?:\d+(?:st|nd|rd|th)|πρώτ\w*|δεύτερ\w*|τρίτ\w*|τέταρτ\w*|"
        r"πέμπτ\w*|έκτ\w*|έβδομ\w*|όγδο\w*|ένατ\w*|δέκατ\w*|first|second|"
        r"third|fourth|fifth|sixth|seventh|eighth|ninth|tenth)\s+"
        r"(?:χαμηλότερ\w*|υψηλότερ\w*|lowest|highest|largest|smallest)",
        re.IGNORECASE)),
)

_ORDINAL_NUMBERS = {
    "πρωτο": "1", "πρώτο": "1", "δευτερο": "2", "δεύτερο": "2",
    "τριτο": "3", "τρίτο": "3", "τεταρτο": "4", "τέταρτο": "4",
    "πεμπτο": "5", "πέμπτο": "5", "εκτο": "6", "έκτο": "6",
    "εβδομο": "7", "έβδομο": "7", "ογδοο": "8", "όγδοο": "8",
    "ενατο": "9", "ένατο": "9", "δεκατο": "10", "δέκατο": "10",
    "first": "1", "second": "2", "third": "3", "fourth": "4",
    "fifth": "5", "sixth": "6", "seventh": "7", "eighth": "8",
    "ninth": "9", "tenth": "10",
}


def _fold(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", str(text))
    stripped = "".join(
        ch for ch in decomposed if not unicodedata.combining(ch))
    return " ".join(stripped.casefold().split())


def extract_quantitative_anchors(source_text: str) -> List[str]:
    """Deterministic currency/percentage/ranking tokens in a turn."""

    tokens: List[str] = []
    for _kind, pattern in _QUANTITATIVE_PATTERNS:
        for match in pattern.finditer(str(source_text or "")):
            token = " ".join(match.group(0).split())
            if token and token not in tokens:
                tokens.append(token)
    return tokens


def _anchor_digits(token: str) -> str:
    folded = _fold(token)
    digits = re.sub(r"\D", "", token.replace(",", "").replace(".", ""))
    if digits:
        return digits
    for word in re.findall(r"[^\W_]+", folded, flags=re.UNICODE):
        if word in _ORDINAL_NUMBERS:
            return _ORDINAL_NUMBERS[word]
    return ""


def _anchor_matches_literal(token: str, literals: Sequence[str]) -> bool:
    digits = _anchor_digits(token)
    for literal in literals:
        folded = _fold(literal)
        compact = re.sub(r"[.,]", "", folded)
        if digits:
            if digits in re.sub(r"\D", "", compact):
                return True
            ordinal = {
                "1": ("1st", "first", "πρωτο"),
                "2": ("2nd", "second", "δευτερο"),
                "3": ("3rd", "third", "τριτο"),
                "4": ("4th", "fourth", "τεταρτο"),
                "5": ("5th", "fifth", "πεμπτο"),
                "6": ("6th", "sixth", "εκτο"),
                "7": ("7th", "seventh", "εβδομο"),
                "8": ("8th", "eighth", "ογδοο"),
                "9": ("9th", "ninth", "ενατο"),
                "10": ("10th", "tenth", "δεκατο"),
            }.get(digits, ())
            if any(term in folded for term in ordinal):
                return True
        elif all(part in folded for part in _fold(token).split()):
            return True
    return False


def _node_types(graph: Graph, node) -> List[str]:
    return sorted(str(item).rsplit("#", 1)[-1].rsplit("/", 1)[-1]
                  for item in graph.objects(node, RDF.type))


def _scan_is_based_on(graph: Graph) -> Dict[str, Any]:
    violations: List[Dict[str, Any]] = []
    count = 0
    for subject, _predicate, obj in graph.triples((None, IS_BASED_ON, None)):
        count += 1
        object_types = _node_types(graph, obj)
        subject_types = _node_types(graph, subject)
        if "Evidence" not in object_types:
            violations.append({
                "subject": str(subject),
                "object": str(obj),
                "subject_types": subject_types,
                "object_types": object_types,
                "reason": "schema:isBasedOn object is not an ex:Evidence node",
            })
        if "Position" not in subject_types and "SpeechAct" not in subject_types:
            violations.append({
                "subject": str(subject),
                "object": str(obj),
                "subject_types": subject_types,
                "object_types": object_types,
                "reason": ("schema:isBasedOn subject must be an ibis:Position "
                           "or ex:SpeechAct"),
            })
    return {"passed": not violations, "triples": count,
            "violations": violations}


def audit_annotation_graph(ttl: str, source_text: str, *,
                           single_speaker: bool = False) -> Dict[str, Any]:
    """Run the post-generation checks required for policy-speech annotation."""

    graph = Graph()
    try:
        graph.parse(data=ttl, format="turtle")
    except Exception as exc:
        return {"ok": False, "error": f"Turtle did not parse: {exc}"}

    connectivity = check_connectivity(graph)
    is_based_on = _scan_is_based_on(graph)

    evidence_nodes = set(graph.subjects(RDF.type, EVIDENCE_CLASS))
    literals = [
        str(obj) for obj in graph.objects()
        if isinstance(obj, RdfLiteral)
    ]
    source_tokens = extract_quantitative_anchors(source_text)
    matched_tokens = [
        token for token in source_tokens
        if _anchor_matches_literal(token, literals)
    ]
    numeric_warning = bool(
        source_tokens and not matched_tokens and not evidence_nodes)

    rebuts = len(list(graph.triples((None, IBIS.rebuts, None))))
    conflicts = len(list(graph.triples((None, AIF.conflicts, None))))
    conflict_hygiene_passed = (
        (not single_speaker) or (rebuts == 0 and conflicts == 0))

    positions = set(graph.subjects(RDF.type, IBIS.Position))
    bundled: List[str] = []
    for act in graph.subjects(RDF.type, SPEECH_ACT_CLASS):
        asserted = [
            obj for obj in graph.objects(act, IBIS.asserts)
            if obj in positions
        ]
        if len(asserted) > 1:
            bundled.append(str(act).rsplit("/", 1)[-1].rsplit("#", 1)[-1])

    warnings: List[str] = []
    if numeric_warning:
        warnings.append(
            "Numeric target recall: source has quantitative anchors "
            f"{source_tokens!r} but the graph has no matching literals and "
            "no ex:Evidence nodes.")
    if not conflict_hygiene_passed:
        warnings.append(
            "Single-speaker conflict hygiene: expected 0 disagreement edges, "
            f"found ibis:rebuts={rebuts}, aif:conflicts={conflicts}.")
    if bundled:
        warnings.append(
            "Bundled speech acts asserting more than one Position: "
            + ", ".join(sorted(bundled)))
    if not is_based_on["passed"]:
        warnings.append(
            "schema:isBasedOn domain/range violation(s): "
            f"{len(is_based_on['violations'])} triple(s)")

    return {
        "ok": bool(connectivity.get("passed")
                   and is_based_on["passed"]
                   and not bundled),
        "connectivity": {
            "passed": bool(connectivity.get("passed")),
            "isolated_nodes": connectivity.get("violations", []),
            "detail": connectivity.get("detail", ""),
        },
        "is_based_on": is_based_on,
        "numeric_target_recall": {
            "source_tokens": source_tokens,
            "matched_tokens": matched_tokens,
            "unmatched_tokens": [
                token for token in source_tokens if token not in matched_tokens],
            "evidence_node_count": len(evidence_nodes),
            "warning": numeric_warning,
        },
        "conflict_hygiene": {
            "applicable": bool(single_speaker),
            "rebuts": rebuts,
            "conflicts": conflicts,
            "passed": conflict_hygiene_passed,
        },
        "speech_act_assertions": {
            "bundled_speech_acts": sorted(bundled),
            "passed": not bundled,
        },
        "warnings": warnings,
    }


# ---------------------------------------------------------------------------
# Plurals agents and pipeline
# ---------------------------------------------------------------------------

@dataclass
class RoleAgent:
    role: str
    label: str
    artifact: InstructionArtifact
    agent: Any
    persona: str


@dataclass
class RoleTrace:
    role: str
    label: str
    model: str
    persona: str
    instruction_file: str
    instruction_sha256: str
    attempts: int
    response_chars: int
    final_response: str = ""

    def as_dict(self) -> Dict[str, Any]:
        return {
            "role": self.role,
            "label": self.label,
            "model": self.model,
            "persona": self.persona,
            "instruction_file": self.instruction_file,
            "instruction_sha256": self.instruction_sha256,
            "attempts": self.attempts,
            "response_chars": self.response_chars,
            "final_response": self.final_response,
        }


@dataclass
class PluralsGraphResult:
    ttl: str
    report: Dict[str, Any]
    notes: List[str]
    issue_brief: IssueBriefOutput
    claims: ClaimBundleOutput
    relations: RelationPlanOutput
    turns: List[SpeakingTurn]
    agents: List[RoleTrace] = field(default_factory=list)
    used_concept_ids: List[str] = field(default_factory=list)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "schema": "talos-plurals-graph-result-v1",
            "ttl": self.ttl,
            "report": self.report,
            "notes": self.notes,
            "issue_brief": self.issue_brief.model_dump(),
            "claims": self.claims.model_dump(),
            "relations": self.relations.model_dump(),
            "turns": [
                {"turn": turn.number, "speaker": turn.speaker, "text": turn.text}
                for turn in self.turns
            ],
            "agents": [agent.as_dict() for agent in self.agents],
            "used_concept_ids": self.used_concept_ids,
        }


def _agent_template(artifact: InstructionArtifact) -> str:
    return (
        f"{artifact.prompt}\n\n"
        "---\n"
        "PRIVATE REASONING LENS (use it only to reason; never mention it and "
        "never let biographical details enter the JSON):\n"
        "${persona}\n\n"
        "The task contract above takes precedence over persona style. "
        "Return ONE JSON object only, with no markdown fences and no prose."
    )


def build_role_agents(*, model: str = DEFAULT_MODEL,
                      seed: int = DEFAULT_SEED) -> Dict[str, RoleAgent]:
    """Create one Plurals Agent per instruction artifact with a random persona."""

    artifacts = list_instruction_artifacts()
    # Plurals' random ANES sampler uses pandas/numpy sampling without a
    # random_state.  Seed the process RNG so the panel is reproducible.
    random.seed(seed)
    np.random.seed(seed)
    built: Dict[str, RoleAgent] = {}
    for artifact in artifacts:
        template = _agent_template(artifact)
        agent = Agent(
            persona="random",
            persona_template=template,
            model=model,
            kwargs={
                "temperature": artifact.temperature,
                "max_tokens": artifact.max_tokens,
                "seed": seed + artifact.stage,
            },
        )
        built[artifact.role] = RoleAgent(
            role=artifact.role,
            label=artifact.label,
            artifact=artifact,
            agent=agent,
            persona=str(agent.persona or ""),
        )
    return built


def _turn_inventory(turns: Sequence[SpeakingTurn]) -> str:
    return json.dumps([
        {"turn": turn.number, "speaker": turn.speaker, "text": turn.text}
        for turn in turns
    ], ensure_ascii=False, indent=2)


def _stage_one_task(text: str, turns: Sequence[SpeakingTurn],
                    metadata: Optional[Mapping[str, Any]] = None) -> str:
    return (
        "TASK: Produce the IssueBrief JSON for the corpus below.\n\n"
        "CORPUS\n<<<\n"
        f"{text.strip()}\n"
        ">>>\n\n"
        + _metadata_task_block(metadata)
        + "DETERMINISTIC TURN INVENTORY (authoritative turn numbers, speakers "
        "and verbatim text)\n"
        f"{_turn_inventory(turns)}\n\n"
        "Return only the JSON object required by the Ontology Architect role."
    )


def _stage_two_task(text: str, turns: Sequence[SpeakingTurn],
                    brief: IssueBriefOutput,
                    metadata: Optional[Mapping[str, Any]] = None) -> str:
    return (
        "TASK: Produce the ClaimBundle JSON for the corpus below.\n\n"
        "CORPUS\n<<<\n"
        f"{text.strip()}\n"
        ">>>\n\n"
        + _metadata_task_block(metadata)
        + "DETERMINISTIC TURN INVENTORY\n"
        f"{_turn_inventory(turns)}\n\n"
        "VALIDATED ISSUE BRIEF\n"
        f"{json.dumps(brief.model_dump(), ensure_ascii=False, indent=2)}\n\n"
        "Return only the JSON object required by the Claim Extractor role."
    )


def _stage_three_task(text: str, turns: Sequence[SpeakingTurn],
                      brief: IssueBriefOutput,
                      claims: ClaimBundleOutput,
                      metadata: Optional[Mapping[str, Any]] = None) -> str:
    return (
        "TASK: Produce the RelationPlan JSON for the corpus below.\n\n"
        "CORPUS\n<<<\n"
        f"{text.strip()}\n"
        ">>>\n\n"
        + _metadata_task_block(metadata)
        + "DETERMINISTIC TURN INVENTORY\n"
        f"{_turn_inventory(turns)}\n\n"
        "VALIDATED ISSUE BRIEF\n"
        f"{json.dumps(brief.model_dump(), ensure_ascii=False, indent=2)}\n\n"
        "VALIDATED CLAIM BUNDLE\n"
        f"{json.dumps(claims.model_dump(), ensure_ascii=False, indent=2)}\n\n"
        "Return only the JSON object required by the Relation Mapper role."
    )


def _run_json_stage(*, role_agent: RoleAgent, task: str,
                    validator, max_attempts: int = 2
                    ) -> Tuple[Any, str, int, RoleTrace]:
    original_task = task
    last_error = ""
    for attempt in range(1, max_attempts + 1):
        response = role_agent.agent.process(task=task)
        if not isinstance(response, str) or not response.strip():
            raise GraphCreationError(
                f"{role_agent.role} returned no response")
        try:
            parsed = parse_json_object(response)
            validated = validator(parsed)
            trace = RoleTrace(
                role=role_agent.role,
                label=role_agent.label,
                model=str(getattr(role_agent.agent, "model", "")),
                persona=role_agent.persona,
                instruction_file=str(role_agent.artifact.file.name),
                instruction_sha256=role_agent.artifact.sha256,
                attempts=attempt,
                response_chars=len(response),
                final_response=response,
            )
            return validated, response, attempt, trace
        except (GraphCreationError, ValidationError, ValueError) as exc:
            last_error = _validation_message(exc)
            if attempt >= max_attempts:
                break
            task = (
                f"{original_task}\n\n"
                "REPAIR REQUIRED. Your previous response violated the role "
                f"contract: {last_error}\n"
                "Return a corrected JSON object only. Do not add prose or "
                "markdown fences."
            )
    raise GraphCreationError(
        f"{role_agent.role} failed validation after {max_attempts} attempt(s): "
        f"{last_error}")


def _prepare_turns(
    text: str,
    genre: DiscourseGenre,
    metadata: Optional[Mapping[str, Any]] = None,
) -> Tuple[List[SpeakingTurn], bool]:
    """Return the turn inventory and whether this is a single-speaker graph."""

    if genre is DiscourseGenre.SINGLE_POSITION_STATEMENT:
        speaker = _metadata_speaker_label(metadata)
        if not speaker:
            parsed = parse_speaking_turns(text)
            if len(parsed) == 1 and parsed[0].speaker:
                speaker = parsed[0].speaker
            else:
                speaker = "Unidentified Speaker"
        return [SpeakingTurn(number=1, speaker=speaker, text=text.strip())], True
    turns = parse_speaking_turns(text)
    return turns, False


def create_graph_from_text(
    text: str,
    *,
    model: str = DEFAULT_MODEL,
    backend: Optional[BaseBackend] = None,
    seed: int = DEFAULT_SEED,
    max_attempts: int = 2,
    metadata: Optional[Mapping[str, Any]] = None,
) -> PluralsGraphResult:
    """Run the Plurals multi-agent pipeline over a speech or deliberation."""

    if not isinstance(text, str) or not text.strip():
        raise GraphCreationError("corpus text must be non-empty")
    if backend is not None:
        activate_backend(backend)
    else:
        get_backend()
    metadata = dict(metadata or {})
    genre = detect_discourse_genre(text)
    if genre not in (
        DiscourseGenre.MULTI_SPEAKER_DELIBERATION,
        DiscourseGenre.SINGLE_POSITION_STATEMENT,
    ):
        raise GraphCreationError(
            "Plurals graph creation supports multi-speaker deliberation and "
            f"single-speaker statements; this corpus was classified as "
            f"{genre.value!r}")
    turns, single_speaker = _prepare_turns(text, genre, metadata)
    if not turns:
        raise GraphCreationError(
            "no speaking turns detected; the graph needs at least one "
            "substantive turn")

    roles = build_role_agents(model=model, seed=seed)
    traces: List[RoleTrace] = []

    issue_brief, _raw1, _att1, trace1 = _run_json_stage(
        role_agent=roles["issue_architect"],
        task=_stage_one_task(text, turns, metadata),
        validator=lambda payload: _validate_issue_payload(
            payload, text=text, turns=turns, genre=genre, metadata=metadata),
        max_attempts=max_attempts,
    )
    traces.append(trace1)

    claims, _raw2, _att2, trace2 = _run_json_stage(
        role_agent=roles["claim_extractor"],
        task=_stage_two_task(text, turns, issue_brief, metadata),
        validator=lambda payload: _validate_claim_payload(
            payload, brief=issue_brief, turns=turns),
        max_attempts=max_attempts,
    )
    traces.append(trace2)

    relations, _raw3, _att3, trace3 = _run_json_stage(
        role_agent=roles["relation_mapper"],
        task=_stage_three_task(text, turns, issue_brief, claims, metadata),
        validator=lambda payload: _validate_relation_payload(
            payload, claims=claims),
        max_attempts=max_attempts,
    )
    traces.append(trace3)

    ttl = compile_graph_ttl(
        brief=issue_brief, claims=claims, relations=relations, turns=turns)
    ttl = clean_ttl(ttl)

    notes: List[str] = []
    constrained, constraint_notes = enforce_genre_constraints(
        ttl, genre, source_text=text)
    if constraint_notes:
        ttl = clean_ttl(constrained)
        notes.extend(constraint_notes)

    audit_source = "" if single_speaker else text
    report = verify_invariants(ttl, source_text=audit_source)
    if not report.get("ok"):
        failed = ", ".join(report.get("failed", []))
        raise GraphCreationError(
            f"compiled graph failed invariant verification ({failed})")

    annotation_audit = audit_annotation_graph(
        ttl, text, single_speaker=single_speaker)
    report["annotation_audit"] = annotation_audit
    if not annotation_audit.get("connectivity", {}).get("passed"):
        raise GraphCreationError(
            "post-generation connectivity check failed: "
            + annotation_audit.get("connectivity", {}).get("detail", ""))
    if not annotation_audit.get("is_based_on", {}).get("passed"):
        raise GraphCreationError(
            "schema:isBasedOn domain/range audit failed: "
            f"{annotation_audit['is_based_on'].get('violations')}")
    if not annotation_audit.get("speech_act_assertions", {}).get("passed"):
        raise GraphCreationError(
            "a SpeechAct asserts more than one Position: "
            f"{annotation_audit['speech_act_assertions'].get('bundled_speech_acts')}")
    explicit_opposition = bool(metadata.get("explicit_opposing_claim"))
    if (single_speaker and not explicit_opposition
            and not annotation_audit.get("conflict_hygiene", {}).get("passed")):
        raise GraphCreationError(
            "single-speaker conflict hygiene failed: disagreement edges "
            "are present without metadata marking explicit opposition")
    notes.extend(annotation_audit.get("warnings", []))

    used_concepts: List[str] = []
    for claim in claims.claims:
        for concept_id in claim.concept_ids:
            if concept_id not in used_concepts:
                used_concepts.append(concept_id)

    return PluralsGraphResult(
        ttl=ttl,
        report=report,
        notes=notes,
        issue_brief=issue_brief,
        claims=claims,
        relations=relations,
        turns=turns,
        agents=traces,
        used_concept_ids=used_concepts,
    )


def _validate_issue_payload(payload: Mapping[str, Any], *, text: str,
                            turns: Sequence[SpeakingTurn],
                            genre: DiscourseGenre,
                            metadata: Optional[Mapping[str, Any]] = None
                            ) -> IssueBriefOutput:
    brief = IssueBriefOutput.model_validate(payload)
    _validate_issue_brief(brief, turns, genre, metadata)
    return brief


def _validate_claim_payload(payload: Mapping[str, Any], *,
                            brief: IssueBriefOutput,
                            turns: Sequence[SpeakingTurn]) -> ClaimBundleOutput:
    claims = ClaimBundleOutput.model_validate(payload)
    _validate_claims(claims, brief, turns)
    return claims


def _validate_relation_payload(payload: Mapping[str, Any], *,
                               claims: ClaimBundleOutput) -> RelationPlanOutput:
    relations = RelationPlanOutput.model_validate(payload)
    _validate_relations(relations, claims)
    return relations


__all__ = [
    "DEFAULT_ENDPOINT",
    "DEFAULT_MODEL",
    "DEFAULT_SEED",
    "GraphCreationError",
    "InstructionArtifact",
    "IssueBriefOutput",
    "ClaimBundleOutput",
    "RelationPlanOutput",
    "PluralsGraphResult",
    "RoleAgent",
    "build_role_agents",
    "compile_graph_ttl",
    "create_graph_from_text",
    "list_instruction_artifacts",
    "load_instruction_artifact",
    "load_instruction_manifest",
    "parse_json_object",
]
