"""Plurals-powered multi-agent graph creation for the Screen 3 discourse graph.

The existing Screen 3 synthesis path sends the corpus to one agentic pipeline.
This module provides a Plurals-native alternative for multi-speaker
deliberation:

    IssueBrief (Ontology Architect)
        -> ClaimBundle (Claim Extractor)
        -> RelationPlan (Relation Mapper)
        -> deterministic RDF writer
        -> deterministic genre constraints + invariant verification

Each specialist is a ``plurals.agent.Agent`` instantiated with a deliberate
role-specialist persona from ``agent_instructions/manifest.json`` and a
custom persona template that embeds its instruction artifact from
``agent_instructions/``.  The deterministic writer turns the validated JSON
into Turtle using the same canonical ontology, so the LLM never has to spell
namespaces or balance RDF syntax.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import time
import unicodedata
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Mapping, Optional, Sequence, Tuple

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)
from rdflib import Graph, Literal as RdfLiteral

from ..agent.language import is_greek, uses_greek_repetition_penalty
from ..plurals_runtime import (
    BaseBackend,
    activate_backend,
    clear_last_completion,
    get_backend,
    install_plurals_shim,
    take_last_completion,
)
from ..telemetry import log_pipeline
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

#: Adaptive chunking thresholds (overridable by tests or deployment env).
#: Inputs above either limit are processed in overlapping/paragraph chunks so a
#: single request never has to carry the whole corpus through every stage.
MAX_SINGLE_PASS_CHARS = int(
    os.environ.get("TALOS_PLURALS_MAX_SINGLE_PASS_CHARS", "8000"))
MAX_SINGLE_PASS_TURNS = int(
    os.environ.get("TALOS_PLURALS_MAX_SINGLE_PASS_TURNS", "12"))
CHUNK_MAX_TURNS = int(
    os.environ.get("TALOS_PLURALS_CHUNK_MAX_TURNS", "4"))
CHUNK_OVERLAP_TURNS = int(
    os.environ.get("TALOS_PLURALS_CHUNK_OVERLAP_TURNS", "1"))
CHUNK_MAX_CHARS = int(
    os.environ.get("TALOS_PLURALS_CHUNK_MAX_CHARS", "6000"))
#: Greek tokenization/output is denser; smaller windows keep Greek JSON
#: responses inside the output-token budget and reduce schema drift.
GREEK_MAX_SINGLE_PASS_CHARS = int(
    os.environ.get("TALOS_PLURALS_GREEK_MAX_SINGLE_PASS_CHARS", "5000"))
GREEK_CHUNK_MAX_CHARS = int(
    os.environ.get("TALOS_PLURALS_GREEK_CHUNK_MAX_CHARS", "3000"))
GREEK_REPETITION_PENALTY = float(
    os.environ.get("TALOS_PLURALS_GREEK_REPETITION_PENALTY", "1.06"))


def _single_pass_char_limit(text: str) -> int:
    if is_greek(text):
        return max(1, min(MAX_SINGLE_PASS_CHARS,
                          GREEK_MAX_SINGLE_PASS_CHARS))
    return max(1, MAX_SINGLE_PASS_CHARS)


def _chunk_char_limit(text: str) -> int:
    if is_greek(text):
        return max(1, min(CHUNK_MAX_CHARS, GREEK_CHUNK_MAX_CHARS))
    return max(1, CHUNK_MAX_CHARS)


class GraphCreationError(ValueError):
    """The Plurals graph-creation pipeline could not produce a valid graph."""

    def __init__(self, message: str, *, reason_code: str = "graph_creation_error",
                 chunk_index: Optional[int] = None):
        super().__init__(message)
        self.reason_code = reason_code
        self.chunk_index = chunk_index


_TIMEOUT_RE = re.compile(
    r"timeout|timed out|time out|deadline exceeded|read timeout", re.IGNORECASE)
_CONTEXT_RE = re.compile(
    r"context(?: window)?|maximum context|too many tokens|token limit|"
    r"prompt is too long|input length|max(?:imum)? tokens|exceeds.*token",
    re.IGNORECASE)
_CONNECTION_RE = re.compile(
    r"connection|connecterror|network|unreachable|refused|reset by peer|"
    r"name resolution|dns", re.IGNORECASE)


def _looks_truncated_json(text: str) -> bool:
    """Heuristic for an incomplete JSON response cut off mid-serialization."""

    clean = str(text or "").strip()
    if not clean:
        return True
    if clean.startswith("```"):
        clean = re.sub(r"^```(?:json)?\s*", "", clean, flags=re.IGNORECASE)
    stripped = clean.rstrip()
    if not stripped:
        return True
    if stripped[-1] not in "}]":
        # A JSON object/array prefix that still carries a quoted key or a
        # colon is the signature of a response cut off mid-serialization;
        # malformed non-JSON text (e.g. "{not valid json") is a parse error
        # that the repair retry should still attempt.
        if stripped[:1] in "{[" and ('"' in stripped or ":" in stripped):
            return True
        return False
    if stripped.count("{") > stripped.count("}") or (
            stripped.count("[") > stripped.count("]")):
        return bool('"' in stripped or ":" in stripped)
    return False


def _reason_from_message(message: str, *, default: str = "stage_error") -> str:
    text = str(message or "")
    if _TIMEOUT_RE.search(text):
        return "timeout"
    if _CONTEXT_RE.search(text):
        return "context_overflow"
    if _CONNECTION_RE.search(text):
        return "connection_error"
    return default


def _reason_code_for_exception(exc: BaseException) -> str:
    code = getattr(exc, "reason_code", "")
    if code and code != "graph_creation_error":
        return str(code)
    return _reason_from_message(str(exc), default=code or "graph_creation_error")


def _audit_event(event: str, audit_id: str, data: Optional[Dict[str, Any]] = None,
                 *, level: str = "info") -> None:
    """Write one graph-creation audit row to the telemetry pipeline stream.

    The Telemetry Workbench (the log dock) reads this stream, so every row is
    visible there under All or Pipeline.  Telemetry is best-effort: a logging
    failure must never break graph creation.
    """

    payload: Dict[str, Any] = {"audit_id": audit_id}
    if data:
        payload.update(data)
    try:
        log_pipeline(event, payload, level=level)
    except Exception:  # noqa: BLE001 - audit must not break the pipeline
        logger.debug("plurals graph telemetry emit failed", exc_info=True)
    try:
        from ..synthesis_jobs import notify_synthesis_progress
        notify_synthesis_progress(audit_id, event, payload)
    except Exception:  # noqa: BLE001 - progress must not break synthesis
        pass


# ---------------------------------------------------------------------------
# Instruction artifacts
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class InstructionArtifact:
    role: str
    label: str
    persona: str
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
    persona = " ".join(str(entry.get("persona") or "").split())
    if not persona or persona.strip().lower() == "random":
        raise GraphCreationError(
            f"role {role!r} declares no role-specialist persona")
    return InstructionArtifact(
        role=role,
        label=str(entry["label"]),
        persona=persona,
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
    actors: List[ActorDraft] = Field(min_length=1, max_length=64)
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
        # Evidence and policy-instrument nodes may legitimately be shared by
        # several Positions in a corpus (one statute, one programme).  Their
        # ids are checked in _validate_claims so identical shared nodes merge
        # and conflicting definitions are still rejected.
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


def _parse_json_payload(text: str) -> Any:
    """Parse a JSON object or array, salvaging objects from a cut-off array."""

    clean = _strip_code_fences(str(text or ""))
    try:
        return json.loads(clean)
    except json.JSONDecodeError:
        pass
    decoder = json.JSONDecoder()
    if clean.lstrip().startswith("["):
        items: List[Any] = []
        position = 0
        while True:
            index = clean.find("{", position)
            if index < 0:
                break
            try:
                candidate, end = decoder.raw_decode(clean[index:])
            except json.JSONDecodeError:
                position = index + 1
                continue
            if isinstance(candidate, dict):
                items.append(candidate)
            position = index + end
        if items:
            return items
    for index, character in enumerate(clean):
        if character not in "{[":
            continue
        try:
            candidate, _ = decoder.raw_decode(clean[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(candidate, (dict, list)):
            return candidate
    raise GraphCreationError(
        "response did not contain a parseable JSON object")


def parse_json_object(text: str) -> Dict[str, Any]:
    parsed = _parse_json_payload(text)
    if not isinstance(parsed, dict):
        raise GraphCreationError("response JSON must be an object")
    return parsed


def _normalize_object_payload(payload: Any, wrapper_keys: Sequence[str]) -> Any:
    if isinstance(payload, list) and len(payload) == 1 and isinstance(
            payload[0], Mapping):
        payload = payload[0]
    if isinstance(payload, Mapping):
        for key in wrapper_keys:
            inner = payload.get(key)
            if isinstance(inner, Mapping):
                return inner
    return payload


def _normalize_claim_payload(payload: Any) -> Any:
    """Accept ClaimBundle, a bare claim object, or a JSON array of claims."""

    if isinstance(payload, list):
        return {"claims": payload}
    if not isinstance(payload, Mapping):
        return payload
    if "claims" in payload:
        claims = payload["claims"]
        if isinstance(claims, Mapping):
            return {**payload, "claims": [dict(claims)]}
        return payload
    for key in ("claim_bundle", "claim", "result", "data"):
        inner = payload.get(key)
        if key == "claim_bundle" and isinstance(inner, Mapping) and "claims" in inner:
            return inner
        if isinstance(inner, Mapping) and "claims" in inner:
            return inner
        if isinstance(inner, list):
            return {"claims": inner}
        if isinstance(inner, Mapping) and "turn" in inner:
            return {"claims": [dict(inner)]}
    if "turn" in payload and any(
            key in payload for key in ("position_id", "actor_id", "claim_text")):
        return {"claims": [dict(payload)]}
    return payload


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


_PROCEDURAL_RE = re.compile(
    r"\b(?:meeting\s+(?:is\s+)?(?:called to order|will come to order|"
    r"adjourned|closed|opened)|call(?:ed|ing)?\s+(?:this\s+)?(?:meeting\s+)?"
    r"to order|adjourn(?:ed|ment)?|minutes\s+of\s+(?:the\s+)?"
    r"(?:last|previous)?\s*meeting|roll call|quorum|agenda|"
    r"apolog(?:y|ies|ize|ise)|i(?:'m| am)\s+(?:running |so )?late|"
    r"running\s+late|sorry\s+(?:i(?:'m| am)\s+)?late|"
    r"lateness|before\s+we\s+begin|welcome\s+(?:everyone|all)|"
    r"good\s+(?:evening|morning|afternoon)\s+(?:everyone|all)|"
    r"thank\s+you\s+(?:all|everyone)|session\s+is\s+(?:now\s+)?"
    r"(?:open|opened|closed|adjourned)|we\s+(?:will\s+)?(?:now\s+)?"
    r"(?:begin|start|move\s+to|close)|for\s+the\s+(?:record|minutes)|"
    r"συνεδρ[ιί]αση|ημερ[ηή]σια\s+δι[αά]ταξη|πρακτικ[αά]|απαρτ[ιί]α|"
    r"καθυστ[εέ]ρ|συ[γγ]ν[ωώ]μη|καλωσ[οό]ρισ|ξεκιν[αά]με|"
    r"[εέ]ναρξη\s+της\s+συνεδρ[ιί]ασης|λ[ηή]ξη\s+της\s+συνεδρ[ιί]ασης|"
    r"παρ[οό]ντ(?:ες|ων)?)\b",
    re.IGNORECASE,
)


def _is_phatic_turn(turn: SpeakingTurn) -> bool:
    """True for backchannels and short purely procedural/logistics turns.

    PHATIC_TOKENS catches the exact backchannel forms.  Transcripts also carry
    short chair openings/closings and lateness/agenda remarks whose prose is
    longer than one token; these are identified by procedural cue phrases and
    a bounded length so real policy claims are not swallowed.
    """

    cleaned = re.sub(r"[^\w\s-]", "", _key(turn.text)).strip()
    if not cleaned:
        return True
    if cleaned in PHATIC_TOKENS:
        return True
    words = cleaned.split()
    if len(words) <= 55 and _PROCEDURAL_RE.search(cleaned):
        return True
    return False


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
    *,
    total_substantive_turns: Optional[int] = None,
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
    known_non_facilitator_speakers = {
        _key(turn.speaker) for turn in turns
        if turn.speaker and not _is_facilitator_label(turn.speaker)
    }
    actor_keys = {_key(actor.label) for actor in brief.actors}
    missing = sorted(expected_speakers - actor_keys)
    extra = sorted(actor_keys - expected_speakers)
    unknown = [label for label in extra
               if label not in known_non_facilitator_speakers]
    if missing or unknown:
        raise GraphCreationError(
            "IssueBrief actors must cover every substantive participant "
            f"(missing={missing}, unexpected={unknown or extra})")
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
    substantive_count = (total_substantive_turns
                         if total_substantive_turns is not None
                         else len(_substantive_turns(turns)))
    if (genre is DiscourseGenre.MULTI_SPEAKER_DELIBERATION
            and substantive_count >= 4 and len(brief.concepts) < 3):
        raise GraphCreationError(
            "a multi-turn deliberation needs 3–5 distinct skos:Concept hubs "
            "shared across Positions; emit at least 3 grounded concepts "
            "instead of a single generic topic")


def _validate_claims(claims: ClaimBundleOutput, brief: IssueBriefOutput,
                     turns: Sequence[SpeakingTurn], *,
                     allowed_turns: Optional[Sequence[int]] = None,
                     reserved_ids: Optional[Sequence[str]] = None,
                     existing_claims: Optional[ClaimBundleOutput] = None,
                     require_complete: bool = False) -> None:
    turn_by_number = {turn.number: turn for turn in turns}
    actor_by_id = {actor.id: actor for actor in brief.actors}
    concept_ids = {concept.id for concept in brief.concepts}
    base_ids = {brief.root_issue.id}
    base_ids.update(actor.id for actor in brief.actors)
    base_ids.update(addressee.id for addressee in brief.addressees)
    base_ids.update(concept_ids)
    if reserved_ids:
        base_ids.update(str(item) for item in reserved_ids)
    positions_seen: set[str] = set()
    evidence_seen: Dict[str, EvidenceDraft] = {}
    instrument_seen: Dict[str, InstrumentDraft] = {}
    if existing_claims is not None:
        for claim in existing_claims.claims:
            positions_seen.add(claim.position_id)
            for item in claim.evidence:
                evidence_seen.setdefault(item.id, item)
            for item in claim.policy_instruments:
                instrument_seen.setdefault(item.id, item)

    substantive = _substantive_turns(turns)
    substantive_numbers = {turn.number for turn in substantive}
    allowed = (set(allowed_turns) if allowed_turns is not None
               else substantive_numbers)
    claim_numbers = {claim.turn for claim in claims.claims}
    unexpected = sorted(claim_numbers - allowed)
    if unexpected:
        raise GraphCreationError(
            "ClaimBundle contains claims for turns that do not need claims "
            f"(turns={unexpected}; allowed={sorted(allowed)})")
    if require_complete and claim_numbers != substantive_numbers:
        missing = sorted(substantive_numbers - claim_numbers)
        extra = sorted(claim_numbers - substantive_numbers)
        raise GraphCreationError(
            "ClaimBundle must cover every substantive turn with at least one "
            f"claim (missing_turns={missing}, unexpected_turns={extra})")

    for claim in claims.claims:
        turn = turn_by_number.get(claim.turn)
        if turn is None:
            raise GraphCreationError(f"claim references unknown turn {claim.turn}")
        if claim.turn not in allowed:
            raise GraphCreationError(
                f"claim references turn {claim.turn}, which is not in the "
                "requested turns")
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
        if (claim.position_id in base_ids
                or claim.position_id in positions_seen):
            raise GraphCreationError(
                f"position_id {claim.position_id!r} collides with another id")
        positions_seen.add(claim.position_id)
        for evidence in claim.evidence:
            if _collapse(evidence.anchor_text) not in _collapse(turn.text):
                raise GraphCreationError(
                    f"evidence anchor_text for {evidence.id!r} must be a "
                    "verbatim substring of the turn text")
            existing = evidence_seen.get(evidence.id)
            if existing is not None:
                if (_collapse(existing.anchor_text)
                        != _collapse(evidence.anchor_text)):
                    raise GraphCreationError(
                        f"evidence id {evidence.id!r} collides with another "
                        "evidence node using a different anchor_text")
                continue
            if (evidence.id in base_ids or evidence.id in positions_seen
                    or evidence.id in instrument_seen):
                raise GraphCreationError(
                    f"evidence id {evidence.id!r} collides with another id")
            evidence_seen[evidence.id] = evidence
        for instrument in claim.policy_instruments:
            existing = instrument_seen.get(instrument.id)
            if existing is not None:
                if _key(existing.label) != _key(instrument.label):
                    raise GraphCreationError(
                        f"policy_instrument id {instrument.id!r} collides "
                        "with another instrument using a different label")
                continue
            if (instrument.id in base_ids or instrument.id in positions_seen
                    or instrument.id in evidence_seen):
                raise GraphCreationError(
                    f"policy_instrument id {instrument.id!r} collides with "
                    "another id")
            instrument_seen[instrument.id] = instrument


def _claim_reserved_ids(claims: Optional[ClaimBundleOutput]) -> List[str]:
    reserved: List[str] = []
    if claims is None:
        return reserved
    for claim in claims.claims:
        reserved.append(claim.position_id)
        reserved.extend(item.id for item in claim.evidence)
        reserved.extend(item.id for item in claim.policy_instruments)
    return reserved


def _merge_claim_bundles(bundles: Sequence[ClaimBundleOutput]) -> ClaimBundleOutput:
    claims = [
        claim.model_dump()
        for bundle in bundles
        for claim in bundle.claims
    ]
    if not claims:
        raise GraphCreationError("ClaimBundle is empty")
    return ClaimBundleOutput.model_validate({"claims": claims})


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

    known_person_by_label: Dict[str, Any] = {}
    for person in graph.subjects(RDF.type, SCHEMA.Person):
        for label in graph.objects(person, RDFS.label):
            known_person_by_label.setdefault(_key(str(label)), person)
    used_local_ids = {
        brief.root_issue.id,
        *(actor.id for actor in brief.actors),
        *(item.id for item in brief.addressees),
        *(concept.id for concept in brief.concepts),
        *(claim.position_id for claim in claims.claims),
        *(item.id for claim in claims.claims for item in claim.evidence),
        *(item.id for claim in claims.claims
          for item in claim.policy_instruments),
    }

    def _person_for_unclaimed_turn(turn: SpeakingTurn):
        """Reuse an actor/addressee Person or synthesize one for a procedural
        speaker (a named chair, a late councillor), never for generic
        ``Moderator``/``Chair`` labels."""

        label = " ".join(str(turn.speaker or "").split())
        if not label:
            return None
        key = _key(label)
        if key in known_person_by_label:
            return known_person_by_label[key]
        if _is_facilitator_label(label):
            return None
        base = f"Person_Speaker_{turn.number}"
        candidate = base
        suffix = 2
        while candidate in used_local_ids:
            candidate = f"{base}_{suffix}"
            suffix += 1
        used_local_ids.add(candidate)
        node = EX[candidate]
        graph.add((node, RDF.type, SCHEMA.Person))
        graph.add((node, RDFS.label, RdfLiteral(label)))
        known_person_by_label[key] = node
        return node

    for turn in turns:
        turn_number = turn.number
        turn_claims = claims_by_turn.get(turn_number, [])
        parent = EX[f"Turn_{turn_number}"]
        graph.add((parent, RDF.type, SPEECH_ACT_CLASS))
        graph.add((parent, RDF.type, PROV.Activity))
        graph.add((parent, RDFS.label,
                   RdfLiteral(f"Turn {turn_number} Speech Act")))
        graph.add((parent, DURATION_SECONDS,
                   RdfLiteral(_estimate_duration(turn), datatype=XSD.float)))
        if not turn_claims:
            # Purely procedural/phatic turn: keep a SpeechAct but never a
            # Position (Invariant II); attach to the root Issue without an
            # argumentative edge so connectivity (Invariant I) holds.
            person = _person_for_unclaimed_turn(turn)
            if person is not None:
                graph.add((parent, SPEAKER_PREDICATE, person))
            graph.add((parent, EX.phatic, RdfLiteral(True)))
            graph.add((parent, SCHEMA.about, issue_uri))
            continue

        person = EX[actor_by_id[turn_claims[0].actor_id].id]
        graph.add((parent, SPEAKER_PREDICATE, person))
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
            # The decomposed parent carries no ibis:asserts; keep it in the
            # main component with a non-argumentative topic link too.
            graph.add((parent, SCHEMA.about, issue_uri))

    # Safety net: any SpeechAct without ibis:asserts must reach the root Issue
    # via a non-argumentative link (schema:about or prov:wasAssociatedWith).
    for act in sorted(set(graph.subjects(RDF.type, SPEECH_ACT_CLASS)), key=str):
        if list(graph.objects(act, IBIS.asserts)):
            continue
        linked_to_issue = any(
            (act, predicate, issue_uri) in graph
            or (issue_uri, predicate, act) in graph
            for predicate in (SCHEMA.about, PROV.wasAssociatedWith)
        )
        if not linked_to_issue:
            graph.add((act, SCHEMA.about, issue_uri))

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


_CITATION_PATTERNS = (
    re.compile(
        r"\b(?:Article|Art\.?|Section|Sec\.?|Clause|Chapter)\s+\d+[A-Za-z]?\b",
        re.IGNORECASE),
    re.compile(
        r"\b(?:[A-Z][\w'’-]+\s+){1,4}"
        r"(?:Charter|Statute|Directive|Audit|Survey|Ordinance|Regulation|"
        r"Report)\b"),
    re.compile(
        r"\b(?:statute|charter|directive|audit|survey|ordinance|regulation)"
        r"\s+(?:no\.?\s*)?\d+\b", re.IGNORECASE),
    re.compile(r"(?:Άρθρο|Άρ\.?|Αρ\.?)\s+\d+[Α-Ωα-ωA-Za-z]?\b"),
    re.compile(
        r"\b(?:[Α-ΩΆΈΉΊΌΎΏ][\w'’-]+\s+){1,4}"
        r"(?:Χάρτ\w*|Οδηγί\w*|Κανονισμ\w*|Έκθεσ\w*|Έρευν\w*)\b"),
)


def extract_evidence_citations(source_text: str) -> List[str]:
    """Deterministic statutory/empirical citation mentions in the source."""

    tokens: List[str] = []
    for pattern in _CITATION_PATTERNS:
        for match in pattern.finditer(str(source_text or "")):
            token = " ".join(match.group(0).split()).strip(" .,:;")
            if token and token not in tokens:
                tokens.append(token)
    return tokens


def _citation_matches_literals(token: str, literals: Sequence[str]) -> bool:
    folded_token = _fold(token)
    if not folded_token:
        return False
    if any(folded_token in _fold(literal) for literal in literals):
        return True
    words = [word for word in re.findall(r"[^\W_]+", folded_token) if len(word) > 2]
    if words and any(all(word in _fold(literal) for word in words)
                     for literal in literals):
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
        if "Position" not in subject_types:
            violations.append({
                "subject": str(subject),
                "object": str(obj),
                "subject_types": subject_types,
                "object_types": object_types,
                "reason": "schema:isBasedOn subject must be an ibis:Position",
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
    acts = sorted(set(graph.subjects(RDF.type, SPEECH_ACT_CLASS)), key=str)
    issues = set(graph.subjects(RDF.type, IBIS.Issue))
    unasserted_acts = [act for act in acts
                       if not list(graph.objects(act, IBIS.asserts))]
    unattached_acts: List[str] = []
    for act in unasserted_acts:
        attached = any(
            (act, predicate, issue) in graph
            or (issue, predicate, act) in graph
            for predicate in (SCHEMA.about, PROV.wasAssociatedWith)
            for issue in issues
        )
        if not attached:
            unattached_acts.append(
                str(act).rsplit("/", 1)[-1].rsplit("#", 1)[-1])
    for act in acts:
        asserted = [
            obj for obj in graph.objects(act, IBIS.asserts)
            if obj in positions
        ]
        if len(asserted) > 1:
            bundled.append(str(act).rsplit("/", 1)[-1].rsplit("#", 1)[-1])

    concept_positions: Dict[str, int] = {}
    for concept in graph.subjects(RDF.type, SKOS.Concept):
        linked = {
            node for node in list(graph.subjects(SKOS.related, concept))
            + list(graph.objects(concept, SKOS.related))
            if node in positions
        }
        concept_positions[
            str(concept).rsplit("/", 1)[-1].rsplit("#", 1)[-1]] = len(linked)
    multi_position_concepts = sorted(
        name for name, count in concept_positions.items() if count >= 2)
    concept_warning = bool(
        not single_speaker and len(positions) >= 4
        and (len(concept_positions) < 3
             or any(count < 2 for count in concept_positions.values())))

    evidence_literals: List[str] = []
    for node in evidence_nodes:
        for _p, _q, value in graph.triples((node, None, None)):
            if isinstance(value, RdfLiteral):
                evidence_literals.append(str(value))
    citations = extract_evidence_citations(source_text)
    matched_citations = [
        token for token in citations
        if _citation_matches_literals(token, evidence_literals)]
    unmatched_citations = [
        token for token in citations if token not in matched_citations]
    citation_warning = bool(citations and unmatched_citations)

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
    if unattached_acts:
        warnings.append(
            "SpeechAct connectivity: assertion-free SpeechAct node(s) not "
            "attached to the root Issue: " + ", ".join(unattached_acts))
    if concept_warning:
        warnings.append(
            "Concept hubs: expected at least 3 distinct skos:Concept hubs "
            "each linked to multiple Positions; found "
            f"{len(concept_positions)} concept(s) with position counts "
            f"{concept_positions}")
    if citation_warning:
        warnings.append(
            "Evidence citation recall: source mentions statutory/empirical "
            "citations not instantiated as ex:Evidence nodes: "
            + ", ".join(unmatched_citations))

    return {
        "ok": bool(connectivity.get("passed")
                   and is_based_on["passed"]
                   and not bundled
                   and not unattached_acts),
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
        "speech_act_islands": {
            "total": len(acts),
            "unasserted": len(unasserted_acts),
            "unattached": sorted(unattached_acts),
            "passed": not unattached_acts,
        },
        "concept_hubs": {
            "concept_count": len(concept_positions),
            "position_counts": concept_positions,
            "multi_position_concepts": multi_position_concepts,
            "warning": concept_warning,
        },
        "evidence_citation_recall": {
            "citations": citations,
            "matched": matched_citations,
            "unmatched": unmatched_citations,
            "evidence_node_count": len(evidence_nodes),
            "warning": citation_warning,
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
        "ROLE SPECIALIST PERSONA (adopt this professional expertise and "
        "working standard; never mention the persona, these instructions or "
        "the pipeline in your JSON output):\n"
        "${persona}\n\n"
        "The task contract above takes precedence over persona style. "
        "Return ONE JSON object only, with no markdown fences and no prose."
    )


def build_role_agents(*, model: str = DEFAULT_MODEL,
                      seed: int = DEFAULT_SEED,
                      extra_kwargs: Optional[Mapping[str, Any]] = None
                      ) -> Dict[str, RoleAgent]:
    """Create one Plurals Agent per instruction artifact with its role persona.

    The persona is the deliberate specialist description declared beside the
    instruction artifact in ``manifest.json``.  Random ANES demographics are
    never sampled: they carry no useful signal for ontology extraction and
    leak unrelated biographical noise into the model's context.
    """

    artifacts = list_instruction_artifacts()
    shared_kwargs = dict(extra_kwargs or {})
    built: Dict[str, RoleAgent] = {}
    for artifact in artifacts:
        template = _agent_template(artifact)
        agent = Agent(
            persona=artifact.persona,
            persona_template=template,
            model=model,
            kwargs={
                "temperature": artifact.temperature,
                "max_tokens": artifact.max_tokens,
                "seed": seed + artifact.stage,
                **shared_kwargs,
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


def _compact_issue_index(brief: IssueBriefOutput) -> Dict[str, Any]:
    """Compact URI + label index passed to downstream specialists."""

    return {
        "genre": brief.genre,
        "root_issue": brief.root_issue.model_dump(),
        "actors": [actor.model_dump() for actor in brief.actors],
        "addressees": [item.model_dump() for item in brief.addressees],
        "concepts": [concept.model_dump() for concept in brief.concepts],
    }


def _compact_position_index(claims: ClaimBundleOutput,
                            *, max_claim_chars: int = 400) -> List[Dict[str, Any]]:
    positions: List[Dict[str, Any]] = []
    for claim in claims.claims:
        claim_text = _collapse(claim.claim_text)
        if len(claim_text) > max_claim_chars:
            claim_text = claim_text[: max_claim_chars - 1] + "…"
        positions.append({
            "position_id": claim.position_id,
            "turn": claim.turn,
            "actor_id": claim.actor_id,
            "label": claim.label,
            "claim_text": claim_text,
            "concept_ids": list(claim.concept_ids),
            "evidence_anchors": [
                _collapse(item.anchor_text)[:240] for item in claim.evidence
            ],
            "target_values": list(claim.target_values),
            "funding_sources": list(claim.funding_sources),
            "policy_instruments": [
                item.label for item in claim.policy_instruments
            ],
        })
    return positions


def _stage_one_task(text: str, turns: Sequence[SpeakingTurn],
                    metadata: Optional[Mapping[str, Any]] = None) -> str:
    inventory = (_turn_inventory(turns) if turns
                 else json.dumps([{"turn": 1, "speaker": "",
                                   "text": str(text or "")}],
                                 ensure_ascii=False, indent=2))
    return (
        "TASK: Produce the IssueBrief JSON for the turn inventory below.\n\n"
        + _metadata_task_block(metadata)
        + "DETERMINISTIC TURN INVENTORY (authoritative turn numbers, speakers "
        "and verbatim text)\n"
        f"{inventory}\n\n"
        "Return only the JSON object required by the Ontology Architect role."
    )


def _stage_two_task(text: str, turns: Sequence[SpeakingTurn],
                    brief: IssueBriefOutput,
                    metadata: Optional[Mapping[str, Any]] = None, *,
                    context_turns: Optional[Sequence[SpeakingTurn]] = None,
                    chunk_index: Optional[int] = None,
                    total_chunks: Optional[int] = None) -> str:
    prefix = ""
    if chunk_index is not None:
        suffix = f"/{total_chunks}" if total_chunks is not None else ""
        prefix = f"CHUNK {chunk_index}{suffix} OF ADAPTIVE SYNTHESIS\n"
    context_block = ""
    if context_turns:
        context_block = (
            "CONTEXT TURNS (previous window; read for cross-turn context but "
            "DO NOT emit claims for these turns)\n"
            f"{_turn_inventory(context_turns)}\n\n"
        )
    inventory_label = (
        "NEW TURNS TO EXTRACT (emit claims only for these turn numbers)\n"
        if context_turns or chunk_index is not None
        else "DETERMINISTIC TURN INVENTORY (authoritative turn numbers, "
             "speakers and verbatim text)\n"
    )
    return (
        prefix
        + "TASK: Produce the ClaimBundle JSON for the turns below.\n\n"
        + _metadata_task_block(metadata)
        + "COMPACT ISSUE BRIEF INDEX (authoritative ids and labels)\n"
        f"{json.dumps(_compact_issue_index(brief), ensure_ascii=False, indent=2)}"
        "\n\n"
        + context_block
        + inventory_label
        + f"{_turn_inventory(turns)}\n\n"
        "Return only the JSON object required by the Claim Extractor role."
    )


def _stage_three_task(text: str, turns: Sequence[SpeakingTurn],
                      brief: IssueBriefOutput,
                      claims: ClaimBundleOutput,
                      metadata: Optional[Mapping[str, Any]] = None) -> str:
    return (
        "TASK: Produce the RelationPlan JSON for the structured indexes "
        "below.\n\n"
        + _metadata_task_block(metadata)
        + "COMPACT ISSUE BRIEF INDEX (authoritative ids and labels)\n"
        f"{json.dumps(_compact_issue_index(brief), ensure_ascii=False, indent=2)}"
        "\n\n"
        "COMPACT POSITION INDEX (position_id, turn, actor_id, label, verbatim "
        "claim_text, concept ids, evidence anchors, targets, instruments)\n"
        f"{json.dumps(_compact_position_index(claims), ensure_ascii=False, indent=2)}"
        "\n\n"
        "Return only the JSON object required by the Relation Mapper role."
    )


def _extension_task(*, turns: Sequence[SpeakingTurn],
                    missing_turns: Sequence[int],
                    brief: IssueBriefOutput,
                    existing_claims: ClaimBundleOutput,
                    metadata: Optional[Mapping[str, Any]] = None) -> str:
    return (
        "TASK: CONTINUATION/EXTENSION PASS. The previous ClaimBundle omitted "
        "substantive turns. Produce ClaimBundle JSON for ONLY the missing "
        "turn numbers listed below.\n\n"
        + _metadata_task_block(metadata)
        + "COMPACT ISSUE BRIEF INDEX (authoritative ids and labels)\n"
        f"{json.dumps(_compact_issue_index(brief), ensure_ascii=False, indent=2)}"
        "\n\n"
        + "ALREADY EXTRACTED POSITION IDS (do not reuse)\n"
        f"{json.dumps([claim.position_id for claim in existing_claims.claims], ensure_ascii=False)}"
        "\n\n"
        + "MISSING TURNS TO EXTRACT\n"
        f"{_turn_inventory(turns)}\n\n"
        + f"Emit claims only for turn numbers {sorted(missing_turns)!r}. "
        "Return only the JSON object required by the Claim Extractor role."
    )


@dataclass
class TurnChunk:
    index: int
    total: int
    context: List[SpeakingTurn]
    turns: List[SpeakingTurn]

    @property
    def turn_numbers(self) -> List[int]:
        return [turn.number for turn in self.turns]


def chunk_turns(turns: Sequence[SpeakingTurn], *,
                max_turns: Optional[int] = None,
                overlap: Optional[int] = None,
                max_chars: Optional[int] = None) -> List[TurnChunk]:
    """Split turns into overlapping windows (context overlap, no duplicate
    extraction).  The first chunk has no context; each later chunk receives
    the previous ``overlap`` turn(s) as read-only context."""

    ordered = list(turns)
    if not ordered:
        return []
    limit = max(1, int(max_turns or CHUNK_MAX_TURNS))
    overlap_count = max(
        0, int(CHUNK_OVERLAP_TURNS if overlap is None else overlap))
    overlap_count = min(overlap_count, limit - 1)
    char_limit = max(500, int(max_chars or CHUNK_MAX_CHARS))
    raw: List[Tuple[List[SpeakingTurn], List[SpeakingTurn]]] = []
    start = 0
    while start < len(ordered):
        end = start
        chars = 0
        while end < len(ordered) and (end - start) < limit:
            turn_chars = len(ordered[end].text)
            if end > start and chars + turn_chars > char_limit:
                break
            chars += turn_chars
            end += 1
        context = ordered[max(0, start - overlap_count):start]
        raw.append((context, ordered[start:end]))
        start = end
    total = len(raw)
    return [
        TurnChunk(index=index + 1, total=total, context=context, turns=new)
        for index, (context, new) in enumerate(raw)
    ]


def _split_long_paragraph(paragraph: str, max_chars: int) -> List[str]:
    if len(paragraph) <= max_chars:
        return [paragraph]
    sentences = re.split(r"(?<=[.!?;])\s+", paragraph)
    pieces: List[str] = []
    current = ""
    for sentence in sentences:
        if not sentence:
            continue
        if len(sentence) > max_chars:
            if current:
                pieces.append(current)
                current = ""
            start = 0
            while start < len(sentence):
                cut = min(len(sentence), start + max_chars)
                if cut < len(sentence):
                    space = sentence.rfind(" ", start, cut)
                    if space > start + max_chars // 2:
                        cut = space
                pieces.append(sentence[start:cut].strip())
                start = cut
            continue
        candidate = f"{current} {sentence}".strip() if current else sentence
        if len(candidate) > max_chars:
            if current:
                pieces.append(current)
            current = sentence
        else:
            current = candidate
    if current:
        pieces.append(current)
    return [piece for piece in pieces if piece.strip()]


def split_statement_turns(text: str, speaker: str, *,
                          max_chars: Optional[int] = None
                          ) -> List[SpeakingTurn]:
    """Split a long single-speaker statement at paragraph/section boundaries."""

    limit = max(200, int(max_chars or min(MAX_SINGLE_PASS_CHARS,
                                          CHUNK_MAX_CHARS)))
    paragraphs = [part.strip() for part in re.split(r"\n\s*\n+", text.strip())
                  if part.strip()]
    if not paragraphs:
        return []
    pieces: List[str] = []
    for paragraph in paragraphs:
        pieces.extend(_split_long_paragraph(paragraph, limit))
    chunks: List[str] = []
    current = ""
    for piece in pieces:
        candidate = f"{current}\n\n{piece}".strip() if current else piece
        if current and len(candidate) > limit:
            chunks.append(current)
            current = piece
        else:
            current = candidate
    if current:
        chunks.append(current)
    if len(chunks) == 1 and len(chunks[0]) == len(text.strip()):
        return [SpeakingTurn(number=1, speaker=speaker, text=chunks[0])]
    return [
        SpeakingTurn(number=index + 1, speaker=speaker, text=chunk)
        for index, chunk in enumerate(chunks)
    ]


def _statement_speaker(text: str,
                       metadata: Optional[Mapping[str, Any]] = None) -> str:
    speaker = _metadata_speaker_label(metadata)
    if speaker:
        return speaker
    parsed = parse_speaking_turns(text)
    if len(parsed) == 1 and parsed[0].speaker:
        return parsed[0].speaker
    return "Unidentified Speaker"


def _should_chunk(text: str, turns: Sequence[SpeakingTurn]) -> bool:
    return (len(text) > _single_pass_char_limit(text)
            or len(turns) > MAX_SINGLE_PASS_TURNS)


def _run_json_stage(*, role_agent: RoleAgent, task: str,
                    validator, max_attempts: int = 2,
                    stage: str = "", audit_id: str = "",
                    summarize: Optional[Callable[[Any], Dict[str, Any]]] = None,
                    chunk_index: Optional[int] = None,
                    ) -> Tuple[Any, str, int, RoleTrace]:
    original_task = task
    last_error = ""
    last_reason = "validation_error"
    for attempt in range(1, max_attempts + 1):
        stage_started = time.perf_counter()
        stage_name = stage or role_agent.role
        _audit_event("plurals_graph_stage_start", audit_id, {
            "stage": stage_name,
            "role": role_agent.role,
            "attempt": attempt,
            "max_attempts": max_attempts,
            "task_chars": len(task),
            "persona": role_agent.persona,
            "instruction_file": role_agent.artifact.file.name,
            **({"chunk_index": chunk_index} if chunk_index is not None else {}),
        })
        clear_last_completion()
        response = role_agent.agent.process(task=task)
        meta = take_last_completion() or {}
        elapsed_ms = round((time.perf_counter() - stage_started) * 1000, 1)
        finish_reason = meta.get("finish_reason")
        usage = meta.get("usage") if isinstance(meta.get("usage"), dict) else {}
        completion_tokens = usage.get("completion_tokens")
        if not isinstance(response, str) or not response.strip():
            meta_error = str(meta.get("error") or "")
            if meta_error:
                reason_code = _reason_from_message(
                    f"{meta.get('error_type', '')} {meta_error}",
                    default="model_call_failed")
            elif finish_reason == "length":
                reason_code = "truncated_output"
            else:
                reason_code = "empty_response"
            detail = meta_error or "agent returned no response"
            _audit_event("plurals_graph_stage_failed", audit_id, {
                "stage": stage_name,
                "role": role_agent.role,
                "attempt": attempt,
                "elapsed_ms": elapsed_ms,
                "finish_reason": finish_reason,
                "completion_tokens": completion_tokens,
                "reason_code": reason_code,
                "error_type": meta.get("error_type") or "EmptyResponse",
                "error": detail,
                **({"chunk_index": chunk_index}
                   if chunk_index is not None else {}),
            }, level="error")
            raise GraphCreationError(
                f"{role_agent.role} returned no response ({reason_code}): "
                f"{detail[:300]}",
                reason_code=reason_code, chunk_index=chunk_index)
        try:
            parsed = _parse_json_payload(response)
        except (GraphCreationError, ValidationError, ValueError) as exc:
            parse_error = True
            last_error = _validation_message(exc)
            if finish_reason == "length" or _looks_truncated_json(response):
                last_reason = "truncated_output"
            else:
                last_reason = "parse_error"
            log_level = ("error" if attempt >= max_attempts
                         or last_reason == "truncated_output" else "warn")
            _audit_event(
                "plurals_graph_stage_retry"
                if attempt < max_attempts and last_reason != "truncated_output"
                else "plurals_graph_stage_failed",
                audit_id, {
                    "stage": stage_name,
                    "role": role_agent.role,
                    "attempt": attempt,
                    "max_attempts": max_attempts,
                    "elapsed_ms": elapsed_ms,
                    "response_chars": len(response),
                    "finish_reason": finish_reason,
                    "completion_tokens": completion_tokens,
                    "reason_code": last_reason,
                    "error": last_error,
                    **({"chunk_index": chunk_index}
                       if chunk_index is not None else {}),
                }, level=log_level)
            if (attempt >= max_attempts
                    or last_reason == "truncated_output"):
                break
            task = (
                f"{original_task}\n\n"
                "REPAIR REQUIRED. Your previous response violated the role "
                f"contract: {last_error}\n"
                "Return a corrected JSON object only. Do not add prose or "
                "markdown fences."
            )
            continue
        try:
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
            summary = summarize(validated) if summarize is not None else {}
            _audit_event("plurals_graph_stage_complete", audit_id, {
                "stage": stage_name,
                "role": role_agent.role,
                "attempt": attempt,
                "elapsed_ms": elapsed_ms,
                "response_chars": len(response),
                "finish_reason": finish_reason,
                "completion_tokens": completion_tokens,
                "instruction_sha256": role_agent.artifact.sha256[:16],
                **({"chunk_index": chunk_index}
                   if chunk_index is not None else {}),
                **summary,
            })
            return validated, response, attempt, trace
        except (GraphCreationError, ValidationError, ValueError) as exc:
            last_error = _validation_message(exc)
            last_reason = "validation_error"
            log_level = "warn" if attempt < max_attempts else "error"
            _audit_event(
                "plurals_graph_stage_retry" if attempt < max_attempts
                else "plurals_graph_stage_failed",
                audit_id, {
                    "stage": stage_name,
                    "role": role_agent.role,
                    "attempt": attempt,
                    "max_attempts": max_attempts,
                    "elapsed_ms": elapsed_ms,
                    "response_chars": len(response),
                    "finish_reason": finish_reason,
                    "completion_tokens": completion_tokens,
                    "reason_code": last_reason,
                    "error": last_error,
                    **({"chunk_index": chunk_index}
                       if chunk_index is not None else {}),
                }, level=log_level)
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
        f"{role_agent.role} failed after {max_attempts} attempt(s) "
        f"[{last_reason}]: {last_error}",
        reason_code=last_reason, chunk_index=chunk_index)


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


def _summarize_issue_brief(brief: IssueBriefOutput) -> Dict[str, Any]:
    return {
        "root_issue": brief.root_issue.id,
        "root_issue_label": brief.root_issue.label,
        "actor_labels": [actor.label for actor in brief.actors],
        "addressee_labels": [item.label for item in brief.addressees],
        "concept_ids": [concept.id for concept in brief.concepts],
    }


def _summarize_claims(claims: ClaimBundleOutput) -> Dict[str, Any]:
    by_turn: Dict[int, int] = {}
    for claim in claims.claims:
        by_turn[claim.turn] = by_turn.get(claim.turn, 0) + 1
    return {
        "claim_count": len(claims.claims),
        "position_ids": [claim.position_id for claim in claims.claims],
        "label_word_counts": [len(claim.label.split())
                              for claim in claims.claims],
        "multi_claim_turns": sorted(
            turn for turn, count in by_turn.items() if count > 1),
        "evidence_count": sum(len(claim.evidence) for claim in claims.claims),
        "evidence_ids": [item.id for claim in claims.claims
                         for item in claim.evidence],
        "instrument_count": sum(
            len(claim.policy_instruments) for claim in claims.claims),
        "instrument_ids": [item.id for claim in claims.claims
                           for item in claim.policy_instruments],
        "target_value_count": sum(
            len(claim.target_values) for claim in claims.claims),
        "funding_source_count": sum(
            len(claim.funding_sources) for claim in claims.claims),
    }


def _summarize_relations(relations: RelationPlanOutput) -> Dict[str, Any]:
    return {
        "relation_count": len(relations.relations),
        "relations": [
            f"{item.source} {item.predicate} {item.target}"
            for item in relations.relations
        ],
        "predicates": sorted({item.predicate
                              for item in relations.relations}),
    }


def _filter_claims_to_turns(payload: Any, allowed_turns: Sequence[int]) -> Any:
    """Normalize claim payloads and drop claims outside the requested turns."""

    payload = _normalize_claim_payload(payload)
    if not isinstance(payload, Mapping):
        return payload
    raw_claims = payload.get("claims")
    if not isinstance(raw_claims, list):
        return payload
    allowed = {int(number) for number in allowed_turns}
    kept: List[Any] = []
    dropped = 0
    for item in raw_claims:
        if isinstance(item, Mapping):
            try:
                turn = int(item.get("turn"))
            except (TypeError, ValueError):
                kept.append(item)
                continue
            if turn not in allowed:
                dropped += 1
                continue
        kept.append(item)
    if not dropped:
        return payload
    filtered = dict(payload)
    filtered["claims"] = kept
    return filtered


def _validate_issue_payload(payload: Mapping[str, Any], *, text: str,
                            turns: Sequence[SpeakingTurn],
                            genre: DiscourseGenre,
                            metadata: Optional[Mapping[str, Any]] = None,
                            total_substantive_turns: Optional[int] = None
                            ) -> IssueBriefOutput:
    payload = _normalize_object_payload(payload, ("issue_brief", "brief"))
    brief = IssueBriefOutput.model_validate(payload)
    _validate_issue_brief(
        brief, turns, genre, metadata,
        total_substantive_turns=total_substantive_turns)
    return brief


def _validate_chunk_issue_payload(
    payload: Mapping[str, Any], *,
    chunk_turns: Sequence[SpeakingTurn],
    all_turns: Sequence[SpeakingTurn],
    genre: DiscourseGenre,
    metadata: Optional[Mapping[str, Any]] = None,
) -> IssueBriefOutput:
    """Validate an IssueBrief seen only on the first chunk of a large corpus.

    The first window establishes the canonical root Issue, initial concept
    hubs and the speakers it saw; later windows contribute deterministic
    actor nodes and claims.  All actors must still be real non-facilitator
    speakers of the corpus.
    """

    payload = _normalize_object_payload(payload, ("issue_brief", "brief"))
    brief = IssueBriefOutput.model_validate(payload)
    expected_genre = (
        "deliberation"
        if genre is DiscourseGenre.MULTI_SPEAKER_DELIBERATION
        else "statement"
    )
    if brief.genre != expected_genre:
        raise GraphCreationError(
            f"IssueBrief genre must be {expected_genre!r} for this corpus")
    chunk_substantive = {
        _key(turn.speaker) for turn in _substantive_turns(chunk_turns)
        if turn.speaker
    }
    all_substantive = {
        _key(turn.speaker) for turn in _substantive_turns(all_turns)
        if turn.speaker
    }
    all_known = {
        _key(turn.speaker) for turn in all_turns
        if turn.speaker and not _is_facilitator_label(turn.speaker)
    }
    actor_keys = {_key(actor.label) for actor in brief.actors}
    missing = sorted(chunk_substantive - actor_keys)
    extra = sorted(actor_keys - all_substantive)
    unknown = [label for label in extra if label not in all_known]
    if missing or unknown:
        raise GraphCreationError(
            "IssueBrief actors must cover the substantive speakers in this "
            f"chunk and use only corpus speakers (missing={missing}, "
            f"unexpected={unknown or extra})")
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
    total_sub_count = len(_substantive_turns(all_turns))
    if (genre is DiscourseGenre.MULTI_SPEAKER_DELIBERATION
            and total_sub_count >= 4 and len(brief.concepts) < 3):
        raise GraphCreationError(
            "a multi-turn deliberation needs 3–5 distinct skos:Concept hubs "
            "shared across Positions; emit at least 3 grounded concepts "
            "instead of a single generic topic")
    return brief


def _ensure_all_actors(brief: IssueBriefOutput,
                       turns: Sequence[SpeakingTurn]) -> IssueBriefOutput:
    """Add deterministic actor nodes for speakers outside the first chunk."""

    actor_by_label = {_key(actor.label): actor for actor in brief.actors}
    used_ids = {brief.root_issue.id}
    used_ids.update(actor.id for actor in brief.actors)
    used_ids.update(item.id for item in brief.addressees)
    used_ids.update(concept.id for concept in brief.concepts)
    actors = list(brief.actors)
    for turn in _substantive_turns(turns):
        label = " ".join(str(turn.speaker or "").split())
        if not label:
            continue
        key = _key(label)
        if key in actor_by_label:
            continue
        base = f"Person_Speaker_{turn.number}"
        candidate = base
        suffix = 2
        while candidate in used_ids:
            candidate = f"{base}_{suffix}"
            suffix += 1
        used_ids.add(candidate)
        actor = ActorDraft(id=candidate, label=label)
        actors.append(actor)
        actor_by_label[key] = actor
    data = brief.model_dump()
    data["actors"] = [actor.model_dump() for actor in actors]
    return IssueBriefOutput.model_validate(data)


def _validate_partial_claims_payload(
    payload: Mapping[str, Any], *,
    brief: IssueBriefOutput,
    turns: Sequence[SpeakingTurn],
    allowed_turns: Sequence[int],
    existing_claims: Optional[ClaimBundleOutput] = None,
) -> ClaimBundleOutput:
    filtered = _filter_claims_to_turns(payload, allowed_turns)
    claims = ClaimBundleOutput.model_validate(filtered)
    _validate_claims(
        claims, brief, turns,
        allowed_turns=allowed_turns,
        existing_claims=existing_claims,
        require_complete=False)
    return claims


def _missing_substantive_turns(claims: ClaimBundleOutput,
                               turns: Sequence[SpeakingTurn]) -> List[int]:
    expected = {turn.number for turn in _substantive_turns(turns)}
    present = {claim.turn for claim in claims.claims}
    return sorted(expected - present)


def _extract_chunk_claims(
    *,
    role_agent: RoleAgent,
    brief: IssueBriefOutput,
    all_turns: Sequence[SpeakingTurn],
    chunk_index: int,
    total_chunks: int,
    context_turns: Sequence[SpeakingTurn],
    new_turns: Sequence[SpeakingTurn],
    claims_list: List[ClaimDraft],
    traces: List[RoleTrace],
    metadata: Optional[Mapping[str, Any]],
    max_attempts: int,
    audit_id: str,
) -> None:
    substantive_new = [
        turn for turn in new_turns
        if not _is_facilitator_label(turn.speaker)
        and not _is_phatic_turn(turn)
    ]
    if not substantive_new:
        _audit_event("plurals_graph_chunk_skipped", audit_id, {
            "chunk_index": chunk_index,
            "chunk_total": total_chunks,
            "turn_numbers": [turn.number for turn in new_turns],
            "reason": "no_substantive_turns",
        })
        return
    allowed = {turn.number for turn in substantive_new}
    existing = (ClaimBundleOutput.model_validate({
        "claims": [claim.model_dump() for claim in claims_list]})
        if claims_list else None)
    task = _stage_two_task(
        "", new_turns, brief, metadata,
        context_turns=context_turns,
        chunk_index=chunk_index, total_chunks=total_chunks)
    _audit_event("plurals_graph_chunk_start", audit_id, {
        "chunk_index": chunk_index,
        "chunk_total": total_chunks,
        "turn_numbers": sorted(allowed),
        "context_turn_numbers": [turn.number for turn in context_turns],
        "window_size": len(substantive_new),
        "task_chars": len(task),
        "existing_claims": len(claims_list),
    })

    def validator(payload):
        return _validate_partial_claims_payload(
            payload, brief=brief, turns=all_turns,
            allowed_turns=sorted(allowed), existing_claims=existing)

    try:
        bundle, _raw, _attempts, trace = _run_json_stage(
            role_agent=role_agent,
            task=task,
            validator=validator,
            max_attempts=max_attempts,
            stage=f"claim_bundle_chunk_{chunk_index}",
            audit_id=audit_id,
            summarize=_summarize_claims,
            chunk_index=chunk_index,
        )
    except GraphCreationError as exc:
        _audit_event("plurals_graph_chunk_failed", audit_id, {
            "chunk_index": chunk_index,
            "chunk_total": total_chunks,
            "turn_numbers": sorted(allowed),
            "window_size": len(substantive_new),
            "reason_code": exc.reason_code,
            "error": str(exc)[:400],
        }, level="warn" if len(substantive_new) > 1 else "error")
        if len(substantive_new) <= 1:
            raise GraphCreationError(
                f"chunk {chunk_index} failed: {exc}",
                reason_code=exc.reason_code, chunk_index=chunk_index)
        half = max(1, len(substantive_new) // 2)
        left = substantive_new[:half]
        right = substantive_new[half:]
        _audit_event("plurals_graph_chunk_retry_smaller", audit_id, {
            "chunk_index": chunk_index,
            "chunk_total": total_chunks,
            "previous_window_size": len(substantive_new),
            "new_window_sizes": [len(left), len(right)],
            "left_turns": [turn.number for turn in left],
            "right_turns": [turn.number for turn in right],
            "action": "halving_turn_count",
        }, level="warn")
        _extract_chunk_claims(
            role_agent=role_agent, brief=brief, all_turns=all_turns,
            chunk_index=chunk_index, total_chunks=total_chunks,
            context_turns=list(context_turns), new_turns=left,
            claims_list=claims_list, traces=traces, metadata=metadata,
            max_attempts=max_attempts, audit_id=audit_id)
        _extract_chunk_claims(
            role_agent=role_agent, brief=brief, all_turns=all_turns,
            chunk_index=chunk_index, total_chunks=total_chunks,
            context_turns=list(left[-1:]), new_turns=right,
            claims_list=claims_list, traces=traces, metadata=metadata,
            max_attempts=max_attempts, audit_id=audit_id)
        return
    claims_list.extend(bundle.claims)
    traces.append(trace)
    _audit_event("plurals_graph_chunk_complete", audit_id, {
        "chunk_index": chunk_index,
        "chunk_total": total_chunks,
        "turn_numbers": sorted(allowed),
        "claim_count": len(bundle.claims),
        "evidence_count": sum(len(claim.evidence)
                              for claim in bundle.claims),
        "total_claims": len(claims_list),
    })


def _extension_batch(turns: Sequence[SpeakingTurn],
                     missing: Sequence[int]) -> List[SpeakingTurn]:
    """Pick a small extension batch so one continuation response cannot
    overflow the output-token budget (especially for Greek paragraphs)."""

    wanted = set(missing)
    candidates = [turn for turn in turns if turn.number in wanted]
    if not candidates:
        return []
    greek = is_greek("\n".join(turn.text for turn in candidates))
    budget = (min(CHUNK_MAX_CHARS, GREEK_CHUNK_MAX_CHARS) if greek
              else CHUNK_MAX_CHARS)
    batch: List[SpeakingTurn] = []
    used = 0
    for turn in candidates:
        if batch and used + len(turn.text) > budget:
            break
        batch.append(turn)
        used += len(turn.text)
        if used >= budget:
            break
    return batch


def _complete_missing_claims(
    *,
    role_agent: RoleAgent,
    brief: IssueBriefOutput,
    turns: Sequence[SpeakingTurn],
    claims: ClaimBundleOutput,
    metadata: Optional[Mapping[str, Any]],
    max_attempts: int,
    audit_id: str,
) -> Tuple[ClaimBundleOutput, List[RoleTrace], int]:
    """Continuation/extension pass whenever substantive turns are unclaimed."""

    missing = _missing_substantive_turns(claims, turns)
    if not missing:
        return claims, [], 0
    initial_missing = list(missing)
    traces: List[RoleTrace] = []
    rounds = 0
    max_rounds = max(1, max_attempts) * max(1, len(initial_missing))
    while missing and rounds < max_rounds:
        rounds += 1
        batch_turns = _extension_batch(turns, missing)
        batch_numbers = [turn.number for turn in batch_turns]
        task = _extension_task(
            turns=batch_turns, missing_turns=batch_numbers,
            brief=brief, existing_claims=claims, metadata=metadata)
        _audit_event("plurals_graph_extension_start", audit_id, {
            "attempt": rounds,
            "missing_turns": list(missing),
            "batch_turns": batch_numbers,
            "existing_claims": len(claims.claims),
            "task_chars": len(task),
        })
        allowed = set(batch_numbers)
        existing_snapshot = claims

        def validator(payload):
            filtered = _filter_claims_to_turns(payload, sorted(allowed))
            extension = ClaimBundleOutput.model_validate(filtered)
            _validate_claims(
                extension, brief, turns,
                allowed_turns=sorted(allowed),
                existing_claims=existing_snapshot,
                require_complete=False)
            return extension

        try:
            extension, _raw, _attempts, trace = _run_json_stage(
                role_agent=role_agent,
                task=task,
                validator=validator,
                max_attempts=max_attempts,
                stage=f"claim_extension_{rounds}",
                audit_id=audit_id,
                summarize=_summarize_claims,
            )
        except GraphCreationError as exc:
            _audit_event("plurals_graph_extension_failed", audit_id, {
                "attempt": rounds,
                "missing_turns": list(missing),
                "batch_turns": batch_numbers,
                "reason_code": exc.reason_code,
                "error": str(exc)[:400],
            }, level="error")
            raise GraphCreationError(
                "ClaimBundle continuation failed for missing turns "
                f"{batch_numbers}: {exc}",
                reason_code=exc.reason_code)
        claims = _merge_claim_bundles([claims, extension])
        traces.append(trace)
        remaining = _missing_substantive_turns(claims, turns)
        _audit_event("plurals_graph_extension_complete", audit_id, {
            "attempt": rounds,
            "batch_turns": batch_numbers,
            "added_claims": len(extension.claims),
            "remaining_missing_turns": remaining,
        })
        if remaining == missing:
            break
        missing = remaining
    if missing:
        _audit_event("plurals_graph_turn_coverage_failed", audit_id, {
            "missing_turns": list(missing),
            "reason_code": "incomplete_turn_coverage",
            "action": "refuse_truncated_graph",
        }, level="error")
        raise GraphCreationError(
            "Claim extraction is incomplete after continuation pass(es); "
            f"missing substantive turns {missing}",
            reason_code="incomplete_turn_coverage")
    _validate_claims(claims, brief, turns, require_complete=True)
    return claims, traces, rounds


def create_graph_from_text(
    text: str,
    *,
    model: str = DEFAULT_MODEL,
    backend: Optional[BaseBackend] = None,
    seed: int = DEFAULT_SEED,
    max_attempts: int = 2,
    metadata: Optional[Mapping[str, Any]] = None,
    audit_id: Optional[str] = None,
) -> PluralsGraphResult:
    """Run the Plurals multi-agent pipeline over a speech or deliberation."""

    audit_id = audit_id or f"pg_{uuid.uuid4().hex[:12]}"
    started = time.perf_counter()
    text_value = text if isinstance(text, str) else ""
    greek_request = is_greek(text_value)
    _audit_event("plurals_graph_request", audit_id, {
        "model": model,
        "backend": type(backend).__name__ if backend is not None else "active",
        "backend_model": str(getattr(backend, "model", "") or ""),
        "text_chars": len(text_value),
        "language": "el" if greek_request else "en",
        "seed": seed,
        "max_attempts": max_attempts,
        "max_single_pass_chars": _single_pass_char_limit(text_value),
        "chunk_max_chars": _chunk_char_limit(text_value),
        "max_single_pass_turns": MAX_SINGLE_PASS_TURNS,
        "metadata_keys": sorted(str(key) for key in (metadata or {}).keys()),
    })
    try:
        result = _create_graph_from_text_impl(
            text, model=model, backend=backend, seed=seed,
            max_attempts=max_attempts, metadata=metadata,
            audit_id=audit_id)
    except Exception as exc:
        reason_code = _reason_code_for_exception(exc)
        chunk_index = getattr(exc, "chunk_index", None)
        try:
            setattr(exc, "reason_code", reason_code)
        except Exception:  # noqa: BLE001
            pass
        _audit_event("plurals_graph_failed", audit_id, {
            "elapsed_ms": round((time.perf_counter() - started) * 1000, 1),
            "error_type": type(exc).__name__,
            "reason_code": reason_code,
            **({"chunk_index": chunk_index}
               if chunk_index is not None else {}),
            "error": str(exc),
        }, level="error")
        raise

    audit = result.report.get("annotation_audit") or {}
    chunk_info = result.report.get("chunking") or {}
    _audit_event("plurals_graph_complete", audit_id, {
        "elapsed_ms": round((time.perf_counter() - started) * 1000, 1),
        "model": next((agent.model for agent in result.agents
                       if agent.model), str(model)),
        "triples": result.report.get("triples", 0),
        "positions": len(result.claims.claims),
        "evidence_nodes": sum(
            len(claim.evidence) for claim in result.claims.claims),
        "policy_instruments": sum(
            len(claim.policy_instruments) for claim in result.claims.claims),
        "addressees": len(result.issue_brief.addressees),
        "rebuts": (audit.get("conflict_hygiene") or {}).get("rebuts", 0),
        "chunked": bool(chunk_info),
        "chunk_count": chunk_info.get("chunk_count", 1),
        "warnings": audit.get("warnings", []),
        "notes": result.notes,
        "ttl_chars": len(result.ttl),
    })
    return result


def _create_graph_from_text_impl(
    text: str,
    *,
    model: str,
    backend: Optional[BaseBackend],
    seed: int,
    max_attempts: int,
    metadata: Optional[Mapping[str, Any]],
    audit_id: str,
) -> PluralsGraphResult:
    if not isinstance(text, str) or not text.strip():
        raise GraphCreationError("corpus text must be non-empty")
    if backend is not None:
        activate_backend(backend)
    else:
        get_backend()
    metadata = dict(metadata or {})
    greek_input = is_greek(text)
    single_pass_limit = _single_pass_char_limit(text)
    chunk_char_limit = _chunk_char_limit(text)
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
    if (genre is DiscourseGenre.SINGLE_POSITION_STATEMENT
            and len(text) > single_pass_limit):
        statement_turns = split_statement_turns(
            text, _statement_speaker(text, metadata),
            max_chars=min(chunk_char_limit, single_pass_limit))
        if len(statement_turns) > 1:
            turns = statement_turns
    if not turns:
        raise GraphCreationError(
            "no speaking turns detected; the graph needs at least one "
            "substantive turn")

    chunks: List[TurnChunk] = []
    chunk_mode = "single_pass"
    if genre is DiscourseGenre.SINGLE_POSITION_STATEMENT and len(turns) > 1:
        chunks = chunk_turns(
            turns, max_turns=1, overlap=CHUNK_OVERLAP_TURNS,
            max_chars=chunk_char_limit)
        chunk_mode = "paragraph_sections"
    elif _should_chunk(text, turns):
        max_turns = CHUNK_MAX_TURNS
        if len(turns) <= CHUNK_MAX_TURNS:
            max_turns = max(1, (len(turns) + 1) // 2)
        chunks = chunk_turns(
            turns, max_turns=max_turns, max_chars=chunk_char_limit)
        chunk_mode = "turn_windows"
    chunked = len(chunks) > 1
    if not chunked:
        chunks = []

    _audit_event("plurals_graph_prepared", audit_id, {
        "genre": genre.value,
        "language": "el" if greek_input else "en",
        "single_speaker": single_speaker,
        "turn_count": len(turns),
        "chunked": chunked,
        "speakers": [turn.speaker for turn in turns][:12],
        "metadata_keys": sorted(metadata.keys()),
        "metadata_speaker": _metadata_speaker_label(metadata),
        "metadata_target": _metadata_target_label(metadata),
    })
    _audit_event("plurals_graph_chunking", audit_id, {
        "chunked": chunked,
        "mode": chunk_mode if chunked else "single_pass",
        "chunk_count": len(chunks) if chunked else 1,
        "language": "el" if greek_input else "en",
        "max_single_pass_chars": single_pass_limit,
        "max_single_pass_turns": MAX_SINGLE_PASS_TURNS,
        "chunk_max_chars": chunk_char_limit,
        "chunk_max_turns": CHUNK_MAX_TURNS,
        "chunk_overlap_turns": CHUNK_OVERLAP_TURNS,
        "chunks": [
            {
                "chunk_index": chunk.index,
                "turn_numbers": chunk.turn_numbers,
                "context_turn_numbers": [turn.number
                                         for turn in chunk.context],
            }
            for chunk in chunks
        ] if chunked else [],
    })

    extra_agent_kwargs: Dict[str, Any] = {}
    if greek_input and (uses_greek_repetition_penalty(model)
                        or "qwen" in str(model).lower()):
        extra_agent_kwargs["repetition_penalty"] = GREEK_REPETITION_PENALTY
    roles = build_role_agents(
        model=model, seed=seed, extra_kwargs=extra_agent_kwargs)
    _audit_event("plurals_graph_agents_ready", audit_id, {
        "agent_count": len(roles),
        "language": "el" if greek_input else "en",
        "repetition_penalty": extra_agent_kwargs.get("repetition_penalty"),
        "agents": [
            {
                "role": role_agent.role,
                "label": role_agent.label,
                "model": str(getattr(role_agent.agent, "model", "")),
                "persona": role_agent.persona,
                "instruction_file": role_agent.artifact.file.name,
                "instruction_sha256": role_agent.artifact.sha256[:16],
            }
            for role_agent in roles.values()
        ],
    })
    traces: List[RoleTrace] = []
    pipeline_notes: List[str] = []

    if chunked:
        brief_chunk = next(
            (chunk for chunk in chunks
             if any(not _is_facilitator_label(turn.speaker)
                    and not _is_phatic_turn(turn)
                    for turn in chunk.turns)),
            chunks[0])
        issue_brief, _raw1, _att1, trace1 = _run_json_stage(
            role_agent=roles["issue_architect"],
            task=_stage_one_task("", brief_chunk.turns, metadata),
            validator=lambda payload: _validate_chunk_issue_payload(
                payload, chunk_turns=brief_chunk.turns, all_turns=turns,
                genre=genre, metadata=metadata),
            max_attempts=max_attempts,
            stage="issue_brief",
            audit_id=audit_id,
            summarize=_summarize_issue_brief,
            chunk_index=brief_chunk.index,
        )
        traces.append(trace1)
        issue_brief = _ensure_all_actors(issue_brief, turns)
        _validate_issue_brief(issue_brief, turns, genre, metadata)
    else:
        issue_brief, _raw1, _att1, trace1 = _run_json_stage(
            role_agent=roles["issue_architect"],
            task=_stage_one_task(text, turns, metadata),
            validator=lambda payload: _validate_issue_payload(
                payload, text=text, turns=turns, genre=genre,
                metadata=metadata),
            max_attempts=max_attempts,
            stage="issue_brief",
            audit_id=audit_id,
            summarize=_summarize_issue_brief,
        )
        traces.append(trace1)

    if chunked:
        claims_list: List[ClaimDraft] = []
        for chunk in chunks:
            try:
                _extract_chunk_claims(
                    role_agent=roles["claim_extractor"],
                    brief=issue_brief,
                    all_turns=turns,
                    chunk_index=chunk.index,
                    total_chunks=chunk.total,
                    context_turns=chunk.context,
                    new_turns=chunk.turns,
                    claims_list=claims_list,
                    traces=traces,
                    metadata=metadata,
                    max_attempts=max_attempts,
                    audit_id=audit_id,
                )
            except GraphCreationError as exc:
                if not claims_list:
                    raise
                _audit_event("plurals_graph_chunk_dropped", audit_id, {
                    "chunk_index": chunk.index,
                    "chunk_total": chunk.total,
                    "turn_numbers": chunk.turn_numbers,
                    "reason_code": exc.reason_code,
                    "error": str(exc)[:400],
                    "action": "continue_with_other_chunks",
                }, level="error")
        if not claims_list:
            raise GraphCreationError(
                "adaptive chunk extraction produced no claims",
                reason_code="no_claims")
        claims = _merge_claim_bundles([
            ClaimBundleOutput.model_validate({
                "claims": [claim.model_dump() for claim in claims_list]})
        ])
        _validate_claims(claims, issue_brief, turns)
        _audit_event("plurals_graph_chunk_merge", audit_id, {
            "mode": chunk_mode,
            "chunk_count": len(chunks),
            "claim_count": len(claims.claims),
            "turns_covered": sorted({claim.turn for claim in claims.claims}),
            "evidence_count": sum(len(claim.evidence)
                                  for claim in claims.claims),
        })
        pipeline_notes.append(
            f"Adaptive synthesis: processed {len(chunks)} {chunk_mode} "
            "chunk(s) and merged the result deterministically.")
    else:
        substantive_numbers = sorted(
            turn.number for turn in _substantive_turns(turns))
        claims, _raw2, _att2, trace2 = _run_json_stage(
            role_agent=roles["claim_extractor"],
            task=_stage_two_task(text, turns, issue_brief, metadata),
            validator=lambda payload: _validate_partial_claims_payload(
                payload, brief=issue_brief, turns=turns,
                allowed_turns=substantive_numbers),
            max_attempts=max_attempts,
            stage="claim_bundle",
            audit_id=audit_id,
            summarize=_summarize_claims,
        )
        traces.append(trace2)

    claims_before_extension = len(claims.claims)
    claims, extension_traces, extension_rounds = _complete_missing_claims(
        role_agent=roles["claim_extractor"],
        brief=issue_brief,
        turns=turns,
        claims=claims,
        metadata=metadata,
        max_attempts=max_attempts,
        audit_id=audit_id,
    )
    traces.extend(extension_traces)
    if extension_rounds:
        pipeline_notes.append(
            "Claim continuation pass: added "
            f"{len(claims.claims) - claims_before_extension} claim(s) over "
            f"{extension_rounds} extension round(s).")

    relations, _raw3, _att3, trace3 = _run_json_stage(
        role_agent=roles["relation_mapper"],
        task=_stage_three_task(text, turns, issue_brief, claims, metadata),
        validator=lambda payload: _validate_relation_payload(
            payload, claims=claims),
        max_attempts=max_attempts,
        stage="relation_plan",
        audit_id=audit_id,
        summarize=_summarize_relations,
    )
    traces.append(trace3)

    ttl = compile_graph_ttl(
        brief=issue_brief, claims=claims, relations=relations, turns=turns)
    ttl = clean_ttl(ttl)
    parsed_ttl = Graph().parse(data=ttl, format="turtle")
    speech_act_nodes = set(parsed_ttl.subjects(RDF.type, SPEECH_ACT_CLASS))
    unasserted_nodes = {
        act for act in speech_act_nodes
        if not list(parsed_ttl.objects(act, IBIS.asserts))
    }
    phatic_nodes = {
        act for act in speech_act_nodes
        if list(parsed_ttl.objects(act, EX.phatic))
    }
    claims_by_turn: Dict[int, int] = {}
    for claim in claims.claims:
        claims_by_turn[claim.turn] = claims_by_turn.get(claim.turn, 0) + 1
    subclaim_acts = sum(
        count for count in claims_by_turn.values() if count > 1)
    _audit_event("plurals_graph_written", audit_id, {
        "triples": len(parsed_ttl),
        "positions": len(claims.claims),
        "parent_turns": len(claims_by_turn),
        "subclaim_acts": subclaim_acts,
        "speech_acts": len(speech_act_nodes),
        "unasserted_speech_acts": len(unasserted_nodes),
        "phatic_speech_acts": len(phatic_nodes),
        "evidence_nodes": sum(
            len(claim.evidence) for claim in claims.claims),
        "policy_instruments": sum(
            len(claim.policy_instruments) for claim in claims.claims),
        "target_value_literals": sum(
            len(claim.target_values) for claim in claims.claims),
        "funding_source_literals": sum(
            len(claim.funding_sources) for claim in claims.claims),
        "addressees": len(issue_brief.addressees),
        "relations": len(relations.relations),
        "ttl_chars": len(ttl),
    })

    notes: List[str] = list(pipeline_notes)
    constrained, constraint_notes = enforce_genre_constraints(
        ttl, genre, source_text=text)
    if constraint_notes:
        ttl = clean_ttl(constrained)
        notes.extend(constraint_notes)
    _audit_event("plurals_graph_constraints", audit_id, {
        "applied": bool(constraint_notes),
        "notes": constraint_notes,
        "ttl_chars": len(ttl),
    })

    audit_source = "" if single_speaker else text
    report = verify_invariants(ttl, source_text=audit_source)
    invariant_ids = [
        item.get("id") for item in report.get("invariants", [])
        if item.get("passed")
    ]
    turn_audit = report.get("turn_audit") or {}
    _audit_event("plurals_graph_invariants", audit_id, {
        "ok": bool(report.get("ok")),
        "failed": report.get("failed", []),
        "passed": invariant_ids,
        "triples": report.get("triples", 0),
        "turn_coverage": turn_audit.get("act_coverage"),
        "turn_missing": turn_audit.get("missing_turns", []),
        "acts_missing": turn_audit.get("acts_missing", []),
    }, level="info" if report.get("ok") else "error")
    if not report.get("ok"):
        failed = ", ".join(report.get("failed", []))
        raise GraphCreationError(
            f"compiled graph failed invariant verification ({failed})",
            reason_code="invariant_failed")
    if (not single_speaker
            and float(turn_audit.get("act_coverage", 1.0)) < 1.0):
        missing = (turn_audit.get("acts_missing")
                   or turn_audit.get("missing_turns") or [])
        _audit_event("plurals_graph_turn_coverage_failed", audit_id, {
            "missing_turns": missing,
            "act_coverage": turn_audit.get("act_coverage"),
            "reason_code": "incomplete_turn_coverage",
            "action": "refuse_truncated_graph",
        }, level="error")
        raise GraphCreationError(
            "compiled graph has incomplete turn coverage; missing turns "
            f"{missing}",
            reason_code="incomplete_turn_coverage")

    annotation_audit = audit_annotation_graph(
        ttl, text, single_speaker=single_speaker)
    report["annotation_audit"] = annotation_audit
    if chunked:
        report["chunking"] = {
            "mode": chunk_mode,
            "chunk_count": len(chunks),
            "max_single_pass_chars": MAX_SINGLE_PASS_CHARS,
            "max_single_pass_turns": MAX_SINGLE_PASS_TURNS,
        }
    if extension_rounds:
        report["claim_extension"] = {
            "rounds": extension_rounds,
            "added_claims": len(claims.claims) - claims_before_extension,
        }
    num_audit = annotation_audit.get("numeric_target_recall", {})
    is_based_on = annotation_audit.get("is_based_on", {})
    conflict_audit = annotation_audit.get("conflict_hygiene", {})
    act_audit = annotation_audit.get("speech_act_assertions", {})
    island_audit = annotation_audit.get("speech_act_islands", {})
    concept_audit = annotation_audit.get("concept_hubs", {})
    citation_audit = annotation_audit.get("evidence_citation_recall", {})
    _audit_event("plurals_graph_annotation_audit", audit_id, {
        "ok": annotation_audit.get("ok"),
        "connectivity_passed": annotation_audit.get(
            "connectivity", {}).get("passed"),
        "isolated_nodes": len(annotation_audit.get(
            "connectivity", {}).get("isolated_nodes", [])),
        "is_based_on_passed": is_based_on.get("passed"),
        "is_based_on_triples": is_based_on.get("triples"),
        "is_based_on_violations": len(is_based_on.get("violations", [])),
        "numeric_warning": num_audit.get("warning"),
        "numeric_source_tokens": num_audit.get("source_tokens", []),
        "numeric_matched_tokens": num_audit.get("matched_tokens", []),
        "evidence_nodes": num_audit.get("evidence_node_count", 0),
        "conflict_hygiene_passed": conflict_audit.get("passed"),
        "rebuts": conflict_audit.get("rebuts", 0),
        "conflicts": conflict_audit.get("conflicts", 0),
        "speech_act_assertions_passed": act_audit.get("passed"),
        "bundled_speech_acts": act_audit.get("bundled_speech_acts", []),
        "speech_act_islands_passed": island_audit.get("passed"),
        "unattached_speech_acts": island_audit.get("unattached", []),
        "concept_hub_warning": concept_audit.get("warning"),
        "concept_count": concept_audit.get("concept_count", 0),
        "concept_position_counts": concept_audit.get(
            "position_counts", {}),
        "evidence_citation_warning": citation_audit.get("warning"),
        "evidence_citations": citation_audit.get("citations", []),
        "evidence_citations_unmatched": citation_audit.get("unmatched", []),
        "warnings": annotation_audit.get("warnings", []),
    }, level="info" if annotation_audit.get("ok") else "warn")
    if not annotation_audit.get("connectivity", {}).get("passed"):
        raise GraphCreationError(
            "post-generation connectivity check failed: "
            + annotation_audit.get("connectivity", {}).get("detail", ""),
            reason_code="connectivity_failed")
    if not annotation_audit.get("is_based_on", {}).get("passed"):
        raise GraphCreationError(
            "schema:isBasedOn domain/range audit failed: "
            f"{annotation_audit['is_based_on'].get('violations')}",
            reason_code="is_based_on_violation")
    if not annotation_audit.get("speech_act_assertions", {}).get("passed"):
        raise GraphCreationError(
            "a SpeechAct asserts more than one Position: "
            f"{annotation_audit['speech_act_assertions'].get('bundled_speech_acts')}",
            reason_code="bundled_speech_act")
    if not annotation_audit.get("speech_act_islands", {}).get("passed"):
        raise GraphCreationError(
            "assertion-free SpeechAct node(s) are not attached to the root "
            f"Issue: {annotation_audit['speech_act_islands'].get('unattached')}",
            reason_code="speech_act_islands")
    explicit_opposition = bool(metadata.get("explicit_opposing_claim"))
    if (single_speaker and not explicit_opposition
            and not annotation_audit.get("conflict_hygiene", {}).get("passed")):
        raise GraphCreationError(
            "single-speaker conflict hygiene failed: disagreement edges "
            "are present without metadata marking explicit opposition",
            reason_code="conflict_hygiene")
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


def _validate_relation_payload(payload: Mapping[str, Any], *,
                               claims: ClaimBundleOutput) -> RelationPlanOutput:
    if isinstance(payload, list):
        payload = {"relations": payload}
    payload = _normalize_object_payload(
        payload, ("relation_plan", "relations_plan", "plan"))
    relations = RelationPlanOutput.model_validate(payload)
    _validate_relations(relations, claims)
    return relations

__all__ = [
    "DEFAULT_ENDPOINT",
    "DEFAULT_MODEL",
    "DEFAULT_SEED",
    "CHUNK_MAX_TURNS",
    "CHUNK_OVERLAP_TURNS",
    "MAX_SINGLE_PASS_CHARS",
    "MAX_SINGLE_PASS_TURNS",
    "TurnChunk",
    "GraphCreationError",
    "InstructionArtifact",
    "IssueBriefOutput",
    "ClaimBundleOutput",
    "AddresseeDraft",
    "ClaimDraft",
    "EvidenceDraft",
    "InstrumentDraft",
    "RelationPlanOutput",
    "PluralsGraphResult",
    "RoleAgent",
    "build_role_agents",
    "compile_graph_ttl",
    "create_graph_from_text",
    "audit_annotation_graph",
    "extract_evidence_citations",
    "extract_quantitative_anchors",
    "chunk_turns",
    "split_statement_turns",
    "list_instruction_artifacts",
    "load_instruction_artifact",
    "load_instruction_manifest",
    "parse_json_object",
]
