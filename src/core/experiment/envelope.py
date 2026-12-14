"""Per-turn execution envelope for replayable utterances.

A turn is not replayable from the transcript alone.  This model freezes the
things that produced it: the compiled system prompt, the persona's style
vector and anchor, the dialogue framing, the retrieval interpretation, the
retrieved chunk ids, and the decoding/cognitive parameters.

Every runner writes one envelope per turn.  The network runner embeds it in
``messages.jsonl``; the standard runner writes it to a JSONL sidecar beside
the Markdown log and echoes it in the NDJSON turn event; branching includes it
in each ``TurnRecord``.
"""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional, Sequence

from pydantic import BaseModel, ConfigDict, Field, field_validator

from ..agent.persona_prompt_compiler import StyleVector, parse_style_vector

__all__ = ["ExecutionEnvelope", "build_execution_envelope"]

RAG_INTERPRETATION_ANALOGICAL = "analogical_evidence"
RAG_INTERPRETATION_NONE = "none"


class ExecutionEnvelope(BaseModel):
    """The complete, JSON-safe provenance of one model turn."""

    model_config = ConfigDict(extra="forbid")

    agent_id: str = ""
    turn_index: Optional[int] = None
    phase: str = ""
    system_prompt: str
    style_vector: Optional[StyleVector] = None
    persona_anchor: str = ""
    dialogue_scenario: str = ""
    rag_interpretation_method: str = RAG_INTERPRETATION_NONE
    retrieved_chunk_ids: List[str] = Field(default_factory=list)
    model_id: str = ""
    temperature: Optional[float] = None
    repetition_penalty: Optional[float] = None
    cognitive_mode: Literal["SYSTEM_1", "SYSTEM_2"] = "SYSTEM_2"
    cognitive_budget: int = 0
    rag_context_budget: int = 0
    thinking_budget_cap: int = 0

    @field_validator("cognitive_mode", mode="before")
    @classmethod
    def _mode(cls, value: Any) -> str:
        text = str(value or "SYSTEM_2").strip().upper()
        if text not in ("SYSTEM_1", "SYSTEM_2"):
            raise ValueError("cognitive_mode must be SYSTEM_1 or SYSTEM_2")
        return text

    @field_validator("retrieved_chunk_ids")
    @classmethod
    def _chunks(cls, value: Sequence[str]) -> List[str]:
        return [str(chunk).strip() for chunk in value
                if str(chunk).strip()]

    @field_validator(
        "cognitive_budget", "rag_context_budget", "thinking_budget_cap")
    @classmethod
    def _non_negative(cls, value: int) -> int:
        number = int(value)
        if number < 0:
            raise ValueError("budget fields must be non-negative")
        return number

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump(mode="json")


def build_execution_envelope(
    *,
    system_prompt: str,
    style_vector: Optional[StyleVector | Dict[str, Any]] = None,
    persona_anchor: str = "",
    dialogue_scenario: str = "",
    retrieved_chunk_ids: Sequence[str] = (),
    model_id: str = "",
    temperature: Optional[float] = None,
    repetition_penalty: Optional[float] = None,
    cognitive_mode: str = "SYSTEM_2",
    cognitive_budget: int = 0,
    rag_context_budget: int = 0,
    thinking_budget_cap: int = 0,
    agent_id: str = "",
    turn_index: Optional[int] = None,
    phase: str = "",
) -> ExecutionEnvelope:
    """Build one envelope, tolerating a mapping style vector from a note."""
    vector = (style_vector if isinstance(style_vector, StyleVector)
              else parse_style_vector(style_vector))
    chunks = [str(chunk) for chunk in retrieved_chunk_ids
              if str(chunk).strip()]
    return ExecutionEnvelope(
        agent_id=str(agent_id or ""),
        turn_index=turn_index,
        phase=str(phase or ""),
        system_prompt=str(system_prompt or ""),
        style_vector=vector,
        persona_anchor=str(persona_anchor or ""),
        dialogue_scenario=str(dialogue_scenario or ""),
        rag_interpretation_method=(
            RAG_INTERPRETATION_ANALOGICAL if chunks
            else RAG_INTERPRETATION_NONE),
        retrieved_chunk_ids=chunks,
        model_id=str(model_id or ""),
        temperature=temperature,
        repetition_penalty=repetition_penalty,
        cognitive_mode=cognitive_mode,
        cognitive_budget=int(cognitive_budget or 0),
        rag_context_budget=int(rag_context_budget or 0),
        thinking_budget_cap=int(thinking_budget_cap or 0),
    )
