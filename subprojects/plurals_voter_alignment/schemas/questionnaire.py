"""Questionnaire schemas produced by the Plurals 6-role pipeline."""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any, List, Literal, Optional

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

CLAIM_CATEGORIES = (
    "ideological_policy",
    "factual_institutional",
    "biographical_demographic",
)
ClaimCategory = Literal[
    "ideological_policy",
    "factual_institutional",
    "biographical_demographic",
]


def _collapse(value: Any) -> str:
    return " ".join(str(value if value is not None else "").split())


def _float_in_range(value: Any, *, name: str, minimum: float,
                    maximum: float) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number, not a boolean")
    if isinstance(value, str):
        text = _collapse(value).casefold()
        if text in {"", "na", "n/a", "none", "null"}:
            raise ValueError(f"{name} must be numeric in [{minimum}, {maximum}]")
        value = text.replace(",", ".")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{name} must be numeric in [{minimum}, {maximum}], got {value!r}"
        ) from exc
    if not math.isfinite(number) or not minimum <= number <= maximum:
        raise ValueError(
            f"{name} must lie in [{minimum}, {maximum}], got {number}")
    return round(number, 4)


class ReverseQuestion(BaseModel):
    """One paired closed question with the politician's coded stance.

    ``politician_stance`` is on the ``q_pos`` proposition: ``+1`` means the
    speaker affirms it, ``-1`` rejects it.  ``q_neg`` is the logical
    complementary wording used for the optional polarity-flip check.
    """

    model_config = ConfigDict(extra="forbid")

    id: str
    q_pos: str
    q_neg: str
    politician_stance: float = Field(ge=-1.0, le=1.0)
    ideological_salience: float = Field(ge=0.0, le=1.0)
    claim_category: ClaimCategory
    textual_evidence: str

    @field_validator("id", "q_pos", "q_neg", "textual_evidence", mode="before")
    @classmethod
    def _clean(cls, value: Any) -> str:
        return _collapse(value)

    @field_validator("id", "textual_evidence")
    @classmethod
    def _nonblank(cls, value: str) -> str:
        if not value:
            raise ValueError("must not be blank")
        return value

    @field_validator("q_pos", "q_neg")
    @classmethod
    def _closed_question(cls, value: str) -> str:
        if not value:
            raise ValueError("question must not be blank")
        if not value.endswith(("?", ";")):
            raise ValueError("question must end with '?' or Greek ';'")
        return value

    @field_validator("politician_stance", mode="before")
    @classmethod
    def _stance(cls, value: Any) -> float:
        return _float_in_range(
            value, name="politician_stance", minimum=-1.0, maximum=1.0)

    @field_validator("ideological_salience", mode="before")
    @classmethod
    def _salience(cls, value: Any) -> float:
        return _float_in_range(
            value, name="ideological_salience", minimum=0.0, maximum=1.0)

    @field_validator("claim_category", mode="before")
    @classmethod
    def _category(cls, value: Any) -> str:
        text = _collapse(value)
        if text not in CLAIM_CATEGORIES:
            raise ValueError(
                "claim_category must be one of "
                + ", ".join(CLAIM_CATEGORIES)
                + f"; got {value!r}")
        return text

    @model_validator(mode="after")
    def _distinct_pair(self) -> "ReverseQuestion":
        if self.q_pos == self.q_neg:
            raise ValueError("q_pos and q_neg must be distinct phrasings")
        return self


class ExcludedRhetoricalItem(BaseModel):
    """Ethos/emotion/identity framing kept outside the policy table."""

    model_config = ConfigDict(extra="forbid")

    category: str = "ethos"
    description: str
    evidence_quote: str = ""

    @field_validator("category", "description", "evidence_quote", mode="before")
    @classmethod
    def _clean(cls, value: Any) -> str:
        return _collapse(value)

    @field_validator("category")
    @classmethod
    def _category(cls, value: str) -> str:
        if not value:
            raise ValueError("category must not be blank")
        return value.casefold()

    @field_validator("description")
    @classmethod
    def _description(cls, value: str) -> str:
        if not value:
            raise ValueError("description must not be blank")
        return value


class Questionnaire(BaseModel):
    """Neutral closed-question questionnaire generated for one speech chunk."""

    model_config = ConfigDict(extra="forbid")

    job_id: str
    source_chunk_ids: List[str] = Field(min_length=1)
    speaker_id: str
    questions: List[ReverseQuestion] = Field(default_factory=list)
    excluded_rhetorical_items: List[ExcludedRhetoricalItem] = Field(
        default_factory=list)
    auditor_faithfulness: float = Field(ge=0.0, le=1.0)
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc))

    @field_validator("job_id", "speaker_id", mode="before")
    @classmethod
    def _clean_ids(cls, value: Any) -> str:
        return _collapse(value)

    @field_validator("job_id", "speaker_id")
    @classmethod
    def _nonblank(cls, value: str) -> str:
        if not value:
            raise ValueError("must not be blank")
        return value

    @field_validator("source_chunk_ids", mode="before")
    @classmethod
    def _clean_chunk_ids(cls, value: Any) -> List[str]:
        if isinstance(value, str):
            value = [value]
        if not isinstance(value, (list, tuple)):
            raise ValueError("source_chunk_ids must be a list")
        cleaned = [_collapse(item) for item in value]
        if any(not item for item in cleaned):
            raise ValueError("source_chunk_ids entries must not be blank")
        if len(cleaned) != len(set(cleaned)):
            raise ValueError("source_chunk_ids entries must be unique")
        return cleaned

    @field_validator("auditor_faithfulness", mode="before")
    @classmethod
    def _faithfulness(cls, value: Any) -> float:
        return _float_in_range(
            value, name="auditor_faithfulness",
            minimum=0.0, maximum=1.0)

    @field_validator("created_at", mode="after")
    @classmethod
    def _aware_utc(cls, value: datetime) -> datetime:
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value

    @model_validator(mode="after")
    def _unique_question_ids(self) -> "Questionnaire":
        ids = [question.id for question in self.questions]
        if len(ids) != len(set(ids)):
            raise ValueError("question ids must be unique")
        return self


__all__ = [
    "CLAIM_CATEGORIES",
    "ClaimCategory",
    "ExcludedRhetoricalItem",
    "Questionnaire",
    "ReverseQuestion",
]
