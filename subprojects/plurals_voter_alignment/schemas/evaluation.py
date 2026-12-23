"""Answer and alignment-metric schemas.

``SKIP`` and ``UNSUPPORTED`` are first-class masked responses: they never
resolve to a numeric stance, and no metric may impute them as ``NEUTRAL`` /
``0.0``.
"""

from __future__ import annotations

import math
from typing import Any, Literal, Optional

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

AnswerResponse = Literal["YES", "NO", "NEUTRAL", "SKIP", "UNSUPPORTED"]
Polarity = Literal["q_pos", "q_neg"]

RESPONSES = ("YES", "NO", "NEUTRAL", "SKIP", "UNSUPPORTED")
MASKED_RESPONSES = frozenset({"SKIP", "UNSUPPORTED"})
_ANSWERED_RESPONSES = frozenset({"YES", "NO", "NEUTRAL"})


def _collapse(value: Any) -> str:
    return " ".join(str(value if value is not None else "").split())


class UserAnswer(BaseModel):
    """One citizen answer to one questionnaire item and polarity variant.

    ``polarity="q_pos"`` is the primary answer compared with
    ``ReverseQuestion.politician_stance``.  An optional paired
    ``polarity="q_neg"`` answer enables the polarity-flip / signed-consistency
    metrics.  For each variant, ``stance`` is coded in that variant's own
    proposition space: YES -> +1, NO -> -1, NEUTRAL -> 0.  Masked responses
    (``SKIP``/``UNSUPPORTED``) carry no stance at all.
    """

    model_config = ConfigDict(extra="forbid")

    question_id: str
    polarity: Polarity = "q_pos"
    response: AnswerResponse
    stance: Optional[float] = None
    rationale: str = ""

    @field_validator("question_id", "rationale", mode="before")
    @classmethod
    def _clean_text(cls, value: Any) -> str:
        return _collapse(value)

    @field_validator("question_id")
    @classmethod
    def _question_id(cls, value: str) -> str:
        if not value:
            raise ValueError("question_id must not be blank")
        return value

    @field_validator("polarity", mode="before")
    @classmethod
    def _polarity(cls, value: Any) -> str:
        text = _collapse(value).casefold().replace("-", "_").replace(" ", "_")
        aliases = {
            "q_pos": "q_pos",
            "pos": "q_pos",
            "positive": "q_pos",
            "positive_question": "q_pos",
            "q_neg": "q_neg",
            "neg": "q_neg",
            "negative": "q_neg",
            "negated": "q_neg",
            "negated_question": "q_neg",
            "negative_question": "q_neg",
        }
        resolved = aliases.get(text or "q_pos")
        if resolved is None:
            raise ValueError(
                "polarity must be 'q_pos' or 'q_neg', got "
                f"{value!r}")
        return resolved

    @field_validator("response", mode="before")
    @classmethod
    def _response(cls, value: Any) -> str:
        text = _collapse(value).upper()
        if text not in RESPONSES:
            raise ValueError(
                "response must be one of " + ", ".join(RESPONSES)
                + f"; got {value!r}")
        return text

    @field_validator("stance", mode="before")
    @classmethod
    def _stance(cls, value: Any) -> Optional[float]:
        if value is None:
            return None
        if isinstance(value, str):
            text = _collapse(value).casefold()
            if text in {"", "na", "n/a", "none", "null"}:
                return None
            value = text.replace(",", ".")
        if isinstance(value, bool):
            raise ValueError("stance must be numeric, not a boolean")
        try:
            number = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"stance must be numeric in [-1, 1], got {value!r}") from exc
        if not math.isfinite(number) or not -1.0 <= number <= 1.0:
            raise ValueError(f"stance must lie in [-1, 1], got {number}")
        return round(number, 4)

    @model_validator(mode="after")
    def _masking_and_sign(self) -> "UserAnswer":
        if self.response in MASKED_RESPONSES:
            if self.stance is not None:
                raise ValueError(
                    f"{self.response} is masked and must not carry a stance")
            return self
        if self.stance is not None:
            if self.response == "YES" and self.stance < 0.0:
                raise ValueError("YES answer cannot carry a negative stance")
            if self.response == "NO" and self.stance > 0.0:
                raise ValueError("NO answer cannot carry a positive stance")
            if self.response == "NEUTRAL" and self.stance != 0.0:
                raise ValueError("NEUTRAL answer must carry stance 0.0")
        return self

    @property
    def is_masked(self) -> bool:
        return self.response in MASKED_RESPONSES

    @property
    def status(self) -> str:
        """One of ``answered``, ``skip``, ``unsupported``."""

        if self.response == "SKIP":
            return "skip"
        if self.response == "UNSUPPORTED":
            return "unsupported"
        return "answered"

    @property
    def resolved_stance(self) -> Optional[float]:
        """Numeric stance in this variant's proposition space, or ``None``."""

        if self.response in MASKED_RESPONSES:
            return None
        if self.stance is not None:
            return float(self.stance)
        if self.response == "YES":
            return 1.0
        if self.response == "NO":
            return -1.0
        return 0.0


class AlignmentMetrics(BaseModel):
    """Citizen-vs-politician alignment over non-masked answers.

    Units and conventions
    ---------------------
    * ``same_sign_polarity_agreement`` is a percentage in ``[0, 100]``
      (``None`` when no non-neutral answered pair exists).
    * ``mae_w`` is the salience-weighted mean absolute stance error in
      ``[0, 2]``; ``a_idx = 100 * (1 - mae_w / 2)`` in ``[0, 100]``.
    * ``intensity_gap`` is the signed mean of
      ``|user_stance| - |politician_stance|`` (positive = user is more
      intense); ``intensity_gap_abs`` is the mean absolute value of that gap.
    * Coverage/rates are fractions in ``[0, 1]``; ``coverage`` is
      ``n_answered / n_total`` and ``masked_rate`` is
      ``(n_skipped + n_unsupported + n_missing) / n_total``.
    * Paired polarity metrics are ``None`` unless at least one item has both
      ``q_pos`` and ``q_neg`` answered without masking.
    * ``rationale_evidence_similarity`` is the mean cosine similarity over
      non-masked pairs with a non-empty user rationale and textual evidence.
    """

    model_config = ConfigDict(extra="forbid")

    n_total: int = Field(ge=0)
    n_answered: int = Field(ge=0)
    n_skipped: int = Field(ge=0)
    n_unsupported: int = Field(ge=0)
    n_missing: int = Field(ge=0)

    coverage: float = Field(ge=0.0, le=1.0)
    coverage_pct: float = Field(ge=0.0, le=100.0)
    skip_rate: float = Field(ge=0.0, le=1.0)
    unsupported_rate: float = Field(ge=0.0, le=1.0)
    missing_rate: float = Field(ge=0.0, le=1.0)
    masked_rate: float = Field(ge=0.0, le=1.0)

    same_sign_polarity_agreement: Optional[float] = Field(
        default=None, ge=0.0, le=100.0)
    polarity_n: int = Field(default=0, ge=0)
    mae_w: Optional[float] = Field(default=None, ge=0.0, le=2.0)
    unweighted_mae: Optional[float] = Field(default=None, ge=0.0, le=2.0)
    a_idx: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    intensity_gap: Optional[float] = Field(default=None, ge=-1.0, le=1.0)
    intensity_gap_abs: Optional[float] = Field(default=None, ge=0.0, le=1.0)

    paired_total: int = Field(default=0, ge=0)
    paired_valid_n: int = Field(default=0, ge=0)
    polarity_flip_count: int = Field(default=0, ge=0)
    signed_consistency_count: int = Field(default=0, ge=0)
    polarity_flip_rate_pct: Optional[float] = Field(
        default=None, ge=0.0, le=100.0)
    signed_consistency_pct: Optional[float] = Field(
        default=None, ge=0.0, le=100.0)

    rationale_evidence_similarity: Optional[float] = Field(
        default=None, ge=-1.0, le=1.0)
    rationale_similarity_n: int = Field(default=0, ge=0)
    rationale_similarity_error: Optional[str] = None


__all__ = [
    "AlignmentMetrics",
    "AnswerResponse",
    "MASKED_RESPONSES",
    "Polarity",
    "RESPONSES",
    "UserAnswer",
]
