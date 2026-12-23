"""Speech-chunk schema crossing the RAG search boundary."""

from __future__ import annotations

from datetime import date as date_type
from datetime import datetime
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, field_validator


def _collapse(value: Any) -> str:
    return " ".join(str(value if value is not None else "").split())


def _date_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, datetime):
        return value.date().isoformat()
    if isinstance(value, date_type):
        return value.isoformat()
    return _collapse(value)


class SpeechChunk(BaseModel):
    """One retrieved speech passage for one politician."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    speaker_id: str
    speaker_name: str = ""
    text: str
    session_id: str = ""
    date: str = ""
    topic: str = ""
    score: float = 0.0

    @field_validator("chunk_id", "speaker_id", "speaker_name", "session_id",
                     "topic", mode="before")
    @classmethod
    def _clean_strings(cls, value: Any) -> str:
        return _collapse(value)

    @field_validator("text", mode="before")
    @classmethod
    def _clean_text(cls, value: Any) -> str:
        return str(value if value is not None else "").strip()

    @field_validator("date", mode="before")
    @classmethod
    def _clean_date(cls, value: Any) -> str:
        return _date_text(value)

    @field_validator("score", mode="before")
    @classmethod
    def _clean_score(cls, value: Any) -> float:
        if value is None:
            return 0.0
        number = float(value)
        if number != number or number in (float("inf"), float("-inf")):
            raise ValueError("score must be finite")
        return round(number, 6)

    @field_validator("chunk_id", "speaker_id", "text")
    @classmethod
    def _required(cls, value: str) -> str:
        if not value:
            raise ValueError("must not be blank")
        return value


__all__ = ["SpeechChunk"]
