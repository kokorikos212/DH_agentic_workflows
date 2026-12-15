"""Dimensionless measurement primitives for the Plurals hybrid experiment.

This module deliberately has no dependency on Plurals, an LLM client, or the
Talos runtime.  It contains the arithmetic that must remain identical across
live runs, dry runs and tests: Greek tokenisation, argument novelty, candidate
selection, Likert-to-stance normalisation and group dispersion.
"""

from __future__ import annotations

import json
import re
import statistics
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class ExperimentError(ValueError):
    """A response, artifact or experimental state is unusable."""


# ---------------------------------------------------------------------------
# Text normalisation and argument novelty
# ---------------------------------------------------------------------------

_THINK_BLOCK = re.compile(r"<think\b[^>]*>(.*?)</think\s*>", re.IGNORECASE | re.DOTALL)
_THINK_OPEN = re.compile(r"<think\b[^>]*>", re.IGNORECASE)
_WORD = re.compile(r"[^\W\d_]+", re.UNICODE)
_JSON_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE | re.DOTALL)


def strip_think_blocks(text: str) -> Tuple[str, str]:
    """Remove ``<think>...</think>`` blocks and return (clean, reasoning).

    An unclosed ``<think>`` block (normally the result of hitting a token cap
    while the model was still reasoning) is stripped to the end of the text so
    private reasoning can never leak into word counts, novelty or JSON parsing.
    """

    raw = str(text or "")
    reasoning: List[str] = []

    def _capture(match: re.Match[str]) -> str:
        body = match.group(1).strip()
        if body:
            reasoning.append(body)
        return ""

    clean = _THINK_BLOCK.sub(_capture, raw)
    opener = _THINK_OPEN.search(clean)
    if opener is not None:
        tail = clean[opener.end():].strip()
        if tail:
            reasoning.append(tail)
        clean = clean[:opener.start()]
    clean = re.sub(r"[ \t]{2,}", " ", clean)
    clean = re.sub(r"\n{3,}", "\n\n", clean)
    return clean.strip(), "\n\n".join(reasoning)


def normalize_greek_text(text: str) -> str:
    """NFD, drop non-spacing marks (Mn), then casefold.

    The order is intentional: stripping Greek accents first and casefolding
    afterwards maps final sigma (ς) and sigma (σ) to the same token.
    """

    decomposed = unicodedata.normalize("NFD", str(text or ""))
    without_marks = "".join(
        character for character in decomposed
        if unicodedata.category(character) != "Mn")
    return without_marks.casefold()


def word_tokens(text: str) -> List[str]:
    """Lowercased, accent-free Greek/word tokens used for every length/3-gram."""

    return _WORD.findall(normalize_greek_text(text))


def count_words(text: str) -> int:
    return len(word_tokens(text))


def word_ngrams(text: str, n: int = 3) -> set[Tuple[str, ...]]:
    tokens = word_tokens(text)
    if len(tokens) < n:
        return set()
    return {tuple(tokens[index:index + n]) for index in range(len(tokens) - n + 1)}


def jaccard_ngrams(left: str, right: str, n: int = 3) -> float:
    left_set = word_ngrams(left, n)
    right_set = word_ngrams(right, n)
    union = left_set | right_set
    if not union:
        return 0.0
    return len(left_set & right_set) / len(union)


def argument_novelty(candidate: str, previous_responses: Sequence[str]) -> float:
    """``Pi_nov = 1 - max_turn Jaccard_3(candidate, previous turn)``.

    Taking the maximum over individual previous turns (rather than comparing
    against one union document) keeps the quantity independent of how many
    turns happened to be visible.  With no non-empty previous turn it is 1.0.
    """

    previous = [str(item).strip() for item in previous_responses if str(item).strip()]
    if not previous:
        return 1.0
    redundancy = max(jaccard_ngrams(candidate, item) for item in previous)
    return max(0.0, min(1.0, 1.0 - redundancy))


@dataclass(frozen=True)
class CandidateScore:
    index: int
    text: str
    word_count: int
    pi_nov: float
    valid_length: bool
    distance_to_range: int

    def as_dict(self) -> Dict[str, Any]:
        return {
            "index": self.index,
            "text": self.text,
            "word_count": self.word_count,
            "pi_nov": round(self.pi_nov, 6),
            "valid_length": self.valid_length,
            "distance_to_range": self.distance_to_range,
        }


@dataclass(frozen=True)
class SelectionDecision:
    selected_index: int
    selected_text: str
    selected_word_count: int
    selected_pi_nov: float
    fallback: bool
    reason: str
    min_words: int
    max_words: int
    candidates: List[CandidateScore] = field(default_factory=list)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "selected_index": self.selected_index,
            "selected_text": self.selected_text,
            "selected_word_count": self.selected_word_count,
            "selected_pi_nov": round(self.selected_pi_nov, 6),
            "fallback": self.fallback,
            "reason": self.reason,
            "min_words": self.min_words,
            "max_words": self.max_words,
            "candidates": [candidate.as_dict() for candidate in self.candidates],
        }


def select_candidate(
    candidates: Sequence[str],
    previous_responses: Sequence[str],
    *,
    min_words: int = 65,
    max_words: int = 120,
    target_words: int = 95,
) -> SelectionDecision:
    """Deterministic verifiable-reward selector for Best-of-N responses."""

    if not candidates:
        raise ExperimentError("Best-of-N selector received no candidates")

    scored: List[CandidateScore] = []
    for index, candidate in enumerate(candidates):
        text = str(candidate or "").strip()
        words = count_words(text)
        if words < min_words:
            distance = min_words - words
            valid = False
        elif words > max_words:
            distance = words - max_words
            valid = False
        else:
            distance = 0
            valid = True
        scored.append(CandidateScore(
            index=index,
            text=text,
            word_count=words,
            pi_nov=argument_novelty(text, previous_responses),
            valid_length=valid,
            distance_to_range=distance,
        ))

    valid = [item for item in scored if item.valid_length]
    if valid:
        selected = min(
            valid,
            key=lambda item: (
                -item.pi_nov,
                abs(item.word_count - target_words),
                item.index,
            ),
        )
        fallback = False
        reason = "max_pi_nov_within_word_window"
    else:
        selected = min(
            scored,
            key=lambda item: (
                item.distance_to_range,
                -item.pi_nov,
                abs(item.word_count - target_words),
                item.index,
            ),
        )
        fallback = True
        reason = "no_candidate_within_word_window_fallback"

    return SelectionDecision(
        selected_index=selected.index,
        selected_text=selected.text,
        selected_word_count=selected.word_count,
        selected_pi_nov=selected.pi_nov,
        fallback=fallback,
        reason=reason,
        min_words=min_words,
        max_words=max_words,
        candidates=scored,
    )


# ---------------------------------------------------------------------------
# Loop saturation
# ---------------------------------------------------------------------------

@dataclass
class LoopSaturationMonitor:
    """Round-level Pi_nov monitor compatible with ``plurals.Loop``.

    ``Loop`` calls its stop callback only after a full cycle while the callback
    has no knowledge of cycle boundaries.  The fixed six-person panel makes
    the boundaries recoverable from the length of the accumulated response
    list.  Novelty of a turn is computed against every earlier response, which
    is also the context ``Loop`` exposes to agents.
    """

    n_agents: int = 6
    threshold: float = 0.30
    min_cycles: int = 2
    rounds: List[Dict[str, Any]] = field(default_factory=list)

    def round_metrics(self, responses: Sequence[str]) -> List[Dict[str, Any]]:
        computed: List[Dict[str, Any]] = []
        completed = len(responses) // self.n_agents
        for cycle in range(1, completed + 1):
            start = (cycle - 1) * self.n_agents
            end = start + self.n_agents
            novelties: List[float] = []
            for index in range(start, end):
                novelties.append(argument_novelty(
                    responses[index], list(responses[:index])))
            mean_novelty = (
                sum(novelties) / len(novelties) if novelties else 0.0)
            computed.append({
                "cycle": cycle,
                "mean_pi_nov": round(mean_novelty, 6),
                "turn_pi_nov": [round(value, 6) for value in novelties],
                "saturated": bool(mean_novelty < self.threshold),
            })
        return computed

    def __call__(self, responses: Sequence[str]) -> bool:
        if self.n_agents <= 0 or len(responses) % self.n_agents != 0:
            return False
        metrics = self.round_metrics(responses)
        self.rounds = metrics
        if not metrics:
            return False
        latest = metrics[-1]
        return bool(
            latest["cycle"] >= self.min_cycles
            and latest["mean_pi_nov"] < self.threshold
        )


# ---------------------------------------------------------------------------
# Stance measurement
# ---------------------------------------------------------------------------

MIN_WORDS_ACCEPTED = 65
MAX_WORDS_ACCEPTED = 120
WORD_TARGET = 95


def likert_to_pi(score: float) -> float:
    """Map a 1..5 Likert score to the dimensionless interval [-1, +1]."""

    value = float(score)
    if value < 1 or value > 5:
        raise ExperimentError(f"Likert score must be between 1 and 5, got {score!r}")
    return 2.0 * (value - 1.0) / 4.0 - 1.0


def population_variance(values: Sequence[float]) -> float:
    """Population variance (ddof=0), matching the attitude spine convention."""

    if not values:
        return 0.0
    return float(statistics.pvariance([float(value) for value in values]))


def summarize_scores(
    pre_scores: Mapping[str, int],
    post_scores: Mapping[str, int],
) -> Dict[str, Any]:
    pre_ids = set(pre_scores)
    post_ids = set(post_scores)
    if not pre_ids or pre_ids != post_ids:
        raise ExperimentError(
            "Pre and Post scores must cover the same non-empty participant set")
    ordered = sorted(pre_ids)
    pre_pi = {agent: likert_to_pi(pre_scores[agent]) for agent in ordered}
    post_pi = {agent: likert_to_pi(post_scores[agent]) for agent in ordered}
    per_agent_abs = {
        agent: abs(post_pi[agent] - pre_pi[agent]) for agent in ordered
    }
    per_agent_delta = {
        agent: post_pi[agent] - pre_pi[agent] for agent in ordered
    }
    pre_variance = population_variance(list(pre_pi.values()))
    post_variance = population_variance(list(post_pi.values()))
    return {
        "pre_pi_vector": {key: round(value, 6) for key, value in pre_pi.items()},
        "post_pi_vector": {key: round(value, 6) for key, value in post_pi.items()},
        "per_agent_delta_pi": {
            key: round(value, 6) for key, value in per_agent_delta.items()},
        "per_agent_abs_delta_pi": {
            key: round(value, 6) for key, value in per_agent_abs.items()},
        "mean_abs_pi_shift": round(
            sum(per_agent_abs.values()) / len(per_agent_abs), 6),
        "pre_variance": round(pre_variance, 6),
        "post_variance": round(post_variance, 6),
        "delta_variance": round(post_variance - pre_variance, 6),
    }


def minority_positions(post_pi: Mapping[str, float]) -> List[str]:
    """Participants on the opposite side of zero from the group's post mean."""

    values = list(post_pi.values())
    if not values:
        return []
    mean = sum(values) / len(values)
    if abs(mean) < 1e-12:
        return []
    if mean > 0:
        return sorted(agent for agent, value in post_pi.items() if value < 0)
    return sorted(agent for agent, value in post_pi.items() if value > 0)


# ---------------------------------------------------------------------------
# Schemas and strict Greek JSON extraction
# ---------------------------------------------------------------------------

def _is_greek_letter(character: str) -> bool:
    return (
        "Ͱ" <= character <= "Ͽ"
        or "ἀ" <= character <= "῿"
    )


def _has_greek(text: str) -> bool:
    return any(_is_greek_letter(character) for character in text)


def _has_foreign_letters(text: str) -> bool:
    """True when the text contains alphabetic characters outside Greek script."""

    return any(
        character.isalpha() and not _is_greek_letter(character)
        for character in text
    )


def foreign_script_runs(text: str) -> List[str]:
    """Maximal contiguous runs of alphabetic non-Greek script characters."""

    runs: List[str] = []
    current: List[str] = []
    for character in str(text or ""):
        if character.isalpha() and not _is_greek_letter(character):
            current.append(character)
        elif current:
            runs.append("".join(current))
            current = []
    if current:
        runs.append("".join(current))
    return runs


def is_greek_only(text: str) -> bool:
    value = str(text or "").strip()
    return bool(value) and _has_greek(value) and not _has_foreign_letters(value)


def replace_foreign_runs(text: str, translations: Mapping[str, str]) -> str:
    """Replace every foreign-script run in ``text`` without touching Greek."""

    def _replace_token(match: re.Match[str]) -> str:
        token = match.group(0)
        if not _has_foreign_letters(token):
            return token
        # Split mixed-script tokens (e.g. Greek immediately followed by a
        # glitch fragment) into alternating runs and separate translated runs.
        pieces: List[Tuple[bool, str]] = []
        for character in token:
            foreign = character.isalpha() and not _is_greek_letter(character)
            if pieces and pieces[-1][0] == foreign:
                pieces[-1] = (foreign, pieces[-1][1] + character)
            else:
                pieces.append((foreign, character))
        rebuilt: List[str] = []
        for foreign, piece in pieces:
            if not foreign:
                rebuilt.append(piece)
                continue
            replacement = str(translations.get(piece, "")).strip()
            if not replacement or not is_greek_only(replacement):
                raise ExperimentError(
                    f"missing or non-Greek translation for foreign token {piece!r}")
            rebuilt.append(replacement)
        if len(rebuilt) == 1:
            return rebuilt[0]
        return " ".join(rebuilt)

    return _WORD.sub(_replace_token, str(text or ""))


def _sentence_count(text: str) -> int:
    stripped = text.strip()
    if not stripped:
        return 0
    parts = [part for part in re.split(r"(?<=[.!;])\s+", stripped) if part.strip()]
    # Terminal punctuation without a following space still closes a sentence.
    tail = stripped[-1]
    if len(parts) == 1 and tail not in ".!;":
        return 1
    return len(parts)


class CitizenPerigrafi(BaseModel):
    """Validated Greek «Περιγραφή» distilled from a citizen interview."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    titlos_rolos: str
    perigrafi_el: str
    vasikes_aksies: List[str] = Field(min_length=2, max_length=6)
    rhetorical_register: str

    @field_validator("titlos_rolos", "rhetorical_register")
    @classmethod
    def _short_text(cls, value: str) -> str:
        value = str(value or "").strip()
        if not value:
            raise ExperimentError("field must not be blank")
        if len(value) > 180:
            raise ExperimentError("field must be at most 180 characters")
        if _has_foreign_letters(value):
            raise ExperimentError(
                "field must use Greek letters only (no Latin/CJK/other script tokens)")
        return value

    @field_validator("perigrafi_el")
    @classmethod
    def _description(cls, value: str) -> str:
        value = str(value or "").strip()
        if not _has_greek(value):
            raise ExperimentError("perigrafi_el must be written in Greek")
        if _has_foreign_letters(value):
            raise ExperimentError(
                "perigrafi_el must use Greek letters only (no Latin/CJK/other script tokens)")
        if _sentence_count(value) not in (2, 3):
            raise ExperimentError("perigrafi_el must contain two or three sentences")
        if len(value) > 900:
            raise ExperimentError("perigrafi_el is too long")
        return value

    @field_validator("vasikes_aksies")
    @classmethod
    def _actions(cls, value: List[str]) -> List[str]:
        clean = [str(item).strip() for item in value]
        if any(not item for item in clean):
            raise ExperimentError("vasikes_aksies must not contain blank items")
        if any(_has_foreign_letters(item) for item in clean):
            raise ExperimentError(
                "vasikes_aksies must use Greek letters only (no foreign-script tokens)")
        if len(set(clean)) != len(clean):
            raise ExperimentError("vasikes_aksies must be unique")
        return clean

    @model_validator(mode="after")
    def _greek_actions(self) -> "CitizenPerigrafi":
        if not any(_has_greek(item) for item in self.vasikes_aksies):
            raise ExperimentError("vasikes_aksies must be written in Greek")
        return self


class StanceAudit(BaseModel):
    """One strict-JSON response to the 5-point policy instrument."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    score: int = Field(ge=1, le=5)
    confidence: float = Field(ge=0.0, le=1.0)
    rationale: str

    @field_validator("rationale")
    @classmethod
    def _rationale(cls, value: str) -> str:
        value = str(value or "").strip()
        if not value:
            raise ExperimentError("rationale must not be blank")
        if len(value) > 400:
            raise ExperimentError("rationale must be at most 400 characters")
        return value


def parse_json_object(text: str) -> Dict[str, Any]:
    """Parse the first JSON object, tolerating fences and reasoning blocks."""

    clean, _ = strip_think_blocks(str(text or ""))
    clean = _JSON_FENCE.sub("", clean).strip()
    if not clean:
        raise ExperimentError("empty JSON response")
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
            raise ExperimentError(
                f"could not parse a JSON object from response: {clean[:180]!r}")
    if not isinstance(parsed, dict):
        raise ExperimentError("JSON response must be an object")
    return parsed


def parse_perigrafi(text: str) -> CitizenPerigrafi:
    try:
        return CitizenPerigrafi.model_validate(parse_json_object(text))
    except ExperimentError:
        raise
    except Exception as exc:
        raise ExperimentError(f"invalid Περιγραφή: {exc}") from exc


def parse_stance_audit(text: str) -> StanceAudit:
    try:
        return StanceAudit.model_validate(parse_json_object(text))
    except ExperimentError:
        raise
    except Exception as exc:
        raise ExperimentError(f"invalid stance audit: {exc}") from exc


__all__ = [
    "CandidateScore",
    "CitizenPerigrafi",
    "ExperimentError",
    "LoopSaturationMonitor",
    "MAX_WORDS_ACCEPTED",
    "MIN_WORDS_ACCEPTED",
    "SelectionDecision",
    "StanceAudit",
    "WORD_TARGET",
    "argument_novelty",
    "count_words",
    "foreign_script_runs",
    "is_greek_only",
    "jaccard_ngrams",
    "likert_to_pi",
    "minority_positions",
    "normalize_greek_text",
    "parse_json_object",
    "parse_perigrafi",
    "parse_stance_audit",
    "population_variance",
    "replace_foreign_runs",
    "select_candidate",
    "strip_think_blocks",
    "summarize_scores",
    "word_ngrams",
    "word_tokens",
]
