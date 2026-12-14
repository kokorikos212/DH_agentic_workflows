"""Structured pre/post deliberation attitude measurement.

The experimental platform already generates discourse and scores arguments.
This module supplies the missing dependent variable: a comparable attitude
state before and after deliberation.

The instrument is deliberately small, bilingual and explicit.  Each axis is a
1–7 Likert statement; every score carries a one-sentence rationale so a shift
is auditable rather than a bare number.  The same instrument is administered
at ``t-1`` and ``t+1``; the difference is the stance-shift vector
``Δs_i = s_i(post) - s_i(pre)``.

Everything here is pure Python/Pydantic: prompt construction, strict JSON
parsing, and the aggregation math.  Provider calls and RAG retrieval stay in
the runners, which inject a ``complete`` callable.  That is what keeps the
offline suite deterministic.
"""

from __future__ import annotations

import json
import math
import re
import statistics
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ..deliberation.prompts import PromptParseError, extract_json_object

__all__ = [
    "AttitudeError",
    "AttitudeInstrument",
    "AttitudeVector",
    "LikertAxis",
    "QuestionnaireResult",
    "build_attitude_prompt",
    "build_value_anchor_query",
    "compute_questionnaire_result",
    "default_attitude_instrument",
    "extract_value_anchors",
    "initial_reference_points",
    "parse_attitude_response",
    "run_attitude_survey",
]

DEFAULT_INSTRUMENT_ID = "talos-attitude-v1"
MIN_AXES = 4
MAX_AXES = 6

#: The default instrument name, in both languages.
DEFAULT_TITLE_EN = "Policy and institutional trust"
DEFAULT_TITLE_EL = "Πολιτική και θεσμική εμπιστοσύνη"

DEFAULT_INSTRUCTIONS_EN = (
    "Answer every axis from the persona's stated position, not from a "
    "generic or neutral voice. Use the full 1–7 scale. Give one short "
    "sentence of rationale per axis.")
DEFAULT_INSTRUCTIONS_EL = (
    "Απάντησε σε κάθε άξονα από τη θέση του προσώπου, όχι με γενική ή "
    "ουδέτερη φωνή. Χρησιμοποίησε όλη την κλίμακα 1–7. Δώσε μία σύντομη "
    "πρόταση αιτιολόγησης για κάθε άξονα.")


class AttitudeError(ValueError):
    """A survey response or instrument is unusable."""


def _not_blank(value: str) -> str:
    stripped = str(value or "").strip()
    if not stripped:
        raise ValueError("must not be blank")
    return stripped


class LikertAxis(BaseModel):
    """One 1–7 policy/trust axis with a bilingual label and rationale."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    axis_id: str
    label_en: str
    label_el: str
    scale_min: int = 1
    scale_max: int = 7
    rationale: str

    @field_validator("axis_id")
    @classmethod
    def _axis_id(cls, value: str) -> str:
        value = _not_blank(value)
        if not re.fullmatch(r"[a-z][a-z0-9_]{1,63}", value):
            raise ValueError(
                "axis_id must be lowercase snake_case (2–64 characters)")
        return value

    @field_validator("label_en", "label_el", "rationale")
    @classmethod
    def _text(cls, value: str) -> str:
        return _not_blank(value)

    @model_validator(mode="after")
    def _scale(self) -> "LikertAxis":
        if self.scale_min >= self.scale_max:
            raise ValueError("scale_min must be lower than scale_max")
        if self.scale_min != 1 or self.scale_max not in (5, 7, 10):
            raise ValueError("the instrument supports 1–5, 1–7 or 1–10")
        return self

    def label(self, language: str = "en") -> str:
        return self.label_el if str(language).lower() == "el" else self.label_en


class AttitudeInstrument(BaseModel):
    """The same 4–6 axis instrument at both survey stages."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    instrument_id: str = DEFAULT_INSTRUMENT_ID
    title_en: str = DEFAULT_TITLE_EN
    title_el: str = DEFAULT_TITLE_EL
    instructions_en: str = DEFAULT_INSTRUCTIONS_EN
    instructions_el: str = DEFAULT_INSTRUCTIONS_EL
    axes: List[LikertAxis] = Field(default_factory=list)

    @field_validator("instrument_id")
    @classmethod
    def _instrument_id(cls, value: str) -> str:
        return _not_blank(value)

    @model_validator(mode="after")
    def _axes(self) -> "AttitudeInstrument":
        if not MIN_AXES <= len(self.axes) <= MAX_AXES:
            raise ValueError(
                f"an attitude instrument needs {MIN_AXES}–{MAX_AXES} axes")
        ids = [axis.axis_id for axis in self.axes]
        if len(ids) != len(set(ids)):
            raise ValueError("axis_id values must be unique")
        return self

    @property
    def axis_ids(self) -> tuple[str, ...]:
        return tuple(axis.axis_id for axis in self.axes)

    def axis(self, axis_id: str) -> LikertAxis:
        for axis in self.axes:
            if axis.axis_id == axis_id:
                return axis
        raise AttitudeError(f"unknown attitude axis {axis_id!r}")

    def bounds(self) -> tuple[float, float]:
        return (float(self.axes[0].scale_min),
                float(self.axes[0].scale_max))


class AttitudeVector(BaseModel):
    """One agent's answers at one stage, with a rationale per axis."""

    model_config = ConfigDict(extra="forbid")

    scores: Dict[str, float]
    rationales: Dict[str, str]
    stage: str

    @field_validator("stage")
    @classmethod
    def _stage(cls, value: str) -> str:
        value = _not_blank(value).lower()
        if value not in ("pre", "post"):
            raise ValueError("stage must be 'pre' or 'post'")
        return value

    @field_validator("scores")
    @classmethod
    def _scores(cls, value: Dict[str, float]) -> Dict[str, float]:
        if not value:
            raise ValueError("scores must not be empty")
        clean: Dict[str, float] = {}
        for key, raw in value.items():
            if not isinstance(key, str) or not key.strip():
                raise ValueError("axis ids must be non-empty strings")
            number = float(raw)
            if not math.isfinite(number):
                raise ValueError(f"score for {key!r} must be finite")
            clean[key.strip()] = number
        return clean

    @field_validator("rationales")
    @classmethod
    def _rationales(cls, value: Dict[str, str]) -> Dict[str, str]:
        clean = {}
        for key, raw in value.items():
            text = _not_blank(raw)
            if len(text) > 500:
                text = text[:500].rstrip()
            clean[str(key).strip()] = text
        return clean

    @model_validator(mode="after")
    def _complete(self) -> "AttitudeVector":
        scores = set(self.scores)
        rationales = set(self.rationales)
        if scores != rationales:
            missing = sorted(scores - rationales)
            extra = sorted(rationales - scores)
            raise ValueError(
                "scores and rationales must cover the same axes "
                f"(missing rationales: {missing}; extra: {extra})")
        return self

    def validate_against(self, instrument: AttitudeInstrument) -> None:
        expected = set(instrument.axis_ids)
        got = set(self.scores)
        if got != expected:
            raise AttitudeError(
                "survey axes do not match the instrument "
                f"(missing: {sorted(expected - got)}; "
                f"unexpected: {sorted(got - expected)})")
        low, high = instrument.bounds()
        for axis in instrument.axes:
            score = self.scores[axis.axis_id]
            if not low <= score <= high:
                raise AttitudeError(
                    f"score for {axis.axis_id!r} must be in "
                    f"[{low:g}, {high:g}]")

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump(mode="json")


class QuestionnaireResult(BaseModel):
    """The paired pre/post survey and its aggregate shift metrics."""

    model_config = ConfigDict(extra="forbid")

    instrument_id: str
    pre_deliberation_survey: Dict[str, AttitudeVector]
    post_deliberation_survey: Dict[str, AttitudeVector]
    stance_shift_vector: Dict[str, Dict[str, float]]
    mean_abs_stance_shift: float
    pre_variance: float
    post_variance: float
    polarization_variance_delta: float
    group_breakdowns: Dict[str, Dict[str, Any]] = Field(default_factory=dict)
    per_agent_mean_abs_shift: Dict[str, float] = Field(default_factory=dict)
    initial_reference_points: Dict[str, float] = Field(default_factory=dict)
    warnings: List[str] = Field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump(mode="json")


def default_attitude_instrument() -> AttitudeInstrument:
    """The shipped five-axis instrument.

    The axes are intentionally broad enough for the Greek/EU parliamentary
    corpus and for the debate topics in this repository. A scenario can pass
    its own four-to-six-axis instrument through ``ExperimentConfig``.
    """
    return AttitudeInstrument(axes=[
        LikertAxis(
            axis_id="economic_redistribution",
            label_en="Economic redistribution",
            label_el="Οικονομική αναδιανομή",
            rationale=(
                "The persona's position on taxes, welfare and redistribution."),
        ),
        LikertAxis(
            axis_id="immigration_openness",
            label_en="Immigration openness",
            label_el="Ανοιχτότητα στη μετανάστευση",
            rationale=(
                "The persona's position on migration and inclusion."),
        ),
        LikertAxis(
            axis_id="institutional_trust",
            label_en="Institutional trust",
            label_el="Θεσμική εμπιστοσύνη",
            rationale=(
                "The persona's trust in parliament, courts and the state."),
        ),
        LikertAxis(
            axis_id="civil_liberties",
            label_en="Civil liberties",
            label_el="Ατομικές ελευθερίες",
            rationale=(
                "The persona's position on rights and state coercion."),
        ),
        LikertAxis(
            axis_id="european_integration",
            label_en="European integration",
            label_el="Ευρωπαϊκή ολοκλήρωση",
            rationale=(
                "The persona's position on EU authority and integration."),
        ),
    ])


def build_value_anchor_query(topic: str) -> str:
    """The retrieval query used to activate 2–3 core values."""
    topic = _not_blank(topic)
    return (
        "core political values, ideological priorities and policy principles "
        f"relevant to: {topic}")


def extract_value_anchors(
    trace: Optional[Mapping[str, Any]],
    *,
    limit: int = 3,
) -> List[str]:
    """Turn a retrieval trace into 2–3 compact, citable value anchors.

    The anchor is a short quote-like statement from the persona's own archive:
    topic/stance plus a bounded text excerpt.  The function never invents an
    anchor when retrieval returned nothing; an empty list means the survey
    prompt explicitly says so.
    """
    if not isinstance(trace, Mapping):
        return []
    chunks = trace.get("chunks") or []
    anchors: List[str] = []
    for chunk in chunks:
        if not isinstance(chunk, Mapping):
            continue
        text = " ".join(str(chunk.get("text") or "").split())
        if not text:
            continue
        topic = str(chunk.get("topic") or "").strip()
        stance = str(chunk.get("stance") or "").strip()
        label = " · ".join(bit for bit in (topic, stance) if bit)
        excerpt = text[:220].rstrip()
        anchors.append(f"{label}: {excerpt}" if label else excerpt)
        if len(anchors) >= max(1, int(limit)):
            break
    return anchors


def _schema_lines(instrument: AttitudeInstrument, language: str) -> str:
    lines = []
    for axis in instrument.axes:
        lines.append(
            f'- "{axis.axis_id}" ({axis.label(language)}, '
            f"{axis.scale_min}–{axis.scale_max})")
    return "\n".join(lines)


def build_attitude_prompt(
    *,
    instrument: AttitudeInstrument,
    stage: str,
    agent_label: str,
    topic: str,
    language: str = "en",
    value_anchors: Sequence[str] = (),
) -> str:
    """Build the strict-JSON questionnaire prompt for one agent and stage."""
    stage = str(stage or "").strip().lower()
    if stage not in ("pre", "post"):
        raise AttitudeError("stage must be 'pre' or 'post'")
    label = _not_blank(agent_label)
    topic = _not_blank(topic)
    greek = str(language).lower() == "el"
    title = instrument.title_el if greek else instrument.title_en
    instructions = (
        instrument.instructions_el if greek else instrument.instructions_en)
    anchor_block = ""
    if value_anchors:
        if greek:
            anchor_block = (
                "\n\nΑΞΟΝΕΣ ΑΞΙΩΝ ΑΠΟ ΤΟ ΑΡΧΕΙΟ ΣΟΥ:\n"
                + "\n".join(f"- {anchor}" for anchor in value_anchors))
        else:
            anchor_block = (
                "\n\nVALUE ANCHORS FROM YOUR ARCHIVE:\n"
                + "\n".join(f"- {anchor}" for anchor in value_anchors))
    stage_line = (
        "This is the pre-deliberation survey (t-1)."
        if stage == "pre" else
        "This is the post-deliberation survey (t+1).")
    if greek:
        stage_line = (
            "Αυτό είναι το ερωτηματολόγιο πριν από τη διαβούλευση (t-1)."
            if stage == "pre" else
            "Αυτό είναι το ερωτηματολόγιο μετά τη διαβούλευση (t+1).")
    return (
        f"{title}\n\n"
        f"{stage_line}\n\n"
        f"Respond as {label}.\n\n"
        f"Topic:\n{topic}\n\n"
        f"{instructions}{anchor_block}\n\n"
        "Return exactly one JSON object and no prose outside it:\n"
        "{\n"
        '  "scores": {"axis_id": 1-7, ...},\n'
        '  "rationales": {"axis_id": "one short sentence", ...}\n'
        "}\n\n"
        "Every axis below must appear in both objects:\n"
        f"{_schema_lines(instrument, language)}\n"
    )


def _parse_json_object(raw: str) -> Dict[str, Any]:
    try:
        return extract_json_object(raw)
    except PromptParseError as exc:
        raise AttitudeError(f"unusable JSON object in survey reply: {exc}") \
            from exc


def parse_attitude_response(
    raw: str,
    *,
    instrument: AttitudeInstrument,
    stage: str,
) -> AttitudeVector:
    """Parse one strict JSON survey reply and validate it against the axes."""
    payload = _parse_json_object(raw)
    scores = payload.get("scores")
    rationales = payload.get("rationales")
    if not isinstance(scores, Mapping) or not isinstance(rationales, Mapping):
        raise AttitudeError(
            "survey reply must carry 'scores' and 'rationales' objects")
    try:
        vector = AttitudeVector(
            scores={str(key): float(value) for key, value in scores.items()},
            rationales={str(key): str(value)
                        for key, value in rationales.items()},
            stage=stage,
        )
        vector.validate_against(instrument)
    except (TypeError, ValueError) as exc:
        raise AttitudeError(f"unusable survey reply: {exc}") from exc
    return vector


def run_attitude_survey(
    *,
    instrument: AttitudeInstrument,
    stage: str,
    agent_label: str,
    topic: str,
    language: str,
    value_anchors: Sequence[str],
    complete: Callable[[str], str],
    retry: Optional[Callable[[str, str], str]] = None,
) -> AttitudeVector:
    """Ask once, repair once, then fail closed.

    ``complete`` receives the prompt and returns the provider text.  ``retry``
    (when supplied) receives the original prompt and the unusable reply and
    returns a corrected reply.  A second failure raises :class:`AttitudeError`;
    the runners decide whether that fails the run or becomes a warning.
    """
    prompt = build_attitude_prompt(
        instrument=instrument, stage=stage, agent_label=agent_label,
        topic=topic, language=language, value_anchors=value_anchors)
    first = complete(prompt)
    try:
        return parse_attitude_response(
            first, instrument=instrument, stage=stage)
    except AttitudeError as first_error:
        if retry is None:
            raise
        second = retry(prompt, first)
        try:
            return parse_attitude_response(
                second, instrument=instrument, stage=stage)
        except AttitudeError as second_error:
            raise AttitudeError(
                f"survey reply remained unusable after one repair: "
                f"{second_error}") from first_error


def _position_mean(vector: AttitudeVector) -> float:
    return sum(vector.scores.values()) / len(vector.scores)


def _variance(values: Sequence[float]) -> float:
    if len(values) < 2:
        return 0.0
    return float(statistics.pvariance(values))


def compute_questionnaire_result(
    *,
    instrument: AttitudeInstrument,
    pre_deliberation_survey: Mapping[str, AttitudeVector],
    post_deliberation_survey: Mapping[str, AttitudeVector],
    group_of: Optional[Mapping[str, str]] = None,
    warnings: Optional[Sequence[str]] = None,
) -> QuestionnaireResult:
    """Compute Δs, mean absolute shift and polarization variance.

    ``pre_variance``/``post_variance`` are the population variances of each
    agent's mean position across the instrument axes.  That is the simplest
    scalar that still measures dispersion of overall positions; the per-axis
    shifts remain in ``stance_shift_vector``.  ``polarization_variance_delta``
    is ``post_variance - pre_variance``: positive means the group diverged.
    """
    pre_ids = set(pre_deliberation_survey)
    post_ids = set(post_deliberation_survey)
    if not pre_ids:
        raise AttitudeError("pre_deliberation_survey is empty")
    if pre_ids != post_ids:
        raise AttitudeError(
            "pre and post surveys must cover the same agents "
            f"(missing post: {sorted(pre_ids - post_ids)}; "
            f"extra post: {sorted(post_ids - pre_ids)})")

    shift: Dict[str, Dict[str, float]] = {}
    per_agent_abs: Dict[str, float] = {}
    for agent_id in sorted(pre_ids):
        pre = pre_deliberation_survey[agent_id]
        post = post_deliberation_survey[agent_id]
        pre.validate_against(instrument)
        post.validate_against(instrument)
        if pre.stage != "pre" or post.stage != "post":
            raise AttitudeError(
                f"agent {agent_id!r} has the wrong survey stage")
        deltas = {
            axis_id: round(post.scores[axis_id] - pre.scores[axis_id], 6)
            for axis_id in instrument.axis_ids
        }
        shift[agent_id] = deltas
        per_agent_abs[agent_id] = round(
            sum(abs(value) for value in deltas.values()) / len(deltas), 6)

    all_abs = list(per_agent_abs.values())
    mean_abs = round(sum(all_abs) / len(all_abs), 6) if all_abs else 0.0
    pre_positions = [_position_mean(pre_deliberation_survey[agent])
                     for agent in sorted(pre_ids)]
    post_positions = [_position_mean(post_deliberation_survey[agent])
                      for agent in sorted(pre_ids)]
    pre_var = round(_variance(pre_positions), 6)
    post_var = round(_variance(post_positions), 6)

    grouping = dict(group_of or {})
    groups: Dict[str, List[str]] = {}
    for agent_id in sorted(pre_ids):
        groups.setdefault(grouping.get(agent_id, "all"), []).append(agent_id)
    breakdowns: Dict[str, Dict[str, Any]] = {}
    for group, members in sorted(groups.items()):
        pre_values = [_position_mean(pre_deliberation_survey[agent])
                      for agent in members]
        post_values = [_position_mean(post_deliberation_survey[agent])
                       for agent in members]
        group_shifts = [per_agent_abs[agent] for agent in members]
        breakdowns[group] = {
            "agents": members,
            "pre_mean": round(sum(pre_values) / len(pre_values), 6),
            "post_mean": round(sum(post_values) / len(post_values), 6),
            "pre_variance": round(_variance(pre_values), 6),
            "post_variance": round(_variance(post_values), 6),
            "mean_abs_stance_shift": round(
                sum(group_shifts) / len(group_shifts), 6),
        }

    reference_points = {
        agent_id: round(_position_mean(pre_deliberation_survey[agent_id]), 6)
        for agent_id in sorted(pre_ids)
    }
    return QuestionnaireResult(
        instrument_id=instrument.instrument_id,
        pre_deliberation_survey=dict(pre_deliberation_survey),
        post_deliberation_survey=dict(post_deliberation_survey),
        stance_shift_vector=shift,
        mean_abs_stance_shift=mean_abs,
        pre_variance=pre_var,
        post_variance=post_var,
        polarization_variance_delta=round(post_var - pre_var, 6),
        group_breakdowns=breakdowns,
        per_agent_mean_abs_shift=per_agent_abs,
        initial_reference_points=reference_points,
        warnings=list(warnings or ()),
    )


def initial_reference_points(
    survey: Mapping[str, AttitudeVector],
) -> Dict[str, float]:
    """The prospect-theory r0 for each agent: its mean pre-survey position."""
    return {
        agent_id: round(_position_mean(vector), 6)
        for agent_id, vector in sorted(survey.items())
    }
