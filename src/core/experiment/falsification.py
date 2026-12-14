"""Typed epistemic falsification gate (Questionnaire of Grounding).

The platform distinguishes two kinds of measured quantity:

* ``CALIBRATION_TARGET`` — an empirical fidelity benchmark for the simulator
  itself (RAG grounding, held-out debate similarity, stylometric fidelity).
  A miss means an input factor is wrong, so the diagnostic is
  ``REFINE_SIMULATOR_INPUTS``.
* ``OUTCOME_PREDICTION`` — an emergent institutional outcome under a novel
  topology or shock.  A miss is not a simulator bug: it is evidence for a
  ``DESIGN_INTERVENTION`` or, under a degraded topology, a
  ``NORMATIVE_FAILURE_WARNING``.

The gate passes only when the point estimate is inside the tolerance band
**and** the paired-bootstrap confidence interval contains the ground truth.
That combination prevents a lucky mean from hiding a wide, untrustworthy
interval.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

__all__ = [
    "DiagnosticAction",
    "GroundingGateResult",
    "VariableRole",
    "bootstrap_confidence_interval",
    "evaluate_grounding_gate",
]


class VariableRole(str, Enum):
    CALIBRATION_TARGET = "calibration_target"
    OUTCOME_PREDICTION = "outcome_prediction"


class DiagnosticAction(str, Enum):
    OK = "ok"
    REFINE_SIMULATOR_INPUTS = "refine_simulator_inputs"
    DESIGN_INTERVENTION = "design_intervention"
    NORMATIVE_FAILURE_WARNING = "normative_failure_warning"


@dataclass(frozen=True)
class GroundingGateResult:
    """One variable's verdict against its ground truth."""

    variable: str
    role: VariableRole
    empirical_estimate: float
    ground_truth_mean: float
    tolerance_band: float
    ci_low: Optional[float]
    ci_high: Optional[float]
    confidence_ok: bool
    tolerance_ok: bool
    passes: bool
    diagnostic_action: DiagnosticAction
    input_factors: List[str] = field(default_factory=list)
    message: str = ""
    context: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["role"] = self.role.value
        data["diagnostic_action"] = self.diagnostic_action.value
        return data


def _percentile(sorted_values: Sequence[float], fraction: float) -> float:
    if not sorted_values:
        raise ValueError("cannot take a percentile of an empty sample")
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    position = (len(sorted_values) - 1) * max(0.0, min(1.0, fraction))
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return float(sorted_values[lower])
    weight = position - lower
    return float(
        sorted_values[lower] * (1.0 - weight)
        + sorted_values[upper] * weight)


def bootstrap_confidence_interval(
    samples: Iterable[float],
    *,
    confidence: float = 0.95,
) -> tuple[float, float]:
    """Percentile bootstrap interval from paired-resample estimates."""
    values = sorted(float(value) for value in samples)
    if not values:
        raise ValueError("bootstrap samples must not be empty")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be in (0, 1)")
    tail = (1.0 - confidence) / 2.0
    return (_percentile(values, tail), _percentile(values, 1.0 - tail))


def evaluate_grounding_gate(
    *,
    variable: str,
    role: VariableRole | str,
    empirical_estimate: float,
    ground_truth_mean: float,
    tolerance_band: float,
    bootstrap_samples: Optional[Sequence[float]] = None,
    input_factors: Optional[Sequence[str]] = None,
    context: Optional[Mapping[str, Any]] = None,
) -> GroundingGateResult:
    """Evaluate one typed variable against its ground truth.

    ``bootstrap_samples`` are the paired-resample estimates (for example, the
    per-turn ``sim_target`` values resampled with replacement).  When omitted,
    ``ci_low``/``ci_high`` are ``None`` and ``confidence_ok`` is true because
    no interval contradicts the estimate.
    """
    try:
        selected_role = (role if isinstance(role, VariableRole)
                         else VariableRole(str(role)))
    except ValueError as exc:
        raise ValueError(f"unknown VariableRole: {role!r}") from exc
    estimate = float(empirical_estimate)
    truth = float(ground_truth_mean)
    tolerance = float(tolerance_band)
    if not all(math.isfinite(value)
               for value in (estimate, truth, tolerance)):
        raise ValueError("estimate, ground truth and tolerance must be finite")
    if tolerance < 0.0:
        raise ValueError("tolerance_band must be non-negative")

    tolerance_ok = abs(estimate - truth) <= tolerance
    ci_low: Optional[float] = None
    ci_high: Optional[float] = None
    confidence_ok = True
    if bootstrap_samples is not None:
        samples = [float(value) for value in bootstrap_samples
                   if math.isfinite(float(value))]
        if not samples:
            raise ValueError("bootstrap_samples must not be empty")
        ci_low, ci_high = bootstrap_confidence_interval(samples)
        confidence_ok = ci_low <= truth <= ci_high

    passes = tolerance_ok and confidence_ok
    factors = [str(value) for value in (input_factors or ()) if str(value)]
    chosen_context = dict(context or {})
    if passes:
        action = DiagnosticAction.OK
        message = (
            f"{variable}: estimate {estimate:.4f} is within "
            f"±{tolerance:.4f} of {truth:.4f}"
            + (" and the 95% CI contains the truth." if ci_low is not None
               else "."))
    elif selected_role is VariableRole.CALIBRATION_TARGET:
        action = DiagnosticAction.REFINE_SIMULATOR_INPUTS
        message = (
            f"{variable}: calibration target missed by "
            f"{abs(estimate - truth):.4f} (tolerance {tolerance:.4f}); "
            "refine the named simulator input factor(s): "
            + (", ".join(factors) if factors else "unspecified"))
    elif chosen_context.get("degraded_topology") or chosen_context.get(
            "polarized"):
        action = DiagnosticAction.NORMATIVE_FAILURE_WARNING
        message = (
            f"{variable}: outcome prediction missed under a degraded/"
            "polarized topology; record this as a normative failure warning "
            "rather than tuning the simulator.")
    else:
        action = DiagnosticAction.DESIGN_INTERVENTION
        message = (
            f"{variable}: outcome prediction missed by "
            f"{abs(estimate - truth):.4f}; the result supports a mechanism "
            "design intervention.")

    return GroundingGateResult(
        variable=str(variable),
        role=selected_role,
        empirical_estimate=round(estimate, 6),
        ground_truth_mean=round(truth, 6),
        tolerance_band=round(tolerance, 6),
        ci_low=None if ci_low is None else round(ci_low, 6),
        ci_high=None if ci_high is None else round(ci_high, 6),
        confidence_ok=bool(confidence_ok),
        tolerance_ok=bool(tolerance_ok),
        passes=bool(passes),
        diagnostic_action=action,
        input_factors=factors,
        message=message,
        context=chosen_context,
    )
