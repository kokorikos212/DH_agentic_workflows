"""Prospect-theory utility and adaptive reference points.

The experiment's behavioural-economics layer needs three things:

* an asymmetric value function ``V(Δx)`` with loss aversion and diminishing
  sensitivity (Tversky & Kahneman 1992);
* a reference point ``r`` that adapts after each realised outcome;
* a loss-framed cognitive-budget multiplier, so a perceived loss buys more
  System-2 effort than an equal gain.

The module is deliberately pure.  The runners call it with a survey-derived
reference point (the mean pre-deliberation position) and with the realised
post-deliberation position, then persist the diagnostics beside the
attitude audit.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Dict, Mapping, Optional

__all__ = [
    "DEFAULT_PROSPECT_CONFIG",
    "ProspectTheoryConfig",
    "compute_prospect_utility",
    "loss_frame_budget_multiplier",
    "prospect_diagnostics",
    "update_reference_point",
]


@dataclass(frozen=True)
class ProspectTheoryConfig:
    """Tversky–Kahneman cumulative-prospect value parameters."""

    loss_aversion_lambda: float = 2.25
    gain_curvature_alpha: float = 0.88
    loss_curvature_beta: float = 0.88
    reference_decay_gamma: float = 0.70

    def __post_init__(self) -> None:
        if self.loss_aversion_lambda < 1.0:
            raise ValueError("loss_aversion_lambda must be at least 1.0")
        for name in ("gain_curvature_alpha", "loss_curvature_beta"):
            value = float(getattr(self, name))
            if not 0.0 < value <= 1.0:
                raise ValueError(f"{name} must be in (0, 1]")
        if not 0.0 <= self.reference_decay_gamma <= 1.0:
            raise ValueError("reference_decay_gamma must be in [0, 1]")

    def to_dict(self) -> Dict[str, float]:
        return asdict(self)


DEFAULT_PROSPECT_CONFIG = ProspectTheoryConfig()


def compute_prospect_utility(
    delta_x: float,
    config: ProspectTheoryConfig = DEFAULT_PROSPECT_CONFIG,
) -> float:
    """The asymmetric value of a deviation from the reference point.

    Gains use ``x**alpha``; losses use ``-lambda * (-x)**beta``.  ``x`` is in
    the same units as the reference point (for a Likert survey, points of mean
    position).  A zero deviation is zero.
    """
    value = float(delta_x)
    if not math.isfinite(value):
        raise ValueError("delta_x must be finite")
    if value == 0.0:
        return 0.0
    if value > 0.0:
        return float(value ** config.gain_curvature_alpha)
    return float(
        -config.loss_aversion_lambda
        * ((-value) ** config.loss_curvature_beta))


def update_reference_point(
    current_ref: float,
    realized_outcome: float,
    gamma: float = DEFAULT_PROSPECT_CONFIG.reference_decay_gamma,
) -> float:
    """``r_{t+1} = gamma * r_t + (1 - gamma) * outcome``."""
    current = float(current_ref)
    outcome = float(realized_outcome)
    decay = float(gamma)
    if not math.isfinite(current) or not math.isfinite(outcome):
        raise ValueError("reference point and outcome must be finite")
    if not 0.0 <= decay <= 1.0:
        raise ValueError("gamma must be in [0, 1]")
    return float(decay * current + (1.0 - decay) * outcome)


def loss_frame_budget_multiplier(
    delta_x: float,
    config: ProspectTheoryConfig = DEFAULT_PROSPECT_CONFIG,
    *,
    max_multiplier: float = 2.0,
) -> float:
    """How much extra cognitive budget a loss-framed deviation buys.

    The multiplier is ``1 + 0.5 * |V(Δx)|`` for a loss and ``1`` for a gain or
    no change, capped at ``max_multiplier``.  It is intentionally conservative:
    the budget is a ceiling, not a target, and the experiment must not turn a
    small loss into an unbounded token spend.
    """
    value = float(delta_x)
    if not math.isfinite(value):
        raise ValueError("delta_x must be finite")
    if value >= 0.0:
        return 1.0
    try:
        magnitude = abs(compute_prospect_utility(value, config))
    except (OverflowError, ValueError):
        magnitude = 0.0
    return float(min(max_multiplier, 1.0 + 0.5 * magnitude))


def prospect_diagnostics(
    *,
    initial_reference_points: Mapping[str, float],
    post_positions: Mapping[str, float],
    config: ProspectTheoryConfig = DEFAULT_PROSPECT_CONFIG,
) -> Dict[str, Any]:
    """Per-agent prospect diagnostics for one completed run.

    ``post_positions`` is each agent's mean post-survey position.  The result
    is JSON-friendly and is persisted inside ``attitude_audit.prospect``.
    """
    config = config or DEFAULT_PROSPECT_CONFIG
    agents: Dict[str, Dict[str, Any]] = {}
    for agent_id in sorted(initial_reference_points):
        r0 = float(initial_reference_points[agent_id])
        realized = post_positions.get(agent_id)
        if realized is None:
            continue
        delta = float(realized) - r0
        utility = compute_prospect_utility(delta, config)
        agents[agent_id] = {
            "initial_reference_point": round(r0, 6),
            "realized_outcome": round(float(realized), 6),
            "delta_x": round(delta, 6),
            "prospect_utility": round(utility, 6),
            "loss_framed": delta < 0.0,
            "cognitive_budget_multiplier": round(
                loss_frame_budget_multiplier(delta, config), 6),
            "next_reference_point": round(
                update_reference_point(
                    r0, float(realized), config.reference_decay_gamma), 6),
        }
    return {
        "config": config.to_dict(),
        "agents": agents,
        "mean_delta_x": (
            round(sum(row["delta_x"] for row in agents.values())
                  / len(agents), 6) if agents else 0.0),
        "loss_framed_agents": sorted(
            agent for agent, row in agents.items() if row["loss_framed"]),
    }
