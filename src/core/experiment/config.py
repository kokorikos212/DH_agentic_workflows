"""Experiment-wide cognitive policy: slow System 2 by default.

Deliberation is a reasoning task, not a reflex.  The default experiment
config therefore keeps every turn in slow System 2 with DeepThought enabled
and a large initial cognitive budget.  System-1 degradation (the fatigue
ablation) is available only when a caller explicitly asks for it, so a normal
run cannot silently drop into shallow heuristics halfway through a debate.

``ExperimentConfig`` is deliberately small and JSON-friendly: it is echoed in
run start events, turn metrics and the saved transcript metadata.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional

from ..agent.deepthought import (
    DEFAULT_DEPTH,
    DeepThoughtConfig,
    SYSTEM_1,
    SYSTEM_2,
    normalize_depth,
)

DEFAULT_INITIAL_TOKEN_CAPITAL = 10_000


@dataclass(frozen=True)
class ExperimentConfig:
    """One run's cognitive policy."""

    cognitive_mode: str = SYSTEM_2
    deep_thought: bool = True
    reasoning_depth: str = DEFAULT_DEPTH
    #: ``auto`` uses the adaptive classifier per turn; a tier name forces it.
    thinking_tier: str = "auto"
    initial_token_capital: int = DEFAULT_INITIAL_TOKEN_CAPITAL
    #: When true, token pressure may never downshift a turn to System 1.
    enforce_slow_system2: bool = True

    @classmethod
    def for_run(cls, *, deep_thought: Optional[bool] = None,
                reasoning_depth: Optional[str] = None,
                thinking_tier: Optional[str] = None,
                allow_system1_fatigue: bool = False,
                initial_token_capital: int = DEFAULT_INITIAL_TOKEN_CAPITAL,
                ) -> "ExperimentConfig":
        """Resolve the run policy from request/CLI flags.

        ``allow_system1_fatigue`` is the only way to switch enforcement off;
        DeepThought itself may still be disabled explicitly for a clean
        two-cell ablation, but the default remains on.
        """
        chosen_tier = str(thinking_tier or "auto").strip().lower()
        if chosen_tier not in {"auto", "trivial", "standard", "deliberative"}:
            chosen_tier = "auto"
        return cls(
            cognitive_mode=SYSTEM_2,
            deep_thought=True if deep_thought is None else bool(deep_thought),
            reasoning_depth=normalize_depth(reasoning_depth),
            thinking_tier=chosen_tier,
            initial_token_capital=max(1, int(initial_token_capital)),
            enforce_slow_system2=not bool(allow_system1_fatigue),
        )

    def deepthought(self) -> DeepThoughtConfig:
        return DeepThoughtConfig.from_env(
            enabled=self.deep_thought, depth=self.reasoning_depth)

    def budget(self, measured: Optional[int]) -> int:
        """The cognitive budget a turn actually gets.

        In enforced System 2 the run's initial capital is a floor: a prompt
        that happens to be long must not push the turn into System 1.
        """
        value = int(measured or 0)
        if self.enforce_slow_system2:
            return max(value, int(self.initial_token_capital))
        return value

    def mode_for(self, *, requested: Optional[str] = None) -> str:
        """The mode a turn runs in; enforcement overrides downshifts."""
        if self.enforce_slow_system2:
            return SYSTEM_2
        chosen = str(requested or self.cognitive_mode).upper()
        return chosen if chosen in (SYSTEM_1, SYSTEM_2) else SYSTEM_2

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


__all__ = [
    "DEFAULT_INITIAL_TOKEN_CAPITAL",
    "ExperimentConfig",
    "SYSTEM_1",
    "SYSTEM_2",
]
