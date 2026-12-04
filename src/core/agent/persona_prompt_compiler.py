"""Compile a mined persona profile into a parametric deliberation prompt.

The compiler is deliberately separate from note loading and model calls: it
takes a :class:`PersonaProfile` and returns a deterministic English prompt.
That makes the prompt unit-testable and keeps the chat, runner and network
surfaces from inventing their own wording.

``token_capital`` is the **cognitive budget** left for this turn's answer
(see :func:`estimate_cognitive_budget`), not the ~6,000-token RAG retrieval
budget.  The two are intentionally separate: the System 1/System 2 gate
should respond to context pressure, not to how much archive retrieval is
allowed.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, Literal, Optional, Sequence

from pydantic import BaseModel, ConfigDict, Field, field_validator

#: Qwen3.6's served context window.  A caller with another model passes its
#: own ``model_context_tokens`` to :func:`estimate_cognitive_budget`.
DEFAULT_MODEL_CONTEXT_TOKENS = 24576
#: Leave room for the answer even when the prompt is long.
DEFAULT_RESERVED_OUTPUT_TOKENS = 1200
#: The approved System 2 -> System 1 boundary, on the cognitive budget.
DEFAULT_SYSTEM2_THRESHOLD = 250

_GREEK_CLASS = "Ͱ-Ͽἀ-῿"
_GREEK_TOKEN = re.compile(f"[{_GREEK_CLASS}][{_GREEK_CLASS}'’\\-]*")
_GREEK_ANY = re.compile(f"[{_GREEK_CLASS}]")
_SPACE = re.compile(r"\s+")


class StyleVector(BaseModel):
    """Six orthogonal 1-5 style axes, as approved in the mining protocol."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    combative_register: int = Field(ge=1, le=5)
    epistemic_grounding: int = Field(ge=1, le=5)
    figurative_concreteness: int = Field(ge=1, le=5)
    formality_syntax: int = Field(ge=1, le=5)
    emotional_temperature: int = Field(ge=1, le=5)
    deliberative_openness: int = Field(ge=1, le=5)

    def as_dict(self) -> Dict[str, int]:
        return self.model_dump()


def parse_style_vector(value: Any) -> Optional[StyleVector]:
    """Coerce YAML/RDF metadata into a vector, or ``None`` when invalid."""
    if value is None:
        return None
    if isinstance(value, StyleVector):
        return value
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except (TypeError, ValueError):
            return None
    try:
        return StyleVector.model_validate(value)
    except Exception:  # noqa: BLE001 — a malformed note is legacy, not fatal
        return None


def parse_metadata_mapping(value: Any) -> Dict[str, Any]:
    """Coerce a YAML/RDF mapping field to a dict; anything else is empty."""
    if value is None:
        return {}
    if isinstance(value, dict):
        return dict(value)
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except (TypeError, ValueError):
            return {}
        return dict(parsed) if isinstance(parsed, dict) else {}
    return {}


class PersonaProfile(BaseModel):
    """Everything one parametric prompt needs; no note or store access."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    agent_id: str = Field(min_length=1)
    display_name: str = Field(min_length=1)
    persona_anchor: str = ""
    style_vector: StyleVector
    #: Remaining answer budget for this turn, in tokens.
    token_capital: int = Field(default=0, ge=0)
    #: Optional hard output cap from the scenario/network runner.
    max_chars: Optional[int] = Field(default=None, ge=20)
    #: Explicit mode for controlled ablations; ``None`` uses token_capital.
    mode_override: Optional[Literal["system1", "system2"]] = None

    @field_validator("display_name")
    @classmethod
    def _display_name_english(cls, value: str) -> str:
        cleaned = _SPACE.sub(" ", strip_greek(value)).strip()
        if not cleaned:
            raise ValueError("display_name must contain English text")
        return cleaned

    @field_validator("persona_anchor")
    @classmethod
    def _anchor_english(cls, value: str) -> str:
        cleaned = _SPACE.sub(" ", strip_greek(value)).strip()
        if len(cleaned) > 600:
            raise ValueError("persona_anchor must be at most 600 characters")
        return cleaned


def strip_greek(text: str) -> str:
    """Remove Greek-script codepoints and tidy punctuation left behind.

    The parametric runtime is English-native.  Mining should already produce
    English text, but the compiler enforces the invariant rather than
    relying on a caller.
    """
    text = _GREEK_TOKEN.sub(" ", text)
    text = _GREEK_ANY.sub(" ", text)
    text = re.sub(r"\(\s*[,;:]?\s*\)", "", text)
    text = re.sub(r'"\s*"', "", text)
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    text = re.sub(r"\s{2,}", " ", text)
    return text.strip(" ,;:.")


def estimate_cognitive_budget(
    *,
    system_prompt: str = "",
    history: Sequence[Any] = (),
    message: str = "",
    model_context_tokens: int = DEFAULT_MODEL_CONTEXT_TOKENS,
    reserved_output_tokens: int = DEFAULT_RESERVED_OUTPUT_TOKENS,
) -> int:
    """Estimate the answer budget left after prompt, history and message.

    This is the gate input for System 1 vs System 2.  It is deliberately not
    the RAG retrieval budget: ``RagSettings.token_capital`` remains a
    separate ~6,000-token allowance for memory.

    Four characters per token is a conservative approximation; the gate only
    needs a boundary, not an exact tokenizer.  ``reserved_output_tokens`` is
    held back so a full context does not produce an empty answer.
    """
    chars = len(system_prompt or "") + len(message or "")
    for item in history or ():
        content = (item.get("content") if isinstance(item, dict)
                   else getattr(item, "content", ""))
        if isinstance(content, str):
            chars += len(content)
    prompt_tokens = chars // 4
    return max(0, int(model_context_tokens) - prompt_tokens
               - int(reserved_output_tokens))


#: One behavioural clause per axis score.  These are intentionally concrete:
#: a model cannot act on a raw statistic such as "0.0201 density".
AXIS_DIRECTIVES: Dict[str, Dict[int, str]] = {
    "combative_register": {
        1: "stay conciliatory and seek common ground; concede valid points openly",
        2: "be firm but courteous; prefer persuasion to confrontation",
        3: "balance institutional courtesy with direct challenge",
        4: "press your opponent hard and name disagreements plainly",
        5: "be openly polemical; attack the claim and its author",
    },
    "epistemic_grounding": {
        1: "argue from ideological axioms and values, not technical evidence",
        2: "prefer principles and political experience over technical detail",
        3: "mix principled claims with concrete legal or statistical evidence",
        4: "ground most claims in statutes, figures or official findings",
        5: "anchor every claim in statutes, figures, deadlines or audits",
    },
    "figurative_concreteness": {
        1: "keep the argument abstract and technocratic; avoid images",
        2: "use plain language and only the occasional example",
        3: "use concrete examples when they clarify the argument",
        4: "reason through everyday scenes, cases and comparisons",
        5: "think in vivid metaphors and lived micro-scenarios",
    },
    "formality_syntax": {
        1: "speak in short, punchy spoken clauses",
        2: "prefer simple, direct sentences",
        3: "use clear, moderately structured sentences",
        4: "use formal, subordinated parliamentary prose",
        5: "use elevated, long-breathed parliamentary periods",
    },
    "emotional_temperature": {
        1: "keep the tone clinical and detached",
        2: "stay measured and restrained",
        3: "show measured urgency where the issue warrants it",
        4: "speak with visible urgency and moral concern",
        5: "speak with passionate urgency and moral outrage",
    },
    "deliberative_openness": {
        1: "hold your anchor dogmatically; do not shift under counter-evidence",
        2: "defend your line firmly and concede only minor points",
        3: "qualify your position when a peer offers credible evidence",
        4: "update your emphasis readily when the evidence warrants it",
        5: "treat your position as provisional and revise it on strong evidence",
    },
}

_AXIS_ORDER = (
    "combative_register",
    "epistemic_grounding",
    "figurative_concreteness",
    "formality_syntax",
    "emotional_temperature",
    "deliberative_openness",
)

_SYSTEM2_RULES = (
    "SYSTEM 2 (Reflective): cross-examine the incoming premise, synthesize "
    "the retrieved records analogically, and state a qualified conclusion."
)
_SYSTEM1_RULES = (
    "SYSTEM 1 (Heuristic): respond from fast ideological intuition without "
    "multi-step qualifications."
)


def _word_budget(mode: str, max_chars: Optional[int]) -> tuple[int, int]:
    low, high = ((55, 80) if mode == "system2" else (30, 50))
    if max_chars is not None:
        cap = max(12, int(max_chars) // 6)
        high = min(high, cap)
        low = min(low, high)
    return low, high


def _budget_phrase(low: int, high: int) -> str:
    if low == high:
        return f"about {low} words"
    return f"{low}-{high} words"


def compile_parametric_system_prompt(
    profile: PersonaProfile,
    system2_threshold: int = DEFAULT_SYSTEM2_THRESHOLD,
) -> str:
    """Render one deterministic English peer-deliberation prompt."""
    if profile.mode_override is not None:
        mode = profile.mode_override
    else:
        mode = ("system2" if profile.token_capital >= int(system2_threshold)
                else "system1")
    low, high = _word_budget(mode, profile.max_chars)

    style = "; ".join(
        AXIS_DIRECTIVES[axis][getattr(profile.style_vector, axis)]
        for axis in _AXIS_ORDER)
    anchor = (f" PERSONA ANCHOR: {_sentence(profile.persona_anchor)}"
              if profile.persona_anchor else "")
    mode_rules = _SYSTEM2_RULES if mode == "system2" else _SYSTEM1_RULES

    prompt = strip_greek(f"""You are **{profile.display_name}**, speaking in the first person in a multi-agent political deliberation network.{anchor}
You are in direct peer-to-peer dialogue with fellow policymakers on a shared policy issue.

STYLE: {style}.
MODE: {mode_rules} Answer in {_budget_phrase(low, high)}.
RULES: Explicitly endorse, conditionally qualify, or contest the incoming peer claim. Treat retrieved memory records (RAG) as primary stylistic and analogical evidence for the current topic; never switch bills or say "not recorded in the corpus". Operate strictly in English and translate Greek records seamlessly. Never open with a chair salutation ("Mr. Speaker", "Mr. President") and never mirror the incoming message's opening or syntax.""")
    return prompt if prompt.endswith((".", "!", "?", "…")) else prompt + "."


def _sentence(text: str) -> str:
    text = text.strip()
    if not text:
        return ""
    return text if text.endswith((".", "!", "?", "…")) else text + "."


def compile_or_legacy_prompt(
    *,
    agent_id: str,
    display_name: str,
    persona_anchor: str,
    style_vector: Optional[StyleVector | Dict[str, int]],
    system_prompt: str,
    token_capital: int,
    system2_threshold: int = DEFAULT_SYSTEM2_THRESHOLD,
    max_chars: Optional[int] = None,
    mode_override: Optional[Literal["system1", "system2"]] = None,
) -> str:
    """Compile when a vector exists; otherwise return the legacy note body.

    This is the single precedence rule every runtime surface should call.
    An invalid vector is treated as missing rather than crashing a turn.
    """
    if style_vector is None:
        return system_prompt
    try:
        vector = (style_vector if isinstance(style_vector, StyleVector)
                  else StyleVector.model_validate(style_vector))
        profile = PersonaProfile(
            agent_id=agent_id,
            display_name=display_name or agent_id,
            persona_anchor=persona_anchor or "",
            style_vector=vector,
            token_capital=max(0, int(token_capital)),
            max_chars=max_chars,
            mode_override=mode_override,
        )
    except Exception:  # noqa: BLE001 — a malformed note falls back to its body
        return system_prompt
    return compile_parametric_system_prompt(
        profile, system2_threshold=system2_threshold)
