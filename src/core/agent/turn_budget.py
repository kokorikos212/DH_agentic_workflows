"""One output budget for a turn, enforced at the provider and in the prompt.

A Chat Completions call stops at ``max_tokens`` without telling the model.
Asking the model to "be concise" is therefore only a nudge: it cannot count
tokens, and a persona style can override a length request. This module derives
a single budget from the experiment's character ceiling, renders a structural
contract for the prompt (position, support, conclusion), and classifies a
reply that the provider or the ceiling cut. Callers repair the reply before it
becomes a turn.

The budget is deliberately separate from the RAG ``token_capital`` (the
retrieval allowance) and from the cognitive gate's budget. It is the visible
reply allowance for one turn.
"""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass
from typing import Optional, Tuple

#: English prose is about four characters per token. Retrieved record ids and
#: punctuation tokenize less efficiently, so use a conservative ratio and a
#: small headroom: the provider may finish the closing sentence while the
#: caller still enforces the character ceiling.
CHARS_PER_TOKEN = 3.5
TOKEN_HEADROOM = 1.15
MIN_OUTPUT_TOKENS = 32
#: Share of the word budget reserved for the closing sentence.
CONCLUSION_SHARE = 0.22

_TERMINAL = (".", "!", "?", "…")
_TRAILING_CITATIONS = re.compile(r"(?:\s*\[[^\[\]]*\])+\s*$")
_SENTENCE_END = re.compile(r"[.!?…](?:[\"')\]]*)")


def derive_max_tokens(max_chars: int) -> int:
    """The provider cap that corresponds to *max_chars* with small headroom."""
    chars = int(max_chars)
    if chars < 1:
        raise ValueError("max_chars must be positive")
    return max(
        MIN_OUTPUT_TOKENS,
        int(math.ceil(chars * TOKEN_HEADROOM / CHARS_PER_TOKEN)))


def _word_budget(max_tokens: int, max_chars: int) -> int:
    """The smallest of the token-derived and character-derived word ceilings."""
    by_tokens = max(1, int(max_tokens * 0.72))
    by_chars = max(1, int(max_chars) // 6)
    return max(1, min(by_tokens, by_chars))


def _sentence_budget(words: int) -> int:
    """A structure the model can follow instead of counting tokens."""
    if words <= 24:
        return 1
    if words <= 50:
        return 2
    if words <= 140:
        return 3
    return 4


def ends_in_complete_sentence(text: str) -> bool:
    """True when a reply ends with terminal punctuation, ignoring citations."""
    tail = str(text or "").rstrip()
    tail = _TRAILING_CITATIONS.sub("", tail).rstrip()
    while tail and tail[-1] in "\"')]}”’":
        tail = tail[:-1].rstrip()
    return bool(tail) and tail.endswith(_TERMINAL)


@dataclass(frozen=True)
class TurnBudget:
    """The reply allowance for one turn, in both provider and human units."""

    max_tokens: int
    max_chars: int
    max_words: int
    sentences: int
    reserve_words: int

    @classmethod
    def for_chars(
        cls, max_chars: int, *, max_tokens: Optional[int] = None,
    ) -> "TurnBudget":
        """Build a budget from the visible ceiling, or an explicit token cap.

        An explicit ``max_tokens`` is the run's decision and is used as given.
        A derived cap only gives the provider enough room to finish the
        character-limited sentence.
        """
        chars = int(max_chars)
        if chars < 1:
            raise ValueError("max_chars must be positive")
        tokens = (derive_max_tokens(chars)
                  if max_tokens is None else int(max_tokens))
        if tokens < 1:
            raise ValueError("max_tokens must be positive")
        words = _word_budget(tokens, chars)
        sentences = _sentence_budget(words)
        reserve = (words if sentences == 1
                   else max(4, int(round(words * CONCLUSION_SHARE))))
        return cls(
            max_tokens=tokens,
            max_chars=chars,
            max_words=words,
            sentences=sentences,
            reserve_words=reserve,
        )

    def contract(self) -> str:
        """The turn-local prompt contract; append it after the persona block."""
        lines = [
            "OUTPUT CONTRACT — THIS TURN ONLY",
            f"Hard limit: {self.max_tokens} tokens "
            f"(about {self.max_words} words / {self.max_chars} characters).",
        ]
        if self.sentences == 1:
            lines.append(
                "Write one complete sentence stating your position. "
                "Do not add a second sentence.")
        else:
            support = self.sentences - 2
            if support == 0:
                structure = "1) your position; 2) your conclusion."
            elif support == 1:
                structure = (
                    "1) your position; 2) one supporting point; "
                    f"{self.sentences}) your conclusion.")
            else:
                structure = (
                    "1) your position; "
                    f"2-{self.sentences - 1}) {support} supporting points; "
                    f"{self.sentences}) your conclusion.")
            lines.extend([
                f"Write exactly {self.sentences} complete sentences: "
                + structure,
                "Keep the final sentence (your conclusion) to about "
                f"{self.reserve_words} words.",
                "If the budget gets tight, drop support, never the conclusion.",
                "Never end mid-sentence.",
            ])
        lines.extend([
            "If this contract conflicts with your style, the contract wins.",
            "Do not mention this contract.",
        ])
        return "\n".join(lines)

    @property
    def contract_sha256(self) -> str:
        return hashlib.sha256(
            self.contract().encode("utf-8")).hexdigest()

    def repair_reasons(
        self, text: str, finish_reason: str = "",
    ) -> Tuple[str, ...]:
        """The reasons this reply cannot be committed as a complete turn."""
        reasons = []
        if str(finish_reason or "").casefold() == "length":
            reasons.append("length")
        value = str(text or "")
        if len(value) > self.max_chars:
            reasons.append("over_chars")
        elif (len(value) >= int(self.max_chars * 0.8)
              and not ends_in_complete_sentence(value)):
            # Stopped just under the ceiling without a terminal sentence:
            # the model ran out of room rather than finishing its thought.
            reasons.append("unterminated")
        return tuple(reasons)

    def repair_prompt(self, previous: str, *, context: str = "") -> str:
        """A rewrite request that preserves the voice and adds a conclusion."""
        sentence_rule = (
            "one complete sentence stating your position"
            if self.sentences == 1 else
            f"{self.sentences} complete sentences ending with your conclusion")
        previous_text = str(previous or "").strip()
        if len(previous_text) > self.max_chars * 2:
            previous_text = previous_text[: self.max_chars * 2].rstrip() + " …"
        context_text = str(context or "").strip()
        if len(context_text) > self.max_chars * 2:
            context_text = context_text[: self.max_chars * 2].rstrip() + " …"
        context_block = (
            f"The turn you were answering:\n{context_text}\n\n"
            if context_text else "")
        return (
            "Your previous reply was cut off before it could finish.\n"
            f"{context_block}"
            "Previous reply:\n"
            f"{previous_text}\n\n"
            "Rewrite it completely in your own voice, within this turn's "
            f"output contract: at most {self.max_tokens} tokens, about "
            f"{self.max_words} words and {self.max_chars} characters. "
            f"Use {sentence_rule}. Keep the argument; do not repeat the "
            "previous text verbatim. Return only the rewritten reply, with "
            "no explanation."
        )

    def bound(self, text: str) -> str:
        """Last-resort visible bound, preferring a sentence boundary.

        A word-boundary cut is what produced the half-sentence this turn
        budget is meant to prevent. If no complete sentence fits, append an
        ellipsis so the transcript shows that the text is incomplete rather
        than presenting a clean cut as a finished thought.
        """
        raw = " ".join(str(text or "").split())
        if len(raw) <= self.max_chars:
            if ends_in_complete_sentence(raw):
                return raw
            return self._ellipsis(raw)
        window = raw[: self.max_chars]
        sentence_ends = [match.end() for match in _SENTENCE_END.finditer(window)]
        if sentence_ends:
            cut = window[: sentence_ends[-1]].rstrip()
            if cut:
                return cut
        limit = max(1, self.max_chars - 2)
        cut = raw[:limit].rsplit(" ", 1)[0].rstrip(" ,.;:")
        if not cut:
            cut = raw[:limit].rstrip()
        return self._ellipsis(cut)

    def _ellipsis(self, text: str) -> str:
        """Append the incomplete marker without crossing the character cap."""
        marker = " …"
        limit = max(1, self.max_chars - len(marker))
        raw = str(text or "").rstrip()
        if len(raw) > limit:
            raw = raw[:limit].rstrip()
        return f"{raw}{marker}".strip()


__all__ = [
    "CHARS_PER_TOKEN",
    "CONCLUSION_SHARE",
    "MIN_OUTPUT_TOKENS",
    "TOKEN_HEADROOM",
    "TurnBudget",
    "derive_max_tokens",
    "ends_in_complete_sentence",
]
