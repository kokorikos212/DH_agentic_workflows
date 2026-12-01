"""Parse a network receiver's reaction as an argumentation assertion.

A receiver used to return free prose. The Apopsis payload then had to invent
a relation for it, so every position entered the argument graph as a support
and the s-mDiCE scores could not distinguish agreement from refutation. This
module asks for and reads the assertion instead:

* ``claim``      the public reaction, in the persona's voice;
* ``relation``   how the claim stands to the incoming claim (IBIS/AIF);
* ``aspect``     why an attack attacks (``incorrect``/``irrelevant``/
                 ``insufficient``), required only for an attack;
* ``evidence_ids`` verified record ids the claim relies on.

Plain prose is still accepted as a claim: it is marked ``structured=False``
and defaults to a neutral ``ibis:respondsTo``, never silently treated as
support. A JSON object that is present but unusable raises
:class:`PromptParseError` so the caller can ask for one format correction.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Sequence, Tuple

from ..agent.turn_budget import TurnBudget
from ..deliberation.assertion import (
    ASSERTION_SCHEMA,
    ATTACK_RELATIONS,
    relation_stance,
)
from ..deliberation.prompts import (
    NoJsonObjectFound,
    PromptParseError,
    extract_json_object,
    normalize_aspect,
    normalize_evidence,
    normalize_relation,
)

__all__ = [
    "ASSERTION_ENVELOPE_TOKENS",
    "ASSERTION_RETURN_SUFFIX",
    "ASSERTION_SCHEMA",
    "DEFAULT_RELATION",
    "ParsedReactionAssertion",
    "build_assertion_correction_prompt",
    "build_assertion_repair_prompt",
    "build_reaction_prompt",
    "parse_reaction_assertion",
    "plain_text_assertion",
]

DEFAULT_RELATION = "ibis:respondsTo"

#: Extra provider tokens reserved for the JSON envelope around the claim. The
#: character ceiling still bounds the claim itself; this only keeps the model
#: from being cut before it closes the object.
ASSERTION_ENVELOPE_TOKENS = 64

_RELATION_CHOICES = (
    "aif:supports", "ibis:endorses", "schema:isBasedOn",
    "ibis:rebuts", "aif:conflicts", "ibis:reframes", "ibis:respondsTo")

#: The last instruction the model reads, after the persona and the prose
#: output contract. The contract is deliberately prose-shaped; without this
#: reminder a persona model reliably answers in prose and never enters the
#: argument graph. It is appended to the first turn prompt only; the
#: correction and repair prompts already require the JSON object.
ASSERTION_RETURN_SUFFIX = (
    "\n\nIMPORTANT: Your entire response must be one JSON object with keys "
    "\"claim\", \"relation\", \"aspect\" and \"evidence_ids\". The \"claim\" "
    "value is the only prose. Do not return a prose paragraph outside the "
    "JSON object."
)

_SCHEMA_BLOCK = (
    "Return exactly one JSON object and no prose outside it.\n\n"
    "First decide your stance toward the incoming claim:\n"
    "- support: your claim agrees with it or argues the same conclusion.\n"
    "- conflict: your claim concludes it is wrong.\n"
    "- reframe: your claim changes the terms or frame without simply "
    "agreeing or disagreeing.\n"
    "- neutral: you answer without a verdict.\n\n"
    "Then choose the relation that matches that stance:\n"
    "- support -> aif:supports or ibis:endorses\n"
    "- conflict -> ibis:rebuts or aif:conflicts; give the aspect: "
    "incorrect (factually wrong), irrelevant (misses the question) or "
    "insufficient (not enough evidence)\n"
    "- reframe -> ibis:reframes\n"
    "- neutral -> ibis:respondsTo\n"
    "Do not default to conflict. If your claim agrees with the incoming "
    "claim, use aif:supports or ibis:endorses.\n\n"
    "Examples:\n"
    '{"claim": "...", "relation": "aif:supports", "evidence_ids": []}\n'
    '{"claim": "...", "relation": "ibis:rebuts", '
    '"aspect": "insufficient", "evidence_ids": []}\n\n'
    "- claim: your public reaction in your own voice; it becomes your "
    "position in the network.\n"
    "- evidence_ids: only record ids shown in your memory block that the "
    "claim actually relies on; omit the key or use [] when none are shown; "
    "never invent an id.\n"
)


@dataclass(frozen=True)
class ParsedReactionAssertion:
    """A receiver reaction normalized onto the argumentation vocabulary."""

    claim: str
    relation: str
    aspect: Optional[str]
    stance: str
    evidence_ids: Tuple[str, ...]
    rejected_evidence_ids: Tuple[str, ...]
    structured: bool
    warnings: Tuple[str, ...]

    @property
    def fallback(self) -> bool:
        """True when the provider answered with prose, not an assertion."""
        return not self.structured

    @property
    def attack(self) -> bool:
        return self.relation in ATTACK_RELATIONS

    def summary(self) -> dict:
        """The compact marker stored beside the public message."""
        return {
            "schema": ASSERTION_SCHEMA,
            "structured": self.structured,
            "fallback": self.fallback,
            "warnings": list(self.warnings),
        }


def plain_text_assertion(text: str) -> ParsedReactionAssertion:
    claim = " ".join(str(text or "").split())
    if not claim:
        raise PromptParseError("reaction is empty")
    return ParsedReactionAssertion(
        claim=claim,
        relation=DEFAULT_RELATION,
        aspect=None,
        stance=relation_stance(DEFAULT_RELATION),
        evidence_ids=(),
        rejected_evidence_ids=(),
        structured=False,
        warnings=(
            "reaction is not a JSON assertion; the relation defaulted to "
            f"{DEFAULT_RELATION}",),
    )


def parse_reaction_assertion(
    raw: str,
    *,
    allowed_evidence_ids: Sequence[str] = (),
) -> ParsedReactionAssertion:
    """Normalize one provider reply into a :class:`ParsedReactionAssertion`.

    Prose with no JSON object is a valid unstructured claim. A JSON object
    that exists but lacks a claim raises :class:`PromptParseError`.
    """
    try:
        payload = extract_json_object(raw)
    except NoJsonObjectFound:
        return plain_text_assertion(raw)

    claim_value: Any = payload.get("claim")
    if not isinstance(claim_value, str) or not claim_value.strip():
        claim_value = payload.get("reply")
    if not isinstance(claim_value, str) or not claim_value.strip():
        raise PromptParseError("assertion is missing a non-empty string claim")
    claim = " ".join(claim_value.split())

    relation, relation_warnings = normalize_relation(payload.get("relation"))
    stance = relation_stance(relation)
    aspect, aspect_warnings = normalize_aspect(payload.get("aspect"), stance)
    evidence_ids, rejected_evidence_ids, evidence_warnings = (
        normalize_evidence(payload.get("evidence_ids"), allowed_evidence_ids))

    return ParsedReactionAssertion(
        claim=claim,
        relation=relation,
        aspect=aspect,
        stance=stance,
        evidence_ids=evidence_ids,
        rejected_evidence_ids=rejected_evidence_ids,
        structured=True,
        warnings=(
            relation_warnings + aspect_warnings + evidence_warnings),
    )


def build_reaction_prompt(
    *,
    agent_label: str,
    sender_label: str,
    round_number: int,
    move: str,
    target_concept: str,
    incoming: str,
    max_chars: int,
) -> str:
    """The receiver prompt: deliberative move plus the assertion schema."""
    claim = str(incoming or "").strip()
    if len(claim) > 4000:
        claim = claim[:4000].rstrip() + "…"
    return (
        f"You are {agent_label}. In round {round_number} of a network "
        f"diffusion experiment, {sender_label} puts this claim to you:\n\n"
        f"> {claim}\n\n"
        f"Respond in your own voice as {agent_label}. Evaluate, critique, "
        "endorse, or reframe the claim from your persona's perspective and "
        "from the beliefs you retrieved. Do not repeat the incoming text, "
        "and do not echo its opening syntax: begin from your own argument, "
        "condition, or objection. Treat retrieved records about older "
        "debates as analogies for this claim, not as a reason to change "
        "the subject. Your response becomes your position in the network.\n\n"
        "## This round's deliberative move\n\n"
        f"- Move: {move}\n"
        f"- Target concept: {target_concept}\n\n"
        "## Assertion schema\n\n"
        f"{_SCHEMA_BLOCK}\n"
        f"Keep the claim at or under {max_chars} characters. The OUTPUT "
        "CONTRACT appended to this message applies to the claim text, not "
        "to the JSON envelope.\n"
    )


def build_assertion_correction_prompt(previous: str) -> str:
    """Ask once for a usable assertion after a malformed JSON object."""
    previous_text = str(previous or "").strip()
    if len(previous_text) > 3000:
        previous_text = previous_text[:3000].rstrip() + " …"
    return (
        "Your previous response could not be parsed as the required "
        "assertion object.\n\n"
        "Previous response:\n"
        f"{previous_text}\n\n"
        "Return exactly one JSON object and no prose outside it. It must "
        "carry \"claim\", \"relation\", \"aspect\" and \"evidence_ids\". "
        "Use one relation from: " + ", ".join(_RELATION_CHOICES) + ". "
        "For an attack relation give the aspect (incorrect, irrelevant or "
        "insufficient); omit it otherwise. Put in \"evidence_ids\" only "
        "record ids shown in your memory block, or []. Keep the claim in "
        "your voice and do not mention these instructions or the JSON "
        "envelope in it.\n"
    )


def build_assertion_repair_prompt(
    previous: str,
    *,
    budget: TurnBudget,
    context: str = "",
) -> str:
    """Ask for the same assertion again when the claim was cut or too long."""
    sentence_rule = (
        "one complete sentence stating your position"
        if budget.sentences == 1 else
        f"{budget.sentences} complete sentences ending with your conclusion")
    previous_text = str(previous or "").strip()
    if len(previous_text) > budget.max_chars * 2:
        previous_text = previous_text[: budget.max_chars * 2].rstrip() + " …"
    context_text = str(context or "").strip()
    if len(context_text) > budget.max_chars * 2:
        context_text = context_text[: budget.max_chars * 2].rstrip() + " …"
    context_block = (
        f"The turn you were answering:\n{context_text}\n\n"
        if context_text else "")
    return (
        "Your previous assertion was cut off or exceeded this turn's budget.\n"
        f"{context_block}"
        "Previous response:\n"
        f"{previous_text}\n\n"
        "Return exactly one JSON object that keeps the same relation, aspect "
        "and evidence_ids as the previous response (when they were given) and "
        "rewrites the claim completely in your own voice. Keep the argument; "
        "do not repeat the previous text verbatim. The claim must be at most "
        f"{budget.max_chars} characters and about {budget.max_words} words: "
        f"use {sentence_rule}. Return no prose outside the JSON.\n"
    )
