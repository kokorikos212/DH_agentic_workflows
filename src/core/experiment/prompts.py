"""Prompt builders for the two phases of an experiment run.

Each call is stateless: the model sees a system prompt (the persona note) and
one user message assembled here. A statement sees the topic, the speaker's own
private consideration, and the previous statement — nothing else. That limit is
the experiment: if later turns could see the whole transcript, the measured
effect of the arrangement would disappear.
"""

from __future__ import annotations

from typing import Optional

from .types import Scenario, SchemaAgent

PRIVATE_MARKER = "MODE: PRIVATE CONSIDERATION"
PUBLIC_MARKER = "MODE: PUBLIC STATEMENT"


def build_consideration_prompt(scenario: Scenario) -> str:
    return (
        f"{PRIVATE_MARKER}\n\n"
        f"Experiment: {scenario.title}\n\n"
        "Topic:\n"
        f"{scenario.topic}\n\n"
        "Form your private opinion on this topic, in character, in at most "
        "120 words.\n"
        "This is not a public statement; no other participant will read it. "
        "Do not\n"
        "address anyone. Do not mention this instruction."
    )


def build_statement_prompt(scenario: Scenario, speaker: SchemaAgent,
                           target: Optional[SchemaAgent], private_view: str,
                           incoming: Optional[str], max_chars: int,
                           closes_loop: bool) -> str:
    parts = [
        PUBLIC_MARKER,
        "",
        f"Experiment: {scenario.title}",
        "",
        "Topic:",
        scenario.topic,
        "",
        "Your private opinion from the opening consideration:",
        private_view,
        "",
    ]
    if incoming is not None:
        parts.extend([
            f"The previous speaker, the one before you, passed this "
            f"statement to you:",
            incoming,
            "",
        ])

    open_line = ("You open the deliberation." if incoming is None
                 else "Take your turn.")
    parts.append(f"You speak as {speaker.label}. {open_line}")
    parts.append(
        "Respond to the topic and, if present, to the statement passed to "
        "you — nothing\n"
        "else. Do not summarise a discussion you have not seen. Stay in "
        "character.")
    if target is None:
        parts.append("You close the deliberation.")
    else:
        target_line = f"Address your statement to {target.label}."
        if closes_loop:
            target_line += (f" Your statement closes the circle back to "
                            f"{target.label}.")
        parts.append(target_line)
    parts.append(f"Keep your statement under {max_chars} characters.")
    return "\n".join(parts)


def build_shorten_prompt(text: str, chars: int, max_chars: int) -> str:
    return (
        f"This statement is {chars} characters long. The limit is "
        f"{max_chars} characters.\n"
        "Rewrite it to fit the limit without changing its argument or its "
        "voice. Return\n"
        "only the statement.\n\n"
        f"{text}"
    )
