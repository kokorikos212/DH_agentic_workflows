"""One orchestration point for a memory-aware turn.

Chat, the experiment runner and branching each need the same answer: the
system prompt after memory is folded in, the trace of what retrieval did,
and whether the memory tool should be offered. Doing it once keeps the
three surfaces from drifting apart.

A disabled turn never opens a store and returns the prompt byte-for-byte.
A gate or count failure never fails the turn: it becomes an error trace and
a status block that tells the agent the archive could not be checked.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Literal, Optional, Sequence

from ..agent.language import resolve_prompt_language
from .prompts import (
    MEMORY_STATUS_RESERVE_CHARS,
    compose_system_prompt,
)
from .schemas import RetrievalContext
from .service import consult, remaining_token_capital
from .settings import REASON_DISABLED, REASON_ERROR, RagSettings
from .trace import trace_for
from .vector_store import memory_count_for


@dataclass(frozen=True)
class MemoryTurn:
    """The composed prompt plus the evidence of how it was composed.

    ``message_prompt`` carries the composed memory block when the caller
    attached it to the per-turn user message (persistent sessions). It is
    empty for the default system-prompt attachment.
    """

    prompt: str
    trace: Dict[str, Any]
    tool_available: bool
    context: Optional[RetrievalContext]
    message_prompt: str = ""


def prepare_turn(
    *,
    user_id: str,
    agent_id: str,
    system_prompt: str,
    query: str,
    message: str = "",
    history: Optional[Sequence[Any]] = None,
    topic: str = "",
    token_capital: Optional[int] = None,
    allow_tool: bool = False,
    settings: Optional[RagSettings] = None,
    consult_fn: Optional[Callable[..., RetrievalContext]] = None,
    attach_to: Literal["system", "user"] = "system",
    message_prompt: str = "",
    citation_guidance: bool = True,
) -> MemoryTurn:
    """Compose the prompt and trace for one agent turn.

    ``allow_tool`` says the caller has a chat tool loop that can dispatch
    ``search_persona_memory``; the tool is offered only when the agent is
    known to have records. ``consult_fn`` is injectable for tests and for
    the branching experiment's own gate wrapper.

    ``history`` and ``topic`` are forwarded to the gate so a flow-control
    turn (``continue``, ``συνέχισε``…) searches for the previous
    substantive question rather than embedding the steering word itself.

    ``attach_to`` chooses where the memory block goes. The default appends
    it to the system prompt, byte-for-byte as before. ``"user"`` keeps the
    system prompt intact and appends the block to ``message_prompt``
    instead, for persistent sessions whose system message is fixed at run
    start.
    """
    if attach_to not in ("system", "user"):
        raise ValueError("attach_to must be 'system' or 'user'")

    settings = settings or RagSettings.from_env()
    # The memory block follows the persona prompt's language: a Greek note
    # gets Greek headers and no ASCII chunk ids, an English note keeps the
    # historical block byte-for-byte.
    language = resolve_prompt_language(system_prompt)

    if not settings.enabled:
        context = RetrievalContext(
            agent_id=agent_id, query=query, used=False,
            reason=REASON_DISABLED, memory_count=None)
        return MemoryTurn(
            prompt=system_prompt,
            trace=trace_for(context, via="automatic",
                            token_capital=token_capital, settings=settings),
            tool_available=False,
            context=context,
            message_prompt=message_prompt,
        )

    count: Optional[int] = None
    if allow_tool:
        try:
            count = memory_count_for(user_id, agent_id)
        except Exception:  # noqa: BLE001 — an unchecked count is not zero
            count = None

    capital = token_capital
    if capital is None:
        capital = remaining_token_capital(
            system_prompt=system_prompt, message=message or query,
            history=history, settings=settings,
            reserve_chars=MEMORY_STATUS_RESERVE_CHARS)

    run = consult_fn or consult
    try:
        context = run(user_id=user_id, agent_id=agent_id, query=query,
                      token_capital=capital, settings=settings,
                      history=history, topic=topic)
    except Exception as exc:  # noqa: BLE001 — a turn must answer regardless
        context = RetrievalContext(
            agent_id=agent_id, query=query, used=False,
            reason=REASON_ERROR, memory_count=None,
            error=f"rag retrieval failed: {exc}")

    tool_available = bool(allow_tool and count is not None and count > 0)
    if attach_to == "user":
        prompt = system_prompt
        composed_message = compose_system_prompt(
            message_prompt or message or query, context,
            tool_available=tool_available,
            citation_guidance=citation_guidance,
            max_chunk_chars=settings.max_chunk_chars,
            language=language)
    else:
        prompt = compose_system_prompt(
            system_prompt, context, tool_available=tool_available,
            citation_guidance=citation_guidance,
            max_chunk_chars=settings.max_chunk_chars,
            language=language)
        composed_message = ""
    return MemoryTurn(
        prompt=prompt,
        trace=trace_for(context, via="automatic", token_capital=capital,
                        settings=settings),
        tool_available=tool_available,
        context=context,
        message_prompt=composed_message,
    )
