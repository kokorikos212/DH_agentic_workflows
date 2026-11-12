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
from typing import Any, Callable, Dict, Optional, Sequence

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
    """The composed prompt plus the evidence of how it was composed."""

    prompt: str
    trace: Dict[str, Any]
    tool_available: bool
    context: Optional[RetrievalContext]


def prepare_turn(
    *,
    user_id: str,
    agent_id: str,
    system_prompt: str,
    query: str,
    message: str = "",
    history: Optional[Sequence[Any]] = None,
    token_capital: Optional[int] = None,
    allow_tool: bool = False,
    settings: Optional[RagSettings] = None,
    consult_fn: Optional[Callable[..., RetrievalContext]] = None,
) -> MemoryTurn:
    """Compose the prompt and trace for one agent turn.

    ``allow_tool`` says the caller has a chat tool loop that can dispatch
    ``search_persona_memory``; the tool is offered only when the agent is
    known to have records. ``consult_fn`` is injectable for tests and for
    the branching experiment's own gate wrapper.
    """
    settings = settings or RagSettings.from_env()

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
                      token_capital=capital, settings=settings)
    except Exception as exc:  # noqa: BLE001 — a turn must answer regardless
        context = RetrievalContext(
            agent_id=agent_id, query=query, used=False,
            reason=REASON_ERROR, memory_count=None,
            error=f"rag retrieval failed: {exc}")

    tool_available = bool(allow_tool and count is not None and count > 0)
    prompt = compose_system_prompt(
        system_prompt, context, tool_available=tool_available,
        max_chunk_chars=settings.max_chunk_chars)
    return MemoryTurn(
        prompt=prompt,
        trace=trace_for(context, via="automatic", token_capital=capital,
                        settings=settings),
        tool_available=tool_available,
        context=context,
    )
