"""One factory for a memory-aware agent turn.

The builder is the shared base layer above :func:`prepare_turn`: it decides
how much token capital the turn has, asks the retrieval gate, and attaches
the resulting evidence block to the turn's user message. Persistent-session
callers keep their system message fixed at run start, so the block travels
with the user message rather than rewriting the persona.

Mode-specific prompt text is still supplied by each caller. Deliberation is
the first migrated surface; chat, experiment and branching keep their
existing assembly until their own migration.
"""

from __future__ import annotations

import hashlib
import threading
from dataclasses import dataclass, replace
from typing import Any, Callable, Dict, Optional, Sequence

from ..rag.prompts import (
    MEMORY_STATUS_RESERVE_CHARS,
    compose_system_prompt,
)
from ..rag.schemas import RetrievalContext
from ..rag.service import remaining_token_capital
from ..rag.settings import REASON_ERROR, RagSettings
from ..rag.trace import trace_for
from ..rag.turn import prepare_turn
from .language import resolve_prompt_language

__all__ = ["AgentTurn", "AgentTurnBuilder", "MODES", "TurnBuilderError"]

MODES = ("deliberate", "observe")


class TurnBuilderError(ValueError):
    """The caller asked for a turn the builder cannot assemble."""


@dataclass(frozen=True)
class AgentTurn:
    """The static system prompt plus the grounded user prompt for one turn."""

    system_prompt: str
    user_prompt: str
    trace: Dict[str, Any]
    context: Optional[RetrievalContext]
    prompt_sha256: str
    memory_enabled: bool
    mode: str


class AgentTurnBuilder:
    """Assemble memory-aware turns; immutable and safe across threads."""

    def __init__(
        self,
        *,
        user_id: str,
        memory_enabled: bool = True,
        settings: Optional[RagSettings] = None,
        consult_fn: Optional[Callable[..., RetrievalContext]] = None,
    ) -> None:
        if not isinstance(user_id, str) or not user_id.strip():
            raise TurnBuilderError("user_id must be a non-empty string")
        if not isinstance(memory_enabled, bool):
            raise TurnBuilderError("memory_enabled must be a bool")
        self._user_id = user_id.strip()
        self._memory_enabled = memory_enabled
        self._consult_fn = consult_fn
        self._retrieval_lock = threading.Lock()
        self._settings_error: Optional[str] = None

        if not memory_enabled:
            # A disabled ablation must not read TALOS_RAG_* at all: a
            # malformed value is irrelevant when no retrieval will run.
            self._settings: Optional[RagSettings] = replace(
                settings or RagSettings(), enabled=False)
        elif settings is not None:
            self._settings = settings
        else:
            try:
                self._settings = RagSettings.from_env()
            except Exception as exc:  # noqa: BLE001 — memory must not fail a run
                self._settings = None
                self._settings_error = str(exc) or type(exc).__name__

    @property
    def memory_enabled(self) -> bool:
        return self._memory_enabled

    def build(
        self,
        *,
        mode: str,
        agent_id: str,
        system_prompt: str,
        mode_prompt: str,
        query: str,
        history: Sequence[Any] = (),
        token_capital: Optional[int] = None,
    ) -> AgentTurn:
        """Return the system prompt, grounded user prompt and retrieval trace."""
        if mode not in MODES:
            raise TurnBuilderError(
                f"mode must be one of {MODES}, got {mode!r}")
        if not isinstance(agent_id, str) or not agent_id.strip():
            raise TurnBuilderError("agent_id must be a non-empty string")
        for name, value in (("system_prompt", system_prompt),
                            ("mode_prompt", mode_prompt),
                            ("query", query)):
            if not isinstance(value, str):
                raise TurnBuilderError(f"{name} must be a string")

        prompt_sha256 = hashlib.sha256(
            system_prompt.encode("utf-8")).hexdigest()
        settings = self._settings
        if settings is None:
            return self._error_turn(
                mode=mode, system_prompt=system_prompt,
                mode_prompt=mode_prompt, query=query,
                token_capital=token_capital, prompt_sha256=prompt_sha256,
                error=f"rag settings failed: {self._settings_error}")

        if token_capital is None:
            token_capital = remaining_token_capital(
                system_prompt=system_prompt, message=mode_prompt,
                history=history, settings=settings,
                reserve_chars=MEMORY_STATUS_RESERVE_CHARS)

        try:
            with self._retrieval_lock:
                memory_turn = prepare_turn(
                    user_id=self._user_id,
                    agent_id=agent_id,
                    system_prompt=system_prompt,
                    query=query,
                    message=mode_prompt,
                    history=history,
                    token_capital=token_capital,
                    allow_tool=False,
                    settings=settings,
                    consult_fn=self._consult_fn,
                    attach_to="user",
                    message_prompt=mode_prompt,
                    citation_guidance=False,
                )
        except Exception as exc:  # noqa: BLE001 — a turn must answer regardless
            return self._error_turn(
                mode=mode, system_prompt=system_prompt,
                mode_prompt=mode_prompt, query=query,
                token_capital=token_capital, prompt_sha256=prompt_sha256,
                error=f"rag settings failed: {exc}", settings=settings)

        return AgentTurn(
            system_prompt=system_prompt,
            user_prompt=memory_turn.message_prompt or mode_prompt,
            trace=memory_turn.trace,
            context=memory_turn.context,
            prompt_sha256=prompt_sha256,
            memory_enabled=self._memory_enabled,
            mode=mode,
        )

    def _error_turn(
        self,
        *,
        mode: str,
        system_prompt: str,
        mode_prompt: str,
        query: str,
        token_capital: Optional[int],
        prompt_sha256: str,
        error: str,
        settings: Optional[RagSettings] = None,
    ) -> AgentTurn:
        """The mode prompt plus an error status block; never raises."""
        settings = settings or RagSettings()
        context = RetrievalContext(
            agent_id="", query=query, used=False,
            reason=REASON_ERROR, memory_count=None, error=error)
        language = resolve_prompt_language(system_prompt)
        return AgentTurn(
            system_prompt=system_prompt,
            user_prompt=compose_system_prompt(
                mode_prompt, context, tool_available=False,
                max_chunk_chars=settings.max_chunk_chars,
                language=language),
            trace=trace_for(
                context, via="automatic", token_capital=token_capital,
                settings=settings),
            context=context,
            prompt_sha256=prompt_sha256,
            memory_enabled=self._memory_enabled,
            mode=mode,
        )
