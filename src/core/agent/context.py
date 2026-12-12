"""Per-request ambient context for the studio agent.

The corpus on screen and the graph on the canvas belong to the *request*, not
to any one tool call. They travel here rather than through tool arguments for
a security reason: the corpus is untrusted, user-authored text that already
flows into the same context window, so a prompt injection inside a transcript
must not be able to point ``read_current_corpus`` (or the graph tool) at some
other source by calling it with different arguments.

Why a ContextVar is safe here
-----------------------------
``api_agent`` is a synchronous ``def`` endpoint, so FastAPI runs it in a
worker thread; anyio copies the calling context at that boundary and runs the
endpoint inside the copy. A value set in the endpoint body is therefore
visible to every synchronous callee — ``TOOL_REGISTRY.dispatch`` included —
and confined to that one request: a concurrent request gets its own copy, and
the copy is discarded when the call returns.
"""

from __future__ import annotations

import contextvars
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class AgentRequestContext:
    """What the user is looking at, as posted with the message.

    Frozen so a tool can never mutate the view mid-request, and so the
    ``corpus_source`` / ``ttl_source`` strings stay in lockstep with their
    payloads (each is set exactly once, by the router).
    """

    corpus: str = ""
    ttl: str = ""
    corpus_source: str = ""
    ttl_source: str = ""
    #: Which chat agent asked this turn. Private messaging uses it as the
    #: sender identity, so a peer reads "Message from Chat-Gini" rather than
    #: a generic label. Empty outside an agent request.
    agent_id: str = ""
    agent_label: str = ""


_AGENT_CONTEXT: contextvars.ContextVar[Optional[AgentRequestContext]] = \
    contextvars.ContextVar("talos_agent_context", default=None)


def set_agent_context(corpus: str = "", ttl: str = "",
                      corpus_source: str = "", ttl_source: str = "",
                      agent_id: str = "", agent_label: str = "") \
        -> contextvars.Token:
    """Install the current request's context. Returns the reset token."""
    return _AGENT_CONTEXT.set(AgentRequestContext(
        corpus=corpus, ttl=ttl,
        corpus_source=corpus_source, ttl_source=ttl_source,
        agent_id=agent_id, agent_label=agent_label))


def reset_agent_context(token: contextvars.Token) -> None:
    """Undo a :func:`set_agent_context` (used by tests and direct callers)."""
    _AGENT_CONTEXT.reset(token)


def get_agent_context() -> Optional[AgentRequestContext]:
    """The current request's context, or ``None`` outside a request."""
    return _AGENT_CONTEXT.get()
