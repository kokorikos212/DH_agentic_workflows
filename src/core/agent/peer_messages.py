"""Agent-to-agent messages inside a persona chat turn.

An agent can ask another ``agent-workflow-node`` in the same vault for its
view. The exchange is one tool call in the caller's turn: the peer receives a
self-contained message, answers from its own note with its own model and
temperature, and that reply becomes the caller's tool result. The peer is
deliberately not given tools of its own, so a consultation cannot recurse
into an unbounded conversation between agents.

Nothing here writes to the vault or calls a provider without the caller's
client; routing is limited to agents the same project's vault already
exposes, and the agent id — not the display label — is the exact key.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

from ..vault.agents import VaultAgent

#: The OpenAI-compatible function name the calling agent sees.
TOOL_NAME = "send_message_to_agent"

#: One chat turn may consult this many peers. A larger number is almost
#: always a model that has lost the thread, and each call costs a model
#: round trip; the caller can still answer with what it already has.
MAX_PEER_CALLS = 3

#: A peer message is a question, not a document dump. Rejecting an overlong
#: call gives the caller a chance to send a tighter one on its next round.
MAX_PEER_MESSAGE_CHARS = 2000

#: Peer replies are tool output, so they must stay bounded even when the
#: remote persona ignores its prompt. A truncation is marked, never silent.
MAX_PEER_REPLY_CHARS = 8000


class PeerMessageError(ValueError):
    """A peer call that cannot be routed or answered.

    ``agent_id`` carries the target parsed before the failure, when there is
    one, so the failed chat card can still name the intended recipient.
    """

    def __init__(self, message: str, *, agent_id: str = "") -> None:
        super().__init__(message)
        self.agent_id = agent_id


@dataclass(frozen=True)
class PeerReply:
    """A peer's answer and the trace of its own memory turn."""

    text: str
    memory: List[Dict[str, Any]]


def build_peer_tool(peers: Sequence[VaultAgent]) -> dict[str, Any]:
    """The function schema offered to the calling agent.

    The roster is repeated in the description and constrained by ``enum``:
    providers that honour the schema cannot invent an agent id, and a model
    reading only the description still knows who is available.
    """
    roster = "; ".join(
        f"{peer.agent_id} = {peer.label}" for peer in peers)
    return {
        "type": "function",
        "function": {
            "name": TOOL_NAME,
            "description": (
                "Send a message to another persona agent in this workflow and "
                "wait for its reply. Use it when that agent's expertise or "
                "stated position would materially improve your answer. The "
                "peer sees only the message you send, so make it "
                "self-contained. Available agents: " + roster
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "agent_id": {
                        "type": "string",
                        "enum": [peer.agent_id for peer in peers],
                        "description": "Exact id of the agent to message.",
                    },
                    "message": {
                        "type": "string",
                        "minLength": 1,
                        "description": (
                            "The message to send. Include the question and "
                            "the context the other agent needs to reply."),
                    },
                },
                "required": ["agent_id", "message"],
                "additionalProperties": False,
            },
        },
    }


def parse_peer_call(arguments: str) -> tuple[str, str]:
    """Validate one ``send_message_to_agent`` argument string.

    Returns ``(agent_id, message)``. Every failure is a
    :class:`PeerMessageError` that becomes an error tool result, so a
    malformed call never escapes the turn as an exception.
    """
    raw = arguments or ""
    try:
        payload = json.loads(raw)
    except (TypeError, json.JSONDecodeError) as exc:
        raise PeerMessageError(
            f"The {TOOL_NAME} arguments were not valid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise PeerMessageError(
            f"The {TOOL_NAME} arguments must be a JSON object.")

    agent_id = payload.get("agent_id")
    if not isinstance(agent_id, str) or not agent_id.strip():
        raise PeerMessageError("A non-empty 'agent_id' is required.")
    agent_id = agent_id.strip()

    message = payload.get("message")
    if not isinstance(message, str) or not message.strip():
        raise PeerMessageError(
            "The peer message must be a non-empty string.",
            agent_id=agent_id)
    message = message.strip()
    if len(message) > MAX_PEER_MESSAGE_CHARS:
        raise PeerMessageError(
            f"The peer message is too long ({len(message)} characters); "
            f"keep it under {MAX_PEER_MESSAGE_CHARS}.",
            agent_id=agent_id)
    return agent_id, message


def find_peer(peers: Sequence[VaultAgent],
              agent_id: str) -> Optional[VaultAgent]:
    """Resolve an exact agent id; labels are never routing keys."""
    return next((peer for peer in peers if peer.agent_id == agent_id), None)


def peer_prompt(sender: VaultAgent, message: str) -> str:
    """The single user turn the peer receives.

    The peer gets no conversation history: a message from a colleague is a
    fresh request, and carrying the caller's transcript would let one
    persona's private context leak into another's answer.
    """
    return (
        f"Message from {sender.label} ({sender.agent_id}), another agent in "
        "your workflow:\n\n"
        f"{message}\n\n"
        "Reply to the sending agent directly. Only that agent will read your "
        "reply; be concise and specific."
    )


def _peer_query(message: str, history: Optional[Sequence[Any]]) -> str:
    """What the peer's gate searches: the message plus its recent context.

    Two trailing turns are enough to disambiguate a follow-up ("and on
    taxation?") without letting the caller's transcript dominate the query.
    """
    parts = [message]
    for item in list(history or [])[-2:]:
        content = (item.get("content") if isinstance(item, dict)
                   else getattr(item, "content", ""))
        if isinstance(content, str) and content.strip():
            parts.append(content.strip())
    return "\n".join(parts)


def peer_reply(client: Any, *, peer: VaultAgent, model: str,
               sender: VaultAgent, message: str, user_id: str = "",
               history: Optional[Sequence[Any]] = None) -> PeerReply:
    """Ask one peer for its reply, with the peer's own memory in its prompt.

    This deliberately uses a non-streamed call: the caller's UI shows the
    peer's answer as one agent-message card, and the caller cannot continue
    its own reply until the tool result exists. The peer's gate runs against
    the peer's own archive — the caller's memory is never involved.
    """
    from ..rag.turn import prepare_turn

    if not peer.system_prompt.strip():
        raise PeerMessageError(
            f"Agent '{peer.agent_id}' has no persona to answer with.")

    memory_turn = prepare_turn(
        user_id=user_id,
        agent_id=peer.agent_id,
        system_prompt=peer.system_prompt,
        query=_peer_query(message, history),
        message=message,
        history=history,
        allow_tool=False,
    )

    kwargs: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": memory_turn.prompt},
            {"role": "user", "content": peer_prompt(sender, message)},
        ],
        "stream": False,
    }
    if peer.temperature is not None:
        kwargs["temperature"] = peer.temperature

    completion = client.chat.completions.create(**kwargs)
    choices = getattr(completion, "choices", None) or []
    if not choices:
        raise PeerMessageError(f"Agent '{peer.agent_id}' returned no reply.")
    raw = getattr(getattr(choices[0], "message", None), "content", None)
    if not isinstance(raw, str) or not raw.strip():
        raise PeerMessageError(
            f"Agent '{peer.agent_id}' returned an empty reply.")
    reply = raw.strip()
    if len(reply) > MAX_PEER_REPLY_CHARS:
        reply = reply[:MAX_PEER_REPLY_CHARS].rstrip() + " …[truncated]"
    return PeerReply(text=reply, memory=[memory_turn.trace])
