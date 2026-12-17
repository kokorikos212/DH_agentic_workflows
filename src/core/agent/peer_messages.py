"""Agent-to-agent private messages inside a chat turn.

An agent can ask another persona in the same workspace for its view. The
canvas persona chat uses the streaming branch inline; the platform agent
(Chat-Gini and every specialist) calls :func:`send_peer_message` through the
``send_message_to_agent`` registry tool. The exchange is one tool call in the
caller's turn: the peer receives a self-contained message, answers from its
own note with its own model and temperature, and that reply becomes the
caller's tool result. The peer is deliberately not given tools of its own, so
a consultation cannot recurse into an unbounded conversation between agents.

Nothing here writes to the vault or calls a provider without the caller's
client; routing is limited to agents the same project's vault already
exposes, and the agent id — not the display label — is the exact key.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from ..vault.agents import VaultAgent, load_agents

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
    #: Filled by :func:`send_peer_message` so a registry tool can name the
    #: agent that answered without carrying the peer object into its result.
    agent_id: str = ""
    label: str = ""
    #: The peer turn's slow-System-2 trace, when DeepThought ran.
    deep_thought: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PeerIdentity:
    """Who a peer sees as the sender.

    The canvas chat passes the caller's :class:`VaultAgent`; the platform
    agent (``chat_gini`` and its specialists) is not a vault persona, so it
    passes this small identity instead. :func:`peer_reply` only reads the two
    fields, so both shapes work.
    """

    agent_id: str
    label: str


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


def load_visible_agents(user_id: str, project_id: str) -> List[VaultAgent]:
    """Every persona a platform chat can address in one project.

    The project vault is parsed first and the user's canonical library is
    overlaid, so a freshly ingested agent is messageable immediately — before
    it is bound into the project's canvas — and a newly saved vault note is
    visible on the very next turn. Nothing is cached: the roster is the
    workspace as it exists now.

    Raises :class:`PeerMessageError` when the project has no vault; the tool
    layer turns that into an error result instead of a failed turn.
    """
    from ..vault.agents import resolve_persona_folder

    try:
        vault = resolve_persona_folder(user_id, project_id)
    except (OSError, ValueError) as exc:
        raise PeerMessageError(str(exc)) from exc
    if not vault.is_dir():
        raise PeerMessageError(f"Vault path '{vault}' not found.")
    return load_agents(vault, user_id=user_id)


def send_peer_message(*, user_id: str, project_id: str, sender_id: str,
                      sender_label: str, agent_id: str, message: str,
                      history: Optional[Sequence[Any]] = None) -> PeerReply:
    """Ask one workspace peer for a private reply, end to end.

    This is the registry-tool counterpart to the canvas chat's inline peer
    branch: exact-id routing against the vault plus the canonical library,
    the peer's own note/model/temperature and its own archive, and no caller
    transcript. Every failure is a :class:`PeerMessageError` the tool reports
    as a result, so a bad message never ends the caller's turn.
    """
    sender_id = str(sender_id or "").strip() or "talos_agent"
    sender_label = str(sender_label or "").strip() or sender_id
    target_id = str(agent_id or "").strip()
    text = str(message or "").strip()
    if not target_id:
        raise PeerMessageError("A non-empty 'agent_id' is required.")
    if not text:
        raise PeerMessageError(
            "The peer message must be a non-empty string.",
            agent_id=target_id)
    if len(text) > MAX_PEER_MESSAGE_CHARS:
        raise PeerMessageError(
            f"The peer message is too long ({len(text)} characters); "
            f"keep it under {MAX_PEER_MESSAGE_CHARS}.",
            agent_id=target_id)
    if target_id == sender_id:
        raise PeerMessageError(
            "An agent cannot message itself.", agent_id=target_id)

    peers = [
        agent for agent in load_visible_agents(user_id, project_id)
        if agent.agent_id != sender_id and agent.system_prompt.strip()
    ]
    peer = find_peer(peers, target_id)
    if peer is None:
        available = ", ".join(item.agent_id for item in peers[:30]) or "none"
        if len(peers) > 30:
            available += f" (and {len(peers) - 30} more)"
        raise PeerMessageError(
            f"Unknown agent '{target_id}'. Available agents: {available}.",
            agent_id=target_id)

    # The peer answers with its own model. Resolving the client here keeps a
    # platform turn from borrowing the root agent's provider configuration.
    from .persona_chat import resolve_chat_client

    client, model = resolve_chat_client(user_id, peer.model)
    reply = peer_reply(
        client, peer=peer, model=model,
        sender=PeerIdentity(sender_id, sender_label),
        message=text, user_id=user_id, history=history)
    return PeerReply(
        text=reply.text, memory=reply.memory,
        agent_id=peer.agent_id, label=peer.label)


def peer_prompt(sender: Any, message: str) -> str:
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
               sender: Any, message: str, user_id: str = "",
               history: Optional[Sequence[Any]] = None,
               deep_thought: Optional[bool] = None,
               reasoning_depth: Optional[str] = None) -> PeerReply:
    """Ask one peer for its reply, with the peer's own memory in its prompt.

    This deliberately uses a non-streamed call: the caller's UI shows the
    peer's answer as one agent-message card, and the caller cannot continue
    its own reply until the tool result exists. The peer's gate runs against
    the peer's own archive — the caller's memory is never involved.
    """
    from ..rag.turn import prepare_turn
    from .deepthought import (
        DeepThoughtConfig,
        apply_protocol,
        create_completion,
        deepthought_event,
        extract_message_reasoning,
    )
    from .language import resolve_prompt_language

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
    policy = DeepThoughtConfig.from_env(
        enabled=deep_thought, depth=reasoning_depth)
    system_prompt = apply_protocol(
        memory_turn.prompt,
        language=resolve_prompt_language(peer.system_prompt),
        config=policy)

    kwargs: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": peer_prompt(sender, message)},
        ],
        "stream": False,
        **policy.request_kwargs(),
    }
    if peer.temperature is not None:
        kwargs["temperature"] = peer.temperature

    completion = create_completion(client, kwargs)
    choices = getattr(completion, "choices", None) or []
    if not choices:
        raise PeerMessageError(f"Agent '{peer.agent_id}' returned no reply.")
    message_obj = getattr(choices[0], "message", None)
    visible, reasoning = extract_message_reasoning(
        message_obj,
        getattr(message_obj, "content", None)
        if message_obj is not None else None)
    if not visible.strip():
        raise PeerMessageError(
            f"Agent '{peer.agent_id}' returned an empty reply.")
    reply = visible.strip()
    if len(reply) > MAX_PEER_REPLY_CHARS:
        reply = reply[:MAX_PEER_REPLY_CHARS].rstrip() + " …[truncated]"
    telemetry = (deepthought_event(policy, reasoning)
                 if policy.enabled else {})
    return PeerReply(text=reply, memory=[memory_turn.trace],
                     agent_id=peer.agent_id, label=peer.label,
                     deep_thought=telemetry)
