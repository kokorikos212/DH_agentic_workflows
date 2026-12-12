"""Private agent-to-agent messaging as a platform tool.

The canvas persona chat has offered ``send_message_to_agent`` since the peer
conversation shipped. The platform agent (``chat_gini``) and every specialist
that reports to it run a different loop — the ``ToolRegistry`` — so they need
the same capability registered here. The roster is resolved from the vault
plus the canonical library on every call, which is what makes a newly created
agent messageable without restarting the server or editing a schema.
"""

from __future__ import annotations

import json
from typing import Any, Dict

from pydantic import BaseModel, Field

from ..base_tool import BaseAgentTool
from ..context import get_agent_context
from ..peer_messages import (
    MAX_PEER_MESSAGE_CHARS,
    PeerMessageError,
    TOOL_NAME,
    send_peer_message,
)

#: The agent loop truncates every tool result at 4,000 characters. A peer
#: reply may be longer; truncate it here, inside valid JSON, rather than let
#: the router cut the serialized object mid-string.
_MAX_RESULT_CHARS = 3600
_MAX_REPLY_CHARS = 3000

#: Who the platform agent is when no request context says otherwise (direct
#: tool calls in tests, scripts, and MCP-adjacent callers).
_DEFAULT_SENDER_ID = "chat_gini"
_DEFAULT_SENDER_LABEL = "Chat-Gini"


class SendMessageToAgentInput(BaseModel):
    agent_id: str = Field(
        ..., min_length=1, max_length=200,
        description="Exact id of the persona agent to message. Use "
                    "experiment_agent_search when the id is not known.")
    message: str = Field(
        ..., min_length=1, max_length=MAX_PEER_MESSAGE_CHARS,
        description="The message to send. It must be self-contained: the "
                    "peer sees only this text and none of your conversation.")


def _json(payload: Dict[str, Any]) -> str:
    """Serialize one bounded result the agent loop can always parse."""
    text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    if len(text) <= _MAX_RESULT_CHARS:
        return text
    # The reply is the only unbounded field; drop its tail and mark it.
    reply = str(payload.get("reply") or "")
    keep = max(0, len(reply) - (len(text) - _MAX_RESULT_CHARS) - 20)
    payload["reply"] = reply[:keep].rstrip() + " …[truncated]"
    payload["truncated"] = True
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


class SendMessageToAgentTool(BaseAgentTool):
    name = TOOL_NAME
    description = (
        "Send a private message to another persona agent in this workspace "
        "and wait for its reply. The peer answers from its own note, model, "
        "temperature and archive; it never sees your conversation, so make "
        "the message self-contained. Use experiment_agent_search to discover "
        "an exact agent id when you do not already know it. Newly created "
        "agents are addressable immediately."
    )
    args_schema = SendMessageToAgentInput

    def run(self, user: str, project: str, agent_id: str,
            message: str) -> str:
        context = get_agent_context()
        sender_id = (str(getattr(context, "agent_id", "") or "").strip()
                     or _DEFAULT_SENDER_ID)
        sender_label = (str(getattr(context, "agent_label", "") or "").strip()
                        or _DEFAULT_SENDER_LABEL)
        try:
            reply = send_peer_message(
                user_id=user, project_id=project,
                sender_id=sender_id, sender_label=sender_label,
                agent_id=agent_id, message=message)
        except PeerMessageError as exc:
            return _json({
                "ok": False,
                "agent_id": exc.agent_id or str(agent_id or ""),
                "error": str(exc),
            })
        except Exception as exc:  # noqa: BLE001 — a tool error is a result
            return _json({
                "ok": False,
                "agent_id": str(agent_id or ""),
                "error": f"{type(exc).__name__}: {exc}",
            })

        text = reply.text
        if len(text) > _MAX_REPLY_CHARS:
            text = text[:_MAX_REPLY_CHARS].rstrip() + " …[truncated]"
        return _json({
            "ok": True,
            "agent_id": reply.agent_id or str(agent_id or ""),
            "label": reply.label,
            "reply": text,
        })
