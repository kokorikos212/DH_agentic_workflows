"""Sliding-window session memory for the agentic harness.

Keeps the most recent user/assistant message pairs so the agent remembers
prior requests and tool executions within a session, without the context
growing without bound.
"""

from __future__ import annotations

from typing import Any


class SessionMemory:
    """Bounded conversation history (user/assistant pairs)."""

    def __init__(self, max_turns: int = 10):
        """
        Parameters
        ----------
        max_turns : int
            Maximum number of user-assistant message pairs to retain.
        """
        self.max_turns = max_turns
        self.history: list[dict[str, Any]] = []

    def add_user_message(self, content: str) -> None:
        """Append a user message and trim the window."""
        self.history.append({"role": "user", "content": content})
        self._trim()

    def add_assistant_message(self, content: str) -> None:
        """Append an assistant message and trim the window."""
        self.history.append({"role": "assistant", "content": content})
        self._trim()

    def get_messages(self, system_prompt: str) -> list[dict[str, Any]]:
        """Return the system prompt plus the full sliding context."""
        return [{"role": "system", "content": system_prompt}] + self.history

    def _trim(self) -> None:
        """Keep only the last max_turns * 2 messages (user + assistant)."""
        max_messages = self.max_turns * 2
        if max_messages <= 0:
            # Guard the Python gotcha where list[-0:] returns the WHOLE list.
            self.history.clear()
        elif len(self.history) > max_messages:
            self.history = self.history[-max_messages:]

    def clear(self) -> None:
        """Reset the memory window."""
        self.history.clear()

    def __len__(self) -> int:
        return len(self.history)
