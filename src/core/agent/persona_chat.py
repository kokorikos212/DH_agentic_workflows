"""Persona chat: talk to an agent defined by an Obsidian workflow note.

The persona is the note body, loaded from the vault on every message, so an
edit in Obsidian is live on the next turn — no cached prompt can drift from
the canvas. The transport is newline-delimited JSON, the same framing the
agent subsystem already streams:

* ``{"type": "start", "run_id", "agent_id", "label", "model", "temperature"}``
* ``{"type": "paused" | "resumed", "run_id": "..."}`` around a held stream
* ``{"type": "delta", "text": "..."}``
* ``{"type": "final", "ok": true, "reply": "...", "agent_id", "model"}``
* ``{"type": "final", "ok": false, "error": "..."}``

Every rejection before the model call is a single ``final`` envelope on the
same stream, so the browser has one parser and one place to show the error.
"""

from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from typing import (
    TYPE_CHECKING, Any, Dict, Iterator, List, Optional, Sequence,
)

if TYPE_CHECKING:  # the SDK is imported lazily inside the resolver
    import openai

logger = logging.getLogger("talos.core.agent.persona_chat")

#: A persona chat is a conversation, not a document drop. Keep the trailing
#: turns so a long session cannot grow the request without bound.
_HISTORY_TURNS = 12
_HISTORY_CHARS = 4000
_USER_MESSAGE_CHARS = 8000

#: A caller may take this many tool-calling rounds. The next request is made
#: without tools, so a model that keeps wanting to consult peers still has to
#: answer with what it already knows.
_MAX_TOOL_ROUNDS = 3

#: The longest a paused stream may hold its worker. Nobody can keep a
#: generation slot forever: after this budget the stream is released and the
#: turn ends with an error rather than a threadpool thread blocked in
#: ``Event.wait`` for the life of the process.
_PAUSE_BUDGET_SECONDS = 300.0

#: Live persona turns, keyed by the ``run_id`` the browser receives in the
#: ``start`` envelope. Bounded so abandoned streams cannot accumulate.
_MAX_LIVE_RUNS = 64
_runs: Dict[str, "StreamGate"] = {}
_runs_lock = threading.Lock()


class StreamGate:
    """Cooperative pause handle for one persona turn.

    A persona turn is a single model stream, not a resumable agent loop, so
    a pause does not checkpoint and re-ask: it holds the *same* stream at
    the next chunk boundary. Continue releases the provider's remaining
    tokens, so the reply is exactly the one the model was already writing.
    """

    def __init__(self) -> None:
        self._resume = threading.Event()
        self._resume.set()
        self._paused = threading.Event()
        self._cancelled = threading.Event()

    def pause(self) -> None:
        self._paused.set()
        self._resume.clear()

    def resume(self) -> None:
        self._paused.clear()
        self._resume.set()

    def cancel(self) -> None:
        """End a held stream. A browser abort cannot reach a generator that
        is blocked in ``Event.wait``, so Stop must cancel the gate too."""
        self._cancelled.set()
        self.resume()

    def is_paused(self) -> bool:
        return self._paused.is_set() and not self._cancelled.is_set()

    def is_cancelled(self) -> bool:
        """True once Stop has reached this gate, even if it is not paused."""
        return self._cancelled.is_set()

    def wait_while_paused(self) -> str:
        """Block until resumed.

        Returns ``"resumed"``, ``"cancelled"`` (the client stopped the turn)
        or ``"expired"`` (nobody continued it within the budget).
        """
        deadline = time.monotonic() + _PAUSE_BUDGET_SECONDS
        while not self._resume.wait(0.2):
            if self._cancelled.is_set():
                return "cancelled"
            if time.monotonic() >= deadline:
                self.resume()
                return "expired"
        return "cancelled" if self._cancelled.is_set() else "resumed"


def register_run(run_id: str) -> StreamGate:
    """Create the pause handle for one turn and publish it under *run_id*."""
    gate = StreamGate()
    with _runs_lock:
        _runs[run_id] = gate
        while len(_runs) > _MAX_LIVE_RUNS:
            oldest = next(iter(_runs))
            _runs.pop(oldest).resume()
    return gate


def release_run(run_id: str) -> None:
    """Forget a finished turn; a late pause then reports ``not-running``."""
    with _runs_lock:
        gate = _runs.pop(run_id, None)
    if gate is not None:
        gate.resume()


def pause_run(run_id: str) -> bool:
    """Ask the named turn to hold at its next chunk boundary."""
    with _runs_lock:
        gate = _runs.get(run_id)
    if gate is None:
        return False
    gate.pause()
    return True


def continue_run(run_id: str) -> bool:
    """Release a paused turn. Unknown ids are a no-op the UI can report."""
    with _runs_lock:
        gate = _runs.get(run_id)
    if gate is None:
        return False
    gate.resume()
    return True


def cancel_run(run_id: str) -> bool:
    """End a held turn (the browser pressed Stop while paused)."""
    with _runs_lock:
        gate = _runs.get(run_id)
    if gate is None:
        return False
    gate.cancel()
    return True


class PersonaUnavailable(Exception):
    """The model cannot be called: no key, or no usable provider config."""


def _envelope(payload: Dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False) + "\n"


def _error(agent_id: str, error: str) -> str:
    return _envelope({
        "type": "final",
        "ok": False,
        "agent_id": agent_id,
        "error": error,
    })


def _agent_message(message_id: str, direction: str, *, from_agent: str,
                   from_label: str, to_agent: str, to_label: str,
                   text: str, error: str = "") -> str:
    """One leg of an inter-agent exchange.

    ``sent`` and ``received`` share a ``message_id`` so a chat cell can
    render them as two halves of one consultation. A ``failed`` leg keeps
    the attempted text but adds the reason the peer never answered.
    """
    payload: Dict[str, Any] = {
        "type": "agent_message",
        "message_id": message_id,
        "direction": direction,
        "from_agent": from_agent,
        "from_label": from_label,
        "to_agent": to_agent,
        "to_label": to_label,
        "text": text,
    }
    if error:
        payload["error"] = error
    return _envelope(payload)


def _tool_result(call_id: str, payload: Dict[str, Any]) -> Dict[str, str]:
    """A tool result is a string; JSON keeps success and failure one shape."""
    return {
        "role": "tool",
        "tool_call_id": call_id,
        "content": json.dumps(payload, ensure_ascii=False),
    }


def _pause_checkpoint(gate: "StreamGate", run_id: str,
                      agent_id: str) -> Iterator[str]:
    """Yield the pause/resume envelopes for one safe checkpoint.

    Returns ``"running"``, ``"cancelled"`` or ``"expired"``; callers stop
    when the outcome is not ``"running"``. An ``expired`` hold also yields
    the final error envelope, so the browser still gets a terminal event.
    """
    if not gate.is_paused():
        return "running"
    yield _envelope({"type": "paused", "run_id": run_id})
    outcome = gate.wait_while_paused()
    if outcome == "cancelled":
        return "cancelled"
    if outcome == "expired":
        yield _error(
            agent_id,
            "The paused reply expired after "
            f"{int(_PAUSE_BUDGET_SECONDS)} seconds of inactivity.")
        return "expired"
    yield _envelope({"type": "resumed", "run_id": run_id})
    return "running"


def build_messages(system_prompt: str, history: Sequence[Any],
                   user_message: str) -> List[Dict[str, str]]:
    """The chat-completions conversation for one persona turn.

    Only ``user`` and ``assistant`` turns are conversation. A ``system`` or
    ``tool`` entry posted by a client would compete with the vault persona,
    so it is dropped rather than forwarded.
    """
    messages: List[Dict[str, str]] = [
        {"role": "system", "content": system_prompt},
    ]
    for item in list(history or [])[-_HISTORY_TURNS:]:
        if not isinstance(item, dict):
            continue
        role = item.get("role")
        content = item.get("content")
        if role in ("user", "assistant") and isinstance(content, str) \
                and content.strip():
            messages.append({"role": role,
                             "content": content[:_HISTORY_CHARS]})
    messages.append({"role": "user",
                     "content": user_message[:_USER_MESSAGE_CHARS]})
    return messages


def _consult_memory(*, user_id: str, project_id: str, agent: Any,
                    message: str, history: Sequence[Any],
                    ) -> tuple[str, Dict[str, Any]]:
    """Run the System-2 gate and return (system_prompt, envelope info).

    ``consult`` never raises by design; this wrapper also absorbs settings
    failures (a malformed ``TALOS_RAG_*`` value) so a retrieval problem can
    never end a chat turn. The original prompt comes back unchanged when the
    gate does not retrieve.
    """
    from ..rag.prompts import augment_system_prompt
    from ..rag.service import consult, remaining_token_capital
    from ..rag.settings import RagSettings

    try:
        settings = RagSettings.from_env()
        context = consult(
            user_id=user_id,
            project_id=project_id,
            agent_id=agent.agent_id,
            query=message,
            token_capital=remaining_token_capital(
                system_prompt=agent.system_prompt, message=message,
                history=history, settings=settings),
            settings=settings,
        )
        system_prompt = augment_system_prompt(
            agent.system_prompt, context,
            max_chunk_chars=settings.max_chunk_chars)
        info = {
            "used": context.used,
            "reason": context.reason,
            "chunk_ids": context.chunk_ids,
            "elapsed_ms": context.elapsed_ms,
            "error": context.error,
        }
        return system_prompt, info
    except Exception as exc:  # noqa: BLE001 — a turn must answer regardless
        logger.warning("[rag] gate failed for %s: %s", agent.agent_id, exc)
        return agent.system_prompt, {
            "used": False, "reason": "error", "chunk_ids": [],
            "elapsed_ms": 0, "error": str(exc),
        }


def resolve_chat_model(requested_model: str, *, user_id: str = "") -> str:
    """Resolve the model id for a persona turn.

    ``"default"`` means the studio's configured model. The provider is
    user-scoped, exactly as it is for the client: a Hugging Face user's
    ``deepseek-chat`` must be mapped to a Hub model id, or the client would
    ask the Hub endpoint for a model it does not serve.
    """
    from src.auth_keys import resolve_llm_provider
    from src.config import config

    provider = (resolve_llm_provider(user_id) or config.llm_provider
                or "deepseek")
    model = (requested_model if requested_model not in ("", "default")
             else (config.llm_model or "deepseek-chat"))
    if provider == "hf" and model == "deepseek-chat":
        model = "Qwen/Qwen2.5-72B-Instruct"
    return model


def resolve_chat_client(
        user_id: str, requested_model: str) -> tuple[openai.OpenAI, str]:
    """Build an OpenAI-compatible client using the studio's saved settings.

    Mirrors the agent loop's provider/key resolution so a key saved in the
    Client Key Enclave works identically in both surfaces.
    """
    from src.auth_keys import resolve_api_key, resolve_llm_provider
    from src.config import config

    provider = (resolve_llm_provider(user_id) or config.llm_provider
                or "deepseek")
    model = resolve_chat_model(requested_model, user_id=user_id)
    key_name = "HF_TOKEN" if provider == "hf" else "DEEPSEEK_KEY"
    active_key = resolve_api_key(user_id, key_name) or config.llm_api_key
    if not active_key:
        raise PersonaUnavailable(
            "No API key configured for this agent. Save a "
            f"{'Hugging Face token' if provider == 'hf' else 'DeepSeek key'} "
            "in the Client Key Enclave (Screen 1) first.")

    import openai
    client = openai.OpenAI(
        api_key=active_key,
        base_url=config.llm_base_url
        or ("https://api-inference.huggingface.co/v1" if provider == "hf"
            else "https://api.deepseek.com"),
    )
    return client, model


def stream_canvas_agent_response(*, user_id: str, project_id: str,
                                 agent_id: str, user_message: str,
                                 history: Optional[Sequence[Any]] = None,
                                 ) -> Iterator[str]:
    """Yield one persona turn as NDJSON envelopes.

    The vault is re-read here, inside the response generator, so the prompt
    that answers this message is the one on disk when the message was sent.
    When the vault holds other agents, the turn also offers a
    ``send_message_to_agent`` tool: the caller can ask a peer for its view,
    the peer answers from its own note with its own model, and both legs are
    streamed as ``agent_message`` envelopes before the caller continues.
    """
    from src.config import resolve_project_dir

    from ..vault.agents import load_agents
    from .peer_messages import (
        MAX_PEER_CALLS,
        PeerMessageError,
        TOOL_NAME,
        build_peer_tool,
        find_peer,
        parse_peer_call,
        peer_reply,
    )

    agent_id = str(agent_id or "").strip()
    message = str(user_message or "").strip()
    if not agent_id:
        yield _error("", "A non-empty 'agent_id' is required.")
        return
    if not message:
        yield _error(agent_id, "A non-empty 'user_message' is required.")
        return

    vault_path = (resolve_project_dir(user_id, project_id)
                  / "Verse" / "02.research_vault")
    if not vault_path.is_dir():
        yield _error(agent_id, f"Vault path '{vault_path}' not found.")
        return

    # One parse answers both questions: who is speaking, and whom may they
    # message. A peer without a persona cannot answer, so it is not offered.
    agents = load_agents(vault_path)
    caller = next((agent for agent in agents
                   if agent.agent_id == agent_id), None)
    if caller is None:
        yield _error(
            agent_id,
            f"Agent '{agent_id}' was not found in the workflow vault.")
        return
    if not caller.system_prompt.strip():
        yield _error(
            agent_id,
            f"Agent '{agent_id}' has no system prompt in its vault note. "
            "Add the persona below the frontmatter and reload the vault.")
        return
    peers = [agent for agent in agents
             if agent.agent_id != caller.agent_id
             and agent.system_prompt.strip()]
    tools = [build_peer_tool(peers)] if peers else None

    try:
        client, model = resolve_chat_client(user_id, caller.model)
    except PersonaUnavailable as exc:
        yield _error(agent_id, str(exc))
        return

    # System 2: retrieve this persona's stored positions before answering.
    # A persona with no memory keeps its prompt byte-for-byte.
    system_prompt, rag_info = _consult_memory(
        user_id=user_id, project_id=project_id, agent=caller,
        message=message, history=history or [])
    if rag_info["used"]:
        logger.info("[rag] agent=%s used=%s reason=%s chunks=%s elapsed_ms=%s",
                    caller.agent_id, rag_info["used"], rag_info["reason"],
                    ",".join(rag_info["chunk_ids"]), rag_info["elapsed_ms"])
    else:
        logger.debug("[rag] agent=%s used=False reason=%s",
                     caller.agent_id, rag_info["reason"])

    messages = build_messages(system_prompt, history or [], message)
    run_id = uuid.uuid4().hex
    gate = register_run(run_id)

    parts: List[str] = []
    peer_calls = 0
    round_index = 0
    try:
        yield _envelope({
            "type": "start",
            "run_id": run_id,
            "agent_id": caller.agent_id,
            "label": caller.label,
            "model": model,
            "temperature": caller.temperature,
            "peers": [
                {"agent_id": peer.agent_id, "label": peer.label}
                for peer in peers
            ],
        })

        while True:
            # The last permitted request is made without tools, so a model
            # that keeps wanting to consult cannot extend the turn forever.
            allow_tools = tools is not None and round_index < _MAX_TOOL_ROUNDS
            round_index += 1

            # Stop is checked before starting another generation. Pause is
            # not: a pause must hold the provider stream that is already
            # running, and that is acknowledged at its next chunk boundary.
            if gate.is_cancelled():
                return

            kwargs: Dict[str, Any] = {
                "model": model,
                "messages": messages,
                "stream": True,
            }
            if caller.temperature is not None:
                kwargs["temperature"] = caller.temperature
            if allow_tools:
                kwargs["tools"] = tools

            round_parts: List[str] = []
            pending: Dict[int, Dict[str, str]] = {}
            stream = None
            try:
                stream = client.chat.completions.create(**kwargs)
                for chunk in stream:
                    # A pause lands here, between two provider chunks. The
                    # browser sees the acknowledgement only once the stream
                    # has actually stopped, so "pause pending" cannot be
                    # mistaken for "paused".
                    outcome = yield from _pause_checkpoint(
                        gate, run_id, caller.agent_id)
                    if outcome in ("cancelled", "expired"):
                        return
                    choices = getattr(chunk, "choices", None) or []
                    if not choices:
                        continue
                    delta = getattr(choices[0], "delta", None)
                    if delta is None:
                        continue
                    text = getattr(delta, "content", None)
                    if text:
                        round_parts.append(text)
                        parts.append(text)
                        yield _envelope({"type": "delta", "text": text})
                    for call in getattr(delta, "tool_calls", None) or []:
                        index = getattr(call, "index", 0)
                        if not isinstance(index, int):
                            index = 0
                        slot = pending.setdefault(
                            index, {"id": "", "name": "", "arguments": ""})
                        call_id = getattr(call, "id", None)
                        if call_id:
                            slot["id"] = str(call_id)
                        function = getattr(call, "function", None)
                        if function is None:
                            continue
                        name = getattr(function, "name", None)
                        if name:
                            slot["name"] = str(name)
                        arguments = getattr(function, "arguments", None)
                        if arguments:
                            slot["arguments"] += str(arguments)
            except Exception as exc:  # noqa: BLE001 — the stream must always end
                logger.warning("[persona] LLM request failed for %s: %s",
                               caller.agent_id, exc)
                yield _error(caller.agent_id, f"LLM request failed: {exc}")
                return
            finally:
                # Closing the SDK stream tells the provider to stop
                # generating when the browser disconnected and this
                # generator was closed.
                if stream is not None:
                    try:
                        stream.close()
                    except Exception:  # noqa: BLE001 — a close error is not the reply
                        logger.debug("[persona] stream close failed",
                                     exc_info=True)

            if gate.is_cancelled():
                return
            if not pending:
                break
            if not allow_tools:
                break

            assistant_entry: Dict[str, Any] = {
                "role": "assistant",
                "content": "".join(round_parts) or None,
                "tool_calls": [],
            }
            for position, index in enumerate(sorted(pending)):
                slot = pending[index]
                assistant_entry["tool_calls"].append({
                    "id": slot["id"] or f"call_{position}",
                    "type": "function",
                    "function": {
                        "name": slot["name"],
                        "arguments": slot["arguments"],
                    },
                })
            messages.append(assistant_entry)

            for entry in assistant_entry["tool_calls"]:
                call_id = entry["id"]

                outcome = yield from _pause_checkpoint(
                    gate, run_id, caller.agent_id)
                if outcome in ("cancelled", "expired"):
                    return
                if gate.is_cancelled():
                    return

                target_id = ""
                text = ""
                error = ""
                try:
                    if entry["function"]["name"] != TOOL_NAME:
                        raise PeerMessageError(
                            f"Unknown tool '{entry['function']['name']}'.")
                    target_id, text = parse_peer_call(
                        entry["function"]["arguments"])
                except PeerMessageError as exc:
                    error = str(exc)
                    target_id = exc.agent_id

                peer = find_peer(peers, target_id) if target_id else None
                if not error:
                    if target_id == caller.agent_id:
                        error = "An agent cannot message itself."
                    elif peer is None:
                        available = ", ".join(
                            item.agent_id for item in peers) or "none"
                        error = (f"Unknown agent '{target_id}'. Available "
                                 f"agents: {available}.")
                    elif peer_calls >= MAX_PEER_CALLS:
                        error = (
                            f"Peer message limit reached ({MAX_PEER_CALLS} "
                            "per turn); answer with what you already have.")

                if error:
                    message_id = uuid.uuid4().hex
                    yield _agent_message(
                        message_id, "failed",
                        from_agent=caller.agent_id,
                        from_label=caller.label,
                        to_agent=target_id,
                        to_label=peer.label if peer is not None
                        else (target_id or "unknown agent"),
                        text=text,
                        error=error,
                    )
                    messages.append(_tool_result(
                        call_id, {"ok": False, "error": error}))
                    continue

                peer_calls += 1
                message_id = uuid.uuid4().hex
                yield _agent_message(
                    message_id, "sent",
                    from_agent=caller.agent_id,
                    from_label=caller.label,
                    to_agent=peer.agent_id,
                    to_label=peer.label,
                    text=text,
                )

                outcome = yield from _pause_checkpoint(
                    gate, run_id, caller.agent_id)
                if outcome in ("cancelled", "expired"):
                    return
                if gate.is_cancelled():
                    return

                try:
                    peer_model = resolve_chat_model(
                        peer.model, user_id=user_id)
                    reply = peer_reply(
                        client, peer=peer, model=peer_model,
                        sender=caller, message=text)
                except Exception as exc:  # noqa: BLE001 — one peer's failure
                    logger.warning("[peer] %s -> %s failed: %s",
                                   caller.agent_id, peer.agent_id, exc)
                    error = f"{peer.label} could not reply: {exc}"
                    yield _agent_message(
                        message_id, "failed",
                        from_agent=caller.agent_id,
                        from_label=caller.label,
                        to_agent=peer.agent_id,
                        to_label=peer.label,
                        text=text,
                        error=error,
                    )
                    messages.append(_tool_result(
                        call_id, {"ok": False, "error": error}))
                    continue

                if gate.is_cancelled():
                    return
                yield _agent_message(
                    message_id, "received",
                    from_agent=peer.agent_id,
                    from_label=peer.label,
                    to_agent=caller.agent_id,
                    to_label=caller.label,
                    text=reply,
                )
                messages.append(_tool_result(call_id, {
                    "ok": True,
                    "agent_id": peer.agent_id,
                    "label": peer.label,
                    "reply": reply,
                }))

        yield _envelope({
            "type": "final",
            "ok": True,
            "agent_id": caller.agent_id,
            "model": model,
            "reply": "".join(parts),
            "rag": rag_info,
        })
    finally:
        # Releasing wakes a stream that is being torn down while paused, and
        # makes a late pause request report ``not-running``.
        release_run(run_id)
