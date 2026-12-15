"""Persona chat: talk to an agent defined by an Obsidian workflow note.

The persona is the note body, loaded from the vault on every message, so an
edit in Obsidian is live on the next turn — no cached prompt can drift from
the canvas. The transport is newline-delimited JSON, the same framing the
agent subsystem already streams:

* ``{"type": "start", "run_id", "agent_id", "label", "model", "temperature"}``
* ``{"type": "memory_search", "run_id", "agent_id", "trace": {...}}`` —
  once for the automatic retrieval before the first token, then once per
  tool call
* ``{"type": "paused" | "resumed", "run_id": "..."}`` around a held stream
* ``{"type": "delta", "text": "..."}``
* ``{"type": "agent_message", ...}`` for each leg of a peer consultation
* ``{"type": "final", "ok": true, "reply": "...", "rag": {...},
  "memory": [...]}``
* ``{"type": "final", "ok": false, "error": "..."}``

Every rejection before the model call is a single ``final`` envelope on the
same stream, so the browser has one parser and one place to show the error.

Operator personas (``chat_gini`` or ``role: system_operator``) additionally
receive the ``talos-operator`` MCP tools for the turn and a live health
snapshot in the system prompt. They may chain up to 8 tool rounds; every
other persona keeps the standard memory/peer tool set and never spawns the
MCP server.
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

#: A caller may take this many tool-calling rounds (peer messages and
#: archive searches share the rounds). The next request is made without
#: tools, so a model that keeps wanting to consult still has to answer with
#: what it already knows.
_MAX_TOOL_ROUNDS = 4

#: An operator persona may chain more rounds in one turn: inspect a file,
#: edit it, run the focused tests, then read a failure. Ordinary
#: parliamentary personas keep the tighter budget above.
_OPERATOR_MAX_TOOL_ROUNDS = 8

#: Agent ids and roles allowed to open the ``talos-operator`` MCP bridge.
#: This is an authorization boundary — such an agent can edit repository
#: files and run shell commands — so only trusted notes may declare it.
_OPERATOR_AGENT_IDS = frozenset({"chat_gini"})
_OPERATOR_ROLE = "system_operator"

#: Keep one operator tool result from filling the model's context. The tool
#: itself already bounds its output; this is the second, chat-side bound. A
#: truncated result tells the model to read a narrower range or re-run.
_OPERATOR_TOOL_OUTPUT_CHARS = 20_000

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

    def __init__(self, owner: str = "") -> None:
        self.owner = str(owner or "")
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


def register_run(run_id: str, owner: str = "") -> StreamGate:
    """Create the pause handle for one turn and publish it under *run_id*."""
    gate = StreamGate(owner=owner)
    with _runs_lock:
        _runs[run_id] = gate
        while len(_runs) > _MAX_LIVE_RUNS:
            oldest = next(iter(_runs))
            _runs.pop(oldest).resume()
    return gate


def run_owner(run_id: str) -> str:
    """The verified user that started *run_id*, or ``""`` when unknown."""
    with _runs_lock:
        gate = _runs.get(run_id)
    return gate.owner if gate is not None else ""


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


def is_operator_agent(agent: Any) -> bool:
    """True when *agent* may use the ``talos-operator`` MCP bridge.

    ``chat_gini`` is the shipped operator card; ``role: system_operator``
    lets another trusted card opt in explicitly. Every other persona —
    parliamentary or otherwise — keeps the standard memory/peer tool set and
    never spawns the MCP server.
    """
    if str(getattr(agent, "agent_id", "") or "") in _OPERATOR_AGENT_IDS:
        return True
    role = str(getattr(agent, "role", "") or "").strip().casefold()
    return role == _OPERATOR_ROLE


def _agent_message(message_id: str, direction: str, *, from_agent: str,
                   from_label: str, to_agent: str, to_label: str,
                   text: str, error: str = "",
                   memory: Optional[List[Dict[str, Any]]] = None,
                   deep_thought: Optional[Dict[str, Any]] = None) -> str:
    """One leg of an inter-agent exchange.

    ``sent`` and ``received`` share a ``message_id`` so a chat cell can
    render them as two halves of one consultation. A ``failed`` leg keeps
    the attempted text but adds the reason the peer never answered. A
    ``memory`` list carries the peer's own retrieval traces when the peer
    consulted its archive to answer.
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
    if memory is not None:
        payload["memory"] = memory
    if deep_thought:
        payload["deep_thought"] = deep_thought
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


def _has_assistant_turn(history: Sequence[Any]) -> bool:
    """True when this call continues a conversation already answered."""
    for item in history or ():
        if isinstance(item, dict):
            role = item.get("role")
            content = item.get("content")
            if role == "assistant" and isinstance(content, str) \
                    and content.strip():
                return True
    return False


def _prepare_memory(*, user_id: str, agent: Any, message: str,
                    history: Sequence[Any], rag_query: str = "",
                    system_prompt: str = "",
                    ) -> tuple[Any, Any]:
    """Compose the memory-aware prompt and the trace for one turn.

    ``prepare_turn`` already absorbs retrieval failures. This wrapper also
    absorbs a malformed ``TALOS_RAG_*`` value, so no settings problem can
    end a chat turn: the persona answers with its own prompt and an error
    trace that says the archive could not be checked.
    """
    from ..rag.schemas import RetrievalContext
    from ..rag.settings import REASON_ERROR, RagSettings
    from ..rag.trace import trace_for
    from ..rag.turn import MemoryTurn, prepare_turn

    try:
        settings = RagSettings.from_env()
        prompt = system_prompt or agent.system_prompt
        turn = prepare_turn(
            user_id=user_id,
            agent_id=agent.agent_id,
            system_prompt=prompt,
            query=rag_query or message,
            message=message,
            history=history,
            allow_tool=True,
            settings=settings,
        )
        return turn, settings
    except Exception as exc:  # noqa: BLE001 — a turn must answer regardless
        logger.warning("[rag] memory preparation failed for %s: %s",
                       agent.agent_id, exc)
        settings = RagSettings()
        context = RetrievalContext(
            agent_id=agent.agent_id,
            query=message,
            used=False,
            reason=REASON_ERROR,
            memory_count=None,
            error=f"rag settings failed: {exc}",
        )
        return MemoryTurn(
            prompt=system_prompt or agent.system_prompt,
            trace=trace_for(context, via="automatic", settings=settings),
            tool_available=False,
            context=context,
        ), settings


def resolve_chat_model(requested_model: str, *, user_id: str = "") -> str:
    """Resolve the model id for a persona turn.

    ``"default"`` means the studio's configured model. The provider is
    user-scoped, exactly as it is for the client: a Hugging Face user's
    ``deepseek-chat`` must be mapped to a Hub model id, or the client would
    ask the Hub endpoint for a model it does not serve.

    A note written when ``deepseek-chat`` was the studio default follows the
    configured default model once the studio is pointed at a different
    endpoint (the lab's Qwen server, by default).  Explicit non-default
    models — ``deepseek-reasoner`` and self-hosted ids — are sent verbatim.

    Delegates to :func:`src.llm.resolve_llm_target`, the single resolution
    seam shared with the agent loop, SPARQL assistant and experiment CLIs.
    """
    from src.llm import resolve_llm_target

    return resolve_llm_target(user_id, requested_model).model


def resolve_chat_client(
        user_id: str, requested_model: str, *,
        require_tools: bool = False) -> tuple[openai.OpenAI, str]:
    """Build an OpenAI-compatible client using the studio's saved settings.

    Mirrors the agent loop's provider/key resolution so a key saved in the
    Client Key Enclave works identically in both surfaces.  The endpoint and
    model come from the active profile (the lab's Qwen server by default);
    no vendor URL is forced, and any OpenAI-compatible model id is passed
    through unchanged.  ``require_tools`` selects a tool-capable profile when
    the active deployment cannot call tools.
    """
    from src.llm import build_chat_client, resolve_llm_target

    target = resolve_llm_target(
        user_id, requested_model, require_tools=require_tools)
    if not target.configured:
        raise PersonaUnavailable(
            f"No {target.key_label} configured for this agent. Save one in "
            "the Client Key Enclave (Screen 1) first.")
    return build_chat_client(target), target.model


def stream_canvas_agent_response(*, user_id: str, project_id: str,
                                 agent_id: str, user_message: str,
                                 history: Optional[Sequence[Any]] = None,
                                 deep_thought: Optional[bool] = None,
                                 reasoning_depth: Optional[str] = None,
                                 thinking_tier: Optional[str] = None,
                                 max_tokens_override: Optional[int] = None,
                                 temperature_override: Optional[float] = None,
                                 repetition_penalty: Optional[float] = None,
                                 system_prompt_override: str = "",
                                 rag_query: str = "",
                                 session_id: str = "",
                                 title: str = "",
                                 ) -> Iterator[str]:
    """Yield one persona turn as NDJSON envelopes.

    The vault is re-read here, inside the response generator, so the prompt
    that answers this message is the one on disk when the message was sent.
    When the vault holds other agents, the turn also offers a
    ``send_message_to_agent`` tool: the caller can ask a peer for its view,
    the peer answers from its own note with its own model, and both legs are
    streamed as ``agent_message`` envelopes before the caller continues.

    Memory is part of the turn, not an extra: the automatic retrieval trace
    is streamed right after ``start``, and an agent with stored records may
    call the bound ``search_persona_memory`` tool for more. Every search,
    automatic or tool, lands in ``final["memory"]`` in order.
    """
    started = time.monotonic()
    from src.config import resolve_project_dir

    from .deepthought import (
        DeepThoughtConfig,
        ThinkTagFilter,
        apply_protocol,
        combine_reasoning,
        create_completion,
        deepthought_event,
        direct_answer_kwargs,
        estimate_reasoning_tokens,
        force_direct_answer,
    )
    from .language import normalize_greek_loanwords, resolve_prompt_language
    from .persona_prompt_compiler import (
        DELIBERATIVE_TIER,
        PARAMETRIC_REPETITION_PENALTY,
        PARAMETRIC_TEMPERATURE,
        STANDARD_TIER,
        TRIVIAL_TIER,
        classify_thinking_tier,
        compile_or_legacy_prompt,
        estimate_cognitive_budget,
    )
    from ..rag.schemas import RetrievalContext
    from ..rag.service import search_memory
    from ..rag.settings import REASON_ERROR
    from ..rag.trace import trace_for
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
    from .tools.rag_tools import (
        MEMORY_TOOL_NAME,
        MemoryToolError,
        build_bound_memory_tool,
        parse_memory_call,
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

    # The vault parse answers who is speaking and whom they may message.
    # The canonical library is overlaid so a card's prompt is the one on
    # disk, but the *peer roster* is the project's own cast: the
    # library can hold the whole persona catalog (hundreds of cards), and
    # repeating that roster inside the peer tool schema would consume the
    # model's entire context window before the first message.
    project_ids = {
        agent.agent_id for agent in load_agents(vault_path)}
    agents = load_agents(vault_path, user_id=user_id)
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
             and agent.agent_id in project_ids
             and agent.system_prompt.strip()]

    # Slow System 2 is resolved per turn.  The adaptive classifier chooses
    # the smallest tier that can answer this prompt; an explicit tier (or
    # the legacy depth aliases) can force one.  A toggle-off turn is Tier 0.
    deployed = DeepThoughtConfig.from_env(
        enabled=None, depth=reasoning_depth)
    use_deep = deployed.enabled if deep_thought is None else bool(deep_thought)
    if not use_deep:
        tier = dict(TRIVIAL_TIER)
    else:
        tier = classify_thinking_tier(message, is_experiment=False)
        choice = str(thinking_tier or "").strip().lower()
        if choice == "trivial":
            tier = dict(TRIVIAL_TIER)
        elif choice == "standard":
            tier = dict(STANDARD_TIER)
        elif choice == "deliberative":
            tier = dict(DELIBERATIVE_TIER)
        elif not choice:
            depth = str(reasoning_depth or "").strip().lower()
            if depth == "standard":
                tier = dict(STANDARD_TIER)
            elif depth == "exhaustive":
                tier = dict(DELIBERATIVE_TIER)
            # "deep" and auto deliberately keep the classifier's choice.
    policy = DeepThoughtConfig.from_tier(tier)
    override = system_prompt_override.strip()
    parametric_prompt = False
    if override:
        # An explicit override is the caller's contract; never recompile it.
        effective_system_prompt = override
    else:
        static_prompt = caller.system_prompt
        effective_system_prompt = compile_or_legacy_prompt(
            agent_id=caller.agent_id,
            display_name=(caller.display_name or caller.label
                          or caller.agent_id),
            persona_anchor=caller.persona_anchor,
            style_vector=caller.style_vector,
            system_prompt=static_prompt,
            base_prompt=static_prompt,
            token_capital=estimate_cognitive_budget(
                system_prompt=static_prompt, message=message,
                history=history or ()),
            language=resolve_prompt_language(static_prompt),
            deep_thought=False,
        )
        parametric_prompt = caller.style_vector is not None
    prompt_language = resolve_prompt_language(effective_system_prompt)

    # System 2: retrieve this persona's stored positions before answering.
    # The same turn decides whether the archive tool is worth offering.
    memory_turn, settings = _prepare_memory(
        user_id=user_id, agent=caller, message=message,
        history=history or [], rag_query=rag_query,
        system_prompt=effective_system_prompt)
    trace = memory_turn.trace
    if trace["used"]:
        logger.info("[rag] agent=%s used=True reason=%s chunks=%s "
                    "elapsed_ms=%s", caller.agent_id, trace["reason"],
                    ",".join(chunk["chunk_id"] for chunk in trace["chunks"]),
                    trace["elapsed_ms"])
    else:
        logger.debug("[rag] agent=%s used=False reason=%s",
                     caller.agent_id, trace["reason"])

    needs_tools = (bool(peers) or memory_turn.tool_available
                   or is_operator_agent(caller))
    try:
        client, model = resolve_chat_client(
            user_id, caller.model, require_tools=needs_tools)
    except PersonaUnavailable as exc:
        yield _error(agent_id, str(exc))
        return

    tool_schemas: List[Dict[str, Any]] = []
    if peers:
        tool_schemas.append(build_peer_tool(peers))
    if memory_turn.tool_available:
        tool_schemas.append(build_bound_memory_tool())

    run_id = uuid.uuid4().hex
    gate = register_run(run_id, owner=user_id)
    operator_bridge: Optional[Any] = None
    operator_public = False

    # The transcript is opened before the provider call and flushed after
    # the answer, so a failed or interrupted turn still leaves the user's
    # message (and any later replay) in the project's conversations log.
    conversation = None
    try:
        from ..telemetry.conversation_store import ConversationLog

        conversation = ConversationLog(
            user_id=user_id,
            project_id=project_id,
            conversation_id=session_id or run_id,
            kind="chat",
            title=title or f"{caller.label} chat",
            cognitive_mode=policy.cognitive_mode,
            deep_thought_enabled=policy.enabled,
            metadata={"agent_id": caller.agent_id, "model": model},
        )
        conversation.add_turn(role="user", text=message,
                              label=user_id or "user")
    except Exception:  # noqa: BLE001 — logging must never end a chat turn
        logger.debug("could not open the conversations log", exc_info=True)
        conversation = None

    parts: List[str] = []
    reasoning_parts: List[str] = []
    think_filter = ThinkTagFilter()
    thinking_ceiling_hit = False
    usage_prompt: Optional[int] = None
    usage_completion: Optional[int] = None
    usage_total: Optional[int] = None
    peer_calls = 0
    memory_calls = 0
    memory_traces: List[Dict[str, Any]] = [trace]
    round_index = 0
    try:
        system_prompt = memory_turn.prompt
        if is_operator_agent(caller):
            # Open the bridge only after the caller is known to be an
            # operator. A parliamentary persona never reaches this branch,
            # so its tool list and model requests stay exactly as before.
            # In public mode the bridge is jailed to this user's active
            # project sandbox and host command execution is disabled.
            try:
                from .mcp_bridge import SyncMcpOperatorBridge
                from ..access import is_public_mode

                operator_public = is_public_mode()
                if operator_public:
                    from .identity import (
                        validate_project_id,
                        validate_user_id,
                    )

                    clean_user = validate_user_id(user_id)
                    clean_project = validate_project_id(project_id)
                    sandbox_root = resolve_project_dir(
                        clean_user, clean_project).resolve()
                    bridge = SyncMcpOperatorBridge(
                        sandbox_root=sandbox_root, public_mode=True)
                else:
                    bridge = SyncMcpOperatorBridge()
                bridge.open()
            except Exception as exc:  # noqa: BLE001 — report, do not crash
                logger.warning("[operator] bridge unavailable for %s: %s",
                               caller.agent_id, exc)
                yield _error(
                    caller.agent_id,
                    f"Operator tool bridge failed to start: {exc}")
                return
            operator_bridge = bridge
            if operator_public:
                from .mcp_bridge import PUBLIC_OPERATOR_TOOLS
                bridge_tools = [
                    tool for tool in bridge.tools
                    if str((tool.get("function") or {}).get("name") or "")
                    in PUBLIC_OPERATOR_TOOLS
                ]
            else:
                bridge_tools = list(bridge.tools)
            tool_schemas.extend(bridge_tools)
            health = (bridge.health_text or "").strip()
            if health:
                system_prompt = (
                    system_prompt.rstrip()
                    + "\n\n[OPERATOR ENVIRONMENT — live]\n" + health)

        if _has_assistant_turn(history or []):
            # A follow-up must advance the argument, not repeat the previous
            # answer's closing.  This is a per-turn instruction, not part of
            # the stored persona prompt.
            if prompt_language == "el":
                system_prompt = system_prompt.rstrip() + (
                    "\n\n[ΟΔΗΓΙΑ ΣΥΝΕΧΕΙΑΣ: Απάντησε στο νέο σκέλος. Μην "
                    "επαναλάβεις αυτολεξεί προτάσεις, κλεισίματα ή το "
                    "τελευταίο συμπέρασμα της προηγούμενης απάντησής σου.]")
            else:
                system_prompt = system_prompt.rstrip() + (
                    "\n\n[CONTINUITY: Answer the new turn. Do not reuse "
                    "sentences, closings, or the final conclusion of your "
                    "previous reply verbatim.]")
        base_system_prompt = system_prompt
        system_prompt = apply_protocol(
            system_prompt, language=prompt_language, config=policy)
        tools = tool_schemas or None
        max_tool_rounds = (
            _OPERATOR_MAX_TOOL_ROUNDS if operator_bridge is not None
            else _MAX_TOOL_ROUNDS)
        messages = build_messages(system_prompt, history or [], message)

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

        # The automatic search is telemetry the browser can show before the
        # first token: the agent consulted its archive, here is what it did.
        yield _envelope({
            "type": "memory_search",
            "run_id": run_id,
            "agent_id": caller.agent_id,
            "trace": trace,
        })

        while True:
            # The last permitted request is made without tools, so a model
            # that keeps wanting to consult cannot extend the turn forever.
            allow_tools = (tools is not None
                           and round_index < max_tool_rounds)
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
                # vLLM/OpenAI send one final usage-only chunk when asked.
                "stream_options": {"include_usage": True},
                **policy.request_kwargs(),
            }
            if max_tokens_override is not None:
                kwargs["max_tokens"] = max(1, int(max_tokens_override))
            effective_temperature = (
                temperature_override if temperature_override is not None
                else caller.temperature)
            if effective_temperature is None and parametric_prompt:
                effective_temperature = PARAMETRIC_TEMPERATURE
            if effective_temperature is not None:
                kwargs["temperature"] = effective_temperature
            effective_repetition = repetition_penalty
            if effective_repetition is None and parametric_prompt:
                effective_repetition = PARAMETRIC_REPETITION_PENALTY
            if effective_repetition is not None:
                extra = dict(kwargs.get("extra_body") or {})
                extra["repetition_penalty"] = float(effective_repetition)
                kwargs["extra_body"] = extra
            if allow_tools:
                kwargs["tools"] = tools

            round_parts: List[str] = []
            pending: Dict[int, Dict[str, str]] = {}
            stream = None
            try:
                try:
                    stream = create_completion(client, kwargs)
                except Exception as exc:  # noqa: BLE001 — optional usage field
                    if "stream_options" not in str(exc).lower():
                        raise
                    kwargs.pop("stream_options", None)
                    stream = create_completion(client, kwargs)
                for chunk in stream:
                    # A pause lands here, between two provider chunks. The
                    # browser sees the acknowledgement only once the stream
                    # has actually stopped, so "pause pending" cannot be
                    # mistaken for "paused".
                    outcome = yield from _pause_checkpoint(
                        gate, run_id, caller.agent_id)
                    if outcome in ("cancelled", "expired"):
                        return
                    chunk_usage = getattr(chunk, "usage", None)
                    if chunk_usage is not None:
                        usage_prompt = getattr(
                            chunk_usage, "prompt_tokens", usage_prompt)
                        usage_completion = getattr(
                            chunk_usage, "completion_tokens",
                            usage_completion)
                        usage_total = getattr(
                            chunk_usage, "total_tokens", usage_total)
                    choices = getattr(chunk, "choices", None) or []
                    if not choices:
                        continue
                    delta = getattr(choices[0], "delta", None)
                    if delta is None:
                        continue
                    # DeepSeek/vLLM put the trace on ``reasoning_content``
                    # (or ``reasoning``); inline templates use <think> tags
                    # inside the content stream. Neither may reach the
                    # spoken transcript, so reasoning is captured separately
                    # and the content passes through the tag filter.
                    thought = (getattr(delta, "reasoning_content", None)
                               or getattr(delta, "reasoning", None))
                    if thought:
                        reasoning_parts.append(str(thought))
                        if (policy.enabled and policy.thinking_budget > 0
                                and not "".join(parts).strip()
                                and estimate_reasoning_tokens(
                                    "".join(reasoning_parts)
                                    + think_filter.reasoning
                                ) >= policy.thinking_budget):
                            # The private trace hit its ceiling before any
                            # spoken text. Stop paying for it; the fallback
                            # below answers directly with reserved tokens.
                            thinking_ceiling_hit = True
                            break
                    text = getattr(delta, "content", None)
                    if text:
                        visible = think_filter.feed(str(text))
                        if visible:
                            round_parts.append(visible)
                            parts.append(visible)
                            yield _envelope(
                                {"type": "delta", "text": visible})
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
            if thinking_ceiling_hit:
                break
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

                name = entry["function"]["name"]
                if name == MEMORY_TOOL_NAME and memory_turn.tool_available:
                    if memory_calls >= settings.max_tool_calls:
                        messages.append(_tool_result(call_id, {
                            "ok": False,
                            "error": (
                                "Memory search limit reached "
                                f"({settings.max_tool_calls} per turn); "
                                "answer with what you already have."),
                        }))
                        continue
                    memory_calls += 1
                    try:
                        call = parse_memory_call(
                            entry["function"]["arguments"])
                    except MemoryToolError as exc:
                        messages.append(_tool_result(
                            call_id, {"ok": False, "error": str(exc)}))
                        continue
                    try:
                        context = search_memory(
                            user_id=user_id, agent_id=caller.agent_id,
                            **call)
                    except Exception as exc:  # noqa: BLE001 — tool errors answer
                        context = RetrievalContext(
                            agent_id=caller.agent_id,
                            query=call["query"],
                            used=False,
                            reason=REASON_ERROR,
                            error=f"memory search failed: {exc}")
                    tool_trace = trace_for(
                        context, via="tool", query=call["query"],
                        token_capital=trace.get("token_capital"),
                        settings=settings)
                    memory_traces.append(tool_trace)
                    yield _envelope({
                        "type": "memory_search",
                        "run_id": run_id,
                        "agent_id": caller.agent_id,
                        "trace": tool_trace,
                    })
                    if context.error:
                        result = {"ok": False, "error": context.error}
                    else:
                        result = {
                            "ok": True,
                            "agent_id": caller.agent_id,
                            "count": len(context.chunks),
                            "chunks": [chunk.model_dump()
                                       for chunk in context.chunks],
                        }
                    messages.append(_tool_result(call_id, result))
                    continue

                if operator_bridge is not None and operator_bridge.handles(
                        name):
                    if operator_public:
                        from .mcp_bridge import PUBLIC_OPERATOR_TOOLS
                        if name not in PUBLIC_OPERATOR_TOOLS:
                            messages.append(_tool_result(call_id, {
                                "ok": False,
                                "tool": name,
                                "error": ("permission denied: tool is "
                                          "disabled in public mode"),
                            }))
                            continue
                    try:
                        output = operator_bridge.call_tool(
                            name, entry["function"]["arguments"])
                    except Exception as exc:  # noqa: BLE001 — tool errors answer
                        logger.warning("[operator] %s failed: %s", name, exc)
                        messages.append(_tool_result(call_id, {
                            "ok": False,
                            "tool": name,
                            "error": f"{name} failed: {exc}",
                        }))
                    else:
                        if len(output) > _OPERATOR_TOOL_OUTPUT_CHARS:
                            output = (
                                output[:_OPERATOR_TOOL_OUTPUT_CHARS]
                                + "\n... [operator tool output truncated; "
                                  "read a narrower range or re-run]")
                        messages.append(_tool_result(call_id, {
                            "ok": True,
                            "tool": name,
                            "output": output,
                        }))
                    continue

                target_id = ""
                text = ""
                error = ""
                try:
                    if name != TOOL_NAME:
                        raise PeerMessageError(f"Unknown tool '{name}'.")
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
                    # The peer answers without tools, so it gets its own
                    # client: the caller's client may be a tool-capable
                    # fallback profile that does not serve the peer's model.
                    peer_client, peer_model = resolve_chat_client(
                        user_id, peer.model)
                    peer_result = peer_reply(
                        peer_client, peer=peer, model=peer_model,
                        sender=caller, message=text,
                        user_id=user_id, history=history or [],
                        deep_thought=policy.enabled,
                        reasoning_depth=policy.depth)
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
                    text=peer_result.text,
                    memory=peer_result.memory,
                    deep_thought=peer_result.deep_thought or None,
                )
                messages.append(_tool_result(call_id, {
                    "ok": True,
                    "agent_id": peer.agent_id,
                    "label": peer.label,
                    "reply": peer_result.text,
                }))

        from .language import strip_chunk_ids

        tail = think_filter.flush()
        if tail:
            parts.append(tail)
        reasoning_text = "\n\n".join(
            part for part in (
                # Providers stream the private trace in tiny token deltas;
                # joining those deltas with a newline broke words apart in
                # the audit view ("Kyriak\nos").  Only distinct channels
                # (field trace vs inline <think> trace) get a blank line.
                "".join(reasoning_parts).strip(),
                think_filter.reasoning.strip(),
            ) if part)

        # Watchdog: the trace hit its ceiling (or the model stopped before
        # speaking). Ask once more with thinking disabled and 450+ tokens
        # reserved for the visible answer, so the turn is never empty.
        if (policy.enabled and not "".join(parts).strip()
                and (thinking_ceiling_hit or reasoning_text.strip())):
            direct_messages = force_direct_answer(
                build_messages(base_system_prompt, history or [], message),
                prompt_language)
            direct_kwargs: Dict[str, Any] = {
                "model": model,
                "messages": direct_messages,
                "stream": True,
                **direct_answer_kwargs(
                    {"max_tokens": max(450, policy.reserve_tokens)},
                    reserve_tokens=max(450, policy.reserve_tokens)),
            }
            effective_temperature = (
                temperature_override if temperature_override is not None
                else caller.temperature)
            if effective_temperature is None and parametric_prompt:
                effective_temperature = PARAMETRIC_TEMPERATURE
            if effective_temperature is not None:
                direct_kwargs["temperature"] = effective_temperature
            effective_repetition = repetition_penalty
            if effective_repetition is None and parametric_prompt:
                effective_repetition = PARAMETRIC_REPETITION_PENALTY
            if effective_repetition is not None:
                extra = dict(direct_kwargs.get("extra_body") or {})
                extra["repetition_penalty"] = float(effective_repetition)
                direct_kwargs["extra_body"] = extra
            direct_filter = ThinkTagFilter()
            direct_parts: List[str] = []
            direct_stream = None
            try:
                direct_stream = create_completion(client, direct_kwargs)
                for chunk in direct_stream:
                    chunk_usage = getattr(chunk, "usage", None)
                    if chunk_usage is not None:
                        usage_prompt = getattr(
                            chunk_usage, "prompt_tokens", usage_prompt)
                        usage_completion = getattr(
                            chunk_usage, "completion_tokens",
                            usage_completion)
                        usage_total = getattr(
                            chunk_usage, "total_tokens", usage_total)
                    choices = getattr(chunk, "choices", None) or []
                    if not choices:
                        continue
                    delta = getattr(choices[0], "delta", None)
                    if delta is None:
                        continue
                    text = getattr(delta, "content", None)
                    if text:
                        visible = direct_filter.feed(str(text))
                        if visible:
                            direct_parts.append(visible)
                            yield _envelope(
                                {"type": "delta", "text": visible})
            except Exception as exc:  # noqa: BLE001 — keep the empty turn
                logger.warning(
                    "[persona] direct-answer fallback failed for %s: %s",
                    caller.agent_id, exc)
            finally:
                if direct_stream is not None:
                    try:
                        direct_stream.close()
                    except Exception:  # noqa: BLE001 — close is best effort
                        logger.debug("[persona] direct stream close failed",
                                     exc_info=True)
            direct_tail = direct_filter.flush()
            if direct_tail:
                direct_parts.append(direct_tail)
            if "".join(direct_parts).strip():
                parts = direct_parts
                if thinking_ceiling_hit:
                    reasoning_text = combine_reasoning(
                        reasoning_text,
                        "[Thinking ceiling reached — output final Greek "
                        "response now.]\n</think>")

        # A reasoning model can spend the whole max_tokens budget on the
        # trace and stop before saying anything. That is not a useful turn:
        # retry once with double the budget, still keeping the trace private.
        if policy.enabled and not "".join(parts).strip() and reasoning_text:
            retry_kwargs: Dict[str, Any] = {
                "model": model,
                "messages": messages,
                "stream": True,
                **policy.request_kwargs(),
            }
            retry_kwargs["max_tokens"] = max(policy.max_tokens * 2, 4096)
            if caller.temperature is not None:
                retry_kwargs["temperature"] = caller.temperature
            retry_filter = ThinkTagFilter()
            retry_parts: List[str] = []
            retry_reasoning: List[str] = []
            retry_stream = None
            try:
                retry_stream = create_completion(client, retry_kwargs)
                for chunk in retry_stream:
                    choices = getattr(chunk, "choices", None) or []
                    if not choices:
                        continue
                    delta = getattr(choices[0], "delta", None)
                    if delta is None:
                        continue
                    thought = (getattr(delta, "reasoning_content", None)
                               or getattr(delta, "reasoning", None))
                    if thought:
                        retry_reasoning.append(str(thought))
                    text = getattr(delta, "content", None)
                    if text:
                        visible = retry_filter.feed(str(text))
                        if visible:
                            retry_parts.append(visible)
                            yield _envelope(
                                {"type": "delta", "text": visible})
            except Exception as exc:  # noqa: BLE001 — fall through to empty
                logger.warning(
                    "[persona] DeepThought retry failed for %s: %s",
                    caller.agent_id, exc)
            finally:
                if retry_stream is not None:
                    try:
                        retry_stream.close()
                    except Exception:  # noqa: BLE001 — close is best effort
                        logger.debug("[persona] retry stream close failed",
                                     exc_info=True)
            retry_tail = retry_filter.flush()
            if retry_tail:
                retry_parts.append(retry_tail)
            if "".join(retry_parts).strip():
                parts = retry_parts
                reasoning_text = combine_reasoning(
                    reasoning_text,
                    "".join(retry_reasoning + [retry_filter.reasoning]))

        deep_thought = (deepthought_event(policy, reasoning_text)
                        if use_deep else None)
        reply_text = strip_chunk_ids("".join(parts))
        if prompt_language == "el":
            reply_text = normalize_greek_loanwords(reply_text)
        try:
            from ..telemetry import log_agent_turn

            log_agent_turn(
                agent_id=caller.agent_id,
                status="completed",
                model=model,
                history_turns=len(history or []),
                iterations=1,
                tool_calls=[{
                    "tool": MEMORY_TOOL_NAME,
                    "arguments": str(item.get("query") or "")[:200],
                    "status": "done",
                    "elapsed_ms": item.get("elapsed_ms", 0),
                } for item in memory_traces],
                chars=len(reply_text),
                grounding={},
                elapsed_ms=round((time.monotonic() - started) * 1000, 1),
                user_id=user_id,
                project_id=project_id,
                extra=({"deep_thought": deep_thought}
                       if deep_thought else None),
            )
        except Exception:  # noqa: BLE001 — telemetry must not break the turn
            logger.debug("could not persist canvas agent turn", exc_info=True)
        usage_source = "provider"
        if usage_prompt is None or usage_completion is None:
            prompt_chars = len(base_system_prompt or "") + len(message)
            for item in history or ():
                content = (item.get("content")
                           if isinstance(item, dict)
                           else getattr(item, "content", ""))
                if isinstance(content, str):
                    prompt_chars += len(content)
            usage_prompt = (prompt_chars + 3) // 4
            usage_completion = (len(reply_text) + 3) // 4
            usage_total = (usage_prompt or 0) + (usage_completion or 0)
            usage_source = "estimated"
        usage_payload = {
            "prompt_tokens": usage_prompt,
            "completion_tokens": usage_completion,
            "total_tokens": usage_total,
            "source": usage_source,
        }

        saved_conversation: Dict[str, str] = {}
        if conversation is not None:
            try:
                rag_row = {
                    "reason": trace.get("reason", ""),
                    "query": trace.get("query", ""),
                    "effective_query": trace.get("effective_query", ""),
                    "chunk_ids": [chunk["chunk_id"]
                                  for chunk in trace.get("chunks") or []],
                }
                conversation.add_turn(
                    role="assistant", text=reply_text,
                    agent_id=caller.agent_id, label=caller.label,
                    deep_thought=deep_thought, rag=rag_row)
                saved_conversation = conversation.files
            except Exception:  # noqa: BLE001 — save errors never fail a turn
                logger.debug("could not save the conversations log",
                             exc_info=True)
        yield _envelope({
            "type": "final",
            "ok": True,
            "agent_id": caller.agent_id,
            "model": model,
            "reply": reply_text,
            "rag": trace,
            "memory": memory_traces,
            "usage": usage_payload,
            **({"deep_thought": deep_thought} if deep_thought else {}),
            **({"conversation": saved_conversation}
               if saved_conversation else {}),
        })
    finally:
        if operator_bridge is not None:
            try:
                operator_bridge.close()
            except Exception:  # noqa: BLE001 — cleanup must not mask the turn
                logger.warning("[operator] bridge close failed",
                               exc_info=True)
        # Releasing wakes a stream that is being torn down while paused, and
        # makes a late pause request report ``not-running``.
        release_run(run_id)
