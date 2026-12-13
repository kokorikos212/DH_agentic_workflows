"""Run one experiment lap: private consideration, then the public pass chain.

The runner is a generator of NDJSON-ready events. It writes the same Markdown
chunks to the log that it yields as ``append`` events, so a telemetry terminal
can render exactly what the vault now holds. Two provider calls per agent:
one private consideration, one public statement (plus at most one shortening
retry). Every call is stateless and sees only the topic, the speaker's own
private opinion, and the previous statement.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

from ..agent.deepthought import (
    DeepThoughtConfig,
    apply_protocol,
    combine_reasoning,
    create_completion,
    deepthought_event,
    direct_answer_kwargs,
    estimate_reasoning_tokens,
    extract_message_reasoning,
    force_direct_answer,
)
from ..agent.language import (
    foreign_script_words,
    resolve_prompt_language,
    retry_seed,
    strip_chunk_ids,
)
from ..agent.persona_prompt_compiler import (
    DELIBERATIVE_TIER,
    PARAMETRIC_REPETITION_PENALTY,
    STANDARD_TIER,
    TRIVIAL_TIER,
    classify_thinking_tier,
    compile_or_legacy_prompt,
)
from ..vault.canvas_parser import CanvasParseError
from .config import ExperimentConfig
from .logbook import CallMetrics, Logbook, log_path
from .overview import write_overview
from .prompts import (
    build_consideration_prompt,
    build_shorten_prompt,
    build_statement_prompt,
)
from .types import (
    STATUS_CANCELLED,
    STATUS_COMPLETE,
    STATUS_FAILED,
    ExperimentError,
    ExperimentPlan,
    SchemaAgent,
    TurnPlan,
)
from .vault import prepare_plan, vault_root

logger = logging.getLogger("talos.core.experiment.runner")

#: Qwen3.6's tokenizer splits Greek inflectional suffixes aggressively.  A
#: 1.12 penalty (tuned for English network diffusion) pushes the sampler away
#: from legitimate recurring Greek endings and toward foreign synonyms.  Even
#: 1.08 mutated «επιδοτήσεις» into «επιδόσεις» to dodge the stem; 1.035 fixed
#: the stem but let a closing sentence repeat verbatim across turns; 1.045
#: suppresses both without distorting the morphology.
GREEK_REPETITION_PENALTY = PARAMETRIC_REPETITION_PENALTY


def _persist_experiment(event: str, data: Dict[str, Any],
                        *, level: str = "info") -> None:
    """Write one experiment event without ever failing the run."""
    try:
        from ..telemetry import log_experiment

        log_experiment(event, data, level=level)
    except Exception:  # noqa: BLE001 — telemetry must not break a lap
        logger.debug("could not persist experiment telemetry", exc_info=True)


class _Cancelled(Exception):
    """The run's control asked the loop to stop at the next boundary."""


@dataclass
class ExperimentControl:
    cancel_event: threading.Event = field(default_factory=threading.Event)

    def cancel(self) -> None:
        self.cancel_event.set()

    def cancelled(self) -> bool:
        return self.cancel_event.is_set()


class ActiveExperiments:
    """Live runs (for cancel) and one writer per log file."""

    def __init__(self, limit: int = 8) -> None:
        self.limit = limit
        self._controls: Dict[str, ExperimentControl] = {}
        self._logs: Dict[str, str] = {}
        self._lock = threading.Lock()

    def __len__(self) -> int:
        return len(self._controls)

    def register(self, run_id: str, control: ExperimentControl) -> bool:
        with self._lock:
            if run_id in self._controls or len(self._controls) >= self.limit:
                return False
            self._controls[run_id] = control
            return True

    def release(self, run_id: str) -> None:
        with self._lock:
            self._controls.pop(run_id, None)

    def cancel(self, run_id: str) -> bool:
        with self._lock:
            control = self._controls.get(run_id)
        if control is None:
            return False
        control.cancel()
        return True

    def cancel_all(self) -> None:
        with self._lock:
            controls = list(self._controls.values())
        for control in controls:
            control.cancel()

    def acquire_log(self, path: Path, run_id: str) -> bool:
        key = str(Path(path).resolve())
        with self._lock:
            if key in self._logs:
                return False
            self._logs[key] = run_id
            return True

    def release_log(self, path: Path, run_id: str) -> None:
        key = str(Path(path).resolve())
        with self._lock:
            if self._logs.get(key) == run_id:
                del self._logs[key]


@dataclass(frozen=True)
class _CallResult:
    ok: bool
    text: str
    ms: int
    prompt_tokens: Optional[int]
    completion_tokens: Optional[int]
    total_tokens: Optional[int]
    error: Optional[str]
    #: Provider calls made for this text (2 when a bleed retry ran).
    attempts: int = 1
    #: Foreign lowercase Latin words left in the accepted text.
    bleed: Tuple[str, ...] = ()
    #: Private System-2 trace, stripped from ``text`` before it becomes a turn.
    reasoning: str = ""
    reasoning_tokens: int = 0


def _elapsed_ms(clock, started: float) -> int:
    return int(round((clock() - started) * 1000))


def _merge_deepthought_kwargs(kwargs: Dict[str, Any],
                              policy: Optional[DeepThoughtConfig]) -> None:
    """Add the policy's fields without dropping a nested extra_body value."""
    if policy is None or not policy.enabled:
        return
    for key, value in policy.request_kwargs().items():
        existing = kwargs.get(key)
        if isinstance(value, dict) and isinstance(existing, dict):
            kwargs[key] = {**value, **existing}
        else:
            kwargs[key] = value


def _complete(client, model: str, system_prompt: str, prompt: str,
              temperature: Optional[float], clock, *,
              language: str = "en",
              seed: Optional[int] = None,
              deepthought: Optional[DeepThoughtConfig] = None,
              ) -> _CallResult:
    messages = [{"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt}]
    kwargs: Dict[str, Any] = {"model": model, "messages": messages,
                              "stream": False}
    if temperature is not None:
        kwargs["temperature"] = temperature
    if seed is not None:
        kwargs["seed"] = int(seed)
    if language == "el" and "qwen3.6" in str(model).casefold():
        # Sent through extra_body for vLLM; provider profile defaults are
        # merged underneath by the client wrapper.
        kwargs["extra_body"] = {
            "repetition_penalty": GREEK_REPETITION_PENALTY}
    _merge_deepthought_kwargs(kwargs, deepthought)
    started = clock()
    try:
        response = create_completion(client, kwargs)
        message = response.choices[0].message
        content, reasoning = extract_message_reasoning(
            message, getattr(message, "content", None))
        content = content.strip()
        # A reasoning model may exhaust the budget before speaking. When the
        # ceiling was reached, answer directly with the visible reserve;
        # otherwise give the trace one doubled-budget retry.
        if (not content and reasoning
                and deepthought is not None and deepthought.enabled):
            spent = estimate_reasoning_tokens(reasoning)
            if (deepthought.thinking_budget > 0
                    and spent >= deepthought.thinking_budget):
                retry_kwargs = direct_answer_kwargs(
                    kwargs,
                    reserve_tokens=max(450, deepthought.reserve_tokens))
                retry_kwargs["messages"] = force_direct_answer(
                    kwargs["messages"], language)
            else:
                retry_kwargs = dict(kwargs)
                retry_kwargs["max_tokens"] = max(
                    int(deepthought.max_tokens) * 2, 4096)
            response = create_completion(client, retry_kwargs)
            message = response.choices[0].message
            retry_content, retry_reasoning = extract_message_reasoning(
                message, getattr(message, "content", None))
            content = retry_content.strip()
            reasoning = combine_reasoning(reasoning, retry_reasoning)
    except Exception as exc:  # noqa: BLE001 — transport and SDK failures
        return _CallResult(False, "", _elapsed_ms(clock, started),
                           None, None, None, str(exc))
    usage = getattr(response, "usage", None)
    return _CallResult(
        True, content, _elapsed_ms(clock, started),
        getattr(usage, "prompt_tokens", None),
        getattr(usage, "completion_tokens", None),
        getattr(usage, "total_tokens", None), None,
        reasoning=reasoning,
        reasoning_tokens=estimate_reasoning_tokens(reasoning))


def _complete_guarded(client, model: str, system_prompt: str, prompt: str,
                      temperature: Optional[float], clock, *,
                      language: str, seed: Optional[int],
                      deepthought: Optional[DeepThoughtConfig] = None,
                      ) -> _CallResult:
    """One call, plus one deterministic retry if Greek text bleeds Latin.

    The retry uses ``seed + 1`` as the specification requires and is recorded
    in ``attempts``.  A retry that fails or still bleeds never fails the run:
    the better available text is returned with the remaining bleed words in
    the result for telemetry.
    """
    first = _complete(client, model, system_prompt, prompt, temperature,
                      clock, language=language, seed=seed,
                      deepthought=deepthought)
    if not first.ok or language != "el" or not first.text:
        return first
    bleed = foreign_script_words(first.text)
    if not bleed:
        return first
    retry = _complete(client, model, system_prompt, prompt, temperature,
                      clock, language=language,
                      seed=retry_seed(seed, 1), deepthought=deepthought)
    if not retry.ok or not retry.text:
        return replace(first, bleed=bleed)
    retry_bleed = foreign_script_words(retry.text)
    if len(retry_bleed) > len(bleed):
        return replace(first, attempts=2, bleed=bleed)
    if retry_bleed:
        logger.warning(
            "[experiment] Greek bleed survived one retry: %s",
            ", ".join(retry_bleed[:8]))
    return replace(retry, attempts=2, bleed=retry_bleed)


def _truncate(text: str, max_chars: int) -> str:
    cut = text[:max_chars]
    space = cut.rfind(" ")
    if space > 0:
        cut = cut[:space]
    return cut.strip()


def _aggregate(rows: Sequence[CallMetrics]) -> Dict[str, Any]:
    tokens = [row.total_tokens for row in rows]
    return {
        "calls": len(rows),
        "ms": sum(row.ms for row in rows),
        "total_tokens": (None if any(value is None for value in tokens)
                         else sum(tokens)),  # type: ignore[arg-type]
        "chars": sum(row.completion_chars for row in rows),
        "turns": sum(1 for row in rows if row.phase == "statement"),
    }


def _turns_payload(plan: ExperimentPlan) -> List[Dict[str, Any]]:
    return [{
        "index": turn.index,
        "speaker": turn.speaker.agent_id,
        "label": turn.speaker.label,
        "target": turn.target.agent_id if turn.target else None,
        "target_label": turn.target.label if turn.target else None,
    } for turn in plan.turns]


def preview_experiment(*, user_id: str, project_id: str, scenario: str,
                       schema: str = "",
                       max_chars: Optional[int] = None) -> Dict[str, Any]:
    """Validate the inputs and describe the chain without calling a model."""
    try:
        plan = prepare_plan(user_id, project_id, scenario, schema, max_chars)
    except (ExperimentError, CanvasParseError, FileNotFoundError, OSError,
            ValueError) as exc:
        return {"ok": False, "error": str(exc)}
    return {
        "ok": True,
        "scenario": {"title": plan.scenario.title,
                     "path": plan.scenario.path,
                     "sha256": plan.scenario.sha256},
        "schema": {"name": plan.schema.name,
                   "path": plan.schema.path,
                   "sha256": plan.schema.sha256},
        "cast": [{"agent_id": agent.agent_id, "label": agent.label,
                  "note_path": agent.note_path, "model": agent.model,
                  "temperature": agent.temperature}
                 for agent in plan.cast],
        "turns": _turns_payload(plan),
        "max_chars": plan.max_chars,
        "closed_loop": plan.closed_loop,
        "provider_calls": 2 * len(plan.cast),
        "provider": _provider_metadata(user_id),
        "warnings": list(plan.warnings),
    }


def _raise_if_cancelled(control: ExperimentControl) -> None:
    if control.cancelled():
        raise _Cancelled()


def _resolve_clients(user_id: str,
                     plan: ExperimentPlan) -> Dict[str, Tuple[Any, str]]:
    from ..agent.persona_chat import resolve_chat_client

    clients: Dict[str, Tuple[Any, str]] = {}
    for agent in plan.cast:
        if agent.model not in clients:
            clients[agent.model] = resolve_chat_client(user_id, agent.model)
    return clients


def _provider_metadata(user_id: str = "") -> Dict[str, Any]:
    """The provider this run actually resolves to, for its audit trail.

    The model each call used is carried by ``CallMetrics.model``; this block
    names the profile, endpoint and default model, including any per-user
    provider override, so a log can be attributed without reading the
    server's environment.
    """
    from src.config import get_llm_profile
    from src.llm import resolve_llm_target

    target = resolve_llm_target(user_id)
    return {
        "profile": target.profile,
        "label": get_llm_profile(target.profile).label,
        "key_family": target.provider,
        "base_url": target.base_url,
        "default_model": target.model,
    }


def _turn_policy(config: ExperimentConfig, text: str) -> DeepThoughtConfig:
    """The adaptive thinking tier for one deliberation turn."""
    if not config.deep_thought:
        return DeepThoughtConfig.from_tier(TRIVIAL_TIER)
    forced = {
        "trivial": TRIVIAL_TIER,
        "standard": STANDARD_TIER,
        "deliberative": DELIBERATIVE_TIER,
    }.get(config.thinking_tier)
    tier = forced or classify_thinking_tier(text, is_experiment=True)
    return DeepThoughtConfig.from_tier(tier)


def _agent_system_prompt(agent: SchemaAgent) -> str:
    """Compile the experiment system prompt from the agent's mined profile.

    An unmined agent falls back to its note body.  The DeepThought protocol
    is applied after the memory block, so it is not requested here.
    """
    return compile_or_legacy_prompt(
        agent_id=agent.agent_id,
        display_name=agent.display_name or agent.label or agent.agent_id,
        persona_anchor=agent.persona_anchor,
        style_vector=agent.style_vector,
        system_prompt=agent.system_prompt,
        base_prompt=agent.system_prompt,
        token_capital=6000,
        language=resolve_prompt_language(agent.system_prompt),
        deep_thought=False,
    )


def _memory_for_turn(*, user_id: str, agent: SchemaAgent, query: str,
                     prompt: str,
                     experiment_config: Optional[ExperimentConfig] = None,
                     policy: Optional[DeepThoughtConfig] = None):
    """Compose the speaker's memory-aware prompt and its trace.

    The token capital is estimated from the prompt this call is actually
    about to send, with the status block's size reserved, so a statement
    that would crowd out the reply does not pay for retrieval. Never raises:
    a memory failure becomes an error trace and the note's own prompt.
    """
    from ..rag.prompts import MEMORY_STATUS_RESERVE_CHARS
    from ..rag.schemas import RetrievalContext
    from ..rag.service import remaining_token_capital
    from ..rag.settings import REASON_ERROR, RagSettings
    from ..rag.trace import trace_for
    from ..rag.turn import MemoryTurn, prepare_turn

    system_prompt = _agent_system_prompt(agent)
    try:
        settings = RagSettings.from_env()
        capital = remaining_token_capital(
            system_prompt=system_prompt, message=prompt,
            history=None, settings=settings,
            reserve_chars=MEMORY_STATUS_RESERVE_CHARS)
        config = experiment_config or ExperimentConfig()
        turn_policy = policy or _turn_policy(config, prompt)
        capital = config.budget(capital)
        turn = prepare_turn(
            user_id=user_id,
            agent_id=agent.agent_id,
            system_prompt=system_prompt,
            query=query,
            message=prompt,
            token_capital=capital,
            allow_tool=False,
            settings=settings,
        )
        # The protocol is appended after the memory block so the model
        # re-audits every instruction above, including retrieved records.
        if turn_policy.enabled:
            turn = replace(turn, prompt=apply_protocol(
                turn.prompt,
                language=resolve_prompt_language(system_prompt),
                config=turn_policy))
        return turn
    except Exception as exc:  # noqa: BLE001 — memory must not fail a run
        logger.warning("[rag] gate failed for %s: %s", agent.agent_id, exc)
        settings = RagSettings()
        context = RetrievalContext(
            agent_id=agent.agent_id, query=query, used=False,
            reason=REASON_ERROR, memory_count=None,
            error=f"rag settings failed: {exc}")
        return MemoryTurn(
            prompt=system_prompt,
            trace=trace_for(context, via="automatic", settings=settings),
            tool_available=False,
            context=context,
        )


def run_experiment(*, user_id: str, project_id: str, scenario: str,
                   schema: str = "", max_chars: Optional[int] = None,
                   run_id: str, control: ExperimentControl,
                   active: Optional[ActiveExperiments] = None,
                   clock=None,
                   experiment_config: Optional[ExperimentConfig] = None,
                   ) -> Iterator[Dict[str, Any]]:
    """Yield start/phase/append/turn/final envelopes for one lap.

    Deliberation defaults to ``ExperimentConfig()``: slow System 2 with
    DeepThought on and a 10,000-token cognitive floor.  The configuration is
    echoed in ``start`` and in every turn so the saved transcript and the UI
    can attribute the mode without reading the server environment.
    """
    active = active if active is not None else ActiveExperiments()
    clock = clock or time.monotonic
    config = experiment_config or ExperimentConfig()

    try:
        plan = prepare_plan(user_id, project_id, scenario, schema, max_chars)
        clients = _resolve_clients(user_id, plan)
        vault = vault_root(user_id, project_id)
        overview_file = write_overview(vault, plan)
        log_file = log_path(vault, plan.scenario, plan.schema, run_id)
        # One language for the lap's scaffolding. The RAG wrapper detects per
        # persona; the prompt builders are run-level because a schema casts
        # one language family.
        language = resolve_prompt_language(
            plan.cast[0].system_prompt if plan.cast else "")
    except Exception as exc:  # noqa: BLE001 — preflight refuses, writes nothing
        _persist_experiment("experiment_failed", {
            "run_id": run_id, "user_id": user_id,
            "project_id": project_id, "scenario": scenario,
            "schema": schema, "phase": "preflight", "error": str(exc),
        }, level="error")
        yield {"type": "final", "ok": False, "status": STATUS_FAILED,
               "turns_completed": 0, "error": str(exc)}
        return

    if not active.acquire_log(log_file, run_id):
        _persist_experiment("experiment_failed", {
            "run_id": run_id, "user_id": user_id,
            "project_id": project_id, "scenario": scenario,
            "schema": schema, "phase": "lock",
            "error": "an experiment is already writing this log",
        }, level="error")
        yield {"type": "final", "ok": False, "status": STATUS_FAILED,
               "turns_completed": 0, "error": (
                   "an experiment is already writing this log")}
        return

    book: Optional[Logbook] = None
    rows: List[CallMetrics] = []
    turns_completed = 0
    private_views: Dict[str, str] = {}
    started_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    provider_meta = _provider_metadata(user_id)

    # Mirror the lap into the project's conversations log. Each completed
    # turn flushes the JSON + Obsidian Markdown pair, so an interrupted run
    # keeps everything committed so far.
    conversation = None
    try:
        from ..telemetry.conversation_store import ConversationLog

        conversation = ConversationLog(
            user_id=user_id,
            project_id=project_id,
            conversation_id=run_id,
            kind="deliberation",
            title=f"{plan.scenario.title} · {run_id}",
            cognitive_mode=config.cognitive_mode,
            deep_thought_enabled=config.deep_thought,
            metadata={
                "scenario": plan.scenario.title,
                "schema": plan.schema.name,
                "closed_loop": plan.closed_loop,
                "experiment_config": config.to_dict(),
            },
        )
    except Exception:  # noqa: BLE001 — transcript logging is not the run
        logger.debug("could not open the experiment conversations log",
                     exc_info=True)
        conversation = None

    _persist_experiment("experiment_start", {
        "run_id": run_id,
        "user_id": user_id,
        "project_id": project_id,
        "scenario": plan.scenario.title,
        "schema": plan.schema.name,
        "cast_size": len(plan.cast),
        "max_chars": plan.max_chars,
        "language": language,
        "closed_loop": plan.closed_loop,
        "provider": provider_meta,
        "started_at": started_at,
    })

    try:
        book, begin_chunk = Logbook.begin(
            vault=vault, plan=plan, run_id=run_id, started_at=started_at)
        yield {
            "type": "start",
            "run_id": run_id,
            "log_path": book.relative_path,
            "overview_path": overview_file.relative_to(vault).as_posix(),
            "scenario": {"title": plan.scenario.title,
                         "path": plan.scenario.path},
            "schema": {"name": plan.schema.name, "path": plan.schema.path},
            "cast": [{"agent_id": agent.agent_id, "label": agent.label,
                      "note_path": agent.note_path, "model": agent.model}
                     for agent in plan.cast],
            "turns": _turns_payload(plan),
            "max_chars": plan.max_chars,
            "closed_loop": plan.closed_loop,
            "provider": provider_meta,
            "started_at": started_at,
            "experiment_config": config.to_dict(),
        }
        yield {"type": "append", "run_id": run_id,
               "markdown": begin_chunk, "offset": book.start_offset}

        total_cast = len(plan.cast)
        for index, agent in enumerate(plan.cast, start=1):
            _raise_if_cancelled(control)
            yield {"type": "phase", "phase": "consideration",
                   "index": index, "total": total_cast}
            client, model = clients[agent.model]
            prompt = build_consideration_prompt(plan.scenario,
                                                language=language)
            # Classify the task the persona is asked to do, not the prompt
            # scaffolding: a single-axis scenario (Q01–Q08) stays standard,
            # while a multi-constraint topic/incoming earns deliberative.
            turn_policy = _turn_policy(config, plan.scenario.topic)
            memory_turn = _memory_for_turn(
                user_id=user_id, agent=agent,
                query=plan.scenario.topic, prompt=prompt,
                experiment_config=config, policy=turn_policy)
            result = _complete_guarded(
                client, model, memory_turn.prompt, prompt,
                agent.temperature, clock,
                language=language,
                seed=getattr(agent, "seed", None),
                deepthought=turn_policy)
            if result.ok and result.text:
                result = replace(result, text=strip_chunk_ids(result.text))
            if not result.ok or not result.text:
                raise ExperimentError(
                    f"consideration call for {agent.label} failed: "
                    f"{result.error or 'empty reply'}")
            private_views[agent.agent_id] = result.text
            metrics = CallMetrics(
                phase="consideration", index=index,
                agent_id=agent.agent_id, label=agent.label, target=None,
                model=model, ms=result.ms, prompt_chars=len(prompt),
                completion_chars=len(result.text),
                prompt_tokens=result.prompt_tokens,
                completion_tokens=result.completion_tokens,
                total_tokens=result.total_tokens,
                attempts=result.attempts, truncated=False)
            rows.append(metrics)
            deep_thought = (deepthought_event(
                turn_policy, result.reasoning,
                reasoning_tokens=result.reasoning_tokens)
                if turn_policy.enabled else None)
            memory_row = dict(memory_turn.trace)
            if deep_thought:
                memory_row["deep_thought"] = deep_thought
            if conversation is not None:
                try:
                    conversation.add_turn(
                        role="consideration", text=result.text,
                        agent_id=agent.agent_id, label=agent.label,
                        deep_thought=deep_thought,
                        rag={"reason": memory_turn.trace.get("reason", ""),
                             "query": plan.scenario.topic,
                             "chunk_ids": [
                                 chunk["chunk_id"] for chunk in
                                 memory_turn.trace.get("chunks") or []]})
                except Exception:  # noqa: BLE001 — never fail the lap
                    logger.debug("consideration transcript save failed",
                                 exc_info=True)
            offset = book.offset
            chunk = book.consideration(index=index, agent=agent,
                                       text=result.text, metrics=metrics,
                                       memory=memory_row)
            yield {"type": "append", "run_id": run_id,
                   "markdown": chunk, "offset": offset}
            yield {"type": "turn", "run_id": run_id,
                   "phase": "consideration", "index": index,
                   "agent_id": agent.agent_id, "label": agent.label,
                   "target": None, "text": result.text,
                   "chars": len(result.text), "metrics": asdict(metrics),
                   "provider": provider_meta,
                   "rag": memory_turn.trace,
                   "memory": [memory_turn.trace],
                   "experiment_config": config.to_dict(),
                   **({"deep_thought": deep_thought}
                      if deep_thought else {})}

        _raise_if_cancelled(control)
        yield {"type": "phase", "phase": "statements", "index": 0,
               "total": len(plan.turns)}
        offset = book.offset
        chunk = book.phase_b()
        yield {"type": "append", "run_id": run_id,
               "markdown": chunk, "offset": offset}

        incoming: Optional[str] = None
        for turn in plan.turns:
            _raise_if_cancelled(control)
            speaker = turn.speaker
            target = turn.target
            client, model = clients[speaker.model]
            prompt = build_statement_prompt(
                scenario=plan.scenario, speaker=speaker, target=target,
                private_view=private_views[speaker.agent_id],
                incoming=incoming, max_chars=plan.max_chars,
                closes_loop=turn.closes_loop, language=language)
            query = plan.scenario.topic
            if incoming:
                query = f"{query}\n\n{incoming}"
            turn_policy = _turn_policy(config, query)
            memory_turn = _memory_for_turn(
                user_id=user_id, agent=speaker, query=query, prompt=prompt,
                experiment_config=config, policy=turn_policy)
            result = _complete_guarded(
                client, model, memory_turn.prompt, prompt,
                speaker.temperature, clock,
                language=language,
                seed=getattr(speaker, "seed", None),
                deepthought=turn_policy)
            if not result.ok or not result.text:
                raise ExperimentError(
                    f"statement call for {speaker.label} failed: "
                    f"{result.error or 'empty reply'}")

            text = strip_chunk_ids(result.text)
            attempts = result.attempts
            truncated = False
            if len(text) > plan.max_chars:
                shorten = build_shorten_prompt(text, len(text),
                                               plan.max_chars,
                                               language=language)
                shortened = _complete(client, model, memory_turn.prompt,
                                      shorten, speaker.temperature, clock,
                                      language=language)
                if not shortened.ok or not shortened.text:
                    raise ExperimentError(
                        f"shorten call for {speaker.label} failed: "
                        f"{shortened.error or 'empty reply'}")
                attempts += 1
                text = strip_chunk_ids(shortened.text)
                if len(text) > plan.max_chars:
                    text = _truncate(text, plan.max_chars)
                    truncated = True

            metrics = CallMetrics(
                phase="statement", index=turn.index,
                agent_id=speaker.agent_id, label=speaker.label,
                target=target.agent_id if target else None,
                model=model, ms=result.ms, prompt_chars=len(prompt),
                completion_chars=len(text),
                prompt_tokens=result.prompt_tokens,
                completion_tokens=result.completion_tokens,
                total_tokens=result.total_tokens,
                attempts=attempts, truncated=truncated)
            rows.append(metrics)
            deep_thought = (deepthought_event(
                turn_policy, result.reasoning,
                reasoning_tokens=result.reasoning_tokens)
                if turn_policy.enabled else None)
            memory_row = dict(memory_turn.trace)
            if deep_thought:
                memory_row["deep_thought"] = deep_thought
            if conversation is not None:
                try:
                    conversation.add_turn(
                        role="assistant", text=text,
                        agent_id=speaker.agent_id, label=speaker.label,
                        deep_thought=deep_thought,
                        rag={"reason": memory_turn.trace.get("reason", ""),
                             "query": memory_turn.trace.get("query", ""),
                             "effective_query": memory_turn.trace.get(
                                 "effective_query", ""),
                             "chunk_ids": [
                                 chunk["chunk_id"] for chunk in
                                 memory_turn.trace.get("chunks") or []]})
                except Exception:  # noqa: BLE001 — never fail the lap
                    logger.debug("statement transcript save failed",
                                 exc_info=True)
            offset = book.offset
            chunk = book.statement(turn=turn, text=text, metrics=metrics,
                                   attempts=attempts,
                                   memory=memory_row)
            yield {"type": "append", "run_id": run_id,
                   "markdown": chunk, "offset": offset}
            yield {"type": "turn", "run_id": run_id,
                   "phase": "statement", "index": turn.index,
                   "agent_id": speaker.agent_id, "label": speaker.label,
                   "target": target.agent_id if target else None,
                   "text": text, "chars": len(text),
                   "metrics": asdict(metrics), "provider": provider_meta,
                   "rag": memory_turn.trace,
                   "memory": [memory_turn.trace],
                   "experiment_config": config.to_dict(),
                   **({"deep_thought": deep_thought}
                      if deep_thought else {})}
            incoming = text
            turns_completed += 1

        offset = book.offset
        chunk = book.end(STATUS_COMPLETE, rows=rows)
        yield {"type": "append", "run_id": run_id,
               "markdown": chunk, "offset": offset}
        metrics = _aggregate(rows)
        conversation_files: Dict[str, str] = {}
        if conversation is not None:
            try:
                conversation.metadata["status"] = STATUS_COMPLETE
                conversation.metadata["turns_completed"] = turns_completed
                conversation_files = conversation.save()
            except Exception:  # noqa: BLE001 — transcript is not the run
                logger.debug("final transcript save failed", exc_info=True)
        _persist_experiment("experiment_complete", {
            "run_id": run_id,
            "user_id": user_id,
            "project_id": project_id,
            "scenario": plan.scenario.title,
            "schema": plan.schema.name,
            "status": STATUS_COMPLETE,
            "turns_completed": turns_completed,
            "metrics": metrics,
            "provider": provider_meta,
            "warnings": list(plan.warnings),
            "experiment_config": config.to_dict(),
        })
        yield {"type": "final", "ok": True, "status": STATUS_COMPLETE,
               "run_id": run_id, "log_path": book.relative_path,
               "turns_completed": turns_completed,
               "metrics": metrics,
               "provider": provider_meta,
               "warnings": list(plan.warnings),
               "experiment_config": config.to_dict(),
               **({"conversation": conversation_files}
                  if conversation_files else {})}

    except _Cancelled:
        if book is not None:
            offset = book.offset
            chunk = book.end(STATUS_CANCELLED, rows=rows)
            if chunk:
                yield {"type": "append", "run_id": run_id,
                       "markdown": chunk, "offset": offset}
        metrics = _aggregate(rows)
        _persist_experiment("experiment_cancelled", {
            "run_id": run_id, "user_id": user_id,
            "project_id": project_id, "status": STATUS_CANCELLED,
            "turns_completed": turns_completed, "metrics": metrics,
        }, level="warn")
        yield {"type": "final", "ok": False, "status": STATUS_CANCELLED,
               "run_id": run_id,
               "log_path": book.relative_path if book else None,
               "turns_completed": turns_completed,
               "metrics": metrics}

    except Exception as exc:  # noqa: BLE001 — the run is what failed
        if book is not None:
            offset = book.offset
            chunk = book.end(STATUS_FAILED, error=str(exc), rows=rows)
            if chunk:
                yield {"type": "append", "run_id": run_id,
                       "markdown": chunk, "offset": offset}
        metrics = _aggregate(rows)
        _persist_experiment("experiment_failed", {
            "run_id": run_id, "user_id": user_id,
            "project_id": project_id, "status": STATUS_FAILED,
            "turns_completed": turns_completed,
            "error": str(exc), "metrics": metrics,
        }, level="error")
        yield {"type": "final", "ok": False, "status": STATUS_FAILED,
               "run_id": run_id,
               "log_path": book.relative_path if book else None,
               "turns_completed": turns_completed,
               "error": str(exc),
               "metrics": metrics}

    finally:
        if book is not None and not book.ended:
            try:
                book.end(STATUS_CANCELLED, rows=rows)
            except OSError:
                pass
        active.release_log(log_file, run_id)
