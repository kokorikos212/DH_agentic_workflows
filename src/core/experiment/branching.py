"""Counterfactual branching over a two-agent deliberation.

Lifecycle: a baseline dialogue runs to a freeze step; the frozen state is
deep-copied twice; each branch receives one exogenous environment event and
continues from the same snapshot. The provider call, the retrieval gate and
the embedding used for divergence are injected, so the orchestration is
testable without a network or a model — the real CLI wires all three.

Isolation is structural, not scheduler-dependent: branches are separate
object graphs and are executed sequentially (a shared embedded Qdrant client
would add concurrency risk without changing the counterfactual).
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from ..agent.deepthought import (
    DeepThoughtConfig,
    apply_protocol,
    deepthought_event,
)
from ..agent.language import resolve_prompt_language
from ..agent.persona_prompt_compiler import (
    DELIBERATIVE_TIER,
    STANDARD_TIER,
    TRIVIAL_TIER,
    classify_thinking_tier,
)
from ..rag.prompts import MEMORY_STATUS_RESERVE_CHARS
from ..rag.schemas import RetrievalContext
from ..rag.service import remaining_token_capital
from ..rag.settings import RagSettings
from ..rag.turn import prepare_turn
from ..rag.vector_store import memory_count_for
from ..vault.agents import resolve_agent_note
from .config import ExperimentConfig
from .config import SYSTEM_1, SYSTEM_2
from .envelope import build_execution_envelope
from .logbook import _memory_callout
from .vault import vault_root

logger = logging.getLogger("talos.core.experiment.branching")


def _persist_branching(event: str, data: Dict[str, Any], *,
                       level: str = "info") -> None:
    """Write one counterfactual event without failing the run."""
    try:
        from ..telemetry import log_experiment

        log_experiment(event, data, level=level)
    except Exception:  # noqa: BLE001 — telemetry must never break a run
        logger.debug("could not persist branching telemetry", exc_info=True)


BASELINE = "Baseline"
BRANCH_A = "Branch_A"
BRANCH_B = "Branch_B"


class BranchingError(RuntimeError):
    """The experiment inputs or a provider reply are not usable."""


@dataclass(frozen=True)
class Completion:
    """One provider reply and its usage, as the orchestrator sees it."""

    text: str
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    reasoning: str = ""


Complete = Callable[[str, str, float], Completion]
ConsultMemory = Callable[..., RetrievalContext]
Embed = Callable[[str], Sequence[float]]


@dataclass(frozen=True)
class DialogueTurn:
    speaker: str
    text: str
    step: int
    kind: str = "agent"


@dataclass
class EnvironmentState:
    """Everything a fork must preserve: both views, the step, the event."""

    topic: str
    agent_a: str
    agent_b: str
    agent_a_history: List[DialogueTurn] = field(default_factory=list)
    agent_b_history: List[DialogueTurn] = field(default_factory=list)
    step: int = 0
    event: str = ""
    #: The exact pre-deliberation attitude state. It is part of the frozen
    #: snapshot, so both counterfactual branches compare against one baseline.
    pre_deliberation_survey: Dict[str, Any] = field(default_factory=dict)
    value_anchors: Dict[str, List[str]] = field(default_factory=dict)
    initial_reference_points: Dict[str, float] = field(default_factory=dict)
    attitude_instrument: Dict[str, Any] = field(default_factory=dict)

    def history_for(self, agent_id: str) -> List[DialogueTurn]:
        if agent_id == self.agent_a:
            return self.agent_a_history
        if agent_id == self.agent_b:
            return self.agent_b_history
        raise BranchingError(f"unknown agent {agent_id!r}")

    def append_turn(self, speaker: str, text: str) -> DialogueTurn:
        turn = DialogueTurn(speaker=speaker, text=text, step=self.step + 1)
        self.agent_a_history.append(turn)
        self.agent_b_history.append(turn)
        self.step += 1
        return turn

    def append_environment(self, text: str) -> DialogueTurn:
        turn = DialogueTurn(speaker="environment", text=text,
                            step=self.step, kind="environment")
        self.agent_a_history.append(turn)
        self.agent_b_history.append(turn)
        self.event = text
        return turn


@dataclass
class TurnRecord:
    branch_id: str
    step: int
    speaker: str
    utterance_text: str
    mode_used: str
    rag_chunks_retrieved: List[str]
    rag_reason: str
    token_capital_remaining: int
    memory: Dict[str, Any]
    rag_query: str
    rag_used: bool
    memory_count: Optional[int]
    rag_chunks: List[Dict[str, Any]]
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    elapsed_ms: int = 0
    deep_thought: Dict[str, Any] = field(default_factory=dict)
    execution_envelope: Dict[str, Any] = field(default_factory=dict)


def freeze_state(state: EnvironmentState) -> EnvironmentState:
    """A snapshot no later mutation can reach."""
    return copy.deepcopy(state)


def fork_state(state: EnvironmentState,
               ) -> Tuple[EnvironmentState, EnvironmentState]:
    """Two independent copies of a frozen snapshot."""
    return copy.deepcopy(state), copy.deepcopy(state)


def inject_event(state: EnvironmentState, text: str) -> None:
    """Add the branch's exogenous event to both agents' views."""
    state.append_environment(text)


def _format_turn(turn: DialogueTurn, index: int) -> str:
    speaker = "ENVIRONMENT" if turn.kind == "environment" \
        else turn.speaker.upper()
    return f"{index}. {speaker}: {turn.text}"


def _render_transcript(history: Sequence[DialogueTurn],
                       max_chars: int) -> str:
    """Most recent agent turns that fit the context budget."""
    agent_turns = [turn for turn in history if turn.kind == "agent"]
    if not agent_turns:
        return "(no turns yet)"
    chosen: List[str] = []
    used = 0
    for position in range(len(agent_turns) - 1, -1, -1):
        line = _format_turn(agent_turns[position], position + 1)
        if chosen and used + len(line) + 1 > max_chars:
            break
        chosen.append(line)
        used += len(line) + 1
    chosen.reverse()
    omitted = len(agent_turns) - len(chosen)
    prefix = f"[... {omitted} earlier turns omitted ...]\n" if omitted else ""
    return prefix + "\n".join(chosen)


def _last_incoming(state: EnvironmentState, speaker: str) -> str:
    for turn in reversed(state.history_for(speaker)):
        if turn.kind == "agent" and turn.speaker != speaker:
            return turn.text
    return ""


def build_turn_prompt(*, state: EnvironmentState, speaker: str,
                      agent_label: str, max_chars: int) -> str:
    parts = [f"[TOPIC]: {state.topic}"]
    if state.event:
        parts.append(f"[ENVIRONMENT EVENT]: {state.event}")
    parts.append("[DELIBERATION TRANSCRIPT]:")
    parts.append(_render_transcript(state.history_for(speaker), max_chars))
    parts.append(
        f"[INSTRUCTION]: You are {agent_label} ({speaker}). It is your "
        "turn. Respond directly to the most recent speaker, stay in "
        "character, and keep your reply to 2-4 short paragraphs.")
    return "\n\n".join(parts)


def _history_for_capital(history: Sequence[DialogueTurn],
                         ) -> List[Dict[str, str]]:
    return [{"role": "user", "content": turn.text} for turn in history]


def run_turn(
        state: EnvironmentState, speaker: str, *, branch_id: str,
        agent: Any, complete: Complete, consult_memory: ConsultMemory,
        settings: RagSettings, user_id: str, project_id: str,
        temperature: float, max_context_tokens: int = 2048,
        clock: Callable[[], float] = time.monotonic,
        experiment_config: Optional[ExperimentConfig] = None,
) -> TurnRecord:
    """One grounded reply, appended to the state and returned as a record."""
    config = experiment_config or ExperimentConfig()
    query_parts = [state.topic, state.event,
                   _last_incoming(state, speaker)]
    query = "\n\n".join(part for part in query_parts if part)
    history = state.history_for(speaker)
    draft_chars = max(400, max_context_tokens * 4
                      - len(agent.system_prompt) - 600)
    draft_prompt = build_turn_prompt(
        state=state, speaker=speaker, agent_label=agent.label,
        max_chars=draft_chars)
    forced = {
        "trivial": TRIVIAL_TIER,
        "standard": STANDARD_TIER,
        "deliberative": DELIBERATIVE_TIER,
    }.get(config.thinking_tier)
    policy = (DeepThoughtConfig.from_tier(
        forced or classify_thinking_tier(
            query, is_experiment=True))
        if config.deep_thought
        else DeepThoughtConfig.from_tier(TRIVIAL_TIER))
    capital_before = config.budget(remaining_token_capital(
        system_prompt=agent.system_prompt, message=draft_prompt,
        history=_history_for_capital(history),
        settings=settings, reserve_chars=MEMORY_STATUS_RESERVE_CHARS))
    memory_turn = prepare_turn(
        user_id=user_id, agent_id=speaker,
        system_prompt=agent.system_prompt, query=query,
        message=draft_prompt, history=_history_for_capital(history),
        token_capital=capital_before, allow_tool=False,
        settings=settings, consult_fn=consult_memory)
    trace = memory_turn.trace
    system_prompt = memory_turn.prompt
    if config.deep_thought:
        system_prompt = apply_protocol(
            system_prompt,
            language=resolve_prompt_language(agent.system_prompt),
            config=policy)

    max_chars = max(400, max_context_tokens * 4 - len(system_prompt) - 600)
    prompt = build_turn_prompt(
        state=state, speaker=speaker, agent_label=agent.label,
        max_chars=max_chars)
    capital = config.budget(remaining_token_capital(
        system_prompt=system_prompt, message=prompt,
        history=_history_for_capital(history), settings=settings))

    started = clock()
    completion = complete(system_prompt, prompt, temperature)
    elapsed_ms = int(round((clock() - started) * 1000))
    text = (completion.text or "").strip()
    if not text:
        raise BranchingError(f"empty reply from {speaker}")
    requested_mode = SYSTEM_2 if trace["used"] else SYSTEM_1
    mode_used = config.mode_for(requested=requested_mode)
    deep_thought = (deepthought_event(policy, completion.reasoning)
                    if policy.enabled else {})
    envelope = build_execution_envelope(
        agent_id=speaker,
        turn_index=state.step + 1,
        phase=branch_id,
        system_prompt=system_prompt,
        style_vector=getattr(agent, "style_vector", None),
        persona_anchor=getattr(agent, "persona_anchor", ""),
        dialogue_scenario=state.topic,
        retrieved_chunk_ids=[
            chunk["chunk_id"] for chunk in trace["chunks"]],
        model_id=str(getattr(agent, "model", "") or ""),
        temperature=temperature,
        cognitive_mode=mode_used,
        cognitive_budget=capital,
        rag_context_budget=int(trace.get("token_capital") or 0),
        thinking_budget_cap=int(policy.thinking_budget),
    )

    _persist_branching("token_capital_transition", {
        "branch_id": branch_id,
        "step": state.step + 1,
        "speaker": speaker,
        "capital_before": capital_before,
        "capital_after": capital,
        "mode_used": mode_used,
        "rag_used": bool(trace["used"]),
        "rag_reason": trace["reason"],
        "deep_thought": bool(deep_thought),
        "reasoning_tokens": (deep_thought or {}).get("reasoning_tokens", 0),
    })
    record = TurnRecord(
        branch_id=branch_id, step=state.step + 1, speaker=speaker,
        utterance_text=text,
        mode_used=mode_used,
        rag_chunks_retrieved=[chunk["chunk_id"]
                              for chunk in trace["chunks"]],
        rag_reason=trace["reason"],
        token_capital_remaining=capital,
        memory=trace,
        rag_query=trace["query"],
        rag_used=trace["used"],
        memory_count=trace["memory_count"],
        rag_chunks=trace["chunks"],
        prompt_tokens=completion.prompt_tokens,
        completion_tokens=completion.completion_tokens,
        elapsed_ms=elapsed_ms,
        deep_thought=deep_thought,
        execution_envelope=envelope.to_dict())
    state.append_turn(speaker, text)
    return record


def _mode_counts(records: Sequence[TurnRecord]) -> Dict[str, int]:
    counts = {SYSTEM_1: 0, SYSTEM_2: 0}
    for record in records:
        counts[record.mode_used] = counts.get(record.mode_used, 0) + 1
    return counts


def _token_totals(records: Sequence[TurnRecord]) -> Dict[str, Optional[int]]:
    prompt_tokens = [record.prompt_tokens for record in records]
    completion_tokens = [record.completion_tokens for record in records]
    return {
        "prompt_tokens": (None if any(value is None for value in prompt_tokens)
                          else sum(prompt_tokens)),  # type: ignore[arg-type]
        "completion_tokens": (
            None if any(value is None for value in completion_tokens)
            else sum(completion_tokens)),  # type: ignore[arg-type]
        "chars": sum(len(record.utterance_text) for record in records),
    }


def _state_digest(state: EnvironmentState) -> str:
    payload = {
        "step": state.step,
        "event": state.event,
        "a": [asdict(turn) for turn in state.agent_a_history],
        "b": [asdict(turn) for turn in state.agent_b_history],
        "pre_survey": state.pre_deliberation_survey,
        "value_anchors": state.value_anchors,
        "initial_reference_points": state.initial_reference_points,
        "attitude_instrument": state.attitude_instrument,
    }
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if not norm_a or not norm_b:
        return 0.0
    return max(-1.0, min(1.0, dot / (norm_a * norm_b)))


def divergence_series(texts_a: Sequence[str], texts_b: Sequence[str], *,
                      embed: Embed) -> List[Dict[str, Any]]:
    """Per-step semantic distance between the two trajectories."""
    series: List[Dict[str, Any]] = []
    for step, (text_a, text_b) in enumerate(zip(texts_a, texts_b), start=1):
        similarity = _cosine(embed(text_a), embed(text_b))
        series.append({
            "step": step,
            "a_chars": len(text_a),
            "b_chars": len(text_b),
            "similarity": round(similarity, 6),
            "divergence": round(1.0 - similarity, 6),
        })
    return series


def _agent_map(agents: Sequence[Any]) -> Dict[str, Any]:
    if len(agents) != 2:
        raise BranchingError("exactly two agents are required")
    return {agent.agent_id: agent for agent in agents}


def _agent_report(user_id: str, agent: Any,
                  vault_path: Optional[Path] = None) -> Dict[str, Any]:
    """The report's agent block: who spoke, from which note, with how much memory.

    Both lookups are fail-soft. A report still has to be written when an
    agent's note or store is unreadable; an empty note and an unknown count
    are the honest answers there.
    """
    try:
        note = resolve_agent_note(user_id, agent.agent_id,
                                  vault_path).note_path
        note_text = Path(note).as_posix()
    except Exception:  # noqa: BLE001 — a missing note must not fail a report
        note_text = ""
    try:
        count: Optional[int] = memory_count_for(user_id, agent.agent_id)
    except Exception:  # noqa: BLE001 — an unreadable store is not zero records
        count = None
    return {
        "label": agent.label,
        "model": agent.model,
        "agent_id": agent.agent_id,
        "note": note_text,
        "memory_count": count,
    }


def run_experiment(
        *,
        user_id: str, project_id: str, topic: str,
        agents: Sequence[Any],
        event_a: str, event_b: str,
        turns_per_agent: int = 3, branch_steps: int = 5,
        temperature: float = 0.0,
        settings: Optional[RagSettings] = None,
        complete_for: Callable[[Any], Complete],
        consult_memory: ConsultMemory,
        embed: Embed,
        max_context_tokens: int = 2048,
        clock: Callable[[], float] = time.monotonic,
        experiment_config: Optional[ExperimentConfig] = None,
        pre_deliberation_survey: Optional[Mapping[str, Any]] = None,
        value_anchors: Optional[Mapping[str, List[str]]] = None,
        initial_reference_points: Optional[Mapping[str, float]] = None,
        attitude_instrument: Optional[Mapping[str, Any]] = None,
        questionnaire_result: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Run baseline, freeze, fork, both branches, and assemble the report."""
    if turns_per_agent < 1 or branch_steps < 1:
        raise BranchingError("turns_per_agent and branch_steps must be >= 1")
    settings = settings or RagSettings.from_env()
    config = experiment_config or ExperimentConfig()
    by_id = _agent_map(agents)
    agent_a, agent_b = agents[0], agents[1]
    _persist_branching("counterfactual_branching_start", {
        "user_id": user_id,
        "project_id": project_id,
        "topic": topic[:200],
        "agents": [agent_a.agent_id, agent_b.agent_id],
        "turns_per_agent": turns_per_agent,
        "branch_steps": branch_steps,
        "temperature": temperature,
        "event_a": event_a[:240],
        "event_b": event_b[:240],
    })

    state = EnvironmentState(
        topic=topic, agent_a=agent_a.agent_id, agent_b=agent_b.agent_id,
        pre_deliberation_survey=dict(pre_deliberation_survey or {}),
        value_anchors={
            str(key): [str(item) for item in values]
            for key, values in (value_anchors or {}).items()},
        initial_reference_points={
            str(key): float(value)
            for key, value in (initial_reference_points or {}).items()},
        attitude_instrument=dict(attitude_instrument or {}))

    baseline: List[TurnRecord] = []
    for index in range(turns_per_agent * 2):
        speaker = agent_a.agent_id if index % 2 == 0 else agent_b.agent_id
        baseline.append(run_turn(
            state, speaker, branch_id=BASELINE, agent=by_id[speaker],
            complete=complete_for(by_id[speaker]),
            consult_memory=consult_memory, settings=settings,
            experiment_config=config,
            user_id=user_id, project_id=project_id,
            temperature=temperature,
            max_context_tokens=max_context_tokens, clock=clock))

    frozen = freeze_state(state)
    frozen_digest = _state_digest(frozen)
    branch_a_state, branch_b_state = fork_state(frozen)
    inject_event(branch_a_state, event_a)
    inject_event(branch_b_state, event_b)
    _persist_branching("t_freeze_fork", {
        "step": frozen.step,
        "history_digest": frozen_digest,
        "event_a": event_a[:240],
        "event_b": event_b[:240],
        "baseline_turns": len(baseline),
    })

    def run_branch(branch_state: EnvironmentState, branch_id: str,
                   ) -> List[TurnRecord]:
        records: List[TurnRecord] = []
        for index in range(branch_steps):
            speaker = (agent_a.agent_id if index % 2 == 0
                       else agent_b.agent_id)
            records.append(run_turn(
                branch_state, speaker, branch_id=branch_id,
                agent=by_id[speaker],
                complete=complete_for(by_id[speaker]),
                consult_memory=consult_memory, settings=settings,
                experiment_config=config,
                user_id=user_id, project_id=project_id,
                temperature=temperature,
                max_context_tokens=max_context_tokens, clock=clock))
        return records

    records_a = run_branch(branch_a_state, BRANCH_A)
    records_b = run_branch(branch_b_state, BRANCH_B)

    series = divergence_series(
        [record.utterance_text for record in records_a],
        [record.utterance_text for record in records_b],
        embed=embed)
    mean_divergence = (round(sum(item["divergence"] for item in series)
                             / len(series), 6) if series else 0.0)

    shared_ids = ({id(turn) for turn in branch_a_state.agent_a_history}
                  & {id(turn) for turn in branch_b_state.agent_a_history})
    events_a = [turn.text for turn in branch_a_state.agent_a_history
                if turn.kind == "environment"]
    events_b = [turn.text for turn in branch_b_state.agent_a_history
                if turn.kind == "environment"]
    pre_survey_isolated = (
        branch_a_state.pre_deliberation_survey
        is not branch_b_state.pre_deliberation_survey
        and branch_a_state.pre_deliberation_survey
        is not frozen.pre_deliberation_survey)
    isolation = {
        "frozen_unchanged": _state_digest(frozen) == frozen_digest,
        "distinct_histories": (
            branch_a_state.agent_a_history
            is not branch_b_state.agent_a_history
            and branch_a_state.agent_b_history
            is not branch_b_state.agent_b_history),
        "shared_turn_objects": len(shared_ids),
        "pre_survey_isolated": pre_survey_isolated,
        "events_scoped": events_a == [event_a] and events_b == [event_b],
    }
    isolation["isolation_verified"] = all([
        isolation["frozen_unchanged"],
        isolation["distinct_histories"],
        isolation["shared_turn_objects"] == 0,
        isolation["pre_survey_isolated"],
        isolation["events_scoped"],
    ])

    baseline_chunks = sorted({chunk_id for record in baseline
                              for chunk_id in record.rag_chunks_retrieved})
    report = {
        "schema": "branching_deliberation/v1",
        "topic": topic,
        "agents": {
            agent_a.agent_id: _agent_report(
                user_id, agent_a, vault_root(user_id, project_id)),
            agent_b.agent_id: _agent_report(
                user_id, agent_b, vault_root(user_id, project_id)),
        },
        "config": {
            "turns_per_agent": turns_per_agent,
            "baseline_turns": turns_per_agent * 2,
            "branch_steps": branch_steps,
            "temperature": temperature,
            "max_context_tokens": max_context_tokens,
            "event_a": event_a,
            "event_b": event_b,
            "rag": asdict(settings),
            "experiment_config": config.to_dict(),
        },
        "attitude_audit": {
            "instrument": state.attitude_instrument,
            "pre_deliberation_survey": state.pre_deliberation_survey,
            "value_anchors": state.value_anchors,
            "initial_reference_points": state.initial_reference_points,
            "questionnaire_result": dict(questionnaire_result or {}),
        },
        "freeze": {"step": frozen.step,
                   "history_digest": frozen_digest},
        "baseline": {
            "turns": [asdict(record) for record in baseline],
            "mode_counts": _mode_counts(baseline),
            "tokens": _token_totals(baseline),
            "rag_chunks": baseline_chunks,
        },
        "branches": {
            BRANCH_A: {
                "event": event_a,
                "turns": [asdict(record) for record in records_a],
                "mode_counts": _mode_counts(records_a),
                "tokens": _token_totals(records_a),
                "rag_chunks": sorted({chunk_id for record in records_a
                                      for chunk_id in
                                      record.rag_chunks_retrieved}),
            },
            BRANCH_B: {
                "event": event_b,
                "turns": [asdict(record) for record in records_b],
                "mode_counts": _mode_counts(records_b),
                "tokens": _token_totals(records_b),
                "rag_chunks": sorted({chunk_id for record in records_b
                                      for chunk_id in
                                      record.rag_chunks_retrieved}),
            },
        },
        "divergence": {
            "metric": "cosine_distance",
            "steps": series,
            "mean_divergence": mean_divergence,
        },
        "isolation": isolation,
    }
    _persist_branching("counterfactual_branching_complete", {
        "user_id": user_id,
        "project_id": project_id,
        "topic": topic[:200],
        "mean_divergence": mean_divergence,
        "baseline_mode_counts": _mode_counts(baseline),
        "branch_a_mode_counts": _mode_counts(records_a),
        "branch_b_mode_counts": _mode_counts(records_b),
        "isolation_verified": isolation["isolation_verified"],
        "shared_turn_objects": isolation["shared_turn_objects"],
        "baseline_turns": len(baseline),
        "branch_turns": len(records_a) + len(records_b),
    })
    return report


def _yes_no(value: Any) -> str:
    return "yes" if value else "no"


def _branch_number(branch_id: str) -> str:
    suffix = str(branch_id).rsplit("_", 1)[-1]
    return (suffix or str(branch_id)).lower()


def _memory_count_text(count: Optional[int]) -> str:
    if count is None:
        return "not counted"
    return "1 record" if count == 1 else f"{count} records"


def _turn_lines(turn: Dict[str, Any], index: int,
                labels: Dict[str, str]) -> List[str]:
    speaker = str(turn.get("speaker") or "unknown")
    lines = [f"### Turn {index} · {labels.get(speaker, speaker)}", "",
             str(turn.get("utterance_text") or ""), ""]
    memory = turn.get("memory")
    if isinstance(memory, dict):
        lines.extend([_memory_callout(memory), ""])
    tokens = f'{turn.get("prompt_tokens")}/{turn.get("completion_tokens")}'
    lines.extend([
        f"`mode={turn.get('mode_used')} · {turn.get('elapsed_ms', 0)} ms · "
        f"tokens {tokens}`",
        "",
    ])
    return lines


def _section_lines(heading: str, intro: Sequence[str],
                   turns: Sequence[Dict[str, Any]],
                   labels: Dict[str, str]) -> List[str]:
    lines: List[str] = [heading, ""]
    lines.extend(intro)
    if not turns:
        lines.extend(["No turns recorded.", ""])
    for index, turn in enumerate(turns, start=1):
        lines.extend(_turn_lines(turn, index, labels))
    return lines


def render_report_markdown(report: Dict[str, Any]) -> str:
    """The human-readable ``log.md`` for one branching report; pure.

    The report JSON stays the machine-readable record; this is the same
    per-turn audit the general runner writes, in the same callout language.
    """
    lines: List[str] = ["# Branching deliberation log", ""]
    lines.append(f"- **Topic:** {report.get('topic') or '—'}")
    if report.get("run_id"):
        generated = report.get("generated_at") or "unknown"
        lines.append(f"- **Run:** {report['run_id']} · generated {generated}")
    provider = (report.get("config") or {}).get("provider") or {}
    if provider:
        label = (provider.get("label") or provider.get("profile")
                 or provider.get("key_family") or "—")
        lines.append(
            f"- **Provider:** {label} · "
            f"{provider.get('base_url') or '—'} · default model "
            f"`{provider.get('default_model') or '—'}`")
    freeze = report.get("freeze") or {}
    if freeze:
        lines.append(f"- **Freeze:** step {freeze.get('step', '—')} · history "
                     f"digest `{freeze.get('history_digest') or ''}`")
    divergence = report.get("divergence") or {}
    if divergence.get("mean_divergence") is not None:
        lines.append(f"- **Mean divergence:** "
                     f"{divergence['mean_divergence']}")
    lines.append("")

    agents = report.get("agents") or {}
    if agents:
        lines.extend(["## Agents", "",
                      "| Agent | Label | Model | Note | Memory |",
                      "|---|---|---|---|---|"])
        for agent_id, agent in agents.items():
            agent = agent or {}
            lines.append(
                f"| `{agent_id}` | {agent.get('label') or agent_id} | "
                f"{agent.get('model') or '—'} | "
                f"{agent.get('note') or '—'} | "
                f"{_memory_count_text(agent.get('memory_count'))} |")
        lines.append("")

    labels = {agent_id: str((agent or {}).get("label") or agent_id)
              for agent_id, agent in agents.items()}

    baseline = report.get("baseline") or {}
    lines.extend(_section_lines("## Baseline", [], baseline.get("turns") or [],
                                labels))
    for branch_id, branch in (report.get("branches") or {}).items():
        branch = branch or {}
        lines.extend(_section_lines(
            f"## Branch {_branch_number(branch_id)}",
            [f"**Event:** {branch.get('event') or '—'}", ""],
            branch.get("turns") or [], labels))

    isolation = report.get("isolation") or {}
    if isolation:
        lines.extend([
            "## Isolation proof", "",
            f"- Frozen state unchanged: {_yes_no(isolation.get('frozen_unchanged'))}",
            f"- Distinct histories: {_yes_no(isolation.get('distinct_histories'))}",
            f"- Shared turn objects: {isolation.get('shared_turn_objects', 0)}",
            "- Events scoped to their branches: "
            f"{_yes_no(isolation.get('events_scoped'))}",
            f"- Isolation verified: {_yes_no(isolation.get('isolation_verified'))}",
            "",
        ])
    return "\n".join(lines)
