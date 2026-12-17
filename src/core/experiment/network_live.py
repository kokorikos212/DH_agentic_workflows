"""Live, provider-backed receiver turns for a network diffusion run.

The offline path in :mod:`network` is a graph preview. This module implements
the deliberative path: every scheduled edge invokes the **receiver** as a
persona. The receiver consults its own archive with the incoming claim as the
query, optionally receives the canonical
``[SYSTEM CONTEXT - RETRIEVED PERSONA BELIEFS]`` block, and writes an
evaluation, critique, endorsement or reframing. The reply becomes that
agent's current utterance and is carried into its next turn's history.

A send/no-send decision is still the seeded draw described in the original
experiment. The model decides how to answer, not whether the edge is used;
that keeps a live run reproducible and bounded while preserving the network
semantics. The Spy is never a recipient after the seed round, and no canary
preservation is requested. The stream emits the same ``turn`` and ``apopsis``
envelopes the multi-agent deliberation monitor renders.
"""

from __future__ import annotations

import hashlib
import logging
import threading
import time
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import (
    Any,
    Callable,
    Dict,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
)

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
    uses_greek_repetition_penalty,
)
from ..agent.persona_chat import PersonaUnavailable, resolve_chat_client
from ..agent.persona_prompt_compiler import (
    DELIBERATIVE_TIER,
    STANDARD_TIER,
    TRIVIAL_TIER,
    classify_thinking_tier,
)
from ..agent.turn_budget import TurnBudget, derive_max_tokens
from ..deliberation.assertion import ASSERTION_SCHEMA
from ..deliberation.prompts import PromptParseError
from ..deliberation.scheme import parse_deliberation_scheme
from ..deliberation.types import DeliberationScheme, SchemeParseError
from ..rag.ingest import IngestError, ingest_file
from ..rag.settings import RagSettings
from ..rag.turn import prepare_turn
from ..rag.vector_store import agent_has_memory, agent_store_path, get_store
from .assertion import (
    ASSERTION_ENVELOPE_TOKENS,
    ASSERTION_RETURN_SUFFIX,
    build_assertion_correction_prompt,
    build_assertion_repair_prompt,
    build_reaction_prompt,
    parse_reaction_assertion,
    plain_text_assertion,
)
from .attitude import (
    AttitudeError,
    AttitudeInstrument,
    AttitudeVector,
    build_attitude_prompt,
    build_value_anchor_query,
    compute_questionnaire_result,
    default_attitude_instrument,
    extract_value_anchors,
    parse_attitude_response,
)
from .branching import SYSTEM_1, SYSTEM_2
from .config import ExperimentConfig
from .envelope import build_execution_envelope
from .prospect import prospect_diagnostics
from .quality import (
    canary_survival_rate,
    compute_dqi_components,
    deliberative_quality_score,
    style_diversity_from_vectors,
)
from .network import (
    DEFAULT_LIVE_SCHEME,
    NETWORKS_DIR,
    AgentRef,
    DiffusionCancelled,
    NetworkExperimentError,
    PreparedNetworkExperiment,
    build_network_experiment,
    diffusion_extra_sources,
    finalize_network_experiment,
    network_apopsis_snapshot,
    network_apopsis_summary,
    network_log_relative_path,
    run_diffusion,
)

DEFAULT_NETWORK_SCHEME = DEFAULT_LIVE_SCHEME

#: vLLM sampling parameter for the lab's Qwen deployments.  At
#: temperature 0 the receiver copied the previous turn's syntax almost
#: verbatim; a small penalty breaks that cross-turn mode collapse.  It is
#: only sent for that model id, because a public OpenAI-compatible provider
#: may reject an unknown request field.
#: Greek inflection repeats suffixes that a high penalty punishes, pushing the
#: sampler toward foreign synonyms. 1.06 keeps that in check; English diffusion
#: keeps the previously tuned 1.12.
NETWORK_REPETITION_PENALTY = 1.06
NETWORK_REPETITION_PENALTY_EN = 1.12

logger = logging.getLogger(__name__)

#: The corpus keeps one validated per-persona RAG payload for most library
#: agents. When a sampled agent has not been ingested yet, the live preflight
#: can seed that archive on demand instead of only warning.
_CORPUS_RAG_DIR = (
    Path(__file__).resolve().parents[3]
    / "data" / "parliament_corpus" / "personas" / "rag" / "personas")

#: Embedded Qdrant stores have a process-wide registry with its own lock, but
#: opening many stores or triggering an on-demand archive ingest concurrently
#: from several live runs still thrashes CPU/memory. Serialize every
#: participant store open/ingest path through this re-entrant lock; the
#: registry cache still makes later runs cheap.
_STORE_INIT_LOCK = threading.RLock()


def memory_ready_agent_ids(user_id: str) -> set[str]:
    """Agent ids whose archive has records, without opening every store.

    A non-empty stance archive is the filesystem-only readiness marker;
    ``agent_has_memory`` falls back to a count only when a store has none.
    The topology demos use this set so the RDF preview and the live run
    sample one roster.
    """
    from ..agent.identity import agent_library_dir

    root = agent_library_dir(user_id)
    if not root.is_dir():
        return set()
    ready: set[str] = set()
    entries = sorted(root.iterdir(), key=lambda item: item.name)
    with _STORE_INIT_LOCK:
        for entry in entries:
            if not entry.is_dir():
                continue
            try:
                if agent_has_memory(user_id, entry.name):
                    ready.add(entry.name)
            except Exception:  # noqa: BLE001 — unreadable archive not ready
                continue
    return ready


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace(
        "+00:00", "Z")


@dataclass(frozen=True)
class _Completion:
    """One provider reply plus the signals the turn record must retain."""

    text: str
    ms: float
    finish_reason: str = ""
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    total_tokens: Optional[int] = None
    reasoning: str = ""
    reasoning_tokens: int = 0


def _sum_usage(*completions: _Completion) -> Dict[str, Optional[int]]:
    """Sum token usage across a turn's provider calls, or report unknown."""
    usage: Dict[str, Optional[int]] = {}
    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
        values = [getattr(completion, key) for completion in completions]
        usage[key] = (None if any(value is None for value in values)
                      else sum(values))  # type: ignore[arg-type]
    return usage


def _response_format_unsupported(exc: Exception) -> bool:
    """True when a provider rejected JSON mode as an unknown request field."""
    status = getattr(exc, "status_code", None)
    message = str(exc).casefold()
    return status == 400 and (
        "response_format" in message
        or "json_object" in message
        or "json mode" in message)


class LivePassageFactory:
    """Run one receiver deliberation per scheduled network edge.

    The diffusion core calls :meth:`react` with the incoming claim. The
    receiver's archive is consulted directly, its retrieved records are
    injected into the system prompt, and its conversation history is carried
    from one incoming claim to the next.
    """

    def __init__(
        self,
        *,
        user_id: str,
        vault: Path,
        scheme: DeliberationScheme,
        scheme_path: str,
        seed_passage: str,
        canary_phrase: str,
        max_chars: int,
        max_output_tokens: Optional[int] = None,
        agents_by_id: Mapping[str, AgentRef],
        memory_enabled: bool = True,
        temperature: Optional[float] = None,
        settings: Optional[RagSettings] = None,
        consult_fn: Optional[Any] = None,
        corpus_rag_dir: Optional[Path] = None,
        experiment_config: Optional[ExperimentConfig] = None,
    ) -> None:
        self.experiment_config = experiment_config or ExperimentConfig()
        self.user_id = user_id
        self.vault = Path(vault)
        self.scheme = scheme
        self.scheme_path = scheme_path
        self.seed_passage = seed_passage
        self.canary_phrase = canary_phrase
        self.max_chars = int(max_chars)
        # One run-level budget, derived from the visible ceiling unless the
        # caller set an explicit token cap. A persona note may tighten this
        # budget but never loosen it, so a long-winded note cannot recreate
        # the token/character mismatch this budget exists to remove.
        self.max_output_tokens = (
            int(max_output_tokens) if max_output_tokens is not None else None)
        # The JSON envelope around the claim costs a few dozen tokens. Reserve
        # them only when the cap is derived; an explicit run cap is the
        # experiment's own decision and is used as given.
        derived_tokens = (
            int(self.max_output_tokens) if self.max_output_tokens is not None
            else derive_max_tokens(self.max_chars) + ASSERTION_ENVELOPE_TOKENS)
        self.default_budget = TurnBudget.for_chars(
            self.max_chars, max_tokens=derived_tokens)
        self._budgets: Dict[int, TurnBudget] = {}
        self.agents_by_id = dict(agents_by_id)
        self.memory_enabled = bool(memory_enabled)
        self.temperature = temperature
        if settings is None:
            try:
                settings = RagSettings.from_env()
            except Exception:  # noqa: BLE001 — memory must not stop a run
                settings = RagSettings()
        if not self.memory_enabled:
            settings = replace(settings, enabled=False)
        self.settings = settings
        # Injectable for tests; production passes the canonical gate through
        # ``prepare_turn`` so the experiment, chat and runner share one memory
        # orchestration path.
        self._consult_fn = consult_fn
        self.corpus_rag_dir = (
            Path(corpus_rag_dir) if corpus_rag_dir is not None
            else _CORPUS_RAG_DIR)
        self._clients: Dict[str, Any] = {}
        # One conversation per receiver: earlier claims and this agent's own
        # replies. It is what lets a persona advance its argument instead of
        # repeating its first reaction.
        self._history: Dict[str, List[Dict[str, str]]] = {}
        self._duration_ms: Dict[Tuple[str, int], float] = {}
        self._memory: Dict[Tuple[str, int], Dict[str, Any]] = {}
        self.provider_calls = 0

    # ── the diffusion core's pairwise-edge hook ─────────────────────────────

    def budget_for(self, agent: AgentRef) -> TurnBudget:
        """The turn budget for *agent*, with the run-level cap winning.

        An explicit run ``max_output_tokens`` is the experiment's decision and
        applies uniformly. When the cap is derived from ``max_chars``, a
        persona note may set a tighter cap, but never a looser one.
        """
        tokens = self.default_budget.max_tokens
        if self.max_output_tokens is None and agent.max_tokens is not None:
            tokens = min(tokens, int(agent.max_tokens))
        if tokens == self.default_budget.max_tokens:
            return self.default_budget
        budget = self._budgets.get(tokens)
        if budget is None:
            budget = TurnBudget.for_chars(self.max_chars, max_tokens=tokens)
            self._budgets[tokens] = budget
        return budget

    def survey(
        self,
        *,
        agent: AgentRef,
        stage: str,
        instrument: AttitudeInstrument,
        topic: str,
        language: str,
        value_anchors: Sequence[str] = (),
    ) -> Tuple[AttitudeVector, List[str], Any]:
        """One pre/post attitude questionnaire for *agent*."""
        activation = (
            "Activate the persona's two or three core political values for "
            "the experiment topic. This is an internal value-activation step.")
        memory_turn = prepare_turn(
            user_id=self.user_id,
            agent_id=agent.agent_id,
            system_prompt=agent.system_prompt,
            query=build_value_anchor_query(topic),
            message=activation,
            history=(),
            allow_tool=False,
            settings=self.settings,
            consult_fn=self._consult_fn,
            citation_guidance=False,
        )
        anchors = list(value_anchors) or extract_value_anchors(
            memory_turn.trace)
        prompt = build_attitude_prompt(
            instrument=instrument, stage=stage, agent_label=agent.label,
            topic=topic, language=language, value_anchors=anchors)

        def call(text: str) -> str:
            completion = self._complete(
                agent, system_prompt=memory_turn.prompt, prompt=text,
                history=(), max_tokens=900, json_mode=True,
                deepthought=None)
            self.provider_calls += 1
            return completion.text

        first = call(prompt)
        try:
            vector = parse_attitude_response(
                first, instrument=instrument, stage=stage)
        except AttitudeError as first_error:
            repair = (
                f"{prompt}\n\nYour previous reply was not a valid instrument "
                f"JSON object: {first_error}. Return exactly one JSON object "
                "with scores and rationales for every axis.")
            second = call(repair)
            try:
                vector = parse_attitude_response(
                    second, instrument=instrument, stage=stage)
            except AttitudeError as second_error:
                raise AttitudeError(
                    f"{stage}-survey for {agent.agent_id} remained unusable "
                    f"after one repair: {second_error}") from first_error
        return vector, anchors, memory_turn

    def react(
        self,
        *,
        sender: str,
        recipient: str,
        round_number: int,
        incoming: str,
        messages: Sequence[Mapping[str, Any]],
    ) -> Dict[str, Any]:
        """One receiver deliberative turn for one scheduled edge.

        The receiver is the agent whose archive is consulted and whose
        persona writes the reply. The lookup query is the incoming claim,
        exactly as the network diffusion spec requires.
        """
        receiver = self.agents_by_id.get(recipient)
        if receiver is None:
            raise NetworkExperimentError(
                f"no persona is available for network node {recipient!r}")
        sender_agent = self.agents_by_id.get(sender)
        sender_label = (sender_agent.label if sender_agent is not None
                        else sender)
        round_number = int(round_number)
        incoming = str(incoming or "").strip()
        if not incoming:
            raise NetworkExperimentError(
                f"empty incoming claim for {recipient!r}")
        history = list(self._history.get(recipient, []))
        move, target_concept = self.round_move(round_number)
        prompt = build_reaction_prompt(
            agent_label=receiver.label,
            sender_label=sender_label,
            round_number=round_number,
            move=move,
            target_concept=target_concept,
            incoming=incoming,
            max_chars=self.max_chars,
        )
        # This is the same orchestration the chat, the standard experiment
        # runner and branching use: prepare_turn owns the token budget, the
        # retrieval gate, the memory block and the full trace. The network
        # supplies only its mode prompt and the incoming claim as the query.
        # The assertion carries evidence ids itself, so the memory status
        # does not ask for inline [chunk] citations.
        memory_turn = prepare_turn(
            user_id=self.user_id,
            agent_id=recipient,
            system_prompt=receiver.system_prompt,
            query=incoming,
            message=prompt,
            history=history,
            allow_tool=False,
            settings=self.settings,
            consult_fn=self._consult_fn,
            citation_guidance=False,
        )
        trace = memory_turn.trace
        forced = {
            "trivial": TRIVIAL_TIER,
            "standard": STANDARD_TIER,
            "deliberative": DELIBERATIVE_TIER,
        }.get(self.experiment_config.thinking_tier)
        if self.experiment_config.deep_thought:
            turn_policy = DeepThoughtConfig.from_tier(
                forced or classify_thinking_tier(
                    prompt, is_experiment=True))
        else:
            turn_policy = DeepThoughtConfig.from_tier(TRIVIAL_TIER)
        system_prompt = apply_protocol(
            memory_turn.prompt,
            language=resolve_prompt_language(receiver.system_prompt),
            config=turn_policy)
        budget = self.budget_for(receiver)
        chunk_ids = tuple(
            str(chunk.get("chunk_id") or "")
            for chunk in (trace.get("chunks") or [])
            if str(chunk.get("chunk_id") or "").strip())
        # The contract is turn-local, so the persona system prompt stays
        # stable. Placing it at the end of the user turn makes it the last
        # instruction the model reads, after the claim and the round move.
        # The prose output contract goes before the final JSON reminder: a
        # persona model follows the last instruction, and with the contract
        # last it reliably answered in prose and skipped the assertion.
        turn_prompt = (
            prompt.rstrip() + "\n\n" + budget.contract()
            + ASSERTION_RETURN_SUFFIX)
        completions: List[_Completion] = []
        repair: List[str] = []
        repair_error = ""

        def call(user_prompt: str,
                 seed_override: Optional[int] = None) -> str:
            completion = self._complete(
                receiver, system_prompt=system_prompt,
                prompt=user_prompt, history=history,
                max_tokens=budget.max_tokens, json_mode=True,
                seed_override=seed_override,
                deepthought=turn_policy)
            completions.append(completion)
            return completion.text

        first_text = call(turn_prompt)
        text = first_text
        try:
            assertion = parse_reaction_assertion(
                first_text, allowed_evidence_ids=chunk_ids)
        except PromptParseError as exc:
            # A JSON object was present but unusable. Ask exactly once for
            # the same content in the schema; a second failure keeps the
            # provider's own text rather than inventing a claim.
            repair.append("format")
            logger.warning(
                "[network] unusable assertion for %s: %s", recipient, exc)
            try:
                corrected_text = call(
                    build_assertion_correction_prompt(first_text))
            except NetworkExperimentError as exc:
                repair_error = str(exc)
                assertion = plain_text_assertion(first_text)
            else:
                text = corrected_text
                try:
                    assertion = parse_reaction_assertion(
                        corrected_text, allowed_evidence_ids=chunk_ids)
                except PromptParseError as second:
                    repair_error = str(second) or "unusable assertion"
                    assertion = plain_text_assertion(first_text)

        # Greek-native claim guard: one deterministic retry when the public
        # claim carries foreign lowercase Latin words. The retry is kept only
        # when it does not increase the bleed.
        if resolve_prompt_language(receiver.system_prompt) == "el":
            bleed = foreign_script_words(assertion.claim)
            if bleed:
                try:
                    retry_text = call(
                        turn_prompt,
                        seed_override=retry_seed(
                            getattr(receiver, "seed", None), 1))
                except NetworkExperimentError as exc:
                    retry_text = ""
                    logger.warning(
                        "[network] Greek retry failed for %s: %s",
                        recipient, exc)
                if retry_text:
                    try:
                        retry_assertion = parse_reaction_assertion(
                            retry_text, allowed_evidence_ids=chunk_ids)
                    except PromptParseError:
                        retry_assertion = None
                    if retry_assertion is not None:
                        retry_bleed = foreign_script_words(
                            retry_assertion.claim)
                        if len(retry_bleed) <= len(bleed):
                            repair.append("language")
                            text = retry_text
                            assertion = retry_assertion
                            if retry_bleed:
                                logger.warning(
                                    "[network] Greek bleed survived one "
                                    "retry for %s: %s", recipient,
                                    ", ".join(retry_bleed[:8]))

        clean_claim = strip_chunk_ids(assertion.claim)
        if clean_claim != assertion.claim:
            assertion = replace(assertion, claim=clean_claim)
        claim = assertion.claim
        reasons = budget.repair_reasons(
            claim, "" if assertion.structured else completions[-1].finish_reason)
        if reasons:
            # A cut assertion becomes the next agent's incoming claim, so
            # repair it once before it is committed. A failed repair does not
            # lose the turn: the fallback bounds the claim and records it.
            repair.extend(reasons)
            # Even an unstructured first reply is repaired into the schema:
            # this is the one chance to recover the agent's relation/aspect
            # before the turn is committed as a neutral fallback.
            repair_prompt = build_assertion_repair_prompt(
                text, budget=budget, context=prompt)
            try:
                repaired_text = call(repair_prompt)
            except NetworkExperimentError as exc:
                repair_error = str(exc)
                logger.warning(
                    "[network] assertion repair failed for %s: %s",
                    recipient, exc)
            else:
                text = repaired_text
                try:
                    assertion = parse_reaction_assertion(
                        repaired_text, allowed_evidence_ids=chunk_ids)
                except PromptParseError as exc:
                    repair_error = str(exc) or "unusable assertion"
                    logger.warning(
                        "[network] repaired assertion still unusable for %s: "
                        "%s", recipient, exc)

        finish_reason = completions[-1].finish_reason
        final_reasons = budget.repair_reasons(
            assertion.claim,
            "" if assertion.structured else finish_reason)
        truncated = bool(final_reasons)
        claim = (budget.bound(assertion.claim)
                 if truncated else assertion.claim)
        if not claim:
            raise NetworkExperimentError(
                f"provider returned an empty reaction for {recipient}")
        # The history the agent keeps includes its own earlier arguments, so
        # its next reaction can advance rather than repeat them.
        self._history[recipient] = (
            history + [
                {"role": "user",
                 "content": f"{sender_label} says: {incoming}"},
                {"role": "assistant", "content": claim},
            ]
        )[-12:]
        chunks = list(trace.get("chunks") or [])
        rag = {
            "used": bool(trace.get("used")),
            "reason": str(trace.get("reason") or ""),
            "chunk_ids": [str(chunk.get("chunk_id") or "")
                          for chunk in chunks
                          if str(chunk.get("chunk_id") or "").strip()],
            "elapsed_ms": int(trace.get("elapsed_ms") or 0),
            "memory_count": trace.get("memory_count"),
            "query": str(trace.get("query") or incoming),
            "effective_query": str(trace.get("effective_query") or ""),
            "query_inherited": bool(trace.get("query_inherited")),
            "token_capital": trace.get("token_capital"),
        }
        key = (recipient, round_number)
        self._memory[key] = trace
        attempts = len(completions)
        self.provider_calls += attempts
        reasoning = "\n\n".join(
            part for part in (item.reasoning for item in completions) if part)
        deep_thought = (deepthought_event(
            turn_policy, reasoning,
            reasoning_tokens=sum(item.reasoning_tokens
                                 for item in completions))
            if turn_policy.enabled else None)
        _client, model_id = self._client_for(receiver)
        language = resolve_prompt_language(receiver.system_prompt)
        repetition = None
        if uses_greek_repetition_penalty(model_id):
            repetition = (NETWORK_REPETITION_PENALTY if language == "el"
                          else NETWORK_REPETITION_PENALTY_EN)
        capital = int(trace.get("token_capital") or 0)
        envelope = build_execution_envelope(
            agent_id=recipient,
            phase=("seed_reaction" if round_number == 0 else "reaction"),
            system_prompt=system_prompt,
            style_vector=receiver.style_vector,
            persona_anchor=receiver.persona_anchor,
            dialogue_scenario=self.seed_passage,
            retrieved_chunk_ids=chunk_ids,
            model_id=model_id,
            temperature=(self.temperature
                         if self.temperature is not None
                         else receiver.temperature),
            repetition_penalty=repetition,
            cognitive_mode=self.experiment_config.mode_for(),
            cognitive_budget=(self.experiment_config.budget(capital)
                              if capital else
                              self.experiment_config.initial_token_capital),
            rag_context_budget=capital,
            thinking_budget_cap=int(turn_policy.thinking_budget),
        )
        return {
            "text": claim,
            "execution_envelope": envelope.to_dict(),
            "relation": assertion.relation,
            "aspect": assertion.aspect,
            "stance": assertion.stance,
            "assertion": assertion.summary(),
            "evidence_ids": list(assertion.evidence_ids),
            "rejected_evidence_ids": list(assertion.rejected_evidence_ids),
            "rag": rag,
            "trace": trace,
            "experiment_config": self.experiment_config.to_dict(),
            **({"deep_thought": deep_thought} if deep_thought else {}),
            "cognitive_mode": self.experiment_config.mode_for(),
            "duration_ms": round(sum(item.ms for item in completions), 1),
            "truncated": truncated,
            "finish_reason": finish_reason,
            "repair": "+".join(dict.fromkeys(repair)),
            "repair_error": repair_error,
            "attempts": attempts,
            "max_tokens": budget.max_tokens,
            "output_contract_sha256": budget.contract_sha256,
            "usage": _sum_usage(*completions),
        }

    def memory_for(self, recipient: str,
                   round_number: int) -> Optional[Dict[str, Any]]:
        """The retrieval context used for one receiver's edge turn."""
        return self._memory.get((recipient, int(round_number)))

    def ensure_archive(self, agent: AgentRef) -> str:
        """Make one sampled persona's archive usable, ingesting if needed.

        Returns a human-readable status line for the start event. A missing
        archive is seeded from the validated corpus payload for that exact
        agent id. The merge is idempotent and per-agent, so repeating it on a
        later run is a no-op. No other persona's records enter this store.
        """
        path = agent_store_path(self.user_id, agent.agent_id)
        # Serialize store opening/ingest across concurrent runs. RLock lets
        # the nested ``get_store`` registry lock and re-entrant readiness
        # scan share the same caller without deadlocking.
        with _STORE_INIT_LOCK:
            try:
                if path.exists() and get_store(path).has_memory(
                        agent.agent_id):
                    return ""
            except Exception:  # noqa: BLE001 — fall through to the corpus
                pass
            corpus = self.corpus_rag_dir / f"{agent.agent_id}.json"
            if not corpus.is_file():
                return (f"rag_empty: {agent.agent_id} has 0 chunks "
                        f"(no store at {path}; no corpus payload at {corpus})")
            try:
                ingest_file(
                    user_id=self.user_id,
                    path=corpus,
                    source="parliament-plenary",
                    mode="merge",
                    settings=self.settings,
                )
            except (IngestError, OSError, ValueError) as exc:
                return (f"rag_ingest_failed: {agent.agent_id}: "
                        f"{type(exc).__name__}: {exc}")
            except Exception as exc:  # noqa: BLE001 — memory seed is not fatal
                return (f"rag_ingest_failed: {agent.agent_id}: "
                        f"{type(exc).__name__}: {exc}")
            try:
                count = (get_store(path).count(agent.agent_id)
                         if path.exists() else 0)
            except Exception:  # noqa: BLE001 — report the write, not read
                count = 0
            if count:
                return (f"rag_ingested: {agent.agent_id}: {count} chunks "
                        f"from {corpus.name}")
            return f"rag_empty: {agent.agent_id} still has 0 chunks at {path}"

    def preflight_memory(self, agents: Sequence[AgentRef]) -> List[str]:
        """Ensure every sampled persona's archive and return clear warnings."""
        warnings: List[str] = []
        if not self.settings.enabled:
            warnings.append(
                "rag disabled: every turn will report reason='disabled'")
            return warnings
        for agent in agents:
            try:
                note = self.ensure_archive(agent)
                if note:
                    warnings.append(note)
            except Exception as exc:  # noqa: BLE001 — diagnostics only
                warnings.append(
                    f"rag_unavailable: {agent.agent_id}: "
                    f"{type(exc).__name__}: {exc}")
        return warnings

    # ── provider ────────────────────────────────────────────────────────────

    def _client_for(self, agent: AgentRef) -> Tuple[Any, str]:
        requested = agent.model or "default"
        cached = self._clients.get(requested)
        if cached is not None:
            return cached
        try:
            client, model = resolve_chat_client(self.user_id, requested)
        except PersonaUnavailable as exc:
            raise NetworkExperimentError(str(exc)) from exc
        self._clients[requested] = (client, model)
        return client, model

    def _complete(
        self,
        agent: AgentRef,
        *,
        system_prompt: str,
        prompt: str,
        history: Sequence[Mapping[str, str]],
        max_tokens: int,
        json_mode: bool = False,
        seed_override: Optional[int] = None,
        deepthought: Optional[DeepThoughtConfig] = None,
    ) -> _Completion:
        client, model = self._client_for(agent)
        messages = [
            {"role": "system", "content": system_prompt},
            *[dict(message) for message in history],
            {"role": "user", "content": prompt},
        ]
        # The visible output contract keeps the claim short; the provider cap
        # must additionally cover the private DeepThought trace, so the
        # reasoning budget is a floor on max_tokens, never a second contract.
        # An explicit run-level max_output_tokens is the experiment's own
        # decision and is used as given. The DeepThought floor applies only
        # when the budget was derived from max_chars.
        request_tokens = int(max_tokens)
        if (deepthought is not None and deepthought.enabled
                and self.max_output_tokens is None):
            request_tokens = max(request_tokens, int(deepthought.max_tokens))
        kwargs: Dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": False,
            # The turn budget is the only visible token cap. A persona note's
            # max_tokens may tighten it in ``budget_for``; it never bypasses
            # the run-level value here.
            "max_tokens": request_tokens,
        }
        if deepthought is not None and deepthought.enabled:
            for key, value in deepthought.request_kwargs().items():
                if key == "max_tokens":
                    continue
                existing = kwargs.get(key)
                if isinstance(value, dict) and isinstance(existing, dict):
                    kwargs[key] = {**value, **existing}
                else:
                    kwargs[key] = value
        if json_mode:
            # The lab's vLLM and the common OpenAI-compatible providers
            # support this. A provider that does not is retried once without
            # it below, so an unsupported field never fails a turn.
            kwargs["response_format"] = {"type": "json_object"}
        temperature = (self.temperature
                       if self.temperature is not None
                       else agent.temperature)
        if temperature is not None:
            kwargs["temperature"] = temperature
        for key in ("top_p", "seed"):
            value = getattr(agent, key, None)
            if value is not None:
                kwargs[key] = value
        if seed_override is not None:
            kwargs["seed"] = int(seed_override)
        if uses_greek_repetition_penalty(model):
            # Sent through extra_body so the OpenAI SDK forwards it to vLLM;
            # profile defaults (chat_template_kwargs) are merged underneath.
            penalty = (NETWORK_REPETITION_PENALTY
                       if resolve_prompt_language(system_prompt) == "el"
                       else NETWORK_REPETITION_PENALTY_EN)
            extra = dict(kwargs.get("extra_body") or {})
            extra["repetition_penalty"] = penalty
            kwargs["extra_body"] = extra
        def complete_once() -> Tuple[Any, str, str, str]:
            response = create_completion(client, kwargs)
            choice = response.choices[0]
            message = choice.message
            visible, reasoning = extract_message_reasoning(
                message, getattr(message, "content", None))
            return (
                response,
                visible.strip(),
                str(getattr(choice, "finish_reason", "") or ""),
                reasoning,
            )

        started = time.monotonic()
        try:
            response, content, finish_reason, reasoning = complete_once()
        except Exception as exc:  # noqa: BLE001 — reported on the stream
            if json_mode and _response_format_unsupported(exc):
                logger.warning(
                    "[network] %s rejected JSON mode; retrying without "
                    "response_format: %s", agent.agent_id, exc)
                kwargs.pop("response_format", None)
                try:
                    response, content, finish_reason, reasoning = complete_once()
                except Exception as second:
                    raise NetworkExperimentError(
                        f"provider call for {agent.agent_id} failed: "
                        f"{type(second).__name__}: {second}") from second
            else:
                raise NetworkExperimentError(
                    f"provider call for {agent.agent_id} failed: "
                    f"{type(exc).__name__}: {exc}") from exc
        elapsed_ms = (time.monotonic() - started) * 1000.0
        if (not content and reasoning and deepthought is not None
                and deepthought.enabled):
            # The trace consumed its ceiling. Answer directly with the
            # reserved visible budget; otherwise give it a doubled retry.
            spent = estimate_reasoning_tokens(reasoning)
            if (deepthought.thinking_budget > 0
                    and spent >= deepthought.thinking_budget):
                retry_kwargs = direct_answer_kwargs(
                    kwargs,
                    reserve_tokens=max(450, deepthought.reserve_tokens))
                retry_kwargs["messages"] = force_direct_answer(
                    kwargs["messages"],
                    resolve_prompt_language(system_prompt))
            else:
                retry_kwargs = dict(kwargs)
                retry_kwargs["max_tokens"] = max(
                    int(kwargs.get("max_tokens") or 0) * 2,
                    int(deepthought.max_tokens) * 2, 4096)
            retry_started = time.monotonic()
            response = create_completion(client, retry_kwargs)
            choice = response.choices[0]
            retry_message = choice.message
            retry_content, retry_reasoning = extract_message_reasoning(
                retry_message, getattr(retry_message, "content", None))
            content = retry_content.strip()
            finish_reason = str(
                getattr(choice, "finish_reason", "") or "")
            elapsed_ms += (time.monotonic() - retry_started) * 1000.0
            reasoning = combine_reasoning(reasoning, retry_reasoning)
        if not content:
            raise NetworkExperimentError(
                f"provider returned an empty reaction for {agent.agent_id}")
        usage = getattr(response, "usage", None)
        return _Completion(
            text=content,
            ms=elapsed_ms,
            finish_reason=finish_reason,
            prompt_tokens=getattr(usage, "prompt_tokens", None),
            completion_tokens=getattr(usage, "completion_tokens", None),
            total_tokens=getattr(usage, "total_tokens", None),
            reasoning=reasoning,
            reasoning_tokens=estimate_reasoning_tokens(reasoning),
        )

    # ── prompt construction ─────────────────────────────────────────────────

    def round_move(self, round_number: int) -> tuple[str, str]:
        if round_number <= 0:
            return "Seed reaction", "the seed claim"
        turns = self.scheme.turns
        turn = turns[(round_number - 1) % len(turns)]
        return turn.move, turn.target_concept

#: Written only when the studio's prefilled default scheme is absent from the
#: active vault (each project owns its own vault). Existing files, including
#: the authored duet scheme in another project, are never overwritten.
DEFAULT_NETWORK_SCHEME_NOTE = """\
# Network diffusion scheme

The network runner reads each round's move and target concept from this table.
The Persona column is not used: every receiver reacts as itself. Edit a row's
move or target to change how the agents frame that round.

| Turn | Persona | Dialectical Move | Target Concept | Primary Ontology Link |
| --- | --- | --- | --- | --- |
| 1 | network_agent | Opening: the proposal | the proposal and who carries it | ibis:Position |
| 2 | network_agent | Response: cost and evidence | the cost and the evidence | ibis:respondsTo |
| 3 | network_agent | Closing: remedy and mandate | the remedy and the mandate | ibis:Position |
"""


def ensure_network_scheme(
    vault: Path, scheme: str,
) -> tuple[DeliberationScheme, str]:
    """Parse the scheme, creating the prefilled default when it is absent.

    A project's vault is self-contained, so switching from the project that
    authored ``duet_scheme.md`` to another project leaves the prefilled path
    missing. The default note is safe to create: it contains generic moves and
    no personas, and an existing note is never overwritten. A non-default path
    is still an explicit error when absent.
    """
    raw = str(scheme or "").strip() or DEFAULT_NETWORK_SCHEME
    vault_root = Path(vault).resolve()
    default_path = (vault_root / DEFAULT_NETWORK_SCHEME).resolve()
    literal = Path(raw)
    try:
        requested = (literal if literal.is_absolute()
                     else vault_root / literal).resolve()
    except (OSError, ValueError) as exc:
        raise NetworkExperimentError(
            f"scheme note {raw!r} is not usable: {exc}") from exc
    if requested == default_path and not requested.exists():
        try:
            requested.parent.mkdir(parents=True, exist_ok=True)
            requested.write_text(
                DEFAULT_NETWORK_SCHEME_NOTE, encoding="utf-8")
        except OSError as exc:
            raise NetworkExperimentError(
                f"the default scheme note could not be created: {exc}"
            ) from exc
    return load_network_scheme(vault, scheme)


def load_network_scheme(vault: Path, scheme: str) -> tuple[DeliberationScheme, str]:
    """Resolve and parse the scheme note the live run is prefilled with.

    The note only supplies the round moves and target concepts; the network
    topology remains the run's actual structure. A missing or malformed note
    is a request error, not a silent fallback, because the studio shows the
    resolved scheme path before Start. :func:`ensure_network_scheme` is the
    endpoint-facing wrapper that creates the default when it is absent.
    """
    raw = str(scheme or "").strip() or DEFAULT_NETWORK_SCHEME
    vault_root = Path(vault).resolve()
    literal = Path(raw)
    try:
        path = (literal if literal.is_absolute() else vault_root / literal)
        resolved = path.resolve()
    except (OSError, ValueError) as exc:
        raise NetworkExperimentError(
            f"scheme note {raw!r} is not usable: {exc}") from exc
    if not resolved.is_relative_to(vault_root) or not resolved.is_file():
        raise NetworkExperimentError(
            f"scheme note {raw!r} was not found inside the vault")
    try:
        parsed = parse_deliberation_scheme(resolved)
    except (SchemeParseError, OSError) as exc:
        raise NetworkExperimentError(
            f"scheme note {raw!r} is not a valid deliberation scheme: "
            f"{exc}") from exc
    return parsed, resolved.relative_to(vault_root).as_posix()


def _agent_rows(prepared: PreparedNetworkExperiment) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for agent in prepared.agents:
        rows.append({
            "agent_id": agent.agent_id,
            "label": agent.label,
            "role": "speaker",
            "model": agent.model or "default",
            "temperature": agent.temperature,
            "stage": None,
            "note_path": agent.note_path or "",
            "log_path": None,
            "prompt_sha256": hashlib.sha256(
                agent.system_prompt.encode("utf-8")).hexdigest(),
            "top_p": agent.top_p,
            "seed": agent.seed,
            "max_tokens": agent.max_tokens,
        })
    spy = prepared.spy
    rows.append({
        "agent_id": spy.agent_id,
        "label": spy.label,
        "role": "observer",
        "model": spy.model or "default",
        "temperature": spy.temperature,
        "stage": None,
        "note_path": spy.note_path or "",
        "log_path": None,
        "prompt_sha256": hashlib.sha256(
            spy.system_prompt.encode("utf-8")).hexdigest(),
        "top_p": spy.top_p,
        "seed": spy.seed,
        "max_tokens": spy.max_tokens,
    })
    return rows


def _turn_record(
    message: Mapping[str, Any],
    *,
    index: int,
    max_chars: int,
    active_ms: float,
) -> Dict[str, Any]:
    text = str(message.get("text") or "")
    round_number = int(message.get("round") or 0)
    speaker = str(message.get("speaker") or message.get("recipient") or "")
    raw_usage = message.get("usage")
    usage = raw_usage if isinstance(raw_usage, Mapping) else {}
    return {
        "index": index,
        "id": f"turn_{index:03d}",
        "speaker": speaker,
        "agent_id": speaker,
        "label": str(message.get("speaker_label")
                     or message.get("recipient_label") or ""),
        "move": "Seed reaction" if round_number == 0 else "Reaction",
        "target_concept": str(message.get("sender_label") or ""),
        "ontology_hint": "ibis:Position",
        "reply": text,
        "incoming_text": str(message.get("incoming_text") or ""),
        "responds_to": [],
        "relation": str(message.get("relation") or "ibis:respondsTo"),
        "aspect": message.get("aspect"),
        "stance": message.get("stance"),
        "assertion": dict(message.get("assertion") or {}),
        "char_count": len(text),
        "max_chars": max_chars,
        "max_tokens": message.get("max_tokens"),
        "truncated": bool(message.get("truncated")),
        "finish_reason": str(message.get("finish_reason") or ""),
        "repair": str(message.get("repair") or ""),
        "repair_error": str(message.get("repair_error") or ""),
        "attempts": int(message.get("attempts") or 1),
        "output_contract_sha256": str(
            message.get("output_contract_sha256") or ""),
        "execution_envelope": dict(
            message.get("execution_envelope") or {}),
        # Only ids the receiver was actually shown survive parsing; retrieved
        # chunks remain telemetry, not verified citations.
        "evidence_ids": list(message.get("evidence_ids") or []),
        "rejected_evidence_ids": list(
            message.get("rejected_evidence_ids") or []),
        "timing": {
            "active_ms": round(active_ms, 1),
            "validation_ms": 0.0,
            "commit_ms": 0.0,
            "self_observation_ms": 0.0,
            "observer_wall_ms": 0.0,
            "turn_total_ms": round(active_ms, 1),
            "unaccounted_ms": 0.0,
            "active_attempt_count": int(message.get("attempts") or 1),
            "observer_call_count": 0,
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "total_tokens": usage.get("total_tokens"),
        },
    }


def _apopsis_event(
    *,
    prepared: PreparedNetworkExperiment,
    messages: Sequence[Mapping[str, Any]],
    sent_rounds: Mapping[str, Sequence[int]],
    turn_index: int,
) -> Dict[str, Any]:
    try:
        bundle = network_apopsis_snapshot(
            run_id=prepared.experiment_id,
            issue_label=prepared.scenario_title or prepared.experiment_id,
            agents=prepared.agents,
            spy=prepared.spy,
            messages=list(messages),
            sent_rounds={key: tuple(value)
                         for key, value in sent_rounds.items()},
        )
        return {
            "type": "apopsis",
            "run_id": prepared.experiment_id,
            "turn_index": int(turn_index),
            "source": "local",
            "status": "scored",
            "import_id": f"local-{prepared.experiment_id}",
            "snapshot": bundle["snapshot"],
            "warnings": list(bundle["snapshot"].get("warnings") or []),
        }
    except Exception as exc:  # noqa: BLE001 — scoring never stops the run
        snapshot = {
            "stage": 1,
            "issue": {
                "key": f"issue:{prepared.experiment_id}",
                "label": prepared.scenario_title or prepared.experiment_id,
            },
            "roster": {
                "participants": [agent.agent_id
                                 for agent in prepared.agents],
                "observers": [prepared.spy.agent_id],
                "agents": [
                    {"agent_id": agent.agent_id, "label": agent.label,
                     "role": "speaker"}
                    for agent in prepared.agents
                ] + [{"agent_id": prepared.spy.agent_id,
                      "label": prepared.spy.label, "role": "control"}],
            },
            "positions": [], "arguments": [], "votes": [], "metrics": {},
            "aspect_breakdown": {}, "stance_clusters": {},
            "acceptance_mean": None, "quality_mean": None,
            "acceptance_median": None, "quality_median": None,
            "voted_turns": 0, "total_turns": 0,
            "scored_positions": 0, "unmatched": [],
            "warnings": [f"Apopsis live view failed: {exc}"],
            "artifacts": {},
        }
        return {
            "type": "apopsis",
            "run_id": prepared.experiment_id,
            "turn_index": int(turn_index),
            "source": "local",
            "status": "failed",
            "import_id": "",
            "snapshot": snapshot,
            "warnings": [f"Apopsis live view failed: {exc}"],
        }


def _persist_network(event: str, data: Dict[str, Any]) -> None:
    """Write one experiment telemetry event; never fail the run."""
    try:
        from ..telemetry import log_experiment

        log_experiment(event, data)
    except Exception:  # noqa: BLE001 — telemetry must not stop a diffusion
        logger.debug("could not persist network telemetry", exc_info=True)


def _network_outcome_metrics(
    prepared: PreparedNetworkExperiment,
    diffusion: Any,
    config: ExperimentConfig,
) -> Dict[str, Any]:
    """DQI-4, canary survival, style diversity and Q(M) for one run."""
    turns = [dict(message) for message in diffusion.messages
             if str(message.get("text") or "").strip()]
    participants = [agent.agent_id for agent in prepared.agents]
    dqi = compute_dqi_components(
        turns=turns, participants=participants)
    style_vectors = {
        agent.agent_id: agent.style_vector.model_dump()
        for agent in prepared.agents
        if agent.style_vector is not None
    }
    style = style_diversity_from_vectors(style_vectors)
    capitals = [
        int((message.get("trace") or {}).get("token_capital") or 0)
        for message in turns
    ]
    cognitive_mean = (
        sum(capitals) / len(capitals) if capitals
        else float(config.initial_token_capital))
    quality = deliberative_quality_score(
        graph_metrics=prepared.metrics,
        style_diversity=style,
        cognitive_budget_mean=cognitive_mean,
        procedural_metrics=dqi.to_dict())
    return {
        "dqi_components": dqi.to_dict(),
        "canary_survival_rate": canary_survival_rate(
            turns, prepared.canary_phrase),
        "style_diversity": style,
        "cognitive_budget_mean": round(cognitive_mean, 3),
        "deliberative_quality_score": quality.to_dict(),
    }


def run_live_network(
    *,
    prepared: PreparedNetworkExperiment,
    user_id: str,
    scheme: DeliberationScheme,
    scheme_path: str,
    max_chars: int,
    live_apopsis: bool,
    push: Callable[[Dict[str, Any]], None],
    max_output_tokens: Optional[int] = None,
    cancel_event: Optional[threading.Event] = None,
    memory_enabled: bool = True,
    temperature: Optional[float] = None,
    consult_fn: Optional[Any] = None,
    corpus_rag_dir: Optional[Path] = None,
    experiment_config: Optional[ExperimentConfig] = None,
    announce_status: bool = True,
) -> Dict[str, Any]:
    """Run one live diffusion, pushing NDJSON envelopes as passages commit.

    Returns the terminal ``final`` envelope. The caller owns the queue and
    its sentinel; this function never touches the HTTP response.
    """
    # A direct caller may have prepared the graph without the live flag; the
    # passages this function writes are provider-generated by construction.
    prepared = replace(prepared, live_passages=True)
    agents_by_id = {agent.agent_id: agent for agent in prepared.agents}
    agents_by_id[prepared.spy.agent_id] = prepared.spy
    factory = LivePassageFactory(
        user_id=user_id,
        vault=prepared.vault,
        scheme=scheme,
        scheme_path=scheme_path,
        seed_passage=prepared.seed_passage,
        canary_phrase=prepared.canary_phrase,
        max_chars=max_chars,
        max_output_tokens=max_output_tokens,
        agents_by_id=agents_by_id,
        memory_enabled=memory_enabled,
        temperature=temperature,
        consult_fn=consult_fn,
        corpus_rag_dir=corpus_rag_dir,
        experiment_config=experiment_config,
    )
    run_id = prepared.experiment_id
    started = time.monotonic()
    turn_count = 0
    # Give the UI a visible phase before the first cold embedding/Qdrant
    # operation. The HTTP route usually emits this before returning the
    # stream and passes ``announce_status=False`` to avoid a duplicate.
    if announce_status and memory_enabled and factory.settings.enabled:
        push({"type": "status", "phase": "initializing_memory"})
    # The task's preflight: make an empty archive visible before any turn,
    # rather than discovering it as an unexpected reason="no-memory" later.
    rag_warnings = factory.preflight_memory(prepared.agents)
    for warning in rag_warnings:
        logger.warning("[network] %s", warning)

    push({
        "type": "start",
        "run_id": run_id,
        "run_dir": f"{NETWORKS_DIR}/{run_id}",
        "canvas_path": f"{NETWORKS_DIR}/{run_id}/Network.canvas",
        "topic": prepared.seed_passage,
        "max_chars": max_chars,
        "max_output_tokens": factory.default_budget.max_tokens,
        "scheme": scheme_path,
        "options": {
            "observer_roster": "scheme",
            "on_disconnect": "stop",
            "token_accounting": "strict",
            "memory_enabled": bool(memory_enabled),
            "apopsis_live": bool(live_apopsis),
            "max_output_tokens": factory.default_budget.max_tokens,
            "output_contract_sha256": factory.default_budget.contract_sha256,
            "assertion_schema": ASSERTION_SCHEMA,
            "experiment_config": factory.experiment_config.to_dict(),
        },
        "roster": {
            "participants": [agent.agent_id for agent in prepared.agents],
            "observers": [prepared.spy.agent_id],
            "agents": _agent_rows(prepared),
            "skipped": [],
        },
        "started_at": _utc_now(),
        "turn_plan": [],
        "warnings": [
            "Network diffusion uses pairwise receiver turns: each edge "
            "consults the receiver's archive and asks its persona to react "
            "to the incoming claim. No relay template is used.",
            *rag_warnings,
        ],
        "experiment_id": run_id,
        "topology": prepared.params.topology,
        "topology_label": prepared.params.topology,
        "nodes": prepared.metrics.get("num_nodes"),
        "edges": prepared.metrics.get("num_edges"),
        "rounds": prepared.diffusion_params.rounds,
        "send_prob": prepared.diffusion_params.send_prob,
        "spy_degree": prepared.diffusion_params.spy_degree,
        "seed_passage": prepared.seed_passage,
        "canary_phrase": prepared.canary_phrase,
        "attitude_measurement": bool(
            factory.experiment_config.measure_attitudes),
    })
    _persist_network("network_start", {
        "run_id": run_id,
        "user_id": user_id,
        "experiment_id": run_id,
        "topology": prepared.params.topology,
        "nodes": prepared.metrics.get("num_nodes"),
        "edges": prepared.metrics.get("num_edges"),
        "rounds": prepared.diffusion_params.rounds,
        "attitude_measurement": bool(
            factory.experiment_config.measure_attitudes),
    })

    instrument = (
        factory.experiment_config.attitude_instrument()
        if factory.experiment_config.measure_attitudes else None)
    pre_surveys: Dict[str, AttitudeVector] = {}
    pre_anchors: Dict[str, List[str]] = {}
    attitude_audit: Optional[Dict[str, Any]] = None
    outcome_metrics: Optional[Dict[str, Any]] = None
    survey_topic = prepared.scenario_title or prepared.seed_passage
    if instrument is not None:
        try:
            push({"type": "phase", "phase": "attitude_pre", "index": 0,
                  "total": len(prepared.agents)})
            for index, agent in enumerate(prepared.agents, start=1):
                if cancel_event is not None and cancel_event.is_set():
                    return {
                        "type": "final", "ok": True, "status": "stopped",
                        "run_id": run_id, "turns_completed": turn_count,
                        "warnings": ["stopped before the pre-survey"],
                        "duration_ms": round(
                            (time.monotonic() - started) * 1000.0, 1),
                    }
                vector, anchors, _memory = factory.survey(
                    agent=agent, stage="pre", instrument=instrument,
                    topic=survey_topic,
                    language=resolve_prompt_language(agent.system_prompt))
                pre_surveys[agent.agent_id] = vector
                pre_anchors[agent.agent_id] = anchors
                push({"type": "attitude", "run_id": run_id, "stage": "pre",
                      "agent_id": agent.agent_id, "label": agent.label,
                      "vector": vector.to_dict(),
                      "value_anchors": anchors})
                _persist_network("network_attitude_pre", {
                    "run_id": run_id, "user_id": user_id,
                    "agent_id": agent.agent_id, "stage": "pre",
                    "pre_deliberation_survey": vector.to_dict(),
                    "value_anchors": anchors})
        except Exception as exc:  # noqa: BLE001 — report on the stream
            return {
                "type": "final", "ok": False, "status": "failed",
                "run_id": run_id, "turns_completed": turn_count,
                "error": f"pre-deliberation survey failed: {exc}",
                "warnings": [],
                "duration_ms": round(
                    (time.monotonic() - started) * 1000.0, 1),
            }

    def on_edge(
        *,
        round_number: int,
        sender: str,
        recipient: str,
        incoming: str,
        messages: Sequence[Mapping[str, Any]],
    ) -> None:
        receiver = agents_by_id.get(recipient)
        sender_agent = agents_by_id.get(sender)
        push({
            "type": "turn_start",
            "run_id": run_id,
            "turn": len(messages) + 1,
            "speaker": recipient,
            "label": receiver.label if receiver is not None else recipient,
            "move": ("Seed reaction" if int(round_number) == 0
                     else "Reaction"),
            "target_concept": (sender_agent.label
                               if sender_agent is not None else sender),
            "incoming_text": incoming,
            "elapsed_ms": round(
                (time.monotonic() - started) * 1000.0, 1),
        })

    def on_message(
        *,
        message: Mapping[str, Any],
        messages: Sequence[Mapping[str, Any]],
        round_number: int,
        sender: str,
        recipient: str,
        informed: Mapping[str, int],
        sent_rounds: Mapping[str, Sequence[int]],
    ) -> None:
        nonlocal turn_count
        turn_count = len(messages)
        rag = dict(message.get("rag") or {})
        record = _turn_record(
            message, index=turn_count,
            max_chars=max_chars,
            active_ms=float(message.get("duration_ms") or 0.0))
        event: Dict[str, Any] = {
            "type": "turn",
            "run_id": run_id,
            "turn": record,
            "timing": record["timing"],
            "rag": rag,
            "cognitive_mode": message.get("cognitive_mode"),
        }
        if message.get("deep_thought"):
            event["deep_thought"] = message["deep_thought"]
        if message.get("experiment_config"):
            event["experiment_config"] = message["experiment_config"]
        trace = message.get("trace")
        if isinstance(trace, dict) and trace:
            event["memory"] = [trace]
        if rag:
            event["retrievals"] = [{
                "agent_id": recipient,
                "role": "active",
                "turn": turn_count,
                "query": str(rag.get("query") or ""),
                "reason": str(rag.get("reason") or ""),
                "retrieved_chunk_ids": list(
                    rag.get("chunk_ids") or []),
            }]
        push(event)
        if live_apopsis:
            push(_apopsis_event(
                prepared=prepared,
                messages=messages,
                sent_rounds=sent_rounds,
                turn_index=turn_count,
            ))

    try:
        diffusion = run_diffusion(
            prepared.build.graph,
            spy_id=prepared.spy.agent_id,
            seed_passage=prepared.seed_passage,
            canary_phrase=prepared.canary_phrase,
            params=prepared.diffusion_params,
            extra_sources=diffusion_extra_sources(prepared),
            cluster_of=prepared.clusters,
            labels=prepared.labels,
            edge_turn=factory.react,
            on_edge=on_edge,
            on_message=on_message,
            cancel_event=cancel_event,
        )
    except DiffusionCancelled as exc:
        return {
            "type": "final",
            "ok": True,
            "status": "stopped",
            "run_id": run_id,
            "turns_completed": turn_count,
            "warnings": [str(exc)],
            "duration_ms": round((time.monotonic() - started) * 1000.0, 1),
        }
    except Exception as exc:  # noqa: BLE001 — the stream reports the failure
        return {
            "type": "final",
            "ok": False,
            "status": "failed",
            "run_id": run_id,
            "turns_completed": turn_count,
            "error": str(exc),
            "warnings": [],
            "duration_ms": round((time.monotonic() - started) * 1000.0, 1),
        }

    # Freeze each receiver turn's full retrieval telemetry beside the
    # reaction it grounded. `rag` is the turn event's block; `retrieval` is
    # the compact shape the experiment log and messages.jsonl display.
    for message in diffusion.messages:
        trace = message.get("trace")
        if isinstance(trace, dict) and trace:
            message["memory"] = [trace]
        rag = dict(message.get("rag") or {})
        if not rag:
            continue
        message["retrieval"] = {
            "query": rag.get("query") or "",
            "reason": rag.get("reason") or "",
            "used": bool(rag.get("used")),
            "chunk_ids": list(rag.get("chunk_ids") or []),
            "elapsed_ms": int(rag.get("elapsed_ms") or 0),
            "token_capital": int(rag.get("token_capital") or 0),
        }

    if instrument is not None and pre_surveys:
        try:
            push({"type": "phase", "phase": "attitude_post", "index": 0,
                  "total": len(prepared.agents)})
            post_surveys: Dict[str, AttitudeVector] = {}
            for index, agent in enumerate(prepared.agents, start=1):
                if cancel_event is not None and cancel_event.is_set():
                    return {
                        "type": "final", "ok": True, "status": "stopped",
                        "run_id": run_id, "turns_completed": turn_count,
                        "warnings": ["stopped before the post-survey"],
                        "duration_ms": round(
                            (time.monotonic() - started) * 1000.0, 1),
                    }
                vector, _anchors, _memory = factory.survey(
                    agent=agent, stage="post", instrument=instrument,
                    topic=survey_topic,
                    language=resolve_prompt_language(agent.system_prompt),
                    value_anchors=pre_anchors.get(agent.agent_id, ()))
                post_surveys[agent.agent_id] = vector
                push({"type": "attitude", "run_id": run_id, "stage": "post",
                      "agent_id": agent.agent_id, "label": agent.label,
                      "vector": vector.to_dict(), "value_anchors": []})
                _persist_network("network_attitude_post", {
                    "run_id": run_id, "user_id": user_id,
                    "agent_id": agent.agent_id, "stage": "post",
                    "post_deliberation_survey": vector.to_dict()})
            questionnaire = compute_questionnaire_result(
                instrument=instrument,
                pre_deliberation_survey=pre_surveys,
                post_deliberation_survey=post_surveys,
                group_of={
                    agent.agent_id: str(
                        prepared.clusters.get(agent.agent_id, "all"))
                    for agent in prepared.agents})
            post_positions = {
                agent_id: sum(vector.scores.values()) / len(vector.scores)
                for agent_id, vector in post_surveys.items()}
            prospect = prospect_diagnostics(
                initial_reference_points=
                    questionnaire.initial_reference_points,
                post_positions=post_positions,
                config=factory.experiment_config.prospect_config)
            attitude_audit = {
                "enabled": True,
                "instrument": instrument.model_dump(mode="json"),
                "value_anchors": pre_anchors,
                "initial_reference_points":
                    questionnaire.initial_reference_points,
                "questionnaire": questionnaire.to_dict(),
                "prospect": prospect,
            }
            outcome_metrics = _network_outcome_metrics(
                prepared, diffusion, factory.experiment_config)
            push({"type": "attitude_audit", "run_id": run_id,
                  "attitude_audit": attitude_audit,
                  "outcome_metrics": outcome_metrics})
            _persist_network("network_attitude_audit", {
                "run_id": run_id, "user_id": user_id,
                "attitude_audit": attitude_audit,
                "outcome_metrics": outcome_metrics})
        except Exception as exc:  # noqa: BLE001 — report on the stream
            return {
                "type": "final", "ok": False, "status": "failed",
                "run_id": run_id, "turns_completed": turn_count,
                "error": f"post-deliberation survey failed: {exc}",
                "warnings": [],
                "duration_ms": round(
                    (time.monotonic() - started) * 1000.0, 1),
            }

    experiment = build_network_experiment(prepared, diffusion)
    experiment = replace(
        experiment, attitude_audit=attitude_audit,
        outcome_metrics=outcome_metrics)
    log_path = network_log_relative_path(experiment)
    try:
        finalize_network_experiment(experiment)
    except Exception as exc:  # noqa: BLE001 — keep the stream terminal
        return {
            "type": "final",
            "ok": False,
            "status": "failed",
            "run_id": run_id,
            "turns_completed": turn_count,
            "error": f"the run finished but its artifacts could not be "
                     f"written: {exc}",
            "warnings": [],
            "duration_ms": round((time.monotonic() - started) * 1000.0, 1),
        }

    snapshot_path = f"{NETWORKS_DIR}/{run_id}/apopsis_snapshot.json"
    _persist_network("network_complete", {
        "run_id": run_id,
        "user_id": user_id,
        "experiment_id": run_id,
        "topology": prepared.params.topology,
        "turns_completed": turn_count,
        "final_coverage": experiment.diffusion.final_coverage,
        "informed": experiment.diffusion.informed_total,
        "subject_total": experiment.diffusion.subject_total,
        "attitude_audit": attitude_audit,
        "outcome_metrics": outcome_metrics,
    })
    return {
        "type": "final",
        "ok": True,
        "status": "completed",
        "run_id": run_id,
        "experiment_id": run_id,
        "turns_completed": turn_count,
        "log_path": log_path,
        "artifacts": {
            "canvas": f"{NETWORKS_DIR}/{run_id}/Network.canvas",
            "network": f"{NETWORKS_DIR}/{run_id}/Network.md",
            "messages": f"{NETWORKS_DIR}/{run_id}/messages.jsonl",
            "log": log_path,
            "apopsis_snapshot": snapshot_path,
            "report": f"{NETWORKS_DIR}/{run_id}/report.json",
        },
        **({"attitude_audit": attitude_audit}
           if attitude_audit else {}),
        **({"outcome_metrics": outcome_metrics}
           if outcome_metrics else {}),
        "summary": {
            "nodes": experiment.metrics["num_nodes"],
            "edges": experiment.metrics["num_edges"],
            "rounds": experiment.params["rounds"],
            "final_coverage": experiment.diffusion.final_coverage,
            "informed": experiment.diffusion.informed_total,
            "subject_total": experiment.diffusion.subject_total,
            "messages": len(experiment.diffusion.messages),
            "provider_calls": factory.provider_calls,
            "repair_attempts": sum(
                1 for message in experiment.diffusion.messages
                if message.get("repair")),
            "truncated_turns": sum(
                1 for message in experiment.diffusion.messages
                if message.get("truncated")),
            "structured_assertions": sum(
                1 for message in experiment.diffusion.messages
                if isinstance(message.get("assertion"), Mapping)
                and message["assertion"].get("structured")),
            "assertion_fallbacks": sum(
                1 for message in experiment.diffusion.messages
                if isinstance(message.get("assertion"), Mapping)
                and message["assertion"].get("fallback")),
        },
        "apopsis": network_apopsis_summary(experiment),
        "warnings": [],
        "duration_ms": round((time.monotonic() - started) * 1000.0, 1),
    }
