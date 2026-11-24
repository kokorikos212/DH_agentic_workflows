"""Live, provider-backed passages for a network diffusion run.

The offline experiment in :mod:`network` writes deterministic template
messages. This module keeps the same graph, rounds, eligibility snapshot and
Apopsis payload, but each sending agent now makes one Chat Completions call
in its own persona and the reply is the passage its neighbours receive. The
stream emits the same ``turn`` and ``apopsis`` envelopes the multi-agent
deliberation monitor already renders, so the studio has one live view for
both experiment families.

A send/no-send decision is still the seeded draw described in the original
experiment. The model decides what to say, not whether the edge is used; that
keeps a live run reproducible and bounded while preserving the network
semantics. Each sender's prompt is assembled through the same
``AgentTurnBuilder`` the deliberation engine uses, so the agent's retrieved
archive records travel with the passage request.
"""

from __future__ import annotations

import hashlib
import threading
import time
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

from ..agent.persona_chat import PersonaUnavailable, resolve_chat_client
from ..agent.turn_builder import AgentTurnBuilder, TurnBuilderError
from ..deliberation.scheme import parse_deliberation_scheme
from ..deliberation.types import DeliberationScheme, SchemeParseError
from ..rag.schemas import RetrievalContext
from ..rag.service import consult as rag_consult
from ..rag.settings import REASON_NO_MEMORY
from ..rag.vector_store import agent_store_path
from .network import (
    DEFAULT_LIVE_SCHEME,
    NETWORKS_DIR,
    AgentRef,
    DiffusionCancelled,
    NetworkExperimentError,
    PreparedNetworkExperiment,
    build_network_experiment,
    finalize_network_experiment,
    network_apopsis_snapshot,
    network_apopsis_summary,
    network_log_relative_path,
    run_diffusion,
)

DEFAULT_NETWORK_SCHEME = DEFAULT_LIVE_SCHEME

#: One prompt is capped so a huge received set cannot dominate the context.
_MAX_RECEIVED_MESSAGES = 8
_MAX_RECEIVED_CHARS = 900


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace(
        "+00:00", "Z")


def _consult_existing_archive(
    *,
    user_id: str,
    agent_id: str,
    query: str,
    token_capital: Optional[int] = None,
    settings: Optional[Any] = None,
) -> RetrievalContext:
    """Read an archive only when one exists.

    The generic gate opens ``get_store`` before counting, which creates an
    empty embedded store for a persona that never ingested anything. A
    network run can touch many agents, so this wrapper reports
    ``reason="no-memory"`` without creating those directories; an existing
    archive follows the normal retrieval path exactly.
    """
    try:
        path = agent_store_path(user_id, agent_id)
    except Exception:  # noqa: BLE001 — fall through to the real gate's error
        path = None
    if path is not None and not path.exists():
        return RetrievalContext(
            agent_id=agent_id, query=query, used=False,
            reason=REASON_NO_MEMORY, memory_count=0)
    return rag_consult(
        user_id=user_id, agent_id=agent_id, query=query,
        token_capital=token_capital, settings=settings)


class LivePassageFactory:
    """Generate one passage per sender and round, in that sender's voice.

    The diffusion core calls ``text_factory`` once per recipient. The cache
    here makes that one provider call per speaker turn: every neighbour gets
    the same utterance, just as a broadcast does. ``last_duration_ms`` is the
    wall time of the most recent provider call, used by the stream's ``turn``
    timing block.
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
        agents_by_id: Mapping[str, AgentRef],
        memory_enabled: bool = True,
        turn_builder: Optional[AgentTurnBuilder] = None,
    ) -> None:
        self.user_id = user_id
        self.vault = Path(vault)
        self.scheme = scheme
        self.scheme_path = scheme_path
        self.seed_passage = seed_passage
        self.canary_phrase = canary_phrase
        self.max_chars = max_chars
        self.agents_by_id = dict(agents_by_id)
        self.memory_enabled = bool(memory_enabled)
        # The same builder the deliberation engine uses: it appends the
        # agent's retrieved archive records (or a truthful status block) to
        # the user message, so a diffusion turn is grounded in exactly the
        # memory the rest of the studio shows. An injected builder is the
        # test seam and must already carry the desired memory flag.
        self._builder = turn_builder or AgentTurnBuilder(
            user_id=user_id, memory_enabled=self.memory_enabled,
            consult_fn=_consult_existing_archive)
        self._clients: Dict[str, Any] = {}
        self._text: Dict[tuple[str, int], str] = {}
        self._duration_ms: Dict[tuple[str, int], float] = {}
        self._memory: Dict[tuple[str, int], Dict[str, Any]] = {}
        self.last_duration_ms = 0.0
        self.last_memory: Optional[Dict[str, Any]] = None
        self.provider_calls = 0

    # ── the diffusion core's text hook ──────────────────────────────────────

    def __call__(
        self,
        *,
        sender: str,
        recipient: str,
        round_number: int,
        received: Sequence[Mapping[str, Any]],
        messages: Sequence[Mapping[str, Any]],
    ) -> str:
        key = (sender, int(round_number))
        if key in self._text:
            self.last_duration_ms = self._duration_ms.get(key, 0.0)
            self.last_memory = self._memory.get(key)
            return self._text[key]
        agent = self.agents_by_id.get(sender)
        if agent is None:
            raise NetworkExperimentError(
                f"no persona is available for network node {sender!r}")
        prompt = self._prompt(
            agent=agent,
            round_number=int(round_number),
            received=received,
        )
        query = self._memory_query(
            agent=agent, round_number=int(round_number), received=received)
        try:
            turn = self._builder.build(
                mode="deliberate",
                agent_id=agent.agent_id,
                system_prompt=agent.system_prompt,
                mode_prompt=prompt,
                query=query,
            )
        except TurnBuilderError as exc:
            raise NetworkExperimentError(
                f"memory grounding for {agent.agent_id} failed: {exc}") from exc
        context = turn.context
        memory = {
            "query": query,
            "reason": context.reason if context is not None else "",
            "used": bool(context.used) if context is not None else False,
            "error": context.error if context is not None else "",
            "chunk_ids": list(context.chunk_ids)
                         if context is not None else [],
            "trace": dict(turn.trace),
        }
        self._memory[key] = memory
        self.last_memory = memory
        started = time.monotonic()
        text = self._complete(agent, turn.user_prompt)
        elapsed = (time.monotonic() - started) * 1000.0
        text = self._bound(text, agent)
        self._text[key] = text
        self._duration_ms[key] = round(elapsed, 1)
        self.last_duration_ms = self._duration_ms[key]
        self.provider_calls += 1
        return text

    def memory_for(self, sender: str, round_number: int) -> Optional[Dict[str, Any]]:
        """The retrieval context used for one sender's turn, or ``None``."""
        return self._memory.get((sender, int(round_number)))

    def _memory_query(
        self,
        *,
        agent: AgentRef,
        round_number: int,
        received: Sequence[Mapping[str, Any]],
    ) -> str:
        """What the agent is about to speak on, used to search its archive."""
        move, target = self.round_move(round_number)
        parts = [
            agent.label,
            self.seed_passage,
            move,
            target,
            f"round {round_number}",
        ]
        for message in list(received)[-4:]:
            text = str(message.get("text") or "").strip()
            if text:
                parts.append(text[:_MAX_RECEIVED_CHARS])
        return " ".join(parts)[:2000]

    # ── provider ────────────────────────────────────────────────────────────

    def _client_for(self, agent: AgentRef) -> tuple[Any, str]:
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

    def _complete(self, agent: AgentRef, prompt: str) -> str:
        client, model = self._client_for(agent)
        messages = [
            {"role": "system", "content": agent.system_prompt},
            {"role": "user", "content": prompt},
        ]
        kwargs: Dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": False,
        }
        if agent.temperature is not None:
            kwargs["temperature"] = agent.temperature
        for key in ("top_p", "seed", "max_tokens"):
            value = getattr(agent, key, None)
            if value is not None:
                kwargs[key] = value
        if "max_tokens" not in kwargs:
            kwargs["max_tokens"] = min(
                2048, max(256, int(self.max_chars * 3)))
        try:
            response = client.chat.completions.create(**kwargs)
            content = (response.choices[0].message.content or "").strip()
        except Exception as exc:  # noqa: BLE001 — reported on the stream
            raise NetworkExperimentError(
                f"provider call for {agent.agent_id} failed: "
                f"{type(exc).__name__}: {exc}") from exc
        if not content:
            raise NetworkExperimentError(
                f"provider returned an empty passage for {agent.agent_id}")
        return content

    # ── prompt construction ─────────────────────────────────────────────────

    def round_move(self, round_number: int) -> tuple[str, str]:
        if round_number <= 0:
            return "Seed", "your immediate neighbours"
        turns = self.scheme.turns
        turn = turns[(round_number - 1) % len(turns)]
        return turn.move, turn.target_concept

    def _prompt(
        self,
        *,
        agent: AgentRef,
        round_number: int,
        received: Sequence[Mapping[str, Any]],
    ) -> str:
        move, target = self.round_move(round_number)
        if round_number == 0:
            task = (
                "This is the seed round. State the fixed seed passage plainly "
                "to the neighbours who will carry it. Do not argue for it, "
                "embellish it, or attribute it to anyone. Preserve the canary "
                "phrase exactly.")
        else:
            task = (
                "You are passing the idea on in this round. Write the message "
                "you send to your neighbours in your own voice. You may "
                "support, qualify, or contest what you heard, but keep the "
                "underlying proposal recognisable. Preserve the canary phrase "
                "exactly.")
        heard = self._heard(received)
        return (
            f"You are {agent.label}, a participant in round {round_number} of "
            f"a network diffusion experiment.\n\n"
            f"## The seed passage\n\n{self.seed_passage}\n\n"
            f"## What you heard before this round\n\n{heard}\n\n"
            f"## Your move this round\n\n"
            f"- Move: {move}\n"
            f"- Target concept: {target}\n\n"
            f"## Your task\n\n{task}\n\n"
            f"Keep the message at or under {self.max_chars} characters. "
            f"The canary phrase is:\n\n{self.canary_phrase}\n\n"
            "Return only the message text, with no heading, JSON, quotes or "
            "explanation."
        )

    def _heard(self, received: Sequence[Mapping[str, Any]]) -> str:
        if not received:
            return ("You have not received a passage from a neighbour before "
                    "this round.")
        lines: List[str] = []
        for message in list(received)[-_MAX_RECEIVED_MESSAGES:]:
            sender = str(message.get("sender_label") or message.get("sender")
                         or "a neighbour")
            text = str(message.get("text") or "").strip()
            if len(text) > _MAX_RECEIVED_CHARS:
                text = text[:_MAX_RECEIVED_CHARS].rstrip() + "…"
            lines.append(f"- **{sender}:** {text}")
        return "\n".join(lines)

    def _bound(self, text: str, agent: AgentRef) -> str:
        """Keep a passage near the requested size without cutting the canary."""
        text = " ".join(str(text).split())
        if len(text) <= self.max_chars:
            return text
        if self.canary_phrase and self.canary_phrase not in text:
            text = f"{text} {self.canary_phrase}"
        if len(text) <= self.max_chars:
            return text
        cut = text[: self.max_chars].rsplit(" ", 1)[0].rstrip(" ,.;:")
        if not cut:
            cut = text[: self.max_chars]
        if self.canary_phrase and self.canary_phrase not in cut:
            tail = self.canary_phrase
            room = max(0, self.max_chars - len(tail) - 2)
            cut = text[:room].rsplit(" ", 1)[0].rstrip(" ,.;:")
            cut = f"{cut} {tail}".strip()
        return cut


#: Written only when the studio's prefilled default scheme is absent from the
#: active vault (each project owns its own vault). Existing files, including
#: the authored duet scheme in another project, are never overwritten.
DEFAULT_NETWORK_SCHEME_NOTE = """\
# Network diffusion scheme

The network runner reads each round's move and target concept from this table.
The Persona column is not used: every informed sender speaks as itself. Edit a
row's move or target to change how the agents frame that round.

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
    evidence_ids: Sequence[str] = (),
) -> Dict[str, Any]:
    text = str(message.get("text") or "")
    return {
        "index": index,
        "id": f"turn_{index:03d}",
        "speaker": str(message.get("sender") or ""),
        "agent_id": str(message.get("sender") or ""),
        "label": str(message.get("sender_label") or ""),
        "move": "Seed" if int(message.get("round") or 0) == 0 else "Passage",
        "target_concept": str(message.get("recipient_label") or ""),
        "ontology_hint": "ibis:Position",
        "reply": text,
        "responds_to": [],
        "relation": "ibis:endorses",
        "char_count": len(text),
        "max_chars": max_chars,
        "truncated": False,
        "evidence_ids": list(evidence_ids),
        "rejected_evidence_ids": [],
        "timing": {
            "active_ms": round(active_ms, 1),
            "validation_ms": 0.0,
            "commit_ms": 0.0,
            "self_observation_ms": 0.0,
            "observer_wall_ms": 0.0,
            "turn_total_ms": round(active_ms, 1),
            "unaccounted_ms": 0.0,
            "active_attempt_count": 1,
            "observer_call_count": 0,
            "prompt_tokens": None,
            "completion_tokens": None,
            "total_tokens": None,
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


def run_live_network(
    *,
    prepared: PreparedNetworkExperiment,
    user_id: str,
    scheme: DeliberationScheme,
    scheme_path: str,
    max_chars: int,
    live_apopsis: bool,
    push: Callable[[Dict[str, Any]], None],
    cancel_event: Optional[threading.Event] = None,
    memory_enabled: bool = True,
    turn_builder: Optional[AgentTurnBuilder] = None,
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
        agents_by_id=agents_by_id,
        memory_enabled=memory_enabled,
        turn_builder=turn_builder,
    )
    run_id = prepared.experiment_id
    started = time.monotonic()
    turn_count = 0

    push({
        "type": "start",
        "run_id": run_id,
        "run_dir": f"{NETWORKS_DIR}/{run_id}",
        "canvas_path": f"{NETWORKS_DIR}/{run_id}/Network.canvas",
        "topic": prepared.seed_passage,
        "max_chars": max_chars,
        "scheme": scheme_path,
        "options": {
            "observer_roster": "scheme",
            "on_disconnect": "stop",
            "token_accounting": "strict",
            "memory_enabled": bool(memory_enabled),
            "apopsis_live": bool(live_apopsis),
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
            "Network diffusion uses the selected scheme's round moves; the "
            "graph and eligibility snapshot define who can speak.",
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
    })

    def on_sender(
        *,
        round_number: int,
        sender: str,
        recipients: Sequence[str],
        received: Sequence[Mapping[str, Any]],
        messages: Sequence[Mapping[str, Any]],
    ) -> None:
        if messages:
            next_index = len(messages) + 1
        else:
            next_index = 1
        agent = agents_by_id.get(sender)
        move, target = factory.round_move(int(round_number))
        push({
            "type": "turn_start",
            "run_id": run_id,
            "turn": next_index,
            "speaker": sender,
            "label": agent.label if agent is not None else sender,
            "move": move,
            "target_concept": target,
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
        memory = factory.memory_for(sender, round_number) or {}
        # Retrieved chunks are not verified citations: the sender was not
        # asked to cite them. They travel as retrieval provenance, never as
        # `evidence_ids`, so the card does not claim verified use.
        record = _turn_record(
            message, index=turn_count,
            max_chars=max_chars, active_ms=factory.last_duration_ms)
        event: Dict[str, Any] = {
            "type": "turn",
            "run_id": run_id,
            "turn": record,
            "timing": record["timing"],
        }
        if memory:
            event["retrievals"] = [{
                "agent_id": sender,
                "role": "active",
                "turn": turn_count,
                "query": str(memory.get("query") or ""),
                "reason": str(memory.get("reason") or ""),
                "retrieved_chunk_ids": list(
                    memory.get("chunk_ids") or []),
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
            cluster_of=prepared.clusters,
            labels=prepared.labels,
            text_factory=factory,
            on_sender=on_sender,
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

    # Freeze each sender turn's retrieval beside the message it grounded, so
    # messages.jsonl and the experiment log keep the same chunk ids the live
    # turn card showed.
    for message in diffusion.messages:
        sender = str(message.get("sender") or "")
        round_number = int(message.get("round") or 0)
        memo = factory.memory_for(sender, round_number)
        if not memo:
            continue
        message["retrieval"] = {
            "query": memo.get("query") or "",
            "reason": memo.get("reason") or "",
            "used": bool(memo.get("used")),
            "chunk_ids": list(memo.get("chunk_ids") or []),
        }

    experiment = build_network_experiment(prepared, diffusion)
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
        },
        "summary": {
            "nodes": experiment.metrics["num_nodes"],
            "edges": experiment.metrics["num_edges"],
            "rounds": experiment.params["rounds"],
            "final_coverage": experiment.diffusion.final_coverage,
            "informed": experiment.diffusion.informed_total,
            "subject_total": experiment.diffusion.subject_total,
            "messages": len(experiment.diffusion.messages),
            "provider_calls": factory.provider_calls,
        },
        "apopsis": network_apopsis_summary(experiment),
        "warnings": [],
        "duration_ms": round((time.monotonic() - started) * 1000.0, 1),
    }
