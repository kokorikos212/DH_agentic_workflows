"""Deliberation engine: run preflight, roster resolution and the turn loop.

This module turns a request (user, project, topic, scheme path and options)
into a validated plan -- the parsed scheme, the participant and observer
profiles, the provider clients keyed by effective model, and the warnings the
run must carry -- and then executes that plan against one persistent chat
session per persona. Preflight never writes, so a validation failure leaves
the vault untouched and a preview works without a provider key.

The run (:func:`run_deliberation`) yields the NDJSON event dictionaries of
design §11.1 and rewrites the run folder after every committed turn. Provider
calls are non-streaming Chat Completions through a real OpenAI-compatible
client; tests point that client at a loopback HTTP server instead of patching
the SDK.

Roster semantics (design §9.1):

* Participants are exactly the distinct scheme speakers, in first-appearance
  order. Each speaker is resolved to a note's effective agent id (frontmatter
  ``agent_id``, else the file stem); two distinct speaker names resolving to
  one id is refused as ambiguous.
* ``observer_roster="scheme"`` observers are the participants.
* ``observer_roster="vault"`` observers are the participants plus every other
  valid ``agent-workflow-node`` note. A vault-only note that cannot be loaded
  with a non-empty prompt and a declared model is skipped with an
  ``observer_skipped`` warning; it never fails the run. Vault-only observers
  sort by agent id, and a duplicate agent id resolves to the lexicographically
  first note path with a warning.
"""
from __future__ import annotations

import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    Iterator,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
)

import frontmatter

from ..agent.identity import AgentIdError, agent_library_dir, validate_agent_id
from ..agent.language import (
    foreign_script_words,
    resolve_prompt_language,
    retry_seed,
    strip_chunk_ids,
    uses_greek_repetition_penalty,
)
from ..agent.persona_chat import (
    PersonaUnavailable,
    resolve_chat_client,
    resolve_chat_model,
)
from ..agent.turn_builder import AgentTurnBuilder
from ..experiment.envelope import build_execution_envelope
from ..vault.agents import VaultAgent, load_agent, resolve_agent_note
from ..vault.prompt_writer import AgentPromptError
from .artifacts import ArtifactStore, create_run_directory
from .prompts import (
    build_active_prompt,
    build_format_correction_prompt,
    build_observer_format_correction_prompt,
    build_observer_prompt,
    build_shorten_prompt,
    build_system_prompt,
    extract_json_object,
    parse_active_reply,
    parse_observation,
    render_private_entries,
    render_public_graph,
    strip_citation_markers,
)
from .scheme import parse_deliberation_scheme
from .timing import CallTiming, TimingRecorder, _utc_now
from .types import (
    DEFAULT_MAX_CHARS,
    DEFAULT_SCHEME_PATH,
    MAX_CONTEXT_CHARS,
    MAX_MAX_CHARS,
    MAX_TOPIC_CHARS,
    MIN_MAX_CHARS,
    AgentProfile,
    DeliberationContextTooLarge,
    DeliberationError,
    DeliberationOptions,
    DeliberationScheme,
    ObserverOutcome,
    PersonalEntry,
    PromptParseError,
    RosterResolution,
    RunControl,
    SchemeTurn,
    TurnRecord,
    validate_options,
)

if TYPE_CHECKING:  # the SDK is imported lazily inside the provider resolver
    import openai

_AGENT_NODE_TYPE = "agent-workflow-node"
_SCHEME_SUFFIX = ".md"

#: Fixed vault-observer skip reasons; the no-model wording is pinned by the
#: public preview contract, the other two are internal.
_REASON_UNREADABLE = "note is unreadable"
_REASON_NO_MODEL = "note has no model"
_REASON_EMPTY_PROMPT = "note has an empty system prompt"

#: Enough of a malformed note to see a ``type:`` line without reading a body
#: the YAML parser already rejected.
_HEADER_PROBE_CHARS = 4096
_AGENT_TYPE_LINE = re.compile(
    r"""^type:\s*['"]?agent-workflow-node['"]?\s*$""")

#: A retrieval query must stay useful without letting one long public turn
#: dominate the embedding call.
_MEMORY_QUERY_CHARS = 4000


@dataclass(frozen=True)
class _ScannedNote:
    """One candidate agent note found by :func:`_scan_agent_notes`.

    ``readable`` is false for a note whose frontmatter could not be parsed but
    whose raw header still declares an agent node. Such a note can only ever
    be skipped as a vault observer; it cannot be a scheme participant.
    """

    agent_id: str
    stem: str
    path: Path
    rel_path: str
    model: str
    label: str
    stage: Optional[str]
    readable: bool


# ── preflight entry points ──────────────────────────────────────────────────

def preview_deliberation(
    *,
    user_id: str,
    project_id: str,
    topic: str,
    scheme: str = "",
    max_chars: int = DEFAULT_MAX_CHARS,
    options: Optional[DeliberationOptions] = None,
    folder: str = "",
) -> Dict[str, Any]:
    """Return the roster and turn plan a run would use, without writing.

    The topic may be empty: the workspace previews personas before the user
    has typed one. No provider client is constructed, so a missing key cannot
    block the preview.
    """
    prepared = _prepare_run(
        user_id=user_id,
        project_id=project_id,
        topic=topic,
        scheme=scheme,
        max_chars=max_chars,
        options=options,
        require_topic=False,
        build_clients=False,
        folder=folder,
    )
    roster: RosterResolution = prepared["roster"]
    parsed: DeliberationScheme = prepared["scheme"]

    # Participants are built in first-appearance order, so zipping the same
    # order off the scheme attaches every turn to its speaker's label.
    first_seen = list(dict.fromkeys(turn.speaker for turn in parsed.turns))
    label_by_speaker = {
        speaker: profile.label
        for speaker, profile in zip(first_seen, roster.participants)
    }
    turns = [
        {
            "index": turn.index,
            "speaker": turn.speaker,
            "label": label_by_speaker[turn.speaker],
            "move": turn.move,
            "target_concept": turn.target_concept,
        }
        for turn in parsed.turns
    ]

    participant_ids = {profile.agent_id for profile in roster.participants}
    agents = [
        {
            "agent_id": profile.agent_id,
            "label": profile.label,
            "role": "speaker" if profile.agent_id in participant_ids
                    else "observer",
            "model": profile.model,
            "temperature": profile.temperature,
            "stage": profile.stage,
            "note_path": profile.note_path,
            "log_path": None,
        }
        for profile in roster.agents
    ]

    return {
        "scheme_path": prepared["scheme_rel_path"],
        "turns": turns,
        "participants": [profile.agent_id for profile in roster.participants],
        "observers": [profile.agent_id for profile in roster.observers],
        "agents": agents,
        "skipped": [dict(item) for item in roster.skipped],
        "provider_calls": len(parsed.turns) * len(roster.observers),
        "warnings": list(prepared["warnings"]),
        "memory_enabled": prepared["options"].memory_enabled,
    }


def _prepare_run(
    *,
    user_id: str,
    project_id: str,
    topic: str,
    scheme: str = "",
    max_chars: int = DEFAULT_MAX_CHARS,
    options: Optional[DeliberationOptions] = None,
    require_topic: bool = True,
    build_clients: bool = True,
    client: Optional["openai.OpenAI"] = None,
    folder: str = "",
) -> Dict[str, Any]:
    """Validate one deliberation request and resolve its roster.

    Returns the dictionary :func:`run_deliberation` consumes. ``client``
    replaces provider resolution for every effective model, which is how the
    tests and the benchmark drive a loopback server without an enclave key.
    """
    user_id = _validate_identifier("user_id", user_id)
    project_id = _validate_identifier("project_id", project_id)
    topic_text = _validate_topic(topic, require_topic)
    max_chars_value = _validate_max_chars(max_chars)
    options_value = _resolve_options(options)

    # Function-local: the vendored Digital_Humanities package owns ``src`` on
    # the path only after the host application binds the engine roots.
    from ..vault.agents import resolve_persona_folder

    try:
        raw_vault = resolve_persona_folder(user_id, project_id, folder)
    except (OSError, ValueError) as exc:
        raise DeliberationError(str(exc)) from exc
    if not raw_vault.is_dir():
        label = "Persona folder" if str(folder or "").strip() else "Vault path"
        raise DeliberationError(f"{label} '{raw_vault}' not found.")
    vault_root = raw_vault.resolve()

    scheme_path = _resolve_scheme_path(vault_root, scheme)
    try:
        parsed_scheme = parse_deliberation_scheme(scheme_path)
    except OSError as exc:  # a readable header already implies a file, but race
        raise DeliberationError(
            f"scheme file could not be read: {scheme!r}") from exc
    scheme_rel_path = scheme_path.relative_to(vault_root).as_posix()

    scanned, warnings = _scan_agent_notes(vault_root)

    participants: List[AgentProfile] = []
    participant_models: List[str] = []
    participant_ids = set()
    speaker_by_id: Dict[str, str] = {}
    first_seen = list(dict.fromkeys(
        turn.speaker for turn in parsed_scheme.turns))
    for speaker in first_seen:
        agent_id, note = _resolve_speaker(speaker, scanned)
        if agent_id in speaker_by_id:
            raise DeliberationError(
                f"scheme speakers {speaker_by_id[agent_id]!r} and {speaker!r} "
                f"resolve to the same agent id {agent_id!r}")
        profile, raw_model = _build_participant(
            vault_root, speaker, agent_id, note, user_id)
        speaker_by_id[agent_id] = speaker
        participant_ids.add(agent_id)
        participants.append(profile)
        participant_models.append(raw_model)

    clients: Dict[str, Any] = {}
    if build_clients and client is None:
        for profile, raw_model in zip(participants, participant_models):
            if profile.model in clients:
                continue
            try:
                built, _ = resolve_chat_client(user_id, raw_model)
            except PersonaUnavailable as exc:
                raise DeliberationError(str(exc)) from exc
            clients[profile.model] = built

    skipped: List[Dict[str, str]] = []
    if options_value.observer_roster == "vault":
        observer_profiles = list(participants)
        for agent_id in sorted(scanned):
            if agent_id in participant_ids:
                continue
            note = _chosen_note(scanned[agent_id])
            profile, reason = _build_observer_profile(
                vault_root, agent_id, note, user_id)
            if profile is None:
                skipped.append({"agent_id": agent_id, "reason": reason})
                warnings.append(
                    f"observer_skipped: {agent_id} ({reason})")
                continue
            if build_clients and client is None and profile.model not in clients:
                try:
                    built, _ = resolve_chat_client(user_id, note.model)
                except PersonaUnavailable as exc:
                    reason = str(exc)
                    skipped.append({"agent_id": agent_id, "reason": reason})
                    warnings.append(
                        f"observer_skipped: {agent_id} ({reason})")
                    continue
                clients[profile.model] = built
            observer_profiles.append(profile)
        observers = tuple(
            sorted(observer_profiles, key=lambda profile: profile.agent_id))
    else:
        observers = tuple(
            sorted(participants, key=lambda profile: profile.agent_id))

    if build_clients and client is not None:
        for profile in list(participants) + list(observers):
            clients[profile.model] = client

    roster = RosterResolution(
        participants=tuple(participants),
        observers=observers,
        skipped=tuple(skipped),
        warnings=tuple(warnings),
    )
    return {
        "vault_root": vault_root,
        "scheme": parsed_scheme,
        "scheme_rel_path": scheme_rel_path,
        "roster": roster,
        "profiles": tuple(participants),
        "options": options_value,
        "topic": topic_text,
        "max_chars": max_chars_value,
        "clients": clients,
        "warnings": warnings,
    }


# ── the run: persistent sessions and the turn loop ──────────────────────────

#: A stopped run's manifest and final envelope carry this observation once.
_CLIENT_DISCONNECTED_WARNING = "client_disconnected"
_SELF_STANCE = "self"
_SELF_NOTE = "I made this claim."
_EMPTY_REPLY_ERROR = "returned an empty reply"


@dataclass
class PersonaSession:
    """One persona's persistent conversation for the whole run (§9.3).

    The system message is fixed at run start; every successful provider call
    appends its exact user message and the raw assistant content, so the next
    call sees the same conversation a chat client would.
    """

    profile: AgentProfile
    model: str
    client: Any
    system_prompt: str
    history: List[Dict[str, str]] = field(default_factory=list)
    #: ``el`` for a Greek-native persona; selects Greek scaffolding and the
    #: gentler Qwen repetition penalty.
    language: str = "en"


@dataclass(frozen=True)
class _ProviderReply:
    """One non-streaming provider attempt, successful or not."""

    ok: bool
    content: str
    ms: float
    prompt_chars: int
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    total_tokens: Optional[int] = None
    error: Optional[str] = None
    #: Provider calls made for this envelope (2 after a bleed retry).
    attempts: int = 1
    #: Foreign lowercase Latin words left in the guarded JSON field.
    bleed: Tuple[str, ...] = ()


logger = logging.getLogger("talos.core.deliberation.engine")


def _persist_experiment(event: str, data: dict[str, Any], *,
                        level: str = "info") -> None:
    """Write one network-deliberation event without failing the run."""
    try:
        from ..telemetry import log_experiment

        log_experiment(event, data, level=level)
    except Exception:  # noqa: BLE001 — telemetry must never break a run
        logger.debug("could not persist deliberation telemetry",
                     exc_info=True)


class _RunCancelled(Exception):
    """Internal: a Stop arrived after an active provider call."""


def _raise_if_cancelled(control: RunControl) -> None:
    """Honor Stop before any further provider call (§9.7, §14)."""
    if control.cancel_event.is_set():
        raise _RunCancelled()


def run_deliberation(
    *,
    user_id: str,
    project_id: str,
    topic: str,
    scheme: str = "",
    max_chars: int = DEFAULT_MAX_CHARS,
    options: DeliberationOptions = DeliberationOptions(),
    client: Optional["openai.OpenAI"] = None,
    model_override: Optional[str] = None,
    clock: Optional[Callable[[], float]] = None,
    control: Optional[RunControl] = None,
    live_apopsis: Optional[Any] = None,
    folder: str = "",
) -> Iterator[Dict[str, Any]]:
    """Run one deliberation, yielding the §11.1 event dictionaries.

    A preflight failure yields exactly one final envelope without a run id,
    artifacts or timing. Every later failure yields a final ``ok: false``
    after the manifest records it. Closing the generator is a stop: the
    ``finally`` block writes the terminal manifest and never yields.
    """
    control = control if control is not None else RunControl()
    clock_fn = clock if clock is not None else time.monotonic
    warnings: List[str] = []
    timing = TimingRecorder(
        "", clock=clock_fn, wall_clock=_utc_now, warnings=warnings)
    timing.start()
    run_created = False
    live = None

    # ── preflight: nothing is written until the plan is valid ───────────────
    try:
        prepared = _prepare_run(
            user_id=user_id,
            project_id=project_id,
            topic=topic,
            scheme=scheme,
            max_chars=max_chars,
            options=options,
            client=client,
            folder=folder,
        )
        if model_override is not None:
            prepared = _apply_model_override(
                prepared, model_override, user_id=user_id, client=client)
        vault_root = prepared["vault_root"]
        parsed_scheme = prepared["scheme"]
        scheme_rel_path = prepared["scheme_rel_path"]
        roster = prepared["roster"]
        options_value = prepared["options"]
        topic_text = prepared["topic"]
        max_chars_value = prepared["max_chars"]
        clients = prepared["clients"]
        _merge_warnings(warnings, prepared["warnings"])
        run_dir, run_id = create_run_directory(
            scheme_path=parsed_scheme.source_path, vault_root=vault_root)
        run_created = True
    except Exception as exc:  # noqa: BLE001 — a bad request is not a crash
        yield {
            "type": "final",
            "ok": False,
            "status": "failed",
            "error": _error_text(exc),
            "warnings": list(warnings),
        }
        return

    timing.set_run_id(run_id)
    if live_apopsis is not None and options_value.apopsis_live:
        live = live_apopsis
        bind = getattr(live, "bind", None)
        if callable(bind):
            bind(run_dir)
    elif options_value.apopsis_live:
        # A direct caller asked for live scoring but supplied no session; the
        # durable record names the effective behavior, not the wish.
        options_value = replace(options_value, apopsis_live=False)
    started_at = timing.snapshot().started_at
    records: List[TurnRecord] = []
    entries_by_agent: Dict[str, List[PersonalEntry]] = {
        profile.agent_id: [] for profile in roster.agents}
    speaker_profiles = dict(zip(
        dict.fromkeys(turn.speaker for turn in parsed_scheme.turns),
        roster.participants))
    session_profiles = roster.agents
    total_turns = len(parsed_scheme.turns)
    store: Optional[ArtifactStore] = None
    executor: Optional[ThreadPoolExecutor] = None
    terminal = False
    builder = AgentTurnBuilder(
        user_id=user_id, memory_enabled=options_value.memory_enabled)
    memory_records: List[Dict[str, Any]] = []
    evidence_records: List[Dict[str, Any]] = []

    def _finalize(status: str, error: Optional[str] = None) -> Dict[str, Any]:
        """Finish the run once: manifest, timing report and final envelope."""
        nonlocal terminal
        if control.client_disconnected.is_set():
            _merge_warnings(warnings, [_CLIENT_DISCONNECTED_WARNING])
        final_timing = timing.finish()
        terminal = True
        terminal_error: Optional[str] = None
        if store is not None:
            try:
                _merge_warnings(warnings, store.write_terminal(
                    status=status, timing=final_timing, error=error,
                    memory=memory_records, evidence=evidence_records))
            except Exception as exc:  # noqa: BLE001 — still answer the stream
                terminal_error = (
                    f"terminal write failed: {_error_text(exc)}")
                _merge_warnings(warnings, [terminal_error])
        ok = terminal_error is None and status in ("completed", "stopped")
        event: Dict[str, Any] = {
            "type": "final",
            "ok": ok,
            "status": status,
            "run_id": run_id,
            "turns_completed": len(records),
            "artifacts": (store.artifact_paths(vault_relative=True)
                          if store is not None else {}),
            "timing": final_timing.summary(options_value.token_accounting),
            "warnings": list(warnings),
        }
        if error is not None:
            event["error"] = error
        elif terminal_error is not None:
            event["error"] = terminal_error
        _persist_experiment(
            "network_deliberation_final",
            {
                "run_id": run_id,
                "user_id": user_id,
                "project_id": project_id,
                "topic": topic_text[:200],
                "status": status,
                "ok": ok,
                "turns_completed": len(records),
                "token_accounting": options_value.token_accounting,
                "warning_count": len(warnings),
                "error": error or terminal_error or "",
                "timing": final_timing.summary(
                    options_value.token_accounting),
            },
            level="error" if status == "failed" else "info",
        )
        return event

    def _live_sync(turn_index: int, *, settle: bool = False):
        """Ask the session for one event; a session fault is one warning."""
        if live is None:
            return None
        try:
            return live.sync(turn_index, settle=settle)
        except Exception as exc:  # noqa: BLE001 — never fail the deliberation
            try:
                from ..apopsis_bridge.live import _empty_snapshot
                snapshot = _empty_snapshot(str(exc))
            except Exception:  # noqa: BLE001 — even the fallback is optional
                snapshot = {
                    "stage": 1, "issue": {"key": "", "label": ""},
                    "roster": {"participants": [], "observers": [],
                               "agents": []},
                    "positions": [], "arguments": [], "votes": [],
                    "metrics": {}, "aspect_breakdown": {},
                    "stance_clusters": {}, "acceptance_mean": None,
                    "quality_mean": None, "acceptance_median": None,
                    "quality_median": None, "voted_turns": 0,
                    "total_turns": 0, "scored_positions": 0,
                    "unmatched": [], "artifacts": {},
                }
            return {
                "type": "apopsis",
                "run_id": run_id,
                "turn_index": turn_index,
                "source": getattr(live, "source", "local"),
                "status": "failed",
                "import_id": "",
                "snapshot": snapshot,
                "warnings": [f"Apopsis live view failed: {exc}"],
            }

    def _emit_final(status: str, error: Optional[str] = None):
        """Settle the live view, stop its server, then yield the final."""
        if live is not None and records and status == "completed":
            event = _live_sync(records[-1].index, settle=True)
            if event is not None:
                yield event
        if live is not None:
            try:
                live.close()
            except Exception:  # noqa: BLE001 — a close fault is not a run fault
                pass
        yield _finalize(status, error)

    try:
        store = ArtifactStore(
            run_dir=run_dir,
            vault_root=vault_root,
            run_id=run_id,
            topic=topic_text,
            max_chars=max_chars_value,
            options=options_value,
            scheme=parsed_scheme,
            scheme_rel_path=scheme_rel_path,
            roster=roster,
            profiles=session_profiles,
            started_at=started_at,
            warnings=warnings,
        )
        sessions = _build_sessions(
            session_profiles, clients, max_chars_value)
        _merge_warnings(warnings, store.write_initial(timing.snapshot()))

        yield {
            "type": "start",
            "run_id": run_id,
            "run_dir": run_dir.relative_to(vault_root).as_posix(),
            "canvas_path": store.artifact_paths(
                vault_relative=True)["canvas"],
            "topic": topic_text,
            "max_chars": max_chars_value,
            "scheme": scheme_rel_path,
            "options": _options_dict(options_value),
            "roster": {
                "participants": [
                    profile.agent_id for profile in roster.participants],
                "observers": [
                    profile.agent_id for profile in roster.observers],
                "agents": store.roster_agents(),
                "skipped": [dict(item) for item in roster.skipped],
            },
            "started_at": started_at,
            "turn_plan": [
                {
                    "index": turn.index,
                    "speaker": turn.speaker,
                    "label": speaker_profiles[turn.speaker].label,
                    "move": turn.move,
                    "target_concept": turn.target_concept,
                }
                for turn in parsed_scheme.turns
            ],
            "warnings": list(warnings),
        }

        executor = ThreadPoolExecutor(
            max_workers=max(1, len(roster.observers)),
            thread_name_prefix="deliberation-observer",
        )
        timing.begin_turns()

        for scheme_turn in parsed_scheme.turns:
            if control.cancel_event.is_set():
                yield from _emit_final("stopped")
                return

            profile = speaker_profiles[scheme_turn.speaker]
            session = sessions[profile.agent_id]
            timing.begin_turn(scheme_turn.index, profile.agent_id)
            yield {
                "type": "turn_start",
                "run_id": run_id,
                "turn": scheme_turn.index,
                "speaker": scheme_turn.speaker,
                "label": profile.label,
                "move": scheme_turn.move,
                "target_concept": scheme_turn.target_concept,
                "elapsed_ms": round(timing.snapshot().duration_ms, 1),
            }

            public_graph = render_public_graph(
                topic_text, records, language=session.language)
            private_log = render_private_entries(
                entries_by_agent[profile.agent_id],
                language=session.language)
            # §9.6: the target ids are the canvas's literal ``topic`` node plus
            # every committed ``turn_NNN`` node.
            allowed_targets = ["topic"] + [record.id for record in records]
            fallback_target = (records[-1].id if records else "topic")
            active_prompt = build_active_prompt(
                topic=topic_text,
                turn=scheme_turn,
                total_turns=total_turns,
                public_graph=public_graph,
                private_log=private_log,
                allowed_targets=allowed_targets,
                max_chars=max_chars_value,
                language=session.language,
            )
            agent_turn = builder.build(
                mode="deliberate",
                agent_id=profile.agent_id,
                system_prompt=session.system_prompt,
                mode_prompt=active_prompt,
                query=_active_memory_query(
                    topic=topic_text, turn=scheme_turn, records=records,
                    agent_id=profile.agent_id),
                history=session.history,
            )
            memory_records.append(_memory_record(
                turn=scheme_turn.index, role="active",
                agent_id=profile.agent_id, trace=agent_turn.trace))
            allowed_evidence_ids = (
                tuple(agent_turn.context.chunk_ids)
                if agent_turn.context is not None
                and agent_turn.context.used else ())
            _guard_context(session, agent_turn.user_prompt)

            # ── active call ─────────────────────────────────────────────────
            with timing.phase("active"):
                reply = _complete(session, agent_turn.user_prompt,
                                  clock=clock_fn, guard_key="reply")
            timing.add_active_call(_call_timing(
                session, role="active", turn=scheme_turn.index, attempt=1,
                result=reply))
            # A Stop wins over a transport error: no correction may follow.
            _raise_if_cancelled(control)
            if not reply.ok:
                raise DeliberationError(
                    f"active call for {profile.agent_id} failed: "
                    f"{reply.error}")
            _remember(session, agent_turn.user_prompt, reply.content)
            if not reply.content.strip():
                raise DeliberationError(
                    f"active call for {profile.agent_id} "
                    f"{_EMPTY_REPLY_ERROR}")

            # ── validation, format correction and shortening ────────────────
            parsed = _validate_active_reply(
                session=session,
                raw=reply.content,
                allowed_targets=allowed_targets,
                allowed_evidence_ids=allowed_evidence_ids,
                fallback_target=fallback_target,
                max_chars=max_chars_value,
                turn=scheme_turn.index,
                timing=timing,
                clock=clock_fn,
                control=control,
            )
            _merge_warnings(warnings, parsed.warnings)
            clean_reply = strip_chunk_ids(parsed.reply)
            if clean_reply != parsed.reply:
                parsed = replace(parsed, reply=clean_reply,
                                 char_count=len(clean_reply))
            evidence_records.append({
                "turn": scheme_turn.index,
                "agent_id": profile.agent_id,
                "evidence_ids": list(parsed.evidence_ids),
                "rejected_evidence_ids": list(parsed.rejected_evidence_ids),
            })

            if control.cancel_event.is_set():
                yield from _emit_final("stopped")
                return

            # ── commit the public turn ──────────────────────────────────────
            envelope = build_execution_envelope(
                agent_id=profile.agent_id,
                turn_index=scheme_turn.index,
                phase="deliberation",
                system_prompt=session.system_prompt,
                style_vector=profile.style_vector,
                persona_anchor=profile.persona_anchor,
                dialogue_scenario=topic_text,
                retrieved_chunk_ids=list(allowed_evidence_ids),
                model_id=session.model,
                temperature=profile.temperature,
                cognitive_mode="SYSTEM_2",
                cognitive_budget=int(
                    agent_turn.trace.get("token_capital") or 0),
                rag_context_budget=int(
                    agent_turn.trace.get("token_capital") or 0),
                thinking_budget_cap=0,
            )
            record = TurnRecord(
                index=scheme_turn.index,
                id=_turn_id(scheme_turn.index),
                speaker=scheme_turn.speaker,
                agent_id=profile.agent_id,
                label=profile.label,
                move=scheme_turn.move,
                target_concept=scheme_turn.target_concept,
                ontology_hint=scheme_turn.ontology_hint,
                reply=parsed.reply,
                responds_to=parsed.responds_to,
                relation=parsed.relation,
                char_count=parsed.char_count,
                max_chars=max_chars_value,
                truncated=parsed.truncated,
                evidence_ids=parsed.evidence_ids,
                rejected_evidence_ids=parsed.rejected_evidence_ids,
                aspect=parsed.aspect,
                execution_envelope=envelope.to_dict(),
            )
            with timing.phase("commit"):
                records.append(record)
                _merge_warnings(
                    warnings, store.write_turn(
                        records, timing.snapshot(), memory=memory_records,
                        evidence=evidence_records))

            # ── deterministic self-observation ──────────────────────────────
            with timing.phase("self_observation"):
                entries_by_agent[profile.agent_id].append(PersonalEntry(
                    turn=record.index,
                    speaker=record.speaker,
                    speaker_label=record.label,
                    public_claim=record.reply,
                    relation=record.relation,
                    targets=record.responds_to,
                    stance=_SELF_STANCE,
                    note=_SELF_NOTE,
                    fallback=False,
                ))
                store.write_personal_logs({
                    profile.agent_id: list(
                        entries_by_agent[profile.agent_id])})

            # ── the passive observer wall ───────────────────────────────────
            observer_profiles = sorted(
                (observer for observer in roster.observers
                 if observer.agent_id != profile.agent_id),
                key=lambda observer: observer.agent_id)
            observer_graph = render_public_graph(
                topic_text, records, language=session.language)
            observer_memory_query = _observer_memory_query(
                topic=topic_text, record=record)
            observer_prompts = {
                observer.agent_id: render_private_entries(
                    entries_by_agent[observer.agent_id],
                    language=sessions[observer.agent_id].language)
                for observer in observer_profiles}
            outcomes: List[ObserverOutcome] = []
            with timing.phase("observer_wall"):
                futures = [
                    (observer, executor.submit(
                        _observe_turn,
                        session=sessions[observer.agent_id],
                        record=record,
                        public_graph=observer_graph,
                        private_log=observer_prompts[observer.agent_id],
                        turn_index=record.index,
                        clock=clock_fn,
                        builder=builder,
                        memory_query=observer_memory_query,
                    ))
                    for observer in observer_profiles
                ]
                for observer, future in futures:
                    (entry, calls, outcome, observer_warnings,
                     memory_record) = future.result()
                    for call in calls:
                        timing.add_observer_call(call)
                    _merge_warnings(warnings, observer_warnings)
                    entries_by_agent[observer.agent_id].append(entry)
                    outcomes.append(outcome)
                    memory_records.append(memory_record)
                if observer_profiles:
                    store.write_personal_logs({
                        observer.agent_id: list(
                            entries_by_agent[observer.agent_id])
                        for observer in observer_profiles})
                    store.write_memory(memory_records)

            turn_timing = timing.end_turn(reply_chars=parsed.char_count)
            last_active = (turn_timing.active_attempts[-1]
                           if turn_timing.active_attempts else None)
            yield {
                "type": "turn",
                "run_id": run_id,
                "turn": {
                    "index": record.index,
                    "id": record.id,
                    "speaker": record.speaker,
                    "agent_id": record.agent_id,
                    "label": record.label,
                    "move": record.move,
                    "target_concept": record.target_concept,
                    "ontology_hint": record.ontology_hint,
                    "reply": record.reply,
                    "responds_to": list(record.responds_to),
                    "relation": record.relation,
                    "aspect": record.aspect,
                    "char_count": record.char_count,
                    "max_chars": record.max_chars,
                    "truncated": record.truncated,
                    "evidence_ids": list(record.evidence_ids),
                    "rejected_evidence_ids": list(
                        record.rejected_evidence_ids),
                    "execution_envelope": dict(record.execution_envelope),
                },
                "timing": {
                    "active_ms": round(turn_timing.active_ms, 1),
                    "validation_ms": round(turn_timing.validation_ms, 1),
                    "commit_ms": round(turn_timing.commit_ms, 1),
                    "self_observation_ms": round(
                        turn_timing.self_observation_ms, 1),
                    "observer_wall_ms": round(
                        turn_timing.observer_wall_ms, 1),
                    "turn_total_ms": round(turn_timing.turn_total_ms, 1),
                    "unaccounted_ms": round(
                        max(0.0, turn_timing.unaccounted_ms), 1),
                    "active_attempt_count": len(
                        turn_timing.active_attempts),
                    "observer_call_count": len(turn_timing.observer_calls),
                    "prompt_tokens": (
                        last_active.prompt_tokens
                        if last_active is not None else None),
                    "completion_tokens": (
                        last_active.completion_tokens
                        if last_active is not None else None),
                    "total_tokens": (
                        last_active.total_tokens
                        if last_active is not None else None),
                },
            }
            yield {
                "type": "observations",
                "run_id": run_id,
                "turn": record.index,
                "timing": {
                    "observer_wall_ms": round(
                        turn_timing.observer_wall_ms, 1),
                    "observer_compute_ms": round(sum(
                        call.ms for call in turn_timing.observer_calls), 1),
                },
                "observers": [
                    {
                        "agent_id": outcome.agent_id,
                        "label": outcome.label,
                        "stance": outcome.stance,
                        "fallback": outcome.fallback,
                        "ms": round(outcome.ms, 1),
                        "total_tokens": outcome.total_tokens,
                    }
                    for outcome in outcomes
                ],
            }
            if (live is not None and record.index < total_turns
                    and not control.cancel_event.is_set()):
                # The last turn is settled with the longer final wait just
                # before ``final``; syncing it twice would only churn. A Stop
                # during the observer wall skips this sync and finalizes at
                # the loop head instead of waiting on a remote host.
                apopsis_event = _live_sync(record.index)
                if apopsis_event is not None:
                    yield apopsis_event

        yield from _emit_final("completed")
    except GeneratorExit:
        raise
    except _RunCancelled:
        yield from _emit_final("stopped")
        return
    except DeliberationError as exc:
        yield from _emit_final("failed", _error_text(exc))
        return
    except Exception as exc:  # noqa: BLE001 — report, never crash the caller
        yield from _emit_final("failed", _error_text(exc))
        return
    finally:
        if executor is not None:
            executor.shutdown(wait=False)
        if live is not None:
            try:
                live.close()
            except Exception:  # noqa: BLE001 — never mask GeneratorExit
                pass
        if not terminal and run_created:
            # A closed or abandoned generator is a stop; the durable record
            # is the manifest, so this path must not yield.
            try:
                _finalize("stopped")
            except Exception:  # noqa: BLE001 — never mask GeneratorExit
                pass


def _apply_model_override(
    prepared: Dict[str, Any],
    model_override: str,
    *,
    user_id: str,
    client: Optional["openai.OpenAI"],
) -> Dict[str, Any]:
    """Rewrite the effective model on every profile, client map and roster."""
    if not isinstance(model_override, str) or not model_override.strip():
        raise DeliberationError(
            "model_override must be a non-empty string")
    override = model_override.strip()
    roster: RosterResolution = prepared["roster"]
    participants = tuple(
        replace(profile, model=override)
        for profile in roster.participants)
    observers = tuple(
        replace(profile, model=override) for profile in roster.observers)
    override_roster = RosterResolution(
        participants=participants,
        observers=observers,
        skipped=roster.skipped,
        warnings=roster.warnings,
    )
    if client is not None:
        clients: Dict[str, Any] = {override: client}
    elif override in prepared["clients"]:
        clients = {override: prepared["clients"][override]}
    else:
        try:
            built, _ = resolve_chat_client(user_id, override)
        except PersonaUnavailable as exc:
            raise DeliberationError(str(exc)) from exc
        clients = {override: built}
    updated = dict(prepared)
    updated["roster"] = override_roster
    updated["profiles"] = participants
    updated["clients"] = clients
    return updated


def _build_sessions(
    profiles: Sequence[AgentProfile],
    clients: Dict[str, Any],
    max_chars: int,
) -> Dict[str, PersonaSession]:
    """One persistent chat session per roster member, keyed by agent id."""
    sessions: Dict[str, PersonaSession] = {}
    for profile in profiles:
        client = clients.get(profile.model)
        if client is None:
            raise DeliberationError(
                f"no provider client resolved for model {profile.model!r}")
        language = resolve_prompt_language(profile.system_prompt)
        sessions[profile.agent_id] = PersonaSession(
            profile=profile,
            model=profile.model,
            client=client,
            language=language,
            system_prompt=build_system_prompt(
                profile.system_prompt, max_chars, language=language),
        )
    return sessions


def _validate_active_reply(
    *,
    session: PersonaSession,
    raw: str,
    allowed_targets: Sequence[str],
    allowed_evidence_ids: Sequence[str],
    fallback_target: str,
    max_chars: int,
    turn: int,
    timing: TimingRecorder,
    clock: Callable[[], float],
    control: RunControl,
):
    """Parse the speaker envelope, retrying once for format and once for size.

    A transport failure on either retry fails the run (§9.8); an unusable
    reply after one correction never becomes a canned public claim. Provider
    time -- including both retries -- is measured under the ``active`` phase
    (§9.9), and a Stop is honored before each retry is attempted.
    """
    # The first call is attempt 1; each correction or shorten call increments,
    # so a shorten-only retry is attempt 2 and correction-then-shorten is 3.
    attempt = 1
    try:
        with timing.phase("validation"):
            parsed = parse_active_reply(
                raw,
                allowed_targets=allowed_targets,
                allowed_evidence_ids=allowed_evidence_ids,
                fallback_target=fallback_target,
                max_chars=max_chars,
            )
    except PromptParseError as first_error:
        attempt += 1
        correction_prompt = build_format_correction_prompt(
            raw, language=session.language)
        _guard_context(session, correction_prompt)
        with timing.phase("active"):
            corrected = _complete(session, correction_prompt, clock=clock,
                                  guard_key="reply")
        timing.add_active_call(_call_timing(
            session, role="active", turn=turn, attempt=attempt,
            result=corrected))
        _raise_if_cancelled(control)
        _require_active_call(session, corrected, "format-correction")
        _remember(session, correction_prompt, corrected.content)
        if not corrected.content.strip():
            raise DeliberationError(
                f"format-correction call for {session.profile.agent_id} "
                f"{_EMPTY_REPLY_ERROR}") from first_error
        try:
            with timing.phase("validation"):
                parsed = parse_active_reply(
                    corrected.content,
                    allowed_targets=allowed_targets,
                    allowed_evidence_ids=allowed_evidence_ids,
                    fallback_target=fallback_target,
                    max_chars=max_chars,
                )
        except PromptParseError as second_error:
            raise DeliberationError(
                f"active reply for {session.profile.agent_id} was unusable "
                f"after one format correction: {second_error}"
            ) from second_error

    if parsed.over_limit:
        attempt += 1
        shorten_prompt = build_shorten_prompt(
            parsed.reply, parsed.char_count, max_chars,
            language=session.language)
        _guard_context(session, shorten_prompt)
        with timing.phase("active"):
            shortened = _complete(session, shorten_prompt, clock=clock,
                                  guard_key="reply")
        timing.add_active_call(_call_timing(
            session, role="active", turn=turn, attempt=attempt,
            result=shortened))
        _raise_if_cancelled(control)
        _require_active_call(session, shortened, "shorten")
        _remember(session, shorten_prompt, shortened.content)
        if not shortened.content.strip():
            raise DeliberationError(
                f"shorten call for {session.profile.agent_id} "
                f"{_EMPTY_REPLY_ERROR}")
        try:
            with timing.phase("validation"):
                parsed = parse_active_reply(
                    shortened.content,
                    allowed_targets=allowed_targets,
                    allowed_evidence_ids=allowed_evidence_ids,
                    fallback_target=fallback_target,
                    max_chars=max_chars,
                )
        except PromptParseError as exc:
            raise DeliberationError(
                f"shortened reply for {session.profile.agent_id} was "
                f"unusable: {exc}") from exc
        if parsed.over_limit:
            parsed = parsed.with_truncation()
    return parsed


def _observe_turn(
    *,
    session: PersonaSession,
    record: TurnRecord,
    public_graph: str,
    private_log: str,
    turn_index: int,
    clock: Callable[[], float],
    builder: AgentTurnBuilder,
    memory_query: str,
) -> Tuple[PersonalEntry, List[CallTiming], ObserverOutcome, List[str],
           Dict[str, Any]]:
    """One observer's private update; it never invents a position (§9.8).

    A transport failure is recorded once and falls back without a retry; an
    unusable reply earns one format-correction retry. Either path yields a
    ``neutral`` fallback whose note names a fixed failure class -- never raw
    exception text, which can carry the base URL or a key fragment -- and the
    run continues (§9.6 step 8).
    """
    profile = session.profile
    calls: List[CallTiming] = []
    warnings: List[str] = []

    prompt = build_observer_prompt(
        turn=record, public_graph=public_graph, private_log=private_log,
        language=session.language)
    agent_turn = builder.build(
        mode="observe", agent_id=profile.agent_id,
        system_prompt=session.system_prompt, mode_prompt=prompt,
        query=memory_query, history=session.history)
    memory_record = _memory_record(
        turn=turn_index, role="observer", agent_id=profile.agent_id,
        trace=agent_turn.trace)
    _guard_context(session, agent_turn.user_prompt)
    result = _complete(session, agent_turn.user_prompt, clock=clock,
                       guard_key="note")
    if not result.ok:
        calls.append(_call_timing(
            session, role="observer", turn=turn_index, attempt=1,
            result=result, ok=False, fallback=True))
        return _observer_fallback(
            profile, record, turn_index, calls, warnings, "transport error",
            memory_record)

    _remember(session, agent_turn.user_prompt, result.content)
    try:
        parsed = parse_observation(result.content)
    except PromptParseError:
        calls.append(_call_timing(
            session, role="observer", turn=turn_index, attempt=1,
            result=result, ok=False))
        retry_prompt = build_observer_format_correction_prompt(
            result.content, language=session.language)
        _guard_context(session, retry_prompt)
        retry = _complete(session, retry_prompt, clock=clock,
                          guard_key="note")
        if not retry.ok:
            calls.append(_call_timing(
                session, role="observer", turn=turn_index, attempt=2,
                result=retry, ok=False, fallback=True))
            return _observer_fallback(
                profile, record, turn_index, calls, warnings,
                "transport error", memory_record)
        _remember(session, retry_prompt, retry.content)
        try:
            parsed = parse_observation(retry.content)
        except PromptParseError:
            calls.append(_call_timing(
                session, role="observer", turn=turn_index, attempt=2,
                result=retry, ok=False, fallback=True))
            return _observer_fallback(
                profile, record, turn_index, calls, warnings,
                _observation_failure_reason(retry.content), memory_record)
        calls.append(_call_timing(
            session, role="observer", turn=turn_index, attempt=2,
            result=retry))
        answered = retry
    else:
        calls.append(_call_timing(
            session, role="observer", turn=turn_index, attempt=1,
            result=result))
        answered = result

    warnings.extend(parsed.warnings)
    entry = PersonalEntry(
        turn=turn_index,
        speaker=record.speaker,
        speaker_label=record.label,
        public_claim=record.reply,
        relation=record.relation,
        targets=record.responds_to,
        stance=parsed.stance,
        note=parsed.note,
        fallback=False,
        aspect=parsed.aspect,
    )
    outcome = ObserverOutcome(
        agent_id=profile.agent_id,
        label=profile.label,
        stance=parsed.stance,
        fallback=False,
        ms=answered.ms,
        total_tokens=answered.total_tokens,
    )
    return entry, calls, outcome, warnings, memory_record


def _observer_fallback(
    profile: AgentProfile,
    record: TurnRecord,
    turn_index: int,
    calls: List[CallTiming],
    warnings: List[str],
    reason: str,
    memory_record: Dict[str, Any],
) -> Tuple[PersonalEntry, List[CallTiming], ObserverOutcome, List[str],
           Dict[str, Any]]:
    """A neutral fallback entry naming a fixed failure class, not a claim."""
    entry = PersonalEntry(
        turn=turn_index,
        speaker=record.speaker,
        speaker_label=record.label,
        public_claim=record.reply,
        relation=record.relation,
        targets=record.responds_to,
        stance="neutral",
        note=f"Observation unavailable: {reason}",
        fallback=True,
    )
    outcome = ObserverOutcome(
        agent_id=profile.agent_id,
        label=profile.label,
        stance="neutral",
        fallback=True,
        ms=calls[-1].ms if calls else 0.0,
        total_tokens=None,
    )
    warnings.append(f"observer_fallback: {profile.agent_id} ({reason})")
    return entry, calls, outcome, warnings, memory_record


def _observation_failure_reason(content: str) -> str:
    """Classify an unusable observer reply into one fixed fallback phrase.

    ``invalid reply`` means no JSON object could be extracted at all;
    ``invalid observation`` means the JSON parsed but did not carry a usable
    observation envelope.
    """
    try:
        extract_json_object(content)
    except PromptParseError:
        return "invalid reply"
    return "invalid observation"


def _bleed_in_json(raw: str, key: str) -> Tuple[str, ...]:
    """Foreign lowercase Latin words in one JSON field, or empty."""
    try:
        payload = extract_json_object(raw)
    except PromptParseError:
        return ()
    value = payload.get(key)
    if not isinstance(value, str):
        return ()
    return foreign_script_words(value)


def _complete(
    session: PersonaSession,
    prompt: str,
    *,
    clock: Callable[[], float],
    guard_key: Optional[str] = None,
    seed_override: Optional[int] = None,
) -> _ProviderReply:
    """Make one non-streaming Chat Completions call and measure it.

    In a Greek session the call carries the gentler Qwen repetition penalty
    (1.06). When ``guard_key`` names a JSON field, a single retry with
    ``seed + 1`` is made if that field contains foreign lowercase Latin
    words; the retry is kept only when it does not increase the bleed.
    """
    messages: List[Dict[str, str]] = [
        {"role": "system", "content": session.system_prompt}]
    messages.extend(session.history)
    messages.append({"role": "user", "content": prompt})

    def call(seed: Optional[int]) -> Tuple[Optional[Any], Optional[str], str]:
        kwargs: Dict[str, Any] = {
            "model": session.model,
            "messages": messages,
            "stream": False,
        }
        if session.profile.temperature is not None:
            kwargs["temperature"] = session.profile.temperature
        for key in ("top_p", "seed", "max_tokens"):
            value = getattr(session.profile, key, None)
            if value is not None:
                kwargs[key] = value
        if seed is not None:
            kwargs["seed"] = int(seed)
        if session.language == "el" and uses_greek_repetition_penalty(
                session.model):
            kwargs["extra_body"] = {"repetition_penalty": 1.06}
        started = _clock_value(clock)
        try:
            response = session.client.chat.completions.create(**kwargs)
        except Exception as exc:  # noqa: BLE001 — transport and SDK failures
            return None, None, _error_text(exc)
        usage = _usage_of(response)
        return response, _content_of(response), ""

    def result(response, content: str, error: str, *,
               attempts: int = 1, bleed: Tuple[str, ...] = ()) -> _ProviderReply:
        if response is None:
            return _ProviderReply(
                ok=False, content="", ms=0.0, prompt_chars=len(prompt),
                error=error, attempts=attempts, bleed=bleed)
        prompt_tokens, completion_tokens, total_tokens = _usage_of(response)
        return _ProviderReply(
            ok=True, content=content or "", ms=0.0,
            prompt_chars=len(prompt),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            attempts=attempts, bleed=bleed)

    started = _clock_value(clock)
    response, content, error = call(seed_override)
    elapsed = _elapsed_ms(clock, started)
    if response is None:
        return _ProviderReply(
            ok=False, content="", ms=elapsed, prompt_chars=len(prompt),
            error=error)
    first = replace(result(response, content or "", ""), ms=elapsed)
    if not guard_key or not first.content or session.language != "el":
        return first
    bleed = _bleed_in_json(first.content, guard_key)
    if not bleed:
        return first
    retry_started = _clock_value(clock)
    retry_response, retry_content, retry_error = call(
        retry_seed(session.profile.seed, 1))
    retry_elapsed = _elapsed_ms(clock, retry_started)
    if retry_response is None or not retry_content:
        return replace(first, bleed=bleed)
    retry_bleed = _bleed_in_json(retry_content, guard_key)
    if len(retry_bleed) > len(bleed):
        return replace(first, attempts=2, bleed=bleed)
    if retry_bleed:
        logger.warning(
            "[deliberation] Greek bleed survived one retry for %s: %s",
            session.profile.agent_id, ", ".join(retry_bleed[:8]))
    return replace(
        result(retry_response, retry_content, "", attempts=2,
               bleed=retry_bleed),
        ms=elapsed + retry_elapsed)


def _remember(session: PersonaSession, prompt: str, raw_content: str) -> None:
    """Append one successful exchange to the persona's persistent history."""
    session.history.append({"role": "user", "content": prompt})
    session.history.append({"role": "assistant", "content": raw_content})


def _guard_context(session: PersonaSession, prompt: str) -> None:
    """Refuse to send a conversation that has outgrown the context budget."""
    total = (
        len(session.system_prompt)
        + sum(len(message.get("content") or "")
              for message in session.history)
        + len(prompt)
    )
    if total > MAX_CONTEXT_CHARS:
        raise DeliberationContextTooLarge(
            f"deliberation context exceeds {MAX_CONTEXT_CHARS} characters")


def _require_active_call(
    session: PersonaSession, reply: _ProviderReply, what: str,
) -> None:
    if not reply.ok:
        raise DeliberationError(
            f"{what} call for {session.profile.agent_id} failed: "
            f"{reply.error}")


def _call_timing(
    session: PersonaSession,
    *,
    role: str,
    turn: int,
    attempt: int,
    result: _ProviderReply,
    ok: Optional[bool] = None,
    fallback: bool = False,
) -> CallTiming:
    return CallTiming(
        agent_id=session.profile.agent_id,
        role=role,
        turn=turn,
        attempt=attempt,
        model=session.model,
        ok=result.ok if ok is None else ok,
        ms=result.ms,
        prompt_chars=result.prompt_chars,
        reply_chars=len(result.content),
        prompt_tokens=result.prompt_tokens,
        completion_tokens=result.completion_tokens,
        total_tokens=result.total_tokens,
        fallback=fallback,
    )


def _content_of(response: Any) -> str:
    """Visible reply text, with any private reasoning trace stripped."""
    try:
        message = response.choices[0].message
        content = message.content
    except (AttributeError, IndexError, KeyError, TypeError):
        return ""
    if not isinstance(content, str):
        return ""
    try:
        from ..agent.deepthought import extract_message_reasoning

        visible, _reasoning = extract_message_reasoning(message, content)
        return visible
    except Exception:  # noqa: BLE001 — never fail a turn on trace stripping
        return content


def _usage_of(response: Any) -> Tuple[
        Optional[int], Optional[int], Optional[int]]:
    usage = getattr(response, "usage", None)
    if usage is None:
        return None, None, None
    prompt = getattr(usage, "prompt_tokens", None)
    completion = getattr(usage, "completion_tokens", None)
    total = getattr(usage, "total_tokens", None)
    if prompt is None or completion is None or total is None:
        return None, None, None
    return int(prompt), int(completion), int(total)


def _clock_value(clock: Callable[[], float]) -> float:
    try:
        return float(clock())
    except Exception:  # noqa: BLE001 — the stopwatch must not fail a turn
        return 0.0


def _elapsed_ms(clock: Callable[[], float], started: float) -> float:
    try:
        return max(0.0, (float(clock()) - started) * 1000.0)
    except Exception:  # noqa: BLE001 — same rule as the recorder
        return 0.0


def _turn_id(index: int) -> str:
    return f"turn_{index:03d}"


def _bounded_memory_query(parts: Sequence[str]) -> str:
    """Join non-empty query parts and cap the embedding input."""
    text = "\n\n".join(
        str(part).strip() for part in parts if part and str(part).strip())
    return text[:_MEMORY_QUERY_CHARS]


def _active_memory_query(*, topic: str, turn: SchemeTurn,
                         records: Sequence[TurnRecord],
                         agent_id: str) -> str:
    """The speaker's retrieval query: topic, move, concept and an opponent."""
    parts = [topic, turn.move, turn.target_concept, turn.ontology_hint]
    opponent = next(
        (record for record in reversed(records)
         if record.agent_id != agent_id), None)
    if opponent is None and records:
        opponent = records[-1]
    if opponent is not None:
        parts.append(f"{opponent.label}: {opponent.reply}")
    return _bounded_memory_query(parts)


def _observer_memory_query(*, topic: str, record: TurnRecord) -> str:
    """The observer's retrieval query: the topic plus the turn it just read."""
    return _bounded_memory_query([topic, f"{record.label}: {record.reply}"])


def _memory_record(*, turn: int, role: str, agent_id: str,
                   trace: Mapping[str, Any]) -> Dict[str, Any]:
    """Freeze one retrieval decision for ``run.json``; ids only, no text."""
    chunk_ids: List[str] = []
    chunks = trace.get("chunks")
    for chunk in chunks if isinstance(chunks, (list, tuple)) else ():
        if isinstance(chunk, Mapping):
            chunk_id = chunk.get("chunk_id")
            if isinstance(chunk_id, str) and chunk_id:
                chunk_ids.append(chunk_id)
    return {
        "turn": int(turn),
        "role": role,
        "agent_id": agent_id,
        "query": str(trace.get("query") or ""),
        "reason": str(trace.get("reason") or ""),
        "retrieved_chunk_ids": chunk_ids,
    }


def _options_dict(options: DeliberationOptions) -> Dict[str, Any]:
    return {
        "observer_roster": options.observer_roster,
        "on_disconnect": options.on_disconnect,
        "token_accounting": options.token_accounting,
        "memory_enabled": options.memory_enabled,
        "apopsis_live": options.apopsis_live,
    }


def _error_text(exc: BaseException) -> str:
    text = str(exc)
    return text if text else type(exc).__name__


def _append_warning(warnings: List[str], warning: str) -> None:
    if warning not in warnings:
        warnings.append(warning)


def _merge_warnings(warnings: List[str], more: Sequence[str]) -> None:
    for warning in more:
        _append_warning(warnings, warning)


# ── request validation ──────────────────────────────────────────────────────

def _validate_identifier(name: str, value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise DeliberationError(f"{name} must be a non-empty string")
    return value.strip()


def _validate_topic(topic: object, require_topic: bool) -> str:
    if not isinstance(topic, str):
        raise DeliberationError("topic must be a string")
    text = topic.strip()
    if require_topic and not text:
        raise DeliberationError("topic must be a non-empty string")
    if len(text) > MAX_TOPIC_CHARS:
        raise DeliberationError(
            f"topic must be at most {MAX_TOPIC_CHARS} characters "
            f"(got {len(text)})")
    return text


def _validate_max_chars(max_chars: object) -> int:
    # ``bool`` is an ``int`` subclass; ``True`` is not a character ceiling.
    if isinstance(max_chars, bool) or not isinstance(max_chars, int):
        raise DeliberationError(
            f"max_chars must be an integer (got {max_chars!r})")
    if not MIN_MAX_CHARS <= max_chars <= MAX_MAX_CHARS:
        raise DeliberationError(
            f"max_chars must be between {MIN_MAX_CHARS} and {MAX_MAX_CHARS} "
            f"(got {max_chars})")
    return max_chars


def _resolve_options(
        options: Optional[DeliberationOptions]) -> DeliberationOptions:
    if options is None:
        return DeliberationOptions()
    if not isinstance(options, DeliberationOptions):
        raise DeliberationError(
            f"options must be DeliberationOptions (got {options!r})")
    try:
        validate_options(options)
    except ValueError as exc:
        raise DeliberationError(str(exc)) from exc
    return options


# ── scheme path containment ─────────────────────────────────────────────────

def _resolve_scheme_path(vault_root: Path, scheme: object) -> Path:
    """Resolve a vault-relative scheme path or refuse it by value.

    Refused: a non-string, an absolute path, any ``..`` part, a non-``.md``
    suffix, a symlink at any component below the vault, a resolved path that
    leaves the vault, and a missing file.
    """
    if not isinstance(scheme, str):
        raise DeliberationError(
            f"scheme must be a vault-relative path string (got {scheme!r})")
    raw = scheme if scheme else DEFAULT_SCHEME_PATH

    if Path(raw).is_absolute():
        raise DeliberationError(
            f"scheme path must be vault-relative, got {raw!r}")
    raw_parts = Path(raw).parts
    if any(part == ".." for part in raw_parts):
        raise DeliberationError(
            f"scheme path may not contain '..', got {raw!r}")
    if Path(raw).suffix.lower() != _SCHEME_SUFFIX:
        raise DeliberationError(
            f"scheme path must be a Markdown .md file, got {raw!r}")

    current = vault_root
    for part in raw_parts:
        current = current / part
        if current.is_symlink():
            raise DeliberationError(
                f"scheme path may not contain a symlink, got {raw!r}")

    candidate = vault_root / raw
    try:
        resolved = candidate.resolve()
    except (OSError, RuntimeError) as exc:
        raise DeliberationError(
            f"scheme path could not be resolved, got {raw!r}") from exc
    if not resolved.is_relative_to(vault_root):
        raise DeliberationError(
            f"scheme path escapes the vault, got {raw!r}")
    if not resolved.is_file():
        raise DeliberationError(f"scheme file not found, got {raw!r}")
    return resolved


# ── agent-note scan ─────────────────────────────────────────────────────────

def _scan_agent_notes(
        vault_root: Path) -> Tuple[Dict[str, Tuple[_ScannedNote, ...]],
                                   List[str]]:
    """Map every effective agent id to its sorted candidate notes.

    Unreadable notes and symlinks that resolve outside the vault are skipped;
    a note whose frontmatter cannot be parsed but whose raw header still
    declares ``type: agent-workflow-node`` is kept as an unreadable candidate
    so a vault roster can report why it was skipped.
    """
    grouped: Dict[str, List[_ScannedNote]] = {}
    seen: set[Path] = set()
    for candidate in sorted(vault_root.glob("**/*.md")):
        try:
            resolved = candidate.resolve()
        except (OSError, RuntimeError):
            continue
        if not resolved.is_relative_to(vault_root) or not resolved.is_file():
            continue
        if resolved in seen:  # an in-vault symlink to a note already read
            continue
        seen.add(resolved)
        rel_path = resolved.relative_to(vault_root).as_posix()

        try:
            post = frontmatter.load(resolved)
        except Exception:  # noqa: BLE001 — one bad note must not stop a scan
            if _declares_agent_node(resolved):
                note = _ScannedNote(
                    agent_id=resolved.stem,
                    stem=resolved.stem,
                    path=resolved,
                    rel_path=rel_path,
                    model="",
                    label="",
                    stage=None,
                    readable=False,
                )
                grouped.setdefault(note.agent_id, []).append(note)
            continue

        metadata = post.metadata or {}
        if metadata.get("type") != _AGENT_NODE_TYPE:
            continue
        note = _ScannedNote(
            agent_id=str(metadata.get("agent_id") or resolved.stem),
            stem=resolved.stem,
            path=resolved,
            rel_path=rel_path,
            model=_raw_text(metadata.get("model")),
            label=_raw_text(metadata.get("label")),
            stage=_raw_text(metadata.get("stage")) or None,
            readable=True,
        )
        grouped.setdefault(note.agent_id, []).append(note)

    scanned: Dict[str, Tuple[_ScannedNote, ...]] = {}
    warnings: List[str] = []
    for agent_id in sorted(grouped):
        notes = tuple(sorted(grouped[agent_id],
                             key=lambda note: note.rel_path))
        scanned[agent_id] = notes
        if len(notes) > 1:
            warnings.append(
                f"duplicate agent id {agent_id!r}; "
                f"using {_chosen_note(notes).rel_path}")
    return scanned, warnings


def _chosen_note(notes: Tuple[_ScannedNote, ...]) -> _ScannedNote:
    """Return a readable note when one exists, else the first candidate."""
    for note in notes:
        if note.readable:
            return note
    return notes[0]


def _declares_agent_node(path: Path) -> bool:
    """True when an unparsable note's raw header names the agent node type."""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False
    lines = text[:_HEADER_PROBE_CHARS].splitlines()
    if not lines or lines[0].strip() != "---":
        return False
    for line in lines[1:]:
        stripped = line.strip()
        if stripped == "---":
            break
        if _AGENT_TYPE_LINE.match(stripped):
            return True
    return False


def _raw_text(value: object) -> str:
    return "" if value is None else str(value).strip()


# ── speaker and profile resolution ──────────────────────────────────────────

def _resolve_speaker(
        speaker: str,
        scanned: Dict[str, Tuple[_ScannedNote, ...]],
) -> Tuple[str, _ScannedNote]:
    """Resolve a scheme speaker name to one note's effective agent id.

    A speaker names either the declared agent id or the file stem (§8.1's
    supplied notes make the two identical). Matching two different ids is an
    ambiguous id and is refused rather than guessed at.
    """
    matched_ids = set()
    for agent_id, notes in scanned.items():
        for note in notes:
            if speaker == agent_id or speaker == note.stem:
                matched_ids.add(agent_id)
    if not matched_ids:
        raise DeliberationError(
            f"scheme speaker {speaker!r} has no agent-workflow-node note "
            "in the vault")
    if len(matched_ids) > 1:
        names = ", ".join(repr(agent_id) for agent_id in sorted(matched_ids))
        raise DeliberationError(
            f"scheme speaker {speaker!r} is ambiguous between agent ids "
            f"{names}")
    agent_id = next(iter(matched_ids))
    return agent_id, _chosen_note(scanned[agent_id])


def _load_persona(vault_root: Path, agent_id: str,
                  user_id: str) -> Optional[VaultAgent]:
    """The canonical record when one exists, else the scanner-chosen note.

    The scheme scanner has already resolved duplicate vault declarations to
    one deterministic note (``_chosen_note``); ``resolve_agent_note``'s vault
    fallback would instead refuse that ambiguity, so the fallback here reads
    the chosen note directly. A canonical record still wins, and a symlinked
    canonical record is still refused.
    """
    try:
        validated = validate_agent_id(agent_id)
    except AgentIdError:
        return load_agent(vault_root, agent_id)
    canonical = agent_library_dir(user_id) / validated / "agent.md"
    if canonical.exists() or canonical.is_symlink():
        return resolve_agent_note(user_id, validated)
    return load_agent(vault_root, agent_id)


def _build_participant(
        vault_root: Path,
        speaker: str,
        agent_id: str,
        note: _ScannedNote,
        user_id: str,
) -> Tuple[AgentProfile, str]:
    """Return the participant profile and the raw model it declared."""
    if not note.readable:
        raise DeliberationError(
            f"scheme speaker {speaker!r} note is unreadable")
    if not note.model:
        raise DeliberationError(
            f"scheme speaker {speaker!r} note has no model")
    try:
        agent = _load_persona(vault_root, agent_id, user_id)
    except AgentPromptError as exc:
        raise DeliberationError(
            f"scheme speaker {speaker!r} note is unreadable: {exc}") from exc
    if agent is None:
        raise DeliberationError(
            f"scheme speaker {speaker!r} note is unreadable")
    prompt = strip_citation_markers(agent.system_prompt).strip()
    if not prompt:
        raise DeliberationError(
            f"scheme speaker {speaker!r} note has an empty system prompt")
    profile = AgentProfile(
        agent_id=agent_id,
        label=agent.label,
        note_path=note.rel_path,
        model=resolve_chat_model(note.model, user_id=user_id),
        temperature=agent.temperature,
        stage=note.stage,
        system_prompt=prompt,
        seed=agent.seed,
        top_p=agent.top_p,
        max_tokens=agent.max_tokens,
        persona_anchor=agent.persona_anchor,
        style_vector=agent.style_vector,
    )
    return profile, note.model


def _build_observer_profile(
        vault_root: Path,
        agent_id: str,
        note: _ScannedNote,
        user_id: str,
) -> Tuple[Optional[AgentProfile], str]:
    """Return ``(profile, "")`` or ``(None, fixed skip reason)``."""
    if not note.readable:
        return None, _REASON_UNREADABLE
    if not note.model:
        return None, _REASON_NO_MODEL
    try:
        agent = _load_persona(vault_root, agent_id, user_id)
    except AgentPromptError:
        return None, _REASON_UNREADABLE
    if agent is None:
        return None, _REASON_UNREADABLE
    prompt = strip_citation_markers(agent.system_prompt).strip()
    if not prompt:
        return None, _REASON_EMPTY_PROMPT
    return AgentProfile(
        agent_id=agent_id,
        label=agent.label,
        note_path=note.rel_path,
        model=resolve_chat_model(note.model, user_id=user_id),
        temperature=agent.temperature,
        stage=note.stage,
        system_prompt=prompt,
        seed=agent.seed,
        top_p=agent.top_p,
        max_tokens=agent.max_tokens,
        persona_anchor=agent.persona_anchor,
        style_vector=agent.style_vector,
    ), ""
