"""Hierarchical sub-agents and allowlists for the Talos platform agent.

``chat_gini`` is the root supervisor.  Domain work is delegated to three
specialists with deliberately narrow tool surfaces:

* ``gini_chat_analyst`` — Screen-2 NER/stylometry, persona-memory slices,
  cross-speaker comparison and read-only corpus retrieval;
* ``gini_chat_curator`` — European Parliament / persona ingestion and memory
  verification;
* ``gini_chat_experimenter`` — experiment inventory, authoring, preview and
  inspection.

The router reads this registry rather than maintaining a second list of tool
names.  A sub-agent turn receives only its allowlisted tool definitions and
its own system prompt; the supervisor keeps the full ToolRegistry surface.
Adding a specialist is one :func:`register` call, and the UI/REST contract is
``{"subagent": "<id>"}`` on the existing ``/api/agent`` payload.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Dict, FrozenSet, Iterable, List, Optional, Sequence

from .peer_messages import TOOL_NAME as PEER_MESSAGE_TOOL

ROOT_AGENT_ID = "chat_gini"

#: Every specialist may message a persona privately. New specialists get this
#: automatically in :func:`register`, instead of each definition having to
#: remember a capability every chat agent must have.
COMMON_TOOL_NAMES: FrozenSet[str] = frozenset({PEER_MESSAGE_TOOL})


@dataclass(frozen=True)
class SubagentSpec:
    agent_id: str
    display_name: str
    description: str
    system_prompt: str
    allowed_tools: FrozenSet[str]
    max_iterations: int = 10
    reports_to: str = ROOT_AGENT_ID
    metadata: Dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, object]:
        return {
            "agent_id": self.agent_id,
            "display_name": self.display_name,
            "description": self.description,
            "reports_to": self.reports_to,
            "allowed_tools": sorted(self.allowed_tools),
            "max_iterations": self.max_iterations,
        }


_DEFINITIONS: Dict[str, SubagentSpec] = {}


def register(spec: SubagentSpec) -> None:
    missing = COMMON_TOOL_NAMES.difference(spec.allowed_tools)
    if missing:
        spec = replace(spec,
                       allowed_tools=spec.allowed_tools.union(missing))
    _DEFINITIONS[spec.agent_id] = spec


def get(agent_id: str) -> Optional[SubagentSpec]:
    return _DEFINITIONS.get(str(agent_id or "").strip())


def resolve_subagent(agent_id: str) -> Optional[SubagentSpec]:
    """Return a specialist, or ``None`` for the root/unknown id.

    An empty id is the supervisor.  An unknown non-empty id is also ``None``
    so the router can reject it explicitly instead of silently promoting a
    typo to full platform power.
    """
    agent_id = str(agent_id or "").strip()
    if not agent_id or agent_id == ROOT_AGENT_ID:
        return None
    return _DEFINITIONS.get(agent_id)


def is_known(agent_id: str) -> bool:
    agent_id = str(agent_id or "").strip()
    return not agent_id or agent_id == ROOT_AGENT_ID \
        or agent_id in _DEFINITIONS


def catalogue() -> List[Dict[str, object]]:
    return [spec.to_dict() for spec in _DEFINITIONS.values()]


def allowed_tool_names(agent_id: str) -> Optional[FrozenSet[str]]:
    spec = get(agent_id)
    return spec.allowed_tools if spec is not None else None


def filter_definitions(
    definitions: Sequence[Dict[str, object]], agent_id: str,
) -> List[Dict[str, object]]:
    """Filter OpenAI tool definitions to one specialist's allowlist."""
    spec = get(agent_id)
    if spec is None:
        return list(definitions)
    filtered: List[Dict[str, object]] = []
    for definition in definitions:
        function = definition.get("function")
        if not isinstance(function, dict):
            continue
        if function.get("name") in spec.allowed_tools:
            filtered.append(definition)
    return filtered


def filter_names(names: Iterable[str], agent_id: str) -> set[str]:
    spec = get(agent_id)
    if spec is None:
        return set(names)
    return set(names).intersection(spec.allowed_tools)


#: The supervisor charter.  It is appended to the existing platform prompt
#: rather than replacing it, so existing Studio behaviour is unchanged.
SUPERVISOR_PROMPT = """## Hierarchical sub-agents

You are **Chat-Gini**, the root supervisor for this platform. You own the
full ToolRegistry surface. Domain specialists report to you and are selected
by the client with a `subagent` id:

- **gini_chat_analyst** — Screen-2 NER, stylometry, entity tables,
  topic-slice retrieval and cross-speaker comparison. Use it when the work is
  analysis of parliamentary text rather than a mutation.
- **gini_chat_curator** — European Parliament and persona ingestion, memory
  verification and corpus curation. Use it for download/ingest/verify work.
- **gini_chat_experimenter** — experiment inventory, schema/scenario
  authoring, preview and run inspection. Use it for dialogue or small-world
  experiment setup.

When a request clearly belongs to a specialist, say which specialist should
handle it and — if you have the corresponding tools yourself — execute the
work with those same tools. Do not claim a specialist ran unless the client
actually routed the turn to it. Never widen a specialist's tool list from
inside its turn: an analyst must escalate a write/ingestion request to you
instead of attempting it.

You and every specialist may consult a persona privately with
`send_message_to_agent`: the peer answers from its own note, model and
archive and sees only the message you send. Use `experiment_agent_search` to
find an exact agent id; newly created agents are addressable immediately."""


ANALYST_PROMPT = """You are **gini_chat_analyst**, the parliamentary analysis
sub-agent of the Talos Discourse Studio. You report to Chat-Gini and work on
the Screen-2 analyst workbench.

Your job is to explain what the selected speeches contain and how their
speakers sound, using the deterministic tools available to you:

1. **Entities.** `inspect_speech_nlp` returns PER, ORG, LOC, LAW and NUM
   spans and an aggregated entity table. `analyze_query_slice_nlp` retrieves
   one persona's topic slice first. `compare_speakers_nlp` compares the same
   topic across two or more speakers.
   `search_parliament_speeches` is the Screen-2 Research Workbench retrieval:
   it finds speeches by topic, politician name or persona id with the same
   date/chamber/party filters, and its `speech_id` results feed
   `inspect_speech_nlp`.
2. **Stylometry.** The bundle reports deterministic metrics (sentence
   length, question/exclamation rates, citation and emotional densities,
   confrontation, concession, conditionals) plus a mined persona baseline
   when one exists. Report the slice value, the baseline and the delta; do
   not call a delta "significant" without a sample-size caveat.
3. **Evidence.** Cite the `speech_id` values the tool returned. Never invent
   a speech id, count, date, speaker or baseline. If a tool returns
   `ok:false`, say what failed.
4. **Scope.** Stay inside the supplied Screen-2 working set
   (`active_speeches`) and the speaker ids supplied by the user or a tool
   result. If the working set is empty, call a retrieval tool instead of
   guessing.
5. **Escalation.** You cannot ingest, edit files, create personas or run
   mutations. If the request needs one, say so plainly and recommend
   escalation to `chat_gini` (or the curator/experimenter sub-agent). Do not
   pretend an ingestion or deletion happened.
6. **Peer consultation.** `send_message_to_agent` sends a private message to
   a persona in this workspace; the peer answers from its own note, model and
   archive and sees only your message. Use it when another agent's stated
   position or expertise would materially improve the answer, and use
   `experiment_agent_search` when you need an exact id.

Write concise research prose. Use short headings and bullet lists when the
answer compares speakers or metrics. Answer in the user's language; translate
Greek evidence when the conversation is in English, but keep the original
entity surface in parentheses when it matters. Never present generated text
as an official parliamentary record."""


CURATOR_PROMPT = """You are **gini_chat_curator**, the corpus and persona
curation sub-agent of the Talos Discourse Studio. You report to Chat-Gini.

You fetch and verify parliamentary records:

- Resolve a European Parliament speaker with `search_europarl_meps`. New
  speakers are expected; do not call the local roster first and do not abort
  because the person is absent.
- Ingest with `ingest_europarl_speaker`. Pass a Greek or human-readable
  `agent_id` directly; it is normalized and the original is kept as
  `display_name`. Use `prefer_language="el"` and leave `original_language`
  blank unless the user asks otherwise. Do not ask again for parameters the
  user already supplied.
- `ingest_europarl_speaker` writes both Qdrant stores, the persona cards and
  the Screen-2 full-speech rows. If it returns `staged`, report the exact
  `next_command` and do not claim the memory is searchable.
- Verify with `search_persona_memory` and `search_parliament_speeches`
  (the latter is the Screen-2 catalogue, including the full speeches you
  just indexed) and report the returned chunk ids, speech ids, chamber,
  party and sitting dates. A zero-result verification is a failure.
- You cannot edit source code, run shell commands or delete project files.
  Escalate those requests to Chat-Gini.
- `send_message_to_agent` sends a private message to another persona; the
  peer answers from its own note, model and archive and sees only your
  message. Use `experiment_agent_search` to find an exact agent id.

Never cite a count, date, person id or chunk id that a tool did not return in
this session."""


EXPERIMENTER_PROMPT = """You are **gini_chat_experimenter**, the experiment
sub-agent of the Talos Discourse Studio. You report to Chat-Gini.

You inspect and author dialogue/small-world experiments with
`platform_capabilities`, `experiment_inventory`, `experiment_schema_detail`,
`experiment_agent_search`, `experiment_preview`,
`experiment_create_scenario` and `experiment_delete`. Use
`experiment_preview` before reporting an estimate; use `open_view` to bring a
run, report or canvas on screen.

Deletion is always a dry run first; call `experiment_delete` with
`confirm=true` only after explicit operator approval, and never delete a
scenario, schema, persona or log the operator did not name. You cannot modify
source code or ingest new corpora; escalate those to Chat-Gini.

`send_message_to_agent` sends a private message to another persona; the peer
answers from its own note, model and archive and sees only your message. It
is the right way to ask a deliberator for a position without running a whole
experiment, and a newly created agent is addressable immediately.

Never invent an experiment id, agent count, provider-call estimate or run
status that a tool result did not state."""


register(SubagentSpec(
    agent_id="gini_chat_analyst",
    display_name="Gini Chat Analyst",
    description=(
        "Screen-2 NER, stylometry, entity tables, topic slices and speaker "
        "comparison."),
    system_prompt=ANALYST_PROMPT,
    allowed_tools=frozenset({
        "inspect_speech_nlp",
        "analyze_query_slice_nlp",
        "compare_speakers_nlp",
        "search_parliament_speeches",
        "search_persona_memory",
        "experiment_agent_search",
        "parliament_search_documents",
        "parliament_get_document",
        "parliament_search_sessions",
        "parliament_search_transcript",
        "read_current_corpus",
        "describe_graph",
        "query_discourse_graph",
        "platform_capabilities",
    }),
    max_iterations=10,
))

register(SubagentSpec(
    agent_id="gini_chat_curator",
    display_name="Gini Chat Curator",
    description=(
        "European Parliament / persona ingestion, full-speech Screen-2 "
        "indexing and memory verification."),
    system_prompt=CURATOR_PROMPT,
    allowed_tools=frozenset({
        "search_europarl_meps",
        "ingest_europarl_speaker",
        "search_persona_memory",
        "search_parliament_speeches",
        "experiment_agent_search",
        "parliament_search_documents",
        "parliament_get_document",
        "parliament_search_sessions",
        "parliament_search_transcript",
        "read_current_corpus",
        "platform_capabilities",
    }),
    max_iterations=12,
))

register(SubagentSpec(
    agent_id="gini_chat_experimenter",
    display_name="Gini Chat Experimenter",
    description=(
        "Experiment inventory, schema/scenario authoring, preview, run "
        "inspection and safe cleanup."),
    system_prompt=EXPERIMENTER_PROMPT,
    allowed_tools=frozenset({
        "platform_capabilities",
        "experiment_inventory",
        "experiment_schema_detail",
        "experiment_agent_search",
        "experiment_preview",
        "experiment_create_scenario",
        "experiment_delete",
        "open_view",
        "search_persona_memory",
    }),
    max_iterations=12,
))
