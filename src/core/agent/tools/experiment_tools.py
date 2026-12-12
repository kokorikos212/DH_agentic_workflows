"""Experiment-authoring, inventory, cleanup and navigation tools.

These are thin wrappers over the same core operations the experiment console
uses.  They deliberately return compact summaries: the agent loop truncates
tool results at 4,000 characters and the project can contain hundreds of
personas, so ``experiment_inventory`` returns counts plus a bounded window,
and ``experiment_agent_search`` is the targeted lookup for a specific cast.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field

from ..base_tool import BaseAgentTool
from ...experiment.admin import (
    experiment_inventory,
    plan_network_experiment_delete,
    trash_network_experiment,
)
from ...experiment.network import list_network_experiments
from ...experiment.runner import preview_experiment
from ...experiment.service import create_experiment_scenario
from ...experiment.types import ExperimentError
from ...experiment.vault import derive_cast, load_schema
from ...vault.agents import load_agents, resolve_agent_note
from ...vault.prompt_writer import find_agent_note
from ...vault.canvas_parser import (
    CanvasParseError,
    resolve_canvas_file,
)


def _json(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def _compact(payload: Dict[str, Any], size: int = 3800) -> str:
    """Serialize an inventory, shedding optional detail if it is too large."""
    text = _json(payload)
    if len(text) <= size:
        return text
    trimmed = dict(payload)
    # Preserve the network runs: they are the cleanup/decision surface. Shed
    # optional lists first, and never cut the JSON mid-object — the model
    # must receive valid JSON.
    trimmed.pop("reports", None)
    trimmed.pop("notes", None)
    for key in ("scenarios", "schemas", "logs", "trash"):
        rows = trimmed.get(key)
        if isinstance(rows, list) and len(rows) > 6:
            trimmed[key] = rows[:6]
    text = _json(trimmed)
    if len(text) <= size:
        return text
    for key in ("logs", "schemas", "scenarios"):
        rows = trimmed.get(key)
        while isinstance(rows, list) and rows and len(text) > size:
            rows.pop()
            text = _json(trimmed)
        if len(text) <= size:
            return text
    runs = trimmed.get("network_runs")
    while isinstance(runs, list) and runs and len(text) > size:
        runs.pop()
        text = _json(trimmed)
    if len(text) <= size:
        return text
    return _json({
        "ok": True,
        "truncated": True,
        "counts": trimmed.get("counts", {}),
        "message": (
            "The inventory is too large to return in one result. Use a "
            "smaller limit or inspect one schema/run at a time."),
    })


class _Empty(BaseModel):
    """No arguments."""


class PlatformCapabilitiesTool(BaseAgentTool):
    name = "platform_capabilities"
    description = (
        "Return a compact map of this platform's screens, experiment families, "
        "safe actions, and the experiment tools available to you. Call this "
        "before explaining what the platform can do or planning a multi-step "
        "assistant task."
    )
    args_schema = _Empty

    def run(self, user: str, project: str, **kwargs: Any) -> str:
        return _json({
            "screens": {
                1: "Workspace Gateway & API Vault: users, projects, model keys",
                2: "Ingestion and Search: uploads, transcription, harvesting, "
                   "corpus search, user database files",
                3: "Discourse Graph Studio: RDF canvas, SPARQL, synthesis",
                4: "Agentic Workflow Studio: agent vault, canvas experiments, "
                   "network experiments, logs/reports",
            },
            "experiment_families": {
                "scenario_schema": (
                    "One-lap deliberation: a scenario note supplies the topic; "
                    "a schema canvas supplies the cast and pass order. "
                    "Scenarios and schemas are independent files."
                ),
                "small_world": (
                    "A scale-free/small-world/line/modular network run with a "
                    "control Spy; stored under EXPERIMENTS/Networks. "
                    "It is not the same as the legacy run_dialogue_experiment."
                ),
                "branching": "Branching reports under EXPERIMENTS/branching.",
            },
            "surfaces": {
                "scenarios": "EXPERIMENTS/Senarios or EXPERIMENTS/Scenarios",
                "schemas": "EXPERIMENTS/Schemas (talos.draft files are temporary)",
                "personas": "EXPERIMENTS/Personas plus the user's agent library",
                "network_runs": "EXPERIMENTS/Networks/<experiment_id>",
                "europarl_raw": "raw/europarl (project-scoped API cache)",
                "persona_memory": (
                    "data/users/<user>/agents/<agent>/rag/qdrant "
                    "(per-agent, searched by search_persona_memory)"),
                "logs": "EXPERIMENTS/Logs",
                "reports": "project EXPERIMENTS/branching",
                "trash": "EXPERIMENTS/.trash (deleted runs are recoverable)",
            },
            "experiment_tools": [
                "experiment_inventory",
                "experiment_schema_detail",
                "experiment_agent_search",
                "experiment_preview",
                "experiment_create_scenario",
                "experiment_delete",
                "project_write",
                "project_delete",
                "open_view",
            ],
            "peer_tools": {
                "send_message_to_agent": (
                    "Private message to any persona in the workspace; the "
                    "peer answers from its own note, model, temperature and "
                    "archive and sees only the message. Use "
                    "experiment_agent_search to find an exact agent id; a "
                    "newly created agent is addressable immediately."
                ),
            },
            "europarl_tools": [
                "search_europarl_meps",
                "ingest_europarl_speaker",
            ],
            "analyst_tools": [
                "search_parliament_speeches",
                "inspect_speech_nlp",
                "analyze_query_slice_nlp",
                "compare_speakers_nlp",
            ],
            "subagents": {
                "chat_gini": "Root supervisor; full ToolRegistry surface.",
                "gini_chat_analyst": (
                    "Screen-2 NER/stylometry, topic slices and speaker "
                    "comparison. Read-only analysis; escalate mutations."),
                "gini_chat_curator": (
                    "European Parliament / persona ingestion and memory "
                    "verification."),
                "gini_chat_experimenter": (
                    "Experiment inventory, authoring, preview and safe "
                    "cleanup."),
            },
            "europarl": {
                "search": (
                    "search_europarl_meps(name_query) resolves an MEP name "
                    "to an EP person_id; never guess the id. For a new "
                    "speaker, call this directly; do not search the local "
                    "roster first and do not abort when the roster is empty."
                ),
                "ingest": (
                    "ingest_europarl_speaker(agent_id, person_id, "
                    "date_start, date_end, original_language, "
                    "prefer_language, display_name, max_speeches) works for "
                    "brand-new speakers. A Greek/human agent_id is normalized "
                    "automatically (<latin_snake>_agent) and the original is "
                    "kept as display_name. It creates persona cards and "
                    "indexes both the project store and the per-agent store."
                ),
                "language": (
                    "Leave original_language blank to include every "
                    "speech. prefer_language defaults to 'el': use Greek "
                    "text when available, fall back to the original/English, "
                    "and do not drop English-delivered interventions."
                ),
                "storage": (
                    "Raw JSONL is cached under <project>/raw/europarl; the "
                    "project store is <project>/rag/qdrant; the searchable "
                    "per-agent store is what search_persona_memory reads. "
                    "Persona cards are written to <project>/personas and the "
                    "canonical agent library. The full speeches (not the RAG "
                    "chunks) are appended to the Screen-2 SQLite/FTS "
                    "catalogue for Parliament Search "
                    "(chamber='European Parliament')."
                ),
                "verify": (
                    "After a successful ingest, call search_persona_memory "
                    "with the returned normalized agent_id and report the "
                    "epar-* chunk ids, chamber, party, sitting_date, plus "
                    "oldest_date/newest_date/chunks_indexed. Tell the user "
                    "the records are also available in Ingestion and Search "
                    "→ Parliament Search with the European Parliament "
                    "Chamber filter. If the ingest result says staged, stop "
                    "and give the user its next_command instead of claiming "
                    "success."
                ),
                "confirmation": (
                    "Once person_id is resolved and the user stated intent "
                    "(all speeches, prefer Greek, dates), execute immediately "
                    "without re-asking answered parameters or demanding an "
                    "ASCII agent id/project path."
                ),
                "scope": (
                    "The EP API covers the 9th and 10th parliamentary terms; "
                    "older CRE archive material is a separate harvest."
                ),
            },
            "navigation": (
                "open_view can switch screens, open a network experiment, "
                "open a canvas, or open the experiment console's Setup, "
                "Telemetry, Turns, Logs or Reports tab."
            ),
            "safety": [
                "Preview before claiming a pair is valid.",
                "Use create_scenario; it binds library agents and validates cast.",
                "Deletion defaults to a dry run; pass confirm=true only after "
                "the operator explicitly agrees. It moves to .trash.",
                "project_write/project_delete cover any other project element; "
                "both verify their result and stay inside the project sandbox.",
                "Never invent an agent_id or schema path; search/inventory first.",
            ],
        })


class ExperimentInventoryInput(BaseModel):
    limit: int = Field(
        default=6, ge=1, le=25,
        description="Maximum rows returned per section; counts are always total.",
    )
    include_reports: bool = Field(
        default=True,
        description="Include branching report rows from EXPERIMENTS/branching.",
    )
    include_trash: bool = Field(
        default=True,
        description="Include archived .trash entries and the trash count.",
    )


class ExperimentInventoryTool(BaseAgentTool):
    name = "experiment_inventory"
    description = (
        "List the current project's experiment scenarios, saved schema "
        "canvases, network runs, logs, reports and archived .trash entries, "
        "with counts and health fields. Use this before choosing a schema, "
        "finding a failed run to clean up, or telling the user what exists. "
        "Results are compact; use experiment_schema_detail or "
        "experiment_agent_search for detail."
    )
    args_schema = ExperimentInventoryInput

    def run(self, user: str, project: str, limit: int = 6,
            include_reports: bool = True,
            include_trash: bool = True) -> str:
        try:
            payload = experiment_inventory(
                user, project, limit=int(limit))
        except (ExperimentError, OSError, ValueError) as exc:
            return _json({"ok": False, "error": str(exc)})
        if not include_reports:
            payload.pop("reports", None)
            payload.get("counts", {}).pop("reports", None)
        if not include_trash:
            payload.pop("trash", None)
            payload.get("counts", {}).pop("trash", None)
        return _compact(payload)


class ExperimentSchemaDetailInput(BaseModel):
    schema_path: str = Field(
        ...,
        alias="schema",
        description="Schema canvas stem or vault-relative path under "
                    "EXPERIMENTS/Schemas.",
    )


class ExperimentSchemaDetailTool(BaseAgentTool):
    name = "experiment_schema_detail"
    description = (
        "Return one saved schema's cast in speaking order, its pass edges, "
        "whether it closes the loop, and any planner error. Use it before "
        "proposing a cast or creating a scenario."
    )
    args_schema = ExperimentSchemaDetailInput

    def run(self, user: str, project: str, schema_path: str) -> str:
        from src.config import resolve_project_dir

        vault = (resolve_project_dir(user, project)
                 / "Verse" / "02.research_vault")
        try:
            plan = load_schema(vault, schema_path, user_id=user)
            cast = derive_cast(plan)
        except (ExperimentError, CanvasParseError, FileNotFoundError,
                OSError, ValueError) as exc:
            return _json({"ok": False, "error": str(exc)})
        closed_loop = (cast[-1].agent_id, cast[0].agent_id) in plan.edges
        return _json({
            "ok": True,
            "name": plan.name,
            "path": plan.path,
            "cast": [
                {
                    "agent_id": agent.agent_id,
                    "label": agent.label,
                    "model": agent.model,
                    "note_path": agent.note_path,
                }
                for agent in cast
            ],
            "edges": [list(edge) for edge in plan.edges],
            "closed_loop": closed_loop,
        })


class ExperimentPreviewInput(BaseModel):
    scenario: str = Field(
        ..., description="Scenario note stem or vault-relative path.")
    schema_path: str = Field(
        ...,
        alias="schema",
        description="Schema canvas stem or vault-relative path.")
    max_chars: int = Field(
        default=600, ge=100, le=4000,
        description="Per-statement character cap.",
    )


class ExperimentPreviewTool(BaseAgentTool):
    name = "experiment_preview"
    description = (
        "Validate a scenario/schema pair without calling a model. Returns the "
        "ordered cast, turn plan, closed/open status, provider-call estimate "
        "and warnings. Always preview before reporting that an experiment is "
        "ready to run."
    )
    args_schema = ExperimentPreviewInput

    def run(self, user: str, project: str, scenario: str, schema_path: str,
            max_chars: int = 600) -> str:
        result = preview_experiment(
            user_id=user,
            project_id=project,
            scenario=scenario,
            schema=schema_path,
            max_chars=max_chars,
        )
        if not result.get("ok"):
            return _json(result)
        turns = result.get("turns") or []
        return _json({
            "ok": True,
            "scenario": result.get("scenario"),
            "schema": result.get("schema"),
            "cast": result.get("cast"),
            "turns": turns[:30],
            "closed_loop": result.get("closed_loop"),
            "provider_calls": result.get("provider_calls"),
            "warnings": result.get("warnings") or [],
        })


class ExperimentAgentSearchInput(BaseModel):
    query: str = Field(
        default="",
        description="Agent id or label substring; empty returns the count and "
                    "a small sample.",
    )
    limit: int = Field(
        default=12, ge=1, le=30,
        description="Maximum matching agents to return.",
    )


class ExperimentAgentSearchTool(BaseAgentTool):
    name = "experiment_agent_search"
    description = (
        "Search the castable agent roster (library and vault) by id or label. "
        "Returns memory counts and whether each agent has a vault binding note. "
        "Use this instead of listing the whole roster."
    )
    args_schema = ExperimentAgentSearchInput

    def run(self, user: str, project: str, query: str = "",
            limit: int = 12) -> str:
        from src.config import resolve_project_dir

        vault = (resolve_project_dir(user, project)
                 / "Verse" / "02.research_vault")
        try:
            agents = load_agents(vault, user_id=user)
        except Exception as exc:  # noqa: BLE001 — report, never hide the error
            return _json({"ok": False, "error": str(exc)})
        needle = str(query or "").strip().lower()
        matches = [
            agent for agent in agents
            if not needle
            or needle in agent.agent_id.lower()
            or needle in agent.label.lower()
        ]
        rows: List[Dict[str, Any]] = []
        for agent in matches[:max(1, min(int(limit), 30))]:
            try:
                resolved = resolve_agent_note(user, agent.agent_id, vault)
                source = resolved.source
            except Exception:  # noqa: BLE001 — row remains useful
                source = "vault"
            try:
                # Read-only SQLite count: the Studio may hold the embedded
                # store open, and the roster must still show the new agent.
                from ...rag.vector_store import memory_count_hint
                memory_count = memory_count_hint(user, agent.agent_id)
            except Exception:  # noqa: BLE001 — one broken store is not fatal
                memory_count = None
            try:
                in_vault = find_agent_note(vault, agent.agent_id) is not None
            except Exception:  # noqa: BLE001 — duplicate ids still mean a note
                in_vault = True
            rows.append({
                "agent_id": agent.agent_id,
                "label": agent.label,
                "model": agent.model,
                "source": source,
                "in_vault": in_vault,
                "memory_count": memory_count,
            })
        return _json({
            "ok": True,
            "total_agents": len(agents),
            "matching": len(matches),
            "agents": rows,
        })


class ExperimentCreateScenarioInput(BaseModel):
    topic: str = Field(
        ..., min_length=1,
        description="The deliberation topic/question, in one or more sentences.",
    )
    schema_path: str = Field(
        ...,
        alias="schema",
        description="Schema canvas stem or vault-relative path.")
    cast: Optional[List[str]] = Field(
        default=None,
        description="Optional ordered agent ids. Omit to use the schema's cast; "
                    "a supplied cast must match the schema exactly.",
    )
    max_chars: int = Field(
        default=600, ge=100, le=4000,
        description="Per-statement character cap.",
    )


class ExperimentCreateScenarioTool(BaseAgentTool):
    name = "experiment_create_scenario"
    description = (
        "Create or reuse a scenario note for a saved schema. If cast is "
        "omitted the schema's speaking order is used; library-only agents get "
        "binding notes automatically. Returns the scenario path, cast and a "
        "validation preview. This writes only a new scenario note; it never "
        "overwrites an existing unrelated note."
    )
    args_schema = ExperimentCreateScenarioInput

    def run(self, user: str, project: str, topic: str, schema_path: str,
            cast: Optional[List[str]] = None, max_chars: int = 600) -> str:
        try:
            created = create_experiment_scenario(
                user,
                project,
                topic=topic,
                schema=schema_path,
                cast=cast,
                max_chars=max_chars,
            )
        except (ExperimentError, CanvasParseError, FileNotFoundError,
                OSError, ValueError) as exc:
            return _json({"ok": False, "error": str(exc)})
        preview = preview_experiment(
            user_id=user,
            project_id=project,
            scenario=created["path"],
            schema=schema_path,
            max_chars=max_chars,
        )
        return _json({
            "ok": True,
            "path": created["path"],
            "schema": schema_path,
            "cast": created["cast"],
            "max_chars": created["max_chars"],
            "preview_ok": preview.get("ok"),
            "preview_error": preview.get("error"),
            "turns": (preview.get("turns") or [])[:30],
            "closed_loop": preview.get("closed_loop"),
            "provider_calls": preview.get("provider_calls"),
            "warnings": preview.get("warnings") or [],
        })


class ExperimentDeleteInput(BaseModel):
    experiment_id: str = Field(
        ...,
        description="Network experiment folder id, e.g. scale_free-5d3fc096.",
    )
    confirm: bool = Field(
        default=False,
        description="Must be true only after the operator agrees to the exact "
                    "paths. False is a dry run.",
    )
    reason: str = Field(
        default="",
        description="Short reason recorded in the tool result.",
    )


class ExperimentDeleteTool(BaseAgentTool):
    name = "experiment_delete"
    description = (
        "Move one network experiment run and its exclusive log to "
        "EXPERIMENTS/.trash. Defaults to a dry run listing exact paths; call "
        "again with confirm=true only after operator approval. It never "
        "permanently deletes data and never removes a log that contains other "
        "runs."
    )
    args_schema = ExperimentDeleteInput

    def run(self, user: str, project: str, experiment_id: str,
            confirm: bool = False, reason: str = "") -> str:
        try:
            if not confirm:
                plan = plan_network_experiment_delete(
                    user, project, experiment_id)
                plan.update({"dry_run": True, "deleted": False})
                plan["next_step"] = (
                    "Show these paths to the operator; call again with "
                    "confirm=true only if they approve.")
                return _json(plan)
            result = trash_network_experiment(
                user, project, experiment_id,
                confirm=True, reason=reason)
        except (ExperimentError, OSError, ValueError) as exc:
            return _json({"ok": False, "error": str(exc)})
        return _json(result)


class OpenViewInput(BaseModel):
    kind: Literal[
        "screen", "network_experiment", "canvas", "experiment_tab",
    ] = Field(..., description="What to open.")
    screen: Optional[int] = Field(
        default=None, ge=1, le=4,
        description="kind=screen: 1 Gateway, 2 Ingestion, 3 Graph, 4 Studio.")
    experiment_id: Optional[str] = Field(
        default=None,
        description="kind=network_experiment: run id under EXPERIMENTS/Networks.")
    canvas: Optional[str] = Field(
        default=None,
        description="kind=canvas: canvas stem or vault-relative path.")
    tab: Optional[Literal[
        "setup", "telemetry", "turns", "logs", "reports",
    ]] = Field(
        default=None,
        description="kind=experiment_tab: console tab to show.")


class OpenViewTool(BaseAgentTool):
    name = "open_view"
    description = (
        "Navigate the Studio UI. Switch to a screen, open a network run in "
        "the RDF view, open an Obsidian canvas in the spatial view, or open "
        "the experiment console's Setup/Telemetry/Turns/Logs/Reports tab. "
        "Use this when the user asks to see a relevant report, log, run or "
        "canvas."
    )
    args_schema = OpenViewInput

    def run(self, user: str, project: str, kind: str,
            screen: Optional[int] = None,
            experiment_id: Optional[str] = None,
            canvas: Optional[str] = None,
            tab: Optional[str] = None) -> str:
        from src.config import resolve_project_dir

        if kind == "screen":
            if screen not in (1, 2, 3, 4):
                return _json({"ok": False,
                              "error": "screen must be 1, 2, 3 or 4."})
            return _json({"ok": True,
                          "ui_action": {"kind": "screen", "screen": screen},
                          "message": f"Open screen {screen}."})

        vault = (resolve_project_dir(user, project)
                 / "Verse" / "02.research_vault")
        if kind == "network_experiment":
            rows = list_network_experiments(vault)
            if not any(row["experiment_id"] == experiment_id for row in rows):
                return _json({"ok": False,
                              "error": f"Network experiment "
                                       f"'{experiment_id}' not found."})
            return _json({
                "ok": True,
                "ui_action": {"kind": "network_experiment",
                              "experiment_id": experiment_id},
                "message": f"Open network experiment {experiment_id}.",
            })

        if kind == "canvas":
            try:
                path = resolve_canvas_file(vault, str(canvas or ""))
            except (CanvasParseError, FileNotFoundError, OSError) as exc:
                return _json({"ok": False, "error": str(exc)})
            relative = path.resolve().relative_to(vault.resolve()).as_posix()
            return _json({
                "ok": True,
                "ui_action": {"kind": "canvas", "path": relative},
                "message": f"Open canvas {relative}.",
            })

        if kind == "experiment_tab":
            if tab not in ("setup", "telemetry", "turns", "logs", "reports"):
                return _json({"ok": False,
                              "error": "Choose a valid experiment tab."})
            return _json({
                "ok": True,
                "ui_action": {"kind": "experiment_tab", "tab": tab},
                "message": f"Open the experiment console's {tab} tab.",
            })

        return _json({"ok": False, "error": f"Unknown view kind '{kind}'."})
