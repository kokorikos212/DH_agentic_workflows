"""Sequential factorial campaigns over the deliberation engine.

One campaign copies a project vault and the user's agent library into a
workspace, runs every cell in order (embedded Qdrant is single-process),
compiles metrics and an Apopsis payload after each successful run, and writes
a joined CSV/parquet plus a JSONL cell log. A failed cell is logged and never
aborts the matrix.
"""

from __future__ import annotations

import json
import logging
import shutil
import statistics
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import frontmatter
import pandas as pd
import yaml

from ..agent.identity import AgentIdError, validate_agent_id
from ..agent.persona_prompt_compiler import parse_style_vector
from ..apopsis_bridge import compile_apopsis_bundle
from ..apopsis_bridge.client import (
    ApopsisClientError,
    ApopsisConfig,
    ApopsisConfigError,
    ApopsisPartialSubmissionError,
    client_from_config,
    roundtrip_run,
)
from ..deliberation.artifacts import parse_personal_log
from ..deliberation.engine import run_deliberation
from ..deliberation.metric_compiler import compile_run_metrics
from ..deliberation.scheme import parse_deliberation_scheme
from ..deliberation.types import (
    DEFAULT_MAX_CHARS,
    MAX_MAX_CHARS,
    MIN_MAX_CHARS,
    DeliberationOptions,
)
from ..discourse_graph.sparql import PRESET_QUERIES, execute_query
from ..rag.vector_store import reset_stores
from .quality import (
    compute_dqi_components,
    deliberative_quality_score,
    style_diversity_from_vectors,
)

logger = logging.getLogger("talos.core.experiment.campaign")

STANCES = ("support", "conflict", "neutral", "reframe")
SUMMARY_COLUMNS = (
    "run_id", "status", "error", "run_dir",
    "memory_enabled", "model", "temperature", "scheme", "roster",
    "repetition",
    "dqi_mean", "dqi_max", "jc_mean", "jc_grounded", "jc_claims",
    "dqi_inclusivity", "dqi_justification", "dqi_respect",
    "dqi_constructive_politics", "dqi_composite",
    "canary_survival_rate",
    "q_structure", "q_style", "q_cognitive", "q_procedural",
    "q_interaction_structure_procedural",
    "q_interaction_cognitive_procedural",
    "deliberative_quality_score",
    "reciprocity", "cross_speaker_interactions", "floor_time_total_s",
    "floor_time_speakers", "hub_degree_max", "hub_concepts",
    "node_divergence_pairs",
    "evidence_count", "rejected_evidence_count", "grounded_turns",
    "observer_support", "observer_conflict", "observer_neutral",
    "observer_reframe", "observer_fallback",
    "apopsis_payload_path", "conversation_metrics_path",
    "apopsis_status", "apopsis_import_id",
    "apopsis_acceptance_mean", "apopsis_acceptance_median",
    "apopsis_quality_mean", "apopsis_quality_median",
    "apopsis_voted_turns", "apopsis_total_turns",
    "apopsis_scored_turns", "apopsis_unmatched",
    "apopsis_scores_path", "apopsis_error",
)


class CampaignError(ValueError):
    """The campaign config or workspace is unusable."""


@dataclass(frozen=True)
class ApopsisCampaignConfig:
    base_url: str
    transport: str = "http"
    category: str = "General"
    timeout_s: float = 10.0


@dataclass(frozen=True)
class CampaignConfig:
    user_id: str
    project_id: str
    topic: str
    schemes: Tuple[str, ...]
    participant_rosters: Tuple[Optional[Tuple[str, ...]], ...]
    models: Tuple[Optional[str], ...]
    temperatures: Tuple[Optional[float], ...]
    memory_enabled: Tuple[bool, ...]
    repetitions: int
    max_chars: int
    output_dir: Path
    apopsis: Optional[ApopsisCampaignConfig] = None


@dataclass(frozen=True)
class CampaignResult:
    output_dir: Path
    summary_csv: Path
    summary_parquet: Optional[Path]
    log_path: Path
    rows: Tuple[Dict[str, Any], ...]
    runs_attempted: int
    runs_succeeded: int
    runs_failed: int


# ── config ──────────────────────────────────────────────────────────────────

def _required_text(name: str, value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise CampaignError(f"{name} must be a non-empty string")
    return value.strip()


def _string_list(name: str, value: Any) -> Tuple[str, ...]:
    if not isinstance(value, (list, tuple)) or not value:
        raise CampaignError(f"{name} must be a non-empty list")
    items: List[str] = []
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise CampaignError(f"{name} entries must be non-empty strings")
        items.append(item.strip())
    return tuple(items)


def _optional_text_list(
        name: str, value: Any) -> Tuple[Optional[str], ...]:
    if value is None:
        return (None,)
    if not isinstance(value, (list, tuple)) or not value:
        raise CampaignError(f"{name} must be a non-empty list or null")
    items: List[Optional[str]] = []
    for item in value:
        if item is None:
            items.append(None)
        elif isinstance(item, str) and item.strip():
            items.append(item.strip())
        else:
            raise CampaignError(
                f"{name} entries must be non-empty strings or null")
    return tuple(items)


def _temperatures(value: Any) -> Tuple[Optional[float], ...]:
    if value is None:
        return (None,)
    if not isinstance(value, (list, tuple)) or not value:
        raise CampaignError("temperatures must be a non-empty list or null")
    items: List[Optional[float]] = []
    for item in value:
        if item is None:
            items.append(None)
            continue
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise CampaignError("temperatures entries must be numbers or null")
        number = float(item)
        if not 0.0 <= number <= 2.0:
            raise CampaignError("temperatures must be between 0 and 2")
        items.append(number)
    return tuple(items)


def _rosters(value: Any) -> Tuple[Optional[Tuple[str, ...]], ...]:
    if value is None:
        return (None,)
    if not isinstance(value, (list, tuple)) or not value:
        raise CampaignError(
            "participant_rosters must be a non-empty list or null")
    items: List[Optional[Tuple[str, ...]]] = []
    for item in value:
        if item is None:
            items.append(None)
        elif isinstance(item, (list, tuple)) and item:
            items.append(_string_list("participant_rosters entry", item))
        else:
            raise CampaignError(
                "participant_rosters entries must be non-empty lists or null")
    return tuple(items)


def _memory_modes(value: Any) -> Tuple[bool, ...]:
    if value is None:
        return (True, False)
    if not isinstance(value, (list, tuple)) or not value:
        raise CampaignError("memory_enabled must be a non-empty list")
    modes: List[bool] = []
    for item in value:
        if not isinstance(item, bool):
            raise CampaignError("memory_enabled entries must be booleans")
        modes.append(item)
    return tuple(modes)


def _max_chars(value: Any) -> int:
    if value is None:
        return DEFAULT_MAX_CHARS
    if isinstance(value, bool) or not isinstance(value, int):
        raise CampaignError("max_chars must be an integer")
    if not MIN_MAX_CHARS <= value <= MAX_MAX_CHARS:
        raise CampaignError(
            f"max_chars must be between {MIN_MAX_CHARS} and {MAX_MAX_CHARS}")
    return value


def _repetitions(value: Any) -> int:
    if value is None:
        return 1
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise CampaignError("repetitions must be a positive integer")
    return value


def _output_dir(value: Any, base_dir: Path) -> Path:
    if value is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        return (base_dir / "artifacts" / "campaigns" / stamp).resolve()
    raw = Path(str(value))
    return (raw if raw.is_absolute() else base_dir / raw).resolve()


def _apopsis_config(value: Any) -> Optional[ApopsisCampaignConfig]:
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise CampaignError("apopsis must be a mapping")
    unknown = set(value) - {
        "base_url", "transport", "category", "timeout_s"}
    if unknown:
        raise CampaignError(
            f"unknown apopsis key(s): {sorted(unknown)}")
    if not isinstance(value.get("base_url"), str):
        raise CampaignError("apopsis.base_url must be a string")
    transport = value.get("transport", "http")
    if transport not in ("http", "servlet"):
        raise CampaignError(
            "apopsis.transport must be 'http' or 'servlet'")
    category = value.get("category", "General")
    if not isinstance(category, str):
        raise CampaignError("apopsis.category must be a string")
    try:
        timeout_s = float(value.get("timeout_s", 10.0))
    except (TypeError, ValueError) as exc:
        raise CampaignError(
            "apopsis.timeout_s must be numeric") from exc
    if timeout_s <= 0:
        raise CampaignError("apopsis.timeout_s must be positive")
    return ApopsisCampaignConfig(
        base_url=value["base_url"], transport=transport,
        category=category, timeout_s=timeout_s)


def campaign_config_from_mapping(
    data: Mapping[str, Any], *, base_dir: Optional[Path] = None,
) -> CampaignConfig:
    if not isinstance(data, Mapping):
        raise CampaignError("campaign config must be a mapping")
    base = Path(base_dir).resolve() if base_dir else Path.cwd()
    return CampaignConfig(
        user_id=_required_text("user_id", data.get("user_id")),
        project_id=_required_text("project_id", data.get("project_id")),
        topic=_required_text("topic", data.get("topic")),
        schemes=_string_list("schemes", data.get("schemes")),
        participant_rosters=_rosters(data.get("participant_rosters")),
        models=_optional_text_list("models", data.get("models")),
        temperatures=_temperatures(data.get("temperatures")),
        memory_enabled=_memory_modes(data.get("memory_enabled")),
        repetitions=_repetitions(data.get("repetitions")),
        max_chars=_max_chars(data.get("max_chars")),
        output_dir=_output_dir(data.get("output_dir"), base),
        apopsis=_apopsis_config(data.get("apopsis")),
    )


def load_campaign_config(
    source: Any, *, base_dir: Optional[Path] = None,
) -> CampaignConfig:
    if isinstance(source, CampaignConfig):
        return source
    if isinstance(source, Mapping):
        return campaign_config_from_mapping(source, base_dir=base_dir)
    path = Path(source).resolve()
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise CampaignError(f"campaign config is unreadable: {exc}") from exc
    try:
        data = (json.loads(text) if path.suffix.lower() == ".json"
                else yaml.safe_load(text))
    except (ValueError, yaml.YAMLError) as exc:
        raise CampaignError(f"campaign config is invalid: {exc}") from exc
    return campaign_config_from_mapping(data, base_dir=path.parent)


# ── workspace ───────────────────────────────────────────────────────────────

def _ignore_runs(directory: str, names: Sequence[str]) -> set[str]:
    return {name for name in names
            if name == "runs" and (Path(directory) / name).is_dir()}


def _active_repository_in_root(
    project_root: Path, user_id: str,
) -> Optional[str]:
    """Read ``agents_repository`` from settings under *project_root*."""
    settings = (Path(project_root) / "data" / "users" / user_id
                / "settings.json")
    if not settings.is_file():
        return None
    try:
        data = json.loads(settings.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise CampaignError(f"settings.json is unreadable: {exc}") from exc
    raw = data.get("agents_repository") if isinstance(data, dict) else None
    if not isinstance(raw, str) or not raw.strip():
        return None
    repo = raw.strip()
    candidate = Path(repo)
    if (candidate.is_absolute() or "\\" in repo
            or any(part == ".." for part in candidate.parts)):
        raise CampaignError(
            f"agents_repository must be safe-relative, got {repo!r}")
    return candidate.as_posix()


def _source_paths(
    project_root: Path, user_id: str, project_id: str,
) -> Tuple[Path, Path]:
    user_root = Path(project_root) / "data" / "users" / user_id
    repo = _active_repository_in_root(project_root, user_id)
    if repo:
        vault = user_root / f"{user_id}_Verse" / repo
    else:
        project = user_root / "projects" / project_id
        vault = project / "Verse" / "02.research_vault"
    return vault, user_root / "agents"


def _copy_workspace(
    config: CampaignConfig, project_root: Path, output_dir: Path,
) -> Tuple[Path, Path]:
    source_vault, source_agents = _source_paths(
        project_root, config.user_id, config.project_id)
    if not source_vault.is_dir():
        raise CampaignError(f"source vault not found: {source_vault}")
    active_repo = _active_repository_in_root(
        project_root, config.user_id)
    output_resolved = Path(output_dir).resolve()
    if active_repo:
        safe_root = (Path(project_root) / "data" / "users" / config.user_id
                     / f"{config.user_id}_Verse")
        try:
            inside_safe = source_vault.resolve().is_relative_to(
                safe_root.resolve())
        except OSError:
            inside_safe = False
        if not inside_safe:
            raise CampaignError("active Verse repository escapes the safe")
        if output_resolved.is_relative_to(safe_root.resolve()):
            raise CampaignError(
                "output_dir must not be inside the Verse safe")
    if output_resolved.is_relative_to(source_vault.resolve()):
        raise CampaignError("output_dir must not be inside the source vault")

    workspace = output_dir / "workspace"
    user_root = (workspace / "data" / "users" / config.user_id)
    if active_repo:
        dest_vault = user_root / f"{config.user_id}_Verse" / active_repo
    else:
        dest_vault = (user_root / "projects" / config.project_id
                      / "Verse" / "02.research_vault")
    dest_vault.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source_vault, dest_vault, ignore=_ignore_runs)
    if active_repo:
        workspace_settings = user_root / "settings.json"
        workspace_settings.parent.mkdir(parents=True, exist_ok=True)
        workspace_settings.write_text(
            json.dumps({"agents_repository": active_repo}), encoding="utf-8")

    dest_agents = user_root / "agents"
    if source_agents.is_dir():
        shutil.copytree(source_agents, dest_agents)
    else:
        dest_agents.mkdir(parents=True, exist_ok=True)
    return workspace, dest_vault


def _set_project_root(workspace: Path) -> Any:
    from src.config import config as dh_config  # Digital_Humanities

    previous = dh_config.project_root
    dh_config.project_root = workspace
    return previous


# ── cells ──────────────────────────────────────────────────────────────────

def _cells(config: CampaignConfig) -> Iterator[Dict[str, Any]]:
    index = 0
    for scheme in config.schemes:
        for roster in config.participant_rosters:
            for model in config.models:
                for temperature in config.temperatures:
                    for memory_enabled in config.memory_enabled:
                        for repetition in range(1, config.repetitions + 1):
                            index += 1
                            yield {
                                "cell": index,
                                "scheme": scheme,
                                "roster": roster,
                                "model": model,
                                "temperature": temperature,
                                "memory_enabled": memory_enabled,
                                "repetition": repetition,
                            }


def _resolve_scheme(vault: Path, scheme: str) -> Path:
    raw = Path(str(scheme))
    if raw.is_absolute() or ".." in raw.parts or raw.suffix.lower() != ".md":
        raise CampaignError(f"scheme must be a vault-relative .md path: {scheme!r}")
    candidate = (vault / raw).resolve()
    if not candidate.is_relative_to(vault) or not candidate.is_file():
        raise CampaignError(f"scheme not found in the campaign vault: {scheme!r}")
    return candidate


def _cell_text(value: Any) -> str:
    return str(value).replace("|", "\\|").strip()


def _write_campaign_scheme(
    vault: Path, source: Path, roster: Sequence[str], index: int,
) -> str:
    parsed = parse_deliberation_scheme(source)
    lines = [
        "| Turn | Persona | Dialectical Move | Target Concept "
        "| Primary Ontology Link |",
        "| --- | --- | --- | --- | --- |",
    ]
    for position, turn in enumerate(parsed.turns, start=1):
        speaker = roster[(position - 1) % len(roster)]
        lines.append(
            f"| {position} | {_cell_text(speaker)} | "
            f"{_cell_text(turn.move)} | {_cell_text(turn.target_concept)} | "
            f"{_cell_text(turn.ontology_hint or 'ibis:Position')} |")
    destination = (vault / "04_Workflows" / "parliamentary_deliberation"
                   / "campaign_schemes" / f"cell_{index:04d}.md")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return destination.relative_to(vault).as_posix()


def _row_for(factors: Mapping[str, Any], roster: Sequence[str],
             scheme_path: str) -> Dict[str, Any]:
    return {
        "run_id": "",
        "status": "failed",
        "error": "",
        "run_dir": "",
        "memory_enabled": factors["memory_enabled"],
        "model": factors["model"] or "",
        "temperature": factors["temperature"],
        "scheme": factors["scheme"],
        "roster": "|".join(roster),
        "repetition": factors["repetition"],
        "dqi_mean": None,
        "dqi_max": None,
        "jc_mean": None,
        "jc_grounded": 0,
        "jc_claims": 0,
        "reciprocity": None,
        "cross_speaker_interactions": None,
        "floor_time_total_s": None,
        "floor_time_speakers": 0,
        "hub_degree_max": None,
        "hub_concepts": 0,
        "node_divergence_pairs": 0,
        "evidence_count": 0,
        "rejected_evidence_count": 0,
        "grounded_turns": 0,
        "observer_support": 0,
        "observer_conflict": 0,
        "observer_neutral": 0,
        "observer_reframe": 0,
        "observer_fallback": 0,
        "apopsis_payload_path": "",
        "conversation_metrics_path": "",
        "apopsis_status": "",
        "apopsis_import_id": "",
        "apopsis_acceptance_mean": None,
        "apopsis_acceptance_median": None,
        "apopsis_quality_mean": None,
        "apopsis_quality_median": None,
        "apopsis_voted_turns": 0,
        "apopsis_total_turns": 0,
        "apopsis_scored_turns": 0,
        "apopsis_unmatched": 0,
        "apopsis_scores_path": "",
        "apopsis_error": "",
        "scheme_path": scheme_path,
    }


def _agent_note_paths(
    user_id: str, vault: Path, workspace: Path, agent_id: str,
) -> List[Path]:
    """Every note the engine could read for *agent_id*, deterministically.

    The engine's scheme scanner picks the lexicographically first duplicate
    note; the persona loader parses the whole vault. Rewriting every matching
    note therefore changes the temperature the engine actually reads without
    choosing a duplicate ourselves. A canonical record wins when present.
    """
    try:
        validated = validate_agent_id(agent_id)
    except AgentIdError as exc:
        raise CampaignError(str(exc)) from exc
    canonical = (workspace / "data" / "users" / user_id / "agents"
                 / validated / "agent.md")
    if canonical.is_file():
        return [canonical.resolve()]

    matches: List[Path] = []
    for candidate in sorted(vault.glob("**/*.md")):
        if candidate.is_symlink():
            continue
        try:
            post = frontmatter.load(candidate)
        except Exception:  # noqa: BLE001 — one bad note must not stop a scan
            continue
        metadata = post.metadata or {}
        if metadata.get("type") != "agent-workflow-node":
            continue
        declared = str(metadata.get("agent_id") or candidate.stem)
        if declared == agent_id:
            matches.append(candidate.resolve())
    return sorted(set(matches))


def _ensure_notes(
    user_id: str, vault: Path, workspace: Path, agents: Sequence[str],
) -> None:
    for agent_id in agents:
        if not _agent_note_paths(user_id, vault, workspace, agent_id):
            raise CampaignError(
                f"agent {agent_id!r} has no agent-workflow-node note")


def _apply_temperature(
    user_id: str, vault: Path, workspace: Path,
    agents: Sequence[str], temperature: Optional[float],
) -> Dict[Path, bytes]:
    if temperature is None:
        return {}
    backups: Dict[Path, bytes] = {}
    for agent_id in dict.fromkeys(agents):
        for note in _agent_note_paths(user_id, vault, workspace, agent_id):
            if not note.is_relative_to(workspace):
                raise CampaignError(
                    f"agent {agent_id!r} resolves outside the campaign workspace")
            if note in backups:
                continue
            backups[note] = note.read_bytes()
            post = frontmatter.load(note)
            metadata = dict(post.metadata or {})
            metadata["temperature"] = float(temperature)
            post.metadata = metadata
            note.write_text(frontmatter.dumps(post), encoding="utf-8")
    return backups


def _restore(backups: Mapping[Path, bytes]) -> None:
    for path, content in backups.items():
        path.write_bytes(content)


# ── metrics and stances ─────────────────────────────────────────────────────

def _frame(ttl: str, name: str):
    frame = execute_query(ttl, PRESET_QUERIES[name])
    if "Error" in frame.columns:
        return None
    return frame


def _number(value: Any) -> Optional[float]:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _metric_values(ttl_path: Path) -> Dict[str, Any]:
    ttl = ttl_path.read_text(encoding="utf-8")
    values: Dict[str, Any] = {
        "dqi_mean": None, "dqi_max": None,
        "jc_mean": None, "jc_grounded": 0, "jc_claims": 0,
        "reciprocity": None, "cross_speaker_interactions": None,
        "floor_time_total_s": None, "floor_time_speakers": 0,
        "hub_degree_max": None, "hub_concepts": 0,
        "node_divergence_pairs": 0,
    }

    frame = _frame(ttl, "Discourse Quality Index (DQI)")
    if frame is not None and len(frame):
        scores = pd.to_numeric(
            frame["compositeDQI"], errors="coerce").dropna()
        if len(scores):
            values["dqi_mean"] = float(scores.mean())
            values["dqi_max"] = float(scores.max())

    frame = _frame(ttl, "Claim Justification Score (Jc)")
    if frame is not None and len(frame):
        scores = pd.to_numeric(
            frame["boundedJustificationScore"], errors="coerce").dropna()
        values["jc_claims"] = int(len(scores))
        values["jc_grounded"] = int((scores > 0).sum())
        if len(scores):
            values["jc_mean"] = float(scores.mean())

    frame = _frame(ttl, "Discourse Reciprocity (R)")
    if frame is not None and len(frame):
        row = frame.iloc[0]
        values["reciprocity"] = _number(row.get("reciprocityScore"))
        values["cross_speaker_interactions"] = _number(
            row.get("crossSpeakerInteractions"))

    frame = _frame(ttl, "Procedural Floor Time Distribution (Ti)")
    if frame is not None and len(frame):
        values["floor_time_speakers"] = int(len(frame))
        seconds = pd.to_numeric(
            frame["totalFloorTimeSeconds"], errors="coerce").dropna()
        if len(seconds):
            values["floor_time_total_s"] = float(seconds.sum())

    frame = _frame(ttl, "Hub Centrality (W_hub)")
    if frame is not None and len(frame):
        values["hub_concepts"] = int(len(frame))
        degrees = pd.to_numeric(
            frame["degreeCentrality"], errors="coerce").dropna()
        if len(degrees):
            values["hub_degree_max"] = float(degrees.max())

    frame = _frame(ttl, "Node Divergence (D_nd)")
    if frame is not None:
        values["node_divergence_pairs"] = int(len(frame))

    try:
        from ..telemetry import log_experiment

        log_experiment("dqi_evaluation", {
            "ttl": str(ttl_path)[:300],
            **values,
        })
    except Exception:  # noqa: BLE001 — telemetry must not fail evaluation
        logger.debug("could not persist DQI telemetry", exc_info=True)
    return values


def _evidence_counts(manifest: Mapping[str, Any]) -> Dict[str, int]:
    verified = rejected = grounded = 0
    for item in (manifest.get("evidence") or {}).get("turns") or ():
        if not isinstance(item, Mapping):
            continue
        ids = [value for value in item.get("evidence_ids") or ()
               if isinstance(value, str)]
        verified += len(ids)
        rejected += len(item.get("rejected_evidence_ids") or ())
        if ids:
            grounded += 1
    return {
        "evidence_count": verified,
        "rejected_evidence_count": rejected,
        "grounded_turns": grounded,
    }


def _personal_entries(
    run_dir: Path, manifest: Mapping[str, Any],
) -> List[Any]:
    """Every parsed personal-log entry in a completed run."""
    entries: List[Any] = []
    roster = manifest.get("roster") or {}
    for row in roster.get("agents") or ():
        if not isinstance(row, Mapping):
            continue
        log_path = row.get("log_path")
        if not isinstance(log_path, str) or not log_path.strip():
            continue
        try:
            view = parse_personal_log(
                (run_dir / log_path).read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001 — a missing log is not a run failure
            continue
        entries.extend(view.entries)
    return entries


def _roster_style_vectors(
    vault: Path, manifest: Mapping[str, Any],
) -> Dict[str, Dict[str, float]]:
    """Read each roster member's mined style vector from its note."""
    vectors: Dict[str, Dict[str, float]] = {}
    for row in (manifest.get("roster") or {}).get("agents") or ():
        if not isinstance(row, Mapping):
            continue
        agent_id = str(row.get("agent_id") or "")
        note_path = row.get("note_path")
        if not agent_id or not isinstance(note_path, str):
            continue
        try:
            note = frontmatter.load(vault / note_path)
            vector = parse_style_vector(note.metadata.get("style_vector"))
        except Exception:  # noqa: BLE001 — an unmined note is not a failure
            continue
        if vector is not None:
            vectors[agent_id] = vector.model_dump()
    return vectors


def _dqi_values(
    run_dir: Path, manifest: Mapping[str, Any],
    *, style_vectors: Optional[Mapping[str, Mapping[str, Any]]] = None,
) -> Dict[str, Any]:
    """DQI-4 and Q(M) for one deliberation cell."""
    roster = manifest.get("roster") or {}
    participants = [str(value) for value in roster.get("participants") or ()]
    evidence = (manifest.get("evidence") or {}).get("turns") or ()
    scheme = (manifest.get("scheme") or {}).get("turns") or ()
    scheme_by_index = {
        int(item.get("index") or 0): item
        for item in scheme if isinstance(item, Mapping)}
    turns: List[Dict[str, Any]] = []
    for item in evidence:
        if not isinstance(item, Mapping):
            continue
        index = int(item.get("turn") or 0)
        row = scheme_by_index.get(index) or {}
        turns.append({
            "speaker": item.get("agent_id") or row.get("speaker"),
            "turn_index": index,
            "evidence_ids": list(item.get("evidence_ids") or ()),
            "relation": str(row.get("ontology_hint") or ""),
            "target": row.get("target_concept"),
        })
    components = compute_dqi_components(
        turns=turns, participants=participants,
        personal_entries=_personal_entries(run_dir, manifest))
    n = max(len(participants), 2)
    quality = deliberative_quality_score(
        graph_metrics={
            "num_nodes": n,
            "average_degree": n - 1,
            "min_degree": n - 1,
            "max_degree": n - 1,
            "connected": True,
        },
        style_diversity=style_diversity_from_vectors(
            style_vectors or {}),
        cognitive_budget_mean=10_000.0,
        procedural_metrics=components.to_dict())
    return {
        "dqi_inclusivity": components.inclusivity,
        "dqi_justification": components.justification,
        "dqi_respect": components.respect,
        "dqi_constructive_politics": components.constructive_politics,
        "dqi_composite": components.composite,
        "canary_survival_rate": None,
        "q_structure": quality.structure,
        "q_style": quality.style,
        "q_cognitive": quality.cognitive,
        "q_procedural": quality.procedural,
        "q_interaction_structure_procedural":
            quality.structure_procedural_interaction,
        "q_interaction_cognitive_procedural":
            quality.cognitive_procedural_interaction,
        "deliberative_quality_score": quality.score,
    }


def _stance_counts(
    run_dir: Path, manifest: Mapping[str, Any],
) -> Dict[str, int]:
    counts = {f"observer_{stance}": 0 for stance in STANCES}
    counts["observer_fallback"] = 0
    roster = manifest.get("roster") or {}
    rows = {
        str(row.get("agent_id") or ""): row
        for row in roster.get("agents") or ()
        if isinstance(row, Mapping)
    }
    for observer_id in roster.get("observers") or ():
        row = rows.get(str(observer_id))
        if not row:
            continue
        log_path = row.get("log_path")
        if not isinstance(log_path, str) or not log_path.strip():
            continue
        try:
            view = parse_personal_log(
                (run_dir / log_path).read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001 — a missing log is not a run failure
            continue
        for entry in view.entries:
            if entry.stance not in STANCES:
                continue
            counts[f"observer_{entry.stance}"] += 1
            if entry.fallback:
                counts["observer_fallback"] += 1
    return counts


# ── the campaign ───────────────────────────────────────────────────────────

def _score_values(scores_path: Optional[Path]) -> Dict[str, Any]:
    values: Dict[str, Any] = {
        "apopsis_acceptance_mean": None,
        "apopsis_acceptance_median": None,
        "apopsis_quality_mean": None,
        "apopsis_quality_median": None,
        "apopsis_voted_turns": 0,
        "apopsis_total_turns": 0,
        "apopsis_scored_turns": 0,
        "apopsis_unmatched": 0,
        "apopsis_scores_path": "",
    }
    if scores_path is None:
        return values
    path = Path(scores_path)
    if not path.is_file():
        return values
    data = json.loads(path.read_text(encoding="utf-8"))
    scores = [item for item in data.get("scores") or ()
              if isinstance(item, Mapping)]
    unmatched = [item for item in data.get("unmatched") or ()
                 if isinstance(item, Mapping)]
    acceptance = [
        value for value in (_number(item.get("acceptance"))
                            for item in scores)
        if value is not None
    ]
    quality = [
        value for value in (_number(item.get("quality"))
                            for item in scores)
        if value is not None
    ]
    voted_turns = 0
    for item in scores:
        vote_count = _number(item.get("vote_count"))
        if item.get("status") == "unvoted":
            continue
        if item.get("status") == "voted" or (
                vote_count is not None and vote_count > 0) or (
                vote_count is None and (
                    _number(item.get("acceptance")) is not None
                    or _number(item.get("quality")) is not None)):
            voted_turns += 1
    values["apopsis_acceptance_mean"] = (
        sum(acceptance) / len(acceptance) if acceptance else None)
    values["apopsis_acceptance_median"] = (
        float(statistics.median(acceptance)) if acceptance else None)
    values["apopsis_quality_mean"] = (
        sum(quality) / len(quality) if quality else None)
    values["apopsis_quality_median"] = (
        float(statistics.median(quality)) if quality else None)
    values["apopsis_voted_turns"] = voted_turns
    values["apopsis_total_turns"] = len(scores)
    values["apopsis_scored_turns"] = sum(
        1 for item in scores
        if _number(item.get("acceptance")) is not None
        or _number(item.get("quality")) is not None)
    values["apopsis_unmatched"] = len(unmatched)
    values["apopsis_scores_path"] = str(path)
    return values


def _log(path: Path, record: Mapping[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")


def _summary_row(
    *, factors: Mapping[str, Any], roster: Sequence[str], scheme_path: str,
    run_dir: Path, manifest: Mapping[str, Any],
    metrics_path: Path, apopsis_path: Path,
    style_vectors: Optional[Mapping[str, Mapping[str, Any]]] = None,
) -> Dict[str, Any]:
    row = _row_for(factors, roster, scheme_path)
    row.update(_metric_values(metrics_path))
    row.update(_evidence_counts(manifest))
    row.update(_stance_counts(run_dir, manifest))
    row.update(_dqi_values(
        run_dir, manifest, style_vectors=style_vectors))
    row["run_id"] = str(manifest.get("run_id") or "")
    row["status"] = "completed"
    row["run_dir"] = str(run_dir)
    row["apopsis_payload_path"] = str(apopsis_path)
    row["conversation_metrics_path"] = str(metrics_path)
    return row


def _run_cell(
    *, config: CampaignConfig, factors: Mapping[str, Any],
    vault: Path, workspace: Path, client: Any,
    apopsis_client: Any = None,
) -> Dict[str, Any]:
    source_scheme = _resolve_scheme(vault, factors["scheme"])
    roster: Tuple[str, ...] = (
        tuple(factors["roster"]) if factors["roster"]
        else tuple(dict.fromkeys(
            turn.speaker for turn in
            parse_deliberation_scheme(source_scheme).turns)))
    _ensure_notes(config.user_id, vault, workspace, roster)

    if factors["roster"]:
        scheme_path = _write_campaign_scheme(
            vault, source_scheme, roster, int(factors["cell"]))
    else:
        scheme_path = source_scheme.relative_to(vault).as_posix()

    backups = _apply_temperature(
        config.user_id, vault, workspace, roster, factors["temperature"])
    try:
        events = list(run_deliberation(
            user_id=config.user_id,
            project_id=config.project_id,
            topic=config.topic,
            scheme=scheme_path,
            max_chars=config.max_chars,
            options=DeliberationOptions(
                memory_enabled=bool(factors["memory_enabled"])),
            client=client,
            model_override=factors["model"] or None,
        ))
    finally:
        _restore(backups)

    start = next((event for event in events
                  if event.get("type") == "start"), None)
    final = events[-1] if events else None
    if final is None:
        raise CampaignError("the engine produced no events")
    if start is None:
        raise CampaignError(
            str(final.get("error") or "the engine failed before its start event"))
    if not final.get("ok"):
        raise CampaignError(str(final.get("error") or "run failed"))
    run_dir = vault / str(start["run_dir"])
    if not run_dir.is_dir():
        raise CampaignError("the engine reported a missing run directory")

    metrics_path = compile_run_metrics(run_dir)
    apopsis_path = compile_apopsis_bundle(
        run_dir, user_id=config.user_id)

    apopsis_values: Dict[str, Any] = {}
    if apopsis_client is not None:
        try:
            result = roundtrip_run(
                run_dir, apopsis_client, user_id=config.user_id)
        except ApopsisPartialSubmissionError as exc:
            apopsis_values = {
                "apopsis_status": "partial",
                "apopsis_import_id": exc.submission.import_id,
                "apopsis_error": str(exc),
            }
        except ApopsisClientError as exc:
            apopsis_values = {
                "apopsis_status": "failed",
                "apopsis_error": str(exc),
            }
        else:
            apopsis_values = _score_values(result.scores_path)
            apopsis_values["apopsis_status"] = (
                "scored" if result.scores_path is not None
                else "submitted")
            apopsis_values["apopsis_import_id"] = result.receipt.import_id

    manifest = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    row = _summary_row(
        factors=factors, roster=roster, scheme_path=scheme_path,
        run_dir=run_dir, manifest=manifest,
        metrics_path=metrics_path, apopsis_path=apopsis_path,
        style_vectors=_roster_style_vectors(vault, manifest))
    row.update(apopsis_values)
    return row


def run_campaign(
    config: CampaignConfig | Mapping[str, Any] | str | Path,
    *,
    client: Any = None,
    project_root: Optional[str | Path] = None,
    apopsis_client: Any = None,
) -> CampaignResult:
    """Run every cell sequentially and write the joined campaign artifacts."""
    if not isinstance(config, CampaignConfig):
        config = load_campaign_config(config)
    if apopsis_client is None and config.apopsis is not None:
        try:
            apopsis_client = client_from_config(ApopsisConfig.from_env(
                base_url=config.apopsis.base_url,
                transport=config.apopsis.transport,
                category=config.apopsis.category,
                timeout_s=config.apopsis.timeout_s,
            ))
        except ApopsisConfigError as exc:
            raise CampaignError(str(exc)) from exc

    output_dir = config.output_dir
    if output_dir.exists() and any(output_dir.iterdir()):
        raise CampaignError(
            f"output_dir must be fresh or empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    source_root = (Path(project_root).resolve() if project_root is not None
                   else Path(_current_project_root()).resolve())
    reset_stores()
    try:
        workspace, vault = _copy_workspace(config, source_root, output_dir)
    finally:
        reset_stores()

    previous_root = _set_project_root(workspace)
    log_path = output_dir / "campaign.log"
    log_path.write_text("", encoding="utf-8")
    rows: List[Dict[str, Any]] = []
    attempted = succeeded = failed = 0
    try:
        for factors in _cells(config):
            attempted += 1
            try:
                row = _run_cell(
                    config=config, factors=factors, vault=vault,
                    workspace=workspace, client=client,
                    apopsis_client=apopsis_client)
                succeeded += 1
            except Exception as exc:  # noqa: BLE001 — a cell must not abort
                logger.warning("campaign cell %s failed: %s",
                               factors.get("cell"), exc)
                roster = tuple(factors["roster"] or ())
                row = _row_for(factors, roster, factors["scheme"])
                row["error"] = str(exc) or type(exc).__name__
                failed += 1
            rows.append(row)
            _log(log_path, row)
    finally:
        _set_project_root_back(previous_root)
        reset_stores()

    summary_csv = output_dir / "campaign_summary.csv"
    frame = pd.DataFrame(rows, columns=SUMMARY_COLUMNS)
    frame.to_csv(summary_csv, index=False)
    summary_parquet: Optional[Path] = None
    parquet_path = output_dir / "campaign_summary.parquet"
    try:
        frame.to_parquet(parquet_path, index=False)
        summary_parquet = parquet_path
    except Exception as exc:  # noqa: BLE001 — parquet is optional
        logger.warning("campaign parquet export skipped: %s", exc)

    return CampaignResult(
        output_dir=output_dir,
        summary_csv=summary_csv,
        summary_parquet=summary_parquet,
        log_path=log_path,
        rows=tuple(rows),
        runs_attempted=attempted,
        runs_succeeded=succeeded,
        runs_failed=failed,
    )


def _current_project_root() -> str:
    from src.config import config as dh_config  # Digital_Humanities

    return str(dh_config.project_root)


def _set_project_root_back(previous: Any) -> None:
    from src.config import config as dh_config  # Digital_Humanities

    dh_config.project_root = previous
