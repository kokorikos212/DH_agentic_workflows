"""Read-only experiment inventory and safe cleanup operations.

The agent needs to describe the current project before it changes anything:
which scenarios/schemas exist, which network runs are complete or broken,
which logs belong to which run, and which reports are available.  Deletion
is deliberately a move into ``EXPERIMENTS/.trash`` rather than an unlink, so
an operator can recover a mistaken cleanup.
"""

from __future__ import annotations

import json
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from .logbook import list_logs, parse_log
from .network import list_network_experiments
from .types import ExperimentError
from .vault import list_scenarios, vault_root
from ..vault.canvas_parser import list_canvases

NETWORKS_DIR = "EXPERIMENTS/Networks"
LOGS_DIR = "EXPERIMENTS/Logs"
SCHEMAS_DIR = "EXPERIMENTS/Schemas"
TRASH_DIR = "EXPERIMENTS/.trash"
_EXPERIMENT_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def _vault(user_id: str, project_id: str) -> Path:
    vault = vault_root(user_id, project_id)
    if not vault.is_dir():
        raise ExperimentError(f"Vault path '{vault}' not found.")
    return vault


def _report_rows(user_id: str, project_id: str,
                 limit: int) -> List[Dict[str, Any]]:
    """Branching report summaries, newest first, without reading branches."""
    from src.config import resolve_project_dir

    project = resolve_project_dir(user_id, project_id).resolve()
    root = project / "EXPERIMENTS" / "branching"
    if not root.is_dir():
        return []
    rows: List[Dict[str, Any]] = []
    for path in sorted(root.glob("*/report.json")):
        row: Dict[str, Any] = {"path": path.relative_to(project).as_posix()}
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(report, dict):
                raise ValueError("report is not a JSON object")
            row.update({
                "run_id": str(report.get("run_id") or path.parent.name),
                "topic": str(report.get("topic") or ""),
                "generated_at": str(report.get("generated_at") or ""),
            })
        except (OSError, UnicodeDecodeError, ValueError) as exc:
            row["error"] = str(exc)
        rows.append(row)
    rows.sort(key=lambda row: (str(row.get("generated_at") or ""),
                               str(row.get("path") or "")), reverse=True)
    return rows[:limit]


def _network_rows(vault: Path, limit: int) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for row in list_network_experiments(vault):
        run_dir = vault / str(row.get("path") or "")
        augmented = {
            "experiment_id": row.get("experiment_id"),
            "topology": row.get("topology"),
            "scenario": row.get("scenario_title"),
            "nodes": row.get("nodes"),
            "rounds": row.get("rounds"),
            "coverage": row.get("final_coverage"),
            "generated_at": row.get("generated_at"),
            "log_path": row.get("log_path"),
            "has_manifest": (run_dir / "manifest.json").is_file(),
            "has_canvas": (run_dir / "Network.canvas").is_file(),
            "has_apopsis": (run_dir / "apopsis_snapshot.json").is_file(),
        }
        if row.get("error"):
            augmented["error"] = row["error"]
        rows.append(augmented)
        if len(rows) >= limit:
            break
    return rows


def _trash_rows(vault: Path, limit: int) -> List[Dict[str, Any]]:
    """Archived cleanup entries, without inflating the inventory with paths."""
    root = vault / TRASH_DIR
    if not root.is_dir():
        return []
    rows: List[Dict[str, Any]] = []
    for entry in sorted(root.iterdir(), reverse=True):
        if not entry.is_dir():
            continue
        network_canvases = list(
            entry.glob("EXPERIMENTS/Networks/*/Network.canvas"))
        experiment_ids = sorted({
            path.parent.name for path in network_canvases
        })
        rows.append({
            "name": entry.name,
            "network_canvases": len(network_canvases),
            "experiment_ids": experiment_ids[:8],
        })
        if len(rows) >= limit:
            break
    return rows


def _log_rows(vault: Path, limit: int) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for row in list_logs(vault):
        rows.append({
            "path": row.path,
            "runs": row.run_count,
            "last_run_at": row.last_run_at,
            "last_status": row.last_status,
        })
        if len(rows) >= limit:
            break
    return rows


def experiment_inventory(
    user_id: str,
    project_id: str,
    *,
    limit: int = 8,
) -> Dict[str, Any]:
    """A compact snapshot of everything the experiment console can act on."""
    limit = max(1, min(int(limit), 25))
    vault = _vault(user_id, project_id)
    scenarios = list_scenarios(vault)
    schemas = [
        row for row in list_canvases(vault)
        if str(row.get("path", "")).startswith("EXPERIMENTS/Schemas/")
        and not row.get("draft")
    ]
    networks = _network_rows(vault, limit)
    logs = _log_rows(vault, limit)
    reports = _report_rows(user_id, project_id, limit)
    trash = _trash_rows(vault, limit)
    return {
        "ok": True,
        "counts": {
            "scenarios": len(scenarios),
            "schemas": len(schemas),
            "network_runs": len(list_network_experiments(vault)),
            "logs": len(list_logs(vault)),
            "reports": len(_report_rows(user_id, project_id, 200)),
            "trash": len(_trash_rows(vault, 1000)),
        },
        "scenarios": scenarios[:limit],
        "schemas": schemas[:limit],
        "network_runs": networks,
        "logs": logs,
        "reports": reports,
        "trash": trash,
        "notes": [
            "network nodes is the cast/subject count in the run manifest",
            "has_apopsis=false means the run has no scored snapshot",
            "temporary schemas (talos.draft) are omitted from the schema list",
            "trash entries are archived; they are not active experiment runs",
        ],
    }


def _resolve_in_vault(vault: Path, relative: str) -> Optional[Path]:
    raw = str(relative or "").strip()
    if not raw or Path(raw).is_absolute():
        return None
    try:
        path = (vault / raw).resolve()
    except (OSError, ValueError):
        return None
    if not path.is_relative_to(vault.resolve()):
        return None
    return path


def plan_network_experiment_delete(
    user_id: str,
    project_id: str,
    experiment_id: str,
) -> Dict[str, Any]:
    """Describe exactly what deleting one network run would move."""
    vault = _vault(user_id, project_id).resolve()
    requested = str(experiment_id or "").strip()
    if not _EXPERIMENT_ID.fullmatch(requested):
        raise ExperimentError(
            "experiment_id must be a single folder name, not a path.")
    run_dir = (vault / NETWORKS_DIR / requested).resolve()
    root = (vault / NETWORKS_DIR).resolve()
    if run_dir.parent != root or not run_dir.is_dir():
        raise ExperimentError(
            f"network experiment '{requested}' not found.")
    if not (run_dir / "manifest.json").is_file():
        raise ExperimentError(
            f"network experiment '{requested}' has no manifest.json.")

    manifest: Dict[str, Any] = {}
    try:
        loaded = json.loads(
            (run_dir / "manifest.json").read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            manifest = loaded
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        pass

    log_path = None
    log_kept = ""
    raw_log = manifest.get("log_path")
    if not raw_log and isinstance(manifest.get("artifacts"), dict):
        raw_log = manifest["artifacts"].get("log")
    resolved_log = _resolve_in_vault(vault, str(raw_log or ""))
    if resolved_log is not None and resolved_log.is_file():
        try:
            summary = parse_log(resolved_log, vault)
            run_ids = {run.run_id for run in summary.runs}
        except (ExperimentError, OSError, ValueError):
            run_ids = set()
        if run_ids and run_ids <= {requested}:
            log_path = resolved_log
        elif run_ids:
            log_kept = (
                f"log '{resolved_log.name}' contains runs "
                f"{sorted(run_ids)}; it was left in place")
        else:
            log_path = resolved_log

    run_rel = run_dir.relative_to(vault)
    paths = [run_rel]
    if log_path is not None:
        paths.append(log_path.relative_to(vault))
    return {
        "ok": True,
        "experiment_id": requested,
        "run_path": run_rel.as_posix(),
        "log_path": (log_path.relative_to(vault).as_posix()
                     if log_path is not None else None),
        "paths": [path.as_posix() for path in paths],
        "agent_files": len(list((run_dir / "Agents").glob("*")))
        if (run_dir / "Agents").is_dir() else 0,
        "log_kept": log_kept,
    }


def trash_network_experiment(
    user_id: str,
    project_id: str,
    experiment_id: str,
    *,
    confirm: bool = False,
    reason: str = "",
) -> Dict[str, Any]:
    """Move one network run and its exclusive log into ``.trash``.

    A dry run is the default.  The caller must pass ``confirm=True`` after
    the operator has seen the exact paths.  Nothing is permanently removed;
    the returned ``trash_path`` contains the same relative layout.
    """
    plan = plan_network_experiment_delete(
        user_id, project_id, experiment_id)
    if not confirm:
        plan.update({"dry_run": True, "deleted": False})
        return plan

    vault = _vault(user_id, project_id).resolve()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    trash_root = vault / TRASH_DIR / f"{stamp}-{plan['experiment_id']}"
    moved: List[str] = []
    try:
        for relative in plan["paths"]:
            source = (vault / relative).resolve()
            if not source.exists():
                continue
            destination = trash_root / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(source), str(destination))
            moved.append(relative)
    except OSError as exc:
        return {
            "ok": False,
            "error": f"could not move the run to trash: {exc}",
            "moved": moved,
            "trash_path": trash_root.relative_to(vault).as_posix(),
        }

    return {
        "ok": True,
        "dry_run": False,
        "deleted": True,
        "experiment_id": plan["experiment_id"],
        "moved": moved,
        "trash_path": trash_root.relative_to(vault).as_posix(),
        "reason": str(reason or "").strip(),
        "log_kept": plan["log_kept"],
    }
