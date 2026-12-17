"""Saved deliberation runs for the log overview.

The live monitor owns a run while it runs; after it finishes the run folder is
the source of truth. This module lists those folders and returns the
browser-facing projection the log browser renders: the saved Apopsis snapshot,
a readable transcript, the run's turns and a small, sanitized summary.

It never returns an absolute path. Older runs, or runs whose live scoring was
off, get their snapshot materialized on first read by the same local analysis
path the live view uses; the read is still a read, and a failed build simply
returns ``snapshot: null``.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Tuple

from .artifacts import MANIFEST_NAME

SNAPSHOT_NAME = "apopsis_snapshot.json"
RECEIPT_NAME = "apopsis_receipt.json"
SCORES_NAME = "scores.json"
TRANSCRIPT_NAME = "conversation.md"

_BROWSER_RECEIPT_KEYS = (
    "version",
    "run_id",
    "transport",
    "import_id",
    "positions",
    "status",
    "last_scores_sha256",
    "warnings",
)


def _read_json(path: Path) -> Any:
    if path.is_symlink() or not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _text(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


def _number(value: Any) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _integer(value: Any) -> Optional[int]:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def _record(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _rows(value: Any) -> List[Mapping[str, Any]]:
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, Mapping)]


def _strings(value: Any) -> List[str]:
    if not isinstance(value, list):
        return []
    return [
        item.strip() for item in value
        if isinstance(item, str) and item.strip()
    ]


def _inside(base: Path, relative: str) -> Optional[Path]:
    """Resolve a manifest-named artifact under *base* without symlinks."""
    if not isinstance(relative, str) or not relative.strip():
        return None
    if "\\" in relative:
        return None
    candidate = Path(relative)
    if candidate.is_absolute() or ".." in candidate.parts:
        return None
    current = base
    for part in candidate.parts:
        current = current / part
        if current.is_symlink():
            return None
    try:
        resolved = current.resolve()
    except OSError:
        return None
    base_resolved = base.resolve()
    if resolved != base_resolved and base_resolved not in resolved.parents:
        return None
    return resolved


def iter_run_folders(
    vault_root: Path,
) -> Iterator[Tuple[Path, Mapping[str, Any]]]:
    """Every run folder with a readable ``run.json`` inside the vault."""
    root = Path(vault_root).resolve()
    for current, _dirnames, filenames in os.walk(root, followlinks=False):
        if MANIFEST_NAME not in filenames:
            continue
        folder = Path(current)
        if folder.parent.name != "runs":
            continue
        if folder.is_symlink() or not folder.is_dir():
            continue
        manifest_file = folder / MANIFEST_NAME
        if manifest_file.is_symlink() or not manifest_file.is_file():
            continue
        manifest = _read_json(manifest_file)
        if not isinstance(manifest, Mapping):
            continue
        yield folder, manifest


def _turns(
    folder: Path,
    manifest: Mapping[str, Any],
    snapshot: Optional[Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    timings = _read_json(folder / "timings.json")
    timings = _record(timings)
    milliseconds: Dict[int, float] = {}
    for row in _rows(timings.get("turns")):
        turn = _integer(row.get("turn"))
        value = _number(row.get("turn_total_ms"))
        if turn is not None and value is not None:
            milliseconds[turn] = value

    turns: List[Dict[str, Any]] = []
    positions = _rows(snapshot.get("positions")) if snapshot else []
    for position in positions:
        index = _integer(position.get("turn_index"))
        if index is None:
            continue
        claim = position.get("claim")
        turns.append({
            "phase": "statement",
            "index": index,
            "agent_id": _text(position.get("agent_id")),
            "label": _text(position.get("speaker"))
            or _text(position.get("label")),
            "target": _text(position.get("target_concept")) or None,
            "chars": len(claim) if isinstance(claim, str) else 0,
            "ms": milliseconds.get(index, 0.0),
        })

    if not turns:
        scheme = _record(manifest.get("scheme"))
        for row in _rows(scheme.get("turns")):
            index = _integer(row.get("index"))
            if index is None:
                continue
            speaker = _text(row.get("speaker"))
            turns.append({
                "phase": _text(row.get("move")) or "statement",
                "index": index,
                "agent_id": speaker,
                "label": speaker,
                "target": _text(row.get("target_concept")) or None,
                "chars": 0,
                "ms": milliseconds.get(index, 0.0),
            })

    if not turns:
        for index in sorted(milliseconds):
            turns.append({
                "phase": "statement",
                "index": index,
                "agent_id": "",
                "label": "",
                "target": None,
                "chars": 0,
                "ms": milliseconds[index],
            })

    turns.sort(key=lambda row: row["index"])
    return turns


def _raw_transcript(folder: Path, manifest: Mapping[str, Any]) -> str:
    artifacts = _record(manifest.get("artifacts"))
    name = _text(artifacts.get("transcript")) or TRANSCRIPT_NAME
    path = _inside(folder, name)
    if path is not None and path.is_file() and not path.is_symlink():
        try:
            text = path.read_text(encoding="utf-8")
            if text.strip():
                return text
        except OSError:
            pass

    run_id = _text(manifest.get("run_id"))
    topic = _text(manifest.get("topic")) or run_id
    scheme = _record(manifest.get("scheme"))
    turns = _integer(manifest.get("turns_completed")) or 0
    return "\n".join([
        f"# Deliberation — {topic}",
        "",
        f"- **Run:** `{run_id}`",
        f"- **Status:** {_text(manifest.get('status')) or 'unknown'}",
        f"- **Started:** {_text(manifest.get('started_at')) or 'unknown'}",
        f"- **Finished:** {_text(manifest.get('finished_at')) or 'not finished'}",
        f"- **Scheme:** `{_text(scheme.get('path')) or 'unknown'}`",
        f"- **Turns completed:** {turns}",
        "",
        "No `conversation.md` transcript is present in this run folder.",
        "",
    ])


def _browser_receipt(receipt: Any) -> Optional[Dict[str, Any]]:
    """Keep the ids and status, never a base URL or a payload hash."""
    if not isinstance(receipt, Mapping):
        return None
    return {
        key: receipt[key]
        for key in _BROWSER_RECEIPT_KEYS
        if key in receipt
    }


def ensure_snapshot(
    folder: Path,
    *,
    user_id: str = "",
) -> Optional[Dict[str, Any]]:
    """Materialize the saved snapshot for a run that predates persistence."""
    existing = _read_json(folder / SNAPSHOT_NAME)
    if isinstance(existing, Mapping):
        return dict(existing)
    if not (folder / MANIFEST_NAME).is_file():
        return None
    if not (folder / "conversation.ttl").is_file():
        return None
    try:
        from ..apopsis_bridge.live import LiveApopsisSession
    except Exception:  # noqa: BLE001 — an import failure is just no snapshot
        return None
    session: Optional[Any] = None
    try:
        session = LiveApopsisSession(folder, user_id=user_id)
        built = session.snapshot_from_artifacts()
    except Exception:  # noqa: BLE001 — a read never fails the endpoint
        built = None
    finally:
        if session is not None:
            session.close()
    if not isinstance(built, Mapping):
        return None
    saved = _read_json(folder / SNAPSHOT_NAME)
    return dict(saved) if isinstance(saved, Mapping) else dict(built)


def _summary_row(
    root: Path,
    folder: Path,
    manifest: Mapping[str, Any],
) -> Optional[Dict[str, Any]]:
    run_id = _text(manifest.get("run_id"))
    if not run_id:
        return None
    snapshot = _read_json(folder / SNAPSHOT_NAME)
    snapshot = snapshot if isinstance(snapshot, Mapping) else None
    scheme = _record(manifest.get("scheme"))
    roster = _record(manifest.get("roster"))
    agents = _rows(roster.get("agents"))
    warnings = _strings(manifest.get("warnings"))
    turns = _integer(manifest.get("turns_completed"))
    if turns is None and snapshot is not None:
        turns = len(_rows(snapshot.get("positions")))
    if turns is None:
        turns = len(_rows(scheme.get("turns")))
    return {
        "run_dir": folder.relative_to(root).as_posix(),
        "run_id": run_id,
        "topic": _text(manifest.get("topic")),
        "status": _text(manifest.get("status")),
        "started_at": _text(manifest.get("started_at")),
        "finished_at": _text(manifest.get("finished_at")) or None,
        "turns": turns,
        "agents": len(agents),
        "has_snapshot": snapshot is not None,
        "acceptance_mean": (
            _number(snapshot.get("acceptance_mean"))
            if snapshot is not None else None),
        "quality_mean": (
            _number(snapshot.get("quality_mean"))
            if snapshot is not None else None),
        "acceptance_median": (
            _number(snapshot.get("acceptance_median"))
            if snapshot is not None else None),
        "quality_median": (
            _number(snapshot.get("quality_median"))
            if snapshot is not None else None),
        "voted_turns": (
            _integer(snapshot.get("voted_turns"))
            if snapshot is not None else None),
        "total_turns": (
            _integer(snapshot.get("total_turns"))
            if snapshot is not None else None),
        "scored_positions": (
            _integer(snapshot.get("scored_positions"))
            if snapshot is not None else None),
        "scheme": _text(scheme.get("path")),
        "warnings": len(warnings),
    }


def list_debate_runs(vault_root: Path) -> List[Dict[str, Any]]:
    """Every saved deliberation run, newest first."""
    root = Path(vault_root).resolve()
    rows: List[Dict[str, Any]] = []
    for folder, manifest in iter_run_folders(root):
        row = _summary_row(root, folder, manifest)
        if row is not None:
            rows.append(row)
    rows.sort(
        key=lambda row: (row["started_at"], row["run_id"]), reverse=True)
    return rows


def read_debate_run(
    vault_root: Path,
    folder: Path,
    *,
    user_id: str = "",
) -> Dict[str, Any]:
    """One run in the log-detail shape, with a saved or backfilled snapshot."""
    root = Path(vault_root).resolve()
    folder = Path(folder).resolve()
    manifest = _read_json(folder / MANIFEST_NAME)
    if not isinstance(manifest, Mapping):
        raise ValueError("run.json is unreadable")
    run_id = _text(manifest.get("run_id"))
    if not run_id:
        raise ValueError("run.json has no run_id")

    snapshot = _read_json(folder / SNAPSHOT_NAME)
    if not isinstance(snapshot, Mapping):
        snapshot = ensure_snapshot(folder, user_id=user_id)
    receipt = _read_json(folder / RECEIPT_NAME)
    scores = _read_json(folder / SCORES_NAME)
    turns = _turns(folder, manifest, snapshot)
    raw = _raw_transcript(folder, manifest)
    scheme = _record(manifest.get("scheme"))
    roster = _record(manifest.get("roster"))
    agents = _rows(roster.get("agents"))
    artifacts = _record(manifest.get("artifacts"))
    warnings = _strings(manifest.get("warnings"))
    topic = _text(manifest.get("topic"))
    status = _text(manifest.get("status"))
    started_at = _text(manifest.get("started_at"))
    finished_at = _text(manifest.get("finished_at")) or None
    snapshot_source = (
        _text(_record(snapshot).get("source")) if snapshot else "") or None

    apopsis = None
    if isinstance(snapshot, Mapping):
        apopsis = {
            "snapshot": dict(snapshot),
            "receipt": _browser_receipt(receipt),
            "scores": dict(scores) if isinstance(scores, Mapping) else None,
        }

    return {
        "ok": True,
        "kind": "debate-run",
        "path": folder.relative_to(root).as_posix(),
        "raw": raw,
        "runs": [{
            "run_id": run_id,
            "started_at": started_at,
            "status": status,
            "turns": turns,
        }],
        "memory": [],
        "memory_available": False,
        "experiment_id": run_id,
        "apopsis": apopsis,
        "debate": {
            "run_id": run_id,
            "topic": topic,
            "status": status,
            "started_at": started_at,
            "finished_at": finished_at,
            "scheme_path": _text(scheme.get("path")),
            "turn_count": len(turns),
            "agent_count": len(agents),
            "warnings": warnings,
            "artifacts": {
                str(key): str(value)
                for key, value in artifacts.items()
                if isinstance(value, str)
            },
            "snapshot_source": snapshot_source,
        },
    }
