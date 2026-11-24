"""Deterministic grounding checks for the agent's final reply.

The model is allowed to be helpful, but it must not invent project state or
claim that an action happened when no tool confirmed it.  This module keeps a
small evidence ledger from the tool loop and compares the reply against it:

* action claims require a successful tool of the matching kind;
* paths, experiment ids and counted nouns must occur in the user's message,
  the UI context, or a tool result;
* a navigation claim requires a structured ``ui_action`` from ``open_view``;
* a failed tool cannot be reported as a success.

The result is advisory and explicit.  It never rewrites the model's words:
the SPA renders the warnings, and API clients receive the same object, so the
operator can see exactly where the reply outran its evidence.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence


@dataclass(frozen=True)
class ToolRecord:
    """One executed tool call and the exact result the model saw."""

    name: str
    status: str
    arguments: Dict[str, Any]
    result: str
    parsed: Any


_PATH_RE = re.compile(
    r"(?<![\w./-])(?:[A-Za-z0-9_.@+-]+/)+[A-Za-z0-9_.@+-]+\."
    r"(?:md|canvas|json|jsonl|py|txt|ttl|html|pdf|ya?ml)(?![\w/.-])"
)
_BACKTICK_PATH_RE = re.compile(
    r"`([^`\n]*(?:/)[^`\n]*\.(?:md|canvas|json|jsonl|py|txt|ttl|html|pdf|ya?ml))`"
)
_RUN_ID_RE = re.compile(r"\b[a-z][a-z0-9_]*-[0-9a-f]{6,16}\b")
_COUNT_RE = re.compile(
    r"\b(\d{1,6})\s+(agents?|nodes?|edges?|network\s+runs?|runs?|logs?|"
    r"reports?|turns?|rounds?|scenarios?|schemas?|provider[ -]?calls?)\b",
    re.IGNORECASE,
)
_WORD_COUNT_RE = re.compile(
    r"\b(one|two|three|four|five|six|seven|eight|nine|ten)\s+"
    r"(agents?|nodes?|edges?|network\s+runs?|runs?|logs?|reports?|turns?|"
    r"rounds?|scenarios?|schemas?|provider[ -]?calls?)\b",
    re.IGNORECASE,
)
_WORD_NUMBERS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
}

_DELETE_CLAIM_RE = re.compile(
    r"\b(?:i|we)\s+(?:have\s+|just\s+|successfully\s+)*"
    r"(?:deleted|removed|trashed|moved|cleaned(?:\s+up)?)\b"
    r"|\b(?:has|have)\s+been\s+(?:deleted|removed|trashed|moved)\b"
    r"|(?:^|\n)\s*(?:deleted|removed|trashed|moved)\s+"
    r"(?:the\s+)?(?:run|log|report|file|folder|experiment|network)\b",
    re.IGNORECASE | re.MULTILINE,
)
_CREATE_CLAIM_RE = re.compile(
    r"\b(?:i|we)\s+(?:have\s+)?(?:created|wrote|saved|generated)\b"
    r"|\b(?:created|wrote|saved|generated)\s+(?:the\s+)?"
    r"(?:scenario|schema|note|file|report|canvas|experiment)\b"
    r"|\b(?:created|wrote|saved|generated)\s+`?[^\n`]*"
    r"(?:/|\.(?:md|canvas|json))\b",
    re.IGNORECASE,
)
_NAV_CLAIM_RE = re.compile(
    r"\b(?:opened|switched|navigated|took\s+you|brought\s+up|now\s+showing|"
    r"is\s+now\s+open|are\s+now\s+open)\b",
    re.IGNORECASE,
)
_RUN_CLAIM_RE = re.compile(
    r"\b(?:started|launched|ran|executed|initiated)\s+(?:the\s+)?"
    r"(?:run|experiment|deliberation|network|diffusion)\b"
    r"|\b(?:run|experiment|deliberation)\s+(?:has\s+)?started\b",
    re.IGNORECASE,
)
_SUCCESS_WORD_RE = re.compile(
    r"\b(?:done|success|succeeded|complete|completed|moved|deleted|created|"
    r"saved|wrote|opened|started)\b",
    re.IGNORECASE,
)
_FAILURE_WORD_RE = re.compile(
    r"\b(?:error|failed|failure|could\s+not|cannot|refused|not\s+found|"
    r"did\s+not)\b",
    re.IGNORECASE,
)
_TOOL_CLAIM_RE = re.compile(
    r"\b(?:i|we)\s+(?:used|called|invoked|ran)\s+`?"
    r"([a-z][a-z0-9_]*_[a-z0-9_]+)`?",
    re.IGNORECASE,
)


def _successful(records: Sequence[ToolRecord]) -> List[ToolRecord]:
    return [record for record in records if record.status == "done"]


def _parsed_ok(record: ToolRecord) -> Optional[bool]:
    if isinstance(record.parsed, dict) and "ok" in record.parsed:
        return bool(record.parsed["ok"])
    return None


def _action_evidence(records: Sequence[ToolRecord]) -> Dict[str, bool]:
    """Classify the successful actions the loop actually performed."""
    delete = False
    create = False
    navigate = False
    run = False
    for record in _successful(records):
        name = record.name
        parsed = record.parsed if isinstance(record.parsed, dict) else {}
        result = record.result.lower()
        if name not in {"experiment_delete", "project_delete"} and "delete" in name:
            delete = True
        if name == "experiment_delete":
            if parsed.get("deleted") is True or parsed.get("moved"):
                delete = True
            elif "moved" in result and "not" not in result:
                delete = True
        if name in {
            "experiment_create_scenario", "experiment_create_schema",
            "write_file", "build_obsidian_note",
        }:
            if name == "write_file":
                create = "successfully" in result or parsed.get("ok") is True
            else:
                create = parsed.get("ok") is True or "saved" in result
        if name == "project_write" and parsed.get("verified") is True:
            op = str(parsed.get("op") or "")
            if op in {"create", "replace", "append", "copy", "mkdir"}:
                create = True
            elif op == "move":
                create = True
                delete = True
        if name == "project_delete" and parsed.get("verified") is True:
            if parsed.get("deleted") is True or parsed.get("mode") in {
                "trash", "permanent"
            }:
                delete = True
        if name == "open_view" and isinstance(parsed.get("ui_action"), dict):
            navigate = True
        if name in {"run_dialogue_experiment", "experiment_run",
                    "run_experiment"}:
            if parsed.get("job_id") or parsed.get("ok") is True:
                run = True
    return {
        "delete": delete, "create": create,
        "navigate": navigate, "run": run,
    }


def _allowed_text(records: Sequence[ToolRecord], user_message: str,
                  history: str, ui_context: str) -> str:
    parts = [user_message, history, ui_context]
    parts.extend(record.result for record in records)
    return "\n".join(part for part in parts if part)


def _normalize_unit(unit: str) -> str:
    lowered = re.sub(r"\s+", " ", str(unit or "").strip().lower())
    mapping = {
        "agent": "agents", "agents": "agents",
        "node": "nodes", "nodes": "nodes",
        "edge": "edges", "edges": "edges",
        "run": "runs", "runs": "runs", "network run": "runs",
        "network runs": "runs",
        "log": "logs", "logs": "logs",
        "report": "reports", "reports": "reports",
        "turn": "turns", "turns": "turns",
        "round": "rounds", "rounds": "rounds",
        "scenario": "scenarios", "scenarios": "scenarios",
        "schema": "schemas", "schemas": "schemas",
        "provider call": "provider calls", "provider calls": "provider calls",
        "provider-call": "provider calls", "provider-calls": "provider calls",
    }
    return mapping.get(lowered, lowered)


def _known_counts(records: Sequence[ToolRecord]) -> Dict[str, set]:
    """Numbers that tool results actually establish, keyed by unit.

    A count claim is checked against this map when the unit has structured
    evidence. This is stricter than scanning every number in a result: an id
    or timestamp containing ``7`` must not license "7 network runs".
    """
    known: Dict[str, set] = {}

    def add(unit: str, value: Any) -> None:
        try:
            number = int(value)
        except (TypeError, ValueError):
            return
        known.setdefault(unit, set()).add(number)

    unit_map = {
        "scenarios": "scenarios",
        "schemas": "schemas",
        "network_runs": "runs",
        "runs": "runs",
        "logs": "logs",
        "reports": "reports",
        "agents": "agents",
        "turns": "turns",
        "provider_calls": "provider calls",
        "nodes": "nodes",
        "edges": "edges",
        "rounds": "rounds",
    }
    list_map = {
        "scenarios": "scenarios",
        "schemas": "schemas",
        "network_runs": "runs",
        "logs": "logs",
        "reports": "reports",
        "agents": "agents",
        "cast": "agents",
        "turns": "turns",
    }
    for record in records:
        parsed = record.parsed if isinstance(record.parsed, dict) else {}
        counted_units = set()
        counts = parsed.get("counts")
        if isinstance(counts, dict):
            for key, value in counts.items():
                unit = unit_map.get(str(key))
                if unit:
                    add(unit, value)
                    counted_units.add(unit)
        for key, unit in unit_map.items():
            if key in parsed and not isinstance(parsed.get(key), (dict, list)):
                add(unit, parsed[key])
                counted_units.add(unit)
        for key, unit in list_map.items():
            rows = parsed.get(key)
            if isinstance(rows, list) and unit not in counted_units:
                add(unit, len(rows))
        for row in parsed.get("network_runs") or []:
            if not isinstance(row, dict):
                continue
            for key in ("nodes", "rounds"):
                add(unit_map[key], row.get(key))
    return known


def _extract_paths(text: str) -> List[str]:
    found = set(_PATH_RE.findall(text))
    found.update(
        token.strip() for token in _BACKTICK_PATH_RE.findall(text)
        if token.strip()
    )
    return sorted(found)


def _path_supported(path: str, allowed: str) -> bool:
    """Accept exact evidence, plus a prose-abbreviated path whose tail is real.

    Tables often render ``.trash/.../run-id/Network.canvas`` to avoid a wall
    of timestamps. If both the distinctive final components occur in a tool
    result, the abbreviation is supported; a fabricated tail still fails.
    """
    if path in allowed:
        return True
    normalized = path.replace("…", "...")
    if "..." not in normalized:
        return False
    parts = [
        part for part in normalized.split("/")
        if part and part != "..."
    ]
    if len(parts) < 2:
        return False
    if "/".join(parts[-2:]) in allowed:
        return True
    # A generated network run's identity is its experiment id. The inventory
    # may return the id without spelling out the standard Network.canvas path.
    return (
        parts[-1] == "Network.canvas"
        and parts[-2] in allowed
    )


def _summarise(record: ToolRecord) -> Dict[str, Any]:
    parsed = record.parsed if isinstance(record.parsed, dict) else {}
    summary: Dict[str, Any] = {
        "tool": record.name,
        "status": record.status,
    }
    for key in (
        "ok", "error", "path", "experiment_id", "ui_action", "deleted",
        "dry_run", "trash_path", "counts", "provider_calls", "closed_loop",
        "verified", "op", "mode", "destination",
    ):
        if key in parsed:
            summary[key] = parsed[key]
    if isinstance(parsed.get("cast"), list):
        summary["cast"] = len(parsed["cast"])
    if isinstance(parsed.get("moved"), list):
        summary["moved"] = parsed["moved"][:8]
    return summary


def verify_agent_reply(
    reply: str,
    records: Sequence[ToolRecord],
    ui_actions: Sequence[Dict[str, Any]],
    *,
    user_message: str = "",
    history: str = "",
    ui_context: str = "",
) -> Dict[str, Any]:
    """Compare a final reply with the run's actual tool evidence."""
    warnings: List[str] = []
    severe = False
    text = str(reply or "")
    allowed = _allowed_text(records, user_message, history, ui_context)
    actions = _action_evidence(records)

    if _DELETE_CLAIM_RE.search(text) and not actions["delete"]:
        warnings.append(
            "The reply says an item was deleted/moved, but no successful "
            "delete tool call confirms it. Treat the item as not deleted.")
        severe = True
    if _CREATE_CLAIM_RE.search(text) and not actions["create"]:
        warnings.append(
            "The reply says something was created/saved, but no successful "
            "write/create tool call confirms it.")
        severe = True
    if _NAV_CLAIM_RE.search(text) and not ui_actions:
        warnings.append(
            "The reply says a view was opened or switched, but the run "
            "emitted no navigation action.")
        severe = True
    if _RUN_CLAIM_RE.search(text) and not actions["run"]:
        warnings.append(
            "The reply says an experiment run was started, but no successful "
            "run tool call confirms it.")
        severe = True

    for path in _extract_paths(text):
        if not _path_supported(path, allowed):
            warnings.append(
                f"The reply mentions an unverified path: {path}. It was not "
                "returned by a tool or supplied in the conversation.")
    for run_id in set(_RUN_ID_RE.findall(text)):
        if run_id not in allowed:
            warnings.append(
                f"The reply mentions an unverified experiment id: {run_id}.")
    allowed_numbers = set(re.findall(r"\b\d{1,6}\b", allowed))
    known_counts = _known_counts(records)
    checks = [
        (value, unit, f"{value} {unit}")
        for value, unit in _COUNT_RE.findall(text)
    ]
    checks.extend(
        (str(_WORD_NUMBERS[word.lower()]), unit, f"{word} {unit}")
        for word, unit in _WORD_COUNT_RE.findall(text)
    )
    for value, unit, shown in checks:
        normalized = _normalize_unit(unit)
        if normalized in known_counts:
            if int(value) not in known_counts[normalized]:
                warnings.append(
                    f"The reply states '{shown}', but the tool evidence "
                    f"supports {sorted(known_counts[normalized])} "
                    f"{normalized}.")
        elif value not in allowed_numbers:
            warnings.append(
                f"The reply states '{shown}', which no tool result or "
                "user message supports.")

    failed = [
        record for record in records
        if record.status != "done" or _parsed_ok(record) is False
    ]
    if failed and _SUCCESS_WORD_RE.search(text) and not _FAILURE_WORD_RE.search(text):
        warnings.append(
            "At least one tool failed or returned ok=false, but the reply "
            "uses success language without mentioning the failure.")

    called_names = {record.name for record in records}
    for claimed in set(_TOOL_CLAIM_RE.findall(text)):
        if claimed not in called_names:
            warnings.append(
                f"The reply says tool '{claimed}' was used, but it was not "
                "called in this run.")

    evidence = [_summarise(record) for record in records]
    return {
        "ok": not warnings,
        "severe": severe,
        "warnings": warnings,
        "actions": actions,
        "tool_calls": len(records),
        "ui_actions": list(ui_actions),
        "evidence": evidence,
    }
