"""Append-only audit trail for actions on the user's Verse and account files."""

from __future__ import annotations

import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

_LOCK = threading.Lock()


def audit_log_path() -> Path:
    """Where audit lines are appended (``TALOS_LOGS_DIR`` or project logs)."""
    from src.config import config  # Digital_Humanities

    raw = os.environ.get("TALOS_LOGS_DIR", "").strip()
    base = Path(raw) if raw else Path(config.project_root) / "logs"
    return base / "verse_actions.jsonl"


def record_verse_action(
    user_id: str,
    action: str,
    *,
    status: str = "ok",
    paths: Sequence[str] = (),
    bytes: int = 0,
    detail: str = "",
) -> None:
    """Append one JSON line describing one action; never log file contents."""
    entry = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "user": str(user_id or ""),
        "action": str(action or ""),
        "status": str(status or ""),
        "paths": [str(part) for part in paths],
        "bytes": int(bytes or 0),
        "detail": str(detail or ""),
    }
    line = json.dumps(entry, ensure_ascii=False, separators=(",", ":"))
    path = audit_log_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with _LOCK:
            with path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
    except OSError:
        # An audit write failure must not break the user's operation.
        return
