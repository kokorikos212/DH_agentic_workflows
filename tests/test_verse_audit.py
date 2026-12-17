"""Verse audit log: one JSON line per action in the configured logs dir."""

from __future__ import annotations

import json
from datetime import datetime

import app  # noqa: F401 — binds engine roots and loads talos_src

from talos_src.core.verse_audit import audit_log_path, record_verse_action


def test_audit_log_path_uses_logs_env(tmp_path, monkeypatch):
    monkeypatch.setenv("TALOS_LOGS_DIR", str(tmp_path / "logs"))
    assert audit_log_path() == tmp_path / "logs" / "verse_actions.jsonl"


def test_record_verse_action_appends_detailed_json_lines(tmp_path, monkeypatch):
    monkeypatch.setenv("TALOS_LOGS_DIR", str(tmp_path / "logs"))
    record_verse_action(
        "alice", "upload", status="ok", paths=["my_agents/a.md"],
        bytes=123, detail="2 files")
    record_verse_action(
        "alice", "delete", status="error", paths=["bad.md"], bytes=0,
        detail="outside safe")

    lines = audit_log_path().read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    first = json.loads(lines[0])
    assert datetime.fromisoformat(first["ts"]).tzinfo is not None
    assert first["user"] == "alice"
    assert first["action"] == "upload"
    assert first["status"] == "ok"
    assert first["paths"] == ["my_agents/a.md"]
    assert first["bytes"] == 123
    assert first["detail"] == "2 files"
    second = json.loads(lines[1])
    assert second["action"] == "delete"
    assert second["status"] == "error"
    assert "content" not in second


def test_record_verse_action_never_logs_file_contents(tmp_path, monkeypatch):
    monkeypatch.setenv("TALOS_LOGS_DIR", str(tmp_path / "logs"))
    record_verse_action("alice", "read", paths=["secret.txt"], bytes=10)
    raw = audit_log_path().read_text(encoding="utf-8")
    payload = json.loads(raw.strip())
    assert set(payload) == {
        "ts", "user", "action", "status", "paths", "bytes", "detail",
    }
