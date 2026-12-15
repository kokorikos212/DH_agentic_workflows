"""Agent-created files: sandbox snapshots, the final envelope, and reveal.

The agent's tools write into the caller's project sandbox, but the model only
names those files in passing. These tests pin the contract that a run reports
what it actually wrote and that the SPA can ask the host to show the folder.
Everything here uses a real temporary sandbox and, for the run, the real
uvicorn transport and the real local OpenAI-compatible model.
"""

import json
import sys
from pathlib import Path

import httpx
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app import app  # noqa: E402,F401 — binds talos_src and the engines

from talos_src.core.agent import artifacts  # noqa: E402
from src.config import config as dh_config  # noqa: E402
from src.config import resolve_project_dir  # noqa: E402

# The pause suite already owns the real streamed-model and uvicorn harness.
from tests.test_agent_pause import (  # noqa: E402,F401
    _consume_stream,
    _end_chunk,
    _text_chunk,
    _tool_chunk,
    fake_llm,
    live_app,
)


def _reveal(live_app, user, project, rel_path):
    return httpx.post(
        f"{live_app}/api/files/reveal",
        json={"user_id": user, "project_id": project,
              "rel_path": rel_path},
        timeout=15).json()


def test_snapshot_reports_created_and_updated_files():
    user, project = "artifact-user", "artifact-project"
    root = resolve_project_dir(user, project).resolve()
    documents = root / "documents"
    documents.mkdir(parents=True, exist_ok=True)
    (documents / "existing.md").write_text("first", encoding="utf-8")
    outside = root.parent / "outside.txt"
    outside.write_text("not in the sandbox", encoding="utf-8")

    before = artifacts.snapshot_sandbox(user, project)
    assert before is not None
    (documents / "created.md").write_text("new report", encoding="utf-8")
    (documents / "existing.md").write_text(
        "a longer second version", encoding="utf-8")
    after = artifacts.snapshot_sandbox(user, project)

    files, total = artifacts.diff_sandbox(before, after)
    by_path = {row["rel_path"]: row for row in files}
    assert total == 2
    assert by_path["documents/created.md"]["change"] == "created"
    assert by_path["documents/existing.md"]["change"] == "updated"
    created = by_path["documents/created.md"]
    assert Path(created["path"]) == documents / "created.md"
    assert Path(created["folder"]) == documents
    assert created["name"] == "created.md"
    assert created["size"] == len("new report")
    assert "outside.txt" not in by_path


def test_snapshot_ignores_internal_and_database_files():
    user, project = "artifact-user2", "artifact-project2"
    root = resolve_project_dir(user, project).resolve()
    before = artifacts.snapshot_sandbox(user, project)
    root.mkdir(parents=True, exist_ok=True)
    (root / "stats.db").write_text("db", encoding="utf-8")
    (root / "stats.db-wal").write_text("wal", encoding="utf-8")
    cache = root / "__pycache__"
    cache.mkdir()
    (cache / "module.pyc").write_text("bytecode", encoding="utf-8")
    (root / ".hidden").write_text("hidden", encoding="utf-8")
    (root / "notes.md").write_text("kept", encoding="utf-8")
    after = artifacts.snapshot_sandbox(user, project)

    files, total = artifacts.diff_sandbox(before, after)
    assert total == 1
    assert [row["rel_path"] for row in files] == ["notes.md"]


def test_reveal_endpoint_opens_the_containing_folder(live_app, monkeypatch):
    user, project = "reveal-user", "reveal-project"
    root = resolve_project_dir(user, project).resolve()
    target = root / "documents" / "report.md"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("hello", encoding="utf-8")
    opened = []

    def record(folder):
        opened.append(Path(folder))
        return True, ""

    monkeypatch.setattr("talos_src.routers.auth.open_folder", record)

    body = _reveal(live_app, user, project, "documents/report.md")
    assert body == {"ok": True, "folder": str(root / "documents")}
    assert opened == [root / "documents"]


def test_reveal_refuses_escaping_and_missing_paths(live_app, monkeypatch):
    user, project = "reveal-user2", "reveal-project2"
    resolve_project_dir(user, project)
    opened = []
    monkeypatch.setattr("talos_src.routers.auth.open_folder",
                        lambda folder: (opened.append(folder), (True, ""))[1])

    for rel_path in ("../outside.md", "/etc/passwd"):
        body = _reveal(live_app, user, project, rel_path)
        assert body["ok"] is False, rel_path
        assert "sandbox" in body["error"].lower() or "relative" in (
            body["error"].lower())

    missing = _reveal(live_app, user, project, "documents/missing.md")
    assert missing["ok"] is False
    assert "No such file" in missing["error"]
    assert opened == []


def test_agent_run_reports_the_file_its_tool_wrote(fake_llm, live_app,
                                                   monkeypatch):
    user, project = "agent-files", "agent-files-project"
    root = resolve_project_dir(user, project).resolve()
    (root / "documents").mkdir(parents=True, exist_ok=True)
    (root / "documents" / "pre-existing.md").write_text(
        "old", encoding="utf-8")

    def write_report(**kwargs):
        target = root / "documents" / "agent-report.md"
        target.write_text("# Agent report\n", encoding="utf-8")
        return json.dumps({"ok": True, "path": "documents/agent-report.md"})

    monkeypatch.setattr(
        "src.pipeline._build_tool_map",
        lambda *args, **kwargs: {"write_report": write_report})
    fake_llm.script([
        _tool_chunk(0, "call-write", "write_report", {}),
        _end_chunk("tool_calls"),
    ])
    fake_llm.script([
        _text_chunk("Wrote the report."),
        _end_chunk(),
    ])

    response = httpx.post(
        f"{live_app}/api/agent",
        json={"message": "write the report", "user_id": user,
              "project_id": project},
        timeout=15)
    assert response.status_code == 200
    result = response.json()
    assert result["ok"] is True
    assert result["reply"] == "Wrote the report."
    assert result["files_total"] == 1
    assert result["files_truncated"] is False
    assert len(result["files"]) == 1
    row = result["files"][0]
    assert row["rel_path"] == "documents/agent-report.md"
    assert row["change"] == "created"
    assert row["path"] == str(root / "documents" / "agent-report.md")
    assert row["folder"] == str(root / "documents")
    assert row["name"] == "agent-report.md"
    assert row["size"] == len("# Agent report\n")
    assert (root / "documents" / "agent-report.md").is_file()

    opened = []
    monkeypatch.setattr("talos_src.routers.auth.open_folder",
                        lambda folder: (opened.append(str(folder)),
                                        (True, ""))[1])
    reveal = _reveal(live_app, user, project, row["rel_path"])
    assert reveal == {"ok": True, "folder": row["folder"]}
    assert opened == [row["folder"]]


def test_real_write_file_tool_writes_into_the_sandbox(fake_llm, live_app):
    """The engine writer's default output dir is shared; a Studio run must
    redirect it into the caller's project.

    Otherwise a file the model believes it created is invisible to the Files
    created list, and reveal refuses it because it lies outside the sandbox.
    """
    user, project = "sandbox-writer", "sandbox-writer-project"
    root = resolve_project_dir(user, project).resolve()
    name = "sandbox-writer-report.md"
    expected = root / name
    leaked = Path(dh_config.output_dir) / name
    try:
        fake_llm.script([
            _tool_chunk(0, "call-real-write", "write_file",
                        {"filename": name, "content": "# Real writer\n"}),
            _end_chunk("tool_calls"),
        ])
        fake_llm.script([
            _text_chunk("Saved."),
            _end_chunk(),
        ])

        response = httpx.post(
            f"{live_app}/api/agent",
            json={"message": "save a report", "user_id": user,
                  "project_id": project},
            timeout=15)
        assert response.status_code == 200
        result = response.json()
        assert result["ok"] is True
        assert expected.is_file()
        assert expected.read_text(encoding="utf-8") == "# Real writer\n"
        assert not leaked.exists()
        assert [row["rel_path"] for row in result["files"]] == [name]
        assert result["files"][0]["path"] == str(expected)

        # The model is told the absolute sandbox path, so a reply that quotes
        # it points at a file the Files created list can also reveal.
        tool_messages = [m for m in fake_llm.requests[1]["messages"]
                         if m.get("role") == "tool"]
        assert str(expected) in tool_messages[-1]["content"]
    finally:
        leaked.unlink(missing_ok=True)
        expected.unlink(missing_ok=True)


def test_real_write_file_tool_refuses_to_escape_the_sandbox(fake_llm,
                                                            live_app):
    user, project = "sandbox-writer2", "sandbox-writer2-project"
    root = resolve_project_dir(user, project).resolve()
    relative_escape = root.parent / "sandbox-writer-escape.md"
    absolute_escape = Path("/tmp/sandbox-writer-absolute.md")
    try:
        fake_llm.script([
            _tool_chunk(0, "call-relative-escape", "write_file",
                        {"filename": "../sandbox-writer-escape.md",
                         "content": "nope"}),
            _tool_chunk(1, "call-absolute-escape", "write_file",
                        {"filename": str(absolute_escape),
                         "content": "nope"}),
            _end_chunk("tool_calls"),
        ])
        fake_llm.script([
            _text_chunk("Could not save those."),
            _end_chunk(),
        ])

        response = httpx.post(
            f"{live_app}/api/agent",
            json={"message": "try to escape", "user_id": user,
                  "project_id": project},
            timeout=15)
        result = response.json()
        assert result["ok"] is True
        assert result["files"] == []
        assert not relative_escape.exists()
        assert not absolute_escape.exists()
        tool_text = " ".join(
            str(m.get("content", ""))
            for m in fake_llm.requests[1]["messages"]
            if m.get("role") == "tool")
        assert tool_text.count("Tool Error") == 2, tool_text
        assert "sandbox" in tool_text.lower()
    finally:
        relative_escape.unlink(missing_ok=True)
        absolute_escape.unlink(missing_ok=True)


def test_streamed_final_carries_the_files_the_run_wrote(
        fake_llm, live_app, monkeypatch):
    """The SPA reads the stream, not ``/api/agent``; its final must carry them."""
    user, project = "stream-files", "stream-files-project"
    root = resolve_project_dir(user, project).resolve()

    def write_note(**kwargs):
        target = root / "notes" / "stream-note.md"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("streamed", encoding="utf-8")
        return json.dumps({"ok": True})

    monkeypatch.setattr(
        "src.pipeline._build_tool_map",
        lambda *args, **kwargs: {"write_note": write_note})
    fake_llm.script([
        _tool_chunk(0, "call-note", "write_note", {}),
        _end_chunk("tool_calls"),
    ])
    fake_llm.script([
        _text_chunk("Done."),
        _end_chunk(),
    ])

    envelopes = _consume_stream(
        live_app, "/api/agent/stream",
        {"message": "write a note", "user_id": user,
         "project_id": project})
    final = envelopes[-1]
    assert final["type"] == "final"
    assert final["ok"] is True
    assert final["files_total"] == 1
    assert [row["rel_path"] for row in final["files"]] == [
        "notes/stream-note.md"]
    assert final["files"][0]["change"] == "created"
