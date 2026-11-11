"""Tests for the agent's read-only file inspection tools.

The agent must be able to explain what the toolset can do, which means it has
to be able to read the source that implements the tools. These tests exercise
the real filesystem: the application source is the repository itself, and the
project sandbox is redirected to ``tmp_path`` exactly the way the other studio
tool tests do it. No file contents are mocked.

The two scopes are deliberately separate:

* ``project`` — the caller's own project sandbox (documents, notes, graphs,
  collections, downloads, sources, databases). ``..`` and symlink escapes are
  refused by the shared sandbox guard.
* ``source`` — the application code and documentation, read-only. User data
  (``data/users``), dotfiles such as ``.env``, and binary media are refused.
"""

import json
import sys
from pathlib import Path
from unittest import mock

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402 — binds Digital_Humanities / yt-media-pipeline paths
from app import talos_src  # noqa: E402

import src.config  # noqa: E402,F401 — patchable resolve_project_dir

REGISTRY = talos_src.core.agent.registry.TOOL_REGISTRY
READ = REGISTRY._tools["read_file"]
LIST = REGISTRY._tools["list_directory"]

#: The agent loop truncates every tool result at 4 000 characters
#: (``src/routers/agent.py``), so a read tool must budget below it.
LOOP_CAP = 4000


@pytest.fixture
def sandbox(tmp_path):
    """Redirect the user/project sandbox to tmp_path for the test."""
    with mock.patch("src.config.resolve_project_dir", return_value=tmp_path):
        yield tmp_path


def _read(**kwargs):
    return json.loads(READ.run("u", "p", **kwargs))


# ── Registration & schema ───────────────────────────────────────────────────

def test_read_file_is_registered_with_a_required_path():
    spec = READ.to_openai_tool()
    assert spec["type"] == "function"
    assert spec["function"]["name"] == "read_file"
    assert spec["function"]["description"]
    assert spec["function"]["parameters"]["required"] == ["path"]


def test_list_directory_scope_defaults_to_the_project_sandbox():
    spec = LIST.to_openai_tool()
    scope = spec["function"]["parameters"]["properties"]["scope"]
    assert scope["default"] == "project"


# ── source scope: the toolset itself is legible ────────────────────────────

def test_source_scope_reads_the_parliament_scraper():
    payload = _read(path="src/core/discourse_graph/EXPERIMENTS/"
                         "parliamentary_connection_test/parliament_scraper.py",
                    scope="source", max_lines=12)
    assert payload["ok"] is True
    assert payload["scope"] == "source"
    assert payload["total_lines"] > 100
    assert "Hellenic Parliament" in payload["content"]
    assert payload["content"].startswith("1\t")


def test_source_scope_windows_lines_and_reports_the_next_start():
    payload = _read(path="tests/fixtures/agent_source_sample.txt",
                    scope="source", start_line=2, max_lines=3)
    assert payload["ok"] is True
    assert payload["start_line"] == 2
    assert payload["end_line"] == 4
    assert payload["total_lines"] == 6
    assert payload["next_start"] == 5
    assert payload["truncated"] is True
    assert payload["content"] == (
        "2\tline two\n3\tline three\n4\tline four")


def test_source_scope_reads_tool_implementations_by_relative_path():
    payload = _read(path="src/core/agent/tools/parliament_tools.py",
                    scope="source", max_lines=20)
    assert payload["ok"] is True
    assert "parliament_search_documents" in payload["content"]


def test_source_scope_refuses_user_data():
    payload = _read(path="data/users/Panos/settings.json", scope="source")
    assert payload["ok"] is False
    assert "not readable" in payload["error"]


def test_source_scope_refuses_env_files():
    payload = _read(path=".env", scope="source")
    assert payload["ok"] is False
    assert "not readable" in payload["error"]


def test_source_scope_refuses_binary_files():
    payload = _read(
        path="tests/fixtures/parliament/attachment_01-0aib.pdf",
        scope="source")
    assert payload["ok"] is False
    assert "binary" in payload["error"].lower()


def test_source_scope_refuses_absolute_paths():
    payload = _read(path="/etc/passwd", scope="source")
    assert payload["ok"] is False
    assert "relative" in payload["error"].lower()


# ── project scope: the user's own database and artifacts ───────────────────

def test_project_scope_reads_a_sandbox_artifact(sandbox):
    documents = sandbox / "documents"
    documents.mkdir()
    (documents / "transcript.md").write_text("MARKER-9", encoding="utf-8")
    payload = _read(path="documents/transcript.md")
    assert payload["ok"] is True
    assert payload["scope"] == "project"
    assert "MARKER-9" in payload["content"]


def test_project_scope_reads_a_nested_collection_plan(sandbox):
    plan = sandbox / "collections" / "plan-1" / "plan.json"
    plan.parent.mkdir(parents=True)
    plan.write_text('{"plan_id": "plan-1"}', encoding="utf-8")
    payload = _read(path="collections/plan-1/plan.json")
    assert payload["ok"] is True
    assert "plan-1" in payload["content"]


def test_project_scope_rejects_traversal(sandbox):
    (sandbox.parent / "outside.txt").write_text("SECRET", encoding="utf-8")
    payload = _read(path="../outside.txt")
    assert payload["ok"] is False
    assert "escapes" in payload["error"]


def test_project_scope_rejects_absolute_paths(sandbox):
    payload = _read(path="/etc/passwd")
    assert payload["ok"] is False
    assert "relative" in payload["error"].lower()


def test_project_scope_refuses_binary_content(sandbox):
    (sandbox / "blob.bin").write_bytes(b"\x00\x01\x02")
    payload = _read(path="blob.bin")
    assert payload["ok"] is False
    assert "binary" in payload["error"].lower()


def test_missing_file_reports_a_clear_error(sandbox):
    payload = _read(path="documents/nope.md")
    assert payload["ok"] is False
    assert "not found" in payload["error"].lower()


# ── Output budget ──────────────────────────────────────────────────────────

def test_read_output_stays_under_the_agent_loop_cap():
    raw = READ.run(
        "u", "p",
        path="src/core/agent/tools/parliament_tools.py",
        scope="source", max_lines=1000)
    assert len(raw) <= LOOP_CAP
    payload = json.loads(raw)
    assert payload["truncated"] is True
    assert payload["next_start"] > 1


# ── list_directory: browse the source tree as well as the sandbox ──────────

def test_list_directory_source_lists_the_code_roots():
    out = LIST.run("u", "p", relative_path=".", scope="source")
    assert "src/" in out
    assert "engines/" in out
    assert "docs/" in out
    assert "data/" not in out
    # `.env.example` is a documented template; the real `.env` is never listed.
    assert "[FILE] .env.example" in out
    assert "[FILE] .env" not in out.splitlines()


def test_list_directory_source_recursive_finds_the_tool_modules():
    out = LIST.run("u", "p", relative_path="src/core/agent/tools",
                   scope="source", recursive=True)
    assert "parliament_tools.py" in out
    assert "files_tools.py" in out


def test_list_directory_source_refuses_user_data():
    out = LIST.run("u", "p", relative_path="data/users", scope="source")
    assert "not readable" in out


def test_list_directory_project_scope_still_works(sandbox):
    documents = sandbox / "documents"
    documents.mkdir()
    (documents / "a.md").write_text("x", encoding="utf-8")
    out = LIST.run("u", "p", relative_path="documents")
    assert "a.md" in out


def test_list_directory_project_recursive_walks_nested_artifacts(sandbox):
    plan = sandbox / "collections" / "plan-1" / "plan.json"
    plan.parent.mkdir(parents=True)
    plan.write_text("{}", encoding="utf-8")
    out = LIST.run("u", "p", relative_path=".", recursive=True)
    assert "collections/plan-1/plan.json" in out
