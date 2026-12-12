"""Studio bridge to the ``talos-operator`` MCP server.

These tests spawn the real server over stdio with a temporary
``TALOS_OPERATOR_ROOT``: tool discovery, schema conversion, file reads and
edits, the health resource, and the synchronous lifecycle all run through
production code. The bridge must leave no server process or event-loop thread
behind after its context manager exits.
"""

import asyncio
import json
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402,F401 — binds talos_src

from talos_src.core.agent.mcp_bridge import (  # noqa: E402
    McpOperatorBridge,
    McpOperatorBridgeError,
    SyncMcpOperatorBridge,
    openai_tool_definition,
)


@pytest.fixture()
def workspace(tmp_path):
    (tmp_path / "notes.txt").write_text("one\ntwo\nthree\n", encoding="utf-8")
    return tmp_path


def test_openai_tool_definition_matches_function_call_shape():
    class Tool:
        name = "read_project_file"
        description = "Read a repository file."
        inputSchema = {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        }

    definition = openai_tool_definition(Tool())

    assert definition["type"] == "function"
    function = definition["function"]
    assert function["name"] == "read_project_file"
    assert function["description"] == "Read a repository file."
    assert function["parameters"] == Tool.inputSchema
    # The schema is copied so a caller cannot mutate the MCP tool object.
    assert function["parameters"] is not Tool.inputSchema


def test_openai_tool_definition_defaults_a_bare_schema():
    class Bare:
        name = "bare_tool"
        description = ""
        inputSchema = None

    parameters = openai_tool_definition(Bare())["function"]["parameters"]
    assert parameters == {"type": "object", "properties": {}}


def test_sync_bridge_discovers_and_reads(workspace):
    with SyncMcpOperatorBridge(
            project_root=workspace, read_health=False,
            startup_timeout=30) as bridge:
        names = {tool["function"]["name"] for tool in bridge.tools}
        assert names == {
            "read_project_file", "edit_project_file", "search_workspace",
            "run_workspace_command", "inspect_experiment_reports",
            "search_europarl_meps", "ingest_europarl_speaker",
            "inspect_speech_nlp", "analyze_query_slice_nlp",
            "compare_speakers_nlp", "search_persona_memory",
            "create_or_select_researcher_workspace",
            "inspect_telemetry_logs", "write_telemetry_note",
            "check_log_retention_status", "delete_telemetry_runs",
            "compress_old_telemetry_runs",
        }
        assert bridge.handles("read_project_file") is True
        assert bridge.handles("no_such_tool") is False
        assert bridge.call_tool(
            "read_project_file",
            {"path": "notes.txt", "start_line": 2, "end_line": 3},
        ) == "two\nthree"

    # Closing is idempotent, and the worker thread and child are gone.
    bridge.close()
    assert bridge._thread is not None and not bridge._thread.is_alive()


def test_sync_bridge_edit_writes_backup_and_audit(workspace):
    with SyncMcpOperatorBridge(
            project_root=workspace, read_health=False) as bridge:
        output = bridge.call_tool(
            "edit_project_file",
            json.dumps({
                "path": "notes.txt",
                "content": "TWO",
                "mode": "replace_block",
                "target_block": "two",
            }),
        )

    result = json.loads(output)
    assert result["ok"] is True
    assert result["backup"] == "notes.txt.bak"
    assert (workspace / "notes.txt").read_text() == "one\nTWO\nthree\n"
    assert (workspace / "notes.txt.bak").read_text() == "one\ntwo\nthree\n"
    audit = (workspace / "logs" / "operator_audit.jsonl").read_text()
    assert json.loads(audit.splitlines()[-1])["tool"] == "edit_project_file"


def test_sync_bridge_rejects_unknown_tools_and_bad_arguments(workspace):
    with SyncMcpOperatorBridge(
            project_root=workspace, read_health=False) as bridge:
        with pytest.raises(McpOperatorBridgeError,
                           match="unknown operator tool"):
            bridge.call_tool("no_such_tool", {})
        with pytest.raises(McpOperatorBridgeError, match="not valid JSON"):
            bridge.call_tool("read_project_file", "{bad")
        with pytest.raises(McpOperatorBridgeError,
                           match="must be a JSON object"):
            bridge.call_tool("read_project_file", "[]")


def test_sync_bridge_reads_health_resource(workspace):
    with SyncMcpOperatorBridge(
            project_root=workspace, read_health=True) as bridge:
        assert "talos-operator" in bridge.health_text
        assert "studio:" in bridge.health_text
        assert "port: 7860" in bridge.health_text


def test_async_bridge_is_a_context_manager(workspace):
    async def run():
        async with McpOperatorBridge(
                project_root=workspace, read_health=False) as bridge:
            return await bridge.call_tool(
                "read_project_file", {"path": "notes.txt"})

    assert "one" in asyncio.run(run())


def test_startup_failure_is_a_bridge_error(workspace):
    with pytest.raises(McpOperatorBridgeError, match="could not start"):
        with SyncMcpOperatorBridge(
                project_root=workspace,
                server_module="no_such_operator_module",
                read_health=False, startup_timeout=10):
            pass
