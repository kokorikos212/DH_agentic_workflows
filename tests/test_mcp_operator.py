"""talos-operator MCP server: registration, edits, audit, and resources.

These tests exercise the server functions directly (the decorators return the
original callables) and the public FastMCP registry for names and schemas.
Every filesystem test points ``PROJECT_ROOT`` at ``tmp_path`` so the real
checkout is never touched.
"""

import asyncio
import json
import os
import sys
from pathlib import Path

import pytest
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from mcp_operator import server as operator  # noqa: E402


@pytest.fixture()
def workspace(tmp_path, monkeypatch):
    """A throwaway project root for one test."""
    monkeypatch.setattr(operator, "PROJECT_ROOT", tmp_path)
    (tmp_path / "data").mkdir()
    return tmp_path


def _tools():
    return {tool.name: tool for tool in asyncio.run(operator.mcp.list_tools())}


def _audit_entries(workspace):
    path = workspace / "logs" / "operator_audit.jsonl"
    assert path.is_file()
    return [json.loads(line) for line in path.read_text().splitlines() if line]


# ── Registration ────────────────────────────────────────────────────────────


def test_server_name_and_tools_registered():
    assert operator.mcp.name == "talos-operator"
    tools = _tools()
    assert set(tools) == {
        "read_project_file",
        "edit_project_file",
        "search_workspace",
        "run_workspace_command",
        "inspect_experiment_reports",
    }
    assert all(tool.description for tool in tools.values())


def test_edit_tool_schema_has_modes():
    schema = _tools()["edit_project_file"].inputSchema
    assert schema["properties"]["mode"]["enum"] == [
        "overwrite", "replace_block"]
    assert {"path", "content"} <= set(schema["required"])


def test_resources_registered():
    resources = asyncio.run(operator.mcp.list_resources())
    templates = asyncio.run(operator.mcp.list_resource_templates())
    assert "talos://status/health" in {str(item.uri) for item in resources}
    assert "talos://persona/{agent_id}" in {
        item.uriTemplate for item in templates}


# ── read_project_file ───────────────────────────────────────────────────────


def test_read_project_file_slices_inclusive(workspace):
    (workspace / "notes.txt").write_text("one\ntwo\nthree\nfour\n")
    assert operator.read_project_file("notes.txt", 2, 3) == "two\nthree"
    assert operator.read_project_file("notes.txt") == (
        "one\ntwo\nthree\nfour\n[end of file: 4 line(s) total]")


def test_read_project_file_past_end_reports_length(workspace):
    (workspace / "short.txt").write_text("a\nb\n")
    assert "past the end" in operator.read_project_file("short.txt", 9)


def test_read_project_file_caps_long_ranges(workspace):
    (workspace / "long.txt").write_text(
        "\n".join(f"line {n}" for n in range(1, 2501)))
    result = operator.read_project_file("long.txt", 1, 2500)
    lines = result.splitlines()
    assert lines[0] == "line 1"
    assert lines[1999] == "line 2000"
    assert "capped at 2000" in lines[-1]
    assert "line 2001" not in result


def test_read_project_file_rejects_escape_and_missing(workspace):
    with pytest.raises(ValueError, match="escapes the project root"):
        operator.read_project_file("../outside.txt")
    with pytest.raises(ValueError, match="file not found"):
        operator.read_project_file("absent.txt")


def test_read_project_file_rejects_oversized_file(workspace):
    huge = workspace / "huge.log"
    with huge.open("wb") as handle:
        handle.truncate(operator.MAX_READ_BYTES + 1)
    with pytest.raises(ValueError, match="too large"):
        operator.read_project_file("huge.log")


# ── edit_project_file ───────────────────────────────────────────────────────


def test_edit_overwrite_creates_backup_and_audit(workspace):
    target = workspace / "src" / "module.py"
    target.parent.mkdir()
    target.write_text("old\n")

    result = json.loads(operator.edit_project_file("src/module.py", "new\n"))

    assert result["ok"] is True
    assert result["path"] == "src/module.py"
    assert result["mode"] == "overwrite"
    assert result["backup"] == "src/module.py.bak"
    assert result["occurrences"] is None
    assert target.read_text() == "new\n"
    assert (workspace / "src" / "module.py.bak").read_text() == "old\n"

    entry = _audit_entries(workspace)[-1]
    assert entry["tool"] == "edit_project_file"
    assert entry["ok"] is True
    assert entry["path"] == "src/module.py"
    assert entry["backup"] == "src/module.py.bak"
    assert entry["bytes_written"] == 4


def test_edit_creates_missing_file_and_parents(workspace):
    result = json.loads(operator.edit_project_file(
        "new/dir/file.txt", "hello"))
    assert result["created"] is True
    assert result["backup"] is None
    assert (workspace / "new" / "dir" / "file.txt").read_text() == "hello"


def test_edit_replace_block(workspace):
    target = workspace / "doc.md"
    target.write_text("alpha\nbeta\ngamma\n")

    result = json.loads(operator.edit_project_file(
        "doc.md", "BETA", mode="replace_block", target_block="beta"))

    assert result["occurrences"] == 1
    assert target.read_text() == "alpha\nBETA\ngamma\n"
    assert (workspace / "doc.md.bak").read_text() == "alpha\nbeta\ngamma\n"


def test_edit_replace_block_refuses_ambiguous_and_missing(workspace):
    target = workspace / "dup.txt"
    target.write_text("same\nsame\n")

    with pytest.raises(ValueError, match="occurs 2 times"):
        operator.edit_project_file(
            "dup.txt", "changed", mode="replace_block", target_block="same")
    assert target.read_text() == "same\nsame\n"
    assert not (workspace / "dup.txt.bak").exists()
    assert _audit_entries(workspace)[-1]["ok"] is False

    with pytest.raises(ValueError, match="not found"):
        operator.edit_project_file(
            "dup.txt", "changed", mode="replace_block", target_block="absent")


def test_edit_rejects_bad_mode_and_escape(workspace):
    with pytest.raises(ValueError, match="overwrite"):
        operator.edit_project_file("x.txt", "x", mode="append")
    with pytest.raises(ValueError, match="escapes the project root"):
        operator.edit_project_file("../x.txt", "x")
    with pytest.raises(ValueError, match="directory"):
        operator.edit_project_file(".", "x")


# ── search_workspace ────────────────────────────────────────────────────────


def test_search_workspace_grep_and_listing(workspace):
    source = workspace / "src"
    source.mkdir()
    (source / "a.py").write_text("import FastMCP\n")
    (source / "b.md").write_text("nothing here\n")
    skipped = workspace / "node_modules"
    skipped.mkdir()
    (skipped / "c.py").write_text("import FastMCP\n")

    grep = operator.search_workspace("src", "*.py", "fastmcp")
    assert "src/a.py:1: import FastMCP" in grep
    assert "b.md" not in grep

    listing = operator.search_workspace(".", "*.py")
    assert "src/a.py" in listing
    assert "node_modules/c.py" not in listing

    assert "# 0 match(es)" in operator.search_workspace(
        "src", "*.py", "absent")


# ── run_workspace_command ───────────────────────────────────────────────────


def test_run_workspace_command_captures_output(workspace):
    result = json.loads(operator.run_workspace_command("printf 'hello'"))
    assert result["returncode"] == 0
    assert result["stdout"] == "hello"
    assert result["timed_out"] is False
    assert result["warning"] is None
    assert _audit_entries(workspace)[-1]["tool"] == "run_workspace_command"


def test_run_workspace_command_timeout_is_reported(workspace, monkeypatch):
    import subprocess

    def fake_run(*args, **kwargs):
        raise subprocess.TimeoutExpired(
            "slow", 1, output=b"partial", stderr=b"")

    monkeypatch.setattr(operator.subprocess, "run", fake_run)
    result = json.loads(operator.run_workspace_command("slow", timeout_sec=1))
    assert result["timed_out"] is True
    assert result["stdout"] == "partial"
    assert "timed out" in result["stderr"]


def test_run_workspace_command_warns_on_qdrant_while_studio_runs(
        workspace, monkeypatch):
    monkeypatch.setattr(
        operator, "_probe_tcp",
        lambda host, port, timeout=0.75: {"reachable": True,
                                          "latency_ms": 1.0})
    result = json.loads(operator.run_workspace_command(
        "ls data/users/u/agents/x/rag/qdrant"))
    assert "single-writer" in result["warning"]
    assert "7860" in result["warning"]


# ── inspect_experiment_reports ──────────────────────────────────────────────


def _write_experiment_report(root, relative_path, run_id, mtime):
    path = root / relative_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "schema": "branching_deliberation/v1",
        "run_id": run_id,
        "topic": "Education funding.",
        "generated_at": "2026-11-01T00:00:00Z",
        "agents": {"zoe_agent": {"label": "Zoe"}},
        "config": {"turns_per_agent": 2, "baseline_turns": 4,
                   "branch_steps": 3, "temperature": 0.0},
        "baseline": {"turns": [1, 2, 3, 4]},
        "branches": {"Branch_A": {"turns": [1, 2, 3]}},
        "divergence": {"metric": "cosine_distance",
                       "steps": [{"step": 1}, {"step": 2}],
                       "mean_divergence": 0.25},
        "isolation": {"isolation_verified": True},
    }))
    os.utime(path, (mtime, mtime))
    return path


def test_inspect_experiment_reports_summarizes_and_limits(workspace):
    base = "data/users/u/projects/p/EXPERIMENTS/e"
    _write_experiment_report(workspace, f"{base}/old/report.json",
                             "old", 1_700_000_000)
    newest = _write_experiment_report(
        workspace, f"{base}/new/report.json", "new", 1_700_000_300)
    _write_experiment_report(workspace, f"{base}/mid/report.json",
                             "mid", 1_700_000_100)

    payload = json.loads(operator.inspect_experiment_reports(2))

    assert payload["total_found"] == 3
    assert payload["returned"] == 2
    assert payload["reports"][0]["run_id"] == "new"
    assert payload["reports"][0]["path"] == newest.relative_to(
        workspace).as_posix()
    first = payload["reports"][0]
    assert first["kind"] == "experiment"
    assert first["turns"] == 7
    assert first["divergence"] == {
        "metric": "cosine_distance", "mean_divergence": 0.25, "steps": 2}


def test_inspect_persona_validation_report(workspace):
    path = workspace / "reports" / "persona_validation_report.json"
    path.parent.mkdir()
    path.write_text(json.dumps({
        "config": {"generated_at": "2026-11-20T00:00:00Z",
                   "personas": ["anna_agent"], "judge_model": "qwen"},
        "personas": [{"agent_id": "anna_agent", "eligible": True}],
        "eligible_personas": 1,
        "positive_personas": 1,
        "pooled": {"fidelity": {"mean": 0.7}},
        "pooled_rag_hit_rate": 0.5,
        "warnings": ["one warning"],
    }))

    payload = json.loads(operator.inspect_experiment_reports())

    assert payload["total_found"] == 1
    entry = payload["reports"][0]
    assert entry["kind"] == "persona_validation"
    assert entry["personas"] == ["anna_agent"]
    assert entry["eligible_personas"] == 1
    assert entry["pooled_rag_hit_rate"] == 0.5
    assert entry["judge_model"] == "qwen"


def test_inspect_reports_tolerates_malformed_json(workspace):
    path = workspace / "reports" / "persona_validation_report.json"
    path.parent.mkdir()
    path.write_text("{not json")

    payload = json.loads(operator.inspect_experiment_reports())
    assert "error" in payload["reports"][0]


# ── talos://status/health ───────────────────────────────────────────────────


def test_health_resource_reports_ports_and_hides_secrets(
        workspace, monkeypatch):
    (workspace / ".env").write_text(
        "LLM_PROFILE=qwen\n"
        "LLM_API_KEY=super-secret-value\n"
        "TALOS_RAG_TOP_K=2\n")
    monkeypatch.delenv("LLM_PROFILE", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    # conftest pins these for the offline suite; the .env value must win here.
    monkeypatch.delenv("TALOS_RAG_TOP_K", raising=False)

    def fake_probe(host, port, timeout=0.75):
        return {"reachable": port == 7860, "latency_ms": 1.0}

    monkeypatch.setattr(operator, "_probe_tcp", fake_probe)

    text = operator.health_resource()
    payload = yaml.safe_load(text)

    assert payload["server"]["name"] == "talos-operator"
    assert payload["studio"]["port"] == 7860
    assert payload["studio"]["reachable"] is True
    assert {item["port"] for item in payload["lab_endpoints"]} == {1234, 12345}
    assert all(item["reachable"] is False
               for item in payload["lab_endpoints"])
    assert payload["env"]["exists"] is True
    assert payload["env"]["settings"]["LLM_PROFILE"] == "qwen"
    assert payload["env"]["settings"]["TALOS_RAG_TOP_K"] == "2"
    assert payload["env"]["secrets"]["LLM_API_KEY"] == "set"
    assert "super-secret-value" not in text


# ── talos://persona/{agent_id} ─────────────────────────────────────────────


def _write_persona(root, agent_id="anna_agent", include_vector=True):
    note = (root / "data" / "parliament_corpus" / "personas" / "agents"
            / agent_id / "agent.md")
    note.parent.mkdir(parents=True)
    frontmatter = [
        "---",
        f"agent_id: {agent_id}",
        "display_name: Anna Evthymiou",
        "evidence_tier: full",
        "session_count: 80",
        "speech_turns: 175",
        "tags:",
        "- persona",
    ]
    if include_vector:
        frontmatter.extend([
            "persona_anchor: 'Core lens: test anchor.'",
            "style_vector:",
            "  formality_syntax: 3",
            "  epistemic_grounding: 4",
        ])
    frontmatter.extend([
        "---",
        "",
        "## IDENTITY AND EVIDENCE",
        "",
        "A short dossier for the test persona.",
        "",
        "## STYLE RULES",
        "",
        "Keep it formal.",
        "",
    ])
    note.write_text("\n".join(frontmatter), encoding="utf-8")
    return note


def test_persona_resource_returns_yaml_style_metadata(workspace):
    _write_persona(workspace)

    payload = yaml.safe_load(operator.persona_resource("anna_agent"))

    assert payload["agent_id"] == "anna_agent"
    assert payload["source"].endswith("anna_agent/agent.md")
    assert payload["display_name"] == "Anna Evthymiou"
    assert payload["persona_anchor"] == "Core lens: test anchor."
    assert payload["style_vector"] == {
        "formality_syntax": 3, "epistemic_grounding": 4}
    assert payload["mined"] is True
    assert payload["dossier"]["evidence_tier"] == "full"
    assert payload["dossier"]["session_count"] == 80
    assert payload["dossier"]["sections"] == [
        "IDENTITY AND EVIDENCE", "STYLE RULES"]
    assert "short dossier" in payload["dossier"]["excerpt"]


def test_persona_resource_handles_legacy_note(workspace):
    _write_persona(workspace, agent_id="legacy_agent", include_vector=False)
    payload = yaml.safe_load(operator.persona_resource("legacy_agent"))
    assert payload["mined"] is False
    assert payload["style_vector"] is None


def test_persona_resource_rejects_unknown_and_invalid_ids(workspace):
    missing = yaml.safe_load(operator.persona_resource("nobody"))
    assert missing["error"] == "persona not found"
    assert missing["suggestions"] == []

    invalid = yaml.safe_load(operator.persona_resource("../etc/passwd"))
    assert invalid["error"] == "invalid agent_id"


def test_persona_resource_surfaces_frontmatter_error(workspace):
    note = (workspace / "data" / "parliament_corpus" / "personas" / "agents"
            / "broken_agent" / "agent.md")
    note.parent.mkdir(parents=True)
    note.write_text(
        "---\nagent_id: broken_agent\npersona_anchor: bad: unquoted\n---\n"
        "\n## BODY\n\ntext\n", encoding="utf-8")

    payload = yaml.safe_load(operator.persona_resource("broken_agent"))
    assert "frontmatter_error" in payload
    assert payload["mined"] is False
