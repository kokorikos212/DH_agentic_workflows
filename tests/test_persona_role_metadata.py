"""Operator ``role`` frontmatter survives parser, loader, and resolver."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402,F401 — binds talos_src

from talos_src.core.vault.agents import (  # noqa: E402
    load_agent,
    resolve_agent_note,
)
from talos_src.core.vault.parser import (  # noqa: E402
    ObsidianWorkflowParser,
    TALOS_WF,
)

NOTE = """---
type: agent-workflow-node
agent_id: ops_agent
title: Operator
role: system_operator
---

Operate the platform.
"""


def _write_note(path: Path) -> None:
    path.parent.mkdir(parents=True)
    path.write_text(NOTE, encoding="utf-8")


def test_role_frontmatter_reaches_parser_and_loader(tmp_path):
    _write_note(tmp_path / "ops_agent" / "agent.md")

    graph = ObsidianWorkflowParser(tmp_path).parse_workflow_graph()
    assert str(graph.value(TALOS_WF["ops_agent"], TALOS_WF.role)) == \
        "system_operator"

    agent = load_agent(tmp_path, "ops_agent")
    assert agent is not None
    assert agent.role == "system_operator"


def test_resolve_agent_note_keeps_the_library_role(tmp_path, monkeypatch):
    from src.config import config as dh_config

    monkeypatch.setattr(dh_config, "project_root", tmp_path)
    _write_note(
        tmp_path / "data" / "users" / "alice" / "agents" / "ops_agent"
        / "agent.md")

    resolved = resolve_agent_note("alice", "ops_agent")

    assert resolved.source == "library"
    assert resolved.role == "system_operator"
