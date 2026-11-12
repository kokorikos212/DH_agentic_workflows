"""The turn-passing dialogue experiment.

Every test builds a real Obsidian vault under a temporary project root and
points the production client at a real local HTTP server speaking the
OpenAI chat-completions protocol. Nothing patches the OpenAI SDK or the
runner: requests travel over a socket, the vault is read from disk, and the
canvas is parsed back through the platform's own canvas parser.
"""

from __future__ import annotations

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402 — binds engine roots + loads talos_src
from app import talos_src  # noqa: E402,F401

import src.config  # noqa: E402 — the engine config singleton

USER = "alice"
PROJECT = "thesis"
TOPIC = "Does mass synchronization manufacture consent?"
BASE_URL = "/api"

NOTES = {
    "habermas_agent": ("Jürgen Habermas", "You are the Habermasian communicative rationalist.",
                       "h-model", 0.3),
    "wittgenstein_agent": ("Ludwig Wittgenstein", "You are the Wittgensteinian language-game pragmatist.",
                           "w-model", 0.55),
    "newton_agent": ("Sir Isaac Newton", "You are the Newtonian dynamic mechanist.",
                     "n-model", 0.4),
}


def _note(agent_id: str, title: str, prompt: str, model: str,
          temperature: float) -> str:
    return f"""---
type: agent-workflow-node
agent_id: {agent_id}
pipeline: dialogue_experiment
title: "{title}"
model: {model}
temperature: {temperature}
---

{prompt}
"""


def _canvas(nodes: list[dict]) -> str:
    return json.dumps({"nodes": nodes, "edges": []}, indent=2)


def _file_node(node_id: str, path: str, x: int) -> dict:
    return {"id": node_id, "type": "file", "file": path,
            "x": x, "y": 0, "width": 380, "height": 260}


def _scheme(turns: list[tuple[int, str, str, str | None]],
            scheme_id: str = "test_scheme") -> str:
    lines = [
        "---",
        "type: deliberation-scheme",
        f"scheme_id: {scheme_id}",
        "pipeline: dialogue_experiment",
        'cast_canvas: "[[test_cast]]"',
        "topic_agnostic: true",
        "turns:",
    ]
    for number, agent_id, move, relation in turns:
        lines += [
            f"  - turn: {number}",
            f"    agent_id: {agent_id}",
            f'    move: "{move}"',
            f"    relation: {json.dumps(relation)}",
        ]
    lines += ["---", "", "| Turn | Persona | Move |", "|---|---|---|"]
    return "\n".join(lines) + "\n"


@pytest.fixture
def project_root(tmp_path, monkeypatch):
    from src.config import config as dh_config

    monkeypatch.setattr(dh_config, "project_root", tmp_path)
    monkeypatch.setattr(dh_config, "llm_provider", "deepseek")
    monkeypatch.setattr(dh_config, "llm_api_key", "test-key")
    monkeypatch.setattr(dh_config, "llm_model", "test-model")
    monkeypatch.setenv("LLM_PROVIDER", "deepseek")
    return tmp_path


@pytest.fixture
def vault(project_root):
    root = (project_root / "data" / "users" / USER / "projects" / PROJECT
            / "Verse" / "02.research_vault")
    work = root / "04_Workflows" / "dialogue"
    work.mkdir(parents=True)
    for agent_id, (title, prompt, model, temperature) in NOTES.items():
        (work / f"{agent_id}.md").write_text(
            _note(agent_id, title, prompt, model, temperature), encoding="utf-8")
    (work / "test_cast.canvas").write_text(_canvas([
        _file_node("habermas_agent",
                   "04_Workflows/dialogue/habermas_agent.md", -300),
        _file_node("wittgenstein_agent",
                   "04_Workflows/dialogue/wittgenstein_agent.md", 200),
        _file_node("newton_agent",
                   "04_Workflows/dialogue/newton_agent.md", 700),
    ]), encoding="utf-8")
    (work / "test_scheme.md").write_text(_scheme([
        (1, "habermas_agent", "Initial Stance", None),
        (2, "wittgenstein_agent", "Lateral Reframe", "ibis:reframes"),
        (3, "newton_agent", "Structural Counter", "schema:isBasedOn"),
    ]), encoding="utf-8")
    return root


class _OpenAIServer:
    """A real loopback HTTP server implementing chat completions."""

    def __init__(self, responder):
        self.calls: list[dict] = []
        self.responder = responder
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length) or b"{}")
                owner.calls.append({"path": self.path, **body})
                content = owner.responder(body, len(owner.calls))
                if content is None:
                    self.send_response(500)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(b'{"error": {"message": "boom"}}')
                    return
                payload = {
                    "id": f"chatcmpl-{len(owner.calls)}",
                    "object": "chat.completion",
                    "created": 0,
                    "model": body.get("model", "test-model"),
                    "choices": [{
                        "index": 0,
                        "message": {"role": "assistant", "content": content},
                        "finish_reason": "stop",
                    }],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1,
                              "total_tokens": 2},
                }
                data = json.dumps(payload).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.httpd.serve_forever,
                                       daemon=True)
        self.thread.start()
        self.base_url = f"http://127.0.0.1:{self.httpd.server_port}/v1"

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture
def model_server(monkeypatch):
    from src.config import config as dh_config

    server = _OpenAIServer(lambda body, call: f"REPLY {call}. It follows.")
    monkeypatch.setattr(dh_config, "llm_base_url", server.base_url)
    yield server
    server.close()


def test_each_turn_receives_the_previous_turn_output(project_root, vault,
                                                     model_server):
    from talos_src.core.agent.dialogue_experiment import (
        build_plan,
        run_dialogue_experiment,
    )

    plan = build_plan(USER, PROJECT, "test_scheme", TOPIC, "run1")
    result = run_dialogue_experiment(plan)

    assert result["ok"] is True
    assert len(model_server.calls) == 3

    first, second, third = model_server.calls
    assert first["messages"][0]["role"] == "system"
    assert "Habermasian" in first["messages"][0]["content"]
    assert TOPIC in first["messages"][-1]["content"]

    assert "Wittgensteinian" in second["messages"][0]["content"]
    assert "REPLY 1" in second["messages"][-1]["content"]

    assert "Newtonian" in third["messages"][0]["content"]
    assert "REPLY 2" in third["messages"][-1]["content"]

    assert [call["model"] for call in model_server.calls] == [
        "h-model", "w-model", "n-model"]
    assert [call["temperature"] for call in model_server.calls] == [
        0.3, 0.55, 0.4]


def test_a_binding_note_still_sends_the_canonical_prompt(
        project_root, vault, model_server):
    from talos_src.core.agent.dialogue_experiment import (
        build_plan,
        run_dialogue_experiment,
    )
    from talos_src.core.agent.identity import agent_library_dir

    canonical = agent_library_dir(USER) / "habermas_agent" / "agent.md"
    canonical.parent.mkdir(parents=True)
    canonical.write_text(
        _note("habermas_agent", "Jürgen Habermas",
              "CANONICAL HABERMAS PROMPT.", "h-model", 0.3),
        encoding="utf-8")
    (vault / "04_Workflows" / "dialogue" / "habermas_agent.md").write_text(
        _note("habermas_agent", "Jürgen Habermas",
              "Canonical record: agents/habermas_agent/agent.md",
              "h-model", 0.3),
        encoding="utf-8")

    plan = build_plan(USER, PROJECT, "test_scheme", TOPIC, "run1")
    result = run_dialogue_experiment(plan)

    assert result["ok"] is True
    assert model_server.calls[0]["messages"][0]["content"].startswith(
        "CANONICAL HABERMAS PROMPT.")


def test_the_run_is_recorded_on_a_canvas_and_a_transcript(
        project_root, vault, model_server):
    from talos_src.core.agent.dialogue_experiment import (
        build_plan,
        run_dialogue_experiment,
    )
    from talos_src.core.vault.canvas_parser import ObsidianCanvasParser

    plan = build_plan(USER, PROJECT, "test_scheme", TOPIC, "run1")
    result = run_dialogue_experiment(plan)

    assert result["canvas"] == str(plan.canvas_path)
    assert result["transcript"] == str(plan.transcript_path)
    assert plan.canvas_path.is_file()
    assert plan.transcript_path.is_file()

    parsed = ObsidianCanvasParser(plan.canvas_path, vault).parse_canvas()
    turns = {node["id"]: node["text"] for node in parsed["nodes"]
             if node["type"] == "text"}
    assert sorted(turns) == ["turn_001", "turn_002", "turn_003"]

    first = turns["turn_001"]
    assert first.startswith("### [Turn 001] Jürgen Habermas")
    assert "**Speaker:** Jürgen Habermas" in first
    assert "**Target Concept:** Initial Stance" in first
    assert "**Primary Ontology:** `ibis:Position`" in first
    assert "**Responds To:** N/A (Initial Stance)" in first
    assert "**Triggered By:** N/A" in first
    assert "REPLY 1. It follows." in first

    second = turns["turn_002"]
    assert second.startswith("### [Turn 002] Ludwig Wittgenstein")
    assert "**Target Concept:** Lateral Reframe" in second
    assert "**Primary Ontology:** `ibis:reframes`" in second
    assert "**Responds To:** Jürgen Habermas (Turn 001)" in second
    assert "**Triggered By ID:** `turn_001`" in second
    assert "REPLY 2. It follows." in second

    third = turns["turn_003"]
    assert "**Primary Ontology:** `schema:isBasedOn`" in third
    assert "**Responds To:** Ludwig Wittgenstein (Turn 002)" in third
    assert "**Triggered By ID:** `turn_002`" in third
    assert "REPLY 3. It follows." in third

    edges = {edge["id"]: edge for edge in parsed["edges"]}
    assert sorted(edges) == ["edge_001_002", "edge_002_003"]
    assert edges["edge_001_002"]["fromNode"] == "turn_001"
    assert edges["edge_001_002"]["toNode"] == "turn_002"
    assert edges["edge_001_002"]["label"] == "ibis:reframes"
    assert edges["edge_002_003"]["fromNode"] == "turn_002"
    assert edges["edge_002_003"]["toNode"] == "turn_003"
    assert edges["edge_002_003"]["label"] == "schema:isBasedOn"

    transcript = plan.transcript_path.read_text(encoding="utf-8")
    assert TOPIC in transcript
    for reply in ("REPLY 1", "REPLY 2", "REPLY 3"):
        assert reply in transcript
    assert "Turn 001" in transcript and "`turn_001`" in transcript


def test_a_stop_between_turns_keeps_the_turns_already_taken(
        project_root, vault, model_server):
    from talos_src.core.ingestion.jobs import JobState
    from talos_src.core.agent.dialogue_experiment import (
        build_plan,
        run_dialogue_experiment,
    )
    from talos_src.core.vault.canvas_parser import ObsidianCanvasParser

    plan = build_plan(USER, PROJECT, "test_scheme", TOPIC, "run1")
    state = JobState("job-1", "dialogue_experiment", USER, PROJECT)

    def responder(body, call):
        state.request_stop()
        return f"REPLY {call}. It follows."

    model_server.responder = responder
    result = run_dialogue_experiment(plan, state=state)

    assert result["ok"] is False
    assert result["cancelled"] is True
    assert result["turns"] == 1
    assert len(model_server.calls) == 1
    assert state.status == "cancelled"
    assert any("Stopped before turn 2" in line for line in state.logs)

    assert result["canvas"] == str(plan.canvas_path)
    assert result["transcript"] == str(plan.transcript_path)
    parsed = ObsidianCanvasParser(plan.canvas_path, vault).parse_canvas()
    text_nodes = [node for node in parsed["nodes"] if node["type"] == "text"]
    assert [node["id"] for node in text_nodes] == ["turn_001"]
    assert parsed["edges"] == []

    transcript = plan.transcript_path.read_text(encoding="utf-8")
    assert "REPLY 1" in transcript
    assert "REPLY 2" not in transcript


def test_a_scheme_agent_outside_the_cast_is_rejected_before_any_model_call(
        project_root, vault, model_server):
    from talos_src.core.agent.dialogue_experiment import (
        DialogueExperimentError,
        build_plan,
    )

    work = vault / "04_Workflows" / "dialogue"
    (work / "broken_scheme.md").write_text(_scheme([
        (1, "habermas_agent", "Initial Stance", None),
        (2, "nietzsche_agent", "Revaluation", "ibis:reframes"),
    ], scheme_id="broken_scheme"), encoding="utf-8")

    with pytest.raises(DialogueExperimentError, match="nietzsche_agent"):
        build_plan(USER, PROJECT, "broken_scheme", TOPIC, "run1")
    assert model_server.calls == []


def test_a_model_failure_names_the_turn_and_keeps_completed_turns(
        project_root, vault, model_server):
    from talos_src.core.agent.dialogue_experiment import (
        DialogueExperimentError,
        build_plan,
        run_dialogue_experiment,
    )
    from talos_src.core.vault.canvas_parser import ObsidianCanvasParser

    plan = build_plan(USER, PROJECT, "test_scheme", TOPIC, "run1")
    model_server.responder = lambda body, call: (
        None if call >= 2 else f"REPLY {call}. It follows.")

    with pytest.raises(DialogueExperimentError, match="Turn 2"):
        run_dialogue_experiment(plan)

    # The turn-1 call plus the SDK's own retries of the failing turn.
    assert len(model_server.calls) >= 2
    assert all("Wittgensteinian" in call["messages"][0]["content"]
               for call in model_server.calls[1:])
    assert plan.canvas_path.is_file()
    parsed = ObsidianCanvasParser(plan.canvas_path, vault).parse_canvas()
    text_nodes = [node for node in parsed["nodes"] if node["type"] == "text"]
    assert [node["id"] for node in text_nodes] == ["turn_001"]
    transcript = plan.transcript_path.read_text(encoding="utf-8")
    assert "REPLY 1" in transcript
    assert "REPLY 3" not in transcript


def test_the_registry_exposes_the_experiment_as_a_background_job(
        project_root, vault, model_server):
    import time as clock

    from fastapi.testclient import TestClient

    from app import app as fastapi_app
    from talos_src.core.agent.registry import TOOL_REGISTRY
    from talos_src.core.ingestion.jobs import TERMINAL
    from talos_src.core.vault.canvas_parser import ObsidianCanvasParser

    assert "run_dialogue_experiment" in TOOL_REGISTRY.names()
    raw = TOOL_REGISTRY.dispatch(
        "run_dialogue_experiment", USER, PROJECT,
        {"scheme": "test_scheme", "topic": TOPIC, "run_name": "run1"})
    payload = json.loads(raw)
    assert payload["ok"] is True
    assert payload["turns"] == 3
    assert payload["canvas"].endswith("/runs/run1.canvas")
    assert payload["transcript"].endswith("/runs/run1.md")

    client = TestClient(fastapi_app)
    deadline = clock.time() + 10
    job = None
    while clock.time() < deadline:
        body = client.get(f"/api/jobs/{payload['job_id']}").json()
        assert body["ok"] is True
        job = body["job"]
        if job["status"] in TERMINAL:
            break
        clock.sleep(0.02)
    assert job is not None, "job never reported a terminal state"
    assert job["status"] == "completed"
    assert job["progress"] == 100.0

    parsed = ObsidianCanvasParser(Path(payload["canvas"]),
                                  vault).parse_canvas()
    assert len([n for n in parsed["nodes"] if n["type"] == "text"]) == 3
    assert len(parsed["edges"]) == 2


def test_the_tool_reports_a_bad_scheme_without_spawning_a_job(
        project_root, vault, model_server):
    from talos_src.core.agent.registry import TOOL_REGISTRY
    from talos_src.core.ingestion.jobs import JOB_MANAGER

    before = {job["id"] for job in JOB_MANAGER.list_jobs(USER, PROJECT)}
    payload = json.loads(TOOL_REGISTRY.dispatch(
        "run_dialogue_experiment", USER, PROJECT,
        {"scheme": "no_such_scheme", "topic": TOPIC, "run_name": "run1"}))

    assert payload["ok"] is False
    assert "no_such_scheme" in payload["error"]
    assert {job["id"] for job in
            JOB_MANAGER.list_jobs(USER, PROJECT)} == before
    assert model_server.calls == []
