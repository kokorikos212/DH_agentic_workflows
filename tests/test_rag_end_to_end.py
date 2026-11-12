"""Phase A acceptance: file → store → gate → prompt → persona endpoint.

The assertions are about content a user would recognise: Eleanor's
per-pupil-funding stance must reach the model because it is *hers* and it
matches the argument, and Test Agent B's request must never carry it. The
CLI is also driven as a real process against a real project root on disk.
"""

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app import app  # noqa: E402

import src.auth_keys  # noqa: E402,F401 — the patched lookup target
import src.config  # noqa: E402,F401 — the patched project root

from talos_src.core.rag.ingest import ingest_file  # noqa: E402
from talos_src.core.rag.vector_store import reset_stores  # noqa: E402

CLIENT = TestClient(app)
URL = "/api/discourse/canvas-agent-chat"
DATA = Path(__file__).parent / "data" / "dummy_persona_stances.json"

VANCE_PROMPT = "You are Dr. Eleanor Vance. Defend public schooling."
AGENT_B_PROMPT = "You are Test Agent B. Demand a revenue line."


def _note(agent_id, title, prompt):
    return (f"---\ntype: agent-workflow-node\nagent_id: {agent_id}\n"
            f"pipeline: parliamentary_deliberation\ntitle: {title}\n"
            "model: test-model\ntemperature: 0.3\n---\n\n"
            f"{prompt}\n")


@pytest.fixture
def project_root(tmp_path, monkeypatch):
    from src.config import config as dh_config

    monkeypatch.setattr(dh_config, "project_root", tmp_path)
    yield tmp_path
    reset_stores()


@pytest.fixture
def vault(project_root):
    path = (project_root / "data" / "users" / "alice" / "projects" / "thesis"
            / "Verse" / "02.research_vault")
    path.mkdir(parents=True)
    (path / "vance.md").write_text(
        _note("dr_eleanor_vance", "Eleanor Vance", VANCE_PROMPT),
        encoding="utf-8")
    (path / "agentb.md").write_text(
        _note("test_agent_b", "Test Agent B", AGENT_B_PROMPT),
        encoding="utf-8")
    return path


class _ScriptedStream:
    def __init__(self, deltas):
        self.chunks = [
            SimpleNamespace(choices=[SimpleNamespace(delta=delta)])
            for delta in deltas
        ]

    def __iter__(self):
        return iter(self.chunks)

    def close(self):
        pass


def _delta(text):
    return SimpleNamespace(content=text, tool_calls=None)


class FakeOpenAI:
    def __init__(self, script):
        self.script = list(script)
        self.requests = []
        outer = self

        class _Completions:
            def create(self, **kwargs):
                outer.requests.append(kwargs)
                return outer.script.pop(0)

        self.chat = SimpleNamespace(completions=_Completions())


@pytest.fixture
def fake_llm(monkeypatch):
    def _install(script):
        fake = FakeOpenAI(script)
        monkeypatch.setattr("openai.OpenAI",
                            lambda api_key, base_url: fake)
        monkeypatch.setattr("src.auth_keys.resolve_api_key",
                            lambda *args, **kwargs: "test-key")
        monkeypatch.setattr("src.auth_keys.resolve_llm_provider",
                            lambda *args, **kwargs: "deepseek")
        return fake
    return _install


def _post(user_message, agent_id):
    response = CLIENT.post(URL, json={
        "user_id": "alice", "project_id": "thesis",
        "agent_id": agent_id, "user_message": user_message, "history": [],
    })
    assert response.status_code == 200
    return [json.loads(line) for line in response.text.splitlines()
            if line.strip()]


def test_dummy_ingestion_reaches_the_persona_prompt_end_to_end(
        vault, project_root, fake_llm, monkeypatch):
    ingest_file(user_id="alice", path=DATA)
    monkeypatch.setenv("TALOS_RAG_TOP_K", "2")
    fake = fake_llm([_ScriptedStream([
        _delta("The budget restores per-pupil funding.")])])

    lines = _post("The education budget is reckless — defend your vote.",
                  agent_id="dr_eleanor_vance")

    system = fake.requests[0]["messages"][0]["content"]
    assert "restores per-pupil funding to 2019 levels" in system
    assert "[SYSTEM CONTEXT - RETRIEVED PERSONA BELIEFS]:" in system
    rag = lines[-1]["rag"]
    assert rag["used"] is True
    assert len(rag["chunks"]) == 2
    # Similarity put the education stances first for an education question.
    assert rag["chunks"][0]["chunk_id"].startswith("vance-edu")


def test_the_same_request_as_another_persona_never_sees_her_memory(
        vault, project_root, fake_llm):
    ingest_file(user_id="alice", path=DATA)
    fake = fake_llm([_ScriptedStream([_delta("I will abstain.")])])

    lines = _post(
        "Public funding must follow the evidence: the pilot districts that "
        "received the grant saw truancy fall by nine points.",
        agent_id="test_agent_b")

    system = fake.requests[0]["messages"][0]["content"]
    assert "restores per-pupil funding" not in system
    assert all(chunk["chunk_id"].startswith("agentb-")
               for chunk in lines[-1]["rag"]["chunks"])


def test_the_cli_help_bootstraps_without_importing_the_server():
    result = subprocess.run(
        [sys.executable, "scripts/rag_ingest.py", "--help"],
        cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=60)

    assert result.returncode == 0, result.stderr
    assert "--user" in result.stdout
    assert "--file" in result.stdout


def test_the_cli_ingests_into_a_real_project_root_on_disk(tmp_path):
    env = {**os.environ, "TALOS_PROJECT_ROOT": str(tmp_path)}
    result = subprocess.run(
        [sys.executable, "scripts/rag_ingest.py",
         "--user", "alice", "--project", "thesis", "--file", str(DATA)],
        cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=240,
        env=env)

    assert result.returncode == 0, result.stderr
    assert "Traceback" not in result.stderr
    assert "Exception ignored" not in result.stderr
    payload = json.loads(result.stdout)
    assert payload["ok"] is True
    assert payload["chunks"] == 8
    assert "ignored" in payload["warning"]
    for agent_id in ("dr_eleanor_vance", "test_agent_b"):
        store_dir = (tmp_path / "data" / "users" / "alice" / "agents"
                     / agent_id / "rag" / "qdrant")
        assert store_dir.is_dir()
        assert any(store_dir.iterdir()), "the embedded store wrote nothing"
