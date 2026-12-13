"""Branching over a real socket, real Qdrant, and the real embedder.

Only the provider is a loopback stand-in, and it is a real HTTP server the
SDK talks to — the requests asserted here are the ones a provider received.
"""

import sys
from pathlib import Path

import openai
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402,F401 — binds talos_src

from src.config import config as dh_config  # noqa: E402
from talos_src.core.experiment.branching import (  # noqa: E402
    SYSTEM_1,
    SYSTEM_2,
    Completion,
    run_experiment,
)
from talos_src.core.experiment.config import ExperimentConfig  # noqa: E402
from talos_src.core.experiment.vault import vault_root  # noqa: E402
from talos_src.core.rag.embeddings import get_embedding_model  # noqa: E402
from talos_src.core.rag.schemas import MemoryChunk  # noqa: E402
from talos_src.core.rag.service import consult  # noqa: E402
from talos_src.core.rag.settings import RagSettings  # noqa: E402
from talos_src.core.rag.vector_store import (  # noqa: E402
    agent_store_path,
    get_store,
    reset_stores,
)
from talos_src.core.vault.agents import load_agents  # noqa: E402
from tests.deliberation_stub import LoopbackServer  # noqa: E402

EVENT_A = "EVENT-A: Sudden 15% reduction in the national education budget."
EVENT_B = "EVENT-B: Unforeseen 50M European grant allocated to education."


def _note(agent_id: str, prompt: str) -> str:
    return (f"---\ntype: agent-workflow-node\nagent_id: {agent_id}\n"
            "pipeline: dialogue_experiment\ntitle: "
            f"{agent_id.title()}\nmodel: test-model\ntemperature: 0.3\n---\n\n"
            f"{prompt}\n")


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(dh_config, "project_root", tmp_path)
    monkeypatch.setattr(dh_config, "llm_provider", "deepseek")
    monkeypatch.setattr(dh_config, "llm_model", "deepseek-chat")

    vault = (tmp_path / "data" / "users" / "alice" / "projects" / "thesis"
             / "Verse" / "02.research_vault")
    vault.mkdir(parents=True)
    (vault / "alpha.md").write_text(
        _note("alpha", "You are Alpha, a fiscal hawk."), encoding="utf-8")
    (vault / "beta.md").write_text(
        _note("beta", "You are Beta, an education advocate."),
        encoding="utf-8")

    get_store(agent_store_path("alice", "alpha")).replace_agent(
        "alpha", [MemoryChunk(
            chunk_id="alpha-edu-01", agent_id="alpha",
            topic="Education funding", stance="for",
            text="Education funding must restore per-pupil support to 2019 "
                 "levels.",
            metadata={"political_party": "test", "sitting_date": "2026-03-12"})])

    with LoopbackServer() as stub:
        monkeypatch.setattr(dh_config, "llm_api_key", "loopback-key")
        monkeypatch.setattr(dh_config, "llm_base_url", stub.base_url)
        yield stub
    reset_stores()


def _complete_for(stub):
    client = openai.OpenAI(api_key="loopback-key", base_url=stub.base_url)

    def factory(agent):
        def complete(system_prompt, prompt, temperature):
            response = client.chat.completions.create(
                model=agent.model,
                messages=[{"role": "system", "content": system_prompt},
                          {"role": "user", "content": prompt}],
                temperature=temperature, stream=False)
            usage = getattr(response, "usage", None)
            return Completion(
                text=response.choices[0].message.content or "",
                prompt_tokens=getattr(usage, "prompt_tokens", None),
                completion_tokens=getattr(usage, "completion_tokens", None))
        return complete
    return factory


def test_a_branching_run_completes_over_real_http(env):
    stub = env
    agents = {agent.agent_id: agent
              for agent in load_agents(vault_root("alice", "thesis"))}
    model = get_embedding_model(RagSettings().embedding_model)

    report = run_experiment(
        user_id="alice", project_id="thesis",
        topic="Education funding",
        agents=[agents["alpha"], agents["beta"]],
        event_a=EVENT_A, event_b=EVENT_B,
        turns_per_agent=1, branch_steps=1,
        temperature=0.0, settings=RagSettings(),
        complete_for=_complete_for(stub),
        consult_memory=consult,
        embed=lambda text: model.get_text_embedding(text))

    turn_prompts = [
        payload["messages"][-1]["content"]
        for payload in stub.state.requests
        if "[TOPIC]" in payload["messages"][-1]["content"]]
    assert len(turn_prompts) == 4

    branch_a = [prompt for prompt in turn_prompts if EVENT_A in prompt]
    branch_b = [prompt for prompt in turn_prompts if EVENT_B in prompt]
    assert len(branch_a) == 1 and len(branch_b) == 1
    assert EVENT_B not in branch_a[0]
    assert EVENT_A not in branch_b[0]

    alpha_systems = [
        payload["messages"][0]["content"]
        for payload in stub.state.requests
        if "education funding must restore" in
        payload["messages"][0]["content"].lower()]
    assert alpha_systems
    assert all("[SYSTEM CONTEXT - RETRIEVED PERSONA BELIEFS]:" in system
               for system in alpha_systems)

    baseline = report["baseline"]["turns"]
    assert baseline[0]["mode_used"] == SYSTEM_2
    assert baseline[0]["rag_chunks_retrieved"] == ["alpha-edu-01"]
    # Slow System 2 is enforced even when beta's gate finds no memory.
    assert baseline[1]["mode_used"] == SYSTEM_2
    assert baseline[1]["rag_reason"] == "no-memory"
    assert report["isolation"]["isolation_verified"] is True
    assert report["divergence"]["steps"]


def test_the_token_capital_gate_can_refuse_retrieval(env):
    stub = env
    agents = {agent.agent_id: agent
              for agent in load_agents(vault_root("alice", "thesis"))}
    model = get_embedding_model(RagSettings().embedding_model)

    report = run_experiment(
        user_id="alice", project_id="thesis",
        topic="Education funding",
        agents=[agents["alpha"], agents["beta"]],
        event_a=EVENT_A, event_b=EVENT_B,
        turns_per_agent=1, branch_steps=1,
        temperature=0.0, settings=RagSettings(min_token_capital=6000),
        complete_for=_complete_for(stub),
        consult_memory=consult,
        embed=lambda text: model.get_text_embedding(text),
        # The slow-System-2 floor would make the gate pass; the fatigue
        # ablation is the supported way to test a low-capital refusal.
        experiment_config=ExperimentConfig.for_run(
            allow_system1_fatigue=True))

    first = report["baseline"]["turns"][0]
    assert first["mode_used"] == SYSTEM_1
    assert first["rag_reason"] == "low-token-capital"
    assert first["rag_chunks_retrieved"] == []


def test_the_branching_cli_help_bootstraps():
    import subprocess

    result = subprocess.run(
        [sys.executable, "scripts/branching_experiment.py", "--help"],
        cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=60)

    assert result.returncode == 0, result.stderr
    assert "--agent-a" in result.stdout
    assert "--branch-steps" in result.stdout


def test_the_cli_reads_canonical_prompts_after_a_binding_rewrite(
        tmp_path, monkeypatch):
    """Regression: the CLI used to load the vault projection without the
    user, so a binding note's pointer body became the system prompt."""
    import os
    import subprocess

    from talos_src.core.agent.identity import agent_library_dir
    from talos_src.core.vault.agents import ensure_binding_note

    monkeypatch.setattr(dh_config, "project_root", tmp_path)
    vault = (tmp_path / "data" / "users" / "alice" / "projects" / "thesis"
             / "Verse" / "02.research_vault")
    vault.mkdir(parents=True)
    library = agent_library_dir("alice")
    for agent_id, prompt in (("alpha", "CANONICAL ALPHA PROMPT."),
                             ("beta", "CANONICAL BETA PROMPT.")):
        canonical = library / agent_id / "agent.md"
        canonical.parent.mkdir(parents=True)
        canonical.write_text(_note(agent_id, prompt), encoding="utf-8")
        ensure_binding_note("alice", "thesis", agent_id)

    with LoopbackServer() as stub:
        env = {
            **os.environ,
            "TALOS_PROJECT_ROOT": str(tmp_path),
            "LLM_PROVIDER": "deepseek",
            "LLM_API_KEY": "loopback-key",
            "LLM_BASE_URL": stub.base_url,
            "LLM_MODEL": "test-model",
        }
        output = tmp_path / "report.json"
        result = subprocess.run(
            [sys.executable, "scripts/branching_experiment.py",
             "--user", "alice", "--project", "thesis",
             "--agent-a", "alpha", "--agent-b", "beta",
             "--turns-per-agent", "1", "--branch-steps", "1",
             "--output", str(output)],
            cwd=PROJECT_ROOT, capture_output=True, text=True, env=env,
            timeout=300)

    assert result.returncode == 0, result.stderr
    assert output.is_file()
    systems = [payload["messages"][0]["content"]
               for payload in stub.state.requests]
    assert systems
    assert any("CANONICAL ALPHA PROMPT." in system for system in systems)
    assert any("CANONICAL BETA PROMPT." in system for system in systems)
    assert not any("Canonical record:" in system for system in systems)


def test_the_cli_writes_a_dedicated_log_beside_the_report(tmp_path, monkeypatch):
    """Every branching run gets its own log.md, in the runner's language.

    Real CLI, real loopback provider, real embedder; no store is seeded, so
    the log must carry truthful ``no-memory`` callouts rather than fail.
    """
    import json
    import os
    import subprocess

    monkeypatch.setattr(dh_config, "project_root", tmp_path)
    vault = (tmp_path / "data" / "users" / "alice" / "projects" / "thesis"
             / "Verse" / "02.research_vault")
    vault.mkdir(parents=True)
    (vault / "alpha.md").write_text(
        _note("alpha", "You are Alpha, a fiscal hawk."), encoding="utf-8")
    (vault / "beta.md").write_text(
        _note("beta", "You are Beta, an education advocate."),
        encoding="utf-8")

    with LoopbackServer() as stub:
        env = {
            **os.environ,
            "TALOS_PROJECT_ROOT": str(tmp_path),
            "LLM_PROVIDER": "deepseek",
            "LLM_API_KEY": "loopback-key",
            "LLM_BASE_URL": stub.base_url,
            "LLM_MODEL": "test-model",
        }
        output = tmp_path / "run" / "report.json"
        result = subprocess.run(
            [sys.executable, "scripts/branching_experiment.py",
             "--user", "alice", "--project", "thesis",
             "--agent-a", "alpha", "--agent-b", "beta",
             "--turns-per-agent", "1", "--branch-steps", "1",
             "--event-a", EVENT_A, "--event-b", EVENT_B,
             "--run-id", "clilog", "--output", str(output)],
            cwd=PROJECT_ROOT, capture_output=True, text=True, env=env,
            timeout=300)

    assert result.returncode == 0, result.stderr
    summary = json.loads(result.stdout)
    assert summary["ok"] is True
    log_file = tmp_path / "run" / "log.md"
    assert summary["log"] == str(log_file)
    log = log_file.read_text(encoding="utf-8")
    assert "# Branching deliberation log" in log
    assert "## Baseline" in log
    assert "## Branch a" in log and "## Branch b" in log
    assert "**Event:** " + EVENT_A in log
    assert "**Event:** " + EVENT_B in log
    assert log.count("> [!note] Memory ·") == 4
    assert "no-memory" in log
    assert "Isolation verified: yes" in log
