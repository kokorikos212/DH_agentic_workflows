"""Real deliberation runs with a real archive behind the memory gate.

Every provider call crosses the loopback HTTP server and every retrieval
reads a real embedded Qdrant store. The assertions inspect the requests the
server actually received and the run.json the engine actually wrote.
"""

import hashlib
import json
import sys
from pathlib import Path

import openai
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402,F401 — binds talos_src

from talos_src.core.deliberation.engine import run_deliberation  # noqa: E402
from talos_src.core.deliberation.types import DeliberationOptions  # noqa: E402
from talos_src.core.rag.schemas import MemoryChunk  # noqa: E402
from talos_src.core.rag.vector_store import (  # noqa: E402
    agent_store_path, get_store, reset_stores,
)
from tests.deliberation_stub import LoopbackServer  # noqa: E402
from tests.test_deliberation_engine import (  # noqa: E402
    SCHEME_REL, _configure_engine, _seed_vault,
)


@pytest.fixture(autouse=True)
def _env(tmp_path, monkeypatch):
    monkeypatch.setenv("TALOS_RAG_ENABLED", "true")
    monkeypatch.setenv("TALOS_RAG_MIN_SCORE", "0.0")
    monkeypatch.setenv("TALOS_RAG_MIN_TOKEN_CAPITAL", "0")
    _configure_engine(tmp_path, monkeypatch)
    yield
    reset_stores()


def _seed_memory(agent_id: str) -> None:
    get_store(agent_store_path("alice", agent_id)).replace_agent(
        agent_id, [MemoryChunk(
            chunk_id=f"{agent_id}-001", agent_id=agent_id,
            topic="Legitimacy", stance="support",
            text="My archived position: legitimacy requires communicative power.",
            metadata={"political_party": "SPD",
                      "sitting_date": "2024-01-01"})])


def _run(tmp_path, *, turns: int, memory_enabled: bool):
    _seed_vault(tmp_path, turns=turns)
    with LoopbackServer() as stub:
        client = openai.OpenAI(api_key="loopback", base_url=stub.base_url)
        events = list(run_deliberation(
            user_id="alice", project_id="thesis", topic="Legitimacy?",
            scheme=SCHEME_REL, max_chars=100, client=client,
            options=DeliberationOptions(memory_enabled=memory_enabled)))
    run_dir = (tmp_path / "data" / "users" / "alice" / "projects" / "thesis"
               / "Verse" / "02.research_vault" / events[0]["run_dir"])
    return events, stub.state.requests, json.loads(
        (run_dir / "run.json").read_text())


def test_active_turn_is_grounded_and_system_prompt_stays_static(tmp_path):
    _seed_memory("Habermas")
    events, requests, manifest = _run(
        tmp_path, turns=1, memory_enabled=True)

    assert events[-1]["ok"] is True
    active = [request for request in requests
              if "MODE: ACTIVE SPEAKER" in request["messages"][-1]["content"]]
    assert len(active) == 1
    system_prompt = active[0]["messages"][0]["content"]
    user_prompt = active[0]["messages"][-1]["content"]

    assert "[MEMORY STATUS]:" not in system_prompt
    assert "[MEMORY STATUS]:" in user_prompt
    assert "[Habermas-001]" in user_prompt
    assert "communicative power" in user_prompt

    memory = manifest["memory"]
    assert memory["enabled"] is True
    assert [item["role"] for item in memory["retrievals"]] == ["active"]
    assert memory["retrievals"][0]["retrieved_chunk_ids"] == ["Habermas-001"]
    assert memory["retrievals"][0]["reason"] == "retrieved"

    row = manifest["roster"]["agents"][0]
    assert row["prompt_sha256"] == hashlib.sha256(
        system_prompt.encode("utf-8")).hexdigest()


def test_observers_also_consult_their_own_archive(tmp_path):
    _seed_memory("Habermas")
    _seed_memory("Wittgenstein")
    _events, requests, manifest = _run(
        tmp_path, turns=2, memory_enabled=True)

    observer_requests = [request for request in requests
                         if "MODE: OBSERVER" in request["messages"][-1]["content"]]
    assert observer_requests
    for request in observer_requests:
        assert "[MEMORY STATUS]:" in request["messages"][-1]["content"]
        assert "[MEMORY STATUS]:" not in request["messages"][0]["content"]

    roles = sorted(
        (item["turn"], item["role"], item["agent_id"])
        for item in manifest["memory"]["retrievals"])
    assert (1, "active", "Habermas") in roles
    assert (1, "observer", "Wittgenstein") in roles


def test_memory_disabled_is_a_clean_ablation(tmp_path, monkeypatch):
    def _must_not_load(name):
        raise AssertionError("the embedding model must not load")

    monkeypatch.setattr(
        "talos_src.core.rag.vector_store.get_embedding_model", _must_not_load)
    _events, requests, manifest = _run(
        tmp_path, turns=2, memory_enabled=False)

    for request in requests:
        assert "[MEMORY STATUS]:" not in request["messages"][-1]["content"]
        assert "[SYSTEM CONTEXT" not in request["messages"][-1]["content"]

    assert manifest["memory"]["enabled"] is False
    assert manifest["memory"]["retrievals"]
    assert all(item["reason"] == "disabled"
               for item in manifest["memory"]["retrievals"])
    assert all(item["retrieved_chunk_ids"] == []
               for item in manifest["memory"]["retrievals"])
    assert not agent_store_path("alice", "Habermas").exists()


def test_a_broken_archive_is_reported_but_does_not_stop_the_run(tmp_path):
    path = agent_store_path("alice", "Habermas")
    path.parent.mkdir(parents=True)
    path.write_text("not a directory", encoding="utf-8")

    events, requests, manifest = _run(
        tmp_path, turns=1, memory_enabled=True)

    assert events[-1]["ok"] is True
    active = next(request for request in requests
                  if "MODE: ACTIVE SPEAKER" in request["messages"][-1]["content"])
    assert "could not be checked" in active["messages"][-1]["content"]
    assert manifest["memory"]["retrievals"][0]["reason"] == "error"


def test_exhausted_token_capital_degrades_without_failing(
        tmp_path, monkeypatch):
    monkeypatch.setenv("TALOS_RAG_TOKEN_CAPITAL", "1")
    monkeypatch.setenv("TALOS_RAG_MIN_TOKEN_CAPITAL", "1")
    _seed_memory("Habermas")
    _seed_memory("Wittgenstein")

    events, requests, manifest = _run(
        tmp_path, turns=2, memory_enabled=True)

    assert events[-1]["ok"] is True
    assert manifest["memory"]["retrievals"]
    assert all(item["reason"] == "low-token-capital"
               for item in manifest["memory"]["retrievals"])
    active = [request for request in requests
              if "MODE: ACTIVE SPEAKER" in request["messages"][-1]["content"]]
    assert active
    assert "no room to retrieve from your archive" in \
        active[0]["messages"][-1]["content"]
    assert "[SYSTEM CONTEXT" not in active[0]["messages"][-1]["content"]


def test_generation_params_are_sent_and_recorded(tmp_path):
    _seed_vault(tmp_path, turns=1)
    note = (tmp_path / "data" / "users" / "alice" / "projects" / "thesis"
            / "Verse" / "02.research_vault" / "04_Workflows"
            / "parliamentary_deliberation" / "Habermas.md")
    note.write_text(
        note.read_text(encoding="utf-8").replace(
            "temperature: \"0.7\"",
            "temperature: \"0.7\"\nseed: 99\ntop_p: 0.8\nmax_tokens: 120"),
        encoding="utf-8")
    # Rewrite via the scheme note the engine actually loads; the duplicate
    # note warning means the lexicographically first path wins.
    with LoopbackServer() as stub:
        client = openai.OpenAI(api_key="loopback", base_url=stub.base_url)
        events = list(run_deliberation(
            user_id="alice", project_id="thesis", topic="Legitimacy?",
            scheme=SCHEME_REL, max_chars=100, client=client,
            options=DeliberationOptions(memory_enabled=False)))
    assert events[-1]["ok"] is True
    active = next(request for request in stub.state.requests
                  if "MODE: ACTIVE SPEAKER" in request["messages"][-1]["content"])
    assert (active["seed"], active["top_p"], active["max_tokens"]) == (
        99, 0.8, 120)

    run_dir = (tmp_path / "data" / "users" / "alice" / "projects" / "thesis"
               / "Verse" / "02.research_vault" / events[0]["run_dir"])
    manifest = json.loads((run_dir / "run.json").read_text())
    row = next(row for row in manifest["roster"]["agents"]
               if row["agent_id"] == "Habermas")
    assert (row["seed"], row["top_p"], row["max_tokens"]) == (99, 0.8, 120)
