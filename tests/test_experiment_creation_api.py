# tests/test_experiment_creation_api.py
"""Creating an experiment from exactly three inputs: topic, deliberators, schema.

Every call goes through the real FastAPI app against a real temp project.
The provider is a loopback HTTP server, so the run at the end of this file is
a real lap over a socket, and the sidecar it writes is read back through the
log route.
"""

import json
import sys
from pathlib import Path

import frontmatter
import pytest
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app import app  # noqa: E402
from talos_src.core.rag.schemas import MemoryChunk  # noqa: E402
from talos_src.core.rag.vector_store import (  # noqa: E402
    agent_store_path,
    get_store,
    reset_stores,
)
from tests.deliberation_stub import LoopbackServer  # noqa: E402
from tests.test_experiment_vault import _canvas_json, _seed  # noqa: E402

CLIENT = TestClient(app)

LIBRARY_NOTE = (
    "---\ntype: agent-workflow-node\nagent_id: library_only\n"
    "title: Library Only\nmodel: default\ntemperature: 0.3\n---\n\n"
    "You are Library Only.\n")


@pytest.fixture
def env(tmp_path, monkeypatch):
    from src.config import config as dh_config

    monkeypatch.setattr(dh_config, "project_root", tmp_path)
    monkeypatch.setenv("LLM_PROVIDER", "deepseek")
    monkeypatch.delenv("DEEPSEEK_KEY", raising=False)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setattr(dh_config, "llm_provider", "deepseek")
    monkeypatch.setattr(dh_config, "llm_api_key", "")
    monkeypatch.setattr(dh_config, "llm_model", "deepseek-chat")

    vault = (tmp_path / "data" / "users" / "alice" / "projects"
             / "thesis" / "Verse" / "02.research_vault")
    _seed(vault)

    canonical = (tmp_path / "data" / "users" / "alice" / "agents"
                 / "library_only")
    canonical.mkdir(parents=True)
    (canonical / "agent.md").write_text(LIBRARY_NOTE, encoding="utf-8")
    get_store(agent_store_path("alice", "library_only")).replace_agent(
        "library_only", [MemoryChunk(
            chunk_id="library-01", agent_id="library_only",
            topic="Memory", stance="for",
            text="A library-only belief.", metadata={"source": "test"})])

    try:
        with LoopbackServer() as stub:
            monkeypatch.setattr(dh_config, "llm_api_key", "loopback-key")
            monkeypatch.setattr(dh_config, "llm_base_url", stub.base_url)
            yield stub, vault
    finally:
        reset_stores()


def _post(url, **body):
    response = CLIENT.post(url, json={"user_id": "alice",
                                      "project_id": "thesis", **body})
    assert response.status_code == 200, response.text
    assert response.headers["cache-control"] == "no-store"
    return response.json()


def _options():
    response = CLIENT.get("/api/discourse/experiments/options",
                          params={"user_id": "alice",
                                  "project_id": "thesis"})
    assert response.status_code == 200, response.text
    return response.json()


def _create(**overrides):
    body = {"topic": "The harbour levy", "schema": "triad",
            "cast": ["alpha", "beta", "gamma"]}
    body.update(overrides)
    return _post("/api/discourse/experiments/scenario", **body)


def _run(**overrides):
    body = {"user_id": "alice", "project_id": "thesis",
            "scenario": "Harbour", "schema": "triad"}
    body.update(overrides)
    response = CLIENT.post("/api/discourse/experiments/run", json=body)
    assert response.status_code == 200, response.text
    return [json.loads(line) for line in response.text.splitlines() if line]


def test_options_lists_library_agents_with_counts(env):
    stub, vault = env
    body = _options()
    rows = {row["agent_id"]: row for row in body["agents"]}
    assert rows["library_only"]["source"] == "library"
    assert rows["library_only"]["memory_count"] == 1
    assert rows["library_only"]["in_vault"] is False
    assert rows["library_only"]["note_path"].endswith(
        "agents/library_only/agent.md")
    assert rows["alpha"]["source"] == "vault"
    assert rows["alpha"]["in_vault"] is True
    assert rows["alpha"]["memory_count"] == 0
    # Listing agents is a vault read, never a provider call.
    assert stub.state.requests == []


def test_creating_a_scenario_writes_a_topic_note(env):
    stub, vault = env
    body = _create()
    assert body["ok"] is True
    assert body["path"] == "EXPERIMENTS/Senarios/ad-hoc-the-harbour-levy.md"

    note = frontmatter.load(vault / body["path"])
    assert note.metadata["type"] == "experiment-topic"
    assert note.metadata["schema"] == "triad"
    assert note.metadata["cast"] == ["alpha", "beta", "gamma"]
    assert note.metadata["max_chars"] == 600
    assert "The harbour levy" in note.content

    preview = CLIENT.get(
        "/api/discourse/experiments/preview",
        params={"user_id": "alice", "project_id": "thesis",
                "scenario": body["path"], "schema": "triad"}).json()
    assert preview["ok"] is True
    assert preview["turns"][0]["speaker"] == "alpha"
    assert len(preview["turns"]) == 3
    assert stub.state.requests == []


def test_creating_a_scenario_rejects_a_cast_that_differs_from_the_schema(env):
    stub, vault = env
    body = _create(cast=["alpha"])
    assert body["ok"] is False
    assert "every schema agent" in body["error"]
    assert not list((vault / "EXPERIMENTS/Senarios").glob("ad-hoc-*.md"))


def test_an_identical_scenario_is_reused(env):
    stub, vault = env
    first = _create()
    second = _create()
    assert second["ok"] is True
    assert second["path"] == first["path"]
    assert len(list((vault / "EXPERIMENTS/Senarios").glob("ad-hoc-*.md"))) == 1


def test_a_colliding_slug_gets_the_next_free_suffix(env):
    stub, vault = env
    first = _create(topic="The harbour levy")
    second = _create(topic="The harbour levy!")
    assert first["path"] == "EXPERIMENTS/Senarios/ad-hoc-the-harbour-levy.md"
    assert second["path"] == (
        "EXPERIMENTS/Senarios/ad-hoc-the-harbour-levy-2.md")


def test_a_binding_is_written_for_a_library_only_agent(env):
    stub, vault = env
    body = _post("/api/discourse/experiments/agents/bind",
                 agent_id="library_only")
    assert body["ok"] is True
    note = vault / body["path"]
    assert note.is_file()
    post = frontmatter.load(note)
    assert post.metadata["agent_id"] == "library_only"
    assert "Canonical record: agents/library_only/agent.md" in post.content

    rows = {row["agent_id"]: row for row in _options()["agents"]}
    assert rows["library_only"]["in_vault"] is True


def test_binding_an_unknown_agent_is_ok_false(env):
    body = _post("/api/discourse/experiments/agents/bind", agent_id="ghost")
    assert body["ok"] is False
    assert "no canonical record" in body["error"]


def test_scenario_creation_binds_a_library_agent_where_the_canvas_points(env):
    stub, vault = env
    _canvas_json(
        vault / "EXPERIMENTS" / "Schemas" / "duo.canvas",
        [{"id": "n1", "type": "file", "file": "04_Workflows/cast/alpha.md",
          "x": 0, "y": 0, "width": 300, "height": 200},
         {"id": "n2", "type": "file",
          "file": "04_Workflows/cast/library_only.md",
          "x": 400, "y": 0, "width": 300, "height": 200}],
        [("n1", "n2"), ("n2", "n1")],
    )
    body = _create(schema="duo", cast=["alpha", "library_only"])
    assert body["ok"] is True
    binding = vault / "04_Workflows" / "cast" / "library_only.md"
    assert binding.is_file()
    assert frontmatter.load(binding).metadata["agent_id"] == "library_only"
    assert (vault / body["path"]).is_file()


def test_log_payload_includes_the_sidecar(env):
    stub, vault = env
    stub.state.active_reply = lambda prompt, n: f"REPLY-{n}"
    final = _run()[-1]
    assert final["ok"] is True

    detail = CLIENT.get(
        "/api/discourse/experiments/log",
        params={"user_id": "alice", "project_id": "thesis",
                "path": final["log_path"]}).json()
    assert detail["ok"] is True
    assert detail["memory_available"] is True
    assert len(detail["memory"]) == 6
    assert detail["memory"][0]["phase"] == "consideration"
    assert detail["memory"][-1]["phase"] == "statement"
    assert detail["memory"][0]["trace"]["reason"]
    assert detail["raw"].count("> [!note] Memory ·") == 6


def _persona_folder(vault):
    """Four persona notes in one folder, so the heuristic binder picks it."""
    personas = vault / "04_Workflows" / "personas"
    personas.mkdir(parents=True, exist_ok=True)
    for name in ("delta", "epsilon", "zeta", "eta"):
        (personas / f"{name}.md").write_text(
            f"---\ntype: agent-workflow-node\nagent_id: {name}\n"
            f"title: {name.title()}\nmodel: default\ntemperature: 0.3\n"
            f"---\n\nYou are {name.title()}.\n", encoding="utf-8")
    return personas


def _duo_off_canvas(vault) -> None:
    """A duo canvas whose library node points away from the persona folder."""
    _canvas_json(
        vault / "EXPERIMENTS" / "Schemas" / "duo.canvas",
        [{"id": "n1", "type": "file", "file": "04_Workflows/cast/alpha.md",
          "x": 0, "y": 0, "width": 300, "height": 200},
         {"id": "n2", "type": "file",
          "file": "EXPERIMENTS/Schemas/agents/library_only.md",
          "x": 400, "y": 0, "width": 300, "height": 200}],
        [("n1", "n2"), ("n2", "n1")],
    )


def test_binding_honours_the_schema_the_form_submits(env):
    stub, vault = env
    personas = _persona_folder(vault)
    _duo_off_canvas(vault)
    body = _post("/api/discourse/experiments/agents/bind",
                 agent_id="library_only", schema="duo")
    assert body["ok"] is True
    assert body["path"] == "EXPERIMENTS/Schemas/agents/library_only.md"
    assert not (personas / "library_only.md").exists()
    created = _create(schema="duo", cast=["alpha", "library_only"])
    assert created["ok"] is True
    assert (vault / created["path"]).is_file()


def test_scenario_creation_names_an_off_canvas_binding(env):
    stub, vault = env
    personas = _persona_folder(vault)
    _duo_off_canvas(vault)
    bound = _post("/api/discourse/experiments/agents/bind",
                  agent_id="library_only")
    assert bound["ok"] is True
    assert (personas / "library_only.md").is_file()
    body = _create(schema="duo", cast=["alpha", "library_only"])
    assert body["ok"] is False
    assert "bound at" in body["error"]
    assert "EXPERIMENTS/Schemas/agents/library_only.md" in body["error"]


def test_a_drawn_schema_can_be_saved_and_run(env):
    """The schema the user drew is enough to author a scenario and run it."""
    stub, vault = env
    draft = _post(
        "/api/discourse/canvas-schema",
        canvas="EXPERIMENTS/Schemas/triad.canvas",
        edges=[
            {"fromNode": "n1", "toNode": "n2"},
            {"fromNode": "n2", "toNode": "n3"},
        ],
    )
    assert draft["ok"] is True and draft["edges"] == 2

    saved = _post(
        "/api/discourse/canvas-schema/save",
        draft=draft["path"],
        name="drawn",
    )
    assert saved["ok"] is True
    assert saved["path"] == "EXPERIMENTS/Schemas/drawn.canvas"

    detail = CLIENT.get(
        "/api/discourse/experiments/schema",
        params={"user_id": "alice", "project_id": "thesis",
                "schema": saved["path"]},
    ).json()
    assert detail["ok"] is True
    cast = [row["agent_id"] for row in detail["agents"]]
    assert cast == ["alpha", "beta", "gamma"]

    created = _create(
        topic="The drawn harbour levy",
        schema=saved["path"],
        cast=cast,
    )
    assert created["ok"] is True

    final = _run(scenario=created["path"], schema=saved["path"])[-1]
    assert final["ok"] is True


def test_a_non_utf8_sidecar_still_renders_the_raw_log(env):
    stub, vault = env
    stub.state.active_reply = lambda prompt, n: f"REPLY-{n}"
    final = _run()[-1]
    assert final["ok"] is True
    sidecar = (vault / final["log_path"]).with_suffix(".memory.jsonl")
    assert sidecar.is_file()
    sidecar.write_bytes(b"\xff\xfe not utf-8\n")
    detail = CLIENT.get(
        "/api/discourse/experiments/log",
        params={"user_id": "alice", "project_id": "thesis",
                "path": final["log_path"]}).json()
    assert detail["ok"] is True
    assert detail["memory"] == []
    assert detail["memory_available"] is False
    assert "> [!note] Memory ·" in detail["raw"]


def test_a_log_without_a_sidecar_reports_memory_unavailable(env):
    stub, vault = env
    logs = vault / "EXPERIMENTS" / "Logs"
    logs.mkdir(parents=True)
    (logs / "log(old-triad-run0).md").write_text(
        "---\ntype: experiment-log\ntitle: old\n"
        'scenario: "[[Harbour]]"\nschema: "[[triad.canvas]]"\n'
        "created: 2026-01-01\n---\n\n# old\n\n"
        "## Run · 2026-01-01T00:00:00Z · run0\n\n"
        "<!-- run:end run0 · complete -->\n", encoding="utf-8")
    response = CLIENT.get(
        "/api/discourse/experiments/log",
        params={"user_id": "alice", "project_id": "thesis",
                "path": "log(old-triad-run0).md"})
    assert response.status_code == 200
    detail = response.json()
    assert detail["ok"] is True
    assert detail["memory"] == []
    assert detail["memory_available"] is False
