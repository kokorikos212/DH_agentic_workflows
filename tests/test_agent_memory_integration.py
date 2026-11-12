"""The agent unit proven against real infrastructure.

Test 1 drives the real ingestion path into a real embedded Qdrant with the
real MiniLM embedder: two sources, a third ingest that changes one record,
a real search, a targeted removal, a refused removal at the CLI, and the
one-shot migration of a legacy project stance file.

Test 2 drives a canvas chat turn through a real loopback HTTP server that
speaks the OpenAI streaming protocol. The trace is produced by real
retrieval against the per-agent store; then the store is corrupted and the
same turn must still answer, with an error trace instead of a failed run.
"""

import json
import shutil
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app import app  # noqa: E402

import src.auth_keys  # noqa: E402,F401 — the patched lookup target
from src.config import config as dh_config  # noqa: E402

from talos_src.core.agent.migrate import migrate  # noqa: E402
from talos_src.core.rag.ingest import ingest_file  # noqa: E402
from talos_src.core.rag.ingest import main as ingest_main  # noqa: E402
from talos_src.core.rag.schemas import MemoryChunk  # noqa: E402
from talos_src.core.rag.service import search_memory  # noqa: E402
from talos_src.core.rag.vector_store import (  # noqa: E402
    agent_store_path,
    get_store,
    memory_count_for,
    reset_stores,
)

CLIENT = TestClient(app)
URL = "/api/discourse/canvas-agent-chat"
ZOE_PROMPT = "You are Zoe. Argue from the public record."


@pytest.fixture(autouse=True)
def _fresh_stores():
    reset_stores()
    yield
    reset_stores()


def _note(agent_id: str, prompt: str) -> str:
    return (f"---\ntype: agent-workflow-node\nagent_id: {agent_id}\n"
            f"title: {agent_id.title()}\nmodel: test-model\n"
            f"temperature: 0.2\n---\n\n{prompt}\n")


def _chunk(chunk_id, agent_id, text, source, topic="Education"):
    return {"chunk_id": chunk_id, "agent_id": agent_id, "topic": topic,
            "stance": "for", "text": text,
            "metadata": {"source": source}}


def _write_payload(path: Path, records) -> Path:
    path.write_text(json.dumps(records), encoding="utf-8")
    return path


def test_two_sources_survive_a_third_ingest_and_a_real_search(
        tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(dh_config, "project_root", tmp_path)
    project = tmp_path / "data" / "users" / "alice" / "projects" / "thesis"
    project.mkdir(parents=True)

    source_a = _write_payload(tmp_path / "source_a.json", [
        _chunk("zoe-a-01", "zoe",
               "Education funding must be restored to 2019 levels.",
               "source_a")])
    source_b = _write_payload(tmp_path / "source_b.json", [
        _chunk("zoe-b-01", "zoe",
               "The levy falls hardest on salaried workers.",
               "source_b", topic="Tax")])

    first = ingest_file(user_id="alice", path=source_a)
    assert first["ok"] is True and first["chunks"] == 1
    second = ingest_file(user_id="alice", path=source_b)
    assert second["ok"] is True and second["chunks"] == 1
    assert memory_count_for("alice", "zoe") == 2

    # Re-ingesting source A updates its record in place: still two.
    _write_payload(source_a, [
        _chunk("zoe-a-01", "zoe",
               "Education funding must exceed 2019 levels by 2028.",
               "source_a")])
    third = ingest_file(user_id="alice", path=source_a)
    assert third["chunks"] == 1
    assert memory_count_for("alice", "zoe") == 2
    texts = {chunk.chunk_id: chunk.text for chunk in
             get_store(agent_store_path("alice", "zoe")).list_chunks("zoe")}
    assert texts["zoe-a-01"] == (
        "Education funding must exceed 2019 levels by 2028.")

    # The real MiniLM embedder retrieves from both sources.
    context = search_memory(user_id="alice", agent_id="zoe",
                            query="education funding", top_k=2)
    assert context.used is True
    assert {chunk.chunk_id for chunk in context.chunks} == {
        "zoe-a-01", "zoe-b-01"}

    removed = ingest_file(user_id="alice", mode="remove_source",
                          agent_id="zoe", remove_source_slug="source_b")
    assert removed["ok"] is True and removed["removed"] == 1
    assert memory_count_for("alice", "zoe") == 1

    # A removal that matches nothing refuses at the CLI, exit 2.
    exit_code = ingest_main(["--user", "alice", "--agent-id", "zoe",
                             "--remove-source", "source_missing"])
    output = json.loads(capsys.readouterr().out)
    assert exit_code == 2
    assert output["ok"] is False
    assert "matched 0 records" in output["error"]

    # A legacy project stance file migrates to the agent store by chunk id.
    vault = project / "Verse" / "02.research_vault"
    vault.mkdir(parents=True)
    (vault / "eleanor.md").write_text(
        _note("eleanor", "You are Eleanor."), encoding="utf-8")
    stances = project / "rag" / "stances"
    stances.mkdir(parents=True)
    _write_payload(stances / "legacy_eleanor.json", [
        _chunk("eleanor-legacy-01", "eleanor",
               "Public education is a constitutional obligation.",
               "legacy.txt"),
        _chunk("eleanor-legacy-02", "eleanor",
               "Tuition fees deter working-class students.",
               "legacy.txt", topic="Access")])

    result = migrate("alice", ["thesis"])
    assert result["ok"] is True
    assert result["chunks_ingested"].get("eleanor") == 2
    ids = {chunk.chunk_id for chunk in
           get_store(agent_store_path("alice", "eleanor"))
           .list_chunks("eleanor")}
    assert ids == {"eleanor-legacy-01", "eleanor-legacy-02"}
    migrated_search = search_memory(
        user_id="alice", agent_id="eleanor",
        query="tuition fees and access", top_k=1)
    assert migrated_search.used is True
    assert migrated_search.chunks[0].chunk_id.startswith("eleanor-legacy-")


# ── A real loopback SSE server for the chat turn ────────────────────────────

def _chunk_payload(delta, finish_reason=None):
    return {"id": "chatcmpl-int", "object": "chat.completion.chunk",
            "created": 0, "model": "stub-model",
            "choices": [{"index": 0, "delta": delta,
                         "finish_reason": finish_reason}]}


class _StreamingStub:
    """A real HTTP server that speaks OpenAI's streaming protocol."""

    class _Server(ThreadingHTTPServer):
        daemon_threads = True

    def __init__(self):
        self.requests = []
        self._httpd = self._Server(("127.0.0.1", 0), self._handler())
        self._thread = threading.Thread(
            target=self._httpd.serve_forever, name="memory-sse", daemon=True)

    @property
    def base_url(self) -> str:
        host, port = self._httpd.server_address[:2]
        return f"http://{host}:{port}/v1"

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=5.0)

    def _handler(self):
        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                return

            def do_POST(self):
                length = int(self.headers.get("Content-Length", 0))
                payload = json.loads(self.rfile.read(length) or b"{}")
                outer.requests.append(payload)
                body = "".join([
                    "data: " + json.dumps(_chunk_payload(
                        {"role": "assistant",
                         "content": "Answer from the record."})) + "\n\n",
                    "data: " + json.dumps(_chunk_payload(
                        {}, finish_reason="stop")) + "\n\n",
                    "data: [DONE]\n\n",
                ]).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(body)
                self.close_connection = True

        return Handler


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(dh_config, "project_root", tmp_path)
    vault = (tmp_path / "data" / "users" / "alice" / "projects" / "thesis"
             / "Verse" / "02.research_vault")
    vault.mkdir(parents=True)
    (vault / "zoe.md").write_text(
        _note("zoe", ZOE_PROMPT), encoding="utf-8")

    get_store(agent_store_path("alice", "zoe")).replace_agent("zoe", [
        MemoryChunk(chunk_id="zoe-01", agent_id="zoe", topic="Education",
                    stance="for",
                    text="Education funding must be restored to 2019 levels.",
                    metadata={"source": "speech"})])

    with _StreamingStub() as stub:
        monkeypatch.setattr(dh_config, "llm_api_key", "test-key")
        monkeypatch.setattr(dh_config, "llm_base_url", stub.base_url)
        monkeypatch.setattr(dh_config, "llm_provider", "deepseek")
        monkeypatch.setattr(dh_config, "llm_model", "stub-model")
        monkeypatch.setattr("src.auth_keys.resolve_api_key",
                            lambda *args, **kwargs: "test-key")
        monkeypatch.setattr("src.auth_keys.resolve_llm_provider",
                            lambda *args, **kwargs: "deepseek")
        yield stub, vault


def _stream(message):
    response = CLIENT.post(URL, json={
        "user_id": "alice", "project_id": "thesis", "agent_id": "zoe",
        "user_message": message, "history": [],
    })
    assert response.status_code == 200
    return [json.loads(line) for line in response.text.splitlines()
            if line.strip()]


def test_a_real_chat_turn_exposes_the_trace_and_survives_a_dead_store(env):
    stub, _ = env

    events = _stream("education funding")
    types = [event["type"] for event in events]
    assert types.index("start") < types.index("memory_search")
    assert types.index("memory_search") < types.index("delta")
    assert types[-1] == "final"

    final = events[-1]
    assert final["ok"] is True
    assert final["reply"] == "Answer from the record."
    assert final["rag"] == final["memory"][0]
    assert final["rag"]["reason"] == "retrieved"
    assert final["rag"]["memory_count"] == 1
    assert final["rag"]["chunks"][0]["chunk_id"] == "zoe-01"

    system = stub.requests[0]["messages"][0]["content"]
    assert "[SYSTEM CONTEXT - RETRIEVED PERSONA BELIEFS]:" in system
    assert "Education funding must be restored" in system

    # Corrupt the store: the turn must still answer, with an error trace.
    reset_stores()
    path = agent_store_path("alice", "zoe")
    if path.is_dir():
        shutil.rmtree(path)
    path.write_text("not a directory", encoding="utf-8")

    broken = _stream("education funding")
    broken_final = broken[-1]
    assert broken_final["type"] == "final"
    assert broken_final["ok"] is True
    assert broken_final["reply"] == "Answer from the record."
    assert broken_final["rag"]["reason"] == "error"
    assert broken_final["rag"]["error"]
    assert broken_final["rag"]["used"] is False
    assert broken_final["memory"] == [broken_final["rag"]]
    assert len(stub.requests) == 2
