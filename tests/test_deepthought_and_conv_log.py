"""DeepThought telemetry and project conversation persistence.

The contract these tests pin:

* a reasoning trace is never spoken: ``reasoning_content`` and inline
  ``<think>`` blocks are stripped before the reply becomes a turn;
* the trace still reaches the final envelope as ``deep_thought``;
* every chat/deliberation transcript lands as a JSON + Obsidian Markdown
  pair under the active project's ``Verse/conversations_log``;
* deliberation defaults to slow System 2 and only the explicit fatigue
  ablation may downshift a turn.
"""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app import app  # noqa: E402

import src.auth_keys  # noqa: E402,F401 — patched lookup target
import src.config  # noqa: E402,F401 — patched project root

from talos_src.core.agent.deepthought import (  # noqa: E402
    DeepThoughtConfig,
    ThinkTagFilter,
    create_completion,
    extract_message_reasoning,
    strip_reasoning,
)
from talos_src.core.experiment.config import ExperimentConfig  # noqa: E402
from talos_src.core.telemetry.conversation_store import (  # noqa: E402
    ConversationLog,
    list_conversations,
    load_conversation,
    save_transcript,
)

CLIENT = TestClient(app)
URL = "/api/discourse/canvas-agent-chat"
PROMPT = "You are Dr. Eleanor Vance, an education analyst."


def _note(agent_id: str, text: str) -> str:
    return f"""---
type: agent-workflow-node
agent_id: {agent_id}
pipeline: parliamentary_deliberation
title: Eleanor Vance
model: test-model
temperature: 0.3
---

{text}
"""


@pytest.fixture
def project_root(tmp_path, monkeypatch):
    from src.config import config as dh_config

    monkeypatch.setattr(dh_config, "project_root", tmp_path)
    yield tmp_path


@pytest.fixture
def vault(project_root):
    path = (project_root / "data" / "users" / "alice" / "projects" / "thesis"
            / "Verse" / "02.research_vault")
    path.mkdir(parents=True)
    (path / "dr_eleanor_vance.md").write_text(
        _note("dr_eleanor_vance", PROMPT), encoding="utf-8")
    return path


class _ScriptedStream:
    def __init__(self, chunks):
        self.chunks = chunks
        self.closed = False

    def __iter__(self):
        return iter(self.chunks)

    def close(self):
        self.closed = True


def _delta(content=None, reasoning=None):
    return SimpleNamespace(
        choices=[SimpleNamespace(
            delta=SimpleNamespace(
                content=content,
                reasoning_content=reasoning,
                tool_calls=None))])


class FakeOpenAI:
    """One streaming response whose deltas carry a trace plus speech."""

    def __init__(self, deltas):
        self.deltas = deltas
        self.requests = []
        outer = self

        class _Completions:
            def create(self, **kwargs):
                outer.requests.append(kwargs)
                return _ScriptedStream(list(outer.deltas))

        self.chat = SimpleNamespace(completions=_Completions())


@pytest.fixture
def fake_llm(monkeypatch):
    def _install(deltas):
        fake = FakeOpenAI(deltas)
        monkeypatch.setattr("openai.OpenAI",
                            lambda api_key, base_url: fake)
        monkeypatch.setattr("src.auth_keys.resolve_api_key",
                            lambda *args, **kwargs: "test-key")
        monkeypatch.setattr("src.auth_keys.resolve_llm_provider",
                            lambda *args, **kwargs: "deepseek")
        return fake
    return _install


def _post(agent_id: str = "dr_eleanor_vance",
          message: str = "Defend the education budget.",
          session_id: str = "session-1"):
    response = CLIENT.post(URL, json={
        "user_id": "alice",
        "project_id": "thesis",
        "agent_id": agent_id,
        "user_message": message,
        "history": [],
        "session_id": session_id,
        "deep_thought": True,
        "reasoning_depth": "deep",
    })
    assert response.status_code == 200
    return [json.loads(line) for line in response.text.splitlines()
            if line.strip()]


# ── reasoning extraction ──────────────────────────────────────────────────


def test_reasoning_is_stripped_from_the_visible_reply():
    clean, reasoning = strip_reasoning(
        "<think>draft one</think>The final answer.<think>audit</think>")
    assert clean == "The final answer."
    assert "draft one" in reasoning and "audit" in reasoning


def test_unterminated_think_block_never_leaks():
    clean, reasoning = strip_reasoning("Answer.<think>truncated trace")
    assert clean == "Answer."
    assert reasoning == "truncated trace"


def test_streaming_filter_holds_a_tag_split_across_chunks():
    flt = ThinkTagFilter()
    visible = [
        flt.feed("Hel"),
        flt.feed("lo <thi"),
        flt.feed("nk>secret"),
        flt.feed(" trace</thi"),
        flt.feed("nk> world"),
    ]
    visible.append(flt.flush())
    assert "".join(visible) == "Hello  world"
    assert flt.reasoning == "secret trace"


def test_protocol_is_a_ceiling_with_quarter_checkpoints_and_early_exit():
    from talos_src.core.agent.deepthought import (
        DEEPTHOUGHT_PROTOCOL_EL,
        DEEPTHOUGHT_PROTOCOL_EN,
    )

    assert "STRICT CEILING" in DEEPTHOUGHT_PROTOCOL_EN
    assert "0–60 thinking tokens" in DEEPTHOUGHT_PROTOCOL_EN
    assert "active ceiling B_think" in DEEPTHOUGHT_PROTOCOL_EN
    for quarter in ("Q1 (0–25%)", "Q2 (25–50%)", "Q3 (50–75%)",
                    "Q4 (>75%)"):
        assert quarter in DEEPTHOUGHT_PROTOCOL_EN
    assert "HARD STOP" in DEEPTHOUGHT_PROTOCOL_EN
    assert "never pad reasoning" in DEEPTHOUGHT_PROTOCOL_EN
    assert "13 words" in DEEPTHOUGHT_PROTOCOL_EN
    assert "ΑΥΣΤΗΡΟ ΟΡΙΟ" in DEEPTHOUGHT_PROTOCOL_EL
    assert "Q4 (>75%)" in DEEPTHOUGHT_PROTOCOL_EL
    assert "ΠΡΟΩΡΗ ΕΞΟΔΟΣ" in DEEPTHOUGHT_PROTOCOL_EL


def test_reasoning_content_and_inline_tags_are_combined():
    message = SimpleNamespace(
        content="<think>inline</think>Spoken.", reasoning_content="field")
    visible, reasoning = extract_message_reasoning(message)
    assert visible == "Spoken."
    assert "field" in reasoning and "inline" in reasoning


# ── request options and fallback ─────────────────────────────────────────


def test_deepthought_request_defaults():
    config = DeepThoughtConfig.from_env(enabled=True, depth="deep")
    kwargs = config.request_kwargs()
    assert kwargs["max_tokens"] == 3072
    assert kwargs["reasoning_effort"] == "high"
    assert kwargs["extra_body"]["chat_template_kwargs"]["enable_thinking"]


def test_a_provider_without_extra_body_is_retried_without_it():
    calls = []

    class _Completions:
        def create(self, **kwargs):
            calls.append(kwargs)
            if len(calls) == 1:
                raise RuntimeError(
                    "400 Bad Request: extra fields not permitted: extra_body")
            return "ok"

    client = SimpleNamespace(chat=SimpleNamespace(completions=_Completions()))
    result = create_completion(client, {
        "model": "m", "max_tokens": 3072,
        "reasoning_effort": "high",
        "extra_body": {"chat_template_kwargs": {"enable_thinking": True}},
    })

    assert result == "ok"
    assert "extra_body" not in calls[1]
    assert "reasoning_effort" not in calls[1]
    assert calls[1]["max_tokens"] == 3072


# ── conversation storage ─────────────────────────────────────────────────


def test_conversation_log_creates_json_and_obsidian_markdown(project_root):
    log = ConversationLog(
        user_id="alice", project_id="thesis", conversation_id="conv-1",
        kind="chat", title="Budget chat",
        deep_thought_enabled=True)
    log.add_turn(role="user", text="Question?", label="alice")
    log.add_turn(
        role="assistant", text="Answer.", agent_id="dr_eleanor_vance",
        label="Eleanor",
        deep_thought={"reasoning_text": "private audit",
                      "reasoning_tokens": 12,
                      "self_critique_applied": True},
        rag={"reason": "retrieved", "query": "Question?",
             "chunk_ids": ["vance-edu-01"]})

    directory = (project_root / "data" / "users" / "alice" / "projects"
                 / "thesis" / "Verse" / "conversations_log")
    assert directory.is_dir()
    assert Path(log.files["json"]).parent == directory
    assert Path(log.files["markdown"]).parent == directory

    record = json.loads(Path(log.files["json"]).read_text(encoding="utf-8"))
    assert [turn["role"] for turn in record["turns"]] == [
        "user", "assistant"]
    assert record["turns"][1]["text"] == "Answer."
    assert record["turns"][1]["deep_thought"]["reasoning_text"] == (
        "private audit")
    assert record["turns"][1]["rag"]["chunk_ids"] == ["vance-edu-01"]

    markdown = Path(log.files["markdown"]).read_text(encoding="utf-8")
    assert "# Budget chat" in markdown
    assert "<details>" in markdown
    assert "private audit" in markdown
    assert "Answer." in markdown

    rows = list_conversations("alice", "thesis")
    assert len(rows) == 1
    assert rows[0]["conversation_id"] == "conv-1"
    assert load_conversation("alice", "thesis", rows[0]["name"])["turns"]


def test_a_reopened_conversation_appends_instead_of_overwriting(project_root):
    first = ConversationLog(user_id="alice", project_id="thesis",
                            conversation_id="conv-2", kind="chat")
    first.add_turn(role="user", text="one")
    second = ConversationLog(user_id="alice", project_id="thesis",
                             conversation_id="conv-2", kind="chat")
    second.add_turn(role="assistant", text="two")
    assert first.files["json"] == second.files["json"]
    record = load_conversation("alice", "thesis",
                               Path(second.files["json"]).name)
    assert [turn["text"] for turn in record["turns"]] == ["one", "two"]


def test_conversation_api_lists_loads_and_downloads(vault, project_root):
    saved = CLIENT.post("/api/discourse/conversations/save", json={
        "user_id": "alice", "project_id": "thesis",
        "session_id": "api-1", "title": "API chat",
        "turns": [{"role": "user", "content": "hello"},
                  {"role": "assistant", "content": "hi",
                   "deep_thought": {"reasoning_text": "why"}}],
    })
    assert saved.status_code == 200
    assert saved.json()["ok"] is True

    listed = CLIENT.get(
        "/api/discourse/conversations",
        params={"user_id": "alice", "project_id": "thesis"})
    body = listed.json()
    assert body["ok"] is True
    assert body["directory"].endswith("Verse/conversations_log")
    assert body["conversations"][0]["conversation_id"] == "api-1"

    name = body["conversations"][0]["name"]
    downloaded = CLIENT.get(
        "/api/discourse/conversations/file",
        params={"user_id": "alice", "project_id": "thesis", "name": name})
    assert downloaded.status_code == 200
    assert downloaded.json()["turns"][1]["deep_thought"][
        "reasoning_text"] == "why"


def test_manual_transcript_save_creates_both_files(project_root):
    result = save_transcript(
        user_id="alice", project_id="thesis", conversation_id="manual-1",
        turns=[{"role": "user", "content": "q"},
               {"role": "assistant", "content": "a",
                "deep_thought": {"reasoning_text": "why"}}])
    assert Path(result["json"]).is_file()
    assert Path(result["markdown"]).is_file()


def test_markdown_repairs_legacy_token_split_reasoning(project_root):
    result = save_transcript(
        user_id="alice", project_id="thesis", conversation_id="legacy-md",
        title="Legacy trace",
        turns=[{"role": "assistant", "text": "Answer.",
                "deep_thought": {
                    "mode": "SYSTEM_2",
                    "reasoning_tokens": 12,
                    "reasoning_text": (
                        "The\n user is\n asking about\n Kyriak\nos and\n "
                        "sarcast\nic style.\nI\n need to\n answer.")}}])

    markdown = Path(result["markdown"]).read_text(encoding="utf-8")
    assert "<details>" in markdown
    assert ("<summary>DeepThought Trace · SYSTEM_2 · 12 tokens</summary>"
            in markdown)
    assert ("> The user is asking about Kyriakos and sarcastic style. "
            "I need to answer." in markdown)
    assert "Kyriak\nos" not in markdown


def test_downloaded_markdown_is_rendered_from_the_json_source(project_root):
    result = save_transcript(
        user_id="alice", project_id="thesis", conversation_id="download-md",
        title="Download trace",
        turns=[{"role": "assistant", "text": "Answer.",
                "deep_thought": {
                    "reasoning_text": "The\n user is\n asking about\n "
                                      "Kyriak\nos and\n sarcast\nic style.\nI\n need to\n answer."}}])
    markdown_path = Path(result["markdown"])
    # Simulate a file written by the pre-fix exporter.
    markdown_path.write_text("STALE RAW TRACE", encoding="utf-8")

    downloaded = CLIENT.get(
        "/api/discourse/conversations/file",
        params={"user_id": "alice", "project_id": "thesis",
                "name": markdown_path.name})

    assert downloaded.status_code == 200
    assert "STALE RAW TRACE" not in downloaded.text
    assert ("> The user is asking about Kyriakos and sarcastic style. "
            "I need to answer." in downloaded.text)
    assert "<details>" in downloaded.text


# ── persona chat end to end ──────────────────────────────────────────────


def test_persona_chat_returns_the_trace_and_saves_it(
        vault, project_root, fake_llm):
    fake = fake_llm([
        _delta(reasoning="private audit of the draft"),
        _delta(content="<think>draft</think>The budget restores funding."),
    ])

    lines = _post()

    final = lines[-1]
    assert final["ok"] is True
    assert final["reply"] == "The budget restores funding."
    assert "draft" not in final["reply"]
    trace = final["deep_thought"]
    assert trace["enabled"] is True
    assert trace["mode"] == "SYSTEM_2"
    assert "private audit" in trace["reasoning_text"]
    assert "draft" in trace["reasoning_text"]
    assert trace["self_critique_applied"] is True
    assert "DEEPTHOUGHT PROTOCOL" in fake.requests[0]["messages"][0]["content"]

    directory = (project_root / "data" / "users" / "alice" / "projects"
                 / "thesis" / "Verse" / "conversations_log")
    files = sorted(directory.glob("*.json"))
    assert len(files) == 1
    record = json.loads(files[0].read_text(encoding="utf-8"))
    assistant = record["turns"][-1]
    assert assistant["role"] == "assistant"
    assert assistant["text"] == "The budget restores funding."
    assert "private audit" in assistant["deep_thought"]["reasoning_text"]
    markdown = files[0].with_suffix(".md").read_text(encoding="utf-8")
    assert "<summary>DeepThought Trace" in markdown
    assert "private audit" in markdown


# ── slow System-2 defaults ───────────────────────────────────────────────


def test_deliberation_defaults_to_slow_system2():
    config = ExperimentConfig.for_run()
    assert config.cognitive_mode == "SYSTEM_2"
    assert config.deep_thought is True
    assert config.enforce_slow_system2 is True
    assert config.initial_token_capital == 10_000
    assert config.budget(1200) == 10_000


def test_only_the_explicit_fatigue_flag_allows_system1():
    config = ExperimentConfig.for_run(allow_system1_fatigue=True)
    assert config.enforce_slow_system2 is False
    assert config.mode_for(requested="SYSTEM_1") == "SYSTEM_1"
    assert config.budget(1200) == 1200
