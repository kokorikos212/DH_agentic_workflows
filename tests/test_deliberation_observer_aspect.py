"""Aspect-tagged observer votes through prompt, log, compiler and servlet."""

import json
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402,F401 — binds talos_src

from talos_src.core.apopsis_bridge import (  # noqa: E402
    APOPSIS_PAYLOAD_NAME,
    compile_apopsis_bundle,
)
from talos_src.core.apopsis_bridge.client import ApopsisConfig  # noqa: E402
from talos_src.core.apopsis_bridge.servlet import (  # noqa: E402
    ServletApopsisClient,
)
from talos_src.core.deliberation.artifacts import (  # noqa: E402
    parse_personal_log,
    render_personal_log,
)
from talos_src.core.deliberation.prompts import (  # noqa: E402
    OBSERVER_ASPECTS,
    build_observer_prompt,
    parse_observation,
)
from talos_src.core.deliberation.types import (  # noqa: E402
    AgentProfile,
    PersonalEntry,
    TurnRecord,
)
from talos_src.core.rag.vector_store import reset_stores  # noqa: E402
from tests.apopsis_servlet_stub import ServletLoopbackServer  # noqa: E402
from tests.test_apopsis_client import _servlet_payload  # noqa: E402
from tests.test_deliberation_engine import _configure_engine  # noqa: E402
import tests.test_apopsis_bridge as bridge  # noqa: E402


@pytest.fixture(autouse=True)
def _env(tmp_path, monkeypatch):
    monkeypatch.setenv("TALOS_RAG_ENABLED", "true")
    monkeypatch.setenv("TALOS_RAG_MIN_SCORE", "0.0")
    monkeypatch.setenv("TALOS_RAG_MIN_TOKEN_CAPITAL", "0")
    _configure_engine(tmp_path, monkeypatch)
    yield
    reset_stores()


def _turn(index: int = 1) -> TurnRecord:
    return TurnRecord(
        index=index, id=f"turn_{index:03d}", speaker="Habermas",
        agent_id="Habermas", label="Jürgen Habermas", move="Initial Stance",
        target_concept="Legitimacy", ontology_hint="ibis:Position",
        reply="A claim.", responds_to=("topic",), relation="ibis:respondsTo",
        char_count=8, max_chars=100, truncated=False)


def test_observer_prompt_names_every_aspect_for_a_conflict():
    prompt = build_observer_prompt(
        turn=_turn(), public_graph="[topic] Legitimacy?",
        private_log="No private notes yet.")
    for aspect in OBSERVER_ASPECTS:
        assert aspect in prompt
    assert "aspect" in prompt.lower()


def test_observer_parser_accepts_each_aspect():
    for aspect in OBSERVER_ASPECTS:
        parsed = parse_observation(json.dumps({
            "stance": "conflict", "aspect": aspect, "note": "private"}))
        assert parsed.stance == "conflict"
        assert parsed.aspect == aspect
        assert not parsed.warnings


def test_observer_parser_leaves_an_unknown_or_missing_aspect_empty():
    unknown = parse_observation(json.dumps({
        "stance": "conflict", "aspect": "bogus", "note": "private"}))
    assert unknown.aspect is None
    assert any("unknown aspect" in warning for warning in unknown.warnings)
    missing = parse_observation(json.dumps({
        "stance": "conflict", "note": "private"}))
    assert missing.aspect is None
    assert any("no aspect" in warning for warning in missing.warnings)


def test_observer_parser_leaves_non_conflict_aspects_empty():
    parsed = parse_observation(json.dumps({
        "stance": "support", "aspect": "incorrect", "note": "private"}))
    assert parsed.aspect is None


def _profile() -> AgentProfile:
    return AgentProfile(
        agent_id="alice", label="Alice", note_path="alice.md",
        model="test-model", temperature=0.2, stage=None,
        system_prompt="You are Alice.")


def _entry(aspect: str | None) -> PersonalEntry:
    return PersonalEntry(
        turn=1, speaker="alice", speaker_label="Alice",
        public_claim="A claim.", relation="ibis:respondsTo",
        targets=("topic",), stance="conflict", note="private note",
        fallback=False, aspect=aspect)


def test_personal_log_roundtrips_the_aspect():
    rendered = render_personal_log(
        run_id="run-1", topic="Legitimacy?", profile=_profile(),
        entries=[_entry("incorrect")], updated="2026-11-19T00:00:00Z")
    parsed = parse_personal_log(rendered)
    assert parsed.entries[0].aspect == "incorrect"


def test_an_older_log_without_aspect_still_parses():
    rendered = render_personal_log(
        run_id="run-1", topic="Legitimacy?", profile=_profile(),
        entries=[_entry(None)], updated="2026-11-19T00:00:00Z")
    assert "**Aspect:**" not in rendered
    parsed = parse_personal_log(rendered)
    assert parsed.entries[0].aspect is None


def test_compiler_vote_carries_the_aspect_and_targets(tmp_path, monkeypatch):
    def conflict(_prompt, _n):
        return json.dumps({
            "stance": "conflict", "aspect": "incorrect",
            "note": "PRIVATE-OBSERVER-NOTE"})

    monkeypatch.setattr(bridge, "_observer_reply", conflict)
    run_dir, _manifest = bridge._run(tmp_path)
    compile_apopsis_bundle(run_dir)
    payload = json.loads(
        (run_dir / APOPSIS_PAYLOAD_NAME).read_text(encoding="utf-8"))

    votes = payload["votes"]
    assert votes
    assert all(vote["aspect"] == "incorrect" for vote in votes)
    assert any(vote["argument_keys"] for vote in votes)
    assert any(
        argument["aspect"] == "incorrect"
        for argument in payload["arguments"])


def test_servlet_uses_the_vote_aspect_not_only_the_config_default():
    payload = _servlet_payload()
    payload["arguments"][0]["aspect"] = "incorrect"
    with ServletLoopbackServer() as server:
        client = ServletApopsisClient(ApopsisConfig(
            base_url=server.base_url, transport="servlet",
            username="alice", password="pw"))
        client.submit(payload)
    attacks = [
        request for request in server.state.requests
        if request["path"].endswith("AttackCommentServlet")]
    assert attacks
    assert attacks[0]["body"].get("aspect") == "incorrect"


def test_servlet_uses_the_config_default_when_the_payload_has_no_aspect():
    payload = _servlet_payload()
    payload["arguments"][0]["aspect"] = None
    with ServletLoopbackServer() as server:
        client = ServletApopsisClient(ApopsisConfig(
            base_url=server.base_url, transport="servlet",
            username="alice", password="pw",
            attack_aspect="Incorrect"))
        client.submit(payload)
    attacks = [
        request for request in server.state.requests
        if request["path"].endswith("AttackCommentServlet")]
    assert attacks
    assert attacks[0]["body"].get("aspect") == "Incorrect"


def test_compiler_warns_when_a_vote_target_names_no_argument(
        tmp_path, monkeypatch):
    def conflict(_prompt, _n):
        return json.dumps({
            "stance": "conflict", "aspect": "incorrect",
            "note": "PRIVATE-OBSERVER-NOTE"})

    monkeypatch.setattr(bridge, "_observer_reply", conflict)
    run_dir, manifest = bridge._run(tmp_path)
    row = next(
        row for row in manifest["roster"]["agents"]
        if row["agent_id"] == "Wittgenstein")
    profile = AgentProfile(
        agent_id="Wittgenstein", label="Ludwig Wittgenstein",
        note_path=row["note_path"], model=row["model"],
        temperature=row["temperature"], stage=row.get("stage"),
        system_prompt="You are Ludwig Wittgenstein.")
    log = render_personal_log(
        run_id=manifest["run_id"], topic=manifest["topic"],
        profile=profile,
        entries=[PersonalEntry(
            turn=1, speaker="Wittgenstein",
            speaker_label="Ludwig Wittgenstein", public_claim="A claim.",
            relation="ibis:respondsTo", targets=("turn_009",),
            stance="conflict", note="private", fallback=False,
            aspect="incorrect")],
        updated="2026-11-19T00:00:00Z")
    (run_dir / row["log_path"]).write_text(log, encoding="utf-8")

    compile_apopsis_bundle(run_dir)
    payload = json.loads(
        (run_dir / APOPSIS_PAYLOAD_NAME).read_text(encoding="utf-8"))
    assert any(
        "turn_009" in warning for warning in payload["warnings"]), \
        payload["warnings"]
