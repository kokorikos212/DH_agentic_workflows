"""Apopsis bridge: a deterministic payload from a real deliberation run.

The fixture runs the real engine against the loopback OpenAI-compatible
server and a real embedded Qdrant store. Nothing about the run, the
artifacts or the personal logs is mocked.
"""

import json
import sys
from pathlib import Path

import openai
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402,F401 — binds talos_src

from talos_src.core.apopsis_bridge import (  # noqa: E402
    APOPSIS_PAYLOAD_NAME,
    SCORES_NAME,
    ApopsisBridgeError,
    attach_apopsis_scores,
    compile_apopsis_bundle,
)
from talos_src.core.apopsis_bridge import compiler as bridge_compiler  # noqa: E402
from talos_src.core.deliberation.assertion import (  # noqa: E402
    RELATION_ARGUMENT_MAPPING,
    STANCE_TO_VOTE,
)
from talos_src.core.deliberation.engine import run_deliberation  # noqa: E402
from talos_src.core.deliberation.types import DeliberationOptions  # noqa: E402
from talos_src.core.rag.schemas import MemoryChunk  # noqa: E402
from talos_src.core.rag.vector_store import (  # noqa: E402
    agent_store_path,
    get_store,
    reset_stores,
)
from tests.deliberation_stub import LoopbackServer  # noqa: E402
from tests.test_deliberation_engine import (  # noqa: E402
    SCHEME_REL,
    _configure_engine,
    _seed_vault,
)

GROUNDED = "Habermas-001"
PRIVATE_NOTE = "PRIVATE-OBSERVER-NOTE"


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
            metadata={})])


def _active_reply(prompt, n):
    if n == 0:
        relation, targets, evidence = "ibis:respondsTo", ["topic"], [GROUNDED]
        aspect = None
    elif n == 1:
        relation, targets, evidence = "ibis:rebuts", ["turn_001"], []
        aspect = "insufficient"
    elif n == 2:
        relation, targets, evidence = "aif:supports", ["topic"], []
        aspect = None
    else:
        relation, targets, evidence = "ibis:reframes", ["turn_002"], []
        aspect = None
    payload = {
        "reply": f"Claim {n}.",
        "responds_to": targets,
        "relation": relation,
        "evidence_ids": evidence,
    }
    if aspect:
        payload["aspect"] = aspect
    return json.dumps(payload)


def _observer_reply(prompt, n):
    stance = ("support", "conflict", "neutral", "reframe")[n % 4]
    return json.dumps({"stance": stance, "note": PRIVATE_NOTE})


def _run(tmp_path):
    _seed_memory("Habermas")
    _seed_vault(tmp_path, turns=4)
    with LoopbackServer() as stub:
        stub.state.active_reply = _active_reply
        stub.state.observer_reply = _observer_reply
        client = openai.OpenAI(api_key="loopback", base_url=stub.base_url)
        events = list(run_deliberation(
            user_id="alice", project_id="thesis", topic="Legitimacy?",
            scheme=SCHEME_REL, max_chars=100, client=client,
            options=DeliberationOptions(memory_enabled=True)))
    manifest = json.loads(
        (tmp_path / "data" / "users" / "alice" / "projects" / "thesis"
         / "Verse" / "02.research_vault" / events[0]["run_dir"]
         / "run.json").read_text())
    run_dir = (tmp_path / "data" / "users" / "alice" / "projects" / "thesis"
               / "Verse" / "02.research_vault" / events[0]["run_dir"])
    return run_dir, manifest


def test_payload_maps_the_run_and_proves_every_entity(tmp_path):
    run_dir, manifest = _run(tmp_path)
    compile_apopsis_bundle(run_dir)

    payload = json.loads((run_dir / APOPSIS_PAYLOAD_NAME).read_text())
    assert payload["version"] == "apopsis-bridge-v0"
    assert payload["run_id"] == manifest["run_id"]
    assert payload["issue"]["type"] == "Issue"
    assert payload["issue"]["label"] == "Legitimacy?"

    positions = payload["positions"]
    assert [position["turn_index"] for position in positions] == [1, 2, 3, 4]
    provenance = positions[0]["provenance"]
    assert set(provenance) == {
        "run_id", "turn_index", "scheme_sha256", "agent_id", "actor_type",
        "model", "temperature", "prompt_sha256", "memory_snapshot_digest",
        "evidence_ids",
    }
    assert provenance["run_id"] == manifest["run_id"]
    assert provenance["turn_index"] == 1
    assert provenance["scheme_sha256"] == manifest["scheme"]["sha256"]
    assert provenance["agent_id"] == "Habermas"
    assert provenance["actor_type"] == "llm_agent"
    assert provenance["model"] == "deepseek-chat"
    assert provenance["temperature"] == 0.7
    assert provenance["prompt_sha256"]
    assert provenance["memory_snapshot_digest"] == (
        manifest["memory"]["snapshot_digest"])
    assert provenance["evidence_ids"] == [GROUNDED]

    by_turn = {argument["turn_index"]: argument
               for argument in payload["arguments"]}
    assert by_turn[1]["mapping"] == "respondsTo"
    assert by_turn[1]["target"] == "topic"
    assert by_turn[2]["mapping"] == "objectsTo"
    assert by_turn[2]["target"] == "turn_001"
    # The speaker's own assertion carries the attack aspect into the payload.
    assert by_turn[2]["aspect"] == "insufficient"
    assert by_turn[3]["mapping"] == "supports"
    assert by_turn[4]["mapping"] == "respondsTo"
    assert by_turn[4]["annotation"] == "reframe"

    assert len(payload["evidence"]) == 1
    evidence = payload["evidence"][0]
    assert evidence["chunk_id"] == GROUNDED
    assert evidence["uri"] == "https://talos.local/evidence/Habermas-001"
    assert positions[0]["evidence_ids"] == [GROUNDED]

    assert {topic["label"] for topic in payload["topics"]} >= {
        "Concept 1", "Concept 2", "Concept 3", "Concept 4"}

    assert len(payload["votes"]) == 3
    assert {vote["stance"] for vote in payload["votes"]} == {
        "support", "conflict", "neutral"}
    assert all(vote["username"].startswith("alice:")
               for vote in payload["votes"])
    assert all(vote["username"] for vote in payload["votes"])
    assert len(payload["annotations"]) == 1
    annotation = payload["annotations"][0]
    assert annotation["kind"] == "reframe"
    assert annotation["policy"] == "non_vote"
    assert annotation["aspect"] == "reframe"

    assert PRIVATE_NOTE not in (run_dir / APOPSIS_PAYLOAD_NAME).read_text()


def test_the_bridge_uses_the_shared_assertion_vocabulary():
    for uri, name in bridge_compiler.RELATION_NAMES.items():
        assert bridge_compiler.RELATION_MAP[uri] == (
            RELATION_ARGUMENT_MAPPING[name])
    assert bridge_compiler.STANCE_TO_VOTE is STANCE_TO_VOTE


def test_recompiling_is_byte_identical(tmp_path):
    run_dir, _manifest = _run(tmp_path)

    first_path = compile_apopsis_bundle(run_dir)
    first = first_path.read_bytes()
    second_path = compile_apopsis_bundle(run_dir)

    assert second_path == first_path
    assert second_path.read_bytes() == first


def test_explicit_user_id_overrides_path_inference(tmp_path):
    run_dir, _manifest = _run(tmp_path)
    compile_apopsis_bundle(run_dir, user_id="bob")

    payload = json.loads((run_dir / APOPSIS_PAYLOAD_NAME).read_text())
    assert all(vote["username"].startswith("bob:")
               for vote in payload["votes"])


def test_scores_join_by_run_and_turn(tmp_path):
    run_dir, manifest = _run(tmp_path)
    compile_apopsis_bundle(run_dir)

    attach_apopsis_scores(run_dir, {"scores": [
        {"run_id": manifest["run_id"], "turn_index": 2,
         "acceptance": 0.8, "quality": 0.7},
        {"run_id": manifest["run_id"], "turn_index": 1,
         "acceptance": 0.9, "quality": 0.6},
        {"run_id": manifest["run_id"], "turn_index": 99,
         "acceptance": 0.1},
    ]})

    scores = json.loads((run_dir / SCORES_NAME).read_text())
    assert scores["run_id"] == manifest["run_id"]
    assert [score["turn_index"] for score in scores["scores"]] == [1, 2]
    assert scores["scores"][0]["acceptance"] == 0.9
    assert scores["scores"][1]["quality"] == 0.7
    assert len(scores["unmatched"]) == 1
    assert scores["unmatched"][0]["turn_index"] == 99

    with pytest.raises(ApopsisBridgeError, match="duplicate"):
        attach_apopsis_scores(run_dir, {"scores": [
            {"turn_index": 1}, {"turn_index": 1}]})


def test_scores_accept_a_bare_list(tmp_path):
    run_dir, _manifest = _run(tmp_path)
    attach_apopsis_scores(run_dir, [
        {"turn_index": 2, "acceptance": 0.4},
        {"turn_index": 1, "acceptance": 0.5},
    ])

    scores = json.loads((run_dir / SCORES_NAME).read_text())
    assert [score["turn_index"] for score in scores["scores"]] == [1, 2]
