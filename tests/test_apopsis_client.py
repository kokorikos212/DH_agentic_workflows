"""Apopsis client contract tests.

Every network test drives a real HTTP server on loopback; nothing patches
``requests``. The servlet adapter tests live beside these once the adapter
exists.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402,F401 — binds talos_src and the engine roots

from talos_src.core.apopsis_bridge.client import (  # noqa: E402
    ApopsisAuthError,
    ApopsisConfig,
    ApopsisConfigError,
    ApopsisContractError,
    ApopsisPartialSubmissionError,
    ApopsisTransportError,
    HttpApopsisClient,
    canonical_json_bytes,
)
from talos_src.core.apopsis_bridge.servlet import (  # noqa: E402
    ServletApopsisClient,
)
from tests.apopsis_servlet_stub import ServletLoopbackServer  # noqa: E402
from tests.apopsis_stub import ApopsisLoopbackServer  # noqa: E402


def test_submits_a_run_and_fetches_its_scores():
    with ApopsisLoopbackServer() as server:
        server.state.token = "secret"
        server.state.scores["run-1"] = [
            {"turn_index": 1, "acceptance": 0.8, "quality": 0.7},
            {"turn_index": 2, "acceptance": 0.4, "quality": 0.5},
        ]
        client = HttpApopsisClient(ApopsisConfig(
            base_url=server.base_url, token="secret"))
        submission = client.submit(
            {"run_id": "run-1", "positions": [{"turn_index": 1},
                                              {"turn_index": 2}]})
        scores = client.fetch_scores(submission)

    assert submission.import_id
    assert submission.run_id == "run-1"
    assert submission.positions == {1: "urn:apopsis:position:run-1:001",
                                    2: "urn:apopsis:position:run-1:002"}
    assert scores["run_id"] == "run-1"
    assert scores["scores"][0]["acceptance"] == pytest.approx(0.8)


def test_a_bad_token_is_an_auth_error():
    with ApopsisLoopbackServer() as server:
        server.state.token = "secret"
        client = HttpApopsisClient(ApopsisConfig(
            base_url=server.base_url, token="wrong"))
        with pytest.raises(ApopsisAuthError):
            client.submit({"run_id": "run-1", "positions": []})


def test_an_unreachable_base_url_is_a_transport_error():
    client = HttpApopsisClient(ApopsisConfig(
        base_url="http://127.0.0.1:1", max_retries=0, timeout_s=0.2))
    with pytest.raises(ApopsisTransportError):
        client.submit({"run_id": "run-1", "positions": []})


def test_a_malformed_response_is_a_contract_error():
    with ApopsisLoopbackServer() as server:
        server.state.malformed = True
        client = HttpApopsisClient(ApopsisConfig(base_url=server.base_url))
        with pytest.raises(ApopsisContractError):
            client.submit({"run_id": "run-1", "positions": []})


def test_config_requires_an_explicit_http_url_and_known_transport():
    with pytest.raises(ApopsisConfigError):
        ApopsisConfig(base_url="").validate()
    with pytest.raises(ApopsisConfigError):
        ApopsisConfig(base_url="ftp://host", transport="http").validate()
    with pytest.raises(ApopsisConfigError):
        ApopsisConfig(base_url="http://host",
                      transport="carrier-pigeon").validate()
    config = ApopsisConfig.from_env(
        base_url="http://host", token="t", username="u")
    assert config.email == "u"


def test_a_server_error_is_retried_then_succeeds():
    with ApopsisLoopbackServer() as server:
        server.state.status_sequence = [500]
        client = HttpApopsisClient(ApopsisConfig(
            base_url=server.base_url, max_retries=2))
        submission = client.submit({"run_id": "run-1", "positions": []})
    assert submission.run_id == "run-1"
    assert len(server.state.requests) == 2


def test_exhausted_retries_raise_a_transport_error():
    with ApopsisLoopbackServer() as server:
        server.state.status_sequence = [500, 500, 500]
        client = HttpApopsisClient(ApopsisConfig(
            base_url=server.base_url, max_retries=1))
        with pytest.raises(ApopsisTransportError):
            client.submit({"run_id": "run-1", "positions": []})


def test_pending_scores_are_polled_until_ready():
    with ApopsisLoopbackServer() as server:
        server.state.pending_count = 1
        server.state.scores["run-1"] = [{"turn_index": 1, "acceptance": 0.5}]
        client = HttpApopsisClient(ApopsisConfig(
            base_url=server.base_url, score_wait_s=5.0))
        submission = client.submit({"run_id": "run-1", "positions": []})
        scores = client.fetch_scores(submission)
    assert scores["scores"] == [{"turn_index": 1, "acceptance": 0.5}]


def test_pending_timeout_returns_no_scores_with_a_warning():
    with ApopsisLoopbackServer() as server:
        server.state.pending_count = 99
        client = HttpApopsisClient(ApopsisConfig(
            base_url=server.base_url, score_wait_s=0.2))
        submission = client.submit({"run_id": "run-1", "positions": []})
        scores = client.fetch_scores(submission)
    assert scores["scores"] == []
    assert scores["warnings"]


def test_the_sent_idempotency_key_matches_the_sent_body():
    with ApopsisLoopbackServer() as server:
        client = HttpApopsisClient(ApopsisConfig(base_url=server.base_url))
        client.submit({"run_id": "run-1", "positions": []})
    request = server.state.requests[0]
    expected = hashlib.sha256(canonical_json_bytes(request["body"])).hexdigest()
    assert request["headers"]["Idempotency-Key"] == expected


def test_a_wrong_idempotency_key_is_a_contract_error():
    with ApopsisLoopbackServer() as server:
        client = HttpApopsisClient(ApopsisConfig(base_url=server.base_url))
        with pytest.raises(ApopsisContractError):
            client.submit({"run_id": "run-1", "positions": []},
                          idempotency_key="0" * 64)


def test_duplicate_turn_indices_are_a_contract_error():
    with ApopsisLoopbackServer() as server:
        server.state.scores["run-1"] = [
            {"turn_index": 1, "acceptance": 0.2},
            {"turn_index": 1, "acceptance": 0.3},
        ]
        client = HttpApopsisClient(ApopsisConfig(base_url=server.base_url))
        submission = client.submit({"run_id": "run-1", "positions": []})
        with pytest.raises(ApopsisContractError):
            client.fetch_scores(submission)


# ── servlet adapter ─────────────────────────────────────────────────────────

def _servlet_payload():
    return {
        "run_id": "run-1",
        "issue": {"label": "Legitimacy?"},
        "topics": [{"label": "Legitimacy"}, {"label": "Rules"}],
        "positions": [
            {"turn_index": 1, "claim": "Claim one.",
             "target_concept": "Legitimacy"},
            {"turn_index": 2, "claim": "Claim two.",
             "target_concept": "Rules"},
        ],
        "arguments": [
            {"from_position": "position:run-1:001", "to": "issue:run-1",
             "mapping": "objectsTo", "source_relation": "ibis:rebuts",
             "target": "topic"},
        ],
        "votes": [
            {"turn_index": 1, "vote": "accept", "agent_id": "a"},
            {"turn_index": 1, "vote": "abstain", "agent_id": "b"},
        ],
        "evidence": [],
    }


def test_servlet_creates_the_debate_and_reads_scores():
    payload = _servlet_payload()
    with ServletLoopbackServer() as server:
        server.state.scores = {1: 0.7, 2: 0.2}
        client = ServletApopsisClient(ApopsisConfig(
            base_url=server.base_url, transport="servlet",
            username="alice", password="pw"))
        submission = client.submit(payload)
        scores = client.fetch_scores(submission)

    assert set(submission.positions) == {1, 2}
    assert any(r["path"].endswith("DebateServlet")
               for r in server.state.requests)
    assert any(r["path"].endswith("PositionServlet")
               for r in server.state.requests)
    assert any(r["path"].endswith("AttackCommentServlet")
               for r in server.state.requests)
    assert sum(r["path"].endswith("VoteUpServlet")
               for r in server.state.requests) == 1
    assert sum(r["path"].endswith("VoteDownServlet")
               for r in server.state.requests) == 0
    assert "abstain" in " ".join(submission.warnings)
    assert scores["scores"] == [
        {"turn_index": 1, "acceptance": 0.7},
        {"turn_index": 2, "acceptance": 0.2},
    ]
    assert all("quality" not in item for item in scores["scores"])


def test_servlet_login_failure_is_an_auth_error():
    with ServletLoopbackServer() as server:
        client = ServletApopsisClient(ApopsisConfig(
            base_url=server.base_url, transport="servlet",
            username="alice", password="wrong"))
        with pytest.raises(ApopsisAuthError):
            client.submit({"run_id": "run-1", "positions": []})
    assert not any("PositionServlet" in r["path"]
                   for r in server.state.requests)


def test_servlet_partial_failure_carries_the_mapping():
    with ServletLoopbackServer() as server:
        server.state.fail_on = "PositionServlet"
        server.state.fail_at_call = 2
        client = ServletApopsisClient(ApopsisConfig(
            base_url=server.base_url, transport="servlet",
            username="alice", password="pw"))
        with pytest.raises(ApopsisPartialSubmissionError) as excinfo:
            client.submit({"run_id": "run-1", "positions": [
                {"turn_index": 1, "claim": "One.", "target_concept": "A"},
                {"turn_index": 2, "claim": "Two.", "target_concept": "B"},
            ]})
    assert set(excinfo.value.submission.positions) == {1}


def test_servlet_skips_neutral_relations_and_reframe_with_warnings():
    payload = _servlet_payload()
    payload["arguments"] = [
        {"from_position": "position:run-1:001",
         "to": "position:run-1:002", "mapping": "respondsTo",
         "source_relation": "ibis:respondsTo", "target": "turn_002",
         "annotation": None},
        {"from_position": "position:run-1:001",
         "to": "position:run-1:002", "mapping": "respondsTo",
         "source_relation": "ibis:reframes", "target": "turn_002",
         "annotation": "reframe"},
    ]
    with ServletLoopbackServer() as server:
        client = ServletApopsisClient(ApopsisConfig(
            base_url=server.base_url, transport="servlet",
            username="alice", password="pw"))
        submission = client.submit(payload)

    assert not any("SupportCommentServlet" in r["path"]
                   for r in server.state.requests)
    assert not any("AttackCommentServlet" in r["path"]
                   for r in server.state.requests)
    assert any("respondsTo" in warning for warning in submission.warnings)
    assert any("reframe" in warning for warning in submission.warnings)


def test_package_exports_the_client_surface():
    from talos_src.core.apopsis_bridge import (
        APOPSIS_RECEIPT_NAME, ApopsisConfig, ApopsisReceipt,
        HttpApopsisClient, RoundTripResult, ServletApopsisClient,
        client_from_config, fetch_and_attach_scores, roundtrip_run,
        submit_run)
    assert APOPSIS_RECEIPT_NAME == "apopsis_receipt.json"


def test_a_foreign_contract_is_a_contract_error():
    with ApopsisLoopbackServer() as server:
        server.state.contract_override = "apopsis-client-v9"
        client = HttpApopsisClient(ApopsisConfig(base_url=server.base_url))
        with pytest.raises(ApopsisContractError):
            client.submit({"run_id": "run-1", "positions": []})


def test_scores_for_another_run_are_a_contract_error():
    with ApopsisLoopbackServer() as server:
        server.state.scores_run_id = "run-2"
        server.state.scores["run-1"] = [{"turn_index": 1, "acceptance": 0.5}]
        client = HttpApopsisClient(ApopsisConfig(base_url=server.base_url))
        submission = client.submit({"run_id": "run-1", "positions": []})
        with pytest.raises(ApopsisContractError):
            client.fetch_scores(submission)


def test_a_base_url_with_embedded_credentials_is_rejected():
    with pytest.raises(ApopsisConfigError):
        ApopsisConfig(base_url="https://user:pass@host").validate()
