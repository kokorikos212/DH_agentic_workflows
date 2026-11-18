"""Apopsis client contract tests.

Every network test drives a real HTTP server on loopback; nothing patches
``requests``. The servlet adapter tests live beside these once the adapter
exists.
"""

from __future__ import annotations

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
    ApopsisTransportError,
    HttpApopsisClient,
)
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
