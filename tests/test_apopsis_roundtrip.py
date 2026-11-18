"""Receipt and round-trip orchestration over a real rendered run folder.

The run folder is produced by the production artifact renderers (no
provider or Qdrant needed); the Apopsis side is a real loopback HTTP
server. Nothing here mocks ``requests`` or the filesystem.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402,F401 — binds talos_src and the engine roots

from talos_src.core.apopsis_bridge.client import (  # noqa: E402
    APOPSIS_RECEIPT_NAME,
    ApopsisConfig,
    ApopsisPartialSubmissionError,
    ApopsisReceipt,
    HttpApopsisClient,
    fetch_and_attach_scores,
    roundtrip_run,
    submit_run,
)
from talos_src.core.apopsis_bridge.compiler import (  # noqa: E402
    APOPSIS_PAYLOAD_NAME,
    SCORES_NAME,
)
from talos_src.core.apopsis_bridge.servlet import (  # noqa: E402
    ServletApopsisClient,
)
from tests.apopsis_servlet_stub import ServletLoopbackServer  # noqa: E402
from tests.apopsis_stub import ApopsisLoopbackServer  # noqa: E402
from tests.test_metric_compiler import RUN_ID, _write_run_folder  # noqa: E402


@pytest.fixture
def run_dir(tmp_path):
    return _write_run_folder(tmp_path)


def test_roundtrip_writes_a_receipt_and_joined_scores(run_dir):
    with ApopsisLoopbackServer() as server:
        server.state.scores[RUN_ID] = [
            {"turn_index": 1, "acceptance": 0.8, "quality": 0.6},
            {"turn_index": 2, "acceptance": 0.5, "quality": 0.4},
        ]
        client = HttpApopsisClient(ApopsisConfig(
            base_url=server.base_url, token="secret"))
        result = roundtrip_run(run_dir, client, user_id="alice")

    assert (run_dir / APOPSIS_RECEIPT_NAME).is_file()
    assert result.receipt.status == "scored"
    assert result.scores_path == run_dir / SCORES_NAME
    assert result.scores_count == 2
    scores = json.loads((run_dir / SCORES_NAME).read_text())
    assert [item["turn_index"] for item in scores["scores"]] == [1, 2]
    receipt_text = (run_dir / APOPSIS_RECEIPT_NAME).read_text()
    assert "secret" not in receipt_text


def test_a_second_roundtrip_reuses_the_receipt(run_dir):
    payload_scores = [{"turn_index": 1, "acceptance": 0.8}]
    with ApopsisLoopbackServer() as server:
        server.state.scores[RUN_ID] = payload_scores
        client = HttpApopsisClient(ApopsisConfig(base_url=server.base_url))
        first = roundtrip_run(run_dir, client, user_id="alice")
        first_bytes = (run_dir / APOPSIS_RECEIPT_NAME).read_bytes()
        second = roundtrip_run(run_dir, client, user_id="alice")
        assert len(server.state.imports) == 1

    assert first.receipt.import_id == second.receipt.import_id
    assert (run_dir / APOPSIS_RECEIPT_NAME).read_bytes() == first_bytes


def test_no_scores_writes_no_scores_file(run_dir):
    with ApopsisLoopbackServer() as server:
        client = HttpApopsisClient(ApopsisConfig(base_url=server.base_url))
        result = roundtrip_run(run_dir, client, user_id="alice")

    assert result.scores_path is None
    assert result.scores_count == 0
    assert not (run_dir / SCORES_NAME).exists()
    assert result.receipt.status == "submitted"


def test_scores_only_reads_an_existing_receipt(run_dir):
    with ApopsisLoopbackServer() as server:
        server.state.scores[RUN_ID] = [{"turn_index": 1, "acceptance": 0.9}]
        client = HttpApopsisClient(ApopsisConfig(base_url=server.base_url))
        submit_run(run_dir, client, user_id="alice")
        path = fetch_and_attach_scores(run_dir, client)

    assert path == run_dir / SCORES_NAME
    assert len(server.state.requests) == 2  # submit + one score fetch


def test_missing_payload_is_compiled_before_submission(run_dir):
    with ApopsisLoopbackServer() as server:
        client = HttpApopsisClient(ApopsisConfig(base_url=server.base_url))
        submit_run(run_dir, client, user_id="alice")
    assert (run_dir / APOPSIS_PAYLOAD_NAME).is_file()


def test_partial_receipt_blocks_reuse_but_allows_scores_only(run_dir):
    with ServletLoopbackServer() as server:
        server.state.fail_on = "PositionServlet"
        server.state.fail_at_call = 2
        server.state.scores = {1: 0.5}
        client = ServletApopsisClient(ApopsisConfig(
            base_url=server.base_url, transport="servlet",
            username="alice", password="pw"))
        with pytest.raises(ApopsisPartialSubmissionError):
            roundtrip_run(run_dir, client, user_id="alice")
        with pytest.raises(ApopsisPartialSubmissionError):
            submit_run(run_dir, client, user_id="alice")  # no force
        path = fetch_and_attach_scores(run_dir, client)
        receipt = ApopsisReceipt.read(run_dir)

    assert path is not None and path.is_file()
    assert receipt.status == "partial"


# ── CLI ─────────────────────────────────────────────────────────────────────

def test_apopsis_roundtrip_cli_help_exits_zero():
    result = subprocess.run(
        [sys.executable, "scripts/apopsis_roundtrip.py", "--help"],
        cwd=PROJECT_ROOT, capture_output=True, text=True)
    assert result.returncode == 0
    assert "--run-dir" in result.stdout


def test_apopsis_roundtrip_cli_rejects_a_missing_base_url(run_dir):
    env = {key: value for key, value in os.environ.items()
           if not key.startswith("APOPSIS_")}
    result = subprocess.run(
        [sys.executable, "scripts/apopsis_roundtrip.py",
         "--run-dir", str(run_dir), "--user-id", "alice"],
        cwd=PROJECT_ROOT, capture_output=True, text=True, env=env)
    assert result.returncode == 1
    assert "base URL" in (result.stdout + result.stderr)


def test_apopsis_roundtrip_cli_round_trips_against_loopback(run_dir):
    with ApopsisLoopbackServer() as server:
        server.state.scores[RUN_ID] = [{"turn_index": 1, "acceptance": 0.5}]
        env = dict(os.environ, APOPSIS_BASE_URL=server.base_url)
        result = subprocess.run(
            [sys.executable, "scripts/apopsis_roundtrip.py",
             "--run-dir", str(run_dir), "--user-id", "alice"],
            cwd=PROJECT_ROOT, capture_output=True, text=True, env=env)
    assert result.returncode == 0, result.stderr
    assert "scores: 1" in result.stdout


def test_a_refresh_with_no_new_scores_keeps_the_existing_scores(run_dir):
    with ApopsisLoopbackServer() as server:
        server.state.scores[RUN_ID] = [{"turn_index": 1, "acceptance": 0.8}]
        client = HttpApopsisClient(ApopsisConfig(base_url=server.base_url))
        first = roundtrip_run(run_dir, client, user_id="alice")
        server.state.scores[RUN_ID] = []
        second = roundtrip_run(run_dir, client, user_id="alice")

    assert first.scores_path is not None
    assert second.scores_path == first.scores_path
    assert second.receipt.status == "scored"
    assert any("retained" in warning for warning in second.warnings)
