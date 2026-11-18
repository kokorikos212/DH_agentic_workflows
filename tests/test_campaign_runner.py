"""Campaign runner: real temp vault, real Qdrant, real loopback provider."""

import json
import sys
from pathlib import Path

import openai
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402,F401 — binds talos_src

from src.config import config as dh_config  # noqa: E402
from talos_src.core.apopsis_bridge.client import (  # noqa: E402
    ApopsisConfig,
    HttpApopsisClient,
)
from talos_src.core.apopsis_bridge.servlet import (  # noqa: E402
    ServletApopsisClient,
)
from talos_src.core.experiment.campaign import (  # noqa: E402
    CampaignError,
    load_campaign_config,
    run_campaign,
)
from talos_src.core.rag.schemas import MemoryChunk  # noqa: E402
from talos_src.core.rag.vector_store import (  # noqa: E402
    agent_store_path,
    get_store,
    reset_stores,
)
from tests.apopsis_servlet_stub import ServletLoopbackServer  # noqa: E402
from tests.apopsis_stub import ApopsisLoopbackServer  # noqa: E402
from tests.deliberation_stub import LoopbackServer  # noqa: E402
from tests.test_deliberation_engine import (  # noqa: E402
    SCHEME_REL,
    _configure_engine,
    _seed_vault,
)

GROUNDED = "Habermas-001"


@pytest.fixture(autouse=True)
def _env(tmp_path, monkeypatch):
    monkeypatch.setenv("TALOS_RAG_ENABLED", "true")
    monkeypatch.setenv("TALOS_RAG_MIN_SCORE", "0.0")
    monkeypatch.setenv("TALOS_RAG_MIN_TOKEN_CAPITAL", "0")
    _configure_engine(tmp_path, monkeypatch)
    _seed_vault(tmp_path, turns=2)
    _seed_memory("Habermas")
    reset_stores()
    yield tmp_path
    reset_stores()


def _seed_memory(agent_id: str) -> None:
    get_store(agent_store_path("alice", agent_id)).replace_agent(
        agent_id, [MemoryChunk(
            chunk_id=f"{agent_id}-001", agent_id=agent_id,
            topic="Legitimacy", stance="support",
            text="My archived position: legitimacy requires communicative power.",
            metadata={})])


def _active_reply(prompt, n):
    evidence = [GROUNDED] if n % 2 == 0 else []
    return json.dumps({
        "reply": f"Claim {n}.",
        "responds_to": ["topic"],
        "relation": "ibis:respondsTo",
        "evidence_ids": evidence,
    })


def _observer_reply(prompt, n):
    return json.dumps({"stance": "conflict", "note": "PRIVATE-OBSERVER-NOTE"})


def _config(tmp_path, **overrides):
    data = {
        "user_id": "alice",
        "project_id": "thesis",
        "topic": "Legitimacy?",
        "schemes": [SCHEME_REL],
        "participant_rosters": [["Habermas", "Wittgenstein"]],
        "models": ["deepseek-chat"],
        "temperatures": [0.7],
        "memory_enabled": [True, False],
        "repetitions": 1,
        "max_chars": 100,
        "output_dir": str(tmp_path / "campaign"),
    }
    data.update(overrides)
    return data


def _run_campaign(tmp_path, config=None, apopsis_client=None):
    with LoopbackServer() as stub:
        stub.state.active_reply = _active_reply
        stub.state.observer_reply = _observer_reply
        client = openai.OpenAI(api_key="loopback", base_url=stub.base_url)
        result = run_campaign(
            config or _config(tmp_path), client=client,
            project_root=tmp_path, apopsis_client=apopsis_client)
    return result, stub


def test_factorial_matrix_exports_joined_metrics(tmp_path):
    result, _stub = _run_campaign(tmp_path)

    assert result.runs_attempted == 2
    assert result.runs_succeeded == 2
    assert result.runs_failed == 0
    frame = pd.read_csv(result.summary_csv)
    assert len(frame) == 2
    assert set(frame["status"]) == {"completed"}
    assert {
        "dqi_mean", "jc_mean", "reciprocity", "floor_time_total_s",
        "hub_degree_max", "node_divergence_pairs", "evidence_count",
        "grounded_turns", "observer_conflict", "apopsis_payload_path",
    } <= set(frame.columns)

    on = frame[frame["memory_enabled"].astype(str).str.lower() == "true"].iloc[0]
    off = frame[frame["memory_enabled"].astype(str).str.lower() == "false"].iloc[0]
    assert int(on["evidence_count"]) > 0
    assert int(off["evidence_count"]) == 0
    assert int(on["grounded_turns"]) == 1
    assert float(on["jc_mean"]) > 0
    assert float(off["jc_mean"]) == 0
    assert int(on["observer_conflict"]) == 2
    assert Path(on["run_dir"]).is_dir()
    assert Path(on["conversation_metrics_path"]).is_file()
    assert Path(on["apopsis_payload_path"]).is_file()

    records = [json.loads(line) for line in
               result.log_path.read_text(encoding="utf-8").splitlines()]
    assert len(records) == 2
    assert all(record["status"] == "completed" for record in records)
    assert dh_config.project_root == tmp_path


def test_a_failed_cell_does_not_abort_the_matrix(tmp_path):
    config = _config(
        tmp_path, schemes=[SCHEME_REL, "missing.md"],
        memory_enabled=[True], output_dir=str(tmp_path / "campaign-fail"))
    result, _stub = _run_campaign(tmp_path, config=config)

    assert result.runs_attempted == 2
    assert result.runs_succeeded == 1
    assert result.runs_failed == 1
    frame = pd.read_csv(result.summary_csv)
    assert set(frame["status"]) == {"completed", "failed"}
    failed = frame[frame["status"] == "failed"].iloc[0]
    assert failed["error"]
    records = [json.loads(line) for line in
               result.log_path.read_text(encoding="utf-8").splitlines()]
    assert len(records) == 2
    assert any(record["status"] == "failed" for record in records)
    assert dh_config.project_root == tmp_path


def test_loads_a_yaml_campaign_config(tmp_path):
    path = tmp_path / "campaign.yaml"
    path.write_text(
        "user_id: alice\n"
        "project_id: thesis\n"
        "topic: Legitimacy?\n"
        f"schemes: [{SCHEME_REL}]\n"
        "participant_rosters: [[Habermas, Wittgenstein]]\n"
        "models: [deepseek-chat]\n"
        "temperatures: [0.7]\n"
        "memory_enabled: [true, false]\n"
        "repetitions: 2\n"
        "output_dir: campaign-yaml\n",
        encoding="utf-8")

    config = load_campaign_config(path)

    assert config.user_id == "alice"
    assert config.project_id == "thesis"
    assert config.repetitions == 2
    assert config.memory_enabled == (True, False)
    assert config.output_dir == (tmp_path / "campaign-yaml").resolve()
    assert config.schemes == (SCHEME_REL,)


def test_cli_help_imports_and_exits_zero():
    import subprocess

    result = subprocess.run(
        [sys.executable, "scripts/run_campaign.py", "--help"],
        cwd=PROJECT_ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "--config" in result.stdout


def test_campaign_rows_carry_apopsis_scores(tmp_path):
    with ApopsisLoopbackServer() as apopsis:
        apopsis.state.score_factory = lambda run_id: [
            {"turn_index": 1, "acceptance": 0.8, "quality": 0.6},
            {"turn_index": 2, "acceptance": 0.4, "quality": 0.3},
        ]
        client = HttpApopsisClient(ApopsisConfig(base_url=apopsis.base_url))
        result, _ = _run_campaign(
            tmp_path, config=_config(tmp_path, memory_enabled=[True]),
            apopsis_client=client)

    row = result.rows[0]
    assert row["status"] == "completed"
    assert row["apopsis_status"] == "scored"
    assert row["apopsis_scored_turns"] == 2
    assert row["apopsis_acceptance_mean"] == pytest.approx(0.6)
    assert Path(row["apopsis_scores_path"]).is_file()


def test_apopsis_outage_still_leaves_the_cell_completed(tmp_path):
    with ApopsisLoopbackServer() as apopsis:
        apopsis.state.status_sequence = [500] * 10
        client = HttpApopsisClient(ApopsisConfig(
            base_url=apopsis.base_url, max_retries=0))
        result, _ = _run_campaign(
            tmp_path, config=_config(tmp_path, memory_enabled=[True]),
            apopsis_client=client)

    row = result.rows[0]
    assert row["status"] == "completed"
    assert row["apopsis_status"] == "failed"
    assert row["apopsis_error"]


def test_a_bad_apopsis_config_aborts_before_any_cell(tmp_path):
    config = _config(tmp_path, apopsis={"base_url": "",
                                        "transport": "servlet"})
    with pytest.raises(CampaignError):
        run_campaign(config, client=None, project_root=tmp_path)
    assert not (tmp_path / "campaign").exists()


def test_partial_apopsis_submission_is_reported_on_the_row(tmp_path):
    with ServletLoopbackServer() as apopsis:
        apopsis.state.fail_on = "PositionServlet"
        apopsis.state.fail_at_call = 2
        client = ServletApopsisClient(ApopsisConfig(
            base_url=apopsis.base_url, transport="servlet",
            username="alice", password="pw"))
        result, _ = _run_campaign(
            tmp_path, config=_config(tmp_path, memory_enabled=[True]),
            apopsis_client=client)

    row = result.rows[0]
    assert row["status"] == "completed"
    assert row["apopsis_status"] == "partial"
    assert row["apopsis_import_id"]
    assert row["apopsis_error"]


def test_run_campaign_cli_lists_the_apopsis_flags():
    import subprocess

    result = subprocess.run(
        [sys.executable, "scripts/run_campaign.py", "--help"],
        cwd=PROJECT_ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    for flag in ("--apopsis-base-url", "--apopsis-transport",
                 "--apopsis-category"):
        assert flag in result.stdout
