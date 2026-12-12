"""Offline tests for the per-boot split-stream telemetry system.

Covers the boot directory, the five stream routes, compact JSON + secret
redaction, transparent gzip inspection, the exact 50 MB/20-day AND policy,
and the inspect/write/compress/delete controls shared by the dock and MCP.
"""

import gzip
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import pytest

import app  # noqa: E402,F401 — binds engine roots + loads the talos_src alias

from talos_src.core import telemetry  # noqa: E402
from talos_src.core.telemetry import (  # noqa: E402
    LogRetentionThresholdExceeded,
    check_retention_policy,
    compute_retention_status,
)


@pytest.fixture(autouse=True)
def clean_manager():
    telemetry.shutdown_run_telemetry()
    yield
    telemetry.shutdown_run_telemetry()


@pytest.fixture()
def logs_root(tmp_path, monkeypatch):
    root = tmp_path / "logs"
    monkeypatch.setenv("TALOS_LOGS_DIR", str(root))
    return root


def _iso(epoch: float) -> str:
    return (datetime.fromtimestamp(epoch, tz=timezone.utc)
            .isoformat(timespec="seconds").replace("+00:00", "Z"))


def _make_run(root: Path, name: str, *, age_days: float,
              size_bytes: int = 0, closed: bool = True,
              now_epoch: float | None = None) -> Path:
    now = time.time() if now_epoch is None else now_epoch
    started = now - age_days * 86400
    run_dir = root / name
    run_dir.mkdir(parents=True)
    manifest = {
        "run_id": name,
        "pid": 999_999,
        "started_at_iso": _iso(started),
        "started_at_epoch": started,
        "closed_at_iso": _iso(started) if closed else None,
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest))
    if size_bytes:
        with (run_dir / "pipeline.jsonl").open("wb") as handle:
            handle.truncate(size_bytes)
    return run_dir


def test_boot_directory_and_split_streams(logs_root):
    manager = telemetry.init_run_telemetry(logs_root, force=True)
    assert re.match(r"^run_\d{8}_\d{6}_\d+$", manager.run_id)
    assert manager.run_dir.parent == logs_root.resolve()

    manager.log_pipeline("server_boot", {"model": "test-model"})
    manager.log_agent_turn(
        agent_id="chat_gini", status="completed", model="test-model",
        history_turns=2, iterations=1, chars=42,
        tool_calls=[{"tool": "read_project_file", "status": "done",
                     "arguments": "{}", "elapsed_ms": 12.5,
                     "output_preview": "ok"}])
    manager.log_rag_nlp("persona_memory_retrieval", {"used": True,
                                                     "reason": "retrieved",
                                                     "chunk_ids": ["c1"]})
    manager.log_experiment("experiment_start", {"run_id": "r1"})
    manager.write_user_note("milestone", ["tag-a"])
    manager.flush_manifest(force=True)

    for subsystem in telemetry.SUBSYSTEMS:
        path = manager.stream_path(subsystem)
        assert path.is_file(), subsystem
        rows = [json.loads(line) for line in
                path.read_text(encoding="utf-8").splitlines()]
        assert len(rows) == 1
        assert rows[0]["subsystem"] == subsystem
        assert rows[0]["run_id"] == manager.run_id

    manifest = json.loads(
        (manager.run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["event_counts"] == {name: 1 for name in
                                        telemetry.SUBSYSTEMS}
    assert manifest["byte_size"] > 0
    assert manifest["pid"] == manager.manifest.pid


def test_compact_json_and_secret_redaction(logs_root, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_supersecretvalue123456")
    manager = telemetry.init_run_telemetry(logs_root, force=True)
    manager.log_pipeline("redaction_probe", {
        "note": "sk-abcdefghijklmnop and hf_supersecretvalue123456",
        "authorization": "Bearer abcdefghijklmnop",
        "api_key": "TOPSECRET123456",
        "preview": "x" * 400,
    })
    raw = manager.stream_path("pipeline").read_text(encoding="utf-8").strip()
    # Compact serialization: no pretty-printing whitespace.
    assert raw.startswith('{"ts":"')
    assert '": ' not in raw
    assert "sk-abcdefghijklmnop" not in raw
    assert "hf_supersecretvalue123456" not in raw
    assert "Bearer abcdefghijklmnop" not in raw
    assert "TOPSECRET123456" not in raw
    assert "[REDACTED]" in raw
    record = json.loads(raw)
    assert record["data"]["note"].startswith("[REDACTED]")
    assert len(record["data"]["preview"]) <= 201  # capped with an ellipsis


def test_gzip_compression_and_transparent_inspection(logs_root):
    manager = telemetry.init_run_telemetry(logs_root, force=True)
    run_id = manager.run_id
    manager.log_pipeline("before_compress", {"n": 1})
    manager.log_agent_turn(agent_id="chat_gini", status="completed")
    manager.close()
    telemetry.shutdown_run_telemetry()

    result = telemetry.compress_runs([run_id], logs_root=logs_root)
    assert run_id in result["compressed"]
    run_dir = logs_root / run_id
    assert (run_dir / "pipeline.jsonl.gz").is_file()
    assert not (run_dir / "pipeline.jsonl").exists()
    with gzip.open(run_dir / "pipeline.jsonl.gz", "rt",
                   encoding="utf-8") as handle:
        assert json.loads(handle.readline())["event"] == "before_compress"

    rows = telemetry.read_events(run_id, "all", limit=10,
                                 logs_root=logs_root)
    assert {row["event"] for row in rows} >= {"before_compress",
                                              "agent_turn"}
    text = telemetry.export_events_text(run_id, "pipeline",
                                        logs_root=logs_root)
    assert "before_compress" in text


def test_retention_requires_both_size_and_age(logs_root):
    telemetry.init_run_telemetry(logs_root, force=True)
    now = time.time()

    # 51 MB but only 10 days old: size alone must not trigger.
    _make_run(logs_root, "run_20200101_000000_1001", age_days=10,
              size_bytes=51 * 1024 * 1024)
    status = compute_retention_status(logs_root, now_epoch=now)
    assert status.total_size_bytes >= status.threshold_bytes
    assert status.expired_runs == []
    assert status.triggered is False
    check_retention_policy(logs_root, now_epoch=now)  # no raise

    # Old but small: age alone must not trigger.
    telemetry.shutdown_run_telemetry()
    fresh_root = logs_root / "case-small"
    fresh_root.mkdir()
    telemetry.init_run_telemetry(fresh_root, force=True)
    _make_run(fresh_root, "run_20200101_000000_1002", age_days=21,
              size_bytes=1024 * 1024, now_epoch=now)
    status = compute_retention_status(fresh_root, now_epoch=now)
    assert status.expired_runs
    assert status.total_size_bytes < status.threshold_bytes
    assert status.triggered is False
    check_retention_policy(fresh_root, now_epoch=now)  # no raise

    # Both conditions: trigger and raise the typed exception.
    telemetry.shutdown_run_telemetry()
    trigger_root = logs_root / "case-both"
    trigger_root.mkdir()
    telemetry.init_run_telemetry(trigger_root, force=True)
    _make_run(trigger_root, "run_20200101_000000_1003", age_days=21,
              size_bytes=51 * 1024 * 1024, now_epoch=now)
    status = compute_retention_status(trigger_root, now_epoch=now)
    assert status.triggered is True
    assert status.expired_runs
    with pytest.raises(LogRetentionThresholdExceeded) as raised:
        check_retention_policy(trigger_root, now_epoch=now)
    assert raised.value.total_mb >= 50
    assert raised.value.expired_runs
    assert "Delete old files?" in raised.value.message


def test_retention_age_is_strictly_greater_than_twenty_days(logs_root):
    telemetry.init_run_telemetry(logs_root, force=True)
    now = time.time()
    _make_run(logs_root, "run_20200101_000000_1004",
              age_days=20.0, size_bytes=51 * 1024 * 1024,
              now_epoch=now)
    status = compute_retention_status(logs_root, now_epoch=now)
    assert status.expired_runs == []
    assert status.triggered is False


def test_inspect_write_compress_delete_controls(logs_root):
    manager = telemetry.init_run_telemetry(logs_root, force=True)
    manager.log_pipeline("visjs_initialized", {"engine": "Vis.js"})
    record = manager.write_user_note("user annotation", ["milestone", "tag"])
    assert record["event"] == "research_note"

    rows = telemetry.read_events("active", "research_notes", limit=5)
    assert rows[0]["data"]["note"] == "user annotation"
    assert rows[0]["data"]["tags"] == ["milestone", "tag"]
    assert telemetry.read_events("active", "all", query="visjs")
    assert not telemetry.read_events("active", "all", query="no-such-term")

    detail = telemetry.run_detail("active")
    assert detail["run_id"] == manager.run_id
    assert detail["streams"]["research_notes"]["size_bytes"] > 0

    # The live run must not be deleted.
    refused = telemetry.delete_runs([manager.run_id])
    assert refused["deleted"] == []
    assert "active" in refused["errors"][manager.run_id]

    telemetry.shutdown_run_telemetry()
    historical = _make_run(logs_root, "run_20200101_000000_1005",
                           age_days=30, size_bytes=4096)
    result = telemetry.delete_runs([historical.name], logs_root=logs_root)
    assert result["deleted"] == [historical.name]
    assert not historical.exists()


def test_write_user_note_attaches_or_creates_a_run(logs_root):
    # No manager and no run directory yet: the note creates a run.
    record = telemetry.write_user_note("standalone note", ["external"],
                                       logs_root=logs_root)
    assert record["subsystem"] == "research_notes"
    runs = telemetry.list_runs(logs_root)
    assert len(runs) == 1
    assert runs[0].run_id == record["run_id"]
    rows = telemetry.read_events(runs[0].run_id, "research_notes",
                                 logs_root=logs_root)
    assert rows[0]["data"]["note"] == "standalone note"


def test_rest_workbench_endpoints(logs_root):
    from fastapi.testclient import TestClient

    import app as app_module

    manager = telemetry.init_run_telemetry(logs_root, force=True)
    manager.log_pipeline("probe_event", {"x": 1})
    client = TestClient(app_module.app)

    listing = client.get("/api/telemetry/runs").json()
    assert listing["ok"] is True
    assert listing["active_run_id"] == manager.run_id
    assert listing["retention"]["threshold_mb"] == 50.0

    feed = client.get("/api/telemetry/events", params={
        "run_id": "active", "subsystem": "pipeline", "limit": 10,
        "query": "probe_event",
    }).json()
    assert feed["ok"] is True
    assert feed["events"][0]["event"] == "probe_event"

    written = client.post("/api/telemetry/notes", json={
        "note": "from the dock", "tags": ["ui"],
    }).json()
    assert written["ok"] is True
    assert written["record"]["data"]["tags"] == ["ui"]

    exported = client.get("/api/telemetry/export", params={
        "run_id": manager.run_id, "subsystem": "research_notes",
    })
    assert exported.status_code == 200
    assert "from the dock" in exported.text

    retention = client.get("/api/telemetry/retention").json()
    assert retention["ok"] is True
    assert retention["retention"]["triggered"] is False


def test_mcp_telemetry_tools(logs_root):
    from mcp_operator import server as operator

    manager = telemetry.init_run_telemetry(logs_root, force=True)
    manager.log_pipeline("mcp_probe", {"x": 2})

    inspected = json.loads(operator.inspect_telemetry_logs(
        run_id="active", subsystem="pipeline", limit=5, query="mcp_probe"))
    assert inspected["ok"] is True
    assert inspected["run_id"] == manager.run_id
    assert inspected["events"][0]["event"] == "mcp_probe"

    noted = json.loads(operator.write_telemetry_note(
        "mcp annotation", ["mcp"]))
    assert noted["ok"] is True
    assert noted["record"]["subsystem"] == "research_notes"

    status = json.loads(operator.check_log_retention_status())
    assert status["ok"] is True
    assert status["retention"]["threshold_bytes"] == 50 * 1024 * 1024
    assert status["retention"]["triggered"] is False

    refused = json.loads(operator.delete_telemetry_runs([manager.run_id]))
    assert refused["ok"] is False
    assert "active" in refused["errors"][manager.run_id]


def test_app_startup_creates_a_boot_run(logs_root):
    import app as app_module

    app_module._telemetry_startup()
    manager = telemetry.get_run_manager()
    assert manager is not None
    assert manager.log_root == logs_root.resolve()
    rows = telemetry.read_events("active", "pipeline", limit=10)
    events = {row["event"] for row in rows}
    assert {"server_boot", "visjs_initialized",
            "sparql_initialized"} <= events
    app_module._telemetry_shutdown()
