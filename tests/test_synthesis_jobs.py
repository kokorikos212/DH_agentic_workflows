"""Async synthesis jobs: immediate 202, persistence, progress and dedupe."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import pytest
from rdflib import Graph

import app as studio  # noqa: E402 — binds engine roots + loads talos_src
from talos_src.core.discourse_graph import plurals_integration as pi  # noqa: E402
from talos_src.core.plurals_runtime import BaseBackend, CompletionResult  # noqa: E402

TEXT = (
    "The government will fund public universities through the higher "
    "education budget. Article 14 requires an annual public audit of every "
    "university allocation."
)
BRIEF = {
    "genre": "statement",
    "root_issue": {
        "id": "Issue_UniversityFunding",
        "label": "Public University Funding",
        "question_text": "How should public universities be funded and audited?",
    },
    "actors": [{"id": "Person_Speaker", "label": "Unidentified Speaker"}],
    "addressees": [],
    "concepts": [
        {"id": "Concept_HigherEducation", "label": "Higher Education"},
        {"id": "Concept_PublicAudit", "label": "Public Audit"},
    ],
}
CLAIMS = {
    "claims": [{
        "turn": 1,
        "actor_id": "Person_Speaker",
        "position_id": "Pos_UniversityFunding",
        "label": "Fund public universities",
        "claim_text": "The government will fund public universities",
        "justification_weight": 0.8,
        "concept_ids": ["Concept_HigherEducation", "Concept_PublicAudit"],
        "evidence": [{
            "id": "Evidence_Article14",
            "label": "Article 14 audit requirement",
            "anchor_text": "Article 14 requires an annual public audit",
            "comment": "Article 14 requires an annual public audit",
        }],
        "policy_instruments": [],
        "target_values": [],
        "funding_sources": [],
    }]
}


class StatementBackend(BaseBackend):
    model = "async-test-model"

    def __init__(self, *, block_event: threading.Event | None = None,
                 started_event: threading.Event | None = None):
        self.block_event = block_event
        self.started_event = started_event
        self.calls: list[str] = []

    def complete(self, *, model=None, messages=None, **params):
        system = "\n".join(
            m["content"] for m in messages if m["role"] == "system")
        role = next(
            (name for name in ("issue_architect", "claim_extractor",
                               "relation_mapper")
             if f"<!-- role: {name} -->" in system), None)
        self.calls.append(role or "")
        if role == "issue_architect":
            if self.started_event is not None:
                self.started_event.set()
            if self.block_event is not None:
                assert self.block_event.wait(timeout=5)
            return CompletionResult(
                content=json.dumps(BRIEF), finish_reason="stop")
        if role == "claim_extractor":
            return CompletionResult(
                content=json.dumps(CLAIMS), finish_reason="stop")
        return CompletionResult(
            content='{"relations": []}', finish_reason="stop")


def _install_backend(monkeypatch, backend):
    monkeypatch.setattr(
        pi, "resolve_plurals_backend",
        lambda **kwargs: (backend, {
            "profile": "test", "provider": "test",
            "model": backend.model}),
    )
    monkeypatch.setattr(
        pi, "build_embedded_graph_html",
        lambda ttl: "<html><body>rendered</body></html>")


def _override_user(user_id: str):
    from talos_src.core.access import current_user

    studio.app.dependency_overrides[current_user] = lambda: user_id
    return current_user


def _pop_user(key):
    studio.app.dependency_overrides.pop(key, None)


def test_async_synthesis_returns_202_persists_artifacts_and_lists(
        tmp_path, monkeypatch, wait_for_synthesis):
    from fastapi.testclient import TestClient
    from talos_src.core.synthesis_jobs import jobs_dir

    monkeypatch.setenv("TALOS_SYNTHESIS_JOBS_DIR", str(tmp_path / "jobs"))
    backend = StatementBackend()
    _install_backend(monkeypatch, backend)
    key = _override_user("async-owner")
    try:
        client = TestClient(studio.app)
        started = time.perf_counter()
        response = client.post("/api/synthesize_graph", json={
            "text": TEXT,
            "project_id": "async-project",
            "engine": "plurals",
            "genre": "statement",
        })
        assert response.status_code == 202
        assert time.perf_counter() - started < 2.0
        submitted = response.json()
        job_id = submitted["job_id"]
        assert job_id.startswith("pg_")
        assert submitted["deduplicated"] is False
        assert submitted["status"] in {"pending", "running"}
        assert submitted["progress_step"]

        status = wait_for_synthesis(client, job_id)
        assert status["job_id"] == job_id
        assert status["audit_id"] == job_id
        assert status["status"] == "completed"
        assert status["ok"] is True
        assert status["progress_step"] == "completed"
        assert status["progress_label"] == "Graph ready"
        assert status["genre"] == "statement"
        assert status["engine"] == "plurals"
        assert status["ttl"] and "@prefix" in status["ttl"]
        assert status["html"] == "<html><body>rendered</body></html>"
        assert status["nodes"] and status["edges"]
        assert status["ttl_chars"] == len(status["ttl"])
        assert status["label"]

        graph = Graph()
        graph.parse(data=status["ttl"], format="turtle")

        directory = jobs_dir()
        assert (directory / f"{job_id}.json").is_file()
        assert (directory / f"{job_id}.result.json").is_file()
        assert (directory / f"{job_id}.ttl").is_file()
        assert (directory / f"{job_id}.html").is_file()
        assert (directory / f"{job_id}.ttl").read_text(encoding="utf-8") == status["ttl"]

        listing = client.get("/api/synthesis-jobs?status=completed").json()
        assert listing["ok"] is True
        assert [row["job_id"] for row in listing["jobs"]] == [job_id]
        row = listing["jobs"][0]
        assert row["status"] == "completed"
        assert row["node_count"] == len(status["nodes"])
        assert row["ttl_chars"] == len(status["ttl"])
        assert "ttl" not in row
    finally:
        _pop_user(key)


def test_duplicate_active_job_attaches_and_exposes_progress(
        tmp_path, monkeypatch, wait_for_synthesis):
    from fastapi.testclient import TestClient

    monkeypatch.setenv("TALOS_SYNTHESIS_JOBS_DIR", str(tmp_path / "jobs"))
    started = threading.Event()
    release = threading.Event()
    backend = StatementBackend(block_event=release, started_event=started)
    _install_backend(monkeypatch, backend)
    key = _override_user("dedupe-owner")
    try:
        client = TestClient(studio.app)
        payload = {
            "text": TEXT,
            "project_id": "dedupe-project",
            "engine": "plurals",
            "genre": "statement",
        }
        first = client.post("/api/synthesize_graph", json=payload)
        assert first.status_code == 202
        job_id = first.json()["job_id"]
        assert started.wait(timeout=5), "worker never started"

        running = client.get(f"/api/synthesis-status/{job_id}").json()
        assert running["status"] == "running"
        assert running["progress_step"] == "issue_brief"
        assert "issue brief" in running["progress_label"].lower()

        second = client.post("/api/synthesize_graph", json=payload)
        assert second.status_code == 202
        attached = second.json()
        assert attached["job_id"] == job_id
        assert attached["deduplicated"] is True

        release.set()
        completed = wait_for_synthesis(client, job_id)
        assert completed["status"] == "completed"
        assert backend.calls.count("issue_architect") == 1
    finally:
        release.set()
        _pop_user(key)


def test_job_status_and_list_are_owner_scoped(
        tmp_path, monkeypatch, wait_for_synthesis):
    from fastapi.testclient import TestClient

    monkeypatch.setenv("TALOS_SYNTHESIS_JOBS_DIR", str(tmp_path / "jobs"))
    backend = StatementBackend()
    _install_backend(monkeypatch, backend)
    key = _override_user("owner-a")
    try:
        client = TestClient(studio.app)
        response = client.post("/api/synthesize_graph", json={
            "text": TEXT,
            "project_id": "owner-project",
            "engine": "plurals",
            "genre": "statement",
        })
        job_id = response.json()["job_id"]
        assert wait_for_synthesis(client, job_id)["status"] == "completed"

        studio.app.dependency_overrides[key] = lambda: "owner-b"
        hidden = client.get(f"/api/synthesis-status/{job_id}")
        assert hidden.status_code == 404
        assert client.get("/api/synthesis-jobs").json()["jobs"] == []

        studio.app.dependency_overrides[key] = lambda: "owner-a"
        visible = client.get(f"/api/synthesis-status/{job_id}")
        assert visible.status_code == 200
        assert visible.json()["job_id"] == job_id
        jobs = client.get("/api/synthesis-jobs").json()["jobs"]
        assert [row["job_id"] for row in jobs] == [job_id]
    finally:
        _pop_user(key)


def test_stale_running_job_from_previous_process_is_marked_failed(
        tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    directory = tmp_path / "jobs"
    monkeypatch.setenv("TALOS_SYNTHESIS_JOBS_DIR", str(directory))
    directory.mkdir(parents=True, exist_ok=True)
    job_id = "pg_stale000001"
    (directory / f"{job_id}.json").write_text(json.dumps({
        "version": 1,
        "job_id": job_id,
        "audit_id": job_id,
        "user_id": "stale-owner",
        "project_id": "stale-project",
        "status": "running",
        "progress_step": "claim_bundle_chunk_1",
        "progress_label": "Extracting claims",
        "created_at": "2026-12-22T00:00:00Z",
        "updated_at": "2026-12-22T00:00:00Z",
        "worker_pid": 999999999,
        "text_chars": 10,
    }), encoding="utf-8")
    key = _override_user("stale-owner")
    try:
        client = TestClient(studio.app)
        response = client.get(f"/api/synthesis-status/{job_id}")
        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "failed"
        assert "Server restarted" in body["error"]
    finally:
        _pop_user(key)


def test_progress_event_mapping_names_pipeline_steps():
    from talos_src.core.synthesis_jobs import progress_for_event

    assert progress_for_event(
        "plurals_graph_stage_start", {"stage": "issue_brief"})[0] == "issue_brief"
    assert progress_for_event(
        "plurals_graph_chunk_start",
        {"chunk_index": 2, "chunk_total": 3}) == (
            "claim_bundle_chunk_2",
            "Extracting claims and evidence — chunk 2/3")
    assert progress_for_event(
        "plurals_graph_stage_start", {"stage": "relation_plan"})[0] == "relation_plan"
