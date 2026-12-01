"""Saved deliberation runs: project-wide listing and log-browser detail.

Every test drives the real FastAPI app over a real temporary vault. The
backfill test runs the real deliberation engine with live scoring off and
then reads the run through the detail endpoint, so the snapshot it sees is
the local analysis of that run's own artifacts.
"""

import json
import sys
from pathlib import Path

import openai
import pytest
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402,F401 — binds talos_src and the engine roots

from app import app as fastapi_app  # noqa: E402
from talos_src.core.deliberation.engine import run_deliberation  # noqa: E402
from talos_src.core.deliberation.types import DeliberationOptions  # noqa: E402
from talos_src.core.rag.vector_store import reset_stores  # noqa: E402
from tests.deliberation_stub import LoopbackServer  # noqa: E402
from tests.test_apopsis_bridge import (  # noqa: E402
    _active_reply,
    _observer_reply,
    _seed_memory,
)
from tests.test_deliberation_engine import (  # noqa: E402
    SCHEME_REL,
    _configure_engine,
    _seed_vault,
)

CLIENT = TestClient(fastapi_app)
LIST_URL = "/api/discourse/deliberation/debate-runs"
DETAIL_URL = "/api/discourse/deliberation/debate-run"
SCHEME_DIR = Path("04_Workflows") / "parliamentary_deliberation"


@pytest.fixture(autouse=True)
def _env(tmp_path, monkeypatch):
    monkeypatch.setenv("TALOS_RAG_ENABLED", "true")
    monkeypatch.setenv("TALOS_RAG_MIN_SCORE", "0.0")
    monkeypatch.setenv("TALOS_RAG_MIN_TOKEN_CAPITAL", "0")
    monkeypatch.delenv("APOPSIS_BASE_URL", raising=False)
    _configure_engine(tmp_path, monkeypatch)
    yield
    reset_stores()


def _vault(tmp_path: Path) -> Path:
    return (tmp_path / "data" / "users" / "alice" / "projects" / "thesis"
            / "Verse" / "02.research_vault")


def _runs_dir(vault: Path) -> Path:
    return vault / SCHEME_DIR / "runs"


def _manifest(
    run_id: str,
    *,
    status: str = "completed",
    started_at: str = "2026-11-27T10:00:00Z",
    turns: int = 2,
) -> dict:
    agents = [
        {"agent_id": "Habermas", "label": "Jürgen Habermas", "role": "speaker"},
        {
            "agent_id": "Wittgenstein",
            "label": "Ludwig Wittgenstein",
            "role": "observer",
        },
    ]
    return {
        "run_id": run_id,
        "status": status,
        "topic": "Legitimacy?",
        "options": {},
        "roster": {
            "participants": ["Habermas", "Wittgenstein"],
            "observers": ["Wittgenstein"],
            "agents": agents,
            "skipped": [],
        },
        "scheme": {
            "path": SCHEME_REL,
            "sha256": "0" * 64,
            "turns": [
                {
                    "index": 1,
                    "speaker": "Habermas",
                    "move": "Initial Stance",
                    "target_concept": "Legitimacy",
                    "ontology_hint": "ibis:Position",
                },
                {
                    "index": 2,
                    "speaker": "Wittgenstein",
                    "move": "Rebuttal",
                    "target_concept": "Rule Following",
                    "ontology_hint": "ibis:respondsTo",
                },
            ][:turns],
        },
        "artifacts": {
            "canvas": "conversation.canvas",
            "transcript": "conversation.md",
            "graph": "conversation.ttl",
            "timings": "timings.json",
            "agents": "agents",
        },
        "started_at": started_at,
        "finished_at": (
            "2026-11-27T10:01:00Z"
            if status in ("completed", "stopped", "failed") else None),
        "turns_completed": turns,
        "timing": {"turns": [], "summary": {}},
        "warnings": ["one warning"],
    }


def _snapshot() -> dict:
    return {
        "stage": 2,
        "issue": {"key": "issue:fixture", "label": "Legitimacy?"},
        "roster": {
            "participants": ["Habermas", "Wittgenstein"],
            "observers": ["Wittgenstein"],
            "agents": [
                {
                    "agent_id": "Habermas",
                    "label": "Jürgen Habermas",
                    "role": "speaker",
                },
            ],
        },
        "positions": [{
            "key": "position:fixture:001",
            "turn_index": 1,
            "agent_id": "Habermas",
            "speaker": "Jürgen Habermas",
            "claim": "A deliberative claim.",
            "target_concept": "Legitimacy",
            "targets": ["topic"],
            "acceptance": 0.7,
            "quality": 0.6,
            "aspects": {},
            "score_source": "local",
        }],
        "arguments": [],
        "votes": [],
        "metrics": {},
        "aspect_breakdown": {},
        "stance_clusters": {},
        "acceptance_mean": 0.7,
        "quality_mean": 0.6,
        "scored_positions": 1,
        "unmatched": [],
        "source": "local",
    }


def _write_run(
    vault: Path,
    run_id: str,
    *,
    snapshot: bool = True,
    started_at: str = "2026-11-27T10:00:00Z",
) -> Path:
    folder = _runs_dir(vault) / run_id
    folder.mkdir(parents=True)
    (folder / "run.json").write_text(
        json.dumps(_manifest(run_id, started_at=started_at)),
        encoding="utf-8")
    (folder / "conversation.md").write_text(
        "# Fixture transcript\n\nThe debate happened.\n", encoding="utf-8")
    (folder / "timings.json").write_text(
        json.dumps({"turns": [
            {"turn": 1, "agent_id": "Habermas", "turn_total_ms": 12.5},
        ]}),
        encoding="utf-8")
    if snapshot:
        (folder / "apopsis_snapshot.json").write_text(
            json.dumps(_snapshot()), encoding="utf-8")
    return folder


def _run_rel(folder: Path, vault: Path) -> str:
    return folder.relative_to(vault).as_posix()


def _get_list(**overrides):
    params = {"user_id": "alice", "project_id": "thesis"}
    params.update(overrides)
    return CLIENT.get(LIST_URL, params=params)


def _get_detail(run_dir: str, **overrides):
    params = {
        "user_id": "alice", "project_id": "thesis", "run_dir": run_dir,
    }
    params.update(overrides)
    return CLIENT.get(DETAIL_URL, params=params)


def _assert_uncached(response):
    assert response.headers.get("cache-control") == "no-store"


# ── list ───────────────────────────────────────────────────────────────────

def test_lists_every_run_newest_first(tmp_path):
    vault = _vault(tmp_path)
    older = _write_run(
        vault, "20261127-100000-aaaaaa",
        started_at="2026-11-27T10:00:00Z")
    newer = _write_run(
        vault, "20261127-120000-bbbbbb", snapshot=False,
        started_at="2026-11-27T12:00:00Z")

    response = _get_list()
    _assert_uncached(response)
    payload = response.json()
    assert payload["ok"] is True, payload
    assert [row["run_id"] for row in payload["runs"]] == [
        newer.name, older.name]

    first = payload["runs"][0]
    assert first["run_dir"] == _run_rel(newer, vault)
    assert first["topic"] == "Legitimacy?"
    assert first["status"] == "completed"
    assert first["turns"] == 2
    assert first["agents"] == 2
    assert first["has_snapshot"] is False
    assert first["acceptance_mean"] is None
    assert first["scheme"] == SCHEME_REL
    assert first["warnings"] == 1
    assert str(tmp_path) not in response.text

    stored = payload["runs"][1]
    assert stored["has_snapshot"] is True
    assert stored["acceptance_mean"] == pytest.approx(0.7)
    assert stored["quality_mean"] == pytest.approx(0.6)
    assert stored["scored_positions"] == 1


@pytest.mark.parametrize("field", ["user_id", "project_id"])
def test_list_requires_identity(field, tmp_path):
    _write_run(_vault(tmp_path), "20261127-100000-aaaaaa")
    response = _get_list(**{field: ""})
    _assert_uncached(response)
    payload = response.json()
    assert payload["ok"] is False
    assert field in payload["error"]


def test_list_skips_malformed_and_symlinked_runs(tmp_path):
    vault = _vault(tmp_path)
    good = _write_run(vault, "20261127-100000-aaaaaa")
    broken = _runs_dir(vault) / "20261127-110000-bbbbbb"
    broken.mkdir(parents=True)
    (broken / "run.json").write_text("{not json", encoding="utf-8")

    outside = tmp_path / "outside-run"
    outside.mkdir()
    (outside / "run.json").write_text(
        json.dumps(_manifest("outside")), encoding="utf-8")
    link = _runs_dir(vault) / "20261127-120000-cccccc"
    link.symlink_to(outside, target_is_directory=True)

    payload = _get_list().json()
    assert payload["ok"] is True, payload
    assert [row["run_dir"] for row in payload["runs"]] == [
        _run_rel(good, vault)]


# ── detail ─────────────────────────────────────────────────────────────────

def test_detail_returns_transcript_snapshot_turns_and_sanitized_receipt(tmp_path):
    vault = _vault(tmp_path)
    folder = _write_run(vault, "20261127-100000-aaaaaa")
    (folder / "apopsis_receipt.json").write_text(json.dumps({
        "version": "apopsis-client-v0",
        "run_id": "20261127-100000-aaaaaa",
        "transport": "http",
        "import_id": "import-1",
        "base_url": "http://127.0.0.1:9999/",
        "idempotency_key": "secret-key",
        "payload_sha256": "secret-hash",
        "status": "scored",
        "positions": {},
        "warnings": [],
    }), encoding="utf-8")

    response = _get_detail(_run_rel(folder, vault))
    _assert_uncached(response)
    payload = response.json()
    assert payload["ok"] is True, payload
    assert payload["kind"] == "debate-run"
    assert payload["path"] == _run_rel(folder, vault)
    assert payload["raw"].startswith("# Fixture transcript")
    assert payload["memory"] == []
    assert payload["memory_available"] is False
    assert payload["experiment_id"] == "20261127-100000-aaaaaa"
    assert payload["runs"][0]["turns"][0]["index"] == 1
    assert payload["runs"][0]["turns"][0]["ms"] == pytest.approx(12.5)
    assert payload["apopsis"]["snapshot"]["positions"][0]["turn_index"] == 1
    assert payload["debate"]["snapshot_source"] == "local"
    assert payload["debate"]["turn_count"] == 1
    assert payload["debate"]["agent_count"] == 2
    assert payload["debate"]["warnings"] == ["one warning"]

    assert "base_url" not in response.text
    assert "idempotency" not in response.text
    assert "payload_sha256" not in response.text
    assert "secret-key" not in response.text
    assert "secret-hash" not in response.text
    assert str(tmp_path) not in response.text


@pytest.mark.parametrize("run_dir", [
    "../outside",
    "/etc",
    "04_Workflows/parliamentary_deliberation/Habermas.md",
])
def test_detail_refuses_paths_outside_a_run_folder(run_dir, tmp_path):
    _write_run(_vault(tmp_path), "20261127-100000-aaaaaa")
    response = _get_detail(run_dir)
    _assert_uncached(response)
    payload = response.json()
    assert payload["ok"] is False
    assert "error" in payload


def test_detail_refuses_a_symlinked_run_folder(tmp_path):
    vault = _vault(tmp_path)
    outside = tmp_path / "outside-run"
    outside.mkdir()
    (outside / "run.json").write_text(
        json.dumps(_manifest("outside")), encoding="utf-8")
    link = _runs_dir(vault) / "20261127-120000-cccccc"
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(outside, target_is_directory=True)

    payload = _get_detail(
        _run_rel(link, vault)).json()
    assert payload["ok"] is False
    assert "error" in payload


@pytest.mark.parametrize("field", ["user_id", "project_id", "run_dir"])
def test_detail_requires_identity(field, tmp_path):
    folder = _write_run(_vault(tmp_path), "20261127-100000-aaaaaa")
    params = {
        "user_id": "alice", "project_id": "thesis",
        "run_dir": _run_rel(folder, _vault(tmp_path)),
    }
    params[field] = ""
    response = CLIENT.get(DETAIL_URL, params=params)
    _assert_uncached(response)
    payload = response.json()
    assert payload["ok"] is False
    assert field in payload["error"]


# ── backfill ───────────────────────────────────────────────────────────────

def test_detail_backfills_a_snapshot_for_a_live_off_run(tmp_path):
    vault = _vault(tmp_path)
    _seed_memory("Habermas")
    _seed_vault(tmp_path, turns=2)
    with LoopbackServer() as stub:
        stub.state.active_reply = _active_reply
        stub.state.observer_reply = _observer_reply
        client = openai.OpenAI(api_key="loopback", base_url=stub.base_url)
        events = list(run_deliberation(
            user_id="alice", project_id="thesis", topic="Legitimacy?",
            scheme=SCHEME_REL, max_chars=100, client=client,
            options=DeliberationOptions(
                memory_enabled=True, apopsis_live=False),
            live_apopsis=None))
    start = events[0]
    assert start["type"] == "start"
    folder = vault / start["run_dir"]
    assert not (folder / "apopsis_snapshot.json").exists()

    response = _get_detail(start["run_dir"])
    _assert_uncached(response)
    payload = response.json()
    assert payload["ok"] is True, payload
    assert payload["kind"] == "debate-run"
    assert payload["apopsis"]["snapshot"]["positions"]
    assert payload["apopsis"]["snapshot"]["metrics"]
    assert (folder / "apopsis_snapshot.json").is_file()
    assert str(tmp_path) not in response.text
