"""JSON ingestion: validation, idempotency, and the CLI contract.

The ingestion path is the one place an operator can write persona memory, so
it validates before it touches the store: a duplicate ``chunk_id`` or a bad
entry must fail before anything is deleted or inserted.
"""

import json
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402,F401 — binds talos_src

from src.config import config as dh_config  # noqa: E402
from talos_src.core.rag.ingest import (  # noqa: E402
    IngestError,
    ingest_file,
    main,
)
from talos_src.core.rag.vector_store import (  # noqa: E402
    get_store,
    rag_store_path,
    reset_stores,
)

DATA = Path(__file__).parent / "data" / "dummy_persona_stances.json"


@pytest.fixture(autouse=True)
def _close_stores():
    yield
    reset_stores()


def _project_root(tmp_path, monkeypatch):
    monkeypatch.setattr(dh_config, "project_root", tmp_path)
    return tmp_path


def test_ingest_file_writes_each_agent_once(tmp_path, monkeypatch):
    _project_root(tmp_path, monkeypatch)

    counts = ingest_file(user_id="alice", project_id="thesis", path=DATA)

    assert counts == {"dr_eleanor_vance": 4, "test_agent_b": 4}
    assert get_store(rag_store_path("alice", "thesis")).count() == 8


def test_ingest_is_idempotent(tmp_path, monkeypatch):
    _project_root(tmp_path, monkeypatch)

    ingest_file(user_id="alice", project_id="thesis", path=DATA)
    ingest_file(user_id="alice", project_id="thesis", path=DATA)

    assert get_store(rag_store_path("alice", "thesis")).count() == 8


def test_duplicate_chunk_ids_abort_before_writing(tmp_path, monkeypatch):
    _project_root(tmp_path, monkeypatch)
    bad = tmp_path / "bad.json"
    items = json.loads(DATA.read_text(encoding="utf-8"))
    bad.write_text(json.dumps([items[0], items[0]]), encoding="utf-8")

    with pytest.raises(IngestError, match="vance-edu-01"):
        ingest_file(user_id="alice", project_id="thesis", path=bad)

    assert get_store(rag_store_path("alice", "thesis")).count() == 0


def test_main_prints_json_and_exits_zero(tmp_path, monkeypatch, capsys):
    _project_root(tmp_path, monkeypatch)

    code = main(["--user", "alice", "--project", "thesis",
                 "--file", str(DATA)])

    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["total"] == 8
    assert payload["agents"] == {"dr_eleanor_vance": 4, "test_agent_b": 4}


def test_main_refuses_a_missing_file(tmp_path, monkeypatch, capsys):
    _project_root(tmp_path, monkeypatch)

    code = main(["--user", "alice", "--project", "thesis",
                 "--file", str(tmp_path / "absent.json")])

    assert code == 2
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is False
    assert "not found" in payload["error"]
