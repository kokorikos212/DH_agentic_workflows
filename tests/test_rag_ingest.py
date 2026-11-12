"""JSON ingestion: agent targeting, merge semantics and the CLI contract.

The ingestion path is the one place an operator can write persona memory.
It validates before it touches a store, merges by default, and refuses a
targeted removal that matched nothing so a typo cannot look like success.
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
    agent_stances_path,
    agent_store_path,
    get_store,
    reset_stores,
)

DATA = Path(__file__).parent / "data" / "dummy_persona_stances.json"


@pytest.fixture(autouse=True)
def _close_stores():
    reset_stores()
    yield
    reset_stores()


def _project_root(tmp_path, monkeypatch):
    monkeypatch.setattr(dh_config, "project_root", tmp_path)
    return tmp_path


def _write_json(path: Path, items: list) -> Path:
    path.write_text(json.dumps(items), encoding="utf-8")
    return path


def _item(chunk_id: str, agent_id: str = "alpha", *, text: str = "x",
          source: str | None = None) -> dict:
    item = {"chunk_id": chunk_id, "agent_id": agent_id, "topic": "Topic",
            "stance": "for", "text": text}
    if source is not None:
        item["metadata"] = {"source": source}
    return item


def _store(user_id: str, agent_id: str):
    return get_store(agent_store_path(user_id, agent_id))


def test_ingest_file_merges_and_stamps_source(tmp_path, monkeypatch):
    _project_root(tmp_path, monkeypatch)
    path = _write_json(tmp_path / "speech.json", [_item("alpha-01")])

    result = ingest_file(user_id="alice", path=path, source="speech-a")

    assert result["ok"] is True and result["mode"] == "merge"
    chunks = _store("alice", "alpha").list_chunks("alpha")
    assert chunks[0].metadata["source"] == "speech-a"
    stance = agent_stances_path("alice", "alpha") / "speech-a.json"
    assert stance.is_file()
    assert json.loads(stance.read_text(encoding="utf-8"))[0]["chunk_id"] == (
        "alpha-01")


def test_reingesting_source_b_preserves_source_a(tmp_path, monkeypatch):
    _project_root(tmp_path, monkeypatch)
    first = _write_json(tmp_path / "a.json", [_item("alpha-01")])
    second = _write_json(tmp_path / "b.json", [_item("alpha-02")])

    ingest_file(user_id="alice", path=first, source="a")
    ingest_file(user_id="alice", path=second, source="b")
    changed = _write_json(tmp_path / "a2.json",
                          [_item("alpha-01", text="updated")])
    ingest_file(user_id="alice", path=changed, source="a")

    chunks = {chunk.chunk_id: chunk
              for chunk in _store("alice", "alpha").list_chunks("alpha")}
    assert set(chunks) == {"alpha-01", "alpha-02"}
    assert chunks["alpha-01"].text == "updated"


def test_an_existing_source_is_never_overwritten(tmp_path, monkeypatch):
    _project_root(tmp_path, monkeypatch)
    path = _write_json(tmp_path / "a.json",
                       [_item("alpha-01", source="original")])

    ingest_file(user_id="alice", path=path, source="new")

    chunks = _store("alice", "alpha").list_chunks("alpha")
    assert chunks[0].metadata["source"] == "original"


def test_replace_targets_only_the_named_agent(tmp_path, monkeypatch):
    _project_root(tmp_path, monkeypatch)
    both = _write_json(tmp_path / "both.json", [_item("alpha-01"),
                                                _item("beta-01", "beta")])
    ingest_file(user_id="alice", path=both, source="base")
    replacement = _write_json(tmp_path / "new.json", [_item("alpha-09")])

    result = ingest_file(user_id="alice", path=replacement, mode="replace",
                         replace_agent_id="alpha", source="new")

    assert result["mode"] == "replace"
    assert [c.chunk_id for c in _store("alice", "alpha").list_chunks("alpha")] \
        == ["alpha-09"]
    assert [c.chunk_id for c in _store("alice", "beta").list_chunks("beta")] \
        == ["beta-01"]


def test_replace_requires_an_agent_id(tmp_path, monkeypatch):
    _project_root(tmp_path, monkeypatch)
    path = _write_json(tmp_path / "a.json", [_item("alpha-01")])

    with pytest.raises(IngestError, match="agent_id"):
        ingest_file(user_id="alice", path=path, mode="replace")


def test_duplicate_chunk_ids_abort_before_writing(tmp_path, monkeypatch):
    _project_root(tmp_path, monkeypatch)
    bad = _write_json(tmp_path / "bad.json",
                      [_item("alpha-01"), _item("alpha-01")])

    with pytest.raises(IngestError, match="duplicate"):
        ingest_file(user_id="alice", path=bad)

    assert not agent_store_path("alice", "alpha").exists()


def test_main_merges_and_prints_json(tmp_path, monkeypatch, capsys):
    _project_root(tmp_path, monkeypatch)
    path = _write_json(tmp_path / "a.json", [_item("alpha-01")])

    code = main(["--user", "alice", "--file", str(path), "--source", "a"])

    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True and payload["mode"] == "merge"
    assert payload["chunks"] == 1


def test_main_remove_source_removes_and_reports(tmp_path, monkeypatch, capsys):
    _project_root(tmp_path, monkeypatch)
    path = _write_json(tmp_path / "a.json", [_item("alpha-01")])
    ingest_file(user_id="alice", path=path, source="a")
    capsys.readouterr()

    code = main(["--user", "alice", "--agent-id", "alpha",
                 "--remove-source", "a"])

    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["mode"] == "remove_source" and payload["removed"] == 1
    assert _store("alice", "alpha").list_chunks("alpha") == []


def test_remove_source_with_zero_matches_refuses(tmp_path, monkeypatch, capsys):
    _project_root(tmp_path, monkeypatch)

    code = main(["--user", "alice", "--agent-id", "alpha",
                 "--remove-source", "nope"])

    assert code == 2
    payload = json.loads(capsys.readouterr().out)
    assert "matched 0" in payload["error"]


def test_remove_source_requires_agent_id(tmp_path, monkeypatch, capsys):
    _project_root(tmp_path, monkeypatch)

    code = main(["--user", "alice", "--remove-source", "speech-a"])

    assert code == 2
    assert "agent_id" in json.loads(capsys.readouterr().out)["error"]


def test_remove_chunk_targets_one_record(tmp_path, monkeypatch, capsys):
    _project_root(tmp_path, monkeypatch)
    path = _write_json(tmp_path / "a.json",
                       [_item("alpha-01"), _item("alpha-02")])
    ingest_file(user_id="alice", path=path, source="a")
    capsys.readouterr()

    code = main(["--user", "alice", "--agent-id", "alpha",
                 "--remove-chunk", "alpha-01"])

    assert code == 0
    assert json.loads(capsys.readouterr().out)["removed"] == 1
    assert [c.chunk_id for c in _store("alice", "alpha").list_chunks("alpha")] \
        == ["alpha-02"]


def test_project_flag_is_accepted_and_reported_as_ignored(
        tmp_path, monkeypatch, capsys):
    _project_root(tmp_path, monkeypatch)
    path = _write_json(tmp_path / "a.json", [_item("alpha-01")])

    code = main(["--user", "alice", "--project", "thesis",
                 "--file", str(path), "--source", "a"])

    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert "ignored" in payload["warning"]


def test_main_refuses_a_missing_file(tmp_path, monkeypatch, capsys):
    _project_root(tmp_path, monkeypatch)

    code = main(["--user", "alice", "--file", str(tmp_path / "absent.json")])

    assert code == 2
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is False
    assert "not found" in payload["error"]


def test_main_refuses_two_removal_modes(tmp_path, monkeypatch, capsys):
    _project_root(tmp_path, monkeypatch)

    code = main(["--user", "alice", "--agent-id", "alpha",
                 "--remove-source", "a", "--remove-chunk", "alpha-01"])

    assert code == 2
    assert "one removal" in json.loads(capsys.readouterr().out)["error"]
