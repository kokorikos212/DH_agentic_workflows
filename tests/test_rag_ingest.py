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
    MAX_INGEST_CHUNK_CHARS,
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


def test_an_oversized_chunk_is_truncated_instead_of_embedded_whole(
        tmp_path, monkeypatch):
    """A malformed 50k-char chunk must not make the embedder allocate GiBs.

    The payload builder targets ~2.5k characters, but a few exports carry a
    whole speech in one chunk; the local embedder tried a 40 GiB tensor on
    one.  The record and its citable id survive, with the source length
    recorded in metadata.
    """
    _project_root(tmp_path, monkeypatch)
    text = "λ" * (MAX_INGEST_CHUNK_CHARS + 5000)
    path = _write_json(tmp_path / "speech.json",
                       [_item("alpha-long", text=text)])

    result = ingest_file(user_id="alice", path=path, source="speech-a")

    assert result["ok"] is True
    stored = _store("alice", "alpha").list_chunks("alpha")[0]
    assert len(stored.text) == MAX_INGEST_CHUNK_CHARS
    assert stored.metadata["ingest_truncated_from_chars"] == len(text)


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


def test_merge_keeps_archived_records_outside_the_submitted_batch(
        tmp_path, monkeypatch):
    """The archive is the recovery source: merging must not drop earlier records."""
    _project_root(tmp_path, monkeypatch)
    first = _write_json(tmp_path / "first.json", [_item("alpha-01")])
    second = _write_json(tmp_path / "second.json", [_item("alpha-02")])
    ingest_file(user_id="alice", path=first, source="a")
    ingest_file(user_id="alice", path=second, source="a")

    stance = json.loads(
        (agent_stances_path("alice", "alpha") / "a.json")
        .read_text(encoding="utf-8"))
    assert [record["chunk_id"] for record in stance] == [
        "alpha-01", "alpha-02"]
    assert len(_store("alice", "alpha").list_chunks("alpha")) == 2


def test_remove_source_prunes_the_archived_records(tmp_path, monkeypatch,
                                                   capsys):
    """A removed source must not come back when the archive is re-ingested."""
    _project_root(tmp_path, monkeypatch)
    a = _write_json(tmp_path / "a.json",
                    [_item("alpha-01"), _item("alpha-02")])
    b = _write_json(tmp_path / "b.json", [_item("alpha-03")])
    ingest_file(user_id="alice", path=a, source="a")
    ingest_file(user_id="alice", path=b, source="b")
    capsys.readouterr()

    code = main(["--user", "alice", "--agent-id", "alpha",
                 "--remove-source", "a"])

    assert code == 0
    folder = agent_stances_path("alice", "alpha")
    assert not (folder / "a.json").exists()
    kept = json.loads((folder / "b.json").read_text(encoding="utf-8"))
    assert [record["chunk_id"] for record in kept] == ["alpha-03"]


def test_remove_chunk_prunes_the_archived_record(tmp_path, monkeypatch,
                                                 capsys):
    _project_root(tmp_path, monkeypatch)
    path = _write_json(tmp_path / "a.json",
                       [_item("alpha-01"), _item("alpha-02")])
    ingest_file(user_id="alice", path=path, source="a")
    capsys.readouterr()

    code = main(["--user", "alice", "--agent-id", "alpha",
                 "--remove-chunk", "alpha-01"])

    assert code == 0
    stance = json.loads(
        (agent_stances_path("alice", "alpha") / "a.json")
        .read_text(encoding="utf-8"))
    assert [record["chunk_id"] for record in stance] == ["alpha-02"]


def test_progress_callback_reports_each_embedded_batch(tmp_path, monkeypatch):
    _project_root(tmp_path, monkeypatch)
    path = _write_json(
        tmp_path / "a.json",
        [_item(f"alpha-{index:02d}") for index in range(1, 6)])
    events = []

    ingest_file(user_id="alice", path=path, source="a", batch_size=2,
                progress=lambda agent, done, total: events.append(
                    (agent, done, total)))

    assert events == [("alpha", 2, 5), ("alpha", 4, 5),
                      ("alpha", 5, 5)]


def test_replace_clears_the_agents_other_source_archives(tmp_path, monkeypatch):
    """A replaced store no longer holds the other sources, so neither does its folder."""
    _project_root(tmp_path, monkeypatch)
    a = _write_json(tmp_path / "a.json", [_item("alpha-01")])
    b = _write_json(tmp_path / "b.json", [_item("alpha-02")])
    ingest_file(user_id="alice", path=a, source="a")
    ingest_file(user_id="alice", path=b, source="b")
    replacement = _write_json(tmp_path / "new.json", [_item("alpha-09")])

    ingest_file(user_id="alice", path=replacement, mode="replace",
                replace_agent_id="alpha", source="new")

    folder = agent_stances_path("alice", "alpha")
    assert sorted(path.name for path in folder.glob("*.json")) == ["new.json"]


def test_distinct_sources_never_share_one_archive_file(tmp_path, monkeypatch):
    _project_root(tmp_path, monkeypatch)
    slash = _write_json(tmp_path / "slash.json", [_item("alpha-01")])
    underscore = _write_json(tmp_path / "underscore.json", [_item("alpha-02")])

    ingest_file(user_id="alice", path=slash, source="a/b")
    ingest_file(user_id="alice", path=underscore, source="a_b")

    folder = agent_stances_path("alice", "alpha")
    assert len(list(folder.glob("*.json"))) == 2
    assert {chunk.chunk_id
            for chunk in _store("alice", "alpha").list_chunks("alpha")} == {
        "alpha-01", "alpha-02"}


def test_main_refuses_replace_beside_a_removal(tmp_path, monkeypatch, capsys):
    _project_root(tmp_path, monkeypatch)
    path = _write_json(tmp_path / "a.json", [_item("alpha-01")])
    ingest_file(user_id="alice", path=path, source="a")
    capsys.readouterr()

    code = main(["--user", "alice", "--agent-id", "alpha",
                 "--remove-source", "a", "--replace-agent", "alpha"])

    assert code == 2
    assert "replace" in json.loads(capsys.readouterr().out)["error"]
    assert [chunk.chunk_id
            for chunk in _store("alice", "alpha").list_chunks("alpha")] == [
        "alpha-01"]
