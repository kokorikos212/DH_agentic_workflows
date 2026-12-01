"""Read-only user-database file explorer endpoints."""

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402,F401 — binds talos_src

from fastapi.testclient import TestClient  # noqa: E402
from app import app as fastapi_app  # noqa: E402

CLIENT = TestClient(fastapi_app)
USER_ID = "user_files_api_test"


@pytest.fixture
def user_db():
    from src.auth import USERS_DIR

    root = Path(USERS_DIR) / USER_ID
    (root / "agents" / "demo").mkdir(parents=True, exist_ok=True)
    (root / "documents").mkdir(parents=True, exist_ok=True)
    (root / "projects" / "demo" / "databases").mkdir(
        parents=True, exist_ok=True)
    (root / "agents" / "demo" / "agent.md").write_text(
        "# Demo agent\n\nA read-only preview.\n", encoding="utf-8")
    (root / "documents" / "transcript.memory.jsonl").write_text(
        '{"agent_id":"demo"}\n', encoding="utf-8")
    (root / ".credentials.json").write_text(
        '{"password":"secret"}\n', encoding="utf-8")
    (root / "settings.json").write_text(
        '{"LLM_API_KEY":"secret"}\n', encoding="utf-8")
    (root / "projects" / "demo" / "databases" / "demo.db").write_bytes(
        b"SQLite format 3\x00demo")
    return root


def _list(rel_path=""):
    return CLIENT.get("/api/user/files", params={
        "user_id": USER_ID, "rel_path": rel_path})


def test_lists_user_database_without_credentials(user_db):
    response = _list()
    assert response.status_code == 200
    payload = response.json()
    assert payload["ok"] is True
    assert payload["root_label"] == f"data/users/{USER_ID}"
    names = {row["name"] for row in payload["entries"]}
    assert {"agents", "documents", "projects"}.issubset(names)
    assert ".credentials.json" not in names
    assert "settings.json" not in names
    assert "escape.txt" not in names
    # Directories sort before files.
    kinds = [row["kind"] for row in payload["entries"]]
    assert kinds == sorted(kinds, key=lambda kind: kind != "directory")


def test_navigates_and_previews_a_text_file(user_db):
    listing = _list("agents/demo").json()
    assert listing["ok"] is True
    assert listing["parent"] == "agents"
    assert any(row["name"] == "agent.md" for row in listing["entries"])

    response = CLIENT.get("/api/user/files/read", params={
        "user_id": USER_ID, "rel_path": "agents/demo/agent.md"})
    payload = response.json()
    assert payload["ok"] is True
    assert "read-only preview" in payload["content"]
    assert payload["binary"] is False


def test_private_credential_files_are_refused(user_db):
    for rel_path in (".credentials.json", "settings.json"):
        listing = _list(rel_path)
        assert listing.json()["ok"] is False
        read = CLIENT.get("/api/user/files/read", params={
            "user_id": USER_ID, "rel_path": rel_path})
        assert read.json()["ok"] is False
        download = CLIENT.get("/api/user/files/download", params={
            "user_id": USER_ID, "rel_path": rel_path})
        assert download.status_code == 404


def test_traversal_is_refused(user_db):
    traversal = _list("../")
    assert traversal.json()["ok"] is False


def test_symlink_escape_is_refused(user_db):
    outside = user_db.parent / "outside-user-files.txt"
    outside.write_text("outside", encoding="utf-8")
    try:
        (user_db / "escape.txt").symlink_to(outside)
    except OSError:
        pytest.skip("symlinks unavailable on this filesystem")
    listing = _list()
    names = {row["name"] for row in listing.json()["entries"]}
    assert "escape.txt" not in names
    read = CLIENT.get("/api/user/files/read", params={
        "user_id": USER_ID, "rel_path": "escape.txt"})
    assert read.json()["ok"] is False


def test_binary_preview_and_download(user_db):
    preview = CLIENT.get("/api/user/files/read", params={
        "user_id": USER_ID,
        "rel_path": "projects/demo/databases/demo.db"})
    payload = preview.json()
    assert payload["ok"] is True
    assert payload["binary"] is True
    assert payload["content"] == ""

    download = CLIENT.get("/api/user/files/download", params={
        "user_id": USER_ID,
        "rel_path": "projects/demo/databases/demo.db"})
    assert download.status_code == 200
    assert download.content.startswith(b"SQLite format 3")


def test_unknown_user_is_reported(user_db):
    response = CLIENT.get("/api/user/files", params={
        "user_id": "no_such_user_database"})
    payload = response.json()
    assert payload["ok"] is False
    assert "not found" in payload["error"]
