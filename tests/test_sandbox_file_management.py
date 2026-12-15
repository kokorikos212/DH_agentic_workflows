"""On-demand sandbox files: empty projects, create/write, delete, guards.

The Studio no longer scaffolds a per-user or per-project folder skeleton.
Users create and delete exactly the files and folders they need through the
``/api/files/{write,mkdir,delete}`` endpoints (driven by the GUI explorer).
"""

import shutil

import pytest
from starlette.testclient import TestClient

import app  # noqa: E402 — binds engine roots + loads talos_src
from src.config import config, resolve_project_dir  # noqa: E402

client = TestClient(app.app)

USER_ID = "_fileman_user"
PROJECT_ID = "_fileman_proj"


@pytest.fixture(autouse=True)
def clean_sandbox():
    shutil.rmtree(config.project_root / "data" / "users" / USER_ID,
                  ignore_errors=True)
    yield
    shutil.rmtree(config.project_root / "data" / "users" / USER_ID,
                  ignore_errors=True)


def _post(action: str, **payload):
    body = {"user_id": USER_ID, "project_id": PROJECT_ID, **payload}
    return client.post(f"/api/files/{action}", json=body).json()


def _listing(rel_path: str = ""):
    res = client.get("/api/files", params={
        "user_id": USER_ID, "project_id": PROJECT_ID, "rel_path": rel_path})
    assert res.status_code == 200
    return res.json()


def test_listing_a_new_project_is_empty_and_creates_nothing():
    body = _listing()
    assert body["ok"] is True
    assert body["rows"] == []
    proj = resolve_project_dir(USER_ID, PROJECT_ID)
    assert not proj.exists()
    assert not (config.project_root / "data" / "users" / USER_ID).exists()


def test_write_creates_file_and_missing_parent_directories():
    res = _post("write", rel_path="notes/plan.md", content="# Plan\n")
    assert res["ok"] is True
    assert res["rel_path"] == "notes/plan.md"
    assert res["bytes"] == len("# Plan\n".encode("utf-8"))

    read = client.get("/api/files/read", params={
        "user_id": USER_ID, "project_id": PROJECT_ID,
        "rel_path": "notes/plan.md"}).json()
    assert read["ok"] is True
    assert read["content"] == "# Plan\n"

    root_names = [row[0] for row in _listing()["rows"]]
    assert root_names == ["notes"]
    child_names = [row[0] for row in _listing("notes")["rows"]]
    assert child_names == ["plan.md"]


def test_write_does_not_clobber_unless_overwrite_is_requested():
    assert _post("write", rel_path="report.md", content="first")["ok"] is True
    refused = _post("write", rel_path="report.md", content="second")
    assert refused["ok"] is False
    assert "already exists" in refused["error"]

    replaced = _post("write", rel_path="report.md", content="second",
                     overwrite=True)
    assert replaced["ok"] is True
    read = client.get("/api/files/read", params={
        "user_id": USER_ID, "project_id": PROJECT_ID,
        "rel_path": "report.md"}).json()
    assert read["content"] == "second"


def test_mkdir_creates_folder_and_rejects_duplicates():
    res = _post("mkdir", rel_path="data/raw")
    assert res["ok"] is True
    assert res["rel_path"] == "data/raw"
    assert (resolve_project_dir(USER_ID, PROJECT_ID) / "data" / "raw").is_dir()

    again = _post("mkdir", rel_path="data/raw")
    assert again["ok"] is False
    assert "already exists" in again["error"]


def test_delete_removes_files_and_directories_recursively():
    _post("write", rel_path="notes/a.md", content="a")
    _post("write", rel_path="notes/b.md", content="b")
    _post("write", rel_path="loose.md", content="loose")

    deleted_file = _post("delete", rel_path="loose.md")
    assert deleted_file["ok"] is True
    assert deleted_file["kind"] == "file"
    assert not (resolve_project_dir(USER_ID, PROJECT_ID) / "loose.md").exists()

    deleted_dir = _post("delete", rel_path="notes")
    assert deleted_dir["ok"] is True
    assert deleted_dir["kind"] == "directory"
    assert not (resolve_project_dir(USER_ID, PROJECT_ID) / "notes").exists()

    missing = _post("delete", rel_path="notes")
    assert missing["ok"] is False
    assert "No such file" in missing["error"]


def test_root_and_outside_paths_are_refused():
    for action, payload in [
        ("write", {"rel_path": ".", "content": "no"}),
        ("mkdir", {"rel_path": "."}),
        ("delete", {"rel_path": "."}),
        ("write", {"rel_path": "../escape.md", "content": "no"}),
        ("mkdir", {"rel_path": "/tmp/escape"}),
        ("delete", {"rel_path": "../../escape"}),
    ]:
        body = _post(action, **payload)
        assert body["ok"] is False, f"{action} {payload} unexpectedly succeeded"

    # A traversal in user_id cannot escape the users root either.
    body = client.post("/api/files/write", json={
        "user_id": "../other", "project_id": PROJECT_ID,
        "rel_path": "x.md", "content": "no"}).json()
    assert body["ok"] is False


def test_write_refuses_to_overwrite_a_directory():
    _post("mkdir", rel_path="folder")
    body = _post("write", rel_path="folder", content="no", overwrite=True)
    assert body["ok"] is False
    assert "directory" in body["error"]
