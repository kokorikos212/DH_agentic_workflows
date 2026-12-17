"""HTTP API for the Verse safe: status, upload, repository, mkdir, delete."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import app as app_module  # noqa: F401 — binds engine roots and loads talos_src

from talos_src.core.verse_audit import audit_log_path
from talos_src.core.verse_safe import safe_dir

CLIENT = TestClient(app_module.app)

PERSONA = """---
type: agent-workflow-node
agent_id: analyst_agent_01
title: Analyst
model: test-model
---
Analyse the sources.
"""

NOT_PERSONA = """---
type: note
title: Journal
---
Just a note.
"""

SECRET = "s" * 40


@pytest.fixture
def env(tmp_path, monkeypatch):
    from src import auth as dh_auth
    from src.config import config as dh_config

    monkeypatch.setattr(dh_config, "project_root", tmp_path)
    monkeypatch.setattr(dh_auth, "USERS_DIR", tmp_path / "data" / "users")
    monkeypatch.setenv("TALOS_LOGS_DIR", str(tmp_path / "logs"))
    monkeypatch.setenv("TALOS_SESSION_SECRET", SECRET)
    monkeypatch.setenv("TALOS_PUBLIC_MODE", "false")
    monkeypatch.delenv("TALOS_VERSE_SAFE_QUOTA_BYTES", raising=False)
    (tmp_path / "data" / "users" / "alice").mkdir(parents=True)
    from src.auth_keys import create_session_token

    headers = {
        "Authorization": f"Bearer {create_session_token('alice')}",
    }
    return tmp_path, headers


def _upload(headers, files, *, destination="", overwrite=None):
    data = {"paths": [path for path, _content in files]}
    if destination:
        data["destination"] = destination
    if overwrite is not None:
        data["overwrite"] = "true" if overwrite else "false"
    multipart = [
        ("files", (Path(path).name, content, "application/octet-stream"))
        for path, content in files
    ]
    return CLIENT.post(
        "/api/user/verse/upload", headers=headers, data=data, files=multipart)


def _audit_lines():
    path = audit_log_path()
    if not path.exists():
        return []
    return [json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines() if line]


def test_get_verse_creates_safe(env):
    root, headers = env
    response = CLIENT.get("/api/user/verse", headers=headers)
    assert response.status_code == 200
    payload = response.json()
    assert payload["ok"] is True
    assert payload["name"] == "alice_Verse"
    assert payload["rel_path"] == "alice_Verse"
    assert payload["used_bytes"] == 0
    assert payload["quota_bytes"] == 5 * 1024 ** 3
    assert payload["active_repository"] is None
    assert payload["repositories"] == []
    assert safe_dir("alice").is_dir()
    lines = _audit_lines()
    assert any(row["action"] == "verse.info" and row["user"] == "alice"
               for row in lines)


def test_upload_nested_folder_and_detected_repository(env):
    root, headers = env
    persona = PERSONA.encode("utf-8")
    journal = NOT_PERSONA.encode("utf-8")
    response = _upload(headers, [
        ("my_agents/prompts/analyst.md", persona),
        ("my_agents/notes/journal.md", journal),
    ])
    assert response.status_code == 200
    payload = response.json()
    assert payload["ok"] is True
    assert payload["uploaded"] == 2
    assert payload["bytes"] == len(persona) + len(journal)
    assert payload["used_bytes"] == payload["bytes"]
    assert payload["detected_repository"] == "my_agents"
    repos = {row["path"]: row for row in payload["repositories"]}
    assert repos["my_agents"]["persona_count"] == 1
    safe = safe_dir("alice")
    assert (safe / "my_agents" / "prompts" / "analyst.md").read_bytes() == persona
    assert (safe / "my_agents" / "notes" / "journal.md").read_bytes() == journal
    assert any(row["action"] == "verse.upload" and row["status"] == "ok"
               for row in _audit_lines())


def test_arbitrary_filenames_inside_safe_are_listed_and_readable(env):
    root, headers = env
    files = [
        ("stuff/.env", b"SECRET=1"),
        ("stuff/settings.json", b'{"api_keys":{"LLM_API_KEY":"k"}}'),
        ("stuff/.credentials.json", b'{"password":"x"}'),
        ("stuff/data.bin", b"\x00\x01\x02\xff"),
    ]
    assert _upload(headers, files).status_code == 200

    listing = CLIENT.get(
        "/api/user/files",
        params={"rel_path": "alice_Verse/stuff"},
        headers=headers).json()
    assert listing["ok"] is True
    names = {row["name"] for row in listing["entries"]}
    assert names == {".env", "settings.json", ".credentials.json", "data.bin"}

    preview = CLIENT.get(
        "/api/user/files/read",
        params={"rel_path": "alice_Verse/stuff/settings.json"},
        headers=headers).json()
    assert preview["ok"] is True
    assert "LLM_API_KEY" in preview["content"]

    download = CLIENT.get(
        "/api/user/files/download",
        params={"rel_path": "alice_Verse/stuff/.env"},
        headers=headers)
    assert download.status_code == 200
    assert download.content == b"SECRET=1"

    binary = CLIENT.get(
        "/api/user/files/download",
        params={"rel_path": "alice_Verse/stuff/data.bin"},
        headers=headers)
    assert binary.status_code == 200
    assert binary.content == b"\x00\x01\x02\xff"

    actions = {row["action"] for row in _audit_lines()}
    assert {"user_files.list", "user_files.read", "user_files.download"} <= actions


def test_private_names_outside_safe_stay_hidden(env):
    root, headers = env
    (root / "data" / "users" / "alice" / "settings.json").write_text(
        '{"api_keys":{"LLM_API_KEY":"k"}}', encoding="utf-8")
    listing = CLIENT.get("/api/user/files", headers=headers).json()
    names = {row["name"] for row in listing["entries"]}
    assert "settings.json" not in names
    read = CLIENT.get(
        "/api/user/files/read",
        params={"rel_path": "settings.json"},
        headers=headers).json()
    assert read["ok"] is False


def test_overwrite_quota_accounts_net_size(env, monkeypatch):
    root, headers = env
    monkeypatch.setenv("TALOS_VERSE_SAFE_QUOTA_BYTES", "10")
    assert _upload(headers, [("repo/a.txt", b"12345678")]).status_code == 200
    replaced = _upload(headers, [("repo/a.txt", b"abcdefgh")], overwrite=True)
    assert replaced.status_code == 200
    assert replaced.json()["used_bytes"] == 8

    exceeded = _upload(headers, [("repo/b.txt", b"xyz")])
    assert exceeded.status_code == 413
    assert exceeded.json()["ok"] is False
    assert not (safe_dir("alice") / "repo" / "b.txt").exists()
    staging = root / "data" / "users" / "alice" / ".verse_upload_staging"
    assert not staging.exists() or not any(staging.iterdir())


def test_over_quota_leaves_no_partial_files(env, monkeypatch):
    root, headers = env
    monkeypatch.setenv("TALOS_VERSE_SAFE_QUOTA_BYTES", "10")
    response = _upload(headers, [
        ("repo/a.txt", b"123456"),
        ("repo/b.txt", b"abcdef"),
    ])
    assert response.status_code == 413
    safe = safe_dir("alice")
    assert not (safe / "repo" / "a.txt").exists()
    assert not (safe / "repo" / "b.txt").exists()
    staging = root / "data" / "users" / "alice" / ".verse_upload_staging"
    assert not staging.exists() or not any(staging.iterdir())


@pytest.mark.parametrize("path", ["../evil.md", "/etc/passwd", "a/../../b.md"])
def test_upload_rejects_escaping_paths(env, path):
    root, headers = env
    response = _upload(headers, [(path, b"data")])
    assert response.status_code == 400
    assert response.json()["ok"] is False
    assert not (root / "evil.md").exists()
    assert not (safe_dir("alice") / "b.md").exists()


def test_conflict_refusal_then_overwrite(env):
    root, headers = env
    assert _upload(headers, [("r/keep.md", b"keep")]).status_code == 200
    assert _upload(headers, [("r/a.md", b"v1")]).status_code == 200
    conflict = _upload(headers, [("r/a.md", b"v2")])
    assert conflict.status_code == 409
    payload = conflict.json()
    assert payload["ok"] is False
    assert "r/a.md" in payload["conflicts"]
    assert (safe_dir("alice") / "r" / "a.md").read_bytes() == b"v1"

    replaced = _upload(
        headers,
        [("r/a.md", b"v2"), ("r/b.md", b"new")],
        overwrite=True,
    )
    assert replaced.status_code == 200
    safe = safe_dir("alice")
    assert (safe / "r" / "a.md").read_bytes() == b"v2"
    assert (safe / "r" / "b.md").read_bytes() == b"new"
    assert (safe / "r" / "keep.md").read_bytes() == b"keep"


def test_file_vs_directory_conflicts_are_refused(env):
    root, headers = env
    assert _upload(headers, [("folder/file.md", b"x")]).status_code == 200
    as_file = _upload(headers, [("folder", b"not a dir")], overwrite=True)
    assert as_file.status_code == 409

    assert _upload(headers, [("foo", b"file")]).status_code == 200
    child = _upload(headers, [("foo/bar.md", b"x")], overwrite=True)
    assert child.status_code == 409


def test_mkdir_and_delete_inside_safe(env):
    root, headers = env
    made = CLIENT.post(
        "/api/user/verse/mkdir", headers=headers,
        json={"rel_path": "my_agents/team"})
    assert made.status_code == 200
    assert made.json()["rel_path"] == "my_agents/team"
    assert (safe_dir("alice") / "my_agents" / "team").is_dir()

    bad = CLIENT.post(
        "/api/user/verse/mkdir", headers=headers,
        json={"rel_path": "../escape"})
    assert bad.status_code == 400

    upload = _upload(headers, [("repo/agents/a.md", PERSONA.encode())])
    assert upload.status_code == 200
    set_repo = CLIENT.post(
        "/api/user/verse/repository", headers=headers,
        json={"repository": "repo"})
    assert set_repo.json()["active_repository"] == "repo"

    deleted = CLIENT.post(
        "/api/user/verse/delete", headers=headers,
        json={"rel_path": "repo"})
    assert deleted.status_code == 200
    payload = deleted.json()
    assert payload["cleared_repository"] is True
    assert not (safe_dir("alice") / "repo").exists()
    info = CLIENT.get("/api/user/verse", headers=headers).json()
    assert info["active_repository"] is None

    assert CLIENT.post(
        "/api/user/verse/delete", headers=headers,
        json={"rel_path": ""}).status_code == 400
    assert CLIENT.post(
        "/api/user/verse/delete", headers=headers,
        json={"rel_path": "../outside"}).status_code == 400


def test_repository_endpoint_validates_and_clears(env):
    root, headers = env
    CLIENT.post(
        "/api/user/verse/mkdir", headers=headers,
        json={"rel_path": "my_agents"})
    response = CLIENT.post(
        "/api/user/verse/repository", headers=headers,
        json={"repository": "my_agents"})
    assert response.status_code == 200
    assert response.json()["active_repository"] == "my_agents"

    info = CLIENT.get("/api/user/verse", headers=headers).json()
    assert info["active_repository"] == "my_agents"
    assert info["repositories"][0]["is_active"] is True

    missing = CLIENT.post(
        "/api/user/verse/repository", headers=headers,
        json={"repository": "nope"})
    assert missing.status_code == 400
    escape = CLIENT.post(
        "/api/user/verse/repository", headers=headers,
        json={"repository": "../outside"})
    assert escape.status_code == 400

    cleared = CLIENT.post(
        "/api/user/verse/repository", headers=headers,
        json={"repository": None})
    assert cleared.status_code == 200
    assert cleared.json()["active_repository"] is None


def test_audit_records_success_and_error_actions(env):
    root, headers = env
    assert _upload(headers, [("repo/a.md", PERSONA.encode())]).status_code == 200
    assert _upload(headers, [("../bad.md", b"x")]).status_code == 400
    CLIENT.get("/api/user/verse", headers=headers)
    rows = _audit_lines()
    assert rows
    for row in rows:
        assert set(row) == {
            "ts", "user", "action", "status", "paths", "bytes", "detail",
        }
        assert row["user"] == "alice"
    uploads = [row for row in rows if row["action"] == "verse.upload"]
    assert {row["status"] for row in uploads} >= {"ok", "error"}
