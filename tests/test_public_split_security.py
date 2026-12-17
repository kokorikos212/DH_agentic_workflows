"""Public-split security: session tokens, CORS, public-mode guards, SandboxJail.

These tests intentionally do NOT use the legacy user_id dependency override:
they import the real ``current_user`` dependency and use signed Bearer
tokens so the public-deployment contract is exercised end to end.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import app as app_module  # noqa: E402
from talos_src.core import access, streaming  # noqa: E402

CLIENT = TestClient(app_module.app)
SECRET = "s" * 40
ORIGIN_ALLOWED = "https://front.example"
ORIGIN_SECOND = "https://colleague.github.io"


@pytest.fixture
def auth_env(monkeypatch):
    monkeypatch.setenv("TALOS_SESSION_SECRET", SECRET)
    monkeypatch.setenv("TALOS_PUBLIC_MODE", "false")
    monkeypatch.delenv("TALOS_ALLOW_REGISTRATION", raising=False)
    monkeypatch.setenv(
        "TALOS_CORS_ORIGINS", f"{ORIGIN_ALLOWED},{ORIGIN_SECOND}")
    yield


def _token(user: str = "alice", *, ttl: int | None = None) -> str:
    from src.auth_keys import create_session_token

    if ttl is None:
        return create_session_token(user)
    return create_session_token(user, ttl_seconds=ttl)


def _auth(user: str = "alice", **kwargs) -> dict:
    return {"Authorization": f"Bearer {_token(user, **kwargs)}"}


def _route_path(route: APIRoute) -> str:
    return re.sub(r"\{[^}]+\}", "x", route.path)


# ── Default-deny authentication ─────────────────────────────────────────────

def test_every_protected_api_route_requires_a_bearer_token(auth_env):
    checked = 0
    for route in app_module.app.routes:
        if not isinstance(route, APIRoute):
            continue
        if not route.path.startswith("/api/"):
            continue
        if route.path in {"/api/auth", "/api/health"}:
            continue
        methods = sorted(route.methods - {"HEAD", "OPTIONS"})
        method = "GET" if "GET" in methods else methods[0]
        kwargs: dict = {}
        if method != "GET":
            if route.path == "/api/ingest/upload":
                kwargs["files"] = {"file": ("a.txt", b"hi")}
            else:
                kwargs["json"] = {}
        response = CLIENT.request(method, _route_path(route), **kwargs)
        assert response.status_code == 401, (
            method, route.path, response.status_code, response.text[:120])
        checked += 1
    assert checked >= 95


def test_invalid_tampered_and_expired_tokens_are_rejected(auth_env):
    ok = CLIENT.get("/api/agent/tools", headers=_auth("alice"))
    assert ok.status_code == 200

    token = _token("alice")
    tampered = token[:-1] + ("A" if token[-1] != "A" else "B")
    assert CLIENT.get(
        "/api/agent/tools",
        headers={"Authorization": f"Bearer {tampered}"},
    ).status_code == 401

    expired = _token("alice", ttl=-10)
    assert CLIENT.get(
        "/api/agent/tools",
        headers={"Authorization": f"Bearer {expired}"},
    ).status_code == 401

    from src.auth_keys import create_session_token

    wrong_secret = create_session_token("alice", secret="z" * 40)
    assert CLIENT.get(
        "/api/agent/tools",
        headers={"Authorization": f"Bearer {wrong_secret}"},
    ).status_code == 401
    assert CLIENT.get(
        "/api/agent/tools", headers={"Authorization": "Bearer not-a-token"},
    ).status_code == 401


def test_token_subject_overrides_client_user_id(auth_env):
    user = f"sec_user_{uuid.uuid4().hex[:6]}"
    other = f"sec_other_{uuid.uuid4().hex[:6]}"
    headers = _auth(user)
    response = CLIENT.post(
        "/api/projects",
        headers=headers,
        json={
            "action": "create",
            "project_name": "My Secure Project",
            "user_id": other,
        },
    )
    assert response.status_code == 200
    assert response.json()["ok"] is True
    assert "my_secure_project" in response.json()["projects"]

    from src.config import config as dh_config

    assert (dh_config.project_root / "data" / "users" / user / "projects"
            / "my_secure_project").is_dir()
    assert not (dh_config.project_root / "data" / "users" / other).exists()

    listed = CLIENT.post(
        "/api/projects", headers=headers,
        json={"action": "list", "user_id": other}).json()
    assert listed["projects"] == ["my_secure_project"]


# ── CORS ────────────────────────────────────────────────────────────────────

def test_cors_preflight_allowlist_and_expose_headers(auth_env):
    response = CLIENT.options(
        "/api/agent/stream",
        headers={
            "Origin": ORIGIN_ALLOWED,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "authorization, content-type",
        },
    )
    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == ORIGIN_ALLOWED
    allow_headers = response.headers["access-control-allow-headers"].lower()
    assert "authorization" in allow_headers
    assert "content-type" in allow_headers
    assert "POST" in response.headers["access-control-allow-methods"]

    denied = CLIENT.options(
        "/api/agent/stream",
        headers={
            "Origin": "https://evil.example",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "authorization",
        },
    )
    assert denied.status_code == 400
    assert "access-control-allow-origin" not in denied.headers

    simple = CLIENT.get(
        "/api/agent/tools",
        headers={"Origin": ORIGIN_ALLOWED, **_auth("alice")},
    )
    assert simple.status_code == 200
    assert simple.headers["access-control-allow-origin"] == ORIGIN_ALLOWED
    assert "Content-Disposition" in simple.headers.get(
        "access-control-expose-headers", "")


# ── Public-mode host guards and registration ───────────────────────────────

def test_public_mode_disables_host_routes_and_open_registration(
        auth_env, monkeypatch):
    monkeypatch.setenv("TALOS_PUBLIC_MODE", "true")
    headers = _auth("alice")
    cases = [
        ("post", "/api/terminal", {
            "json": {"command": "ls", "user_id": "alice",
                     "project_id": "p"}}),
        ("post", "/api/files/reveal", {
            "json": {"user_id": "alice", "project_id": "p",
                     "rel_path": "x.md"}}),
        ("post", "/api/graphs/reveal", {
            "json": {"user_id": "alice", "rel_path": "x.ttl"}}),
        ("get", "/api/telemetry/runs", {}),
        ("get", "/api/telemetry/events", {}),
        ("get", "/api/telemetry/manifest", {}),
        ("post", "/api/telemetry/notes", {"json": {"note": "n"}}),
        ("post", "/api/telemetry/delete", {"json": {"run_ids": []}}),
        ("post", "/api/telemetry/compress", {"json": {}}),
        ("get", "/api/telemetry/retention", {}),
        ("post", "/api/telemetry/retention/check", {"json": {}}),
        ("get", "/api/telemetry/export", {}),
        ("post", "/api/ingest", {
            "json": {"mode": "audio", "file_path": "/etc/passwd",
                     "user_id": "alice", "project_id": "p"}}),
        ("post", "/api/ingest/upload", {
            "files": {"file": ("a.txt", b"hi")},
            "data": {"user_id": "alice", "project_id": "p"}}),
    ]
    for method, path, kwargs in cases:
        response = CLIENT.request(method, path, headers=headers, **kwargs)
        assert response.status_code == 403, (method, path, response.status_code,
                                             response.text[:120])

    # Unauthenticated calls still get 401 before the public-mode 403.
    assert CLIENT.post("/api/terminal", json={}).status_code == 401

    # Open registration is disabled unless TALOS_ALLOW_REGISTRATION=true.
    response = CLIENT.post("/api/auth", json={
        "action": "register", "username": "open_user", "password": "pw"})
    assert response.status_code == 403
    assert response.json()["ok"] is False

    # Non-host user-scoped and shared routes keep working in public mode.
    assert CLIENT.get("/api/agent/tools", headers=headers).status_code == 200
    health = CLIENT.get("/api/health")
    assert health.status_code == 200
    assert health.json()["public_mode"] is True
    assert health.json()["registration_allowed"] is False


# ── Path containment and cross-user isolation ──────────────────────────────

def test_project_path_traversal_is_403(auth_env):
    headers = _auth("alice")
    response = CLIENT.post(
        "/api/files/write",
        headers=headers,
        json={"user_id": "bob",
              "project_id": "../bob/projects/thesis",
              "rel_path": "x.md", "content": "no"},
    )
    assert response.status_code == 403

    response = CLIENT.get(
        "/api/files",
        headers=headers,
        params={"user_id": "bob", "project_id": "../bob/projects/thesis"},
    )
    assert response.status_code == 403

    response = CLIENT.get(
        "/api/discourse/experiments/options",
        headers=headers,
        params={"user_id": "bob", "project_id": "//etc"},
    )
    assert response.status_code == 403


def test_jobs_and_live_runs_are_owner_scoped(auth_env):
    alice = _auth("sec_alice_run")
    bob = _auth("sec_bob_run")

    from talos_src.core.ingestion.jobs import JOB_MANAGER

    job_id = JOB_MANAGER.submit("unit", "sec_bob_run", "p", lambda state: None)
    assert CLIENT.get(f"/api/jobs/{job_id}", headers=alice).status_code == 403
    assert CLIENT.post(
        f"/api/jobs/{job_id}/control", headers=alice,
        json={"action": "stop"}).status_code == 403
    assert CLIENT.get(f"/api/jobs/{job_id}", headers=bob).status_code == 200
    listed_bob = CLIENT.get("/api/jobs", headers=bob).json()["jobs"]
    assert job_id in {row["id"] for row in listed_bob}
    listed_alice = CLIENT.get("/api/jobs", headers=alice).json()["jobs"]
    assert job_id not in {row["id"] for row in listed_alice}

    from talos_src.routers import experiment as experiment_router

    experiment_router.ACTIVE.register(
        "sec-run-bob", experiment_router.ExperimentControl(),
        owner="sec_bob_run")
    try:
        assert CLIENT.post(
            "/api/discourse/experiments/sec-run-bob/cancel",
            headers=alice).status_code == 403
        assert CLIENT.post(
            "/api/discourse/experiments/sec-run-bob/cancel",
            headers=bob).status_code == 200
    finally:
        experiment_router.ACTIVE.release("sec-run-bob")

    from talos_src.routers import deliberation as deliberation_router

    reservation = deliberation_router.REGISTRY.reserve(owner="sec_bob_run")
    deliberation_router.REGISTRY.bind(reservation, "sec-delib-bob")
    try:
        assert CLIENT.post(
            "/api/discourse/deliberation/sec-delib-bob/cancel",
            headers=alice).status_code == 403
        assert CLIENT.post(
            "/api/discourse/deliberation/sec-delib-bob/cancel",
            headers=bob).status_code == 200
    finally:
        deliberation_router.REGISTRY.release(reservation)

    from talos_src.core.agent.persona_chat import register_run, release_run

    register_run("sec-chat-bob", owner="sec_bob_run")
    try:
        assert CLIENT.post(
            "/api/discourse/canvas-agent-chat/sec-chat-bob/pause",
            headers=alice).status_code == 403
        assert CLIENT.post(
            "/api/discourse/canvas-agent-chat/sec-chat-bob/pause",
            headers=bob).status_code == 200
    finally:
        release_run("sec-chat-bob")

    from talos_src.core.agent import runs as agent_runs

    agent_runs.register_run("sec-cell-bob", owner="sec_bob_run")
    try:
        assert CLIENT.post(
            "/api/agent/pause", headers=alice,
            json={"cell_id": "sec-cell-bob"}).status_code == 403
        assert CLIENT.post(
            "/api/agent/pause", headers=bob,
            json={"cell_id": "sec-cell-bob"}).status_code == 200
    finally:
        agent_runs.release_run("sec-cell-bob")


# ── chat_gini / MCP operator SandboxJail ───────────────────────────────────

def test_operator_sandbox_jail_public_mode(tmp_path, monkeypatch):
    from mcp_operator import server as operator

    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / "src" / "app.py").write_text("print('repo')\n", encoding="utf-8")
    (repo / ".env").write_text("SECRET=value\n", encoding="utf-8")
    sandbox = repo / "data" / "users" / "alice" / "projects" / "thesis"
    sandbox.mkdir(parents=True)
    (sandbox / "notes.md").write_text("hello", encoding="utf-8")
    other = repo / "data" / "users" / "bob" / "projects" / "thesis"
    other.mkdir(parents=True)
    (other / "secret.txt").write_text("bob secret", encoding="utf-8")
    outside = tmp_path / "outside.txt"
    outside.write_text("outside", encoding="utf-8")
    (sandbox / "escape.md").symlink_to(outside)
    outside_dir = tmp_path / "outside_dir"
    outside_dir.mkdir()
    (sandbox / "escape_dir").symlink_to(outside_dir)

    monkeypatch.setattr(operator, "PROJECT_ROOT", repo)
    monkeypatch.setenv("TALOS_PUBLIC_MODE", "true")
    monkeypatch.setenv("TALOS_OPERATOR_SANDBOX_ROOT", str(sandbox))

    assert operator.read_project_file("notes.md").startswith("hello")
    edited = json.loads(operator.edit_project_file("notes.md", "changed"))
    assert edited["ok"] is True
    assert (sandbox / "notes.md").read_text(encoding="utf-8") == "changed"
    assert (sandbox / "notes.md.bak").read_text(encoding="utf-8") == "hello"

    for bad in (
        "../bob/projects/thesis/secret.txt",
        "escape.md",
        ".env",
        "src/app.py",
        str(other / "secret.txt"),
        "/etc/passwd",
    ):
        with pytest.raises(PermissionError):
            operator.read_project_file(bad)
    with pytest.raises(PermissionError):
        operator.edit_project_file("../bob/projects/thesis/secret.txt", "x")
    with pytest.raises(PermissionError):
        operator.edit_project_file("escape_dir/new.txt", "x")
    with pytest.raises(PermissionError):
        operator.run_workspace_command("echo hi")

    listing = operator.search_workspace(".", "*.md", "")
    assert "notes.md" in listing
    assert "escape.md" not in listing
    assert "secret" not in listing.lower()


def test_operator_bridge_public_mode_exposes_only_file_tools(tmp_path):
    from talos_src.core.agent.mcp_bridge import (
        McpOperatorBridgeError,
        SyncMcpOperatorBridge,
    )

    sandbox = tmp_path / "data" / "users" / "alice" / "projects" / "thesis"
    sandbox.mkdir(parents=True)
    (sandbox / "notes.md").write_text("inside-file", encoding="utf-8")

    with SyncMcpOperatorBridge(
            sandbox_root=sandbox, public_mode=True, read_health=False,
            startup_timeout=30) as bridge:
        names = {tool["function"]["name"] for tool in bridge.tools}
        assert names == {
            "read_project_file", "edit_project_file", "search_workspace"}
        assert "inside-file" in bridge.call_tool(
            "read_project_file", {"path": "notes.md"})
        with pytest.raises(McpOperatorBridgeError, match="permission denied"):
            bridge.call_tool("run_workspace_command", {"command": "echo hi"})
        with pytest.raises(McpOperatorBridgeError, match="permission denied"):
            bridge.call_tool("read_project_file", {"path": "../escape.txt"})


def test_chat_gini_bridge_is_scoped_to_the_project_sandbox(
        auth_env, tmp_path, monkeypatch):
    from src.config import config as dh_config

    monkeypatch.setattr(dh_config, "project_root", tmp_path)
    monkeypatch.setenv("TALOS_PUBLIC_MODE", "true")
    vault = (tmp_path / "data" / "users" / "alice" / "projects" / "thesis"
             / "Verse" / "02.research_vault")
    vault.mkdir(parents=True)
    note = (tmp_path / "data" / "users" / "alice" / "agents" / "chat_gini"
            / "agent.md")
    note.parent.mkdir(parents=True)
    note.write_text(
        "---\ntype: agent-workflow-node\nagent_id: chat_gini\n"
        "title: Chat-Gini\nrole: system_operator\nmodel: test-model\n"
        "temperature: 0.2\n---\n\nYou are the platform operator.\n",
        encoding="utf-8")

    class _Stream:
        def __init__(self):
            self.chunks = [SimpleNamespace(choices=[SimpleNamespace(
                delta=SimpleNamespace(content="operator ready",
                                      tool_calls=None))])]

        def __iter__(self):
            return iter(self.chunks)

        def close(self):
            pass

    class FakeOpenAI:
        def __init__(self, *args, **kwargs):
            self.chat = SimpleNamespace(completions=SimpleNamespace(
                create=lambda **kw: _Stream()))

    monkeypatch.setattr("openai.OpenAI", lambda *a, **k: FakeOpenAI())
    monkeypatch.setattr("src.auth_keys.resolve_api_key",
                        lambda *a, **k: "test-key")
    monkeypatch.setattr("src.auth_keys.resolve_llm_provider",
                        lambda *a, **k: "deepseek")
    monkeypatch.setattr("src.config.config.llm_provider", "deepseek")
    monkeypatch.setattr("src.config.config.llm_base_url",
                        "http://127.0.0.1:9/v1")
    monkeypatch.setattr("src.config.config.llm_api_key", "test-key")

    captured: list[dict] = []

    class FakeBridge:
        def __init__(self, **kwargs):
            captured.append(kwargs)
            self.tools = []
            self.health_text = ""

        def open(self):
            return self

        def handles(self, name):
            return False

        def call_tool(self, name, arguments):
            return ""

        def close(self):
            pass

    from talos_src.core.agent import mcp_bridge

    monkeypatch.setattr(mcp_bridge, "SyncMcpOperatorBridge", FakeBridge)

    response = CLIENT.post(
        "/api/discourse/canvas-agent-chat",
        headers=_auth("alice"),
        json={
            "user_id": "bob",
            "project_id": "thesis",
            "agent_id": "chat_gini",
            "user_message": "who are you?",
            "history": [],
        },
    )
    assert response.status_code == 200, response.text
    final = [json.loads(line) for line in response.text.splitlines()
             if line.strip()][-1]
    assert final["type"] == "final"
    assert final["ok"] is True
    assert final["reply"] == "operator ready"
    assert captured, "operator bridge was not constructed"
    assert captured[0]["public_mode"] is True
    assert Path(captured[0]["sandbox_root"]).resolve() == (
        tmp_path / "data" / "users" / "alice" / "projects" / "thesis").resolve()


# ── Streaming headers and heartbeats ───────────────────────────────────────

def test_ndjson_headers_and_heartbeat_helper():
    response = streaming.ndjson_response(iter(['{"type":"final"}\n']))
    assert response.headers["content-type"].startswith(
        "application/x-ndjson")
    assert response.headers["cache-control"] == "no-store, no-transform"
    assert response.headers["x-accel-buffering"] == "no"
    assert response.headers["x-content-type-options"] == "nosniff"

    def slow():
        yield '{"type":"start","run_id":"r"}\n'
        time.sleep(0.12)
        yield '{"type":"final","ok":true}\n'

    lines = list(streaming.heartbeat_stream(slow(), heartbeat_seconds=0.02))
    events = [json.loads(line) for line in lines if line.strip()]
    assert events[0]["type"] == "start"
    assert events[-1]["type"] == "final"
    heartbeats = [e for e in events if e.get("type") == "heartbeat"]
    assert heartbeats
    assert all(isinstance(e["ts"], int) for e in heartbeats)


def test_streaming_endpoint_rejection_has_unified_headers(auth_env):
    response = CLIENT.post(
        "/api/discourse/experiments/run",
        headers=_auth("alice"),
        json={"user_id": "alice"},
    )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith(
        "application/x-ndjson")
    assert response.headers["cache-control"] == "no-store, no-transform"
    assert response.headers["x-accel-buffering"] == "no"
    assert response.headers["x-content-type-options"] == "nosniff"
    final = json.loads(response.text.splitlines()[-1])
    assert final["type"] == "final"
    assert final["ok"] is False


def test_heartbeats_are_ignored_by_frontend_parser_shape():
    # The frontend skips lines whose type is heartbeat before calling
    # onEvent/onStart; the helper line is standard JSON with that type.
    beat = json.loads(streaming.heartbeat_line())
    assert beat["type"] == "heartbeat"
    assert isinstance(beat["ts"], int)


# ── Password hashing, login throttling and account CLI ─────────────────────

def test_password_hash_is_pbkdf2_and_legacy_hash_upgrades():
    from src import auth

    user = f"sec_hash_{uuid.uuid4().hex[:6]}"
    try:
        ok, _ = auth.register_user(user, "secret-pass")
        assert ok
        creds_file = auth.USERS_DIR / user / ".credentials.json"
        creds = json.loads(creds_file.read_text(encoding="utf-8"))
        assert creds["password"].startswith("pbkdf2_sha256$")
        assert "secret-pass" not in creds["password"]
        assert auth.authenticate_user(user, "secret-pass")[0] is True
        assert auth.authenticate_user(user, "wrong-pass")[0] is False
    finally:
        shutil.rmtree(auth.USERS_DIR / user, ignore_errors=True)

    legacy_user = f"sec_legacy_{uuid.uuid4().hex[:6]}"
    try:
        creds_file = auth.USERS_DIR / legacy_user / ".credentials.json"
        creds_file.parent.mkdir(parents=True, exist_ok=True)
        creds_file.write_text(json.dumps({
            "username": legacy_user,
            "password": hashlib.sha256(b"old-pw").hexdigest(),
        }), encoding="utf-8")
        ok, _ = auth.authenticate_user(legacy_user, "old-pw")
        assert ok is True
        upgraded = json.loads(creds_file.read_text(encoding="utf-8"))
        assert upgraded["password"].startswith("pbkdf2_sha256$")
        assert auth.authenticate_user(legacy_user, "old-pw")[0] is True
    finally:
        shutil.rmtree(auth.USERS_DIR / legacy_user, ignore_errors=True)


def test_login_failures_are_throttled_with_generic_message(auth_env):
    user = f"sec_thr_{uuid.uuid4().hex[:6]}"
    reg = CLIENT.post("/api/auth", json={
        "action": "register", "username": user, "password": "pw"})
    assert reg.status_code == 200
    body = reg.json()
    assert body["ok"] is True
    assert body["token"]
    for _ in range(5):
        failed = CLIENT.post("/api/auth", json={
            "action": "login", "username": user, "password": "wrong"})
        assert failed.status_code == 200
        assert failed.json()["ok"] is False
        assert failed.json()["message"] == "Invalid username or password."
    blocked = CLIENT.post("/api/auth", json={
        "action": "login", "username": user, "password": "pw"})
    assert blocked.status_code == 429
    assert "Retry-After" in blocked.headers


def test_create_user_cli_preprovisions_account(tmp_path):
    env = dict(os.environ)
    env["TALOS_PROJECT_ROOT"] = str(tmp_path)
    env.pop("TALOS_PUBLIC_MODE", None)
    result = subprocess.run(
        [sys.executable, "-m", "src.auth_keys", "create-user",
         "cli_user", "--password", "cli-pass"],
        cwd=str(PROJECT_ROOT), env=env, capture_output=True, text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    creds = (tmp_path / "data" / "users" / "cli_user"
             / ".credentials.json")
    assert creds.is_file()
    stored = json.loads(creds.read_text(encoding="utf-8"))
    assert stored["password"].startswith("pbkdf2_sha256$")


def test_public_mode_startup_gate_and_static_docs():
    env = dict(os.environ)
    env["TALOS_PROJECT_ROOT"] = str(PROJECT_ROOT)
    env["TALOS_PUBLIC_MODE"] = "true"
    env["TALOS_PUBLIC_SPA"] = "false"
    # An explicit empty value keeps app.py's setdefault from importing a
    # developer .env secret; the startup gate must reject it just like an
    # unset variable.
    env["TALOS_SESSION_SECRET"] = ""
    failed = subprocess.run(
        [sys.executable, "-c", "import app"],
        cwd=str(PROJECT_ROOT), env=env, capture_output=True, text=True,
        timeout=90,
    )
    assert failed.returncode != 0
    assert "TALOS_SESSION_SECRET" in failed.stderr

    env["TALOS_SESSION_SECRET"] = SECRET
    env["TALOS_CORS_ORIGINS"] = ORIGIN_ALLOWED
    probe = (
        "from fastapi.testclient import TestClient\n"
        "import app\n"
        "c = TestClient(app.app)\n"
        "print(c.get('/docs').status_code, c.get('/').status_code,"
        " c.get('/lib/x.js').status_code, c.get('/api/health').status_code)\n"
    )
    ok = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(PROJECT_ROOT), env=env, capture_output=True, text=True,
        timeout=90,
    )
    assert ok.returncode == 0, ok.stderr
    assert ok.stdout.strip().splitlines()[-1] == "404 404 404 200"


def test_public_mode_can_serve_spa_for_reverse_proxy(tmp_path):
    dist = tmp_path / "dist-public"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text(
        '<!doctype html><div id="root"></div>'
        '<script type="module" src="/talos/assets/app.js"></script>',
        encoding="utf-8",
    )
    (dist / "assets" / "app.js").write_text(
        "window.__talosPublicSpa = true;", encoding="utf-8")

    env = dict(os.environ)
    env["TALOS_PROJECT_ROOT"] = str(PROJECT_ROOT)
    env["TALOS_PUBLIC_MODE"] = "true"
    env["TALOS_SESSION_SECRET"] = SECRET
    env["TALOS_CORS_ORIGINS"] = ORIGIN_ALLOWED
    env["TALOS_ALLOW_REGISTRATION"] = "false"
    env["TALOS_PUBLIC_SPA"] = "true"
    env["TALOS_SPA_DIST"] = str(dist)
    probe = (
        "from fastapi.testclient import TestClient\n"
        "import app\n"
        "c = TestClient(app.app)\n"
        "results = [\n"
        "    c.get('/').status_code,\n"
        "    c.get('/assets/app.js').status_code,\n"
        "    c.get('/lib/vis-9.1.2/vis-network.min.js').status_code,\n"
        "    c.get('/api/docs').status_code,\n"
        "    c.get('/api/openapi.json').status_code,\n"
        "    c.get('/api/agent/tools').status_code,\n"
        "    c.post('/').status_code,\n"
        "    c.get('/../.env').status_code,\n"
        "]\n"
        "print(*results)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(PROJECT_ROOT), env=env, capture_output=True, text=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().splitlines()[-1] == (
        "200 200 200 404 404 401 404 404")
