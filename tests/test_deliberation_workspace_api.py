"""Preview and personal-log workspace endpoints (§11.4 and §11.6).

Every test drives the real FastAPI app with ``TestClient`` over a real
temporary Obsidian research vault. The preview runs the engine's real roster
resolution with no provider client at all; the personal log is rendered by the
production renderer and read back by the production parser. Nothing the
features depend on is mocked.
"""

import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402,F401 — binds talos_src and the engine roots

from app import app as fastapi_app  # noqa: E402
from talos_src.core.deliberation.artifacts import (  # noqa: E402
    render_personal_log,
)
from talos_src.core.deliberation.types import (  # noqa: E402
    AgentProfile,
    PersonalEntry,
)

CLIENT = TestClient(fastapi_app)
PREVIEW_URL = "/api/discourse/deliberation/preview"
LOG_URL = "/api/discourse/deliberation/personal-log"
RUNS_URL = "/api/discourse/deliberation/runs"

SCHEME_DIR = Path("04_Workflows") / "parliamentary_deliberation"
SCHEME_REL = "04_Workflows/parliamentary_deliberation/scheme.md"
RUN_ID = "20261028-153000-a1b2c3"
LOG_REL = "agents/Habermas/personal_obsidian_logs.md"
UPDATED = "2026-10-28T15:31:04Z"

SCHEME = """
| Turn | Persona | Dialectical Move | Target Concept | Primary Ontology Link |
|---|---|---|---|---|
| 1 | Habermas | Initial Stance | Legitimacy | ibis:Position |
| 2 | Wittgenstein | Rebuttal | Rule Following | ibis:rebuts |
| 3 | Newton | Synthesis | Force | aif:supports |
"""

LABELS = {
    "Habermas": "Jürgen Habermas",
    "Wittgenstein": "Ludwig Wittgenstein",
    "Newton": "Isaac Newton",
}

DEFAULT_ENTRIES = (
    PersonalEntry(
        turn=1,
        speaker="Wittgenstein",
        speaker_label="Ludwig Wittgenstein",
        public_claim="Rules are prior to meaning.",
        relation="ibis:rebuts",
        targets=("turn_001",),
        stance="conflict",
        note="He ignores the lifeworld.",
        fallback=False,
    ),
)


# ── the real vault ─────────────────────────────────────────────────────────

@pytest.fixture
def project_vault(tmp_path, monkeypatch):
    """Point the engine's data root at ``tmp_path`` and create alice/thesis."""
    from src.config import config as dh_config

    monkeypatch.setattr(dh_config, "project_root", tmp_path)
    # Pin provider resolution the way the engine tests do, so the roster rows
    # do not depend on the launching shell.
    monkeypatch.setattr(dh_config, "llm_provider", "deepseek")
    monkeypatch.setattr(dh_config, "llm_model", "deepseek-chat")
    monkeypatch.setattr(dh_config, "llm_api_key", "")
    monkeypatch.setenv("LLM_PROVIDER", "deepseek")

    vault = (tmp_path / "data" / "users" / "alice" / "projects" / "thesis"
             / "Verse" / "02.research_vault")
    vault.mkdir(parents=True)
    return vault


def _write_persona(vault, agent_id, *, temperature, stage,
                   model="deepseek-chat"):
    label = LABELS[agent_id]
    text = (
        "---\n"
        "type: agent-workflow-node\n"
        f'agent_id: "{agent_id}"\n'
        f'label: "{label}"\n'
        'pipeline: "deliberation"\n'
        f'model: "{model}"\n'
        f"stage: {stage}\n"
        f"temperature: {temperature}\n"
        "---\n"
        f"You are {label}.\n"
    )
    note = vault / SCHEME_DIR / f"{agent_id}.md"
    note.parent.mkdir(parents=True, exist_ok=True)
    note.write_text(text, encoding="utf-8")


def _seed_three_agents(vault):
    """Three real persona notes plus the three-turn scheme table."""
    _write_persona(vault, "Habermas", temperature=0.7, stage="speaker")
    _write_persona(
        vault, "Wittgenstein", temperature=0.3, stage="respondent",
        model="deepseek-reasoner")
    _write_persona(vault, "Newton", temperature=0.2, stage="synthesizer")
    scheme = vault / SCHEME_REL
    scheme.write_text(SCHEME, encoding="utf-8")


def _preview_body(**overrides):
    body = {
        "user_id": "alice", "project_id": "thesis", "topic": "",
        "scheme": SCHEME_REL, "max_chars": 100, "observer_roster": "scheme",
        "on_disconnect": "stop", "token_accounting": "strict",
    }
    body.update(overrides)
    return body


def _runs_dir(vault):
    return vault / SCHEME_DIR / "runs"


# ── preview ────────────────────────────────────────────────────────────────

def test_preview_lists_tab_ready_agents_without_a_topic_or_key(project_vault):
    _seed_three_agents(project_vault)
    payload = CLIENT.post(PREVIEW_URL, json={
        "user_id": "alice", "project_id": "thesis", "topic": "",
        "scheme": "04_Workflows/parliamentary_deliberation/scheme.md",
        "max_chars": 100, "observer_roster": "scheme",
        "on_disconnect": "stop", "token_accounting": "strict",
    }).json()
    assert payload["ok"] is True
    assert [a["agent_id"] for a in payload["agents"]] == [
        "Habermas", "Wittgenstein", "Newton"]
    assert payload["agents"][0] == {
        "agent_id": "Habermas", "label": "Jürgen Habermas",
        "role": "speaker", "model": "deepseek-chat", "temperature": 0.7,
        "stage": "speaker",
        "note_path": "04_Workflows/parliamentary_deliberation/Habermas.md",
        "log_path": None,
    }
    assert payload["provider_calls"] == 3 * 3
    assert payload["warnings"] == []
    assert not (project_vault / "04_Workflows" / "parliamentary_deliberation"
                / "runs").exists()


def test_preview_reports_memory_enabled(project_vault):
    _seed_three_agents(project_vault)
    payload = CLIENT.post(
        PREVIEW_URL, json=_preview_body(memory_enabled=False)).json()
    assert payload["ok"] is True
    assert payload["memory_enabled"] is False


def test_preview_refuses_unknown_fields_and_bad_options(project_vault):
    _seed_three_agents(project_vault)
    for body in (
        {"user_id": "alice", "project_id": "thesis", "topic": "",
         "scheme": "04_Workflows/parliamentary_deliberation/scheme.md",
         "observer_rosters": "scheme"},
        {"user_id": "alice", "project_id": "thesis", "topic": "",
         "scheme": "04_Workflows/parliamentary_deliberation/scheme.md",
         "observer_roster": "everyone"},
        {"user_id": "alice", "project_id": "thesis", "topic": "",
         "scheme": "../outside.md"},
        {"user_id": "alice", "project_id": "thesis", "topic": 17,
         "scheme": "04_Workflows/parliamentary_deliberation/scheme.md"},
        {"user_id": "", "project_id": "thesis", "topic": "",
         "scheme": "04_Workflows/parliamentary_deliberation/scheme.md"},
        {"user_id": "alice", "project_id": "thesis", "topic": "",
         "scheme": "04_Workflows/parliamentary_deliberation/scheme.md",
         "max_chars": 10},
    ):
        payload = CLIENT.post(PREVIEW_URL, json=body).json()
        assert payload["ok"] is False and payload["error"]
    assert not (project_vault / "04_Workflows" / "parliamentary_deliberation"
                / "runs").exists()


@pytest.mark.parametrize("body", ["[]", '"a string"', "{not json"])
def test_preview_reports_a_bad_request_body_as_a_workspace_error(
        body, project_vault):
    _seed_three_agents(project_vault)
    response = CLIENT.post(
        PREVIEW_URL, content=body,
        headers={"Content-Type": "application/json"})
    payload = response.json()
    assert response.status_code == 200
    assert payload["ok"] is False and "request body" in payload["error"]


def test_preview_never_constructs_a_provider_client_or_a_run_directory(
        project_vault, monkeypatch):
    from talos_src.core.deliberation import engine

    calls = []

    def _forbidden(*args, **kwargs):
        calls.append((args, kwargs))
        raise AssertionError("preview constructed a provider client")

    monkeypatch.setattr(engine, "resolve_chat_client", _forbidden)
    _seed_three_agents(project_vault)

    valid = CLIENT.post(PREVIEW_URL, json=_preview_body()).json()
    invalid = CLIENT.post(
        PREVIEW_URL, json=_preview_body(scheme="../outside.md")).json()
    assert valid["ok"] is True
    assert invalid["ok"] is False and "scheme" in invalid["error"]
    assert calls == []
    assert not _runs_dir(project_vault).exists()


# ── personal log fixture ───────────────────────────────────────────────────

def _agent_row(agent_id, *, log_path=None):
    return {
        "agent_id": agent_id,
        "label": LABELS[agent_id],
        "role": "speaker",
        "note_path": f"04_Workflows/parliamentary_deliberation/{agent_id}.md",
        "model": "deepseek-chat",
        "temperature": 0.7,
        "stage": "speaker",
        "log_path": (log_path if log_path is not None
                     else f"agents/{agent_id}/personal_obsidian_logs.md"),
    }


def _manifest(*, status="completed", agents=None):
    """Mirror the ArtifactStore manifest shape (artifacts.py ``_manifest``)."""
    return {
        "run_id": RUN_ID,
        "status": status,
        "topic": "Legitimacy?",
        "max_chars": 100,
        "options": {
            "observer_roster": "scheme", "on_disconnect": "stop",
            "token_accounting": "strict",
        },
        "roster": {
            "participants": ["Habermas", "Wittgenstein", "Newton"],
            "observers": ["Habermas", "Newton", "Wittgenstein"],
            "agents": ([_agent_row(agent_id)
                        for agent_id in ("Habermas", "Wittgenstein", "Newton")]
                       if agents is None else agents),
            "skipped": [],
        },
        "scheme": {"path": SCHEME_REL, "sha256": "0" * 64, "turns": []},
        "artifacts": {
            "canvas": "conversation.canvas",
            "transcript": "conversation.md",
            "graph": "conversation.ttl",
            "timings": "timings.json",
            "agents": "agents",
        },
        "started_at": "2026-10-28T15:30:00Z",
        "finished_at": (UPDATED if status in ("completed", "stopped", "failed")
                        else None),
        "turns_completed": 1 if status == "completed" else 0,
        "timing": {"turns": [], "summary": {}},
        "warnings": [],
    }


def _profile():
    return AgentProfile(
        agent_id="Habermas",
        label="Jürgen Habermas",
        note_path="04_Workflows/parliamentary_deliberation/Habermas.md",
        model="deepseek-chat",
        temperature=0.7,
        stage="speaker",
        system_prompt="You are Jürgen Habermas.",
    )


def _write_run(vault, *, status="completed", entries=None, write_log=True,
               manifest=None):
    """A real run folder: ``run.json`` plus a renderer-written private log."""
    run_dir = _runs_dir(vault) / RUN_ID
    log_file = run_dir / LOG_REL
    log_file.parent.mkdir(parents=True, exist_ok=True)
    (run_dir / "run.json").write_text(
        json.dumps(manifest if manifest is not None
                   else _manifest(status=status)),
        encoding="utf-8")
    if write_log:
        log_file.write_text(
            render_personal_log(
                run_id=RUN_ID,
                topic="Legitimacy?",
                profile=_profile(),
                entries=(DEFAULT_ENTRIES if entries is None else entries),
                updated=UPDATED,
            ),
            encoding="utf-8")
    return run_dir


def _run_rel(run_dir):
    return "04_Workflows/parliamentary_deliberation/runs/" + run_dir.name


def _get_log(run_dir, *, agent_id="Habermas", **overrides):
    params = {
        "user_id": "alice", "project_id": "thesis",
        "run_dir": _run_rel(run_dir) if isinstance(run_dir, Path) else run_dir,
        "agent_id": agent_id,
    }
    params.update(overrides)
    return CLIENT.get(LOG_URL, params=params)


def _assert_uncached(response):
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"


def _ok_payload(response, vault):
    _assert_uncached(response)
    payload = response.json()
    assert payload["ok"] is True, payload
    assert str(vault) not in response.text
    return payload


def _error_payload(response, vault, needle=None):
    _assert_uncached(response)
    payload = response.json()
    assert payload["ok"] is False and payload["error"], payload
    if needle is not None:
        assert needle in payload["error"], payload
    assert str(vault) not in response.text
    return payload


# ── personal log: the read ─────────────────────────────────────────────────

def test_personal_log_returns_entries_rdf_and_manifest_identity(project_vault):
    run_dir = _write_run(project_vault, status="completed")
    response = CLIENT.get(LOG_URL, params={
        "user_id": "alice", "project_id": "thesis",
        "run_dir": run_dir.relative_to(project_vault).as_posix(),
        "agent_id": "Habermas",
    })
    payload = response.json()
    assert response.headers["cache-control"] == "no-store"
    assert payload["ok"] is True
    assert (payload["run_id"], payload["agent_id"], payload["label"],
            payload["role"]) == ("20261028-153000-a1b2c3", "Habermas",
                                 "Jürgen Habermas", "speaker")
    assert payload["turns_observed"] == 1
    assert payload["pending"] is False
    assert payload["log_path"] == LOG_REL
    assert payload["updated"] == UPDATED
    assert payload["entries"] == [{
        "turn": 1, "speaker_label": "Ludwig Wittgenstein",
        "public_claim": "Rules are prior to meaning.",
        "relation": "ibis:rebuts", "targets": ["turn_001"],
        "stance": "conflict", "note": "He ignores the lifeworld.",
        "fallback": False, "aspect": None,
    }]
    assert payload["rdf"].startswith("@prefix")
    assert str(project_vault) not in response.text


def test_personal_log_pending_while_a_running_run_has_no_entries(project_vault):
    run_dir = _write_run(project_vault, status="running", entries=())
    payload = _ok_payload(_get_log(run_dir), project_vault)
    assert payload["pending"] is True
    assert payload["entries"] == []
    assert payload["rdf"] == ""
    assert "updated" not in payload
    assert payload["run_id"] == RUN_ID
    assert payload["agent_id"] == "Habermas"
    assert payload["label"] == "Jürgen Habermas"
    assert payload["role"] == "speaker"


def test_personal_log_pending_while_a_running_run_has_no_log_file(
        project_vault):
    run_dir = _write_run(project_vault, status="running", write_log=False)
    payload = _ok_payload(_get_log(run_dir), project_vault)
    assert payload["pending"] is True
    assert payload["entries"] == []
    assert payload["rdf"] == ""


def test_personal_log_completed_run_with_a_missing_log_is_refused(
        project_vault):
    run_dir = _write_run(project_vault, status="completed", write_log=False)
    _error_payload(_get_log(run_dir), project_vault)


# ── personal log: identity refusals ────────────────────────────────────────

def test_personal_log_refuses_an_unknown_run_folder(project_vault):
    ghost = _runs_dir(project_vault) / "20991231-235959-ffffff"
    _error_payload(_get_log(ghost), project_vault)


def test_personal_log_refuses_an_unknown_agent_id(project_vault):
    run_dir = _write_run(project_vault)
    _error_payload(_get_log(run_dir, agent_id="NoSuchAgent"), project_vault,
                   "NoSuchAgent")


def test_personal_log_refuses_an_agent_absent_from_roster_agents(
        project_vault):
    agents = [_agent_row(agent_id)
              for agent_id in ("Wittgenstein", "Newton")]
    manifest = _manifest(agents=agents)
    manifest["roster"]["participants"] = [
        "Habermas", "Wittgenstein", "Newton"]
    run_dir = _write_run(project_vault, manifest=manifest)
    _error_payload(_get_log(run_dir, agent_id="Habermas"), project_vault,
                   "Habermas")


@pytest.mark.parametrize("run_dir", ["", "   "])
def test_personal_log_refuses_a_blank_run_dir(run_dir, project_vault):
    _write_run(project_vault)
    _error_payload(_get_log(run_dir), project_vault, "run_dir")


@pytest.mark.parametrize("field", ["user_id", "project_id", "agent_id"])
def test_personal_log_requires_every_identity_parameter(
        field, project_vault):
    run_dir = _write_run(project_vault)
    overrides = {field: ""}
    _error_payload(_get_log(run_dir, **overrides), project_vault, field)


# ── personal log: path containment ─────────────────────────────────────────

def test_personal_log_refuses_an_absolute_run_dir(project_vault):
    run_dir = _write_run(project_vault)
    _error_payload(
        _get_log(str(run_dir.resolve())), project_vault, "run_dir")


def test_personal_log_refuses_a_run_dir_with_dot_dot(project_vault):
    _write_run(project_vault)
    _error_payload(
        _get_log("04_Workflows/../04_Workflows/parliamentary_deliberation"),
        project_vault, "run_dir")


def test_personal_log_refuses_a_run_dir_with_a_backslash(project_vault):
    _write_run(project_vault)
    _error_payload(
        _get_log("04_Workflows\\parliamentary_deliberation\\runs"),
        project_vault, "run_dir")


def test_personal_log_refuses_a_run_dir_symlinked_outside_the_vault(
        project_vault, tmp_path):
    outside = tmp_path / "outside-run"
    outside.mkdir()
    (outside / "run.json").write_text(
        json.dumps(_manifest()), encoding="utf-8")
    (outside / LOG_REL).parent.mkdir(parents=True)
    (outside / LOG_REL).write_text("placeholder", encoding="utf-8")
    link = _runs_dir(project_vault) / RUN_ID
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(outside, target_is_directory=True)

    _error_payload(
        _get_log("04_Workflows/parliamentary_deliberation/runs/" + RUN_ID),
        project_vault, "run_dir")


def test_personal_log_refuses_an_absolute_manifest_log_path(project_vault):
    run_dir = _write_run(project_vault)
    outside = project_vault / "outside-log.md"
    outside.write_text("outside", encoding="utf-8")
    agents = [_agent_row("Habermas", log_path=str(outside.resolve()))]
    manifest = _manifest(agents=agents)
    (run_dir / "run.json").write_text(json.dumps(manifest), encoding="utf-8")
    _error_payload(_get_log(run_dir), project_vault, "log_path")


def test_personal_log_refuses_a_manifest_log_path_with_dot_dot(project_vault):
    run_dir = _write_run(project_vault)
    agents = [_agent_row("Habermas", log_path="agents/../run.json")]
    manifest = _manifest(agents=agents)
    (run_dir / "run.json").write_text(json.dumps(manifest), encoding="utf-8")
    _error_payload(_get_log(run_dir), project_vault, "log_path")


def test_personal_log_refuses_a_manifest_log_symlinked_outside_the_run_folder(
        project_vault, tmp_path):
    run_dir = _write_run(project_vault)
    outside = tmp_path / "outside-log.md"
    outside.write_text(
        render_personal_log(
            run_id=RUN_ID, topic="Legitimacy?", profile=_profile(),
            entries=DEFAULT_ENTRIES, updated=UPDATED),
        encoding="utf-8")
    log_file = run_dir / LOG_REL
    log_file.unlink()
    log_file.symlink_to(outside)

    _error_payload(_get_log(run_dir), project_vault, "log_path")


def test_personal_log_refuses_a_manifest_log_path_with_a_backslash(
        project_vault):
    run_dir = _write_run(project_vault)
    agents = [_agent_row("Habermas", log_path="agents\\Habermas\\log.md")]
    manifest = _manifest(agents=agents)
    (run_dir / "run.json").write_text(json.dumps(manifest), encoding="utf-8")
    _error_payload(_get_log(run_dir), project_vault, "log_path")


# ── personal log: malformed input ──────────────────────────────────────────

def test_personal_log_names_a_parse_failure_without_the_vault_path(
        project_vault):
    run_dir = _write_run(project_vault)
    log_file = run_dir / LOG_REL
    text = log_file.read_text(encoding="utf-8")
    assert "**My stance:** conflict\n" in text
    log_file.write_text(
        text.replace("**My stance:** conflict\n", ""), encoding="utf-8")

    payload = _error_payload(_get_log(run_dir), project_vault)
    assert "My stance" in payload["error"]


def test_personal_log_refuses_an_unparsable_manifest(project_vault):
    run_dir = _write_run(project_vault)
    (run_dir / "run.json").write_text("{not json", encoding="utf-8")
    _error_payload(_get_log(run_dir), project_vault, "run.json")


# ── run discovery for the private-log dashboard ────────────────────────────

def _write_run_for(vault, run_id, *, started_at, agent_ids,
                   status="completed"):
    """A real run folder whose manifest names *agent_ids* on its roster."""
    manifest = _manifest(status=status)
    manifest["run_id"] = run_id
    manifest["started_at"] = started_at
    manifest["roster"]["agents"] = [_agent_row(agent_id)
                                    for agent_id in agent_ids]
    run_dir = _runs_dir(vault) / run_id
    run_dir.mkdir(parents=True)
    (run_dir / "run.json").write_text(
        json.dumps(manifest), encoding="utf-8")
    return run_dir


def _get_runs(project_vault, **overrides):
    params = {
        "user_id": "alice", "project_id": "thesis", "agent_id": "Habermas",
    }
    params.update(overrides)
    return CLIENT.get(RUNS_URL, params=params)


def test_runs_lists_only_this_agents_runs_newest_first(project_vault):
    older = _write_run_for(
        project_vault, "20261028-120000-aaaaaa",
        started_at="2026-10-28T12:00:00Z",
        agent_ids=("Habermas", "Wittgenstein"))
    newer = _write_run_for(
        project_vault, "20261028-160000-bbbbbb",
        started_at="2026-10-28T16:00:00Z",
        agent_ids=("Habermas", "Newton"))
    _write_run_for(
        project_vault, "20261028-170000-cccccc",
        started_at="2026-10-28T17:00:00Z",
        agent_ids=("Wittgenstein", "Newton"))

    response = _get_runs(project_vault)
    _assert_uncached(response)
    payload = response.json()
    assert payload["ok"] is True, payload
    assert [row["run_id"] for row in payload["runs"]] == [
        newer.name, older.name]
    assert payload["runs"][0] == {
        "run_dir": _run_rel(newer),
        "run_id": newer.name,
        "status": "completed",
        "started_at": "2026-10-28T16:00:00Z",
        "topic": "Legitimacy?",
        "canvas_path": "conversation.canvas",
        "label": "Jürgen Habermas",
        "log_path": "agents/Habermas/personal_obsidian_logs.md",
    }
    assert str(project_vault) not in response.text


def test_runs_is_empty_when_the_agent_has_never_run(project_vault):
    payload = _ok_payload(_get_runs(project_vault), project_vault)
    assert payload["runs"] == []


def test_runs_skips_malformed_and_symlinked_folders(project_vault, tmp_path):
    good = _write_run_for(
        project_vault, "20261028-160000-bbbbbb",
        started_at="2026-10-28T16:00:00Z", agent_ids=("Habermas",))
    broken = _runs_dir(project_vault) / "20261028-170000-cccccc"
    broken.mkdir(parents=True)
    (broken / "run.json").write_text("{not json", encoding="utf-8")

    outside = tmp_path / "outside-run"
    outside.mkdir()
    (outside / "run.json").write_text(
        json.dumps(_manifest()), encoding="utf-8")
    link = _runs_dir(project_vault) / "20261028-180000-dddddd"
    link.symlink_to(outside, target_is_directory=True)

    payload = _ok_payload(_get_runs(project_vault), project_vault)
    assert [row["run_id"] for row in payload["runs"]] == [good.name]


@pytest.mark.parametrize("field", ["user_id", "project_id", "agent_id"])
def test_runs_requires_every_identity_parameter(field, project_vault):
    _write_run_for(
        project_vault, "20261028-160000-bbbbbb",
        started_at="2026-10-28T16:00:00Z", agent_ids=("Habermas",))
    _error_payload(_get_runs(project_vault, **{field: ""}),
                   project_vault, field)
