"""Deliberation preflight: real temp vaults, real scheme Markdown, no doubles.

Every roster and preview test here builds an actual Obsidian research vault
under ``tmp_path`` and parses the actual scheme note from disk. Provider
resolution is redirected only through the real ``dh_config`` settings seam;
the keyless tests leave the enclave empty on purpose.
"""

import json
import re
import sys
import threading
import time
from pathlib import Path

import openai
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402,F401 — binds talos_src and the engine roots

from talos_src.core.deliberation.artifacts import (  # noqa: E402
    parse_personal_log,
)
from talos_src.core.deliberation.engine import (  # noqa: E402
    _prepare_run,
    preview_deliberation,
    run_deliberation,
)
from talos_src.core.deliberation.types import (  # noqa: E402
    DEFAULT_MAX_CHARS,
    DEFAULT_SCHEME_PATH,
    MAX_CONTEXT_CHARS,
    DeliberationError,
    DeliberationOptions,
    DeliberationScheme,
    RunControl,
)
from tests.deliberation_stub import LoopbackServer  # noqa: E402

SCHEME_DIR = Path("04_Workflows") / "parliamentary_deliberation"
SCHEME_REL = "04_Workflows/parliamentary_deliberation/scheme.md"
HABERMAS_REL = "04_Workflows/parliamentary_deliberation/Habermas.md"

# The supplied full-length scheme: eight turns cycling the three personas, so
# the call-count arithmetic (8 * observers) is the one the real vault uses.
SCHEME_MD = """| Turn | Persona | Dialectical Move | Target Concept | Primary Ontology Link |
| --- | --- | --- | --- | --- |
| 1 | Habermas | Initial Stance | Communicative Action & Validity Claims | ibis:Position |
| 2 | Wittgenstein | Lateral Reframe | Language-Games & Meaning as Use | ibis:reframes |
| 3 | Newton | Structural Counter | Force Vectors | ibis:Position |
| 4 | Habermas | Rebuttal & Synthesis | Unforced Force of Reason | ibis:rebuts |
| 5 | Wittgenstein | Non-Linear Pivot | Poetic Redescription | ibis:reframes |
| 6 | Newton | Mathematical Defense | Applied Impulse | aif:conflicts |
| 7 | Wittgenstein | Deconstruction | Meaning vs. Mechanics | ibis:rebuts |
| 8 | Habermas | Final Synthesis | Communicative Power | ibis:respondsTo |
"""

# Malformed YAML that still declares itself an agent node: the scanner must
# recognise it so the vault roster can report an unreadable note instead of
# silently dropping it.
BROKEN_NOTE = """---
type: agent-workflow-node
label: Broken Agent
model: deepseek-chat
temperature: [0.7
---
Broken body.
"""


def _note_text(*, agent_id=None, label=None, model="deepseek-chat",
               temperature=None, stage=None, body="Persona body.",
               node_type="agent-workflow-node"):
    lines = ["---", f"type: {node_type}"]
    if agent_id is not None:
        lines.append(f'agent_id: "{agent_id}"')
    if label is not None:
        lines.append(f'label: "{label}"')
    lines.append('pipeline: "deliberation"')
    if model is not None:
        lines.append(f'model: "{model}"')
    if stage is not None:
        lines.append(f"stage: {stage}")
    if temperature is not None:
        lines.append(f"temperature: {temperature}")
    lines.append("---")
    return "\n".join(lines) + "\n" + body + "\n"


def _write_note(path, **kwargs):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_note_text(**kwargs), encoding="utf-8")


def _scheme_md(rows):
    table = ["| Turn | Persona | Dialectical Move | Target Concept "
             "| Primary Ontology Link |",
             "| --- | --- | --- | --- | --- |"]
    for index, speaker in enumerate(rows, start=1):
        table.append(
            f"| {index} | {speaker} | Move {index} | Concept {index} "
            "| ibis:Position |")
    return "\n".join(table) + "\n"


def _seed_vault(tmp_path, turns=None):
    """A complete research vault: three personas, an extra agent and bad notes.

    ``ExtraAgent`` is the unrelated-but-valid node: invisible to the scheme
    roster, an observer under ``observer_roster="vault"``. ``Habermas`` is
    declared twice so the duplicate-id rule has a deterministic winner.

    ``turns`` replaces the supplied eight-turn scheme with a shorter cycle of
    Habermas and Wittgenstein rows, e.g. ``turns=3`` is
    ``Habermas, Wittgenstein, Habermas`` for the persistent-session proof.
    """
    vault = (tmp_path / "data" / "users" / "alice" / "projects" / "thesis"
             / "Verse" / "02.research_vault")
    scheme_dir = vault / SCHEME_DIR
    storage = scheme_dir / "storage"
    storage.mkdir(parents=True)

    _write_note(scheme_dir / "Habermas.md", label="Jürgen Habermas",
                temperature='"0.7"', stage='"speaker"',
                body="You are Jürgen Habermas. [cite: 3]")
    _write_note(scheme_dir / "Wittgenstein.md", label="Ludwig Wittgenstein",
                model="deepseek-reasoner", temperature=0.3, stage='""',
                body="You are Ludwig Wittgenstein.")
    _write_note(scheme_dir / "Newton.md", label="Isaac Newton",
                temperature=0.2, body="You are Isaac Newton.")

    _write_note(storage / "ExtraAgent.md", label="Extra Agent",
                body="You are an extra observer.")
    _write_note(storage / "NoModel.md", label="No Model", model=None,
                body="No model here.")
    _write_note(storage / "EmptyObserver.md", label="Empty Observer",
                body="[cite: 7]")
    (storage / "Broken.md").write_text(BROKEN_NOTE, encoding="utf-8")

    # Same effective id ("Habermas") on a later path; the lexicographically
    # first note must win, so both carry the same content.
    _write_note(vault / "05_Archive" / "Habermas.md", label="Jürgen Habermas",
                temperature='"0.7"', stage='"speaker"',
                body="You are Jürgen Habermas. [cite: 3]")

    if turns is None:
        scheme_text = SCHEME_MD
    else:
        cycle = ("Habermas", "Wittgenstein")
        scheme_text = _scheme_md([cycle[index % len(cycle)]
                                  for index in range(turns)])
    scheme_dir.joinpath("scheme.md").write_text(scheme_text, encoding="utf-8")
    (vault / DEFAULT_SCHEME_PATH).write_text(scheme_text, encoding="utf-8")
    return vault


def _configure_engine(tmp_path, monkeypatch):
    """Point the engine at ``tmp_path`` and a deterministic, keyless provider."""
    from src.config import config as dh_config

    monkeypatch.setattr(dh_config, "project_root", tmp_path)
    monkeypatch.setenv("LLM_PROVIDER", "deepseek")
    monkeypatch.delenv("DEEPSEEK_KEY", raising=False)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setattr(dh_config, "llm_provider", "deepseek")
    monkeypatch.setattr(dh_config, "llm_api_key", "")
    monkeypatch.setattr(dh_config, "llm_model", "deepseek-chat")


@pytest.fixture
def vault(tmp_path, monkeypatch):
    """Real temp vault plus a deterministic, keyless DeepSeek provider."""
    _configure_engine(tmp_path, monkeypatch)
    return _seed_vault(tmp_path)


def _preview(vault, *, scheme=SCHEME_REL, topic="Legitimacy?", **kwargs):
    return preview_deliberation(
        user_id="alice", project_id="thesis", topic=topic,
        scheme=scheme, **kwargs)


def _agent(preview, agent_id):
    return next(row for row in preview["agents"]
                if row["agent_id"] == agent_id)


# ── roster and preview ───────────────────────────────────────────────────────

def test_scheme_roster_never_loads_unrelated_vault_agents(vault):
    preview = _preview(vault)

    assert preview["participants"] == ["Habermas", "Wittgenstein", "Newton"]
    assert preview["observers"] == ["Habermas", "Newton", "Wittgenstein"]
    assert [a["agent_id"] for a in preview["agents"]] == [
        "Habermas", "Wittgenstein", "Newton"]
    assert preview["agents"][0]["role"] == "speaker"
    assert preview["agents"][0]["temperature"] == 0.7
    assert preview["agents"][0]["log_path"] is None
    assert preview["provider_calls"] == 8 + 16

    habermas = preview["agents"][0]
    assert habermas["label"] == "Jürgen Habermas"
    assert habermas["model"] == "deepseek-chat"
    assert habermas["stage"] == "speaker"
    assert habermas["note_path"] == HABERMAS_REL
    assert _agent(preview, "Newton")["stage"] is None
    assert _agent(preview, "Wittgenstein")["stage"] is None


def test_preview_describes_the_turn_plan(vault):
    preview = _preview(vault)

    assert preview["scheme_path"] == SCHEME_REL
    assert len(preview["turns"]) == 8
    assert preview["turns"][0] == {
        "index": 1,
        "speaker": "Habermas",
        "label": "Jürgen Habermas",
        "move": "Initial Stance",
        "target_concept": "Communicative Action & Validity Claims",
    }
    # The turn dict carries exactly the five fields the workspace consumes.
    assert set(preview["turns"][0]) == {
        "index", "speaker", "label", "move", "target_concept"}
    assert isinstance(preview["skipped"], list)
    assert isinstance(preview["warnings"], list)


def test_note_label_and_quoted_temperature_resolve(vault):
    """Review focus: the note's ``label`` and a quoted ``temperature``."""
    preview = _preview(vault)

    habermas = _agent(preview, "Habermas")
    assert habermas["label"] == "Jürgen Habermas"
    assert habermas["temperature"] == 0.7


def test_preview_accepts_an_empty_topic(vault):
    preview = _preview(vault, topic="")

    assert preview["participants"] == ["Habermas", "Wittgenstein", "Newton"]


def test_vault_roster_adds_valid_agents_and_skips_invalid_ones(vault):
    preview = _preview(
        vault, options=DeliberationOptions(observer_roster="vault"))

    assert "ExtraAgent" in preview["observers"]
    assert preview["observers"] == sorted(preview["observers"])
    assert {"agent_id": "NoModel", "reason": "note has no model"} in \
        preview["skipped"]
    assert preview["agents"][-1]["agent_id"] == "ExtraAgent"
    assert preview["agents"][-1]["role"] == "observer"
    assert preview["provider_calls"] == 8 + 24
    assert preview["observers"] == [
        "ExtraAgent", "Habermas", "Newton", "Wittgenstein"]


def test_vault_roster_skips_unreadable_and_empty_prompt_notes(vault):
    preview = _preview(
        vault, options=DeliberationOptions(observer_roster="vault"))

    assert {"agent_id": "Broken", "reason": "note is unreadable"} in \
        preview["skipped"]
    assert {"agent_id": "EmptyObserver",
            "reason": "note has an empty system prompt"} in preview["skipped"]
    assert "observer_skipped: Broken (note is unreadable)" in \
        preview["warnings"]
    assert ("observer_skipped: EmptyObserver "
            "(note has an empty system prompt)") in preview["warnings"]
    assert "Broken" not in preview["observers"]
    assert "EmptyObserver" not in preview["observers"]


def test_scheme_roster_creates_no_private_logs_for_unrelated_agents(vault):
    preview = _preview(vault)

    assert "ExtraAgent" not in preview["observers"]
    assert "ExtraAgent" not in [a["agent_id"] for a in preview["agents"]]
    assert preview["skipped"] == []
    scheme_dir = vault / SCHEME_DIR
    assert not (scheme_dir / "runs").exists()
    assert list(vault.rglob("personal_obsidian_logs.md")) == []


def test_duplicate_vault_agent_ids_choose_the_first_path_and_warn(vault):
    preview = _preview(vault)

    habermas = _agent(preview, "Habermas")
    assert habermas["note_path"] == HABERMAS_REL
    assert (f"duplicate agent id 'Habermas'; using {HABERMAS_REL}"
            in preview["warnings"])


def test_default_scheme_path_is_used_for_an_empty_scheme(vault):
    preview = _preview(vault, scheme="")

    assert preview["scheme_path"] == DEFAULT_SCHEME_PATH


# ── request and scheme-path validation ───────────────────────────────────────

@pytest.mark.parametrize("kwargs, expected", [
    ({"user_id": ""}, "user_id"),
    ({"project_id": " "}, "project_id"),
    ({"max_chars": True}, "max_chars"),
    ({"max_chars": 19}, "max_chars"),
    ({"max_chars": 2001}, "max_chars"),
    ({"max_chars": "100"}, "max_chars"),
    ({"scheme": 5}, "scheme"),
])
def test_request_validation_names_the_field(vault, kwargs, expected):
    base = {"user_id": "alice", "project_id": "thesis",
            "topic": "Legitimacy?", "scheme": SCHEME_REL}
    base.update(kwargs)

    with pytest.raises(DeliberationError, match=expected):
        _prepare_run(**base, build_clients=False)


def test_empty_topic_is_refused_for_a_run_but_allowed_for_preview(vault):
    with pytest.raises(DeliberationError, match="topic"):
        _prepare_run(user_id="alice", project_id="thesis", topic="  ",
                     scheme=SCHEME_REL, build_clients=False)

    assert _preview(vault, topic="   ")["participants"] == [
        "Habermas", "Wittgenstein", "Newton"]


def test_overlong_topic_is_refused(vault):
    with pytest.raises(DeliberationError, match="topic"):
        _prepare_run(user_id="alice", project_id="thesis", topic="x" * 1001,
                     scheme=SCHEME_REL, build_clients=False)


def test_prepare_run_trims_the_topic(vault):
    prepared = _prepare_run(
        user_id="alice", project_id="thesis", topic="  Legitimacy?  ",
        scheme=SCHEME_REL, build_clients=False)

    assert prepared["topic"] == "Legitimacy?"


def test_invalid_options_are_wrapped_as_deliberation_errors(vault):
    with pytest.raises(DeliberationError, match="observer_roster"):
        _preview(vault, options=DeliberationOptions(observer_roster="sideways"))


@pytest.mark.parametrize("value", [
    "/absolute/scheme.md",
    "04_Workflows/../escape.md",
    "04_Workflows/parliamentary_deliberation/scheme.txt",
    "04_Workflows/parliamentary_deliberation/missing.md",
])
def test_scheme_path_refusal_names_the_offending_value(vault, value):
    with pytest.raises(DeliberationError, match=re.escape(value)):
        _preview(vault, scheme=value)


def test_symlinked_scheme_escaping_the_vault_is_refused(vault, tmp_path):
    outside = tmp_path / "outside_scheme.md"
    outside.write_text(SCHEME_MD, encoding="utf-8")
    link = vault / SCHEME_DIR / "linked.md"
    link.symlink_to(outside)
    value = "04_Workflows/parliamentary_deliberation/linked.md"

    with pytest.raises(DeliberationError, match=re.escape(value)):
        _preview(vault, scheme=value)


def test_missing_vault_is_refused(tmp_path, monkeypatch):
    from src.config import config as dh_config

    monkeypatch.setattr(dh_config, "project_root", tmp_path)

    with pytest.raises(DeliberationError, match="02.research_vault"):
        preview_deliberation(user_id="alice", project_id="thesis", topic="",
                             scheme=SCHEME_REL)


# ── participant validation ───────────────────────────────────────────────────

def test_missing_scheme_speaker_names_the_speaker(vault):
    scheme = vault / SCHEME_DIR / "ghost.md"
    scheme.write_text(_scheme_md(["Ghost"]), encoding="utf-8")

    with pytest.raises(DeliberationError, match="Ghost"):
        _preview(vault, scheme="04_Workflows/parliamentary_deliberation/ghost.md")


def test_blank_persona_prompt_names_the_speaker(vault):
    _write_note(vault / SCHEME_DIR / "Newton.md", label="Isaac Newton",
                temperature=0.2, body="[cite: 11]")

    with pytest.raises(DeliberationError, match="Newton"):
        _preview(vault)


def test_participant_without_a_raw_model_names_the_speaker(vault):
    _write_note(vault / SCHEME_DIR / "Newton.md", label="Isaac Newton",
                model=None, temperature=0.2, body="You are Isaac Newton.")

    with pytest.raises(DeliberationError, match="Newton"):
        _preview(vault)


def test_two_speaker_names_resolving_to_one_agent_id_are_refused(vault):
    _write_note(vault / SCHEME_DIR / "habermas_alias.md", agent_id="Habermas",
                label="Alias Habermas", body="You are an alias Habermas.")
    scheme = vault / SCHEME_DIR / "alias_scheme.md"
    scheme.write_text(_scheme_md(["Habermas", "habermas_alias"]),
                      encoding="utf-8")

    with pytest.raises(DeliberationError, match=re.escape("agent id 'Habermas'")):
        _preview(
            vault,
            scheme="04_Workflows/parliamentary_deliberation/alias_scheme.md")


# ── preflight contract and provider clients ──────────────────────────────────

def test_prepare_run_returns_the_contract(vault):
    prepared = _prepare_run(
        user_id="alice", project_id="thesis", topic="Legitimacy?",
        scheme=SCHEME_REL, build_clients=False)

    assert set(prepared) == {
        "vault_root", "scheme", "scheme_rel_path", "roster", "profiles",
        "options", "topic", "max_chars", "clients", "warnings",
    }
    assert prepared["vault_root"] == vault.resolve()
    assert isinstance(prepared["scheme"], DeliberationScheme)
    assert prepared["scheme_rel_path"] == SCHEME_REL
    assert prepared["options"] == DeliberationOptions()
    assert prepared["max_chars"] == DEFAULT_MAX_CHARS
    assert prepared["clients"] == {}
    assert isinstance(prepared["warnings"], list)
    assert [profile.agent_id for profile in prepared["profiles"]] == [
        "Habermas", "Wittgenstein", "Newton"]
    assert prepared["profiles"][0].system_prompt == \
        "You are Jürgen Habermas."


def test_preview_needs_no_provider_key(vault):
    # The fixture leaves the enclave and the environment keyless.
    preview = _preview(vault)

    assert preview["participants"] == ["Habermas", "Wittgenstein", "Newton"]


def test_prepare_run_without_a_key_names_the_provider(vault):
    with pytest.raises(DeliberationError, match="LLM API key") as caught:
        _prepare_run(user_id="alice", project_id="thesis",
                     topic="Legitimacy?", scheme=SCHEME_REL)

    assert "loopback" not in str(caught.value)
    assert not (vault / SCHEME_DIR / "runs").exists()


def test_prepare_run_builds_one_client_per_effective_model(vault, monkeypatch):
    from src.config import config as dh_config

    _write_note(vault / SCHEME_DIR / "Newton.md", label="Isaac Newton",
                model="deepseek-reasoner", temperature=0.2,
                body="You are Isaac Newton.")
    monkeypatch.setattr(dh_config, "llm_api_key", "loopback-key")
    monkeypatch.setattr(dh_config, "llm_base_url", "http://127.0.0.1:9999/v1")

    prepared = _prepare_run(
        user_id="alice", project_id="thesis", topic="Legitimacy?",
        scheme=SCHEME_REL)

    assert set(prepared["clients"]) == {"deepseek-chat", "deepseek-reasoner"}
    for client in prepared["clients"].values():
        assert str(client.base_url).rstrip("/") == \
            "http://127.0.0.1:9999/v1"
        assert client.api_key == "loopback-key"


def test_injected_client_maps_every_effective_model(vault):
    import openai

    _write_note(vault / SCHEME_DIR / "Newton.md", label="Isaac Newton",
                model="deepseek-reasoner", temperature=0.2,
                body="You are Isaac Newton.")
    injected = openai.OpenAI(
        api_key="loopback", base_url="http://127.0.0.1:9999/v1")

    prepared = _prepare_run(
        user_id="alice", project_id="thesis", topic="Legitimacy?",
        scheme=SCHEME_REL, client=injected)

    assert prepared["clients"] == {
        "deepseek-chat": injected, "deepseek-reasoner": injected}


def test_a_binding_note_resolves_to_the_canonical_prompt(
        tmp_path, monkeypatch):
    """After --rewrite-bindings the vault body is a pointer, not a prompt."""
    from talos_src.core.agent.identity import agent_library_dir

    _configure_engine(tmp_path, monkeypatch)
    vault = _seed_vault(tmp_path, turns=1)
    canonical = agent_library_dir("alice") / "Habermas" / "agent.md"
    canonical.parent.mkdir(parents=True)
    canonical.write_text(
        _note_text(agent_id="Habermas", label="Jürgen Habermas",
                   temperature=0.7, body="CANONICAL HABERMAS PROMPT."),
        encoding="utf-8")
    _write_note(vault / SCHEME_DIR / "Habermas.md", label="Jürgen Habermas",
                temperature='"0.7"', stage='"speaker"',
                body="Canonical record: agents/Habermas/agent.md")

    with LoopbackServer() as stub:
        client = openai.OpenAI(api_key="loopback", base_url=stub.base_url)
        events = list(run_deliberation(
            user_id="alice", project_id="thesis", topic="Legitimacy?",
            scheme=SCHEME_REL, max_chars=100, client=client,
        ))

    assert events[-1]["ok"] is True
    active = [request for request in stub.state.requests
              if "MODE: ACTIVE SPEAKER"
              in request["messages"][-1]["content"]]
    assert active
    assert active[0]["messages"][0]["content"].startswith(
        "CANONICAL HABERMAS PROMPT.")


def test_vault_roster_builds_a_client_for_every_observer(vault, monkeypatch):
    from src.config import config as dh_config

    _write_note(vault / SCHEME_DIR / "storage" / "ExtraAgent.md",
                label="Extra Agent", model="deepseek-reasoner",
                body="You are an extra observer.")
    monkeypatch.setattr(dh_config, "llm_api_key", "loopback-key")
    monkeypatch.setattr(dh_config, "llm_base_url", "http://127.0.0.1:9999/v1")

    prepared = _prepare_run(
        user_id="alice", project_id="thesis", topic="Legitimacy?",
        scheme=SCHEME_REL,
        options=DeliberationOptions(observer_roster="vault"))

    assert [profile.agent_id for profile in prepared["roster"].observers] == [
        "ExtraAgent", "Habermas", "Newton", "Wittgenstein"]
    assert set(prepared["clients"]) == {
        "deepseek-chat", "deepseek-reasoner"}
    assert {"agent_id": "NoModel", "reason": "note has no model"} in \
        prepared["roster"].skipped
    assert "observer_skipped: NoModel (note has no model)" in \
        prepared["warnings"]


def test_validation_failure_creates_no_run_directory(vault):
    with pytest.raises(DeliberationError, match="observer_roster"):
        _preview(vault, options=DeliberationOptions(
            observer_roster="sideways"))

    assert not (vault / SCHEME_DIR / "runs").exists()


# ── the run: real loopback server, persistent sessions, NDJSON events ────────

def _run_folder(vault, events):
    return vault / events[0]["run_dir"]


def test_engine_runs_three_turns_with_persistent_sessions(
        tmp_path, monkeypatch):
    _configure_engine(tmp_path, monkeypatch)
    vault = _seed_vault(tmp_path, turns=3)
    with LoopbackServer() as stub:
        client = openai.OpenAI(api_key="loopback", base_url=stub.base_url)
        events = list(run_deliberation(
            user_id="alice", project_id="thesis", topic="Legitimacy?",
            scheme="04_Workflows/parliamentary_deliberation/scheme.md",
            max_chars=100, client=client,
        ))

    # 1. The event stream, in order.
    assert [event["type"] for event in events] == [
        "start", "turn_start", "turn", "observations",
        "turn_start", "turn", "observations",
        "turn_start", "turn", "observations", "final",
    ]
    start, final = events[0], events[-1]
    assert final["ok"] is True and final["status"] == "completed"
    assert final["turns_completed"] == 3
    # Three active calls over the real socket. The 3-turn scheme names two
    # personas (Habermas, Wittgenstein, Habermas), so Newton never speaks and
    # each turn has exactly one other participant on the observer wall.
    assert len(stub.state.requests) == 3 + 3
    assert stub.state.active_calls == 3
    assert stub.state.observer_calls == 3

    requests = stub.state.requests
    # 2. Every request carries its persona's own note model, not one constant:
    #    Habermas declares deepseek-chat and Wittgenstein deepseek-reasoner.
    expected_models = {
        "You are Jürgen Habermas.": "deepseek-chat",
        "You are Ludwig Wittgenstein.": "deepseek-reasoner",
    }
    models_seen = {persona: set() for persona in expected_models}
    for request in requests:
        system = request["messages"][0]["content"]
        for persona in expected_models:
            if system.startswith(persona):
                models_seen[persona].add(request["model"])
                break
    assert models_seen == {
        persona: {model} for persona, model in expected_models.items()}
    assert requests[0]["messages"][0]["content"].startswith(
        "You are Jürgen Habermas.")
    assert requests[1]["messages"][0]["content"].startswith(
        "You are Ludwig Wittgenstein.")
    assert requests[2]["messages"][0]["content"].startswith(
        "You are Ludwig Wittgenstein.")
    assert "MODE: ACTIVE SPEAKER" in requests[0]["messages"][-1]["content"]
    assert "MODE: OBSERVER" in requests[1]["messages"][-1]["content"]

    # 3. Turn 3's active request carries turn 1's prompt and raw reply, so the
    #    Habermas session is one persistent conversation.
    turn_one_user = requests[0]["messages"][-1]["content"]
    turn_one_reply = stub.state.active_reply(turn_one_user, 0)
    turn_three_messages = requests[4]["messages"]
    assert {"role": "user", "content": turn_one_user} in turn_three_messages
    assert {"role": "assistant", "content": turn_one_reply} in \
        turn_three_messages
    # The observer exchange on turn 2 is in that same history too.
    assert any(message["role"] == "assistant"
               and message["content"].startswith('{"stance"')
               for message in turn_three_messages)

    # 4. Every active prompt after turn 1 sees all prior replies and ids.
    turn_two_prompt = requests[2]["messages"][-1]["content"]
    assert "Active claim 0." in turn_two_prompt
    assert "turn_001" in turn_two_prompt
    turn_three_prompt = requests[4]["messages"][-1]["content"]
    for prior in ("Active claim 0.", "Active claim 1.", "turn_001", "turn_002"):
        assert prior in turn_three_prompt

    # 5. Committed replies respect the ceiling.
    turn_events = [event for event in events if event["type"] == "turn"]
    assert [event["turn"]["reply"] for event in turn_events] == [
        "Active claim 0.", "Active claim 1.", "Active claim 2."]
    for event in turn_events:
        record = event["turn"]
        assert record["char_count"] == len(record["reply"]) <= 100
        assert record["max_chars"] == 100
        assert record["truncated"] is False
        assert record["responds_to"] == ["topic"]
        assert record["relation"] == "ibis:respondsTo"
        assert event["timing"]["active_attempt_count"] == 1
        assert event["timing"]["observer_call_count"] == 1
        assert isinstance(event["timing"]["prompt_tokens"], int)
        assert isinstance(event["timing"]["total_tokens"], int)

    # 6. The run folder, its public artifacts and one log per observer.
    run_dir = _run_folder(vault, events)
    assert run_dir.is_dir()
    for name in ("conversation.canvas", "conversation.md",
                 "conversation.ttl", "run.json", "timings.json"):
        assert (run_dir / name).is_file()
    for agent_id in ("Habermas", "Wittgenstein"):
        assert (run_dir / "agents" / agent_id
                / "personal_obsidian_logs.md").is_file()

    # 7. The speaker's deterministic self-observation opens its own log.
    habermas_log = parse_personal_log(
        (run_dir / "agents" / "Habermas"
         / "personal_obsidian_logs.md").read_text(encoding="utf-8"))
    first_entry = habermas_log.entries[0]
    assert (first_entry.turn, first_entry.stance, first_entry.note) == (
        1, "self", "I made this claim.")
    assert "**My stance:** self" in (
        run_dir / "agents" / "Habermas"
        / "personal_obsidian_logs.md").read_text(encoding="utf-8")
    assert "**Private note:** I made this claim." in (
        run_dir / "agents" / "Habermas"
        / "personal_obsidian_logs.md").read_text(encoding="utf-8")
    assert habermas_log.turns_observed == 3

    # 8. No private note or system prompt reaches a public artifact.
    public_text = "\n".join(
        (run_dir / name).read_text(encoding="utf-8")
        for name in ("conversation.canvas", "conversation.md",
                     "conversation.ttl"))
    for secret in ("Private note", "I made this claim.",
                   "You are one participant in a structured deliberation",
                   "You are Jürgen Habermas.",
                   "You are Ludwig Wittgenstein.",
                   "You are Isaac Newton.",
                   "MODE: OBSERVER", "MODE: ACTIVE SPEAKER"):
        assert secret not in public_text

    # 9. The final timing is the same RunTiming the report serializes.
    report = json.loads((run_dir / "timings.json").read_text(encoding="utf-8"))
    summary = final["timing"]
    assert summary["duration_ms"] == report["duration_ms"]
    assert summary["setup_ms"] == report["phase_totals"]["setup_ms"]
    assert summary["turns_ms"] == report["phase_totals"]["turns_ms"]
    assert summary["teardown_ms"] == report["phase_totals"]["teardown_ms"]
    assert summary["active_ms"] == report["phase_totals"]["active_ms"]
    assert summary["observer_wall_ms"] == \
        report["phase_totals"]["observer_wall_ms"]
    assert summary["observer_compute_ms"] == \
        report["phase_totals"]["observer_compute_ms"]
    assert summary["model_ms"] == report["phase_totals"]["model_ms"]
    assert summary["provider_calls"] == report["counts"]["provider_calls"] == 6
    assert summary["retries"] == report["counts"]["retries"] == 0
    assert summary["total_tokens"] == report["tokens"]["total"]
    assert summary["tokens_complete"] == report["tokens"]["complete"] is True
    assert summary["token_reported_calls"] == \
        report["tokens"]["reported_calls"] == 6
    assert summary["token_missing_calls"] == \
        report["tokens"]["missing_calls"] == 0
    assert summary["turns_per_minute"] == \
        report["efficiency"]["turns_per_minute"]
    assert summary["observer_parallelism"] == \
        report["efficiency"]["observer_parallelism"]

    # 10. The manifest echoes the prepared run.
    prepared = _prepare_run(
        user_id="alice", project_id="thesis", topic="Legitimacy?",
        scheme=SCHEME_REL, build_clients=False)
    manifest = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "completed"
    assert manifest["turns_completed"] == 3
    assert manifest["topic"] == "Legitimacy?"
    assert manifest["max_chars"] == 100
    assert manifest["options"] == {
        "observer_roster": "scheme", "on_disconnect": "stop",
        "token_accounting": "strict", "memory_enabled": True,
        "apopsis_live": False}
    assert manifest["roster"]["participants"] == [
        profile.agent_id for profile in prepared["roster"].participants]
    assert manifest["roster"]["observers"] == [
        profile.agent_id for profile in prepared["roster"].observers]
    assert manifest["roster"]["skipped"] == []
    assert [(turn["index"], turn["speaker"])
            for turn in manifest["scheme"]["turns"]] == [
        (turn.index, turn.speaker) for turn in prepared["scheme"].turns]
    assert [turn["speaker"] for turn in manifest["scheme"]["turns"]] == [
        "Habermas", "Wittgenstein", "Habermas"]

    # 11. The start envelope's agent rows are the store's tab-ready rows.
    assert start["run_id"] == manifest["run_id"]
    assert start["run_dir"] == f"{SCHEME_DIR.as_posix()}/runs/{start['run_id']}"
    assert start["canvas_path"] == final["artifacts"]["canvas"]
    assert start["topic"] == "Legitimacy?"
    assert start["max_chars"] == 100
    assert start["scheme"] == SCHEME_REL
    assert start["options"] == manifest["options"]
    assert start["started_at"] == report["started_at"]
    # The duplicate Habermas note is the one warning this vault always emits;
    # start and final agree because no store write adds another.
    duplicate_warning = (
        f"duplicate agent id 'Habermas'; using {HABERMAS_REL}")
    aspect_warning = "conflict stance has no aspect"
    assert duplicate_warning in start["warnings"]
    assert duplicate_warning in final["warnings"]
    assert aspect_warning in final["warnings"]
    assert start["turn_plan"] == [
        {"index": 1, "speaker": "Habermas", "label": "Jürgen Habermas",
         "move": "Move 1", "target_concept": "Concept 1"},
        {"index": 2, "speaker": "Wittgenstein",
         "label": "Ludwig Wittgenstein", "move": "Move 2",
         "target_concept": "Concept 2"},
        {"index": 3, "speaker": "Habermas", "label": "Jürgen Habermas",
         "move": "Move 3", "target_concept": "Concept 3"},
    ]
    assert set(final["artifacts"]) == {
        "canvas", "transcript", "graph", "timings", "agents"}
    assert set(start["roster"]) == {
        "participants", "observers", "skipped", "agents"}
    rows = start["roster"]["agents"]
    assert [row["agent_id"] for row in rows] == [
        "Habermas", "Wittgenstein"]
    for row in rows:
        assert set(row) == {
            "agent_id", "label", "role", "model", "temperature", "stage",
            "note_path", "log_path", "prompt_sha256", "top_p", "seed",
            "max_tokens"}
        assert row["role"] == "speaker"
        assert row["log_path"] == (
            f"agents/{row['agent_id']}/personal_obsidian_logs.md")
        assert (run_dir / row["log_path"]).is_file()
        profile = next(profile for profile in prepared["roster"].agents
                       if profile.agent_id == row["agent_id"])
        assert row["label"] == profile.label
        assert row["model"] == profile.model
        assert row["temperature"] == profile.temperature
        assert row["stage"] == profile.stage
        assert row["note_path"] == profile.note_path


def test_model_override_rewrites_every_effective_model(tmp_path, monkeypatch):
    _configure_engine(tmp_path, monkeypatch)
    vault = _seed_vault(tmp_path, turns=3)
    with LoopbackServer() as stub:
        client = openai.OpenAI(api_key="loopback", base_url=stub.base_url)
        events = list(run_deliberation(
            user_id="alice", project_id="thesis", topic="Legitimacy?",
            scheme=SCHEME_REL, max_chars=100, client=client,
            model_override="benchmark-model",
        ))

    start, final = events[0], events[-1]
    assert final["ok"] is True and final["status"] == "completed"
    assert {request["model"] for request in stub.state.requests} == {
        "benchmark-model"}
    assert {row["model"] for row in start["roster"]["agents"]} == {
        "benchmark-model"}
    run_dir = _run_folder(vault, events)
    manifest = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    assert {row["model"] for row in manifest["roster"]["agents"]} == {
        "benchmark-model"}
    report = json.loads((run_dir / "timings.json").read_text(encoding="utf-8"))
    calls = [call for turn in report["turns"]
             for call in turn["active_attempts"] + turn["observer_calls"]]
    assert calls and {call["model"] for call in calls} == {"benchmark-model"}


def test_cancel_during_a_delayed_active_call_skips_the_format_correction(
        tmp_path, monkeypatch):
    _configure_engine(tmp_path, monkeypatch)
    vault = _seed_vault(tmp_path, turns=3)
    control = RunControl(
        cancel_event=threading.Event(),
        client_disconnected=threading.Event(),
    )
    with LoopbackServer() as stub:
        stub.state.active_gate = threading.Event()
        stub.state.active_gate_at = 0
        stub.state.active_reply = lambda prompt, index: "not json"
        client = openai.OpenAI(api_key="loopback", base_url=stub.base_url)

        def _stop_while_gated():
            deadline = time.monotonic() + 5.0
            while stub.state.active_calls < 1:
                if time.monotonic() >= deadline:
                    break
                time.sleep(0.01)
            control.cancel_event.set()
            stub.state.active_gate.set()

        stopper = threading.Thread(target=_stop_while_gated, daemon=True)
        stopper.start()
        try:
            events = list(run_deliberation(
                user_id="alice", project_id="thesis", topic="Legitimacy?",
                scheme=SCHEME_REL, max_chars=100, client=client,
                control=control,
            ))
        finally:
            stub.state.active_gate.set()
            stopper.join(timeout=5.0)

    assert [event["type"] for event in events] == [
        "start", "turn_start", "final"]
    final = events[-1]
    assert final["ok"] is True and final["status"] == "stopped"
    assert final["turns_completed"] == 0
    # The stop beats the malformed reply: no correction reaches the provider.
    assert len(stub.state.requests) == 1
    run_dir = _run_folder(vault, events)
    manifest = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "stopped"


def test_format_retry_time_counts_as_active_ms(tmp_path, monkeypatch):
    _configure_engine(tmp_path, monkeypatch)
    _seed_vault(tmp_path, turns=3)

    def _active_reply(prompt, index):
        if index == 0:
            return "not json"
        return json.dumps({
            "reply": f"Active claim {index}.",
            "responds_to": ["topic"],
            "relation": "ibis:respondsTo",
        })

    with LoopbackServer() as stub:
        stub.state.active_delay = 0.05
        stub.state.active_reply = _active_reply
        client = openai.OpenAI(api_key="loopback", base_url=stub.base_url)
        events = list(run_deliberation(
            user_id="alice", project_id="thesis", topic="Legitimacy?",
            scheme=SCHEME_REL, max_chars=100, client=client,
        ))

    turn = next(event for event in events if event["type"] == "turn")
    timing = turn["timing"]
    assert timing["active_attempt_count"] == 2
    # Two active calls at 50 ms each: the retry belongs to active_ms (§9.9).
    assert timing["active_ms"] >= 100
    assert timing["validation_ms"] < 50

    # The malformed first reply earned exactly one format-correction request,
    # and the corrected envelope became the committed public turn.
    assert stub.state.active_calls == 4
    correction = stub.state.requests[1]["messages"][-1]["content"]
    assert "could not be parsed as the required JSON object" in correction
    assert "not json" in correction
    assert turn["turn"]["reply"] == "Active claim 1."
    assert turn["turn"]["truncated"] is False
    envelope = turn["turn"]["execution_envelope"]
    assert envelope["system_prompt"]
    assert envelope["model_id"]
    assert envelope["dialogue_scenario"] == "Legitimacy?"


# ── failure, retry, stop and context paths (§9.7–§9.8) ──────────────────────

def _client(stub):
    """A real SDK client with SDK-internal retries off.

    A 500 or a dropped connection is then exactly one recorded request, so a
    test can tell the engine's retry policy apart from the transport's.
    """
    return openai.OpenAI(
        api_key="loopback", base_url=stub.base_url, max_retries=0)


def _run_events(client, *, options=None, control=None, max_chars=100):
    return list(run_deliberation(
        user_id="alice", project_id="thesis", topic="Legitimacy?",
        scheme=SCHEME_REL, max_chars=max_chars, client=client,
        options=options if options is not None else DeliberationOptions(),
        control=control,
    ))


def _reply_json(text, relation="ibis:respondsTo"):
    return json.dumps({
        "reply": text, "responds_to": ["topic"], "relation": relation})


def _observation_json(stance="support", note="Private note."):
    return json.dumps({"stance": stance, "note": note})


def _control():
    return RunControl(
        cancel_event=threading.Event(),
        client_disconnected=threading.Event(),
    )


def test_active_500_fails_the_run_but_keeps_partial_artifacts(
        tmp_path, monkeypatch):
    _configure_engine(tmp_path, monkeypatch)
    vault = _seed_vault(tmp_path, turns=2)

    def _observer_reply(prompt, index):
        # Turn 1 commits; the next active call meets a persistent outage.
        stub.state.active_status = 500
        return _observation_json()

    with LoopbackServer() as stub:
        stub.state.observer_reply = _observer_reply
        events = _run_events(_client(stub))

    final = events[-1]
    assert final["ok"] is False
    assert final["status"] == "failed"
    assert final["turns_completed"] == 1
    assert "active call for Wittgenstein failed" in final["error"]
    assert "500" in final["error"]
    assert stub.state.active_calls == 2

    run_dir = _run_folder(vault, events)
    assert run_dir.is_dir()
    manifest = json.loads((run_dir / "run.json").read_text())
    assert manifest["status"] == "failed"
    assert manifest["turns_completed"] == 1
    assert manifest["error"] == final["error"]
    # The committed turn survives in every public artifact; the failed turn
    # contributes nothing.
    assert "Active claim 0." in (run_dir / "conversation.md").read_text()
    assert "Active claim 0." in (run_dir / "conversation.canvas").read_text()
    assert "Active claim 1." not in (run_dir / "conversation.md").read_text()
    assert (run_dir / "timings.json").is_file()


def test_active_malformed_twice_fails_without_a_canned_reply(
        tmp_path, monkeypatch):
    _configure_engine(tmp_path, monkeypatch)
    vault = _seed_vault(tmp_path, turns=1)
    with LoopbackServer() as stub:
        stub.state.active_reply = lambda prompt, index: "not json"
        events = _run_events(_client(stub))

    final = events[-1]
    assert final["ok"] is False
    assert final["status"] == "failed"
    assert final["turns_completed"] == 0
    assert "unusable after one format correction" in final["error"]
    assert [event["type"] for event in events] == [
        "start", "turn_start", "final"]
    # One active attempt and one format correction; no observer was reached.
    assert stub.state.active_calls == 2
    assert stub.state.observer_calls == 0

    run_dir = _run_folder(vault, events)
    manifest = json.loads((run_dir / "run.json").read_text())
    assert manifest["status"] == "failed"
    assert manifest["turns_completed"] == 0
    assert manifest["error"] == final["error"]
    # No canned claim is ever invented, publicly or in the manifest.
    for name in ("conversation.md", "conversation.canvas",
                 "conversation.ttl"):
        text = (run_dir / name).read_text()
        assert "not json" not in text
        assert "Active claim" not in text


def test_terminal_write_failure_turns_the_success_into_a_failure(
        tmp_path, monkeypatch):
    """A failed manifest write must not be a silent success (§14:1840)."""
    _configure_engine(tmp_path, monkeypatch)
    vault = _seed_vault(tmp_path, turns=1)
    with LoopbackServer() as stub:
        generator = run_deliberation(
            user_id="alice", project_id="thesis", topic="Legitimacy?",
            scheme=SCHEME_REL, max_chars=100, client=_client(stub),
            options=DeliberationOptions(),
        )
        events = []
        for event in generator:
            events.append(event)
            if event["type"] == "observations":
                # The turn is committed; only the terminal rewrite is left.
                run_json = _run_folder(vault, events) / "run.json"
                run_json.unlink()
                run_json.mkdir()
                break
        events.extend(generator)

    final = events[-1]
    assert final["ok"] is False
    assert final["status"] == "completed"
    assert final["turns_completed"] == 1
    assert final["error"].startswith("terminal write failed")
    assert any(warning.startswith("terminal write failed")
               for warning in final["warnings"])

    run_dir = _run_folder(vault, events)
    assert (run_dir / "timings.json").is_file()
    assert "Active claim 0." in (run_dir / "conversation.md").read_text()
    assert "Active claim 0." in (run_dir / "conversation.canvas").read_text()


def test_active_reply_over_the_limit_asks_for_one_shorten(
        tmp_path, monkeypatch):
    _configure_engine(tmp_path, monkeypatch)
    vault = _seed_vault(tmp_path, turns=1)
    too_long = "A" * 150
    shortened = "B" * 80

    def _active_reply(prompt, index):
        return _reply_json(too_long if index == 0 else shortened)

    with LoopbackServer() as stub:
        stub.state.active_reply = _active_reply
        events = _run_events(_client(stub))

    final = events[-1]
    assert final["ok"] is True and final["status"] == "completed"
    assert stub.state.active_calls == 2
    shorten_prompt = stub.state.requests[1]["messages"][-1]["content"]
    assert ("Your previous reply was 150 characters including spaces."
            in shorten_prompt)
    assert ("The ceiling is 100 characters including spaces."
            in shorten_prompt)
    turn = next(event for event in events if event["type"] == "turn")
    assert turn["turn"]["reply"] == shortened
    assert turn["turn"]["char_count"] == 80
    assert turn["turn"]["truncated"] is False
    assert turn["timing"]["active_attempt_count"] == 2
    assert not any("truncated" in warning for warning in final["warnings"])


def test_a_reply_still_over_the_limit_is_truncated_to_exactly_max_chars(
        tmp_path, monkeypatch):
    _configure_engine(tmp_path, monkeypatch)
    vault = _seed_vault(tmp_path, turns=1)
    still_long = "C" * 150

    with LoopbackServer() as stub:
        stub.state.active_reply = \
            lambda prompt, index: _reply_json(still_long)
        events = _run_events(_client(stub))

    final = events[-1]
    assert final["ok"] is True and final["status"] == "completed"
    assert "reply truncated to 100 characters" in final["warnings"]
    turn = next(event for event in events if event["type"] == "turn")
    assert turn["turn"]["reply"] == "C" * 100
    assert turn["turn"]["char_count"] == 100
    assert turn["turn"]["truncated"] is True
    assert turn["timing"]["active_attempt_count"] == 2
    run_dir = _run_folder(vault, events)
    assert "- Truncated: yes" in (run_dir / "conversation.md").read_text()
    manifest = json.loads((run_dir / "run.json").read_text())
    assert "reply truncated to 100 characters" in manifest["warnings"]


def test_observer_transport_failure_falls_back_and_the_run_continues(
        tmp_path, monkeypatch):
    _configure_engine(tmp_path, monkeypatch)
    vault = _seed_vault(tmp_path, turns=2)
    with LoopbackServer() as stub:
        stub.state.drop_observer = True
        events = _run_events(_client(stub))

    final = events[-1]
    assert final["ok"] is True and final["status"] == "completed"
    assert final["turns_completed"] == 2
    # One attempt per observer: a transport failure is not a format retry.
    assert stub.state.active_calls == 2
    assert stub.state.observer_calls == 2
    assert "observer_fallback: Wittgenstein (transport error)" in \
        final["warnings"]
    assert "observer_fallback: Habermas (transport error)" in final["warnings"]
    # The raw connection error never reaches a warning or a private note.
    assert not any(
        "Connection error" in warning for warning in final["warnings"])

    observations = [event for event in events
                    if event["type"] == "observations"]
    assert [event["observers"][0]["fallback"] for event in observations] == [
        True, True]
    assert [event["observers"][0]["stance"] for event in observations] == [
        "neutral", "neutral"]

    run_dir = _run_folder(vault, events)
    log = parse_personal_log(
        (run_dir / "agents" / "Wittgenstein"
         / "personal_obsidian_logs.md").read_text())
    assert log.entries[0].note == "Observation unavailable: transport error"
    assert log.entries[0].fallback is True
    report = json.loads((run_dir / "timings.json").read_text())
    assert report["counts"]["observer_calls"] == 2
    assert report["counts"]["observer_fallbacks"] == 2
    assert report["counts"]["retries"] == 0


def test_observer_invalid_json_retries_once_then_falls_back(
        tmp_path, monkeypatch):
    _configure_engine(tmp_path, monkeypatch)
    vault = _seed_vault(tmp_path, turns=2)

    def _observer_reply(prompt, index):
        if index < 2:  # turn 1: the invalid reply and its correction
            return "not json"
        return _observation_json(note="Second turn note.")

    with LoopbackServer() as stub:
        stub.state.observer_reply = _observer_reply
        events = _run_events(_client(stub))

    final = events[-1]
    assert final["ok"] is True and final["status"] == "completed"
    # Two Wittgenstein attempts on turn 1, one Habermas call on turn 2.
    assert stub.state.observer_calls == 3
    correction = stub.state.requests[2]["messages"][-1]["content"]
    assert "could not be parsed as the required JSON object" in correction
    assert "not json" in correction
    assert "observer_fallback: Wittgenstein (invalid reply)" in \
        final["warnings"]
    observations = [event for event in events
                    if event["type"] == "observations"]
    assert observations[0]["observers"][0]["fallback"] is True
    assert observations[1]["observers"][0]["fallback"] is False

    run_dir = _run_folder(vault, events)
    log = parse_personal_log(
        (run_dir / "agents" / "Wittgenstein"
         / "personal_obsidian_logs.md").read_text())
    assert log.entries[0].note == "Observation unavailable: invalid reply"
    assert log.entries[0].fallback is True
    report = json.loads((run_dir / "timings.json").read_text())
    assert report["counts"]["observer_calls"] == 3
    assert report["counts"]["retries"] == 1
    assert report["counts"]["observer_fallbacks"] == 1
    assert report["counts"]["failures"] == 2


def _single_observer_vault(tmp_path):
    """One speaker and exactly one vault observer (ExtraAgent).

    ``_seed_vault(turns=1)`` makes Habermas the only participant, so the
    default scheme roster has no observer wall at all. The vault roster adds
    ExtraAgent but also Newton and Wittgenstein, so drop those two notes to
    keep the observer wall deterministic: its only call is ExtraAgent's.
    """
    vault = _seed_vault(tmp_path, turns=1)
    for name in ("Newton.md", "Wittgenstein.md"):
        (vault / SCHEME_DIR / name).unlink()
    return vault


def test_observer_correction_transport_failure_falls_back(
        tmp_path, monkeypatch):
    _configure_engine(tmp_path, monkeypatch)
    vault = _single_observer_vault(tmp_path)

    def _observer_reply(prompt, index):
        # The stub checks drop_observer before calling this, so arming the
        # drop here kills the very next request: the format correction.
        stub.state.drop_observer = True
        return "not json"

    with LoopbackServer() as stub:
        stub.state.observer_reply = _observer_reply
        events = _run_events(
            _client(stub),
            options=DeliberationOptions(observer_roster="vault"))

    final = events[-1]
    assert final["ok"] is True and final["status"] == "completed"
    # The malformed first attempt and the dropped correction are the only
    # observer calls: a transport error is never retried a second time.
    assert stub.state.observer_calls == 2
    correction = stub.state.requests[-1]["messages"][-1]["content"]
    assert "could not be parsed as the required JSON object" in correction
    assert "not json" in correction
    assert "observer_fallback: ExtraAgent (transport error)" in \
        final["warnings"]
    assert not any(
        "Connection error" in warning for warning in final["warnings"])

    observations = [event for event in events
                    if event["type"] == "observations"]
    assert observations[0]["observers"][0]["stance"] == "neutral"
    assert observations[0]["observers"][0]["fallback"] is True

    run_dir = _run_folder(vault, events)
    log = parse_personal_log(
        (run_dir / "agents" / "ExtraAgent"
         / "personal_obsidian_logs.md").read_text())
    assert log.entries[0].note == "Observation unavailable: transport error"
    assert log.entries[0].fallback is True
    report = json.loads((run_dir / "timings.json").read_text())
    assert report["counts"]["observer_calls"] == 2
    assert report["counts"]["retries"] == 1
    assert report["counts"]["observer_fallbacks"] == 1
    assert report["counts"]["failures"] == 2


def test_observer_correction_success_replaces_the_fallback(
        tmp_path, monkeypatch):
    _configure_engine(tmp_path, monkeypatch)
    vault = _single_observer_vault(tmp_path)
    retry_content = _observation_json(note="Corrected note.")

    def _observer_reply(prompt, index):
        return "not json" if index == 0 else retry_content

    with LoopbackServer() as stub:
        stub.state.observer_reply = _observer_reply
        events = _run_events(
            _client(stub),
            options=DeliberationOptions(observer_roster="vault"))

    final = events[-1]
    assert final["ok"] is True and final["status"] == "completed"
    assert stub.state.observer_calls == 2
    assert not any(
        "observer_fallback" in warning for warning in final["warnings"])

    observations = [event for event in events
                    if event["type"] == "observations"]
    observer = observations[0]["observers"][0]
    assert observer["fallback"] is False
    assert observer["stance"] == "support"
    # The retry call's own usage -- requests[-1] is the correction request;
    # requests[1] is the malformed first attempt -- never the sum with it.
    retry_request = stub.state.requests[-1]
    assert retry_request is stub.state.requests[2]
    expected_tokens = (
        len(json.dumps(retry_request["messages"])) + len(retry_content))
    assert observer["total_tokens"] == expected_tokens

    run_dir = _run_folder(vault, events)
    log = parse_personal_log(
        (run_dir / "agents" / "ExtraAgent"
         / "personal_obsidian_logs.md").read_text())
    assert log.entries[0].note == "Corrected note."
    assert log.entries[0].fallback is False
    report = json.loads((run_dir / "timings.json").read_text())
    assert report["counts"]["observer_calls"] == 2
    assert report["counts"]["retries"] == 1
    assert report["counts"]["observer_fallbacks"] == 0


def test_observer_valid_json_without_a_note_reports_invalid_observation(
        tmp_path, monkeypatch):
    _configure_engine(tmp_path, monkeypatch)
    vault = _seed_vault(tmp_path, turns=2)
    with LoopbackServer() as stub:
        stub.state.observer_reply = \
            lambda prompt, index: '{"stance": "support"}'
        events = _run_events(_client(stub))

    final = events[-1]
    assert final["ok"] is True and final["status"] == "completed"
    assert "observer_fallback: Wittgenstein (invalid observation)" in \
        final["warnings"]
    assert "observer_fallback: Habermas (invalid observation)" in \
        final["warnings"]
    run_dir = _run_folder(vault, events)
    log = parse_personal_log(
        (run_dir / "agents" / "Wittgenstein"
         / "personal_obsidian_logs.md").read_text())
    assert log.entries[0].note == \
        "Observation unavailable: invalid observation"


def test_observer_note_over_400_characters_is_truncated_with_a_warning(
        tmp_path, monkeypatch):
    _configure_engine(tmp_path, monkeypatch)
    vault = _seed_vault(tmp_path, turns=2)
    long_note = "n" * 450

    def _observer_reply(prompt, index):
        return _observation_json(
            note=long_note if index == 0 else "Short note.")

    with LoopbackServer() as stub:
        stub.state.observer_reply = _observer_reply
        events = _run_events(_client(stub))

    final = events[-1]
    assert final["ok"] is True and final["status"] == "completed"
    assert "private note truncated to 400 characters" in final["warnings"]
    run_dir = _run_folder(vault, events)
    log = parse_personal_log(
        (run_dir / "agents" / "Wittgenstein"
         / "personal_obsidian_logs.md").read_text())
    assert len(log.entries[0].note) == 400
    assert log.entries[0].note == "n" * 400


def test_cancel_before_the_first_turn_stops_without_a_provider_call(
        tmp_path, monkeypatch):
    _configure_engine(tmp_path, monkeypatch)
    vault = _seed_vault(tmp_path, turns=3)
    control = _control()
    control.cancel_event.set()
    with LoopbackServer() as stub:
        events = _run_events(_client(stub), control=control)

    final = events[-1]
    assert [event["type"] for event in events] == ["start", "final"]
    assert final["ok"] is True
    assert final["status"] == "stopped"
    assert final["turns_completed"] == 0
    assert stub.state.requests == []
    run_dir = _run_folder(vault, events)
    manifest = json.loads((run_dir / "run.json").read_text())
    assert manifest["status"] == "stopped"
    assert manifest["turns_completed"] == 0


def test_cancel_between_turns_keeps_completed_turns(tmp_path, monkeypatch):
    _configure_engine(tmp_path, monkeypatch)
    vault = _seed_vault(tmp_path, turns=3)
    control = _control()

    def _observer_reply(prompt, index):
        # Stops before the next turn, not before this turn's commit.
        control.cancel_event.set()
        return _observation_json()

    with LoopbackServer() as stub:
        stub.state.observer_reply = _observer_reply
        events = _run_events(_client(stub), control=control)

    assert [event["type"] for event in events] == [
        "start", "turn_start", "turn", "observations", "final"]
    final = events[-1]
    assert final["ok"] is True
    assert final["status"] == "stopped"
    assert final["turns_completed"] == 1
    # Turn 1's active call and observer call; turn 2 never reached a model.
    assert len(stub.state.requests) == 2
    run_dir = _run_folder(vault, events)
    manifest = json.loads((run_dir / "run.json").read_text())
    assert manifest["status"] == "stopped"
    assert manifest["turns_completed"] == 1
    assert "Active claim 0." in (run_dir / "conversation.md").read_text()


def test_cancel_during_a_later_delayed_active_call_discards_the_turn(
        tmp_path, monkeypatch):
    _configure_engine(tmp_path, monkeypatch)
    vault = _seed_vault(tmp_path, turns=3)
    control = _control()
    with LoopbackServer() as stub:
        stub.state.active_gate = threading.Event()
        stub.state.active_gate_at = 1
        stub.state.active_delay = 0.05
        client = _client(stub)

        def _stop_while_gated():
            deadline = time.monotonic() + 5.0
            while stub.state.active_calls < 2:
                if time.monotonic() >= deadline:
                    break
                time.sleep(0.01)
            control.cancel_event.set()
            stub.state.active_gate.set()

        stopper = threading.Thread(target=_stop_while_gated, daemon=True)
        stopper.start()
        try:
            events = _run_events(client, control=control)
        finally:
            stub.state.active_gate.set()
            stopper.join(timeout=5.0)

    assert [event["type"] for event in events] == [
        "start", "turn_start", "turn", "observations",
        "turn_start", "final"]
    final = events[-1]
    assert final["ok"] is True
    assert final["status"] == "stopped"
    assert final["turns_completed"] == 1
    # The gated call returned and was measured, then the turn was discarded.
    assert stub.state.active_calls == 2
    assert len(stub.state.requests) == 3
    turns = [event for event in events if event["type"] == "turn"]
    assert [event["turn"]["index"] for event in turns] == [1]
    run_dir = _run_folder(vault, events)
    manifest = json.loads((run_dir / "run.json").read_text())
    assert manifest["status"] == "stopped"
    assert manifest["turns_completed"] == 1
    transcript = (run_dir / "conversation.md").read_text()
    assert "Active claim 0." in transcript
    assert "Active claim 1." not in transcript


def test_context_overflow_fails_with_the_exact_context_error(
        tmp_path, monkeypatch):
    _configure_engine(tmp_path, monkeypatch)
    vault = _seed_vault(tmp_path, turns=1)
    huge_body = "x" * (MAX_CONTEXT_CHARS + 100)
    # Both Habermas candidates carry the same oversized body, so the duplicate
    # note can never shadow the one the parser picks.
    for path in (vault / SCHEME_DIR / "Habermas.md",
                 vault / "05_Archive" / "Habermas.md"):
        _write_note(path, label="Jürgen Habermas", temperature='"0.7"',
                    stage='"speaker"', body=huge_body)

    expected = (
        f"deliberation context exceeds {MAX_CONTEXT_CHARS} characters")
    with LoopbackServer() as stub:
        events = _run_events(_client(stub))

    final = events[-1]
    assert final["ok"] is False and final["status"] == "failed"
    assert final["error"] == expected
    assert final["turns_completed"] == 0
    # The guard fires before any provider call: no silent history drops.
    assert stub.state.requests == []

    run_dir = _run_folder(vault, events)
    manifest = json.loads((run_dir / "run.json").read_text())
    assert manifest["status"] == "failed"
    assert manifest["error"] == expected
    assert manifest["turns_completed"] == 0


def test_closing_the_generator_writes_a_stopped_manifest(
        tmp_path, monkeypatch):
    _configure_engine(tmp_path, monkeypatch)
    vault = _seed_vault(tmp_path, turns=3)
    with LoopbackServer() as stub:
        stream = run_deliberation(
            user_id="alice", project_id="thesis", topic="Legitimacy?",
            scheme=SCHEME_REL, max_chars=100, client=_client(stub))
        start = next(stream)
        run_dir = vault / start["run_dir"]
        assert stub.state.requests == []
        stream.close()  # must not raise; the finally block writes the manifest
        assert stub.state.requests == []

    manifest = json.loads((run_dir / "run.json").read_text())
    assert manifest["status"] == "stopped"
    assert manifest["turns_completed"] == 0
    assert manifest["finished_at"] is not None


def test_strict_token_accounting_with_a_missing_usage_publishes_no_totals(
        tmp_path, monkeypatch):
    _configure_engine(tmp_path, monkeypatch)
    vault = _seed_vault(tmp_path, turns=2)
    with LoopbackServer() as stub:
        stub.state.omit_usage_for_observer = 0
        events = _run_events(_client(stub))

    summary = events[-1]["timing"]
    assert summary["provider_calls"] == 4
    assert summary["token_reported_calls"] == 3
    assert summary["token_missing_calls"] == 1
    assert (summary["token_reported_calls"]
            + summary["token_missing_calls"]) == summary["provider_calls"]
    assert summary["total_tokens"] is None
    assert summary["tokens_complete"] is False

    run_dir = _run_folder(vault, events)
    report = json.loads((run_dir / "timings.json").read_text())
    assert report["tokens"] == {
        "prompt": None, "completion": None, "total": None,
        "complete": False, "reported_calls": 3, "missing_calls": 1,
    }
    # Strict accounting publishes no rate when one call's usage is missing.
    assert report["efficiency"]["tokens_per_active_second"] is None
    # Reported + missing counts every recorded CallTiming, retries included.
    recorded = sum(
        len(turn["active_attempts"]) + len(turn["observer_calls"])
        for turn in report["turns"])
    assert recorded == summary["provider_calls"]
    manifest = json.loads((run_dir / "run.json").read_text())
    assert manifest["timing"]["total_tokens"] is None


def test_partial_token_accounting_publishes_the_reported_sum_and_rate(
        tmp_path, monkeypatch):
    _configure_engine(tmp_path, monkeypatch)
    vault = _seed_vault(tmp_path, turns=2)
    options = DeliberationOptions(token_accounting="partial")
    with LoopbackServer() as stub:
        stub.state.omit_usage_for_observer = 0
        stub.state.active_delay = 0.05
        events = _run_events(_client(stub), options=options)

    summary = events[-1]["timing"]
    assert summary["tokens_complete"] is False
    assert summary["token_reported_calls"] == 3
    assert summary["token_missing_calls"] == 1
    assert summary["total_tokens"] is not None
    # §9.9: the compact summary has no rate; only timings.json does.
    assert "tokens_per_active_second" not in summary

    run_dir = _run_folder(vault, events)
    report = json.loads((run_dir / "timings.json").read_text())
    tokens = report["tokens"]
    assert tokens["complete"] is False
    assert tokens["reported_calls"] == 3
    assert tokens["missing_calls"] == 1
    assert tokens["total"] is not None
    assert summary["total_tokens"] == tokens["total"]
    # The rate uses the reported completion sum over active model time.
    rate = report["efficiency"]["tokens_per_active_second"]
    assert rate is not None
    active_seconds = report["phase_totals"]["active_ms"] / 1000.0
    assert rate == pytest.approx(
        tokens["completion"] / active_seconds, rel=0.01)


@pytest.mark.parametrize("mode", ["stop", "continue"])
def test_client_disconnected_only_warns_and_the_run_completes(
        tmp_path, monkeypatch, mode):
    _configure_engine(tmp_path, monkeypatch)
    vault = _seed_vault(tmp_path, turns=2)
    options = DeliberationOptions(on_disconnect=mode)
    control = _control()

    def _observer_reply(prompt, index):
        control.client_disconnected.set()
        return _observation_json()

    with LoopbackServer() as stub:
        stub.state.observer_reply = _observer_reply
        events = _run_events(_client(stub), options=options, control=control)

    final = events[-1]
    assert final["ok"] is True and final["status"] == "completed"
    assert final["turns_completed"] == 2
    assert final["warnings"].count("client_disconnected") == 1
    run_dir = _run_folder(vault, events)
    manifest = json.loads((run_dir / "run.json").read_text())
    assert manifest["options"]["on_disconnect"] == mode
    assert manifest["status"] == "completed"
    assert manifest["warnings"].count("client_disconnected") == 1
