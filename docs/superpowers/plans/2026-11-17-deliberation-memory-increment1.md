# Deliberation Memory Increment 1 — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Ground formal deliberation turns in each persona's stored archive behind a `memory_enabled` flag, through one `AgentTurnBuilder`, and freeze the run provenance needed to compare memory-on and memory-off runs.

**Architecture:** `prepare_turn()` gains a user-prompt attachment mode so a persistent session keeps its static system prompt and receives the `[MEMORY STATUS]` evidence block on each turn's user message. `AgentTurnBuilder` wraps that call for deliberation speakers and observers. `ArtifactStore` records per-participant prompt hashes and generation parameters plus per-turn retrieval traces and a deterministic snapshot digest in `run.json`. The speaker JSON schema, RDF serializer, canvas and Markdown layout are unchanged.

**Tech Stack:** Python 3.11+, FastAPI, rdflib, embedded Qdrant through LlamaIndex, a local SentenceTransformer, pytest with a real loopback OpenAI-compatible server.

**Spec:** `docs/superpowers/specs/2026-11-17-deliberation-memory-increment1-design.md`

## Global Constraints

- Keep `parse_active_reply` / `parse_observation` output schemas unchanged. No `evidence_ids`, no `schema:isBasedOn` triples, no RDF serializer edits.
- Migrate only `src/core/deliberation/engine.py`. Do not change `persona_chat.py`, `experiment/runner.py`, `experiment/branching.py` or `peer_messages.py`.
- `memory_enabled` defaults to `True`.
- A retrieval failure never fails a deliberation turn: it becomes a trace plus a status block.
- `memory_enabled=False` must not open a persona store or load the embedding model.
- `run.json` records chunk ids only, never full retrieved text.
- All verification uses the real loopback provider (`tests/deliberation_stub.py`) and a real embedded Qdrant store. No hand-crafted provider or store mocks.
- Do not commit unless the human partner has asked for commits.

## Review Focus

These are the input classes and failure modes a user will meet that the new tests must pin:

1. **Persona with no archive** — the turn must receive the `no-memory` status block and answer normally, not fail or claim a search.
2. **Unreadable or broken archive** — the run must continue with an `error` trace and a "could not be checked" status block.
3. **Long history / exhausted token capital** — late turns must degrade to `low-token-capital`, not crash or silently truncate the prompt.
4. **Memory disabled** — no store directory is created, the embedding model is not loaded, and prompts are byte-identical to the pre-feature behaviour.
5. **Observer concurrency** — parallel observers share one immutable builder and one embedded store; retrieval must serialize safely and the snapshot digest must stay deterministic.

---

### Task 1: User-prompt memory attachment in `prepare_turn`

**Files:**
- Modify: `src/core/rag/turn.py` (`MemoryTurn`, `prepare_turn`)
- Test: `tests/test_rag_turn.py`

**Interfaces:**
- Consumes: existing `compose_system_prompt()`, `consult()`, `trace_for()`.
- Produces:
  - `MemoryTurn.message_prompt: str = ""`
  - `prepare_turn(*, ..., attach_to: Literal["system", "user"] = "system", message_prompt: str = "") -> MemoryTurn`
  - `attach_to="user"` leaves `prompt` byte-identical to `system_prompt` and puts the composed block on `message_prompt`; a disabled context returns `message_prompt` unchanged.

- [ ] **Step 1: Write the failing tests**

Add to `tests/test_rag_turn.py`:

```python
def test_user_attachment_keeps_the_system_prompt_and_grounds_the_message(env):
    _seed("zoe")

    turn = prepare_turn(
        user_id="alice", agent_id="zoe", system_prompt="  PERSONA\n",
        query="education", message="MODE: ACTIVE SPEAKER",
        attach_to="user", message_prompt="MODE: ACTIVE SPEAKER",
        allow_tool=False)

    assert turn.prompt == "  PERSONA\n"
    assert turn.message_prompt.startswith("MODE: ACTIVE SPEAKER")
    assert "[MEMORY STATUS]:" in turn.message_prompt
    assert "[SYSTEM CONTEXT - RETRIEVED PERSONA BELIEFS]:" in turn.message_prompt
    assert "zoe-01" in turn.message_prompt
    assert "Education funding must be restored" in turn.message_prompt
    assert turn.trace["reason"] == "retrieved"


def test_user_attachment_disabled_is_byte_identical(monkeypatch, env):
    monkeypatch.setenv("TALOS_RAG_ENABLED", "false")

    turn = prepare_turn(
        user_id="alice", agent_id="zoe", system_prompt="  PERSONA\n",
        query="q", attach_to="user", message_prompt="MODE: ACTIVE")

    assert turn.prompt == "  PERSONA\n"
    assert turn.message_prompt == "MODE: ACTIVE"
    assert turn.trace["reason"] == "disabled"


def test_unknown_attachment_is_refused(env):
    with pytest.raises(ValueError, match="attach_to"):
        prepare_turn(user_id="alice", agent_id="zoe",
                     system_prompt="P", query="q", attach_to="sideways")
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `pytest tests/test_rag_turn.py::test_user_attachment_keeps_the_system_prompt_and_grounds_the_message tests/test_rag_turn.py::test_user_attachment_disabled_is_byte_identical tests/test_rag_turn.py::test_unknown_attachment_is_refused -v`
Expected: FAIL with `TypeError: prepare_turn() got an unexpected keyword argument 'attach_to'`.

- [ ] **Step 3: Implement the attachment mode**

In `src/core/rag/turn.py`:

- Add `message_prompt: str = ""` to `MemoryTurn`.
- Add `attach_to: Literal["system", "user"] = "system"` and `message_prompt: str = ""` to `prepare_turn` (import `Literal`).
- Validate `attach_to` before the settings check and raise `ValueError("attach_to must be 'system' or 'user'")` otherwise.
- In the disabled early return, return `MemoryTurn(prompt=system_prompt, message_prompt=message_prompt, ...)`.
- At composition time:
  - `system` branch: today's `compose_system_prompt(system_prompt, ...)`, `message_prompt=""`.
  - `user` branch: `prompt=system_prompt`, and `message_prompt=compose_system_prompt(message_prompt or message or query, context, tool_available=tool_available, max_chunk_chars=settings.max_chunk_chars)`.
- Keep `tool_available` and the trace logic unchanged.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `pytest tests/test_rag_turn.py -v`
Expected: PASS, including every pre-existing test.

- [ ] **Step 5: Commit (only if requested)**

```bash
git add tests/test_rag_turn.py src/core/rag/turn.py
git commit -m "feat(rag): attach memory to a turn's user prompt"
```

---

### Task 2: `AgentTurnBuilder`

**Files:**
- Create: `src/core/agent/turn_builder.py`
- Test: `tests/test_agent_turn_builder.py`

**Interfaces:**
- Consumes: `prepare_turn(..., attach_to="user")` from Task 1, `remaining_token_capital()`, `MEMORY_STATUS_RESERVE_CHARS`, `RagSettings`, `trace_for()`.
- Produces:
  - `MODES = ("deliberate", "observe")`
  - `TurnBuilderError(ValueError)`
  - `AgentTurn` frozen dataclass: `system_prompt: str`, `user_prompt: str`, `trace: Dict[str, Any]`, `context: Optional[RetrievalContext]`, `prompt_sha256: str`, `memory_enabled: bool`, `mode: str`
  - `AgentTurnBuilder(*, user_id: str, memory_enabled: bool = True, settings: Optional[RagSettings] = None, consult_fn: Optional[Callable[..., RetrievalContext]] = None)`
  - `AgentTurnBuilder.build(*, mode: str, agent_id: str, system_prompt: str, mode_prompt: str, query: str, history: Sequence[Any] = (), token_capital: Optional[int] = None) -> AgentTurn`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_agent_turn_builder.py`:

```python
"""AgentTurnBuilder: one memory-aware turn for delegation and observation.

The tests use a real embedded Qdrant store and the real local embedding
model. No provider is involved; the builder only shapes the prompt and the
trace.
"""

import hashlib
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402,F401 — binds talos_src

from src.config import config as dh_config  # noqa: E402
from talos_src.core.agent.turn_builder import (  # noqa: E402
    AgentTurnBuilder,
    TurnBuilderError,
)
from talos_src.core.rag.schemas import MemoryChunk  # noqa: E402
from talos_src.core.rag.vector_store import (  # noqa: E402
    agent_store_path,
    get_store,
    reset_stores,
)

SYSTEM = "You are a party persona.\n\nReturn JSON."


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(dh_config, "project_root", tmp_path)
    yield tmp_path
    reset_stores()


def _seed(agent_id: str = "nd_party_agent") -> None:
    get_store(agent_store_path("alice", agent_id)).replace_agent(
        agent_id, [MemoryChunk(
            chunk_id=f"{agent_id}-01", agent_id=agent_id,
            topic="Legitimacy", stance="support",
            text="My archived position: legitimacy requires communicative power.",
            metadata={})])


def test_enabled_builder_grounds_the_user_prompt(env):
    _seed()
    builder = AgentTurnBuilder(user_id="alice", memory_enabled=True)

    turn = builder.build(
        mode="deliberate", agent_id="nd_party_agent",
        system_prompt=SYSTEM, mode_prompt="MODE: ACTIVE SPEAKER\nTopic: Legitimacy",
        query="Legitimacy")

    assert turn.system_prompt == SYSTEM
    assert turn.user_prompt.startswith("MODE: ACTIVE SPEAKER")
    assert "[MEMORY STATUS]:" in turn.user_prompt
    assert "[nd_party_agent-01]" in turn.user_prompt
    assert "communicative power" in turn.user_prompt
    assert turn.trace["reason"] == "retrieved"
    assert turn.prompt_sha256 == hashlib.sha256(SYSTEM.encode()).hexdigest()
    assert turn.memory_enabled is True
    assert turn.mode == "deliberate"


def test_disabled_builder_is_byte_identical_and_opens_no_store(env, monkeypatch):
    def _must_not_load(name):
        raise AssertionError("the embedding model must not load")

    monkeypatch.setattr(
        "talos_src.core.rag.vector_store.get_embedding_model", _must_not_load)
    builder = AgentTurnBuilder(user_id="alice", memory_enabled=False)

    turn = builder.build(
        mode="observe", agent_id="nd_party_agent",
        system_prompt=SYSTEM, mode_prompt="MODE: OBSERVER",
        query="Legitimacy")

    assert turn.user_prompt == "MODE: OBSERVER"
    assert turn.trace["reason"] == "disabled"
    assert turn.trace["chunks"] == []
    assert not agent_store_path("alice", "nd_party_agent").exists()


def test_retrieval_failure_becomes_a_trace_not_an_exception(env):
    def broken(**kwargs):
        raise RuntimeError("embedding failed")

    builder = AgentTurnBuilder(
        user_id="alice", memory_enabled=True, consult_fn=broken)

    turn = builder.build(
        mode="deliberate", agent_id="nd_party_agent",
        system_prompt=SYSTEM, mode_prompt="MODE: ACTIVE", query="q")

    assert turn.user_prompt.startswith("MODE: ACTIVE")
    assert turn.trace["reason"] == "error"
    assert "embedding failed" in turn.trace["error"]
    assert "could not be checked" in turn.user_prompt


def test_persona_without_an_archive_gets_the_no_memory_status(env):
    builder = AgentTurnBuilder(user_id="alice", memory_enabled=True)

    turn = builder.build(
        mode="deliberate", agent_id="nd_party_agent",
        system_prompt=SYSTEM, mode_prompt="MODE: ACTIVE", query="q")

    assert turn.trace["reason"] == "no-memory"
    assert "No personal archive is connected to you" in turn.user_prompt


def test_low_token_capital_is_reported_not_raised(env):
    _seed()
    builder = AgentTurnBuilder(user_id="alice", memory_enabled=True)

    turn = builder.build(
        mode="deliberate", agent_id="nd_party_agent",
        system_prompt=SYSTEM, mode_prompt="MODE: ACTIVE", query="q",
        token_capital=0)

    assert turn.trace["reason"] == "low-token-capital"
    assert "no room to retrieve from your archive" in turn.user_prompt


def test_unknown_mode_and_blank_agent_are_refused(env):
    builder = AgentTurnBuilder(user_id="alice")

    with pytest.raises(TurnBuilderError, match="mode"):
        builder.build(mode="chat", agent_id="a", system_prompt="S",
                      mode_prompt="M", query="q")
    with pytest.raises(TurnBuilderError, match="agent_id"):
        builder.build(mode="deliberate", agent_id=" ", system_prompt="S",
                      mode_prompt="M", query="q")
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `pytest tests/test_agent_turn_builder.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'talos_src.core.agent.turn_builder'`.

- [ ] **Step 3: Implement the builder**

Create `src/core/agent/turn_builder.py` with:

- Module docstring explaining that the builder is the shared base layer and that mode text is supplied by the caller until later migrations.
- `AgentTurn` and `TurnBuilderError`.
- `AgentTurnBuilder.__init__`: validate non-empty `user_id` and bool `memory_enabled`. When `memory_enabled` is false, use `dataclasses.replace(settings or RagSettings(), enabled=False)` and never read the environment, so a malformed `TALOS_RAG_*` value cannot spoil the ablation. When true, attempt `RagSettings.from_env()` once (if `settings` is None), storing any exception as `_settings_error`. Add a `threading.Lock` (`_retrieval_lock`) for the observer pool: the builders share one lock so retrieval and embedding stay serialized even when observers run concurrently.
- `build()`:
  - Validate mode, non-empty stripped `agent_id`, and that `system_prompt` / `mode_prompt` / `query` are strings.
  - If `_settings_error` is set, return an `AgentTurn` with `user_prompt=mode_prompt`, an `error` trace built through `trace_for()` with `RetrievalContext(reason=REASON_ERROR, ...)`, and the hash.
  - Otherwise compute `token_capital` with `remaining_token_capital(system_prompt=..., message=mode_prompt, history=history, settings=settings, reserve_chars=MEMORY_STATUS_RESERVE_CHARS)` when not supplied.
  - Call `prepare_turn(..., message=mode_prompt, attach_to="user", message_prompt=mode_prompt, allow_tool=False)` inside `with self._retrieval_lock:`.
  - Return `AgentTurn(user_prompt=memory_turn.message_prompt or mode_prompt, ...)`.
- `prompt_sha256` is always `hashlib.sha256(system_prompt.encode("utf-8")).hexdigest()`.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `pytest tests/test_agent_turn_builder.py tests/test_rag_turn.py -v`
Expected: PASS.

- [ ] **Step 5: Commit (only if requested)**

```bash
git add tests/test_agent_turn_builder.py src/core/agent/turn_builder.py
git commit -m "feat(agent): add AgentTurnBuilder"
```

---

### Task 3: Per-persona generation parameters from notes

**Files:**
- Modify: `src/core/vault/parser.py` (frontmatter → graph predicates)
- Modify: `src/core/vault/agents.py` (`VaultAgent`, `_build_agent`, `resolve_agent_note`)
- Test: `tests/test_agent_generation_params.py`

**Interfaces:**
- Produces:
  - `TALOS_WF.seed`, `TALOS_WF.topP`, `TALOS_WF.maxTokens` predicates.
  - `VaultAgent.seed: Optional[int] = None`, `VaultAgent.top_p: Optional[float] = None`, `VaultAgent.max_tokens: Optional[int] = None`.
  - Invalid values are ignored (`None`), matching the existing temperature behaviour.
- Consumed by Task 4 (`AgentProfile`) and Task 6 (`_complete`).

- [ ] **Step 1: Write the failing tests**

Create `tests/test_agent_generation_params.py`:

```python
"""Optional per-persona generation parameters survive the vault parser."""

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402,F401 — binds talos_src

from talos_src.core.vault.agents import load_agent  # noqa: E402


def _write_note(vault: Path, *, extra: str = "") -> Path:
    note = vault / "personas" / "seed_agent.md"
    note.parent.mkdir(parents=True)
    note.write_text(
        "---\n"
        "type: agent-workflow-node\n"
        "label: Seed Agent\n"
        'model: "deepseek-chat"\n'
        "temperature: 0.4\n"
        f"{extra}"
        "---\n"
        "You are the seed agent.\n",
        encoding="utf-8")
    return note


def test_optional_generation_params_are_parsed(tmp_path):
    _write_note(tmp_path, extra="seed: 42\ntop_p: 0.9\nmax_tokens: 256\n")

    agent = load_agent(tmp_path, "seed_agent")

    assert agent is not None
    assert agent.seed == 42
    assert agent.top_p == 0.9
    assert agent.max_tokens == 256


def test_quoted_generation_params_are_parsed(tmp_path):
    _write_note(tmp_path, extra='seed: "7"\ntop_p: "0.85"\nmax_tokens: "128"\n')

    agent = load_agent(tmp_path, "seed_agent")

    assert (agent.seed, agent.top_p, agent.max_tokens) == (7, 0.85, 128)


def test_invalid_generation_params_are_ignored(tmp_path):
    _write_note(tmp_path, extra="seed: nope\ntop_p: 2.5\nmax_tokens: -1\n")

    agent = load_agent(tmp_path, "seed_agent")

    assert agent.seed is None
    assert agent.top_p is None
    assert agent.max_tokens is None
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `pytest tests/test_agent_generation_params.py -v`
Expected: FAIL with `TypeError` or `AttributeError` for `seed`/`top_p`/`max_tokens`.

- [ ] **Step 3: Implement parsing**

- In `src/core/vault/parser.py`, extend the metadata loop to map `"seed" → TALOS_WF.seed`, `"top_p" → TALOS_WF.topP`, `"max_tokens" → TALOS_WF.maxTokens`.
- In `src/core/vault/agents.py`:
  - Add the three optional fields to `VaultAgent` after `pipeline`.
  - In `_build_agent()`, parse with the same defensive style as `temperature`: integer for `seed`, float in `[0, 1]` for `top_p`, positive integer for `max_tokens`; invalid or out-of-range values become `None`.
  - Copy the fields in both `ResolvedAgent` returns inside `resolve_agent_note()`.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `pytest tests/test_agent_generation_params.py tests/test_agent_resolution.py tests/test_obsidian_workflow_parser.py -v`
Expected: PASS.

- [ ] **Step 5: Commit (only if requested)**

```bash
git add tests/test_agent_generation_params.py src/core/vault/parser.py src/core/vault/agents.py
git commit -m "feat(vault): parse optional generation parameters"
```

---

### Task 4: `memory_enabled` option, `AgentProfile` fields, router and TypeScript

**Files:**
- Modify: `src/core/deliberation/types.py`
- Modify: `src/routers/deliberation.py`
- Modify: `frontend/src/api.ts`
- Test: `tests/test_deliberation_types.py`, `tests/test_deliberation_endpoint.py`

**Interfaces:**
- `DeliberationOptions.memory_enabled: bool = True`
- `AgentProfile.top_p: Optional[float] = None`, `AgentProfile.seed: Optional[int] = None`, `AgentProfile.max_tokens: Optional[int] = None`
- Router accepts `memory_enabled`; `_options_dict()` and preview output include it.
- TypeScript `DeliberationRequest.memory_enabled?: boolean` and `DeliberationStart.options.memory_enabled: boolean`.

- [ ] **Step 1: Write the failing tests**

Add to `tests/test_deliberation_types.py`:

```python
def test_memory_enabled_defaults_true_and_must_be_bool():
    assert DeliberationOptions().memory_enabled is True
    validate_options(DeliberationOptions(memory_enabled=False))
    with pytest.raises(ValueError, match="memory_enabled"):
        validate_options(DeliberationOptions(memory_enabled="yes"))
```

Update the existing endpoint tests:

- In `tests/test_deliberation_endpoint.py`, add
  `"memory_enabled": True` to both exact `start["options"]` dictionaries in
  `test_run_endpoint_streams_start_turns_and_final` and
  `test_omitted_options_resolve_to_the_documented_defaults`.
- Add `({"memory_enabled": "yes"}, "memory_enabled")` to the
  `test_invalid_requests_are_rejected_on_the_stream` parametrization.
- Add a focused case:

```python
def test_memory_enabled_false_is_accepted_and_reported(tmp_path, monkeypatch):
    with LoopbackServer() as stub:
        _configure_loopback(tmp_path, monkeypatch, stub, turns=1)
        response = CLIENT.post(URL, json=_request(memory_enabled=False))

    start = _lines(response)[0]
    assert start["options"]["memory_enabled"] is False
    _wait_for_registry_empty()
```

- In `tests/test_deliberation_workspace_api.py`, add:

```python
def test_preview_reports_memory_enabled(project_vault):
    _seed_three_agents(project_vault)
    payload = CLIENT.post(
        PREVIEW_URL, json=_preview_body(memory_enabled=False)).json()
    assert payload["ok"] is True
    assert payload["memory_enabled"] is False
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `pytest tests/test_deliberation_types.py::test_memory_enabled_defaults_true_and_must_be_bool tests/test_deliberation_endpoint.py -v`
Expected: FAIL because the option field and request field do not exist.

- [ ] **Step 3: Implement the option and plumbing**

- `src/core/deliberation/types.py`: add `memory_enabled: bool = True` to `DeliberationOptions`; extend `validate_options` with the bool check and message `memory_enabled must be a bool`.
- `src/routers/deliberation.py`: add `"memory_enabled"` to `_REQUEST_FIELDS`; read it with `defaults.memory_enabled`; reject non-bool before constructing `DeliberationOptions`; pass it into the dataclass.
- `src/core/deliberation/engine.py`: add `"memory_enabled": options.memory_enabled` to `_options_dict()`; add `"memory_enabled": options_value.memory_enabled` to the `preview_deliberation()` return value.
- `src/core/deliberation/types.py`: add the three generation fields to `AgentProfile` with `None` defaults.
- `src/core/deliberation/engine.py`: in `_build_participant()` and `_build_observer_profile()`, pass `seed=agent.seed`, `top_p=agent.top_p`, `max_tokens=agent.max_tokens` into the `AgentProfile` constructor.
- `frontend/src/api.ts`: add `memory_enabled?: boolean` to `DeliberationRequest`; add `memory_enabled: boolean` to `DeliberationStart.options`; add it to the preview type where the other options are declared.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `pytest tests/test_deliberation_types.py tests/test_deliberation_endpoint.py tests/test_deliberation_workspace_api.py tests/test_deliberation_artifacts.py -v`
Expected: PASS. Update the exact `manifest["options"]` assertion in `tests/test_deliberation_artifacts.py::test_store_writes_a_real_run_folder_and_atomic_artifacts` to include `"memory_enabled": True`.

- [ ] **Step 5: Commit (only if requested)**

```bash
git add tests/test_deliberation_types.py tests/test_deliberation_endpoint.py \
  tests/test_deliberation_workspace_api.py tests/test_deliberation_artifacts.py \
  src/core/deliberation/types.py src/routers/deliberation.py \
  src/core/deliberation/engine.py frontend/src/api.ts
git commit -m "feat(deliberation): add memory_enabled option"
```

---

### Task 5: Provenance in `run.json`

**Files:**
- Modify: `src/core/deliberation/prompts.py` (hash helper)
- Modify: `src/core/deliberation/artifacts.py` (`ArtifactStore`)
- Test: `tests/test_deliberation_artifacts.py`

**Interfaces:**
- `system_prompt_sha256(persona_body: str, max_chars: int) -> str` in `deliberation/prompts.py`.
- `ArtifactStore.write_turn(records, timing, *, status="running", memory: Optional[Sequence[Mapping[str, Any]]] = None)`
- `ArtifactStore.write_terminal(*, status, timing, error=None, memory: Optional[Sequence[Mapping[str, Any]]] = None)`
- `ArtifactStore.write_memory(memory: Sequence[Mapping[str, Any]]) -> None`
- Manifest shape:

```json
{
  "memory": {
    "enabled": true,
    "snapshot_digest": "<sha256>",
    "retrievals": [
      {"turn": 1, "role": "active", "agent_id": "Habermas",
       "query": "...", "reason": "retrieved",
       "retrieved_chunk_ids": ["hv-001"]}
    ]
  },
  "roster": {
    "agents": [
      {"agent_id": "Habermas", "prompt_sha256": "<sha256>",
       "temperature": 0.7, "top_p": null, "seed": null, "max_tokens": null}
    ]
  }
}
```

- [ ] **Step 1: Write the failing tests**

Add to `tests/test_deliberation_artifacts.py`, importing
`build_system_prompt` from `talos_src.core.deliberation.prompts` (the file
already imports `dataclasses`, `hashlib` and `json`):

```python
def test_manifest_freezes_prompt_hashes_and_generation_params(tmp_path):
    profiles = tuple(
        dataclasses.replace(profile, seed=11, top_p=0.8, max_tokens=300)
        for profile in PROFILES)
    store, _ = _store_with_three_turns(tmp_path, profiles=profiles)
    store.write_initial(_initial_timing())

    manifest = json.loads((store.run_dir / "run.json").read_text())
    for row, profile in zip(manifest["roster"]["agents"], profiles):
        expected = hashlib.sha256(
            build_system_prompt(profile.system_prompt, store._max_chars)
            .encode("utf-8")).hexdigest()
        assert row["prompt_sha256"] == expected
        assert (row["seed"], row["top_p"], row["max_tokens"]) == (
            11, 0.8, 300)


def test_manifest_memory_block_and_digest_are_deterministic(tmp_path):
    store, timing = _store_with_three_turns(tmp_path)
    retrievals = [
        {"turn": 1, "role": "active", "agent_id": "Habermas",
         "query": "Legitimacy?", "reason": "retrieved",
         "retrieved_chunk_ids": ["hv-001", "hv-002"]},
        {"turn": 1, "role": "observer", "agent_id": "Wittgenstein",
         "query": "Legitimacy?", "reason": "no-memory",
         "retrieved_chunk_ids": []},
    ]

    store.write_turn(THREE_RECORDS, timing, memory=retrievals)
    first = json.loads((store.run_dir / "run.json").read_text())["memory"]

    assert first["enabled"] is True
    assert first["retrievals"] == retrievals
    payload = json.dumps(
        {"enabled": True, "retrievals": retrievals},
        sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    assert first["snapshot_digest"] == hashlib.sha256(
        payload.encode("utf-8")).hexdigest()

    store.write_turn(THREE_RECORDS, timing, memory=list(reversed(retrievals)))
    second = json.loads((store.run_dir / "run.json").read_text())["memory"]
    assert second["snapshot_digest"] == first["snapshot_digest"]


def test_write_memory_rewrites_only_the_manifest(tmp_path):
    store, timing = _store_with_three_turns(tmp_path)
    store.write_turn(THREE_RECORDS, timing)
    watched = [store.run_dir / name for name in (
        "conversation.canvas", "conversation.md", "conversation.ttl",
        "timings.json")]
    before = {path: path.read_bytes() for path in watched}

    store.write_memory([{
        "turn": 1, "role": "active", "agent_id": "Habermas",
        "query": "q", "reason": "retrieved", "retrieved_chunk_ids": ["a"]}])

    assert {path: path.read_bytes() for path in watched} == before
    manifest = json.loads((store.run_dir / "run.json").read_text())
    assert manifest["memory"]["retrievals"][0]["retrieved_chunk_ids"] == ["a"]


def test_memory_block_does_not_copy_chunk_text(tmp_path):
    store, timing = _store_with_three_turns(tmp_path)
    store.write_turn(THREE_RECORDS, timing, memory=[{
        "turn": 1, "role": "active", "agent_id": "Habermas",
        "query": "q", "reason": "retrieved",
        "retrieved_chunk_ids": ["a"]}])

    text = (store.run_dir / "run.json").read_text()
    assert "chunk_text" not in text
    assert "SECRET STORED RECORD" not in text
```

Use the module's existing `_store_with_three_turns` / `_initial_timing` helpers; extend `_store_with_three_turns` with an optional `profiles` argument if it does not already accept one.

- [ ] **Step 2: Run the tests to verify they fail**

Run: `pytest tests/test_deliberation_artifacts.py -k "manifest_freezes or memory_block or write_memory" -v`
Expected: FAIL because the new keyword arguments and manifest keys do not exist.

- [ ] **Step 3: Implement provenance**

- `src/core/deliberation/prompts.py`: add `system_prompt_sha256(persona_body, max_chars)` returning the SHA-256 of `build_system_prompt(persona_body, max_chars)`.
- `src/core/deliberation/artifacts.py`:
  - Import `system_prompt_sha256` from `.prompts`.
  - Add `self._memory: Tuple[Dict[str, Any], ...] = ()` to `ArtifactStore.__init__`.
  - `roster_agents()` adds `prompt_sha256`, `top_p`, `seed`, `max_tokens`.
  - `_manifest()` adds `"memory": self._memory_manifest()`.
  - `_memory_manifest()` sorts records by `(turn, role, agent_id)`, computes the digest over `json.dumps({"enabled": ..., "retrievals": sorted_records}, sort_keys=True, separators=(",", ":"), ensure_ascii=False)`, and returns `{"enabled", "snapshot_digest", "retrievals"}`.
  - `write_turn` and `write_terminal` accept optional `memory`; when provided, replace `self._memory` with a tuple of plain dicts before writing.
  - Add `write_memory(memory)`: store the records and, when `self._timing` is set, rewrite only `run.json`.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `pytest tests/test_deliberation_artifacts.py -v`
Expected: PASS. If the pre-existing "no prompts keys" test fails, remove any new manifest key that echoes prompt text; the hash is allowed, the prompt body is not.

- [ ] **Step 5: Commit (only if requested)**

```bash
git add tests/test_deliberation_artifacts.py \
  src/core/deliberation/prompts.py src/core/deliberation/artifacts.py
git commit -m "feat(deliberation): freeze prompt and retrieval provenance"
```

---

### Task 6: Engine integration and end-to-end ablation proof

**Files:**
- Modify: `src/core/deliberation/engine.py`
- Test: `tests/test_deliberation_memory.py` (new)

**Interfaces:**
- Consumes: `AgentTurnBuilder` (Task 2), `DeliberationOptions.memory_enabled` and `AgentProfile` generation fields (Task 4), `ArtifactStore.write_memory` / `write_turn(memory=...)` / `write_terminal(memory=...)` (Task 5), `system_prompt_sha256` (Task 5).
- Produces:
  - `_active_memory_query(*, topic: str, turn: SchemeTurn, records: Sequence[TurnRecord], agent_id: str) -> str`
  - `_observer_memory_query(*, topic: str, record: TurnRecord) -> str`
  - `_memory_record(*, turn: int, role: str, agent_id: str, trace: Mapping[str, Any]) -> Dict[str, Any]`
  - `_observe_turn(...)` returns a 5-tuple `(entry, calls, outcome, warnings, memory_record)`.

- [ ] **Step 1: Write the failing end-to-end tests**

Create `tests/test_deliberation_memory.py`. Reuse `_seed_vault`, `_configure_engine`, `SCHEME_REL` from `tests.test_deliberation_engine` and `LoopbackServer` from `tests.deliberation_stub`:

```python
"""Real deliberation runs with a real archive behind the memory gate.

Every provider call crosses the loopback HTTP server and every retrieval
reads a real embedded Qdrant store. The assertions inspect the requests the
server actually received and the run.json the engine actually wrote.
"""

import hashlib
import json
import sys
from pathlib import Path

import openai
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402,F401 — binds talos_src

from src.config import config as dh_config  # noqa: E402
from talos_src.core.deliberation.engine import run_deliberation  # noqa: E402
from talos_src.core.deliberation.types import DeliberationOptions  # noqa: E402
from talos_src.core.rag.schemas import MemoryChunk  # noqa: E402
from talos_src.core.rag.vector_store import (  # noqa: E402
    agent_store_path, get_store, reset_stores,
)
from tests.deliberation_stub import LoopbackServer  # noqa: E402
from tests.test_deliberation_engine import (  # noqa: E402
    SCHEME_REL, _configure_engine, _seed_vault,
)


@pytest.fixture(autouse=True)
def _env(tmp_path, monkeypatch):
    monkeypatch.setenv("TALOS_RAG_MIN_SCORE", "0.0")
    monkeypatch.setenv("TALOS_RAG_MIN_TOKEN_CAPITAL", "0")
    _configure_engine(tmp_path, monkeypatch)
    yield
    reset_stores()


def _seed_memory(agent_id: str) -> None:
    get_store(agent_store_path("alice", agent_id)).replace_agent(
        agent_id, [MemoryChunk(
            chunk_id=f"{agent_id}-001", agent_id=agent_id,
            topic="Legitimacy", stance="support",
            text="My archived position: legitimacy requires communicative power.",
            metadata={"political_party": "SPD",
                      "sitting_date": "2024-01-01"})])


def _run(tmp_path, *, turns: int, memory_enabled: bool):
    _seed_vault(tmp_path, turns=turns)
    with LoopbackServer() as stub:
        client = openai.OpenAI(api_key="loopback", base_url=stub.base_url)
        events = list(run_deliberation(
            user_id="alice", project_id="thesis", topic="Legitimacy?",
            scheme=SCHEME_REL, max_chars=100, client=client,
            options=DeliberationOptions(memory_enabled=memory_enabled)))
    run_dir = (tmp_path / "data" / "users" / "alice" / "projects" / "thesis"
               / "Verse" / "02.research_vault" / events[0]["run_dir"])
    return events, stub.state.requests, json.loads(
        (run_dir / "run.json").read_text())


def test_active_turn_is_grounded_and_system_prompt_stays_static(tmp_path):
    _seed_memory("Habermas")
    events, requests, manifest = _run(
        tmp_path, turns=1, memory_enabled=True)

    assert events[-1]["ok"] is True
    active = [request for request in requests
              if "MODE: ACTIVE SPEAKER" in request["messages"][-1]["content"]]
    assert len(active) == 1
    system_prompt = active[0]["messages"][0]["content"]
    user_prompt = active[0]["messages"][-1]["content"]

    assert "[MEMORY STATUS]:" not in system_prompt
    assert "[MEMORY STATUS]:" in user_prompt
    assert "[Habermas-001]" in user_prompt
    assert "communicative power" in user_prompt

    memory = manifest["memory"]
    assert memory["enabled"] is True
    assert [item["role"] for item in memory["retrievals"]] == ["active"]
    assert memory["retrievals"][0]["retrieved_chunk_ids"] == ["Habermas-001"]
    assert memory["retrievals"][0]["reason"] == "retrieved"

    row = manifest["roster"]["agents"][0]
    assert row["prompt_sha256"] == hashlib.sha256(
        system_prompt.encode("utf-8")).hexdigest()


def test_observers_also_consult_their_own_archive(tmp_path):
    _seed_memory("Habermas")
    _seed_memory("Wittgenstein")
    _events, requests, manifest = _run(
        tmp_path, turns=2, memory_enabled=True)

    observer_requests = [request for request in requests
                         if "MODE: OBSERVER" in request["messages"][-1]["content"]]
    assert observer_requests
    for request in observer_requests:
        assert "[MEMORY STATUS]:" in request["messages"][-1]["content"]
        assert "[MEMORY STATUS]:" not in request["messages"][0]["content"]

    roles = sorted(
        (item["turn"], item["role"], item["agent_id"])
        for item in manifest["memory"]["retrievals"])
    assert (1, "active", "Habermas") in roles
    assert (1, "observer", "Wittgenstein") in roles


def test_memory_disabled_is_a_clean_ablation(tmp_path, monkeypatch):
    def _must_not_load(name):
        raise AssertionError("the embedding model must not load")

    monkeypatch.setattr(
        "talos_src.core.rag.vector_store.get_embedding_model", _must_not_load)
    _events, requests, manifest = _run(
        tmp_path, turns=2, memory_enabled=False)

    for request in requests:
        assert "[MEMORY STATUS]:" not in request["messages"][-1]["content"]
        assert "[SYSTEM CONTEXT" not in request["messages"][-1]["content"]

    assert manifest["memory"]["enabled"] is False
    assert manifest["memory"]["retrievals"]
    assert all(item["reason"] == "disabled"
               for item in manifest["memory"]["retrievals"])
    assert all(item["retrieved_chunk_ids"] == []
               for item in manifest["memory"]["retrievals"])
    assert not agent_store_path("alice", "Habermas").exists()


def test_a_broken_archive_is_reported_but_does_not_stop_the_run(tmp_path):
    path = agent_store_path("alice", "Habermas")
    path.parent.mkdir(parents=True)
    path.write_text("not a directory", encoding="utf-8")

    events, requests, manifest = _run(
        tmp_path, turns=1, memory_enabled=True)

    assert events[-1]["ok"] is True
    active = next(request for request in requests
                  if "MODE: ACTIVE SPEAKER" in request["messages"][-1]["content"])
    assert "could not be checked" in active["messages"][-1]["content"]
    assert manifest["memory"]["retrievals"][0]["reason"] == "error"


def test_generation_params_are_sent_and_recorded(tmp_path):
    _seed_vault(tmp_path, turns=1)
    note = (tmp_path / "data" / "users" / "alice" / "projects" / "thesis"
            / "Verse" / "02.research_vault" / "04_Workflows"
            / "parliamentary_deliberation" / "Habermas.md")
    note.write_text(
        note.read_text(encoding="utf-8").replace(
            "temperature: \"0.7\"",
            "temperature: \"0.7\"\nseed: 99\ntop_p: 0.8\nmax_tokens: 120"),
        encoding="utf-8")
    # Rewrite via the scheme note the engine actually loads; the duplicate
    # note warning means the lexicographically first path wins.
    with LoopbackServer() as stub:
        client = openai.OpenAI(api_key="loopback", base_url=stub.base_url)
        events = list(run_deliberation(
            user_id="alice", project_id="thesis", topic="Legitimacy?",
            scheme=SCHEME_REL, max_chars=100, client=client,
            options=DeliberationOptions(memory_enabled=False)))
    assert events[-1]["ok"] is True
    active = next(request for request in stub.state.requests
                  if "MODE: ACTIVE SPEAKER" in request["messages"][-1]["content"])
    assert (active["seed"], active["top_p"], active["max_tokens"]) == (
        99, 0.8, 120)
```

The generation test must target the note path the duplicate-id rule actually
selects (`04_Workflows/parliamentary_deliberation/Habermas.md`), and may
need to update both Habermas notes if the lexicographic winner changes.

- [ ] **Step 2: Run the tests to verify they fail**

Run: `pytest tests/test_deliberation_memory.py -v`
Expected: FAIL because no `[MEMORY STATUS]` block reaches the user prompt and `run.json` has no `memory` block.

- [ ] **Step 3: Integrate the builder and provenance**

In `src/core/deliberation/engine.py`:

- Import `AgentTurnBuilder` and the generation fields already on `AgentProfile`; no new import for the store.
- After preflight, create `builder = AgentTurnBuilder(user_id=user_id, memory_enabled=options_value.memory_enabled)` and `memory_records: List[Dict[str, Any]] = []` before `_finalize` is defined.
- Active loop:
  - Build `query = _active_memory_query(...)` after `active_prompt`.
  - Build `agent_turn = builder.build(mode="deliberate", agent_id=profile.agent_id, system_prompt=session.system_prompt, mode_prompt=active_prompt, query=query, history=session.history)`.
  - Append `_memory_record(...)` before `_complete`.
  - Call `_complete(session, agent_turn.user_prompt, ...)`; `_remember` the same user prompt.
  - Pass `memory=memory_records` to `store.write_turn`.
- Observer wall:
  - Compute `observer_query = _observer_memory_query(topic=topic_text, record=record)`.
  - Pass `builder=builder` and `memory_query=observer_query` to `_observe_turn`.
  - Unpack the new 5-tuple; append the returned memory record.
  - After the observer loop, call `store.write_memory(memory_records)`.
- `_finalize` passes `memory=memory_records` to `store.write_terminal`.
- `_complete` adds `top_p`, `seed`, `max_tokens` kwargs when the profile field is not `None`.
- `_build_sessions` stays as-is: `build_system_prompt()` remains the static system message.
- Add the three query/record helpers near `_turn_id`; bound each query at 4000 characters with a module constant.

- [ ] **Step 4: Run the end-to-end tests to verify they pass**

Run: `pytest tests/test_deliberation_memory.py -v`
Expected: PASS.

- [ ] **Step 5: Run the existing engine and endpoint suites**

Run: `pytest tests/test_deliberation_engine.py tests/test_deliberation_endpoint.py tests/test_deliberation_live_http.py tests/test_deliberation_workspace_api.py tests/test_deliberation_benchmark.py -v`
Expected: PASS after updating the roster-row key assertion in `tests/test_deliberation_engine.py` to include `prompt_sha256`, `top_p`, `seed`, `max_tokens`.

- [ ] **Step 6: Commit (only if requested)**

```bash
git add tests/test_deliberation_memory.py tests/test_deliberation_engine.py \
  src/core/deliberation/engine.py
git commit -m "feat(deliberation): ground turns in persona memory"
```

---

### Task 7: Regression, provenance audit and final verification

**Files:**
- Modify: any test whose exact prompt/roster expectations the new status block changed.
- Test: full targeted suite plus `ruff`.

- [ ] **Step 1: Run the full targeted suite**

Run:

```bash
pytest tests/test_rag_turn.py tests/test_agent_turn_builder.py \
  tests/test_agent_generation_params.py tests/test_deliberation_types.py \
  tests/test_deliberation_prompts.py tests/test_deliberation_artifacts.py \
  tests/test_deliberation_engine.py tests/test_deliberation_endpoint.py \
  tests/test_deliberation_memory.py tests/test_deliberation_workspace_api.py \
  tests/test_deliberation_live_http.py tests/test_deliberation_benchmark.py \
  tests/test_agent_resolution.py tests/test_obsidian_workflow_parser.py -v
```

Expected: PASS. Any failure caused by the new default `memory_enabled=True` status block must be fixed by updating the test's expected prompt, never by disabling memory in the test unless the test is explicitly about the disabled path.

- [ ] **Step 2: Run the real-server smoke proof**

Run:

```bash
pytest tests/test_deliberation_memory.py::test_active_turn_is_grounded_and_system_prompt_stays_static \
       tests/test_deliberation_memory.py::test_memory_disabled_is_a_clean_ablation \
       tests/test_deliberation_memory.py::test_a_broken_archive_is_reported_but_does_not_stop_the_run -v
```

Expected: PASS. Capture the assertions that prove: the retrieved chunk id appears in the real HTTP request's user message, the system message is unchanged, the disabled run never loads the embedding model, and the broken archive still completes.

- [ ] **Step 3: Run lint and the broader suite**

Run: `ruff check src tests && pytest tests -q`
Expected: ruff clean; pytest green, or only pre-existing failures unrelated to this change are reported with their names.

- [ ] **Step 4: Audit the provenance artifact by hand**

Run a single-turn loopback run (the test above is sufficient) and inspect the produced `run.json`:

- `memory.enabled` matches the option.
- `memory.retrievals[*]` carries `query`, `reason`, `retrieved_chunk_ids`.
- `memory.snapshot_digest` is stable across two writes with the same records.
- Every roster row carries `prompt_sha256` and `seed`/`top_p`/`max_tokens`.
- No retrieved chunk text or private note appears in `run.json`.

Record the observed values in the final report.

- [ ] **Step 5: Commit (only if requested)**

```bash
git add -A
git commit -m "test(deliberation): verify memory ablation and provenance"
```
