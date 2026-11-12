# Agent Unit and Retrieval Traces (Backend) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make `(user_id, agent_id)` the one memory unit — one canonical note and one archive per agent — and make every retrieval decision emit an auditable trace into chat, experiments and logs.

**Architecture:** Move the store from `projects/<project>/rag/qdrant` to `users/<user>/agents/<agent_id>/rag/qdrant`; resolve prompts library-first with a vault fallback; merge rather than replace on ingest; serialise every gate decision through `prepare_turn`/`trace_for`; stream it as a `memory_search` envelope and attach it to experiment turns.

**Tech Stack:** Python 3.11, Pydantic v2, embedded Qdrant via LlamaIndex, `sentence-transformers/all-MiniLM-L6-v2`, OpenAI-compatible chat completions, pytest.

**Spec:** `docs/superpowers/specs/2026-11-12-agent-memory-and-search-traces-design.md`

## Global Constraints

- An agent is identified by `(user_id, agent_id)`; two projects that name the same agent share one prompt and one archive.
- `agent_id` is a directory name: non-empty, at most 80 characters, no `/`, `\`, NUL, `.` or `..`; refused, never normalized.
- The existing vault note format (`type: agent-workflow-node`, frontmatter + prompt body) is the only agent note format.
- `TALOS_RAG_ENABLED=false` turns memory off entirely: original prompt byte-for-byte, no tool, no status block, and one `disabled` audit trace with `memory_count=None`.
- `TALOS_RAG_TOP_K=4`, `TALOS_RAG_MIN_SCORE=0.30`, `TALOS_RAG_MAX_CHUNK_CHARS=1200`, `TALOS_RAG_MIN_TOKEN_CAPITAL=1024`, `TALOS_RAG_TOKEN_CAPITAL=6000` keep their current defaults.
- New: `TALOS_RAG_TRACE_MAX_CHUNK_CHARS=4000`; `TALOS_RAG_MAX_TOOL_CALLS=4`.
- Trace chunk text is capped at `trace_max_chunk_chars`; prompt truncation stays at `max_chunk_chars`.
- Citation token grammar: `[A-Za-z0-9][A-Za-z0-9._:-]{1,79}`; `MemoryChunk.validation` rejects an id that could never be cited.
- Merge is the default ingest mode; `--replace-agent`, `--remove-source`, `--remove-chunk` are explicit. A remove that matches zero records refuses.
- `consult` and `search_memory` never take `project_id`; the store path is derived from `(user_id, agent_id)`.
- The embedded Qdrant client is single-writer per path: `get_store` caches by resolved path and tests call `reset_stores()`.
- No retrieval failure may end a chat turn or an experiment: every exception becomes `reason="error"` with the message in `error`.
- Chunk text is untrusted data: flattened for prompts, never interpreted as instructions.
- Stop the studio on port 7860 before any CLI ingest or migration run.
- Commit identity: `Panos Mavroudis <96020112+kokorikos212@users.noreply.github.com>`; no `Co-Authored-By` trailer.
- Run tests with `venv/bin/pytest`.

## Review Focus

These are the five inputs/conditions most likely to bite a user. Each names the owning task; the test is added there.

1. An `agent_id` of `../other` or an absolute path must be refused, not turned into a store directory (Task 1).
2. Two agents with word-for-word identical chunks must never retrieve each other's text (Task 1/3).
3. A disabled `TALOS_RAG_ENABLED` must leave the system prompt byte-identical while still emitting a `disabled` trace (Tasks 6/8/9).
4. A broken store, embedding model or gate must produce `reason="error"` and still answer; it must never masquerade as `no-memory` (Task 6/8).
5. Re-ingesting source B must leave source A's records intact; only an explicit replace/remove deletes them (Task 3/4).

---

### Task 1: Agent identity and per-agent store paths

**Files:**
- Create: `src/core/agent/identity.py`
- Modify: `src/core/rag/vector_store.py:237-266`
- Test: `tests/test_agent_identity.py`

**Interfaces:**
- Consumes: `src.config.config.project_root`.
- Produces:
  - `class AgentIdError(ValueError)`
  - `validate_agent_id(agent_id: str) -> str`
  - `validate_user_id(user_id: str) -> str`
  - `agent_library_dir(user_id: str) -> Path`
  - `rag.vector_store.agent_store_path(user_id: str, agent_id: str) -> Path`
  - `rag.vector_store.agent_stances_path(user_id: str, agent_id: str) -> Path`
  - `rag.vector_store.memory_count_for(user_id: str, agent_id: str) -> int`
  - `rag_store_path` stays defined and documented deprecated for migration tests only.

- [ ] **Step 1: Write the failing tests**

```python
@pytest.mark.parametrize("bad", ["", "   ", "..", ".", "a/b", "a\\b",
                                 "a\x00b", "x" * 81])
def test_invalid_agent_ids_are_refused(bad):
    with pytest.raises(AgentIdError):
        validate_agent_id(bad)

def test_agent_store_path_is_user_scoped_and_not_created(tmp_path, monkeypatch):
    from src.config import config as dh_config
    monkeypatch.setattr(dh_config, "project_root", tmp_path)
    path = agent_store_path("alice", "zoe_agent")
    assert path == (tmp_path / "data/users/alice/agents/zoe_agent/rag/qdrant")
    assert not path.exists()

def test_memory_count_for_a_missing_store_is_zero(tmp_path, monkeypatch):
    from src.config import config as dh_config
    monkeypatch.setattr(dh_config, "project_root", tmp_path)
    assert memory_count_for("alice", "nobody") == 0
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `venv/bin/pytest tests/test_agent_identity.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'talos_src.core.agent.identity'` (or ImportError).

- [ ] **Step 3: Implement `identity.py` and delegate the path helpers**

`validate_agent_id` strips first, then refuses the eight bad shapes. `validate_user_id` uses the same rule. Both return the stripped string. In `vector_store.py`, import the helpers at module level and return `agent_library_dir(user_id) / agent_id / "rag" / "qdrant"` (or `"stances"`) without creating it. `memory_count_for` calls `get_store(path).count(agent_id=agent_id)` and returns `0` when the store path does not exist.

- [ ] **Step 4: Add the isolation test that uses the real store**

```python
def test_identical_text_in_two_agent_stores_never_crosses(tmp_path, monkeypatch):
    _seed_same_text("alice", "alpha")
    _seed_same_text("alice", "beta")
    chunks = get_store(agent_store_path("alice", "alpha")).search(
        "identical sentence", agent_id="alpha")
    assert chunks and all(chunk.agent_id == "alpha" for chunk in chunks)
```

Seed with `merge_agent` once Task 3 lands; until then seed with `replace_agent` (it already exists). Close stores in the fixture.

- [ ] **Step 5: Run tests and the RAG suite**

Run: `venv/bin/pytest tests/test_agent_identity.py tests/test_rag_vector_store.py -v`
Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add src/core/agent/identity.py src/core/rag/vector_store.py tests/test_agent_identity.py
git commit -m "feat(agent): give each agent its own store path"
```

---

### Task 2: Canonical resolution, merged listing and binding notes

**Files:**
- Modify: `src/core/vault/agents.py`
- Modify: `src/core/vault/prompt_writer.py` (add `find_agent_note`, `write_agent_note`; `_find_note` delegates)
- Modify: `src/core/experiment/vault.py:290-315` (`load_schema` gains `user_id`)
- Modify: `src/routers/discourse.py` (agent-prompt / agent-note resolve canonical first)
- Test: `tests/test_agent_resolution.py`, `tests/test_agent_note_api.py`

**Interfaces:**
- Consumes: `agent_library_dir`, `validate_agent_id` from Task 1; `ObsidianWorkflowParser`, `VaultAgent`.
- Produces:
  - `@dataclass(frozen=True) class ResolvedAgent(VaultAgent)` with `note_path: Path` and `source: str` (`"library" | "vault"`).
  - `resolve_agent_note(user_id: str, agent_id: str, vault_path: Optional[Path] = None) -> ResolvedAgent`
  - `load_agents(vault_path: Path, user_id: Optional[str] = None) -> List[VaultAgent]`
  - `ensure_binding_note(user_id: str, project_id: str, agent_id: str, *, note_path: Optional[Path] = None) -> Path`
  - `prompt_writer.find_agent_note(vault_path: Path, agent_id: str) -> Optional[Path]`
  - `prompt_writer.write_agent_note(note_path: Path, *, metadata: Mapping[str, Any], system_prompt: str) -> Path`
  - `experiment.vault.load_schema(vault: Path, requested: str = "", user_id: Optional[str] = None)`
  - `experiment.vault.prepare_plan(...)` passes its `user_id` through.

- [ ] **Step 1: Write failing tests for the three resolution paths**

```python
def test_library_note_wins_over_a_vault_note(env):
    write_agent_note(library / "zoe/agent.md",
                     metadata={"type": "agent-workflow-node", "agent_id": "zoe",
                               "title": "Zoe", "model": "canonical"},
                     system_prompt="CANONICAL PROMPT")
    (vault / "zoe.md").write_text(_note("zoe", "Zoe", "VAULT PROMPT"))
    resolved = resolve_agent_note("alice", "zoe", vault)
    assert resolved.system_prompt == "CANONICAL PROMPT"
    assert resolved.model == "canonical"
    assert resolved.source == "library"
    assert resolved.note_path.name == "agent.md"

def test_vault_note_is_the_legacy_fallback(env):
    resolved = resolve_agent_note("alice", "legacy", vault)
    assert resolved.source == "vault"
    assert resolved.note_path.name == "legacy.md"

def test_unknown_agent_names_both_paths(env):
    with pytest.raises(AgentPromptError) as exc:
        resolve_agent_note("alice", "missing", vault)
    assert "agents/missing/agent.md" in str(exc.value)
    assert "missing.md" in str(exc.value)

def test_merged_listing_includes_a_library_only_agent(env):
    ids = [agent.agent_id for agent in load_agents(vault, user_id="alice")]
    assert "library_only" in ids and "legacy" in ids
```

- [ ] **Step 2: Run them to verify they fail**

Run: `venv/bin/pytest tests/test_agent_resolution.py -v`
Expected: FAIL on the missing names.

- [ ] **Step 3: Implement resolution and the binding writer**

`resolve_agent_note` validates the id, tries `load_agent(agent_library_dir(user_id)/agent_id, agent_id)`; if not `None`, returns a `ResolvedAgent` with `note_path=<dir>/agent.md`, `source="library"`. Otherwise, when `vault_path` is given, use `find_agent_note` + `load_agent`; return `source="vault"`. Otherwise raise `AgentPromptError` naming both paths. `load_agents` builds the vault list as today, then overlays canonical records for ids whose library `agent.md` resolves; a canonical record with no vault note is appended; sort by `(label.casefold(), agent_id)`.

`ensure_binding_note` picks the vault folder containing the most `agent-workflow-node` notes (ties by POSIX path; fallback `04_Workflows/personas`), writes `<folder>/<agent_id>.md` if absent, and returns it. If it exists with the same effective id, return it unchanged. If it exists declaring a different `agent_id`, raise `AgentPromptError`. The body is `Canonical record: agents/<agent_id>/agent.md`.

- [ ] **Step 4: Write failing tests for binding notes**

```python
def test_binding_note_is_idempotent(env):
    first = ensure_binding_note("alice", "thesis", "library_only")
    second = ensure_binding_note("alice", "thesis", "library_only")
    assert first == second
    assert frontmatter.load(first).metadata["agent_id"] == "library_only"

def test_binding_note_refuses_a_conflicting_note(env):
    (vault / "04_Workflows" / "library_only.md").write_text(
        _note("someone_else", "Other", "x"))
    with pytest.raises(AgentPromptError, match="different agent_id"):
        ensure_binding_note("alice", "thesis", "library_only")
```

- [ ] **Step 5: Route the prompt editor to the canonical note**

Add a failing test in `tests/test_agent_note_api.py`: with a canonical `agent.md` and a binding vault note, `POST /api/discourse/agent-note` (and the prompt-save route) changes `agents/<id>/agent.md` and leaves the binding body untouched; the response's `note_path` points at the canonical record. In `src/routers/discourse.py`, call `resolve_agent_note(user_id, agent_id, vault)` first; when `source == "library"`, read/write with `agent_library_dir(user_id)/agent_id` as the vault argument to the existing `load_agent_note`/`save_agent_note` helpers. Keep the vault branch exactly as today.

- [ ] **Step 6: Run the resolution tests**

Run: `venv/bin/pytest tests/test_agent_resolution.py tests/test_experiment_vault.py tests/test_agent_note_api.py -v`
Expected: PASS. Existing vault-only behaviour is unchanged because `user_id` defaults to `None`.

- [ ] **Step 7: Commit**

```bash
git add src/core/vault/agents.py src/core/vault/prompt_writer.py \
  src/core/experiment/vault.py src/routers/discourse.py \
  tests/test_agent_resolution.py tests/test_agent_note_api.py
git commit -m "feat(agent): resolve canonical notes and write bindings"
```

---

### Task 3: Citation grammar and merge-safe store primitives

**Files:**
- Modify: `src/core/rag/schemas.py`
- Modify: `src/core/rag/vector_store.py`
- Test: `tests/test_rag_schemas.py`, `tests/test_rag_vector_store.py`

**Interfaces:**
- Consumes: Task 1 paths.
- Produces:
  - `MemoryChunk` validates `chunk_id` against `CITATION_ID_PATTERN` (module constant, same regex as the UI).
  - `PersonaMemoryStore.merge_agent(agent_id: str, chunks: Sequence[MemoryChunk]) -> int`
  - `PersonaMemoryStore.list_chunks(agent_id: str) -> List[MemoryChunk]`
  - `PersonaMemoryStore.remove_source(agent_id: str, source: str) -> int`
  - `PersonaMemoryStore.remove_chunk(agent_id: str, chunk_id: str) -> int`
  - `PersonaMemoryStore.untargeted_count(agent_id: str) -> int`
  - point ids are `uuid.uuid5(namespace, f"{agent_id}\x00{chunk_id}")` where `namespace = uuid.UUID("6f1d7d9c-3c1e-5f6a-9a0b-2f0e4f9d8c71")`.

- [ ] **Step 1: Write failing schema tests**

```python
@pytest.mark.parametrize("bad", ["c", "", "a" * 81, "../x", "has space"])
def test_chunk_id_must_be_citable(bad):
    with pytest.raises(ValidationError, match="chunk_id"):
        MemoryChunk(chunk_id=bad, agent_id="a", topic="t", stance="for",
                    text="x")

def test_chunk_id_accepts_dots_colons_and_colons():
    chunk = MemoryChunk(chunk_id="zoe-07-04.v2:final", agent_id="a",
                        topic="t", stance="for", text="x")
    assert chunk.chunk_id == "zoe-07-04.v2:final"
```

Update existing fixtures whose ids are shorter than two characters (`"c"` → `"c1"`) in every test file that builds `MemoryChunk`/`RetrievedChunk`.

- [ ] **Step 2: Write failing merge tests**

```python
def test_reingesting_one_source_preserves_another(store):
    store.merge_agent("zoe", [chunk("zoe-01", source="a")])
    store.merge_agent("zoe", [chunk("zoe-02", source="b")])
    store.merge_agent("zoe", [chunk("zoe-01", text="updated", source="a")])
    ids = {item.chunk_id: item.text for item in store.list_chunks("zoe")}
    assert ids == {"zoe-01": "updated", "zoe-02": "x"}

def test_remove_source_refuses_zero_only_at_call_site(store):
    store.merge_agent("zoe", [chunk("zoe-01", source="a")])
    assert store.remove_source("zoe", "missing") == 0
    assert store.remove_source("zoe", "a") == 1

def test_untargeted_count_counts_records_without_source(store):
    store.replace_agent("zoe", [chunk("zoe-01")])  # no source stamp
    assert store.untargeted_count("zoe") == 1
```

`chunk(chunk_id, text="x", source=None)` is a test helper building `MemoryChunk` and adding `metadata["source"]` when given.

- [ ] **Step 3: Run the tests to verify they fail**

Run: `venv/bin/pytest tests/test_rag_schemas.py tests/test_rag_vector_store.py -v`
Expected: FAIL — validation accepts `"c"`, `merge_agent` missing.

- [ ] **Step 4: Implement validation and the store methods**

`MemoryChunk` uses `Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]{1,79}$")` on `chunk_id`. `_to_node` passes `id_=<uuid5>` to `TextNode`. `merge_agent` validates ownership like `replace_agent`, then `index.insert_nodes` (upsert by deterministic id) and returns the count. `list_chunks` scrolls the collection with an `agent_id` filter, maps payloads back to `MemoryChunk`, and sorts by `chunk_id`. `remove_source`/`remove_chunk` count the matching points through the raw client, return `0` without deleting when the count is zero, otherwise delete and return the count. `untargeted_count` counts `agent_id` plus `IsEmpty(source)`.

- [ ] **Step 5: Run tests**

Run: `venv/bin/pytest tests/test_rag_schemas.py tests/test_rag_vector_store.py tests/test_rag_ingest.py -v`
Expected: PASS after the fixture id updates.

- [ ] **Step 6: Commit**

```bash
git add src/core/rag/schemas.py src/core/rag/vector_store.py \
  tests/test_rag_schemas.py tests/test_rag_vector_store.py tests/test_rag_ingest.py
git commit -m "feat(rag): merge records by chunk id in per-agent stores"
```

---

### Task 4: Ingest CLI targets agents and merges by default

**Files:**
- Modify: `src/core/rag/ingest.py`
- Modify: `scripts/rag_ingest.py` (no change needed if it delegates; verify)
- Test: `tests/test_rag_ingest.py`

**Interfaces:**
- Consumes: `merge_agent`, `remove_source`, `remove_chunk`, `untargeted_count`, `agent_stances_path`.
- Produces:
  - `ingest_file(*, user_id: str, path: Path, source: str = "", mode: str = "merge", replace_agent_id: str = "", remove_source_slug: str = "", remove_chunk_id: str = "", settings: Optional[RagSettings] = None) -> Dict[str, Any]`
  - CLI flags `--user`, `--file`, `--source`, `--replace-agent`, `--remove-source`, `--remove-chunk`, `--agent-id`; `--project` accepted and ignored with a warning.

- [ ] **Step 1: Write failing CLI tests through `main(argv)`**

```python
def test_default_ingest_merges_and_stamps_source(env):
    rc = main(["--user", "alice", "--file", str(path), "--source", "speech-a"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] and out["mode"] == "merge"
    chunks = store.list_chunks("alpha")
    assert chunks[0].metadata["source"] == "speech-a"
    assert (agent_stances_path("alice", "alpha") / "speech-a.json").is_file()

def test_remove_source_with_zero_matches_refuses(env):
    rc = main(["--user", "alice", "--agent-id", "alpha",
               "--remove-source", "nope"])
    assert rc == 2
    assert "matched 0" in json.loads(capsys.readouterr().out)["error"]

def test_remove_source_requires_agent_id(env, path):
    rc = main(["--user", "alice", "--remove-source", "speech-a"])
    assert rc == 2

def test_duplicate_chunk_ids_in_one_file_abort_before_writing(env):
    with pytest.raises(IngestError, match="duplicate"):
        ingest_file(user_id="alice", path=dup_path)
```

- [ ] **Step 2: Run to verify failure**

Run: `venv/bin/pytest tests/test_rag_ingest.py -v`
Expected: FAIL on the new signature/flags.

- [ ] **Step 3: Implement the ingest modes**

`load_chunks` stamps `metadata["source"]` (the `--source` value or `path.stem`) before `MemoryChunk.model_validate`, but never overwrites an existing `source`. Group by `agent_id`; dispatch per mode. Merge writes the stance file `agent_stances_path/<safe_source>.json` atomically. Replace calls `replace_agent`; remove calls the store method and raises `IngestError` on zero matches. Print one JSON object with `mode`, `chunks`, `agents`, `removed`, `untargeted`, `stances` and the deprecation warning when `--project` is used. `reset_stores()` in `finally`.

- [ ] **Step 4: Run the test and a real ingest smoke**

Run: `venv/bin/pytest tests/test_rag_ingest.py -v`
Then, with the studio stopped: `venv/bin/python scripts/rag_ingest.py --user <user> --file <real stance json> --source smoke`; inspect the printed JSON and `data/users/<user>/agents/<id>/rag/stances/smoke.json`.

- [ ] **Step 5: Commit**

```bash
git add src/core/rag/ingest.py tests/test_rag_ingest.py docs/RAG.md
git commit -m "feat(rag): target the agent archive on ingest"
```

---

### Task 5: One-shot migration CLI

**Files:**
- Create: `src/core/agent/migrate.py`
- Create: `scripts/agents_migrate.py`
- Test: `tests/test_agents_migrate.py`

**Interfaces:**
- Consumes: `load_agents`, `find_agent_note`, `write_agent_note`, `agent_store_path`, `agent_stances_path`, `rag_store_path` (legacy), `merge_agent`.
- Produces:
  - `migrate(user_id: str, project_ids: Sequence[str], *, rewrite_bindings: bool = False, force: bool = False) -> Dict[str, Any]`
  - CLI `--user`, repeated `--project`, `--rewrite-bindings`, `--force`; prints exactly one JSON object.

- [ ] **Step 1: Write the failing migration test**

```python
def test_migration_copies_the_note_and_merges_stance_files(env):
    result = migrate("alice", ["thesis"])
    assert result["ok"] is True
    canonical = agent_library_dir("alice") / "zoe" / "agent.md"
    assert canonical.is_file()
    assert frontmatter.load(canonical).metadata["agent_id"] == "zoe"
    assert (agent_library_dir("alice") / "zoe" / "rag" / "stances"
            / "thesis__zoe.json").is_file()
    assert {chunk.chunk_id for chunk in
            get_store(agent_store_path("alice", "zoe")).list_chunks("zoe")} == {
                "zoe-01", "zoe-02"}
    assert "thesis" in result["legacy_stores_left_in_place"]
```

Add: an existing different `agent.md` is reported as a conflict and left untouched without `--force`; `--rewrite-bindings` replaces the vault body with the pointer while preserving frontmatter; a stance filename already holding different content is a conflict, not an overwrite.

- [ ] **Step 2: Run to verify failure**

Run: `venv/bin/pytest tests/test_agents_migrate.py -v`
Expected: FAIL with ModuleNotFoundError.

- [ ] **Step 3: Implement `migrate` and the CLI shim**

For each project: load the vault agents; for each, locate the note with `find_agent_note`; build canonical frontmatter (all metadata plus `agent_id`, `type: agent-workflow-node`) and body; write with `write_agent_note` when absent (or `--force`). Read each `projects/<p>/rag/stances/*.json`, parse chunks, stamp `metadata.source = f"{project_id}__{stem}"`, merge per agent by `agent_id` into the agent store, and copy the file to the agent stances folder (collision with different bytes → conflict). Rewrite vault bodies only when asked. Print counts and conflicts. The old store is never deleted.

- [ ] **Step 4: Run the tests**

Run: `venv/bin/pytest tests/test_agents_migrate.py -v`
Expected: PASS.

- [ ] **Step 5: Real migration smoke (studio stopped)**

Run the exact command from the spec for `Panos`/`branching_experiment`/`assembly_deliberation`, capture JSON, verify Zoe's archive count is 48 and that `agents/zoe_konstantopoulou_agent/rag/stances/` has one file per project. Do not delete legacy stores.

- [ ] **Step 6: Commit**

```bash
git add src/core/agent/migrate.py scripts/agents_migrate.py tests/test_agents_migrate.py
git commit -m "feat(agent): migrate project notes and archives into the library"
```

---

### Task 6: Trace serializer, settings and service signatures

**Files:**
- Create: `src/core/rag/trace.py`
- Modify: `src/core/rag/settings.py`
- Modify: `src/core/rag/schemas.py` (`memory_count: Optional[int] = None`)
- Modify: `src/core/rag/service.py`
- Test: `tests/test_rag_trace.py`, `tests/test_rag_service.py`, `tests/test_rag_settings.py`, `tests/test_rag_end_to_end.py`

**Interfaces:**
- Consumes: `RetrievalContext`, `RagSettings`.
- Produces:
  - `RagSettings.trace_max_chunk_chars: int = 4000`, `RagSettings.max_tool_calls: int = 4`.
  - `trace_for(context: RetrievalContext, *, via: str, query: str = "", token_capital: Optional[int] = None, settings: Optional[RagSettings] = None) -> Dict[str, Any]`.
  - `consult(*, user_id, agent_id, query, token_capital=None, settings=None) -> RetrievalContext` (no `project_id`).
  - `search_memory(*, user_id, agent_id, query, top_k=4, topic="", political_party="", sitting_date="", settings=None) -> RetrievalContext`.
  - `consult` sets `memory_count` on every decision after the count.

- [ ] **Step 1: Write failing trace/settings tests**

```python
def test_trace_shape_carries_full_records_and_caps_text():
    context = RetrievalContext(agent_id="zoe", query="q", used=True,
                               reason="retrieved", memory_count=48,
                               chunks=[RetrievedChunk(
                                   chunk_id="zoe-01", agent_id="zoe",
                                   topic="Education", stance="for",
                                   text="x" * 9000,
                                   metadata={"source": "a"}, score=0.61)])
    trace = trace_for(context, via="automatic", token_capital=5120,
                      settings=RagSettings(trace_max_chunk_chars=4000))
    assert trace["memory_count"] == 48
    assert trace["chunks"][0]["chunk_id"] == "zoe-01"
    assert len(trace["chunks"][0]["text"]) == 4000

def test_disabled_trace_has_no_memory_count(monkeypatch):
    monkeypatch.setenv("TALOS_RAG_ENABLED", "false")
    context = consult(user_id="alice", agent_id="zoe", query="q")
    trace = trace_for(context, via="automatic")
    assert (trace["reason"], trace["used"], trace["memory_count"]) == (
        "disabled", False, None)

def test_gate_sets_the_count_on_no_memory(monkeypatch):
    context = consult(user_id="alice", agent_id="nobody", query="q")
    assert (context.reason, context.memory_count) == ("no-memory", 0)
```

- [ ] **Step 2: Run to verify failure**

Run: `venv/bin/pytest tests/test_rag_trace.py tests/test_rag_settings.py -v`
Expected: FAIL on `trace_for`/settings fields and the extra `project_id`.

- [ ] **Step 3: Implement**

`trace_for` returns exactly the keys `via, query, used, reason, memory_count, elapsed_ms, token_capital, error, chunks`; each chunk has `chunk_id, topic, stance, text, score, metadata`. `query` defaults to `context.query`; chunk text is sliced to `trace_max_chunk_chars`. `consult` counts once (`store.count`) after opening the store, assigns it in `decision`, and treats `count == 0` as `no-memory`. `search_memory` opens `agent_store_path(user_id, agent_id)` and sets `used/reason` as today but no floor. Update every caller and test to drop `project_id`; update RAG tests to seed `get_store(agent_store_path(...))`.

- [ ] **Step 4: Run the RAG suite**

Run: `venv/bin/pytest tests/test_rag_trace.py tests/test_rag_service.py tests/test_rag_settings.py tests/test_rag_end_to_end.py tests/test_rag_tool.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/core/rag/trace.py src/core/rag/settings.py src/core/rag/schemas.py \
  src/core/rag/service.py src/core/rag/__init__.py tests/test_rag_*.py
git commit -m "feat(rag): serialize every retrieval decision as a trace"
```

---

### Task 7: Memory status block and citation ids in the prompt

**Files:**
- Modify: `src/core/rag/prompts.py`
- Modify: `src/core/rag/service.py` (`remaining_token_capital` reserve)
- Test: `tests/test_rag_prompts.py`, `tests/test_rag_service.py`

**Interfaces:**
- Produces:
  - `MEMORY_STATUS_RESERVE_CHARS = 300`
  - `compose_system_prompt(system_prompt: str, context: RetrievalContext, *, tool_available: bool, max_chunk_chars: int = 1200) -> str`
  - `remaining_token_capital(*, system_prompt, message, history, settings, reserve_chars: int = 0) -> int`
  - `format_context` renders `1. [provenance] [id]` then the quoted text.

- [ ] **Step 1: Write failing prompt tests**

```python
def test_no_memory_status_says_no_archive():
    prompt = compose_system_prompt("PERSONA", _context(reason="no-memory",
                                                       memory_count=0),
                                   tool_available=False)
    assert prompt.startswith("PERSONA")
    assert "No personal archive is connected to you." in prompt
    assert "say no" in prompt

def test_retrieved_status_names_the_count_and_the_tool_only_when_available():
    context = _context(used=True, reason="retrieved", memory_count=48,
                       chunks=[_chunk("zoe-07-04")])
    with_tool = compose_system_prompt("P", context, tool_available=True)
    without = compose_system_prompt("P", context, tool_available=False)
    assert "48 stored records" in with_tool
    assert "retrieved 1 records" in with_tool
    assert "search_persona_memory" in with_tool
    assert "search_persona_memory" not in without
    assert "[zoe-07-04]" in with_tool

def test_error_with_unknown_count_does_not_claim_no_archive():
    prompt = compose_system_prompt(
        "P", _context(reason="error", error="boom", memory_count=None),
        tool_available=False)
    assert "could not be checked" in prompt
    assert "Do not claim it was searched or that you have no archive." in prompt

def test_format_context_puts_the_id_outside_the_quote():
    block = format_context(_context(used=True, chunks=[_chunk("zoe-07-04")]))
    assert '1. [' in block and '[zoe-07-04]' in block
    assert block.index("[zoe-07-04]") < block.index('"')

def test_reserve_reduces_remaining_capital():
    settings = RagSettings(token_capital=1000)
    plain = remaining_token_capital(system_prompt="", message="",
                                    history=[], settings=settings)
    reserved = remaining_token_capital(system_prompt="", message="",
                                       history=[], settings=settings,
                                       reserve_chars=300)
    assert plain - reserved == 75
```

- [ ] **Step 2: Run to verify failure**

Run: `venv/bin/pytest tests/test_rag_prompts.py -v`
Expected: FAIL on `compose_system_prompt`.

- [ ] **Step 3: Implement**

Build `_status_block(context, tool_available)` with the exact sentences in spec §9.1. Append it to `system_prompt.rstrip()` with a blank line. Append `format_context` only when `context.used and context.chunks`; the citation rule and tool line live in the status block. Keep `augment_system_prompt` for legacy callers. `remaining_token_capital` subtracts `reserve_chars` from `token_capital` before the character estimate.

- [ ] **Step 4: Run the prompt and service tests**

Run: `venv/bin/pytest tests/test_rag_prompts.py tests/test_rag_service.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/core/rag/prompts.py src/core/rag/service.py tests/test_rag_prompts.py \
  tests/test_rag_service.py
git commit -m "feat(rag): tell the agent what its archive did this turn"
```

---

### Task 8: `prepare_turn` — one orchestration point

**Files:**
- Create: `src/core/rag/turn.py`
- Test: `tests/test_rag_turn.py`

**Interfaces:**
- Consumes: `consult`, `remaining_token_capital`, `compose_system_prompt`, `trace_for`, `memory_count_for`.
- Produces:
  - `@dataclass(frozen=True) class MemoryTurn: prompt: str; trace: Dict[str, Any]; tool_available: bool; context: Optional[RetrievalContext]`
  - `prepare_turn(*, user_id: str, agent_id: str, system_prompt: str, query: str, message: str = "", history: Optional[Sequence[Any]] = None, token_capital: Optional[int] = None, allow_tool: bool = False, settings: Optional[RagSettings] = None, consult_fn: Optional[Callable[..., RetrievalContext]] = None) -> MemoryTurn`

- [ ] **Step 1: Write failing tests**

```python
def test_disabled_returns_the_prompt_byte_for_byte(monkeypatch, env):
    monkeypatch.setenv("TALOS_RAG_ENABLED", "false")
    turn = prepare_turn(user_id="alice", agent_id="zoe",
                        system_prompt="  PERSONA\n", query="q",
                        allow_tool=True)
    assert turn.prompt == "  PERSONA\n"
    assert turn.tool_available is False
    assert turn.trace["reason"] == "disabled"
    assert turn.trace["memory_count"] is None

def test_tool_is_available_only_when_records_exist(env):
    _seed("zoe")
    turn = prepare_turn(user_id="alice", agent_id="zoe",
                        system_prompt="P", query="education",
                        allow_tool=True)
    assert turn.tool_available is True
    assert "search_persona_memory" in turn.prompt

def test_gate_error_still_returns_a_composed_turn(env):
    def broken(**kwargs):
        raise RuntimeError("embedding failed")
    turn = prepare_turn(user_id="alice", agent_id="zoe",
                        system_prompt="P", query="q", allow_tool=False,
                        consult_fn=broken)
    assert turn.prompt.startswith("P")
    assert turn.trace["reason"] == "error"
    assert "embedding failed" in turn.trace["error"]
```

- [ ] **Step 2: Run to verify failure**

Run: `venv/bin/pytest tests/test_rag_turn.py -v`
Expected: FAIL with ModuleNotFoundError.

- [ ] **Step 3: Implement**

When settings are disabled: return the original prompt, `tool_available=False`, and a synthetic disabled context/trace; never open the store. Otherwise, when `allow_tool`, call `memory_count_for` (a failure becomes `None`, not zero). Compute capital with `remaining_token_capital(..., reserve_chars=MEMORY_STATUS_RESERVE_CHARS)` when the caller did not supply it. Call `consult_fn` (default `consult`) inside a `try`; any exception becomes an error `RetrievalContext`. Tool availability requires a known count `> 0`. Compose via `compose_system_prompt`. Serialise with `trace_for(context, via="automatic", token_capital=capital, settings=settings)`.

- [ ] **Step 4: Run tests**

Run: `venv/bin/pytest tests/test_rag_turn.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/core/rag/turn.py tests/test_rag_turn.py
git commit -m "feat(rag): orchestrate prompt and trace in prepare_turn"
```

---

### Task 9: Chat stream — automatic trace, bound memory tool, tool loop

**Files:**
- Modify: `src/core/agent/persona_chat.py`
- Modify: `src/core/agent/tools/rag_tools.py`
- Test: `tests/test_persona_chat_memory.py` (new), `tests/test_canvas_agent_chat.py`

**Interfaces:**
- Consumes: `prepare_turn`, `trace_for`, `search_memory`.
- Produces:
  - `MEMORY_TOOL_NAME = "search_persona_memory"`
  - `build_bound_memory_tool() -> Dict[str, Any]` (no `agent_id` property)
  - `parse_memory_call(arguments: str) -> Dict[str, Any]` raising `MemoryToolError` for blank query, `agent_id`, `top_k` outside 1–10 or unknown fields.
  - `_agent_message(..., memory: Optional[List[Dict[str, Any]]] = None)`
  - `_MAX_TOOL_ROUNDS = 4`
  - NDJSON: `memory_search` (automatic after `start`; tool before its result), `final.rag` = automatic trace, `final.memory` = all traces.

- [ ] **Step 1: Write the failing stream tests**

```python
def test_the_automatic_trace_arrives_between_start_and_first_delta(client, env):
    events = _stream(client, env, "Do you have access to a database?")
    types = [event["type"] for event in events]
    assert types.index("memory_search") < types.index("delta")
    trace = events[types.index("memory_search")]["trace"]
    assert trace["via"] == "automatic"
    assert trace["reason"] in {"low-relevance", "retrieved"}

def test_final_carries_rag_and_every_trace(client, env):
    final = _stream(client, env, "education")[-1]
    assert final["rag"] == final["memory"][0]
    assert all("chunks" in trace for trace in final["memory"])

def test_disabled_prompt_is_unchanged_and_traced(monkeypatch, client, env):
    monkeypatch.setenv("TALOS_RAG_ENABLED", "false")
    events = _stream(client, env, "hello")
    assert env["fake"].requests[0]["messages"][0]["content"] == VANCE_PROMPT
    assert events[1]["trace"]["reason"] == "disabled"

def test_a_memory_tool_call_emits_a_tool_trace_and_result(env):
    # script: tool_call search_persona_memory{query: "education"}, then text
    events = _stream(...)
    tool_traces = [event for event in events
                   if event.get("trace", {}).get("via") == "tool"]
    assert len(tool_traces) == 1
    assert tool_traces[0]["trace"]["chunks"]
    assert any(message["role"] == "tool" for message in env["fake"].requests[1]["messages"])

def test_the_tool_budget_is_enforced(env):
    # script five tool calls; only TALOS_RAG_MAX_TOOL_CALLS=4 run
    ...
```

- [ ] **Step 2: Run to verify failure**

Run: `venv/bin/pytest tests/test_persona_chat_memory.py -v`
Expected: FAIL — no `memory_search` envelope.

- [ ] **Step 3: Implement**

- Replace `_consult_memory` with `_prepare_memory` returning `MemoryTurn` (catch settings errors into an error context). Load the caller and peers with `load_agents(vault_path, user_id=user_id)` so a library-only agent can be addressed. After `start`, yield the automatic `memory_search`. Tools list = peer tool plus bound memory tool when `turn.tool_available`. In the tool loop dispatch by name: peer path unchanged; memory path parses and executes, caps total memory calls at `settings.max_tool_calls`, emits `memory_search` with `via="tool"` before appending the tool result, and returns `{"ok": true, "agent_id", "count", "chunks"}` or `{"ok": false, "error"}`. Tool failures never end the turn. Include `memory` in `final`.

- [ ] **Step 4: Run the chat suites**

Run: `venv/bin/pytest tests/test_persona_chat_memory.py tests/test_canvas_agent_chat.py tests/test_agent_pause.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/core/agent/persona_chat.py src/core/agent/tools/rag_tools.py \
  tests/test_persona_chat_memory.py tests/test_canvas_agent_chat.py docs/RAG.md
git commit -m "feat(chat): stream memory searches and offer the bound tool"
```

---

### Task 10: Peer replies consult their own archive

**Files:**
- Modify: `src/core/agent/peer_messages.py`
- Modify: `src/core/agent/persona_chat.py`
- Test: `tests/test_peer_memory.py`

**Interfaces:**
- Consumes: `prepare_turn`.
- Produces:
  - `@dataclass(frozen=True) class PeerReply: text: str; memory: List[Dict[str, Any]]`
  - `peer_reply(client, *, peer, model, sender, message, user_id="", history=None) -> PeerReply`
  - `agent_message` `received` leg carries `memory`; `sent`/`failed` do not.

- [ ] **Step 1: Write failing tests**

```python
def test_a_peer_with_memory_is_told_about_it(env):
    reply = peer_reply(fake_client, peer=zoe, model="m", sender=vance,
                       message="What is your position on education?",
                       user_id="alice")
    system = fake_client.requests[0]["messages"][0]["content"]
    assert "personal archive" in system.lower()
    assert reply.memory[0]["reason"] == "retrieved"

def test_a_peer_without_memory_is_told_it_has_none(env):
    reply = peer_reply(fake_client, peer=plain, model="m", sender=vance,
                       message="...", user_id="alice")
    assert "No personal archive is connected" in fake_client.requests[0]["messages"][0]["content"]
    assert reply.memory[0]["memory_count"] == 0

def test_the_peer_query_includes_the_last_two_turns(fake_client, ...):
    peer_reply(..., message="CURRENT", history=[
        {"role": "user", "content": "ONE"},
        {"role": "assistant", "content": "TWO"},
        {"role": "user", "content": "THREE"}])
    trace = fake_client.traces[0]
    assert "CURRENT" in trace["query"] and "TWO" in trace["query"]
    assert "ONE" not in trace["query"]
```

- [ ] **Step 2: Run to verify failure**

Run: `venv/bin/pytest tests/test_peer_memory.py -v`
Expected: FAIL — `peer_reply` returns `str`.

- [ ] **Step 3: Implement**

`peer_reply` builds the query from the message plus the last two history entries (content only), calls `prepare_turn(allow_tool=False)`, sends the composed prompt, and returns `PeerReply(text=..., memory=[trace])`. Update the chat call site to pass `user_id` and `history`, and to attach the memory list to the `received` envelope. Update `_agent_message` to include `memory` only when it is not `None`.

- [ ] **Step 4: Run the peer and chat tests**

Run: `venv/bin/pytest tests/test_peer_memory.py tests/test_persona_chat_memory.py tests/test_canvas_agent_chat.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/core/agent/peer_messages.py src/core/agent/persona_chat.py \
  tests/test_peer_memory.py
git commit -m "feat(chat): give peer replies their own memory trace"
```

---

### Task 11: Experiment runner and branching use the same trace

**Files:**
- Modify: `src/core/experiment/runner.py:223-440`
- Modify: `src/core/experiment/branching.py:100-260,370-445`
- Test: `tests/test_experiment_rag.py`, `tests/test_branching_experiment.py`, new `tests/test_branching_memory.py`

**Interfaces:**
- Consumes: `prepare_turn`, `MemoryTurn`, `memory_count_for`, `resolve_agent_note`, `trace_for`.
- Produces:
  - Runner `turn` events gain `memory` (same list as chat; automatic-only, one trace); `rag` remains the automatic trace.
  - `TurnRecord` gains `memory: Dict[str, Any]`, `rag_query: str`, `rag_used: bool`, `memory_count: Optional[int]`, `rag_chunks: List[Dict[str, Any]]`; `rag_chunks_retrieved` stays.
  - Report top level keeps `agents` keys and adds `agent_id`, `note`, `memory_count` per agent.
  - `run_turn(..., consult_memory=..., ...)` keeps its injected callback and passes it to `prepare_turn` as `consult_fn`; `project_id` remains accepted but is not passed to retrieval.

- [ ] **Step 1: Write failing runner tests**

```python
def test_a_statement_gate_now_sees_the_token_capital(env):
    # seed a store and set TALOS_RAG_MIN_TOKEN_CAPITAL above the available
    events = run_with_min_capital(10**9)
    turn = _turn(events, "statement", "alpha")
    assert turn["rag"]["reason"] == "low-token-capital"
    assert turn["memory"] == [turn["rag"]]

def test_a_turn_event_carries_full_chunk_records(env):
    _seed_memory()
    turn = _turn(run_experiment(...), "consideration", "alpha")
    assert turn["rag"]["chunks"][0]["text"]
    assert turn["rag"]["chunks"][0]["chunk_id"] == "alpha-01"
    assert turn["rag"]["memory_count"] == 1

def test_a_broken_store_still_completes_the_lap(env):
    # corrupt the store path, assert final ok and trace reason=error
```

- [ ] **Step 2: Write failing branching tests**

```python
def test_each_branch_turn_records_its_trace_and_query(env):
    report = run_branching(...)
    record = report["branches"]["a"]["turns"][0]
    assert record["memory"]["via"] == "automatic"
    assert record["rag_query"]
    assert record["rag_used"] == record["memory"]["used"]
    assert record["memory_count"] == record["memory"]["memory_count"]
    assert record["rag_chunks"][0]["chunk_id"]

def test_report_agents_carry_note_and_count(env):
    report = run_branching(...)
    for agent in report["agents"].values():
        assert agent["agent_id"]
        assert agent["note"].endswith(".md")
        assert agent["memory_count"] >= 0
```

- [ ] **Step 3: Run to verify failure**

Run: `venv/bin/pytest tests/test_experiment_rag.py tests/test_branching_memory.py -v`
Expected: FAIL on missing keys/fields.

- [ ] **Step 4: Implement**

Runner: replace `_memory_system_prompt` with `_memory_for_turn` that computes capital with the reserve and calls `prepare_turn`; keep the never-raise wrapper; attach `memory: [trace]` to both turn events. Branching: replace the consult/augment pair with `prepare_turn` (passing `consult_fn=consult_memory`), populate all new `TurnRecord` fields from the trace/context, and enrich the report agents block with `resolve_agent_note` (fail-soft: `note=""`) and `memory_count_for`.

- [ ] **Step 5: Run the experiment suites**

Run: `venv/bin/pytest tests/test_experiment_rag.py tests/test_experiment_runner.py tests/test_branching_experiment.py tests/test_branching_memory.py tests/test_branching_loopback.py -v`
Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add src/core/experiment/runner.py src/core/experiment/branching.py \
  tests/test_experiment_rag.py tests/test_branching_experiment.py tests/test_branching_memory.py
git commit -m "feat(experiment): trace memory on every call"
```

---

### Task 12: Real-infrastructure proof and docs

**Files:**
- Create: `tests/test_agent_memory_integration.py`
- Create: `docs/AGENT_MEMORY.md`
- Modify: `docs/RAG.md`
- Modify: `docs/BRANCHING_EXPERIMENT.md`

- [ ] **Step 1: Write the integration test (real Qdrant, real MiniLM, loopback HTTP)**

```python
def test_two_sources_survive_a_third_ingest_and_a_real_search(tmp_path, monkeypatch):
    # redirect config.project_root, ingest source A then B for one agent
    # assert -> 2 chunks, then re-ingest A with changed text -> still 2
    # search through the real embedding model -> ids from both sources
    # remove source B -> 1 remains; remove missing -> IngestError at CLI
    # migrate a legacy stance file -> same ids in the new agent store

def test_a_real_chat_turn_exposes_the_trace_and_survives_a_dead_store(env):
    # loopback server + FastAPI TestClient: NDJSON has start, memory_search,
    # delta, final; then corrupt the store and assert final ok with error trace
```

- [ ] **Step 2: Run it and record the output**

Run: `venv/bin/pytest tests/test_agent_memory_integration.py -v`
Expected: PASS; capture the full output in the implementation notes.

- [ ] **Step 3: Run the full suite**

Run: `venv/bin/pytest`
Expected: all tests pass, no new warnings.

- [ ] **Step 4: Write the docs**

`docs/AGENT_MEMORY.md`: the unit, library layout, resolution order, binding notes, migration command, ingest modes, isolation and locking, stop-the-studio rule. Update `docs/RAG.md` with the agent store path, trace schema, status block and env vars. Update `docs/BRANCHING_EXPERIMENT.md` with the new report fields.

- [ ] **Step 5: Commit**

```bash
git add tests/test_agent_memory_integration.py docs/AGENT_MEMORY.md \
  docs/RAG.md docs/BRANCHING_EXPERIMENT.md
git commit -m "test(memory): prove the agent unit against real Qdrant and MiniLM"
```

---

## Self-review notes

- Spec §7.1–7.6 → Tasks 1, 2, 5. §7.4.1 → Tasks 3, 4. §8.1–8.4 → Tasks 6, 7, 8, 9. §8.5 → Task 10. §9 → Task 7. §11.2/§11.3 branching fields → Task 11 (log/sidecar rendering is Plan 3). §12 → Tasks 6, 8. §13 failure tolerance → Tasks 6, 8, 9, 11. §14 → Task 12.
- `MemoryChunk` validation is in Task 3: §7.4.1 says the shape is unchanged, but §8.1 and §14 require rejecting an uncitable id; only the validator is added.
