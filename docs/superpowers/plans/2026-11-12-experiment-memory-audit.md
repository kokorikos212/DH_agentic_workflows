# Experiment Memory Audit and Views Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make every experiment run auditable in a dedicated `log.md` plus a machine-readable memory sidecar, and expose the traces and citations in the console — live Turns, past-log Sources, and branching Reports — with a three-input creation form.

**Architecture:** The runner already receives a trace per call after Plan 1. It writes a human-readable callout into the Markdown log and one JSON line per call into `<log>.memory.jsonl`; the CLI writes a branching `log.md` next to `report.json`. The experiment router reads those artifacts through path-guarded routes; the console renders shared turn cards with `CitedText` and `MemoryTraceCell`.

**Tech Stack:** Python 3.11, FastAPI, frontmatter, pytest; React 19, TypeScript, Vite, Tailwind 4.

**Spec:** `docs/superpowers/specs/2026-11-12-agent-memory-and-search-traces-design.md`

## Global Constraints

- The raw experiment log stays byte-for-byte the file on disk; rendered views are separate.
- `log(<scenario>-<schema>-<run_id>).md` remains one file per run; the sidecar is `<log>.memory.jsonl`, append-only, one JSON object per call, carrying `run_id`.
- Every consideration and statement call gets a memory callout and a sidecar entry, including `no-memory`, `low-token-capital`, `disabled` and `error`.
- The sidecar contains the full trace including record text; the Markdown log contains the human-readable summary.
- The branching CLI writes `log.md` next to `report.json`; every experiment run has a dedicated log.
- Both the sidecar route and the report route resolve the requested path inside the project's `EXPERIMENTS/` tree and refuse anything outside it (`is_relative_to`). A client path is never used directly.
- A missing or corrupt sidecar renders "this run predates memory traces"; it never fails the log view.
- Creation takes exactly three inputs: topic, deliberators, schema. Each agent brings its own prompt/model/temperature/store; nothing about an agent is re-entered.
- An ad-hoc scenario is written under `EXPERIMENTS/Senarios/ad-hoc-<slug>.md` and run through the existing scenario/schema path; there is no second runner.
- Every selected deliberator must appear in the schema and every schema agent must be selected.
- Library-only agents get a binding note before validation so the canvas resolves.
- Branching report per-turn fields: `memory`, `rag_query`, `rag_used`, `memory_count`, `rag_chunks`; `rag_chunks_retrieved` stays. Agents block adds `agent_id`, `note`, `memory_count`.
- Stop the studio on port 7860 before any CLI ingest or migration run.
- Commit identity: `Panos Mavroudis <96020112+kokorikos212@users.noreply.github.com>`; no `Co-Authored-By` trailer.

## Review Focus

1. A log request for `../../etc/passwd` or an absolute path must be refused, not read (Task 4).
2. A missing or corrupt sidecar must show the "predates memory traces" notice and still render the raw log (Tasks 3/6).
3. A report with a branch that has zero turns, or with no `memory` keys (an old report), must render without crashing (Task 7).
4. Two runs writing the same log must keep the existing lock, and a repeated `run_id` must append to the same log and sidecar rather than truncate (Task 1).
5. An experiment whose agents have no memory must still run and log truthful `no-memory` callouts (Tasks 1/2/9).

---

### Task 1: Log memory callouts and the `.memory.jsonl` sidecar

**Files:**
- Modify: `src/core/experiment/logbook.py`
- Modify: `src/core/experiment/runner.py:319-425`
- Test: `tests/test_experiment_logbook.py`

**Interfaces:**
- Consumes: the trace dict from Plan 1 Task 11 (`turn["rag"]`).
- Produces:
  - `memory_sidecar_path(log_path: Path) -> Path` = `log_path.with_suffix(".memory.jsonl")`.
  - `read_memory_sidecar(log_path: Path) -> List[Dict[str, Any]]` — tolerant line-by-line JSON; skips blank/corrupt lines; returns `[]` when the file is missing.
  - `Logbook.consideration(..., memory: Optional[Dict[str, Any]] = None)` and `Logbook.statement(..., memory: Optional[Dict[str, Any]] = None)`.
  - `_memory_callout(trace: Dict[str, Any]) -> str` and `_append_memory(payload: Dict[str, Any]) -> None`.
  - Sidecar entry: `{"run_id","phase","index","agent_id","label","target","text","trace"}`.

- [ ] **Step 1: Write failing callout tests**

```python
def test_retrieved_callout_lists_records_and_scores(logbook):
    chunk = book.consideration(index=1, agent=AGENT, text="T",
                               metrics=METRICS, memory=TRACE_RETRIEVED)
    assert "> [!note] Memory · automatic · retrieved · 48 records" in chunk
    assert 'Query: "Public resource allocation' in chunk
    assert "`zoe-07-04` (0.41, Accountability)" in chunk

def test_rejected_callout_says_low_relevance_and_lists_rejects(book):
    chunk = book.statement(turn=TURN, text="T", metrics=METRICS,
                           attempts=1, memory=TRACE_REJECTED)
    assert "low-relevance" in chunk
    assert "`zoe-07-04` (0.21, Accountability)" in chunk

def test_no_memory_and_low_capital_callouts_are_truthful(book):
    assert "no-memory" in book.consideration(..., memory=TRACE_NONE)
    assert "low-token-capital" in book.statement(..., memory=TRACE_STARVED)

def test_sidecar_appends_one_line_per_call(book, tmp_path):
    book.consideration(..., memory=TRACE_RETRIEVED)
    book.statement(..., memory=TRACE_REJECTED)
    rows = read_memory_sidecar(book.path)
    assert [row["phase"] for row in rows] == ["consideration", "statement"]
    assert rows[0]["trace"]["chunks"][0]["text"]
```

Add: a second `Logbook.begin` with the same `run_id` appends (does not truncate) and keeps earlier sidecar rows; a corrupt sidecar line is skipped.

- [ ] **Step 2: Run to verify failure**

Run: `venv/bin/pytest tests/test_experiment_logbook.py -v`
Expected: FAIL — `consideration()` has no `memory` parameter.

- [ ] **Step 3: Implement the callout and sidecar**

`_memory_callout` emits the spec §11.3 block: `> [!note] Memory · automatic · <reason> · <N> records · <ms> ms`, a `Query: "<query>"` line, then either `K records above the floor: ...` (retrieved), `K records below the floor: ...` (low-relevance), `no records`/`no-memory`, available capital for `low-token-capital`, or the error text. Omit the callout only when `memory is None` (legacy callers). `_append_memory` opens the sidecar in append mode, writes one compact JSON line, and never raises into the run (log a warning on OSError). Wire the trace from the runner into both `book.consideration(...)` and `book.statement(...)`.

- [ ] **Step 4: Run the logbook and runner tests**

Run: `venv/bin/pytest tests/test_experiment_logbook.py tests/test_experiment_runner.py tests/test_experiment_rag.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/core/experiment/logbook.py src/core/experiment/runner.py \
  tests/test_experiment_logbook.py tests/test_experiment_runner.py
git commit -m "feat(experiment): audit every memory call in the log"
```

---

### Task 2: Branching `log.md` next to the report

**Files:**
- Modify: `src/core/experiment/branching.py` (add `render_report_markdown`)
- Modify: `scripts/branching_experiment.py`
- Test: `tests/test_branching_experiment.py`

**Interfaces:**
- Consumes: report dict from Plan 1 Task 11.
- Produces:
  - `render_report_markdown(report: Dict[str, Any]) -> str`
  - CLI writes `output.parent / "log.md"` after `report.json`, and prints its path in the JSON result.

- [ ] **Step 1: Write the failing test**

```python
def test_cli_writes_a_log_next_to_the_report(tmp_path):
    code = main([... "--output", str(tmp_path / "run" / "report.json")])
    assert code == 0
    log = (tmp_path / "run" / "log.md").read_text(encoding="utf-8")
    assert "# Branching deliberation log" in log
    assert "## Baseline" in log and "## Branch a" in log
    assert "[zoe-07-04]" in log or "no-memory" in log

def test_every_turn_renders_its_memory_callout(env):
    markdown = render_report_markdown(report)
    assert markdown.count("Memory · automatic") == total_turns
```

- [ ] **Step 2: Run to verify failure**

Run: `venv/bin/pytest tests/test_branching_experiment.py -v`
Expected: FAIL — no `log.md`.

- [ ] **Step 3: Implement the renderer**

For each section (baseline, branch a, branch b), render `## Baseline`/`## Branch <id>`, the event for a branch, then one subsection per turn: speaker label, utterance text, and a callout from the recorded `memory` (reuse the same text rules as Task 1; import `_memory_callout` or a shared helper). Include the agent block (label, model, agent_id, note, memory_count) and the isolation proof lines. The renderer is pure; the CLI writes it.

- [ ] **Step 4: Run the branching tests**

Run: `venv/bin/pytest tests/test_branching_experiment.py tests/test_branching_memory.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/core/experiment/branching.py scripts/branching_experiment.py \
  tests/test_branching_experiment.py
git commit -m "feat(experiment): write a dedicated branching log"
```

---

### Task 3: Experiment API — agents, ad-hoc scenario creation, log sidecar

**Files:**
- Modify: `src/routers/experiment.py`
- Modify: `src/core/experiment/vault.py` (`create_scenario_note`)
- Test: `tests/test_experiment_endpoint.py`, new `tests/test_experiment_creation_api.py`

**Interfaces:**
- Consumes: `load_agents`, `resolve_agent_note`, `ensure_binding_note`, `memory_count_for`, `read_memory_sidecar`.
- Produces:
  - `create_scenario_note(vault: Path, *, topic: str, schema: str, cast: Sequence[str], max_chars: int = 600) -> str` — returns the vault-relative path; slug collision appends `-2`, `-3`; an identical `(topic, schema, cast)` note is reused.
  - `schema_note_targets(vault: Path, schema: str) -> Dict[str, Path]` in `experiment/vault.py` — reads the raw canvas JSON and maps each markdown file node's stem to its vault path without requiring the note to exist (so a missing library-only binding can be written exactly where the canvas points).
  - `GET /api/discourse/experiments/options` gains `agents: [{agent_id,label,model,memory_count,source,note_path,in_vault}]`.
  - `POST /api/discourse/experiments/scenario` body `{user_id,project_id,topic,schema,cast,max_chars}` → `{ok,path}`; validates cast ↔ schema and writes binding notes before validation.
  - `POST /api/discourse/experiments/agents/bind` body `{user_id,project_id,agent_id}` → `{ok,path}` (used by the form when a library-only agent is selected).
  - `GET /api/discourse/experiments/log` adds `memory: [...]`, `memory_available: bool`.

- [ ] **Step 1: Write failing endpoint tests**

```python
def test_options_lists_library_agents_with_counts(env):
    body = client.get("/api/discourse/experiments/options",
                      params={"user_id": "alice", "project_id": "thesis"}).json()
    row = next(a for a in body["agents"] if a["agent_id"] == "library_only")
    assert row["source"] == "library"
    assert row["memory_count"] == 1

def test_creating_a_scenario_writes_a_topic_note(env):
    body = client.post("/api/discourse/experiments/scenario", json={
        "user_id": "alice", "project_id": "thesis",
        "topic": "The harbour levy", "schema": "triad",
        "cast": ["alpha", "beta"]}).json()
    assert body["ok"] and body["path"].startswith("EXPERIMENTS/Senarios/ad-hoc-")
    assert "The harbour levy" in (vault / body["path"]).read_text()

def test_creating_a_scenario_rejects_a_cast_that_differs_from_the_schema(env):
    body = client.post(..., json={"cast": ["alpha"]}).json()
    assert body["ok"] is False and "every schema agent" in body["error"]

def test_a_binding_is_written_for_a_library_only_agent(env):
    body = client.post("/api/discourse/experiments/agents/bind", json={
        "user_id": "alice", "project_id": "thesis",
        "agent_id": "library_only"}).json()
    assert body["ok"] and (vault / body["path"]).is_file()

def test_log_payload_includes_the_sidecar(env):
    run_one(...)
    detail = client.get(..., params={"path": log_path}).json()
    assert detail["memory_available"] is True
    assert detail["memory"][0]["phase"] == "consideration"
```

- [ ] **Step 2: Run to verify failure**

Run: `venv/bin/pytest tests/test_experiment_creation_api.py -v`
Expected: FAIL — 404 on the new routes.

- [ ] **Step 3: Implement**

`create_scenario_note` slugifies the topic (`[^a-z0-9]+` → `-`, cap 48, fallback `experiment`), loads existing `ad-hoc-*.md` notes and reuses one with identical frontmatter/body; otherwise picks the next free `-N`. Frontmatter: `type: experiment-topic`, `title`, `schema`, `cast`, `max_chars`; body `# <title>\n\n## Experiment topic\n\n<topic>\n`. Validate topic length with `MAX_TOPIC_CHARS` and max_chars with the existing bounds.

The scenario endpoint: call `schema_note_targets(vault, schema)`, and for each selected agent with no vault note call `ensure_binding_note(..., note_path=targets.get(agent_id))`; then resolve the schema through `load_schema(vault, schema, user_id)` and require `set(cast) == {agent.agent_id for agent in schema.agents}`. Write the note only after validation passes. Both endpoints use `_error_response`/`_NO_STORE`.

- [ ] **Step 4: Run the endpoint suite**

Run: `venv/bin/pytest tests/test_experiment_endpoint.py tests/test_experiment_creation_api.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/routers/experiment.py src/core/experiment/vault.py \
  tests/test_experiment_endpoint.py tests/test_experiment_creation_api.py
git commit -m "feat(experiment): create ad-hoc scenarios and expose agents"
```

---

### Task 4: Path-guarded reports routes

**Files:**
- Modify: `src/routers/experiment.py`
- Test: `tests/test_experiment_reports_api.py`

**Interfaces:**
- Produces:
  - `GET /api/discourse/experiments/reports?user_id&project_id` → `{ok, reports:[{run_id,topic,generated_at,path,turns,mean_divergence}]}`, newest first.
  - `GET /api/discourse/experiments/report?user_id&project_id&path` → `{ok, path, report}`.
  - Internal `resolve_report_path(project_dir: Path, requested: str) -> Path` guarded by `is_relative_to(project_dir/"EXPERIMENTS"/"branching")`.

- [ ] **Step 1: Write failing tests including traversal**

```python
def test_reports_lists_runs_newest_first(env):
    body = client.get(..., params={"user_id": "alice",
                                   "project_id": "thesis"}).json()
    assert [row["run_id"] for row in body["reports"]] == ["new", "old"]

@pytest.mark.parametrize("bad", ["../../etc/passwd", "/etc/passwd",
                                 "EXPERIMENTS/../../x.json",
                                 "EXPERIMENTS/branching/../log.md"])
def test_report_route_refuses_paths_outside_the_tree(env, bad):
    body = client.get(..., params={"path": bad}).json()
    assert body["ok"] is False

def test_report_route_returns_the_parsed_report(env):
    body = client.get(..., params={"path": "EXPERIMENTS/branching/new/report.json"}).json()
    assert body["report"]["schema"] == "branching_deliberation/v1"
```

- [ ] **Step 2: Run to verify failure**

Run: `venv/bin/pytest tests/test_experiment_reports_api.py -v`
Expected: FAIL — 404.

- [ ] **Step 3: Implement**

Root is `resolve_project_dir(user_id, project_id)`; the report root is `EXPERIMENTS/branching` under it. Resolve the candidate with `.resolve()`, require `is_relative_to(root)` and `.suffix == ".json"` and `is_file()`. Listing globs `*/report.json`, parses fail-soft (a broken report is skipped with an `error` row), sorts by `generated_at` then run id descending. All responses `Cache-Control: no-store`.

- [ ] **Step 4: Run tests**

Run: `venv/bin/pytest tests/test_experiment_reports_api.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/routers/experiment.py tests/test_experiment_reports_api.py
git commit -m "feat(experiment): expose branching reports behind a path guard"
```

---

### Task 5: Frontend types and shared turn card

**Files:**
- Modify: `frontend/src/api.ts:1033-1220,2020-2040` (`ExperimentTurnEvent.memory`, log detail `memory`, reports types and calls)
- Create: `frontend/src/components/ExperimentTurnCard.tsx`
- Test: Task 8 headless proof; typecheck here.

**Interfaces:**
- Consumes: `CitedText`, `MemoryTraceCell`, `MemorySearchTrace`, `ExperimentCallMetrics`.
- Produces:
  - `ExperimentTurnEvent.rag?: MemorySearchTrace`, `.memory?: MemorySearchTrace[]`
  - `ExperimentLogDetail.memory: ExperimentMemoryEntry[]`, `.memory_available: boolean` where `ExperimentMemoryEntry = {run_id,phase,index,agent_id,label,target,text,trace}`
  - `ExperimentReportSummary`, `ExperimentReport` types.
  - `ExperimentTurnCard({ phase, index, label, target, text, memory, metrics })` — renders `CitedText` with sources from `memory`, then `MemoryTraceCell`, then the metrics line.

- [ ] **Step 1: Add types and the card**

Sources map = union of all `memory[].chunks`. Old payloads without `memory` default to `[]`; the card renders text without chips. Add `api.listExperimentReports` and `api.getExperimentReport`.

- [ ] **Step 2: Typecheck**

Run: `npm run lint`
Expected: PASS.

- [ ] **Step 3: Commit**

```bash
git add frontend/src/api.ts frontend/src/components/ExperimentTurnCard.tsx
git commit -m "feat(experiment-ui): share a cited turn card"
```

---

### Task 6: Console Turns tab and log Sources toggle

**Files:**
- Modify: `frontend/src/components/ExperimentConsole.tsx:37-423`
- Modify: `frontend/src/components/ExperimentLogBrowser.tsx`
- Test: Task 8 headless proof; typecheck here.

**Interfaces:**
- Consumes: `ExperimentTurnCard`, `api.getExperimentLog().memory`.
- Produces:
  - `Tab = 'setup' | 'telemetry' | 'turns' | 'logs' | 'reports'`; a `turns` state collected from `onTurn`.
  - Turns tab renders one `ExperimentTurnCard` per event with `data-experiment-turn` and a count in the empty state.
  - Log browser adds a `Raw | Sources` toggle; Sources renders cards from `memory`; when `memory_available === false` shows `This run predates memory traces.`

- [ ] **Step 1: Collect turns**

`onTurn` appends the event (not replace); reset on `initiate`. The Telemetry tab keeps the raw terminal unchanged.

- [ ] **Step 2: Implement the tabs**

Turns tab: scrollable cards in arrival order, each with phase/index, speaker → target, text, cell, metrics. Log browser: state `view: 'raw' | 'sources'`; keep fetching once; Sources uses the same card.

- [ ] **Step 3: Typecheck and build**

Run: `npm run lint && npm run build`
Expected: PASS.

- [ ] **Step 4: Commit**

```bash
git add frontend/src/components/ExperimentConsole.tsx \
  frontend/src/components/ExperimentLogBrowser.tsx
git commit -m "feat(experiment-ui): add Turns and Sources views"
```

---

### Task 7: Reports tab and report viewer

**Files:**
- Create: `frontend/src/components/ExperimentReports.tsx`
- Modify: `frontend/src/components/ExperimentConsole.tsx` (mount tab)
- Test: Task 8; typecheck here.

**Interfaces:**
- Consumes: `api.listExperimentReports`, `api.getExperimentReport`, `ExperimentTurnCard`.
- Produces: a Reports tab listing `run_id · topic · turns · mean divergence`, selecting one and rendering `Baseline`, each branch with its event, and every turn card. Missing `memory` on an old report → no chips/cell, never a crash. Empty branch → `No turns recorded.`

- [ ] **Step 1: Implement**

Use two panes on wide screens (list left, report right), one column on small. Paths in the list are opaque ids; the viewer passes them back to the API.

- [ ] **Step 2: Typecheck and build**

Run: `npm run lint && npm run build`
Expected: PASS.

- [ ] **Step 3: Commit**

```bash
git add frontend/src/components/ExperimentReports.tsx \
  frontend/src/components/ExperimentConsole.tsx
git commit -m "feat(experiment-ui): browse branching reports"
```

---

### Task 8: New-experiment mode (topic, deliberators, schema)

**Files:**
- Modify: `frontend/src/components/ExperimentLauncher.tsx`
- Modify: `frontend/src/components/ExperimentConsole.tsx`
- Modify: `frontend/src/api.ts` (agent rows, createScenario, bindAgent)
- Test: real proof Task 9; typecheck here.

**Interfaces:**
- Consumes: options `agents`, `POST /experiments/scenario`, `POST /experiments/agents/bind`.
- Produces: mode toggle `Existing scenario | New experiment`; in New mode: topic textarea, deliberator multi-select (`label · model · N records`), schema select; `Create & preview` writes the scenario note and sets `scenarioPath`; `Initiate` runs it. Existing mode unchanged.

- [ ] **Step 1: Implement the form**

Multi-select is checkbox rows (not a native `<select multiple>`) for keyboard/touch. Selecting a library-only agent (`in_vault === false`) calls the bind endpoint once and logs the path. Disable Create until topic is non-empty, at least two deliberators are selected, and a schema is chosen. Show backend errors inline.

- [ ] **Step 2: Typecheck and build**

Run: `npm run lint && npm run build`
Expected: PASS.

- [ ] **Step 3: Commit**

```bash
git add frontend/src/components/ExperimentLauncher.tsx \
  frontend/src/components/ExperimentConsole.tsx frontend/src/api.ts
git commit -m "feat(experiment-ui): create an experiment from topic and cast"
```

---

### Task 9: Real experiment proof and docs

**Files:**
- Create: `scripts/prove_experiment_memory.py`
- Modify: `tests/test_experiment_endpoint.py` (real loopback lap through the HTTP route)
- Modify: `docs/BRANCHING_EXPERIMENT.md`, `docs/AGENT_MEMORY.md`

- [ ] **Step 1: Write the real proof test**

```python
def test_a_full_lap_writes_callouts_and_a_readable_sidecar(env):
    # real loopback provider, real Qdrant + MiniLM, run through
    # POST /api/discourse/experiments/run
    events = read_ndjson(response)
    final = events[-1]
    assert final["ok"] is True
    log = Path(final["log_path"])
    sidecar = log.with_suffix(".memory.jsonl")
    assert sidecar.is_file()
    rows = read_memory_sidecar(vault / log)
    assert len(rows) == len(plan.cast) + len(plan.turns)
    assert all("trace" in row for row in rows)
    raw = (vault / log).read_text()
    assert raw.count("Memory · automatic") == len(rows)
    # the log endpoint serves the same rows
```

- [ ] **Step 2: Write and run the CLI proof**

`scripts/prove_experiment_memory.py` starts a loopback server, seeds the store, runs the existing `/run` endpoint with a real lap, then reads `log.md` + sidecar and prints a JSON summary (`turns`, `callouts`, `sidecar_rows`, `log_path`). Run it and record the output.

- [ ] **Step 3: Real branching proof**

Run `scripts/branching_experiment.py` against the migrated `branching_experiment` project (studio stopped, real DeepSeek, temperature 0.0), then verify `report.json` carries `memory`/`rag_query`/`rag_chunks` per turn and `log.md` exists beside it with one callout per turn. Record the command and JSON output.

- [ ] **Step 4: Full suite and docs**

Run: `venv/bin/pytest`.
Update `docs/BRANCHING_EXPERIMENT.md` (report fields, `log.md`) and `docs/AGENT_MEMORY.md` (experiment workflow, sidecar, views, creation). Commit.

```bash
git add scripts/prove_experiment_memory.py tests/test_experiment_endpoint.py \
  docs/BRANCHING_EXPERIMENT.md docs/AGENT_MEMORY.md
git commit -m "test(experiment): prove memory audit on a real lap"
```

---

## Self-review notes

- Spec §11.1 → Task 8 (backend Task 3). §11.2 → Plan 1 Task 11 (runner), Task 1 here (audit). §11.3 → Tasks 1, 2. §11.4 → Tasks 3, 4, 6, 7. §11.5 → Task 9. §14.5 → Task 9.
- The experiment console keeps the raw Telemetry tab byte-for-byte; only new tabs render.
- Creation writes a note and reuses the existing runner; no second execution path exists.
