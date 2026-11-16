# Deliberation Experiment Mechanism — Design

**Date:** 2026-11-11
**Status:** Proposed — awaiting approval
**Surface:** Workflow Studio → Obsidian spatial canvas
**Vault root:** `<project>/Verse/02.research_vault`

> **Amendment 2026-11-12 — scenarios and schemas are independent.** A scenario
> note now carries only its topic and optional `max_chars`; it must not name a
> schema or a cast. The schema canvas owns the cast and turn order. The console
> pairs any scenario with any schema at run time, and `prepare_plan` requires an
> explicit schema. Passages below that describe scenario-level `schema`/`cast`
> are superseded by this amendment.

## 1. Intent

One button turns a vault-authored experiment into a running deliberation.

The experiment already exists in the Obsidian vault as three ordinary pieces:

- a **scenario note** — the topic and an optional statement limit;
- a **schema canvas** — the cast and its pass graph;
- **persona notes** — each agent's system prompt, model and temperature.

The button reads those three artifacts, runs the deliberation exactly as the
canvas wires it, and appends everything said and thought to one Markdown log in
the same vault. The same text streams into a telemetry terminal while the run
unfolds.

The log is the database. Obsidian owns authoring, reading, search, backlinks and
analysis. The Studio owns execution, the append-only log writer, telemetry and a
small retrieval browser. There is no parallel run store.

## 2. What the user asked for

- A button labelled **Initiate deliberation experiment**.
- A topic text selected from the vault, passed to every chat agent so each one
  forms a private opinion from its persona.
- Then the first agent in turn passes an argument to the next agent, following
  the graph. Each agent considers only the scenario input (initially) and the
  response of the previous agent.
- The outcomes of each consideration and argumentation are kept in a `.md` log
  in a dedicated vault folder.
- A perfect retrieval system for the logs of each experiment.
- When the button is pressed, a telemetry terminal opens showing what is being
  appended to `Logs/log(scenario-schema).md`.
- Arrangements will be changed later to improve dialogue quality against
  metrics. This design only builds the mechanism and the measurements; scoring
  is deliberately deferred.

## 3. Why this shape

The existing scheme-table deliberation engine (`src/core/deliberation/`) is a
different instrument: a Markdown table drives strict JSON turns with observer
agents, private per-agent logs and a run directory. It is not changed here.

This mechanism is canvas-native and much smaller:

| | Scheme engine | Experiment mechanism |
|---|---|---|
| Turn plan | Markdown table | Schema canvas nodes and edges |
| Turn content | JSON protocol | Natural-language statement |
| What an agent sees | Full protocol context | Topic, own private view, previous statement |
| Log | Per-run directory of artifacts | One combined vault Markdown log |
| Retrieval | Run manifests and personal logs | Deterministic files, headings, wikilinks, index |

Keeping them separate avoids bending a validated protocol into a different
experiment while reusing every piece that already exists: the canvas parser,
the vault persona loader, provider resolution and the NDJSON streaming style.

## 4. Vault conventions

All paths are relative to `02.research_vault`.

```
EXPERIMENTS/
  Senarios/                        ← scenario notes (also accept Scenarios/)
    Theater Deliberation.md
  Schemas/
    circle.canvas
  Logs/
    log(theater-deliberation-circle).md
    Index.md
```

### 4.1 Scenario note

Obsidian frontmatter is the machine contract; the body is the prose the user
writes for themselves and for the agents.

```markdown
---
type: experiment-topic
title: Theater Deliberation
max_chars: 600          # optional; default 600
---

# Theater Deliberation

## Experiment topic

We are the cast of a political play, meeting to devise Act 1. ...

## Run notes

- ...                  ← author note, never sent to agents
```

- `type` must be exactly `experiment-topic`.
- The note names no schema and no cast: either can be chosen independently at
  launch, so the same topic runs with any arrangement in `EXPERIMENTS/Schemas`.
- `max_chars` bounds public statements, not private considerations.
- **Topic extraction:** if the body has an H2 heading matching
  `Experiment topic` or `Topic` (case-insensitive), only that section is the
  topic. Otherwise the whole body is the topic. `## Cast and turn order` and
  `## Run notes` are human notes and must never reach a prompt.

### 4.2 Schema canvas

An ordinary Obsidian `.canvas`. Only two things matter to the runner:

- **File nodes** whose note has `type: agent-workflow-node` are cast
  candidates. The existing `ObsidianCanvasParser` already resolves each node to
  `agent_id`, `label`, `note_path` and the note body.
- **Edges** `fromNode → toNode` are permitted passes. Node ids are mapped to
  agent ids; edges touching text/group nodes are ignored.

One run walks the schema's cast **once** — every agent speaks exactly once.
A closing edge from the last agent back to the first sets `closed_loop`, and the
log records that the last statement hands back to the opener. Multi-lap runs,
branching and passthrough nodes are out of scope.

The order is derived by following agent edges from the one agent node with no
incoming agent edge. A pure cycle has no such node, so the runner starts at the
first agent node in canvas array order. The UI always shows the resulting chain,
so this fallback is visible rather than implicit.

### 4.3 Validation

Validation runs in preview and again before any file is written:

- scenario exists inside `EXPERIMENTS/Senarios` (or `Scenarios`), has
  `type: experiment-topic` and a non-empty topic;
- an explicit schema is supplied and resolves inside `EXPERIMENTS/Schemas`, is
  a valid canvas, and contains at least two agent nodes;
- the schema has no duplicate agent node, no branch, and no disconnected agent;
- each consecutive pair in the derived cast has a direct edge; a missing edge
  names the agent that cannot be reached;
- each persona note has a non-empty body (the system prompt);
- `max_chars` is within 100–4000.

Preview failures are `ok: false` with a human-readable message and HTTP 200, so
the launcher can show the problem without a network error. A run re-validates
and refuses with a single `final` envelope; it writes nothing.

### 4.4 What Obsidian owns (offloading)

| Task | Owner |
|---|---|
| Draw/rearrange the pass graph | Obsidian canvas |
| Write topic, cast, run notes | Obsidian note |
| Edit persona prompt/model/temperature | Obsidian note (or the existing prompt editor) |
| Read the log, fold/unfold thought callouts | Obsidian callouts |
| Find logs by scenario, schema or agent | Obsidian search, backlinks, graph view |
| Compare runs visually / query metrics | Obsidian Dataview or Bases over the log frontmatter and headings |
| Rename/move experiments | Obsidian; filenames derive from file stems |

The Studio intentionally does not duplicate these: it generates plain Markdown
with frontmatter, headings, wikilinks and tables, and provides only enough
listing/reading to launch and inspect a run without leaving the canvas.

## 5. The run

Two phases, in this order.

### Phase A — private consideration

For each cast agent, in cast order, one provider call:

- **system:** the persona note body, unchanged;
- **user:** a private-consideration brief containing the scenario title, the
  complete topic, and an instruction to form a private opinion in a few
  sentences. The brief is marked `MODE: PRIVATE CONSIDERATION`.
- Nothing else. No other agent's text, no transcript.

The opinion is written to the log. It is never included in another agent's
prompt.

### Phase B — the pass chain

For each turn, one provider call:

- **system:** the persona note body, unchanged;
- **user:** a public-statement brief marked `MODE: PUBLIC STATEMENT` containing:
  - the scenario title and full topic;
  - the speaker's own private opinion from Phase A;
  - the incoming statement, for every turn after the first only;
  - the target agent's label and the `max_chars` ceiling;
  - an instruction to respond to the topic and the incoming statement only,
    never to summarise a discussion it has not seen.

No accumulated conversation. Each call is built from scratch, so an agent
cannot see more than the topic, its own thought, and the statement passed to
it. This is the experimental condition, not an implementation detail.

If a statement exceeds `max_chars`, one shorten call is made with the same
constraints. If it is still over, it is truncated at a word boundary. The log
records `attempts`, actual characters and `truncated`.

The last turn targets the first agent when the schema closes the loop; the log
marks it as handing back. Otherwise it simply closes the run.

### 5.1 Provider calls

- Per-agent model/temperature, resolved through the Studio's existing provider
  resolution (`resolve_chat_client` / `resolve_chat_model`), so a key saved in
  the Client Key Enclave works here exactly as in chat.
- Non-streaming per call (`stream=False`). The telemetry granularity is the
  completed consideration/statement, not individual tokens.
- Each call records: phase, turn, agent, model, elapsed ms, prompt chars,
  completion chars, prompt/completion/total tokens (or `null` when the provider
  omits usage), attempt number and outcome.
- A transport error, empty reply or unusable reply fails the run and is written
  to the log. A canned fallback statement is never fabricated.

### 5.2 Events (NDJSON)

`POST /api/discourse/experiments/run` streams newline-delimited JSON with
`Cache-Control: no-store` and `X-Accel-Buffering: no`:

```
start   run_id, log_path, scenario, schema, cast, turns, max_chars,
        closed_loop, started_at
phase   phase: "consideration" | "statements", index, total
append  run_id, markdown, offset        ← byte-for-byte what was written
turn    run_id, phase, index, agent_id, label, target, text, chars, metrics
final   ok, status: "complete" | "cancelled" | "failed", run_id?, log_path?,
        turns_completed, error?, metrics?, warnings[]
```

Exactly one `final`. A preflight refusal is a single `final` with `ok: false`,
no run id and no file write. The terminal concatenates `append.markdown`, so
what the user watches is exactly what the file receives; `offset` is the UTF-8
byte length before the chunk, which makes that equality checkable in tests.

### 5.3 Cancellation and failure

- `POST /api/discourse/experiments/{run_id}/cancel` sets that run's event. The
  runner checks it before every provider call and stops at the next boundary;
  an in-flight call is allowed to finish.
- Closing the telemetry terminal aborts the request; the generator's `finally`
  block closes the run section with `status=cancelled`.
- Only one active run may write a given log file. A second run is refused
  on-stream with a message naming the active run. The guard is an in-process
  lock; the app runs one uvicorn worker.
- A failed run still leaves an honest log section: the error is recorded in a
  `[!failure]` callout and the end marker says `failed`.

## 6. The log

### 6.1 Filename

```
log(<scenario-file-stem>-<schema-file-stem>).md
```

Slugged to lowercase ASCII words separated by `-`. For the supplied vault:

```
EXPERIMENTS/Logs/log(theater-deliberation-circle).md
```

Derived from **file stems**, not titles, so two scenarios with the same title in
different folders never collide and renaming an author-visible title does not
move the log. If the file exists, a new run appends; nothing is overwritten.

### 6.2 Structure

One frontmatter header per file; one H2 section per run. Every line of model
text is blockquote-prefixed so `>`, blank lines and markdown inside an opinion
cannot escape its callout.

~~~markdown
---
type: experiment-log
title: "log(theater-deliberation-circle)"
scenario: "[[Theater Deliberation]]"
schema: "[[circle.canvas]]"
created: 2026-11-11
---

# Deliberation log · Theater Deliberation × circle

## Run · 2026-11-11T14:22:33Z · ab12cd34ef56

- **Scenario:** [[Theater Deliberation]] (`EXPERIMENTS/Senarios/Theater Deliberation.md`)
- **Schema:** [[circle.canvas]] (`EXPERIMENTS/Schemas/circle.canvas`)
- **Arrangement:** scenario sha256 `…`, schema sha256 `…`
- **Cast:** [[squeezed_worker_voter|The Squeezed Worker]] → [[newton_agent|Sir Isaac Newton]] → …
- **Statements:** ≤ 600 chars · closed loop

### Phase A · private considerations

#### 01 · [[squeezed_worker_voter|The Squeezed Worker]]

> [!quote]- Private consideration
> The room wants a decision it can feel in the body...

`consideration · model=deepseek-chat · 1832 ms · 241 chars · tokens 812/57`

### Phase B · the pass chain

#### Turn 01 · [[squeezed_worker_voter|The Squeezed Worker]] → [[newton_agent|Sir Isaac Newton]]

> [!abstract] Public statement
> ...

`statement · model=deepseek-chat · 2140 ms · 512 chars · tokens 955/173 · attempt 1`

#### Turn 02 · ...

### Metrics

| # | Phase | Agent | Target | Chars | ms | Prompt tokens | Completion tokens | Attempts |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | consideration | squeezed_worker_voter | — | 241 | 1832 | 812 | 57 | 1 |
| 2 | statement | squeezed_worker_voter | newton_agent | 512 | 2140 | 955 | 173 | 1 |

<!-- run:end ab12cd34ef56 · complete -->
~~~

The end marker is the parse anchor for status and elapsed data. A run section
without one is reported as `interrupted` — the honest state after a crash.

### 6.3 Index note

`EXPERIMENTS/Logs/Index.md` is append-only:

```markdown
---
type: experiment-log-index
---
# Experiment logs

| Started | Scenario | Schema | Run | Status | Log |
| --- | --- | --- | --- | --- | --- |
| 2026-11-11T14:22:33Z | [[Theater Deliberation]] | [[circle.canvas]] | ab12cd34ef56 | complete | [[log(theater-deliberation-circle)]] |
```

Created with its header only if absent; existing content is never rewritten.
The table is instant overview data for Obsidian (and Dataview can replace it
later without any server change).

### 6.4 Retrieval

Four layers, all Markdown-native:

1. **Deterministic filename** — the log for a scenario+schema pair is always
   the same file.
2. **Frontmatter** — `type: experiment-log`, plus wikilinks to scenario and
   schema, so Obsidian search and backlinks find every log from either note.
3. **Headings and wikilinks** — run, phase, turn and persona headings make the
   log navigable and greppable; private thoughts are collapsible callouts.
4. **Index note + Studio browser** — `Index.md` gives a chronological table; the
   Studio's Logs tab lists summaries (`runs`, `last run`, `last status`) and
   shows the raw Markdown on click.

`parse_log` recovers, per run: id, start, status, cast, per-turn speaker,
target, chars, timing and tokens. `list_logs` sorts by last run, newest first.
This is the data future quality metrics will read — no separate metrics store.

## 7. UI

### 7.1 Entry point

A button in the spatial canvas header, exact label
**Initiate deliberation experiment**, id `#experiment-open`. The spatial header
is the right home: the mechanism is canvas-native, and the schema is a canvas
even though the currently displayed canvas may be unrelated.

### 7.2 Console

One modal console (`fixed inset-0 z-[95]`) with three tabs:

```
┌─ Initiate deliberation experiment ────────────────────────────── ✕ ─┐
│ [Setup] [Telemetry · live] [Past logs]                              │
│                                                                     │
│ Scenario   [ Theater Deliberation        ▾ ]   (EXPERIMENTS/Senarios)│
│ Schema     [ circle.canvas               ▾ ]   (declared by scenario)│
│ Statement limit [ 600 ] chars                                       │
│                                                                     │
│ Chain  (1) Squeezed Worker → (2) Newton → (3) Anti-System →         │
│        (4) Wittgenstein → (5) Heterodox Listener ↺                  │
│                                                                     │
│ ⚠ 5 turns · 10 provider calls · one lap · closes the circle         │
│                                                                     │
│                                      [ Cancel ] [ Initiate ──────▶ ] │
└─────────────────────────────────────────────────────────────────────┘
```

- **Setup:** scenario and schema selects from the vault; schema defaults to the
  scenario's declared schema and can be overridden (this is how arrangements are
  varied). Max chars defaults from the scenario or 600. A live preview call
  renders the chain with arrow chips, the closed-loop marker, call count and any
  validation errors. Initiate is disabled while the plan is invalid.
- **Telemetry:** opens on start. Header shows a live dot, phase/turn progress,
  elapsed time and the log path. The body is a monospace raw-Markdown stream of
  the `append` chunks, auto-scrolled until the user scrolls up. A Stop button
  cancels at the next call boundary. On `final`, the header turns complete
  (green), cancelled (amber) or failed (red). While live, the close button reads
  **Stop & close** and cancels before closing.
- **Past logs:** list from the retrieval endpoint, newest first, with scenario,
  schema, run count, last run and last status. Selecting one shows its raw
  Markdown and parsed run outline. A Refresh button re-reads the Logs folder.

The console remains mounted while open. Closing unmounts it, aborts the fetch
and sends a best-effort cancel; the run is request-scoped and does not continue
in the background.

### 7.3 Failure visibility

No silent path: invalid preview shows the server's message in the Setup tab;
a refused run yields the same message on the stream; a mid-run failure is
written into the log and rendered in the terminal. An empty provider reply fails
the run rather than logging an empty statement.

## 8. API surface

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/discourse/experiments/options` | scenarios + schemas for the pickers |
| GET | `/api/discourse/experiments/preview?scenario=&schema=&max_chars=` | validated plan, chain, warnings |
| POST | `/api/discourse/experiments/run` | NDJSON run stream |
| POST | `/api/discourse/experiments/{run_id}/cancel` | stop at the next boundary |
| GET | `/api/discourse/experiments/logs` | log summaries |
| GET | `/api/discourse/experiments/log?path=` | raw Markdown + parsed runs |

All take `user_id` and `project_id`, resolve
`resolve_project_dir(user, project) / "Verse" / "02.research_vault"`, and return
`{ok: false, error}` with HTTP 200 for vault/validation problems. All responses
are `no-store`; the log-read endpoint refuses absolute paths, `..` and symlinks
that escape `EXPERIMENTS/Logs`.

## 9. Code structure

Backend — a new package, deliberately independent of the scheme engine:

```
src/core/experiment/
  __init__.py
  types.py       dataclasses and constants
  vault.py       scenario/schema discovery, parsing, chain validation
  prompts.py     consideration and statement briefs
  logbook.py     append-only Markdown writer, index, parser, listing
  runner.py      two-phase run, provider calls, metrics, cancellation
src/routers/experiment.py
```

Frontend:

```
frontend/src/components/ExperimentConsole.tsx          shell + run orchestration
frontend/src/components/ExperimentLauncher.tsx        setup tab
frontend/src/components/ExperimentTelemetryTerminal.tsx
frontend/src/components/ExperimentLogBrowser.tsx
frontend/src/api.ts                                   types + stream reader
frontend/src/components/WorkflowStudio.tsx            button + mount
```

Reused unchanged: `ObsidianCanvasParser`, `load_agents`, `resolve_chat_client`,
`resolve_chat_model`, the `api.ts` incremental NDJSON reader pattern, and the
Studio's log/console plumbing.

## 10. Non-goals

- Automatic quality scoring, ranking or agent selection. The mechanism records
  measurements; evaluation comes later.
- Multi-lap, branching or observer-agent runs.
- Editing scenarios, schemas or personas from this console (Obsidian and the
  existing prompt editor already own that).
- Background continuation after the terminal closes.
- Any change to the scheme-table deliberation engine or its artifacts.
- A database, queue or daemon for experiment state.

## 11. Anti-goals

- A parallel run database beside the Markdown logs.
- Giving an agent the full transcript — that would invalidate the experiment.
- A canned reply or empty statement written as if it were the agent's.
- Hiding or overwriting an interrupted run; every run leaves an honest section.
- Losing the exact text streamed to the terminal: terminal text and file bytes
  must be identical.

## 12. Review focus

These are the input classes most likely to bite a real user, each pinned to a
test in the plan:

1. A scenario with a cycle but a cast that omits the closing agent — the plan
   must name the missing agent, not hang or silently drop a turn.
2. Two canvas nodes resolving to the same `agent_id` — refused with both paths
   named.
3. An empty or whitespace-only provider reply — run fails, log says failed, no
   empty statement.
4. A log whose last run has no end marker (app crashed) — listing still works
   and that run reads `interrupted`.
5. Closing the terminal mid-run — a cancelled marker is written and the run is
   removed from the live registry.
6. Greek text and model output containing `>` or blank lines — every line stays
   inside its callout and `parse_log` still recovers the run.
7. Two scenarios with the same title in different folders — distinct log files
   because names come from file stems.

## 13. Open calls made by this design (check these)

- **One lap per run.** The supplied `circle.canvas` closes back to turn 1, but a
  run stops after each agent has spoken once. Repeated laps are a later
  arrangement knob.
- **Sequential phases and calls.** Deterministic telemetry and simple
  cancellation. Wall-clock is acceptable for a watched experiment; parallel
  private considerations are a possible later optimisation.
- **One log per scenario+schema**, append-only across runs. This is what makes
  arrangement changes comparable; the per-run header snapshots the arrangement.
- **Topic section extraction.** `## Experiment topic` (or `## Topic`) bounds the
  prompt; everything else in the note is author notes. A note with no such
  heading sends its whole body.
- **Request-scoped runs.** Closing the console stops the run. No background
  worker, no orphaned generation.
- **Statement shortening.** One retry, then a word-boundary truncation, both
  recorded. This prevents unbounded statements without failing a whole run over
  a few characters.
- **Default statement limit 600**, matching the supplied scenario's run notes.

## Addendum (2026-11-11): Overview canvas and text relays

Two requirements arrived after the design review.

### A. Overview canvas

Every run — and a Setup-tab button — writes a derived Obsidian canvas:

- Path: `EXPERIMENTS/Overviews/overview(<scenario-stem>-<schema-stem>).canvas`,
  deterministic from file stems, exactly like the log filename.
- Contents:
  - one file node per cast agent at the schema canvas's position (uniform
    360×240), linking its persona note by vault-relative path (no
    `02.research_vault/` prefix, so Obsidian resolves it);
  - one group around the cast, labelled `Experiment · <title>`;
  - a topic text node above the group carrying the title, the first 600
    characters of the topic and the turn order as text;
  - one edge per pass, labelled `<i> → <j>`; the closing edge is
    `<n> → 1`. Edges are direct agent→agent, never through relay nodes.
- It is derived and refreshed on each write; unlike logs it is overwritten, so
  it always reflects the current scenario and schema. It is never an input.
- The runner writes it after validation and before the first provider call;
  the `start` event carries `overview_path`.
- `POST /api/discourse/experiments/overview` writes it on demand.
- The Setup tab exposes **Create overview canvas** and shows the returned path;
  the Studio's canvas picker can then open it like any authored canvas.

This supersedes the "writes only `EXPERIMENTS/Logs`" constraint: the Studio may
write `EXPERIMENTS/Logs` and `EXPERIMENTS/Overviews`, nowhere else.

### B. Text relay nodes in schema canvases

`circle.canvas` routes its closing edge through a text node (`5 → 1` enters a
text node that links back to the first agent). The planner treats a non-agent
**text** node as a transparent relay:

- follow outgoing edges through any chain of text nodes until an agent node is
  reached;
- an edge that enters a text node with zero or more than one outgoing edge is a
  schema error naming that node;
- file nodes are never relays: an edge ending on a non-agent file node stays a
  non-agent pair, and a cast agent left without a pass edge is refused by the
  existing validation;
- direct agent→agent edges behave as before.
