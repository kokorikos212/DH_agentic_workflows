# Frontend Deliberation Provenance, Memory Ablation & Inline Canvas Chat — Design

**Date:** 2026-11-17
**Branch:** main (Increment 1 merged in `8d0e963` / `564008e`)
**Directive:** Frontend Synchronization — Deliberation Provenance, Memory Ablation
Toggle & Obsidian Spatial Canvas (Step 2)
**Boundary:** product edits stay in `frontend/src/`; `frontend/vite.config.ts`,
`frontend/proof/` and `frontend/scripts/` carry only frontend build/verification
support. No file under `src/core/deliberation/`, `src/core/agent/`,
`src/core/experiment/`, `src/core/apopsis_bridge/` or `src/routers/` is touched.

## Intent

Increment 1 (merged) grounds deliberate turns in each persona's private archive
behind `memory_enabled`, freezes provenance into `run.json`, and exposes the flag
through the deliberation API. Its own design lists "no frontend control" as a
non-goal, and the SDD ledger records the cost: *researchers cannot toggle the
flag from the UI*. This step closes that gap and completes the spatial-canvas
Step 2 that the same studio work started.

The researcher must be able to:

1. Launch a memory-on or memory-off deliberation from the studio and see which
   one they are launching before any provider call.
2. Inspect the frozen provenance of the run — prompt hashes, generation
   parameters, the retrieval snapshot digest, and the per-turn retrieved chunk
   ids — so an ablation is auditable rather than asserted.
3. Interrogate several personas side by side on the spatial canvas without
   losing the canvas or one persona's transcript.

## What exists today (recon)

- `frontend/src/api.ts` already carries the deliberation stream client
  (`startDeliberation`, `previewDeliberation`, `cancelDeliberation`,
  `listDeliberationRuns`) and Increment 1 types (`memory_enabled?: boolean`,
  `DeliberationStart.options.memory_enabled`, roster `prompt_sha256`/`seed`/
  `top_p`/`max_tokens`). **Zero components call start/preview/cancel.**
- `DeliberationMonitor.tsx` was specified in
  `docs/superpowers/plans/2026-10-28-multi-agent-deliberation.md` but was never
  committed and is absent from `dist/`. No deliberation launch or run/turn
  inspector exists anywhere in `frontend/src`.
- The Experiment console (`ExperimentConsole`/`ExperimentLauncher`) is a
  different API: `/api/discourse/experiment/*` rejects unknown request fields
  (`_REQUEST_FIELDS`), so `memory_enabled` cannot be added there without a
  backend change outside this boundary. Its runner is not migrated to the
  memory builder (Increment 1 non-goal).
- The `turn` NDJSON event carries no memory trace. `run.json` carries
  `memory: {enabled, snapshot_digest, retrievals[]}` and roster provenance.
  `run.json` is readable through the existing, traversal-guarded
  `GET /api/files/read` with `rel_path = "Verse/02.research_vault/<run_dir>/run.json"`
  (start's `run_dir` is vault-relative).
- Screen 4 (`WorkflowStudio.tsx`) already has the RDF↔Obsidian Canvas segmented
  switcher, group containers, cards at authored coordinates, labelled SVG
  `fromSide`→`toSide` edges, marquee selection, fit scaling and vertical scroll.
  It has **no wheel/button zoom and no drag-to-pan**, and "Interrogate" opens the
  persona's tabbed `AgentWorkspace`, which covers the canvas. Multiple
  workspaces stay mounted but only one is visible at a time.
- `evidence_ids` / `rejected_evidence_ids` are not emitted by any backend yet
  (Increment 2, in flight). They must be optional and inert until present.

## Goals

- A `DeliberationMonitor` panel in Screen 4's header that runs real deliberation
  streams and owns the memory ablation control.
- Run provenance visible in the UI from `run.json`, including per-turn chunk ids
  and the snapshot digest.
- Evidence chips render for `evidence_ids` and `rejected_evidence_ids` when a
  turn carries them; absent fields render nothing.
- Inline mid-maximized chat cells on the spatial canvas, several open at once,
  each with an isolated transcript, while the canvas remains visible.
- Zoom and pan on the spatial canvas.
- TypeScript and production build green under Node 22.

## Non-goals

- No backend edits, no new endpoint, no change to `run.json`, the deliberation
  event schema, the experiment runner, or the persona-chat provider path.
- No replacement of the tabbed `AgentWorkspace`; inline cells are additive.
- No editing of `run.json` provenance values, no client-side recomputation of
  the digest (display only).
- No new npm dependency.
- No evidence extraction; Increment 2 owns `schema:isBasedOn` and the ids.
- No persistence of canvas drag positions to the `.canvas` file (existing
  session-only behavior is kept).

## Anti-goals

- A toggle that is not actually sent on the run request.
- A provenance badge sourced from the start event alone and silently omitting
  the digest/retrievals, or a fabricated digest computed in the browser.
- Inline cells that share one transcript store keyed by node id (two cards for
  one persona must not fork the conversation).
- Claiming the evidence chips are integrated when no backend emits them.

## Approaches considered

**A. Extend the existing studio (chosen).** New `DeliberationMonitor` panel in
`WorkflowStudio`; provenance read through `api.readFile`; inline cells added
beside the tab model; zoom/pan added to `CanvasSpatialView`.
Reuses the live client, keeps every edit in the frontend, and preserves the
committed workspace architecture. Trade-off: the monitor is a second chat-like
surface in Screen 4, though it is a run monitor and not a persona chat.

**B. Extend the Experiment console (rejected).** Add the toggle and provenance
to `ExperimentLauncher`. The experiment API's strict request fields reject
`memory_enabled`, its runner has no roster/`run.json` or retrieval snapshot, and
the flag lives on a different endpoint. It would require backend edits outside
the boundary and would still not exercise the deliberation engine. Rejected.

**C. Replace tabs with inline cells (rejected).** Matches the directive's
wording most literally but deletes the prompt editor and private-log dashboards
that only exist in `AgentWorkspace`, and creates two competing chat surfaces.
Rejected as a regression of the deliberate commit `b072239`.

**Provenance source.** Only `run.json` (via `api.readFile`) carries the digest
and retrievals. Deriving from events is impossible without a backend change;
client recomputation would fabricate provenance. One viable path; chosen.

**Spatial navigation.** Keep fit-and-scroll as the base and add a zoom
multiplier plus background drag-pan and explicit controls. Replacing the
geometry with a transform matrix would destabilise the existing drag/marquee
math for no user-visible gain.

## Design

### 1. `DeliberationMonitor` (new)

`frontend/src/components/DeliberationMonitor.tsx`.

Mounted by `WorkflowStudio` as a collapsible full-width panel above the
canvas/inspector row (matching the repo's own design §12.1). A header button
`#workflow-deliberation-toggle` mounts it on first open; collapsing hides it
with CSS rather than unmounting, so a live run is not aborted by collapsing.

Props:

```ts
export interface DeliberationMonitorProps {
  user: string;
  project: string;
  onRunStarted?: (canvasPath: string, runId: string) => void;
  onLog?: (message: string, level?: 'info' | 'warn') => void;
}
```

Form (all controlled):

| Field | DOM id | Default |
|---|---|---|
| Topic | `#deliberation-topic` | empty |
| Scheme | `#deliberation-scheme` | `04_Workflows/parliamentary_deliberation/deliberation_scheme1.md` |
| Max chars | `#deliberation-max-chars` | `100` (range 20–2000) |
| Observer roster | `#deliberation-observer-roster` | `scheme` |
| On disconnect | `#deliberation-on-disconnect` | `stop` |
| Token accounting | `#deliberation-token-accounting` | `strict` |
| **Ground in Personal Belief Archive (RAG)** | `#deliberation-memory-enabled` | checked (`true`) |

The memory control is a real checkbox bound to `memoryEnabled`, sent as
`memory_enabled` on both preview and run. A label beside it states the current
preview's resolved value (`#deliberation-preview-memory`: "Memory on"/"Memory
off") so the ablation is visible before Start. The run-level chip is a separate
element, `#deliberation-memory-state`, so no element id is duplicated.

Preview: debounced 400 ms after any form change and on mount, calling
`api.previewDeliberation`. Shows `#deliberation-preview` with roster chips
(speakers vs observers), planned turn count, `provider_calls`, skipped rows and
warnings. A refused preview renders its error and leaves Start enabled only
when a topic exists.

Start: disabled while running or when the topic is blank. Calls
`api.startDeliberation` with all options. `onStart` stores the resolved roster
and options and calls `onRunStarted`. `onTurn` appends the record. `onFinal`
stores the terminal envelope. Stop (`#deliberation-stop`) calls
`api.cancelDeliberation(start.run_id)`. An aborted fetch or a `final ok:false`
settles the panel; no optimistic terminal status is ever shown.

Every form control carries `data-deliberation-field` for the browser harness.

#### Provenance

After `start` and after each `turn`, the monitor calls
`readDeliberationManifest(user, project, run_dir)`. Reads are serialized behind
one in-flight promise so a later turn never overwrites an earlier manifest.

A read can race the engine's first flush: the run folder exists but `run.json`
is not on disk yet when the `start` envelope arrives. That transient miss is
**pending**, not an error — the reader returns a typed `pending` result for a
missing file and the monitor retries on the next turn/final without showing a
warning. Once one read has succeeded, any later failure keeps the last good
manifest and shows a non-blocking warning; a run that ends with no successful
read shows "provenance unavailable" rather than an empty badge. The reader
distinguishes the sandbox's "No such file" refusal from malformed JSON, so a
broken manifest is still surfaced.

`#deliberation-provenance` renders:

- `#deliberation-memory-state` — enabled/disabled from
  `start.options.memory_enabled`, cross-checked against `manifest.memory.enabled`.
- `#deliberation-digest` — `manifest.memory.snapshot_digest` truncated to 16
  characters with the full value in `title`; the whole value also sits in a
  copyable `<code>`.
- One row per roster agent (`#deliberation-roster-<slug>`): model, truncated
  `prompt_sha256` (12 chars, full value in `title`), and
  `seed`/`top_p`/`max_tokens` with an explicit "not set" for `null`.
- Retrieval join: the monitor builds a `Map` keyed by
  `(turn_index, agent_id)` from `manifest.memory.retrievals` — a speaker and an
  observer are never the same agent for one turn, so the pair is unique. Each
  turn card receives exactly its own rows, preserving per-turn chunk ids across
  multi-turn runs. The active speaker's `retrieved_chunk_ids` render under the
  turn as `data-retrieval-chunk` chips; observer rows for the same turn are
  listed in a collapsed `<details>` (private observer traces stay out of the
  public line). A retrieval with no matching committed turn is not rendered.

When a run's `memory.enabled` is `false`, the retrieval area says "memory off —
no store opened" rather than "0 results", mirroring the engine's honest
`disabled` trace.

#### Turn cards

`frontend/src/components/DeliberationTurnCard.tsx`, exported for the proof
page. Props:

```ts
export interface DeliberationTurnCardProps {
  record: DeliberationTurnRecord;
  retrievals?: DeliberationMemoryRetrieval[];
  observerRetrievals?: DeliberationMemoryRetrieval[];
}
```

Renders `#deliberation-turn-<index>`: turn number, speaker label, move, target
concept, reply text (pre-wrapped), `responds_to` chips, `turn_total_ms` when
reported, and:

- `evidence_ids` → verified chips (`data-evidence-id="<id>"`, emerald).
- `rejected_evidence_ids` → rejected chips
  (`data-rejected-evidence-id="<id>"`, muted rose, line-through).
- absent/empty arrays → no chip row at all.

`evidence_ids` is typed optional on `DeliberationTurn`, so the component builds
and the chips stay inert until Increment 2 emits them.

#### API additions (`frontend/src/api.ts`)

```ts
export interface DeliberationTurn {
  // …existing fields…
  /** Structured evidence (Increment 2; older servers omit them). */
  evidence_ids?: string[];
  rejected_evidence_ids?: string[];
}

export interface DeliberationMemoryRetrieval {
  turn: number;
  role: string;            // "active" | "observer"
  agent_id: string;
  query: string;
  reason: string;
  retrieved_chunk_ids: string[];
}

export interface DeliberationMemoryManifest {
  enabled: boolean;
  snapshot_digest: string;
  retrievals: DeliberationMemoryRetrieval[];
}

export interface DeliberationManifest {
  run_id: string;
  status?: string;
  memory?: DeliberationMemoryManifest;
  roster?: { agents?: DeliberationRosterAgent[] };
  options?: { memory_enabled?: boolean };
  [key: string]: unknown;  // forward-compatible with Increment 2
}

export async function readDeliberationManifest(
  userId: string, projectId: string, runDir: string
): Promise<DeliberationManifest>;
```

`readDeliberationManifest` calls `api.readFile(userId, projectId,
`Verse/02.research_vault/${runDir}/run.json`)`, rejects on `ok:false` or
non-string content, and parses JSON. It validates only that the payload is an
object; every field the UI reads is optional and rendered defensively.

### 2. Inline chat cells and pan/zoom

#### `CanvasSpatialView.tsx`

New props:

```ts
expandedChatIds?: string[];                       // agent ids with an open cell
renderChatCell?: (node: ObsidianCanvasNode) => ReactNode;
onCloseChat?: (node: ObsidianCanvasNode) => void;
onInterrogate remains the toggle (open when closed, close when open).
```

- The card's action button reads "Interrogate" when closed and "Minimize" when
  open, with `aria-pressed` and `data-inline-chat-state`.
- Expanded cells render after the card layer inside the content layer, anchored
  at the card's computed rect: `left = rect.left`, `top = rect.top`,
  `width = max(rect.width, 420)`, `height = max(rect.height, 420)`, `zIndex` 40.
  Each is `#spatial-inline-cell-<slug>` with a header (label, model badge,
  pipeline tag, `#spatial-inline-minimize-<slug>`) and a body that mounts
  `renderChatCell(node)`. Content bounds grow to contain open cells so they are
  never clipped by the scroll container.
- Cells are siblings of the cards, not children of `NodeCard`, so card drag /
  marquee handlers do not intercept composer clicks. Panning the container
  scrolls cells with the canvas; zoom does not scale their internals (they are
  laid out in computed pixels), keeping text legible.
- **One cell per persona.** Two cards may declare the same `agent_id`. The
  first matching card in canvas order hosts the cell; every card for that
  persona toggles the same expanded state. A second cell and a duplicate
  `#spatial-inline-cell-<slug>` are never rendered, and the persona keeps one
  transcript.
- Cells exist only in the spatial view. The studio's existing ternary mounts
  either the workspace block or the canvas, never both, so selecting a tab
  unmounts the canvas and aborts that cell's live reply; the transcript
  survives in the shared `chats[agentId]` map when the canvas returns.

Pan/zoom:

- `zoom` state, clamped to `[0.5, 3]`, multiplying the fit `scale` inside
  `nodeRects`. Drag deltas already divide by `geometry.scale`, so dragging
  remains correct at any zoom.
- Ctrl/⌘ + wheel zooms; a plain wheel keeps native scrolling.
- Footer controls `#spatial-zoom-out`, `#spatial-zoom-reset` (fit), and
  `#spatial-zoom-in`, with the current percentage in `#spatial-zoom-label`.
- Pan adjusts the viewport's `scrollLeft`/`scrollTop`: a left-button drag on
  empty background (not on a card, not in selection mode) and a middle-button
  drag anywhere. A drag suppresses the clearing click. Marquee mode is
  unchanged.

#### `WorkflowStudio.tsx`

- `expandedCells: string[]` state, independent of `openWorkspaces`.
- `toggleInlineCell(node)` adds/removes the persona's agent id; it also ensures
  `chats[agentId]` exists. A plain card click still opens the full tabbed
  workspace; that action hides the canvas (and its cells) through the existing
  ternary, and the transcript survives in `chats[agentId]`.
- `renderChatCell` mounts `CanvasAgentChatOverlay embedded` with
  `domPrefix={`spatial-inline-chat-${domSafe(agentId)}`}` and the shared message
  list. Inline cells never receive `broadcast`: the studio-wide broadcast stays
  a tab-workspace feature, gated by `openWorkspaces`, so a hidden canvas cannot
  double-send.
- `onRunStarted` is a logging hook only: WorkflowStudio logs the run id and
  canvas path. No run-canvas drill-down or auto-switch is in scope; the run
  canvas appears in the picker after a vault reload.
- Canvas reloads filter `expandedCells` to agents still on the canvas, like
  `openWorkspaces`.
- `DeliberationMonitor` mounts above the stage; `#workflow-deliberation-toggle`
  lives in the header action row.

### 3. Types, lint and build

- Every Increment 2 field is optional and defensive; the monitor compiles against
  a server with or without it.
- `npm run lint` (`tsc --noEmit`) and `npm run build` run under Node 22
  (`~/.nvm/versions/node/v22.23.2`), both exit `0`.

### 4. Verification harness

Product code is verified against a real backend and a real browser, never mocks.

**Proof page.** `frontend/proof/workflow-proof.html` + `frontend/src/workflowProof.tsx`
mount the real `WorkflowStudio` with `user`/`project` query params (same pattern
as `memoryProof.tsx`). `frontend/vite.config.ts` adds it to the multi-page input.
`frontend/proof/turn-fixture.html` + `frontend/src/turnFixture.tsx` mount the real
`DeliberationTurnCard` with a recorded turn envelope carrying `evidence_ids` and
`rejected_evidence_ids`; this is a presentation fixture for a field no backend
emits yet, not evidence of backend integration.

**Harness.** `frontend/scripts/verify_deliberation_provenance.py` (adapts
`scripts/prove_memory_ui.py`):

1. Creates a temp `TALOS_PROJECT_ROOT` with a real vault: a 2-turn scheme
   Markdown table, `agent-workflow-node` persona notes, and a `party_debate.canvas`
   with file cards, a group and two labelled edges. It seeds each persona's real
   embedded Qdrant archive in-process with `get_store(...).replace_agent(...)`
   (`Habermas-001`, `Wittgenstein-001`), so a memory-on turn retrieves real ids
   without the ingest embedding pass.
2. Starts two real FastAPI apps against `tests/deliberation_stub.LoopbackServer`
   (one `TALOS_RAG_ENABLED=true`, one `false` if needed), via uvicorn on
   loopback.
3. Drives headless Chrome over CDP on `dist/proof/workflow-proof.html`.

Checks:

- Spatial view renders the group, cards and labelled edges at authored
  coordinates; zoom in/out changes the fit percentage and card geometry; a
  background drag scrolls the viewport.
- Clicking Interrogate on two different persona cards opens two inline cells at
  once; the canvas remains visible; each cell has its own DOM prefix and
  transcript. Type into each composer (real `/api/discourse/canvas-agent-chat`
  calls through the loopback) and assert each transcript contains its own
  reply and not the other persona's.
- Minimize closes only its own cell.
- The deliberation panel opens; the memory checkbox is checked by default and
  the preview says "Memory on".
- **Memory-off run:** uncheck the toggle, assert the preview says "Memory off",
  start, and assert from the rendered provenance that
  `run.json → memory.enabled` is false, the digest is present, and no retrieval
  chunks are shown. Assert the turn reply arrived (provider really ran).
- **Memory-on run:** check the toggle, start, and assert the provenance shows
  retrieval chunk ids under the turns and a digest that differs from the
  memory-off run. Assert the digest matches the `run.json` read independently by
  the harness.
- **Negative cases:** an unknown scheme path produces a refused preview with the
  server's error (no run folder); Start stays inert with a blank topic; Stop
  during a delayed active turn settles on `stopped` and the server records it.
- **Evidence fixture:** `turn-fixture.html` renders verified chips for
  `evidence_ids` and rejected chips for `rejected_evidence_ids`; an older
  envelope without either renders no chip row.

The harness prints one JSON object and exits non-zero on any failed check, and
writes screenshots under `artifacts/deliberation-provenance-proof/`.

## File map

| File | Change |
|---|---|
| `frontend/src/api.ts` | turn evidence fields, manifest types + reader |
| `frontend/src/components/DeliberationMonitor.tsx` | new |
| `frontend/src/components/DeliberationTurnCard.tsx` | new |
| `frontend/src/components/WorkflowStudio.tsx` | panel mount, inline cells, zoom wiring |
| `frontend/src/components/CanvasSpatialView.tsx` | inline cells, zoom, drag-pan |
| `frontend/src/workflowProof.tsx` + `frontend/proof/workflow-proof.html` | new proof page |
| `frontend/src/turnFixture.tsx` + `frontend/proof/turn-fixture.html` | evidence fixture |
| `frontend/vite.config.ts` | proof pages in build input |
| `frontend/scripts/verify_deliberation_provenance.py` | new E2E harness |

No backend file changes.

## Decisions made by the writer (correctable)

1. **Additive inline cells.** The tab model stays; Interrogate gains an inline
   route. The directive's multi-cell requirement is met without deleting the
   prompt/private-log dashboards.
2. **Provenance via `api.readFile`.** No new endpoint; `run.json` is the single
   source. A failed read degrades to the last good value plus a warning.
3. **Retrieval join by `(turn_index, agent_id)`.** `run.json` is the only place
   the ids exist; the pair is unique per run, so a multi-turn run keeps each
   turn's chunk ids distinct. Observer traces stay collapsed. A missing manifest
   during the run's first flush is pending, not an error (per the human
   partner's refinement).
4. **Evidence chips are presentation-complete and integration-pending.** The
   types are optional and the fixture proves rendering, but the harness does not
   claim backend evidence until Increment 2 lands.
5. **Zoom multiplies the fit scale; drill pan is background drag.** No transform
   matrix rewrite, no new dependency.
6. **Verification harness lives under `frontend/`.** Product edits stay in
   `frontend/src/`; the proof pages and Python harness are frontend-owned
   build/verification support, matching the existing `memoryProof` precedent.
7. **`turn-fixture.html` is dev-only verification output.** It ships in `dist/`
   like the existing memory proof page; it is not linked from the studio.

## Verification commands

```bash
export PATH="$HOME/.nvm/versions/node/v22.23.2/bin:$PATH"
cd frontend && npm run lint && npm run build
cd .. && venv/bin/python frontend/scripts/verify_deliberation_provenance.py
```

The harness exits non-zero on any unmet check and prints the page text and a
screenshot path on failure. A green build without a green harness is not
completion.
