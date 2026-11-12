# Cited Chat and Interrogation Telemetry (Frontend) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Show every memory search in the interrogation panel — inline citation chips with hoverable source text, a per-reply trace cell, and a session-level telemetry dock — using the traces the backend already streams.

**Architecture:** Extend the chat NDJSON contract with `memory_search` and the final `memory` list; render assistant and peer text through a stateless `CitedText`; attach `MemoryTraceCell` below each bubble; aggregate the transcript's traces in `MemoryTelemetryDock` when the chat is embedded in the agent workspace. Chunk text is rendered as React text only.

**Tech Stack:** React 19, TypeScript, Vite, Tailwind 4, Lucide icons; headless Chrome over CDP for proof.

**Spec:** `docs/superpowers/specs/2026-11-12-agent-memory-and-search-traces-design.md`

## Global Constraints

- Citation grammar is `[A-Za-z0-9][A-Za-z0-9._:-]{1,79}`; an id not in the turn's trace union stays literal text.
- Turn-wide validation: every assistant bubble of a turn resolves ids against the union of that turn's traces for that agent; a peer card uses only its own `memory`.
- Chunk text is untrusted: render as React text, never HTML, never `dangerouslySetInnerHTML`.
- The popover renders through a portal to `document.body` and is positioned from the button's `getBoundingClientRect`; it closes on mouse leave, blur, Escape, scroll and resize.
- Traces are client-side state, stored with the agent's transcript; they are never sent back as conversation history.
- The raw experiment terminal is unrelated to this plan and stays byte-for-byte.
- The per-reply cell and the session dock coexist: cell = what supports this sentence; dock = what this agent searched this session.
- `TALOS_RAG_ENABLED=false` renders `Memory · off`, never a search.
- Reuse the support agent's telemetry colours: sky/emerald for records, amber for limits/errors.
- No `localStorage`; the studio already keeps per-agent transcripts in React state.
- Build with `npm run build`; typecheck with `npm run lint`; Node 20+ is required to build (the default shell Node 18 cannot).
- Commit identity: `Panos Mavroudis <96020112+kokorikos212@users.noreply.github.com>`; no `Co-Authored-By` trailer.

## Review Focus

1. A fabricated citation `[made-up-01]` must stay literal and be counted as not found (Task 2, proved in Task 6).
2. A citation to another agent's record must not link, even when the id exists in the transcript (Task 5).
3. A citation split across streaming deltas (`[zoe-07` + `-04]`) must become a chip only after `]` arrives (Task 2/6).
4. Chunk text containing `<script>` or quotes must render inert and wrap inside the popover (Task 2/6).
5. A turn with `disabled`/`no-memory`/`error` must show the truthful header immediately and never stay on "searching…" after `final` (Tasks 3/5/6).

---

### Task 1: Chat API types and `memory_search` parsing

**Files:**
- Modify: `frontend/src/api.ts:409-491,960-1029`
- Test: none (no frontend unit runner); verified by `npm run lint` and Task 6's harness.

**Interfaces:**
- Consumes: backend `memory_search` envelope and `final.memory` from Plan 1 Task 9.
- Produces:
  - `MemoryChunkView { chunk_id, topic, stance, text, score, metadata }`
  - `MemorySearchTrace { via: 'automatic' | 'tool'; query; used; reason; memory_count: number | null; elapsed_ms; token_capital: number | null; error; chunks: MemoryChunkView[] }`
  - `CanvasChatMemorySearch { type: 'memory_search'; run_id: string; agent_id: string; trace: MemorySearchTrace }`
  - `CanvasChatMessage.memory?: MemorySearchTrace[]`, `CanvasChatPeer.memory?: MemorySearchTrace[]`
  - `CanvasChatFinal.rag?: MemorySearchTrace`, `.memory?: MemorySearchTrace[]`
  - `CanvasChatHandlers.onMemorySearch?: (event: CanvasChatMemorySearch) => void`
  - `streamCanvasChat` dispatches `memory_search` and includes it in the parsed union.

- [ ] **Step 1: Add the types and dispatch**

`MemoryChunkView.metadata` is `Record<string, unknown>`. `memory_count` is `number | null` because `None` means "not counted" and must survive the wire distinctly from zero.

- [ ] **Step 2: Typecheck**

Run: `npm run lint` in `frontend/` (use Node 20+ from the project's launcher environment if the default `node -v` is 18).
Expected: PASS.

- [ ] **Step 3: Commit**

```bash
git add frontend/src/api.ts
git commit -m "feat(chat-ui): type memory search traces"
```

---

### Task 2: `CitedText` and `SourcePopover`

**Files:**
- Create: `frontend/src/citations.ts`
- Create: `frontend/src/components/SourcePopover.tsx`
- Create: `frontend/src/components/CitedText.tsx`
- Test: Task 6 harness.

**Interfaces:**
- Consumes: `MemoryChunkView`.
- Produces:
  - `CITATION_RE` (global, same grammar), `parseCitations(text: string) -> Array<{ text: string; id?: string }>`
  - `citationReport(text: string, sources: Map<string, MemoryChunkView>) -> { found: number; missing: number }`
  - `CitedText({ text, sources, onCitationClick }: { text: string; sources: Map<string, MemoryChunkView>; onCitationClick?: (id: string) => void })`
  - `SourcePopover({ chunk, anchor }: { chunk: MemoryChunkView; anchor: DOMRect })`

- [ ] **Step 1: Write the failing harness assertions (authored now, run in Task 6)**

The harness script will assert:
- a chip exists only for an id in `sources`, with `data-citation-id`;
- a `[made-up-01]` citation exists as text and no chip;
- `citationReport` counts it under `missing`;
- a hover/focus opens `[data-source-popover]` containing the exact text;
- text `<script>alert(1)</script>` inside a chunk appears as characters and no `script` element is added.

- [ ] **Step 2: Implement the pure parser and the components**

`parseCitations` walks `CITATION_RE` with `exec`, emitting plain segments and `{id}` tokens. `CitedText` maps segments: a valid id renders `<button type="button" data-citation-id={id} aria-label={`Source ${id}: ${chunk.topic}`}>[{id}]</button>`; anything else is a string child. The parent keeps `whitespace-pre-wrap`.

`SourcePopover` renders `createPortal` into `document.body`, auto-positions above the anchor unless there is no room, clamps to an 8px gutter, and shows topic · score · chunk_id plus the full text in a `max-h-64 overflow-auto whitespace-pre-wrap break-words` block. It registers `keydown` (Escape), `scroll` (capture) and `resize` listeners while open, and removes them on close.

- [ ] **Step 3: Typecheck and build**

Run: `npm run lint && npm run build`
Expected: PASS, no TypeScript errors.

- [ ] **Step 4: Commit**

```bash
git add frontend/src/citations.ts frontend/src/components/CitedText.tsx \
  frontend/src/components/SourcePopover.tsx
git commit -m "feat(chat-ui): render citations as hoverable source chips"
```

---

### Task 3: `MemoryTraceCell` and its rows

**Files:**
- Create: `frontend/src/components/MemoryTraceCell.tsx`
- Test: Task 6 harness.

**Interfaces:**
- Consumes: `MemorySearchTrace`, `MemoryChunkView`.
- Produces:
  - `memoryTraceSummary(traces: MemorySearchTrace[], isStreaming?: boolean) -> string`
  - `MemoryTraceRows({ traces, onCitationClick? }: { traces: MemorySearchTrace[]; onCitationClick?: (id: string) => void })`
  - `MemoryTraceCell({ traces, isStreaming }: { traces: MemorySearchTrace[]; isStreaming?: boolean })` — a native `<details data-memory-cell>` with `<summary data-memory-summary>`.

- [ ] **Step 1: Pin the summary behaviour**

`memoryTraceSummary` implements spec §10.4 exactly:
- no traces and `isStreaming` → `Memory · searching…`
- any trace `reason === 'disabled'` (and no other searches) → `Memory · off`
- `low-token-capital` → `Memory · low token capital · no search`
- `no-memory` with `memory_count === 0` → `Memory · no archive connected`
- automatic trace with a non-empty `error` and no searches → `Memory · retrieval failed`
- otherwise: searches = traces whose reason is `retrieved`, `low-relevance`, `no-relevant-memory`, plus every `via === 'tool'`; records = sum of `chunks.length`; `Memory · {n} search(es) · {m} record(s)` when records > 0, or `Memory · {n} search(es) · 0 matched`.

- [ ] **Step 2: Implement the rows**

One row per trace with `data-trace-row`, a badge `auto`/`tool`, the full query (`title` attribute + wrapped text), the decision, `{memory_count ?? 'not counted'} records available`, elapsed ms, token capital; each chunk as `data-trace-chunk-id={chunk_id}` with score, topic and a nested disclosure containing full text. Add the explanatory lines: low-relevance below `min_score` (0.30), low-token-capital "no room this turn", error text in rose. A `disabled`/`no-query` trace gets one explanatory row, not a search row. Export `MemoryTraceRows` for the dock.

- [ ] **Step 3: Typecheck and build**

Run: `npm run lint && npm run build`
Expected: PASS.

- [ ] **Step 4: Commit**

```bash
git add frontend/src/components/MemoryTraceCell.tsx
git commit -m "feat(chat-ui): show the retrieval trace under a reply"
```

---

### Task 4: `MemoryTelemetryDock`

**Files:**
- Create: `frontend/src/components/MemoryTelemetryDock.tsx`
- Test: Task 6 harness.

**Interfaces:**
- Consumes: `MemoryTraceRows`, `MemorySearchTrace`.
- Produces: `MemoryTelemetryDock({ traces, isStreaming }: { traces: MemorySearchTrace[]; isStreaming?: boolean })`, a `<details data-memory-dock>` whose summary is `Memory telemetry · {n} searches · {m} records` using the same counting helper as Task 3.

- [ ] **Step 1: Implement the dock**

Render with the same collapsed `<details>` pattern as `AgentTelemetryLog` in `frontend/src/App.tsx:671`: `ChevronRight`/`Database` icons, uppercase mono summary, and `MemoryTraceRows` in a `bg-slate-950 border border-slate-800` panel. Empty traces render `Memory telemetry · no searches yet` and no rows. The component owns no state.

- [ ] **Step 2: Typecheck and build**

Run: `npm run lint && npm run build`
Expected: PASS.

- [ ] **Step 3: Commit**

```bash
git add frontend/src/components/MemoryTelemetryDock.tsx
git commit -m "feat(chat-ui): add a session memory telemetry dock"
```

---

### Task 5: Wire the chat overlay — bubbles, peer cards, sources and dock

**Files:**
- Create: `frontend/src/components/CitedChatBubble.tsx`
- Modify: `frontend/src/components/CanvasAgentChatOverlay.tsx:157-440,925-1013`
- Modify: `frontend/src/components/AgentWorkspace.tsx` only if the overlay needs a height constraint for the dock.
- Test: Task 6 harness.

**Interfaces:**
- Consumes: `CitedText`, `MemoryTraceCell`, `MemoryTelemetryDock`, `CanvasChatMemorySearch`.
- Produces:
  - `CitedChatBubble({ message, sources, isStreaming }: { message: CanvasChatMessage; sources: Map<string, MemoryChunkView>; isStreaming?: boolean })` — renders `CitedText`, the error line, and `MemoryTraceCell`; owns the "expand the cell and scroll the cited chunk" signal.
  - Overlay handler `onMemorySearch` appends the trace to the tail assistant bubble, creating an empty assistant bubble first when none exists.
  - Turn source map: after the last user message, union every non-peer assistant bubble's `memory[].chunks`; pass that map to every assistant bubble in the turn.
  - Peer cards render `CitedText` with a map built only from `peer.memory` and a `MemoryTraceCell` from the same list.
  - `MemoryTelemetryDock` renders under the transcript when `embedded`, with all traces from caller bubbles and peer cards, plus `isStreaming`.

- [ ] **Step 1: Implement the bubble component**

`CitedChatBubble` keeps `const [openSignal, setOpenSignal] = useState(0)`; `onCitationClick` finds the chunk row by `data-trace-chunk-id` after the cell opens (`open` attribute on the `<details>`), scrolling with `scrollIntoView({block:'nearest'})`. The bubble passes `key={openSignal}` to the cell or a `focusChunkId` prop so the cell opens; keeping the logic here avoids lifting state to the overlay.

- [ ] **Step 2: Wire the stream handlers**

In `send`, add `onMemorySearch: event => { onMessages(previous => { ...attach event.trace to tail assistant bubble; push empty assistant bubble if the tail is not an assistant ... }) }`. Do not include `memory` when building history. After `final`, if `final.memory?.length` and the tails are empty of memory (provider skipped envelopes), reconcile by attaching the list to the last assistant bubble; never duplicate a trace (match on `via` + `query` + `reason`).

- [ ] **Step 3: Replace the transcript renderers**

Replace the assistant bubble's `{message.content}` with `<CitedChatBubble … />` and the peer card's `<p>{peer.text}</p>` with the same cited text plus its cell. Keep the existing wrapper classes and DOM ids; the citation chips are inline. Add the dock after the transcript container, before the composer, inside the `embedded` branch only.

- [ ] **Step 4: Typecheck and build**

Run: `npm run lint && npm run build`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add frontend/src/components/CitedChatBubble.tsx \
  frontend/src/components/CanvasAgentChatOverlay.tsx frontend/src/components/AgentWorkspace.tsx
git commit -m "feat(chat-ui): cite sources and show telemetry in the interrogation panel"
```

---

### Task 6: Headless-Chrome proof against a real chat

**Files:**
- Create: `frontend/proof/memory-proof.html`
- Create: `frontend/src/memoryProof.tsx`
- Modify: `frontend/vite.config.ts` (multi-page input)
- Create: `scripts/prove_memory_ui.py`
- Test: the script itself; screenshots under `artifacts/memory-proof/`.

**Interfaces:**
- Consumes: the built app and the real backend on port 7860; loopback OpenAI server from `tests/deliberation_stub.py`; real Qdrant + MiniLM store seeded with two sources.
- Produces: `scripts/prove_memory_ui.py --root <temp root>` prints JSON `{ok, checks, screenshots}` and exits non-zero on a failed check.

- [ ] **Step 1: Write the proof page**

`memoryProof.tsx` mounts `CanvasAgentChatOverlay embedded` with `user`/`project`/`agent` from query parameters, a local `useState` transcript, and `domPrefix="proof-chat"`. It also exposes a small control bar with `#proof-send` that sends a fixed question via the overlay's send button after typing into `#proof-chat-input`. Add the second Vite input; `npm run build` emits `dist/proof/memory-proof.html`.

- [ ] **Step 2: Write the proof script (expect it to fail first)**

The script:
1. verifies port 7860 is free, creates a temp project root with a vault note for `zoe_proof`, ingests two stance files through `scripts/rag_ingest.py` (studio stopped during ingest), and seeds a loopback provider with a scripted reply that cites `[zoe-01]` and one fabricated `[made-up-01]`;
2. starts `app.py` with `TALOS_PROJECT_ROOT=<temp>` and the loopback base URL;
3. launches `/usr/bin/google-chrome --headless=new --remote-debugging-port=0` with a temp profile, connects over CDP with `websockets`, navigates to `/proof/memory-proof.html?user=proof&project=proof&agent=zoe_proof`, types the question and clicks send;
4. waits for `[data-trace-row]` and asserts: `memory_search` rendered, chip `[zoe-01]` exists, `[made-up-01]` exists only as text, the cell summary names the reason, hovering the chip opens `[data-source-popover]` with the record text, the fabricated-citation count row says `not found`, the dock exists with `Memory telemetry`;
5. writes screenshots (full page, popover open, dock expanded) under `artifacts/memory-proof/` and prints the JSON;
6. always stops Chrome and the app, and closes stores.

Run it before the components exist: `venv/bin/python scripts/prove_memory_ui.py` → FAIL with a missing selector. This is the red step.

- [ ] **Step 3: Make it pass**

Implement/fix whatever the harness exposes. Assertions must match the backend's actual trace; do not special-case the harness in product code. Re-run until `{"ok": true}`.

- [ ] **Step 4: Run the full proof and record output**

Run: `venv/bin/python scripts/prove_memory_ui.py`
Expected: `ok: true`, 10+ checks, three screenshots. Additionally verify with the real studio once on port 7860 (studio restarted) and attach one screenshot of the interrogation workspace.

- [ ] **Step 5: Commit**

```bash
git add frontend/proof/memory-proof.html frontend/src/memoryProof.tsx \
  frontend/vite.config.ts scripts/prove_memory_ui.py docs/AGENT_MEMORY.md
git commit -m "test(chat-ui): prove citations and telemetry in headless Chrome"
```

---

### Task 7: Typecheck the whole frontend and document the UI

**Files:**
- Modify: `docs/AGENT_MEMORY.md` (UI section: citation rules, cell summary, dock placement).
- Modify: `docs/RAG.md` (chat envelopes seen by the UI).

- [ ] **Step 1: Full typecheck and build**

Run: `npm run lint && npm run build`
Expected: PASS.

- [ ] **Step 2: Run the whole Python suite (the harness imports the backend)**

Run: `venv/bin/pytest`
Expected: PASS.

- [ ] **Step 3: Commit**

```bash
git add docs/AGENT_MEMORY.md docs/RAG.md
git commit -m "docs(memory): describe the cited chat and telemetry surface"
```

---

## Self-review notes

- Spec §10.1–10.5 → Tasks 1–5. §8.4 envelope → Task 1. §14.4 headless proof → Task 6.
- The frontend has no unit-test runner; the headless harness is the executable test and is authored before the components exist. Typecheck/build gates each task.
- Source-map construction is turn-wide and agent-scoped; peer cards never inherit the caller's map.
