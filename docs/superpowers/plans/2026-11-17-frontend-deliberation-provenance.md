# Frontend Deliberation Provenance & Inline Canvas Chat — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Expose the merged deliberation memory ablation and run provenance in the Workflow Studio, and add inline multi-cell persona chat plus zoom/pan to the Obsidian spatial canvas.

**Architecture:** A new `DeliberationMonitor` panel in Screen 4 owns a real `startDeliberation` NDJSON stream and reads frozen provenance from `run.json` through the existing sandbox read API. `CanvasSpatialView` gains additive inline chat cells anchored to agent cards and a zoom/pan layer. Verification is a real headless-Chrome harness driving the built app against a real FastAPI backend and the repo's loopback provider stub.

**Tech Stack:** React 19, TypeScript 7 (`tsc --noEmit`), Vite 8 (multi-page build), FastAPI, Qdrant embedded store, Python 3.10 + `websockets` CDP harness, headless Chrome.

**Spec:** `docs/superpowers/specs/2026-11-17-frontend-deliberation-provenance-design.md`

## Global Constraints

- **Boundary:** product files under `frontend/src/` only. Build/verification support may live in `frontend/vite.config.ts`, `frontend/proof/` and `frontend/scripts/`. Never edit `src/core/deliberation/`, `src/core/agent/`, `src/core/experiment/`, `src/core/apopsis_bridge/`, `src/routers/`, `app.py` or `scripts/prove_memory_ui.py`.
- **No new npm dependency.** Use the installed React, Vite and lucide-react only.
- **Node 22 required:** `export PATH="$HOME/.nvm/versions/node/v22.23.2/bin:$PATH"` before any `npm` command. The ambient Node is 18.
- **No commits.** The branch already carries concurrent uncommitted work from other tracks; do not `git add` or `git commit`.
- `memory_enabled` defaults to `true` and is sent on **both** preview and run bodies.
- Increment 2 fields (`evidence_ids`, `rejected_evidence_ids`) are optional; absent arrays render no chip row.
- Retrieval traces join on `(turn_index, agent_id)`; never on turn alone.
- A missing `run.json` during the first flush is `pending`, not an error.
- The real backend is authoritative: no assertion may pass on a hand-crafted string mock.

## Review Focus

- A `run.json` read that lands before the engine's first flush → the monitor must stay quiet and retry, not show an error or an empty provenance badge.
- A run refused before a run folder exists (bad scheme) `final ok:false` → the panel shows the server's reason and never a fake turn list or digest.
- Two inline cells → isolated transcripts and distinct DOM ids; a shared persona card must not fork its conversation.
- Zoom while dragging / zoom at the clamps → card geometry and drag deltas stay consistent; the view never scrolls to a negative offset.
- An old turn envelope without `evidence_ids`/`rejected_evidence_ids` → no chip row; a new one → both chip classes, ids verbatim.

---

### Task 1: Turn card, evidence chips and the browser-harness skeleton

**Files:**
- Modify: `frontend/src/api.ts` (the `DeliberationTurn` interface, around line 593)
- Create: `frontend/src/components/DeliberationTurnCard.tsx`
- Create: `frontend/src/turnFixture.tsx`
- Create: `frontend/proof/turn-fixture.html`
- Create: `frontend/scripts/verify_deliberation_provenance.py`
- Modify: `frontend/vite.config.ts` (build input)

**Interfaces:**
- Produces:
  - `export interface DeliberationMemoryRetrieval { turn: number; role: string; agent_id: string; query: string; reason: string; retrieved_chunk_ids: string[] }`
  - `DeliberationTurn.evidence_ids?: string[]` and `.rejected_evidence_ids?: string[]`
  - `export interface DeliberationTurnCardProps { record: DeliberationTurnRecord; retrievals?: DeliberationMemoryRetrieval[]; observerRetrievals?: DeliberationMemoryRetrieval[] }`
  - `export default function DeliberationTurnCard(props: DeliberationTurnCardProps)`
- Consumes nothing from later tasks.

- [ ] **Step 1: Write the failing harness check**

Create `frontend/scripts/verify_deliberation_provenance.py`. It imports the CDP helpers from the existing proof script instead of duplicating them:

```python
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
from prove_memory_ui import (  # noqa: E402
    CDP, free_port, page_ws_url, port_free, tcp_reachable, wait_ready,
)
```

Add `start_app(root, base_url, log_path, port)` with exactly this env over the current environment:

```python
{
  "TALOS_PROJECT_ROOT": str(root),
  "PYTHONPATH": str(REPO),
  "LLM_PROVIDER": "deepseek",
  "DEEPSEEK_KEY": "loopback-key",
  "LLM_BASE_URL": base_url,
  "LLM_MODEL": "test-model",
  "TALOS_RAG_ENABLED": "true",
  "TALOS_RAG_MIN_SCORE": "0.0",
  "TALOS_RAG_MIN_TOKEN_CAPITAL": "0",
}
```

Launch `[sys.executable, "-m", "uvicorn", "app:app", "--host", "127.0.0.1", "--port", str(port), "--log-level", "warning"]` with `cwd=REPO`.

Add `run_fixture(cdp, base, checks)`:

```python
await cdp.call("Page.navigate", {"url": f"{base}/proof/turn-fixture.html"})
await cdp.wait_for("document.querySelector('#turn-fixture-new') !== null")
verified = await cdp.evaluate(
    "document.querySelector('[data-evidence-id=\"evidence-7\"]')?.innerText ?? ''")
assert "evidence-7" in verified
assert await cdp.evaluate(
    "document.querySelector('[data-rejected-evidence-id=\"evidence-9\"]') !== null")
assert await cdp.evaluate(
    "document.querySelector('[data-retrieval-chunk=\"Habermas-001\"]') !== null")
assert await cdp.evaluate(
    "document.querySelector('#turn-fixture-old [data-evidence-row]') === null")
checks.append("evidence and retrieval chips render; an old envelope stays empty")
```

`main()` starts one app on a free port with a bare temp root (the fixture page calls no API), waits for `/api/health`, launches Chrome with `shutil.which("google-chrome") or "chromium"` and flags `--headless=new --no-sandbox --disable-gpu --disable-dev-shm-usage --window-size=1280,1400`, connects with `page_ws_url`, runs `asyncio.run(...)` over `run_fixture`, prints `{"ok": true, "checks": [...]}` or `{"ok": false, "error": ...}`, and exits non-zero on failure. Terminate Chrome and uvicorn in `finally`.

- [ ] **Step 2: Run the harness to verify it fails**

```bash
export PATH="$HOME/.nvm/versions/node/v22.23.2/bin:$PATH"
cd frontend && npm run build
cd .. && venv/bin/python frontend/scripts/verify_deliberation_provenance.py
```

Expected: non-zero, Chrome waiting for `#turn-fixture-new` (the page is not built yet).

- [ ] **Step 3: Add the api fields and the turn card**

In `api.ts`, extend `DeliberationTurn` and add `DeliberationMemoryRetrieval`.

`DeliberationTurnCard` renders, in order:

- `<article id={`deliberation-turn-${record.turn.index}`} data-agent-id={record.turn.agent_id} data-move={record.turn.move}>`
- header: `Turn {index}` · `{label}` · `{move}` → `{target_concept}`
- `<p className="whitespace-pre-wrap …">{record.turn.reply}</p>`
- `responds_to` chips when non-empty
- `record.timing?.turn_total_ms` as `{n} ms` when it is a number
- a chip row wrapped in `data-evidence-row` **only when** `evidence_ids?.length || rejected_evidence_ids?.length`:
  - `evidence_ids` → `<span data-evidence-id={id} className="…emerald…">{id}</span>`
  - `rejected_evidence_ids` → `<span data-rejected-evidence-id={id} className="…rose line-through…">{id}</span>`
- retrieval chips from `retrievals` (active) in `data-retrieval-row`:
  - `<span data-retrieval-chunk={chunkId}>{chunkId}</span>` for every id
  - a `<details>` with the query and reason
- `observerRetrievals` in a collapsed `<details data-observer-retrievals>` listing each observer's agent id and chunk ids.

- [ ] **Step 4: Add the fixture page and build input**

`frontend/src/turnFixture.tsx` mounts two cards inside `#turn-fixture`:

```tsx
const NEW_TURN: DeliberationTurnRecord = {
  turn: {
    index: 1, id: 'turn_001', speaker: 'Habermas', agent_id: 'Habermas',
    label: 'Jürgen Habermas', move: 'Initial Stance',
    target_concept: 'Legitimacy', ontology_hint: 'ibis:Position',
    reply: 'Legitimacy requires communicative power.',
    responds_to: ['topic'], relation: 'ibis:respondsTo',
    char_count: 45, max_chars: 100, truncated: false,
    evidence_ids: ['evidence-7'], rejected_evidence_ids: ['evidence-9'],
  },
  timing: { turn_total_ms: 12.5 },
};
const OLD_TURN: DeliberationTurnRecord = {
  turn: { ...NEW_TURN.turn, index: 2, id: 'turn_002', label: 'Ludwig Wittgenstein',
    reply: 'An older envelope carries no evidence ids.' },
};
```

Render `#turn-fixture-new` with `NEW_TURN` and
`retrievals={[{turn: 1, role: 'active', agent_id: 'Habermas', query: 'Legitimacy',
reason: 'retrieved', retrieved_chunk_ids: ['Habermas-001']}]}`, and
`#turn-fixture-old` with `OLD_TURN` and no retrievals. Remove the copied
`evidence_ids`/`rejected_evidence_ids` from the old record's nested object (spread
copies them), i.e. destructure them out before setting `index`.

`frontend/proof/turn-fixture.html` provides only `<div id="proof-root"></div>`
and a module script pointing at `/src/turnFixture.tsx`. The component renders
both fixture cards inside a `<div id="turn-fixture">` it owns.

In `vite.config.ts`, add `fixture: path.resolve(__dirname, 'proof', 'turn-fixture.html')` to `rollupOptions.input`.

- [ ] **Step 5: Build and rerun the harness**

```bash
export PATH="$HOME/.nvm/versions/node/v22.23.2/bin:$PATH"
cd frontend && npm run build
cd .. && venv/bin/python frontend/scripts/verify_deliberation_provenance.py
```

Expected: exit `0`, output contains `"evidence and retrieval chips render; an old envelope stays empty"`.

Do not commit.

---

### Task 2: Deliberation launcher, memory toggle and streaming monitor

**Files:**
- Create: `frontend/src/components/DeliberationMonitor.tsx`
- Create: `frontend/src/workflowProof.tsx`
- Create: `frontend/proof/workflow-proof.html`
- Modify: `frontend/src/components/WorkflowStudio.tsx` (imports and the header action row, around line 755; panel mount around line 900)
- Modify: `frontend/vite.config.ts` (build input)
- Modify: `frontend/scripts/verify_deliberation_provenance.py`

**Interfaces:**
- Consumes: `DeliberationTurnCard` (Task 1); `api.previewDeliberation`, `api.startDeliberation`, `api.cancelDeliberation`.
- Produces:
  - `export interface DeliberationMonitorProps { user: string; project: string; onRunStarted?: (canvasPath: string, runId: string) => void; onLog?: (message: string, level?: 'info' | 'warn') => void }`
  - `export default function DeliberationMonitor(props: DeliberationMonitorProps)`
  - DOM: `#workflow-deliberation-toggle`, `#deliberation-monitor`, `#deliberation-topic`, `#deliberation-scheme`, `#deliberation-max-chars`, `#deliberation-observer-roster`, `#deliberation-on-disconnect`, `#deliberation-token-accounting`, `#deliberation-memory-enabled`, `#deliberation-preview`, `#deliberation-preview-memory`, `#deliberation-preview-error`, `#deliberation-start`, `#deliberation-stop`, `#deliberation-status`, `#deliberation-turn-<n>`, and `data-run-dir`/`data-run-id` on `#deliberation-monitor`.

- [ ] **Step 1: Extend the harness with the vault fixture and run flow**

Add `seed_project(root)`:

- Vault: `data/users/proof/projects/proof/Verse/02.research_vault`
- `04_Workflows/parliamentary_deliberation/deliberation_scheme1.md` with exactly two rows: `**001** | **Habermas** | Initial Stance | Legitimacy | \`ibis:Position\`` and `**002** | **Wittgenstein** | Lateral Reframe | Language Games | \`ibis:reframes\``.
- `Habermas.md` and `Wittgenstein.md` in the same directory, frontmatter `type: agent-workflow-node`, `agent_id: Habermas` / `Wittgenstein`, `title`, `model: test-model`, `seed: 42`, `top_p: 0.8`, `max_tokens: 120` (Habermas only), and a body starting `You are Jürgen Habermas.` / `You are Ludwig Wittgenstein.`
- `04_Workflows/parliamentary_deliberation/party_debate.canvas` with one group
  node `grp-debate` (label `Party Debate`, 0,0,900,600), file nodes `n-habermas`
  (40,80,300,200 → `04_Workflows/parliamentary_deliberation/Habermas.md`) and
  `n-wittgenstein` (420,80,300,200 → the other note), a text node `n-note`
  (40,380,680,140), and one edge `e-1` from `n-habermas` to `n-wittgenstein`
  with `fromSide: right`, `toSide: left`, `label: respondsTo`. Add a second
  text node `n-spacer` at y=1200 so zoomed content overflows the scrollport.
- Seed each persona's real embedded archive in the harness process after setting
  `os.environ["TALOS_PROJECT_ROOT"]`, `os.environ["TALOS_RAG_ENABLED"] = "true"`
  and `from src.config import config as dh_config; dh_config.project_root = root`:

```python
from src.core.rag.schemas import MemoryChunk
from src.core.rag.vector_store import agent_store_path, get_store
get_store(agent_store_path("proof", "Habermas")).replace_agent(
    "Habermas", [MemoryChunk(
        chunk_id="Habermas-001", agent_id="Habermas", topic="Legitimacy",
        stance="support", text="Legitimacy requires communicative power.",
        metadata={"sitting_date": "2024-01-01"})])
get_store(agent_store_path("proof", "Wittgenstein")).replace_agent(
    "Wittgenstein", [MemoryChunk(
        chunk_id="Wittgenstein-001", agent_id="Wittgenstein",
        topic="Language Games", stance="reframe",
        text="Meaning is use in a language game.",
        metadata={"sitting_date": "2024-01-01"})])
```

Add a CDP helper `fill(selector, value)` that focuses the element and uses the native value setter for `HTMLInputElement`/`HTMLTextAreaElement`, then dispatches `new Event('input', {bubbles: true})`. Also add `ensure_visible(cdp, selector)`, which evaluates `document.querySelector(selector)?.scrollIntoView({block: 'center'})` before any click on a control that may be below the fold.

Add `run_deliberation_flow(cdp, base, state, checks)`:

```python
await cdp.call("Page.navigate", {"url": f"{base}/proof/workflow-proof.html?user=proof&project=proof"})
await cdp.wait_for("document.querySelector('#workflow-deliberation-toggle') !== null", timeout=60)
await cdp.click("#workflow-deliberation-toggle")
await cdp.wait_for("document.querySelector('#deliberation-monitor') !== null")
assert await cdp.evaluate("document.querySelector('#deliberation-memory-enabled').checked")
assert await cdp.evaluate("document.querySelector('#deliberation-start').disabled")
await fill(cdp, "#deliberation-topic", "Legitimacy?")
await cdp.wait_for("document.querySelector('#deliberation-preview-memory')?.innerText === 'Memory on'")
await cdp.wait_for("document.querySelector('#deliberation-start').disabled === false")
await cdp.click("#deliberation-memory-enabled")
await cdp.wait_for("document.querySelector('#deliberation-preview-memory')?.innerText === 'Memory off'")
await cdp.click("#deliberation-start")
await cdp.wait_for("document.querySelector('#deliberation-status')?.innerText === 'completed'", timeout=90)
run_dir = await cdp.evaluate("document.querySelector('#deliberation-monitor').dataset.runDir")
manifest = http_json(base, f"/api/files/read?user_id=proof&project_id=proof&rel_path=Verse/02.research_vault/{run_dir}/run.json")
payload = json.loads(manifest["content"])
assert payload["memory"]["enabled"] is False
assert payload["memory"]["retrievals"], "a disabled run still records per-turn traces"
assert all(row["reason"] == "disabled" and row["retrieved_chunk_ids"] == []
           for row in payload["memory"]["retrievals"])
checks.append("memory-off run completes and run.json records disabled traces")
```

Then check the memory-on run: click the checkbox again, wait `Memory on`, click
Start, wait for a **new** `data-run-id`, wait `completed`, HTTP-read its
`run.json`, assert `memory.enabled is True`, assert at least one row has
`reason == "retrieved"` and `row["retrieved_chunk_ids"] == ["Habermas-001"]`
(or `["Wittgenstein-001"]` for the second turn), and assert the second digest
differs from the first.

Negatives:

- Clear the topic (`fill(..., "")`), assert `#deliberation-start` disabled.
- Fill the scheme with `04_Workflows/parliamentary_deliberation/missing.md`; wait for `#deliberation-preview-error` to be non-empty and contain `scheme` (case-insensitive).
- Restore the topic (`Legitimacy?`) and the scheme. Set `state.active_delay =
  1.5`; start; wait for
  `#deliberation-monitor` `data-run-id` to be non-empty (the `start` envelope
  already resolved the run id) and `#deliberation-status` to be `running`; click
  `#deliberation-stop`; wait `stopped`; read `run.json` and assert
  `status == "stopped"`. Reset `state.active_delay = 0.0`. Clicking Stop before
  `data-run-id` exists is a no-op by design, so the harness must not race it.

`http_json` is a helper using `urllib.request`.

- [ ] **Step 2: Run the harness to verify it fails**

Expected: Chrome times out waiting for `#workflow-deliberation-toggle` (not implemented).

- [ ] **Step 3: Implement the monitor form, preview and stream**

`DeliberationMonitor` state: `topic`, `scheme` (default `04_Workflows/parliamentary_deliberation/deliberation_scheme1.md`), `maxChars` (100), `observerRoster` (`scheme`), `onDisconnect` (`stop`), `tokenAccounting` (`strict`), `memoryEnabled` (true), `preview`, `previewError`, `isPreviewing`, `start`, `turns`, `final`, `status` (`idle | running | completed | stopped | failed | rejected`).

Preview: a 400 ms debounce `useEffect` calls `api.previewDeliberation(user, project, {topic, scheme, max_chars, observer_roster, on_disconnect, token_accounting, memory_enabled})`. Render:

- `#deliberation-preview-memory` → `Memory on` or `Memory off` from `preview.memory_enabled`; until the first preview, render `Memory —`.
- `#deliberation-preview` → `{turns.length} turns · {agents.length} agents · {provider_calls} provider calls`, the participant/observer labels, skipped rows, and `warnings`.
- `#deliberation-preview-error` → `preview.error` when `ok` is false.

Start (disabled when `!topic.trim()` or `status === 'running'`): resolve a fresh request body, set `status = 'running'`, clear `turns`/`final`, then `api.startDeliberation(...)`:

- `onStart`: store `start`, set `status = 'running'`; on the root expose `data-run-id` and `data-run-dir`; call `onRunStarted?.(start.canvas_path, start.run_id)`.
- `onTurn`: append `record` (ignore a duplicate index).
- `onFinal`: set `final` and `status` to `final.status` (`completed | stopped | failed`); if `!final.ok` and no `start`, `status = 'rejected'` and show `final.error`.
- The promise rejection sets `failed` unless a `final` already arrived.

Stop: when `status === 'running'` and `start`, call `api.cancelDeliberation(start.run_id)`.

Render the turn list with `<DeliberationTurnCard record={record} />` (Task 1; provenance props arrive in Task 3).

All controls carry `data-deliberation-field` and the exact ids from the Interfaces block.

- [ ] **Step 4: Mount the panel in WorkflowStudio and add the proof page**

`WorkflowStudio`: add `deliberationOpen` and `deliberationMounted` state. Add a button in the header action row:

```tsx
<button id="workflow-deliberation-toggle" type="button"
  aria-pressed={deliberationOpen}
  onClick={() => { setDeliberationMounted(true); setDeliberationOpen(open => !open); }}>
  <FlaskConical className="w-3.5 h-3.5" />
  <span>Deliberation</span>
</button>
```

After the stat-card grid and before the stage fragment, mount once:

```tsx
{deliberationMounted && (
  <div id="deliberation-panel" hidden={!deliberationOpen}>
    <DeliberationMonitor user={user} project={project} onLog={onLog} />
  </div>
)}
```

Pass `onRunStarted={(canvasPath, runId) => onLog?.(`Deliberation run ${runId} started; canvas ${canvasPath}`)}`. Mounting once and hiding keeps a live run alive when the panel is collapsed. A blank `user`/`project` leaves the monitor's Start disabled. No canvas drill-down or auto-switch is in scope.

`workflowProof.tsx` renders `<WorkflowStudio user={params.user} project={params.project} onLog={() => {}} />` inside a full-height wrapper and imports `./index.css`. Add `workflow: path.resolve(__dirname, 'proof', 'workflow-proof.html')` to the Vite input, and the HTML page mounts `/src/workflowProof.tsx`.

- [ ] **Step 5: Build and rerun the harness**

Expected: exit `0` with the memory-off, memory-on, refusal and stop checks all listed.

Do not commit.

---

### Task 3: Provenance panel and the pending-safe manifest reader

**Files:**
- Modify: `frontend/src/api.ts` (manifest types and reader, after `DeliberationPreview`)
- Modify: `frontend/src/components/DeliberationMonitor.tsx` (manifest state, provenance panel, retrieval join)
- Modify: `frontend/src/workflowProof.tsx` (expose the reader for the harness)
- Modify: `frontend/scripts/verify_deliberation_provenance.py`

**Interfaces:**
- Produces:
  - `export interface DeliberationMemoryManifest { enabled: boolean; snapshot_digest: string; retrievals: DeliberationMemoryRetrieval[] }`
  - `export interface DeliberationManifest { run_id: string; status?: string; memory?: DeliberationMemoryManifest; roster?: { agents?: DeliberationRosterAgent[] }; options?: { memory_enabled?: boolean }; [key: string]: unknown }`
  - `export type DeliberationManifestRead = { state: 'ok'; manifest: DeliberationManifest } | { state: 'pending' } | { state: 'error'; error: string }`
  - `export async function readDeliberationManifest(userId: string, projectId: string, runDir: string): Promise<DeliberationManifestRead>`
  - DOM: `#deliberation-provenance`, `#deliberation-memory-state`, `#deliberation-digest` with `data-digest`, `#deliberation-roster-<slug>`.
- Consumes: `DeliberationMemoryRetrieval`, `DeliberationTurnCard` from Task 1; the monitor from Task 2.

- [ ] **Step 1: Extend the harness with provenance checks**

Add `run_provenance(cdp, base, root, run_dir, payload, checks)` and call it from
`run_deliberation_flow` immediately after the memory-on run, passing that run's
`run_dir`, its parsed `payload` and the temp project `root`:

```python
assert await cdp.evaluate("document.querySelector('#deliberation-memory-state')?.innerText") == "Memory on"
digest = await cdp.evaluate("document.querySelector('#deliberation-digest')?.dataset.digest")
ui_truncated = await cdp.evaluate("document.querySelector('#deliberation-digest')?.innerText")
assert len(ui_truncated) == 16 and digest.startswith(ui_truncated)
assert digest == payload["memory"]["snapshot_digest"]
assert await cdp.evaluate(
    "/^[0-9a-f]{64}$/.test(document.querySelector('#deliberation-roster-Habermas')?.dataset.promptSha256 ?? '')")
assert await cdp.evaluate(
    "document.querySelector('#deliberation-roster-Habermas')?.innerText.includes('seed 42')")
assert await cdp.evaluate(
    "document.querySelector('#deliberation-roster-Habermas')?.innerText.includes('not set') === false")
assert await cdp.evaluate(
    "document.querySelector('#deliberation-roster-Wittgenstein')?.innerText.includes('seed not set')")
assert await cdp.evaluate(
    "document.querySelector('#deliberation-turn-1 [data-retrieval-chunk=\"Habermas-001\"]') !== null")
assert await cdp.evaluate(
    "document.querySelector('#deliberation-turn-2 [data-retrieval-chunk=\"Wittgenstein-001\"]') !== null")
checks.append("provenance shows digest, per-agent hashes/params and per-turn chunk ids")
```

Reader states (browser, real HTTP). Add a harness helper
`evaluate_async(cdp, expression)` that calls `Runtime.evaluate` with
`{"returnByValue": True, "awaitPromise": True}` — the reader returns a Promise,
so plain `evaluate` would serialize `{}`:

```python
missing = await evaluate_async(
    cdp,
    "window.__talosReadManifest('proof', 'proof', '04_Workflows/parliamentary_deliberation/runs/does-not-exist')")
assert missing["state"] == "pending"
broken_dir = (root / "data/users/proof/projects/proof/Verse/02.research_vault"
              / "04_Workflows/parliamentary_deliberation/runs/broken")
broken_dir.mkdir(parents=True)
(broken_dir / "run.json").write_text("{not json", encoding="utf-8")
bad = await evaluate_async(
    cdp,
    "window.__talosReadManifest('proof', 'proof', '04_Workflows/parliamentary_deliberation/runs/broken')")
assert bad["state"] == "error"
ok = await evaluate_async(
    cdp,
    f"window.__talosReadManifest('proof', 'proof', {json.dumps(real_run_dir)})")
assert ok["state"] == "ok" and ok["manifest"]["memory"]["snapshot_digest"] == digest
checks.append("manifest reader distinguishes pending, malformed and valid files")
```

For the memory-off run, assert `#deliberation-memory-state` is `Memory off`, `#deliberation-provenance` contains `no store opened`, and no `[data-retrieval-chunk]` exists. Assert `#deliberation-provenance-error` is absent throughout the successful runs.

- [ ] **Step 2: Run to verify it fails**

Expected: timeout waiting for `#deliberation-provenance`.

- [ ] **Step 3: Implement the reader**

```ts
export async function readDeliberationManifest(
  userId: string, projectId: string, runDir: string
): Promise<DeliberationManifestRead> {
  let response: ReadFileResponse;
  try {
    response = await api.readFile(
      userId, projectId,
      `Verse/02.research_vault/${runDir.replace(/^\/+/, '')}/run.json`);
  } catch (error) {
    return { state: 'error',
             error: error instanceof Error ? error.message : String(error) };
  }
  if (!response.ok || typeof response.content !== 'string') {
    const message = response.error ?? 'run.json could not be read';
    return /no such file in the sandbox/i.test(message)
      ? { state: 'pending' }
      : { state: 'error', error: message };
  }
  try {
    const parsed: unknown = JSON.parse(response.content);
    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
      return { state: 'error', error: 'run.json is not a JSON object' };
    }
    return { state: 'ok', manifest: parsed as DeliberationManifest };
  } catch {
    return { state: 'error', error: 'run.json is not valid JSON' };
  }
}
```

- [ ] **Step 4: Implement the provenance panel and the per-turn join**

Monitor state: `manifest: DeliberationManifest | null`, `manifestError: string | null`, `manifestPending: boolean`, and a `manifestQueueRef = useRef<Promise<void>>(Promise.resolve())`.

`requestManifest(runDir)` appends serialized work:

```ts
manifestQueueRef.current = manifestQueueRef.current.then(async () => {
  const result = await readDeliberationManifest(user, project, runDir);
  if (result.state === 'ok') { setManifest(result.manifest); setManifestError(null); setManifestPending(false); }
  else if (result.state === 'pending') { setManifestPending(true); }  // keep last good
  else { setManifestPending(false); setManifestError(result.error); } // keep last good
});
```

Call it from `onStart`, `onTurn` (after appending) and `onFinal`.

Build the join once per render:

```ts
const { activeByTurn, observersByTurn } = useMemo(() => {
  const active = new Map<string, DeliberationMemoryRetrieval[]>();
  const observers = new Map<number, DeliberationMemoryRetrieval[]>();
  for (const item of manifest?.memory?.retrievals ?? []) {
    if (item.role === 'observer') {
      observers.set(item.turn, [...(observers.get(item.turn) ?? []), item]);
    } else {
      const key = `${item.turn}:${item.agent_id}`;
      active.set(key, [...(active.get(key) ?? []), item]);
    }
  }
  return { activeByTurn: active, observersByTurn: observers };
}, [manifest]);
```

For each `record`, pass
`retrievals={activeByTurn.get(`${record.turn.index}:${record.turn.agent_id}`) ?? []}`
and `observerRetrievals={observersByTurn.get(record.turn.index) ?? []}`.
Treat any non-`observer` role as active so an older server still joins.

Rendering:

- `#deliberation-memory-state` → `Memory on` / `Memory off` from `start.options.memory_enabled` (fall back to `manifest.memory.enabled`).
- `#deliberation-digest` → `<code data-digest={full}>{full.slice(0, 16)}</code>` with `title={full}`; when `manifestPending` render `provenance pending…` in `#deliberation-provenance`, never an error.
- Roster rows: `#deliberation-roster-${domSafe(agent_id)}` with `data-prompt-sha256={full}`; text `prompt {sha.slice(0,12)} · seed {seed ?? 'not set'} · top_p {topP ?? 'not set'} · max_tokens {maxTokens ?? 'not set'}`. When the roster row is absent from `run.json`, fall back to `start.roster.agents`.
- Memory-off: `No store opened — every turn recorded a disabled trace.`
- `manifestError` → `#deliberation-provenance-error` with the message (non-blocking).

- [ ] **Step 5: Expose the reader on the proof page**

In `workflowProof.tsx`:

```tsx
import { readDeliberationManifest } from './api';
declare global { interface Window { __talosReadManifest?: typeof readDeliberationManifest } }
window.__talosReadManifest = readDeliberationManifest;
```

- [ ] **Step 6: Build and rerun the harness**

Expected: exit `0`; the provenance, per-turn chunk and reader-state checks are listed.

Do not commit.

---

### Task 4: Inline chat cells, zoom and pan

**Files:**
- Modify: `frontend/src/components/CanvasSpatialView.tsx`
- Modify: `frontend/src/components/WorkflowStudio.tsx`
- Modify: `frontend/scripts/verify_deliberation_provenance.py`

**Interfaces:**
- Produces on `CanvasSpatialView`:
  - `expandedChatIds?: string[]`
  - `renderChatCell?: (node: ObsidianCanvasNode) => ReactNode`
  - `onCloseChat?: (node: ObsidianCanvasNode) => void`
- DOM: `#spatial-inline-cell-<slug>`, `#spatial-inline-minimize-<slug>`, `#spatial-zoom-in`, `#spatial-zoom-out`, `#spatial-zoom-reset`, `#spatial-zoom-label`.
- Consumes: `CanvasAgentChatOverlay` with `domPrefix={`spatial-inline-chat-${domSafe(agentId)}`}`.

- [ ] **Step 1: Extend the harness with spatial checks**

Add `run_spatial(cdp, state, checks)`:

```python
# The open deliberation panel pushed the stage down; collapse it first.
if await cdp.evaluate("document.querySelector('#deliberation-panel')?.hidden === false"):
    await cdp.click("#workflow-deliberation-toggle")
    await cdp.wait_for("document.querySelector('#deliberation-panel')?.hidden === true")
# Inline chat must come from the real provider; return plain text, not the
# deliberation JSON, and make each reply name the question it answered.
state.active_reply = lambda prompt, n: f"Reply to {prompt.strip()}"
await ensure_visible(cdp, "#workflow-view-spatial")
await cdp.click("#workflow-view-spatial")
await cdp.wait_for("document.querySelector('#spatial-interrogate-Habermas') !== null", timeout=60)
assert await cdp.evaluate("document.querySelector('[data-node-type=\"group\"]')?.innerText.includes('Party Debate')")
assert await cdp.evaluate("document.querySelectorAll('[data-spatial-edge]').length >= 1")
assert await cdp.evaluate("document.querySelector('[data-spatial-edge]')?.innerText.includes('respondsTo')")
# Open the right-hand cell first: its panel cannot cover the left-hand card's
# action button. The reverse order would overlap it.
await ensure_visible(cdp, "#spatial-interrogate-Wittgenstein")
await cdp.click("#spatial-interrogate-Wittgenstein")
await ensure_visible(cdp, "#spatial-interrogate-Habermas")
await cdp.click("#spatial-interrogate-Habermas")
await cdp.wait_for("document.querySelectorAll('[data-inline-chat-cell]').length === 2")
assert await cdp.evaluate("document.querySelectorAll('#workflow-spatial-view [data-node-type]').length >= 3")
await fill(cdp, "#spatial-inline-chat-Habermas-input", "question-alpha")
await cdp.wait_for("!document.querySelector('#spatial-inline-chat-Habermas-send').disabled")
await cdp.click("#spatial-inline-chat-Habermas-send")
await cdp.wait_for("document.querySelector('#spatial-inline-chat-Habermas')?.innerText.includes('Reply to question-alpha')", timeout=60)
await fill(cdp, "#spatial-inline-chat-Wittgenstein-input", "question-beta")
await cdp.wait_for("!document.querySelector('#spatial-inline-chat-Wittgenstein-send').disabled")
await cdp.click("#spatial-inline-chat-Wittgenstein-send")
await cdp.wait_for("document.querySelector('#spatial-inline-chat-Wittgenstein')?.innerText.includes('Reply to question-beta')", timeout=60)
assert await cdp.evaluate("!document.querySelector('#spatial-inline-chat-Habermas')?.innerText.includes('question-beta')")
assert await cdp.evaluate("!document.querySelector('#spatial-inline-chat-Wittgenstein')?.innerText.includes('question-alpha')")
checks.append("two inline cells keep isolated transcripts while the canvas stays visible")
await cdp.click("#spatial-inline-minimize-Habermas")
await cdp.wait_for("document.querySelectorAll('[data-inline-chat-cell]').length === 1")
assert await cdp.evaluate("document.querySelector('[data-inline-chat-cell]')?.dataset.agentId === 'Wittgenstein'")
checks.append("minimizing one cell leaves the other mounted")
await ensure_visible(cdp, "#spatial-zoom-in")
width = await cdp.evaluate("document.querySelector('#spatial-node-n-habermas')?.getBoundingClientRect().width")
await cdp.click("#spatial-zoom-in")
await cdp.wait_for("document.querySelector('#spatial-zoom-label')?.innerText === '125%'")
grown = await cdp.evaluate("document.querySelector('#spatial-node-n-habermas')?.getBoundingClientRect().width")
assert grown > width
await cdp.click("#spatial-zoom-reset")
await cdp.wait_for("document.querySelector('#spatial-zoom-label')?.innerText === '100%'")
checks.append("zoom controls change and reset the fit scale")
# Pan: zoom twice, then middle-button drag over the canvas. Middle-button pan
# works anywhere, so the assertion does not depend on finding an empty patch.
await cdp.click("#spatial-zoom-in")
await cdp.click("#spatial-zoom-in")
box = await cdp.evaluate(
    "(() => { const r = document.querySelector('#workflow-spatial-view').getBoundingClientRect();"
    "return {x: r.left + 80, y: r.top + 120}; })()")
before = await cdp.evaluate("document.querySelector('#workflow-spatial-view').scrollTop")
await cdp.call("Input.dispatchMouseEvent", {"type": "mouseMoved", "x": box["x"], "y": box["y"], "button": "middle", "buttons": 4})
await cdp.call("Input.dispatchMouseEvent", {"type": "mousePressed", "x": box["x"], "y": box["y"], "button": "middle", "buttons": 4, "clickCount": 1})
await cdp.call("Input.dispatchMouseEvent", {"type": "mouseMoved", "x": box["x"], "y": box["y"] - 180, "button": "middle", "buttons": 4})
await cdp.call("Input.dispatchMouseEvent", {"type": "mouseReleased", "x": box["x"], "y": box["y"] - 180, "button": "middle", "buttons": 0, "clickCount": 1})
after = await cdp.evaluate("document.querySelector('#workflow-spatial-view').scrollTop")
assert after > before
checks.append("middle-button drag pans the spatial viewport")
```

Use real `Input.dispatchMouseEvent` presses/moves for the drag (the CDP helper's `mouse_move` plus `call`), not synthetic JS events.

- [ ] **Step 2: Run to verify it fails**

Expected: timeout waiting for `#spatial-interrogate-Habermas` after switching to spatial (or an assertion that no inline cell exists).

- [ ] **Step 3: Implement zoom and pan**

- Add `zoom` state and `zoomBy(delta)` clamped to `[0.5, 3]` in `0.25` steps; pass `zoom` into `nodeRects(nodes, width, height, positions, zoom)` and set `scale = Math.max(MIN_SCALE, fitScale) * zoom` (compute the existing fit scale first, then multiply).
- Ctrl/⌘ + wheel: `event.preventDefault(); zoomBy(event.deltaY < 0 ? 0.25 : -0.25)`.
- A sticky control bar after the cards: `#spatial-zoom-out`, `#spatial-zoom-reset` (sets `zoom` to 1), `#spatial-zoom-in`, `#spatial-zoom-label` → `` `${Math.round(zoom * 100)}%` ``.
- Pan: a viewport-level pointerdown starts a `panRef` session when either `event.button === 1` (middle button, anywhere) or `!selectionMode` with the target outside `[data-node-id]` and outside a control. Record `scrollLeft/scrollTop` and client x/y; on pointermove set `scrollLeft = startScrollLeft - dx` and `scrollTop = startScrollTop - dy`; suppress the clearing click after a real drag. `startDrag` already returns for `button !== 0`, so the middle-button event bubbles to the viewport. Empty-space left clicks still clear selection.

- [ ] **Step 4: Implement inline cells**

- `NodeCard`: keep `#spatial-interrogate-<slug>`; its label/`aria-pressed`/`data-inline-chat-state` follow `expandedChatIds.includes(agentId)`: `Interrogate` / `Minimize`.
- After the card layer in the content div, render each expanded agent node:

```tsx
<section
  key={node.id}
  id={`spatial-inline-cell-${domSafe(agentId)}`}
  data-inline-chat-cell="true"
  data-agent-id={agentId}
  className="absolute flex flex-col rounded-xl border border-fuchsia-500/50 bg-slate-900 shadow-2xl shadow-fuchsia-950/40"
  style={{ left: rect.left, top: rect.top,
           width: Math.max(rect.width, 420), height: Math.max(rect.height, 420),
           zIndex: 40 }}
>
  <header …>
    <span>{node.label || node.id}</span>
    <span>{node.model}</span>
    <span>{node.pipeline}</span>
    <button id={`spatial-inline-minimize-${domSafe(agentId)}`} onClick={() => onCloseChat?.(node)}>Minimize</button>
  </header>
  <div className="min-h-0 flex-1 p-2">{renderChatCell?.(node)}</div>
</section>
```

Grow the content bounds to contain expanded cells: in the geometry memo, compute
`expandedWidth/Height` from the rects of expanded agent nodes and use
`Math.max(contentWidth, left + width + VIEW_PADDING)`.

**One cell per persona.** Two cards may share an `agent_id`. Render the cell
only for the first matching card in `nodes` order:

```ts
const hostNode = nodes.find(candidate => (
  candidate.is_agent && agentIdOf(candidate) === agentId &&
  expandedChatIds.includes(agentId)));
```

Only `hostNode` gets a `#spatial-inline-cell-<slug>`; every card for that
persona still toggles the same state through `onInterrogate`. This prevents
duplicate DOM ids and a second composer on one transcript.

- [ ] **Step 5: Wire the cells in WorkflowStudio**

- `expandedCells: string[]` state. `toggleInlineCell(node)` adds/removes `canvasAgentFromNode(node)?.id`; a new agent initializes `chats[agentId]` to `[]`.
- Pass `expandedChatIds={expandedCells}`, `onInterrogate={toggleInlineCell}`, `onCloseChat` (removes), and:

```tsx
renderChatCell={node => {
  const agent = canvasAgentFromNode(node);
  if (!agent) return null;
  return (
    <CanvasAgentChatOverlay
      embedded
      user={user}
      project={project}
      agent={agent}
      messages={chats[agent.id] ?? []}
      onMessages={updater => setChats(previous => ({
        ...previous, [agent.id]: updater(previous[agent.id] ?? []) }))}
      domPrefix={`spatial-inline-chat-${domSafe(agent.id)}`}
      visible={expandedCells.includes(agent.id)}
      onLog={onLog}
    />
  );
}}
```

Never pass `broadcast` to inline cells: the studio-wide broadcast stays a
tab-workspace feature gated by `openWorkspaces`. The existing ternary mounts
either the workspace block or the canvas, so selecting a tab unmounts the
canvas and its cells (aborting a live reply); the transcript survives in the
shared `chats[agentId]` map. On canvas reload, filter `expandedCells` to ids
still present. Plain card clicks and tab selection keep using
`openAgentWorkspace`.

- [ ] **Step 6: Build and rerun the harness**

Expected: exit `0` with all spatial checks listed.

Do not commit.

---

### Task 5: Production verification and review evidence

**Files:**
- Verify only; no product edits unless a check fails.

- [ ] **Step 1: Typecheck and production build under Node 22**

```bash
export PATH="$HOME/.nvm/versions/node/v22.23.2/bin:$PATH"
node -v   # v22.23.2
cd frontend && npm run lint && npm run build
```

Expected: both exit `0`; `dist/proof/turn-fixture.html`, `dist/proof/workflow-proof.html` and `dist/index.html` exist.

- [ ] **Step 2: Run the full real harness**

```bash
cd /mnt/myssd/ISL-CTU/DH_agentic_workflows
venv/bin/python frontend/scripts/verify_deliberation_provenance.py
```

Expected: exit `0`; JSON `ok: true`; every check from Tasks 1–4 present.

- [ ] **Step 3: Inspect the evidence**

- Confirm the harness screenshots exist under `artifacts/deliberation-provenance-proof/` and visibly show: the memory toggle off with "Memory off" preview, the provenance digest, two inline cells, and the zoomed canvas.
- Confirm the difference between the two memory runs in their `run.json` files (enabled true/false, retrievals non-empty/empty, different digests).
- Evaluate id uniqueness scoped to the new surfaces —
  `#workflow-spatial-view [id], #deliberation-monitor [id], [data-inline-chat-cell] [id]`
  — before and after opening two cells; a duplicate id fails. The pre-existing
  app shell is out of scope for this check.

- [ ] **Step 4: Report**

State the exact commands, their exit statuses, the harness JSON check list, and screenshots. If any check failed, report the failing check and the page text; do not claim completion. Do not commit.
