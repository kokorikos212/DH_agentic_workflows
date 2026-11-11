# Canvas Agent Leaves + Global Broadcast — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the spatial chat dock with node-anchored, keep-mounted leaves and a tab strip, and add a global record/stop broadcast that delivers one spoken message to every open agent.

**Architecture:** `CanvasSpatialView` positions one 380px leaf per open agent inside its scrollable content box at 100% scale, anchored to the node's projected rect, and hides all but the active one. `WorkflowStudio` owns `openAgentChats`/`activeLeafId`, renders a floating tab strip, and fans a studio-level recording's transcript out to every mounted leaf.

**Tech Stack:** React 19, TypeScript, Vite 8, Tailwind v4, lucide-react. FastAPI serves the built `dist/`. Existing Whisper dictation endpoint; no backend change.

**Spec:** `docs/superpowers/specs/2026-10-28-canvas-agent-leaves-design.md`

**Out of scope:** spec phase 2 (hash deep link) and phase 3 (hover preview).

## Global Constraints

- There is **no frontend test runner**. `npm run lint` (tsc) and `npm run build` are pre-checks, never proof. Behavior is proved by driving the real app over CDP: `/tmp/qa-driver/run.mjs` (exists from round 1) run with `~/.nvm/versions/node/v22.23.2/bin/node`.
- Build with Node 22: `cd frontend && PATH="$HOME/.nvm/versions/node/v22.23.2/bin:$PATH" npm run build`. The repo-root `dist/` is what `venv/bin/python app.py` serves on 7860.
- Leaf width is exactly **380px** at **100% scale**. The tab strip is an **overlay**: it must never change the canvas viewport's measured height, or `nodeRects` re-fits and re-centers the cast.
- Every open agent's leaf stays **mounted**; inactive ones are `hidden`. Exactly one visible leaf.
- Never write UI state into `.canvas` files. No new backend endpoints.
- Do not mock the app, the network, or ASR. Fake microphone input is Chrome's `--use-file-for-fake-audio-capture` feeding the real `MediaRecorder` → Whisper path.
- Commit only the files named in each task. Identity is the repo's configured noreply address. **No `Co-Authored-By` trailer** (user rule).
- Superpowers docs in this worktree are untracked by convention; do not stage them.
- The worktree may be shared with other sessions: never rewrite history; re-read a file before editing if it changed.

## Review Focus

The inputs/paths most likely to bite a user, and the task that pins each:

1. **Tab switch mid-reply** — the reply must keep streaming, the draft must survive, and turns must not duplicate or interleave. → Task 1 E2E (pause + text-growth assertions).
2. **Viewport resize / fullscreen with a leaf open** — canvas scale must not change, and the leaf must stay anchored and visible. → Task 1 E2E.
3. **Canvas switch or reload with leaves open** — stale `activeLeafId`/open ids must be pruned; no orphan leaf, no crash. → Task 1 E2E.
4. **Broadcast edge cases** — no open leaves, silence/no speech, transcription failure, and a paused agent: disabled or logged, never a silent no-op; a paused leaf receives the broadcast only after its turn settles. → Task 2 E2E.
5. **Hidden leaves** — streamed deltas keep rendering while hidden, ids stay unique, and a broadcast reaches every open leaf exactly once. → Task 1 + Task 2 E2E.

---

## Test harness (setup shared by Tasks 1–3)

Run from the repo root. These commands create a throwaway user, a project with a copy of the six-agent cast, and a Chrome instance with a fake microphone.

```bash
APP=http://127.0.0.1:7860

# Backend (skip if already answering)
curl -sf "$APP/" >/dev/null || (venv/bin/python app.py >/tmp/qa-leaves-app.log 2>&1 & echo $! >/tmp/qa-leaves-app.pid)

# Throwaway account + project + vault copy
curl -s -X POST "$APP/api/auth" -H 'content-type: application/json' \
  -d '{"action":"register","username":"qa_leaves","password":"LeavesSmoke!2026"}'
curl -s -X POST "$APP/api/projects" -H 'content-type: application/json' \
  -d '{"user_id":"qa_leaves","action":"create","project_name":"assembly_deliberation"}'
mkdir -p data/users/qa_leaves/projects/assembly_deliberation/Verse
cp -r data/users/Panos/projects/assembly_deliberation/Verse/. \
      data/users/qa_leaves/projects/assembly_deliberation/Verse/

# Real speech for the fake mic, and real silence for the negative case
mkdir -p /tmp/qa-driver
ffmpeg -y -ss 30 -t 12 -i "downloads/Εκλογές 2023 ｜ Debate Πολιτικών Αρχηγών ｜ 10⧸05⧸2023 ｜ ΕΡΤ.mp3" \
  -ar 16000 -ac 1 -c:a pcm_s16le /tmp/qa-driver/speech.wav
ffmpeg -y -f lavfi -i anullsrc=r=16000:cl=mono -t 8 -c:a pcm_s16le /tmp/qa-driver/silence.wav

# Preflight the real ASR path before blaming the UI (expect ok True, chars > 0)
curl -s -X POST "$APP/api/discourse/canvas-agent-chat/transcribe" \
  -F 'audio=@/tmp/qa-driver/speech.wav' \
  | python3 -c 'import json,sys; d=json.load(sys.stdin); print(d.get("ok"), len(d.get("text") or ""))'
```

If the preflight returns 0 characters, extract a different offset (`-ss 90`, `-ss 300`, …) until it returns speech; do not proceed with a silent fixture.

```bash
# Headless Chrome with the fake microphone (speech). For the silence run, swap the wav.
/usr/bin/google-chrome --headless=new --remote-debugging-port=9222 \
  --user-data-dir=/tmp/qa-chrome-leaves \
  --use-fake-device-for-media-stream --use-fake-ui-for-media-stream \
  --use-file-for-fake-audio-capture=/tmp/qa-driver/speech.wav \
  about:blank >/tmp/qa-chrome-leaves.log 2>&1 &
```

Extend `/tmp/qa-driver/run.mjs` with a `select` helper (its `fill` helper does not handle `<select>`):

```js
select: (sel, contains) => `(() => {
  const el = document.querySelector(${JSON.stringify(sel)});
  if (!el) return 'MISSING';
  const option = [...el.options].find(o => o.textContent.includes(${JSON.stringify(contains)}));
  if (!option) return 'NO OPTION';
  Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype, 'value')
    .set.call(el, option.value);
  el.dispatchEvent(new Event('change', { bubbles: true }));
  return 'selected:' + option.value;
})()`,
```

and a branch `else if (step.cmd === 'select') { console.log('select:', await evaluate(helpers.select(step.sel, step.text))); }`.

Login/navigation prefix for every steps file:

```json
[
  {"cmd":"nav","url":"http://127.0.0.1:7860","settle":1200},
  {"cmd":"wait","js":"document.getElementById('input-username')"},
  {"cmd":"fill","sel":"#input-username","value":"qa_leaves"},
  {"cmd":"fill","sel":"#input-password","value":"LeavesSmoke!2026"},
  {"cmd":"click","sel":"#btn-auth-submit"},
  {"cmd":"wait","js":"document.getElementById('nav-screen-4')"},
  {"cmd":"click","sel":"#nav-screen-4"},
  {"cmd":"wait","js":"document.getElementById('workflow-view-spatial')"},
  {"cmd":"click","sel":"#workflow-view-spatial"},
  {"cmd":"wait","js":"document.getElementById('spatial-interrogate-habermas_agent')"},
  {"cmd":"select","sel":"#spatial-canvas-selector","text":"persona_cast"},
  {"cmd":"wait","js":"document.getElementById('spatial-interrogate-habermas_agent')","timeout":30000}
]
```

The six agents on `persona_cast.canvas` are `habermas_agent`, `wittgenstein_agent`, `newton_agent`, `squeezed_worker_voter`, `anti_system_voter`, `heterodox_listener`.

---

### Task 1: Leaves and tabs replace the dock

**Files:**
- Create: `frontend/src/components/canvasLeaf.ts`
- Create: `frontend/src/components/domSafe.ts`
- Create: `frontend/src/components/SpatialAgentTabs.tsx`
- Create: `frontend/src/components/AgentCanvasLeaf.tsx`
- Create: `frontend/scripts/check-leaf-placement.ts`
- Modify: `frontend/src/components/CanvasSpatialView.tsx`
- Modify: `frontend/src/components/CanvasAgentChatOverlay.tsx`
- Modify: `frontend/src/components/WorkflowStudio.tsx`

**Interfaces:**
- Consumes: nothing from earlier tasks.
- Produces (Task 2 imports these):
  - `canvasLeaf.ts`:
    ```ts
    export const LEAF_WIDTH = 380;
    export const LEAF_COMPACT_HEIGHT = 380;
    export const LEAF_EXPANDED_HEIGHT = 620;
    export const LEAF_GAP = 16;
    export const LEAF_MARGIN = 16;
    export interface CanvasLeafPlacement { left: number; top: number; maxHeight: number; }
    export function leafPlacement(
      nodeRect: { left: number; top: number; width: number; height: number },
      contentWidth: number,
      contentHeight: number,
    ): CanvasLeafPlacement;
    ```
  - `CanvasSpatialView` props: `activeLeafId?: string | null`, `leafExpanded?: boolean`, `leafRevealSeq?: number`, `leafTopInset?: number`, `renderLeaf?: (agentId: string, placement: CanvasLeafPlacement, active: boolean) => ReactNode`.
  - `CanvasAgentChatOverlay` prop: `visible?: boolean` (default `true`).
  - `AgentCanvasLeaf` props: `agentId`, `domPrefix`, `active`, `height`, `user`, `project`, `agent`, `messages`, `onMessages`, `onClose`, `onSavePrompt`, `isExpanded`, `onToggleExpand`, `onLog`.
  - `SpatialAgentTabs` props: `tabs: Array<{ id: string; label: string }>`, `activeId`, `onActivate`, `onClose`, `onCloseAll`, `children?: ReactNode`.

- [ ] **Step 1: Write the failing placement check**

Create `frontend/scripts/check-leaf-placement.ts`:

```ts
import assert from 'node:assert/strict';
import { leafPlacement, LEAF_WIDTH } from '../src/components/canvasLeaf';

const rect = (left: number, top: number, width = 200, height = 100) =>
  ({ left, top, width, height });

// Prefers the node's right side.
assert.deepEqual(
  leafPlacement(rect(100, 100), 1600, 1000),
  { left: 316, top: 100, maxHeight: 884 },
);

// Falls back to the left when the right side would cross the margin.
assert.deepEqual(
  leafPlacement(rect(1200, 100), 1600, 1000),
  { left: 804, top: 100, maxHeight: 884 },
);

// Clamps the top so the compact leaf fits, and narrows maxHeight with it.
assert.deepEqual(
  leafPlacement(rect(100, 950), 1600, 1000),
  { left: 316, top: 604, maxHeight: 380 },
);

// Never leaves the content box on a narrow canvas.
const narrow = leafPlacement(rect(0, 100, 100, 100), 400, 1000);
assert.equal(narrow.left, 16);
assert.equal(narrow.left + LEAF_WIDTH <= 400, true);

console.log('leaf placement ok');
```

- [ ] **Step 2: Run it and watch it fail**

Run: `cd frontend && ./node_modules/.bin/tsx scripts/check-leaf-placement.ts`
Expected: FAIL, cannot resolve `../src/components/canvasLeaf`.

- [ ] **Step 3: Implement `canvasLeaf.ts`**

```ts
export const LEAF_WIDTH = 380;
export const LEAF_COMPACT_HEIGHT = 380;
export const LEAF_EXPANDED_HEIGHT = 620;
export const LEAF_GAP = 16;
export const LEAF_MARGIN = 16;

export interface CanvasLeafPlacement {
  left: number;
  top: number;
  maxHeight: number;
}

export function leafPlacement(
  nodeRect: { left: number; top: number; width: number; height: number },
  contentWidth: number,
  contentHeight: number,
): CanvasLeafPlacement {
  const rightLeft = nodeRect.left + nodeRect.width + LEAF_GAP;
  const fitsRight = rightLeft + LEAF_WIDTH <= contentWidth - LEAF_MARGIN;
  const left = fitsRight
    ? rightLeft
    : Math.max(LEAF_MARGIN, nodeRect.left - LEAF_GAP - LEAF_WIDTH);
  const top = Math.max(
    LEAF_MARGIN,
    Math.min(nodeRect.top, contentHeight - LEAF_COMPACT_HEIGHT - LEAF_MARGIN),
  );
  const maxHeight = Math.max(240, contentHeight - top - LEAF_MARGIN);
  return { left, top, maxHeight };
}
```

- [ ] **Step 4: Run the check again**

Run: `cd frontend && ./node_modules/.bin/tsx scripts/check-leaf-placement.ts`
Expected: `leaf placement ok`.

- [ ] **Step 5: Share `domSafe`**

Create `frontend/src/components/domSafe.ts` with `export function domSafe(value: string): string { return value.replace(/[^a-zA-Z0-9_-]/g, '_'); }`. Delete the local copies in `CanvasSpatialView.tsx` (line 105) and `WorkflowStudio.tsx` (line 83) and import the shared one instead. Verify: `npm run lint`.

- [ ] **Step 6: Add leaf placement, wrappers and reveal to `CanvasSpatialView`**

Add the five props and `import type { ReactNode }`; import the leaf constants, `CanvasLeafPlacement`, `leafPlacement` and `domSafe`.

Build the placement map after `geometry` is computed:

```ts
const leafPlacements = useMemo(() => {
  const map = new Map<string, CanvasLeafPlacement>();
  for (const node of nodes) {
    if (!node.is_agent) continue;
    const agentId = agentIdOf(node);
    if (!openChatIds.includes(agentId)) continue;
    const rect = geometry.rects.get(node.id);
    if (rect) map.set(agentId, leafPlacement(rect, geometry.contentWidth, geometry.contentHeight));
  }
  return map;
}, [nodes, openChatIds, geometry]);
```

Render one wrapper per open agent after the node cards, inside the relative content div:

```tsx
{openChatIds.map(agentId => {
  const placement = leafPlacements.get(agentId);
  if (!placement || !renderLeaf) return null;
  const active = agentId === activeLeafId;
  return (
    <div
      key={agentId}
      id={`agent-canvas-leaf-${domSafe(agentId)}`}
      data-leaf-agent={agentId}
      data-active={active ? 'true' : 'false'}
      hidden={!active}
      className="absolute"
      style={{
        left: placement.left,
        top: placement.top,
        width: LEAF_WIDTH,
        maxHeight: placement.maxHeight,
        zIndex: 8,
      }}
    >
      {renderLeaf(agentId, placement, active)}
    </div>
  );
})}
```

Reveal the active leaf (also re-runs on expand and on an explicit reveal bump):

```ts
useEffect(() => {
  if (!activeLeafId) return;
  const placement = leafPlacements.get(activeLeafId);
  const viewport = viewportRef.current;
  if (!placement || !viewport) return;
  const height = Math.min(
    leafExpanded ? LEAF_EXPANDED_HEIGHT : LEAF_COMPACT_HEIGHT,
    placement.maxHeight,
  );
  const inset = (leafTopInset ?? 0) + 8;
  const right = placement.left + LEAF_WIDTH;
  const bottom = placement.top + height;
  let left = viewport.scrollLeft;
  let top = viewport.scrollTop;
  if (placement.left < left) left = placement.left;
  else if (right > left + viewport.clientWidth) left = right - viewport.clientWidth + 8;
  if (placement.top < top + inset) top = placement.top - inset;
  else if (bottom > top + viewport.clientHeight) top = bottom - viewport.clientHeight + 8;
  if (left === viewport.scrollLeft && top === viewport.scrollTop) return;
  viewport.scrollTo({ left: Math.max(0, left), top: Math.max(0, top), behavior: 'smooth' });
}, [activeLeafId, leafExpanded, leafRevealSeq, leafTopInset, leafPlacements]);
```

- [ ] **Step 7: Keep the transcript scrolled while a hidden leaf becomes visible**

In `CanvasAgentChatOverlay`, add `visible?: boolean` (default `true`) to the props and an effect after the existing scroll effect:

```ts
useEffect(() => {
  if (!visible) return;
  const node = scrollRef.current;
  if (node) node.scrollTop = node.scrollHeight;
}, [visible]);
```

- [ ] **Step 8: Create `AgentCanvasLeaf` and `SpatialAgentTabs`**

`AgentCanvasLeaf` renders a 380px card shell and the overlay:

```tsx
export default function AgentCanvasLeaf({
  agentId, domPrefix, active, height, isExpanded, onToggleExpand, ...overlayProps
}: AgentCanvasLeafProps) {
  return (
    <div
      id={active ? 'agent-canvas-leaf' : undefined}
      data-agent-id={agentId}
      className="flex min-h-0 flex-col overflow-hidden rounded-xl border border-fuchsia-500/40 bg-slate-900 shadow-2xl shadow-slate-950/60"
      style={{ height }}
    >
      <CanvasAgentChatOverlay
        {...overlayProps}
        visible={active}
        domPrefix={domPrefix}
        closeLabel="Close chat"
        isExpanded={isExpanded}
        onToggleExpand={onToggleExpand}
      />
    </div>
  );
}
```

`SpatialAgentTabs` is the floating strip: `#spatial-agent-tabs`, `absolute left-2 right-2 top-2 z-20`, a scrollable `role="tablist"` on the left, `{children}` then `#spatial-tabs-close-all` on the right. Each tab wrapper gets `id={`spatial-agent-tab-${domSafe(tab.id)}`}`, `role="tab"`, `aria-selected`, Enter/Space activation, and a nested close button `id={`spatial-agent-tab-close-${domSafe(tab.id)}`}` with `aria-label={`Close ${tab.label}`}` whose handler calls `event.stopPropagation()` then `onClose(tab.id)`. The wrapper row is `pointer-events-none`; the tablist and the right-hand controls are `pointer-events-auto`.

- [ ] **Step 9: Wire `WorkflowStudio` and delete the dock**

- State: add `const [activeLeafId, setActiveLeafId] = useState<string | null>(null);`, `const [leafRevealSeq, setLeafRevealSeq] = useState(0);`, `const [isBroadcasting, setIsBroadcasting] = useState(false);`.
- `openSpatialChat`: keep the prompt guard; replace the `setSelected` + rail-scroll block with `focusSpatialNode(node)`, `setOpenAgentChats(previous => previous.includes(agent.id) ? previous : [...previous, agent.id])`, `setActiveLeafId(agent.id)`, `setLeafRevealSeq(seq => seq + 1)`.
- `focusSpatialNode`: when the node has an agent and `openAgentChats.includes(agent.id)`, also set `activeLeafId` and bump `leafRevealSeq` (a card click focuses its open leaf).
- `activateSpatialChat(agentId)`: find the agent node, call `focusSpatialNode(node)`, `setActiveLeafId(agentId)`, bump the reveal seq.
- `closeSpatialChat(agentId)`: remove from `openAgentChats`/`expandedChats`; if it was active, activate the left neighbour (`openAgentChats[Math.max(0, index - 1)]` of the remaining list) or `null`.
- `closeAllSpatialChats`: clear `openAgentChats`, `expandedChats`, `activeLeafId`.
- Delete `pendingExpandedScrollRef` and its effect.
- In `loadSpatialCanvas`'s pruning block, build one `agentIds` set from the loaded nodes, then filter `openAgentChats` and `expandedChats` with it and `setActiveLeafId(previous => previous && agentIds.has(previous) ? previous : null)`.
- Delete the whole `{!isFullscreen && openAgentChats.length > 0 && (<section id="spatial-chat-dock" …>)}` block.
- Inside the relative canvas host, after `<CanvasSpatialView …>`, render:

```tsx
{spatialCanvas && (openAgentChats.length > 0 || isBroadcasting) && (
  <SpatialAgentTabs
    tabs={openAgentChats.flatMap(id => {
      const agent = spatialAgents.get(id);
      return agent ? [{ id, label: agent.label }] : [];
    })}
    activeId={activeLeafId}
    onActivate={activateSpatialChat}
    onClose={closeSpatialChat}
    onCloseAll={closeAllSpatialChats}
  />
)}
```

- Pass to `CanvasSpatialView`: `activeLeafId`, `leafExpanded={!!activeLeafId && expandedChats.includes(activeLeafId)}`, `leafRevealSeq`, `leafTopInset={44}`, and:

```tsx
renderLeaf={(agentId, placement, active) => {
  const agent = spatialAgents.get(agentId);
  if (!agent) return null;
  const safeId = domSafe(agentId);
  const height = Math.min(
    expandedChats.includes(agentId) ? LEAF_EXPANDED_HEIGHT : LEAF_COMPACT_HEIGHT,
    placement.maxHeight,
  );
  return (
    <AgentCanvasLeaf
      agentId={agentId}
      domPrefix={`agent-canvas-chat-${safeId}`}
      active={active}
      height={height}
      user={user}
      project={project}
      agent={agent}
      messages={chats[agentId] ?? []}
      onMessages={updater => setChats(previous => ({
        ...previous,
        [agentId]: updater(previous[agentId] ?? []),
      }))}
      onClose={() => closeSpatialChat(agentId)}
      onSavePrompt={prompt => saveAgentPrompt(agentId, prompt)}
      isExpanded={expandedChats.includes(agentId)}
      onToggleExpand={() => toggleSpatialChatExpanded(agentId)}
      onLog={onLog}
    />
  );
}}
```

- Spatial inspector: pass `view="prompt"` and route its chat action to the leaf:

```tsx
onViewChange={next => {
  if (next === 'chat') {
    if (spatialFocusedNode) openSpatialChat(spatialFocusedNode);
    return;
  }
  setView(next);
}}
```

- Remove imports that only the dock used. Verify: `npm run lint && npm run build`.

- [ ] **Step 10: Run the Task 1 end-to-end smoke**

Write `/tmp/qa-driver/task1.json` using the login prefix above, then execute. Assertions (use `eval` steps; print and check each):

1. Open three agents by clicking `#spatial-interrogate-habermas_agent`, `#spatial-interrogate-wittgenstein_agent`, `#spatial-interrogate-newton_agent`.
2. `document.querySelectorAll('#spatial-agent-tabs [role="tab"]').length` → `3`; `document.getElementById('spatial-chat-dock')` → `null`.
3. `document.getElementById('agent-canvas-leaf').getBoundingClientRect().width` → `380`; height between `200` and `620`.
4. Canvas scale did not change: record `document.querySelector('[data-agent-id]').offsetWidth` before opening any tab and after opening three; the two numbers are equal.
5. The leaf is beside its node: compare `#agent-canvas-leaf` and `document.querySelector('[data-agent-id="habermas_agent"]')` rects; `leaf.left >= card.right` or `leaf.right <= card.left`, with vertical overlap.
6. Drafts survive tab switches: fill `#agent-canvas-chat-habermas_agent-input` with `draft keeper`, click `#spatial-agent-tab-wittgenstein_agent`, click `#spatial-agent-tab-habermas_agent`; the input value is still `draft keeper`.
7. Streaming survives a tab switch: fill the habermas input with `In one sentence, what is communicative action?`, click `#agent-canvas-chat-habermas_agent-send`, wait 1200ms, then record `document.getElementById('agent-canvas-leaf-habermas_agent').textContent.length` and click the wittgenstein tab. Poll (up to 15000ms) until that hidden element's text length has grown. A reply that errors instantly is a failure of this check, not a pass.
8. Focusing a non-agent card does not close the leaf. Canvas focus runs on pointer handlers, so dispatch a real sequence with `eval` (a JS `.click()` never reaches them):

```js
const el = document.querySelector('[data-node-type="group"]');
const opts = { bubbles: true, pointerId: 1, isPrimary: true, button: 0,
  clientX: 200, clientY: 200 };
el.dispatchEvent(new PointerEvent('pointerdown', opts));
el.dispatchEvent(new PointerEvent('pointerup', opts));
```

Then assert `document.getElementById('agent-canvas-leaf')` still exists.
9. Close the active tab: click `#spatial-agent-tab-close-<active>`; the active leaf's wrapper `data-leaf-agent` is the previous tab and the tab count is `2`.
10. Close all: click `#spatial-tabs-close-all`; `#spatial-agent-tabs` and `#agent-canvas-leaf` are both `null`.
11. Fullscreen: reopen two leaves, fill a draft, click `#workflow-fullscreen`; the leaf, its draft, and the tab count still exist.
12. Canvas switch prunes: with leaves open, select `template.canvas`; no exception, and the tab count equals the number of agent cards on that canvas (normally `0`, so the strip disappears).

Expected: every assertion prints true; `console: clean`.

- [ ] **Step 11: Commit**

```bash
git add frontend/src/components/canvasLeaf.ts frontend/src/components/domSafe.ts \
  frontend/src/components/SpatialAgentTabs.tsx frontend/src/components/AgentCanvasLeaf.tsx \
  frontend/scripts/check-leaf-placement.ts frontend/src/components/CanvasSpatialView.tsx \
  frontend/src/components/CanvasAgentChatOverlay.tsx frontend/src/components/WorkflowStudio.tsx
git commit -m "feat(studio): anchor agent conversations as canvas leaves"
```

---

### Task 2: Global broadcast recording

**Files:**
- Create: `frontend/src/components/SpatialBroadcastControls.tsx`
- Modify: `frontend/src/components/CanvasAgentChatOverlay.tsx`
- Modify: `frontend/src/components/AgentCanvasLeaf.tsx`
- Modify: `frontend/src/components/WorkflowStudio.tsx`

**Interfaces:**
- Consumes: `canvasLeaf` constants, `AgentCanvasLeaf`, `SpatialAgentTabs` (Task 1).
- Produces:
  - `CanvasAgentChatOverlay`: `export interface AgentChatBroadcast { id: number; text: string }` and prop `broadcast?: AgentChatBroadcast | null`.
  - `SpatialBroadcastControls` props:
    ```ts
    export interface SpatialBroadcastControlsProps {
      canRecord: boolean;
      onBroadcast: (text: string) => void;
      onRecordingChange?: (active: boolean) => void;
      onLog?: (message: string, level?: 'info' | 'warn') => void;
    }
    ```
  - `AgentCanvasLeaf` gains `broadcast?: AgentChatBroadcast | null`.

- [ ] **Step 1: Let the overlay accept a broadcast and send explicit text**

In `CanvasAgentChatOverlay.tsx`:

```ts
export interface AgentChatBroadcast { id: number; text: string; }
```

Change `send` to `const send = async (overrideText?: string) => { const text = (overrideText ?? draft).trim(); if (!text || isStreaming || !user || !project) return; if (overrideText === undefined) setDraft(''); … }` (the rest of the body is unchanged).

Add the prop `broadcast?: AgentChatBroadcast | null` and, after `send`, the queue effect:

```ts
const processedBroadcastRef = useRef(broadcast?.id ?? 0);
const pendingBroadcastsRef = useRef<AgentChatBroadcast[]>([]);

useEffect(() => {
  if (broadcast && broadcast.id > processedBroadcastRef.current) {
    processedBroadcastRef.current = broadcast.id;
    pendingBroadcastsRef.current.push(broadcast);
  }
  if (isStreaming) return;
  const next = pendingBroadcastsRef.current.shift();
  if (next) void send(next.text);
}, [broadcast, isStreaming]);
```

Also add `data-message-role={message.role}` to the message bubble's inner `<div>` so the E2E can count turns. Verify: `npm run lint`.

- [ ] **Step 2: Build `SpatialBroadcastControls`**

Ids: `#spatial-broadcast-record`, `#spatial-broadcast-stop`, `#spatial-broadcast-status`, `#spatial-broadcast-error`. Two buttons (`Mic` + “Record”, `Square` + “Stop”), not a toggle. Stop is disabled unless recording; Record is disabled while recording/transcribing or when `!canRecord`.

State machine: `'idle' | 'recording' | 'transcribing'`; `seconds`; `error: string | null`.

Lifecycle (mirror the composer's dictation, with its own `MAX_RECORD_SECONDS = 120`):

- Start: `navigator.mediaDevices.getUserMedia({ audio: true })`; if `MediaRecorder` is missing, set the error instead. Build a `MediaRecorder` with the same preferred mime list as the composer, collect `dataavailable` chunks, `start(250)`.
- Interval increments `seconds`; at `>= MAX_RECORD_SECONDS` call Stop.
- Stop: `recorder.stop()`, stop the stream's tracks, clear the interval.
- `onstop`: build the Blob (`audio/webm`); if `blob.size === 0`, set `#spatial-broadcast-error` to “The recording was empty.” and return to idle. Otherwise set `'transcribing'`, call `api.transcribeAudio(blob, signal)`; on `!ok` or an empty `text`, show the server error (or “No speech was detected”) and return to idle; on success call `onBroadcast(text)` and return to idle.
- `getUserMedia` rejection: show the same permission messages the composer uses; log via `onLog`.
- Unmount cleanup: abort the transcription controller, stop the recorder, stop the tracks, clear the interval. Do not set state after unmount.
- Call `onRecordingChange?.(voiceState !== 'idle')` in an effect on state, so the studio keeps the strip mounted during a recording even if every tab closes.
- Show `mm:ss` next to the buttons while recording and a spinning “Transcribing…” while uploading; errors render in `#spatial-broadcast-error` (amber, `role="alert"`).

Verify: `npm run lint`.

- [ ] **Step 3: Fan the transcript out from `WorkflowStudio`**

- State: `const [broadcast, setBroadcast] = useState<AgentChatBroadcast | null>(null);` and `const broadcastSeqRef = useRef(0);`.
- Handler:

```ts
const broadcastToOpenChats = (text: string) => {
  const trimmed = text.trim();
  if (!trimmed) return;
  if (openAgentChats.length === 0) {
    onLogRef.current?.('Broadcast dropped: no open agent conversations.', 'warn');
    return;
  }
  broadcastSeqRef.current += 1;
  setBroadcast({ id: broadcastSeqRef.current, text: trimmed });
  onLogRef.current?.(
    `Broadcast to ${openAgentChats.length} active agent(s): ${trimmed.slice(0, 80)}`,
  );
};
```

- Render inside the strip (via `SpatialAgentTabs`'s children), before Close all:

```tsx
<SpatialBroadcastControls
  canRecord={openAgentChats.length > 0}
  onBroadcast={broadcastToOpenChats}
  onRecordingChange={setIsBroadcasting}
  onLog={onLog}
/>
```

- Pass `broadcast={broadcast}` through `AgentCanvasLeaf` to the overlay.

Verify: `npm run lint && npm run build`.

- [ ] **Step 4: Run the Task 2 end-to-end smoke**

Use the harness and login prefix. Run the speech Chrome instance.

1. Open three leaves (habermas, wittgenstein, newton).
2. Click `#spatial-broadcast-record`, sleep 6000ms, click `#spatial-broadcast-stop`, wait for `#spatial-broadcast-record` to be enabled again (timeout 180000ms; first Whisper call loads the cached model).
3. For each of `agent-canvas-leaf-habermas_agent`, `…-wittgenstein_agent`, `…-newton_agent`: the count of `[data-message-role="user"]` increased by exactly 1; read the last user bubble's `textContent` in each and assert all three are equal and non-empty.
4. Queue while paused: in the habermas leaf send a message, wait for `#agent-canvas-chat-habermas_agent-pause` to be enabled, click it, sleep 1500ms; record habermas user-bubble count. Click Record, sleep 5000ms, Stop, wait for transcription to finish (180000ms). Assert habermas' user-bubble count is unchanged while the other two increased. Click `#agent-canvas-chat-habermas_agent-continue`; wait until habermas' count increases (180000ms).
5. Silence negative: relaunch Chrome with `--use-file-for-fake-audio-capture=/tmp/qa-driver/silence.wav` and a fresh `--user-data-dir=/tmp/qa-chrome-leaves-silence`; log in, open one leaf, Record 5s, Stop; wait for `#spatial-broadcast-error`; its text mentions no speech (or an empty transcript), and the user-bubble count did not change.
6. No-tabs negative: close all tabs; `document.getElementById('spatial-broadcast-record')` is `null` (the strip is gone), and no console exception fired.

Expected: all assertions print true; `console: clean` in both runs.

- [ ] **Step 5: Commit**

```bash
git add frontend/src/components/SpatialBroadcastControls.tsx \
  frontend/src/components/CanvasAgentChatOverlay.tsx \
  frontend/src/components/AgentCanvasLeaf.tsx \
  frontend/src/components/WorkflowStudio.tsx
git commit -m "feat(studio): broadcast a recorded message to open agents"
```

---

### Task 3: Whole-branch verification and cleanup

**Files:** none (verification only).

- [ ] **Step 1: Re-run both smokes at two viewports and fullscreen**

Run Task 1 and Task 2 steps at `VIEW_W=1600 VIEW_H=1000`, then `VIEW_W=1280 VIEW_H=800`. In each run, also enter fullscreen with two leaves open and assert tabs, leaf, and drafts survive. Capture screenshots of the tab strip + leaf at both sizes.

- [ ] **Step 2: Check the console and network**

Both runs must end with `console: clean` (no `Runtime.exceptionThrown`, no `console.error`). Confirm no request to a new backend route was introduced (only the existing transcribe/chat calls).

- [ ] **Step 3: Remove the throwaway account**

```bash
rm -rf data/users/qa_leaves
curl -s -X POST http://127.0.0.1:7860/api/auth -H 'content-type: application/json' \
  -d '{"action":"login","username":"qa_leaves","password":"LeavesSmoke!2026"}'
```

Expected: `{"ok":false,"message":"User does not exist."}` (or equivalent). Stop the Chrome instances and, if this plan started the backend, `kill $(cat /tmp/qa-leaves-app.pid)`.

- [ ] **Step 4: Report**

Report, with the actual output: assertions per task, viewport/fullscreen screenshots, console state, and the cleanup check. Do not claim success from `npm run lint` or `npm run build`.
