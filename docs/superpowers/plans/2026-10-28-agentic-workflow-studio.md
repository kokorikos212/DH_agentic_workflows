# Agentic Workflow Studio — Step 1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a fourth main-menu space, `Agentic Workflow Studio`, that reads the project's Obsidian vault through the existing RDF endpoint and shows every agent's pipeline, data-flow edges, and full system prompt.

**Architecture:** Extend the existing workflow-graph payload with the node's `pipeline`; extract the Vis.js document generator out of `App.tsx` into `frontend/src/graph/vis.ts` so Screen 3 and Screen 4 share one renderer; add a screen-level `WorkflowStudio` component with its own load/error/empty states, persistent prompt inspector, and a distinct iframe message type. Markdown stays the source of truth; execution is untouched.

**Tech Stack:** Python 3, FastAPI, rdflib 7.6.0, pytest; React 19, TypeScript 7, Vite 8, Tailwind 4, Vis.js (CDN, inside an iframe).

**Spec:** `docs/superpowers/specs/2026-10-28-agentic-workflow-studio-design.md`

## Global Constraints

- Only this repository (`DH_agentic_workflows`) changes. Sibling engine repositories are read-only.
- The backend package is imported as `talos_src`; inside it, use relative imports (`from ..core...`). The bare name `src` belongs to Digital_Humanities.
- Router failures return HTTP 200 with `{"ok": False, "error": "..."}`. Do not introduce `HTTPException` or 400s.
- Backend tests use real Markdown files under `tmp_path` and the real `resolve_project_dir`/parser path. No parser doubles, no hand-built payload fixtures.
- The vault path is `<project>/Verse/02.research_vault`.
- Frontend: no new dependencies; keep the existing dark slate/Tailwind visual language; Node 22+ for Vite (Node 18 fails on `node:util.styleText`).
- Do **not** commit. Leave the working tree for the user to review; the user owns commits in this repository.
- Scope is Step 1 only. Do not add pipeline filtering, vault editing, validation, or execution.

## Review Focus

1. **Missing vault vs. empty vault** — a missing directory must be an actionable error with its path; an existing vault with no workflow notes must be a distinct "ready, add a note" state. Tests: existing `test_missing_vault_is_a_deliberate_failure`, `test_empty_vault_returns_ok_with_an_empty_graph`.
2. **A note with no `pipeline` frontmatter** — it must appear under `"default"`, not vanish or crash the payload. Test: Task 1, `test_node_without_pipeline_declaration_defaults_to_default`.
3. **A note with an empty body** — the inspector must say the note has no prompt instead of rendering a blank pane. Test: Task 1, `test_node_with_no_body_returns_an_empty_prompt`; UI branch in Task 3.
4. **Several pipelines in one vault** — each node keeps its own pipeline; the overview must count distinct pipelines, not label every node with the first one. Test: Task 1, `test_pipeline_is_per_node_when_several_recipes_share_a_vault`.
5. **A click in Screen 4** — it must not open Screen 3's HUD or leak a workflow node into Screen 3's selected state. Verification: Task 2/3 renderer smoke asserts `TALOS_WORKFLOW_NODE_SELECTED`; Task 3 listener only accepts that type and its own iframe; Task 4 Step 4 clicks a node in a real browser and confirms Screen 3 stays clean.

---

## File Structure

| File | Responsibility | Change |
|---|---|---|
| `src/routers/discourse.py` | HTTP controller; adds `pipeline` to each node payload. | Modify |
| `tests/test_workflow_graph_endpoint.py` | Contract tests over real vault files. | Modify |
| `frontend/src/graph/vis.ts` | Shared graph types, color maps, label abstraction, Vis.js HTML generator. | Create |
| `frontend/src/App.tsx` | Shell/navigation; imports the shared renderer; mounts Screen 4. | Modify |
| `frontend/src/api.ts` | Adds `pipeline` to `WorkflowGraphNode`. | Modify |
| `frontend/src/components/WorkflowStudio.tsx` | Screen 4: load, states, stats, canvas, prompt inspector. | Create |

`frontend/src/graph/vis.ts` has no React and no API imports, so it can be exercised directly with `tsx`.

---

## Task 1: Add `pipeline` to the workflow-graph payload

**Files:**
- Modify: `src/routers/discourse.py` (node payload in `api_workflow_graph`)
- Test: `tests/test_workflow_graph_endpoint.py`

**Interfaces:**
- Consumes: `ObsidianWorkflowParser` and `TALOS_WF.pipeline` (already parsed).
- Produces: each node in `GET /api/discourse/workflow-graph` carries `pipeline: str`, defaulting to `"default"`.

- [x] **Step 1: Write the failing tests**

In `tests/test_workflow_graph_endpoint.py`, add `"pipeline": "deliberative_triangulation"` to the expected node dict in `test_endpoint_returns_agent_nodes_with_model_and_system_prompt`, then append:

```python
def test_node_without_pipeline_declaration_defaults_to_default(project_vault):
    _write(project_vault, "polisher.md", POLISHER_NOTE)

    payload = _get()

    assert payload["nodes"][0]["pipeline"] == "default"


def test_node_with_no_body_returns_an_empty_prompt(project_vault):
    _write(project_vault, "empty.md", """---
type: agent-workflow-node
agent_id: empty_agent
---
""")

    payload = _get()

    assert payload["nodes"][0]["systemPrompt"] == ""


def test_pipeline_is_per_node_when_several_recipes_share_a_vault(project_vault):
    _write(project_vault, "analyst.md", ANALYST_NOTE)
    _write(
        project_vault,
        "brief.md",
        ANALYST_NOTE.replace("deliberative_triangulation", "policy_brief")
        .replace("analyst_agent_01", "brief_agent"),
    )

    payload = _get()

    assert {node["pipeline"] for node in payload["nodes"]} == {
        "deliberative_triangulation",
        "policy_brief",
    }
```

- [x] **Step 2: Run the tests to verify they fail**

Run: `./venv/bin/python -m pytest tests/test_workflow_graph_endpoint.py -v`
Expected: FAIL — the expected dict is missing `pipeline`, and the new tests raise `KeyError: 'pipeline'`.

- [x] **Step 3: Add the field to the payload**

In `api_workflow_graph`, inside the node dict, add:

```python
"pipeline": str(graph.value(subject, TALOS_WF.pipeline) or "default"),
```

Place it after `"group"` and before `"model"`. Update the docstring's first paragraph to say nodes carry their pipeline alongside model and prompt.

- [x] **Step 4: Run the tests to verify they pass**

Run: `./venv/bin/python -m pytest tests/test_workflow_graph_endpoint.py -v`
Expected: 8 passed (5 existing + 3 new).

- [x] **Step 5: Run the full backend suite**

Run: `./venv/bin/python -m pytest tests/ -q`
Expected: all tests pass (the count rises by 3 from the previous 899).

---

## Task 2: Extract the shared Vis.js renderer

**Files:**
- Create: `frontend/src/graph/vis.ts`
- Modify: `frontend/src/App.tsx` (remove the moved blocks; import them)

**Interfaces:**
- Consumes: nothing.
- Produces:
  - `GraphNodeData` (with `pipeline?: string` added to the existing fields)
  - `GraphEdgeData`
  - `TYPE_COLOR_MAP: Record<string, string>`
  - `EDGE_COLOR_MAP: Record<string, string>`
  - `abstractLabel(text: string, maxWords?: number): string`
  - `generatePyvisHtml(nodes: GraphNodeData[], edges: GraphEdgeData[], messageType?: string, readOnly?: boolean): string` — `messageType` defaults to `'TALOS_NODE_SELECTED'` and is the `type` posted to `window.parent` on node selection. `readOnly` defaults to `false`; when true, the Delete Node and Fullscreen controls are omitted.

- [x] **Step 1: Create `frontend/src/graph/vis.ts`**

Move these blocks out of `App.tsx` without changing their behavior:

- the `GraphNodeData` and `GraphEdgeData` interfaces;
- `TYPE_COLOR_MAP`, `EDGE_COLOR_MAP`, `abstractLabel`;
- `generatePyvisHtml` through its closing `}</html>\`;`.

Export all of them. Add `pipeline?: string` to `GraphNodeData`. Change the signature and the postMessage block:

```ts
export function generatePyvisHtml(
  nodes: GraphNodeData[],
  edges: GraphEdgeData[],
  messageType: string = 'TALOS_NODE_SELECTED'
): string {
```

```js
          window.parent.postMessage({
            type: '${messageType}',
            node: item.rawNode
          }, '*');
```

Add a comment above `messageType` explaining that Screen 4 passes a distinct type so its selections cannot open Screen 3's HUD. Inline the graph payloads through a helper that escapes `<` as `\u003c`, so a prompt containing `</script>` cannot terminate the inline script; use it for both nodes and edges:

```ts
function inlineJson(value: unknown): string {
  return JSON.stringify(value).replace(/</g, '\\u003c');
}
```

Do not move `escapeHtml`; it stays in `App.tsx` because the HUD uses it.

Add `readOnly` as the fourth parameter (default `false`). When true, interpolate an empty string for the Delete Node and Fullscreen buttons; the Workflow Studio must not edit the local canvas or post Screen 3's fullscreen event.

- [x] **Step 2: Point `App.tsx` at the shared module**

Add:

```ts
import {
  TYPE_COLOR_MAP,
  generatePyvisHtml,
  type GraphEdgeData,
  type GraphNodeData,
} from './graph/vis';
```

Delete the moved definitions from `App.tsx`. `EDGE_COLOR_MAP` and `abstractLabel` are not used directly in `App.tsx`; do not import them there.

- [x] **Step 3: Type-check**

Run: `cd frontend && npm run lint`
Expected: exit 0, no diagnostics.

- [x] **Step 4: Build**

Run: `cd frontend && nvm use 22 >/dev/null && npm run build`
Expected: Vite build succeeds and writes the bundle under the repository-root `dist/`.

- [x] **Step 5: Exercise the renderer directly**

Run:

```bash
cd frontend && npx tsx -e "
import { generatePyvisHtml } from './src/graph/vis';
const html = generatePyvisHtml(
  [{ id: 'a', label: 'Analyst', type: 'talos:AgentNode', model: 'm', pipeline: 'p', systemPrompt: 'PROMPT' }],
  [{ source: 'a', target: 'b', label: 'passesOutputTo', type: 'talos:passesOutputTo' }],
  'TALOS_WORKFLOW_NODE_SELECTED',
  true
);
if (!html.includes('TALOS_WORKFLOW_NODE_SELECTED')) throw new Error('message type missing');
if (!html.includes('PROMPT')) throw new Error('prompt not carried into rawNode');
if (!html.includes('passesOutputTo')) throw new Error('edge label missing');
if (html.includes('id="btn-iframe-fullscreen"') || html.includes('>Delete Node<')) throw new Error('read-only controls leaked');
const editable = generatePyvisHtml([{ id: 'a', label: 'A', type: 'ibis:Issue' }], []);
if (!editable.includes('id="btn-iframe-fullscreen"') || !editable.includes('>Delete Node<')) throw new Error('default controls missing');
const hostile = generatePyvisHtml(
  [{ id: 'x', label: 'X', type: 'talos:AgentNode', systemPrompt: 'A </script><script>alert(1)</script> B' }],
  []
);
if (hostile.includes('</script><script>alert')) throw new Error('prompt can terminate the inline script');
console.log('renderer contract ok');
"
```

Expected: `renderer contract ok`. This executes the real generator; it is not a type-only check.

---

## Task 3: Add Screen 4 and the Workflow Studio component

**Files:**
- Modify: `frontend/src/api.ts` (`WorkflowGraphNode`)
- Create: `frontend/src/components/WorkflowStudio.tsx`
- Modify: `frontend/src/App.tsx` (nav, screen union, mount, Screen 3 mapping)

**Interfaces:**
- Consumes: `api.workflowGraph`, `generatePyvisHtml`, `GraphNodeData`, `GraphEdgeData`.
- Produces: `WorkflowStudio({ user, project, onLog? })`; a fourth nav button `#nav-screen-4`; a mounted `#screen-4-container`.

- [x] **Step 1: Extend the API type**

In `frontend/src/api.ts`, add to `WorkflowGraphNode`:

```ts
  /** Pipeline recipe this agent belongs to; `"default"` when undeclared. */
  pipeline: string;
```

- [x] **Step 2: Create `frontend/src/components/WorkflowStudio.tsx`**

Implement:

```ts
export interface WorkflowStudioProps {
  user: string;
  project: string;
  onLog?: (message: string, level?: 'info' | 'warn') => void;
}
```

Required behavior:

- `load()` calls `api.workflowGraph(user, project)`, maps nodes to `GraphNodeData` with `type: 'talos:AgentNode'`, `pipeline`, `model`, `systemPrompt`, and maps edges to `GraphEdgeData` with `type: 'talos:passesOutputTo'`, `source: edge.from`, `target: edge.to`.
- A request id ref discards stale responses when `user`/`project` changes. `onLog` is held in a ref so it does not retrigger the fetch.
- On success: set the graph, preserve the previous selection by id (falling back to the first node), and log counts. On failure: clear the graph and selection, keep the message.
- `const WORKFLOW_NODE_MESSAGE = 'TALOS_WORKFLOW_NODE_SELECTED'`; `graphHtml` is memoized with `generatePyvisHtml(nodes, edges, WORKFLOW_NODE_MESSAGE, true)`.
- A `message` listener accepts only `WORKFLOW_NODE_MESSAGE` whose `event.source` is the component's own iframe; it sets the selected node.
- Layout, in the existing dark slate language:
  - header: `Agentic Workflow Studio`, a one-line explanation that the vault is the recipe repository, project badge, reload button;
  - stats: agents, data-flow edges, distinct pipelines, vault location `Verse/02.research_vault`;
  - loading state: spinner + "Reading the Obsidian vault…";
  - missing/error state: amber card with the server message, expected path, and a copyable note template;
  - empty state: "The vault is ready; add a note typed `agent-workflow-node`" + the same template;
  - ready state: two columns — iframe canvas (`sandbox="allow-scripts allow-modals"`, `title="Agentic workflow graph"`) and a persistent inspector;
  - inspector: label, id, `model` and `pipeline` badges, and the full `systemPrompt` in a scrollable `<pre>`; an explicit message when the body is empty;
  - no selection: "Select an agent node to read its prompt."
- The note template constant must show the required frontmatter keys: `type: agent-workflow-node`, `agent_id`, `pipeline`, `title`, `model`, `outputs` with a `[[wikilink]]`, and a body below the second `---`.

- [x] **Step 3: Wire the screen into `App.tsx`**

- Import `WorkflowStudio` after `LoggingPage`.
- Change the state to `useState<1 | 2 | 3 | 4>(3)` and update the router comment.
- Add `shrink-0` to the existing nav buttons; add `id="nav-screen-4"`, `onClick={() => setActiveScreen(4)}`, the `Layers` icon, and the label `4. Agentic Workflow Studio`. Add `min-w-0 overflow-x-auto` to the `<nav>` so four buttons remain usable at narrow widths.
- Mount before `</main>`:

```tsx
{activeScreen === 4 && (
  <WorkflowStudio
    user={currentUser}
    project={activeProject}
    onLog={addLog}
  />
)}
```

- In `handleLoadWorkflowGraph` (Screen 3), add `pipeline: node.pipeline` to the node mapping so the shared type carries it there too.

- [x] **Step 4: Type-check and build**

Run: `cd frontend && npm run lint && nvm use 22 >/dev/null && npm run build`
Expected: both exit 0.

- [x] **Step 5: Confirm the built bundle contains the new space**

Run: `grep -rl "Agentic Workflow Studio" dist/assets/*.js`
Expected: one or more bundle paths printed. Also run `grep -rl "TALOS_WORKFLOW_NODE_SELECTED" dist/assets/*.js`; expected: a bundle path.

---

## Task 4: End-to-end verification

- [x] **Step 1: Backend contract over real files**

Run: `./venv/bin/python -m pytest tests/test_workflow_graph_endpoint.py -v`
Expected: 8 passed.

- [x] **Step 2: Full suite**

Run: `./venv/bin/python -m pytest tests/ -q`
Expected: all tests pass (912 passed, 13 skipped in this run).

- [x] **Step 3: Real HTTP smoke against a temporary vault**

Create a temp project root with a real `Verse/02.research_vault`, start the app with `TALOS_PROJECT_ROOT` pointed at it, and request the endpoint over a socket:

```bash
./venv/bin/python -m uvicorn app:app --port 7899
curl -s "http://127.0.0.1:7899/api/discourse/workflow-graph?user_id=alice&project_id=thesis"
```

Expected: `ok: true`, the node carries `"pipeline": "…"`, `systemPrompt` is the note body (outer whitespace normalized by `python-frontmatter`, internal formatting preserved), and the edge is present. An empty vault returns `{"ok": true, "nodes": [], "edges": []}`; a project with no vault returns `ok: false` with `02.research_vault` in the error. Stop the server.

- [x] **Step 4: Real browser click-through**

Start the app against a temporary vault (seed the demo account's credential file because the vault pre-creates the user directory), open the built SPA in headless Chrome, log in with Quick Demo, click `#nav-screen-4`, then click the `synthesizer_agent_03` node inside the Vis.js iframe with a trusted CDP mouse event. Expected: the persistent inspector switches to `Behavioral Stance Synthesizer`, its model and pipeline badges, and `Adopt the stance derived from the analyst.`; the parent receives `TALOS_WORKFLOW_NODE_SELECTED` from the iframe with `event.source` matching the iframe; opening Screen 3 afterwards does not show the workflow prompt.

`network.selectNodes()` updates Vis.js's selection without emitting `selectNode`, so a call to it cannot stand in for the click. The click must be a real input event (or an emitted `selectNode`, which would not prove the click path).

- [x] **Step 5: Report**

State exactly what passed, including the test count and the build result. The browser click-through was performed and passed; the Screen 3 leak check also passed.

---

## Later steps (not implemented here)

The spec's roadmap owns Steps 2–6: pipeline filtering/catalog, authoring and
validation, pipeline contract view, execution, and the activation overlay. Do
not begin them in this plan.
