# Agentic Workflow Studio — Design

**Date:** 2026-10-28
**Status:** Step 1 and the Screen 4 agent chat implemented; Steps 2–6 proposed
**Scope:** `src/routers/discourse.py`, `src/core/vault/agents.py`,
`src/core/agent/persona_chat.py`, `frontend/src/App.tsx`,
`frontend/src/api.ts`, `frontend/src/graph/vis.ts`,
`frontend/src/components/WorkflowStudio.tsx`,
`frontend/src/components/CanvasAgentChatOverlay.tsx`, `tests/`

---

## 1. Intent

Give the Obsidian pipeline recipes a first-class space in the Talos main menu:
a screen where an author can see every configured agent, the data-flow edges
between them, and the full prompt attached to each agent. The Markdown vault is
the repository; RDF is the projection that makes the pipeline inspectable;
Vis.js is the canvas that makes it navigable.

The screen must answer three questions without leaving it:

1. Which agents exist in this project's vault?
2. How does one agent's output reach the next agent?
3. What exactly will each agent be told?

A fourth question — which agents are *currently running* — belongs to the
execution phase (Step 6) and is explicitly not answered by this design.

## 2. What already exists

- `src/core/vault/parser.py` — `ObsidianWorkflowParser` scans a vault, keeps
  notes typed `agent-workflow-node`, and emits RDF with `label`, `pipeline`,
  `stage`, `model`, `temperature`, `systemPrompt`, `passesOutputTo`, and
  `receivesInputFrom`.
- `GET /api/discourse/workflow-graph` — returns `{ok, nodes, edges}` for one
  user/project's `Verse/02.research_vault`.
- `frontend/src/api.ts` — typed `workflowGraph()` client for that endpoint.
- `generatePyvisHtml()` in `App.tsx` — the Vis.js document generator, already
  aware of `talos:AgentNode` boxes and `talos:passesOutputTo` edges.
- Screen 3's inspector HUD — already renders `model` and `systemPrompt` for an
  agent node, but only inside the discourse canvas.
- 15 parser tests and 5 endpoint tests, all using real Markdown fixtures.

## 3. Decisions

### D1 — A fourth screen in the existing SPA

The new space is `activeScreen === 4`, rendered by a dedicated
`WorkflowStudio` component. No second Vite entry, no client-side router, no
iframe around another app. The existing header, session/project state, agent
terminal, and footer stay available, which is what "separate space in the main
menu" means here.

Rejected: extending Screen 3 with a mode switch (not a separate space); a
standalone HTML page (duplicates the shell and session handling).

### D2 — One parser, one endpoint contract

The new screen reads the same `GET /api/discourse/workflow-graph` payload as
Screen 3. The only contract change in Step 1 is adding the node's `pipeline`
string, which the parser already produces. No `-v2` endpoint, no second parse
path, no client-side YAML parsing.

Rejected: a workflow-specific endpoint that duplicates the node/edge shaping;
letting the browser parse the vault.

### D3 — One renderer, two studios

`generatePyvisHtml`, `GraphNodeData`, `GraphEdgeData`, and the color maps move
from `App.tsx` into `frontend/src/graph/vis.ts`. Both screens call the same
function. The function gains an optional `messageType` parameter (default
`TALOS_NODE_SELECTED`) so a selection in the new screen posts
`TALOS_WORKFLOW_NODE_SELECTED` and cannot open Screen 3's HUD. The iframe
boilerplate, search, freeze, fullscreen, and resize behavior stay in one place.

Rejected: a second renderer (two Vis.js documents drift); exporting the
function from `App.tsx` (circular import: `App` imports `WorkflowStudio`).

The renderer also escapes `<` in its inlined JSON (`\u003c`), so a note body
containing `</script>` cannot terminate the inline script. Screen 4's iframe
runs with `allow-scripts allow-modals` and an opaque origin (no
`allow-same-origin`); it only needs `postMessage`, not access to the parent
DOM. A `readOnly` flag omits the Delete Node and Fullscreen controls: the
studio edits nothing locally, and Screen 3's fullscreen event belongs to a
different screen.

### D4 — Markdown remains the source of truth

The screen is read-only in Step 1. It never writes a note, caches a parsed
graph, or stores workflow state outside the vault. A reload re-reads the files.
Editing and validation helpers are later steps and must write through the vault,
not around it.

Rejected: a database copy of the pipeline graph (two sources of truth); editing
the prompt in the inspector before the authoring step exists.

### D5 — A persistent inspector, not the Screen 3 HUD

The new screen's right-hand panel always shows the selected agent's label, id,
model, pipeline, and full prompt. Prompts are long; the panel is a reading
surface, not a transient popover. It is intentionally *not* the Screen 3 HUD,
which carries resize grips, fullscreen state, and discourse-specific fields.

Rejected: reusing the HUD component as-is (its state is tied to Screen 3's
canvas); a modal (blocks the graph while reading).

### D6 — Design-time now, execution later

Step 1 shows configured agents, not running ones. The execution engine,
topological traversal, output threading, telemetry streaming, and active-node
highlighting are Phase 3 work. Keeping them out of Step 1 lets the vault
contract and the reading experience stabilize first.

## 4. Data contract

`GET /api/discourse/workflow-graph?user_id=<user>&project_id=<project>` returns:

```json
{
  "ok": true,
  "nodes": [
    {
      "id": "analyst_agent_01",
      "label": "Source Analyst",
      "group": "agent_node",
      "pipeline": "deliberative_triangulation",
      "model": "claude-3-5-sonnet",
      "systemPrompt": "Analyse the source documents."
    }
  ],
  "edges": [
    {
      "from": "analyst_agent_01",
      "to": "synthesizer_agent_03",
      "arrows": "to",
      "label": "passesOutputTo"
    }
  ]
}
```

- `pipeline` is the frontmatter value, or `"default"` when omitted.
- `systemPrompt` is the note body as parsed by `python-frontmatter`, or `""`
  for a note with no body. The library normalizes leading/trailing whitespace;
  internal formatting (headings, fenced blocks, line breaks) is preserved.
- A missing vault is `{ok: false, error: "<absolute path> not found."}`; an
  empty vault is `{ok: true, nodes: [], edges: []}`. The UI renders these as
  different states.
- Nodes and edges are sorted deterministically (`id`; then `from`, `to`).

## 5. Screen states

| State | Trigger | UI |
|---|---|---|
| Loading | first fetch in flight | centered spinner + "Reading the Obsidian vault…" |
| Vault missing | `ok: false` | amber card with the server error, the expected path, and a copyable note template |
| Vault empty | `ok: true`, no nodes | neutral card with the note template and "The vault is ready; add a note typed `agent-workflow-node`." |
| Ready | ≥1 node | header stats, pipeline canvas, persistent inspector |
| Refresh | reload with a graph already shown | keep the canvas, spin the reload icon, update on success |

Stats: agents, data-flow edges, distinct pipelines, vault location.

## 6. Roadmap

1. **Step 1 — this plan.** New Screen 4, shared renderer, `pipeline` in the
   payload, overview stats, prompt inspector, missing/empty states.
2. **Step 2 — pipeline navigation.** `?pipeline=` filter and a pipeline
   catalog; a selector that focuses one recipe or shows all of them; per-pipeline
   counts.
3. **Step 3 — authoring and validation.** Expected-path affordance, note
   template copy, reveal-vault-folder (contained to the vault), warnings for
   broken wikilinks, duplicate agent ids, and unknown pipeline targets.
4. **Step 4 — pipeline contract view.** Stage order, inputs/outputs,
   model/temperature table, cycle/orphan detection, and a design-time execution
   order preview.
5. **Step 5 — execution.** `POST /api/discourse/execute-workflow` with
   topological traversal, upstream outputs threaded into downstream prompts,
   telemetry streaming, pause/abort, reusing the agent subsystem's surfaces.
6. **Step 6 — activation overlay.** Persist run state; highlight active,
   completed, and failed agents on the same canvas; per-node context and output;
   run history.

## 7. Non-goals for Step 1

- Executing a pipeline or calling a model from this screen.
- Editing notes or prompts in the browser.
- Filtering by pipeline (Step 2).
- Caching the parsed graph.
- Replacing the Screen 3 HUD or removing the "Workflow Vault" toolbar shortcut.

## 8. Screen 4 extension — Interactive Canvas agent chat

Each agent node also opens a live chat cell that runs the persona in its vault
note (for example the party profiles used by the parliamentary workflow). The
prompt inspector and the chat cell toggle for the selected node.

### D7 — One persona, read from the vault per message

`POST /api/discourse/canvas-agent-chat` accepts `user_id`, `project_id`,
`agent_id`, `user_message`, and an optional `history` array. It resolves the
vault exactly as the graph endpoint does, then loads the node by its RDF
subject (`TALOS_WF[agent_id]`) after checking `rdf:type` is `AgentNode`.
Substring matching is not used: ids may overlap as suffixes (`party_agent`
versus `nd_party_agent`), and the wrong persona would be worse than an error.

The note body is re-read on every message. An edit in Obsidian is therefore
live on the next turn; no cached prompt can drift from the canvas.

### D8 — NDJSON, not SSE

The stream is `start`, one `delta` per content chunk, then `final`, framed as
newline-delimited JSON with `application/x-ndjson`. This is the transport the
SPA already parses for `/api/agent/stream`; a second SSE parser would duplicate
framing and error handling. A rejected request is a single `final` envelope
with `ok: false`, so the browser has one parser and one error surface.

This differs from the original sketch's `text/event-stream` and its 404: the
router convention in this repository is HTTP 200 with a structured error, and
a stream that always terminates in a `final` envelope is easier to render than
a status-code branch.

### D9 — Browser-owned, per-agent contexts

The server is stateless. The canvas stores one transcript per agent id and
posts the trailing turns as `history`; only `user` and `assistant` entries are
accepted (a client-supplied `system` or `tool` message would compete with the
vault persona). History is capped at the last 12 turns and 4,000 characters
per turn. Switching nodes switches transcripts; the previous agent's
conversation is intact when it is selected again.

### D10 — The note chooses the model, with safe fallbacks

`model` and `temperature` come from the note frontmatter. A missing or
`default` model falls back to the configured provider model; temperature is
clamped to `[0, 2]` so a hand-edited note cannot make the provider reject the
request. Provider and key resolution mirrors the agent loop, including keys
saved in the Client Key Enclave.

### D11 — Persona chat is not the tool loop

The endpoint calls chat completions directly with no tools. The agent
subsystem's loop, telemetry, pause/continue, and sandbox writes stay on
`/api/agent/*`; a persona turn is one model call whose only context is the
vault prompt and the conversation.

### Verification

- 14 endpoint tests over real Markdown fixtures cover the three party
  personas, exact-id lookup, history filtering, clamping, default model, and
  the missing vault/agent/prompt/key plus provider-failure paths.
- A real-network smoke starts an OpenAI-compatible HTTP stub and the app under
  uvicorn, asserting the stub received three distinct system prompts with
  their per-note model/temperature, that history crossed the wire in order,
  that the first envelope arrived before the final one, and that a 500 became
  a failed final envelope.
- A headless-Chrome test logs in, opens Screen 4, selects
  `nd_party_agent`, `syriza_party_agent`, and `pasok_party_agent` in turn and
  chats with each, then returns to `nd_party_agent`: every cell shows only its
  own transcript, the prompt inspector toggles, and the stub saw one ND turn,
  then one SYRIZA turn, then one PASOK turn.

## 9. Screen 4 extension — Obsidian spatial canvas (Step 1)

Step 1 is the read-only backend: the Studio can enumerate and serve native
Obsidian `.canvas` files, so a spatial view can be added without changing the
RDF graph contract.

### D12 — The canvas is the spatial truth; RDF stays the semantic truth

`GET /api/discourse/obsidian-canvas` has two modes. Without `canvas` it lists
every `.canvas` under `<project>/Verse/02.research_vault` with name,
vault-relative path, node count and edge count. With `canvas` it serves one
parsed layout: node ids, `type`, `x`/`y`/`width`/`height`, edge objects
verbatim, group labels and text/link payloads. The response is uncached
because an Obsidian user may save a canvas while the Studio is open.

File nodes whose note is typed `agent-workflow-node` gain the same
`agent_id`, `model`, `pipeline` and `systemPrompt` the RDF endpoint exposes;
other notes and non-Markdown files keep their spatial position without
becoming chat personas. Missing notes become placeholders. A malformed canvas
is one entry with `error` in the listing and an `ok: false` response when
served directly, so one broken file does not hide the rest.

`src/core/vault/canvas_parser.py` resolves file references against the
research vault, the `Verse` parent, the project root and the canvas's own
folder, and accepts only a result still inside `02.research_vault`. Absolute
paths, `..` escapes, symlinks and null bytes are refused. The parser never
writes a layout back to disk.

### Verification (Step 1)

- 18 parser tests and 12 endpoint tests use real temporary vaults and real
  `.canvas`/Markdown files; no parser doubles.
- A live uvicorn smoke test lists and serves a canvas over real HTTP,
  including an edge and a group, and checks the no-store header plus the
  missing-vault, unknown-canvas, path-escape and malformed-canvas failures.
- The starter canvas
  `04_Workflows/parliamentary_deliberation/party_debate.canvas` in project
  `assembly_deliberation` places the three party personas in one group; the
  live server parses it as 4 nodes and 0 edges.
- Steps 2 (spatial renderer) and 3 (RDF/canvas switcher) are not part of this
  increment.
