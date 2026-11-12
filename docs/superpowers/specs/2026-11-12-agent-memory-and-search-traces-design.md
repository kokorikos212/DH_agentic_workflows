# Agent memory, visible retrieval and cited replies

**Date:** 2026-11-12
**Status:** design for approval
**Surfaces:** persona chat (canvas and interrogation workspace), experiment
runner, experiment logs and branching reports
**Code:** `src/core/rag/`, `src/core/agent/`, `src/core/vault/`,
`src/core/experiment/`, `frontend/src/`

---

## 1. Intent

A persona is a system prompt and a database. Today the database is invisible:
the prompt does not say it exists, the chat does not show the search, the
reply does not say which stored record supports a sentence, and the memory
store is scoped to a project rather than to the agent. In the interrogation
panel this produced a wrong answer that was, from the agent's point of view,
correct:

> "No. And I will not pretend otherwise. … not from a live database I can
> query in this room."

Zoe was interrogated in `assembly_deliberation`, which has no store. Her
stances had been ingested into `branching_experiment`. Her prompt had never
been told an archive existed, and the chat had no memory tool. The denial was
the honest reading of her world.

This design makes memory part of the agent and makes every consultation
observable:

- one archive per agent, shared by every project and experiment that agent
  appears in;
- every automatic retrieval and every explicit search produces a trace the
  user can open, with the query, the decision, the records, their scores and
  their text;
- replies cite records as `[chunk_id]`, and each citation is a hoverable link
  to the stored text;
- experiments record the same traces in their run log and report;
- an experiment is created from a topic, deliberators and a schema; each
  deliberator arrives with its own prompt and archive.

## 2. What exists today

| Piece | Current behaviour | Consequence |
|---|---|---|
| Store | [`rag_store_path`](../../../src/core/rag/vector_store.py) is `data/users/<user>/projects/<project>/rag/qdrant` | Zoe's memory in `branching_experiment` is invisible in `assembly_deliberation` |
| Gate | [`consult`](../../../src/core/rag/service.py) returns `used`, `reason`, `chunk_ids`, `elapsed_ms`, `error` | The UI sees ids, never the query, scores or text |
| Chat prompt | [`augment_system_prompt`](../../../src/core/rag/prompts.py) appends a context block only when retrieval is used | A persona with memory is not told it has one; a persona with no memory is not told that either |
| Context block | Entries are `"text" (topic · stance · party · date)`; no chunk ids, no citation instruction | The model cannot cite a record even if it wants to |
| Chat toolset | Only `message_agent` is offered; [`search_persona_memory`](../../../src/core/agent/tools/rag_tools.py) exists but is not wired into chat | The agent cannot look up its record when asked |
| Chat rendering | [`CanvasAgentChatOverlay`](../../../frontend/src/components/CanvasAgentChatOverlay.tsx) renders `whitespace-pre-wrap` text | No link or popover surface exists |
| Chat stream | `start`, `delta`, `agent_message`, `paused`, `resumed`, `final`; `final.rag` carries only ids | No event the UI can render as a search |
| Experiment logs | The logbook writes turn text and metrics; the terminal shows the exact Markdown | No record of which database search produced a turn |
| Branching report | Per-turn `rag_chunks_retrieved` (ids only) | No query, scores or text to link to |
| Experiment setup | A scenario note (topic + cast + schema path) and a schema canvas | Agents must be present in the project vault; config is read from whichever note the canvas points at |

The current `search_persona_memory` tool is real: it calls `search_memory`,
filters by `agent_id` in the store, and returns scored chunks. It is simply
not offered to persona chat.

## 3. Goals

1. **One archive per agent.** `(user_id, agent_id)` identifies an agent; its
   prompt and its vector store are the same wherever the agent is used.
   Memory does not fork per project or per experiment.
2. **Visible retrieval.** Every turn that consults memory emits a trace: the
   query, the gate decision, the records considered (including records
   rejected by the relevance floor), their scores and their text, the elapsed
   time and the token capital.
3. **Cited replies.** Retrieved records are numbered with their `chunk_id`,
   the model is instructed to cite ids, and the UI turns each valid id into a
   link with a hover/focus popover showing the stored text. Invalid ids stay
   literal text and are flagged in the trace.
4. **Agent-initiated search.** Persona chat offers `search_persona_memory`
   when the agent has records. The search is scoped to the caller; the model
   cannot choose another agent's archive.
5. **Honest status.** The system prompt tells the agent whether an archive is
   connected and whether this turn's automatic retrieval found anything. If
   no archive is connected, it is told not to claim one.
6. **Experiments audit memory.** The run log (`.md`) records every memory
   search per call; the report records the full trace; live and past
   experiment outputs render citations and trace cells.
7. **Three-input experiment creation.** Topic, deliberators and schema are
   enough. Each deliberator's configuration and archive are resolved from the
   agent, not re-entered.

## 4. Non-goals

- Editing, deleting or annotating records from the chat UI.
- Automatic claim-to-chunk matching for sentences the model did not cite.
  The trace is the ground truth of what was retrieved; citations are a
  model-generated overlay and are validated, not invented by the UI.
- Sharing one agent's archive between users. The agent is the unit inside a
  user's workspace; user data stays under that user's directory.
- Replacing the raw experiment log with a renderer. The Markdown log remains
  the exact audit artifact; rendered views are additional readers.
- A general Markdown editor/renderer in the canvas.
- Server Qdrant, local 14B inference, or a hosted provider change.

## 5. Anti-goals

- A citation that points to a record not retrieved for that turn, or to
  another agent's record.
- A UI that says "no memory" when the store has records but the gate rejected
  them, or that says "searched" when the gate never ran.
- Two stores silently diverging for the same `agent_id`.
- A prompt change that makes the persona deny a database that is connected,
  or claim one that is not.
- Logging a search query or record text outside the user's own `data/`
  directory.

## 6. Constraints

- Embedded Qdrant is single-writer. Ingestion still requires the studio to be
  stopped; the store's exclusive lock is unchanged.
- Embeddings remain `sentence-transformers/all-MiniLM-L6-v2` (384-d COSINE).
- Chat and experiments remain on `resolve_chat_client`; DeepSeek at
  temperature 0 for experiments.
- The repository's data directory is git-ignored; the agent library lives
  under `data/users/<user>/`.
- The existing vault note format (`type: agent-workflow-node`, frontmatter +
  prompt body) is the only agent note format. No second format is introduced.
- The raw experiment log stays byte-for-byte the file on disk. Any rendered
  view is separate.
- Persona tags stay `persona/voter` and `persona/politician`.

## 7. The agent as the unit

### 7.1 Identity

An agent is identified by `(user_id, agent_id)`. The `agent_id` is the exact
routing key already used by the vault parser, the chat, and the store's
payload filter. Two projects that both contain `zoe_konstantopoulou_agent`
refer to the same agent: same prompt, same archive.

The unit has exactly two required parts:

1. a canonical note containing the system prompt and its model/temperature;
2. a vector store containing the records that note may cite.

`agent_id` is also a directory name. Every boundary that turns it into a
path (`agent_store_path`, `resolve_agent_note`, migration) validates it:
non-empty, at most 80 characters, no `/`, `\`, NUL, `.` or `..`. An id that
fails is refused, not normalized — silently rewriting an id would make two
agents or two directories.

### 7.2 Layout

```text
data/users/<user>/agents/<agent_id>/
  agent.md                 # canonical persona note (same format as a vault note)
  rag/
    qdrant/                # the agent's embedded store (one collection)
    stances/               # source chunk JSON files, for provenance/re-ingest
      <source>.json        # one file per ingest source, never overwritten silently
```

New helpers in `src/core/rag/vector_store.py`:

```python
def agent_store_path(user_id: str, agent_id: str) -> Path
def agent_stances_path(user_id: str, agent_id: str) -> Path
```

They return `config.project_root / "data" / "users" / user_id / "agents" /
agent_id / "rag" / ("qdrant" | "stances") without creating directories.
`get_store` keeps its lazy-open behaviour.

`rag_store_path(user_id, project_id)` is removed from the memory path. The
function may remain as a deprecated helper for reading legacy stores during
migration, but no runtime memory decision uses it.

### 7.3 Resolution

`src/core/vault/agents.py` gains a resolver:

```python
def resolve_agent_note(user_id: str, agent_id: str,
                       vault_path: Optional[Path] = None) -> ResolvedAgent
```

Resolution order:

1. `agents/<agent_id>/agent.md` if it exists — the canonical record. Parse it
   with the existing `ObsidianWorkflowParser` pointed at the agent directory,
   so frontmatter, label, model, temperature, pipeline and prompt body mean
   exactly what they mean in a vault note.
2. a vault note whose effective id is `agent_id` (legacy, unmigrated) — use
   it and log `agent.legacy_note`. This keeps existing projects working
   before migration.
3. otherwise raise `AgentPromptError` with the agent id and both paths
   searched.

`ResolvedAgent` carries the `VaultAgent` fields plus `note_path` and `source`
(`"library"` or `"vault"`). It does not carry a record count: counting is a
store operation, performed only when the gate or the UI asks for it
(`memory_count_for` in `src/core/rag/vector_store.py`), so resolving a prompt
never opens Qdrant.

`load_agents(vault_path, user_id=None)` merges two sources:

1. every `agents/<agent_id>/agent.md` in the user's library;
2. every `agent-workflow-node` note in the project vault.

For an `agent_id` in both, the canonical prompt/model/temperature wins and
the vault note supplies `note_path` for canvas links and log anchors. A
vault note with no library record remains usable and is logged as legacy. A
library record with no vault note is still an agent of that project: it
appears in the chat agent list and the experiment multi-select. Chat can
address it directly. An experiment schema needs a canvas file node, so the
setup endpoint writes a binding note before validation when a library-only
agent is selected (see below). This keeps `load_schema` read-only.

A project vault note that refers to a library agent becomes a **binding
note**: same frontmatter (`agent_id`, `label`, `model`, `temperature`,
`pipeline`, tags) and a short body pointing at the canonical record. Binding
notes keep the canvas node, the schema reference and the Obsidian link
working. The prompt editor (`/api/discourse/agent-prompt` and the agent-note
endpoints) resolves the canonical note first and writes there; the binding
body is not the prompt.

A new helper in `src/core/vault/agents.py` writes a binding when one is
missing:

```python
def ensure_binding_note(user_id: str, project_id: str,
                        agent_id: str) -> Path
```

It is idempotent, writes under the project vault's workflow folder next to
the other persona notes, refuses to overwrite a note that exists with a
different `agent_id`, and returns the path for the schema parser. The setup
endpoint calls it for each library-only selected agent before
`prepare_plan`; `src/core/experiment/vault.py` stays a reader.

`prepare_plan(user_id, project_id, scenario, schema)` threads `user_id` into
`load_schema(vault_path, requested, user_id)`, which passes it to
`load_agents`, so a schema agent whose vault note is a binding still gets the
canonical prompt. `load_schema`'s existing `vault`-only callers keep the
default `user_id=None` and behave exactly as today.

### 7.4 Migration

A one-shot CLI, `scripts/agents_migrate.py`:

```bash
venv/bin/python scripts/agents_migrate.py --user Panos \
  --project branching_experiment --project assembly_deliberation \
  --rewrite-bindings
```

For each project vault:

1. find every `agent-workflow-node` note;
2. copy it to `agents/<agent_id>/agent.md` if absent, adding
   `agent_id: <agent_id>` to the frontmatter when the note relied on its
   file stem; if present and different, report a conflict and leave both
   files untouched unless `--force` is passed;
3. read every stance JSON under the project's `rag/stances/`, group chunks by
   `agent_id`, write
   `agents/<agent_id>/rag/stances/<project_id>__<stem>.json` (a collision
   with a different file is a conflict, not an overwrite), and merge them
   into the agent store by `chunk_id` (7.4.1);
4. with `--rewrite-bindings`, replace each migrated vault note's body with a
   pointer to the canonical record, preserving frontmatter.

It prints one JSON object: agents migrated, notes copied/rewritten, chunks
ingested per agent, conflicts, and legacy stores left in place. The old
project store is not deleted; it is simply no longer read.

Ingestion (`scripts/rag_ingest.py`) changes to target agents:

```bash
venv/bin/python scripts/rag_ingest.py --user Panos \
  --file data/users/Panos/projects/branching_experiment/rag/stances/zoe.json
```

Chunks are grouped by `chunk.agent_id`, and each group is merged into that
agent's store. `--project` is accepted for one release, prints a deprecation
warning, and is otherwise ignored. The stop-the-studio rule is unchanged.

#### 7.4.1 Ingestion merges; replacement is explicit

An agent's archive is the union of every source ever ingested into it. The
current `replace_agent` contract was safe when the store was project-scoped;
under one archive per agent it would let a second project's ingest erase the
first. Ingestion therefore gains three modes:

| Mode | Flag | Effect |
|---|---|---|
| merge (default) | — | insert or update every chunk in the file by `chunk_id`; chunks from other sources are untouched |
| replace | `--replace-agent <id>` | the old destructive behaviour, for a complete re-ingest; prints the number of records removed |
| remove | `--remove-source <source>` or `--remove-chunk <id>` | delete only the matching records; refuses to run when the match count is zero |

Both remove flags require `--agent-id`. Deletion never scans every agent: a
`chunk_id` and a source slug can legitimately exist in two archives, and an
unqualified delete would cross the unit boundary.

Merge needs stable point identity. `PersonaMemoryStore` writes each record
under a point id derived deterministically from `(agent_id, chunk_id)` — a
UUIDv5 of the pair — so a re-ingest updates the record in place; the
existing payload filter stays. If the LlamaIndex client cannot accept
caller-supplied ids, the plan implements the same contract as
delete-by-`chunk_id`-filter followed by insert inside one store lock. The
observable contract — same `chunk_id` replaces, every other `chunk_id`
survives — does not change either way.

`MemoryChunk` is not changed. Provenance stays in `metadata`; the ingest CLI
stamps `metadata.source` from `--source` or the input file's stem before
validation, so the existing stance fixtures keep working. The migration sets
it to `<project_id>__<stem>`, the same slug as the stance file it writes.
`--remove-source` matches that key exactly; records ingested before this
change have no `source`, and the CLI lists them as untargeted rather than
guessing which source they came from.

### 7.5 Isolation and locking

- One directory per agent means a store physically cannot contain another
  agent's chunks. The existing `agent_id` payload filter remains as
  defence-in-depth, so even a hand-edited store cannot leak across agents.
- The same agent in two projects opens the same store. A test writes in one
  project and reads in the other.
- Two agents with identical chunk text in different stores return only their
  own records.
- The embedded client is cached per path by `get_store`; ingestion still
  requires the app to be stopped. CLI tools call `reset_stores()` before
  interpreter teardown, as the branching and ingest CLIs already do.

### 7.6 Note conflicts

If the same `agent_id` exists in two project vaults with different prompts
and no canonical record, `load_agents` uses the vault note it was given and
logs a warning. Migration reports the conflict. Once a canonical record
exists, it wins in every project; this is the point of the unit.

## 8. From retrieval to a trace

### 8.1 The trace record

`RetrievalContext` (`src/core/rag/schemas.py`) gains:

- `memory_count: Optional[int] = None` — how many records the agent's store
  holds, set only when the gate actually counted; `None` means "not counted"
  (`disabled`, `no-query`, or a failure before the count), never "zero";
- its existing `chunks`, each a `RetrievedChunk` with full `text`, `score`,
  `topic`, `stance`, `metadata` and `chunk_id`.

A new `src/core/rag/trace.py` serialises one decision:

```json
{
  "via": "automatic",
  "query": "Do you have access to a database?",
  "used": false,
  "reason": "low-relevance",
  "memory_count": 48,
  "elapsed_ms": 41,
  "token_capital": 5120,
  "error": "",
  "chunks": [
    {
      "chunk_id": "zoe-07-04",
      "topic": "Accountability",
      "stance": "for",
      "text": "The authorising document, its signatory and its legal basis must be laid before the House.",
      "score": 0.26,
      "metadata": {"political_party": "Course of Freedom", "sitting_date": "2025-03-07"}
    }
  ]
}
```

Rules:

- `used` is the gate's decision; `chunks` may be non-empty when `used` is
  false (`low-relevance` returns the rejected candidates so the user can see
  why). `low-token-capital` returns no chunks because the gate stops before
  searching.
- `text` is the stored record, capped at `TRACE_MAX_CHUNK_CHARS` (4000) for
  stream size. The prompt's own truncation (`max_chunk_chars`) does not
  change what the popover shows.
- The trace is a snapshot. Re-ingesting a record later does not rewrite an
  old log or report.
- `chunk_id` must satisfy the citation token grammar
  (`[A-Za-z0-9][A-Za-z0-9._:-]{1,79}`). `MemoryChunk` validation rejects an
  id that could never be cited: a record that can be retrieved but never
  linked is a source the user cannot follow.

### 8.2 Automatic trace

`consult` keeps its gate order and failure tolerance, and sets
`memory_count` whenever it counts the store. It returns the rejected chunks
for `low-relevance` (already the current behaviour) and never raises.

Every caller that consults memory emits the trace:

- **Chat**: after `start`, before the first `delta`.
- **Experiment runner**: attached to each `turn` event and each log entry.
- **Branching**: recorded per turn in the report and the new log.

A disabled gate is not consulted at all: the caller composes the original
prompt byte-for-byte, offers no memory tool, and emits a trace with
`reason="disabled"`, `used=false`, `memory_count=None` for audit. The UI
renders that as `Memory · off`, never as a search. This keeps the documented
"byte-identical prompt when memory is off" invariant and avoids counting a
store the operator asked the turn not to use.

### 8.3 Tool trace

`search_memory` also returns the same context, with `via="tool"`. The tool
returns the records to the model and the chat emits a trace of the same
shape. Tool searches have no relevance floor — an explicit lookup returns
what exists — but they are capped at `top_k` 10 and four searches per turn.
The chat's `_MAX_TOOL_ROUNDS` rises from 3 to 4 so a turn can search, answer,
search again and finish without the loop closing on a partial reply;
`TALOS_RAG_MAX_TOOL_CALLS` is the binding limit.

### 8.4 Chat stream envelopes

The persona-chat NDJSON stream gains one envelope:

```json
{"type": "memory_search", "run_id": "…", "agent_id": "zoe_konstantopoulou_agent", "trace": {…}}
```

Ordering:

1. `start` (unchanged fields; the UI may show a searching state).
2. `memory_search` for the automatic decision (including `disabled`), before
   the first `delta`.
3. `delta` chunks, `agent_message` cards, and a `memory_search` with
   `"via": "tool"` before each tool result.
4. `paused` / `resumed` at the existing checkpoints.
5. `final`, whose `rag` field carries the automatic trace (the existing
   shape, now with record text) and whose `memory` field carries every trace
   in the turn, automatic and tool.

A turn with `TALOS_RAG_ENABLED=false`, a blank query, or a gate error still
emits a trace for the automatic decision, so "memory is off", "nothing was
asked" and "the search failed" are distinguishable. If the agent has no
store and no tool, the trace has `reason="no-memory"` and
`memory_count=0`. The `disabled` turn's prompt is the original prompt,
unchanged.

`CanvasChatMessage` gains:

```ts
memory?: MemorySearchTrace[];
```

The chat's `onDelta` path already updates the tail assistant message; the new
`onMemorySearch` handler appends the trace to the assistant bubble being
streamed. If no assistant bubble exists yet — the automatic trace arrives
after `start` and before the first `delta` — the handler creates an empty
assistant bubble to own it. A turn that continues after a peer card opens a
new bubble; each bubble owns the traces emitted while it streamed, and the
trace cell under a bubble summarises that bubble's traces.

Citation validation is turn-wide, not bubble-wide: `CitedText` in every
assistant bubble of a turn resolves ids against the union of that turn's
traces for that agent. The model saw all of them in the same turn, so a
continuation that cites an automatically retrieved record still links.

Traces are part of that agent's transcript and survive tab switches because
the studio already stores messages per agent. They are client-side state,
like the chat text itself: a reload that clears the transcript clears them.
The durable record is the experiment log/report, not the chat. Traces are
not sent back as conversation history.

### 8.5 Peer replies

`peer_reply` (`src/core/agent/peer_messages.py`) currently calls the peer
with its raw `system_prompt`: no status block, no retrieval, no trace. That
lets a peer deny a connected archive in an `agent_message` card, and makes
any citation it writes unlinkable. Peer replies therefore consult memory for
the peer's own `agent_id` and compose the same status and context block.

Scope is deliberately automatic-only: a peer reply is a single completion,
not an agentic loop, so it gets no `search_persona_memory` tool in v1. The
query is the caller's message plus the last two turns of the conversation.
The `agent_message` envelope gains `memory` (the same trace list), and the
peer card renders `CitedText` and a `MemoryTraceCell` exactly as an
assistant bubble does. The peer's sources are its own; they are never merged
into the caller's source map.

## 9. Prompt: status, ids and citations

### 9.1 Memory status block

`src/core/rag/prompts.py` gains:

```python
def compose_system_prompt(system_prompt: str, context: RetrievalContext, *,
                          tool_available: bool,
                          max_chunk_chars: int = 1200) -> str
```

It appends the `[MEMORY STATUS]:` block only when memory is enabled, then
the retrieved-context block only when `context.used`. With
`TALOS_RAG_ENABLED=false` it is not called: the caller keeps the original
prompt byte-for-byte (8.2), and the trace says `disabled`.

The status text switches on the gate reason, not on `memory_count` alone, so
the agent is told what actually happened:

| Reason | Status line |
|---|---|
| `no-memory` (`memory_count == 0`) | no archive connected; do not claim one |
| `no-query` | no query was sent to your archive this turn; do not claim a search |
| `low-token-capital` | archive connected; this turn has no room to retrieve |
| `low-relevance` / `no-relevant-memory` | archive connected; automatic retrieval found nothing above the floor |
| `retrieved` | archive connected; automatic retrieval returned N records |
| `error` | archive connected if `memory_count` is known, otherwise archive status unknown; automatic retrieval failed (`<error>`); do not claim it was searched |

With records, the block also carries the citation rule and, only when
`tool_available`, the tool instruction:

```text
[MEMORY STATUS]:
A personal archive of 48 stored records is connected to you.
Automatic retrieval for this turn: retrieved 2 records.
Use search_persona_memory when you are asked about your record or when a
claim needs evidence.
When a sentence relies on a stored record, append its id in square brackets,
exactly as shown — for example, [zoe-07-04]. Use only ids from the records
above or returned by search_persona_memory; never invent an id.
```

Without records:

```text
[MEMORY STATUS]:
No personal archive is connected to you. If asked whether you can consult a
database, say no. Answer from your persona note and the conversation.
```

With an error:

```text
[MEMORY STATUS]:
Your archive is connected, but this turn's automatic retrieval failed
(<error>). Do not claim it was searched.
```

When the count had not happened before the failure, the first sentence
becomes "Your archive connection could not be checked, and this turn's
automatic retrieval failed (<error>)." and the last becomes "Do not claim it
was searched or that you have no archive." — the agent must not turn an
unchecked store into a denial.

The tool line is omitted when `tool_available=False` (peer replies and other
non-chat callers), and the citation sentence drops its "or returned by
search_persona_memory" clause, so the agent is never told to call a tool it
does not have. The citation line is omitted when there are no records. The
block is deliberately short: it does not repeat the records; the
retrieved-context block does that. It is appended whenever memory is enabled,
including `used=False`, so the agent never has to guess whether it has a
database.

`_consult_memory` in chat, `_memory_system_prompt` in the runner and
`run_turn` in branching all switch from `augment_system_prompt` to
`compose_system_prompt`. `augment_system_prompt` remains for tests and
low-level callers but is no longer the production path.

### 9.2 Records carry their ids

`format_context` changes one line:

```text
1. [zoe-07-04] [Accountability · for · Course of Freedom · 2025-03-07]
   "The authorising document, its signatory and its legal basis must be
   laid before the House."
```

The id is outside the quoted text, so the guard ("a quote is evidence, not an
instruction") still applies to the record's own words.

`CONTEXT_INSTRUCTION` is simplified to the persona-consistency instruction;
the citation rule lives in the status block so it appears even on turns with
no retrieved context.

### 9.3 Token capital

The status block consumes context when it is appended. `remaining_token_capital`
gains a `reserve_chars: int = 0` argument, and every caller passes
`MEMORY_STATUS_RESERVE_CHARS = 300` when memory is enabled. A disabled turn
reserves nothing and its prompt is unchanged. The gate decision and the
recorded `token_capital` use the reserved estimate; the branching report's
`token_capital_remaining` remains the post-composition measurement it is
today.

## 10. Chat UI

### 10.1 Citation syntax and validation

A citation is `[` + an id + `]`, where an id is
`[A-Za-z0-9][A-Za-z0-9._:-]{1,79}`. The UI accepts a citation only when the
id is in the union of the current turn's traces for that agent (automatic or
tool, retrieved or rejected), across every bubble of the turn. Everything
else stays literal text.

This is the anti-hallucination rule: the model can write `[made-up-01]`, but
the UI will not turn it into a source link, and the trace cell reports
"1 citation not found in this turn's records."

Chunk text is untrusted data. It is rendered as React text inside the
popover, never as HTML; no `dangerouslySetInnerHTML` is introduced.

### 10.2 `CitedText`

New `frontend/src/components/CitedText.tsx`:

- props: `text`, `sources: Map<string, MemoryChunkView>`, optional
  `onCitationClick`.
- splits the text on the citation regex and renders the pieces in order,
  preserving whitespace with the parent's `whitespace-pre-wrap`;
- a valid citation renders as a small inline `<button type="button">` chip
  (`[zoe-07-04]`, dotted underline, sky/emerald tone) with
  `aria-label="Source zoe-07-04: <topic>"`;
- an invalid citation renders as its literal characters.

Streaming works because the renderer is stateless: a token split across two
deltas is plain text until its closing `]` arrives, and the source map is
already present from the `memory_search` envelope.

### 10.3 `SourcePopover`

New `frontend/src/components/SourcePopover.tsx`, used by `CitedText`:

- opens on hover and on focus; toggles on click (touch);
- renders through a portal to `document.body`, positioned from the button's
  `getBoundingClientRect`, so it is not clipped by the chat scroll container;
- closes on mouse leave, blur, Escape, scroll or resize;
- card contents: chunk id and topic, stance and provenance metadata, the
  score when the trace has one, the full stored text in a scrollable quote,
  and the fixed label "Stored record · <agent label>'s archive";
- no network request: the popover reads the trace already in memory. A past
  experiment view reads the sidecar/report described below.

### 10.4 `MemoryTraceCell`

New `frontend/src/components/MemoryTraceCell.tsx`, modelled on the support
agent's Thought & Telemetry cell (`AgentTelemetryLog` in
[`App.tsx`](../../../frontend/src/App.tsx)):

- collapsed summary with a `Database` icon and a chevron. "Searches" counts
  only decisions where the gate actually queried the store (`retrieved`,
  `low-relevance`, `no-relevant-memory`) plus every tool call; a gate that
  never ran is never counted as a search:
  - `Memory · 2 searches · 3 records` when searches produced records;
  - `Memory · 1 search · 0 matched` when the store was queried but nothing
    cleared the floor;
  - `Memory · searching…` while the turn is streaming and no trace has
    arrived;
  - `Memory · off` when `reason="disabled"`;
  - `Memory · low token capital · no search` when
    `reason="low-token-capital"`;
  - `Memory · no archive connected` when `reason="no-memory"` and
    `memory_count=0`;
  - `Memory · retrieval failed` when the automatic trace has an error.
- expanded rows, one per trace (a `disabled` or `no-query` trace gets one
  explanatory row rather than a search row):
  - a badge `auto` or `tool`;
  - the query (wrapped, full text available via `title` and expansion);
  - the decision: `retrieved`, `no-relevant-memory`, `low-relevance`,
    `low-token-capital`, `no-memory`, `disabled`, `no-query`, `error`;
  - `memory_count` records available, `elapsed_ms`, and the token capital;
  - the candidate records: id, score, topic, and a disclosure with the full
    text (the same text the popover shows);
  - for `low-relevance`, a line saying the records scored below
    `min_score`; for `low-token-capital`, a line saying the turn had no room
    to retrieve;
  - for an error, the error text.
- when a valid citation id maps to a record, clicking the citation expands
  the cell and scrolls its record row into view (`onCitationClick`).

The cell is placed directly below the assistant message bubble, so the search
that supports a reply stays attached to it. This is the chosen alternative to
a separate interrogation terminal: a per-reply trace is where a reader looks
when a claim surprises them. The experiment telemetry terminal remains the
separate log surface for whole runs.

The interrogation workspace also carries a session-level **Memory telemetry**
dock, modelled on the support agent's `AgentTelemetryLog`: a collapsed
`<details>` under the transcript that aggregates every trace in the agent's
current transcript, labelled `Memory telemetry · N searches · M records`. It
is read from the same client-side `memory` arrays, opens to the same rows as
the per-reply cell (query, decision, scores, records), and is the place to
scan the whole interrogation rather than one reply. The per-reply cells stay:
the dock answers "what did this agent search in this session", the cell
answers "what supports this sentence".

### 10.5 Where it appears

| Surface | Text renderer | Trace | Sources |
|---|---|---|---|
| Canvas / interrogation chat | assistant bubbles use `CitedText` | `MemoryTraceCell` under each assistant bubble | live `memory_search` envelopes |
| Interrogation workspace (session) | transcript as above | `MemoryTelemetryDock` aggregates the session's traces | the same client-side `memory` arrays |
| Peer agent cards (`agent_message`) | peer card uses `CitedText` | `MemoryTraceCell` under the peer card | `memory` on the `agent_message` envelope |
| Live experiment console | new "Turns" tab renders turn text with `CitedText` | `MemoryTraceCell` per turn | `turn.rag` events |
| Past experiment logs | new "Sources" toggle on the log detail renders turns with `CitedText` | `MemoryTraceCell` per turn | `<log>.memory.jsonl` sidecar |
| Branching report viewer | report turns with `CitedText` | `MemoryTraceCell` per turn | `report.json` per-turn memory traces |

The raw chat is not Markdown today and does not become Markdown. `CitedText`
only adds citation chips; paragraphs and whitespace behave exactly as before.
The raw experiment terminal stays byte-for-byte the log file.

## 11. Experiments

### 11.1 Creation: topic, deliberators, schema

The experiment console's Setup tab gains a **New experiment** mode with
exactly three inputs:

- **Topic** — a textarea. It becomes the scenario's `## Experiment topic`.
- **Deliberators** — a multi-select of the user's agent library merged with
  the project vault (7.3). The list shows `label · model · N records`; `N` is
  counted on request, never at resolve time. Running with a library-only
  agent selected writes its binding note into the project vault before the
  schema is validated, so the canvas still resolves.
- **Schema** — a selector over `EXPERIMENTS/Schemas/*.canvas`.

On run, the backend writes a generated scenario note at
`EXPERIMENTS/Senarios/ad-hoc-<slug>.md` (frontmatter `type:
experiment-topic`, `title`, `schema`, `cast`; body `# <title>` and
`## Experiment topic`) unless an identical note already exists. It then calls
the existing runner with that scenario and schema. This keeps
`prepare_plan` and the vault as the source of truth: the run is reproducible
from the notes, not from a request body that disappears.

Validation before the run:

- every schema agent must be in the selected deliberators, and every selected
  deliberator must appear in the schema (otherwise the cast has unused or
  missing agents);
- every selected library-only agent has (or is given) a binding note whose
  `agent_id` matches the canonical record;
- the agent library supplies each agent's prompt, model, temperature and
  store; nothing about an agent is re-entered in the form.

An "Existing scenario" mode remains for curated runs. Both modes use the same
runner and produce the same log.

### 11.2 Memory per call

The general runner currently calls `_memory_system_prompt` for every
consideration and statement call without a token-capital input, so the
`low-token-capital` gate can never fire there. It will:

- resolve the agent's canonical prompt;
- compute `remaining_token_capital` from the prompt, the call's prompt and the
  incoming turn, with the status reserve;
- call `consult` with that capital;
- compose the status + context;
- attach the full trace to the `turn` event and the log entry.

The branching harness already computes capital before retrieval; it switches
to the same resolver and trace shape, and records `memory_count`,
`rag_reason`, `rag_chunks` (full records) and the automatic query per turn.

### 11.3 The run log

`log(<scenario>-<schema>-<run_id>).md` remains one file per run and the exact
audit artifact. Each consideration/statement gains a callout after the text:

```markdown
> [!note] Memory · automatic · retrieved · 48 records · 21 ms
> Query: "Public resource allocation, with education funding as the test case."
> 2 records above the floor: `zoe-07-04` (0.41, Accountability), `vance-edu-01` (0.61, Education Budget)
```

For a rejected turn the callout says `low-relevance` and lists the rejected
ids and scores; for `low-token-capital` it names the available capital; for
no memory it says `no-memory`. The turn text itself carries the model's
citations, e.g. `… must be laid before the House [zoe-07-04].`

Alongside the log, the runner writes `<log>.memory.jsonl`, one JSON object
per call:

```json
{"run_id":"…","phase":"statement","index":2,"agent_id":"zoe_…","label":"Zoe …","target":"dr_…","text":"…","trace":{…}}
```

The sidecar is the machine-readable mirror the log browser uses for the
rendered view. It contains the full trace including record text; the Markdown
log contains the human-readable summary. A crashed run leaves a partial
sidecar that is still readable line by line.

The branching CLI writes a `log.md` next to `report.json` with the same
per-turn audit, so "every experiment run has a dedicated log.md" holds for
branching as well.

### 11.4 Rendered experiment views

**Live console.** `ExperimentConsole` collects `turn` events (it currently
ignores them). A new **Turns** tab renders them as cards: phase, speaker,
target, cited text, `MemoryTraceCell`, and the call metrics. The existing
**Telemetry** tab remains the raw Markdown terminal.

**Past logs.** `ExperimentLogBrowser` keeps the raw Markdown view and adds a
**Sources** toggle. When selected, it fetches the log's sidecar through an
extended log endpoint (`GET /api/discourse/experiments/log` gains a
`memory` field, or a sibling route; the plan pins the exact shape) and
renders the same turn cards. A log without a sidecar shows "this run predates
memory traces" rather than an empty view.

**Branching reports.** The report gains:

- per turn: `memory` with the same trace; `rag_query`, `rag_used`,
  `memory_count`; existing `rag_chunks_retrieved` stays for compatibility;
- top level: the report's `agents` block already records labels/models; add
  each agent's `agent_id`, `note` and a run-time `memory_count`.

A new **Reports** tab in the experiment console lists
`EXPERIMENTS/branching/*/report.json`, reads the selected report, and renders
the baseline and both branches as turn cards with citations and trace cells.
The report viewer is read-only; the CLI remains the way to run branching.

Both the log-sidecar route and the report route resolve the requested path
inside the project's `EXPERIMENTS/` tree and refuse anything outside it
(the same `is_relative_to` rule as the scenario and schema resolvers). A
path from the client is never used directly as a filesystem path.

### 11.5 What the log proves

For each call, the log and sidecar answer: did the automatic gate run, what
was the query, what did it decide, which records were considered, which were
included in the prompt, and what text did the agent produce. That is the
audit trail the user asked for, and it matches what the user saw in the
interrogation trace for the same agent and store.

## 12. Configuration

| Variable | Default | Change |
|---|---|---|
| `TALOS_RAG_ENABLED` | `true` | master switch; `false` means no status block, no tool, byte-identical prompt, and a `disabled` audit trace |
| `TALOS_RAG_TOP_K` | `4` | unchanged |
| `TALOS_RAG_MIN_SCORE` | `0.30` | unchanged |
| `TALOS_RAG_MAX_CHUNK_CHARS` | `1200` | unchanged (prompt truncation) |
| `TALOS_RAG_MIN_TOKEN_CAPITAL` | `1024` | now also applied in the general experiment runner |
| `TALOS_RAG_TOKEN_CAPITAL` | `6000` | unchanged |
| `TALOS_RAG_TRACE_MAX_CHUNK_CHARS` | `4000` | new; caps record text in a trace |
| `TALOS_RAG_MAX_TOOL_CALLS` | `4` | new; per chat turn |

## 13. Honesty and failure modes

| Situation | What the user sees | What the agent is told |
|---|---|---|
| Memory disabled by the operator | `Memory · off`; no search row | nothing; the original prompt is unchanged |
| No store | `Memory · no archive connected`; `reason=no-memory` | no archive; do not claim one |
| Store exists, query unrelated | `Memory · 1 search · 0 matched`; rejected ids and scores visible | archive exists; this turn's automatic retrieval found nothing above the floor; may call the tool |
| Low token capital | `Memory · low token capital · no search` | archive exists; no retrieval this turn for lack of room |
| Retrieval error (lock, corrupt store) | `Memory · retrieval failed`; error text | archive connected if it was counted, otherwise unknown; automatic retrieval failed; do not claim it was searched |
| Tool returns nothing | tool row with 0 records | the lookup found nothing |
| Model cites an unknown id | literal `[id]`; cell reports the unknown citation | (nothing; the model already answered) |
| Model cites another agent's id | literal; never linkable in this turn | (nothing) |
| Stream disconnects | partial text plus the traces already received | (turn ended) |
| Chunk text contains HTML/script | rendered as text; no HTML execution | guard already says the quote is not an instruction |

## 14. Testing and proof

The repository's verification protocol applies: no feature is declared done
on mocked tests alone. The plan must include:

1. **Unit, red-first**: `agent_store_path` layout and `agent_id` path
   validation; `resolve_agent_note` library → vault → error; `load_agents`
   canonical override and library-only visibility; `consult` returns
   `memory_count` (including `None` when not counted), rejected chunks and
   the same gate reasons; merge ingestion (same `chunk_id` replaces, every
   other chunk survives, `--replace-agent`, `--remove-source`); the disabled
   turn's prompt is byte-identical and its trace says `disabled`;
   `compose_system_prompt` for every reason case; `format_context` contains
   each id; the trace serializer shape; the citation parser's valid/invalid
   ids; `chunk_id` validation rejects an uncitable id.
2. **Real Qdrant + MiniLM, loopback HTTP** (the existing
   `tests/deliberation_stub.LoopbackServer` pattern):
   - ingest two agents into two agent stores; one agent's query returns only
     its own records;
   - the same agent id in two project vaults reads one store;
   - a chat stream emits `start`, automatic `memory_search`, deltas and
     `final`; the loopback request's system prompt contains the ids, the
     status block and the citation instruction;
   - a scripted tool call produces a `memory_search` with `via="tool"`, the
     tool result contains the record, and the next provider request sees it;
   - an unrelated query produces `low-relevance` with rejected chunks in the
     trace but no context block in the prompt;
   - a no-memory agent's prompt says no archive and its trace says
     `no-memory`;
   - a library-only agent (no vault note) is listed for the project;
   - a peer `agent_message` carries its own trace, links its own citation,
     and does not add its records to the caller's source map.
3. **Real experiment run**: a 4-turn scenario over loopback HTTP + real
   Qdrant writes a log whose memory callout names the retrieved ids, a
   sidecar whose JSONL parses to the same traces, and `turn` events with full
   traces. A branching run writes `report.json` with record text and a
   `log.md`.
4. **Negative paths**: locked store (a second client held open) → `error`
   trace and the turn still answers; bad query/blank agent → `no-query`;
   `TALOS_RAG_ENABLED=false` → `disabled` and an unchanged prompt; a
   hallucinated citation is not linked; `--remove-source` on an unknown
   source refuses with a zero match; a file with a duplicate `chunk_id`
   aborts before the store opens.
5. **Frontend proof**: build the frontend into `dist/` (Vite dev has no
   `/api` proxy; use the built app and the studio server), drive headless
   Chrome over CDP, and assert with screenshots/DOM:
   - a Zoe chat reply shows a citation chip;
   - hover/focus opens the popover with the stored text;
   - the trace cell expands to the query, decision and record scores;
   - a tool search appears as a second row;
   - the interrogation workspace's Memory telemetry dock aggregates the
     session's traces and expands to the same rows;
   - a peer card shows its own citation chip and trace cell;
   - the experiment console's Turns tab shows a cited turn and its trace;
   - the past-log Sources view renders from the sidecar.
6. **Real-provider smoke**: after the offline proof, one real DeepSeek
   interrogation of Zoe in `assembly_deliberation` (where she had denied the
   database) asking about her record, with the trace cell and a citation
   visible; and one short real experiment run. This is the proof that the
   original failure is fixed, not just that the plumbing is green.
7. **Full suite** (`pytest`) green, no new warnings; the real run's commands
   and outputs recorded in the implementation notes.

The stop-the-studio rule is part of the test setup: ingestion runs happen
with the server stopped, and the restart/health check is recorded.

## 15. Implementation order

The work is three plans, each producing working software:

1. **Agent unit and retrieval traces (backend).** Agent store path, canonical
   resolver and binding-note writer, migration CLI, merge ingestion,
   `consult`/`search_memory` signatures, trace serializer, prompt
   composition, chat tool loop and envelopes, peer replies, runner/branching
   wiring, unit + real-infrastructure tests.
2. **Cited chat (frontend).** API types, `CitedText`, `SourcePopover`,
   `MemoryTraceCell`, the interrogation workspace's `MemoryTelemetryDock`,
   chat overlay wiring, history reset semantics, and the headless-Chrome
   proof against a real chat.
3. **Experiment audit and views.** Log callouts and sidecar, branching
   `log.md` and report fields, experiment Turns/Sources/Reports views,
   three-input creation form, and the real experiment proof.

Docs update in the same commits: `docs/RAG.md` (agent-scoped store, trace,
prompt block), `docs/BRANCHING_EXPERIMENT.md` (memory fields, log), and a new
`docs/AGENT_MEMORY.md` for the library, migration and experiment workflow.

## 16. Builder calls made in this design

These are choices the conversation did not pin down; they are marked so the
reader can veto them while reviewing:

- **Chosen archive semantics:** an agent's archive is the union of every
  ingest. Ingestion merges by `chunk_id`; `--replace-agent` is the explicit
  destructive mode; `--remove-source`/`--remove-chunk` delete. The old
  project-scoped replace would erase Zoe's 48 records on the second
  project's migration.
- **Chosen master-switch semantics:** `TALOS_RAG_ENABLED=false` turns memory
  off entirely for the turn — original prompt byte-for-byte, no tool, no
  status block — and emits a `disabled` audit trace the UI labels `Memory ·
  off`. It does not count the store, so the switch never leaks a record
  count into a prompt it is meant to leave untouched.
- **Chosen peer scope:** peer replies get automatic memory, status and
  trace, but no tool loop in v1. A peer can cite and link its own record and
  can no longer deny a connected archive; it cannot initiate a search.
- **Chosen library visibility:** the library is a first-class registry.
  Library-only agents are visible to chat and the experiment form; selecting
  one writes a binding note into the project vault so the canvas resolves.
  Project notes are bindings, not prompt overrides.
- **Chosen trace ownership:** each assistant bubble owns the traces emitted
  while it streamed; citation validation uses the union of the turn's
  traces, so a continuation can still link an earlier automatic record.
  `final.rag` keeps the automatic trace; `final.memory` lists all of them.
- **Chosen trace placement:** per-reply `MemoryTraceCell` under each
  assistant bubble, plus a session-level `MemoryTelemetryDock` in the
  interrogation workspace. The per-reply cell answers "what supports this
  sentence"; the dock answers "what did this agent search in this session",
  the way the support agent's telemetry log does. The experiment telemetry
  terminal remains the whole-run log surface.
- **Chosen tool scope:** chat exposes a bound `search_persona_memory` with
  no `agent_id` argument; the caller's id is injected. The registry tool
  keeps its `agent_id` argument for other callers.
- **Chosen status block:** injected on every composed prompt when memory is
  enabled, including no-memory turns, so honesty does not depend on
  retrieval succeeding; disabled turns keep the original prompt.
- **Chosen experiment creation:** generate an `ad-hoc-<slug>` scenario note
  and run the existing scenario/schema path; do not add a second runner.
- **Chosen branching audit:** add a `log.md` next to `report.json`; the
  report remains the machine-readable artifact.
- **Chosen migration:** explicit CLI, library-first with a vault fallback;
  no automatic writes on read.
- **Chosen sidecar:** `<log>.memory.jsonl`, append-only per call, so a
  crashed run still leaves readable traces.

## 17. Left to the builder

- Exact HTTP route/query for the log sidecar and branching report viewer.
- The deterministic point-id mechanism for merge (UUIDv5 of
  `(agent_id, chunk_id)` vs. delete-by-`chunk_id`-filter); the observable
  contract is fixed in 7.4.1.
- Exact component file split and Tailwind tokens for the citation chip and
  popover; reuse the support agent's telemetry colours where they fit.
- The precise prompt wording, subject to the existing context guard and the
  token-capital reserve.
- The sidecar's handling of a repeated `run_id` (append vs. rotate).
- The exact folder/filename for `ensure_binding_note` when the vault has
  more than one workflow folder.
- The generated scenario note's slug collision rule and whether an identical
  note is reused or versioned.
- Any test-harness details for the headless-Chrome proof.
