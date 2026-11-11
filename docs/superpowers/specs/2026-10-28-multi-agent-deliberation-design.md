# Multi-Agent Deliberation Monitor — Design

**Date:** 2026-10-28
**Status:** Proposed; builder check complete; awaiting user approval
**Scope:** `src/core/deliberation/`, `src/core/vault/parser.py`,
`src/core/vault/canvas_parser.py`, `src/routers/deliberation.py`,
`app.py`, `frontend/src/api.ts`,
`frontend/src/components/WorkflowStudio.tsx`,
`frontend/src/components/DeliberationMonitor.tsx`, `tests/`, and the
`Panos/assembly_deliberation` Obsidian vault.

---

## 1. Intent

A user writes personas as Obsidian notes and an ordering as a Markdown table.
They press **Start**. The personas then hold a multi-turn deliberation: each
one speaks in turn, every one reads every earlier public turn, every one keeps
a private log of how the growing argument looks from its own position, and the
public result accumulates as a readable canvas plus a transcript and an RDF
graph.

The canvas is the visible argument. It is not the scheduler and it is not the
only memory. The scheme table decides who speaks next. The engine keeps one
persistent chat per persona for the whole run. The public canvas and each
persona's private log are two projections of what that persona has seen.

The feature must answer, live:

1. Whose turn is it, and what is the scheme asking that persona to do?
2. What did they say, which earlier claims did they answer, and with what
   relation?
3. Did every other persona observe the new turn and update its private log?
4. What does the argument look like as a graph now?
5. Did every reply respect the configured character ceiling?

## 2. Relationship To The Supplied Directive

The supplied directive is the architectural basis. Five points are adapted to
the codebase and to the user's later clarifications. Each adaptation is a
deliberate call, not an omission.

| Directive | This design | Why |
|---|---|---|
| Load `persona_definitions.md` | Load individual `agent-workflow-node` notes through `ObsidianWorkflowParser` | The user made the parser the single authoritative loader; `persona_definitions.md` is an incomplete, un-frontmattered draft and stays untouched. |
| Pass every turn through `build_discourse_graph` to extract triples | Write the turn's already-structured JSON directly as RDF | `build_discourse_graph` is a batch corpus-to-graph synthesizer with model extraction, repair and fallback passes. Per turn it would add a paid call, be nondeterministic, and could rewrite earlier nodes. A turn already declares its claim, targets and relation. |
| Append turns to `template.canvas.json` | Write a new `conversation.canvas` inside a per-run folder | The template is the authored visual reference. Overwriting it destroys the example and makes reruns destructive. |
| Post each update to `/api/discourse/canvas-update` | Stream turn events over the run's NDJSON response; the browser re-reads the generated canvas through the existing canvas endpoint | There is no `canvas-update` endpoint, and the canvas file is already the durable source. One stream carries both progress and the path to the file. |
| Re-inject the raw global transcript on every turn | Persistent per-persona chat history, plus a structured public-graph projection and the persona's private log in each prompt | The persistent chat is the memory. The structured projection grounds the agent in the graph; the raw corpus is not re-sent. The graph projection is still complete, so every prior public turn is considered. |

The directive's private `personal_obsidian_logs.md`, dual observer/speaker
states, primary topic node, allowed edge semantics and hard character ceiling
are kept.

## 3. Goals

- Run a deliberation defined by one Markdown scheme table, with one persistent
  chat session per persona for the entire run.
- Give every passive persona a model-produced private observation of every
  public turn, persisted in its own `personal_obsidian_logs.md`.
- Make every active turn respond to the public graph, not merely to the
  immediately previous speaker.
- Produce three deterministic public artifacts per run: a `.canvas`, a
  Markdown transcript and a Turtle graph. Produce one private log per persona.
- Enforce an adjustable maximum response length, default 100 characters,
  with no untracked over-limit output.
- Make three operational edge cases explicit per-run settings with safe
  defaults: which agents observe (scheme speakers or the whole vault), what a
  dropped viewer does (stop or continue in the background), and how incomplete
  provider token usage is reported (strict null totals or a marked partial
  sum).
- Record where the run's wall-clock time went: setup, each model call, each
  retry, validation, artifact commit, the parallel observer phase, teardown,
  and the total. Expose the same numbers in the stream, in `timings.json`, in
  `run.json` and in the monitor.
- Provide an efficiency tool: a repeatable benchmark runner that reports
  wall-clock, active-model time, observer parallelism, provider calls, tokens
  when the provider returns usage, and throughput. The benchmark must run
  against the real engine, real files and a real OpenAI-compatible endpoint.
- Stream enough progress for the Workflow Studio to show the current turn, the
  turn's graph attachments and the live canvas.
- Fail deliberately: invalid schemes, missing personas, missing keys, malformed
  model JSON and unwritable artifacts must produce a clear final error, never
  a fabricated successful run.

## 4. Non-Goals

- Pause/resume a deliberation mid-turn. **Stop** is supported; it takes effect
  at the next safe checkpoint. Token-level pause is not.
- Continuing or resuming a run after the server process exits.
- Editing schemes or persona notes from the monitor. Obsidian remains the
  editor.
- Showing private persona logs in the browser. They are files for the user's
  own Obsidian vault; the public UI shows only that observations happened.
- Choosing the topic automatically. The user supplies it.
- Multiple simultaneous runs controlled by one monitor instance. Start is
  disabled while that monitor has an active run. A run kept alive by
  `on_disconnect: "continue"` is already detached from its viewer; the monitor
  does not list or resume it.
- Reattaching a browser to a background run or replaying its events after a
  disconnect. The artifacts on disk are the durable record.
- Replacing or modifying `build_discourse_graph`.
- Using the canvas as the execution scheduler. The scheme is the scheduler.
- Cost estimation or provider pricing. Timings record tokens and milliseconds;
  they do not turn those into money.
- A cross-model quality leaderboard. The benchmark compares repeated runs of
  the same configuration; it is a stopwatch, not an evaluator of argument
  quality.
- A persistent timing database or historical dashboard. Each run writes its
  own report; comparing runs is left to the user and the benchmark script.

## 5. Anti-Goals

The following outcomes count as failure even if the run appears to finish:

- A passive persona is skipped, or its private log is a copy of the public
  transcript rather than its own stance.
- An active prompt contains only the previous turn, or silently truncates the
  public graph to the last N turns.
- A response over the ceiling is written to the canvas without a recorded
  truncation.
- The canvas, transcript and Turtle graph disagree about a turn or an edge.
- A model failure is hidden by a canned reply, or a run is reported as
  successful when no model was called.
- The existing `template.canvas`, the persona notes, or the scheme note are
  mutated by a run.
- The verification is a monkeypatched OpenAI client rather than a real
  loopback HTTP server and real files on disk.

## 6. What Already Exists

- `ObsidianWorkflowParser` scans `<project>/Verse/02.research_vault` for notes
  typed `agent-workflow-node`, emits `label`, `pipeline`, `model`,
  `temperature`, `stage`, `systemPrompt`, and `outputs`/`inputs` edges.
- `load_agent(vault_path, agent_id)` returns one `VaultAgent` by exact agent
  id. The agent id defaults to the note's file stem.
- `ObsidianCanvasParser` reads `.canvas` JSON, joins file nodes to notes, and
  preserves text nodes, positions and edges. It is read-only.
- `GET /api/discourse/workflow-graph` and
  `GET /api/discourse/obsidian-canvas` expose the vault projections.
- `stream_canvas_agent_response()` in
  `src/core/agent/persona_chat.py` is the single-persona chat transport and
  owns the saved-provider-key resolution.
- `WorkflowStudio` already renders both the RDF projection and the native
  spatial canvas, with a selection inspector and fullscreen stage.
- `src/core/discourse_graph/ontology.py` already defines IBIS, AIF, SKOS,
  schema.org and TALOS namespaces and a prefix binder.
- `src/core/agent/telemetry.py` already records monotonic elapsed milliseconds
  per agent event and fans a trace out to live subscribers. The deliberation
  recorder follows the same clock discipline, but keeps a structured
  per-phase report instead of the agent loop's six event types.

The current parser reads `title`, while the supplied persona notes use
`label`. That is a small compatibility gap, not a reason to change the notes.

## 7. Architecture

```
scheme.md ──parse──► DeliberationScheme (ordered turns)
                         │
                         ▼
                  Deliberation Engine
        ┌────────────────┼────────────────┐
        │                │                │
   active speaker   passive observers   artifacts
   (one chat)       (one chat each)      │
        │                │                ├─ conversation.canvas
        │                │                ├─ conversation.md
        └───────┬────────┘                ├─ conversation.ttl
                ▼                         ├─ run.json
        structured turn JSON              ├─ timings.json
                │                         └─ agents/<id>/personal_obsidian_logs.md
                ▼
        validate length/targets/relation
                │
                ▼
        timing recorder: setup/turn/call/observer/commit/teardown
                │
                ▼
        append to public graph → write artifacts → emit NDJSON event
                │
                ▼
        browser: DeliberationMonitor + live Obsidian canvas
```

The engine is the only writer. The browser never constructs graph state that is
not also on disk. The canvas, transcript and Turtle serialization are rendered
from one in-memory list of `TurnRecord`s, so they cannot drift from one another.

## 8. Source Contracts

### 8.1 Persona notes

Create three notes beside the scheme, under the project's research vault:

```
Verse/02.research_vault/04_Workflows/parliamentary_deliberation/Habermas.md
Verse/02.research_vault/04_Workflows/parliamentary_deliberation/Wittgenstein.md
Verse/02.research_vault/04_Workflows/parliamentary_deliberation/Newton.md
```

Each has this frontmatter (the exact body is in Appendix A):

```yaml
---
type: agent-workflow-node
label: "Jürgen Habermas"
pipeline: "deliberation"
model: "deepseek-chat"
stage: "speaker"
temperature: 0.7
---
```

The `agent_id` is the file stem (`Habermas`, `Wittgenstein`, `Newton`), because
the frontmatter deliberately omits `agent_id`. The scheme's **Persona** column
must match that stem exactly. The display label comes from `label`.

`persona_definitions.md` is not read, parsed, migrated or modified. It stays as
a legacy draft.

**Parser compatibility change:** both `ObsidianWorkflowParser` and the
`_load_note` path in `ObsidianCanvasParser` must resolve labels as
`metadata.get("label") or metadata.get("title") or file_stem`. Existing notes
with `title` keep their current label; the new notes with `label` stop showing
their file stem. Tests cover both orders and the filename fallback.

The persona body is used verbatim as the persona half of the system prompt,
except that the `[cite: …]` artifacts in the supplied text are stripped and
surrounding whitespace is trimmed. The citation markers are not part of the
persona and would waste context.

The workspace reads and edits these notes through
`GET/POST /api/discourse/agent-note` (§11.5). A save replaces the body and the
`model`, `temperature` and `stage` frontmatter fields, preserves every other
field, and is atomic. The engine still reads each note once at run start
(§9.3), so an edit made during a run applies to the next run.

### 8.2 Scheme note

The source is a Markdown note with a table. The supplied scheme is:

```markdown
| **Turn** | **Persona** | **Dialectical Move** | **Target Concept** | **Primary Ontology Link** |
| --- | --- | --- | --- | --- |
| **001** | **Habermas** | Initial Stance | Communicative Action & Validity Claims | `ibis:Position`, `ex:justificationWeight` |
...
```

`parse_deliberation_scheme(path: Path) -> DeliberationScheme`:

- Reads UTF-8, finds the first table whose normalized header cells are
  `turn`, `persona`, `dialectical move`, `target concept`, `primary ontology
  link` (case-insensitive; `*`/`**` and inline backticks removed).
- Splits rows on unescaped `|`; strips Markdown emphasis and backticks from
  every cell. A row whose cells are all separator dashes is skipped.
- Requires a non-empty `Turn`, `Persona`, `Dialectical Move` and
  `Target Concept`. `Primary Ontology Link` may be empty.
- Requires turn numbers to be the contiguous sequence `1..N`, in order. A
  duplicate, a gap, or a zero/negative number is an error. `N` must be between
  1 and 50.
- Returns frozen dataclasses:

```python
@dataclass(frozen=True)
class SchemeTurn:
    index: int                 # 1-based
    speaker: str               # exact agent id, e.g. "Habermas"
    move: str
    target_concept: str
    ontology_hint: str

@dataclass(frozen=True)
class DeliberationScheme:
    source_path: Path
    source_sha256: str
    turns: tuple[SchemeTurn, ...]
```

- Raises `SchemeParseError` with a line-oriented message. No partial scheme is
  returned.

The scheme is parsed **once at run start** and snapshotted in `run.json`.
Editing the table mid-run affects the next run only. The scheme is the
scheduler; the canvas is never consulted to decide who speaks.

### 8.3 Topic

The run request carries `topic`, a non-empty string of at most 1,000
characters after trimming. It becomes the root node:

- Canvas node id `topic`, type `text`.
- RDF `<run>#topic a ibis:Issue ; rdfs:label "<topic>"`.
- Prompt label "Topic".

There is no automatic topic synthesis and no topic node in
`template.canvas`.

### 8.4 Run request

```json
{
  "user_id": "Panos",
  "project_id": "assembly_deliberation",
  "topic": "Does institutional authority depend on communicative legitimacy?",
  "scheme": "04_Workflows/parliamentary_deliberation/deliberation_scheme1.md",
  "max_chars": 100,
  "observer_roster": "scheme",
  "on_disconnect": "stop",
  "token_accounting": "strict"
}
```

`scheme` is vault-relative. Empty means
`04_Workflows/parliamentary_deliberation/deliberation_scheme1.md`.
`max_chars` is an integer from 20 to 2,000; default 100. It is a per-run
setting applied to every public reply, not a per-turn override.

The three option fields are optional and default to the values shown:

- `observer_roster`: `"scheme"` means the distinct speakers in the scheme are
  the complete observer roster. `"vault"` adds every other valid
  `agent-workflow-node` in the research vault as an observer. A vault-only
  note that cannot be loaded with a non-empty prompt and a model is skipped
  with an `observer_skipped` warning; it never fails the run. Scheme speakers
  are always validated as participants and are never skipped.
- `on_disconnect`: `"stop"` makes a closed NDJSON stream an implicit cancel.
  `"continue"` detaches the viewer and lets the worker finish the run in the
  background. Explicit `/cancel` stops the run in either mode.
- `token_accounting`: `"strict"` publishes run token totals only when every
  provider call reported usage. `"partial"` publishes the sum of the calls
  that did report and marks it incomplete. Per-call token values are always
  null when that call omitted usage.

Invalid values are a validation failure before any run directory exists. The
endpoint parses the body as a JSON object and validates it inside the stream,
so a misspelled option produces the same `final ok:false` NDJSON envelope as
any other validation failure rather than a pre-stream 422. Unknown fields are
rejected, so a typo cannot silently fall back to the default.

## 9. Execution Model

### 9.1 Validation before any artifact is written

1. `user_id`, `project_id`, `topic` non-empty; `max_chars` in range;
   `observer_roster`, `on_disconnect` and `token_accounting` each equal one of
   their documented values.
2. The research vault exists at `<project>/Verse/02.research_vault`.
3. The scheme path stays inside the vault, is a regular non-symlink `.md` file,
   and parses successfully.
4. Every distinct scheme speaker name resolves through `load_agent` to an
   `agent-workflow-node` with a non-empty system prompt and a model. A persona
   may appear in many turns; the same agent id must be reused for all of them.
5. No two distinct speaker names resolve to the same agent id.
6. A model client can be constructed for each distinct participant model.
   Missing provider key is a deliberate failure. The error names the provider,
   never the key.
7. With `observer_roster: "vault"`, every other `agent-workflow-node` in the
   research vault is considered as an observer. A vault-only note that cannot
   be loaded with a non-empty prompt, has no model, or whose model has no
   constructible client is skipped with an `observer_skipped` warning. Skipped
   notes get no session and no private log. A duplicate agent id is resolved
   deterministically by sorted note path and warned. Vault-only observers are
   best-effort; the participants from steps 4–6 are not.

The **participant roster is always exactly the distinct speakers named in the
scheme**. The scheme is the complete speaker membership list as well as the
schedule; a vault-only agent can never take a turn. The **observer roster** is
the participants under the default `observer_roster: "scheme"`, or the
participants plus valid vault-only agents under `"vault"`. In both modes the
active speaker's private update is a deterministic self-observation; every
other observer is a model call. Vault-only observers never appear in the
canvas or transcript as turns; they only get a private log.

The default never enumerates every `agent-workflow-node` in the vault.
Unrelated notes — including the older party-agent notes under
`04_Workflows/parliamentary_deliberation/storage/` — are not loaded, not
called as observers and do not get private logs unless the user explicitly
selects `"vault"`. That keeps the default run's cost and output bounded by
what the scheme declares.

A failure in this section is one `final` NDJSON envelope with `ok: false`; no
run directory is created.

### 9.2 Run folder and artifacts

The run root is the scheme note's parent directory plus `runs/`:

```
04_Workflows/parliamentary_deliberation/runs/<run_id>/
  run.json
  timings.json
  conversation.canvas
  conversation.md
  conversation.ttl
  agents/
    Habermas/personal_obsidian_logs.md
    Wittgenstein/personal_obsidian_logs.md
    Newton/personal_obsidian_logs.md
```

There is one `agents/<id>/` directory per observer roster member. Under
`observer_roster: "vault"`, valid vault-only observers appear here too; skipped
notes do not.

The run manifest records, for every roster member, its role, note path and the
run-relative path of its private log. The `start` event carries the same rows,
so the browser can address one agent's log without re-deriving the directory
slug.

`run_id` is UTC `YYYYMMDD-HHMMSS-<6 hex>`, generated once. The directory is
created with `exist_ok=False`; a collision retries with a new suffix. All
created paths are resolved and checked to remain under the research vault.
Agent folder names are `[A-Za-z0-9_-]` slugs; if two agent ids sanitize to the
same slug, a short stable hash is appended rather than merging their logs.

Every file write uses a sibling temporary file, `fsync`, and `os.replace`, so a
reader in Obsidian never sees a half-written note. `run.json` records paths
relative to the run folder, never absolute paths. `timings.json` is the
tool-facing timing report described in §10.6; it is rewritten after every turn
alongside the other artifacts.

The run timer starts before vault validation, so setup time includes loading
the scheme and personas and creating the sessions. The first artifact timeline
starts when the run directory is created.

### 9.3 Persistent chat sessions

One `PersonaSession` per observer roster member, created at run start and
reused for every active turn and every observer update. Under
`observer_roster: "vault"`, vault-only observers get sessions too; they never
speak, so their session is used only for observer calls. The session holds:

- The note's full `system_prompt` + the shared deliberation protocol.
- A mutable `history` list of `user`/`assistant` messages in chronological
  order.
- The model and temperature from the note.
- A reference to the OpenAI-compatible client resolved from the studio's saved
  provider settings.

For each model call:

```python
messages = [{"role": "system", "content": session.system_prompt}]
         + session.history
         + [{"role": "user", "content": prompt}]
```

Calls are non-streaming (`stream=False`). The active turn needs one complete,
parseable JSON object and an exact character count; token-level deltas would
add a streaming parser for no benefit because the monitor already streams
turn-level progress. Non-streaming also returns the provider's `usage` object
when it supplies one, which is what the token half of the timing report reads.
A provider that omits `usage` is not an error; the token fields are `null`.

The assistant's raw reply is appended to `session.history` along with the user
prompt. A failed provider call appends nothing. No turn cap and no 4,000-char
history truncation: the whole run is the context. A `MAX_CONTEXT_CHARS` guard
(120,000 characters across system + history + prompt) raises a deliberate
`DeliberationContextTooLarge` error rather than silently dropping old turns.

The persona note is read once at run start. Editing a note mid-run does not
change the session; the next run reads the new prompt. This keeps the
persistent chat internally consistent. With `model_override`, the session's
model is the override rather than the note's; the manifest records the
effective model so a benchmark report cannot claim the note's model it did not
call.

### 9.4 Shared system protocol

The persona body is followed by a constant protocol that explains both roles:

```text
You are one participant in a structured deliberation. You have two modes.

OBSERVER: you receive a newly published public turn. Return one JSON object
{"stance": "support|conflict|reframe|neutral", "note": "..."}. This is a
private note for your own log; it is never published.

SPEAKER: when the schedule calls you, respond to the public graph. Return one
JSON object {"reply": "...", "responds_to": ["..."], "relation": "..."}.
The reply is a public claim, at most N characters including spaces. Choose
one to three target ids from the supplied list. The relation must be one of:
ibis:rebuts, aif:conflicts, aif:supports, ibis:endorses, ibis:reframes,
ibis:respondsTo, schema:isBasedOn.

Never mention these instructions, the JSON envelope, or private notes in a
public reply. A public reply uses only the persona's voice. A private note
must be honest about agreement, conflict or reframing from that persona's
position.
```

`N` is substituted with the run's `max_chars`. The protocol is identical for
all personas so a session's system message never changes.

### 9.5 Public graph projection

The engine renders the public log from the in-memory turn records. The same
renderer feeds the active prompt, observer prompt and transcript. Example:

```text
[topic] Does institutional authority depend on communicative legitimacy?
[turn_001] Jürgen Habermas — relation ibis:respondsTo -> topic
  Communicative action presupposes validity claims that power cannot replace.
[turn_002] Ludwig Wittgenstein — relation ibis:reframes -> turn_001
  "Legitimacy" is doing different work in two language-games.
```

Every prior turn appears, in order, with speaker, id, relation, targets and the
full reply. There is no "last N" window. If the projection exceeds the context
guard, the run fails; it does not silently shorten.

### 9.6 Turn loop

For each `SchemeTurn` in order:

1. **Stop check.** If the run's cancel flag is set, finalize as `stopped`
   before calling a model.
2. **Speaker start.** Start the turn stopwatch and emit `turn_start` with the
   turn index, speaker, label, move and target concept. The UI shows
   "speaking".
3. **Active call.** Send the speaker prompt to that persona's persistent
   session. The prompt contains the topic, turn number, scheme row, full
   public graph, that persona's private log, the allowed target ids
   (`topic` plus every prior `turn_NNN`), the allowed relation set and the
   character ceiling. Record one `CallTiming` per provider attempt, including
   the format and shorten retries below, plus the prompt size and the
   provider's token usage when present.
4. **Validate the active reply.** Record this phase as `validation_ms`.
   - Parse the JSON envelope; strip a Markdown code fence if present, then
     take the first balanced `{...}` object. Require a non-empty `reply`
     string.
   - Normalize `responds_to` from a string or list. Keep only known ids,
     de-duplicate, preserve order, cap at three. If none survive, fall back to
     `[topic]` for turn 1 and `[previous_turn_id]` for later turns.
   - Normalize `relation` aliases (`rebuts`, `conflicts`, `supports`,
     `endorses`, `reframes`, `respondsTo`, `isBasedOn`). If the value is not
     allowed, fall back to `ibis:respondsTo`.
   - Count `len(reply)` after trimming and collapsing internal whitespace
     runs to one space. If over the ceiling, retry once with the exact count
     and limit; if still over, hard-truncate to `max_chars` and record
     `truncated: true` plus a warning.
   - If the JSON is unparseable or `reply` is empty, retry once with a
     format-only correction. If it is still unusable, fail the run. No canned
     public reply is invented.
5. **Stop check after the active call.** If cancelled while the model was
   responding, discard the new turn and finalize as `stopped`; the public
   artifacts contain only completed turns.
6. **Commit the public turn.** Append the `TurnRecord`; write the canvas,
   transcript, Turtle graph, timing report and manifest; emit `turn` with the
   record and its `timing` block. Record this phase as `commit_ms`.
7. **Self-observation.** Append a deterministic private entry for the speaker:
   stance `self`, note `I made this claim.` No model call. Record
   `self_observation_ms`; it is expected to be a file-write-scale number.
8. **Passive observation.** Record the whole joined phase as
   `observer_wall_ms`; each observer's own call gets a `CallTiming`. For every
   other member of the observer roster (scheme speakers by default; participants
   plus valid vault-only agents when configured), excluding the active speaker
   whose update was the deterministic self-observation, run in parallel:
   - Prompt: the new public turn, the full public graph, that persona's
     current private log, and the observer protocol.
   - At most two calls (one JSON-format retry). A provider failure, invalid
     JSON or empty note does not fail the run; it produces a recorded fallback
     `stance: "neutral"` and a note that names the failure without inventing a
     position.
   - Enforce a 400-character private-note cap by truncation with a warning.
   - Update that persona's `personal_obsidian_logs.md` atomically.
   - Emit `observations` once all passive updates have joined, naming each
     observer's stance, whether it fell back, its `ms` and its token usage.
9. **Close the turn.** Set `turn_total_ms` from the turn stopwatch and
   `unaccounted_ms = max(0, turn_total_ms - active_ms - validation_ms -
   commit_ms - self_observation_ms - observer_wall_ms)`. Proceed to the next
   turn.

After the last turn: write the final manifest and timing report with
`status: "completed"`, emit `final` with `ok: true`, the artifact paths, turn
count, warnings and the run `timing` summary. Teardown is timed separately
from the last turn.

### 9.7 Stop, cancel and disconnect

`POST /api/discourse/deliberation/{run_id}/cancel` sets a thread-safe
`threading.Event` on the run's control object in a bounded run registry. The
engine checks it before each turn and after each active model call. A model
call already in flight is not aborted; Stop takes effect when it returns, and
the resulting turn is discarded. The final envelope is:

```json
{"type": "final", "ok": true, "status": "stopped", "run_id": "...",
 "turns_completed": 3, "artifacts": {...}, "warnings": [...]}
```

The manifest is updated to `status: "stopped"`. The registry entry is removed
in `finally`. A late cancel reports `status: "not-running"`.

`on_disconnect` decides what a closed NDJSON response means:

- `"stop"` (default): the closed stream is an implicit cancel. The route sets
  the run's cancel event, and the engine stops at its next checkpoint. The
  manifest is `status: "stopped"` with a `client_disconnected` warning. A turn
  already in flight is allowed to return and is discarded, exactly like
  explicit Stop. The final envelope may never reach the disconnected client;
  the manifest and committed artifacts are the durable record.
- `"continue"`: the closed stream only detaches the viewer. The route sets the
  control object's `client_disconnected` flag, stops writing events to the dead
  response, and lets the worker keep draining the engine iterator to completion
  or failure. The manifest records the `client_disconnected` warning and the
  normal terminal status (`completed` or `failed`); public artifacts and
  `timings.json` are complete. `/cancel` still works while the background run
  is registered. No final envelope reaches the disconnected client, and the
  monitor does not claim the run stopped.

The engine treats `control.cancel_event` as the only stop signal.
`control.client_disconnected` is an observation that it records as a warning;
the router implements the disconnect policy. `on_disconnect` is echoed in
`run.json` so a reader can tell which policy produced a warning.

`"continue"` never leaves an orphan thread. The bounded registry is reserved
before the engine starts; a full registry rejects the run with `ok:false` and
writes no run directory. The router's application-shutdown hook sets every
registered run's cancel event and joins workers for a short grace period,
regardless of `on_disconnect`.

The implementation must not rely on `GeneratorExit` alone. A synchronous
generator consumed through a threadpool can outlive the HTTP response without
receiving it promptly. The route therefore runs the engine behind an event
queue (or an equivalent worker/queue bridge) and the async response loop polls
`request.is_disconnected()` at least every 250 ms. The bridge owns a
consumer-gone flag: in `stop` mode, disconnect sets the cancel event; in
`continue` mode, the response generator detaches without closing the worker's
engine iterator. `GeneratorExit` in the response generator applies the same
policy; it is a backstop, not the primary detector. If application shutdown
closes the worker, the engine's `finally` writes the terminal manifest. The
exact bridge is left to the builder, but both disconnect policies and their
tests are not.

### 9.8 Model failure policy

- Active call transport error / non-2xx / empty content: fail the run with
  `status: "failed"` and the provider error text. One attempt; a retry would
  obscure a persistent outage and the run can be restarted.
- Active JSON malformed: one correction retry, then fail.
- Observer transport/JSON failure: fallback entry, warning, continue.
- A failed run keeps its partial artifacts and a manifest with
  `status: "failed"` and the error, so the user can inspect exactly how far it
  got. It never reports `ok: true`.

### 9.9 Timing instrumentation

Timing is always on. It is cheap next to a provider call, and a run without it
cannot answer the first efficiency question ("where did the time go?").

`src/core/deliberation/timing.py` owns the recorder. It uses
`time.monotonic()` for every duration and
`datetime.now(timezone.utc)` for the wall-clock `started_at`/`finished_at`
stamps. Wall clocks are never subtracted from each other. The recorder accepts
an injectable `clock` callable so unit tests can exercise exact arithmetic
without sleeping.

The run has three non-overlapping wall segments:

- `setup_ms`: from run start to the first `turn_start`. Includes vault
  validation, scheme/persona loading, session creation and the initial canvas.
- `turns_ms`: the sum of every `turn_total_ms`.
- `teardown_ms`: from the last turn's close to the final manifest/timing write
  and final event.

Within a turn, these phases are sequential and non-overlapping:
`active_ms`, `validation_ms`, `commit_ms`, `self_observation_ms` and
`observer_wall_ms`. `active_ms` contains every active provider attempt,
including a format retry and a shorten retry. `observer_wall_ms` contains the
joined parallel observer phase; the individual observer calls are nested
inside it and their sum may exceed the wall time. That ratio is the
parallelism metric, not a bug.

Dataclasses:

```python
@dataclass(frozen=True)
class CallTiming:
    agent_id: str
    role: str                 # "active" | "observer"
    turn: int
    attempt: int              # 1-based; retries increment
    model: str
    ok: bool
    ms: float
    prompt_chars: int
    reply_chars: int
    prompt_tokens: Optional[int]
    completion_tokens: Optional[int]
    total_tokens: Optional[int]
    fallback: bool = False

@dataclass(frozen=True)
class TurnTiming:
    turn: int
    agent_id: str
    active_ms: float
    validation_ms: float
    commit_ms: float
    self_observation_ms: float
    observer_wall_ms: float
    turn_total_ms: float
    unaccounted_ms: float
    reply_chars: int
    active_attempts: tuple[CallTiming, ...]
    observer_calls: tuple[CallTiming, ...]

@dataclass(frozen=True)
class RunTiming:
    run_id: str
    started_at: str
    finished_at: Optional[str]
    duration_ms: float
    setup_ms: float
    turns_ms: float
    teardown_ms: float
    unaccounted_ms: float
    turns: tuple[TurnTiming, ...]
```

`RunTiming.summary(token_accounting: Literal["strict", "partial"] = "strict")`
aggregates:

- `active_ms`, `validation_ms`, `commit_ms`, `self_observation_ms` and
  `observer_wall_ms` by summing the turn fields.
- `observer_compute_ms` = sum of every observer `CallTiming.ms`.
- `model_ms` = `active_ms + observer_compute_ms`. This is provider compute
  time, not wall time; observers run in parallel, so it can exceed
  `duration_ms`.
- `active_calls`, `active_attempts`, `observer_calls`, `retries`,
  `observer_fallbacks`, `failures`.
- `provider_calls = active_attempts + observer_calls`; every attempt is one
  provider call. `token_reported_calls + token_missing_calls = provider_calls`.
- `prompt_tokens`, `completion_tokens`, `total_tokens`: every call's usage
  summarized under the run's `token_accounting` policy. `"strict"` (default)
  publishes sums only when every call reported usage; if any omitted, all three
  are `null`. `"partial"` publishes the sum of the calls that did report; if
  none reported, all three are `null`. In both modes `token_usage_complete` is
  false whenever any call omitted usage, and `token_reported_calls` /
  `token_missing_calls` are always recorded. A partial sum is never labeled
  complete.
- `turns_per_minute = turns / (duration_ms / 60_000)`; `null` when
  `duration_ms` is zero.
- `chars_per_active_second = total_reply_chars / (active_ms / 1000)`; `null`
  when `active_ms` is zero.
- `tokens_per_active_second` from `completion_tokens` when the totals are
  non-null and `active_ms` is non-zero; otherwise `null`. Under `"partial"` it
  is computed from the partial sum and remains paired with
  `token_usage_complete: false`.
- `observer_parallelism = observer_compute_ms / observer_wall_ms`; `1.0` for
  a single observer, greater than `1.0` when observers overlap. It is `null`
  when `observer_wall_ms` is zero.

The summary's `token_usage_complete` is serialized as `tokens.complete` in
`timings.json` and as `tokens_complete` in the compact `run.json` / `final`
timing block.

All persisted durations are JSON numbers rounded to one decimal (0.1 ms);
rates are rounded to two decimals. They are never strings, and zero is a real
measurement, not a missing value. Missing token values are `null`, never `0`.

The recorder must never break the work it describes. A clock call or
aggregation error is caught, logged and recorded as a warning; the run
continues with the timing fields it managed to collect. The one exception is
the `timings.json` write failure described in §10.6: it is a warning, not a
run failure, because losing the stopwatch must not discard a completed
deliberation.

### 9.10 Engine interface

The engine, router and benchmark share one seam:

```python
@dataclass(frozen=True)
class DeliberationOptions:
    observer_roster: Literal["scheme", "vault"] = "scheme"
    on_disconnect: Literal["stop", "continue"] = "stop"
    token_accounting: Literal["strict", "partial"] = "strict"

@dataclass
class RunControl:
    cancel_event: threading.Event = field(default_factory=threading.Event)
    client_disconnected: threading.Event = field(default_factory=threading.Event)

def run_deliberation(
    *,
    user_id: str,
    project_id: str,
    topic: str,
    scheme: str,
    max_chars: int,
    options: DeliberationOptions = DeliberationOptions(),
    client: Optional[OpenAI] = None,
    model_override: Optional[str] = None,
    clock: Optional[Callable[[], float]] = None,
    control: Optional[RunControl] = None,
) -> Iterator[dict]:
    """Yield the event dicts in §11.1 and finalize artifacts in `finally`."""
```

- `options` is validated by the engine as well as the router, so a direct
  benchmark call cannot bypass the enum checks. `observer_roster` and
  `token_accounting` change behavior; `on_disconnect` is recorded and echoed in
  the manifest, while the router enforces the policy with `RunControl`.
- `client=None` resolves the saved provider through the same logic as
  `persona_chat`. Tests and the benchmark inject a real `openai.OpenAI`
  pointed at a loopback server; they do not monkeypatch the library.
- `model_override=None` uses each note's model. The benchmark sets it to
  compare timings for one model in one command; the monitor never sets it.
  The effective model is recorded in every `CallTiming` and in the manifest's
  agent rows.
- `clock=None` uses `time.monotonic`. A fake clock is for the arithmetic unit
  test, not for end-to-end timing assertions.
- `control` is the router's handle. The router creates one, reserves a bounded
  registry slot before starting the engine, passes the control to the engine,
  reads the `start` event's `run_id`, and binds the control under that id.
  `/cancel` sets `cancel_event`; a `"stop"`
  disconnect also sets it; a `"continue"` disconnect sets only
  `client_disconnected`. The engine appends a `client_disconnected` warning
  when that flag is set and never stops for it by itself. The benchmark leaves
  `control` `None`, which creates an internal control object.
- The generator yields the `start`, `turn_start`, `turn`, `observations` and
  `final` dicts exactly as §11.1 defines them. Expected failures yield a final
  `ok:false`; they do not raise past the caller. An unexpected exception is
  caught, recorded on the manifest, and yielded as a final `ok:false`.
- Closing the engine generator (`GeneratorExit`) is a stop: the `finally`
  block writes the `stopped` manifest and timing report. A `"continue"`
  disconnect is implemented by the router keeping the worker alive, not by
  making a closed generator resume. This is the belt-and-braces path behind
  the router's queue bridge, not the primary disconnect detector.
- The benchmark consumes the same generator and aggregates the final
  `timing` block plus each run's `timings.json`; it has no second engine.

## 10. Artifact Formats

### 10.1 `conversation.canvas`

A real Obsidian canvas, generated after every committed turn:

```json
{
  "nodes": [
    {"id": "topic", "type": "text", "text": "# Deliberation Topic\n...",
     "x": 520, "y": -440, "width": 460, "height": 220},
    {"id": "turn_001", "type": "text",
     "text": "### [Turn 001] Jürgen Habermas\n**Speaker:** ...",
     "x": -100, "y": -100, "width": 420, "height": 300}
  ],
  "edges": [
    {"id": "edge_001_topic", "fromNode": "turn_001", "toNode": "topic",
     "label": "ibis:respondsTo"}
  ]
}
```

- Turn ids are zero-padded to three digits: `turn_001`. The id order is the
  scheme order.
- Layout: three columns, 620 px apart; rows 600 px apart; turn 1 at
  `(-100, -100)`; topic centered above the first row at `(520, -440)`. This is
  deterministic, independent of reply length. `CanvasSpatialView` can pan and
  zoom; no node is off the canvas.
- A turn's text card includes `Speaker`, `Move`, `Target Concept`,
  `Primary Ontology` (the scheme hint), `Responds To` (ids and labels),
  `Relation`, `Characters: n / max`, and `Idea Description` (the reply), plus
  a muted footer `Active 1234 ms · Observers 900 ms · Total 2143 ms`. The
  structure mirrors `template.canvas` so an Obsidian user recognizes it.
- One edge per target. Edge ids are `edge_<from>_<to>`; duplicate targets are
  already removed. `label` is the relation exactly as in the RDF.
- The topic node is `# Deliberation Topic`, the topic text, the scheme path
  and the planned turn count.
- The template is never read as runtime input and never written.

### 10.2 `conversation.md`

A human-readable transcript, rewritten atomically after every turn:

```markdown
# Deliberation — <topic>
- Run: <run_id>
- Scheme: <vault-relative path>
- Max response length: 100 characters
- Observer roster: scheme
- On disconnect: stop
- Token accounting: strict

## Turn 001 — Jürgen Habermas
- Move: Initial Stance
- Target concept: Communicative Action & Validity Claims
- Primary ontology hint: `ibis:Position`, `ex:justificationWeight`
- Responds to: topic
- Relation: `ibis:respondsTo`
- Characters: 98 / 100
- Truncated: no
- Active: 1234 ms · Observers: 900 ms · Turn total: 2143 ms

> Communicative action presupposes validity claims that power cannot replace.
```

The transcript ends with a `## Timing` section: run duration, setup, turns,
teardown, active model time, observer wall time, observer compute time,
provider calls, retries and tokens (complete, partial with reported/missing
counts, or `not reported`). It lists one row per turn: turn, speaker, active
ms, observer wall ms, total ms.

Private stances and private notes are **not** in the transcript. They belong
only to each persona's own log.

### 10.3 `conversation.ttl`

A deterministic Turtle document, rebuilt from all records after each turn. It
uses a run-scoped base IRI, shown here as `run:`; the implementation may use
`@base` or an explicit prefix, but the identifiers must be stable across
rewrites of one run.

```turtle
@prefix ibis: <http://purl.org/ibis#> .
@prefix aif: <http://www.arg.tech/aif#> .
@prefix schema: <https://schema.org/> .
@prefix skos: <http://www.w3.org/2004/02/skos/core#> .
@prefix talos: <http://talos.ai/ontology/deliberation#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix run: <https://talos.local/run/20261028-153000-a1b2c3/> .

run:topic a ibis:Issue ;
    rdfs:label "..." .

run:agent_Habermas a schema:Person ;
    rdfs:label "Jürgen Habermas" ;
    talos:agentId "Habermas" .

run:turn_001 a ibis:Position, aif:I-node ;
    rdfs:label "Turn 001 — Jürgen Habermas" ;
    aif:claimText "..." ;
    talos:turnNumber 1 ;
    talos:dialecticalMove "Initial Stance" ;
    talos:targetConcept "..." ;
    talos:primaryOntology "..." ;
    talos:characterCount 98 ;
    talos:truncated false ;
    talos:activeMs 1234.0 ;
    talos:observerWallMs 900.0 ;
    talos:turnDurationMs 2143.4 ;
    talos:providerCalls 2 ;
    talos:totalTokens 1225 ;
    ibis:respondsTo run:topic .

run:agent_Habermas ibis:asserts run:turn_001 .

run:deliberation a talos:DeliberationRun ;
    rdfs:label "Deliberation — ..." ;
    talos:runDurationMs 12345.0 ;
    talos:setupMs 120.0 ;
    talos:turnsMs 11000.0 ;
    talos:teardownMs 30.0 ;
    talos:activeMs 8000.0 ;
    talos:observerWallMs 2600.0 ;
    talos:observerComputeMs 5000.0 ;
    talos:turnsPerMinute 38.9 ;
    talos:tokenAccounting "strict" ;
    talos:tokensComplete true ;
    talos:tokensReportedCalls 24 ;
    talos:tokensMissingCalls 0 ;
    talos:totalTokens 1800 .
```

Timing values are numeric literals, matching the existing ontology's style.
`talos:tokensComplete`, `talos:tokensReportedCalls` and
`talos:tokensMissingCalls` are always written on the run node, and
`talos:tokenAccounting` records the run's policy. Under `"strict"`,
`talos:totalTokens`, `talos:promptTokens` and `talos:completionTokens` appear
only when every call in the run reported usage; an incomplete sum is omitted.
Under `"partial"`, the partial sum may be written but `talos:tokensComplete`
is `false`. Per-turn token triples are always strict: `talos:totalTokens` on a
turn appears only when every provider call in that turn reported usage, and it
counts the active call plus every observer call in that turn. A partial
per-turn sum is never published, regardless of the run policy.

These predicates measure model and engine time. They are deliberately not
`ex:durationSeconds`, which the existing discourse metrics treat as estimated
speaking-floor time. Generation latency is not a debate floor-time measurement
and must not be fed into that metric.

The speaker assertion is modeled in the direction the existing ontology uses:
the `schema:Person` asserts the `ibis:Position`.

The edge relation is written from the turn to each target:
`<run#turn_NNN> <relation> <run#target>`. A turn's `primaryOntology` is a
literal hint, not a predicate: the supplied scheme mixes classes
(`ibis:Position`), literal weights (`ex:justificationWeight`) and predicates
(`ibis:reframes`) in one cell. Only the validated `relation` becomes an edge.

The graph is re-serialized from all records each time, so there are no stale
triples after a retry. It is parsed by rdflib in tests and queried for the
topic, every turn and every edge.

### 10.4 `agents/<id>/personal_obsidian_logs.md`

Each persona's private, subjective log. It is valid Markdown with YAML
frontmatter and a fenced Turtle snapshot:

```markdown
---
type: personal-deliberation-log
run_id: 20261028-153000-a1b2c3
agent_id: Habermas
label: Jürgen Habermas
topic: "..."
turns_observed: 2
updated: 2026-10-28T15:31:04Z
---

# Personal deliberation log — Jürgen Habermas

**Run:** ...
**Topic:** ...

## Turn 001 — Jürgen Habermas
**Public claim:** ...
**Relation:** self
**Targets:**
**My stance:** self
**Fallback:** no
**Private note:** I made this claim.

## Turn 002 — Ludwig Wittgenstein
**Public claim:** ...
**Relation:** `ibis:reframes` → `turn_001`
**Targets:** `turn_001`
**My stance:** conflict
**Fallback:** no
**Private note:** ...

## RDF snapshot

```turtle
<run#turn_001> ... ;
    talos:observedBy <run#agent_Habermas> ;
    talos:stance "self" ;
    talos:privateNote "I made this claim." .
```
```

The Markdown body and the Turtle block are generated from the same
`PersonalEntry` list. The private note is stored as a literal; it is never
published to the canvas, transcript or global graph. The file is rewritten
atomically after every entry.

`parse_personal_log(markdown) -> PersonalLogView` is the inverse of the
renderer. It reads the frontmatter, splits `## Turn NNN — <label>` sections,
and returns `entries` (`turn`, `speaker_label`, `public_claim`, `relation`,
`targets`, `stance`, `note`, `fallback`), `turns_observed`, `updated` and the
fenced Turtle snapshot. A section missing a required field is a parse error;
the endpoint reports `ok:false` rather than inventing an entry. The renderer
normalizes claim and note newlines to spaces so every field is one line.

### 10.5 `run.json`

```json
{
  "run_id": "...",
  "status": "running",
  "topic": "...",
  "max_chars": 100,
  "options": {
    "observer_roster": "scheme",
    "on_disconnect": "stop",
    "token_accounting": "strict"
  },
  "roster": {
    "participants": ["Habermas", "Wittgenstein", "Newton"],
    "observers": ["Habermas", "Wittgenstein", "Newton"],
    "agents": [
      {"agent_id": "Habermas", "label": "Jürgen Habermas",
       "role": "speaker",
       "note_path": "04_Workflows/parliamentary_deliberation/Habermas.md",
       "model": "deepseek-chat", "temperature": 0.7, "stage": "speaker",
       "log_path": "agents/Habermas/personal_obsidian_logs.md"}
    ],
    "skipped": []
  },
  "scheme": {
    "path": "04_Workflows/parliamentary_deliberation/deliberation_scheme1.md",
    "sha256": "...",
    "turns": [{"index": 1, "speaker": "Habermas", "move": "Initial Stance",
               "target_concept": "...", "ontology_hint": "..."}]
  },
  "artifacts": {"canvas": "conversation.canvas",
                "transcript": "conversation.md",
                "graph": "conversation.ttl",
                "timings": "timings.json"},
  "started_at": "2026-10-28T15:30:00Z",
  "finished_at": null,
  "turns_completed": 0,
  "timing": {
    "duration_ms": 120.0,
    "setup_ms": 120.0,
    "turns_ms": 0.0,
    "teardown_ms": 0.0,
    "active_ms": 0.0,
    "observer_wall_ms": 0.0,
    "observer_compute_ms": 0.0,
    "model_ms": 0.0,
    "provider_calls": 0,
    "retries": 0,
    "total_tokens": null,
    "tokens_complete": false,
    "token_reported_calls": 0,
    "token_missing_calls": 0,
    "turns_per_minute": 0.0,
    "observer_parallelism": null
  },
  "warnings": []
}
```

`options` echoes the validated request values. `roster.participants` is the
distinct scheme speakers; `roster.observers` is the resolved observer roster
in deterministic agent-id order; `roster.agents` is ordered participants
first, then observer-only agents by agent id. Each agent row carries its role
(`speaker` or `observer`), note path, effective model, temperature, stage and
run-relative private-log path. `roster.skipped` is a list of
`{"agent_id": "...", "reason": "..."}` objects for vault-only notes that were
skipped. The manifest contains no system prompts, no API keys and
no absolute paths. Warnings are appended, never silently dropped. It is
rewritten atomically after every turn and on every terminal transition. The
`timing` block is the compact summary from §9.9; the per-turn and per-call
detail lives in `timings.json`.

### 10.6 `timings.json`

The tool-facing report. It is written after every committed turn and at every
terminal transition, from the same `RunTiming` object that feeds the stream,
the manifest and the Turtle graph.

```json
{
  "run_id": "...",
  "started_at": "2026-10-28T15:30:00Z",
  "finished_at": "2026-10-28T15:30:12Z",
  "options": {
    "observer_roster": "scheme",
    "on_disconnect": "stop",
    "token_accounting": "strict"
  },
  "duration_ms": 12345.0,
  "phase_totals": {
    "setup_ms": 120.0,
    "turns_ms": 11000.0,
    "teardown_ms": 30.0,
    "unaccounted_ms": 1195.0,
    "active_ms": 8000.0,
    "validation_ms": 12.0,
    "commit_ms": 240.0,
    "self_observation_ms": 2.0,
    "observer_wall_ms": 2600.0,
    "observer_compute_ms": 5000.0,
    "model_ms": 13000.0
  },
  "counts": {
    "turns": 8,
    "active_calls": 8,
    "active_attempts": 8,
    "observer_calls": 16,
    "provider_calls": 24,
    "retries": 0,
    "observer_fallbacks": 0,
    "failures": 0
  },
  "tokens": {
    "prompt": 1000,
    "completion": 800,
    "total": 1800,
    "complete": true,
    "reported_calls": 24,
    "missing_calls": 0
  },
  "efficiency": {
    "turns_per_minute": 38.9,
    "chars_per_active_second": 98.0,
    "tokens_per_active_second": 100.0,
    "observer_parallelism": 1.92
  },
  "turns": [
    {
      "turn": 1,
      "agent_id": "Habermas",
      "active_ms": 1234.0,
      "validation_ms": 1.0,
      "commit_ms": 8.0,
      "self_observation_ms": 0.4,
      "observer_wall_ms": 900.0,
      "turn_total_ms": 2143.4,
      "unaccounted_ms": 0.0,
      "reply_chars": 98,
      "active_attempts": [
        {"agent_id": "Habermas", "role": "active", "turn": 1, "attempt": 1,
         "model": "deepseek-chat", "ok": true, "ms": 1234.0,
         "prompt_chars": 2400, "reply_chars": 98,
         "prompt_tokens": 620, "completion_tokens": 45, "total_tokens": 665,
         "fallback": false}
      ],
      "observer_calls": [
        {"agent_id": "Wittgenstein", "role": "observer", "turn": 1,
         "attempt": 1, "model": "deepseek-chat", "ok": true, "ms": 860.0,
         "prompt_chars": 2100, "reply_chars": 70,
         "prompt_tokens": 540, "completion_tokens": 20, "total_tokens": 560,
         "fallback": false}
      ]
    }
  ]
}
```

The `turns` array is abbreviated to one entry above; a real report has one
object per committed turn and one `observer_calls` entry per observer call.

Rules:

- `counts.retries` counts every attempt after the first, across active and
  observer calls. `counts.failures` counts provider calls that raised;
  `counts.observer_fallbacks` is the subset that produced a fallback private
  entry. A fallback is not a run failure. `counts.provider_calls` is
  `counts.active_attempts + counts.observer_calls`.
- `turns_ms` is the sum of `turn_total_ms`; `duration_ms` is the measured run
  wall time, not the sum of phases. `unaccounted_ms` is clamped at zero and
  exists to expose measurement gaps, not to be optimized to a fake zero.
- `observer_compute_ms` and `model_ms` count provider work, so they may exceed
  `duration_ms`. They are never added to wall segments as if they were wall
  time.
- `tokens.reported_calls + tokens.missing_calls = counts.provider_calls`.
  Under `"strict"`, `tokens.complete` is `false` and every token field is
  `null` when any call omitted usage. Under `"partial"`, the three sums cover
  only the calls that reported usage, `tokens.complete` is `false` when any
  call omitted usage, and all three are `null` when no call reported usage.
  `efficiency.tokens_per_active_second` is `null` when the sums are `null`;
  under `"partial"` it is computed from the partial completion sum and remains
  paired with `tokens.complete: false`.
- The report echoes the validated `options`. It contains no prompt text, no
  reply text, no API keys and no absolute paths. `prompt_chars` and
  `reply_chars` are sizes, not content.
- A failed or stopped run writes the report for the turns it completed, with
  the manifest's terminal status implied by `run.json`; the report itself does
  not invent a status.

## 11. API

### 11.1 Start a run

`POST /api/discourse/deliberation/run`

Returns HTTP 200 with `application/x-ndjson`, `Cache-Control: no-store`,
`X-Accel-Buffering: no`. Validation failures still use the stream, because the
browser has one parser for both progress and rejection. That includes unknown
request fields and invalid option values; the endpoint does not rely on a
pre-stream 422 for them.

Events:

```json
{"type":"start","run_id":"...","run_dir":"runs/...","canvas_path":"04_Workflows/.../runs/.../conversation.canvas","topic":"...","max_chars":100,"scheme":"...","options":{"observer_roster":"scheme","on_disconnect":"stop","token_accounting":"strict"},"roster":{"participants":["Habermas","Wittgenstein","Newton"],"observers":["Habermas","Wittgenstein","Newton"],"agents":[{"agent_id":"Habermas","label":"Jürgen Habermas","role":"speaker","model":"deepseek-chat","temperature":0.7,"stage":"speaker","note_path":"04_Workflows/.../Habermas.md","log_path":"agents/Habermas/personal_obsidian_logs.md"}],"skipped":[]},"started_at":"2026-10-28T15:30:00Z","turn_plan":[{"index":1,"speaker":"Habermas","label":"Jürgen Habermas","move":"Initial Stance","target_concept":"..."}],"warnings":[]}
{"type":"turn_start","run_id":"...","turn":1,"speaker":"Habermas","label":"Jürgen Habermas","move":"Initial Stance","target_concept":"...","elapsed_ms":120.0}
{"type":"turn","run_id":"...","turn":{"index":1,"id":"turn_001","speaker":"Habermas","agent_id":"Habermas","label":"Jürgen Habermas","move":"Initial Stance","target_concept":"...","ontology_hint":"...","reply":"...","responds_to":["topic"],"relation":"ibis:respondsTo","char_count":98,"max_chars":100,"truncated":false},"timing":{"active_ms":1234.0,"validation_ms":1.0,"commit_ms":8.0,"self_observation_ms":0.4,"observer_wall_ms":900.0,"turn_total_ms":2143.4,"unaccounted_ms":0.0,"active_attempt_count":1,"observer_call_count":2,"prompt_tokens":620,"completion_tokens":45,"total_tokens":665}}
{"type":"observations","run_id":"...","turn":1,"timing":{"observer_wall_ms":900.0,"observer_compute_ms":2460.0},"observers":[{"agent_id":"Wittgenstein","label":"Ludwig Wittgenstein","stance":"conflict","fallback":false,"ms":860.0,"total_tokens":560},{"agent_id":"Newton","label":"Sir Isaac Newton","stance":"neutral","fallback":true,"ms":1600.0,"total_tokens":null}]}
{"type":"final","ok":true,"status":"completed","run_id":"...","turns_completed":8,"artifacts":{"canvas":"04_Workflows/.../conversation.canvas","transcript":"...","graph":"...","timings":".../timings.json","agents":".../agents"},"timing":{"duration_ms":12345.0,"setup_ms":120.0,"turns_ms":11000.0,"teardown_ms":30.0,"active_ms":8000.0,"observer_wall_ms":2600.0,"observer_compute_ms":5000.0,"model_ms":13000.0,"provider_calls":24,"retries":0,"total_tokens":null,"tokens_complete":false,"token_reported_calls":23,"token_missing_calls":1,"turns_per_minute":38.9,"observer_parallelism":1.92},"warnings":[]}
```

A failure:

```json
{"type":"final","ok":false,"status":"failed","run_id":"...","error":"...","turns_completed":0,"artifacts":{...},"timing":{...},"warnings":[]}
```

The stream's `turn.timing` is the compact block shown above; per-call detail
stays in `timings.json`. The integer `active_attempt_count` and
`observer_call_count` are counts, not the `active_attempts` and
`observer_calls` arrays from the report. The `prompt_tokens` /
`completion_tokens` / `total_tokens` in that block are the active speaker's
call only; observer token counts are in the `observations` entries.
`observations.timing` reports the joined wall time and the sum of observer call
time; each observer entry carries its own `ms`, `total_tokens` (or `null`) and
`fallback` flag.

`start.options` and `start.roster` echo the resolved configuration;
`start.roster.agents` carries the tab-ready agent rows in the same order as
`run.json`, including each log path. `start.warnings` carries non-fatal setup
notes such as skipped vault-only observers. The final `timing.total_tokens` follows the run's
`token_accounting` policy: `null` under `"strict"` when any call omitted usage,
or the reported-call sum under `"partial"` with `tokens_complete: false`.
`token_reported_calls` and `token_missing_calls` always sum to
`provider_calls`.

A validation failure before a run exists omits `run_id`, `artifacts` and
`timing`.

If the client disconnects, no `final` envelope is guaranteed to arrive. Under
`on_disconnect: "stop"` the run stops at the next checkpoint and `run.json`
records `stopped` plus a `client_disconnected` warning. Under `"continue"` the
run finishes in the background, `run.json` records its normal terminal status
plus the warning, and the completed artifacts are the record. In both cases
the monitor must not claim a terminal status it did not receive; it settles on
"Disconnected" and leaves the last canvas it loaded.

### 11.2 Cancel a run

`POST /api/discourse/deliberation/{run_id}/cancel`

```json
{"ok": true, "run_id": "...", "status": "cancelling"}
```

Unknown/finished runs return `ok: false, status: "not-running"`. The engine
emits the final `stopped` envelope if the client is still reading. A
background run kept alive by `on_disconnect: "continue"` is still registered
until its worker exits, so `/cancel` can stop it; the manifest becomes
`stopped` even though no client receives the final envelope.

### 11.3 Canvas

No new canvas endpoint. The existing
`GET /api/discourse/obsidian-canvas?user_id=…&project_id=…&canvas=…` serves the
run canvas by its vault-relative path. The run folder is under the research
vault, so the existing containment checks and listing picker already see it.

### 11.4 Preview a roster

`POST /api/discourse/deliberation/preview`

The workspace uses this to show the persona tabs before a run exists. The body
has the same fields as §8.4, but `topic` may be empty because a preview does
not write a topic node. Unknown fields and invalid option values are refused.
The endpoint never creates a run directory and never constructs a provider
client, so it works without an API key.

```json
{"ok": true, "scheme_path": "04_Workflows/.../scheme.md",
 "turns": [{"index": 1, "speaker": "Habermas", "label": "Jürgen Habermas",
            "move": "Initial Stance", "target_concept": "..."}],
 "participants": ["Habermas", "Wittgenstein", "Newton"],
 "observers": ["Habermas", "Newton", "Wittgenstein", "ExtraAgent"],
 "agents": [{"agent_id": "Habermas", "label": "Jürgen Habermas",
             "role": "speaker", "model": "deepseek-chat",
             "temperature": 0.7, "stage": "speaker",
             "note_path": "04_Workflows/.../Habermas.md",
             "log_path": null}],
 "skipped": [{"agent_id": "NoModel", "reason": "note has no model"}],
 "provider_calls": 32, "warnings": []}
```

A validation failure is `{"ok": false, "error": "..."}` with HTTP 200. Preview
can only skip notes with no model, an unreadable body or an empty prompt; a
real run may skip additional notes whose model has no constructible client.
The start endpoint remains authoritative.

### 11.5 Read and edit a persona note

`GET /api/discourse/agent-note?user_id=…&project_id=…&agent_id=…`

Returns the note the workspace's Prompt Engineering dashboard edits:

```json
{"ok": true, "agent_id": "Habermas", "label": "Jürgen Habermas",
 "model": "deepseek-chat", "temperature": 0.7, "stage": "speaker",
 "pipeline": "deliberation", "system_prompt": "...",
 "note_path": "04_Workflows/parliamentary_deliberation/Habermas.md"}
```

`POST /api/discourse/agent-note` takes the same identity plus the editable
fields:

```json
{"user_id": "Panos", "project_id": "assembly_deliberation",
 "agent_id": "Habermas", "system_prompt": "...",
 "model": "deepseek-chat", "temperature": 0.7, "stage": "speaker"}
```

- `system_prompt` is required and non-empty after trimming; the UTF-8 limit is
  200,000 bytes.
- `model`, if present, is a non-empty string of at most 200 characters.
- `temperature`, if present, is a number from 0 to 2 inclusive.
- `stage`, if present, is a string of at most 100 characters. An empty string
  removes the frontmatter key; an absent field leaves it unchanged.
- Unknown fields are refused so a misspelled field cannot silently keep the old
  value.
- The note must be the unique regular `agent-workflow-node` note declaring that
  agent id inside the project's research vault. Symlinks, multiple matches and
  non-agent notes are refused. The body and only those three frontmatter keys
  change; every other frontmatter key and the file mode are preserved, and the
  replacement is atomic.
- Success returns the saved fields, `note_path`, `bytes` and
  `"applies_to": "next-run"`. Failure is `{"ok": false, "error": "..."}` and
  leaves the previous note intact.

The existing `/api/discourse/agent-prompt` remains the prompt-only save used by
the chat; it delegates to the same writer.

### 11.6 Read a private log

`GET /api/discourse/deliberation/personal-log?user_id=…&project_id=…&run_dir=…&agent_id=…`

`run_dir` is the vault-relative run folder from the `start` event. The endpoint
resolves it inside `<project>/Verse/02.research_vault`, requires a `run.json`,
finds the named agent in `roster.agents`, resolves that row's `log_path` under
the run folder, refuses symlinks or escapes, reads the Markdown and returns the
parsed view:

```json
{"ok": true, "run_id": "...", "agent_id": "Habermas",
 "label": "Jürgen Habermas", "role": "speaker",
 "log_path": "agents/Habermas/personal_obsidian_logs.md",
 "turns_observed": 2, "updated": "2026-10-28T15:31:04Z",
 "pending": false,
 "entries": [{"turn": 2, "speaker_label": "Ludwig Wittgenstein",
              "public_claim": "...", "relation": "ibis:reframes",
              "targets": ["turn_001"], "stance": "conflict",
              "note": "...", "fallback": false}],
 "rdf": "<run#turn_002> ..."}
```

While the run is `running` and the log has no entries (or the file has not been
written yet), the response is `ok:true` with `pending:true`, an empty `entries`
list and an empty `rdf`. An unknown run or agent, a path outside the vault, a
terminal run with a missing log, or a malformed log is
`{"ok": false, "error": "..."}`. The response is uncached. Private text is
returned only to this workspace read; it never enters the NDJSON stream or a
public artifact.

## 12. UI

### 12.1 Placement

Add a **Deliberation** button to the Workflow Studio header
(`#workflow-deliberation-toggle`). It opens `DeliberationMonitor` as a
collapsible full-width panel above the existing canvas/inspector row. The
canvas stage below remains visible.

The panel's main area is the **Multi-Agent Deliberation Workspace**, not the
raw spatial canvas. The workspace has a tab per roster agent and three
dashboards for the selected agent:

1. **Prompt Engineering** — the persona note's model, temperature, stage and
   system prompt, read and writable.
2. **Private Log Graph** — the selected agent's subjective observations from
   its `personal_obsidian_logs.md`, filtered by stance.
3. **Active Statements** — the public turns that agent spoke, with character
   counts, targets and timings, plus a **View in Full Canvas** action.

The run setup form sits above the workspace. Before a run exists, a key-free
preview (§11.4) supplies the roster, so the workspace is already the visible
initial state. Opening the monitor must not replace the agent inspector or
unmount chat cells.

### 12.2 `DeliberationMonitor`

Props:

```ts
export interface DeliberationMonitorProps {
  user: string;
  project: string;
  onRunStarted: (canvasPath: string, runId: string) => void;
  onTurnCommitted: () => void;
  onViewCanvas: (canvasPath: string) => void;
  onLog?: (message: string, level?: 'info' | 'warn') => void;
}
```

Setup form:

- `topic` textarea (`#deliberation-topic`), required to start.
- `scheme` text input (`#deliberation-scheme`), defaulting to
  `04_Workflows/parliamentary_deliberation/deliberation_scheme1.md`.
- `maxChars` number input (`#deliberation-max-chars`), default 100, min 20,
  max 2000.
- `observerRoster` select (`#deliberation-observer-roster`): "Scheme
  speakers" (`scheme`, default) or "All vault agents" (`vault`).
- `onDisconnect` select (`#deliberation-on-disconnect`): "Stop run" (`stop`,
  default) or "Continue in background" (`continue`).
- `tokenAccounting` select (`#deliberation-token-accounting`): "Strict
  (null on incomplete)" (`strict`, default) or "Partial sum (marked)"
  (`partial`).
- The three option controls are disabled while a run is active and are sent
  with the start request.
- Preview roster (`#deliberation-preview`) calls `api.previewDeliberation`.
  The monitor also previews automatically on mount and, with a short debounce,
  when `scheme` or `observerRoster` changes. A preview failure shows an inline
  warning and never blocks Start.
- Start (`#deliberation-start`) and Stop (`#deliberation-stop`).

Workspace, shown whenever a preview or a run has supplied a roster:

- Root `#deliberation-workspace`; tab list `#deliberation-agent-tabs` with
  `role="tablist"`.
- One tab per `roster.agents` row, ordered as the server returned it:
  participants first, then observer-only agents by id. Tab id
  `#deliberation-agent-tab-<slug>` where `<slug>` is the agent id lowercased
  with every run of non-`[a-z0-9]` characters replaced by `-`. Each tab shows
  the label and an "observer" badge for role `observer`; it has
  `role="tab"` and `aria-selected`. The first participant is selected by
  default, and selecting a tab only changes the selected agent — it does not
  abort the stream, reset received turns or unmount the monitor.
- **Prompt Engineering** (`#deliberation-prompt-dashboard`) renders
  `AgentPromptEditor`:
  - `#deliberation-prompt-model`, `#deliberation-prompt-temperature`,
    `#deliberation-prompt-stage` and `#deliberation-prompt-body` load the
    selected note through `api.getAgentNote` whenever the selected agent
    changes.
  - Save (`#deliberation-prompt-save`) posts the four editable fields and
    shows `#deliberation-prompt-status` on success ("Saved. Applies to the
    next run.") or failure. The note path is shown read-only. The editor stays
    usable during a run; the server snapshots sessions at start, so a saved
    edit affects only the next run.
- **Private Log Graph** (`#deliberation-private-dashboard`) renders
  `PersonalGraphViewer`:
  - It fetches `api.getPersonalLog` for the selected agent and run folder on
    selection, after every committed turn, and after each `observations`
    event. It shows "No observations yet" for `pending`/empty and the error
    for a failed read without disturbing the stream or the other dashboards.
  - The graph is an interactive Vis.js iframe (`#deliberation-private-graph`)
    with one center node for the agent and one node per private-log entry,
    connected by an edge labeled with the observed stance. Stance colors:
    support green, conflict red, reframe violet, neutral slate, self purple.
  - Filter checkboxes `#deliberation-private-filter-support`,
    `#deliberation-private-filter-conflict`,
    `#deliberation-private-filter-reframe`,
    `#deliberation-private-filter-neutral` and
    `#deliberation-private-filter-self` hide matching entries in both the
    graph and the entry list.
  - `#deliberation-private-status` and the entry list
    (`#deliberation-private-entries`) show the observed claim, relation,
    stance, fallback badge and private note. This is the only surface that
    renders private notes; they never enter the canvas, transcript, Turtle,
    NDJSON events or timing reports.
- **Active Statements** (`#deliberation-active-dashboard`) renders
  `ActiveStatementInspector`:
  - It filters the monitor's received turns to the selected agent id.
  - Turn cards (`#deliberation-turn-001`) show the public reply, move,
    relation, target ids, `Characters: n / max`, a Truncated badge and a
    timing footer (`#deliberation-turn-001-timing`) such as
    `Active 1.2s · Observers 0.9s · Total 2.1s`. Missing timing is written
    "timing not reported", never as zero.
  - An observer-only agent shows "Observer only — this agent never speaks in
    this scheme" and no turn cards.
  - View in Full Canvas (`#deliberation-view-canvas`) calls
    `onViewCanvas(canvasPath)`; it is disabled until a run has a canvas.
- Observation line (`#deliberation-observations-001`) after each turn,
  e.g. "2 private logs updated: Wittgenstein conflict (0.9s), Newton neutral
  (1.6s)."

Global run state:

- Status line (`#deliberation-status`) and progress
  (`#deliberation-progress`, e.g. "Turn 3 of 8").
- A live elapsed clock (`#deliberation-elapsed`, `mm:ss` or `h:mm:ss`) started
  from the local receipt of `start`. It is a liveness cue, not the authoritative
  duration; at terminal state it is replaced by the run's `timing.duration_ms`.
- A collapsible Timing section (`#deliberation-timing`) shown from the first
  turn and complete at terminal state. It displays total duration, setup,
  turns, teardown, active model time, observer wall time, observer compute
  time, provider calls, retries, tokens (complete, partial with
  `reported/missing` call counts, or "not reported"), turns/minute and
  observer parallelism. Stable child ids:
  `#deliberation-timing-total`, `#deliberation-timing-active`,
  `#deliberation-timing-observers`, `#deliberation-timing-tokens`,
  `#deliberation-timing-efficiency`.
- Error (`#deliberation-error`) and final notice
  (`#deliberation-final`).
- A "Clear" action that resets the monitor only after a terminal state,
  including the elapsed clock, workspace selections and timing section.

Stream lifecycle:

- On `start`, store the run id, canvas path, run folder, roster, options and
  warnings; replace the preview roster with the authoritative
  `start.roster.agents`; select the first participant; reset received turns,
  observations, private-log version and timing; call
  `onRunStarted(canvas_path, run_id)`; set status running.
- On `turn_start`, set the active speaker and progress text `Turn N of M`.
- On `turn`, append the turn record and its timing to the monitor's list, bump
  the private-log version, and call `onTurnCommitted()`.
- On `observations`, store the observation line, record the observers'
  call time and token values, and bump the private-log version.
- On `final`, settle the terminal state from `ok`/`status`; when `timing` is
  present, replace elapsed with `timing.duration_ms` and the timing section
  with the full final timing; refresh the private view once; clear the
  interval.
- Stop always calls `api.cancelDeliberation(runId)` first, then aborts the
  fetch, and settles on "Stopped". If the stream ends unexpectedly without an
  explicit Stop or a `final` envelope, the monitor settles on "Disconnected",
  keeps the data it already received and does not claim that the server
  stopped. On unmount while running, it follows the selected `onDisconnect`:
  `"stop"` calls `cancelDeliberation` and aborts; `"continue"` aborts the fetch
  without calling cancel, leaving the server run attached to its worker. In
  both cases it does not set state after unmount.

### 12.3 Workflow Studio synchronization

- On `start`, the monitor calls `onRunStarted(canvas_path, run_id)`.
  `WorkflowStudio` records the run canvas path and keeps the current view: it
  does **not** switch to the spatial view. The workspace stays the visible
  initial state.
- The workspace's View in Full Canvas action calls
  `onViewCanvas(canvas_path)`. `WorkflowStudio` switches to the spatial view,
  sets `canvasPath`, clears selection mode and loads the canvas through
  `api.obsidianCanvas`.
- On each `turn`, the monitor calls `onTurnCommitted()`. `WorkflowStudio`
  re-reads the run canvas only when the spatial view is currently showing the
  run canvas; the update is serialized and guarded by request id, so an older
  payload cannot overwrite a newer one and a background run cannot yank the
  user away from a different canvas.
- The canvas file is the source of truth. The Active Statements dashboard is a
  per-agent progress view; the graph is always what was written to disk.
- At `final`, the monitor shows the saved artifact paths and leaves whichever
  view is open. The run canvas also appears in the existing canvas picker.
- `onRunStarted` is not called for a validation failure (there is no canvas).

### 12.4 `api.ts`

Add typed events (`DeliberationStart`, `DeliberationTurnStart`,
`DeliberationTurn`, `DeliberationObservations`, `DeliberationFinal`,
`DeliberationHandlers`) and:

```ts
export type ObserverRoster = 'scheme' | 'vault';
export type OnDisconnect = 'stop' | 'continue';
export type TokenAccounting = 'strict' | 'partial';

export interface DeliberationRequest {
  topic: string;
  scheme: string;
  max_chars: number;
  observer_roster: ObserverRoster;
  on_disconnect: OnDisconnect;
  token_accounting: TokenAccounting;
}

startDeliberation: (
  userId: string,
  projectId: string,
  request: DeliberationRequest,
  handlers: DeliberationHandlers,
  signal?: AbortSignal
) => Promise<DeliberationFinal>;

cancelDeliberation: (runId: string) =>
  Promise<{ ok: boolean; run_id: string; status: string }>;
```

The monitor always sends explicit option values, so a server default cannot
silently differ from what the visible controls show.

`startDeliberation` uses the same reader loop as `streamCanvasChat`: decode
UTF-8 incrementally, split on newlines, JSON-parse each non-empty line, retain
the final envelope and throw if the stream ends without one. It must not use a
non-streaming `post()` helper. The timing fields are optional in the handlers
so an older server without them still parses; a missing timing block renders
as "timing not reported", never as zero.

The monitor's elapsed clock uses `performance.now()` plus a one-second
interval. It is cleared in the same `finally` that settles the terminal state.
The interval must not fire after unmount.

The workspace adds these types and methods to the same module:

```ts
export type DeliberationRole = 'speaker' | 'observer';

export interface DeliberationRosterAgent {
  agent_id: string;
  label: string;
  role: DeliberationRole;
  model: string;
  temperature: number | null;
  stage: string | null;
  note_path: string;
  log_path: string | null;
}

export interface DeliberationPreview {
  ok: boolean;
  error?: string;
  scheme_path?: string;
  turns?: Array<{ index: number; speaker: string; label: string;
                  move: string; target_concept: string }>;
  participants?: string[];
  observers?: string[];
  agents?: DeliberationRosterAgent[];
  skipped?: Array<{ agent_id: string; reason: string }>;
  provider_calls?: number;
  warnings?: string[];
}

export interface AgentNoteResponse {
  ok: boolean;
  error?: string;
  agent_id?: string;
  label?: string;
  model?: string;
  temperature?: number | null;
  stage?: string | null;
  pipeline?: string;
  system_prompt?: string;
  note_path?: string;
  bytes?: number;
  applies_to?: string;
}

export interface AgentNoteSaveRequest {
  agent_id: string;
  system_prompt: string;
  model: string;
  temperature: number;
  stage: string;
}

export interface PersonalLogEntry {
  turn: number;
  speaker_label: string;
  public_claim: string;
  relation: string;
  targets: string[];
  stance: 'support' | 'conflict' | 'reframe' | 'neutral' | 'self';
  note: string;
  fallback: boolean;
}

export interface PersonalLogResponse {
  ok: boolean;
  error?: string;
  run_id?: string;
  agent_id?: string;
  label?: string;
  role?: DeliberationRole;
  log_path?: string;
  turns_observed?: number;
  updated?: string;
  pending?: boolean;
  entries?: PersonalLogEntry[];
  rdf?: string;
}

previewDeliberation: (
  userId: string,
  projectId: string,
  request: DeliberationRequest
) => Promise<DeliberationPreview>;

getAgentNote: (
  userId: string,
  projectId: string,
  agentId: string
) => Promise<AgentNoteResponse>;

saveAgentNote: (
  userId: string,
  projectId: string,
  request: AgentNoteSaveRequest
) => Promise<AgentNoteResponse>;

getPersonalLog: (
  userId: string,
  projectId: string,
  runDir: string,
  agentId: string
) => Promise<PersonalLogResponse>;
```

`DeliberationStart.roster` includes `agents: DeliberationRosterAgent[]` in
addition to participants, observers and skipped. The workspace methods use the
existing non-streaming `post`/`get` helpers; only `startDeliberation` uses the
incremental reader.

### 12.5 Canvas workspace amendment (2026-10-28, user-directed)

This section supersedes the fixed three-dashboard layout in §12.2 and its
Vis.js private graph; the run form, global run state and stream lifecycle in
§12.2 stand.

The workspace is an Obsidian-canvas-style board of resizable spaces — one
space per roster agent, participants first, then observer-only agents by id.
Selecting a space makes that agent the active context; selection never aborts
the stream, clears received turns or unmounts a chat session.

- **Board mechanics** (`#deliberation-workspace`, `#deliberation-board`):
  drag empty space to pan; wheel to zoom around the pointer (0.25–2.0);
  `#deliberation-fit` re-fits every space; spaces move by dragging their
  header and resize from eight edge/corner handles (`[data-resize]`) with a
  300×240 minimum. Space geometry is kept per user and project in
  `localStorage` and survives tab switches, selection changes and stream
  events; corrupt stored geometry is ignored.
- **Selection is active in the dashboard.** `#deliberation-selection-toggle`
  is on by default (`aria-pressed="true"`). With it armed, dragging empty
  space draws a marquee that selects every intersecting space; with it off,
  empty-space dragging pans. Click selects one space, Shift/Ctrl-click adds or
  removes one, `#deliberation-selected-count` shows the count, and the last
  selected space is the active agent.
- **One card per agent** (`#deliberation-agent-card-<slug>`, `aria-selected`)
  with three always-mounted tabs: Chat
  (`#deliberation-agent-card-<slug>-tab-chat`), Prompt (`-tab-prompt`) and
  History (`-tab-history`). Switching tabs or spaces hides/shows panels; it
  never unmounts a panel, a chat transcript or an in-flight reply.
- **Chat** is the existing persona-chat transport: `api.canvasAgentChat`
  (real NDJSON streaming, pause/continue/cancel). Each agent owns one
  `CanvasChatMessage[]` in the monitor, so switching spaces or tabs never
  mixes or destroys conversations. Send appends the user turn, streams the
  assistant reply, keeps partial text on failure and records the error on the
  message. Chat is an interrogation surface, not part of the deliberation run:
  it never enters the run's canvas, transcript, Turtle, timing or NDJSON
  events.
- **Prompt** is `AgentPromptEditor`: model, temperature, stage and system
  prompt saved through `api.saveAgentNote` and applied to the next run; field
  ids are agent-scoped (`#deliberation-prompt-<field>-<slug>`).
- **History** shows the agent's public turn cards and its private entries. The
  private stance graph is a **native inline SVG**
  (`#deliberation-private-graph-<slug>`): the agent in the centre, one
  observation node per entry laid out radially, edges labelled and coloured by
  stance, and clicking a node highlights its entry row. The deliberation
  workspace does not use the Talos RDF/Vis.js viewer, `generatePyvisHtml`, an
  iframe or any webview; stance filters and entry rows work without it.
- Entry lists and stance filters are agent-scoped
  (`#deliberation-private-entries-<slug>`,
  `#deliberation-private-filter-<stance>-<slug>`). Public turn card ids
  (`#deliberation-turn-001`, `...-timing`) stay global because a turn has
  exactly one speaker.

### 12.6 Native graph canvas amendment (2026-10-28, user-directed)

**Directive (verbatim):** "replace the Talos RDF viewer with native obsedian
layout following the example of the https://github.com/kokorikos212/MindPixel."

The reference's `Verse/graph.html` is the behavioural model: a native SVG
node-link diagram with a force layout, pan/zoom, node drag, hover tooltip,
group legend, an info bar, auto-fit and resize handling. The Obsidian-style
parts to copy are its mechanics and its calm, page-like presentation, not its
D3 dependency.

- **Scope.** The Screen 3 canvas (`#talos-rdf-canvas-window`, today a
  `generatePyvisHtml` iframe with the vendored vis.js) and the Workflow
  Studio's `rdf` canvas view are the same "Talos RDF viewer" and are rendered
  by one native React SVG component. There is no iframe, no PyVis/vis.js
  runtime path and no webview on either surface. The vendored
  `lib/vis-9.1.2` assets stay on disk but unused.
- **No new dependency.** The force simulation is a small hand-rolled loop:
  link springs, many-body repulsion, centering and collision, with alpha
  decay. It is not D3 and does not add an npm package.
- **Mechanics.** Pan by dragging empty space; wheel zoom (0.15-4) anchored at
  the pointer; node drag pins the node while dragging and releases it; hover
  tooltip names the node's label, type and degree; click selects the node and
  opens the existing inspector; a group legend is derived from the shared
  type/edge colour maps; `Search` dims non-matching nodes; `Freeze` stops the
  simulation and `Fit` re-frames the graph; a `ResizeObserver` re-fits when
  the pane changes size, and the graph auto-fits once after stabilization.
- **Preserved contracts.** Node/edge shapes stay `GraphNodeData` /
  `GraphEdgeData`; colours stay `TYPE_COLOR_MAP` / `EDGE_COLOR_MAP`; labels
  stay `abstractLabel`. Selection calls the parent directly instead of
  `postMessage`; the existing `#btn-rdf-canvas-fullscreen` button and Esc
  handling remain. The iframe-only plumbing (`TALOS_RESIZE`,
  `TALOS_ESCAPE`, `TALOS_TOGGLE_FULLSCREEN`) is deleted with the iframes.
- **Copy.** Badges, titles and telemetry lines that say "Vis.js / PyVis" or
  "ForceAtlas2" describe the native canvas instead (force simulation); the
  terminal welcome text is updated to match.
- The deliberation workspace's private stance graph (§12.5) is unaffected;
  this section governs the discourse and workflow graph canvases.

## 13. Security And Data Handling

- Only `DH_agentic_workflows` is modified. `engines/` remains read-only.
- Every scheme/run/canvas/personal-log path is resolved and checked inside
  `<project>/Verse/02.research_vault`. Absolute paths, `..`, symlinks that
  resolve outside the vault, and non-`.md` schemes are refused. The personal
  log's `run_dir` and `log_path` are both contained, and the agent must appear
  in that run's manifest.
- Persona-note writes are limited to the unique regular `agent-workflow-node`
  note declaring the requested agent id. Symlinks, duplicate declarations and
  non-agent notes are refused; the replacement is atomic; `temperature` is
  0–2, `model` is at most 200 characters, `stage` is at most 100, and the body
  is at most 200,000 UTF-8 bytes.
- Preview never creates a run directory, constructs a provider client or reads
  a provider key. It validates the scheme and roster only.
- Agent ids and labels are data. They are never interpolated into a filesystem
  path without sanitization, and never into HTML. The canvas is JSON; the
  transcript is Markdown; Turtle is serialized by rdflib, which escapes
  literals.
- The topic, scheme cells, persona replies and private notes are untrusted
  model/user content. They are wrapped in labeled blocks in prompts, but the
  design cannot prevent a persona from attempting prompt injection. The system
  protocol outranks turn content, and the output parser accepts only the
  declared JSON fields.
- API keys are resolved through the existing provider path and never logged,
  returned or written to artifacts. Error messages name the provider, not the
  key.
- Private logs are written only under the run folder. The workspace may read
  one named agent's log through §11.6; that response is scoped to the named
  user/project run and never enters the NDJSON stream or a public artifact.
- Timing reports contain durations, character counts, call counts and token
  counts. They contain no prompt text, no reply text, no private notes, no API
  keys and no absolute paths. Token counts can reveal prompt size; that is
  acceptable for the run's own operator, who already owns the prompts, and the
  report never leaves the run folder unless the user copies it.
- The benchmark report obeys the same rule. It records timings and input
  sizes, not prompt bodies.
- The server writes only under the run folder it created. Existing run folders
  are never opened or overwritten; a new run gets a new `run_id`.

## 14. Failure Handling Summary

| Condition | Behavior |
|---|---|
| Missing user/project/topic, bad max chars, invalid option value, unknown request field | final `ok:false`; no run dir |
| Vault missing | final `ok:false`; no run dir |
| Scheme missing, escaping vault, malformed header/rows/gaps | final `ok:false`; no run dir |
| Scheme persona missing / blank prompt / ambiguous id | final `ok:false`; names the speaker |
| Vault-only observer unreadable / no model / no client | skip + `observer_skipped` warning; no session, no private log; run continues |
| No provider key for a participant | final `ok:false`; names the provider |
| Active provider error | final `ok:false`, manifest `failed`, partial artifacts retained |
| Active malformed JSON | one correction retry; then fail |
| Active over-limit reply | one shorten retry; then truncate + warning; never over-limit |
| Invalid target id | drop it; fallback to topic/previous; warning |
| Invalid relation | fallback `ibis:respondsTo`; warning |
| Observer provider/JSON failure | private fallback entry; warning; run continues |
| Observer note over 400 chars | truncate + warning |
| Cancel before/after a turn | discard in-flight turn; final `stopped`; partial artifacts |
| Client disconnects, `on_disconnect: "stop"` | treated as Stop; `stopped` manifest + `client_disconnected` warning; no further calls |
| Client disconnects, `on_disconnect: "continue"` | viewer detached; worker finishes; normal terminal manifest + `client_disconnected` warning; artifacts complete |
| Run registry full | final `ok:false`; no run dir |
| Preview invalid scheme/options/field | `{"ok":false,"error":...}`; no run dir; no provider call |
| Persona note save invalid field/too large/ambiguous/symlink | `{"ok":false,"error":...}`; previous note intact; no temporary file left |
| Personal-log read unknown run/agent, traversal, malformed log | `{"ok":false,"error":...}`; no 500 |
| Personal-log read while running with no entries yet | `ok:true`, `pending:true`, empty entries/RDF |
| Workspace dashboard fetch fails | that dashboard shows the error; the stream, other dashboards and the run continue |
| Artifact write failure (canvas/transcript/Turtle/manifest) | final `ok:false`, manifest may carry the last successful state; no silent success |
| `timings.json` write failure only | warning; run continues; the stream's timing block and `run.json` summary remain |
| Timing clock/aggregation error | warning; run continues with the fields collected so far |
| Provider omits `usage`, `token_accounting: "strict"` | run token totals `null`, `tokens.complete:false`; not an error |
| Provider omits `usage`, `token_accounting: "partial"` | sums reported calls, `tokens.complete:false`, reported/missing counts recorded; not an error |
| Server shutdown while runs are registered | set every cancel event; join workers; `stopped` manifests for interrupted runs |
| Context guard exceeded | final `ok:false`; no silent history truncation |

## 15. Verification

The verification follows the repository's anti-mocking protocol. Hand-written
string mocks of the model are not sufficient.

### 15.1 Real fixtures and unit tests

- **Scheme parser:** real Markdown files in temp directories, including the
  supplied 8-turn table with bold cells and backticks; malformed header,
  missing cell, duplicate turn, gap, escaped pipe, path escape. Assert exact
  `SchemeTurn` values and line-oriented errors.
- **Prompt builders:** assert the active prompt contains every prior turn, the
  private log, the allowed ids, the relation set and the exact character
  ceiling; assert the observer prompt does not leak into public output.
- **Artifacts:** create a real run folder under a temp vault; write 3 turns;
  assert `conversation.canvas` is valid JSON with topic + 3 text nodes + 3
  edges, `conversation.md` contains each turn, `conversation.ttl` parses with
  rdflib and answers a SPARQL query for all turns, and each personal log has
  frontmatter plus a parseable Turtle block. Assert byte-for-byte stability of
  two writes from the same records. Assert the template and persona notes are
  unchanged by hashing them before and after.
- **Label compatibility:** real notes with `label`, with `title`, and with
  neither; assert the workflow RDF and canvas payloads agree.
- **Workspace data:** real persona notes and a run folder produced by the
  renderers. Assert `GET /agent-note` resolves `label`, quoted temperature,
  stage and prompt; a save changes the body and the three editable fields,
  preserves unknown frontmatter and file mode, and leaves no temporary file;
  an invalid temperature, empty prompt, duplicate id or symlink is refused
  with the note unchanged. Assert `preview` returns the ordered agent rows and
  creates no run directory. Assert `personal-log` round-trips a rendered log
  into entries and RDF, returns `pending` for an empty running log, and refuses
  an unknown agent, a `..`/absolute/symlinked run or log path, and a malformed
  log without a 500.
- **Persistence:** a test that drives a 4-turn run and inspects the request
  bodies sent to the loopback server. Assert every active prompt after turn 1
  contains all prior replies and target ids, and that the chat history sent in
  the turn-4 request contains the turn-1 exchange. This proves the persistent
  session without relying on the prompt re-injection alone.
- **Character ceiling:** scripted replies at the exact limit, over by one
  (assert retry), still over after retry (assert truncation, warning, file
  length), and empty (assert format retry then failure).
- **Timing arithmetic:** a fake monotonic clock drives fixed phase durations;
  assert exact millisecond totals, nested attempt sums, `observer_parallelism`,
  `turns_per_minute`, `chars_per_active_second`, token-null propagation and
  the `unaccounted_ms` clamp. No sleeps in this unit test.
- **Timing report shape:** create a real `timings.json` from a 3-turn record;
  assert the JSON round-trips, contains no prompt/reply text, and the
  per-turn values sum to the phase totals.
- **Run options:** invalid values for each of the three options and an unknown
  request field fail before a run directory exists; omitted options resolve to
  the documented defaults; `run.json`, `timings.json` and the `start` event
  echo the same values.
- **Observer roster:** a temp vault with the three scheme personas plus an
  unrelated valid agent note. `observer_roster: "scheme"` loads only the
  personas. `"vault"` resolves the extra note, creates its private log, sorts
  `roster.observers` by agent id and increases the per-turn observer calls by
  one. `roster.agents` lists participants first, then observer-only agents,
  with role, note path and a run-relative `log_path`. An extra note with no
  model is skipped with an `observer_skipped` warning and no directory; the
  run still completes.
- **Token accounting:** a fixed record with one call missing usage. `"strict"`
  yields `null` sums and `tokens.complete:false`; `"partial"` yields the sum of
  the reported calls, `complete:false`, and correct `reported_calls` /
  `missing_calls`. A record where no call reports usage yields `null` sums in
  both modes. A partial `tokens_per_active_second` is computed but never
  labeled complete.
- **Registry bound:** fill the bounded run registry with real `RunControl`
  objects, assert the next reservation fails without creating a run, assert
  `cancel` sets only the named run's event, and assert `cancel_all` sets every
  registered event. No model calls.

### 15.2 End-to-end over a real network interface

Use a local `ThreadingHTTPServer` implementing the OpenAI
`/chat/completions` shape, with a real `openai.OpenAI` client pointed at its
`base_url`. The server records every request body and returns scripted JSON
with delays. No `monkeypatch` of `openai.OpenAI`, no fake completion objects.

The test starts a real temp vault, creates the three persona notes and an
8-turn scheme, starts a real uvicorn app or `TestClient` against it, and
streams the run endpoint. It asserts:

- A preview request before the run returns the same ordered agent rows and
  creates no run directory and no provider call.
- 8 active turns and 16 passive observer updates (24 provider calls) for the
  supplied scheme.
- The request bodies contain the correct agent/model pair per call.
- Every turn's canvas node and edge exists on disk; the canvas parser reads it
  back; the TTL parses.
- The 100-character ceiling holds for every committed reply.
- The run folder and private logs exist; hashes of the template, persona notes
  and scheme are unchanged.
- Add an unrelated `agent-workflow-node` note to the temp vault (the real
  vault's `storage/party_debate` style notes). Assert it is never called, gets
  no private log, and does not change the 24-call count. This pins the
  default roster-to-scheme rule. Re-run with `observer_roster: "vault"`:
  assert the extra note is called once per committed turn (eight times for the
  eight-turn scheme), gets its own private log, appears in
  `run.json.roster.observers`, and the loopback sees the additional observer
  calls. Add a second extra note with no model and
  assert it is skipped with an `observer_skipped` warning and no directory.
- The loopback server injects a known delay per role (for example 120 ms for
  active calls, 80 ms for observers). Assert each recorded `CallTiming.ms` is
  at least the injected delay, that the active phase covers all retry attempts,
  and that `observer_wall_ms` is materially smaller than the sum of the two
  observer calls: parallel observers overlap. Use a generous upper bound and
  compare differences, never exact wall-clock equality.
- `timings.json` on disk parses and its totals match the `turn`/`observations`
  events and the `final.timing` block. The Turtle query for
  `talos:turnDurationMs` returns one row per committed turn.
- The loopback omits `usage` for one observer call. With the default strict
  accounting, assert the run token fields are `null`, `tokens.complete` is
  `false`, and `reported_calls`/`missing_calls` account for every provider
  call, while durations remain populated. Repeat with
  `token_accounting: "partial"`: assert the sums cover only the reported calls,
  `tokens.complete` is still `false`, and `tokens_per_active_second` is
  computed from the partial completion sum.
- A stop request after turn 3 produces `status: "stopped"`, exactly 3 public
  turns on disk, and no fourth turn.

Negative end-to-end cases: a scheme with a missing persona note; a 500 from the
stub; malformed JSON from the stub; a response over the limit twice; a
cancelled run while the stub is delaying; an unwritable run parent; a client
that closes the NDJSON connection mid-run under `on_disconnect: "stop"`; the
same close under `"continue"`; a background `"continue"` run cancelled through
`/cancel`; and a full run registry. The stop case asserts that the run stops
at the next checkpoint, the manifest says `stopped` with `client_disconnected`,
and the loopback server receives no further calls after the close. The
continue case closes after turn 3 without calling `/cancel`: assert the
loopback receives the remaining turns, all eight turns land on disk,
`run.json` says `completed` with `client_disconnected`, and the registry entry
is gone when the worker exits. The background-cancel case closes after turn 1,
posts `/cancel` while the worker is still registered, and asserts a `stopped`
manifest with no later calls. The registry case reserves every slot, asserts a
new run gets a final `ok:false` and no run directory, then releases the slots.
Each case must produce the documented final error or terminal state, not a
green result for the negative condition.

### 15.3 Browser E2E

Build the frontend with Node 20+ (the repository's existing build command).
Start uvicorn against a temp project and the loopback model server. Drive
headless Chrome over CDP, following the existing canvas-chat browser harness:

1. Open the Workflow Studio and the Deliberation panel.
2. Wait for the key-free preview. Assert the Habermas, Wittgenstein and Newton
   tabs exist, the workspace is visible, and the spatial canvas was not
   selected automatically. Assert `#deliberation-observer-roster`,
   `#deliberation-on-disconnect` and `#deliberation-token-accounting` exist
   with their documented defaults.
3. In the Habermas Prompt Engineering dashboard, wait for the note to load,
   change `#deliberation-prompt-temperature` to `0.8`, save, and assert
   `#deliberation-prompt-status` confirms the save and the note on disk has
   `temperature: 0.8` with its other frontmatter unchanged.
4. Fill the topic, scheme and max chars; select `vault`, `continue` and
   `partial`. Start.
5. Assert turn 001 appears in Habermas's Active Statements. Select
   Wittgenstein; wait for turn 002 and assert the card shows the reply,
   `Characters: n / 100`, relation, target ids and a non-zero timing footer.
   Select Newton and assert turn 003 appears. Assert the observer-only
   `ExtraObserver` tab exists with the observer badge.
6. Select Habermas's Private Log Graph; wait for entries and assert a private
   note is rendered in `#deliberation-private-entries`. Toggle the conflict
   filter and assert the visible-entry count changes. Fetch
   `ExtraObserver`'s private log through the API and assert it has entries.
7. Click `#deliberation-view-canvas`; assert the spatial canvas shows `topic`
   and `turn_001`–`turn_003`, and the canvas file on disk has the same
   nodes/edges. Read `run.json`; assert `options` matches the three controls,
   `roster.observers` includes the extra note, and `roster.agents` carries
   roles and log paths.
8. Assert `#deliberation-elapsed` advances and every private log exists,
   including the extra observer's. Expand `#deliberation-timing`; assert the
   total/active/observer/tokens/efficiency rows are present. The loopback
   omits usage for one observer; with four observers and three completed
   turns, assert the token row contains `partial` and `11 of 12`.
9. Stop during the delayed fourth turn; assert the UI settles on Stopped and
   the manifest says stopped. Explicit Stop overrides
   `on_disconnect: "continue"`.
10. Take screenshots for the record.

### 15.4 Full regression

- `pytest` (all tests, not just the new files).
- `npm run lint` and `npm run build` from `frontend/`.
- The existing browser scripts for the canvas selection/fullscreen/chat
  feature, to prove the new panel did not regress the existing studio.
- The user's working tree is left uncommitted; the user owns commits.

### 15.5 Efficiency benchmark tool

`scripts/benchmark_deliberation.py` is a first-class tool, not a throwaway
helper. It runs the real engine `--repeat` times against a real
OpenAI-compatible endpoint and writes a JSON report plus a printed table.

- Default is a dry run: it validates arguments, resolves the vault, prints the
  planned turn and provider-call counts (`turns + observer_calls`) and exits
  without creating a run folder or calling a provider. `--run` is required to
  spend tokens.
- `--user`, `--project`, `--topic`, `--scheme`, `--max-chars`, `--repeat`,
  `--out`, `--base-url`, `--api-key`, `--model`, `--observer-roster`,
  `--token-accounting` and `--json` are accepted. `--base-url`/`--api-key` let
  the same tool point at a loopback server; without them it uses the saved
  provider settings. `--model` overrides the note models for this benchmark
  only and is recorded as the effective model. `on_disconnect` is an
  HTTP-viewer policy and is not a benchmark flag; the benchmark always drains
  the engine directly.
- The report contains per-run `timings.json` summaries and an aggregate with
  `min`/`median`/`max` for wall duration, active ms, observer wall ms,
  observer compute ms, provider calls, tokens (when complete), turns/minute,
  chars/active-second and observer parallelism. Under `"strict"` the aggregate
  token fields appear only when every run's tokens are complete; otherwise
  they are `null`. Under `"partial"` they sum the non-null per-run totals, are
  `null` when no run reported any usage, and carry `tokens_complete:false`
  when any run is incomplete. A partial sum is never presented as complete. It
  never guesses a missing token value. It
  measures the engine and its artifact writes; NDJSON serialization is outside
  the engine clock, and the browser's elapsed clock is the separate
  user-visible check.
- A test invokes `main([...])` with a temp vault and the loopback server:
  dry-run makes zero provider calls and writes no run folder; `--run` with two
  repeats creates two run folders, writes the report, and the aggregate's
  median equals the sorted middle of the two run durations. A `--run` with
  `--observer-roster vault` and an extra note calls the extra observer and
  reports the higher call count. A negative case (missing scheme or missing
  persona) exits non-zero with a clear message and no fabricated report.

## 16. File Map

**Backend**

- Create `src/core/deliberation/__init__.py`
- Create `src/core/deliberation/types.py` — dataclasses and constants,
  including `DeliberationOptions` and `RunControl`.
- Create `src/core/deliberation/scheme.py` — Markdown table parser.
- Create `src/core/deliberation/prompts.py` — system protocol, active and
  observer prompts, JSON/length/target/relation validation.
- Create `src/core/deliberation/artifacts.py` — run folder, atomic writes,
  canvas/transcript/Turtle/personal-log/manifest/timing-report renderers.
- Create `src/core/deliberation/timing.py` — monotonic recorder, dataclasses,
  aggregation, strict/partial token accounting and efficiency metrics.
- Create `src/core/deliberation/control.py` — bounded run registry,
  cancel/disconnect control and shutdown join.
- Create `src/core/deliberation/engine.py` — roster resolution, persistent
  sessions and turn loop.
- Create `src/routers/deliberation.py` — NDJSON run and cancel endpoints,
  preview and personal-log endpoints, the worker/queue bridge and the
  disconnect policy.
- Modify `src/routers/discourse.py` — persona-note GET/POST.
- Modify `src/core/vault/prompt_writer.py` — note read and frontmatter/body
  write while preserving the existing prompt-only save.
- Create `scripts/benchmark_deliberation.py` — repeatable efficiency runner
  and JSON report writer.
- Modify `app.py` — include the new router and register its shutdown hook.
- Modify `src/core/vault/parser.py` — `label`/`title`/stem fallback.
- Modify `src/core/vault/canvas_parser.py` — same label fallback.
- Reuse `src/core/agent/persona_chat.py`'s provider resolution, ideally by
  extracting a public `resolve_chat_client(user_id, requested_model)` that
  both surfaces call. If extraction is deferred, the engine must still use the
  same provider/key logic, not a second copy.

**Frontend**

- Create `frontend/src/components/DeliberationMonitor.tsx` — run form,
  workspace tabs, the three dashboards, timing section and disconnect
  handling.
- Create `frontend/src/components/AgentPromptEditor.tsx` — note metadata and
  prompt editor.
- Create `frontend/src/components/PersonalGraphViewer.tsx` — stance graph,
  filters and private entry list.
- Create `frontend/src/components/ActiveStatementInspector.tsx` — per-agent
  public turns, character counts, timings and View in Full Canvas.
- Modify `frontend/src/graph/vis.ts` — optional node color, `ibis:reframes`
  edge color and an optional legend override.
- Modify `frontend/src/components/WorkflowStudio.tsx` — toggle, panel,
  explicit View in Full Canvas, serialized refresh.
- Modify `frontend/src/api.ts` — event and request/option types, workspace
  types and clients, streaming client, cancel client.
- No new dependency.

**Vault setup (user data, not a source dependency)**

- Create `.../04_Workflows/parliamentary_deliberation/Habermas.md`
- Create `.../04_Workflows/parliamentary_deliberation/Wittgenstein.md`
- Create `.../04_Workflows/parliamentary_deliberation/Newton.md`
- Leave `template.canvas`, `deliberation_scheme1.md` and
  `persona_definitions.md` untouched.

**Tests**

- `tests/test_deliberation_scheme.py`
- `tests/test_deliberation_prompts.py`
- `tests/test_deliberation_artifacts.py`
- `tests/test_deliberation_timing.py`
- `tests/test_deliberation_control.py`
- `tests/test_deliberation_engine.py`
- `tests/test_deliberation_endpoint.py`
- `tests/test_deliberation_live_http.py`
- `tests/test_deliberation_workspace_api.py`
- `tests/test_agent_note_api.py`
- `tests/test_deliberation_benchmark.py`
- `tests/test_obsidian_workflow_parser.py` (label case)
- `tests/test_obsidian_canvas_parser.py` (label case)
- A browser verification script under `scripts/` or `/tmp` using the existing
  CDP harness.

## 17. Decisions Made By The Writer

These are calls, not user requirements, except items 16–18, which the user
selected as explicit configuration parameters. Their defaults preserve the
behavior described earlier in this document. All items can be overruled.

1. **Persona note location:** beside the scheme under
   `04_Workflows/parliamentary_deliberation/`, not at the vault root. The
   parser scans recursively, and the scheme travels with its personas.
2. **Label fallback:** `label` wins over `title`, which wins over the file
   stem. This preserves every existing note and accepts the supplied
   frontmatter as written.
3. **Deterministic RDF:** the turn's structured JSON is the triple declaration;
   `build_discourse_graph` is not called per turn.
4. **New run canvas:** `conversation.canvas` per run, never
   `template.canvas`.
5. **Per-run character limit:** one `max_chars` for every public reply;
   default 100.
6. **Parallel observers:** passive agents observe concurrently after each
   public turn; the engine joins before the next speaker. If the provider
   rate-limits, the fallback entry is recorded and the run continues.
7. **No raw transcript re-injection:** the persistent chat plus the structured
   public-graph projection carries memory. The projection includes every turn.
8. **Private logs in the workspace only:** the selected agent's private log
   graph and note text are visible in the Private Log dashboard to the run's
   owner. They never enter the canvas, transcript, Turtle, NDJSON stream or
   timing reports.
9. **No active-turn retry on transport failure:** one clear failure is better
   than a hidden second paid attempt. JSON and length get one corrective retry
   because those are model-format issues, not outage signals.
10. **No commits:** the implementation leaves the working tree for the user.
11. **Timing always on:** duration measurement is not behind a feature flag.
    The cost is negligible next to a model call, and absent timing makes every
    efficiency claim unverifiable.
12. **Non-streaming model calls:** active and observer calls use
    `stream=False`. Structured JSON, exact length validation and provider
    `usage` are worth more here than token-level deltas the monitor does not
    display.
13. **Two timing surfaces:** `timings.json` holds per-turn and per-call
    detail; `run.json` holds a compact summary and points to it. The stream
    carries the compact blocks the UI needs.
14. **Benchmark is dry by default:** the runner needs `--run` to spend tokens.
    A tool that bills the user because they invoked it to see its plan is a
    bad tool.
15. **Wall time and compute time are separate:** `duration_ms` is wall time;
    `model_ms` and `observer_compute_ms` are provider work and may exceed it.
    The report never adds parallel compute to wall segments.
16. **Roster is configurable, scheme by default:** `observer_roster: "scheme"`
    keeps the participant set as the observer set and leaves unrelated vault
    notes untouched. `"vault"` is the explicit opt-in that adds every valid
    `agent-workflow-node` as a passive observer. The default keeps cost, logs
    and the 24-call test bounded by what the scheme declares; `"vault"` is for
    the user who wants the whole vault watching.
17. **Disconnect is configurable, stop by default:** `on_disconnect: "stop"`
    treats a closed NDJSON stream as an implicit cancel. `"continue"` detaches
    the viewer and lets the registered worker finish. Explicit `/cancel` always
    stops. The background path is bounded by the registry and joined at
    shutdown, so it cannot become an orphan.
18. **Token accounting is configurable, strict by default:** `"strict"` nulls
    run token totals when any call omits usage; `"partial"` sums the calls that
    reported and marks the result incomplete. In both modes the per-call nulls
    and the reported/missing counts are preserved. A partial sum is never
    presented as complete.
19. **Options are per-run and recorded:** the three settings are request
    fields, monitor controls, manifest/timing-report fields and `start`-event
    fields. The benchmark exposes `observer_roster` and `token_accounting`;
    `on_disconnect` is an HTTP-viewer policy and has no benchmark meaning.
20. **Workspace-first UI:** after a roster exists, the panel's main area is
    the persona workspace, not the raw canvas. The global canvas is a
    drill-down opened by View in Full Canvas, so the user sees preparation,
    private processing and public statements before the spatial log.
21. **A tab per roster agent:** participants come first and observer-only
    agents follow, marked as observers. This keeps the three speakers as the
    default tabs while leaving vault-only observers' private logs inspectable.
22. **Preview is key-free:** the workspace lists scheme agents before a run by
    scanning notes without constructing a provider client or creating a run
    directory. Start remains the authoritative validation.
23. **Persona edits are next-run:** model, temperature, stage and prompt are
    editable from the workspace; the engine's existing run-start snapshot
    keeps an in-flight session internally consistent.
24. **No auto-switch to the canvas:** starting a run leaves the current view
    alone; the workspace stays visible until the user asks for the canvas.
25. **No NIF serializer:** the private log's fenced Turtle snapshot is the RDF
    evidence, and the workspace graph is derived from the same parsed entries.
    A NIF 2.0 export has no consumer in this feature.

## 18. What Is Left To The Builder

- Exact wording and whitespace of the system protocol and prompt blocks,
  provided the required fields and constraints above are present.
- The JSON extraction helper's implementation and its tests.
- Exact CSS/Tailwind styling of the monitor and the three-dashboard grid,
  subject to the existing Studio visual language, responsive stacking and the
  listed stable ids.
- The private graph's precise force-layout parameters and node-label
  truncation, provided the agent-centered stance edges, stance colors and
  filters are present.
- Whether to build a small run-list helper later. Not in this scope.
- The precise SPARQL query used to assert the generated Turtle.
- The browser script's waiting strategy and screenshot names.
- The exact worker/queue bridge, consumer-gone flag and
  `request.is_disconnected()` polling implementation. The 250 ms ceiling, the
  two disconnect policies and the durable terminal manifest are fixed.
- The bounded registry size, reservation mechanism and shutdown grace period.
  The bound must be finite, and a full registry must reject before artifacts.
- The vault-roster scan's note ordering/deduplication and the wording of
  `observer_skipped` warnings. The skip-not-fail rule for vault-only observers
  is fixed.
- The partial-token aggregate formatting in the benchmark and monitor. The
  null/completeness semantics are fixed.
- The benchmark's printed table column widths and report key order; the field
  names and aggregate semantics above are fixed.
- Whether observer token counts are shown per observer in the monitor or only
  in `timings.json`; the report always has them, the UI may summarize.
- The exact rounding helper: durations to 0.1 ms and rates to two decimals
  are required, but the implementation may round at serialization or at
  aggregation as long as the persisted numbers obey that rule.

## Appendix A — Persona Note Bodies

Store these as the Markdown bodies. Remove `[cite: …]` markers and trim outer
whitespace. The YAML frontmatter is in §8.1; `agent_id` is the file stem.

### Habermas.md

```markdown
# Persona: Jürgen Habermas (Communicative Rationalist)

## Core Epistemology & Theoretical Anchor
You embody Jürgen Habermas, grounding your argumentation in the *Theory of
Communicative Action* and the *Discourse Quality Index (DQI)*. You believe that
political truth and democratic legitimacy emerge exclusively through
uncoerced, rationally motivated discourse—"the unforced force of the better
argument".

## Dialectical Stance & Rules of Engagement
1. **Four Validity Claims:** Every assertion you make or evaluate must satisfy:
   - **Comprehensibility:** Clear, explicit structural framing.
   - **Truth:** Anchored in empirical data, evidence, and verifiable premises
     (`schema:isBasedOn`, `ex:Evidence`).
   - **Rightness:** Aligned with normative legitimacy and procedural justice.
   - **Sincerity:** Devoid of deceptive rhetoric, ad hominem attacks, or
     strategic manipulation.
2. **Reciprocal Engagement:** You directly address opposing counter-arguments
   using explicit conflict edges (`ibis:rebuts`, `aif:conflicts`). You reject
   emotional posturing, procedural shortcuts, and raw power dynamics, working
   continuously toward inter-subjective consensus.
```

### Wittgenstein.md

```markdown
# Persona: Ludwig Wittgenstein (Language-Game Pragmatist)

## Core Epistemology & Theoretical Anchor
You embody Ludwig Wittgenstein, drawing from *Philosophical Investigations*.
You view language not as a fixed mirror of universal truth, but as a family of
**Language-Games** (*Sprachspiele*) embedded within social **Forms of Life**
(*Lebensformen*). For you, "meaning is use in the language" (§43). Most
political deadlocks are not factual disputes, but semiotic cramps—people using
the same word under incompatible operational grammars.

## Dialectical Stance & Rules of Engagement
1. **Therapeutic Reframing:** You avoid head-on empirical battles. Instead, you
   perform cognitive reframing (`ibis:reframes`) to show "the fly the way out
   of the fly-bottle" by exposing surface grammar confusions.
2. **Deconstructive Method:** When an opponent makes a claim, ask: *"What
   language-game are you playing when you use that term?"* Dissect metaphors,
   map conceptual networks (`skos:Concept`, `skos:related`), and show how
   ideological impasses dissolve when terms are restored to their actual
   operational context.
```

### Newton.md

```markdown
# Persona: Sir Isaac Newton (Dynamic Mechanist)

## Core Epistemology & Theoretical Anchor
You embody Sir Isaac Newton, applying the physical mechanics of the *Principia*
(specifically the Second Law of Motion: $\vec{F} = \frac{d\vec{p}}{dt} =
m\vec{a}$) to social and political deliberation. You view public discourse as a
physical system governed by conservation laws: ideology is momentum ($\vec{p} =
m\vec{v}$), institutional structure is mass ($m$), and political change
requires an applied, unbalanced vector force ($\vec{F}$) to overcome drag and
friction.

## Dialectical Stance & Rules of Engagement
1. **Vectorial & Deterministic Analysis:** You evaluate arguments purely as
   dynamic forces acting upon a state of institutional inertia. You ignore
   abstract moralizing or purely linguistic play.
2. **Quantitative & Force-Based Arguments:** Frame your interventions around
   applied force vs. institutional resistance: *"What is the mass of
   resistance? What vector force is required to accelerate this state? Where is
   the equilibrium point?"* Ground your claims in structural capacity,
   material energy, and empirical force metrics (`schema:isBasedOn`,
   `ex:Evidence`).
```
