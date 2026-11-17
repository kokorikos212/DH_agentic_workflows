# Deliberation Memory — Increment 1 Design

**Date:** 2026-11-17
**Scope approved by the human partner:** Option C, Increment 1 only.

## Intent

Formal deliberation is the one agent surface that never consults persona
memory. Interactive chat, canvas experiments and branching all call
`prepare_turn()`; deliberation builds a fixed system prompt and a per-turn
user prompt without retrieval. That makes party personas argue from
parametric knowledge alone, leaves the archive unused during formal debate,
and makes a memory ablation impossible.

This increment wires persona memory into deliberation behind one
`memory_enabled` flag, introduces `AgentTurnBuilder` as the shared
turn-assembly factory, and freezes the run provenance needed to compare
memory-on and memory-off runs. It deliberately stops before structured
evidence (`schema:isBasedOn`) so the ablation can be verified first.

## Goals

- Deliberation speakers and observers consult their own persona archive on
  every turn when `memory_enabled` is true.
- The retrieval evidence reaches the model through the per-turn **user**
  prompt while the persistent session's system prompt stays byte-identical.
- `memory_enabled=False` is a clean ablation: no store is opened, no
  embedding model is loaded, and every turn records an explicit `disabled`
  trace.
- `run.json` freezes: per-participant `prompt_sha256`, per-participant
  generation parameters, and per-turn retrieval traces
  (`query`, `reason`, `retrieved_chunk_ids`) plus a deterministic
  `memory_snapshot_digest`.
- The same `AgentTurnBuilder` API is general enough for chat, experiment and
  observe modes later, but only deliberation is migrated now.

## Non-goals

- No `evidence_ids` in the speaker JSON, no evidence nodes, no
  `schema:isBasedOn` triples, no RDF serializer changes. That is Increment 2.
- No migration of `persona_chat.py`, `experiment/runner.py`,
  `experiment/branching.py` or `peer_messages.py`.
- No frontend control for the new flag; the API, preview and start event
  expose it, and the TypeScript types are updated for parity.
- No change to the deliberation speaker/observer output schema or to the
  public Markdown/canvas layout.

## Constraints

- **Persistent sessions (§9.3).** `PersonaSession.system_prompt` is fixed at
  run start and every successful exchange is appended to `history`.
  `prepare_turn()` normally appends the memory block to the system prompt;
  appending it there per turn would rebuild the session, discard history and
  change the conversation the model sees. The block therefore travels in the
  per-turn user message.
- **One memory implementation.** `prepare_turn()` already owns the gate,
  token-capital estimate, status block, anti-injection guard and trace. The
  builder composes around it rather than reimplementing `consult()`.
- **Failures are traces, never failed turns.** A missing store, unreadable
  archive, bad `TALOS_RAG_*` value or embedding failure becomes `reason:
  "error"` with a status block; the deliberation continues.
- **Observer concurrency.** Observers run in a thread pool. The builder is
  immutable after construction; Qdrant access is already serialized by the
  store's `RLock`, and the embedding model is process-cached.
- **Verification is end-to-end.** Tests use the real loopback
  OpenAI-compatible server (`tests/deliberation_stub.py`) and a real
  embedded Qdrant store seeded with real chunks. Hand-crafted string mocks
  of the provider or the store are not acceptable evidence.

## Approaches considered

- **A — Prompt-only, no factory.** Inject retrieved text directly in
  `engine.py`. Smallest diff, but creates a sixth assembly path and leaves
  the duplication the audit identified.
- **B — Structured evidence now.** Also add `evidence_ids` to the speaker
  JSON and emit weighted `isBasedOn` triples. Moves Jc/DQI in one step, but
  mixes two behavioural changes and makes the memory ablation harder to
  attribute.
- **C — Staged (chosen).** Increment 1 builds `AgentTurnBuilder`, migrates
  deliberation, records provenance; Increment 2 adds structured evidence.
  The human partner approved this staging.

## Design

### 1. `AgentTurnBuilder`

New module `src/core/agent/turn_builder.py`.

```python
@dataclass(frozen=True)
class AgentTurn:
    system_prompt: str          # unchanged, sent as the system message
    user_prompt: str            # mode prompt + optional [MEMORY STATUS]
    trace: Dict[str, Any]       # prepare_turn trace
    context: Optional[RetrievalContext]
    prompt_sha256: str          # sha256(system_prompt)
    memory_enabled: bool
    mode: str                   # "deliberate" | "observe"

class AgentTurnBuilder:
    def __init__(self, *, user_id, memory_enabled=True,
                 settings=None, consult_fn=None): ...

    def build(self, *, mode, agent_id, system_prompt, mode_prompt,
              query, history=(), token_capital=None) -> AgentTurn: ...
```

Behaviour:

- Validates `mode` against `("deliberate", "observe")`, non-empty
  `agent_id`, and string prompts.
- Computes token capital with `remaining_token_capital()` using the real
  system prompt, the mode prompt, the session history and
  `MEMORY_STATUS_RESERVE_CHARS`.
- Calls `prepare_turn(..., attach_to="user", message_prompt=mode_prompt)`
  with `allow_tool=False`.
- When `memory_enabled` is false, calls `prepare_turn` with
  `replace(settings, enabled=False)`: no store is opened, the mode prompt is
  returned byte-for-byte, and the trace says `disabled`.
- Catches settings failures exactly as the existing callers do, returning
  the mode prompt plus an `error` trace.
- `prompt_sha256 = sha256(system_prompt.encode("utf-8")).hexdigest()`.

### 2. `prepare_turn` user attachment

Extend `src/core/rag/turn.py` without changing existing callers:

- `MemoryTurn` gains `message_prompt: str = ""`.
- `prepare_turn` gains `attach_to: Literal["system", "user"] = "system"`
  and `message_prompt: str = ""`.
- `attach_to="system"` preserves today's byte-for-byte behaviour.
- `attach_to="user"` leaves `prompt == system_prompt` and puts the composed
  memory block (status + guard + records) on `message_prompt`; a disabled
  context returns the message prompt unchanged.
- Existing tests for chat/experiment/branching remain untouched.

### 3. `memory_enabled` option

- Add `memory_enabled: bool = True` to `DeliberationOptions`.
- `validate_options` rejects non-bool values by name.
- Router accepts `memory_enabled` in run and preview bodies; the start
  event's `options` block and `run.json` record it.
- `preview_deliberation` reports it.
- TypeScript `DeliberationRequest` / `start.options` gain the field
  (`optional` on the request for compatibility).

### 4. Retrieval queries

Built in `engine.py`, not in the prompt module:

- **Active speaker:** topic, dialectical move, target concept, ontology
  hint, and the most recent public claim from another speaker (or the most
  recent claim if the speaker has no opponent yet).
- **Observer:** topic plus the newly published turn's label and reply.

Both are capped to the existing context budget; empty queries produce the
gate's `no-query` trace rather than an error.

### 5. Engine integration

- One immutable `AgentTurnBuilder` per run, constructed from
  `user_id` and `options.memory_enabled`.
- Active turn: build the mode prompt, build the agent turn, send
  `turn.user_prompt` through `_complete`, and append a memory record
  **before** the provider call so a failed call is still auditable.
- Observer turn: `_observe_turn` builds its memory-aware prompt and returns
  its memory record alongside the existing entry/calls/outcome; the record
  is appended even on transport or parse fallback.
- Format-correction and shorten calls stay on the same persistent session
  and do not re-retrieve; the active prompt already carries the block.
- After the observer wall, `ArtifactStore.write_memory(...)` rewrites
  `run.json`; `_finalize` also passes the latest records to
  `write_terminal`.

### 6. Provenance in `run.json`

`ArtifactStore` retains the retrieval records and writes:

```json
{
  "memory": {
    "enabled": true,
    "snapshot_digest": "<sha256>",
    "retrievals": [
      {
        "turn": 1,
        "role": "active",
        "agent_id": "habermas",
        "query": "...",
        "reason": "retrieved",
        "retrieved_chunk_ids": ["chunk-1", "chunk-2"]
      }
    ]
  },
  "roster": {
    "agents": [
      {
        "agent_id": "habermas",
        "prompt_sha256": "<sha256 of the exact system prompt>",
        "temperature": 0.7,
        "top_p": null,
        "seed": null,
        "max_tokens": null
      }
    ]
  }
}
```

- `prompt_sha256` hashes `build_system_prompt(profile.system_prompt,
  max_chars)` — the exact static system message the session sends.
- `seed`, `top_p`, `max_tokens` are optional per-persona frontmatter fields
  (`seed`, `top_p`, `max_tokens`), parsed like `temperature`. When present
  they are passed to every provider call for that persona; when absent they
  are recorded as `null` so the run documents that provider defaults were
  used. This is my call: recording unset values without wiring them would
  not be provenance.
- `memory.snapshot_digest = sha256(canonical_json({"enabled": ...,
  "retrievals": sorted(retrievals)}))` using sorted keys and compact
  separators. Full chunk text is never copied into `run.json`; only ids.
- `write_turn` and `write_terminal` gain an optional `memory` argument with
  a default that preserves existing callers; `write_memory` updates the
  manifest without rewriting public artifacts.

## What is left to the builder

Helper names, exact dataclass field placement, test file organization and
the order in which engine call sites are migrated. The builder must keep the
speaker/observer JSON schema, personal-log format, canvas and RDF serializer
untouched.

## Verification

- Unit tests for `AgentTurnBuilder`: enabled vs disabled, byte-identical
  mode prompt when disabled, trace shape, prompt hash, error path.
- `prepare_turn` tests: existing behaviour unchanged; user attachment puts
  the block only in `message_prompt`.
- Real end-to-end deliberation test: real loopback provider + real seeded
  Qdrant store; assert the retrieved record text appears in the provider's
  user prompt, the system prompt is unchanged, `run.json` carries the
  expected trace and digest, and `prompt_sha256` matches the built system
  prompt.
- Ablation test: same vault with `memory_enabled=False` opens no store
  (embedding model not loaded), records `disabled` traces, and leaves the
  prompts unchanged.
- Negative tests: missing store, retrieval error and low token capital
  never fail a run; disabled turn does not create a store directory.
- Generation-parameter test: a note declaring `seed`/`top_p`/`max_tokens`
  sends them on the real loopback request and records them in `run.json`.
- Existing deliberation, RAG and endpoint suites must stay green.
