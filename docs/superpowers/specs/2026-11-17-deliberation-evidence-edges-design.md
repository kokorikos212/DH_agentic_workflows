# Deliberation Evidence Edges — Increment 2 Design

**Date:** 2026-11-17
**Builds on:** the merged Increment 1 commit `8d0e963` / merge `564008e`.

## Intent

Increment 1 grounds a deliberation turn in the speaker's archive but only
puts the retrieved records in the prompt. The public turn graph still has no
evidence nodes, so `Jc` and the justification half of `DQI` stay at zero.
This increment makes a speaker's grounded claim carry verifiable
`schema:isBasedOn` edges and `ex:justificationWeight` values, so the existing
metric presets respond to actual retrieval.

## Goals

- Extend the speaker envelope with optional `evidence_ids: list[str]`.
- Validate every returned id against the records the speaker was actually
  shown in its `[MEMORY STATUS]` block.
- Keep verified ids; strip fabricated ids and record them in `run.json`.
- Emit evidence nodes, `schema:isBasedOn` edges and proportional
  `ex:justificationWeight` values into `conversation.ttl`.
- Leave ungrounded turns with no `ex:justificationWeight` triple at all.
- Prove with a real loopback provider and real embedded Qdrant that
  `compile_run_metrics()` produces non-zero `Jc` and `DQI` for a grounded
  claim, and zero `Jc` for an ungrounded one.

## Non-goals

- No change to the observer envelope (`stance`/`note` only).
- No prose citation scraping from the reply text; evidence is structured.
- No change to `memory_snapshot_digest`; evidence gets its own run.json block.
- No change to the canvas/Markdown/private-log formats.
- No automatic compiler invocation from the engine; `compile_run_metrics()`
  remains the explicit post-run step and the test calls it.

## Constraints

- The speaker JSON must remain backward-compatible: missing `evidence_ids` is
  valid and means "no evidence cited".
- A turn with retrieval `used=False` (disabled, no memory, no-query,
  low-token-capital, low-relevance, error) has an empty allowed set. The
  model never saw candidate ids, so any id it returns is rejected.
- Verification is against the retrieval context, never against the model's
  claim that an id exists.
- `Jc` sums per-evidence weights and falls back to the claim's direct weight
  only when there are no evidence edges. The weight policy must therefore put
  a non-zero weight on each verified evidence node, not only on the claim.
- The cached MiniLM and embedded Qdrant fixtures are real; no provider or
  store mocks.

## Approaches considered

- **Post-hoc citation parsing.** Regex the reply for bracket ids. Rejected:
  the model's prose is untrusted, a bracket is not a typed edge, and
  `max_chars` would count ids against the claim.
- **Claim weight only.** Put `ex:justificationWeight` on the Position and
  rely on `Jc`'s direct-weight fallback. Rejected: `Jc` prefers evidence
  weights whenever evidence edges exist, and one number cannot express how
  many records support the claim.
- **Structured evidence ids + per-link weights (chosen).** A typed list in
  the envelope, validated against the shown records, emitted as real
  evidence nodes with one weight per link and a bounded claim weight.

## Design

### 1. Envelope and prompts (`deliberation/prompts.py`)

- The shared system protocol's SPEAKER object becomes
  `{"reply": ..., "responds_to": [...], "relation": ..., "evidence_ids": [...]}`.
  A sentence says: use only record ids shown in the turn's `[MEMORY STATUS]`
  block that the reply actually relies on; omit the key or use `[]` when no
  records are shown; never invent an id.
- `build_active_prompt()` asks for the same four keys and repeats the
  "only ids shown in your memory block" rule.
- `build_format_correction_prompt()` and `build_shorten_prompt()` require
  `evidence_ids` and tell the speaker to keep the same ids unless they no
  longer apply.
- `parse_active_reply(raw, *, allowed_evidence_ids=(), ...)`:
  - missing / null / empty -> `evidence_ids=()`, `rejected_evidence_ids=()`;
  - a string is accepted as one candidate (matching `responds_to`'s
    tolerance);
  - only non-empty strings in `allowed_evidence_ids` survive, deduplicated in
    the model's order;
  - other strings are `rejected_evidence_ids` (deduplicated);
  - one warning records how many ids were rejected, so the run warnings show
    the fact; the ids themselves go to `run.json`.
- `ParsedActiveReply` gains `evidence_ids` and `rejected_evidence_ids`.
  `with_truncation()` preserves both.

### 2. Allowed set and engine flow (`deliberation/engine.py`)

- The active `AgentTurn` carries the retrieval `context` and trace. The
  allowed set is `tuple(context.chunk_ids)` only when `context.used` is true;
  otherwise `()`.
- `_validate_active_reply()` accepts `allowed_evidence_ids` and passes it to
  every parse attempt (first reply, format correction, shorten). A correction
  or shortening therefore cannot smuggle in an id that was never shown.
- After validation the engine appends an evidence audit record:
  `{"turn": N, "agent_id": ..., "evidence_ids": [...],
  "rejected_evidence_ids": [...]}`.
- `TurnRecord` gains `evidence_ids` and `rejected_evidence_ids` (defaults
  `()`), used by the RDF serializer and the `turn` event.
- The `turn` NDJSON event gains `evidence_ids` and
  `rejected_evidence_ids`; the existing frontend `DeliberationTurn` type
  already declares both as optional, so the UI chips activate without a type
  change.
- `ArtifactStore.write_turn()` / `write_terminal()` accept the evidence
  records; `_finalize()` passes them so a stopped or failed run still carries
  its audit block.

### 3. RDF and weights (`deliberation/artifacts.py`)

Evidence nodes are deterministic and run-independent, under the dedicated
base `https://talos.local/evidence/`:

```turtle
run:turn_001 a ibis:Position ;
    ex:justificationWeight "0.3333333333333333"^^xsd:float ;
    schema:isBasedOn <https://talos.local/evidence/Habermas-001> .

<https://talos.local/evidence/Habermas-001> a ex:Evidence ;
    rdfs:label "Habermas-001" ;
    talos:chunkId "Habermas-001" ;
    ex:justificationWeight "0.3333333333333333"^^xsd:float .
```

- The evidence URI is `https://talos.local/evidence/<percent-encoded chunk id>`.
  The encoding is deterministic (`urllib.parse.quote(chunk_id, safe="")`), and
  the exact id is preserved in `rdfs:label` and `talos:chunkId`.
- Let `k` be the number of **verified** evidence ids, deduplicated.
- Each verified evidence node carries `ex:justificationWeight = 1/3`
  (`EVIDENCE_LINK_WEIGHT`), so `Jc`'s evidence sum is `k/3`, bounded at 1.0.
- The claim's direct weight is `min(1.0, k/3)`, so `DQI` is responsive even
  though it reads the Position's weight.
- When `k == 0`, no evidence nodes exist and the turn gets **no**
  `ex:justificationWeight` triple at all. The metric query coalesces the
  absent weight to zero for its average; the graph never states a fabricated
  score.
- Two turns citing the same record reuse one evidence node.
- `_turtle_graph()` binds the `ex:` and `evidence:` prefixes.
- `compile_run_metrics()` needs no change: it parses and preserves the
  source graph, then adds speech acts, concepts and issue edges. The new
  triples survive into `conversation_metrics.ttl`.
- The pre-existing `Jc` preset counted any weighted object reached by
  `schema:isBasedOn` as evidence. A model may legally choose
  `schema:isBasedOn` as its relation to a justified Position, which would
  have counted that claim's weight as evidence for an ungrounded reply. The
  preset now excludes Position objects
  (`FILTER NOT EXISTS { ?evidence a ibis:Position }`), leaving real evidence
  nodes and external evidence unchanged. A real-loopback regression test
  pins the ungrounded reply at `Jc = 0`.

### 4. `run.json`

A dedicated block, kept separate from Increment 1's memory digest, using the
exact field names the frontend declares:

```json
"evidence": {
  "turns": [
    {
      "turn": 1,
      "agent_id": "Habermas",
      "evidence_ids": ["Habermas-001"],
      "rejected_evidence_ids": ["invented-99"]
    }
  ]
}
```

Ordered by turn, then agent id. `memory_snapshot_digest` is unchanged.

### 5. Frontend

- `DeliberationTurn.evidence_ids?` and `.rejected_evidence_ids?` already exist
  in the working tree; the backend now populates them.
- Add optional `evidence_ids` / `rejected_evidence_ids` fields to the
  run.json evidence manifest type if the manifest reader is extended; no UI
  change is required.
- No change to `DeliberationMemoryRetrieval`: evidence stays out of the
  retrieval trace.

### 6. Citation guidance in deliberation (decision requested)

`prepare_turn` currently appends chat-style guidance telling the model to
write `[chunk_id]` in the reply text. With structured evidence ids, that
duplicates the evidence and can put bracket ids into the public claim and the
`max_chars` count. Recommended: add a `citation_guidance: bool = True` flag to
`compose_system_prompt()` / `prepare_turn()` and have `AgentTurnBuilder` pass
`False` for deliberation modes. Chat and experiments keep the current
behaviour. If you prefer not to touch the RAG prompt path in this increment,
the prose guidance stays and the structured ids are additive.

## What is left to the builder

Helper names, exact test-file organization, and whether the evidence node
also carries `prov:Entity`. The policy values above are not left open.

## Verification

- `tests/test_deliberation_prompts.py`: protocol and active/correction/shorten
  prompts ask for `evidence_ids`; parser keeps allowed ids, rejects fabricated
  ones, tolerates missing/string values, preserves evidence through
  truncation.
- `tests/test_deliberation_artifacts.py`: grounded record emits one Evidence
  node, one `schema:isBasedOn`, weights `1/3`/`1/3`; two ids give `2/3`;
  ungrounded record emits no weight or edge; manifest evidence block is
  deterministic.
- `tests/test_deliberation_evidence.py` (new, real loopback + real Qdrant):
  - Habermas cites its retrieved `Habermas-001`; Wittgenstein cites the same
    id with no archive of its own.
  - `conversation.ttl` has the grounded `isBasedOn` edge and weights, and no
    edge/weight for the ungrounded turn.
  - `run.json["evidence"]` records verified vs rejected ids.
  - `compile_run_metrics()` output yields `Jc > 0` for the grounded claim,
    `Jc == 0` for the ungrounded claim, and `DQI > 0` for Habermas.
- Full `pytest tests -q` green, including the existing metric-compiler suite.
