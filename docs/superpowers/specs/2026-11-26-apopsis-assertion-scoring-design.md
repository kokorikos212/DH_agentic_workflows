# Argumentation Assertions for Apopsis Scoring — Design

**Date:** 2026-11-26
**Status:** implemented
**Builds on:** `apopsis-bridge-v0`, the local s-mDiCE engine, the live network
diffusion path and the multi-agent deliberation protocol.

## Intent

Make an agent's public turn an explicit commitment to the IBIS/AIF
argumentation framework, so the Apopsis payload carries the relation and
attack aspect the agent chose and the local s-mDiCE engine scores a semantic
argument graph rather than a graph of undifferentiated supports.

## Problem

The network live path asked each receiver for prose and the payload builder
had to invent the argumentation structure:

- every Argument was compiled with `mapping: "supports"`;
- every receiver reaction was authored, but the only vote was the sender's
  later forwarding;
- `aspect` was always `null`, so all three Apopsis aspects scored identically.

A saved 81-position run confirmed the effect: 81 supports, 0 attacks, 0
rejects, and an acceptance of ≈0.95 for almost every position. The scorer was
working correctly; the agents had simply never told it anything semantic.

The deliberation active-speaker envelope already carried a relation and
targets, but an attack speaker could not state *why* the target failed, so the
attack always fell into the default `insufficient` aspect.

## Design

### The assertion schema

One envelope is shared by the two surfaces that feed the argument graph:

```json
{
  "claim": "...",
  "relation": "ibis:rebuts",
  "aspect": "insufficient",
  "evidence_ids": ["..."]
}
```

- `relation` is one of the seven canonical relations already accepted by the
  deliberation protocol and the bridge:
  `aif:supports`, `ibis:endorses`, `schema:isBasedOn`,
  `ibis:rebuts`, `aif:conflicts`, `ibis:reframes`, `ibis:respondsTo`.
- `aspect` is required for an attack (`ibis:rebuts`, `aif:conflicts`) and is
  one of `incorrect`, `irrelevant`, `insufficient`; it is omitted otherwise.
- `evidence_ids` contains only ids shown in the receiver's memory block.
- The claim, not the JSON envelope, obeys the turn budget and character
  ceiling.

`src/core/deliberation/assertion.py` owns the vocabulary: the attack set, the
relation→stance map, the relation→Apopsis mapping and the stance→vote map.
`src/core/deliberation/prompts.py` and
`src/core/experiment/assertion.py` share it, so the spellings cannot drift.

### Deliberation active speakers

The speaker JSON gains an optional `aspect`. The parser derives the stance
from the relation and accepts the aspect only for `ibis:rebuts` and
`aif:conflicts`; a missing attack aspect is warned and left absent, exactly as
the observer parser already does. The aspect is written on the turn node
(`talos:aspect`), rendered in the canvas/transcript and shown to observers in
the public graph. `compile_apopsis_bundle()` reads it and puts it on the
attack Argument. An observer vote still tags an argument when the speaker did
not supply one.

### Network receivers

Each live receiver is asked for the assertion instead of prose. The prompt
makes the agent decide its stance first (`support`, `conflict`, `reframe`,
`neutral`), then choose the matching relation; this stops a persona model
from anchoring on the attack example and labelling an agreeing claim as a
rebuttal. A final JSON-only reminder is appended after the prose output
contract, because the last instruction wins for a persona model.

The provider call requests `response_format: {"type": "json_object"}`. A
provider that rejects the field with a 400 is retried once without it, so an
older OpenAI-compatible host still answers and is merely recorded as an
assertion fallback if it returns prose.

The reaction becomes a Position and its argument relation is compiled
directly:

| asserted relation | Apopsis mapping | aspect | vote on the answered claim |
| --- | --- | --- | --- |
| `aif:supports`, `ibis:endorses`, `schema:isBasedOn` | `supports` | — | accept |
| `ibis:rebuts`, `aif:conflicts` | `objectsTo` | speaker's aspect | reject, same aspect |
| `ibis:reframes` | `respondsTo` + `reframe` annotation | — | no vote (annotation) |
| `ibis:respondsTo` | `respondsTo` | — | abstain |

The receiver's stance is a vote on the claim it just answered (the sender's
most recent position), and it is also attributed to that position's outgoing
argument. It is never a vote on the receiver's own reaction. A later stance
by the same agent on the same position supersedes the earlier vote, so one
agent contributes at most one judgement per position. Forwarding is recorded
as `forwarded` metadata on the position, not as a vote. The metric
`final_coverage` still measures propagation.

A seed reaction answers the Issue, which has no position score. Its stance is
recorded but not turned into a vote; a payload warning says so.

### Fallbacks and compatibility

- A provider that answers with plain prose stays a valid claim: it is tracked
  as `structured: false`, defaults to neutral `ibis:respondsTo`, and produces
  a payload warning. It is never silently treated as support. The final
  summary reports `structured_assertions` and `assertion_fallbacks`.
- A JSON object that exists but lacks a claim gets one format correction. A
  claim that exceeds the budget gets one assertion-aware repair. A second
  failure keeps the provider's own text, bounded, and records the failure.
- Messages written before this change have no assertion marker. The builder
  keeps their original sender-position mapping and forwarding vote, so an
  older run recompiles as before.
- The payload version stays `apopsis-bridge-v0`: this adds optional fields
  (`stance`, `assertion_fallback`, `forwarded`, argument `aspect`, evidence
  nodes) and changes the values of existing fields for new runs only.

### Scoring effect

The local engine now receives supports, attacks, aspect-tagged reject votes
and evidence nodes. A position attacked as `insufficient` loses acceptance in
that aspect while keeping the base score in `incorrect` and `irrelevant`; a
position supported by a later reaction gains acceptance but carries the
congruence penalty the engine models for explanatory support. The aspect
breakdown becomes non-degenerate, and the live view's argument table shows
real pro/con structure.

## Verification

- `tests/test_network_assertion.py`: parser, fallback, relation/aspect
  normalization, evidence validation, schema prompt, correction/repair
  prompts.
- `tests/test_network_experiment.py`: a synthetic payload asserts the
  argument mappings, the vote target/argument keys, and the differentiated
  s-mDiCE aspect scores; a live structured-stub run asserts the stream and
  snapshot; the legacy payload keeps the forwarding vote.
- `tests/test_deliberation_prompts.py`: active-speaker aspect parsing, attack
  warnings, public-graph/observer rendering, prompt schemas.
- `tests/test_apopsis_bridge.py`: a speaker-declared attack aspect reaches the
  compiled Argument.
- Full `pytest tests -q`, `npm run lint` and `npm run build` under Node 22.

## Files

- `src/core/deliberation/assertion.py` (new)
- `src/core/deliberation/prompts.py`, `types.py`, `engine.py`, `artifacts.py`
- `src/core/apopsis_bridge/compiler.py`
- `src/core/experiment/assertion.py` (new)
- `src/core/experiment/network.py`, `network_live.py`
- `frontend/src/api.ts`, `frontend/src/components/DeliberationTurnCard.tsx`
- `frontend/src/components/ApopsisStanceClusters.tsx` (scrollable cluster list,
  compact `no votes` rows, truncated agent names with a title)
