# Apopsis Bridge v0 + Campaign Runner — Design

**Date:** 2026-11-17
**Builds on:** merged Increment 2 (`4418933`), `compile_run_metrics()` and the run artifacts.

## Intent

Two headless post-processing tracks:

1. A deterministic Apopsis bridge that turns one completed Talos run into an
   idempotent import payload, and a score read-back joiner.
2. A sequential factorial campaign runner that executes controlled ablations,
   compiles metrics and Apopsis payloads after every run, and exports one
   joined dataset.

Neither deliverable changes `engine.py`, `prompts.py` or `artifacts.py`.

## Goals

- `compile_apopsis_bundle(run_dir, *, user_id="")` writes
  `apopsis_payload.json` beside the run artifacts.
- Stable IDs keyed on `(run_id, turn_index)` (and `(run_id, concept)` for
  topics) so a re-run upserts rather than duplicates.
- Every exported entity carries the full provenance envelope.
- `attach_apopsis_scores(run_dir, scores_payload)` writes deterministic
  `scores.json` joined on `(run_id, turn_index)`.
- `run_campaign(config, *, client=None)` runs a factorial matrix sequentially,
  isolates per-cell failures, and writes `campaign_summary.csv` (+ parquet
  when available).
- Real-file tests only: real loopback OpenAI-compatible server, real temporary
  vault and real embedded Qdrant store.

## Non-goals

- No live Apopsis API calls or network dependency; the bridge is a file
  compiler.
- No changes to the deliberation engine, prompts or artifact serializer.
- No parallel campaign execution (embedded Qdrant is single-process).
- No UI.

## Part 1 — Apopsis Bridge

### Package

`src/core/apopsis_bridge/__init__.py` exports:

- `compile_apopsis_bundle(run_dir: Path, *, user_id: str = "",
  scores: Mapping[str, Any] | Sequence[…] | None = None) -> Path`
- `attach_apopsis_scores(run_dir: Path, scores_payload: Any) -> Path`
- `ApopsisBridgeError`, `APOPSIS_PAYLOAD_NAME`, `SCORES_NAME`

`compiler.py` owns the reads and deterministic serialization.

### Inputs

- `run.json`: run id, scheme sha256, roster (agent id, role, model,
  temperature, prompt_sha256), memory snapshot digest, evidence audit.
- `conversation.ttl`: Issue, Positions, relations, target concepts,
  `schema:isBasedOn` evidence nodes and weights.
- `timings.json`: read but only used if a turn's timing is needed for an
  argument annotation; the payload does not require it.
- Personal logs (`roster.agents[*].log_path`): observer-wall stances.

`user_id` is explicit or inferred from a standard run path
(`.../data/users/<user_id>/projects/<project_id>/...`). If neither exists, the
bridge raises `ApopsisBridgeError`; the payload never emits an empty username.

### Payload (`apopsis_payload.json`)

Top-level:

```json
{
  "version": "apopsis-bridge-v0",
  "run_id": "…",
  "issue": {…},
  "topics": […],
  "positions": […],
  "arguments": […],
  "evidence": […],
  "votes": […],
  "annotations": […],
  "warnings": […]
}
```

Stable keys/URIs:

| Entity | Key | URI |
|---|---|---|
| Issue | `issue:<run_id>` | `urn:apopsis:issue:<run_id>` |
| Topic | `topic:<run_id>:<sha1(label)>` | `urn:apopsis:topic:<run_id>:<sha1>` |
| Position | `position:<run_id>:<turn:03d>` | `urn:apopsis:position:<run_id>:<turn:03d>` |
| Argument | `argument:<run_id>:<turn:03d>:<target>` | same suffix |
| Evidence | `evidence:<encoded_chunk_id>` | `https://talos.local/evidence/<encoded>` |
| Vote | `vote:<run_id>:<turn:03d>:<agent_id>` | `urn:apopsis:vote:…` |
| Annotation | `annotation:<run_id>:<turn:03d>:<agent_id>:<kind>` | `urn:apopsis:annotation:…` |

Lists are sorted by key. JSON is `sort_keys=True`, indent 2, UTF-8, written
through a temp file + `os.replace`; two compilations of the same run produce
byte-identical files.

### Structural mapping

- Issue: run topic; label from `conversation.ttl` `run:topic`.
- Topic: each distinct `talos:targetConcept`; linked from the first Position
  that mentions it.
- Position: one per `ibis:Position` with a `talos:turnNumber`; fields
  `turn_index`, `label`, `speaker`, `agent_id`, `claim`, `relation`,
  `targets`, `justification_weight` (when present), `evidence_ids`.
- Argument: one per `(turn, target)` relation:
  - `ibis:rebuts`, `aif:conflicts` → `objectsTo`
  - `aif:supports`, `ibis:endorses` → `supports`
  - `ibis:respondsTo` → `respondsTo`
  - `ibis:reframes` → `respondsTo` + `reframe` annotation
  - `schema:isBasedOn` → `supports` (a positive justification link; the
    source relation is preserved in `source_relation`). Evidence edges remain
    represented by evidence nodes, not duplicated as Arguments.
  - `to` is the Issue key for `topic`, else the Position key.
- Evidence: from the validated `run.json evidence.turns[*].evidence_ids`;
  URI is the deterministic `https://talos.local/evidence/<encoded>`; attached
  to the Position and Arguments of that turn.
- Votes: one per observer stance for a turn, from the observer's personal
  log. `stance` support/conflict/neutral maps to `vote` accept/reject/abstain.
  `username = "<user_id>:<observer_agent_id>"` (never empty). `reframe` is not
  a vote: it becomes an Annotation with `policy: "non_vote"` and
  `aspect: "reframe"`. Fallback observations are marked `fallback: true`.
- Private observer notes are never exported; only stance/vote and provenance.

### Provenance envelope (every entity)

```json
{
  "run_id": "…",
  "turn_index": 3,
  "scheme_sha256": "…",
  "agent_id": "habermas_agent",
  "actor_type": "llm_agent",
  "model": "deepseek-chat",
  "temperature": 0.7,
  "prompt_sha256": "…",
  "memory_snapshot_digest": "…",
  "evidence_ids": ["…"]
}
```

Run-level entities (Issue) use `turn_index: 0`, `agent_id: null`, and null
model/temperature/prompt; per-turn entities use the roster row for the agent.
Votes/annotations use the observer's roster row. Evidence ids are the
verified ids for that turn (empty for observers).

### Scores

`attach_apopsis_scores(run_dir, payload)` accepts:

```json
{"scores": [{"run_id": "…", "turn_index": 1, "acceptance": 0.8, "quality": 0.7}]}
```

or the bare list. It filters to the run (missing `run_id` means this run),
sorts by `turn_index`, and writes:

```json
{"run_id": "…", "scores": [{"turn_index": 1, "acceptance": 0.8, "quality": 0.7}]}
```

Unknown turn indices are kept in an `unmatched` list with a warning rather
than silently dropped. Duplicate turn indices are an error. The file is
deterministic and idempotent.

## Part 2 — Campaign Runner

### Config

`load_campaign_config(path_or_mapping)` accepts YAML or JSON:

```yaml
user_id: alice
project_id: thesis
topic: "Legitimacy?"
schemes:
  - 04_Workflows/parliamentary_deliberation/scheme.md
participant_rosters:
  - ["Habermas", "Wittgenstein"]
  - ["Habermas", "Wittgenstein", "Newton"]
models: ["deepseek-chat"]
temperatures: [0.7]
memory_enabled: [true, false]
repetitions: 1
max_chars: 100
output_dir: artifacts/campaigns/legitimacy-v1
```

- `participant_rosters` empty/omitted → the source scheme's own speakers.
- `models` empty/omitted → each note's declared model.
- `temperatures` empty/omitted → each note's declared temperature.
- `memory_enabled` defaults to `[true, false]`; `repetitions` defaults to 1.
- `output_dir` must be fresh or empty for a campaign; the runner refuses to
  mix a new matrix into old results.

### Workspace and cells

The runner copies the source project's research vault and the user's agent
library into `<output_dir>/workspace/data/users/<user>/...`, sets
`src.config.config.project_root` to that workspace for the duration, and
restores it in `finally`. The source vault is never modified. Directories
named `runs` are skipped during the copy so old artifacts do not travel.

For each factorial cell `(scheme, roster, model, temperature, memory,
repetition)`:

- If a roster is supplied, generate a scheme note in
  `04_Workflows/parliamentary_deliberation/campaign_schemes/<cell>.md`:
  the source scheme's turn count and move/concept/ontology columns are kept;
  the speaker column is reassigned from the roster in order, cycling when the
  roster is shorter than the scheme.
- If no roster is supplied, use the source scheme path.
- Apply the model with `run_deliberation(..., model_override=model)`; absent
  model means no override.
- Apply the temperature by rewriting the affected notes in the workspace
  (canonical `agent.md` if present, else the vault note), with the original
  bytes restored in `finally`. Absent temperature means no rewrite.
- `memory_enabled` is passed as `DeliberationOptions(memory_enabled=…)`.
- A missing scheme, missing note, or engine failure fails only that cell.

### Execution and outputs

Runs are strictly sequential. After a successful run:

1. `compile_run_metrics(run_dir)` writes `conversation_metrics.ttl`.
2. `compile_apopsis_bundle(run_dir, user_id=…)` writes
   `apopsis_payload.json`.
3. The row is appended to the in-memory result and the JSONL campaign log.

`campaign_summary.csv` columns:

- `run_id`, `status`, `error`, `run_dir`
- factors: `memory_enabled`, `model`, `temperature`, `scheme`, `roster`,
  `repetition`
- metrics: `dqi_mean`, `dqi_max`, `jc_mean`, `jc_grounded`, `jc_claims`,
  `reciprocity`, `cross_speaker_interactions`, `floor_time_total_s`,
  `floor_time_speakers`, `hub_degree_max`, `hub_concepts`,
  `node_divergence_pairs`
- evidence: `evidence_count`, `rejected_evidence_count`, `grounded_turns`
- observer stances: `observer_support`, `observer_conflict`,
  `observer_neutral`, `observer_reframe`, `observer_fallback`
- `apopsis_payload_path`, `conversation_metrics_path`

`campaign_summary.parquet` is written when pandas+pyarrow can write it; a
warning in the log otherwise. `campaign.log` is JSONL with every cell,
including failures, so a failed run never aborts the matrix.

### CLI

`scripts/run_campaign.py --config <path> [--output DIR] [--user-id ID]
[--project-id ID] [--project-root DIR]`.

Exit 0 when the campaign completed and at least one run succeeded; exit 1 for
a config error or when every run failed. Failures are still visible in the
summary and log.

## Verification

- `tests/test_apopsis_bridge.py`: real deliberation run with 4 turns and
  multiple observer stances; assert Issue/Topic/Position/Argument/Evidence/
  Vote/Annotation mapping, exact provenance keys, stable keys, byte-identical
  recompilation, and score joining.
- `tests/test_campaign_runner.py`: real temp project + agent Qdrant store +
  real loopback; a 2-cell memory-on/off matrix and a failing cell; assert
  sequential execution, failure isolation, summary rows/columns, non-zero
  memory-on evidence counts, zero memory-off, stance distributions, metrics,
  and Apopsis payload paths.
- Full `pytest tests -q` green.
