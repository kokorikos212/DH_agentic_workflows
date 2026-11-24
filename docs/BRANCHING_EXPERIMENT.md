# Branching deliberation experiment — first run

**Run id:** `first-branching-2026-11-11`
**Generated:** 2026-11-11T20:31:27Z
**Report:** `data/users/Panos/projects/branching_experiment/EXPERIMENTS/branching/first-branching-2026-11-11/report.json`
**Schema:** `branching_deliberation/v1`

This is the first social-deliberation experiment on the counterfactual
branching harness ([src/core/experiment/branching.py](../src/core/experiment/branching.py)).
Two personas deliberate to a freeze point; the frozen `EnvironmentState` is
deep-copied into two branches; each branch receives one exogenous event and
continues for five turns. The report records every turn's gate decision,
the full memory trace, retrieved chunk ids and remaining token capital, then
measures semantic divergence between the two trajectories and proves the
branches never shared state.

## 1. Setup and constraints

The original design called for a local 8–14B instruct model (Qwen 2.5 14B,
4-bit NF4 QLoRA). This machine has no NVIDIA driver, CPU-only torch, 15 GiB
of RAM and 8.1 GiB of free disk, so a local 14B run is impossible. The
approved substitution is the already-configured DeepSeek chat provider via
`resolve_chat_client`, at **temperature 0.0** with a fixed run id. Embeddings
stay on the local `sentence-transformers/all-MiniLM-L6-v2`. At the time of
this run the legacy project-scoped store at `<project>/rag/qdrant` was in
use; the agent-library migration has since moved every persona's archive to
`data/users/<user>/agents/<agent_id>/rag/qdrant` (see
[AGENT_MEMORY.md](AGENT_MEMORY.md)). The report below is the record of the
run as it was configured.

Embedded Qdrant takes an exclusive lock on its directory. The studio on port
7860 was stopped before extraction and ingestion and restarted after the run
(`GET /api/health` → 200).

## 2. Personas and data

| Agent | Vault note | Role |
|---|---|---|
| `zoe_konstantopoulou_agent` | `.../04_Workflows/parliamentary_deliberation/zoe_konstantopoulou_agent.md` | Greek politician, parliamentary record, `model: default` |
| `dr_eleanor_vance` | `.../parliamentary_deliberation/dr_eleanor_vance.md` | synthetic education analyst, `model: deepseek-chat` |

Both notes live under
`data/users/Panos/projects/branching_experiment/Verse/02.research_vault/`
and use the `persona/politician` tag and the `dialogue_experiment` pipeline.

### 2.1 Stance extraction

Zoe's stances were distilled from the supplied parliamentary transcript
(`.../assembly_deliberation/sources/parliament/zoe_konstantopoulu/test_konstantopoulu.txt`,
22 numbered speeches, 9 substantive). The extractor parses numbered blocks
deterministically, splits long passages at sentence boundaries, and asks the
chat provider at temperature 0 for up to four JSON stances per passage:

```bash
venv/bin/python scripts/rag_extract_stances.py \
  --user Panos --project branching_experiment \
  --agent-id zoe_konstantopoulou_agent \
  --file data/users/Panos/projects/assembly_deliberation/sources/parliament/zoe_konstantopoulu/test_konstantopoulu.txt \
  --sitting-date 2025-03-07 --political-party "Course of Freedom" \
  --chunk-prefix zoe \
  --output data/users/Panos/projects/branching_experiment/rag/stances/zoe.json
```

Result: **48 chunks** (`zoe-01-01` … `zoe-14-04`), each carrying `source`,
`sitting_date` and `political_party` provenance. Eleanor's four stance chunks
come from `tests/data/dummy_persona_stances.json` (`vance-edu-01/02`,
`vance-tax-01/02`) written to `.../rag/stances/eleanor.json`.

### 2.2 Ingestion and idempotency

```bash
venv/bin/python scripts/rag_ingest.py --user Panos --project branching_experiment \
  --file data/users/Panos/projects/branching_experiment/rag/stances/zoe.json
venv/bin/python scripts/rag_ingest.py --user Panos --project branching_experiment \
  --file data/users/Panos/projects/branching_experiment/rag/stances/eleanor.json
```

First pass: 48 chunks for Zoe, 4 for Eleanor. Re-running both commands
produced the same counts (48 and 4) and exited 0 with empty stderr — chunk
upserts are idempotent, and the CLI closes the embedded client before
interpreter teardown.

Store check: 52 chunks total on disk, 48 under Zoe's `agent_id`, 4 under
Eleanor's.

## 3. Retrieval gate validation

`TALOS_RAG_TOP_K=2` for the run. The full effective settings are recorded in
the report under `config.rag`:

```json
{"enabled": true,
 "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
 "collection": "persona_memory",
 "top_k": 2, "min_score": 0.3, "max_chunk_chars": 1200,
 "min_token_capital": 1024, "token_capital": 6000}
```

All three gate outcomes occur in the run:

| Reason | Count | Meaning |
|---|---|---|
| `retrieved` | 8 | at least one chunk scored ≥ 0.30 and capital was above the floor |
| `low-relevance` | 4 | chunks existed but none scored ≥ 0.30; turn ran SYSTEM_1 |
| `low-token-capital` | 4 | remaining capital < 1024; turn ran SYSTEM_1 without retrieval |

The `low-relevance` cases are Zoe's early turns: her transcript is the
Tempi no-confidence speech, which contains no education positions, so
education queries score around 0.20–0.26 — below the 0.30 floor. Once the
branch event and the other agent's turn enter the retrieval query, her
accountability and rule-of-law chunks clear the floor. Eleanor's education
chunks score ≈ 0.61 and are retrieved from her first turn.

The `low-token-capital` cases are branch steps 4–5, when the accumulated
transcript exhausts the 6000-token capital. This is the gate doing its job:
the last two turns of each branch still answer, but from the persona prompt
alone. A longer branch would need a larger `TALOS_RAG_TOKEN_CAPITAL` (or
shorter replies); the run was kept at the specified five steps.

## 4. Experiment configuration

| Setting | Value |
|---|---|
| Topic | Public resource allocation, with education funding as the test case. |
| Baseline | 3 turns per agent (6 total), alternating Zoe → Eleanor |
| Freeze | after step 6 (`history_digest = 92259bba…1632a`) |
| Branch A event | Sudden 15% reduction in the national education allocation budget. |
| Branch B event | Unforeseen 50M euro European infrastructure grant allocated to public education. |
| Branch steps | 5 per branch, starting with Zoe, branches executed sequentially |
| Temperature | 0.0 |
| Max context | 2048 tokens |
| Provider | DeepSeek chat via `resolve_chat_client` |

> This table records the original run. New runs resolve through the active
> `LLM_PROFILE` (lab Qwen 3.6 by default) and stamp `config.provider` with
> the profile, endpoint and per-agent effective models into `report.json`.
> A note still declaring `model: deepseek-chat` (Eleanor's) follows the
> configured default model.

```bash
TALOS_RAG_TOP_K=2 venv/bin/python scripts/branching_experiment.py \
  --user Panos --project branching_experiment \
  --agent-a zoe_konstantopoulou_agent --agent-b dr_eleanor_vance \
  --run-id first-branching-2026-11-11
```

## 5. Results

### 5.1 Baseline (pre-freeze)

| Metric | Value |
|---|---|
| Turns | 6 |
| Mode counts | SYSTEM_1 = 2, SYSTEM_2 = 4 |
| Prompt / completion tokens | 8,519 / 1,938 |
| Utterance chars | 9,205 |
| Distinct chunks retrieved | zoe-01-03, zoe-05-04, zoe-07-01, zoe-07-04, zoe-09-02, vance-edu-01, vance-edu-02 |

The baseline converges on a joint accountability document: audit, published
pilot evaluation, prior named vote, and a dispute over a referendum versus a
statutory trigger.

### 5.2 Branches

| Metric | Branch A (15% cut) | Branch B (50M grant) |
|---|---|---|
| Turns | 5 | 5 |
| Mode counts | SYSTEM_1 = 3, SYSTEM_2 = 2 | SYSTEM_1 = 3, SYSTEM_2 = 2 |
| Prompt / completion tokens | 7,849 / 1,804 | 7,964 / 1,643 |
| Utterance chars | 8,308 | 7,626 |
| Distinct chunks retrieved | zoe-05-04, zoe-07-04, zoe-09-02, vance-edu-01, vance-edu-02 | zoe-05-04, zoe-07-04, vance-edu-01, vance-edu-02 |

**Branch A** turns the loss into a demand that the 15% reduction be
suspended pending the named vote, with the authorising document, signatory
and legal basis laid before Parliament. **Branch B** turns the gain into a
demand that the 50M be written into the same bill, with the outcome measures
named before disbursement and the Court of Audit reporting to the House.
Each event appears only in its own branch's prompts and state.

### 5.3 Divergence graph

`divergence = 1 − cosine(embed(A_step), embed(B_step))`, comparing the
same speaker's utterance at the same step in each branch (MiniLM, 384-d).

| Step | Speaker | Similarity | Divergence | |
|---|---|---|---|---|
| 1 | Zoe | 0.7374 | 0.2626 | `██████████` |
| 2 | Eleanor | 0.7029 | 0.2971 | `████████████` |
| 3 | Zoe | 0.6139 | 0.3861 | `███████████████` |
| 4 | Eleanor | 0.6790 | 0.3210 | `█████████████` |
| 5 | Zoe | 0.6335 | 0.3665 | `███████████████` |

**Mean divergence: 0.3267.** Divergence rises from the first paired turns
and stays in the 0.32–0.39 band. The two personas keep a shared
accountability frame (similarity never falls below 0.61), but the event
changes what they are arguing *about*: a cut to be suspended versus a grant
to be ring-fenced. The peak at step 3 is Zoe's first post-event reply, the
point where each branch's policy object is most distinctly named.

### 5.4 Isolation

```json
{"frozen_unchanged": true, "distinct_histories": true,
 "shared_turn_objects": 0, "events_scoped": true,
 "isolation_verified": true}
```

The frozen snapshot's digest is unchanged after both branches run; the two
branches hold different list objects and share zero `DialogueTurn` objects;
each branch's environment-event list contains exactly its own event. This is
structural isolation from `copy.deepcopy`, not an assumption about
scheduling.

## 6. What this run shows, and what it does not

- **It shows** the full path works end to end on real infrastructure: real
  DeepSeek completions, real MiniLM embeddings, real embedded Qdrant, real
  transcript-derived stances, real freeze/fork isolation, and a measured
  semantic divergence between counterfactual trajectories.
- **It shows** the gate is load-bearing: the same harness produces
  `retrieved`, `low-relevance` and `low-token-capital` decisions within one
  run, and `mode_used` follows `RetrievalContext.used`.
- **It does not** establish a population-level loss-aversion effect. This is
  n = 1 per branch; temperature 0 removes sampling noise from a single
  provider call but does not make the run deterministic across requests.
  Treat the divergence numbers as a descriptive trace.
- **Data caveat:** Zoe's supplied transcript is a Tempi no-confidence speech,
  not an education speech. Her RAG grounding is therefore indirect: early
  turns gate out on relevance, later turns retrieve her accountability
  record. A transcript that covers the experiment topic would exercise
  SYSTEM_2 from turn 1.
- **Budget caveat:** the 6000-token capital is exhausted by branch step 4,
  so the final two turns of each branch run on the persona prompt alone.
  That is the designed fallback, but it compresses the observed divergence
  window; a longer branch needs a larger capital.

## 7. Reproducing

1. Stop the studio (embedded Qdrant is single-writer).
2. Extract stances (section 2.1), ingest both files twice (section 2.2).
3. Run the experiment with `TALOS_RAG_TOP_K=2` (section 4).
4. Inspect `report.json`. Every turn (baseline and branch) carries
   `branch_id`, `step`, `speaker`, `mode_used`, `utterance_text`,
   `token_capital_remaining`, `rag_reason`, `rag_chunks_retrieved`,
   `rag_query`, `rag_used`, `memory_count`, `rag_chunks`, `memory`, plus
   `prompt_tokens`, `completion_tokens` and `elapsed_ms`. `memory` is the
   full trace (`via`, `query`, `used`, `reason`, `memory_count`,
   `elapsed_ms`, `token_capital`, `error`, `chunks`); `rag_chunks` holds the
   same chunk records with `chunk_id`, `topic`, `stance`, `text`, `score`
   and `metadata`. The report's `agents` block adds each agent's
   `agent_id`, the `note` its prompt was read from, and a run-time
   `memory_count` (`null` when the store could not be counted). This run
   predates the trace fields: its `report.json` has `rag_reason` and
   `rag_chunks_retrieved` only, and its `config.rag` predates
   `trace_max_chunk_chars` and `max_tool_calls`.
5. Read `log.md` beside the report. Every CLI run writes the same
   `log(<run>).md` the studio runner writes, next to `report.json`: each
   turn is quoted under its branch heading and followed by one
   `> [!note] Memory · automatic · <reason> · …` callout, the query, and
   the chunks. The machine-readable mirror sits beside both as
   `log(<run>).memory.jsonl`, one append-only row per model call with the
   full trace and record text. A run that wrote its log before traces
   existed simply has no sidecar; readers report that rather than fail.
6. Restart the studio.

The vault, stances and report live under `data/`, which is git-ignored; the
code path that produces them is in `src/core/rag/transcript_stances.py`,
`src/core/experiment/branching.py` and the two CLI shims under `scripts/`.

## 8. Memory-audit proof (2026-11-16)

A later, smaller run re-verified the audit trail on the migrated library
(studio stopped; real DeepSeek, temperature 0.0):

```bash
venv/bin/python scripts/branching_experiment.py --user Panos \
  --project branching_experiment \
  --agent-a zoe_konstantopoulou_agent --agent-b dr_eleanor_vance \
  --turns-per-agent 1 --branch-steps 1 --temperature 0.0 \
  --run-id memory-audit-proof
```

```json
{"ok": true, "run_id": "memory-audit-proof", "output": "/home/thinpan/Desktop/py/portfolio/DH_agentic_workflows/data/users/Panos/projects/branching_experiment/EXPERIMENTS/branching/memory-audit-proof/report.json", "log": "/home/thinpan/Desktop/py/portfolio/DH_agentic_workflows/data/users/Panos/projects/branching_experiment/EXPERIMENTS/branching/memory-audit-proof/log.md", "baseline_turns": 2, "branch_turns": {"Branch_A": 1, "Branch_B": 1}, "mean_divergence": 0.481091, "isolation_verified": true}
```

Every one of the four turns carries `memory`, `rag_query`, `rag_used`,
`rag_reason`, `memory_count`, `rag_chunks` and `rag_chunks_retrieved`; the
`agents` block carries `agent_id`, `note` and `memory_count` (48 for Zoe,
4 for Eleanor). Zoe's shipped transcript has no education positions, so
her turns are `low-relevance` (chunks listed below the 0.30 floor);
Eleanor's education-budget chunks are retrieved and used
(`vance-edu-01` at 0.52). `log.md` sits beside `report.json` with exactly
four `> [!note] Memory · automatic` callouts — one per turn — and the
sidecar has four matching rows.

The same audit is proven without a provider API key by
`scripts/prove_experiment_memory.py`: it seeds an agent store with a record
written in the topic's words, runs `POST /api/discourse/experiments/run`
against a loopback OpenAI-compatible socket and the real MiniLM embedder,
then reads the log and sidecar from disk and prints
`{"turns": 6, "callouts": 6, "sidecar_rows": 6, "retrieved_rows": 2, …}`.
`tests/test_experiment_endpoint.py::test_a_full_lap_writes_callouts_and_a_readable_sidecar`
pins the same properties in the suite.
