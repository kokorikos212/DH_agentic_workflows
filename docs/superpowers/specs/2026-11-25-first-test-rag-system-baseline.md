# First Test RAG System — Baseline and Design Handoff

**Archive ID:** `first_test_rag_system`
**Archive path:** `data/archives/first_test_rag_system/`
**Status:** archived baseline, 2026-11-25
**Purpose:** freeze the first persona + private-RAG system so the next system
can be designed against measured behaviour rather than the original estimate.

## Context handoff (read this first)

The previous archive is now labelled `first_test_rag_system`. The live data
was not moved: the agent library is still
`data/users/Panos/agents`, the corpus is `data/parliament_corpus`, and the
private vectors remain under each agent's `rag/qdrant`. The archive directory
contains the immutable cards, manifests, logs, Qdrant metadata, checksums and
a portable tarball. See `data/archives/first_test_rag_system/ARCHIVE.md`.

This document plus the archive manifest and the project memory are the
compact state for the new design. Auto-compact is already configured at
786,432 tokens in `~/.claude/settings.json`; no setting change is needed.

## What the first system actually delivered

| Item | Value |
|---|---|
| Corpus | 2,522 sittings, 747,056 turns, 2013–2026 |
| Canonical identities | 1,594 |
| Full-tier personas (≥5 substantive speeches) | 859 |
| Live cards | 866 (858 lean Greek prompts + 8 curated) |
| Embedder | IBM Granite Embedding Multilingual R2 311M, 768-d, 32k context |
| Collection | `persona_memory_granite` |
| RAG-ready personas | 173 (20 top-20 + 153 random) |
| RAG-ready chunks | 131,743 |
| Not ingested | 682 personas / 255,721 chunks |
| Isolation | one private Qdrant store per persona; `agent_id` filter |

Top-20 ingestion ended 2026-11-22 13:22. One persona, Athanasiou, first
failed with a 40 GiB CPU allocation; a retry with 8,000-character truncation
succeeded, so the top-20 is 20/20. The randomized queue ended at its Sunday
18:00 cutoff on 2026-11-22 19:46 after only 4 of 22 batches.

## Architecture snapshot

- Corpus pipeline: `scripts/parliament_corpus.py` → cleaned sessions,
  per-author style/SFT/RAG exports, quality filtering, leakage audit.
- Persona factory: `scripts/parliament_personas.py` with modules under
  `src/core/parliament/personas/` (`roster`, `evidence`, `author`, `rag`).
- Agent notes: canonical library at `data/users/Panos/agents/<agent_id>/agent.md`;
  project vaults bind agents through `src/core/vault/`.
- Memory: `scripts/rag_ingest.py` writes per-agent embedded Qdrant stores;
  `src/core/rag/vector_store.py` enforces the `agent_id` isolation filter.
- Prompt/network: the 2026-11-25 lean Greek prompts are the live cards; the
  original dossiers are archived in a trailing `<details>` block. Peer rosters
  are project-scoped; `src/core/vault/parser.py` strips the archived dossier
  for graph/chat/branching/runner prompts, and `src/core/experiment/network.py`
  does the same for network enumeration.
- Runtime RAG: `TALOS_RAG_EMBEDDING_MODEL=ibm-granite/granite-embedding-311m-multilingual-r2`,
  `TALOS_RAG_COLLECTION=persona_memory_granite`, `TALOS_RAG_TOP_K=2`,
  network temperature 0.35, repetition penalty 1.12 for the Qwen3.6 path.

## Why the first system stopped short

1. **Throughput was mis-estimated.** The 64-chunk microbenchmark measured
   2.47–2.65 docs/s. Production ingestion ran at ~0.4–0.7 docs/s because the
   real chunks are much longer (many truncated at 8,000 characters) and each
   write creates a per-agent Qdrant store.
2. **Two embedding jobs overlapped.** The random runner waited for the top-20
   queue with a 12-hour cap; top-20 was still running at the cap, so both
   jobs competed for the 16 CPU cores for more than a day.
3. **The cutoff was a wall-clock cutoff, not a durable queue.** When the
   Sunday deadline arrived, the remaining 18 batches had no checkpoint state;
   resuming today would re-embed completed work.
4. **An OOM was handled by retrying the same large batch.** Athanasiou's first
   run tried to allocate 40 GiB and failed three times; the retry only worked
   after truncating long chunks.
5. **Card authoring was not validated against the provider.** The weekend
   authoring batch logged 691 deterministic fallbacks under the then-configured
   provider; the live cards were subsequently refactored to lean Greek prompts.
   The fallback path is useful for availability, but it must be visible and
   reviewed, not silent.

## Requirements for the next system

### Ingestion as a durable queue
- One writer, one embedding process. A global lock must prevent a second
  queue from starting while a batch job is active.
- A SQLite (or JSONL + atomic checkpoints) state machine per persona:
  `pending → embedding → indexed → failed`, with batch id, model, collection,
  chunk count, store count, last error and timestamps.
- Resume by skipping `indexed` personas; retry `failed` ones with a smaller
  batch/chunk policy. Never rely on a shell loop's position.
- Do not use a wall-clock cutoff as the only stop condition; record the exact
  queue position and resume deterministically.
- Batch by *embedding cost*, not only chunk count: length-sorted or
  token-budgeted batches, with a hard per-batch memory guard.

### Chunking and memory safety
- Cap chunks before embedding at 1,200–2,000 characters (or 512–800 tokens).
  The current 8,000-character truncation is both slow and dangerous.
- Re-chunk with stable chunk ids; keep source URL/session/turn provenance.
- Use batch size 1 or length-sorted small batches for long Greek text; catch
  `RuntimeError`/OOM, halve the batch, truncate, and retry once before marking
  the persona failed.
- Add a health check that embeds one short and one long passage and queries
  the store before a long run.

### Model and backend selection
- Benchmark on the production chunk-length distribution, including Qdrant
  writes and per-agent store creation. The microbenchmark was optimistic.
- Granite 311M is the quality baseline. Evaluate ONNX/OpenVINO INT8 or a
  97M model for bulk ingestion; keep the model + dimension + collection in
  the version record because vectors are not interchangeable.
- Decoder-based embedders (Qwen3-Embedding) were 5–17× slower on this CPU and
  are not viable for bulk ingestion without a GPU.

### Isolation and retrieval
- Preserve one private store per persona and the mandatory `agent_id` filter.
- Keep the peer roster project-scoped; do not expose all 866 personas to a
  single agent tool schema.
- Retrieval settings (`top_k`, min score, chunk cap) belong to the versioned
  configuration, not to ad-hoc environment edits.
- Build a small Greek retrieval evaluation set per persona (held-out speeches
  or authored queries) before claiming the new system is better.

### Cards and evidence
- Treat the card as a generated artifact with a provenance record: evidence
  pack hash, model, prompt version, fallback status, review status.
- Keep the lean Greek prompt and the archived dossier separately; do not let a
  verbose dossier leak back into peer-to-peer turns.
- Validate provider/model output; a fallback note is acceptable but must be
  labelled and sampled for review.

### Versioning
- Every archive gets an id, manifest, checksums, model/collection/dimension,
  RAG env snapshot (no secrets), card snapshot and log set.
- The baseline archive is immutable. The next system gets a new archive id
  and a new collection (or a new store root); never mutate
  `first_test_rag_system` in place.

## Open questions for the new design

1. Target cohort for v2: all 859 full personas, the remaining 682, or a
   deliberate smaller experimental cast?
2. Embedding backend: CPU Granite 311M, ONNX/INT8, Granite 97M, or a GPU/API
   path for the bulk pass?
3. Chunking policy and whether existing `persona_memory_granite` stores are
   reused, rebuilt, or shadowed by a v2 collection.
4. Queue throughput target and daily budget; what counts as "ready" (card
   installed + store count + a passing retrieval smoke test)?
5. Retrieval evaluation: query set, metrics (recall@k, nDCG, citation
   precision), and the human review sample.
6. Card generation: keep the lean Greek template, or redesign evidence packs
   and generation prompts for the new experiments?

## Pointers

- Archive: `data/archives/first_test_rag_system/` (manifest, ARCHIVE.md,
  tarball, snapshot).
- Ingestion logs: `data/parliament_corpus/logs/persona_rag_ingest_top20_2026-11-20.log`,
  `persona_rag_ingest_random_2026-11-20.log`,
  `persona_rag_ingest_charalampos_retry_2026-11-22.log`.
- Manifests: `data/parliament_corpus/personas/rag/manifest.json`,
  `random_queue_manifest.json`.
- Cards: `data/users/Panos/agents/*/agent.md`.
- Corpus docs: `docs/PARLIAMENT_CORPUS.md`, `docs/RAG.md`.
