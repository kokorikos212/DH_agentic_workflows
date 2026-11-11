# Branching Deliberation Experiment (Phase B) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the first counterfactual branching deliberation experiment on the Phase A RAG path: distill Zoe Konstantopoulou's parliamentary speeches into persona memory, run a two-agent education-funding dialogue, freeze it, fork it into a loss and a gain branch, and emit a JSON report with per-turn records and a semantic divergence series.

**Architecture:** A new pure-ish `src/core/experiment/branching.py` owns an `EnvironmentState` (per-agent histories, step, event), freeze/fork via `copy.deepcopy`, event injection, turn execution (RAG gate + provider call), and report assembly. `src/core/rag/transcript_stances.py` parses the numbered speech file and distils each passage into validated `MemoryChunk`s through an injectable completion callable. Two thin CLI shims (`scripts/rag_extract_stances.py`, `scripts/branching_experiment.py`) wire the real vault, provider and store. All provider and retrieval dependencies are injected so the core is unit-testable; one loopback test exercises real HTTP + real Qdrant + real MiniLM.

**Tech Stack:** Python 3.10, Pydantic v2, Qdrant embedded (Phase A store), `all-MiniLM-L6-v2`, DeepSeek chat completions at temperature 0.0, pytest.

**Spec:** [docs/superpowers/specs/2026-11-11-deliberation-experiment-mechanism-design.md](../specs/2026-11-11-deliberation-experiment-mechanism-design.md) (single-lap runner) plus the Phase B instruction supplied 2026-11-11.

## Global Constraints

- Commit only to `DH_agentic_workflows`; author `Panos Mavroudis <96020112+kokorikos212@users.noreply.github.com>`; no co-author trailer.
- No local 14B/QLoRA: the experiment runs through the configured OpenAI-compatible provider (DeepSeek) at `temperature=0.0`. `max_context_tokens=2048`.
- New project only: `data/users/Panos/projects/branching_experiment`. Never mutate `assembly_deliberation`.
- The one true transcript source is `data/users/Panos/projects/assembly_deliberation/sources/parliament/zoe_konstantopoulu/test_konstantopoulu.txt`.
- Verification: unit tests + one real-socket loopback test + the actual DeepSeek run (16 turns) producing the report. No success claims from mocks alone.

## File Structure

- Create `src/core/rag/transcript_stances.py` — parse numbered speeches, split for distillation, validate JSON into `MemoryChunk`s.
- Create `src/core/experiment/branching.py` — `EnvironmentState`, freeze/fork, turn loop, divergence, report.
- Create `scripts/rag_extract_stances.py`, `scripts/branching_experiment.py` — bootstrap CLIs.
- Test `tests/test_transcript_stances.py`, `tests/test_branching_experiment.py`, `tests/test_branching_loopback.py`.
- Create `docs/BRANCHING_EXPERIMENT.md` — operator guide + the run's methodology.

---

### Task 1: Transcript stance extraction

**Interfaces:**
- `parse_speeches(text: str) -> List[SpeechBlock]` where `SpeechBlock(index: int, text: str)`.
- `substantive(blocks, min_chars=300) -> List[SpeechBlock]`.
- `split_passages(block, max_chars=4000) -> List[str]` splitting at sentence boundaries.
- `distill_passages(passages, *, agent_id, complete, source, sitting_date, political_party, chunk_prefix) -> List[MemoryChunk]`; `complete(system: str, user: str) -> str` returns a JSON array of `{"topic","stance","text"}`.
- `extract_stances(path, *, agent_id, complete, ...) -> List[MemoryChunk]`.

Steps: write failing tests for parsing, short-block filtering, split boundaries, fence-tolerant JSON extraction, validation and deterministic chunk ids; implement; commit `feat(rag): distil parliamentary speech passages into persona stances`.

### Task 2: Branching state and turn loop

**Interfaces:**
- `EnvironmentState(topic, agent_a, agent_b, agent_a_history, agent_b_history, step, event="")`.
- `freeze_state(state) -> EnvironmentState` (deepcopy), `fork_state(state) -> (EnvironmentState, EnvironmentState)`.
- `inject_event(state, text) -> None` appending an environment turn to both histories.
- `TurnRecord` fields: `step, speaker, text, mode_used, rag_chunks, rag_reason, token_capital_remaining, prompt_tokens, completion_tokens, elapsed_ms`.
- `run_turn(state, speaker, *, agent, complete, consult_memory, settings, temperature, clock) -> TurnRecord`.
- `run_branch(state, *, agents, events, steps, ...) -> BranchResult`.
- `run_experiment(...) -> dict` with `baseline`, `branches`, `divergence`, `isolation`, `config`.

Tests (fake completion + fake consultation): alternating speakers, SYSTEM_2 when retrieved and SYSTEM_1 otherwise, event present in every branch prompt, frozen snapshot unchanged, branch histories share no objects and never contain the other branch's event.

### Task 3: Divergence and report

`divergence_series(texts_a, texts_b, *, embed) -> List[dict]` with cosine similarity and `divergence = 1 - cosine` per step; injected embedder in tests (same vector → 0 divergence, orthogonal → 1). Report serialization includes per-branch mode counts and token totals plus `isolation_verified`.

### Task 4: Loopback end-to-end + CLIs

Real `LoopbackServer` HTTP, real embedded Qdrant, real MiniLM, temp project root with two persona notes and seeded memory. Assert the event text reached the provider's user messages, alpha's turn retrieved its chunk, the report has both branches and 1 isolation check. CLI shims print one JSON object; `--help` exits 0.

### Task 5: Real project, real run, documentation

Create the new project vault with Zoe (copy of her note) and Eleanor notes; run the extraction CLI against the real transcript; ingest Zoe + Eleanor stance files; run the branching CLI with the two events; inspect the report (16 turns, modes, chunk ids, divergence); write `docs/BRANCHING_EXPERIMENT.md` with the commands, methodology, and the actual run's headline numbers.

## Rulings

- **R1:** The prompt's `--project-root` ingest flag does not exist; the CLIs take `--user/--project/--file`, matching Phase A. Extraction and ingestion are two commands because the store accepts `MemoryChunk` JSON only.
- **R2:** Distillation uses the configured provider (DeepSeek). This keeps MiniLM (English) and avoids the 2.3 GB bge-m3 download on an 8.1 GB-free disk. The distilled text is grounded in the supplied Greek passages; each chunk carries `source` and `sitting_date` metadata.
- **R3:** Branches run sequentially from deep-copied snapshots. Isolation is structural (no shared mutable state), not scheduler-dependent; a Qdrant local client shared across threads would add risk without changing the counterfactual.
- **R4:** `mode_used` maps the Phase A gate: `SYSTEM_2` iff `RetrievalContext.used`, else `SYSTEM_1`; the reason string is recorded alongside.
