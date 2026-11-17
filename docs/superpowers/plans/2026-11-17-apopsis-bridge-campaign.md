# Apopsis Bridge v0 + Campaign Runner — Implementation Plan

> **For agentic workers:** Execute inline, TDD, real loopback/Qdrant fixtures only. Spec: `docs/superpowers/specs/2026-11-17-apopsis-bridge-campaign-design.md`.

**Goal:** Compile completed runs into deterministic Apopsis payloads and run sequential factorial campaigns with joined metrics.

## Task 1 — Apopsis bridge

- Create `src/core/apopsis_bridge/__init__.py` and `compiler.py`.
- Tests first: `tests/test_apopsis_bridge.py` builds a real 4-turn run with real loopback + Qdrant, then asserts stable keys, mapping, provenance, votes/reframe, evidence, idempotence, private-note exclusion, user-id inference and score joining.
- Implement `compile_apopsis_bundle`, `attach_apopsis_scores`, deterministic atomic writes.
- Run `pytest tests/test_apopsis_bridge.py -q`.

## Task 2 — Campaign runner

- Create `src/core/experiment/campaign.py`.
- Tests first: `tests/test_campaign_runner.py` builds a real source project + agent Qdrant store, runs a memory-on/off matrix through the real engine/loopback, and asserts summary CSV/JSONL, metrics, evidence counts, stance distributions, Apopsis paths, workspace isolation, sequential behavior and failure isolation.
- Implement config loading, workspace copy, roster scheme generation, model/temperature application with restore, sequential run loop, metric/stance aggregation, CSV/parquet, JSONL log.
- Run `pytest tests/test_campaign_runner.py -q`.

## Task 3 — CLI, full suite, merge

- Create `scripts/run_campaign.py` with argparse and exit codes.
- Run the two new suites, then full `pytest tests -q`.
- Commit only the new/modified feature files, merge to `main`, rerun full suite on merged main, delete the feature branch.

## Global constraints

- Do not edit `src/core/deliberation/engine.py`, `prompts.py`, `artifacts.py`.
- Sequential runs only; no mocks; real loopback HTTP and embedded Qdrant.
- Bridge payload: idempotent, sorted, provenance on every entity.
- Campaign failures are logged per cell and never abort the matrix.
