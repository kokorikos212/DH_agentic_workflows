# Talos Platform Readiness & Gap Matrix

**Date:** 2026-12-13
**Repository:** `/home/panos/Desktop/Talos/DH_agentic_workflows`
**Branch:** `feat/experiment-workflow-and-studio-updates`
**HEAD:** `de6841dd9c030dc159243a2fde28579f048059bc`
**Scope:** read-only reconnaissance of the five-layer architecture; no source files modified.
**Test suite:** `2,530 passed, 13 skipped, 0 failed` in 359.24 s (2,543 collected).

## Status definitions

- **[VERIFIED]** — implemented, wired, and covered by the offline suite or a recorded live smoke/audit.
- **[PARTIAL]** — present on disk but missing wiring, a lifecycle stage, edge-case guards, or end-to-end verification.
- **[MISSING]** — no implementation found in the current checkout.

## Readiness matrix

| # | Layer | Component | Status | Evidence / gap |
|---:|---|---|---|---|
| 1 | L1 | GR + EU corpus and ingest | **[VERIFIED]** | `src/core/parliament/`; 24 GB GR corpus, 2,525 sessions / 747,056 turns; EU client/ingest (`europarl_client.py`, `europarl_ingest.py`), 501 Androulakis records / 521 cutoff points; tests. The 1.28M upstream figure is not materialized in this checkout. |
| 2 | L1 | Cyprus / VouliWatch | **[MISSING]** | No code or data references anywhere. |
| 3 | L1 | Sentence chunking + bge-m3 + reranker | **[VERIFIED]** | `src/core/rag/chunking.py:33` (target 160, overlap 30); `src/core/rag/reranker.py` (`bge-reranker-v2-m3`); tests. Default bounds are 35–200 words, not a hard 120–180 envelope. |
| 4 | L1 | 80/20 split, 8-word shingle guard, temporal cutoff | **[VERIFIED]** | `personas/mining.py:44` (`SHINGLE_SIZE=8`); split manifest 6,544 records; cutoff audit 30,213 points, 0 post-cutoff/undated; tests. |
| 5 | L1 | Qdrant isolation and single-writer locks | **[VERIFIED]** | `rag/vector_store.py:61` (`StoreLockedError` / `is_store_locked`); live lock probe; tests. |
| 6 | L2 | StyleVector, anchor, quintile calibration | **[VERIFIED]** | `agent/persona_prompt_compiler.py:171,491`; `personas/mining.py:1389+`; tests. |
| 7 | L2 | Reproducible execution envelope | **[PARTIAL]** | Run-level `run.json` / start roster carries model, temperature, prompt hash; messages carry trace/chunk/evidence ids. Turn rows do not serialize the full system prompt, style vector, or model parameters. |
| 8 | L2 | “Dock Agent” immutable artifact bundle | **[PARTIAL]** | No literal Dock module. Closest equivalents: persona note + run folder + manifest + sandbox artifact diff (`agent/artifacts.py`); not one immutable per-agent bundle. |
| 9 | L3 | Dual-process gate, DeepThought, budgets | **[VERIFIED]** | `ExperimentConfig` System-2 floor; `agent/deepthought.py`; 55–80 / 30–50 word budgets (`persona_prompt_compiler.py:437`); tests. |
| 10 | L3 | Prospect Theory V(Δx), λ≈2.25 | **[MISSING]** | No implementation in `src/`. Only README claims; `docs/BRANCHING_EXPERIMENT.md:223` explicitly disclaims a loss-aversion result. |
| 11 | L3 | Adaptive reference point r(t+1) | **[MISSING]** | No r0, loss-frame, or reference-point update code. |
| 12 | L4 | `chat_gini` supervisor and subagent registry | **[VERIFIED]** | `agent/subagent_registry.py:27,253-302`; `/api/agent/subagents`; tests. |
| 13 | L4 | Screen-scoped specialists | **[PARTIAL]** | The app has four screens; only Screen 2 sends `gini_chat_analyst` (`frontend/src/App.tsx:1574`). Curator and experimenter are defined/allowlisted but have no UI binding. |
| 14 | L4 | MCP operator bridge and tools | **[VERIFIED]** | `agent/mcp_bridge.py`; `mcp_operator/server.py`; telemetry/NLP/EuroParl/memory tools; audit; tests. |
| 15 | L4 | Sandbox confinement | **[PARTIAL]** | Per-user file/project tools use `resolve_sandbox_path`; the operator server is repo-root scoped and `run_workspace_command` (`mcp_operator/server.py:694`) can escape the cwd. |
| 16 | L4 | Telemetry, conversation logs, audit, read-only memory | **[VERIFIED]** | `logs/run_*/` JSONL; `telemetry/conversation_store.py:32`; `operator_audit.jsonl`; bound `search_persona_memory` only. Caveat: the boot manifest shows empty `active_model` / `vllm_endpoints` because `.env` `LLM_*` keys are not exported for telemetry (`app.py:103`). |
| 17 | L5 | Q(M) non-separable quality function | **[MISSING]** | No implementation. The campaign aggregates disjoint metrics (`experiment/campaign.py:44-66`). |
| 18 | L5 | t−2 topology instantiation | **[PARTIAL]** | Four topologies verified (`experiment/network.py:372`): line, small-world, scale-free, modular. No built-in `complete` K_N; a single Spy seed; “antipodal target” is only a farthest-node metric (`network.py:2687`), not antipodal seeding. |
| 19 | L5 | t−1 value activation, Q_pre, r0 | **[PARTIAL]** | Standard runner has a private consideration (`experiment/prompts.py:25`), but no 2–3 value activation, no Likert pre-questionnaire, no r0. Network live has no pre-turn step at all. |
| 20 | L5 | t0…tT deliberation and branching | **[VERIFIED]** | `deliberation/engine.py`, `experiment/runner.py`, `network_live.py`; `branching.py:152` deep-copy freeze/fork and `shared_turn_objects=0`; tests. |
| 21 | L5 | t+1 post-audit | **[PARTIAL]** | Apopsis s-mDiCE verified (`apopsis_bridge/local.py:133`); DQI exists via SPARQL/campaign, but is a composite of justification + rebuttal, not the README’s four submetrics; canary is a per-message boolean with no aggregate survival rate; no Q_post, Δs, or polarization variance. |
| 22 | L5 | Falsification gate (target vs predicted) | **[MISSING]** | No gate or typed separation. Offline validation scripts exist separately (persona fidelity, Greek benchmark, ARSM factorial). |
| 23 | L5 | Offline validation artifacts | **[VERIFIED]** | `reports/PERSONA_VALIDATION.md`, `GREEK_TURN_BENCHMARK.md`, `FACTORIAL_SUMMARY.md`, cutoff `AUDIT.md`. Mixed pilot result: semantic Δ +0.014 (p=0.001), but fidelity Δ +0.023 with CI crossing zero. |

## Cross-cutting findings

1. **README is ahead of the code.** `README.md:109-112` claims `complete` topology, antipodal seeding, Q_pre/Q_post, prospect theory, and four-component DQI. None of those are implemented as described. `docs/SMALL_WORLD_EXPERIMENT.md` is accurate; the README should be truthed or the features built.
2. **Path corrections:** there is no `network_diffusion_builder.py` — use `src/core/experiment/network.py` + `network_live.py`. `debate_factor_composer.py` lives only under `data/temporal_cutoff_20230509/data/users/Panos/projects/00.basline_experiment/notes/`. `00_Platform_Presentation/` is absent; the presentation canvas is under the cutoff root. `logs/telemetry_bus.jsonl` is legacy; current telemetry is per-run directories.
3. **The platform can generate and score discourse; it cannot yet measure whether deliberation changed a position.** That is the common dependency beneath Q(M), prospect theory, and the falsification gate.
4. **Both live studios predate HEAD.** `7860` started 2026-12-13 15:27; `7862` started 2026-12-10 13:44; HEAD commit is 2026-12-13 15:46. Restart both before live validation.

## Highest-leverage next step

**Implement the t−1 → t+1 attitude-measurement spine** — pre/post structured questionnaires, an `AttitudeVector` schema, and persisted Δs / polarization — and initialize r0 from Q_pre.

Concretely:

1. Add a configurable 4–6-axis Likert instrument (policy/trust axes) and `AttitudeVector` / `QuestionnaireResult` schemas.
2. At t−1, each agent retrieves 2–3 value anchors from persona memory and answers Q_pre as strict JSON; persist s_i(t−1) and r0.
3. At t+1, re-administer the same instrument; compute Δs_i, mean absolute shift, polarization variance, and cluster/party breakdowns.
4. Wire it into both the standard runner and the network/live diffusion path, with an opt-in flag and run-manifest serialization; add a read-only Experiment Console panel.
5. Tests: schema/parser, aggregation math, dry-run with no provider call, Greek/English prompts, serialization, and a live smoke run on the cutoff root after restarting `7862`.

This is the keystone: without measured attitudes, the prospect reference point, Q(M), and the falsification gate can only be approximated or overclaimed. It also closes the largest README-vs-code gap and needs no new corpus. The smaller `complete`-K_N/antipodal-topology fix and per-turn envelope hardening are sensible fast follow-ups, but they do not unlock the dependent variable.

## Test-suite caveat

The suite is offline and pins `sentence-transformers/all-MiniLM-L6-v2` (`tests/conftest.py:25`), redirects user data/logs to a temp directory, and uses temporary vector stores. Production `bge-m3` / `bge-reranker-v2-m3` behavior is covered by the recorded live smoke reports (`reports/GREEK_RUNTIME_SMOKE.md`, `reports/GREEK_TURN_BENCHMARK.md`), not by the default suite.
