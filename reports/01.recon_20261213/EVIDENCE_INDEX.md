# Evidence Index

All paths are relative to the repository root. Line references are from HEAD `de6841d`.

## Layer 1 — corpus and partitioning

| Claim | Evidence |
|---|---|
| Greek corpus pipeline | `src/core/parliament/` (`corpus/`, `sessions.py`, `documents.py`, `pdf_ocr.py`, `workbench_service.py`); tests `test_parliament_*`, `test_corpus_search.py` |
| EU Open Data v2 client/ingest | `src/core/parliament/europarl_client.py`, `europarl_ingest.py`; tests `test_europarl_client.py`, `test_europarl_ingest.py` |
| Cyprus VouliWatch absent | `grep -rilE "vouliwatch|vouli.watch"` over non-vendor trees returns nothing |
| Sentence-aware chunking | `src/core/rag/chunking.py:33` (`DEFAULT_TARGET_WORDS = 160`, `DEFAULT_OVERLAP_WORDS = 30`, bounds 35–200) |
| bge-m3 + reranker | `src/core/rag/settings.py` (`BAAI/bge-m3`, collection `persona_memory`, `top_k=4`); `src/core/rag/reranker.py` (`BAAI/bge-reranker-v2-m3`) |
| Session-level 80/20 split | `src/core/parliament/personas/mining.py` (`SHINGLE_SIZE = 8` at line 44; split and overlap guards at 429–548) |
| Split manifest | `data/validation/split_manifest.json`: ratio 0.2, 6,544 records |
| Temporal cutoff audit | `data/temporal_cutoff_20230509/AUDIT.md`: 30,213 points; 0 post-cutoff, 0 undated, 0 foreign-agent |
| Qdrant isolation/locks | `src/core/rag/vector_store.py:61` (`StoreLockedError`), `is_store_locked`; `src/core/rag/vector_store.py:1-20` documents exclusive local lock; tests `test_rag_vector_store.py`, `test_europarl_client.py::test_store_lock_probe_detects_an_open_writer` |

## Layer 2 — factorized agent

| Claim | Evidence |
|---|---|
| Six-axis StyleVector | `src/core/agent/persona_prompt_compiler.py:171` (`StyleVector`), `:491` (`compile_parametric_system_prompt`) |
| Cross-speaker quintile calibration | `src/core/parliament/personas/mining.py:1389+` (thresholds with small-sample shrinkage), `:1430+` (calibrated vector) |
| Persona anchor | `src/core/agent/persona_prompt_compiler.py:460,478`; loaded from YAML frontmatter in `src/core/vault/agents.py`, `src/core/experiment/network.py:180-227` |
| Turn builder | `src/core/agent/turn_builder.py` (`AgentTurn`, `AgentTurnBuilder`); `src/core/rag/turn.py` (`prepare_turn`) |
| Run-level provenance | `src/core/deliberation/artifacts.py:843` (`MANIFEST_NAME = "run.json"`), `:1090-1094` (model + prompt hash); `src/core/experiment/network_live.py:865-895` (roster model/temperature/prompt hash) |
| Envelope gap | Network turn rows (`src/core/experiment/network_live.py:902-958`) omit full system prompt, style vector, and model parameters; messages carry `trace`, `evidence_ids`, `max_tokens`, usage |
| Dock bundle gap | No `Dock` module under `src/`; closest is `src/core/agent/artifacts.py` (sandbox file diff) plus run folders/manifests |

## Layer 3 — cognitive runtime

| Claim | Evidence |
|---|---|
| Dual-process gate | `src/core/agent/persona_prompt_compiler.py:285` (`estimate_cognitive_budget`), `:37` (`DEFAULT_SYSTEM2_THRESHOLD = 250`) |
| System-2 floor | `src/core/experiment/config.py:30-90` (`ExperimentConfig`, `enforce_slow_system2`, `budget()`) |
| Word budgets | `src/core/agent/persona_prompt_compiler.py:437-452`: `(55, 80)` for System 2, `(30, 50)` for System 1; test `test_persona_prompt_compiler.py:84-93` |
| DeepThought | `src/core/agent/deepthought.py` (`DeepThoughtConfig` at 81, protocol at 228, `apply_protocol` at 251); tests `test_adaptive_thinking_budget.py`, `test_deepthought_and_conv_log.py` |
| Prospect theory absent | No `prospect`, `loss_aversion`, `λ≈2.25`, or reference-point utility code in `src/`; `docs/BRANCHING_EXPERIMENT.md:223` says the run does not establish a population-level loss-aversion effect |
| Adaptive reference point absent | No `r0`, `r_{t+1}`, or loss-frame state in `src/` |

## Layer 4 — control plane

| Claim | Evidence |
|---|---|
| Root supervisor and specialists | `src/core/agent/subagent_registry.py:27` (`ROOT_AGENT_ID = "chat_gini"`), `:253` analyst, `:279` curator, `:302` experimenter; REST `/api/agent/subagents` at `src/routers/agent.py:314` |
| Screen-scoped wiring | `frontend/src/App.tsx:1574`: only `activeScreen === 2` sends `subagent: 'gini_chat_analyst'`; no frontend reference to curator/experimenter |
| MCP bridge | `src/core/agent/mcp_bridge.py` (`SyncMcpOperatorBridge`, stdio session); `mcp_operator/server.py` |
| Operator tools | `mcp_operator/server.py`: `read_project_file` (441), `edit_project_file` (499), `search_workspace` (590), `run_workspace_command` (695), telemetry (318–440), EuroParl (1018–1205), NLP (1235–1442), persona memory (1523), workspace (1615) |
| Sandbox gap | `_resolve_inside_root` (165) confines path tools to `_root()`; `run_workspace_command` (695) runs `/bin/sh` with repo cwd and can escape it. Per-user agent tools use `resolve_sandbox_path` (`src/core/agent/tools/files_tools.py:184-191`, `project_tools.py:89-95`) |
| Telemetry | `app.py:172-241` (per-boot run directory, retention); `src/core/telemetry/`; `logs/run_20261213_132707_380195/`; `logs/operator_audit.jsonl` |
| Conversation logs | `src/core/telemetry/conversation_store.py:32` (`conversations_log`); `data/users/Panos/projects/00.basline_experiment/Verse/conversations_log/` |
| Read-only persona memory | `src/core/agent/tools/rag_tools.py:1-20` (one search tool, never crosses `agent_id`); bound tool has no `agent_id` at `:140+` |

## Layer 5 — experiment lifecycle

| Claim | Evidence |
|---|---|
| Q(M) absent | No `Q(M)`, quality-function, or non-separable score in `src/`; campaign aggregates separate columns at `src/core/experiment/campaign.py:44-66` |
| Four topologies | `src/core/experiment/network.py:372` (`TOPOLOGIES = ("line", "small_world", "scale_free", "modular")`); builders at `:656,676,737,789` |
| Complete K_N absent | No `complete` topology in the registry/router/UI; `tests/test_network_experiment.py:587-591` parametrizes only the four |
| Antipodal target only | `src/core/experiment/network.py:1063+` (`run_diffusion` round 0 is the single Spy broadcast); `:2687` prints the farthest-node target as a metric |
| t−2 seeding | `src/core/experiment/network.py:1030-1437`; `RandomAgentPicker` at 316; diffusion params at 576 |
| t−1 partial | `src/core/experiment/prompts.py:25` (`PRIVATE_MARKER`), `build_consideration_prompt` at 27; standard runner uses it at `src/core/experiment/runner.py:560+` |
| t0…tT | `src/core/deliberation/engine.py` (`run_deliberation` at 426); `src/core/experiment/runner.py` (`run_experiment` at 456); `src/core/experiment/network_live.py` (`run_live_network` at 1027) |
| Counterfactual branching | `src/core/experiment/branching.py:152` (`freeze_state`), 157 (`fork_state`), 510 (`shared_turn_objects`), 516 (asserts 0); tests `test_branching_*` |
| Apopsis / s-mDiCE | `src/core/apopsis_bridge/local.py:133` (`LocalApopsisEngine`), live servlet/client under `src/core/apopsis_bridge/`; tests `test_apopsis_*`, `test_deliberation_live_apopsis.py` |
| DQI | `src/core/discourse_graph/sparql.py:82` (composite = 0.5 mean justification + 0.5 rebuttal rate); campaign parses it at `src/core/experiment/campaign.py:539-565` |
| DQI mismatch | `README.md:112` claims Inclusivity, Justification, Respect, Constructive Politics; only justification + rebuttal are implemented |
| Canary | `src/core/experiment/network.py:1245` (`canary_preserved` boolean per message); no aggregate survival metric |
| Polarization variance absent | No `polarization`/`variance` metric in `src/core/experiment` or `src/core/deliberation` |
| Falsification gate absent | No target-vs-predicted typed separation or tolerance gate; offline scripts: `scripts/validate_persona_fidelity.py`, `scripts/evaluate_debate_turn.py`, `scripts/audit_temporal_cutoff.py`, cutoff `notes/analyze_factorial_grid.py` |
| Validation artifacts | `reports/PERSONA_VALIDATION.md`, `reports/GREEK_TURN_BENCHMARK.md`, `reports/TEMPORAL_CUTOFF_20230509.md`, `data/temporal_cutoff_20230509/.../runs/FACTORIAL_SUMMARY.md` |

## Test-suite evidence

- Collection: `venv/bin/python -m pytest --collect-only -q` → 2,543 tests.
- Full run: `venv/bin/python -m pytest -q` → **2,530 passed, 13 skipped, 0 failed** in 359.24 s (0:05:59), exit 0.
- Warnings: 9 (Starlette deprecations, LlamaIndex payload-index warning, Matplotlib tight-layout warnings).
- Isolation: `tests/conftest.py:25-30` pins MiniLM, min score 0.30, top-k 4, prompt language auto, stanza disabled; `:60-90` redirects user data and logs to a temp directory.
- Full log: `pytest_full.log` in this bundle.
