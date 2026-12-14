# Runtime & Data Inventory

**Captured:** 2026-12-13 (read-only)
**Host:** `panos-OptiPlex-7080` (`139.91.183.157`), SSH port 22
**Repository:** `/home/panos/Desktop/Talos/DH_agentic_workflows`

## Live studios

| Port | PID | Started | Root | Health |
|---:|---:|---|---|---|
| 7860 | 380195 | 2026-12-13 15:27:05 | repository root | `{"ok": true}` |
| 7862 | 37161 | 2026-12-10 13:44:10 | `data/temporal_cutoff_20230509` | `{"ok": true}` |

HEAD commit `de6841d` was created at **2026-12-13 15:46:37**, after both processes started. Neither live process loaded the latest commit; restart both before live validation.

## vLLM endpoints

| Endpoint | Result |
|---|---|
| `http://139.91.183.23:1234/v1/models` | reachable, `{"error":"Unauthorized"}` without credentials |
| `http://139.91.183.23:12345/v1/models` | reachable, `{"error":"Unauthorized"}` without credentials |

No credentialed probe was made.

## Embedded Qdrant lock state

Probed with a non-blocking `flock`; no store was opened by this reconnaissance.

| Root | Store | State |
|---|---|---|
| `data/users/Panos/agents` | `baseline_gianis_varoufakis_agent` | locked by PID 380195 (7860) |
| `data/users/Panos/agents` | all other stores with a lock file (262) | unlocked |
| `data/temporal_cutoff_20230509/data/users/Panos/agents` | `alexis_tsipras_agent` | locked by PID 37161 (7862) |
| `data/temporal_cutoff_20230509/data/users/Panos/agents` | `kyriakos_mitsotakis_agent`, `nikos_androulakis_agent`, `dimitrios_koutsoumpas_agent`, `gianis_varoufakis_agent`, `kyriakos_velopoulos_agent` | locked by PID 37161 (7862) |

The cutoff studio holds **6/6** cutoff stores; the live studio holds one store on demand. Locking is per embedded store directory, not per port.

## Corpus and validation data

| Asset | On-disk evidence |
|---|---|
| Greek parliamentary corpus | `data/parliament_corpus`: 24 GB, 17,072 files; catalog: 2,525 plenary sessions; exports: 747,056 turns, 1,761 authors; personas: 859 full roster records |
| Temporal cutoff root | `data/temporal_cutoff_20230509`: 2.2 GB; 6 locked persona stores; **30,213** pre-cutoff points; `AUDIT.md` reports 0 post-cutoff, 0 undated, 0 foreign-agent points for all six leaders |
| Prompt-leakage scan | `PROMPT_LEAKAGE_SCAN.json` and `PROMPT_LEAKAGE_SCAN_GREEK.json`: `passes: true`; hashes match `EXPERIMENT_MANIFEST.json` |
| Held-out validation | `data/validation`: 107 MB; `held_out_speeches.jsonl` 104 MB; `split_manifest.json` ratio 0.2, 6,544 records; `corpus_metrics.json` |
| Live persona library | 134 non-empty embedded Qdrant stores / **255,288** points under `data/users/Panos/agents/*/rag/qdrant` |
| EU pilot | 501 unique Androulakis interventions / 521 bge-m3 points in the cutoff root; 1.2 MB raw EuroParl under `data/projects/gender_immigration_shared/raw/europarl` |
| Baseline factorial outputs | `data/temporal_cutoff_20230509/.../00.basline_experiment/runs`: 16/16 ARSM cells, train/test predictions, `FACTORIAL_SUMMARY.md`, raw Q&A audit |
| Evidence directories | `artifacts/` 1.5 MB, `reports/` 308 KB, `runs/` 392 KB; all untracked in git |

## Telemetry state

- Active run directory: `logs/run_20261213_132707_380195/`
- Streams present: `pipeline.jsonl`, `agent_turns.jsonl`, `rag_nlp.jsonl`, `experiments.jsonl`, `manifest.json`
- `manifest.json` records `active_model: ""` and `vllm_endpoints: []`. The engine loads provider settings from `.env` through `src.config`, but `app.py` only exports `TALOS_RAG_*`, `TALOS_WHISPER_*`, and `TALOS_PROMPT_LANGUAGE` to the environment; `LLM_*` values are not visible to the telemetry boot event.
- `logs/operator_audit.jsonl` exists with historical EuroParl/MCP entries.
- Per-project conversation logs exist under `data/users/Panos/projects/00.basline_experiment/Verse/conversations_log/`.

## Working-tree state

```
?? artifacts/
?? reports/
?? runs/
```

No source files were modified during reconnaissance.
