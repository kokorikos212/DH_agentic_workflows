# Temporal cutoff — May 2023 leaders' debate (end-to-end)

**Rule:** keep only records whose `sitting_date` is a real date **strictly
before 2023-05-10**. Post-cutoff and undated records are excluded. No live
agent library or live port-7860 store was modified.

## Final RAG audit

Authoritative: `data/temporal_cutoff_20230509/AUDIT.json` and `AUDIT.md`.

| Leader | Agent id | Source | Points | Post-cutoff | Undated | Kept range |
|---|---|---|---:|---:|---:|---|
| Kyriakos Mitsotakis | `kyriakos_mitsotakis_agent` | Hellenic Parliament | 6,727 | 0 | 0 | 2013-01-10 .. 2023-02-22 |
| Alexis Tsipras | `alexis_tsipras_agent` | Hellenic Parliament | 7,855 | 0 | 0 | 2015-02-10 .. 2023-04-11 |
| Nikos Androulakis | `nikos_androulakis_agent` | **European Parliament (CRE)** | **521** | 0 | 0 | 2014-10-22 .. 2023-03-30 |
| Dimitris Koutsoumpas | `dimitrios_koutsoumpas_agent` | Hellenic Parliament | 4,307 | 0 | 0 | 2015-02-09 .. 2023-04-11 |
| Kyriakos Velopoulos | `kyriakos_velopoulos_agent` | Hellenic Parliament | 7,402 | 0 | 0 | 2019-07-20 .. 2023-04-06 |
| Gianis Varoufakis | `gianis_varoufakis_agent` | Hellenic Parliament | 3,401 | 0 | 0 | 2015-02-09 .. 2023-04-11 |

**Total: 30,213 pre-cutoff points; every agent passes the audit**
(`post_cutoff_points == 0`, `undated_points == 0`, `foreign_agent_points == 0`).

The Hellenic Androulakis record contains only post-cutoff Hellenic speeches
(his parliamentary record starts 2023-07-06). The cutoff persona therefore
uses his European Parliament record under the requested agent id
`nikos_androulakis_agent`; the old empty cutoff `nikolaos_androulakis_agent`
directory was removed from the cutoff root only.

## Androulakis European Parliament corpus

Built by `scripts/ingest_europarl_androulakis.py`:

- EP Open Data API CRE document index (`/documents?work-type=CRE_PLENARY`)
  for the 8th and 9th terms, 495 sittings strictly before the cutoff.
- The CRE `/speeches` dataset only covers 13 term-9 records and returns 204
  for term 8, so the script reads the official CRE XML distributions
  (`reds_iPlCre_Sit/...-REV.xml`), where each intervention is marked with
  `ORATEUR MEPID="125110"` and its delivered language.
- 506 Androulakis interventions found; 5 exact duplicate texts removed;
  **501 unique records**: 82 oral speeches + 419 written vote explanations,
  all Greek (`EL`), 2014-10-22 .. 2023-03-30. 57 sub-chunks below the
  40-word minimum were dropped.
- Chunking: sentence-aware windows (target 160, overlap 30, min 40) with the
  exact prefix
  `[Speaker: Nikos Androulakis | Role: MEP (S&D / PASOK-KINAL) | Date: … | Debate: …]`.
- Ingested as **521 bge-m3 1024-d points** in collection `persona_memory`
  under `data/temporal_cutoff_20230509/data/users/Panos/agents/nikos_androulakis_agent/`.
- Raw verified JSONL: `raw/nikos_androulakis_europarl.jsonl`; summary:
  `raw/nikos_androulakis_europarl_summary.json`; ingest manifest:
  `raw/nikos_androulakis_europarl_ingest.json`.
- **Written parliamentary questions** were not separately harvested: the EP
  API exposes only per-document question lookup, with no author-list endpoint,
  and the MEP activity page is bot-blocked. The 419 written vote explanations
  are included; the plenary speech record is complete.

## Prompt distillation (zero prompt leakage)

`scripts/distill_temporal_prompts.py` (Qwen3.6, temperature 0.0) rebuilds the
active `agent.md` body from 28 evidence excerpts per leader, all strictly
pre-cutoff. Every generated string is validated: English-only, no ISO date on
or after 2023-05-10, no 2024–2026 references, no June/May 2023 election
phrases and no Tempe inquiry/trial phrases.

| Agent | Status | Prompt chars | Prompt hash (active body) |
|---|---|---:|---|
| `kyriakos_mitsotakis_agent` | distilled_pre_cutoff | 1,650 | `8a17cb5dffd5…` |
| `alexis_tsipras_agent` | locked_pre_cutoff | 1,349 | `a2b89bcb716b…` |
| `nikos_androulakis_agent` | distilled_pre_cutoff | 1,717 | `b8a934939969…` |
| `dimitrios_koutsoumpas_agent` | distilled_pre_cutoff | 1,688 | `192c9f68216d…` |
| `kyriakos_velopoulos_agent` | distilled_pre_cutoff | 1,442 | `e279cb974fd0…` |
| `gianis_varoufakis_agent` | locked_pre_cutoff | 989 | `a95e2c284433…` |

Tsipras and Varoufakis already end on 2023-04-11; their active prompt bodies
are unchanged and locked. Full hashes, RAG point counts and sources are in
`data/temporal_cutoff_20230509/EXPERIMENT_MANIFEST.json`.

`scripts/scan_temporal_prompt_leakage.py` scans the six active bodies
(frontmatter and `<details>` archives excluded): **all six pass**, hashes
match the manifest, zero hard flags and zero warnings. Output:
`PROMPT_LEAKAGE_SCAN.json` / `.md`.

## Pre-cutoff mining and calibration

- Filtered payload root: `data/temporal_cutoff_20230509/rag/personas/`
  — 726 agents, 274,321 chunks from 387,464 scanned (113,143 post-cutoff
  chunks removed), plus the 501 EP records.
- `mine_persona_vectors.py --cutoff-date 2023-05-10` uses that root;
  calibration is over the full pre-cutoff population (724 agents with
  usable chunks), not just the six leaders.
- The 8-word shingle guard now strips explicit procedural formulas and
  verbatim-record editorial parentheticals before shingling (including
  Greek final-sigma normalization) and can drop held-out chunks that remain
  near-duplicates of train text. Drops are recorded in split warnings:
  Androulakis 20, Koutsoumpas 9; no other leader needed a drop.
- All **six profiles** were produced (`validation/mining_report.json`);
  their pre-cutoff six-axis vectors are written into the cutoff notes:

| Agent | Style vector (combative, epistemic, figurative, formal, emotional, open) |
|---|---|
| Mitsotakis | 2, 1, 2, 2, 5, 3 |
| Tsipras | 2, 1, 2, 3, 5, 3 |
| Androulakis | 1, 5, 2, 5, 2, 4 |
| Koutsoumpas | 4, 1, 5, 5, 4, 4 |
| Velopoulos | 5, 2, 3, 1, 4, 1 |
| Varoufakis | 4, 4, 4, 1, 5, 1 |

## Verification

- `AUDIT.json`: all six populated, `post_cutoff_points == 0`,
  `undated_points == 0`, `passes: true`.
- `PROMPT_LEAKAGE_SCAN.json`: all six pass; prompt hashes match the manifest.
- `search_memory` smoke test (bge-m3): Androulakis returned 2014-12-17,
  2015-05-20 and 2018-04-17 for a Turkey/rule-of-law query, and 2016-05-26 /
  2016-10-04 for an EU-funds query; no post-cutoff dates. The other five
  were already verified pre-cutoff.
- Full unit suite: `venv/bin/python -m pytest tests -q` — **2,309 passed,
  13 skipped** (exit 0, 302s). (A repo-root `pytest -q` also collects the
  eight `worktrees/*/tests` trees and aborts with `ImportPathMismatchError`;
  the project suite is `tests/`.)

## Cutoff Studio

- URL: <http://127.0.0.1:7862>
- PID: `2168505` (`data/temporal_cutoff_20230509/studio.pid`)
- Project: `temporal_cutoff_20230509`; six leader cards and canvas.
- Login: normal Panos credentials (copied into the trial root).
- Log: `/tmp/talos_cutoff_trial.log`. The live 7860 Studio keeps the full,
  post-cutoff stores and is untouched.

## Files

- `scripts/ingest_europarl_androulakis.py` — EP CRE harvest + bge-m3 ingest.
- `scripts/build_cutoff_payloads.py` — filtered payload/evidence root.
- `scripts/audit_temporal_cutoff.py` — six-store audit.
- `scripts/distill_temporal_prompts.py` — pre-cutoff prompt distillation.
- `scripts/scan_temporal_prompt_leakage.py` — active-prompt leakage scan.
- `scripts/build_temporal_cutoff_rag.py` — original Hellenic point-copy builder.
- `data/temporal_cutoff_20230509/` — audit, manifest, scan, raw EP JSONL,
  filtered payloads, cutoff stores, project, validation artifacts.
