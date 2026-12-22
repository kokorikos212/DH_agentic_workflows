# answer_reframing_pipeline — runs index

Each run directory is a self-contained, reproducible artifact bundle:
`manifest.json` (served models, endpoint metadata, instruction hashes, seed,
settings), `results.json` (all stage outputs, rows, checks, agreement),
`REPORT.md`, `final_table.md`, `audit_report.md`, and `primary/` / `secondary/`
stage JSON, raw responses and raw validation attempts.

| Run directory | Mode / timestamp (UTC) | Schema id | Primary model | Rows | Polarity | Round-trip sim | Nuance coverage | Auditor fidelity / round-trip | Ethos separated | Agreement |
|---|---|---|---|---|---|---|---|---|---|---|
| `dry_run/` | dry-run · 2026-12-21T14:40Z | `answer_reframing_pipeline-manifest-v1` | offline deterministic | 10 | 10/10 | 0.517 | 14/16 (88%) | 0.88 / 0.82 | Yes | 10 matched, Jaccard 1.00, mean \|Δ\| 0.14, r=0.998 |
| `varoufakis_2023_05_10_run1/` | live · 2026-12-21T14:04Z | legacy `talos-plurals-reverse-question-*` | `Ar4ikov/Qwen4-35B-A3B-AWQ-INT4-W4A16-ASYM` | 14 | 14/14 | 0.790 | 21/25 (84%) | 0.72 / 0.79 | No | 7 matched, Jaccard 0.44, mean \|Δ\| 0.286, r=0.730 (Gemma panel) |
| `varoufakis_2023_05_10_run2/` | live · 2026-12-21T14:24Z | legacy `talos-plurals-reverse-question-*` | `Ar4ikov/Qwen4-35B-A3B-AWQ-INT4-W4A16-ASYM` | 12 | 12/12 | 0.627 | 23/26 (88%) | 0.82 / 0.78 | Yes | unavailable — Gemma architect malformed JSON on 3 attempts |

## Model / endpoint facts recorded in manifests

- Primary profile: `qwen` → `https://pangaia.ics.forth.gr/llm/qwen/v1`,
  advertised/served ID in run 1 & 2:
  `Ar4ikov/Qwen4-35B-A3B-AWQ-INT4-W4A16-ASYM` (not the requested
  `QuantTrio/Qwen3.6-35B-A3B-AWQ`, which this endpoint does not serve).
- Agreement profile: `gemma` →
  `https://pangaia.ics.forth.gr/llm/gemma/v1`, served ID
  `RedHatAI/gemma-4-26B-A4B-it-FP8-Dynamic`.
- Both live runs used seed `20261221`, `max_attempts=3`, Plurals `0.7`,
  `qdrant_accessed: false`, `network_policy: local-vllm-only`.

## Notes on historical artifacts

- Run 1 was executed before the revised instruction contracts (structured
  rhetorical items, stance–evidence alignment, dequantification rule,
  propagation of `specific_details` to reconstructor/auditor). Run 2 used the
  revised instruction contracts and dequantification rule, but was launched
  through the pre-refactor CLI and therefore its `manifest.json`/`results.json`
  retain the legacy `talos-plurals-reverse-question-*` schema ids and
  `REPORT.md` title. Content/outputs are unchanged; future runs through
  `python -m answer_reframing_pipeline.run` use the new
  `answer_reframing_pipeline-*` ids.
- Run 2's secondary (Gemma) agreement run failed because its architect
  returned malformed JSON (missing closing quote/comma after
  `reverse_question`) three times; the primary Qwen result is complete and
  the failure is recorded as `inter_persona_agreement.unavailable = true`.
- Run 2's auditor flagged the 150-year and five-year details as missing
  because `specific_details` was not yet injected into the reconstructor and
  auditor prompts; the details are present in the run's architecture output
  (`specific_details` on Q8/Q11). The code path now injects them on future
  runs.
- `dry_run/` was refreshed after the subsystem refactor (including the
  `specific_details` propagation change) and again after adding ideological
  salience / claim category scoring, using the deterministic offline backend;
  it is the current contract smoke test.
