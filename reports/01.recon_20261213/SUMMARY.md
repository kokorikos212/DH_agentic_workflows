# Talos Reconnaissance Bundle — 2026-12-13

This bundle contains the read-only platform audit, runtime/data inventory, test results, and evidence index for the Talos `DH_agentic_workflows` checkout.

**Verdict:** Layers 1–4 are substantially implemented and tested. Layer 5's experimental measurement spine is the missing middle: there is no structured pre/post attitude questionnaire, no prospect-theory reference-point utility, no Q(M), and no falsification gate. The README claims several of these features before the code implements them.

## Bundle contents

| File | Purpose |
|---|---|
| `READINESS_MATRIX.md` | Five-layer readiness/gap matrix, cross-cutting findings, recommended next step |
| `RUNTIME_AND_DATA.md` | Live studio processes, ports, vLLM probes, Qdrant lock state, corpus/data inventory |
| `EVIDENCE_INDEX.md` | File:line evidence for every [VERIFIED] / [PARTIAL] / [MISSING] verdict |
| `TEST_RESULTS.txt` | Test command, collection count, pass/skip/fail summary, isolation caveats |
| `pytest_full.log` | Full pytest output (2,530 passed, 13 skipped, 0 failed, exit 0) |
| `runtime_state.json` | Machine-readable runtime/git/studio/lock/test state |
| `data_inventory.json` | Machine-readable corpus, cutoff, validation, and persona-store inventory |
| `RECON_COMMANDS.md` | Read-only commands used to reproduce the audit |
| `CHECKSUMS.sha256` | SHA-256 hashes for every file in this bundle |
| `DOWNLOAD.txt` | The `scp` command for downloading the zip |

## Highest-leverage next step

Implement the **t−1 → t+1 attitude-measurement spine**: a configurable 4–6-axis Likert instrument, `AttitudeVector` / `QuestionnaireResult` schemas, Q_pre at t−1, Q_post at t+1, persisted Δs and polarization variance, and r0 initialized from Q_pre. It is the dependency beneath Q(M), prospect theory, and the falsification gate, and it closes the largest README-vs-code gap.

## Safety / scope

- No source files were modified.
- No `.env`, credentials, API keys, or private data stores are included.
- Qdrant stores were not opened; lock state was probed with a non-blocking `flock`.
- The git working tree still shows only the pre-existing untracked `artifacts/`, `reports/`, `runs/`.
