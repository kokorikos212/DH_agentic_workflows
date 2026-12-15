# Plurals Hybrid Deliberation Report

> **DRY RUN — deterministic mock responses. This is an interface and arithmetic check, not scientific evidence.**

**Mode:** dry-run
**Served model:** `dry-run-responder`
**Seed:** 20261215
**Base URL:** `offline`
**Policy question:** Με το κόστος δανεισμού και τον πληθωρισμό να πιέζουν τα νοικοκυριά και την τοπική αυτοδιοίκηση, πρέπει το κράτος να προχωρήσει σε οριζόντια μείωση ΦΠΑ ή σε στοχευμένες επενδύσεις δημόσιων υποδομών και επιδόματα με δημοσιονομική πειθαρχία;

## Arm comparison

| Arm | Mean abs ΔΠ_stance | Var pre | Var post | ΔVar | Mean Π_nov | Visible Π_nov | Turns | Loop cycles / stop | Moderator used |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| ensemble_baseline | 0.750 | 0.146 | 0.556 | 0.410 | 0.491 | 1.000 | 6 | — | False |
| loop_reciprocal_apopsis | 0.833 | 0.146 | 0.451 | 0.306 | 0.630 | 0.630 | 18 | 3 / max_cycles | False |
| modular_bridge_dag | 0.583 | 0.146 | 0.472 | 0.326 | 0.537 | 0.856 | 12 | — | False |

## Individual normalized stance trajectories (Π_stance)

| Participant | Pre t−1 | Post ensemble_baseline | Post loop_reciprocal_apopsis | Post modular_bridge_dag |
|---|---:|---:|---:|---:|
| citizen_farmer | 1.000 | -1.000 | 1.000 | 0.000 |
| citizen_pensioner | 1.000 | -0.500 | 0.500 | 1.000 |
| citizen_teacher | 1.000 | 1.000 | -0.500 | 0.000 |
| mitsotakis_anchor | 0.500 | 1.000 | -0.500 | 0.000 |
| tsipras_anchor | 0.000 | 0.000 | -1.000 | -1.000 |
| varoufakis_anchor | 1.000 | 0.500 | 0.000 | 1.000 |

## Individual absolute shift

| Participant | ensemble_baseline | loop_reciprocal_apopsis | modular_bridge_dag |
|---|---:|---:|---:|
| citizen_farmer | 2.000 | 0.000 | 1.000 |
| citizen_pensioner | 1.500 | 0.500 | 0.000 |
| citizen_teacher | 0.000 | 1.500 | 1.000 |
| mitsotakis_anchor | 0.500 | 1.000 | 0.500 |
| tsipras_anchor | 0.000 | 1.000 | 1.000 |
| varoufakis_anchor | 0.500 | 1.000 | 0.000 |

## Dispersion and retained minority positions

| Arm | Post min | Post max | Minority positions |
|---|---:|---:|---|
| ensemble_baseline | -1.000 | 1.000 | citizen_farmer, citizen_pensioner |
| loop_reciprocal_apopsis | -1.000 | 1.000 | citizen_farmer, citizen_pensioner |
| modular_bridge_dag | -1.000 | 1.000 | tsipras_anchor |

## Loop saturation curve

| Cycle | Mean Π_nov | Turn Π_nov | Below threshold (0.30) |
|---:|---:|---|---|
| 1 | 0.811 | 1.000, 0.935, 0.699, 0.730, 0.788, 0.712 | False |
| 2 | 0.616 | 0.492, 0.714, 0.534, 0.644, 0.609, 0.705 | False |
| 3 | 0.464 | 0.570, 0.211, 0.557, 0.674, 0.378, 0.394 | False |

## Procedural audit

| Arm | moderator absent | 6 individual Post audits | all 6 participants retained turns | no consensus substitution | individual trajectories preserved |
|---|---|---|---|---|---|
| ensemble_baseline | True | True | True | True | True |
| loop_reciprocal_apopsis | True | True | True | True | True |
| modular_bridge_dag | True | True | True | True | True |

- **moderator_used == False in every arm:** True
- **minority_voice_collapse:** False
- **all arm checks pass:** True
- `ensemble_baseline`: 6 turns, 6 individual Post audits, 0 selector fallback(s).
- `loop_reciprocal_apopsis`: 18 turns, 6 individual Post audits, 0 selector fallback(s).
- `modular_bridge_dag`: 12 turns, 6 individual Post audits, 0 selector fallback(s).

## Method notes

- Every turn is retained in `turns_all_arms.csv`/`.json`; the latest turn is never treated as a group verdict.
- `Π_nov` is computed against the exact visible previous-response list captured at that turn; Post audits reconstruct each participant's exposure from those same captured contexts, not from a moderator text.
- Turn selected by Best-of-N maximizes `Π_nov` among candidates in 65–120 words (prompt target 80–110).
- Reasoning blocks (`<think>…</think>`) are stripped before word counting, novelty scoring and JSON parsing; stripped traces are kept in `selection_audit.jsonl`.

## Limitations

- Single seed, N=6, one model (`dry-run-responder`); results are descriptive, not inferential.
- The Graph arm's six final nodes run in one parallel wave and do not read one another's final statements.
- The served model ID is recorded exactly; no result is labelled as a different model.
