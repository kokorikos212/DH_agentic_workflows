# Plurals Hybrid Deliberation Report

**Mode:** live
**Served model:** `Ar4ikov/Qwen4-35B-A3B-AWQ-INT4-W4A16-ASYM`
**Seed:** 20261215
**Base URL:** `http://139.91.183.23:12345/v1`
**Policy question:** Με το κόστος δανεισμού και τον πληθωρισμό να πιέζουν τα νοικοκυριά και την τοπική αυτοδιοίκηση, πρέπει το κράτος να προχωρήσει σε οριζόντια μείωση ΦΠΑ ή σε στοχευμένες επενδύσεις δημόσιων υποδομών και επιδόματα με δημοσιονομική πειθαρχία;

## Arm comparison

| Arm | Mean abs ΔΠ_stance | Var pre | Var post | ΔVar | Mean Π_nov | Visible Π_nov | Turns | Loop cycles / stop | Moderator used |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| ensemble_baseline | 0.250 | 0.000 | 0.062 | 0.062 | 0.987 | 1.000 | 6 | — | False |
| loop_reciprocal_apopsis | 0.333 | 0.000 | 0.139 | 0.139 | 0.974 | 0.974 | 18 | 3 / max_cycles | False |
| modular_bridge_dag | 0.083 | 0.000 | 0.035 | 0.035 | 0.980 | 0.988 | 12 | — | False |

## Individual normalized stance trajectories (Π_stance)

| Participant | Pre t−1 | Post ensemble_baseline | Post loop_reciprocal_apopsis | Post modular_bridge_dag |
|---|---:|---:|---:|---:|
| citizen_farmer | 0.500 | 0.500 | -0.500 | 0.500 |
| citizen_pensioner | 0.500 | 0.500 | 0.000 | 0.500 |
| citizen_teacher | 0.500 | 1.000 | 0.500 | 0.500 |
| mitsotakis_anchor | 0.500 | 1.000 | 0.500 | 1.000 |
| tsipras_anchor | 0.500 | 0.500 | 0.500 | 0.500 |
| varoufakis_anchor | 0.500 | 1.000 | 0.000 | 0.500 |

## Individual absolute shift

| Participant | ensemble_baseline | loop_reciprocal_apopsis | modular_bridge_dag |
|---|---:|---:|---:|
| citizen_farmer | 0.000 | 1.000 | 0.000 |
| citizen_pensioner | 0.000 | 0.500 | 0.000 |
| citizen_teacher | 0.500 | 0.000 | 0.000 |
| mitsotakis_anchor | 0.500 | 0.000 | 0.500 |
| tsipras_anchor | 0.000 | 0.000 | 0.000 |
| varoufakis_anchor | 0.500 | 0.500 | 0.000 |

## Dispersion and retained minority positions

| Arm | Post min | Post max | Minority positions |
|---|---:|---:|---|
| ensemble_baseline | 0.500 | 1.000 | — |
| loop_reciprocal_apopsis | -0.500 | 0.500 | citizen_farmer |
| modular_bridge_dag | 0.500 | 1.000 | — |

## Loop saturation curve

| Cycle | Mean Π_nov | Turn Π_nov | Below threshold (0.30) |
|---:|---:|---|---|
| 1 | 0.996 | 1.000, 1.000, 0.989, 1.000, 0.995, 0.995 | False |
| 2 | 0.975 | 0.984, 0.959, 0.964, 0.990, 0.979, 0.976 | False |
| 3 | 0.952 | 0.916, 0.966, 0.978, 0.961, 0.951, 0.939 | False |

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

- Single seed, N=6, one model (`Ar4ikov/Qwen4-35B-A3B-AWQ-INT4-W4A16-ASYM`); results are descriptive, not inferential.
- The Graph arm's six final nodes run in one parallel wave and do not read one another's final statements.
- The served model ID is recorded exactly; no result is labelled as a different model.
