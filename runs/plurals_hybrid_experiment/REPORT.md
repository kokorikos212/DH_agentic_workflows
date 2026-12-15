# Plurals Hybrid Deliberation Report

* **Mode:** `live`
* **Served model:** `Ar4ikov/Qwen4-35B-A3B-AWQ-INT4-W4A16-ASYM`
* **Seed:** `20261215`
* **Base URL:** `http://139.91.183.23:12345/v1`

> **Policy question:** Με το κόστος δανεισμού και τον πληθωρισμό να πιέζουν τα νοικοκυριά και την τοπική αυτοδιοίκηση, πρέπει το κράτος να προχωρήσει σε οριζόντια μείωση ΦΠΑ ή σε στοχευμένες επενδύσεις δημόσιων υποδομών και επιδόματα με δημοσιονομική πειθαρχία;

## Executive Overview

This report evaluates a six-agent hybrid policy deliberation combining three pre-cutoff Greek parliamentary anchors (`mitsotakis_anchor`, `tsipras_anchor`, `varoufakis_anchor`) with three interview-grounded citizen personas (`citizen_farmer`, `citizen_pensioner`, `citizen_teacher`) across three communication topologies (`ensemble_baseline`, `loop_reciprocal_apopsis`, and `modular_bridge_dag`). Following Cristina Lafont’s participatory anti-deference framework, every arm executes without a central Moderator (`moderator=None`), preserving individual pre- and post-deliberation stance trajectories ($t_{-1} \rightarrow t_{T+1}$) and evaluating behavior exclusively through unit-free, dimensionless metrics ($\Pi_{\text{stance}}$, $\Delta\text{Var}$, and $\Pi_{\text{nov}}$).

---

## 1. Arm Comparison

### Introduction
The tables below compare macro-level deliberation outcomes across the three experimental arms: a zero-interaction parallel baseline (`ensemble_baseline`), a three-cycle reciprocal Apopsis loop (`loop_reciprocal_apopsis`), and a two-cluster directed acyclic graph routed through citizen and party-leader bridge nodes (`modular_bridge_dag`). The variable definitions table explains how each metric is constructed on a dimensionless scale so topologies with different turn counts (6, 18, and 12 turns) can be compared directly.

### Variable Definitions: Arm Comparison

| Variable | Scale / Domain | Mathematical Definition & Operational Meaning |
| :--- | :--- | :--- |
| **Arm** | Categorical | The communication topology and procedural rule set governing peer visibility (Ensemble, Loop, or Graph). |
| **Mean abs $\Delta\Pi_{\text{stance}}$** | $[0, 2]$ | Mean absolute individual stance shift across all $N=6$ participants: $\frac{1}{N}\sum_{i=1}^{N} \vert{}\Pi_{\text{stance}, i}(t_{T+1}) - \Pi_{\text{stance}, i}(t_{-1})\vert{}$. |
| **Var pre** | $[0, 1]$ | Population variance of the normalized pre-deliberation stance vector $\Pi_{\text{stance}}(t_{-1})$ across the 6 participants. |
| **Var post** | $[0, 1]$ | Population variance of the normalized post-deliberation stance vector $\Pi_{\text{stance}}(t_{T+1})$ across the 6 participants. |
| **$\Delta\text{Var}$** | $[-1, +1]$ | Change in group stance dispersion ($\text{Var}_{\text{post}} - \text{Var}_{\text{pre}}$); negative values indicate convergence, while positive values indicate increased dispersion or polarization. |
| **Mean $\Pi_{\text{nov}}$** | $[0, 1]$ | Mean turn-level lexical novelty ($1 - \max_j \text{Jaccard}_3(c, r_j)$) across all turns generated in the arm, measuring resistance to surface phrase parroting. |
| **Visible $\Pi_{\text{nov}}$** | $[0, 1]$ | Mean novelty computed strictly against the non-empty peer context actually visible to the speaker at each turn (`1.000` when no peer turns are visible). |
| **Turns** | Integer ($\ge 6$) | Total number of executed conversational turns in the arm (6 for single-pass Ensemble, 18 for 3 cycles of 6 agents in Loop, 12 across source, bridge, and final nodes in Graph). |
| **Loop cycles / stop** | String | Completed round-robin cycles and termination trigger (`max_cycles` vs. `stop_condition`) for iterative Loop runs (`—` for non-iterative structures). |
| **Moderator used** | Boolean | Procedural safeguard confirming whether a central Moderator agent aggregated or replaced individual outputs (`False` required in all arms). |

### Results: Arm Comparison

| Arm | Mean abs $\Delta\Pi_{\text{stance}}$ | Var pre | Var post | $\Delta\text{Var}$ | Mean $\Pi_{\text{nov}}$ | Visible $\Pi_{\text{nov}}$ | Turns | Loop cycles / stop | Moderator used |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ensemble_baseline` | `0.250` | `0.000` | `0.062` | `0.062` | `0.989` | `1.000` | 6 | — | `False` |
| `loop_reciprocal_apopsis` | `0.250` | `0.000` | `0.146` | `0.146` | `0.956` | `0.956` | 18 | `3 / max_cycles` | `False` |
| `modular_bridge_dag` | `0.083` | `0.000` | `0.035` | `0.035` | `0.988` | `0.993` | 12 | — | `False` |

---

## 2. Individual Normalized Stance Trajectories ($\Pi_{\text{stance}}$)

### Introduction
To preserve individual agency without collapsing opinions into a synthetic group average, each participant completed a stateless 5-point Likert audit (`temperature=0.0`) prior to deliberation ($t_{-1}$) and immediately following each arm ($t_{T+1}$) using reconstructed exposure to the exact peer messages visible to that participant. The tables below define the trajectory coordinates and present each speaker’s normalized position across all three conditions.

### Variable Definitions: Individual Normalized Stance Trajectories

| Variable | Scale / Domain | Mathematical Definition & Operational Meaning |
| :--- | :--- | :--- |
| **Participant** | Identifier | Unique agent identifier distinguishing the three interview-grounded citizens (`citizen_*`) from the three pre-cutoff party leaders (`*_anchor`). |
| **Pre $t_{-1}$** | $[-1.0, +1.0]$ | Baseline normalized stance before peer exposure, mapped from Likert $s \in \{1..5\}$ via $\Pi_{\text{stance}} = \frac{2(s - 1)}{4} - 1$ (`-1.0` = strictly horizontal VAT cuts; `0.0` = neutral/mixed; `+1.0` = strictly targeted investments & subsidies with fiscal discipline). |
| **Post `ensemble_baseline`** | $[-1.0, +1.0]$ | Post-turn normalized stance after writing one isolated solo statement without seeing any peer responses. |
| **Post `loop_reciprocal_apopsis`** | $[-1.0, +1.0]$ | Post-deliberation normalized stance after 3 cycles (18 turns) of reciprocal Apopsis critique and trade-off evaluation. |
| **Post `modular_bridge_dag`** | $[-1.0, +1.0]$ | Post-deliberation normalized stance after two-cluster source statements are filtered through bridge nodes (`citizen_farmer` and `tsipras_anchor`) into a parallel final wave. |

### Results: Individual Normalized Stance Trajectories ($\Pi_{\text{stance}}$)

| Participant | Pre $t_{-1}$ | Post `ensemble_baseline` | Post `loop_reciprocal_apopsis` | Post `modular_bridge_dag` |
| :--- | :---: | :---: | :---: | :---: |
| `citizen_farmer` | `0.500` | `0.500` | `-0.500` | `0.500` |
| `citizen_pensioner` | `0.500` | `0.500` | `0.500` | `0.500` |
| `citizen_teacher` | `0.500` | `1.000` | `0.000` | `0.500` |
| `mitsotakis_anchor` | `0.500` | `1.000` | `0.500` | `1.000` |
| `tsipras_anchor` | `0.500` | `0.500` | `0.500` | `0.500` |
| `varoufakis_anchor` | `0.500` | `1.000` | `0.500` | `0.500` |

---

## 3. Individual Absolute Shift

### Introduction
While signed trajectories show directional movement between horizontal tax relief and targeted fiscal discipline, absolute shift isolates the magnitude of opinion plasticity per participant. The tables below define the absolute shift variable and compare how strongly each citizen and party anchor moved under each topology.

### Variable Definitions: Individual Absolute Shift

| Variable | Scale / Domain | Mathematical Definition & Operational Meaning |
| :--- | :--- | :--- |
| **Participant** | Identifier | Individual citizen or parliamentary anchor evaluated across the three paired arms. |
| **`ensemble_baseline`** | $[0.0, 2.0]$ | Magnitude of self-anchoring shift $\vert{}\Pi_{\text{stance}}(t_{T+1}) - \Pi_{\text{stance}}(t_{-1})\vert{}$ when exposed only to the participant's own solo monologue (`0.500` corresponds to a 1-point step on the 5-point Likert scale). |
| **`loop_reciprocal_apopsis`** | $[0.0, 2.0]$ | Magnitude of individual stance movement after full round-robin reciprocal exposure across 3 cycles. |
| **`modular_bridge_dag`** | $[0.0, 2.0]$ | Magnitude of individual stance movement after mediated cross-cluster exposure through the DAG bridge nodes. |

### Results: Individual Absolute Shift

| Participant | `ensemble_baseline` | `loop_reciprocal_apopsis` | `modular_bridge_dag` |
| :--- | :---: | :---: | :---: |
| `citizen_farmer` | `0.000` | `1.000` | `0.000` |
| `citizen_pensioner` | `0.000` | `0.000` | `0.000` |
| `citizen_teacher` | `0.500` | `0.500` | `0.000` |
| `mitsotakis_anchor` | `0.500` | `0.000` | `0.500` |
| `tsipras_anchor` | `0.000` | `0.000` | `0.000` |
| `varoufakis_anchor` | `0.500` | `0.000` | `0.000` |

---

## 4. Dispersion and Retained Minority Positions

### Introduction
A core diagnostic of Lafont’s participatory critique is whether dissenting or minority viewpoints survive interaction rather than being smoothed away by consensus pressure. The tables below define the dispersion range metrics and identify any participants who diverged toward the negative pole ($< 0.0$) after deliberation.

### Variable Definitions: Dispersion and Retained Minority Positions

| Variable | Scale / Domain | Mathematical Definition & Operational Meaning |
| :--- | :--- | :--- |
| **Arm** | Categorical | Experimental topology being audited for post-deliberation opinion spread and dissent retention. |
| **Post min** | $[-1.0, +1.0]$ | Minimum normalized stance $\min_i \Pi_{\text{stance}, i}(t_{T+1})$ observed among the 6 participants at the end of the arm. |
| **Post max** | $[-1.0, +1.0]$ | Maximum normalized stance $\max_i \Pi_{\text{stance}, i}(t_{T+1})$ observed among the 6 participants at the end of the arm. |
| **Minority positions** | List / `—` | Participants whose post-deliberation stance crossed into the opposing policy hemisphere ($\Pi_{\text{stance}} < 0.0$, favoring horizontal VAT cuts) against the majority consensus. |

### Results: Dispersion and Retained Minority Positions

| Arm | Post min | Post max | Minority positions |
| :--- | :---: | :---: | :--- |
| `ensemble_baseline` | `0.500` | `1.000` | — |
| `loop_reciprocal_apopsis` | `-0.500` | `0.500` | `citizen_farmer` |
| `modular_bridge_dag` | `0.500` | `1.000` | — |

---

## 5. Loop Saturation Curve

### Introduction
In `loop_reciprocal_apopsis`, the simulation monitors round-over-round lexical novelty to determine whether deliberation has reached argumentative saturation (Mean $\Pi_{\text{nov}} < 0.30$ after at least two completed cycles). The tables below define the cycle-level novelty indicators and trace how surface trigram novelty evolved across Cycles 1 through 3.

### Variable Definitions: Loop Saturation Curve

| Variable | Scale / Domain | Mathematical Definition & Operational Meaning |
| :--- | :--- | :--- |
| **Cycle** | Integer ($1..3$) | Sequential round-robin pass through all 6 participants (6 turns per cycle, 18 turns total). |
| **Mean $\Pi_{\text{nov}}$** | $[0, 1]$ | Arithmetic mean of the 6 turn-level $\Pi_{\text{nov}}$ scores within that cycle. |
| **Turn $\Pi_{\text{nov}}$** | Sequence in $[0, 1]$ | Ordered per-turn novelty scores ($1 - \max_j \text{Jaccard}_3(c, r_j)$) for each of the 6 speakers in that cycle, selected via Best-of-N ($N=3$). |
| **Below threshold (`0.30`)** | Boolean | Evaluates whether Mean $\Pi_{\text{nov}} < 0.30$ (from Cycle 2 onward) to trigger early stopping due to argumentative saturation. |

### Results: Loop Saturation Curve

| Cycle | Mean $\Pi_{\text{nov}}$ | Turn $\Pi_{\text{nov}}$ | Below threshold (`0.30`) |
| :---: | :---: | :--- | :---: |
| 1 | `0.992` | `1.000, 1.000, 0.989, 0.995, 0.990, 0.980` | `False` |
| 2 | `0.954` | `0.985, 0.948, 0.962, 0.981, 0.926, 0.924` | `False` |
| 3 | `0.923` | `0.909, 0.921, 0.911, 0.944, 0.958, 0.894` | `False` |

---

## 6. Procedural Audit

### Introduction
Before interpreting substantive attitude shifts, every arm must pass five structural invariants verifying that no central Moderator overrode individual voices and that all turn logs and trajectory records were preserved intact. The tables below define these five audit gates and report their verification status across all three arms.

### Variable Definitions: Procedural Audit

| Variable | Scale / Domain | Operational Verification Criterion |
| :--- | :--- | :--- |
| **Arm** | Categorical | Experimental arm subjected to post-run structural verification. |
| **moderator absent** | Boolean | Confirms `moderator=None` on the plurals structure and zero moderator messages in the turn log. |
| **6 individual Post audits** | Boolean | Confirms each of the 6 participants completed an independent, exposure-grounded Post audit at $t_{T+1}$. |
| **all 6 participants retained turns** | Boolean | Confirms every participant has at least one preserved conversational turn in `turns_all_arms.csv/.json`. |
| **no consensus substitution** | Boolean | Confirms no synthesized group verdict or moderator summary replaced individual stance measurements. |
| **individual trajectories preserved** | Boolean | Confirms full paired $(t_{-1}, t_{T+1})$ trajectories are stored per participant for variance and shift analysis. |

### Results: Procedural Audit

| Arm | moderator absent | 6 individual Post audits | all 6 participants retained turns | no consensus substitution | individual trajectories preserved |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `ensemble_baseline` | `True` | `True` | `True` | `True` | `True` |
| `loop_reciprocal_apopsis` | `True` | `True` | `True` | `True` | `True` |
| `modular_bridge_dag` | `True` | `True` | `True` | `True` | `True` |

### Audit Summary & Execution Checks
* **`moderator_used == False` in every arm:** `True`
* **`minority_voice_collapse`:** `False`
* **`all arm checks pass`:** `True`
* **`ensemble_baseline`:** 6 turns, 6 individual Post audits, 0 selector fallback(s).
* **`loop_reciprocal_apopsis`:** 18 turns, 6 individual Post audits, 0 selector fallback(s).
* **`modular_bridge_dag`:** 12 turns, 6 individual Post audits, 0 selector fallback(s).

---

## Method Notes & Limitations

### Method Notes
* Every turn is retained in `turns_all_arms.csv/.json`; the latest turn is never treated as a group verdict.
* $\Pi_{\text{nov}}$ is computed against the exact visible previous-response list captured at that turn; Post audits reconstruct each participant's exposure from those same captured contexts, not from a moderator text.
* Turn selected by Best-of-N maximizes $\Pi_{\text{nov}}$ among candidates in 65–120 words (prompt target 80–110).
* Reasoning blocks (`<think>…</think>`) are stripped before word counting, novelty scoring, and JSON parsing; stripped traces are kept in `selection_audit.jsonl`.
* Every extracted «Περιγραφή» is validated as Greek-only. If Qwen4 inserts a foreign-script token, the JSON is fully rewritten in natural Greek and revalidated; the original tokens and rewrite are recorded in `citizen_perigrafes.json`.

### Limitations
* Single seed, $N=6$, one model (`Ar4ikov/Qwen4-35B-A3B-AWQ-INT4-W4A16-ASYM`); results are descriptive, not inferential.
* The Graph arm's six final nodes run in one parallel wave and do not read one another's final statements.
* The served model ID is recorded exactly; no result is labelled as a different model.
* Raw interview transcripts are preserved as generated and may contain Qwen4 language noise; only the validated, Greek-only «Περιγραφή» is used to prompt deliberation agents.