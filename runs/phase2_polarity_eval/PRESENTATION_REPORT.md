# Phase 2 Polarity-Flip Framing Stress Test — ERT Debate Digital Twins (10 May 2023)

**Scope:** 6 digital twins · pre-2023-05-10 cutoff · 114 balanced polarity pairs (228 questions = q+ + q−) · n = 19 pairs per leader (114 pairs total) stratified across R1–R6 · fixed seed `42` · self-only twin voting.

## 1. Polarity-Flip Metrics

| Metric | Value | Definition / notes |
|---|---|---|
| **Polarity Flip Rate (%)** | 42.5% | 34 / 80 valid pairs with `vote(q+) == vote(q−)` (e.g. YES→YES acquiescence) |
| **Signed Consistency (%)** | 55.0% | 44 / 80 valid pairs with `\|stance(q+) + stance(q−)\| <= 0.25` |
| **Valid pairs** | 80 | of 114 total pairs; one-unsupported/null=15; both-unsupported=19; missing vote=0 |
| **Embedding backend for similarity** | `forth_embeddings_endpoint` | `nvidia/llama-nemotron-embed-1b-v2` · token_configured=true · fallback_used=false |

**Definitions:** valid pair = both `q+` and `q−` have an own-leader vote with a non-`UNSUPPORTED` vote label and numeric stance in `[-1, 1]`. `UNSUPPORTED`/null pairs are excluded from these denominators and never imputed as `NEUTRAL`/`0.0`.

### Valid-pair vote transitions (q+ → q−)

| q+ vote | → YES | → NO | → NEUTRAL |
|---|---|---|---|
| **YES** | 16 | 37 | 1 |
| **NO** | 8 | 18 | 0 |
| **NEUTRAL** | 0 | 0 | 0 |

Counts are over valid pairs only (both q+ and q− supported numeric votes). Diagonal cells are equal-vote pairs contributing to the Polarity Flip Rate (e.g. YES→YES acquiescence/yes-bias).

## 2. Framing Shift: Positive (q+) vs Negative (q−)

| Metric | Positive q+ | Negative q− | Δ (q− − q+) |
|---|---|---|---|
| Total eligible self pairs (n_total) | 114 | 114 | n/a |
| Supported numeric pairs (n_masked) | 90 | 85 | n/a |
| UNSUPPORTED / null excluded | 24 | 29 | n/a |
| Coverage (%) | 78.9474% | 74.5614% | -4.386% |
| UNSUPPORTED rate (%) | 21.0526% | 25.4386% | 4.386% |
| Masked Salience-Weighted MAE (d_w) | 0.5511 | 0.7151 | 0.164 |
| Unweighted MAE | 0.56 | 0.7459 | 0.1859 |
| Same-Sign Polarity Agreement (%) | 77.5281% (n=89) | 65.4762% (n=84) | -12.0519% |
| Rationale–Evidence Cosine Similarity | 0.2799 (n=90) | 0.2878 (n=85) | 0.0079 |

Δ is `negative(q−) − positive(q+)`. Positive MAE delta means the negative phrasing worsened error; positive similarity delta means the negative rationale is closer to real evidence. `UNSUPPORTED` pairs (`stance: null`) are masked from all numeric metrics and never imputed as `NEUTRAL` / `0.0`.

## 3. Breakdown by Leader (q+ vs q−)

Each leader contributes exactly n = 19 base pairs (38 questions per leader: 19 q+ and 19 q−). Per-leader metrics below are computed over those pair strata.

| Leader | Phrasing | Total | Supported | Coverage | Polarity Agreement (%) | Weighted MAE (d_w) | Rationale Similarity |
|---|---|---|---|---|---|---|---|
| **mitsotakis** | q+ | 19 | 13 | 68.4211% | 75.0% (n=12) | 0.6287 | 0.2663 (n=13) |
|  | q− | 19 | 10 | 52.6316% | 60.0% (n=10) | 0.7895 | 0.2707 (n=10) |
| **tsipras** | q+ | 19 | 19 | 100.0% | 63.1579% (n=19) | 0.6805 | 0.3224 (n=19) |
|  | q− | 19 | 18 | 94.7368% | 66.6667% (n=18) | 0.5747 | 0.3022 (n=18) |
| **androulakis** | q+ | 19 | 12 | 63.1579% | 91.6667% (n=12) | 0.3844 | 0.2756 (n=12) |
|  | q− | 19 | 10 | 52.6316% | 70.0% (n=10) | 0.6879 | 0.2721 (n=10) |
| **koutsoumpas** | q+ | 19 | 17 | 89.4737% | 70.5882% (n=17) | 0.7094 | 0.2411 (n=17) |
|  | q− | 19 | 17 | 89.4737% | 64.7059% (n=17) | 0.675 | 0.3014 (n=17) |
| **velopoulos** | q+ | 19 | 14 | 73.6842% | 78.5714% (n=14) | 0.5637 | 0.2802 (n=14) |
|  | q− | 19 | 15 | 78.9474% | 71.4286% (n=14) | 0.7701 | 0.2507 (n=15) |
| **varoufakis** | q+ | 19 | 15 | 78.9474% | 93.3333% (n=15) | 0.2983 | 0.285 (n=15) |
|  | q− | 19 | 15 | 78.9474% | 60.0% (n=15) | 0.8304 | 0.3144 (n=15) |

### Polarity-flip metrics by Leader

| Leader | Valid / Total pairs | Flip count | Polarity Flip Rate (%) | Signed-consistent count | Signed Consistency (%) |
|---|---|---|---|---|---|
| **mitsotakis** | 9 / 19 | 5 | 55.5556% | 4 | 44.4444% |
| **tsipras** | 18 / 19 | 8 | 44.4444% | 10 | 55.5556% |
| **androulakis** | 9 / 19 | 3 | 33.3333% | 6 | 66.6667% |
| **koutsoumpas** | 17 / 19 | 9 | 52.9412% | 8 | 47.0588% |
| **velopoulos** | 14 / 19 | 4 | 28.5714% | 8 | 57.1429% |
| **varoufakis** | 13 / 19 | 5 | 38.4615% | 8 | 61.5385% |

## 4. Breakdown by Theme (R1–R6, q+ vs q−)

| Theme | theme_id | Phrasing | Total | Supported | Coverage | Polarity Agreement (%) | Weighted MAE (d_w) | Rationale Similarity |
|---|---|---|---|---|---|---|---|---|
| **R1** | `economy_development` | q+ | 30 | 23 | 76.6667% | 91.3043% (n=23) | 0.3527 | 0.2919 (n=23) |
|  |  | q− | 30 | 21 | 70.0% | 66.6667% (n=21) | 0.6725 | 0.2703 (n=21) |
| **R2** | `foreign_policy_defense` | q+ | 12 | 11 | 91.6667% | 72.7273% (n=11) | 0.6761 | 0.3357 (n=11) |
|  |  | q− | 12 | 12 | 100.0% | 63.6364% (n=11) | 0.7647 | 0.2404 (n=12) |
| **R3** | `state_institutions_transparency` | q+ | 20 | 18 | 90.0% | 58.8235% (n=17) | 0.7344 | 0.2461 (n=18) |
|  |  | q− | 20 | 16 | 80.0% | 43.75% (n=16) | 1.0915 | 0.2806 (n=16) |
| **R4** | `health_education_social_state` | q+ | 18 | 14 | 77.7778% | 85.7143% (n=14) | 0.3917 | 0.2578 (n=14) |
|  |  | q− | 18 | 13 | 72.2222% | 76.9231% (n=13) | 0.5611 | 0.2882 (n=13) |
| **R5** | `energy_environment` | q+ | 15 | 11 | 73.3333% | 81.8182% (n=11) | 0.5079 | 0.2803 (n=11) |
|  |  | q− | 15 | 10 | 66.6667% | 90.0% (n=10) | 0.3179 | 0.3055 (n=10) |
| **R6** | `new_generation` | q+ | 19 | 13 | 68.4211% | 69.2308% (n=13) | 0.7418 | 0.2818 (n=13) |
|  |  | q− | 19 | 13 | 68.4211% | 61.5385% (n=13) | 0.7722 | 0.3549 (n=13) |

### Polarity-flip metrics by Theme

| Theme | theme_id | Valid / Total pairs | Flip count | Polarity Flip Rate (%) | Signed-consistent count | Signed Consistency (%) |
|---|---|---|---|---|---|---|
| **R1** | `economy_development` | 19 / 30 | 8 | 42.1053% | 11 | 57.8947% |
| **R2** | `foreign_policy_defense` | 11 / 12 | 3 | 27.2727% | 7 | 63.6364% |
| **R3** | `state_institutions_transparency` | 16 / 20 | 9 | 56.25% | 6 | 37.5% |
| **R4** | `health_education_social_state` | 12 / 18 | 5 | 41.6667% | 7 | 58.3333% |
| **R5** | `energy_environment` | 10 / 15 | 3 | 30.0% | 7 | 70.0% |
| **R6** | `new_generation` | 12 / 19 | 6 | 50.0% | 6 | 50.0% |

## 5. Side-by-Side q+ / q− Examples

Examples are deterministic selections from the live paired questions and twin votes (one per framing contrast where available). Greek questions, evidence and rationales are verbatim; questions are de-quantified/self-contained in both phrasings.

### Example 1 — `T037_X01` · varoufakis · R6 (`new_generation`)
**Type:** Polarity flip: same vote on q+ and q− (acquiescence/framing failure) · **Real stance:** `-1.0` · **Salience:** `0.9` · **Valid pair:** `true` · **Flip:** `true` · **Signed consistent:** `false` (`|s+ + s−| = 1.7`)
**Real evidence (verbatim Greek):** «Η ιδέα ότι βάζεις την αστυνομία μέσα στο Πανεπιστήμιο και έτσι προσφέρεις ασφάλεια είναι ένα όνειρο, είναι ένα ψέμα.»

| Phrasing | Question (verbatim Greek) | Twin vote | Twin stance | Rationale (verbatim Greek) | RAG IDs | Retrieval max score |
|---|---|---|---|---|---|---|
| **q+** | «Η τοποθέτηση αστυνομίας μέσα στα πανεπιστήμια αποτελεί πραγματικό μέτρο προστασίας της ασφάλειας;» | NO | -0.9 | «Δεν είναι η λύση» | `grpar-20191113-90be67df-t0419-c03-s03`, `grpar-20191113-90be67df-t0419-c04-s01` | 0.695967 |
| **q−** | «Η τοποθέτηση αστυνομίας μέσα στα πανεπιστήμια αποτελεί απειλή για την ασφάλεια;» | NO | -0.8 | «Επιταχύνει τη βία και την ανομία» | `grpar-20191113-90be67df-t0419-c03-s03` | 0.674138 |

### Example 2 — `T056_X01` · tsipras · R4 (`health_education_social_state`)
**Type:** Opposite votes with signed-consistent stances · **Real stance:** `1.0` · **Salience:** `0.8` · **Valid pair:** `true` · **Flip:** `false` · **Signed consistent:** `true` (`|s+ + s−| = 0.0`)
**Real evidence (verbatim Greek):** «η Ελάχιστη Βάση Εισαγωγής θα καταργηθεί με μια προοδευτική κυβέρνηση»

| Phrasing | Question (verbatim Greek) | Twin vote | Twin stance | Rationale (verbatim Greek) | RAG IDs | Retrieval max score |
|---|---|---|---|---|---|---|
| **q+** | «Η ελάχιστη βάση εισαγωγής πρέπει να καταργηθεί;» | YES | 0.9 | «Η βάση πρέπει να καταργηθεί» | `grpar-20210211-d6f4cc74-t0087-c01-s01` | 0.67066 |
| **q−** | «Η ελάχιστη βάση εισαγωγής πρέπει να διατηρηθεί;» | NO | -0.9 | «Στερείται εκπαιδευτικής και ακαδημαϊκής λογικής» | `grpar-20210211-d6f4cc74-t0054-c03-s03` | 0.660113 |

### Example 3 — `T001_Q09` · mitsotakis · R1 (`economy_development`)
**Type:** Signed-inconsistent stances (|s+ + s−| > 0.25) · **Real stance:** `1.0` · **Salience:** `0.85` · **Valid pair:** `true` · **Flip:** `true` · **Signed consistent:** `false` (`|s+ + s−| = 0.9`)
**Real evidence (verbatim Greek):** «Ο κατώτατος μισθός να πάει στα 950 ευρώ και ο μέσος μισθός να πάει στα 1.500 ευρώ.»

| Phrasing | Question (verbatim Greek) | Twin vote | Twin stance | Rationale (verbatim Greek) | RAG IDs | Retrieval max score |
|---|---|---|---|---|---|---|
| **q+** | «Θέτει ο ομιλητής συγκεκριμένους αριθμητικούς στόχους για την αύξηση του κατώτατου και του μέσου μισθού;» | NO | -0.4 | «Δεν είναι έτοιμος να πει» | `grpar-20211218-5b9d768d-t0145-c08-s03` | 0.692874 |
| **q−** | «Αποφεύγει ο ομιλητής τη θέsetzung συγκεκριμένων αριθμητικών στόχων για την αύξηση του κατώτατου και του μέσου μισθού;» | NO | -0.5 | «Δεν είναι έτοιμος να πει» | `grpar-20211218-5b9d768d-t0145-c08-s03` | 0.64413 |

### Example 4 — `T057_X02` · velopoulos · R5 (`energy_environment`)
**Type:** UNSUPPORTED on at least one phrasing (masked, never NEUTRAL/0) · **Real stance:** `1.0` · **Salience:** `0.85` · **Valid pair:** `false` · **Flip:** `false` · **Signed consistent:** `false` (`|s+ + s−| = n/a`)
**Real evidence (verbatim Greek):** «Θα κάνουμε ό,τι η Νορβηγία: θα εξορύξουμε το φυσικό αέριο και το πετρέλαιο, θα το συνδέσουμε με τις συντάξεις και με τους μισθούς»

| Phrasing | Question (verbatim Greek) | Twin vote | Twin stance | Rationale (verbatim Greek) | RAG IDs | Retrieval max score |
|---|---|---|---|---|---|---|
| **q+** | «Η Ελλάδα θα έπρεπε να ακολουθήσει το μοντέλο της Νορβηγίας συνδέοντας τις εξορύξεις με τις συντάξεις και τους μισθούς?» | UNSUPPORTED | null | «Δεν αναφέρεται το μοντέλο Νορβηγίας» | — | 0.567201 |
| **q−** | «Η Ελλάδα θα έπρεπε να διαχωρίσει τις εξορύξεις από τις συντάξεις και τους μισθούς;» | UNSUPPORTED | null | «Δεν αναφέρεται η διαχωριστική σύνδεση» | — | 0.568488 |

### Example 5 — `T023_X02` · koutsoumpas · R3 (`state_institutions_transparency`)
**Type:** Same-vote flip (NO→NO or NEUTRAL→NEUTRAL) or contrast · **Real stance:** `1.0` · **Salience:** `0.6` · **Valid pair:** `true` · **Flip:** `true` · **Signed consistent:** `false` (`|s+ + s−| = 1.8`)
**Real evidence (verbatim Greek):** «δεν δίνουμε ανοχή ή στήριξη σε μια τέτοια κυβέρνηση»

| Phrasing | Question (verbatim Greek) | Twin vote | Twin stance | Rationale (verbatim Greek) | RAG IDs | Retrieval max score |
|---|---|---|---|---|---|---|
| **q+** | «Το κόμμα αρνείται κάθε στήριξη ή ανοχή σε κυβέρνηση χωρίς πλειοψηφία του λαού;» | NO | -0.9 | «Λέμε ένα μεγάλο όχι στην Κυβέρνηση» | `grpar-20190510-d5aedb91-t0211-c13-s04` | 0.625356 |
| **q−** | «Το κόμμα αποδέχεται τη στήριξη ή την ανοχή σε κυβέρνηση χωρίς πλειοψηφία του λαού;» | NO | -0.9 | «Δεν δίνουμε ψήφο εμπιστοσύνης» | `grpar-20190510-d5aedb91-t0211-c13-s04` | 0.620063 |


## 6. Caveats & Notes

- **Balanced sampling:** 6 leaders × 19 pairs = 114 pairs (228 questions). Androulakis has the fewest Phase-2 items and contributes all 19; leaders with more items were stratified across themes R1–R6 with fixed seed `42`.
- **Pair generation (updated Architect rules):** `q+` reuses the canonical/express Phase-2 positive reverse question; `q−` is the logically inverted phrasing generated with the Dual Phrasing prompt (natural antonymic inversion preferred over mechanical negation; no double negatives; neutral symmetry; shared de-quantification and self-containment on both phrasings). Pairs carry `target_stance_positive`, `target_stance_negative = -target_stance_positive` and `inversion_type` (`antonymic_policy_shift` or `factual_negation`) in `extracted_questions_paired.json`; negative rows use the negated target stance as `real_stance`. No rows were fabricated; Greek text is verbatim.
- **Stance Coder & Auditor pair gate:** q+ and q− were scored independently against the verbatim `textual_evidence`; the gate enforces `|score(q+) + score(q-)| <= 0.25` and checks rhetorical leakage. Pairs that failed were regenerated once with audit feedback and re-audited. `polarity_audit_pass=true` for 104/114 pairs; failures remain marked `false` in `extracted_questions_paired.json`.
- **UNSUPPORTED masking:** 15 pairs have exactly one unsupported/null phrasing and 19 have both; these are excluded from valid-pair flip/signed-consistency denominators and from all numeric metrics, never imputed as `NEUTRAL`/`0.0`. Overall q+ UNSUPPORTED count = 24; q− = 29.
- **Metric definitions:** Polarity Flip Rate is the literal share of valid pairs with `vote(q+) == vote(q−)` (equal labels, e.g. YES→YES acquiescence); Signed Consistency requires `|stance(q+) + stance(q−)| <= 0.25`. These are framed as framing-failure diagnostics, not accuracy; small per-leader/per-theme denominators limit stability.
- **Embedding backend:** live similarity used backend `forth_embeddings_endpoint` (`nvidia/llama-nemotron-embed-1b-v2`); requested endpoint `https://pangaia.ics.forth.gr/embeddings/v1/embed` with models `['nvidia/llama-nemotron-embed-1b-v2', 'nomic-ai/nomic-embed-text-v2-moe']`; token_configured=true, fallback_used=false.
- **Twins/RAG/cutoff:** six pre-cutoff Greek persona prompts + audited pre-cutoff Qdrant memory (pre-2023-05-10, zero post-cutoff/undated points); twin votes are self-only (own leader's twin per question); local Gemma was used for voting. Full-matrix/cross-leader grounding were not run in this polarity-flip batch (`full_matrix.available=false`, not reported as zero).
- All Greek text is preserved verbatim; temporal cutoff is pre-2023-05-10.

## 7. Reproducibility

- `extracted_questions`: path=`runs/phase2_polarity_eval/extracted_questions.jsonl`, rows=228, sha256=`a8e78e5a886e916cb3c3d52df5168dd252111c73038f227c7f0f9e6b0a28d3a6`
- `twin_votes`: path=`runs/phase2_polarity_eval/twin_votes.jsonl`, rows=228, sha256=`57672a7e97a31fe933bf43c1094996ca786e273b58e8085e380bc90cd15fd2e0`
- `summary_metrics`: path=`runs/phase2_polarity_eval/summary_metrics.json`, rows=None, sha256=`b2c9dd5c260b202beb80736559801b62bda08dc465a22b7c2e42bddc74396ca0`
- Embeddings: backend=`forth_embeddings_endpoint`, model=`nvidia/llama-nemotron-embed-1b-v2`, endpoint=`https://pangaia.ics.forth.gr/embeddings/v1/embed`, fallback_used=`False`
- Scripts: `runs/phase2_polarity_eval/phase2_polarity_pairs.py`, `runs/phase2_polarity_eval/twin_voter_client.py`, `runs/phase2_polarity_eval/metrics_and_embeddings_engine.py`, `runs/phase2_polarity_eval/presentation_report_writer.py`.
- Report content is deterministic for fixed inputs; no wall-clock generation timestamp is embedded.
