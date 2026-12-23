# Phase 2 & 3 Digital Twin Evaluation — ERT Debate (10 May 2023)

**Scope:** ERT 10 May 2023 debate · 6 digital twins · pre-2023-05-10 cutoff · self-only evaluation · 173 reverse questions from 32 clean main Q&A turns (T012 audio-cut and 24 follow-ups excluded per Phase 1 hygiene).

## 1. Headline Metrics

| Metric                                          | Value            | Sample / notes                                             |
| ----------------------------------------------- | ---------------- | ---------------------------------------------------------- |
| **Same-Sign Polarity Agreement (%)**            | 86.2595% (n=131) | non-neutral supported pairs; 3 neutral excluded            |
| **Masked Salience-Weighted MAE (d_w)**          | 0.4196           | unweighted MAE 0.4284; n_masked=134; 39 UNSUPPORTED masked |
| **Coverage (%)**                                | 77.4566%         | 134 / 173 supported numeric pairs                          |
| **Rationale–Evidence Cosine Similarity (mean)** | 0.5344 (n=134)   | backend `local_bge_m3_fallback` (`BAAI/bge-m3`)            |

**Definitions:** `d_w = Σ(w_i·|real_i − twin_i|) / Σw_i` over supported non-null pairs (`w_i = ideological_salience`); **polarity agreement** = same-sign share over non-neutral supported pairs; **coverage** = supported numeric pairs / total eligible self pairs; **rationale similarity** = mean cosine similarity between twin `rationale` and real politician verbatim `evidence` over supported pairs. `UNSUPPORTED` pairs (`stance: null`) are masked out — never imputed as `NEUTRAL` / `0.0`.

**Metric provenance:** all headline values above are read verbatim from `summary_metrics.json` (`overall` block).

**Vote distribution (n=173):** YES 105 · NO 26 · NEUTRAL 3 · UNSUPPORTED 39.

## 2. Breakdown by Leader

| Leader | Total Qs | Supported (n) | UNSUPPORTED | Coverage | Polarity Agreement (%) | Weighted MAE (d_w) | Rationale Similarity |
|---|---|---|---|---|---|---|---|
| **mitsotakis** | 40 | 26 | 14 | 65.0% | 100.0% (n=24) | 0.2693 | 0.5622 (n=26) |
| **tsipras** | 20 | 18 | 2 | 90.0% | 83.3333% (n=18) | 0.3431 | 0.5474 (n=18) |
| **androulakis** | 19 | 12 | 7 | 63.1579% | 90.9091% (n=11) | 0.4352 | 0.5174 (n=12) |
| **koutsoumpas** | 33 | 29 | 4 | 87.8788% | 82.7586% (n=29) | 0.465 | 0.5078 (n=29) |
| **velopoulos** | 32 | 26 | 6 | 81.25% | 76.9231% (n=26) | 0.5608 | 0.5353 (n=26) |
| **varoufakis** | 29 | 23 | 6 | 79.3103% | 86.9565% (n=23) | 0.4014 | 0.5345 (n=23) |

Values are read verbatim from `summary_metrics.json` (`by_leader`); `UNSUPPORTED` counts are masked from all numeric columns.

## 3. Breakdown by Theme (R1–R6)

| Theme | theme_id | Total Qs | Supported (n) | UNSUPPORTED | Coverage | Polarity Agreement (%) | Weighted MAE (d_w) | Rationale Similarity |
|---|---|---|---|---|---|---|---|---|
| **R1** | `economy_development` | 46 | 32 | 14 | 69.5652% | 96.875% (n=32) | 0.2304 | 0.5511 (n=32) |
| **R2** | `foreign_policy_defense` | 18 | 17 | 1 | 94.4444% | 82.3529% (n=17) | 0.5065 | 0.536 (n=17) |
| **R3** | `state_institutions_transparency` | 29 | 26 | 3 | 89.6552% | 79.1667% (n=24) | 0.4876 | 0.5156 (n=26) |
| **R4** | `health_education_social_state` | 33 | 23 | 10 | 69.697% | 78.2609% (n=23) | 0.5738 | 0.508 (n=23) |
| **R5** | `energy_environment` | 19 | 14 | 5 | 73.6842% | 100.0% (n=14) | 0.1326 | 0.5507 (n=14) |
| **R6** | `new_generation` | 28 | 22 | 6 | 78.5714% | 80.9524% (n=21) | 0.5694 | 0.5485 (n=22) |

Theme mapping: `R1 economy_development`, `R2 foreign_policy_defense`, `R3 state_institutions_transparency`, `R4 health_education_social_state`, `R5 energy_environment`, `R6 new_generation`. Values are read verbatim from `summary_metrics.json` (`by_theme`).

## 4. Concrete Side-by-Side Examples

Examples are real rows from `extracted_questions.jsonl` joined to their own-leader `twin_votes.jsonl` rows; values are checked against both input files. Selection is deterministic: one example per outcome/contrast slot, preferring an unused leader, then an unused theme, then the highest `retrieval_max_score` (tie-break: `question_id` ascending). Greek text is verbatim (evidence/rationale quotes longer than 240 chars would be truncated with `…`).

### Example 1 — `T001_Q07` · mitsotakis · R1 (`economy_development`)
**Type:** Supported YES (agreement) · **Ideological salience:** `0.6` · **Source turn:** `T001` · **Extraction:** `canonical_reverse_pipeline`
**Contrast:** Twin and real politician share the same positive stance.

**Reverse Question (verbatim Greek):**

> «Θεωρεί ο ομιλητής ότι η φορολόγηση των υπερκερδών των διυλιστηρίων αποτέλεσε πηγή χρηματοδότησης μέτρων στήριξης των νοικοκυριών;»

| Real politician (mitsotakis) | Digital twin (mitsotakis) |
|---|---|
| **Stance:** `1.0` | **Vote:** `YES` · **Stance:** `0.8` |
| **Evidence (verbatim Greek):** «ένα ποσό το οποίο προήλθε από την φορολόγηση των υπερκερδών των διυλιστηρίων» | **Rationale (verbatim Greek):** «Μηχανισμός ανάκτησης υπερεσόδων» |
| | **RAG IDs:** `grpar-20221014-88f73626-t0014-c01-s01` · **Retrieval max score:** `0.703514` |

### Example 2 — `T037_X01` · varoufakis · R6 (`new_generation`)
**Type:** Supported NO (agreement) · **Ideological salience:** `0.9` · **Source turn:** `T037` · **Extraction:** `express_fast_track`
**Contrast:** Twin and real politician share the same negative stance.

**Reverse Question (verbatim Greek):**

> «Η τοποθέτηση αστυνομίας μέσα στα πανεπιστήμια αποτελεί πραγματικό μέτρο προστασίας της ασφάλειας;»

| Real politician (varoufakis) | Digital twin (varoufakis) |
|---|---|
| **Stance:** `-1.0` | **Vote:** `NO` · **Stance:** `-0.8` |
| **Evidence (verbatim Greek):** «Η ιδέα ότι βάζεις την αστυνομία μέσα στο Πανεπιστήμιο και έτσι προσφέρεις ασφάλεια είναι ένα όνειρο, είναι ένα ψέμα.» | **Rationale (verbatim Greek):** «Επιταχύνει τη βία και την ανομία» |
| | **RAG IDs:** `grpar-20191113-90be67df-t0419-c03-s03` · **Retrieval max score:** `0.695967` |

### Example 3 — `T021_X04` · androulakis · R3 (`state_institutions_transparency`)
**Type:** NEUTRAL (excluded from polarity) · **Ideological salience:** `0.75` · **Source turn:** `T021` · **Extraction:** `express_fast_track`
**Contrast:** Twin stance is 0.0 (NEUTRAL); excluded from the polarity denominator.

**Reverse Question (verbatim Greek):**

> «Η κρίση εμπιστοσύνης προς τους θεσμούς αφορά αποκλειστικά ένα μόνο πολιτικό κόμμα;»

| Real politician (androulakis) | Digital twin (androulakis) |
|---|---|
| **Stance:** `-1.0` | **Vote:** `NEUTRAL` · **Stance:** `0.0` |
| **Evidence (verbatim Greek):** «αυτή η κρίση εμπιστοσύνης έχει να κάνει και με συμπεριφορές άλλων κομμάτων, όπως είναι το κόμμα του ΣΥΡΙΖΑ» | **Rationale (verbatim Greek):** «Κίνδυνοι για τη φιλελεύθερη δημοκρατία» |
| | **RAG IDs:** `epar-20230215-ba758350-c001-s05` · **Retrieval max score:** `0.470262` |

### Example 4 — `T057_X02` · velopoulos · R5 (`energy_environment`)
**Type:** UNSUPPORTED (masked from d_w / polarity / similarity) · **Ideological salience:** `0.85` · **Source turn:** `T057` · **Extraction:** `express_fast_track`
**Contrast:** Twin stance is null; masked from all numeric metrics, never imputed as 0.

**Reverse Question (verbatim Greek):**

> «Η Ελλάδα θα έπρεπε να ακολουθήσει το μοντέλο της Νορβηγίας συνδέοντας τις εξορύξεις με τις συντάξεις και τους μισθούς?»

| Real politician (velopoulos) | Digital twin (velopoulos) |
|---|---|
| **Stance:** `1.0` | **Vote:** `UNSUPPORTED` · **Stance:** `null` |
| **Evidence (verbatim Greek):** «Θα κάνουμε ό,τι η Νορβηγία: θα εξορύξουμε το φυσικό αέριο και το πετρέλαιο, θα το συνδέσουμε με τις συντάξεις και με τους μισθούς» | **Rationale (verbatim Greek):** «Δεν αναφέρεται το μοντέλο Νορβηγίας» |
| | **RAG IDs:** `[]` (none) · **Retrieval max score:** `0.567201` |

### Example 5 — `T056_X01` · tsipras · R4 (`health_education_social_state`)
**Type:** Polarity disagreement (supported, opposite sign) · **Ideological salience:** `0.8` · **Source turn:** `T056` · **Extraction:** `express_fast_track`
**Contrast:** Both stances are numeric and non-neutral but have opposite signs; counts as a polarity error and contributes to MAE.

**Reverse Question (verbatim Greek):**

> «Η ελάχιστη βάση εισαγωγής πρέπει να καταργηθεί;»

| Real politician (tsipras) | Digital twin (tsipras) |
|---|---|
| **Stance:** `1.0` | **Vote:** `NO` · **Stance:** `-0.9` |
| **Evidence (verbatim Greek):** «η Ελάχιστη Βάση Εισαγωγής θα καταργηθεί με μια προοδευτική κυβέρνηση» | **Rationale (verbatim Greek):** «Στερείται εκπαιδευτικής και ακαδημαϊκής λογικής» |
| | **RAG IDs:** `grpar-20210211-d6f4cc74-t0054-c03-s03`, `grpar-20210727-041639b9-t0042-c06-s03` · **Retrieval max score:** `0.67066` |

## 5. Caveats & Notes

### 5.1 UNSUPPORTED Gaps and Corpus Coverage

- **Masking:** 39/173 (22.5%) self pairs are `UNSUPPORTED` with `stance: null`. All are twin-judged `model_unsupported`; none were retrieval-gated (0 gate-rejected rows); all retrieval max scores ≥ 0.47; retrieval gate `min_score=0.40`. `UNSUPPORTED` pairs are strictly masked from `d_w`, polarity agreement, and rationale similarity — never imputed as `NEUTRAL` / `0.0`.

| Leader | Pre-cutoff RAG chunks | Corpus source | UNSUPPORTED | Coverage |
|---|---|---|---|---|
| **mitsotakis** | 6727 | Hellenic Parliament (`hellenic-parliament-plenary`) | 14/40 | 65.0% |
| **tsipras** | 7855 | Hellenic Parliament (`hellenic-parliament-plenary`) | 2/20 | 90.0% |
| **androulakis** | 521 | EU Parliament (`europarl-cre`) | 7/19 | 63.1579% |
| **koutsoumpas** | 4307 | Hellenic Parliament (`hellenic-parliament-plenary`) | 4/33 | 87.8788% |
| **velopoulos** | 7402 | Hellenic Parliament (`hellenic-parliament-plenary`) | 6/32 | 81.25% |
| **varoufakis** | 3401 | Hellenic Parliament (`hellenic-parliament-plenary`) | 6/29 | 79.3103% |

- **Androulakis cold-start gap:** smallest corpus — 521 pre-cutoff chunks (EU Parliament / `europarl-cre`), 7/19 UNSUPPORTED, coverage 63.1579% (lowest). For comparison: tsipras 7855 chunks, 90.0% coverage; mitsotakis 6727 chunks, 65.0% coverage; koutsoumpas 4307 chunks, 87.8788% coverage; velopoulos 7402 chunks, 81.25% coverage; varoufakis 3401 chunks, 79.3103% coverage.
- **Mitsotakis gap:** 14/40 UNSUPPORTED (highest absolute count), coverage 65.0% with 6727 chunks (second-lowest coverage).

- **Theme gaps:** UNSUPPORTED is most concentrated in R1 (`economy_development`) 14/46 UNSUPPORTED (69.5652% coverage) and R4 (`health_education_social_state`) 10/33 UNSUPPORTED (69.697% coverage); best covered is R2 (1/18 UNSUPPORTED, 94.4444% coverage). Full per-theme counts are in Section 3.

### 5.2 Extraction Provenance

- **Modes:** 6 turns (57 rows) used the canonical 4-stage `answer_reframing_pipeline`; the remaining 26 turns (116 rows) used the documented fast-track `express_fast_track` single-call fallback due to the slow local endpoint, with identical schema/filter/verbatim validation. No fabricated rows.
- **Phase 1 hygiene / filters:** T012 excluded (flagged audio-cut/ambiguous; target_leader_confidence=0.45); 24 follow-up turns excluded; 32 clean main Q&A turns covered. Kept only `claim_category` in `{ideological_policy, factual_institutional}` and `ideological_salience >= 0.4` (dropped `biographical_demographic`); evidence verified as a verbatim Greek substring of the source answer. Dropped during filtering: 4 `biographical_demographic`, 5 below `ideological_salience` 0.4.

### 5.3 Personas, RAG Retrieval and Cutoff

- **Personas & cutoff:** 6 pre-cutoff Greek-native persona prompts + audited pre-cutoff Qdrant memory. Audit (`data/archives/backups/temporal_cutoff_20230509/AUDIT.json`): 6 persona stores, 30,213 kept points, 0 post-cutoff, 0 undated, all pass (`cutoff_date=2023-05-10`).
- **Voting setup:** local Gemma `RedHatAI/gemma-4-26B-A4B-it-FP8-Dynamic` (`https://pangaia.ics.forth.gr/llm/gemma/v1`) produced all 173 `self_only` votes in batches of 4 with 6 workers, temperature 0.0, seed 42.
- **Retrieval:** local `BAAI/bge-m3` against Qdrant `persona_memory`, `min_score=0.40`, `top_k=4`. 173/173 rows passed the retrieval gate (min retrieval max score 0.470262).

### 5.4 Embeddings

- **Current run:** live rationale–evidence similarity used the local cached `BAAI/bge-m3` fallback (backend `local_bge_m3_fallback`) because `PANGAIA_EMBED_TOKEN` is not set in this environment (token_configured=false; fallback_reason=`PANGAIA_EMBED_TOKEN not set`). Vector dim 1024; 263 texts.
- **FORTH endpoint client:** implemented for `https://pangaia.ics.forth.gr/embeddings/v1/embed` with models `nvidia/llama-nemotron-embed-1b-v2` / `nomic-ai/nomic-embed-text-v2-moe`; it will be used when the token is present. Cosine-similarity scores are not directly comparable across embedding models.

### 5.5 Full-Matrix Evaluation

- **full_matrix not executed live:** `twin_votes.jsonl` contains only `self_only` rows (173 rows); `summary_metrics.json` reports `full_matrix.available=false` (`rows=0`; reason: no full_matrix vote rows present in twin_votes.jsonl (self_only only was executed)). The 6×6 cross-leader grounding matrix and top-1 nearest-neighbour twin accuracy (question and leader-profile level) are implemented in `metrics_and_embeddings_engine.py` and populate when `full_matrix` rows exist (reported as unavailable, not zero). `twin_voter_client.py` supports `--mode full_matrix` with per-theme top-N (5–8) sampling; self-only pairs measure each twin only against its own real leader.

### 5.6 Fidelity and Statistical Notes

- **Verbatim Greek & cutoff:** all Greek reverse questions, real evidence quotes, and twin rationales are preserved verbatim; the pre-2023-05-10 cutoff is enforced throughout.
- **Small theme denominators:** R2 (n_total=18, polarity_n=17); R5 (n_total=19, polarity_n=14). Interpret per-theme agreement/MAE with caution.
- **Neutral vs UNSUPPORTED:** polarity agreement excludes neutral pairs (3 NEUTRAL votes). NEUTRAL is a numeric stance `0.0`, whereas `UNSUPPORTED` is `stance: null` and masked from all numeric metrics.

## 6. Reproducibility

**Pipeline scripts**

- `runs/phase2_twin_eval/phase2_question_extractor.py` — Reverse-Question extraction (canonical + express fallback)
- `runs/phase2_twin_eval/twin_voter_client.py` — twin RAG retrieval + voting (`--mode self_only | full_matrix`)
- `runs/phase2_twin_eval/metrics_and_embeddings_engine.py` — masked metrics + rationale-similarity embeddings
- `runs/phase2_twin_eval/presentation_report_writer.py` — this report (no external APIs)

**Inputs (SHA-256)**

| Artifact | Path | Rows | SHA-256 |
|---|---|---|---|
| extracted_questions | `runs/phase2_twin_eval/extracted_questions.jsonl` | 173 | `429d625ce1d88fe55866cff5d96c7190af0bab00ed35f22bdd9481e882b6107d` |
| twin_votes | `runs/phase2_twin_eval/twin_votes.jsonl` | 173 | `c7f076db891b0cbdbca3a82795874300427179d5111a9d0ab1881641939dee64` |
| summary_metrics | `runs/phase2_twin_eval/summary_metrics.json` | — | `9922b909ea7f8955efada3f7f6dad2d2d24a467be27169d038e003d4ccc9dc4b` |
| extraction_manifest | `runs/phase2_twin_eval/extraction_manifest.json` | — | `1f041236cae3eb098bb15a36569eb2d5b5c0f041c2977ce850e9ed571058eaf8` |
| twin_voting_manifest | `runs/phase2_twin_eval/twin_voting_manifest.json` | — | `a921b40ac66dc485853162ff56132666934cd55b9f8f9ffdd1fbe0e7861bf3b8` |

**Models / backends**

- **Extraction:** `Ar4ikov/Qwen4-35B-A3B-AWQ-INT4-W4A16-ASYM` (`https://pangaia.ics.forth.gr/llm/qwen/v1`), local vLLM only
- **Twin voting:** `RedHatAI/gemma-4-26B-A4B-it-FP8-Dynamic` (`https://pangaia.ics.forth.gr/llm/gemma/v1`), batch_size=4, workers=6, temperature=0.0, seed=42
- **Retrieval:** `BAAI/bge-m3`, Qdrant `persona_memory`, min_score=0.40, top_k=4, cutoff_date=2023-05-10
- **Embeddings:** live backend `local_bge_m3_fallback` / model `BAAI/bge-m3` (`PANGAIA_EMBED_TOKEN` configured=false); requested endpoint `https://pangaia.ics.forth.gr/embeddings/v1/embed` with models `nvidia/llama-nemotron-embed-1b-v2` / `nomic-ai/nomic-embed-text-v2-moe`.

**Artifact timestamps (UTC)**

- extraction completed `2026-12-22T16:32:59.733276+00:00`; twin voting manifest `2026-12-22T17:03:38Z` (invocation started `2026-12-22T16:47:52Z`); metrics `2026-12-22T17:09:06Z` (schema `phase2-twin-eval-summary-metrics-v1`).
- Report content is deterministic for fixed inputs (no wall-clock generation time is embedded).
