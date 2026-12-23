# QA Verification — Phase 2 & 3 Digital Twin Evaluation Pipeline

**Subagent 5 — `qa_test_suite`**  
Test file: `tests/test_phase2_twin_eval.py`  
Command: `./venv/bin/python -m pytest tests/test_phase2_twin_eval.py -q`  
**Result: 32 passed, 0 failed, 0 skipped** (0.38s; offline, no LLM/embedding/Qdrant/network calls; no Subagent 1–4 scripts or artifacts modified).

## Checks Covered

1. **Phase-1 hygiene (`T012` + thresholds + follow-ups)**
   - Synthetic tests call the real `phase2_question_extractor.filter_clean_main_turns`:
     `T012` excluded even when turn confidence is 0.90/0.95 (explicit audio-cut rule;
     both low target confidence 0.45 and all-thresholds-healthy T012 variants);
     empty/whitespace `answer_text` excluded; turn `confidence < 0.7` excluded
     (0.70 boundary retained); `target_leader_confidence < 0.7` and missing value
     excluded; low-confidence flags excluded; `is_followup=true` excluded and
     reported separately; valid clean main retained. Follow-up context heuristic
     (`assess_followup_context` / `build_pipeline_answer`) tested.
   - Live artifact verified against Phase 1: 57 turns = 33 main + 24 follow-ups;
     32 clean main turns; only excluded main turn is `T012`; no `T012` or
     follow-up turn ids in `extracted_questions.jsonl`; all 32 clean main turn
     ids covered (≥1 question each).

2. **Reverse-Question row filters**
   - Synthetic `convert_result_rows` and `convert_express_rows` tests:
     `biographical_demographic` dropped, `other` category dropped,
     `ideological_salience < 0.4` dropped, null salience dropped, invalid
     evidence (not a verbatim substring) dropped; `ideological_policy` and
     `factual_institutional` with salience ≥ 0.4 kept (0.4 boundary kept).
   - Live `extracted_questions.jsonl` contains only the two allowed categories
     (153 `ideological_policy`, 20 `factual_institutional`), all salience in
     [0.4, 1.0], manifest records dropped `biographical_demographic` (4) and
     below-0.4 salience (5).

3. **Masked metrics (`UNSUPPORTED` never imputed)**
   - Synthetic tests for `masked_salience_weighted_mae` / `classify_pair`:
     UNSUPPORTED and null-stance pairs skipped; exact weighted MAE
     `Σ(w_i·|real−twin|)/Σw_i` and unweighted MAE verified; numeric-stance
     UNSUPPORTED row does not change `d_w`; all-UNSUPPORTED/null/empty inputs
     return `None` (not 0.0, not NaN); `n_masked + n_unsupported +
     n_null_excluded == n_total`.
   - `same_sign_polarity_agreement`: UNSUPPORTED/null pairs masked, neutral
     pairs (`real==0`, `twin==0`, `vote=="NEUTRAL"`) excluded from denominator,
     same-sign percentage verified; zero denominator returns `None`/`null`
     (`polarity_n=0`, no divide-by-zero/NaN).
   - Cosine similarity edge cases (identical/orthogonal/zero norm/shape
     mismatch/NaN) and rationale similarity batching via mocked providers (no
     model or network); `compute_metrics` with mock embeddings and with
     embeddings disabled (`--no-embeddings` equivalent) verified.
   - Live `summary_metrics.json`: headline values match
     **weighted MAE (d_w) 0.4196**, **polarity agreement 86.2595% (n=131)**,
     **coverage 77.4566% (134/173)**, **rationale similarity 0.5344 (n=134)**;
     `n_masked + n_unsupported + n_null_excluded == n_total` for overall and
     every leader/theme; leader and theme sums equal overall; `polarity_n +
     n_neutral_excluded == n_masked` for every group; strict JSON (no
     NaN/Infinity); independent recomputation from live JSONL matches all
     non-similarity fields exactly.

4. **Strict JSON schema validation (live artifacts)**
   - `extracted_questions.jsonl`: valid JSONL, 173 unique rows; required fields
     and types; `source_leader` in the 6 leaders; `theme` in R1–R6; non-empty
     Greek `reverse_question` (de-quantified, no digits); `real_stance` float
     or null in [-1,1]; `ideological_salience` float in [0.4, 1.0];
     `claim_category` allowed; non-empty Greek `evidence` verified as a
     verbatim substring of the whitespace-normalized Phase-1 source answer
     (173/173); all 6 leaders and R1–R6 present. Export validators
     `metrics_and_embeddings_engine.validate_extracted_questions` and
     `assert_valid_extracted_questions` pass with 0 errors.
   - `twin_votes.jsonl`: valid JSONL, 173 `self_only` rows whose question ids
     exactly match extracted question ids; no duplicates; required fields and
     types; vote enum; `stance is None` **iff** `vote == "UNSUPPORTED"`;
     signed consistency (YES > 0, NO < 0, NEUTRAL == 0.0, UNSUPPORTED null);
     non-empty Greek rationale; `rag_ids` list[str] unique; retrieval score
     float in [0,1]. Vote distribution verified: **YES 105, NO 26, NEUTRAL 3,
     UNSUPPORTED 39**; all 39 UNSUPPORTED rows have `stance: null` and empty
     `rag_ids`; no supported row has null stance. Export validators
     `validate_twin_votes` / `assert_valid_twin_votes` and
     `twin_voter_client.validate_row_schema` pass; `validate_final_rows`
     against `retrieval_cache.json` passes (schema 0 invalid, rag_ids subset
     of retrieved chunks, Greek query preserved, self-only coverage complete
     173/173).
   - Negative validator tests confirm contract violations are rejected.

5. **Report generation smoke test with mocked inputs**
   - Synthetic 6-leader / 6-theme dataset with all five example slots
     (supported YES, supported NO, NEUTRAL, UNSUPPORTED, polarity
     disagreement) written to `tmp_path`; `presentation_report_writer` rendered
     Headline metrics, leader/theme tables with every row, deterministic
     side-by-side examples with verbatim Greek questions/evidence/rationales
     and RAG IDs, caveats (UNSUPPORTED masking, Androulakis smaller corpus,
     full_matrix not executed), and reproducibility section. Inputs not
     mutated; pure `render_report` deterministic; `build_report`/`generate_report`
     reproduce the file. Validation rejects bad inputs (UNSUPPORTED with numeric
     stance, leader mismatch, duplicate ids, missing metrics sections).

6. **Additional checks**
   - Conditional `full_matrix` metrics verified synthetically: 6×6
     cross-leader grounding matrix values (supported % and counts, 0.0 for
     UNSUPPORTED cells, `None` for empty source rows), question-level top-1
     nearest-neighbour accuracy, leader-profile top-1 nearest-neighbour
     accuracy, pairwise MAE; `available=false` when no full_matrix rows.
   - `twin_voter_client` CLI defaults (`--mode self_only`), `--mode
     full_matrix` + `--per-theme 5–8` validation, deterministic top-N
     per-theme salience sampling, and self/full task construction tested.
   - All four scripts exist and compile with `py_compile`.
   - Live `PRESENTATION_REPORT.md` exists (17,063 bytes), headline values,
     leader/theme rows match `summary_metrics.json`; 5 examples exist in both
     live JSONL files with verbatim Greek; report rebuilds byte-identically
     from live inputs.
   - Manifests consistent: extraction counts (173 kept, 32 clean turns, 6
     canonical / 26 express turns, 57 canonical / 116 express rows), output
     SHA-256 and script SHA-256 match; voting manifest (173 self_only rows,
     39 model_unsupported, validation passed, full_matrix not_executed) and
     input/output SHA-256 match. Live artifact hashes unchanged by QA.

## Artifact Validation Summary

| Artifact | Result |
|---|---|
| `extracted_questions.jsonl` | 173 rows, 32 clean main turns, 6 leaders, R1–R6; schema valid; evidence verbatim 173/173; no T012/follow-ups |
| `twin_votes.jsonl` | 173 `self_only` rows; YES 105 / NO 26 / NEUTRAL 3 / UNSUPPORTED 39 (all null stance); schema + retrieval-cache validation valid |
| `summary_metrics.json` | Strict JSON; headline 0.4196 / 86.2595% / 77.4566% / 0.5344; masks/partitions consistent; recomputation matches |
| `PRESENTATION_REPORT.md` | All sections/rows/examples/caveats present; matches metrics; byte-identical rebuild |
| `extraction_manifest.json`, `twin_voting_manifest.json` | Counts, hashes, filters, validation consistent with live artifacts |

## Remaining Flags / Caveats

- **Express fallback:** 26 of 32 clean turns (116 of 173 rows) used
  `express_fast_track` single-call Qwen4 fallback instead of the canonical
  4-stage `answer_reframing_pipeline` (6 turns / 57 rows canonical); rows are
  tagged `extraction_mode` and documented in `extraction_manifest.json`.
- **Canonical stages skipped:** `reconstructor` and `big_picture_auditor` are
  intentionally skipped in the canonical path (documented in manifest);
  deterministic validation salvage was used on the 6 canonical turns.
- **Embeddings fallback:** live summary records
  `backend=local_bge_m3_fallback` (`BAAI/bge-m3`, 263 cached texts, dim 1024)
  because `PANGAIA_EMBED_TOKEN` is unset; the FORTH endpoint client is
  implemented and unit-verified only with mocked providers (no live FORTH call
  was made). Similarity scores are not comparable across embedding models.
- **`full_matrix` not executed live:** `twin_votes.jsonl` contains only
  `self_only` rows, so `summary_metrics.json` reports
  `full_matrix.available=false` (`rows=0`, reason recorded); the 6×6 grounding
  matrix and top-1 nearest-neighbour metrics are implemented and verified with
  synthetic full-matrix rows (expected full-matrix size for `--per-theme 6` is
  216 rows, pending if requested).
- **UNSUPPORTED coverage:** 39/173 self pairs (22.5%) are `UNSUPPORTED`,
  concentrated in mitsotakis (14/40) and R1 (14/46); androulakis has the
  smallest corpus (521 chunks) with 7/19 UNSUPPORTED. All are masked from
  `d_w`, polarity and similarity, never imputed as NEUTRAL/0.0.
- **Small theme denominators:** R2 (n_total=18, polarity_n=17) and R5
  (n_total=19, polarity_n=14); interpret per-theme agreement/MAE with caution.
- **Follow-up context:** heuristic threshold 600 chars; 0 turns used follow-up
  context (all clean main answers substantive).
- **Test isolation:** all tests are offline/pure or read local artifacts; the
  only writes are `tmp_path` files (pytest temp) and a compiled temp `.pyc`.
