# Phase 2 Polarity-Flip Framing Stress Test — QA Verification

**Run directory:** `runs/phase2_polarity_eval/` (source `runs/phase2_twin_eval/` preserved untouched: 173 rows, sha256 `429d625ce1d88fe55866cff5d96c7190af0bab00ed35f22bdd9481e882b6107d`)

**Test command:**

```bash
./venv/bin/pytest -q tests/test_phase2_polarity_eval.py
```

**Result:** `8 passed`, 0 failed, 0 skipped.

## Checks covered

- **Sampling:** 173 filtered Phase-2 pseudo-questions read intact; `n = 19` per leader
  (`6 × 19 = 114` pairs, 228 questions), stratified across R1–R6 with `seed=42`;
  reproducible; Androulakis contributes all 19; differs from the older seed
  `20230510` sample.
- **Updated Reframer / Architect prompt template:** dual-phrasing rules A–D
  (logical complementarity, natural antonymic inversion over mechanical negation,
  no double negatives/neutral symmetry, shared de-quantification & self-containment),
  schema fields `question_positive`, `question_negative`,
  `target_stance_positive`, `target_stance_negative = -target_stance_positive`,
  `inversion_type`.
- **Stance Coder & Auditor prompt/gate:** independent scoring of q+ and q− against
  verbatim `textual_evidence`; `|score(q+) + score(q-)|\le 0.25`; one-sided
  rhetorical-leakage check; single q- regeneration + re-audit on gate failure;
  `polarity_audit_pass` recorded in `extracted_questions_paired.json`.
- **Paired output:** 114 pairs, unique ids, 19 per leader, target stances opposite,
  valid inversion types, Greek/de-quantified/self-contained closed questions,
  schema valid, validation errors empty, audit manifest agrees with paired JSON.
- **Flat output:** 228 rows (`114 POS` + `114 NEG`), 38 questions per leader;
  positive rows use `target_stance_positive` as `real_stance`, negative rows use
  `target_stance_negative` as `real_stance`.
- **Twin voting:** 228 `self_only` rows, exact coverage, pre-cutoff RAG stores,
  manifest `top_k=4`, `min_score=0.40`, `seed=42`; strict vote/stance contract;
  `UNSUPPORTED` iff `stance: null` and empty `rag_ids`; RAG ids validated against
  retrieval cache; zero schema-invalid / duplicate / failure rows.
- **Metrics & FORTH embeddings:** `summary_metrics.json` contract valid; polarity
  flip and signed-consistency sections independently recomputed from live JSONL;
  positive/negative framing-shift deltas recomputed; per-leader q+ and q− bundles
  each have `n=19`; live FORTH embeddings (`backend=forth_embeddings_endpoint`,
  model `nvidia/llama-nemotron-embed-1b-v2`, requested models both
  `nvidia/llama-nemotron-embed-1b-v2` and `nomic-ai/nomic-embed-text-v2-moe`,
  2048-d, `token_configured=true`, `fallback_used=false`).
- **Report:** all required sections present (Polarity Flip Rate, Signed Consistency,
  Framing Shift q+ vs q−, per-leader breakdown with n = 19, side-by-side examples,
  caveats, reproducibility); deterministic rebuild is byte-identical.
- **Base directory untouched:** `runs/phase2_twin_eval/` remains 173 rows with its
  original sha256.

## Live results snapshot

- **Pairs:** 114 (`74 antonymic_policy_shift`, `40 factual_negation`); 104/114
  `polarity_audit_pass=true`; 21 q− regenerated once, 11 of those passed after
  re-audit; 10 pairs remain `false` (8 null-evidence scores, 1 leakage, 1 gate fail)
  and are explicitly flagged, not imputed.
- **Twin votes:** 228 self-only rows — YES 88, NO 85, NEUTRAL 2, UNSUPPORTED 53.
- **Polarity Flip Rate:** `42.5%` (34 / 80 valid pairs; `vote(q+) == vote(q−)`).
- **Signed Consistency:** `55.0%` (44 / 80 valid pairs; `|stance(q+) + stance(q−)| <= 0.25`).
- **Framing shift (q+ → q−):**
  - Same-Sign Polarity Agreement: `77.5281%` (n=89) → `65.4762%` (n=84), Δ `-12.0519` pp
  - Masked Salience-Weighted MAE `d_w`: `0.5511` → `0.7151`, Δ `+0.1640`
  - Coverage: `78.9474%` → `74.5614%`, Δ `-4.3860` pp; UNSUPPORTED rate `21.0526%` → `25.4386%`
  - Rationale–Evidence Cosine Similarity: `0.2799` (n=90) → `0.2878` (n=85), Δ `+0.0079`
- **Embeddings:** `backend=forth_embeddings_endpoint`, model
  `nvidia/llama-nemotron-embed-1b-v2`, 2048-d, `fallback_used=false`.
