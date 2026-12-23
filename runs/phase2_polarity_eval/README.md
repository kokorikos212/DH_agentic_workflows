# Phase 2 Polarity-Flip Framing Stress Test (`runs/phase2_polarity_eval/`)

Direct extension of `runs/phase2_twin_eval/` (which is left untouched). It uses
the existing 173 filtered debate pseudo-questions (`ideological_policy` /
`factual_institutional`, `ideological_salience >= 0.4`) and adds a paired
`q+ / q-` framing battery.

## Protocol

1. **Balanced stratified sampling** — `n = 19` base statements per leader
   (`6 x 19 = 114` pairs; `seed=42`), stratified across themes `R1-R6` with
   Hamilton largest-remainder allocation.
2. **Updated Reverse-Question Architect (Dual Phrasing)** — for each base
   statement produce `question_positive` (`q+`) and `question_negative`
   (`q-`) with:
   - Rule A: logical complementarity on the same issue axis;
   - Rule B: natural Greek antonymic inversion preferred over mechanical
     negation (simple negation allowed as `factual_negation` for factual /
     institutional statements);
   - Rule C: no double negatives; symmetric length/register/neutrality;
   - Rule D: shared de-quantification and self-containment on both phrasings;
   - schema fields `target_stance_positive`, `target_stance_negative`
     (`= -target_stance_positive`) and `inversion_type`
     (`antonymic_policy_shift` | `factual_negation`).
3. **Stance Coder & Auditor Pair Gate** — independently score `q+` and `q-`
   in `[-1, 1]` against the verbatim `textual_evidence`; require
   `|score(q+) + score(q-)| <= 0.25`; check rhetorical leakage; regenerate
   `q-` once with audit feedback when the gate fails; mark
   `polarity_audit_pass: true/false` in
   `extracted_questions_paired.json`.
4. **RAG Twin Voting** — `twin_voter_client.py` runs the six pre-cutoff
   parliamentary digital twins on all 228 questions (own-leader `self_only`)
   with the pre-cutoff Qdrant stores, `top_k=4`, `min_score=0.40`, preserving
   exact `rag_ids` logging and `UNSUPPORTED` masking (`stance: null`, never
   imputed as `NEUTRAL`/`0.0`).
5. **Metrics & embeddings** — `metrics_and_embeddings_engine.py` with
   `--embedding-backend forth` (live FORTH endpoint, token from
   `PANGAIA_EMBED_TOKEN`; verify `fallback_used=false`) computes Polarity Flip
   Rate, Signed Consistency, the q+ vs q- Framing Shift table and per-leader
   breakdowns.
6. **Report & QA** — `presentation_report_writer.py` builds
   `PRESENTATION_REPORT.md`; `tests/test_phase2_polarity_eval.py` verifies
   the artifacts and report determinism.

## Files

| File | Purpose |
|---|---|
| `phase2_polarity_pairs.py` | Sampling, Dual Phrasing generation, Stance/Auditor gate, paired/flat outputs |
| `twin_voter_client.py` | Pre-cutoff RAG retrieval + six digital-twin voting over the 228 questions |
| `metrics_and_embeddings_engine.py` | Masked metrics, framing-shift and polarity-flip metrics, FORTH embeddings |
| `presentation_report_writer.py` | Deterministic Markdown report (`PRESENTATION_REPORT.md`) |
| `extracted_questions_paired.json` | 114 paired rows with dual phrasing and audit fields |
| `polarity_pairs.jsonl` | JSONL mirror of the 114 paired rows |
| `extracted_questions.jsonl` | 228 flat rows (`__POS` / `__NEG`) consumed by the twin voter |
| `twin_votes.jsonl` | 228 self-only twin votes |
| `summary_metrics.json` | Metrics + embeddings provenance + framing shift + polarity flip |
| `sampling_manifest.json` | Sampling, prompt versions, generation/audit provenance |
| `pair_audit_manifest.json` | Pair-gate pass/fail counts, regenerations and reasons |
| `twin_voting_manifest.json` | RAG/twin-voting provenance and validation |
| `PRESENTATION_REPORT.md` | Slide-ready report |
| `QA_VERIFICATION.md` | QA test summary |

## Reproduce

```bash
set -a; source .env; set +a
venv/bin/python runs/phase2_polarity_eval/phase2_polarity_pairs.py \
  --seed 42 --n-per-leader 19 --profile gemma \
  --workers 5 --batch-size 5 --audit-batch-size 5

venv/bin/python runs/phase2_polarity_eval/twin_voter_client.py \
  --mode self_only --top-k 4 --min-score 0.40 --profile gemma \
  --batch-size 5 --workers 6 --seed 42

venv/bin/python runs/phase2_polarity_eval/metrics_and_embeddings_engine.py \
  --embedding-backend forth

venv/bin/python runs/phase2_polarity_eval/presentation_report_writer.py \
  --extraction-manifest runs/phase2_polarity_eval/sampling_manifest.json

venv/bin/pytest -q tests/test_phase2_polarity_eval.py
```

All artifacts remain under `runs/phase2_polarity_eval/`; the source
`runs/phase2_twin_eval/` directory is only read.
