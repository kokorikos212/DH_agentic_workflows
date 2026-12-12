# Baseline experiment — May 2023 leaders' debate (Greek-native)

This project is the comparison anchor for the research experiments that follow.
It runs on the **Cutoff Studio (port 7862)**, whose project root is:

```text
data/temporal_cutoff_20230509/
```

The six leaders are canonical cutoff agents in that root:

| Leader | Agent id | Pre-cutoff records |
|---|---|---:|
| Κυριάκος Μητσοτάκης | `kyriakos_mitsotakis_agent` | 6,727 |
| Αλέξης Τσίπρας | `alexis_tsipras_agent` | 7,855 |
| Νίκος Ανδρουλάκης | `nikos_androulakis_agent` | 521 |
| Δημήτρης Κουτσούμπας | `dimitrios_koutsoumpas_agent` | 4,307 |
| Κυριάκος Βελόπουλος | `kyriakos_velopoulos_agent` | 7,402 |
| Γιάνης Βαρουφάκης | `gianis_varoufakis_agent` | 3,401 |

All 30,213 points are strictly before 2023-05-10 (`AUDIT.json`).

## Direction change: Greek dialogue directly

The first baseline pass used English-only prompts over Greek retrieved
records (cross-lingual "Greek-in, English-out"). That is replaced: the six
active prompts are now **Greek translations of the locked pre-cutoff English
prompts**, with a Greek-only output rule. The English originals are preserved:

```text
Verse/personas/prompts_en/     # locked English prompts (hashes unchanged)
Verse/personas/prompts_el/     # Greek-native active prompts
Verse/personas/GREEK_BASELINE_MANIFEST.json
```

The canonical `agent.md` bodies in the cutoff root were rewritten from
`prompts_el/`; the pre-change files are backed up at:

```text
data/temporal_cutoff_20230509/backups/agent_md_english_20261208/
```

`EXPERIMENT_MANIFEST.json` now records the active Greek hash (`prompt_sha256`)
and the English predecessor (`prompt_sha256_en`).

## Greek-native runtime

This root sets `TALOS_PROMPT_LANGUAGE=el` in
`data/temporal_cutoff_20230509/.env`. The runtime therefore uses Greek RAG
headers and status lines, omits ASCII `[grpar-…]`/`[epar-…]` ids from prompt
text (they remain in telemetry), builds Greek statement/consideration and
deliberation prompts, and applies the Qwen Greek repetition penalty (1.06)
with a one-shot `seed + 1` retry if a public text bleeds foreign Latin words.
The design and limits are documented in `docs/GREEK_NATIVE_RUNTIME.md`.

The persona `persona_anchor` metadata is Greek too; earlier anchors are
backed up under `data/temporal_cutoff_20230509/backups/agent_md_anchors_*`.

## Query distillation and mechanism scoring

`TALOS_RAG_QUERY_DISTILL=true` (default) reduces a metaphor-heavy question to
its policy mechanisms before the bge-m3 search; the raw question and the
distilled `retrieval_query` both stay in the RAG trace. The generated text is
sanitized of any stored-record id, and a negative rule forbids ids, sitting
dates and `[...]` brackets in spoken turns. `scripts/validate_persona_fidelity.py
--language el` now also reports **Mech_F1** when a held-out record carries
`expected_policy_anchors`. The R1_Q2 Tsipras/Sroiter before/after comparison is
in `reports/GREEK_TURN_BENCHMARK.md`.

## Screen 4 assets (`Verse/02.research_vault/`)

```text
Workflows/personas/<agent>.md        six binding notes (visible on Screen 4)
EXPERIMENTS/Schemas/
  baseline_debate_2023.canvas        graph schema: six nodes, pass chain
  baseline_debate_2023_scheme.md     turn-role scheme: 12 Greek turns
EXPERIMENTS/Senarios/
  01..07-*.md                        Greek topics, one per ERT round
```

### Run it

1. Open `http://localhost:7862`.
2. Project: `00.basline_experiment` (user `Panos`). Files live under this
   project because the Cutoff Studio resolves its data from
   `data/temporal_cutoff_20230509`.
3. Screen 4 → *Initiate deliberation experiment*:
   - **Schema experiment** (graph): choose `baseline_debate_2023.canvas` and a
     round scenario. The pass chain is
     Μητσοτάκης → Τσίπρας → Ανδρουλάκης → Κουτσούμπας → Βελόπουλος → Βαρουφάκης.
   - **Multi-agent deliberation** (turn roles): scheme
     `EXPERIMENTS/Schemas/baseline_debate_2023_scheme.md`, max chars ~900.
4. Run each of the seven scenarios for the full baseline matrix.

## P0 baseline and the ARSM factorial harness

`notes/run_debate_ablation_pipeline.py` now runs the absolute lean baseline
(`P0_lean_baseline`, 41 train/test turns, no anchor, no RAG, no style, no
rules/history) and the composable 4-factor grid:

| Factor | Off | On |
|---|---|---|
| **A** Anchor | no identity anywhere the harness adds text | `persona_anchor` + name/party |
| **R** RAG | retriever never called | pre-cutoff bge-m3 Qdrant, `top_k=2`, distilled policy query, id-free block |
| **S** Style | no style block | six-axis 1–5 `style_vector` → Greek directives |
| **M** Rules & Memory | no rules/history | ERT word budgets, direct journalist address, no chair salutation, chronological `prior_round_turns` |

```bash
# Phase 1: four single-factor isolation cells (P0 is reused as 0000)
venv/bin/python notes/run_debate_ablation_pipeline.py --grid-mode phase1

# Remaining 11 cells of the 2^4 grid
venv/bin/python notes/run_debate_ablation_pipeline.py --grid-mode full_grid

# Main effects, two-way interactions, bootstrap CIs, ranked lift table
venv/bin/python notes/analyze_factorial_grid.py --split test
```

Every condition lands in `runs/<condition>/` (`P0_lean_baseline`,
`F1_anchor_only`, `F2_rag_only`, `F3_style_only`, `F4_rules_memory_only`,
then `G_<ARSM bits>` for the multi-factor cells). Qdrant local is
single-writer, so when Studio 7862 holds the persona stores the R factor
falls back to the Studio's loopback `/api/rag/search` endpoint; set
`TALOS_STUDIO_URL` to point at another instance if needed. The analyzer writes
`runs/factorial_analysis.json`, `runs/FACTORIAL_SUMMARY.md` and
`runs/factorial_interaction_heatmap.png` for `--split test`; the train run
writes the same names with a `_train` suffix so both analyses coexist.

Supervisor-facing material: [the ARSM factorial Verse](Verse/factorial_baseline_verse/00_Index_ARSM_Factorial_Verse.md) and the updated [presentation canvas](runs/presentation/presentation.canvas).

Full-grid test-split results (one seed; see `runs/FACTORIAL_SUMMARY.md` for
CIs): A has significant positive main effects on `Sim_target` (+0.0176),
`Delta_gain` (+0.0186) and `Cos_residual` (+0.0227); R and S add significant
`Delta_gain` (+0.0198, +0.0126) but not `Sim_target`; M adds the largest
`Delta_gain`/`Cos_residual` gains (+0.0618/+0.0398) while shortening answers
substantially. The only test-split 2-way interaction whose bootstrap CI
excludes zero is A×S on `Delta_gain` (−0.0525 [−0.0824, −0.0204]), an
antagonism rather than a synergy. All 16 cells and 656 raw Q&A records are in
the audit archive.

## Empowered frozen projections

`notes/visualize_debate_pca.py` freezes three human-only bases in the P0 run
directory and reuses them for every condition:

- `pca_model.npz` — standard PCA on the 41 ground-truth leader turns;
- `residual_pca_model.npz` — PCA on `L2Norm(e_real − e_question)`;
- `lda_model.joblib` + `lda_model.npz` — shrinkage LDA (`solver="lsqr"`,
  `shrinkage="auto"`) on the same 41 turns, with the 2-D projection axes in
  the `.npz` sidecar.

The comparison figures add
`comparison_<base>_to_<target>_empowered_2d.png` (residual PCA + LDA,
before→after arrows, Greek TF-IDF pole terms, PC1–PC10 scree inset) and
`factor_attribution_profile.png` (normalized six-axis profile plus main-effect
bars). All figures are 3200×1800 at 200 dpi with the fixed speaker palette
and provenance banners.

## Raw Q&A audit archive

Every prediction checkpoint keeps the verbatim question, generated answer and
ground truth, plus the exact rendered system/user prompts, RAG chunk ids,
scores and injected texts, prior-turn ids, decoding settings and per-turn
metrics. `notes/build_grid_raw_qa_log.py` joins those checkpoints with the
per-turn evaluation metrics and writes:

```text
runs/grid_analysis/all_cells_raw_qa_log.jsonl
runs/grid_analysis/all_cells_raw_qa_index.json
runs/<condition>/raw_qa_log.jsonl
```

The exporter is idempotent (atomic rebuild, no duplicate `record_id`s) and is
refreshed after each grid cell. Missing legacy chunk scores are recovered from
the Studio `rag_nlp.jsonl` telemetry by matching agent, chunk ids and prompt;
unmatched values stay `null` rather than being invented.

## Source data

```text
ert_debate_2023_05_10.json / .jsonl   structured ERT transcript, 215 turns
debate25/texts, debate25/revised_text  raw and revised transcript chunks
notes/build_revised_dataset.py         dataset build script
```

Audio chunks stay in the working copy under
`data/users/Panos/projects/00.basline_experiment/`; they are not read by the
experiment runner.
