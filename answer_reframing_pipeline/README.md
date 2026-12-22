# answer_reframing_pipeline

A dedicated, self-contained Plurals subsystem for **Reverse-Question Framing**
transcription of free-form political answers. Given a politician's answer
without its original question, five specialist Plurals personas (plus a
table-only reconstructor) turn it into a structured table of atomic
Yes/No sub-axes with numeric stance scores in `[-1, 1]`, verbatim Greek
evidence, a separate rhetorical/ethos inventory, and automated fidelity
checks.

Everything specific to this subsystem lives in this folder. Shared repository
infrastructure stays outside it and is documented under **Dependencies** below.

---

## 1. Folder map (where everything lives)

```text
answer_reframing_pipeline/
├── README.md                  ← this document
├── __init__.py                ← package bootstrap (loads talos_src; exports paths)
├── question.py                ← pure core: schemas, prompts, parsers, validators,
│                                Greek text tools, deterministic metrics, rendering
├── pipeline.py                ← Plurals orchestration: agents, stage retries,
│                                dry-run backend, PanelResult, audit report rendering
├── endpoints.py               ← local-LLM endpoint allowlist + lab backend resolver
├── run.py                     ← CLI entry point (dry-run / live) + artifact writer
├── fixtures/
│   └── varoufakis_2023_05_10.json   ← default Greek answer fixture
└── runs/                      ← all reproducible run artifacts (manifest/results/
                                 tables/audits/raw attempts)
    ├── dry_run/
    ├── varoufakis_2023_05_10_run1/   ← first live run (pre-revision prompts)
    └── varoufakis_2023_05_10_run2/   ← latest live run (revised prompts/rules)
```

Compatibility shims remain at the historical import locations so older notes
or notebooks keep working:

- `src/core/experiment/plurals_reverse_question.py` → re-exports `question.py`
- `src/core/experiment/plurals_reverse_pipeline.py` → re-exports `pipeline.py`
- `scripts/run_plurals_reverse_question.py` → forwards to `answer_reframing_pipeline.run`

Canonical tests live in the repository test suite:
`tests/test_answer_reframing_pipeline.py`.

---

## 2. One-screen data flow

```text
fixture / --text answer (Greek, no original question)
        │
        ▼
[1] reframer_a          (Plurals Agent, temp 0.1, max_tokens 2200)
        │  ReframerAOutput: themes, explicit positions, instruments, facts
        ▼
[2] reframer_b          (Plurals Agent, temp 0.1, max_tokens 3600; sees A)
        │  ReframerBOutput: concessions, conditions, tensions, rhetoric,
        │                   cross-thematic links, implicit stances
        ▼
[3] question_architect  (Plurals Agent, temp 0.1, max_tokens 3600; sees A+B)
        │  ArchitectureOutput:
        │    • sub_axes: id, reverse_question, rationale, question_type,
        │      specific_details
        │    • deduplication_notes
        │    • excluded_rhetorical_items: {category, description, evidence_quote}
        ▼
[4] stance_coder        (Plurals Agent, temp 0.0, max_tokens 6144; sees answer + architecture)
        │  StanceCodingOutput: per-axis stance [-1,1] or null (NA),
        │    verbatim evidence, negated_question, negated_stance, confidence,
        │    rationale, ideological_salience [0,1], claim_category,
        │    salience_rationale
        ├──► deterministic checks (polarity flip, atomicity, duplicate questions,
        │    nuance coverage, rhetorical leakage, salience summary)
        ▼
    FinalRow list → render_final_table()
        ▼
[5] reconstructor       (Plurals Agent, temp 0.0, max_tokens 1400; sees ONLY
        │                table + per-sub-axis specific_details +
        │                excluded_rhetorical_items)
        │  ReconstructionOutput: Greek restatement
        ├──► round_trip_check(answer, reconstruction) → similarity
        ▼
[6] big_picture_auditor (Plurals Agent, temp 0.0, max_tokens 2000; sees answer,
                         table + specific_details, excluded_rhetorical_items,
                         reconstruction, checks)
        │  AuditOutput: missed_points, duplicates_remaining,
        │    stance_evidence_mismatches, ethos_separated_from_policy,
        │    faithfulness_score, round_trip_faithfulness_score, summary
        ▼
run.py writes: REPORT.md, final_table.md, audit_report.md, results.json,
               manifest.json, primary/*, secondary/* (optional agreement panel)
```

The five named specialist roles (`ROLE_ORDER`) are `reframer_a`, `reframer_b`,
`question_architect`, `stance_coder`, `big_picture_auditor`. The
`reconstructor` is an additional Plurals agent used to measure round-trip
fidelity, not one of the five framing personas.

An optional **secondary panel** can be run on the other local model (default:
Gemma). It runs the same five-persona chain independently; the two final
tables are compared by `inter_persona_agreement` (sub-axis matching + stance
agreement). The primary panel is always the one in `REPORT.md`.

---

## 3. How it is implemented (file-by-file)

### `question.py` — pure contracts and measurements

No network and no Talos runtime dependency; everything here is deterministic
and unit-testable.

**Pydantic output contracts**

| Stage | Model(s) | Key fields and validation |
|---|---|---|
| Reframer A | `ReframerAOutput`, `ReframerAPosition` | `main_themes` (≥1), `explicit_positions` (≥1; `claim`, `evidence_quote`, `policy_domain`), `policy_instruments`, `factual_claims` |
| Reframer B | `ReframerBOutput`, `NuanceItem` | `concessions`, `conditions`, `contradictions_or_tensions`, `rhetorical_framing`, `cross_thematic_links`, `implicit_stances`; requires ≥1 item across categories |
| Architect | `ArchitectureOutput`, `SubAxis`, `RhetoricalItem` | unique ids; every `reverse_question` non-blank, closed (`?` or `;`), ≤40 words; no near-duplicate question pairs (`question_similarity ≥ 0.82`); `specific_details: List[str]`; `excluded_rhetorical_items` is a list of structured `{category, description, evidence_quote}` objects (`category` in `ethos|emotion|identity_shift|insult`, common aliases normalized) |
| Stance Coder | `StanceCodingOutput`, `StanceCoding` | unique ids; `stance` numeric in `[-1,1]` or `NA`→`None`; numeric stance requires non-empty evidence and a non-null `ideological_salience` float in `[0,1]`; `ideological_salience` may be `null` only when `stance` is `null`; `claim_category` strictly one of `ideological_policy`, `factual_institutional`, `biographical_demographic`; `salience_rationale` non-empty Greek sentence; `negated_question` and `negated_stance`; confidence in `[0,1]` |
| Reconstructor | `ReconstructionOutput` | non-empty Greek `reconstruction` |
| Auditor | `AuditOutput` | `missed_points`, `duplicates_remaining`, `stance_evidence_mismatches`, `salience_misclassifications`, `ethos_separated_from_policy`, `faithfulness_score`, `round_trip_faithfulness_score`, `summary` (all scores in `[0,1]`) |

**Prompt constants**

- `COMMON_RULES` — language, JSON-only output, verbatim Greek quotes,
  subject/agency faithfulness, preserving role/status distinctions, rhetorical
  separation rules.
- `REFARMER_A_INSTRUCTIONS` — structural content/policy extraction.
- `REFARMER_B_INSTRUCTIONS` — pragmatics/nuance and framing.
- `ARCHITECT_DEQUANTIFICATION_RULE` — strips exact numbers, budgets,
  timeframes and branded program names from `reverse_question`; stripped
  details go into each sub-axis's `specific_details` list so questions remain
  comparable across speakers/digital twins.
- `ARCHITECT_SELF_CONTAINMENT_RULE` — requires every `reverse_question` to be
  understandable on its own without the original answer, forbidding unresolved
  pronouns/demonstratives/vague referents (e.g. «το εγχείρημα», «η
  μεταρρύθμιση») unless the referent is explicitly named.
- `ARCHITECT_INSTRUCTIONS` — atomicity, semantic non-overlap, agency checks,
  strict concession wording, and structured `excluded_rhetorical_items`.
- `STANCE_CODER_INSTRUCTIONS` — `[-1,1]` scale, NA not 0, strict
  evidence-to-polarity alignment, Polarity Flip Test, verbatim evidence, plus
  per-row `ideological_salience` rubric (0.0–0.2 biographical/demographic,
  0.3–0.6 descriptive/empirical/institutional, 0.7–1.0 explicit
  political/ideological/policy), strict `claim_category`, Greek
  `salience_rationale`, and the context-aware sequential scoring rule
  (row Qn uses the cumulative context Q1…Qn−1; instrumental factual examples
  can be raised to ~0.4–0.6 with the link noted, while pure biography stays
  low).
- `RECONSTRUCTOR_INSTRUCTIONS` — reconstructs from table + separated
  rhetorical items only, in Greek, without outside facts.
- `AUDITOR_INSTRUCTIONS` — audits combined representation (table + excluded
  rhetorical list), explicitly checking missed points, overlap/restatement
  duplicates, stance-evidence sign mismatches, salience/claim-category
  misclassifications (biographical/demographic facts with salience > 0.4 or
  core policy preferences with salience < 0.5), ethos separation, and
  fidelity scores.
- `ROLE_PERSONAS` — five specialist reasoning lenses; each agent renders
  `${persona}` in `pipeline._persona_template` and runs under its own
  `<!-- role: ... -->` marker.

**Parsing, normalization and Greek reliability**

- `parse_json_payload` strips reasoning (`<think>`) blocks and code fences and
  salvages JSON arrays/bare claim lists.
- Stage-specific normalize functions handle key aliases (`-`/space to `_`),
  wrapper keys, model-specific field aliases, evidence quote wrappers
  («…», quotes, ellipses), and deterministic Greek question negation
  (`negate_greek_question`) when the model omits or repeats the negation.
- `clean_greek_text` and `language_fidelity_issues` defend against local-model
  multilingual glitches: Cyrillic homoglyphs, mixed Greek/Latin tokens, known
  glitch phrases, foreign scripts; source Latin terms/acronyms (e.g. `CVC`,
  `Metropolitan`, `trust`, `funds`) are allowed when present in the answer.
- `validate_evidence_verbatim` enforces that evidence is a verbatim substring
  of the original answer (after collapse), and rhetorical-item quotes pass the
  same check.

**Deterministic metrics**

- `semantic_similarity(a, b)` = `0.5 × stem-cosine + 0.25 × word-cosine +
  0.25 × char-4-gram-Jaccard` (Greek NFD accent/case normalization; light
  4-character Greek stem). Purely lexical/local, no embeddings service; this
  is the round-trip similarity method
  `greek_stem_word_char_ngram_similarity`.
- `question_similarity(a, b)` = weighted combination of stem-token
  containment, cosine, content-word Jaccard and char-4-gram Jaccard, used for
  duplicate detection and inter-panel matching.
- `polarity_flip_check(rows, tolerance=0.25)`: for every numeric row checks
  `|stance + negated_stance| ≤ tolerance`; NA rows are skipped; reports
  evaluated/passed/skipped/violations and `passed_all`.
- `atomicity_report(questions)`: checks closed ending, WH-question risk,
  connector count, word count and `compound_risk` (≥2 connectors or >32 words).
- `nuance_coverage_report(answer, reframer_a, reframer_b, rows)`: checks
  whether Reframer A explicit positions/factual claims and Reframer B
  concessions/conditions/tensions/cross-thematic links/implicit stances are
  preserved in the final table (exact quote containment, ≥0.75 content-token
  overlap, or semantic similarity ≥0.42 against table pieces). Rhetorical
  framing items are tracked separately for leakage into the policy table.
- `inter_persona_agreement(rows_a, rows_b)`: greedy one-to-one question
  matching at `question_similarity ≥ 0.40`; reports matched count, sub-axis
  Jaccard and overlap coefficient, stance mean absolute difference, mean
  agreement (`1 − mean|Δ|/2`), within-tolerance rate (≤0.25), same-sign rate,
  Pearson `r`, matched pairs and unmatched ids.
- `salience_summary(rows)`: `mean_ideological_salience`, per-`claim_category`
  counts, rows with salience, total rows. Included in `results.json` both
  top-level (`mean_ideological_salience`, `claim_category_counts`,
  `salience_summary`) and per-panel (`primary.salience_summary`,
  `primary.checks.salience_summary`).
- `salience_weighted_stance_distance(vector_a, vector_b,
  category_weights=None)` and `salience_weighted_stance_similarity(...)`:
  compare two aligned stance vectors (real politician vs digital twin) with
  weights equal to each row's `ideological_salience` (fallback 1.0 if
  missing; optional extra category weights). Returns weighted distance
  (`weighted mean |a−b|` in `[0,2]`), weighted similarity (`1 − distance/2`),
  unweighted reference values, numeric-pair/NA-skip counts and total weight.
- `render_final_table(rows)` emits:
  `| # | Reverse Question (Sub-axis) | Stance [-1, 1] | Salience [0, 1] | Category | Textual Evidence |`.
  Existing row keys (`index`, `id`, `reverse_question`, `stance`, `evidence`,
  `specific_details`) are preserved; the new keys
  (`ideological_salience`, `claim_category`, `salience_rationale`) are
  additive.

### `pipeline.py` — Plurals execution layer

- `STAGE_SPECS` holds the model parameters for every stage (temperatures and
  max tokens above; `qwen` + Greek input adds `repetition_penalty=1.06` via
  `run_panel`). `build_final_rows` carries each sub-axis's `specific_details`
  onto `FinalRow`; the reconstructor and auditor prompts render these in a
  separate `SUB-AXIS SPECIFIC DETAILS` section so stripped figures remain
  recoverable without cluttering the comparable reverse questions.
- `build_specialist_agents` instantiates one `plurals.agent.Agent` per role
  with a custom `persona` and `persona_template` containing the stage
  instructions and `${persona}` placeholder. The in-process runtime shim is
  installed before `plurals` is imported.
- `_run_json_stage` is the shared retry/repair loop: up to `max_attempts`
  (default 2, CLI example uses 3), parses response JSON, applies the stage
  validator, and on validation failure retries with the error appended as a
  repair instruction. Traces record `stage`, `role`, `attempt`, `elapsed_ms`,
  `finish_reason`, `completion_tokens`, `ok`/`error`/reason codes
  (`truncated_output`, `timeout`, `context_overflow`, `model_call_failed`);
  raw responses go to `raw_attempts/{role}_attempt{n}.txt`.
- Greek-specific validation wrappers: strict Greek fidelity on user-facing
  reverse questions, coding questions, reconstruction, and rhetorical item
  descriptions/evidence; Reframer A/B internal analysis notes are intentionally
  allowed after deterministic cleanup to avoid brittle retries.
- Architecture validation enforces the dequantification rule: any digit in
  `reverse_question` is rejected with a repair message to move exact
  figures/budgets/timeframes into `specific_details`; excluded rhetorical
  items require non-empty verbatim Greek evidence quotes.
- `run_panel` runs the sequential chain, builds final rows, computes polarity/
  atomicity/duplicate/nuance checks before auditing, runs reconstructor,
  computes round-trip similarity, then runs the auditor and returns a
  `PanelResult`.
- `dry_run_payloads` / `build_dry_run_backend` provide a deterministic
  `CallableBackend` fixture for offline tests and `--dry-run`.
- `render_audit_report(primary, agreement)` formats the auditor findings,
  separated rhetorical items, automated checks, and optional inter-panel
  agreement.

### `endpoints.py` — local-only endpoint policy

- `is_local_llm_endpoint(url)` allows only:
  - `pangaia.ics.forth.gr` paths starting with `/llm/`,
  - loopback (`localhost`, `127.0.0.1`, `::1`),
  - private prefixes (`10.`, `139.91.`, `192.168.`, `172.16.`–`172.31.`).
- `resolve_lab_backend(profile_name, requested_model)` loads `.env` into the
  Talos/Digital_Humanities config if needed, resolves API credentials from
  configured profiles, refuses non-local URLs, creates the
  `OpenAICompatibleBackend`, lists advertised models (`/models` preflight),
  selects the served model (configured model if advertised, else first
  advertised; explicit `--model` must be advertised), and returns backend +
  endpoint metadata. API keys are never written to artifacts.
- Default profiles: `qwen` (primary) and `gemma` (inter-persona agreement).
  The last observed served IDs are recorded in each run's `manifest.json`
  (for example Qwen4 and Gemma 4 on this lab server); manifests are
  authoritative because served aliases can change.

### `run.py` — CLI and artifact writer

- `python -m answer_reframing_pipeline.run` accepts `--dry-run`/`--live`,
  `--input-file`, `--text`, `--profile`, `--model`,
  `--agreement-profile`, `--agreement-model`, `--no-agreement`,
  `--output-dir`, `--seed` (default `20261221`), `--max-attempts`.
- Loads input fixture or text; resolves primary and optional secondary local
  backends; runs panels; computes agreement; writes:
  - `manifest.json` — schema/system name, timestamp, mode, seed, input
    metadata + answer SHA-256, settings (`roles`, thresholds, local-only
    policy, `qdrant_accessed: false`), instruction SHA-256 per role, stage
    settings, versions (`plurals`, Python), endpoint/model metadata, artifact
    index.
  - `results.json` — answer, final table markdown, top-level
    `mean_ideological_salience` / `claim_category_counts` /
    `salience_summary`, full primary/secondary panel dictionaries (all stage
    outputs, rows with salience/category fields, raw outputs, traces,
    checks, per-panel salience summary), inter-persona agreement, manifest.
  - `final_table.md`, `audit_report.md`, `REPORT.md`.
  - `primary/` and `secondary/`: per-stage JSON (`reframer_a.json`,
    `reframer_b.json`, `questions.json`, `stance_coding.json`, `audit.json`,
    `checks.json`), `reconstruction.txt`, `raw/<role>.txt`, and
    `raw_attempts/<role>_attempt<n>.txt`.
- If the optional agreement panel fails, the primary result is still written
  and `inter_persona_agreement` records `{unavailable: true, error_type,
  error}` rather than aborting.

---

## 4. Dependencies outside this folder

Shared infrastructure (kept in place so other Talos features do not break):

- `src/core/plurals_runtime.py` — in-process LiteLLM shim for Plurals 0.7 +
  `OpenAICompatibleBackend` (local vLLM via pinned `openai` client) and
  `CallableBackend` (tests/dry-run). `answer_reframing_pipeline` imports it as
  `talos_src.core.plurals_runtime`; `__init__.py` bootstraps the `talos_src`
  alias exactly like `app.py` and `tests/conftest.py`.
- `engines/Digital_Humanities/src/llm_profiles.py`, `config.py`,
  `auth_keys.py` — profile URLs/model names and credential resolution, loaded
  through `talos_src.paths.bind_engine_paths()`.
- `plurals==0.7` installed in `venv` with `--no-deps`; other requirements are
  already pinned in the repo venv.
- No Qdrant store is opened by this pipeline and no external API is allowed.

---

## 5. Reproducing and evaluating

From the repository root:

```bash
# deterministic offline smoke run (no network; writes runs/dry_run by default)
venv/bin/python -m answer_reframing_pipeline.run --dry-run

# live run against local lab endpoints (writes runs/varoufakis_2023_05_10_live)
venv/bin/python -m answer_reframing_pipeline.run --live --max-attempts 3

# explicit run directory and single-panel run
venv/bin/python -m answer_reframing_pipeline.run --live \
  --output-dir answer_reframing_pipeline/runs/my_run \
  --max-attempts 3 --no-agreement

# subsystem tests (offline)
venv/bin/python -m pytest -q tests/test_answer_reframing_pipeline.py
```

Output artifacts are written only under the chosen output directory; a live
run's `manifest.json` records the actual served model IDs and instruction
hashes, which makes runs comparable even when model aliases change.

---

## 6. Current state — where it leaves off (21 Dec 2026)

- **Implemented and tested:** 6-agent chain (5 specialist personas +
  table/specific-details reconstructor), strict Pydantic contracts with
  retry/repair, per-row ideological salience + claim category with sequential
  context-aware scoring, structured rhetorical/ethos separation,
  dequantification with `specific_details` propagated to reconstruction and
  audit, Greek language guarding, deterministic checks, optional cross-model
  agreement, and a local-only endpoint guard.
- **Offline tests:** `tests/test_answer_reframing_pipeline.py` — 14 tests
  passing (personas/contracts, dry-run end-to-end, polarity/NA, agreement
  matching, verbatim evidence, duplicate/atomicity/similarity, structured
  rhetorical items + dequantification validation, salience schema/bounds/
  category-enum validation, salience-weighted vector comparison, salience
  summary/backward compatibility, parser safeguards, local-only guard, Greek
  glitch cleanup).
- **Run artifacts:** `runs/dry_run/` (deterministic, refreshed with the
  refactored package), `runs/varoufakis_2023_05_10_run1/` (first live run),
  and `runs/varoufakis_2023_05_10_run2/` (latest live run with revised
  framing checks, structured rhetorical items and dequantification rule; see
  `runs/README.md` for a side-by-side index). Run 1 / run 2 were produced
  just before the folder/schema rename and retain the legacy
  `talos-plurals-reverse-question-*` schema ids in their manifests/results;
  runs created through `python -m answer_reframing_pipeline.run` use
  `answer_reframing_pipeline-*`.
- **Latest live run snapshot (`varoufakis_2023_05_10_run2`):** 12 sub-axes;
  polarity flip 12/12 passed; all closed-ended, no compound-risk or
  duplicate pairs; round-trip similarity 0.627; nuance coverage 23/26
  (88%); auditor faithfulness 0.82 / round-trip 0.78; ethos separated = yes;
  no stance–evidence sign mismatches. The concession inversion from run 1
  was fixed ("Μπορούν τα κολέγια να έχουν πολύ καλούς δασκάλους;" → +0.50),
  the 150-year and five-year figures are retained in `specific_details`, and
  the `αποκρουστική` / dual-identity / «κολέγιο της συμφοράς» framing items
  are recorded in the structured `excluded_rhetorical_items` list. The
  Gemma secondary agreement panel failed in run 2 because its architect
  emitted malformed JSON (missing closing quote/comma after
  `reverse_question`) on all 3 attempts; the parser now refuses to mistake an
  arbitrary inner empty list for the payload (so the retry message reports a
  parse failure clearly), and the agreement block is recorded as unavailable
  rather than aborting the primary result.
- **Known limitations / honest status:**
  - The local Qwen model occasionally produces multilingual token glitches in
    internal analysis or English audit summaries; deterministic cleanup and
    strict Greek checks cover the user-facing fields, but the auditor summary
    itself is not guaranteed to be pure Greek.
  - Semantic similarity and agreement are deterministic lexical measures, not
    embedding or human-judge measures; they are reproducible and offline.
  - Single excerpt, single seed, small local models: results are descriptive
    baselines for the subsystem, not yet a psychometric validation study.
  - Run 2's reconstructor/auditor prompts predate the final `specific_details`
    propagation patch (added immediately after the run), which is why its
    auditor still reports the 150-year/five-year details as missing even though
    they are preserved in the architecture/sub-axis output. The next live run
    will include them in the reconstructor/auditor inputs.
  - Live panel latency is dominated by sequential Qwen calls; run 2 took about
    15 minutes because the local server slowed during late-morning requests
    and the architect needed one validation retry. The optional secondary
    panel failing (as in run 2) is handled gracefully but means no
    inter-panel agreement metric for that run.
  - No HTTP/Studio route is wired yet; the subsystem entry point is the CLI /
    module API.
- **Next natural extensions:** more fixtures and speakers, storing human
  reference codings for inter-coder agreement, embedding/human evaluation
  hooks, and an HTTP/Studio surface reusing `answer_reframing_pipeline.run` /
  `pipeline.run_panel` without touching the core contracts.
