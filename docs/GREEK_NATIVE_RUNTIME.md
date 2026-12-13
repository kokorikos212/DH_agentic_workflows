# Greek-native deliberation runtime

The multi-agent runtime can generate and score Greek directly instead of
generating English over Greek retrieval. The switch is per persona prompt, so
English projects keep their historical prompts and Greek projects get Greek
scaffolding without a global code fork.

## Selecting the language

`TALOS_PROMPT_LANGUAGE` accepts:

| Value | Effect |
|---|---|
| `auto` (default) | Greek when the persona prompt is ≥15% Greek letters, else English |
| `el` | Greek scaffolding for every persona in the process |
| `en` | English scaffolding for every persona |

The project `.env` is read first when `TALOS_PROJECT_ROOT` points at an
isolated root; the repository `.env` is the fallback. An explicit shell value
still wins. The 2023 cutoff root sets `TALOS_PROMPT_LANGUAGE=el`.

## What changes in Greek mode

- **Persona prompts** (`src/core/agent/persona_prompt_compiler.py`): a Greek
  six-axis compiler with Greek behavioural directives, Greek mode rules and the
  strict Greek-only output rule. The locked note bodies of the six cutoff
  leaders remain the runtime prompts; the compiler is the validation/authoring
  path. `scripts/localize_persona_anchors_el.py` rewrites English
  `persona_anchor` metadata into Greek without touching note bodies or the
  `<details>` archive.
- **RAG wrapper** (`src/core/rag/prompts.py`): Greek memory headers, status
  lines and instruction. ASCII chunk ids (`[grpar-…]`, `[epar-…]`) are omitted
  from prompt text; they remain in `RetrievalContext` and the telemetry
  envelope. Greek mode therefore returns empty `evidence_ids` in the
  deliberation JSON; retrieval ids/scores still drive the trace. A negative
  rule forbids record ids, sitting dates and `[...]` brackets in spoken turns,
  and every turn runner applies `strip_chunk_ids` as a fail-safe before text
  enters history or a metric.
- **RAG query fidelity** (`src/core/rag/query.py`): the dense bge-m3 path
  embeds the clean, accented, natural-language question verbatim; accent
  folding and keyword compression are legacy utilities for a separate
  lexical/BM25 index and are off by default (`TALOS_RAG_QUERY_DISTILL=false`).
  The raw and effective queries both stay in the trace (`query`,
  `effective_query`, `retrieval_query`). Multi-turn probes embed only the
  current turn, never the concatenated prior turn. A follow-up whose only
  object is a demonstrative (`αυτό`, `αυτή`, `τέτοιο`…) additionally gets a
  compact `[Θέμα: …]` anchor extracted from the previous user question;
  `query_coref_applied` and `topic_anchor` make that visible in the trace.
- **Chunk boundaries** (`src/core/rag/chunking.py`): every ingestion path
  chunks on sentence boundaries; `sanitize_and_chunk_text()` also repairs a
  legacy character-cut chunk by dropping the partial token and snapping to
  the next whole sentence. `scripts/repair_rag_boundaries.py` applies it to
  one agent (`--agent-id`, repeatable), the whole library (`--all-agents`) or
  an audit (`--dry-run`), checks the embedded Qdrant `.lock`, and writes a
  per-agent report that is updated after every agent. `--changed-only
  --merge` re-embeds only the damaged minority; `--exclude-done` resumes a
  batch from the report. Legacy stores predate the stable
  `uuid5(agent, chunk_id)` point ids, so a merge upserts beside the old
  point; the script now deletes those stale duplicates
  (`stale_points_deleted`) before auditing. The report re-reads the stored
  collection and records `persisted.known_fragments`, so a zero is measured,
  not assumed.
  The Varoufakis-only script is a thin alias.
- **Reranking budget**: `bge-reranker-v2-m3` is a process-wide singleton per
  configuration. It reads 128-token pairs (query + the passage's opening
  claim) on eight threads and uses CUDA/FP16 when available. The pre-rerank
  pool defaults to ``top_k * 2 = 8``; a CPU-only host sets
  ``TALOS_RAG_CANDIDATE_K=4`` to keep a turn under 800 ms. If the best probability is below `TALOS_RAG_RERANK_MIN_SCORE`
  (0.05), its ordering is treated as noise and the dense order is kept; this
  is what preserves the banking/ECB record for an anaphoric follow-up whose
  rerank probabilities collapse to ~0.01. Every retrieval records
  `rerank_reason` (`applied`, `disabled`, `no-candidates`, `unavailable`,
  `score-count-mismatch`, `below-floor`, `not-run`) beside `reranked`, so
  the same decision is visible in telemetry and in probe output.
- **Turn scaffolding**: Greek consideration/statement/shorten builders for the
  graph runner, and a Greek deliberation protocol plus active/observer/
  correction prompts. The Greek statement builder renders the persona's
  concrete `persona_anchor`, names 2–3 mechanisms and forbids an abstract
  slogan closing. JSON keys and `support|conflict|reframe|neutral`, relation
  and aspect values stay English because the parsers depend on them.
- **Decoding**: compiled parametric prompts default to
  `temperature=0.50`, `repetition_penalty=1.045` for Greek (English
  diffusion keeps 1.12). 1.08 mutated stems («επιδοτήσεις» → «επιδόσεις»);
  1.035 fixed the stem but let a closing sentence repeat verbatim across
  turns; 1.045 suppresses both. Greek prompts also carry a lexical-hygiene
  rule that forbids English loanwords in spoken turns (e.g. «Legitimacy» →
  «νομιμοποίηση») and allows only ΕΕ, ΕΚΤ, ΔΕΗ, ΦΠΑ, ΝΑΤΟ, PSI, ESM. A
  deterministic fail-safe, `normalize_greek_loanwords`, replaces the small
  set of anglicisms seen in the audit (bad bank, legitimacy, funds, spreads,
  recovery fund) in the final Greek reply, the same way `strip_chunk_ids`
  removes leaked record ids. A public text containing any non-Greek word triggers
  one retry with `seed + 1`; the retry is kept only when it does not increase
  the bleed. Uppercase Latin acronyms (RAG, NATO) are allowed, and the guard
  covers Latin Extended, CJK and Cyrillic — not only ASCII. Attempts are
  recorded in the turn metrics/log.
- **Validation**: `scripts/validate_persona_fidelity.py --language el` generates
  Greek directly, compares Greek-vs-Greek with bge-m3, scores Greek stylometry
  and a Greek stance judge. When a held-out record carries
  `expected_policy_anchors`, it also reports **Mech_F1** (policy-mechanism
  precision/recall/F1) via `src/core/parliament/personas/mech.py`. The English
  arm remains the default.
- **Stylometry**: `compute_greek_style_metrics` uses
  `stanza("el", processors="tokenize,pos,lemma,depparse")`, with a deterministic
  Greek lexicon fallback. The NLP analyzer adds lemma/MTLD/subordination/
  dependency rows for Greek slices with `engine="stanza-el"` (or `regex-el`).

## Deliberate limits

- The English citation path (`language="en"`) keeps chunk ids and citation
  guidance for existing projects; the Greek debate path is ID-free. Greek
  evidence markers mapped back to chunk ids would restore citation fidelity
  without putting ASCII ids in the prompt.
- Greek mode does not invent chunk ids in the prompt. If evidence-level
  citation fidelity is required, map Greek evidence markers back to chunk ids
  server-side; do not re-insert ASCII ids into the prompt.
- The network diffusion *output contract* prose remains English on the wire;
  the persona prompt, RAG wrapper, claim and assertion values are Greek. A
  Greek contract is a later localization pass.
- Machine-translating all 858 persona anchors is opt-in; the mapping-driven
  localizer was run on the six 2023-05-10 leaders.

## Verification

- `venv/bin/python -m pytest tests -q`
- Greek runtime tests: `tests/test_greek_runtime.py`
- Cutoff prompt scan: `venv/bin/python scripts/scan_temporal_prompt_leakage_greek.py`
- Six-speaker Round 1 graph smoke (Cutoff Studio 7862), checking: Greek ratio,
  `\b[a-z]{2,}\b` bleed, no `[grpar-…]`/`[epar-…]` leaks, distinct voices.
- Single-turn R1_Q2 benchmark (Tsipras/Sroiter, before vs after):
  `reports/GREEK_TURN_BENCHMARK.md` — `Sim_bge`, `Mech_F1`, ids in
  prompt/text, Greek share and foreign script.

The 2026-12-08 smoke (`reports/GREEK_RUNTIME_SMOKE.md`) ran all six leaders on
the Round 1 economy scenario. The final pass (`e807a1936c0b`) produced 6/6
statements at **1.0000 Greek share**, zero foreign-script words (the guard
covers Latin Extended and CJK, not only ASCII), zero bracket-id leaks, RAG used
6/6 with two chunks each, and pairwise content-word Jaccard 0.049–0.125. The
bleed guard fired on three turns and the seeded retry returned clean Greek each
time. Two earlier passes exposed `jövő` (Hungarian) and `最后的资源` (CJK),
which is why the guard is foreign-script rather than Latin-only.
