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
- **Policy-query distillation** (`src/core/rag/query.py`): a deterministic
  Greek policy lexicon drops metaphor clauses and turns a journalistic
  question into mechanisms (`αναλυτική κοστολόγηση`, `13η σύνταξη`,
  `φορολόγηση υπερκερδών`, …) before embedding. The raw question stays in
  `RetrievalContext.query`; the embedded query is `retrieval_query`.
  `TALOS_RAG_QUERY_DISTILL=false` disables it for ablation.
- **Turn scaffolding**: Greek consideration/statement/shorten builders for the
  graph runner, and a Greek deliberation protocol plus active/observer/
  correction prompts. The Greek statement builder renders the persona's
  concrete `persona_anchor`, names 2–3 mechanisms and forbids an abstract
  slogan closing. JSON keys and `support|conflict|reframe|neutral`, relation
  and aspect values stay English because the parsers depend on them.
- **Decoding**: Qwen3.6 uses `repetition_penalty=1.06` for Greek (English
  diffusion keeps 1.12). A public text containing any non-Greek word triggers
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
