# Hellenic Parliament Corpus (2013+)

Bulk pipeline for plenary transcripts. It discovers sittings in the official
archive, downloads the best available text format, extracts and cleans the
stenographic record into speaker turns, and exports per-author style data,
SFT examples and RAG chunks.

## Verified coverage

Live check on 2026-11-18:

- **2,520 sittings** from 2013 onward; 6,520 sittings from 19/12/1989 overall.
- 10 rows per archive page; year filters, `pageNo` and ascending sort work.
- 2013–2014 publish `.doc` + `.pdf`; 2015–2024 `.docx` + `.pdf`;
  2025+ `.docx` (sampled pages had no PDF).
- Same-day morning/afternoon sittings are labelled `DD/MM/YYYY (πρωί)` and
  `(απόγευμα)`; the parser accepts both and keeps the variant in metadata.

The pipeline is year-parameterized, so harvesting 1989–2012 later is a CLI
range change, not a rewrite.

## After the OS/SSD migration

Do **not** start the bulk download before the new disk is in place. After the
migration:

1. Reinstall the environment (Python 3.10 venv, `poppler-utils` for
   `pdftotext`/`pdftoppm`, LibreOffice for `.doc`). Tesseract is optional and
   only needed for a future local OCR pass.
2. Run the discovery gate and compare it with the 2026-11-18 baseline:
   **2,520 sittings**, 0 missing rows, formats
   `doc=488, docx=2032, pdf=2250, txt=2032`.
   ```bash
   python scripts/parliament_corpus.py discover \
     --from-year 2013 --to-year 2026 --dry-run --json
   ```
3. Decide the storage root. The default `data/parliament_corpus` is gitignored;
   canonical formats + exports are roughly 5–10 GB. Confirm at least
   `10 GB + estimate` is free; the downloader refuses to start otherwise.
4. Run the harvest in `tmux`/`nohup` and keep the log:
   ```bash
   mkdir -p logs
   nohup python scripts/parliament_corpus.py download \
     --from-year 2013 --to-year 2026 --rps 0.5 --ocr off \
     > logs/parliament_download.log 2>&1 &
   ```
   Re-running the same command resumes; completed sittings make zero HTTP
   requests.
5. Clean, export and verify:
   ```bash
   python scripts/parliament_corpus.py clean --from-year 2013 --to-year 2026
   python scripts/parliament_corpus.py export \
     --formats turns,authors,style,sft,rag \
     --exclude-flags low_text,toc_residue,low_speaker_count,low_header_coverage \
     --drop-boilerplate --dedupe-rag
   python scripts/parliament_corpus.py verify --deep --json
   ```
6. Ingest the RAG chunks:
   ```bash
   python scripts/rag_ingest.py --user <uid> \
     --file data/parliament_corpus/exports/rag/memory_chunks.json \
     --source parliament-plenary
   ```

A process lock (`state/corpus.lock`) prevents two harvesters from running at
once. `state/events.jsonl` is the audit trail; `status --json` is the compact
progress view.

## Quick start

```bash
# 1. Discovery only — exact counts and format coverage, no downloads.
python scripts/parliament_corpus.py discover \
  --from-year 2013 --to-year 2026 --dry-run --json

# 2. Download and extract (resumable, idempotent).
python scripts/parliament_corpus.py download \
  --from-year 2013 --to-year 2026 --rps 0.5

# 3. Clean and segment.
python scripts/parliament_corpus.py clean --from-year 2013 --to-year 2026

# 4. Export.
python scripts/parliament_corpus.py export \
  --formats turns,authors,style,sft,rag \
  --exclude-flags low_text,toc_residue,low_speaker_count,low_header_coverage \
  --drop-boilerplate --dedupe-rag

# 5. Inspect.
python scripts/parliament_corpus.py status --json
python scripts/parliament_corpus.py verify --deep
```

Live smoke test (one sitting):

```bash
python scripts/e2e_live_parliament_corpus.py --year 2013 --limit 1
python scripts/e2e_live_parliament_corpus.py --year 2017 --limit 1
```

## Storage layout

Default `--corpus-root data/parliament_corpus` (gitignored):

```text
catalog/sessions.jsonl                 # one merged record per sitting
state/{corpus,discovery,downloads,clean}.json
state/events.jsonl                     # append-only audit
sources/parliament/raw/<year>/<session_id>/
  transcript.<format>                  # chosen format only
  document.txt
  metadata.json                        # sha256, bytes, OCR, extraction
  session.json                         # aggregate record + alternates + status
clean/<year>/<session_id>.json         # metadata + speaker turns + quality
exports/
  turns.jsonl
  authors.jsonl
  style/{train,validation,test}/<author_id>.txt
  style_manifest.jsonl
  sft/debate_sft.jsonl
  sft/debate_sft_prompt_completion.jsonl
  rag/chunks.jsonl
  rag/memory_chunks.json
  splits.json
  dataset_card.md
  export_stats.json
qa/{discovery_summary,download_failures,export_stats}.json
```

State writes are atomic (temp sibling + fsync + `os.replace`). A `flock` on
`state/corpus.lock` prevents concurrent harvesters. Re-running `download`
skips sittings whose `session.json` and stored file still verify.

## Format selection

Priority: **DOCX > TXT > DOC > PDF**. The store:

1. downloads each candidate to a temporary file;
2. sniffs the real bytes (`%PDF-`, OOXML zip, OLE, UTF-8 text) and refuses
   HTML/JSON error bodies;
3. preview-extracts without OCR and scores text length, Greek-letter ratio and
   speaker-header count;
4. keeps the first accepted candidate, or the best-scoring one flagged
   `needs_review`;
5. records every alternate URL in `session.json`.

PDF fallback uses `pdftotext -raw`, not `-layout`: the official two-column
transcripts interleave lines under `-layout`. The `layout` mode remains the
default for all existing callers outside the corpus pipeline.

## Cleaning and segmentation

`src/core/parliament/corpus/clean.py` and `speakers.py`:

- Unicode NFC, soft-hyphen/zero-width/NBSP cleanup, micro-sign → Greek mu.
- Removes running headers (`ΠΡΑΚΤΙΚΑ ΒΟΥΛΗΣ`, `ΣΥΝΕΔΡΙΑΣΗ ...`), bare page
  numbers, title blocks and the table of contents before the body marker.
- Assembles speaker headers split across extracted lines.
- Parses `ΠΡΟΕΔΡΟΣ`/`ΠΡΟΕΔΡΕΥΩΝ`/`ΑΝΤΙΠΡΟΕΔΡΟΣ`, full uppercase names with
  role/party parentheses, nicknames such as `ΠΑΡΑΣΚΕΥΗ (ΕΥΗ) ...`, and
  collective speakers.
- Attributes generic `ΠΡΟΕΔΡΟΣ` interventions to the most recent named
  presiding officer.
- Separates stage directions (`Χειροκροτήματα`, `Θορυβώδης διακοπή`, ...) into
  `annotations`, and classifies turns as `speech`, `procedural`,
  `interjection` or `vote`.
- Flags sessions (`low_text`, `low_speaker_count`, `low_header_coverage`,
  `toc_residue`, `ocr_skipped`, `format_fallback`, ...) and computes an
  explainable quality score. Flagged sessions are still exported; the
  exporter can filter.

**OCR:** bulk default `--ocr off`. 2013+ is text-native and the Hugging Face
OCR path is currently blocked by HTTP 402; `--ocr auto` attempts it only when
`HF_TOKEN` is set, and `--ocr force` always tries. Scanned pages are recorded
in `metadata.json`/`session.json` as `ocr_skipped_pages` rather than silently
dropped. Two sittings (07/10/2013 and 17/02/2014) publish only a
table-of-contents `.doc`; their PDF alternates are used instead. Those PDFs
have 2 and 1 pages without a text layer, so the pages remain `ocr_skipped`;
both sittings are excluded from the training/RAG exports by the quality
filter.

## Export schemas

### `turns.jsonl`

One row per turn with session metadata, `turn_index`, `segment_type`,
`author_id`, speaker name/raw/role/type, presiding flag, text, SHA-256, char
and word counts, annotations, quality flags, source URL/path/SHA-256 and the
session-level `split`.

### `authors.jsonl`

One row per parsed author: `author_id`, display/normalized name, roles,
speaker types, turn/speech counts, char statistics, session count, first/last
date, split counts and quality flags.

### Style corpus

`style/<split>/<author_id>.txt` contains only that author's substantive
speeches, in chronological order, separated by blank lines. No labels, no
procedural text, no annotations. `style_manifest.jsonl` records path, turns,
chars, SHA-256 and date range.

### SFT

`debate_sft.jsonl` has exactly one assistant message:

```json
{"id": "sft-<session>-t0007",
 "messages": [
   {"role": "system", "content": "Προσομοιώνεις το ύφος του/της ... Απαντάς μόνο με βάση το πλαίσιο."},
   {"role": "user", "content": "ΣΥΝΕΔΡΙΑΣΗ ... ΠΡΟΗΓΟΥΜΕΝΗ ΣΥΖΗΤΗΣΗ: ..."},
   {"role": "assistant", "content": "<target speech>"}],
 "metadata": {"session_id": "...", "author_id": "...", "split": "train", ...}}
```

Context uses only preceding turns, up to 6 turns / 3,000 chars. Targets are
substantive speeches of 200–4,000 chars; duplicates and targets present in
their own prompt are skipped. The companion
`debate_sft_prompt_completion.jsonl` has `prompt`/`completion` fields.

Splits are by **session**, never by turn: default `session` mode assigns 90%
train / 5% validation / 5% test via `sha256(seed:session_id)`; `--split-mode
time` holds out the latest sessions instead.

### RAG

`rag/chunks.jsonl` and `rag/memory_chunks.json` validate as `MemoryChunk`.
`agent_id` is `parliament-plenary` by default; `metadata.speaker_id` filters
by author. `--rag-partition author` uses `speaker:<author_id>` instead.
`topic` is an agenda item or the session title; `stance` is a routing label
(`speech`, `interjection`, `procedural`), not a political-stance judgement.
Chunks are ingestible with
`python scripts/rag_ingest.py --user <uid> --file <corpus-root>/exports/rag/memory_chunks.json --source parliament-plenary`.

## Quality filtering and dedupe

`export` accepts three cleanup filters, recorded under `filters` in
`export_stats.json` and repeated in the dataset card:

- `--exclude-flags low_text,toc_residue,low_speaker_count,low_header_coverage`
  removes flagged sittings from the SFT, style and RAG exports only.
  `turns.jsonl` and `authors.jsonl` keep all sittings, so the full-text corpus
  and its audit trail stay complete.
- `--drop-boilerplate` removes exact normalized texts that recur in more than
  one sitting. These are the chair's formulaic announcements (minutes
  validation, vote counts, session opening), which otherwise surface as
  duplicate SFT targets and RAG chunks.
- `--dedupe-rag` keeps one RAG chunk per normalized text hash.

The 2026-11-20 cleanup run used all three: 136 sittings excluded from
training/RAG, 38 boilerplate texts dropped and 8,259 duplicate RAG chunks
removed. SFT targets and style texts have **zero** cross-split overlaps.

## Leakage audit

`verify --deep` reads `export_stats.json` and fails if a session belongs to
two splits, or if an SFT target key or style text (author + normalized text
hash) appears in more than one split. The informational
`cross_split_long_texts` metric counts every long turn in two splits,
including procedural formulas that never enter a training export; it is not
a failure condition. The pre-cleanup export statistics and dataset card are
preserved in `qa/export_stats_pre_cleanup.json` and
`qa/dataset_card_pre_cleanup.md`.

## Licensing and ethics

The records are public parliamentary transcripts, but this repository contains
no licence granting redistribution. Verify the Hellenic Parliament's terms of
use before publishing raw files or derived datasets. The generated dataset
card repeats this. Style models trained from this corpus must disclose that
their output is simulated and must not present it as the real person's
statement.

## Tests

```bash
pytest -q tests/test_parliament_tools.py
pytest -q tests/test_parliament_corpus_discovery.py
pytest -q tests/test_parliament_corpus_download.py
pytest -q tests/test_parliament_corpus_clean.py
pytest -q tests/test_parliament_corpus_export.py
```

The live E2E script is deliberately outside pytest. A 504/402 is reported as
an environmental skip, never as a successful harvest.
