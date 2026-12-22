# Parliamentary Corpus Search (Phase 1)

The **Research Workbench** screen exposes a corpus-wide search over the
cleaned parliamentary record. Phase 1 is a deterministic lexical index:
SQLite FTS5 over accent-folded Greek text, with curated concept expansion
and speech-level result grouping. The same API contract is ready for a
dense/reranked Phase 2 index behind it.

## Build the index

The source is the quality-filtered, deduplicated Hellenic RAG export:

```text
data/parliament_corpus/exports/rag/chunks.jsonl   # Hellenic chunks
data/parliament_corpus/search/europarl_speeches.jsonl  # full ingested EP speeches
```

Build once, or after a corpus refresh:

```bash
venv/bin/python scripts/build_parliament_search_index.py --force
```

The EP export is optional; pass `--europarl-speeches PATH` to use another
location, or omit it when building a Hellenic-only catalogue. The builder
writes:

```text
data/parliament_corpus/search/catalog.sqlite
```

It is an offline, atomic build: rows land in a temporary sibling file and
replace the live catalogue only after the FTS index has been populated.
The current live build produces **395,442 index rows / 194,059 speeches**:
395,395 Hellenic passages plus **47 full European Parliament speeches** from
the Afroditi Latinopoulou ingest. EP rows are one document per speech; the
RAG chunks remain in Qdrant persona memory only.

EP ingests append to the live catalogue incrementally and idempotently; the
durable `europarl_speeches.jsonl` is what makes a later full rebuild
preserve them. An older catalogue without the `chamber`/`source` columns is migrated
in place:

```bash
venv/bin/python scripts/migrate_parliament_search_index.py
```

An older deployment that already indexed EP **RAG chunks** must be reset and
re-ingested once; the current ingest replaces those rows with one full-speech
row per speech (`<speech_id>-full`). The existing live catalogue was migrated
this way for the 47 Latinopoulou speeches.
The read-only API opens the catalogue per request; rebuilding does not
require stopping the server, though restarting is the simplest way to make
sure a long-lived process sees the new file.

## Greek folding and concepts

Search text and queries are NFD-decomposed, accent-stripped, case-folded,
and final sigma is normalised (`ς` → `σ`). The FTS query uses token/prefix
expressions, never `LIKE` substrings:

- `σεξ*` matches `σεξ` and `σεξουαλικός` but **not** `προσέξτε`;
- `μεταναστ*` matches the accented surface forms after folding;
- `προσφυγ*` still covers the ambiguous legal word `προσφυγή` as well as
  `πρόσφυγες`; a lemma-aware index is the next refinement.

The curated concepts live in `src/core/search/concepts.py`. Add vocabulary
there rather than teaching the UI about Greek morphology. For an arbitrary
English topic outside the curated set, the service can ask the configured
chat model for a short Greek vocabulary (cached, with a deterministic
fallback); set `TALOS_SEARCH_LLM_EXPAND=0` to disable that call.

Snippets carry `highlights` ranges relative to the returned text, and the
speech detail endpoint accepts repeated `terms` parameters to return the
same ranges over the full speech. The UI renders both as `<mark>` spans.

## Query contract

`POST /api/search/speeches`

```json
{
  "user_id": "Panos",
  "project_id": "agent_database",
  "query": "violence",
  "concepts": ["violence"],
  "mode": "any",
  "filters": {
    "date_from": "2013-01-01",
    "date_to": "2026-11-19",
    "speaker_id": "",
    "party": "",
    "chamber": "",
    "include_presiding": false
  },
  "limit": 20,
  "offset": 0
}
```

- `mode: "all"` returns speeches that match **every** concept; the
  intersection is computed over the full matching speech-id sets, not over
  the top passages of each concept.
- `mode: "any"` returns the union and reports which concept matched.
- Results are grouped by `(speech_id)`; Hellenic rows are keyed by
  `(session_id, turn_index)`, EP rows use the unique `epar-<activity>` id.
- `filters.chamber` is `Hellenic Parliament`, `European Parliament`, or
  empty for both.
- The response includes per-concept and intersection counts, snippets,
  speaker/session provenance, source URLs, `chamber`, and index statistics.

Other routes:

- `GET /api/search/speeches/{speech_id}?terms=...` — full turn, neighbouring
  turns and full-text match ranges.
- `POST /api/search/similar` — lexical "more like this" for a selected speech.
- `GET /api/search/status` — readiness, build time, chunk/speech counts.
- `GET /api/search/facets` — year, speaker, party and chamber facets.

## Frontend

The second screen has three tabs: **Research Workbench**, **Ingestion**, and
**User Database Files**. The workbench's **Ingest** button switches to the
Ingestion tab rather than opening a competing modal.

- **Ingestion** — the old ingestion deck as a first-class tab: YouTube /
  stream download, audio speech upload and Whisper transcription,
  document/PDF scan with OCR, channel harvesting, key vault, staged
  transcript hand-off to the Studio and harvested-audio downloads.
- **Template query** — the workbench opens with **Gender and Immigration**
  already selected and populated from the cached retrieval response instead of
  an empty result pane. The cache lives at
  `data/cache/workbench/gender-and-immigration.json` and is invalidated
  automatically when the search catalogue changes.
- **Unified parameter bar** — query, scope (`Hybrid`, `Slice`, `Speech`,
  `Agent`), a **Match** selector (`All terms` = AND across the resolved
  concepts, `Any term` = OR), comma-separated agent ids, **Search corpus**
  returning up to **50** speeches, an optional **Analyze** pass, structured
  **Use in Studio**, export menu, filters and Ingest. Multi-concept queries
  are separated with commas or `and`/`or` (Greek `και`/`ή`), and `All terms`
  also splits a short two-to-four-word query (`βία μετανάστες`) into separate
  required concepts unless it is a curated phrase or a natural-language
  question. Retrieval never
  runs NER/stylometry by itself: `analyze` is false until the operator presses
  **Analyze** (or `Analyze working set` in the left pane).
- **Left pane** — retrieved-speech summaries with speaker/date/chamber,
  source badges and per-speech entity counts. The Stylometry / Extracted
  Entities inspector (55/45 default, drag-resizable) appears only after the
  optional analysis pass, and that pass analyses **only the selected
  speech**: selecting another result while analysis is on re-runs the pass
  for that record. Retrieval-only mode leaves the result list at full height
  with a compact Analyze bar.
- **Query breakdown** — the resolved concepts are shown as coloured chips
  with their basic expanded terms and match counts (for example
  `Violence 11854 · βια, βιαιοπραγ, βιασμ, κακοποιησ, ενδοοικογενει`).
  Result previews carry the same colour for the matching concept and mark
  the basic terms inside the snippet, so the retrieval basis is visible
  before opening the full text.
- **Right pane** — the transcript reader: sticky speech navigation,
  retrieval-term `<mark>` highlights based on the expanded FTS concept terms
  (not merely the raw query), the 16px density minimap, click/drag scrubbing,
  a **Cite** button that names the complete deliberation record
  (`speaker · Record: title · date · source`), and optional NER marks/filters
  once analysis runs. The export menu offers the complete active speech as
  `.txt`, citation-headed `.md`, and the full parliamentary record as `.odt`
  (speaker, record title/id, sitting date, chamber, source URL and the
  complete speech), in addition to the JSON bundle and optional
  entity/stylometry CSVs.
- **Floating Agentic Terminal** — the shared `Main Session` chat is opened
  from the header button or the bottom-right launcher. It is a draggable,
  edge-resizable floating window (maximizable to the viewport) and does not
  reserve page height. Each turn receives the active screen, query, scope,
  active speech id, selected agent ids and entity filter as UI context.
- Layout state persists in `localStorage["talos.workbench.layout.v2"]`;
  `talos.gini.mainSession.v1` stores the shared session id. The Screen-2 workspace
  stays mounted while the operator visits the graph or workflow screens, so
  the query, results, selected speech and analysis are still there on return.
  Stylometry headers and metric/speaker columns are sticky; entity rows
  scroll the transcript to the matching `<mark>`.
- **User Database Files** — read-only browser over
  `data/users/<user>/`, with text preview and downloads.

The live API is used automatically. If the index is missing or the API is
unavailable, the screen reports the error directly; it does not substitute
sample records.

## NER and stylometry

`src/core/parliament/nlp_analyzer.py` is the shared analysis surface for the
workbench, the platform agent and the MCP server. It recognises five entity
classes — `PER`, `ORG`, `LOC`, `LAW`, `NUM` — with a hybrid extractor:

- stanza NER supplies statistical PER/ORG/LOC spans when the model for the
  detected language is installed; set `TALOS_STANZA_NER_ENABLED=0` (or the
  shared `TALOS_STANZA_ENABLED=0`) to force the deterministic path;
- a curated Greek/English pattern and lexicon layer supplies LAW/NUM spans
  and covers the fallback path (a missing model never fails a request);
  Greek Title-Case runs are tokenized once and classified against
  accent-stripped `ORG_HEAD_STEMS` / `PARTY_STEMS` / `GEO_STEMS`, so inflected
  ministry, party and institution names do not fall through to `PER`;
- overlapping spans resolve deterministically, preferring the longer span
  and then `LAW > ORG > PER > LOC > NUM`.

Annotated HTML escapes every slice of speech text with `html.escape`; the
only emitted markup is the entity `<mark>`. The React panel therefore injects
the server-rendered string without exposing speech text as markup.

Stylometry reuses the mined deterministic metrics (`mean_sentence_words`,
question/exclamation rates, citation, axiom, anecdote, subordination,
emotional, concession, confrontation and conditional densities). When a
persona card has `mining_provenance.metrics`, the table shows the slice
value, the mined baseline and the delta; otherwise the baseline columns are
empty rather than fabricated and each cell carries
`baseline_scope: "none"`. The UI renders a missing delta as `Δ —`, never
`+0.00`. English-only slices additionally report lemma type-token ratio,
lemma MTLD and a regex subordination rate.

REST endpoints:

| Endpoint | Body | Result |
|---|---|---|
| `GET /api/nlp/workbench/template` | — | cached starter query (`Gender and Immigration`) for the Research Workbench; computes and saves `data/cache/workbench/gender-and-immigration.json` when absent or stale |
| `POST /api/nlp/query-and-analyze` | `query`, `scope` (`hybrid/slice/speech/agent`), `mode` (`all/any`), `agent_ids`, `filters`, `top_k`, `limit` (max 50), `active_speech_id`, `analyze?`, `analyze_speech_ids?` | retrieval summaries + expanded highlight terms; AND/OR concept matching; entity counts/stylometry only for the requested `analyze_speech_ids` when `analyze` is true |
| `POST /api/nlp/hydrate` | `speech_id`, `query?`, `agent_id?`, `terms?`, `analyze?` | full transcript for one summary row, marked with the supplied retrieval terms; NER marks only when `analyze` is true |
| `POST /api/nlp/export/odt` | `user_id`, `project_id`, `speech_id`, `query?`, `agent_id?` | complete parliamentary record as an ODT attachment with record title/id, speaker, date, chamber, source URL and full speech |
| `POST /api/search/nlp/inspect` | `speech_ids`, `agent_id?` | compatibility bundle for explicit Screen-2 rows |
| `POST /api/search/nlp/slice` | `agent_id`, `query`, `top_k?` | compatibility bundle for one persona's retrieved topic slice |
| `POST /api/search/nlp/compare` | `agent_ids`, `topic_query`, `top_k?` | compatibility comparison across speakers |

Agent tools (`ToolRegistry`) and MCP tools expose the same operations as
`inspect_speech_nlp`, `analyze_query_slice_nlp` and `compare_speakers_nlp`.
`search_parliament_speeches` adds the Research Workbench retrieval itself to
Chat-Gini: it accepts a topic, a politician name or speaker filter, the same
date/chamber/party filters and `all`/`any` concept matching, and returns the
ranked `speech_id` values those analysis tools consume. The hierarchical
`chat_gini` supervisor routes analyst turns to `gini_chat_analyst`; curator
and experimenter specialists have their own allowlists. See
`src/core/agent/subagent_registry.py`.

`scripts/export_nlp_bundle.py` writes the same three browser downloads
(`talos-nlp-bundle.json`, `talos-entities.csv`, `talos-stylometry.csv`) from
explicit speech ids or a persona topic slice, which is useful for CI and
offline review.

## Current limits / next phase

- No dense vectors yet; lexical recall is strongest for the curated
  concepts and exact Greek terms. A dense index can be fused behind
  `src/core/search/service.py` without changing the frontend.
- Party metadata is sparse in the Hellenic source; EP party labels come from
  the speech header (`PfE`, `S&D`, …) and are not a full time-resolved party
  history.
- `προσφυγή` (legal appeal) and `πρόσφυγες` (refugees) need lemma-level
  disambiguation for a cleaner immigration filter.
- The UI currently shows the first page of results; the API accepts
  `limit`/`offset` for a later "load more" control.

## European Parliament rows

An EP ingest (`ingest_europarl_speaker`) writes each normalized full speech to
`data/parliament_corpus/search/europarl_speeches.jsonl` and appends one
full-speech row per speech to `catalog.sqlite`; repeated ingests replace the
same speech row rather than adding RAG chunks. The rows carry
`chamber="European Parliament"` and the complete speech text, `sitting_date`, `speaker_name`, `party`,
`debate_title`, `source_url` and a unique `speech_id`. Screen 2's Chamber filter can then select EP, Hellenic, or both. The
agent-memory Qdrant stores are written by the same ingest and remain
chunk-based for persona retrieval; Screen 2 indexes the unchunked speech
text.

## Party affiliation

Political party is not present in most original speaker headers, so it is
enriched from public member records:

- [`greparl` `all_members_activity.csv`](https://doi.org/10.5281/zenodo.7005201)
  — per-term member intervals, 1989–2020, CC BY 4.0;
- [`ParlaMint-GR 4.1`](https://hdl.handle.net/11356/1912)
  `ParlaMint-GR-listPerson.xml` — party affiliations with dates, 2015–2022,
  CC BY 4.0;
- the current K' period composition from the
  [Hellenic Parliament](https://www.hellenicparliament.gr/Organosi-kai-Leitourgia/Koinovouleftikes-Omades/Synthesi-K-Periodou/)
  (`data/parliament_corpus/external/k_period_members.csv`) for 2023 onward.

Build the affiliation table, then rebuild the search index:

```bash
venv/bin/python scripts/build_party_affiliations.py
venv/bin/python scripts/build_parliament_search_index.py --force
```

The current build assigns a party to **356,454 of 395,395 passages (90.2%)**
and to **170,994 speeches**. The API response includes `speaker.party_id`,
`speaker.party` and `facets.parties`; the request filter is
`filters.party` (for example `"nd"` or `"syriza"`).

Attribution is time-aware for the 2013–2022 records. The current K' term uses
the latest published composition, so speeches by MPs who later changed
parliamentary group can carry their latest party; treat 2023+ party labels as
the latest known group rather than a minute-by-minute historical record.
