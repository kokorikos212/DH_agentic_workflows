# European Parliament ingestion into persona memory

This layer lets an operator ask for an MEP's European Parliament record and
makes the resulting speeches immediately retrievable through the existing
persona-memory path (`search_persona_memory`, Studio chat, experiment
retrieval). It works for **brand-new speakers**, not only people already in
the local roster. The raw/cache files and persona cards live in a research
project; the vectors are written to both the project store and the per-agent
store the Studio already reads.

```
chat-gini / MCP client
  └─ search_europarl_meps(name)
       └─ EP Open Data API v2 /meps  (cached meps.json)
  └─ ingest_europarl_speaker(name-or-id, person_id, project_dir?, dates…)
       ├─ GET /speeches?person-id=…&sitting-date=…&sitting-date-end=…
       ├─ GET /speeches/{activity_id}?include-output=xml_fragment&language=…
       ├─ normalize the human/Greek name -> <latin_snake>_agent
       ├─ sentence-window chunks (160/30/35 words) -> epar-…-cNNN
       ├─ <project>/raw/europarl/<agent_id>.jsonl
       ├─ <project>/personas/<agent_id>.md / .json
       ├─ <project>/rag/qdrant                    (project vectors)
       ├─ <user>/agents/<agent_id>/agent.md       (agent selector)
       └─ <user>/agents/<agent_id>/rag/qdrant     (searchable memory)
```

## Why the client does not use the API snippet literally

The v2 API is an OpenAPI service at
<https://data.europarl.europa.eu/api/v2/>. Two details differ from a naive
integration:

- The list endpoint is `/speeches`; the meaningful text is **not** in the list
  record. A detail request uses the activity id (for example
  `MTG-PL-2021-09-14-OTH-20860000`), not the full ELI event URI, and asks for
  `include-output=xml_fragment`. The client extracts the text from
  `api:xmlFragment`.
- The date-range parameters are `sitting-date` and `sitting-date-end`
  (inclusive), not `sitting-date-start`. The language filter is
  `original-language`; the detail language is `language`. The client requests
  one detail language at a time: `prefer_language` (default Greek) is tried
  first, then the speech's original language and English, so a preferred
  translation never drops an English-delivered intervention.

The API returns only the 9th and 10th parliamentary terms for speeches. An
8th-term record must come from the Parliament's CRE verbatim archives, which
is a separate source and is **not** silently merged into this path. See
`scripts/ingest_europarl_androulakis.py` for that archival harvest.

## Tools

| Tool | Arguments | Result |
|---|---|---|
| `search_europarl_meps` | `name_query`, `limit=10`, `project_dir=""`, `refresh=false` | JSON candidates: `person_id`, label, Latin/Greek name fields, EP source URL. The MEP list is cached for 24 hours in `data/cache/europarl/meps.json` or `<project_dir>/raw/europarl/meps.json`; `refresh` re-queries it. |
| `ingest_europarl_speaker` | `agent_id`, `person_id`, `project_dir=""`, `date_start=""`, `date_end=""`, `original_language=""`, `prefer_language="el"`, `display_name=""`, `user_id=""`, `refresh=false`, `max_speeches=0`, `batch_size=64`, `index_for_search=true` | Accepts a Greek/human name as `agent_id` and normalizes it. Returns `agent_id`, `display_name`, `speeches_downloaded`, `chunks_indexed`, `oldest_date`, `newest_date`, `searchable`, project/per-agent stores, persona paths and `search_indexed`. A locked per-agent store returns `staged`/`next_command`. |

Both tools append to `logs/operator_audit.jsonl` like the other operator
tools. Paths are confined to the repository by the MCP server.

### Platform agent / gini-chat (`/api/agent`)

The Studio's general platform agent does not use the MCP persona bridge; it
dispatches through `src/core/agent/registry.py`. Two wrappers are registered
there as well, so the same workflow works from the ordinary gini-chat:

| Tool | Arguments | Context |
|---|---|---|
| `search_europarl_meps` | `name_query`, `limit=10`, `refresh=false` | Uses the caller's project for the MEP cache under `raw/europarl/`. |
| `ingest_europarl_speaker` | `agent_id`, `person_id`, `date_start=""`, `date_end=""`, `original_language=""`, `prefer_language="el"`, `display_name=""`, `max_speeches=0`, `refresh=false`, `index_for_search=true` | Uses the caller's user as the agent-library owner and the caller's project for raw files, persona cards and the project store. A Greek/human `agent_id` is normalized automatically. `index_for_search` appends each full speech (before chunking) to the Screen-2 FTS catalogue. |

After a successful ingest, the platform agent verifies with the existing
`search_persona_memory` registry tool. The system prompt explicitly tells it
to report `epar-*` chunk ids, `chamber`, `party` and `sitting_date` and to
never claim searchability while a result is `staged`.

The registry and the platform-agent system prompt are loaded at Studio start.
Restart the Studio after deploying these tools; otherwise the running process
keeps its old tool list and prompt.

### Verification command

`scripts/query_persona_memory.py` is the read-only equivalent of the bound
`search_persona_memory` tool. It opens the same per-agent store, applies the
same filters and prints chunk ids, scores and provenance:

```bash
venv/bin/python scripts/query_persona_memory.py \
  --user Panos --agent nikolaos_androulakis_agent \
  --query 'Eastern Mediterranean and EU civil protection' --top-k 5
```

### Chat-gini workflow

`data/users/Panos/agents/chat_gini/agent.md` instructs the operator to:

1. **not** call `experiment_agent_search` first: a new speaker is expected to
   be absent from the local roster,
2. resolve the name with `search_europarl_meps` and proceed on one clear
   candidate,
3. pass the user's Greek/human name directly as `agent_id`; never demand an
   ASCII reformat or a project path, and never re-ask a parameter the user
   already supplied,
4. run `ingest_europarl_speaker` with `prefer_language="el"` (default) and
   `display_name` set to the original name; leave `original_language` blank
   so English-delivered speeches are included,
5. if `staged` is true, tell the researcher to stop the Studio and run the
   returned `next_command`,
6. verify with a real memory query and report the returned `epar-*` chunk ids,
   `sitting_date`, `oldest_date`, `newest_date` and `chunks_indexed` values,
7. never cite counts, dates or ids that a tool did not return in this session.

## Storage and isolation

- **Raw export:**
  `<project_dir>/raw/europarl/<agent_id>.jsonl` — the records selected for the
  requested date window.
- **Reusable API cache:**
  `<agent_id>_cache.jsonl` plus `<agent_id>_cache.meta.json` (covered date
  range, person id, fetch time). Keeping it separate means a date-scoped
  re-ingest cannot truncate the records fetched for a wider window.
- **Project persona cards:**
  `<project_dir>/personas/<agent_id>.md` (YAML frontmatter with `agent_id`,
  `display_name`, `ep_person_id`, `chamber`, `speech_count`, `date_range`,
  `persona_anchor`) and `<agent_id>.json` provenance inventory.
- **Canonical persona card:**
  `<root>/data/users/<user_id>/agents/<agent_id>/agent.md`, so a brand-new
  speaker appears in the Studio agent selector. A curated card from another
  corpus is never rewritten; an EP-generated card is updated on later
  ingests.
- **Project store:**
  `<project_dir>/rag/qdrant`, the project-scoped embedded collection.
- **Searchable store:**
  `<root>/data/users/<user_id>/agents/<agent_id>/rag/qdrant`, the existing
  per-agent embedded Qdrant collection. This is what `search_persona_memory`
  and the Studio read.
- **Screen-2 search rows:**
  `data/parliament_corpus/search/europarl_speeches.jsonl` is the durable
  full-speech export; one row per speech is upserted into `catalog.sqlite`
  as `chamber="European Parliament"`. The Search tab exposes a Chamber
  filter and EP result badges. RAG chunks remain in Qdrant only.
- **Stance recovery archives:**
  both stores keep `rag/stances/europarl-api-v2.json`.
- Qdrant chunk ids are stable: `epar-YYYYMMDD-<hash>-c<idx>`. Screen-2 uses
  one full-speech row with `<speech_id>-full`; re-running the same ingest
  replaces that row instead of duplicating a speech.

## Name normalization

`normalize_agent_id` transliterates Greek (ISO 843-style), lowercases and
replaces non-alphanumeric runs with `_`, then appends `_agent` when absent:

| Input | Normalized |
|---|---|
| `Αφροδίτη Λατινοπούλου` | `afroditi_latinopoulou_agent` |
| `Afroditi Latinopoulou` | `afroditi_latinopoulou_agent` |
| `nikolaos_androulakis_agent` | unchanged |

The original string is preserved as `display_name` on both persona cards.
`prefer_language="el"` selects Greek text when the API provides it, then falls
back to the original language and English. It is independent of
`original_language`: leaving the latter blank includes all speeches, including
those delivered in English.

The `project_dir` must be under `data/users/<user>/` for automatic owner
resolution, for example
`data/users/Panos/projects/ep_pilot_test`. Otherwise pass `user_id`
explicitly. A bare `data/projects/...` directory is a valid cache location but
does not identify an agent-library owner.

## Lock safety

Embedded Qdrant is single-writer. Before writing, the ingest checks the
target store's `.lock` with a non-blocking `flock` probe. If the store is
open in another process, it writes the prepared `MemoryChunk` records to:

```
<project_dir>/raw/europarl/<agent_id>_staged.jsonl
```

and returns a command such as:

```bash
venv/bin/python scripts/ingest_europarl_staged.py \
  --user Panos --agent nikolaos_androulakis_agent \
  --chunks data/users/Panos/projects/ep_pilot_test/raw/europarl/nikolaos_androulakis_agent_staged.jsonl
```

Stop the Studio (or close the chat that holds that agent's store), run the
command, then verify. The staging CLI also refuses a still-locked store; it
never opens Qdrant behind a live writer.

The probe is **per store**, not a blanket "port 7860 is up" check: a new
agent's store can be ingested while the Studio runs, because no other process
holds that directory.

## Normalization

- Dates must be strict `YYYY-MM-DD`; undated records and procedural chair
  activities (`MEETING_NAME_CHAIR`, `PROCEEDING_ACTIVITY`) are dropped.
- Text comes from the XML fragment's `<blockContainer>` paragraphs; the
  `<from>` header is provenance only.
- `chamber="European Parliament"`, `sitting_date`, `session_date`,
  `session_id`, `debate_title`, `ep_person_id`, `speaker_name`,
  `speaker_role="MEP"`, `party`, `political_party`, `speaker_party`,
  `source="europarl-api-v2"`, `source_url` and `activity_id` are stored on
  every chunk.
- Chunking defaults match the existing RAG path: 160 target words, 30 words
  of sentence overlap, 35-word minimum, 200-word ceiling. A speaker/date/
  debate prefix is indexed with the passage; metadata is filtered but not
  embedded.
- Embedding defaults to `BAAI/bge-m3` (1024-d) and collection
  `persona_memory`, read from `TALOS_RAG_*` (the project `.env` is exported by
  `app.py` and by the staging CLI). A store built with another model is
  refused by the existing dimension guard rather than silently mixed.

## Pilot

The live pilot used:

- `person_id=125110` (Nikos Androulakis),
- `agent_id=nikolaos_androulakis_agent` — the existing **live** persona. The
  illustrative name in the original request (`nikos_androulakis_agent`) is the
  separate isolated cutoff agent, not the live library id. A new live
  `nikos_androulakis_agent` would be a duplicate persona, so the pilot used
  the canonical live id.
- `project_dir=data/users/Panos/projects/ep_pilot_test` rather than a bare
  `data/projects/ep_pilot_test`: the `data/users/<user>/` component is what
  makes the agent-library owner inferable and keeps the project inside the
  Studio's user sandbox.
- `date_end=2023-05-09`.

Result: 13 dated speeches (2021-09-14 through 2023-03-30), 34 chunks, all
Greek (`original_language=el`), merged into the per-agent store. A query for
`Eastern Mediterranean and EU civil protection` returns `used=True` with
`epar-*` chunks carrying `chamber="European Parliament"`, `sitting_date`, and
`party="S&D"`.

### Brand-new speaker pilot: Afroditi Latinopoulou

- `person_id=256954` (`Afroditi LATINOPOULOU`, Greek official name
  `Αφροδίτη Λατινοπούλου`)
- input `agent_id="Αφροδίτη Λατινοπούλου"` → normalized
  `afroditi_latinopoulou_agent`
- `project_dir=data/users/Panos/projects/ep_latinopoulou_pilot`
- no date bounds, `prefer_language="el"`

Result: **47 dated speeches** (2024-10-07 through 2026-11-24), **86 chunks**,
both project and per-agent stores populated, `searchable=true`, no staging.
The project and canonical persona cards were created; a later full ingest
updated the EP-generated canonical card from the 2-speech sample to
`speech_count: 47`.

The live gini-chat run took the Greek name directly, did **not** call
`experiment_agent_search`, did **not** ask for an ASCII id or project path,
and executed `search_europarl_meps` → `ingest_europarl_speaker` →
`search_persona_memory` in one turn. The same run now indexes **47 full speeches** (not 86 RAG chunks)
in the Screen-2 catalogue; `POST /api/search/speeches` with
`filters.chamber="European Parliament"` returns her border/migration
speeches alongside the Hellenic record. The retrieval returned three visible
border-security chunks (`epar-20241009-d6813e15-c002`, `-c001`, and
`epar-20241007-67480c98-c001`) with `chamber="European Parliament"`,
`party="PfE"`, and their sitting dates.

## Tests

```bash
venv/bin/python -m pytest -q \
  tests/test_europarl_client.py tests/test_europarl_ingest.py \
  tests/test_europarl_agent_tools.py tests/test_europarl_search_index.py \
  tests/test_mcp_operator.py tests/test_mcp_bridge.py
```

The client/MCP tests use `httpx.MockTransport`, a fake store and a fake lock;
the brand-new-speaker test uses a temporary MiniLM store to verify both
Qdrant directories, both persona cards and retrieval through
`search_persona_memory` without network access. `tests/test_europarl_search_index.py`
builds a temporary Screen-2 catalogue, indexes full EP speeches
idempotently, and checks the chamber filter, facets, full-text detail and
service response.

## Sources and limits

- European Parliament Open Data API v2:
  <https://data.europarl.europa.eu/api/v2/>
- EP Open Data portal: <https://data.europarl.europa.eu/>
- EP Open Data reuse is governed by the Parliament's published terms; keep
  the `source_url` and `activity_id` provenance on every chunk.

Known limits:

- `/speeches` covers the 9th and 10th terms; older records need CRE archives.
- Written statements and vote explanations are stored when the API returns
  them; a missing record is not inferred from another source.
- The API is rate-limited to 500 requests / 5 minutes per endpoint. The client
  spaces requests (`0.65s`), retries 429/503, and caches both the MEP list and
  speech records.
- Party metadata is the group named in the speech's `<organization>` header or
  the MEP's EP record; it is not a time-resolved party-history table.
- The API's English debate titles are stored for readability; the speech text
  remains in its original language.
