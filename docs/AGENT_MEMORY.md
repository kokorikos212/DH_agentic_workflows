# Agent Memory — the unit, the library, and the archive

An **agent is a system prompt and a database**. That pair is the unit of
identity everywhere in the studio: the same canonical prompt and the same
archive answer in chat and in an experiment, under every project the agent
appears in. Experiments do not configure memory; they name deliberators, and
each deliberator brings its own record.

This document is the prose half of
[`src/core/agent/identity.py`](../src/core/agent/identity.py),
[`src/core/vault/agents.py`](../src/core/vault/agents.py),
[`src/core/agent/migrate.py`](../src/core/agent/migrate.py) and
[`src/core/rag/ingest.py`](../src/core/rag/ingest.py). For retrieval,
prompt composition and the trace shape, see [RAG.md](RAG.md).

**Contents**

1. [Identity](#1-identity)
2. [Library layout](#2-library-layout)
3. [Resolution order](#3-resolution-order)
4. [Binding notes](#4-binding-notes)
5. [Migrating a project into the library](#5-migrating-a-project-into-the-library)
6. [Ingesting and removing beliefs](#6-ingesting-and-removing-beliefs)
7. [Isolation and locking](#7-isolation-and-locking)
8. [Operating rules](#8-operating-rules)
9. [Reading the chat: citations and telemetry](#9-reading-the-chat-citations-and-telemetry)

---

## 1. Identity

The identity of an agent is the pair `(user_id, agent_id)`. Both strings
become path components, so [`validate_agent_id` /
`validate_user_id`](../src/core/agent/identity.py) refuse — never
normalise — a value that:

- is blank, or longer than 80 characters;
- is `.` or `..`;
- contains `/`, `\`, or NUL.

Refusal is deliberate: a mistyped `../other` must fail before a store
directory is created somewhere it does not belong, and a *silent repair*
would make a prompt editor write to a different agent than it names. The
error names the invalid value and the rule it broke.

`AgentIdError` is a `ValueError`; callers that promise a friendly message
(`AgentPromptError`, `IngestError`) wrap it.

## 2. Library layout

Every user has one agent library under the project root:

```text
data/users/<user_id>/agents/<agent_id>/
├── agent.md                    # canonical record: frontmatter + system prompt
└── rag/
    ├── qdrant/                 # the agent's embedded Qdrant store
    └── stances/<source>.json   # archived stance files, one per ingest source
```

An archive's file name is the source label with anything outside
`[A-Za-z0-9._-]` replaced and a short digest appended, so two distinct
labels can never share one file (`a/b` and `a_b` stay separate).

`agent.md` is the only system prompt the agent has. A project's vault note
may point at it (section 4), but never holds a second copy that could drift.
`rag/qdrant` is reserved for the store; never point `--file` at it.

The library wins over a project note even when both declare the same
`agent_id`. Editing one canonical record therefore edits every project that
casts that agent.

## 3. Resolution order

[`resolve_agent_note(user_id, agent_id, vault_path)`](../src/core/vault/agents.py)
resolves a persona in this order:

1. **Library record** — `agents/<agent_id>/agent.md`. A symlink here is
   refused rather than followed.
2. **Vault note** — a note under `vault_path` that declares the effective
   id (or whose filename is the id), for projects that have not migrated.
3. **Refusal** — `AgentPromptError` naming the canonical path it checked
   and the vault note it looked for, so a typo is distinguishable from a
   missing migration.

`load_agents(vault_path, user_id=...)` projects the vault's cast and then
overlays the library records, so a chat or experiment sees one merged list
where the canonical record wins on id.

## 4. Binding notes

A project that casts a library agent gets a **binding note** in its vault
([`ensure_binding_note`](../src/core/vault/agents.py)):

- frontmatter is copied from the canonical record, including
  `agent_id`, `type: agent-workflow-node`, `model` and `temperature`;
- the body is a pointer, not a prompt:
  `Canonical record: agents/<agent_id>/agent.md`;
- the note is idempotent — an existing binding with the same id is returned
  untouched, and no second note is created;
- a same-name note that declares a **different** `agent_id` is refused, so a
  binding cannot silently repoint a persona;
- an explicit `note_path` must resolve inside the project vault; the
  default binding target is refused if it is a symlink.

The vault therefore renders exactly as before; only the source of truth
moved. `resolve_agent_note` still falls back to the existing note body for
projects that have not been migrated, which is what makes the migration
incremental.

## 5. Migrating a project into the library

One command per user, after stopping the studio:

```bash
venv/bin/python scripts/agents_migrate.py --user Panos \
  --project branching_experiment --project assembly_deliberation \
  --rewrite-bindings
```

What it does, per project:

| Step | Behaviour |
| --- | --- |
| Notes | Copies each agent note into `agents/<id>/agent.md` if absent. A differing canonical record is a **conflict**, not a decision. |
| Bindings | With `--rewrite-bindings`, replaces the migrated note's body with the pointer while preserving its frontmatter. |
| Stances | Reads `<project>/rag/stances/*.json`, stamps `source` as `<project>__<file stem>`, merges by `(agent_id, chunk_id)` into the agent store, and archives the file under the agent's `rag/stances/`. |
| Legacy store | `<project>/rag/qdrant` is left in place and reported under `legacy_stores_left_in_place`; nothing deletes it. |

`--force` overwrites a differing canonical record. Conflicts are always
reported in the JSON result and never resolved by choosing a winner. A
second run is idempotent: with the same content it reports zero copies,
zero conflicts, and unchanged counts.

The JSON result has `ok`, `projects`, `agents_migrated`, `notes_copied`,
`notes_rewritten`, `chunks_ingested` (agent → count), `conflicts`, and
`legacy_stores_left_in_place`. Exit `0` on success, `2` on an error.

## 6. Ingesting and removing beliefs

[`scripts/rag_ingest.py`](../scripts/rag_ingest.py) takes a JSON array of
[`MemoryChunk`](../src/core/rag/schemas.py) objects:

```bash
# merge (default): upsert by (agent_id, chunk_id); other sources stay
venv/bin/python scripts/rag_ingest.py --user Panos \
  --file data/users/Panos/projects/branching_experiment/rag/stances/zoe.json \
  --source zoe-speeches

# replace one agent's whole archive from a file
venv/bin/python scripts/rag_ingest.py --user Panos --file zoe.json \
  --replace-agent zoe_konstantopoulou_agent

# targeted removals require --agent-id
venv/bin/python scripts/rag_ingest.py --user Panos \
  --agent-id zoe_konstantopoulou_agent --remove-source zoe-speeches
venv/bin/python scripts/rag_ingest.py --user Panos \
  --agent-id zoe_konstantopoulou_agent --remove-chunk zoe-01-01
```

- **Merge is the default.** Re-ingesting a source updates its records in
  place and leaves every other source intact. The archive is unioned by
  `chunk_id` with what that source already archived, so a batch never drops
  records another batch contributed.
- **`--replace-agent`** deletes that agent's records and inserts the file's
  records for that agent in one call. It also clears the agent's other
  source archives, because those records no longer exist in the store.
- **Removals are explicit and addressed.** `--remove-source` and
  `--remove-chunk` require `--agent-id`; a target that matches zero records
  refuses with exit `2` instead of reporting a quiet success. A successful
  removal also prunes the archived copies (deleting a file left empty), so
  a later recovery re-ingest cannot resurrect the deleted records. Use them
  instead of deleting `rag/qdrant` while the app is running.
  `--replace-agent` beside a removal is refused rather than silently
  performing only the removal.
- **Validation is complete before a store is touched.** A malformed entry,
  a duplicate `chunk_id` in one file, a blank routing field, or a
  `chunk_id` that could never be cited aborts the whole import.
- Each ingest also archives the submitted records under
  `agents/<id>/rag/stances/<source>.json`. `--project` is accepted for old
  commands and ignored, with a warning: an archive is user-scoped.

`chunk_id` grammar is the citation grammar the chat UI links on:
`[A-Za-z0-9][A-Za-z0-9._:-]{1,79}` — 2–80 characters, starting with a
letter or digit. A record whose id could never be cited would be
retrievable and quotable but invisible as a link, so it is refused at
ingest.

## 7. Isolation and locking

- **One store per agent.** `agent_store_path(user_id, agent_id)` is the only
  address. Every project shares it; no project gets its own copy.
- **The store filters by `agent_id`.** Cross-persona isolation is applied
  inside the vector store, not in the prompt builder, so it holds even for
  identical chunk text.
- **Embedded Qdrant is single-writer.** `get_store` caches one client per
  resolved path inside a process; a CLI run in another process cannot open
  a directory the running studio holds. Stop the studio for ingestion and
  migration (section 8).
- **Failures degrade to traces.** A missing or unreadable store becomes
  `reason="error"` on the turn, not a failed chat or experiment; the agent
  answers from its note and is told the archive could not be checked.
- **A failed count is unknown, not zero.** `memory_count=None` means "not
  counted"; `0` is a counted, genuinely empty archive. The status block
  switches on the reason, never on the count alone, so a broken store is
  never reported to the agent as "no archive".

## 8. Operating rules

- **Stop the studio before ingesting or migrating.** Embedded Qdrant takes
  an exclusive lock on its directory; the CLI reports a lock error while the
  app holds the store open. Stop, run the command, restart.
- **Never delete `rag/qdrant` while the app runs.** The process keeps a
  stale handle. Use `--remove-source`, `--remove-chunk`, or
  `--replace-agent`.
- **A new embedding model means a re-ingest.** The collection's dimension
  is fixed at creation. Stop the app, delete the agent's `rag/qdrant`,
  re-ingest every stance file under the new model.
- **Migrate before rewriting bindings if you need the old prompts.** A
  binding body is a pointer; the canonical record is the prompt.
- **Ids are refused, not repaired.** A rejected `agent_id` is a caller bug;
  fix the caller rather than loosening the validator.

## 9. Reading the chat: citations and telemetry

The interrogation panel shows memory rather than describing it. Both
surfaces read the same `memory_search` traces the turn already streamed;
nothing is re-queried for display.

- **Citations.** An agent may cite a record as `[chunk_id]`. The reply
  renders an id as a chip only when that turn's trace actually returned
  the chunk; the chip opens the stored record (topic, stance, metadata,
  full text, score) on hover or focus. An id the trace never returned
  stays literal text and is counted under the reply as "N citations not
  found in this turn's records" — a fabricated citation is never dressed
  as a verified one.
- **Per-reply cell.** A collapsed `Memory · N searches · M records`
  summary expands to one row per search: `AUTOMATIC` or `TOOL`, the
  query, the decision (`retrieved`, `low-relevance`, `no-relevant-memory`,
  `low-token-capital`, `no-archive`, `error`), records available,
  elapsed ms, token capital, and the returned chunks with their scores.
  A retrieval failure is a visible line, not a silent empty cell.
- **Session dock.** The panel's `Memory telemetry` dock aggregates every
  trace in the conversation — including a peer agent's card — so the
  agent's searches are inspectable after the turn, not only while it
  streams.

The decision vocabulary and the trace shape are defined in
[RAG.md](RAG.md). `memory_count=None` reads as "not counted"; `0` means a
counted, empty archive.

### Verifying the surface

`scripts/prove_memory_ui.py` is the end-to-end proof. It seeds a temp
project root with four vault notes (`zoe_proof`, its peer `peer_proof`,
the archive-less `solo_proof`, and the unreadable-archive
`broken_proof`), ingests two stance files through
`scripts/rag_ingest.py`, and starts two real apps, each against its own
loopback OpenAI-compatible server: one with memory enabled and one with
`TALOS_RAG_ENABLED=false`. The enabled server scripts a whole turn over
real HTTP — two tool calls in one round (`search_persona_memory` and
`send_message_to_agent`), a non-streamed peer reply, then the caller's
reply split across two gated frames so a citation arrives mid-`[id]`.
Driving the built proof page (`frontend/proof/memory-proof.html`) in
headless Chrome over CDP, the run asserts the cited turn (chip, popover,
trace cells, dock, peer card, split citation, record text rendered
inert, quote scroll geometry, popover lifetime), a no-archive turn, an
unreadable-archive turn (a plain file sits where that agent's Qdrant
directory belongs, so opening it raises and the header says "retrieval
failed"), and a disabled turn, and checks the provider-call counters so
a turn that silently never ran cannot pass. It writes six screenshots
under `artifacts/memory-proof/`
(`01`–`06`; the once-off live-studio shot `04-real-studio-zoe.png` is
kept) and prints
`{"ok": true, "checks": [...]}`; a failed check exits non-zero. Build
the frontend first (`cd frontend && npm run build`).
