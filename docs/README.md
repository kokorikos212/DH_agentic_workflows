# Talos Discourse Graph Studio

Full-stack discourse extraction engine for democratic deliberation: multimodal
ingestion → RDF knowledge graphs → SPARQL diagnostics → vocabulary divergence
analytics.

The presentation layer is a React SPA (`frontend/src/App.tsx`) served by a
FastAPI backend (`app.py`) that wires two engines, vendored into `engines/`
(see [VENDORED.md](VENDORED.md) for what was copied and the two local
patches):

- **Digital_Humanities** — ontology & deliberative analytics core: auth
  enclave, key vault, sandboxed ingestion, agentic pipeline (Invariants I–V),
  PyVis Talos visualizer, in-memory SPARQL engine, health diagnostics,
  corpus-divergence statistics.
- **yt-media-pipeline** — multimodal ingestion: AudioDownloader stream
  harvester, Whisper ASR, SQL persistence (per-project `databases/`).

## Layout

Four top-level concerns, one directory each: the SPA, the backend, the
out-of-band scripts, and the tests. Nothing else belongs at the root.

```
app.py                  FastAPI bootstrap only: logging, backend package load,
                        engine path binding, router mounting, /lib + dist/
frontend/               the React SPA and its whole toolchain
  src/App.tsx             the SPA entry (AI Studio export)
  src/components/         SPA components (login gate, logging page)
  src/api.ts              the typed client for every /api endpoint
  package.json, tsconfig.json, vite.config.ts
src/                    the Python backend package (loaded as `talos_src`)
  app-facing:
  routers/                REST routers: auth, ingest, discourse, terminal, agent
  paths.py                where the vendored engines are + engine path binding
  audio.py                re-export shim → `core.audio` (engines/yt-media-pipeline)
  core/                   the domain, engine-independent
    discourse_graph/        corpus → RDF → invariants → render → metrics
    ingestion/              acquisition, staging, jobs, persistence
    agent/                  tool registry + one module per capability
scripts/                out-of-band entry points (never imported by app.py)
  e2e_pipeline.py         Phase-3 end-to-end (audio → ASR → TTL → canvas)
  verify_backend_imports.py  Phase-1 import & render checks
  cli.py, harness_cli.py  vendored copies of yt-media-pipeline's CLIs
engines/                vendored runtime closure of both engines (see VENDORED.md)
  Digital_Humanities/     src/ + assets/precomputed
  yt-media-pipeline/      core/ agent/ config/ analytics/ exporters/ skills.md data/
  legacy/                 retired entry points — see scripts/legacy/README.md
tests/                  offline pytest suite (408 passing, 13 skipped)
dist/                   the built SPA that app.py serves at "/" (git-ignored)
docs/                   documentation: this file, EXPLAINABILITY_GRAPH.md
graphify-out/           project knowledge graph (graph.html, GRAPH_REPORT.md)
```

`src/core/discourse_graph/` is documented separately and in depth — see
[docs/EXPLAINABILITY_GRAPH.md](EXPLAINABILITY_GRAPH.md) for the transcript →
triples lifecycle, the Invariant Specification Table, and the SPARQL metrics
dictionary.

### Why the backend package is called `talos_src`

The backend lives in `src/`, but on `sys.path` the name `src` belongs to
Digital_Humanities, whose modules use absolute `from src.*` imports. `app.py`
therefore loads this repository's package under the alias `talos_src`, by file
path, before it binds the engine roots. Inside the package, modules import each
other *relatively* and reach the engines through their bound names
(`from src.config import …`, `from core.audio import …`).

Two consequences worth knowing before editing:

- `from src.core.discourse_graph import …` **cannot work** — that resolves into
  Digital_Humanities. Use `from talos_src.core.discourse_graph import …`, or a
  relative import from inside the package.
- Anything that imports the backend outside `app.py` — `tests/conftest.py`, the
  scripts — must repeat the bootstrap. `tests/conftest.py` does; the scripts
  that need it explain why in their header.

The engines are vendored at `engines/Digital_Humanities` and
`engines/yt-media-pipeline`, resolved by [src/paths.py](../src/paths.py) and
bound by `bind_engine_paths()`, which `app.py` calls and is the single
definition of that binding. That function also exports `TALOS_PROJECT_ROOT`,
which is what makes the engines read and write their `data/`, `output/`, `db/`,
`downloads/` and `.env` **here** rather than inside the vendored tree — so this
repository is the data owner even though the engines are the ones with the
sandbox and database code. See [VENDORED.md](VENDORED.md).

## Local setup

```bash
# 1. Create the venv (system python — NOT conda's python3)
/usr/bin/python3 -m venv --without-pip venv
venv/bin/python /tmp/get-pip.py            # or: python -m venv venv if ensurepip works

# 2. CPU-only torch first, then the pinned stack
venv/bin/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
venv/bin/python -m pip install -r requirements.txt

# 3. Build the SPA (Node 20+; system Node 18 is too old for Vite 8)
nvm use                          # .nvmrc pins 20
npm install                      # installs frontend/ via the postinstall hook
npm run build                    # → dist/, served by app.py at "/"

# 4. Launch
venv/bin/python app.py          # http://localhost:7860
```

Notes on the pins: `yt-dlp==2026.8.19` (2025.x clients are SABR/PO-token
blocked by YouTube; needs a JS runtime — **Node ≥ 22**, auto-located on PATH
or under `~/.nvm`, install with `nvm install 22` if missing; without it
extraction falls back to slow JS-less clients and some formats 403),
`huggingface-hub<1.0` (Gradio-era `HfFolder` coupling), `mutagen` for the
downloader's ID3 tagging step.

## REST API

| Endpoint | Purpose |
|---|---|
| `POST /api/auth` | login / register against the engine's user enclave (`data/users/`) |
| `POST /api/projects`, `GET /api/files` | sandboxed project listing / file table (`rel_path=` for a subdir — the listing is not recursive) |
| `GET /api/files/read` | read a sandbox text file, traversal-guarded (`..`, absolute paths and escaping symlinks are refused) |
| `POST /api/ingest` | stream harvest (URL or YT ID) → SQL registration → ASR → synthesis |
| `POST /api/ingest/upload` | multipart audio / scan / text / ttl upload (audio transcripts are persisted to `documents/`) |
| `POST /api/ingest/channel` | whole-channel SQL registration + pipeline (background job, arbitrary `limit` — no clamp) |
| `GET /api/jobs/{id}`, `GET /api/jobs` | background job progress polling (100% deterministic termination) |
| `POST /api/synthesize_graph` | corpus → LLM pipeline → TTL + nodes/edges + health |
| `POST /api/sparql` | in-memory rdflib query over the active TTL |
| `POST /api/health_report` | ontology invariant verification (I–V) |
| `POST /api/divergence` | JSD / χ² / weighted log-odds across two corpora |
| `POST /api/agent`, `GET /api/agent/tools` | DeepSeek agent with DH + YT pipeline tools |
| `POST /api/terminal` | sandboxed bash + site-operation virtual commands (`ingest`, `harvest`, `transcribe`, `jobs`) |
| `GET /api/keys`, `POST /api/keys` | masked key vault (DEEPSEEK_KEY / HF_TOKEN) |

### Ingest → synthesis staging

Every ASR path returns a **document handle**: the sandbox-relative path of the
transcript Markdown it wrote (`documents/<stem>_transcript.md`). It arrives as
`rel_path` on `POST /api/ingest/upload` and `POST /api/ingest`, and on each
entry of `processed[]` in a channel job's completion payload. The handle is
omitted when nothing was written (Whisper returns empty text for silence), so a
`rel_path` is always a real file.

The Studio uses the pair `GET /api/files?rel_path=documents` (populate the
picker) + `GET /api/files/read` (load the body into the corpus buffer) to move a
finished transcription from the Ingest Wing into synthesis without a
copy-paste. `core/ingestion/service.py::persist_transcript` is the single place
the naming convention lives.

User data lives in this repository at `data/users/{uid}/…` — the engines'
`users` enclave, re-anchored here by `TALOS_PROJECT_ROOT` — with a canonical
per-user skeleton (`documents`, `graphs`, `input`, `notes`) plus per-project
`databases/` SQL stores. It is git-ignored, like the other data roots
(`output/`, `db/`, `downloads/`, `.env`).

## Validation

```bash
venv/bin/python -m pytest tests/ -q                    # the suite: 408 pass, 13 skip
venv/bin/python scripts/verify_backend_imports.py      # imports + PyVis render checks
venv/bin/python scripts/e2e_pipeline.py                # audio → ASR → TTL → canvas → SPARQL
```

`pytest` is the primary check and the only one that must pass. The two scripts
are diagnostics for a live environment — they touch the network, the ASR model
and a real API key, so they are not part of the suite.

`scripts/legacy/` holds six retired files, including the old
`validate_pipeline.py`. It is **broken**, not merely superseded: it calls four
private helpers that were removed when the backend moved from Flask to FastAPI.
See [scripts/legacy/README.md](../scripts/legacy/README.md) for the mapping of
old call to new home.

Synthesis needs a valid DeepSeek key — save it in the UI vault (Screen 1) or
set `DEEPSEEK_KEY` in this repository's `.env`, which `app.py` loads at startup
via the engine's `config.load_env()`.
