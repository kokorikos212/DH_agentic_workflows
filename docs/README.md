# Talos Discourse Graph Studio

Full-stack discourse extraction engine for democratic deliberation: multimodal
ingestion → RDF knowledge graphs → SPARQL diagnostics → vocabulary divergence
analytics.

The presentation layer is a React SPA (AI Studio export, `src/App.tsx`) served
by a FastAPI backend (`app.py`) that wires two sibling engine repositories:

- **Digital_Humanities** — ontology & deliberative analytics core: auth
  enclave, key vault, sandboxed ingestion, agentic pipeline (Invariants I–V),
  PyVis Talos visualizer, in-memory SPARQL engine, health diagnostics,
  corpus-divergence statistics.
- **yt-media-pipeline** — multimodal ingestion: AudioDownloader stream
  harvester, Whisper ASR, SQL persistence (per-project `databases/`).

## Layout

```
app.py                  FastAPI bootstrap only: logging, engine path binding,
                        router mounting, /lib + dist/ static serving
config/                 Node toolchain configs (package.json, tsconfig,
                        vite.config — npm runs with --prefix config)
src/                    React SPA sources + the Python backend package
src/App.tsx             the SPA entry (AI Studio export)
src/components/         SPA components (login gate, …)
src/tools/              local Vis.js canvas engine, SPARQL presets
src/agent/              agent tool registry (base_tool, registry) + tools/
src/agent/tools/        one file per capability (audio, yt, db) —
                        Pydantic schema → DeepSeek JSON schema, sandboxed run()
src/services/           graph_service (synthesis/TTL/canvas), ingest_service
                        (harvest/ASR/OCR), persistence (project SQL DBs)
src/routers/            REST routers: auth, ingest, discourse, terminal, agent
src/verify_backend_imports.py   Phase-1 import & render checks
src/e2e_pipeline.py             Phase-3 end-to-end (audio → ASR → TTL)
src/validate_pipeline.py        full pipeline validation (URL → TTL)
tests/                  offline pytest suite (agent tools, media pipeline,
                        DH engine mirrors; Gradio-era tests skipped)
assets/lib/             vendored vis-network / tom-select (offline render)
docs/                   documentation (this file)
graphify-out/           project knowledge graph (graph.html, GRAPH_REPORT.md)
```

Note on package naming: the backend package lives in `src/`, but on
`sys.path` the name `src` belongs to Digital_Humanities (its modules use
absolute `from src.*` imports). app.py therefore loads this repository's
package under the alias `talos_src`; inside the package, modules import each
other relatively and reach the engines via their bound names.

## Local setup

```bash
# 1. Create the venv (system python — NOT conda's python3)
/usr/bin/python3 -m venv --without-pip venv
venv/bin/python /tmp/get-pip.py            # or: python -m venv venv if ensurepip works

# 2. CPU-only torch first, then the pinned stack
venv/bin/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
venv/bin/python -m pip install -r requirements.txt

# 3. Build the SPA (Node 20+; system Node 18 is too old for Vite 8)
npm --prefix config install --legacy-peer-deps
npm --prefix config run build    # produces dist/, served by app.py at "/"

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
| `POST /api/auth` | login / register against the Digital_Humanities user enclave |
| `POST /api/projects`, `GET /api/files` | sandboxed project listing / file table |
| `POST /api/ingest` | stream harvest (URL or YT ID) → SQL registration → ASR → synthesis |
| `POST /api/ingest/upload` | multipart audio / scan / text / ttl upload |
| `POST /api/ingest/channel` | whole-channel SQL registration + pipeline (background job, arbitrary `limit` — no clamp) |
| `GET /api/jobs/{id}`, `GET /api/jobs` | background job progress polling (100% deterministic termination) |
| `POST /api/synthesize_graph` | corpus → LLM pipeline → TTL + nodes/edges + health |
| `POST /api/sparql` | in-memory rdflib query over the active TTL |
| `POST /api/health_report` | ontology invariant verification (I–V) |
| `POST /api/divergence` | JSD / χ² / weighted log-odds across two corpora |
| `POST /api/agent`, `GET /api/agent/tools` | DeepSeek agent with DH + YT pipeline tools |
| `POST /api/terminal` | sandboxed bash + site-operation virtual commands (`ingest`, `harvest`, `transcribe`, `jobs`) |
| `GET /api/keys`, `POST /api/keys` | masked key vault (DEEPSEEK_KEY / HF_TOKEN) |

User data lives in the Digital_Humanities enclave
(`Digital_Humanities/data/users/{uid}/…`) with a canonical per-user skeleton
(`documents`, `graphs`, `input`, `notes`) plus per-project `databases/` SQL
stores.

## Validation

```bash
venv/bin/python src/verify_backend_imports.py     # imports + PyVis render checks
venv/bin/python src/validate_pipeline.py "<yt url or id>"   # harvest → ASR → TTL
venv/bin/python -m pytest tests/ -q               # offline suite (registry, sandbox, engines)
```

Synthesis needs a valid DeepSeek key — save it in the UI vault (Screen 1) or
set `DEEPSEEK_KEY` in `Digital_Humanities/.env`.
