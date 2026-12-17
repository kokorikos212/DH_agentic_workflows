# Talos Discourse Graph Studio

Full-stack discourse extraction engine for democratic deliberation: multimodal
ingestion → RDF knowledge graphs → SPARQL diagnostics → vocabulary divergence
analytics.

**Live site (static preview):** <https://kokorikos212.github.io/DH_agentic_workflows/> —
the hosted build has no backend; the [root README](../README.md) explains what
works there and how to connect one.

The presentation layer is a React SPA (`frontend/src/App.tsx`) served by a
FastAPI backend (`app.py`) that wires two engines vendored into `engines/`
(see [VENDORED.md](VENDORED.md) for details on vendoring and local patches):

- **Digital_Humanities** — ontology & deliberative analytics core: auth
  enclave, key vault, sandboxed ingestion, agentic pipeline (Invariants I–V),
  PyVis Talos visualizer, in-memory SPARQL engine, health diagnostics,
  corpus-divergence statistics.
- **yt-media-pipeline** — multimodal ingestion: AudioDownloader stream
  harvester, Whisper ASR, SQL persistence (per-project `databases/`).

---

## Architecture & Layout

Four top-level concerns, one directory each: the SPA, the backend, out-of-band
scripts, and offline tests.

```text
app.py                  FastAPI bootstrap: logging, backend package load,
                        engine path binding, router mounting, /lib + dist/
frontend/               React SPA toolchain (Vite, TypeScript, Tailwind)
  src/App.tsx             SPA entry & state machine (3-Screen Deliberative Studio)
  src/components/         Modular components (canvas, inspector, telemetry dock)
  src/api.ts              Typed client for all /api endpoints
  package.json, tsconfig.json, vite.config.ts
src/                    Python backend package (loaded as `talos_src`)
  routers/                REST routers: auth, ingest, discourse, terminal, agent
  paths.py                Vendored engine path resolution & dynamic binding
  core/                   Domain modules (engine-independent)
    discourse_graph/        RDF synthesis, invariants, visualizer, batch SPARQL
      ontology.py             Canonical namespaces (IBIS, AIF, SKOS, PROV, SCHEMA, NIF)
      builder.py              Corpus → triples LLM synthesis (Rules 18–19 prompt)
      invariants.py           Invariants I–V verification & health adapters
      repair.py               TTL syntax validation & one-shot LLM repair
      visualizer.py           PyVis / Vis.js network graph JSON serializers
      sparql.py               PRESET_QUERIES registry & evaluate_presets runner
    ingestion/              Acquisition, staging, jobs, persistence
    agent/                  Tool registry & agentic capabilities
scripts/                Out-of-band entry points (never imported by app.py)
  e2e_pipeline.py         End-to-end pipeline verification (audio → ASR → TTL → SPARQL)
  small_world_experiment.py  Iterative small-world runs over vault agents
  verify_backend_imports.py  Import & PyVis render checks
  cli.py, harness_cli.py  CLI runners for media harvesting
engines/                Vendored runtime closure of upstream engines (see VENDORED.md)
  Digital_Humanities/     src/ + assets/precomputed
  yt-media-pipeline/      core/ agent/ config/ analytics/ exporters/ skills.md data/
tests/                  Offline pytest suite (1,316 passing, 13 skipped)
dist/                   Built SPA distribution served by app.py at "/" (git-ignored)
docs/                   Documentation & specifications
  EXPLAINABILITY_GRAPH.md   Ontology lifecycle, Invariants I–V, & SPARQL metrics
  SMALL_WORLD_EXPERIMENT.md Network experiments, topology demos and live diffusion
  EUROPARL_INGESTION.md     MEP lookup, EP speech caching, and per-agent RAG ingest
  CORPUS_SEARCH.md          Screen-2 FTS search, chamber/party filters, NER workbench
  superpowers/specs/        Architecture design specs (e.g. DQI batch evaluation)
  superpowers/plans/        Systematic implementation plans
Why the backend package is called talos_srcThe backend lives in src/, but on sys.path the identifier src belongs toDigital_Humanities, whose modules use absolute from src.* imports. app.pyloads this repository's package under the alias talos_src by file path beforebinding the engine roots. Inside the package, modules import relatively andreach vendored engines through bound names (from src.config import …,from core.audio import …).Do not use from src.core.discourse_graph import … — that resolves toDigital_Humanities. Use from talos_src.core.discourse_graph import …, or arelative import within the package.Out-of-band scripts and test fixtures must mirror the bootstrapping sequencedefined in tests/conftest.py.Semantic Backbone: Ontologies & Pipeline InvariantsTalos formalizes unstructured political transcripts into W3C-compliant Linked Data using a federated micro-ontology model:PrefixCanonical IRIDeliberative Functionibis:http://purl.org/ibis#Issue-Based Information System (Issue, Position, respondsTo, rebuts)   aif:http://www.arg.tech/aif#Argument Interchange Format (I-node, claimText, conflicts)   schema:https://schema.org/Social entities and speakers (Person, speaker)   skos:http://www.w3.org/2004/02/skos/core#Topical categorization & thematic bridge concepts (Concept, broader)   prov:http://www.w3.org/ns/prov#Temporal events & attribution (Activity, wasAttributedTo)   nif:http://persistence.uni-leipzig.org/nlp2rdf/ontologies/nif-core#Verbatim text offset anchors (RFC5147String, referenceContext)   ex:http://example.org/ontology/Empirical metrics (SpeechAct, durationSeconds, justificationWeight)   Enforced Invariants (I–V)Invariant I (Single-Component Connectivity): 100% weakly connected component (WCC) topology; no orphaned or degree-0 nodes.   Invariant II (Phatic Chatter Purge): Rejection of conversational noise and procedural boilerplate.   Invariant III (Typed Directed Conflicts): Directed contradiction and conflict arcs (aif:conflicts, ibis:rebuts).   Invariant IV (Label Brevity Bounds): rdfs:label on ibis:Issue and ibis:Position nodes must adhere to a strict 3–7 word limit (speaker entities permit 2 words).   Invariant V (Canonical IRI Normalization): Automatic detection and remediation of drifted URIs (e.g., legacy Dundee AIF paths or non-SSL Schema.org namespaces).Local SetupBash# 1. Create the venv (System Python 3.10+ — do NOT use conda)
/usr/bin/python3 -m venv --without-pip venv
venv/bin/python /tmp/get-pip.py            # or: python -m venv venv if ensurepip is available

# 2. Install PyTorch (CPU-only) and pinned backend requirements
venv/bin/python -m pip install torch --index-url [https://download.pytorch.org/whl/cpu](https://download.pytorch.org/whl/cpu)
venv/bin/python -m pip install -r requirements.txt

# 3. Build the SPA (Node 20+ pinned by .nvmrc; Node 18 is incompatible with Vite build tooling)
nvm use 20
npm install                      # Triggers frontend postinstall hooks
npm run build                    # Compiles SPA to dist/, served by app.py at "/"

# 4. Launch backend server
venv/bin/python app.py          # Available at http://localhost:7860

## LLM Provider Configuration

Every inference surface (studio chat, the multi-agent experiment runner, and
the branching-deliberation CLI) resolves through one seam,
`src.llm.resolve_llm_target`. It reads a named profile from the single
`LLM_PROFILES` model registry in
`engines/Digital_Humanities/src/llm_profiles.py`:

| Profile | Endpoint | Default model | Credential |
|---|---|---|---|
| `qwen` (default) | `https://pangaia.ics.forth.gr/llm/qwen/v1` | `Ar4ikov/Qwen4-35B-A3B-AWQ-INT4-W4A16-ASYM` | `LLM_API_KEY` |
| `gemma` | `https://pangaia.ics.forth.gr/llm/gemma/v1` | `RedHatAI/gemma-4-26B-A4B-it-FP8-Dynamic` | `LLM_API_KEY` |
| `deepseek` | `https://api.deepseek.com` | `deepseek-chat` | `DEEPSEEK_KEY` or `LLM_API_KEY` |
| `hf` | `https://api-inference.huggingface.co/v1` | `Qwen/Qwen2.5-72B-Instruct` | `HF_TOKEN` |

Add a model by adding one row to `LLM_PROFILES`; switch with one variable in
`.env` or the shell:

```bash
# Default: lab Qwen 4
export LLM_PROFILE=qwen LLM_API_KEY=MY_LLM_API_KEY

# Gemma 4 benchmark
export LLM_PROFILE=gemma

# Public DeepSeek API
export LLM_PROFILE=deepseek DEEPSEEK_KEY=sk-...

# Hugging Face serverless
export LLM_PROFILE=hf HF_TOKEN=hf_...
```

Per-field `LLM_BASE_URL` / `LLM_MODEL` / `LLM_API_KEY` overrides still work on
top of any profile, so an ad-hoc endpoint needs no table entry. Profiles also
carry request defaults: the lab Qwen 4 and Gemma 4 profiles send
`chat_template_kwargs.enable_thinking=true` (deep thinking on by default for
the configured endpoint). Set `LLM_THINKING=0` to disable it globally; the
small/structured JSON utility calls (query expansion, Turtle repair, pipeline
synthesis, experience judge) opt out per request. An endpoint whose template
rejects the optional thinking fields gets one automatic retry without them.

`DEEPSEEK_KEY` remains a legacy alias for `LLM_API_KEY`, but it is only sent
when the endpoint is the public DeepSeek API, so a key saved for that API
cannot leak to the lab server or shadow its shared key. A user-saved legacy
provider of `hf` still maps that user onto the Hub profile. Notes whose
frontmatter says `model: deepseek-chat` (the old default) follow the
configured default model; any other model id, including a self-hosted one, is
passed through verbatim.

Telemetry records the active provider: `report.json` (branching) carries a
`config.provider` block with the profile, endpoint and per-agent effective
models, and the experiment runner's `start`/`turn`/`final` events carry the
same block.

Probe a profile end-to-end (model served, Greek UTF-8 at `temperature=0`, RAG
context injection, and a real `search_persona_memory` tool call):

```bash
venv/bin/python scripts/smoke_llm_provider.py
venv/bin/python scripts/smoke_llm_provider.py --profile gemma --json
```

Note on yt-dlp & Whisper: Extraction relies on yt-dlp==2026.8.19 (requires Node ≥ 22 on $PATH for YouTube signature deciphering). Whisper ASR models are cached dynamically in memory to eliminate redundant inference overhead across sequential video batches. Audio-document ingestion (uploads, harvested streams, channel batches and the terminal's `transcribe`) runs the local openai-whisper checkpoint selected by `TALOS_WHISPER_MODEL` — default `large-v3`, with `large-v3-turbo` as the faster CPU alternative; the first run downloads the weights (~3 GB for large-v3) into the Whisper cache and later runs reuse the loaded model. Chat dictation runs a Hugging Face Whisper checkpoint in-process through transformers (`TALOS_ASR_MODEL`, default `openai/whisper-base`); the first dictation downloads the weights into the Hugging Face cache and later clips reuse the loaded pipeline.   REST API ReferenceMethod & RouteDescriptionPOST /api/authAuthentication against the user enclave (data/users/)POST /api/projects, GET /api/filesSandboxed project explorer (?rel_path= for non-recursive directory queries)GET /api/files/readSandboxed file access with traversal guards (.., absolute paths, symlinks blocked)GET /api/files/downloadSandboxed file download as an attachment (?rel_path=), same traversal guards — saves a harvested MP3 to a remote user's deviceGET /api/files/download_zipPlaylist folder packed into one ZIP archive (?rel_path=, named after the folder), same traversal guardsPOST /api/ingestURL/ID stream extraction → SQL registration → Whisper ASR → Markdown persistence. A playlist URL is download-only: its tracks land in input/audio/<playlist title>/ and no transcript is produced. `download_only: true` stops a video harvest after the download and returns `audio_rel_path` — the Studio uses it and stages the audio for the transcription panel, which starts Whisper only when the user presses Transcribe. `background: true` runs the same harvest as a managed job (`job_id` in the response): its log streams the playlist size, the current track and the completed count — and a single video's download percentage — which the Studio polls into the telemetry dock while the download is still runningPOST /api/ingest/uploadMultipart file upload (audio transcripts persisted to documents/)POST /api/ingest/channelAsynchronous channel harvesting (daemon worker with deterministic polling)   GET /api/jobs/{id}, GET /api/jobsBackground task progress polling   POST /api/jobs/{id}/controlCooperative control for a running job: `{"action": "stop"}` cancels at the next track boundary, `{"action": "continue"}` releases a safe-download pause. Collections with safe-download enabled pause at 25%, 50% and 75%   POST /api/synthesize_graphText/transcript → LLM Invariant pipeline → Turtle TTL + JSON canvas elements   POST /api/sparqlDynamic in-memory SPARQL 1.1 query execution over the active TTL   POST /api/sparql/batchBatch execution of all 6 preset metrics + graph health & fallback telemetry   POST /api/sparql/assistantNatural-language question → one generated read-only SPARQL query for the editor (never auto-run); one repair turn, then the closest worked example with `fallback: true`   GET /api/sparql/assistant/examplesThe assistant's toolbase: the six deliberative-quality metrics plus everyday graph questions   POST /api/health_reportValidates Invariants I–V and returns connectivity/fragmentation metrics   POST /api/divergenceMonroe et al. weighted log-odds with informative Dirichlet priors   POST /api/agent, GET /api/agent/toolsAutonomous agent runtime with tool-calling capabilities: keyless Wikipedia research, Brave web search (web_search), SSRF-guarded page reading (web_fetch), analytic YouTube search, and the two-phase composer collection workflow (prepare_composer_collection → approval → start_collection_download); Hellenic Parliament transparency document search and download with streaming 100 MB files, a scoped Wayback fallback, and scanned-page OCR via the saved HF_TOKEN (parliament_search_documents, parliament_get_document), plenary archive search (parliament_search_sessions), accent/case-insensitive transcript search (parliament_search_transcript), and the multi-turn deliberation experiment (run_dialogue_experiment: a managed job that calls the cast personas in the scheme's turn order, feeds each reply into the next turn, honours stop between turns, and writes an Obsidian canvas plus markdown transcript under the scheme's runs/ folder), and private persona messaging (send_message_to_agent: Chat-Gini and every specialist resolve the vault plus agent library on each call, so a newly created agent is addressable immediately)POST /api/discourse/canvas-agent-chatStreamed NDJSON persona chat for one Obsidian agent-workflow-node: `start` (with the peer roster), `delta` and `final` envelopes, plus `agent_message` envelopes for both legs when the agent consults a peer through `send_message_to_agent`; a live turn is controlled at `/{run_id}/pause`, `/continue` and `/cancel`. The agent can message another vault agent by exact id, at most 3 peer calls and 3 tool rounds per turn; peers receive no tools and no chat history, and an unknown, self, empty or overlong target — or a peer provider error — becomes a visible failed card while the caller still answersPOST /api/discourse/canvas-agent-chat/transcribeMultipart microphone clip (webm/Opus or mp4/AAC) → local Hugging Face Whisper transcript → draft text in the agent-chat composer; the agent receives nothing until the user presses Send. 400 for empty/undecodable/silent clips, 413 over 25 MB, 503 when transformers/ffmpeg or the checkpoint is missingPOST /api/discourse/canvas-schema/autoMaterialize the drawn canvas connections and promote them to an experiment schema in one call; the saved schema keeps the canvas's whole agent set, must be one connected pass chain, and updates the same generated file in place, so a topology is testable as soon as it is drawnPOST /api/terminalVirtual sandbox terminal (ingest, harvest, transcribe, jobs)   GET /api/keys, POST /api/keysSecure credential vault (DEEPSEEK_KEY, HF_TOKEN, BRAVE_API_KEY); GET returns only which keys are stored, never their values[cite: 1]Batch SPARQL & Deliberative Metrics (POST /api/sparql/batch)The batch endpoint executes preset SPARQL queries evaluating Habermas's Theory of Communicative Action:   Discourse Quality Index (DQI): Evaluates speaker assertion density, argument strength, and reciprocity without Cartesian aggregation blowups.   Justification Centrality ($J_c$): Aggregates explicit ex:justificationWeight scores across claims and supporting premises.   Procedural Equality ($1 - G_{\text{time}}$): Gini coefficient computation across reified ex:SpeechAct floor time durations (ex:durationSeconds).   Hub Centrality ($W_{\text{hub}}$): Structural degree centrality over skos:Concept hubs, filtering out literals and rdf/rdfs metadata.   Node Divergence ($D_{\text{nd}}$) & Reciprocity ($\mathcal{R}$): Quantifies dialectical friction across opposing ideological factions.   Payload response schema:JSON{
  "ok": true,
  "is_fallback": false,
  "health": {
    "connectivity_ratio": 1.0,
    "fragmentation_index": 0.0,
    "siloed_components": 0,
    "procedural_equality": 0.88,
    "health_verdict": "healthy"
  },
  "results": {
    "Discourse Quality Index (DQI)": { "columns": ["speaker", "compositeDQI", ...], "rows": [...] },
    "Justification Centrality (J_c)": { "columns": [...], "rows": [...] },
    "Procedural Equality (T_i)": { "columns": [...], "rows": [...] },
    "Hub Centrality (W_hub)": { "columns": [...], "rows": [...] }
  }
}
SPARQL Assistant (POST /api/sparql/assistant)The SPARQL Lab's chat panel sits just above the query editor. It takes a natural-language question and returns one read-only query, which the Studio loads into the editor — it never runs it, so the researcher reviews (and may edit) the generated SPARQL before pressing Run Query. The sub-agent is educated with a toolbase (`GET /api/sparql/assistant/examples`): the six Habermasian/deliberative-quality metrics — DQI, Jc, R, floor time, W_hub and D_nd, copied from the canonical preset registry so the two cannot drift — plus everyday graph questions (the labelled concept catalogue with `skos:prefLabel`/`rdfs:label`/IRI fallback, raw connection counts per concept, claims per speaker, positions per issue, evidence, most rebutted claims, node census). The raw connection count is deliberately a separate use case from W_hub: it counts every edge in either direction, metadata included, while the canonical metric filters those out.   Query hygiene: SPARQL Update is rejected before parsing, canonical PREFIX declarations the model omitted are injected, known namespace drift is rejected, and the query is parsed with rdflib. A query that fails gets exactly one repair turn. If the model is unreachable or the repair also fails, the closest worked example is returned with `fallback: true`; when no example matches, the response is `ok: false` instead of loading an unrelated query.
Validation & TestingBash# Run complete offline regression suite (1,316 passed, 13 skipped)
venv/bin/python -m pytest tests/ -q

# Run SPARQL query batch evaluation & invariant tests only
venv/bin/python -m pytest tests/test_sparql_batch.py -v

# Out-of-band live pipeline diagnostics (requires live network, Whisper, & DeepSeek key)
venv/bin/python scripts/verify_backend_imports.py
venv/bin/python scripts/e2e_pipeline.py
Staging & Verification Notestests/test_sparql_batch.py exercises queries against fan-out graphs to prevent aggregation cross-products and literal edge contamination. DeepSeek credentials can be saved via the UI vault (Screen 1) or declared as DEEPSEEK_KEY in the project rootThe same vault stores HF_TOKEN (Hugging Face) and BRAVE_API_KEY (Brave Search); GET /api/keys reports only whether each key is present, never the value. Composer collections: prepare_composer_collection writes collections/<plan_id>/plan.json with catalogue coverage, album/track counts and a size estimate plus collections/<plan_id>/works.md (the complete work list) and downloads nothing; after operator approval, start_collection_download runs the plan as a managed job into downloads/<Composer>/<Album>/ while the SPA collection card follows progress and offers Stop (always) and Continue (safe-download pauses at 25/50/75%). Parliament downloads stream PDF/DOCX/DOC files to sources/parliament/ under a 100 MB cap, verify any published SHA-256 before moving the file into place, and fall back to a raw Wayback snapshot of the same URL only when the live host fails; a model-supplied web.archive.org URL is refused. Scanned PDF pages (a text layer below 80 visible characters) are rasterised with `pdftoppm` and transcribed through the saved HF_TOKEN with Qwen2.5-VL; up to `ocr_max_pages` (default 40, max 500) are read per call, each successful page is cached under `sources/parliament/<slug>/ocr/<sha256>/page-NNNN.txt` so a later call with a higher cap resumes instead of re-billing, and an account-level refusal (401/402) stops the run with a warning. A missing token is one deliberate warning, never an empty success. Legacy .doc extraction requires LibreOffice (soffice) on PATH and reports a warning when it is missing. 