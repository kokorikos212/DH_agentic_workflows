# Graph Report - DH_agentic_workflows  (2026-09-20)

## Corpus Check
- Corpus is ~48,493 words - fits in a single context window. You may not need a graph.

## Summary
- 568 nodes · 1209 edges · 37 communities (28 shown, 9 thin omitted)
- Extraction: 94% EXTRACTED · 6% INFERRED · 0% AMBIGUOUS · INFERRED: 76 edges (avg confidence: 0.85)
- Token cost: 3,120 input · 4,180 output

## Community Hubs (Navigation)
- Tom Select Widgets
- React SPA Core
- FastAPI REST Endpoints
- Vis Network Core
- Vis Minified Fns A
- Vis Minified Fns B
- API Ingestion Handlers
- Studio Positioning & README
- Vis Minified Fns C
- Vis Minified Fns D
- Backend Imports & Stdlib
- package.json Metadata
- TypeScript Config
- PyVis Canvas Helpers
- Vis Minified Fns E
- GraphBuilder Tool
- Vis Minified Fns F
- Vis Minified Fns G
- Frontend Dependencies
- Agent YT Tool Dispatch
- Dev Dependencies
- Backend Verification Scripts
- Tom Select Search Internals
- Vis Minified Fns H
- SPARQL Engine
- Vis Network Utilities
- Build Scripts
- Agent Prompt Composition
- Vis Minified Fns I
- Vite Config
- URL Normalizer
- Vis Minified Fns J
- Vis Minified Fns K
- Vis Minified Fns L
- Vis Minified Fns M
- Vis Minified Fns N
- Vis Minified Fns O

## God Nodes (most connected - your core abstractions)
1. `J` - 89 edges
2. `Ak()` - 34 edges
3. `Nk()` - 33 edges
4. `t()` - 28 edges
5. `e()` - 18 edges
6. `n()` - 17 edges
7. `Qc()` - 16 edges
8. `compilerOptions` - 16 edges
9. `i()` - 15 edges
10. `o()` - 13 edges

## Surprising Connections (you probably didn't know these)
- `Run Locally Workflow` --semantically_similar_to--> `Talos Discourse Studio Pinned Dependency Set`  [INFERRED] [semantically similar]
  docs/README.md → requirements.txt
- `Run and Deploy Your AI Studio App (README)` --conceptually_related_to--> `Talos Discourse Graph Studio`  [INFERRED]
  docs/README.md → index.html
- `Talos Discourse Studio Pinned Dependency Set` --references--> `Talos Discourse Graph Studio`  [INFERRED]
  requirements.txt → index.html
- `Multimodal Ingestion` --conceptually_related_to--> `Digital_Humanities / yt-media-pipeline Backend`  [INFERRED]
  index.html → requirements.txt
- `RDF Knowledge Graph` --conceptually_related_to--> `rdflib`  [INFERRED]
  index.html → requirements.txt

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **Discourse Extraction Chain (ingest to analysis)** — index_html_multimodal_ingestion, index_html_rdf_knowledge_graph, index_html_sparql_diagnostics, index_html_vocabulary_divergence_analytics [EXTRACTED 1.00]
- **CPU-only Audio Ingestion and ASR Stack** — requirements_yt_dlp, requirements_audio_downloader, requirements_mutagen, requirements_openai_whisper, requirements_torch_cpu [INFERRED 0.85]
- **Front-end Bootstrap Paths (AI Studio scaffold vs Vite SPA shell)** — docs_readme_run_and_deploy_ai_studio_app, docs_readme_run_locally, index_html_talos_discourse_graph_studio, index_html_main_tsx_entry [INFERRED 0.75]

## Communities (37 total, 9 thin omitted)

### Community 0 - "Tom Select Widgets"
Cohesion: 0.07
Nodes (5): e(), J, l(), t, U()

### Community 1 - "React SPA Core"
Cohesion: 0.08
Nodes (29): lucide-react, react, react-dom, AgentResponse, AgentToolCallResult, api, AuthResponse, ChannelIngestResponse (+21 more)

### Community 2 - "FastAPI REST Endpoints"
Cohesion: 0.08
Nodes (31): api_agent_tools(), api_files(), api_get_keys(), api_health(), api_presets(), _ensure_all_user_skeletons(), _migrate_legacy_user_settings(), DataFrame (+23 more)

### Community 3 - "Vis Network Core"
Cohesion: 0.07
Nodes (4): Gd(), Kd(), pO(), vO()

### Community 4 - "Vis Minified Fns A"
Cohesion: 0.12
Nodes (28): a(), aC(), bC(), BS(), C(), e(), i(), r() (+20 more)

### Community 5 - "Vis Minified Fns B"
Cohesion: 0.13
Nodes (28): Ak(), aO(), BO(), DE(), eC(), eO(), HC(), HE() (+20 more)

### Community 6 - "API Ingestion Handlers"
Cohesion: 0.13
Nodes (25): api_auth(), api_divergence(), api_health_report(), api_ingest(), api_ingest_channel(), api_ingest_upload(), api_projects(), api_save_keys() (+17 more)

### Community 7 - "Studio Positioning & README"
Cohesion: 0.09
Nodes (26): Google AI Studio, GEMINI_API_KEY, Run and Deploy Your AI Studio App (README), Run Locally Workflow, Democratic Deliberation, Discourse Extraction Engine, /src/main.tsx (SPA Entry Module), Multimodal Ingestion (+18 more)

### Community 8 - "Vis Minified Fns C"
Cohesion: 0.14
Nodes (25): ab(), _b(), bb(), cb(), db(), Eb(), fb(), gb() (+17 more)

### Community 9 - "Vis Minified Fns D"
Cohesion: 0.15
Nodes (20): o(), AE(), bE(), cm(), em(), eT(), _g(), Gc() (+12 more)

### Community 10 - "Backend Imports & Stdlib"
Cohesion: 0.11
Nodes (15): core_audio, html, json, os, pathlib, re, Phase 3 — End-to-End verification: audio → ASR → graph → Talos canvas → SPARQL.…, src_ingestion (+7 more)

### Community 11 - "package.json Metadata"
Cohesion: 0.11
Nodes (17): name, private, type, version, autoprefixer, dotenv, esbuild, express (+9 more)

### Community 12 - "TypeScript Config"
Cohesion: 0.11
Nodes (17): compilerOptions, allowImportingTsExtensions, allowJs, experimentalDecorators, isolatedModules, jsx, lib, module (+9 more)

### Community 13 - "PyVis Canvas Helpers"
Cohesion: 0.18
Nodes (12): _build_embedded_graph_html(), _clean_ttl(), _localize_pyvis_assets(), Swap PyVis CDN asset URLs for locally-served copies (Digital_Humanities/lib)., Route TTL through the Authentic Talos PyVis generator and embed the canvas…, Corpus → agentic pipeline (Invariants I–V) → TTL → rendered canvas. Returns…, Strip markdown code fences and common LLM formatting around Turtle., One-shot LLM repair pass: fix the syntax of a broken Turtle document and return… (+4 more)

### Community 14 - "Vis Minified Fns E"
Cohesion: 0.22
Nodes (13): Ay(), f(), FS(), Fy(), gE(), Mm(), NS(), Ny() (+5 more)

### Community 15 - "GraphBuilder Tool"
Cohesion: 0.19
Nodes (9): GraphBuilder, Any, Path, Generate a standalone interactive Vis.js HTML document with physics controls,…, Produce and save PyVis HTML network., Parses a Turtle string and maps it to authentic Talos Vis.js network., Authentic Talos RDF Network Builder with interactive Vis.js canvas., Enforces Invariant IV: concise 3–7 word summary label on nodes. (+1 more)

### Community 16 - "Vis Minified Fns F"
Cohesion: 0.21
Nodes (12): Dy(), Ig(), jg(), Kv(), mg(), pg(), py(), qg() (+4 more)

### Community 17 - "Vis Minified Fns G"
Cohesion: 0.18
Nodes (11): cO(), $d(), GO(), jx(), KO(), My(), QO(), Rx() (+3 more)

### Community 18 - "Frontend Dependencies"
Cohesion: 0.18
Nodes (11): dependencies, dotenv, express, @google/genai, lucide-react, motion, react, react-dom (+3 more)

### Community 19 - "Agent YT Tool Dispatch"
Cohesion: 0.22
Nodes (10): api_agent(), _call_yt_tool(), _project_db_dir(), Path, Dispatch a YT pipeline tool with sandbox-scoped paths., Conversational agent backed by the real DeepSeek API, with tool-calling over…, The user project's `databases` folder (created on demand)., Register a harvested video in the user project's SQL DB… (+2 more)

### Community 20 - "Dev Dependencies"
Cohesion: 0.20
Nodes (10): devDependencies, autoprefixer, esbuild, tailwindcss, tsx, @types/express, @types/node, @types/react (+2 more)

### Community 23 - "Vis Minified Fns H"
Cohesion: 0.33
Nodes (7): bg(), Cg(), Eg(), kg(), Og(), wg(), xg()

### Community 24 - "SPARQL Engine"
Cohesion: 0.29
Nodes (6): pandas, execute_talos_sparql(), DataFrame, Authentic Talos SPARQL Engine & Benchmark Query Suite (src/queries.py) Direct…, Connect the SPARQL Lab directly to an in-memory rdflib.Graph(). Parses the…, typing

### Community 25 - "Vis Network Utilities"
Cohesion: 0.60
Nodes (5): filterHighlight(), highlightFilter(), neighbourhoodHighlight(), selectNode(), selectNodes()

### Community 26 - "Build Scripts"
Cohesion: 0.33
Nodes (6): scripts, build, clean, dev, lint, preview

### Community 27 - "Agent Prompt Composition"
Cohesion: 0.40
Nodes (4): _build_agent_system_prompt(), _extract_yt_agent_prompt(), Pull the YT-Media-Pipeline agent charter + skills catalogue as text (read from…, Compose the studio agent prompt from the two project charters:…

### Community 28 - "Vis Minified Fns I"
Cohesion: 0.40
Nodes (5): fm(), _m(), P(), pm(), ym()

### Community 29 - "Vite Config"
Cohesion: 0.40
Nodes (4): ref_path, @tailwindcss/vite, vite, @vitejs/plugin-react

## Knowledge Gaps
- **87 isolated node(s):** `name`, `private`, `version`, `type`, `dev` (+82 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 188 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **9 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `n()` connect `Vis Minified Fns D` to `Tom Select Widgets`, `Vis Network Core`, `Vis Minified Fns A`, `Vis Minified Fns E`, `Vis Minified Fns F`, `Vis Minified Fns G`?**
  _High betweenness centrality (0.067) - this node is a cross-community bridge._
- **Why does `o()` connect `Vis Minified Fns D` to `Tom Select Widgets`, `Vis Network Core`, `Vis Minified Fns A`, `Vis Minified Fns F`, `Tom Select Search Internals`?**
  _High betweenness centrality (0.054) - this node is a cross-community bridge._
- **Are the 14 inferred relationships involving `t()` (e.g. with `vis-network.min.js` and `i()`) actually correct?**
  _`t()` has 14 INFERRED edges - model-reasoned connections that need verification._
- **Are the 6 inferred relationships involving `e()` (e.g. with `vis-network.min.js` and `i()`) actually correct?**
  _`e()` has 6 INFERRED edges - model-reasoned connections that need verification._
- **What connects `name`, `private`, `version` to the rest of the system?**
  _87 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `Tom Select Widgets` be split into smaller, more focused modules?**
  _Cohesion score 0.06564275194613928 - nodes in this community are weakly interconnected._
- **Should `React SPA Core` be split into smaller, more focused modules?**
  _Cohesion score 0.0773109243697479 - nodes in this community are weakly interconnected._