# Talos — Multi-Agent Political Deliberation & Network Diffusion Platform

**[Launch the live site →](https://kokorikos212.github.io/DH_agentic_workflows/)** · [Deployment status](https://github.com/kokorikos212/DH_agentic_workflows/actions/workflows/deploy-pages.yml)

> **Hosted preview.** The public site is the Studio's static build. It has no
> backend behind it: any credentials open a read-only demo, listings are empty,
> and live simulations are disabled. Run Talos locally (or build with
> `VITE_API_BASE_URL`) for the full platform — see [Hosted preview](#hosted-preview).

Talos is a computational social science and multi-agent simulation framework
for modelling, stress-testing and empirically evaluating democratic
deliberation. Grounded in deliberative democratic theory (Cristina Lafont,
Jürgen Habermas), behavioural economics (Kahneman's dual-process theory;
Tversky & Kahneman's prospect theory) and computational stylometry, the
platform simulates how political actors exchange arguments, update policy
stances, and diffuse ideas across structured social and institutional networks.

## Contents

- [Why Talos](#why-talos)
- [Platform capabilities](#platform-capabilities)
- [Hosted preview](#hosted-preview)
- [Repository structure](#repository-structure)
- [Quickstart](#quickstart)
- [Documentation](#documentation)
- [Testing](#testing)
- [Theoretical references](#theoretical-references)

## Why Talos

Contemporary democracies face a structural legitimacy gap: as critical policy
decisions migrate to supranational, technocratic or opaque institutional
arenas, citizens experience political exclusion. Following Cristina Lafont's
participatory democratic framework, both technocracy (deferring decisions to
unaccountable experts or algorithms) and authoritarian populism (deferring to
an unmediated leader or monolithic bloc) share an anti-democratic core — they
demand blind deference rather than public justification and citizen inclusion.

Talos treats AI agents not as technocratic oracles meant to replace human
judgment, but as empirical instruments for studying the conditions of healthy
versus degraded deliberation:

- **Topological baseline vs institutional constraints.** Direct participatory
  deliberation is modelled as a complete graph ($K_N$) and compared against
  constrained communication topologies — chains, small-world committees,
  scale-free media hubs and polarized partisan blocs — to test how network
  structure shapes inclusivity, polarization and semantic survival.
- **Bounded rationality in public discourse.** Finite cognitive resources
  (`cognitive_budget`) force actors from reflective, evidence-backed reasoning
  (System 2) into fast, heuristic or slogan-driven reactions (System 1).
- **Asymmetric loss framing.** Prospect theory ($\lambda \approx 2.25$) models
  how perceived policy losses ($\Delta x < 0$) trigger heightened defensive
  effort and resistance compared with equivalent gains ($\Delta x \ge 0$).
- **Non-separability of deliberative quality.** Interaction effects are
  studied across network geometry $G(\bar{k}, \sigma_k^2)$, rhetorical style
  $\mathbf{V}_{\text{style}}$, cognitive budget $B_{\text{cog}}$ and procedural
  rules $\Pi_{\text{proc}}$:

$$
Q(M) = f\big(G(\bar{k}, \sigma_k^2),\; \mathbf{V}_{\text{style}},\; B_{\text{cog}},\; \Pi_{\text{proc}}\big)
$$

## Platform capabilities

### A. Empirical persona mining and parametric compilation

To avoid *persona collapse* (all agents converging into generic, polite LLM
prose) while preventing information loss, Talos separates rhetorical style from
factual memory.

**Data grounding.** Built on 1.28M+ pre-tagged speeches from the Zenodo /
NeurIPS Greek Parliament Dataset (1989–2020), European Parliament plenary
records, official e-Gov APIs ([hellenicparliament.gr](https://www.hellenicparliament.gr),
[opengov.gr](https://www.opengov.gr)) and cached biographical metadata
(Wikipedia / Wikidata). The Cyprus/VouliWatch source is
**[ROADMAP]** — it is not part of the current checkout.

**Six-axis style vector** ($\mathbf{v}_i \in \{1..5\}^6$). Deterministically
calibrated across speakers via cross-speaker stylometric quintiles:

| Axis | Low (1) | High (5) |
|---|---|---|
| `combative_register` | Conciliatory | Polemical |
| `epistemic_grounding` | Axiomatic / ideological | Evidentiary / legal-statistical |
| `figurative_concreteness` | Abstract / technocratic | Vivid micro-scenarios |
| `formality_syntax` | Spoken / punchy | Elevated parliamentary periods |
| `emotional_temperature` | Clinical / detached | Passionate / urgent |
| `deliberative_openness` | Dogmatic anchor | Conditional plasticity |

**Biographical and ideological anchor** (`persona_anchor`). A concise
two-sentence distillation of each politician's institutional trajectory,
ideological lens and signature rhetorical move, compiled dynamically per turn
alongside live cognitive budgets.

### B. Multilingual non-parametric RAG memory

- **Isolated vector stores.** Embedded Qdrant collections indexed with
  `BAAI/bge-m3` (1024-d dense embeddings) and reranked via
  `bge-reranker-v2-m3`.
- **Six-step cognitive retrieval gate.** Retrieval executes only when System 2
  is active, agent memory exists, token budgets clear minimum floors, and
  cosine relevance exceeds `min_score >= 0.30` — injecting historical
  parliamentary positions as analogical evidence without leaking raw database
  IDs.

### C. Four-stage experimental pipeline, attitude measurement and counterfactual branching

The measurement spine is **opt-in**: set `measure_attitudes=True` on the
experiment request. With the flag off, every existing run path is unchanged.

| Stage | Time | Operation |
|---|---|---|
| 1. Network setup | $t_{-2}$ | Instantiates five built-in graphs — `complete` ($K_N$, the participatory baseline), `line`, `small_world`, `scale_free` and `modular` — with fixed node count $N$ and controlled degree distributions. Antipodal seeding accepts explicit `source_seed_ids`/`target_seed_ids` or, when enabled without explicit targets, places the opposing source at the graph's maximum eccentricity from the spy. |
| 2. Pre-deliberation value activation | $t_{-1}$ | Each agent retrieves 2–3 `value_anchors` from its persona memory, initializes a prospect-theory reference point ($r_0$, the mean pre-survey position), and answers the bilingual 1–7 `AttitudeInstrument` (4–6 axes, one rationale per axis) to produce $Q_{\text{pre}}$ and $\mathbf{s}_i(t_{-1})$. |
| 3. Multi-turn deliberation and state forking | $t_0 \dots t_T$ | Executes asynchronous pairwise or broadcast turns under budget caps, defaulting to slow System 2 with DeepThought and its instruction self-audit. At $t_{\text{freeze}}$, the runner captures an isolated deep-copy state snapshot ($S_{\text{freeze}}$, `shared_turn_objects = 0`) — including the pre-survey state — to fork parallel counterfactual branches. Prospect-theory diagnostics compute $V(\Delta x)$ with $\lambda=2.25$, $\alpha=\beta=0.88$ and the reference update $r_{t+1}=\gamma r_t+(1-\gamma)x_t$; the audit reports a conservative loss-framed cognitive-budget multiplier. |
| 4. Post-audit and discourse scoring | $t_{T+1}$ | Re-administers $Q_{\text{post}}$ to compute $\Delta\mathbf{s}_i$, `mean_abs_stance_shift` and polarization variance $\Delta\text{Var}(\mathbf{s})$. A four-component DQI (`dqi_inclusivity`, `dqi_justification`, `dqi_respect`, `dqi_constructive_politics`), the run-level `canary_survival_rate`, s-mDiCE / Apopsis scoring, and the non-separable $Q(M)=f(G(\bar{k},\sigma_k^2),\mathbf{V}_{\text{style}},B_{\text{cog}},\Pi_{\text{proc}})$ are persisted in `report.json`, `manifest.json` and the `experiments.jsonl` telemetry stream. |

Every turn also persists an **execution envelope** — the full system prompt,
style vector, persona anchor, dialogue scenario, retrieval interpretation and
chunk ids, model id, temperature, repetition penalty, cognitive mode, cognitive
budget, RAG context budget and thinking-budget cap — so a turn can be replayed
without reconstructing it from a manifest.

### D. Out-of-sample empirical validation and temporal cutoffs

- **Zero-leakage benchmarks.** Session-level 80/20 splits
  (`grpar-YYYYMMDD-<hash>`) with 8-word shingle guards and strict temporal
  cutoffs (for example, pre-May 2023 election cutoffs) to benchmark AI digital
  twins against held-out parliamentary speeches, televised leaders' debates and
  Voting Advice Application (VAA) ground truth.
- **Ablation harness.** Compares full hybrid agents
  ($\mathbf{v}_i + \text{anchor} + \text{RAG}$) against neutral baselines
  ($\mathbf{v} = (3,3,3,3,3,3)$) using pooled stratified paired bootstrap 95%
  confidence intervals.

### E. Sociological NLP workbench and `talos-operator` MCP control plane

- **Unified corpus explorer and Studio UI.** Integrates stanza Greek/English
  dependency parsing, NER with complementary colour-coded inline entity spans
  (PER, ORG, LOC, LAW, NUM), and comparative stylometric deltas directly beside
  the live simulation studio.
- **Lab vLLM and MCP orchestration.** Runs self-hosted open-weights models
  (`Ar4ikov/Qwen4-35B-A3B-AWQ-INT4-W4A16-ASYM`,
  `RedHatAI/gemma-4-26B-A4B-it-FP8-Dynamic`) through the `pangaia` inference
  gateway alongside an isolated stdio MCP control plane (`talos-operator`) for Qdrant
  single-writer lock safety and automated pytest verification. Experiment runs
  export reproducible JSON (`report.json`) and Overleaf-ready LaTeX summaries.

## Hosted preview

**[https://kokorikos212.github.io/DH_agentic_workflows/](https://kokorikos212.github.io/DH_agentic_workflows/)**

The site is deployed by
[`.github/workflows/deploy-pages.yml`](.github/workflows/deploy-pages.yml) on
every push to `main`. It is a static build of the React Studio:

- The login ballot accepts any credentials and opens a read-only demo.
- Listings are empty and every mutation reports that the backend is not
  connected — no request is sent to a non-existent `/api` endpoint.
- Live deliberation runs, corpus search, ingestion and the terminal require the
  FastAPI backend and are therefore unavailable on Pages.

To point the hosted build at a reachable backend, set the repository variable
`VITE_API_BASE_URL` (Settings → Secrets and variables → Actions → Variables) to
the backend origin and re-run the workflow. To verify the static behaviour
locally, build with `VITE_DEMO_MODE=true`.

## Repository structure

```text
app.py                    FastAPI bootstrap and Studio server (port 7860)
answer_reframing_pipeline/ Dedicated Plurals Reverse-Question Framing subsystem
                          (pipeline, local endpoints, fixtures, runs, README)
frontend/                 React SPA (Vite, TypeScript, Tailwind)
src/
  core/
    agent/                Parametric prompt compiler, chat loop, MCP bridge & tools
    apopsis_bridge/       Apopsis argument-scoring bridge (local and remote)
    collections/          Composer collection catalogue and downloader
    deliberation/         Multi-agent deliberation engine and artifacts
    discourse_graph/      RDF synthesis, invariants, visualizer, SPARQL
    experiment/           Network builders, counterfactual branching & diffusion runners
    ingestion/            Acquisition, staging, jobs and persistence
    parliament/           Stylometric persona mining & biographical enrichment
    rag/                  Embedded Qdrant store, bge-m3 embeddings, System 2 gating
    search/               Corpus search, concepts and NER/stylometry workbench
    vault/                Obsidian Markdown persona parsers & frontmatter loaders
mcp_operator/             FastMCP stdio operator server (NLP tools, lock safety, exports)
scripts/                  CLI tools for ingestion, mining, temporal cutoffs & validation
data/                     Corpora, validation splits & isolated Qdrant indices (not committed)
tests/                    Unit and integration test suite
docs/                     Architecture, specifications and the full engineering reference
engines/                  Vendored engine runtime (see docs/VENDORED.md)
```

## Quickstart

**Prerequisites:** Python 3.10+, Node.js 22 and npm. An OpenAI-compatible LLM
endpoint is needed for live agent runs; the host profile is configured in
`.env` or through the Studio's key vault.

```bash
# 1. Python environment (System Python 3.10+; do not use conda)
python3 -m venv venv
venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
venv/bin/pip install -r requirements.txt

# 2. Build the Studio SPA (Vite → dist/, served by app.py)
cd frontend
npm ci
npm run build
cd ..

# 3. Launch the backend and Studio
venv/bin/python app.py
# → http://localhost:7860
```

Corpora are runtime data and are not committed. The commands below assume a
provisioned vault at `data/users/<user>/agents`.

```bash
# Mine deterministic six-axis style vectors and lock the 80/20 session split
venv/bin/python scripts/mine_persona_vectors.py data/users/<user>/agents --split-validation

# Benchmark mined personas against held-out sessions and neutral ablations
venv/bin/python scripts/validate_persona_fidelity.py
```

Then configure a network topology (`complete`, `line`, `small_world`,
`scale_free`, `modular`), cognitive budgets and counterfactual branch shocks in
the Studio or through CLI manifests. Runs export an auditable `report.json`
(`branching_deliberation/v1`) and Overleaf-ready LaTeX summaries.

> **Single-writer lock.** Embedded Qdrant enforces one writer at a time. Stop
> the Studio server on port 7860 before running CLI ingestion or indexing
> scripts.

## Documentation

[docs/README.md](docs/README.md) is the full engineering reference: architecture,
ontology and invariants, REST API, LLM provider profiles, ingestion internals
and operational notes. Focused guides:

| Document | Topic |
|---|---|
| [EXPLAINABILITY_GRAPH.md](docs/EXPLAINABILITY_GRAPH.md) | Ontology lifecycle, Invariants I–V and SPARQL metrics |
| [SMALL_WORLD_EXPERIMENT.md](docs/SMALL_WORLD_EXPERIMENT.md) | Network experiments, topology demos and live diffusion |
| [BRANCHING_EXPERIMENT.md](docs/BRANCHING_EXPERIMENT.md) | Counterfactual branching and `report.json` |
| [RAG.md](docs/RAG.md) | Persona memory, embeddings and retrieval gating |
| [AGENT_MEMORY.md](docs/AGENT_MEMORY.md) | Memory traces and the agent chat surface |
| [EUROPARL_INGESTION.md](docs/EUROPARL_INGESTION.md) | MEP lookup, EP speech caching and per-agent ingest |
| [CORPUS_SEARCH.md](docs/CORPUS_SEARCH.md) | Corpus search, chamber/party filters and the NER workbench |
| [PARLIAMENT_CORPUS.md](docs/PARLIAMENT_CORPUS.md) | Parliament corpus construction and temporal cutoffs |

## Testing

```bash
# Complete offline regression suite
venv/bin/python -m pytest tests/ -q

# Attitude spine, prospect theory, topologies and falsification gate
venv/bin/python -m pytest tests/test_attitude_spine.py \
  tests/test_prospect_and_falsification.py -v

# SPARQL batch evaluation and invariant tests only
venv/bin/python -m pytest tests/test_sparql_batch.py -v
```

Gated live attitude smoke (real provider + production bge-m3/reranker; stop
Studio first so the embedded Qdrant stores are not locked):

```bash
TALOS_PROJECT_ROOT="$PWD/data/temporal_cutoff_20230509" \
  venv/bin/python scripts/smoke_attitude_spine.py --live
```

Live end-to-end diagnostics (network, Whisper and provider keys required):

```bash
venv/bin/python scripts/verify_backend_imports.py
venv/bin/python scripts/e2e_pipeline.py
```

## Theoretical references

- Lafont, C. *Democracy Without Shortcuts: A Participatory Conception of
  Deliberative Democracy*. Oxford University Press.
- Habermas, J. (1981). *The Theory of Communicative Action*.
- Kahneman, D. (2011). *Thinking, Fast and Slow*. Farrar, Straus and Giroux.
- Tversky, A., & Kahneman, D. (1992). Advances in prospect theory: Cumulative
  representation of uncertainty. *Journal of Risk and Uncertainty, 5*(4),
  297–323.
