# Network Experiments

Iterative network diffusion experiments over the agents visible from a
research vault. Unlike the canvas-driven runner in `src/core/experiment/`,
which executes one pass chain, this experiment builds a complete, line,
small-world, scale-free or modular graph, seeds it from a control persona
("the Spy"), runs
a short send/no-send diffusion over the graph, scores the delivered passages
with the local Apopsis engine, and writes the round log into the experiment
logbook.

The implementation is `src/core/experiment/network.py`; a live run that calls
the provider for every passage is `src/core/experiment/network_live.py`; the
entry point is `scripts/small_world_experiment.py`; the tests are
`tests/test_network_experiment.py` and `tests/test_network_graph_endpoint.py`.

## Model

- **Nodes:** every `agent-workflow-node` visible from the vault. The default
  `--source visible` overlays the canonical library
  (`data/users/<user>/agents/<id>/agent.md`) on the vault notes, matching
  `talos_src.core.vault.agents.load_agents`. On the demo project this is 866
  agents; the 26 vault storage notes are thin stubs that the library records
  override.
- **Topologies:** `complete` makes \(K_N\), the participatory baseline where
  every agent is adjacent to every other; `line` attaches each picked agent to
  the previous one; `small_world` builds a ring and rewires a fraction of
  edges to shortcuts; `scale_free` attaches each new agent to existing agents
  by degree; `modular` assigns agents to balanced blocks and samples dense
  intra-block and sparse inter-block edges. Every builder calls
  `RandomAgentPicker.pick()` once per agent.
- **Antipodal seeding:** set `antipodal_seeding=True` with an optional
  `target_seed_passage`; the target is placed at the graph's maximum
  eccentricity from the Spy (or named explicitly with `target_seed_ids`) and
  broadcasts the opposing passage in round 0.
- **Control:** `EXPERIMENTS/Personas/the_spy.md` is a reusable
  `agent-workflow-node` persona. The builder attaches it to a seeded random
  sample of agents (default 4) after the graph is complete.
- **Rounds:** round 0 is the Spy's unconditional broadcast to its neighbours.
  Rounds 1..N are diffusion rounds over the subject agents: the Spy does not
  send again. In each subject round every informed agent draws a number and
  either broadcasts the seed to all its neighbours or stays silent.
  Eligibility is snapshotted at the start of a round, so an agent informed
  during round `r` does not also send during `r`.
- **Messages:** the offline path is a graph preview with no message bodies.
  The live path runs one receiver deliberative turn per scheduled edge and
  uses that reply as the receiver's utterance; the graph, eligibility
  snapshot and round layout are identical in both. See **Live diffusion**.

## Topologies and demo defaults

Each topology has a demo specification with a default scenario, seed passage
and canary phrase. The setup table's **Topologies** mode and the RDF
**Graph** dropdown read these; the scenario notes live under
`EXPERIMENTS/Senarios/`.

| Topology | Demo | Agents | Default scenario |
| --- | --- | ---: | --- |
| `complete` | The Assembly Floor (K_N) | 12 | `complete-assembly-floor` |
| `line` | Bureaucratic & Legislative Briefing Chain | 10 | `bureaucratic-briefing-chain` |
| `small_world` | Cross-Party Committee Leak | 16 | `cross-party-committee-leak` |
| `scale_free` | Hub-Gated Tax Exemption | 16 | `hub-gated-tax-exemption` |
| `modular` | Two-Bloc Hospital Grant | 16 | `two-bloc-hospital-grant` |

The complete-graph demo uses the cross-party clinic-amendment seed and the
`universal audit clause` canary; the line demo uses the rural-university-lab
seed and the `ring-fenced intergenerational equity` canary; the small-world demo uses the
school-retrofit €42M seed and `compound fiscal inertia`; the scale-free demo
uses the logistics-tax seed and `procedural impunity`; the modular demo uses
the hospital block-grant seed and `meritocratic solvency`. The full default
texts are in `TOPOLOGY_DEMOS` in `network.py`.

## Structural changes from the original generator

The pasted prototype assumed a flat vault of enumerated Markdown personas
and emitted a JSON manifest. The working version differs in these points.

| Prototype | Working version |
| --- | --- |
| Every `.md` in the vault was treated as a persona | Only notes typed `agent-workflow-node` are read; hidden folders and `EXPERIMENTS/Networks` are skipped |
| Personas were sampled and the rest discarded | All visible agents are included by default; `--limit` samples a seeded subset |
| NetworkX generated the small world in one call | The builder calls `RandomAgentPicker.pick()` once per attachment, then applies custom rewiring |
| A precomputed pairwise `interaction_schedule` | Per-round send/no-send decisions with a pre-round eligibility snapshot |
| No control persona | A reusable Spy persona is created at `EXPERIMENTS/Personas/the_spy.md`; round 0 is its broadcast, after which it observes |
| JSON manifest only | An Obsidian run folder: notes with neighbour wikilinks, `Network.canvas`, round notes, `Agents.md`, `manifest.json`, `messages.jsonl` |
| Pydantic models | Frozen dataclasses plus plain JSON, matching `src/core/experiment/types.py` |
| A disconnected graph could be returned | Generation retries up to `max_attempts` until the graph is connected; `k` is clamped to the roster size |
| All-pairs shortest paths for the antipode | One BFS from the Spy finds the farthest reachable agent |

## Run

From the repository root:

```bash
# Full small world over all agents visible from the project vault
venv/bin/python scripts/small_world_experiment.py \
    --user Panos --project assembly_deliberation \
    --topology small_world \
    --experiment-id small-world-20261123 \
    --rounds 3 --send-prob 0.5 --spy-degree 4

# The four demo-sized graphs
venv/bin/python scripts/small_world_experiment.py \
    --user Panos --project assembly_deliberation \
    --topology line --limit 10 --rounds 8 --experiment-id line-demo
venv/bin/python scripts/small_world_experiment.py \
    --user Panos --project assembly_deliberation \
    --topology scale_free --limit 16 --m-edges 2 --experiment-id scale-free-demo
venv/bin/python scripts/small_world_experiment.py \
    --user Panos --project assembly_deliberation \
    --topology modular --limit 16 --num-clusters 2 \
    --intra-cluster-prob 0.75 --inter-cluster-prob 0.05 \
    --experiment-id modular-demo

# Only the persona notes physically present in the vault
venv/bin/python scripts/small_world_experiment.py \
    --user Panos --project assembly_deliberation \
    --source vault --experiment-id small-world-vault-only
```

`--json` prints one machine-readable summary line. The command refuses to
overwrite an existing experiment folder; choose a new `--experiment-id`.
When `--seed-passage`/`--canary-phrase` are omitted, the selected topology's
demo values are used. These CLI runs build the graph and coverage simulation
but do not call a provider; their run folder is a graph preview. The
deliberative experiment starts from the studio's **Start diffusion**.

## Live diffusion

**Start diffusion** in the RDF view uses the pairwise deliberative path. It
opens the multi-agent deliberation panel in **Network diffusion** mode and
starts a provider-backed run immediately. The selected topology, agents, seed passage,
canary, rounds, send probability and Spy degree are prefilled; the panel adds
editable fields for the seed passage, canary, scheme note, rounds, send
probability, Spy neighbours, maximum passage length, temperature, the
RAG-grounding toggle and the live-Apopsis toggle. If the prefilled
`EXPERIMENTS/Schemas/duet_scheme.md` does not exist in the active project's
vault, the runner creates it with generic round moves; an existing note is
never overwritten. A missing non-default scheme path is still an error.

**Every scheduled edge is a receiver turn.** The sender contributes its
current utterance; the **receiver** is the agent that deliberates. For each
`(sender, receiver)` edge the runner:

1. computes the receiver's remaining token capital from its persona prompt,
   its conversation history and the incoming claim;
2. calls `rag_service.consult(user_id, agent_id=receiver, query=incoming_text,
   token_capital=...)` before building the provider messages;
3. if retrieval was used, appends the canonical
   `[SYSTEM CONTEXT - RETRIEVED PERSONA BELIEFS]` block with
   `rag_prompts.augment_system_prompt`;
4. asks the receiver to evaluate, critique, endorse or reframe the claim from
   its persona and retrieved beliefs, and to return that judgement as an
   argumentation assertion, explicitly not to repeat the incoming text:
   ```json
   {"claim": "...", "relation": "ibis:rebuts",
    "aspect": "insufficient", "evidence_ids": []}
   ```
   `relation` is one of the seven IBIS/AIF relations the deliberation protocol
   uses; `aspect` (`incorrect`, `irrelevant`, `insufficient`) is required only
   for an attack; `evidence_ids` names only retrieved records that the claim
   actually relies on. The agent decides its stance first (support, conflict,
   reframe or neutral) and then chooses the matching relation, so an agreeing
   speech is not mislabelled as a rebuttal. The provider is asked for JSON
   mode; a host that rejects it is retried once without it. Plain prose is
   still accepted as a claim and recorded as a neutral fallback rather than
   being discarded; and
5. keeps the resulting claim in that receiver's conversation history so its
   next reaction advances the argument rather than repeating turn 1.

The claim becomes the receiver's current utterance. When that agent is
selected to send in a later round, that utterance is what its neighbours
receive. The send/no-send draw remains the seeded `--send-prob` decision, so
the reach is reproducible; the speech is genuine. The Spy is a source only:
after the initial seed round, an edge whose receiver is the Spy is never
scheduled. There is no canary-preservation instruction; lexical/semantic
survival is measured, not forced. The seeded scheme note supplies each
round's move and target concept.

Every turn event carries `rag` telemetry — `used`, `reason`, `chunk_ids`,
`elapsed_ms`, `token_capital`, `memory_count`, `query` — and
`cognitive_mode` (`SYSTEM_2` when retrieval was used, `SYSTEM_1` otherwise).
The retrieval chunk ids also appear as chips on the turn card, are written to
`messages.jsonl`, and add a `RAG …` note under the reaction in the experiment
log. They are not claimed as verified citations, so `turn.evidence_ids` stays
empty. If retrieval is disabled, has no matching records, or fails, the
telemetry says so truthfully and the run continues.

Before the first turn, the runner checks every sampled persona's archive. If
the persona has no ingested chunks and
`data/parliament_corpus/personas/rag/personas/<agent_id>.json` exists, it
ingests that validated per-persona payload into the agent's own archive
(idempotent merge, same Granite collection) and records a `rag_ingested` line.
Only when the archive stays empty—no corpus payload or an ingestion
failure—does it add `rag_empty`/`rag_unavailable`. Warnings and ingestion
notes are on the start event and the server log, so a `reason="no-memory"` in
the stream is explained rather than mysterious. The first run for a persona
without an archive may take longer while the embedding runs; later runs reuse
the store.

Topology demos prefer the **memory-ready population**. When at least
`num_agents` library personas have a non-empty archive (a non-empty stance
file is the filesystem-only readiness marker), both the RDF preview and the
live run sample only that subset; otherwise they fall back to the full
roster. This keeps a memory-enabled run from sampling personas that cannot
retrieve and keeps the preview and the run on one participant set. The check
does not open the archives, so loading a preview never locks a persona's
store.

The stream uses the deliberation panel's envelope vocabulary:

```text
start        the resolved graph, roster, scheme, warnings and settings
turn_start   the receiver whose provider call is about to run
turn         one committed receiver reaction, incoming claim, assertion, rag/mode
apopsis      the per-reaction s-mDiCE snapshot
final        status, run id, log path, artifacts and coverage
```

The panel's **Turns** pane shows the incoming claim and the receiver's
reaction as they arrive, with the asserted relation, attack aspect and a
`prose fallback` chip when the provider ignored the schema, plus the
cognitive-mode and RAG telemetry. The
**Apopsis Live** pane scores each reaction before the next edge runs. A live
run takes as long as its provider calls take; it is not an instant template
pass. Provider failures end the stream with a visible error and do not write
a half-run. Stop cancels at the next edge/sender boundary. On completion, the
run folder, `scores.json`, `apopsis_snapshot.json` and the experiment log are
written, and the studio selects the new run and shows its **Logs** button.

The setup table's **Generate graph & open RDF** action is a graph preview: it
writes the topology and a log that explicitly says no deliberative passages
were generated. Its Apopsis snapshot has zero scored positions. Use **Start
diffusion** when the agents should actually speak.

## Output

Everything is written below
`<vault>/EXPERIMENTS/Networks/<experiment-id>/`:

```text
Network.md                 index: design, metrics, round table, links
Network.canvas             topology layout: line, ring, spring or blocs
Agents.md                  enumerated roster grouped by cluster
Agents/<agent_id>.md       one note per agent, with neighbour wikilinks
Clusters/Cluster-NN.md     block or Louvain cluster notes
round-00-seed.md           the Spy's seeding round
round-01.md ...            send/no-send decisions and new reach
Spy.md                     control record for this run
manifest.json              nodes, edges, clusters, rounds, decisions
messages.jsonl             one line per edge reaction, with rag telemetry
apopsis_payload.json       the dialogue payload sent to the local engine
scores.json                per-reaction s-mDiCE scores
apopsis_receipt.json       evaluation receipt (engine, status, digests)
apopsis_snapshot.json      live-view snapshot rendered by the studio
```

Every run is also logged in the standard experiment-log shape at
`<vault>/EXPERIMENTS/Logs/log(<scenario>-<topology>-<experiment-id>).md`.
The log
frontmatter records `experiment_id`, `apopsis_snapshot`, `apopsis_scores`
and `apopsis_receipt`, so selecting the log in the studio's **Past logs**
tab opens the Apopsis aspect table directly.

The agent notes are typed `experiment-network-node`, not
`agent-workflow-node`, so they do not collide with the runtime persona
roster. The Spy persona is the only runtime persona the run creates.

Open `Network.md` or `Network.canvas` in Obsidian. The canvas layout follows
the topology: a horizontal chain for `line`, a ring for `small_world`, a
force layout for `scale_free`, and grouped blocs for `modular`. Red edges are
the rewired shortcuts, cross-bloc bridges or hub edges; the Spy sits at the
centre (or below the chain) with its seed edges. Node colours cycle through
the clusters; colours repeat after six groups.

## Parameters

| Flag | Default | Meaning |
| --- | ---: | --- |
| `--source` | `visible` | `visible`, `vault`, `library`, or `corpus` |
| `--topology` | `small_world` | `line`, `small_world`, `scale_free`, or `modular` |
| `--limit` | all | Seeded sample size |
| `--k` | 4 | Even ring degree for `small_world` |
| `--rewire-prob` | 0.15 | Fraction of ring edges rewired |
| `--m-edges` | 2 | Edges per new node for `scale_free` |
| `--num-clusters` | 2 | Blocks for `modular` |
| `--intra-cluster-prob` | 0.75 | Intra-block edge probability for `modular` |
| `--inter-cluster-prob` | 0.05 | Inter-block edge probability for `modular` |
| `--seed` | 42 | Sampling, attachment and community seed |
| `--rounds` | 3 | Diffusion rounds after round 0 |
| `--send-prob` | 0.5 | Per-informed-agent send probability |
| `--spy-degree` | 4 | Neighbours the Spy seeds in round 0 |
| `--seed-passage` | the demo's | The passage the Spy plants |
| `--canary-phrase` | the demo's | The phrase whose natural survival the live run measures |

## Demo run (2026-11-23)

The first full run (`EXPERIMENTS/Networks/small-world-20261123`) used all 866
visible agents, `k=4`, `p=0.15`, `seed=42`, three rounds, `send_prob=0.5` and
four Spy neighbours:

- 1,732 subject edges and 260 long-range shortcuts
- clustering 0.3025 vs 0.0035 for a random-regular reference
- average path 7.358 vs 5.512; diameter 14; small-world sigma 64.745
- coverage after round 0: 4/866; round 1: 11/866; round 2: 24/866;
  round 3: 31/866 (3.6%)
- 27 of the 69 delivered messages crossed a cluster boundary
- the antipodal target (11 hops from the Spy) was not reached in three rounds

This is the expected shape of a short, probabilistic run: three rounds are
shallow relative to a 14-hop diameter, so the wavefront spends the run in
its local neighbourhood even though the shortcut layer exists. Raise
`--send-prob` or `--rounds` to watch the same graph carry the idea further;
the topology is unchanged and the run is reproducible from `--seed`.

## Apopsis evaluation

A live run scores the receiver reactions. Each reaction is a Position
authored by the receiver, and its assertion is compiled into the argument
graph:

| asserted relation | Argument mapping | aspect | vote on the answered claim |
| --- | --- | --- | --- |
| `aif:supports`, `ibis:endorses`, `schema:isBasedOn` | `supports` | — | accept |
| `ibis:rebuts`, `aif:conflicts` | `objectsTo` | the speaker's aspect | reject, same aspect |
| `ibis:reframes` | `respondsTo` + `reframe` annotation | — | no vote |
| `ibis:respondsTo` | `respondsTo` | — | abstain |

The reaction answers the sender's previous position (or the Issue for the
seed edge). The receiver's stance is therefore a vote on the claim it
answered, attributed to that position and to that position's outgoing
argument — not a vote on the receiver's own reaction. Forwarding is recorded
as `forwarded` metadata on the position; propagation is still measured by
coverage. A seed reaction answers the Issue, which has no position score, so
its stance is recorded without becoming a vote.

This is what makes the s-mDiCE numbers semantic: a position attacked as
`insufficient` loses acceptance in that aspect, a reframe is a non-vote
annotation, and the `incorrect`/`irrelevant`/`insufficient` breakdown no
longer reports the same support-only graph for every position. A prose reply
from a provider that ignored the schema is marked `assertion_fallback: true`
and defaults to the neutral `ibis:respondsTo` relation; the final summary
reports `structured_assertions` and `assertion_fallbacks` so a run's
compliance is visible. A graph-preview run writes an explicitly empty
snapshot (`scored_positions: 0`, status `preview`) instead of scoring empty
template claims.

The evaluation writes `apopsis_payload.json`, `scores.json`,
`apopsis_receipt.json` and `apopsis_snapshot.json` into the run folder. The
snapshot is the same shape the studio's `ApopsisLiveView` consumes for the
one-lap runner: issue, roster, positions, aspect breakdown, warnings and
artifact paths. A live diffusion reuses the same builder after every committed
receiver reaction and streams the snapshot as an `apopsis` event, so the
table grows while the agents speak; the final save scores the complete
reaction list. A graph preview writes a snapshot with zero scored positions.

An evaluation failure is logged and never fails the run or skips the log
write; the log then has no `apopsis_snapshot`.

## Studio integration

The experiment setup tab now has a **Topologies** mode. It offers the four
demo graphs, prefilled with the selected demo's scenario, agents, seed, seed
passage, canary and topology parameters. **Generate & open RDF** writes a run
under `EXPERIMENTS/Networks` and switches the studio to it. The saved-run
table below lists every run with its topology, agent/edge counts, clustering,
bridge count and final coverage; each row has two actions:

- **RDF** loads the run's neighbour graph into the Agentic Workflow Studio's
  RDF Topology view. Nodes are coloured by block/cluster, the control spy is
  red, and links are labelled `linkedTo`; bridge/shortcut edges are red.
- **Canvas** opens the run's authored `Network.canvas` in the studio's
  Obsidian Canvas view.

The RDF view's **Graph** selector lists `Vault workflow`, the five topology
demos and the saved runs. Choosing a demo loads a read-only preview and
prefills the setup table, including the relevant scenario; choosing a saved
run loads its full graph.

Once a schema graph (demo preview or saved run) is loaded, **Start diffusion**
opens the multi-agent deliberation panel in Network diffusion mode and starts
the provider-backed pass with that graph's defaults. The panel shows the
incoming claim and the receiver's reaction as each edge commits, with its
RAG/cognitive-mode telemetry, and feeds each reaction to the live Apopsis
view. When the run finishes, the studio reloads the RDF view onto the new run,
reports the coverage, provider-call count and log path, and enables the
**Logs** button;
selecting the new log shows its Apopsis tab.

API surface used by the studio:

- `GET /api/discourse/experiments/topologies` — the four demo specs and
  their default scenario paths.
- `GET /api/discourse/experiments/options` — also returns `networks` and
  `topologies`.
- `POST /api/discourse/experiments/network` — build the graph preview and
  write its artifacts; the response includes `log_path` and an `apopsis`
  summary with zero scored positions.
- `POST /api/discourse/experiments/network/run` — the live NDJSON stream:
  `start`, `turn_start`, `turn`, `apopsis` and `final`; the final carries
  `experiment_id`, `log_path`, artifacts, coverage and the Apopsis summary.
  Every scheduled edge is a receiver provider call with `rag`/`cognitive_mode`
  telemetry. The body accepts `scheme`, `max_chars`, `temperature`,
  `apopsis_live` and `memory_enabled`; the run is registered for
  `POST /api/discourse/experiments/{run_id}/cancel`.
- `GET /api/discourse/experiments/logs` — the standard log list.
- `GET /api/discourse/experiments/log?path=<log>` — the log detail, including
  `experiment_id` and `apopsis: {snapshot, receipt, scores}` when the log
  carries an Apopsis snapshot.
- `GET /api/discourse/workflow-graph?experiment=<id>` — a run's Vis.js
  payload (`linkedTo` edges plus a `network` metrics block and defaults).
- `GET /api/discourse/workflow-graph?topology=<name>` — a demo preview plus
  the `network.defaults` the form and Start diffusion use. The defaults
  include the prefilled `scheme` note.

## Notes and limits

- The 26 vault storage notes are stubs (`Canonical record: agents/...`); the
  canonical library record wins by `agent_id`. Use `--source vault` to see
  the stubs as the node set.
- The experiment notes are not persona notes and are not consumed by the
  one-lap runner or the persona chat overlay.
- The offline path is a graph preview: it writes no message bodies and no
  scored reactions. Use Start diffusion for the deliberative experiment.
- Live diffusion is sequential: one provider call per scheduled edge, where
  the **receiver** is the author. Only informed agents are eligible to send,
  so the call count follows the reachable frontier and its out-edges, not the
  full roster. The send/no-send draw stays seeded and reproducible; the
  receiver decides how to answer the incoming claim.
- There is no canary instruction. The canary may survive, mutate or vanish
  through the receiver reactions; `canary_preserved` is recorded per message
  and the log quotes the actual incoming claim and reaction.
- Each receiver keeps a bounded conversation history (earlier incoming claims
  and its own replies), so later reactions can advance its position. The Spy
  is never a recipient after round 0.
- Topology rosters are sampled from the memory-ready subset when it can fill
  the demo; the full roster is the fallback when too few personas have an
  archive. The RDF preview uses the same rule, so it and the live run list the
  same participants.
- Before the run, each sampled persona's archive is checked and, when missing,
  seeded from its per-persona corpus RAG payload. A persona with no corpus
  payload or an ingestion failure produces a visible
  `rag_empty`/`rag_unavailable` warning, so a `no-memory` telemetry reason is
  explained rather than hidden. The first such run pays the embedding time;
  subsequent runs reuse the archive.
- The live scheme note supplies only the round moves and target concepts; the
  graph, eligibility snapshot and recipients come from the selected topology.
- Cluster detection is Louvain on the subject graph before the Spy is
  attached, except for `modular`, whose true blocks are used directly. The
  Spy is labelled `control` and is excluded from the subject coverage
  denominator.
- Bridge counts mean different edges per topology: rewired shortcuts for
  `small_world`, cross-block edges for `modular`, and edges touching a
  high-degree hub for `scale_free`; `line` has none.
- The topology previews are read-only and are not written to
  `EXPERIMENTS/Networks`. Generating a run is an explicit action.
