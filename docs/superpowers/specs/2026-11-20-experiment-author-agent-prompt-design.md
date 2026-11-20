# Experiment Author Agent — Prompt and Validator Design

**Date:** 2026-11-20
**Status:** Proposed — awaiting approval
**Deliverables:** `docs/EXPERIMENT_AUTHOR_AGENT.md`, `scripts/validate_experiment.py`, `tests/test_validate_experiment.py`
**Runtime source of truth:** `src/core/experiment/vault.py`, `src/core/vault/canvas_parser.py`, `src/core/vault/agents.py`

## 1. Intent

Turn a natural-language experiment idea into a runnable canvas-driven deliberation experiment. The authoring agent works with direct read/write access to a project's research vault, selects or authors the cast, writes the scenario note and schema canvas, and does not report success until the repository's own planner accepts the pair.

The prompt exists because the runtime is stricter than the file formats suggest. A canvas can look structurally valid in Obsidian and still be rejected: two outgoing edges count as a branch, an unreachable agent fails the plan, a closed loop chooses its opener from canvas array order, and a missing persona note destroys the cast silently unless the planner refuses it. Prose alone is a weak guarantee, so the prompt is paired with an executable validator.

## 2. Goals

- Given an experiment idea, produce exactly the artifacts a run needs: one scenario `.md`, one schema `.canvas`, and any new persona `.md` notes the cast requires.
- Prefer existing persona notes; author new ones only when the idea needs a perspective the vault does not have.
- Encode the actual runtime contract, including the non-obvious rules: scenario/schema independence, single-lap chain, opener selection, topic extraction, statement limits, persona resolution.
- Translate ideas that assume branching, repeated rounds, or parallel sub-debates into the nearest supported single-lap chain, and report the distortion rather than hiding it.
- Validate the written files through the real `load_scenario` / `load_schema` / `build_plan` code, not through a reimplementation.
- Never overwrite existing user files or mutate existing persona notes without an explicit request.

## 3. Non-goals and anti-goals

- **Non-goal:** changing the experiment parser, planner, runner, router or UI.
- **Non-goal:** supporting branching, fork/join, multi-lap runs, or repeated speakers. The prompt must not emit canvases the planner rejects.
- **Non-goal:** migrating vault personas into the canonical agent library, or writing library records.
- **Anti-goal:** generating a scenario that names a schema or cast. The 2026-11-12 amendment made the two inputs independent; authored scenarios must omit `schema` and `cast`.
- **Anti-goal:** declaring success from a visual inspection of the canvas or from JSON parsing alone. Success means the planner returns a plan.
- **Anti-goal:** fabricating a participant with no basis in the idea or the vault just to hit a cast size.

## 4. Runtime constraints the prompt must teach

These are verified against the code, not inferred from the design spec (which contains pre-amendment passages).

**Scenario**
- Lives under `EXPERIMENTS/Senarios/` or `EXPERIMENTS/Scenarios/`.
- Frontmatter `type: experiment-topic` is mandatory. `title` defaults to the file stem. `max_chars` is an integer in `[100, 4000]`, default `600`.
- The body's first H2 matching `Experiment topic` or `Topic` (case-insensitive) is the only text an agent sees. The section ends at the next H2. With no such heading, the whole body is the topic.
- Topic must be non-empty and at most 8000 characters.
- The scenario names no cast and no schema.

**Schema**
- Lives under `EXPERIMENTS/Schemas/` and is JSON with `nodes` and `edges` lists.
- File nodes whose target note has `type: agent-workflow-node` become cast candidates. The note body is the system prompt and must be non-empty. `agent_id` comes from frontmatter or the note stem; the library record for a matching id overrides a vault note.
- At least two agent nodes are required. The same `agent_id` may not appear twice.
- Each speaker has exactly one outgoing pass edge. A second outgoing edge is a branch and is refused.
- The chain starts at the only agent with no incoming edge. In a pure cycle every agent has an incoming edge, so the runner starts at the first agent node in the canvas `nodes` array. The intended opener must therefore be first in array order for a closed loop.
- Every agent must be reached by the chain. Consecutive cast members must have a direct pass edge. The last speaker may have one closing edge back to the opener, which makes the run a closed loop.
- Text nodes are annotations or relays. A text node used in an edge path must have exactly one outgoing edge and must eventually reach an agent. Safer: use text nodes as annotations with no edges.
- File references are vault-relative (or Verse-relative) paths that resolve inside the research vault. `..` and absolute paths are refused. Missing `.md` nodes fail the schema.
- Node ids must be unique and non-empty; every edge needs `fromNode` and `toNode`.

**Persona notes**
- Frontmatter `type: agent-workflow-node`; `agent_id` (or file stem) is the routing key; `title`/`label` is the display name; `model`, `temperature`, `pipeline`, `seed`, `top_p`, `max_tokens` are optional. The body is the system prompt.
- New authored personas default to `EXPERIMENTS/Personas/<agent_id>.md`. The vault parser scans the whole research vault, so this location resolves.
- An id collision with an existing vault note or canonical library record is forbidden.

**Run-time visibility**
- Each agent sees its persona prompt, the topic, its own private consideration, and (after turn one) only the previous statement. It never sees the transcript. Personas must be designed for that condition.

## 5. Approaches considered

1. **Self-contained prompt + executable validator — chosen.** All rules, templates and craft guidance live in the prompt; a script imports the real loaders and prints the turn chain or the exact planner error. Works without the script where the repo is absent, but the agent is required to run it when present.
2. **Self-contained prompt only.** Simpler, but prose-only self-checking does not reliably catch branch, reachability, opener-order and path errors.
3. **Lean repo-grounded prompt.** Points the agent at the parser modules and design spec. Shorter, but the spec contains stale pre-amendment passages, code is easy to misread, and the prompt fails outside this repository.

Approach 1 was selected because the planner's failures are concrete and executable, and a validator converts "the canvas looks right" into "the planner printed this chain."

## 6. Design

### 6.1 Prompt document — `docs/EXPERIMENT_AUTHOR_AGENT.md`

A system prompt addressed to a tool-using authoring agent. Sections:

1. **Role and success condition.** Author a runnable experiment; success is the planner printing a complete turn chain, not files existing.
2. **Inputs and discovery.** The idea from the user; the vault root; optional constraints (named participants, cast size, open/closed, `max_chars`). Discovery: persona notes by frontmatter type, existing scenarios/schemas, canonical library ids, naming collisions.
3. **Non-negotiable runtime contract.** The rules in §4, phrased as prohibitions and invariants.
4. **Workflow**, in order:
   - **Recon:** resolve the vault, list personas (id, label, model, first lines of prompt), read nearest existing scenarios/schemas for local conventions, detect id/name collisions.
   - **Design brief:** research question, topic, cast table (reuse/new, perspective, why needed), topology and order, `max_chars`, translated constraints. Ask one targeted question only if the idea has no determinable subject; otherwise proceed and record assumptions.
   - **Write personas first:** new notes only, exact frontmatter and a crafted system prompt.
   - **Write the schema second:** opener first in `nodes`, one pass edge per speaker, optional closing edge, a no-edge text annotation, stable coordinates.
   - **Write the scenario last:** exact frontmatter and topic section, no `schema`/`cast`, no overwrite.
   - **Validate:** run `scripts/validate_experiment.py` when the repo is present; otherwise perform the embedded checklist. Repair and rerun until `OK`.
   - **Report:** paths written, derived chain, reused vs new personas, `max_chars`, assumptions, and any distortion between the idea and the supported topology.
5. **Craft guidance.** Topic as a self-contained decision brief; persona voice, stake, signature move, red line; distinct perspectives that can actually disagree; no meta-commentary about machinery; statement discipline.
6. **Failure behaviour.** Stop and report on: missing vault root, an idea that cannot be faithfully reduced to one chain, no credible persona and no basis to author one, a target path that would overwrite user work, or validation that still fails after repair.
7. **Appendix.** Copy-ready templates for all three file types, one complete worked example (three agents, closed loop), a common-mistakes table mapped to the exact planner errors, and the validator command.

The prompt uses concrete tool names (Read/Grep/Write/Bash) for the Claude Code harness, with a one-line note that another harness should substitute equivalents.

### 6.2 Validator — `scripts/validate_experiment.py`

CLI:

```
python scripts/validate_experiment.py --vault PATH \
    --scenario PATH_OR_STEM --schema PATH_OR_STEM [--json]
```

- Inserts the repository root on `sys.path`, imports `load_scenario`, `load_schema`, `build_plan`, `ExperimentError` from `src.core.experiment.vault`.
- Resolves paths through the same functions a run uses; no parallel parser.
- Prints, on success, a compact report: scenario title, topic length, `max_chars`, schema name, agent count, derived cast order, turn count, closed-loop flag, warnings. With `--json`, the same data as one JSON object.
- Prints `INVALID: <message>` on `ExperimentError` / `CanvasParseError` / `FileNotFoundError`, and exits 1. Usage/import failures exit 2. Exit 0 is the only success signal.
- Does not write to the vault. It is a read-only gate the authoring agent runs after its own writes.

Tests use real temp vaults and real files, not mocks:
- valid open chain → exit 0 and the expected cast order;
- valid closed loop → exit 0 and `closed_loop: true`;
- branch, disconnected agent, missing pass edge, duplicate agent, missing persona note, bad `max_chars` → exit 1 with the planner's message;
- `--json` shape;
- scenario stem and schema stem resolution.

### 6.3 Verification beyond unit tests

- Run the validator against a seeded temp vault containing the tests' real Markdown and canvas files.
- End-to-end prompt smoke test: dispatch a fresh tool-using agent with the finished prompt and a sample idea into a throwaway vault; then run the validator on what it wrote. This is the proof that the prompt, not just the validator, works. Expected failure paths (idea requiring branching, missing vault) are exercised separately.

## 7. Decisions made in this design

- Scenario folder: use `EXPERIMENTS/Senarios` if it exists, else `EXPERIMENTS/Scenarios`, else create `EXPERIMENTS/Scenarios`. Recall the code lists `Senarios` first.
- New personas go under `EXPERIMENTS/Personas/` unless the vault has an unambiguous existing persona folder; never modify existing persona notes.
- Authored scenarios omit `schema` and `cast` even though the older creation form still writes them.
- Closed-loop opener rule is stated explicitly and the prompt requires the opener to be first in `nodes` for every schema, not only cycles.
- Text annotations carry no edges; relays are mentioned as a runtime fact but not used in generated schemas.
- The validator reports the plan; it does not attempt repairs.

## 8. What is left to the builder

- Exact wording and ordering of the prompt sections; the templates and worked example.
- The validator's report formatting and the test fixture layout.
- Whether to additionally wrap the prompt as a `.claude/agents/experiment-author.md` definition. Not in scope unless requested.
