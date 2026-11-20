# Experiment Author Agent — Prompt and Validator Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Give a tool-using agent an authoritative prompt for turning a natural-language idea into a runnable scenario + schema experiment, backed by a validator that runs the repository's real planner.

**Architecture:** A self-contained Markdown system prompt teaches discovery, experiment design, and the exact file contracts; a read-only CLI imports `talos_src.core.experiment.vault` and prints the derived chain or the planner's exact error. Tests drive real temp vaults through the real script, and a final smoke test has a fresh agent author an experiment from the prompt alone.

**Tech Stack:** Python 3.10, pytest 9, `python-frontmatter`, the `talos_src` backend alias, `venv/bin/python`.

**Spec:** `docs/superpowers/specs/2026-11-20-experiment-author-agent-prompt-design.md`

## Global Constraints

- Do **not** commit or push; the user has not requested it.
- Import the backend as `talos_src`, never `src` (`docs/README.md`: the bare name `src` belongs to Digital_Humanities). Mirror the bootstrap in `scripts/benchmark_deliberation.py`.
- The validator is read-only. It must not write to the vault or repair files.
- Do not modify `src/core/experiment/`, `src/core/vault/`, the router, or the frontend.
- Tests use real temp vaults and real Markdown/JSON files, never mocks.
- Exact runtime values: scenario `type: experiment-topic`; `max_chars` integer in `[100, 4000]`, default `600`; topic non-empty and ≤ `8000` chars; schema ≥ 2 distinct agents; one outgoing pass edge per speaker; every agent reachable; cast is one lap; closing edge is `last → first`; closed-loop opener is the first agent node in the canvas `nodes` array.
- New authored personas live under `EXPERIMENTS/Personas/<agent_id>.md`; authored scenarios omit `schema` and `cast`.
- Never overwrite an existing file or mutate an existing persona note.

## Review Focus

- **Closed-loop opener order.** In a pure cycle the planner starts at the first agent node in the `nodes` array, not at a node with no incoming edge. Expected: the validator's `cast:` line names the intended opener. Pinned by `test_closed_loop_opener_follows_canvas_node_order`.
- **Text annotation nodes.** A text node with no edges is ignored; one used as a relay must have exactly one outgoing edge. Expected: annotations do not change the cast. Pinned by `test_text_annotation_without_edges_is_ignored`.
- **Topic extraction boundary.** A second H2 silently ends the topic, so prose in `## Run notes` never reaches agents. Expected: only the `## Experiment topic` section is counted. Pinned by `test_topic_stops_at_the_next_h2`.
- **Empty persona body.** A valid-looking note with no body produces an empty system prompt and the planner refuses. Expected: exit 1 naming the agent. Pinned by `test_empty_persona_prompt_is_rejected`.
- **Path escape.** A canvas file reference with `..` or an absolute path must not resolve outside the vault. Expected: refused as a missing note. Pinned by `test_file_reference_outside_the_vault_is_refused`.

---

### Task 1: Validator CLI and its tests

**Files:**
- Create: `scripts/validate_experiment.py`
- Create: `tests/test_validate_experiment.py`

**Interfaces:**
- Consumes: `talos_src.core.experiment.vault.load_scenario(vault: Path, requested: str) -> Scenario`, `load_schema(vault: Path, requested: str = "", user_id: Optional[str] = None) -> SchemaPlan`, `build_plan(scenario: Scenario, schema: SchemaPlan, max_chars: Optional[int] = None) -> ExperimentPlan`; `talos_src.core.experiment.types.ExperimentError`; `talos_src.core.vault.canvas_parser.CanvasParseError`.
- Produces: CLI `python scripts/validate_experiment.py --vault PATH --scenario PATH_OR_STEM --schema PATH_OR_STEM [--json]`; exit `0` valid, `1` invalid, `2` bootstrap/usage failure; `main(argv: Optional[Sequence[str]] = None) -> int`.

- [ ] **Step 1: Write the first failing test**

Create `tests/test_validate_experiment.py` with stdlib/pytest only and these helpers:

```python
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = PROJECT_ROOT / "scripts" / "validate_experiment.py"

def _agent_note(path, agent_id, label, body):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "---\n"
        f"type: agent-workflow-node\nagent_id: {agent_id}\ntitle: {label}\n"
        "model: default\ntemperature: 0.3\n"
        "---\n\n"
        f"{body}\n", encoding="utf-8")

def _scenario(path, title="Harbour", max_chars=None,
              topic="Decide the fate of the harbour."):
    meta = "type: experiment-topic\n" f"title: {title}\n"
    if max_chars is not None:
        meta += f"max_chars: {max_chars}\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f"---\n{meta}---\n\n# {title}\n\n## Experiment topic\n\n"
        f"{topic}\n\n## Run notes\n\nNever send this line.\n",
        encoding="utf-8")

def _canvas(path, refs, edges, extra_nodes=()):
    path.parent.mkdir(parents=True, exist_ok=True)
    nodes = [{"id": node_id, "type": "file", "file": ref,
              "x": 0, "y": 0, "width": 300, "height": 200}
             for node_id, ref in refs] + list(extra_nodes)
    path.write_text(json.dumps({"nodes": nodes, "edges": [
        {"id": f"e{i}", "fromNode": s, "toNode": t}
        for i, (s, t) in enumerate(edges, start=1)]}), encoding="utf-8")

def _vault(tmp_path):
    vault = tmp_path / "Verse" / "02.research_vault"
    cast = vault / "04_Workflows" / "cast"
    _agent_note(cast / "alpha.md", "alpha", "Alpha", "You are Alpha.")
    _agent_note(cast / "beta.md", "beta", "Beta", "You are Beta.")
    _agent_note(cast / "gamma.md", "gamma", "Gamma", "You are Gamma.")
    _scenario(vault / "EXPERIMENTS" / "Senarios" / "Harbour.md")
    _canvas(vault / "EXPERIMENTS" / "Schemas" / "triad.canvas",
            [("n1", "04_Workflows/cast/alpha.md"),
             ("n2", "04_Workflows/cast/beta.md"),
             ("n3", "04_Workflows/cast/gamma.md")],
            [("n1", "n2"), ("n2", "n3"), ("n3", "n1")])
    return vault

def _run(vault, scenario="Harbour", schema="triad", as_json=False):
    args = [sys.executable, str(SCRIPT), "--vault", str(vault),
            "--scenario", scenario, "--schema", schema]
    if as_json:
        args.append("--json")
    return subprocess.run(args, capture_output=True, text=True,
                          cwd=str(PROJECT_ROOT))
```

Then the first test:

```python
def test_valid_closed_loop_reports_the_chain(tmp_path):
    result = _run(_vault(tmp_path))
    assert result.returncode == 0, result.stderr
    assert "OK" in result.stdout
    assert "cast: alpha → beta → gamma → alpha" in result.stdout
    assert "closed_loop: true" in result.stdout
```

- [ ] **Step 2: Run it to verify it fails**

Run: `venv/bin/python -m pytest tests/test_validate_experiment.py::test_valid_closed_loop_reports_the_chain -v`

Expected: FAIL because `scripts/validate_experiment.py` does not exist (`FileNotFoundError` from `subprocess`).

- [ ] **Step 3: Implement the script**

Create `scripts/validate_experiment.py` with this interface:

```python
#!/usr/bin/env python3
"""Validate an experiment scenario + schema pair through the real planner."""
from __future__ import annotations
import argparse, importlib.util, json, sys
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]

def _bootstrap_backend() -> None:
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.append(str(PROJECT_ROOT))
    if "talos_src" not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            "talos_src", PROJECT_ROOT / "src" / "__init__.py",
            submodule_search_locations=[str(PROJECT_ROOT / "src")])
        if spec is None or spec.loader is None:
            raise RuntimeError("cannot locate the talos_src backend package")
        module = importlib.util.module_from_spec(spec)
        sys.modules["talos_src"] = module
        spec.loader.exec_module(module)
    from talos_src import paths
    paths.bind_engine_paths()

def _report(plan) -> Dict[str, Any]: ...
def _human(report: Dict[str, Any]) -> str: ...
def main(argv: Optional[Sequence[str]] = None) -> int: ...

if __name__ == "__main__":
    raise SystemExit(main())
```

`main` behavior:
- `argparse` flags `--vault`, `--scenario`, `--schema` (all required), `--json` (store_true).
- Call `_bootstrap_backend()` and import `ExperimentError`, `load_scenario`, `load_schema`, `build_plan`, `CanvasParseError` inside a `try`; on any `Exception`, print `ERROR: <exc>` to stderr and return `2`.
- Load and plan inside a second `try`; catch `(ExperimentError, CanvasParseError, FileNotFoundError, OSError)`.
- On failure: with `--json`, `print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False))`; otherwise `print(f"INVALID: {exc}", file=sys.stderr)`; return `1`.
- On success: build a report dict with `ok: True`, `scenario` (`title`, `path`, `max_chars`, `topic_chars=len(plan.scenario.topic)`), `schema` (`name`, `path`, `agents=len(plan.schema.agents)`, `edges=len(plan.schema.edges)`), `cast=[a.agent_id for a in plan.cast]`, `turns` (`index`, `speaker`, `target` or `None`, `closes_loop`), `closed_loop`, `warnings=list(plan.warnings)`. With `--json`, print the dict as one JSON line; otherwise print:

```text
OK
scenario: <title> (max_chars=<n>, topic_chars=<n>)
schema: <name> (agents=<n>, edges=<n>)
cast: <id> → <id> [→ <first id>]
turns: <n>
closed_loop: <true|false>
warnings: <comma list or none>
```

- Return `0`.

- [ ] **Step 4: Run the first test to verify it passes**

Run: `venv/bin/python -m pytest tests/test_validate_experiment.py::test_valid_closed_loop_reports_the_chain -v`

Expected: PASS.

- [ ] **Step 5: Add the remaining validator tests**

Add these tests, reusing the helpers:

```python
def test_valid_open_chain_reports_the_chain(tmp_path):
    vault = _vault(tmp_path)
    _canvas(vault / "EXPERIMENTS/Schemas/triad.canvas",
            [("n1", "04_Workflows/cast/alpha.md"),
             ("n2", "04_Workflows/cast/beta.md"),
             ("n3", "04_Workflows/cast/gamma.md")],
            [("n1", "n2"), ("n2", "n3")])
    result = _run(vault)
    assert result.returncode == 0, result.stderr
    assert "cast: alpha → beta → gamma" in result.stdout
    assert "closed_loop: false" in result.stdout

def test_json_output_is_machine_readable(tmp_path):
    result = _run(_vault(tmp_path), as_json=True)
    assert result.returncode == 0, result.stderr
    data = json.loads(result.stdout)
    assert data["ok"] is True
    assert data["cast"] == ["alpha", "beta", "gamma"]
    assert data["closed_loop"] is True
    assert data["turns"][-1] == {"index": 3, "speaker": "gamma",
                                 "target": "alpha", "closes_loop": True}

def test_closed_loop_opener_follows_canvas_node_order(tmp_path):
    vault = _vault(tmp_path)
    _canvas(vault / "EXPERIMENTS/Schemas/triad.canvas",
            [("n2", "04_Workflows/cast/beta.md"),
             ("n3", "04_Workflows/cast/gamma.md"),
             ("n1", "04_Workflows/cast/alpha.md")],
            [("n2", "n3"), ("n3", "n1"), ("n1", "n2")])
    result = _run(vault)
    assert result.returncode == 0, result.stderr
    assert "cast: beta → gamma → alpha → beta" in result.stdout

def test_text_annotation_without_edges_is_ignored(tmp_path):
    vault = _vault(tmp_path)
    _canvas(vault / "EXPERIMENTS/Schemas/triad.canvas",
            [("n1", "04_Workflows/cast/alpha.md"),
             ("n2", "04_Workflows/cast/beta.md"),
             ("n3", "04_Workflows/cast/gamma.md")],
            [("n1", "n2"), ("n2", "n3"), ("n3", "n1")],
            extra_nodes=[{"id": "note", "type": "text", "text": "A → B → C → A"}])
    result = _run(vault)
    assert result.returncode == 0, result.stderr
    assert "schema: triad (agents=3, edges=3)" in result.stdout

def test_branch_is_rejected(tmp_path):
    vault = _vault(tmp_path)
    _canvas(vault / "EXPERIMENTS/Schemas/triad.canvas",
            [("n1", "04_Workflows/cast/alpha.md"),
             ("n2", "04_Workflows/cast/beta.md"),
             ("n3", "04_Workflows/cast/gamma.md")],
            [("n1", "n2"), ("n1", "n3")])
    result = _run(vault)
    assert result.returncode == 1
    assert "schema branches at alpha" in result.stderr

def test_disconnected_agent_is_rejected(tmp_path):
    vault = _vault(tmp_path)
    _canvas(vault / "EXPERIMENTS/Schemas/triad.canvas",
            [("n1", "04_Workflows/cast/alpha.md"),
             ("n2", "04_Workflows/cast/beta.md"),
             ("n3", "04_Workflows/cast/gamma.md")],
            [("n1", "n2")])
    result = _run(vault)
    assert result.returncode == 1
    assert "schema does not connect: gamma" in result.stderr

def test_duplicate_agent_is_rejected(tmp_path):
    vault = _vault(tmp_path)
    _canvas(vault / "EXPERIMENTS/Schemas/triad.canvas",
            [("n1", "04_Workflows/cast/alpha.md"),
             ("n2", "04_Workflows/cast/alpha.md"),
             ("n3", "04_Workflows/cast/beta.md")],
            [("n1", "n3"), ("n3", "n1")])
    result = _run(vault)
    assert result.returncode == 1
    assert "agent 'alpha' appears twice" in result.stderr

def test_missing_persona_note_is_rejected(tmp_path):
    vault = _vault(tmp_path)
    _canvas(vault / "EXPERIMENTS/Schemas/triad.canvas",
            [("n1", "04_Workflows/cast/alpha.md"),
             ("n2", "04_Workflows/cast/missing.md"),
             ("n3", "04_Workflows/cast/gamma.md")],
            [("n1", "n2"), ("n2", "n3"), ("n3", "n1")])
    result = _run(vault)
    assert result.returncode == 1
    assert "is missing from the vault" in result.stderr

def test_bad_max_chars_is_rejected(tmp_path):
    vault = _vault(tmp_path)
    _scenario(vault / "EXPERIMENTS/Senarios/Harbour.md", max_chars=50)
    result = _run(vault)
    assert result.returncode == 1
    assert "max_chars must be between 100 and 4000" in result.stderr

def test_empty_persona_prompt_is_rejected(tmp_path):
    vault = _vault(tmp_path)
    _agent_note(vault / "04_Workflows/cast/alpha.md", "alpha", "Alpha", "")
    result = _run(vault)
    assert result.returncode == 1
    assert "agent 'alpha' has an empty system prompt" in result.stderr

def test_topic_stops_at_the_next_h2(tmp_path):
    vault = _vault(tmp_path)
    _scenario(vault / "EXPERIMENTS/Senarios/Harbour.md", topic="Decide.")
    result = _run(vault, as_json=True)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["scenario"]["topic_chars"] == 7

def test_file_reference_outside_the_vault_is_refused(tmp_path):
    vault = _vault(tmp_path)
    outside = tmp_path / "outside.md"
    _agent_note(outside, "outside", "Outside", "You are Outside.")
    _canvas(vault / "EXPERIMENTS/Schemas/triad.canvas",
            [("n1", "04_Workflows/cast/alpha.md"),
             ("n2", "../../outside.md"),
             ("n3", "04_Workflows/cast/gamma.md")],
            [("n1", "n2"), ("n2", "n3"), ("n3", "n1")])
    result = _run(vault)
    assert result.returncode == 1
    assert "is missing from the vault" in result.stderr

def test_unreadable_canvas_is_rejected(tmp_path):
    vault = _vault(tmp_path)
    (vault / "EXPERIMENTS/Schemas/triad.canvas").write_text("{not json")
    result = _run(vault)
    assert result.returncode == 1
    assert "Could not read canvas" in result.stderr
```

Note: `test_empty_persona_prompt_is_rejected` writes a note whose body is `"\n"`; the parser yields an empty `systemPrompt`, and `build_plan` refuses. If a trailing newline still counts as non-empty, change `_agent_note` to write no body separator at all and assert the same message.

- [ ] **Step 6: Run the full validator test file**

Run: `venv/bin/python -m pytest tests/test_validate_experiment.py -v`

Expected: all tests PASS. If `test_empty_persona_prompt_is_rejected` fails because the body is `"\n"`, adjust the file writer to emit only the frontmatter block; the assertion stays.

- [ ] **Step 7: Verify the CLI by hand against a real temp vault**

Run the script directly on the test fixture shape:

```bash
venv/bin/python scripts/validate_experiment.py --vault /tmp/... --scenario Harbour --schema triad
```

Expected: `OK`, the `cast:` line, `closed_loop: true`, exit `0`. Then run it with a branched canvas and confirm `INVALID:` on stderr and exit `1`.

---

### Task 2: The experiment-author prompt document

**Files:**
- Create: `docs/EXPERIMENT_AUTHOR_AGENT.md`

**Interfaces:**
- Consumes: the CLI from Task 1 (`scripts/validate_experiment.py --vault --scenario --schema [--json]`).
- Produces: a system prompt a tool-using agent can follow with Read/Grep/Write/Bash; no code interface.

- [ ] **Step 1: Write the prompt with these required H2 sections**

The document must contain exactly these top-level sections (H2), in this order:

1. `## Role` — you author canvas-driven deliberation experiments in an Obsidian research vault. Success is the validator printing a complete chain and exiting 0; files existing is not success.
2. `## Inputs and discovery` — the idea is the user message; resolve the vault root (`Verse/02.research_vault`); list persona notes by `type: agent-workflow-node` (agent_id, title/label, model, first ~200 chars of body); list existing scenarios/schemas for conventions and collisions; check `data/users/<user>/agents/*/agent.md` ids when readable because library records override same-id vault notes; if the vault root is missing or ambiguous, stop and ask.
3. `## Runtime contract` — the hard rules, each a separate bullet:
   - scenario and schema are independent; the scenario names no cast and no schema;
   - one lap only: ≥2 distinct agents, each speaks once, one outgoing pass edge per speaker, every agent reachable, optional closing edge `last → first`;
   - no branches, forks, joins, parallel panels, or repeated rounds;
   - participants are persona notes referenced by canvas file nodes; the canvas cannot define a persona inline;
   - at least two agent nodes; no duplicate `agent_id`; every referenced `.md` must exist and have a non-empty body;
   - the opener is the only agent with no incoming edge; in a closed loop every agent has an incoming edge, so the runner starts at the first agent node in the canvas `nodes` array — put the intended opener first in `nodes` for every schema;
   - only the `## Experiment topic` / `## Topic` section reaches agents; the section ends at the next H2; topic ≤ 8000 chars;
   - `max_chars` is an integer 100–4000, default 600, and bounds public statements only;
   - each agent at run time sees its persona prompt, the topic, its own private consideration, and only the previous statement — never the transcript;
   - file references are vault-relative, never absolute and never containing `..`.
4. `## Workflow` — ordered phases with concrete actions:
   - **Recon** (discover as in Inputs; note local conventions and collisions);
   - **Design brief** (research question; topic; cast table with reused/new, perspective, and why needed; topology and order; `max_chars`; constraints translated);
   - **Write personas first** (`EXPERIMENTS/Personas/<agent_id>.md`, exact template, never modify an existing note);
   - **Write the schema second** (`EXPERIMENTS/Schemas/<name>.canvas`, opener first, one pass edge per speaker, optional closing edge, one no-edge text annotation, stable coordinates);
   - **Write the scenario last** (`EXPERIMENTS/Senarios` if present, else `EXPERIMENTS/Scenarios`, exact template, no `schema`/`cast`);
   - **Validate** (run the CLI from the repo root with `venv/bin/python`; exit 0 required; repair and rerun; if the repo/script is absent, run the embedded checklist);
   - **Report** (paths written, chain, reused/new personas, `max_chars`, assumptions, distortions from the idea, validation result).
   - Include the one-question rule: ask only when the idea has no determinable subject; otherwise proceed and record assumptions.
5. `## File contracts` — three copy-ready templates:
   - Scenario frontmatter `type: experiment-topic`, `title`, `max_chars`; body `# Title`, `## Experiment topic`, topic, `## Run notes` (author-only). No `schema`, no `cast`.
   - Schema JSON with `nodes` and `edges`; agent node shape `{"id","type":"file","file","x","y","width","height"}`; text annotation shape `{"id","type":"text","text","x","y","width","height"}` with no edges; edge shape `{"id","fromNode","fromSide","toNode","toSide","label"}`; node ids equal agent ids; opener first.
   - Persona note frontmatter `type: agent-workflow-node`, unique `agent_id`, `title`, `model: default`, optional `temperature` in `[0, 2]`; body is the non-empty system prompt.
6. `## Design craft` — topic as a self-contained decision brief with stakes and what the final turn must settle; 2–6 contrasting personas; each with identity, stake, epistemic stance, signature move, and red line; distinct voices that can actually disagree; statements that respond to the incoming statement; no meta-commentary about the experiment, scoring, AI, or the instructions.
7. `## Failure behaviour` — stop and report on: missing/ambiguous vault; idea with no determinable subject (one question); an idea that cannot survive reduction to one chain (refuse or report the distortion); no credible persona and no basis to author one; an existing target file (choose a new name, never overwrite); validation still failing after three repair attempts (report the exact `INVALID:` line). Never edit the validator or the runtime to force a pass.
8. `## Appendix: templates, worked example, common mistakes` — a complete 3-agent closed-loop example (scenario + schema JSON + one full persona note, with the other two described in one line each); a common-mistakes table mapping branch, disconnected agent, duplicate persona, missing note, empty prompt, bad `max_chars`, missing `type`, empty topic, and a text relay with ≠1 outgoing edge to the planner's exact messages; the validator command.

- [ ] **Step 2: Verify the required sections exist**

Run: `rg -n '^## ' docs/EXPERIMENT_AUTHOR_AGENT.md`

Expected: the eight H2 headings from Step 1, in order.

- [ ] **Step 3: Verify the contract terms the runtime depends on are present**

Run:

```bash
rg -n 'experiment-topic|agent-workflow-node|max_chars|Experiment topic|closed loop|first agent node|validate_experiment.py|never overwrite|vault-relative' docs/EXPERIMENT_AUTHOR_AGENT.md
```

Expected: at least one hit for every term. Fix any missing term.

- [ ] **Step 4: Read the prompt against the spec's §4**

Check each runtime constraint in `docs/superpowers/specs/2026-11-20-experiment-author-agent-prompt-design.md` §4 against a bullet in `## Runtime contract`. Every constraint needs a bullet; every bullet must be true of the code. Do not add unsupported claims (e.g., multi-lap support, inline personas).

---

### Task 3: End-to-end prompt smoke test

**Files:**
- No repository files. Use a throwaway vault under `$(mktemp -d)`.

**Interfaces:**
- Consumes: `docs/EXPERIMENT_AUTHOR_AGENT.md` and `scripts/validate_experiment.py`.
- Produces: evidence that a fresh agent, given only the prompt and an idea, writes a pair the planner accepts; and that an idea requiring unsupported topology does not produce an invalid pair.

- [ ] **Step 1: Create a throwaway vault with two existing personas**

```bash
ROOT=$(mktemp -d)
VAULT="$ROOT/Verse/02.research_vault"
mkdir -p "$VAULT/04_Workflows/cast" "$VAULT/EXPERIMENTS/Senarios" "$VAULT/EXPERIMENTS/Schemas"
cat > "$VAULT/04_Workflows/cast/transit_planner.md" <<'EOF'
---
type: agent-workflow-node
agent_id: transit_planner
title: The Transit Planner
model: default
temperature: 0.4
---

You are a municipal transit planner. You argue from ridership data, operating
costs, and access equity. You concede a point only when a number forces you to.
EOF
cat > "$VAULT/04_Workflows/cast/fiscal_skeptic.md" <<'EOF'
---
type: agent-workflow-node
agent_id: fiscal_skeptic
title: The Fiscal Skeptic
model: default
temperature: 0.4
---

You are a budget hawk. You demand the funding source, the opportunity cost, and
the failure mode before you accept any public programme. You do not accept
"the city can afford it" as an argument.
EOF
echo "$VAULT"
```

- [ ] **Step 2: Dispatch a fresh agent with only the prompt, the vault, and the idea**

Use the Agent tool with `subagent_type: "general-purpose"` and a prompt that contains only:

```text
Read /mnt/myssd/ISL-CTU/DH_agentic_workflows/docs/EXPERIMENT_AUTHOR_AGENT.md and follow it exactly. You are the experiment-author agent.

Vault root: <VAULT from Step 1>

Experiment idea: Design an experiment on whether the city should make public
transport free at the point of use. The transit planner should open, the fiscal
skeptic should answer, and the planner should close the lap.
```

Do not add format hints or answers. The agent must discover the personas and write the files itself.

- [ ] **Step 3: Inspect and validate what the agent wrote**

```bash
find "$VAULT/EXPERIMENTS" -type f | sort
venv/bin/python scripts/validate_experiment.py --vault "$VAULT" \
  --scenario "$(find "$VAULT/EXPERIMENTS/Senarios" -name '*.md' ! -name 'Harbour.md' | head -1)" \
  --schema "$(find "$VAULT/EXPERIMENTS/Schemas" -name '*.canvas' | head -1)"
```

Expected: exit 0; `cast:` is `transit_planner → fiscal_skeptic → transit_planner` (a closed loop); the scenario names no cast/schema; the schema references the existing persona notes and has no branch.

- [ ] **Step 4: Run the negative topology case**

Dispatch a second fresh agent with the same prompt path and vault, and this idea:

```text
Experiment idea: Run two independent three-person panels on the same question
in parallel, then have a judge compare their conclusions.
```

After it returns, run the validator on any new files it wrote. Pass criteria: it either (a) writes a single-chain experiment that validates, and its report names the reduction from two panels to one chain; or (b) refuses and writes nothing, naming the unsupported topology. A branched or otherwise invalid canvas is a failure.

- [ ] **Step 5: Record the evidence**

Report the exact validator output for both cases, the files written, and any assumption the agent made. If either case fails, revise the prompt (Task 2), rerun Task 3, and only then report completion.

---

## Self-Review

- **Spec coverage:** §6.1 prompt sections → Task 2; §6.2 validator CLI, exit codes, report, `--json` → Task 1; §6.2 tests → Task 1 Steps 5–6; §6.3 real temp vault + end-to-end smoke → Task 3; §7 decisions (scenario folder, persona folder, no `schema`/`cast`, opener-first, no relays, validator reports only) → Global Constraints and Task 2.
- **Step scan:** Each test step names the test and its assertions; each code step names the CLI, flags, exit codes and report fields; no "handle edge cases" lines.
- **Type consistency:** `main(argv: Optional[Sequence[str]] = None) -> int` is used only in Task 1; Task 2 references the CLI flags exactly; `plan.cast`, `plan.turns`, `plan.closed_loop`, `plan.warnings` match `src/core/experiment/types.py`.
- **Review Focus:** all five lines point to a named test in Task 1; the closed-loop opener also has a smoke-test assertion in Task 3 Step 3.
- **Proportion:** the plan is longer than the spec only because it carries exact test assertions and CLI behavior; it contains no prompt prose or script flesh.
