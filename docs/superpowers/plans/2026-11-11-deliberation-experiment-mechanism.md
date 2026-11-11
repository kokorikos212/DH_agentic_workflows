# Deliberation Experiment Mechanism Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add an "Initiate deliberation experiment" button that runs a canvas-wired cast through private consideration and a pass chain, appends every thought and statement to one Obsidian Markdown log, streams the same text into a telemetry terminal, and lists/reads those logs.

**Architecture:** A new `src/core/experiment` package reads a scenario note (`EXPERIMENTS/Senarios`) and a schema canvas (`EXPERIMENTS/Schemas`), validates the cast against the canvas edges, then runs two provider phases: private consideration, then one public statement per agent following the edge chain. A `Logbook` appends Obsidian-native Markdown (frontmatter, headings, wikilinks, callouts, metric table, end marker) under `EXPERIMENTS/Logs`, and the runner streams the exact appended chunks as NDJSON. A FastAPI router exposes options/preview/run/cancel/logs/log; a React console in the spatial canvas header drives it.

**Tech Stack:** Python 3.10 (venv), FastAPI, `python-frontmatter`, existing `ObsidianCanvasParser` and `load_agents`, OpenAI-compatible client. React 19 + TypeScript + Vite 8 + Tailwind v4 + lucide-react.

**Spec:** `docs/superpowers/specs/2026-11-11-deliberation-experiment-mechanism-design.md`

## Global Constraints

- Do not modify the existing scheme-table deliberation engine (`src/core/deliberation/`), its router, or its tests.
- Vault root is always `resolve_project_dir(user_id, project_id) / "Verse" / "02.research_vault"`. The experiment console may read only `EXPERIMENTS/Senarios` (fallback `EXPERIMENTS/Scenarios`) and `EXPERIMENTS/Schemas`, and may write only `EXPERIMENTS/Logs` and `EXPERIMENTS/Overviews`. Reject absolute paths, `..`, and symlinks that resolve outside those directories.
- A run is one lap: every cast agent speaks exactly once. Base provider calls = `2 × cast size`.
- Each provider call is stateless (`stream=False`, fresh messages). An agent may see only the topic, its own private opinion, and the previous statement.
- Exactly one `final` NDJSON envelope per run stream. Preflight refusal writes nothing and has no `run_id`.
- All experiment responses and streams are `Cache-Control: no-store`; NDJSON also sets `X-Accel-Buffering: no` and uses `application/x-ndjson`.
- Log filenames are deterministic from file stems, never timestamps: `log(<scenario-stem>-<schema-stem>).md`.
- One active run per log file; a second run is refused on-stream.
- The UI button label is exactly **Initiate deliberation experiment**; the console is request-scoped (closing it stops the run).
- The working tree contains unrelated uncommitted changes from earlier work. Stage only the files named by the task; never `git add -A`. Commit messages carry no co-author trailer (user rule). Never commit to sibling engine repositories.
- Frontend commands run with Node 22 on PATH: `export PATH="$HOME/.nvm/versions/node/v22.23.2/bin:$PATH"`. Python tests run as `venv/bin/python -m pytest`.

## Review Focus

Each line names an input class or failure mode the spec implies, and the task whose tests pin it.

1. A cycle schema whose cast omits the closing agent — Task 1 must name the missing agent instead of hanging or dropping a turn.
2. Two canvas nodes resolving to the same `agent_id` — Task 1 refuses with both node paths.
3. An empty or whitespace-only provider reply — Task 4 fails the run and marks the log failed; no empty statement is written.
4. A run section with no end marker (crash) — Task 2's parse test reports `interrupted` and still returns the run.
5. Closing the terminal mid-run — Task 4 writes a cancelled marker and releases both the run and the log reservation.
6. Model text containing `>`, blank lines, or Greek — Task 2 keeps every line inside its callout and `parse_log` recovers the run.
7. Two scenarios sharing a title in different folders — Task 2 derives distinct filenames from file stems.
8. The user's own `circle.canvas` closes its loop through a text note — Task 1 follows the relay to the agent and refuses a branching relay by node id.
9. The derived overview is stale after the cast or topic changes — Task 2b overwrites the canvas on every write; Task 6 clears the shown path when the selection changes.

---

### Task 1: Types, scenario loading, and canvas chain planning

**Files:**
- Create: `src/core/experiment/__init__.py`
- Create: `src/core/experiment/types.py`
- Create: `src/core/experiment/vault.py`
- Test: `tests/test_experiment_vault.py`

**Interfaces:**
- Consumes: `ObsidianCanvasParser` (`parse_canvas`), `load_agents` (`VaultAgent`), `frontmatter`, `resolve_project_dir`.
- Produces: `ExperimentError`, constants, `Scenario`, `SchemaAgent`, `SchemaPlan`, `TurnPlan`, `ExperimentPlan`, `list_scenarios(vault)`, `load_scenario(vault, requested)`, `load_schema(vault, requested)`, `build_plan(scenario, schema, max_chars=None)`, `prepare_plan(user_id, project_id, scenario, schema="", max_chars=None)`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_experiment_vault.py
"""Scenario notes and canvas schemas: real temp vaults, no doubles."""

import json
import sys
from dataclasses import replace
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402,F401 — binds talos_src

from talos_src.core.experiment.types import ExperimentError  # noqa: E402
from talos_src.core.experiment.vault import (  # noqa: E402
    build_plan,
    list_scenarios,
    load_scenario,
    load_schema,
    prepare_plan,
)


def _agent_note(path: Path, agent_id: str, label: str, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "---\n"
        f"type: agent-workflow-node\nagent_id: {agent_id}\ntitle: {label}\n"
        "model: default\ntemperature: 0.3\n"
        "---\n\n"
        f"{body}\n",
        encoding="utf-8",
    )


def _canvas(path: Path, refs, edges) -> None:
    _canvas_json(
        path,
        [{"id": node_id, "type": "file", "file": ref, "x": 0, "y": 0,
          "width": 300, "height": 200} for node_id, ref in refs],
        edges,
    )


def _canvas_json(path: Path, nodes, edges) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "nodes": nodes,
        "edges": [
            {"id": f"e{index}", "fromNode": source, "toNode": target}
            for index, (source, target) in enumerate(edges, start=1)
        ],
    }), encoding="utf-8")


def _seed(vault: Path) -> None:
    cast = vault / "04_Workflows" / "cast"
    _agent_note(cast / "alpha.md", "alpha", "Alpha", "You are Alpha.")
    _agent_note(cast / "beta.md", "beta", "Beta", "You are Beta.")
    _agent_note(cast / "gamma.md", "gamma", "Gamma", "You are Gamma.")
    _canvas(
        vault / "EXPERIMENTS" / "Schemas" / "triad.canvas",
        [("n1", "04_Workflows/cast/alpha.md"),
         ("n2", "04_Workflows/cast/beta.md"),
         ("n3", "04_Workflows/cast/gamma.md")],
        [("n1", "n2"), ("n2", "n3"), ("n3", "n1")],
    )
    scenario_dir = vault / "EXPERIMENTS" / "Senarios"
    scenario_dir.mkdir(parents=True)
    (scenario_dir / "Harbour.md").write_text(
        "---\n"
        "type: experiment-topic\n"
        "title: Harbour\n"
        "schema: EXPERIMENTS/Schemas/triad.canvas\n"
        "cast: [alpha, beta, gamma]\n"
        "---\n\n"
        "# Harbour\n\n"
        "## Experiment topic\n\n"
        "Decide the fate of the harbour.\n\n"
        "## Run notes\n\n"
        "Never send this line to an agent.\n",
        encoding="utf-8",
    )


@pytest.fixture
def vault(tmp_path):
    root = (tmp_path / "data" / "users" / "alice" / "projects" / "thesis"
            / "Verse" / "02.research_vault")
    _seed(root)
    return root


def test_list_scenarios_reads_topic_notes(vault):
    rows = list_scenarios(vault)
    assert [row["path"] for row in rows] == [
        "EXPERIMENTS/Senarios/Harbour.md"]
    assert rows[0]["title"] == "Harbour"
    assert rows[0]["cast"] == ["alpha", "beta", "gamma"]
    assert rows[0]["max_chars"] == 600


def test_topic_uses_only_the_topic_section(vault):
    scenario = load_scenario(vault, "EXPERIMENTS/Senarios/Harbour.md")
    assert scenario.topic == "Decide the fate of the harbour."
    assert "Never send this line" not in scenario.topic


def test_plan_follows_the_cast_and_closes_the_loop(vault):
    plan = build_plan(
        load_scenario(vault, "Harbour"),
        load_schema(vault, "EXPERIMENTS/Schemas/triad.canvas"),
    )
    assert [turn.speaker.agent_id for turn in plan.turns] == [
        "alpha", "beta", "gamma"]
    assert [turn.target.agent_id for turn in plan.turns] == [
        "beta", "gamma", "alpha"]
    assert plan.closed_loop is True
    assert plan.max_chars == 600


def test_plan_follows_edges_through_a_text_relay(vault):
    _canvas_json(
        vault / "EXPERIMENTS" / "Schemas" / "relay.canvas",
        [
            {"id": "a", "type": "file", "file": "04_Workflows/cast/alpha.md",
             "x": 0, "y": 0, "width": 300, "height": 200},
            {"id": "b", "type": "file", "file": "04_Workflows/cast/beta.md",
             "x": 400, "y": 0, "width": 300, "height": 200},
            {"id": "c", "type": "file", "file": "04_Workflows/cast/gamma.md",
             "x": 800, "y": 0, "width": 300, "height": 200},
            {"id": "relay", "type": "text", "text": "[[alpha]]",
             "x": 600, "y": 200, "width": 200, "height": 100},
        ],
        [("a", "b"), ("b", "c"), ("c", "relay"), ("relay", "a")],
    )
    plan = build_plan(load_scenario(vault, "Harbour"),
                      load_schema(vault, "EXPERIMENTS/Schemas/relay.canvas"))
    assert [turn.speaker.agent_id for turn in plan.turns] == [
        "alpha", "beta", "gamma"]
    assert plan.turns[-1].target.agent_id == "alpha"
    assert plan.closed_loop is True
    assert (plan.cast[1].x, plan.cast[1].y) == (400, 0)


def test_text_relay_with_two_outgoing_edges_is_refused(vault):
    _canvas_json(
        vault / "EXPERIMENTS" / "Schemas" / "branching.canvas",
        [
            {"id": "a", "type": "file", "file": "04_Workflows/cast/alpha.md"},
            {"id": "b", "type": "file", "file": "04_Workflows/cast/beta.md"},
            {"id": "c", "type": "file", "file": "04_Workflows/cast/gamma.md"},
            {"id": "relay", "type": "text", "text": "branch"},
        ],
        [("a", "b"), ("b", "c"), ("c", "relay"), ("relay", "a"),
         ("relay", "b")],
    )
    with pytest.raises(ExperimentError, match="relay"):
        load_schema(vault, "EXPERIMENTS/Schemas/branching.canvas")


def test_plan_rejects_a_missing_pass_edge(vault):
    _canvas(
        vault / "EXPERIMENTS" / "Schemas" / "open.canvas",
        [("n1", "04_Workflows/cast/alpha.md"),
         ("n2", "04_Workflows/cast/beta.md"),
         ("n3", "04_Workflows/cast/gamma.md")],
        [("n1", "n2")],
    )
    scenario = load_scenario(vault, "Harbour")
    scenario = replace(scenario, schema="EXPERIMENTS/Schemas/open.canvas")
    with pytest.raises(ExperimentError, match="beta.*gamma"):
        build_plan(scenario, load_schema(vault, "open"))


def test_plan_rejects_duplicate_agent_nodes(vault):
    _agent_note(vault / "05_Archive" / "AlphaAgain.md",
                "alpha", "Alpha Again", "A duplicate persona.")
    # A second canvas node pointing at the duplicate note resolves the same id.
    _canvas(
        vault / "EXPERIMENTS" / "Schemas" / "dup.canvas",
        [("n1", "04_Workflows/cast/alpha.md"),
         ("n2", "05_Archive/AlphaAgain.md"),
         ("n3", "04_Workflows/cast/beta.md")],
        [("n1", "n3")],
    )
    with pytest.raises(ExperimentError, match="alpha"):
        load_schema(vault, "EXPERIMENTS/Schemas/dup.canvas")


def test_plan_rejects_an_omitted_agent(vault):
    scenario = replace(load_scenario(vault, "Harbour"),
                       cast=("alpha", "beta"))
    with pytest.raises(ExperimentError, match="gamma"):
        build_plan(scenario, load_schema(vault, "triad"))


def test_plan_derives_a_cycle_start_when_cast_is_absent(vault):
    scenario = replace(load_scenario(vault, "Harbour"), cast=())
    plan = build_plan(scenario, load_schema(vault, "triad"))
    assert [turn.speaker.agent_id for turn in plan.turns] == [
        "alpha", "beta", "gamma"]


def test_prepare_plan_resolves_the_project_vault(tmp_path, monkeypatch):
    from src.config import config as dh_config
    monkeypatch.setattr(dh_config, "project_root", tmp_path)
    (tmp_path / "data" / "users" / "alice" / "projects" / "thesis"
     / "Verse" / "02.research_vault").mkdir(parents=True)
    _seed(tmp_path / "data" / "users" / "alice" / "projects" / "thesis"
          / "Verse" / "02.research_vault")
    plan = prepare_plan("alice", "thesis", "Harbour")
    assert plan.scenario.title == "Harbour"


def test_scenario_path_outside_the_senarios_folder_is_refused(vault):
    outside = vault / "04_Workflows" / "cast" / "alpha.md"
    with pytest.raises(ExperimentError, match="not found"):
        load_scenario(vault, str(outside))
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `venv/bin/python -m pytest tests/test_experiment_vault.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'talos_src.core.experiment'`.

- [ ] **Step 3: Create the types and constants**

`src/core/experiment/types.py`:

```python
"""Dataclasses and constants for the canvas-driven experiment mechanism."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

EXPERIMENTS_DIR = "EXPERIMENTS"
SCENARIO_DIRS = (
    "EXPERIMENTS/Senarios",
    "EXPERIMENTS/Scenarios",
)
SCHEMA_DIR = "EXPERIMENTS/Schemas"
LOG_DIR = "EXPERIMENTS/Logs"
SCENARIO_TYPE = "experiment-topic"
LOG_TYPE = "experiment-log"

DEFAULT_STATEMENT_CHARS = 600
MIN_STATEMENT_CHARS = 100
MAX_STATEMENT_CHARS = 4000
MAX_TOPIC_CHARS = 8000

STATUS_COMPLETE = "complete"
STATUS_CANCELLED = "cancelled"
STATUS_FAILED = "failed"
STATUS_INTERRUPTED = "interrupted"


class ExperimentError(ValueError):
    """A scenario, schema or run request is unusable."""


@dataclass(frozen=True)
class Scenario:
    title: str
    path: str                 # vault-relative
    schema: str               # vault-relative, from frontmatter
    cast: Tuple[str, ...]     # declared order; empty means derive
    max_chars: int
    topic: str
    sha256: str


@dataclass(frozen=True)
class SchemaAgent:
    agent_id: str
    label: str
    note_path: str            # vault-relative .md path
    model: str
    temperature: Optional[float]
    system_prompt: str
    x: float = 0.0            # canvas position, for the overview layout
    y: float = 0.0


@dataclass(frozen=True)
class SchemaPlan:
    name: str
    path: str                 # vault-relative
    sha256: str
    agents: Tuple[SchemaAgent, ...]           # canvas array order
    edges: Tuple[Tuple[str, str], ...]        # agent_id -> agent_id


@dataclass(frozen=True)
class TurnPlan:
    index: int                # 1-based
    speaker: SchemaAgent
    target: Optional[SchemaAgent]
    closes_loop: bool = False


@dataclass(frozen=True)
class ExperimentPlan:
    scenario: Scenario
    schema: SchemaPlan
    cast: Tuple[SchemaAgent, ...]
    turns: Tuple[TurnPlan, ...]
    max_chars: int
    closed_loop: bool
    warnings: Tuple[str, ...] = ()
```

- [ ] **Step 4: Implement scenario and schema loading**

`src/core/experiment/vault.py` public functions and the helpers they need:

- `_vault_root(user_id, project_id)` → `resolve_project_dir(...) / "Verse" / "02.research_vault"`.
- `_resolve_under(base: Path, requested: str, suffix: str, kind: str)`:
  - strip; any rejection (empty, absolute, traversing outside `base`, wrong suffix, not a file, missing) raises `ExperimentError(f"{kind} '{raw}' not found in '{base}'.")`;
  - try `(base / requested).resolve()` and accept only when it `is_relative_to(base)` and has the suffix and is a file;
  - if `requested` has no separator, match uniquely by stem under `base`; ambiguity names both paths in the message.
- `_sha256(path)` → `hashlib.sha256(path.read_bytes()).hexdigest()`.
- `list_scenarios(vault)`:
  - iterate each existing dir in `SCENARIO_DIRS`, glob `*.md`;
  - `frontmatter.load`; skip notes whose `type != "experiment-topic"` (they are not scenarios);
  - a malformed topic note is an entry with `error` (mirror `list_canvases`), never a crash;
  - return `{"title", "path", "schema", "cast", "max_chars", "error?"}` sorted by path.
- `load_scenario(vault, requested)`:
  - resolve without leaving the scenario dirs: reject empty/absolute; with a separator, resolve `vault / requested` and require it to be a file under one of the existing `SCENARIO_DIRS`; without a separator, match by stem across those dirs uniquely; every failure raises `ExperimentError(f"Scenario '{requested}' not found in {dirs}.")`;
  - parse `frontmatter.load`;
  - require `type == "experiment-topic"` (message: `note must declare type: experiment-topic`);
  - `title = metadata.get("title") or path.stem`;
  - `schema = str(metadata.get("schema") or "").strip()`; require non-empty;
  - `cast = tuple(str(x).strip() for x in metadata.get("cast") or [] if str(x).strip())`; a `cast` that is not a list raises `ExperimentError("cast must be a list of agent ids")`;
  - `max_chars = int(metadata.get("max_chars") or DEFAULT_STATEMENT_CHARS)`; reject non-int with a clear message;
  - `topic = _extract_topic(post.content)`; require non-empty and ≤ `MAX_TOPIC_CHARS`;
  - return `Scenario(..., sha256=_sha256(path))`.
- `_extract_topic(body)`:
  - regex `^##\s+(experiment topic|topic)\s*$` (case-insensitive, multiline);
  - if found, take from the end of that heading to the next `^##\s` heading; strip;
  - otherwise return the whole body stripped.
- `load_schema(vault, requested)`:
  - resolve under `vault / SCHEMA_DIR`;
  - `parsed = ObsidianCanvasParser(path, vault).parse_canvas()`;
  - build `node_id -> agent_id` from `parsed["nodes"]` where `is_agent` is true; if two nodes map to one id, raise `ExperimentError` naming the id and both `node["file"]` values;
  - join each agent node to `load_agents(vault)` by `agent_id` for `model`, `temperature` and the authoritative `system_prompt`; `load_agents` returns a `List[VaultAgent]`, so build `{agent.agent_id: agent for agent in load_agents(vault)}`; missing persona → error; carry the canvas node's `x` and `y` onto the `SchemaAgent` so the overview can reuse the schema layout;
  - edges: for each raw edge, map `fromNode`/`toNode`; keep only agent→agent pairs. A **text** target is a relay: follow its single outgoing edge (recursively, with a visited set) until an agent node is reached; a text node reached with zero or more than one outgoing edge raises `ExperimentError` naming the node id. Only the target is resolved through relays; an edge whose source is not an agent is ignored;
  - require ≥ 2 agent nodes;
  - return `SchemaPlan(name=parsed["canvas_name"], path=parsed["path"], sha256=_sha256(path), agents=..., edges=...)`.
- `build_plan(scenario, schema, max_chars=None)`:
  - effective max = `max_chars if max_chars is not None else scenario.max_chars`; validate `MIN_STATEMENT_CHARS ≤ max ≤ MAX_STATEMENT_CHARS`;
  - declared cast: require `len(set(cast)) == len(cast)`; require exact set equality with schema agent ids, naming missing and extra ids;
  - absent cast: `_derive_cast(schema)` — start at the first agent (canvas order) with no incoming agent edge, else the first agent; walk unique outgoing edges; a branch raises `ExperimentError("schema branches at <id>; declare cast in the scenario")`; a walk that does not visit every agent raises the same class of error naming the unvisited ids;
  - every cast agent must have a non-empty `system_prompt` (error names the agent);
  - turns: `TurnPlan(index=i, speaker=agent, target=next_agent, closes_loop=bool)`; `closed_loop` is true when the last turn's last→first edge exists;
  - require every consecutive pair is in `schema.edges`; a missing pair raises `ExperimentError(f"no pass edge from {a.label} ({a.agent_id}) to {b.label} ({b.agent_id})")`;
  - for a closed loop, last→first must also be an edge; if absent, `closed_loop` is false and `target=None` for the last turn;
  - return `ExperimentPlan`.
- `prepare_plan(user_id, project_id, scenario, schema="", max_chars=None)`:
  - vault = `_vault_root(...)`; if not a directory → error;
  - `loaded = load_scenario(vault, scenario)`;
  - effective schema path = `schema.strip() or loaded.schema`;
  - `load_schema(vault, effective)`; `build_plan(loaded, parsed, max_chars)`.

All imports of `src.config` happen inside `_vault_root` (as elsewhere in the codebase) so `monkeypatch.setattr(dh_config, "project_root", ...)` works.

- [ ] **Step 5: Run the tests to verify they pass**

Run: `venv/bin/python -m pytest tests/test_experiment_vault.py -v`
Expected: PASS, 11 tests.

- [ ] **Step 6: Commit**

```bash
git add src/core/experiment/__init__.py src/core/experiment/types.py src/core/experiment/vault.py tests/test_experiment_vault.py
git commit -m "feat(experiment): resolve scenarios and canvas pass chains"
```

---

### Task 2: The append-only Markdown logbook

**Files:**
- Create: `src/core/experiment/logbook.py`
- Test: `tests/test_experiment_logbook.py`

**Interfaces:**
- Consumes: `ExperimentPlan`, `Scenario`, `SchemaAgent`, `TurnPlan` from Task 1.
- Produces: `CallMetrics`, `ParsedRun`, `ParsedTurn`, `LogSummary`, `slug(text)`, `log_filename(scenario, schema)`, `log_path(vault, scenario, schema)`, `resolve_log_path(vault, requested)`, `Logbook.begin(vault=, plan=, run_id=, started_at=)`, `Logbook.consideration(...)`, `Logbook.phase_b()`, `Logbook.statement(...)`, `Logbook.end(...)`, `parse_log(path, vault=None)`, `list_logs(vault)`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_experiment_logbook.py
"""The logbook writes real Markdown files and reads them back."""

import sys
from dataclasses import replace
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402,F401 — binds talos_src

from talos_src.core.experiment.logbook import (  # noqa: E402
    CallMetrics,
    Logbook,
    list_logs,
    log_filename,
    parse_log,
    resolve_log_path,
    slug,
)
from talos_src.core.experiment.types import (  # noqa: E402
    ExperimentError,
    ExperimentPlan,
    Scenario,
    SchemaAgent,
    SchemaPlan,
    TurnPlan,
)

STARTED = "2026-11-11T14:22:33Z"


def _plan():
    alpha = SchemaAgent("alpha", "Alpha",
                        "04_Workflows/cast/alpha.md", "default", 0.3,
                        "You are Alpha.")
    beta = SchemaAgent("beta", "Beta",
                       "04_Workflows/cast/beta.md", "default", None,
                       "You are Beta.")
    scenario = Scenario(
        title="Theater Deliberation",
        path="EXPERIMENTS/Senarios/Theater Deliberation.md",
        schema="EXPERIMENTS/Schemas/circle.canvas",
        cast=("alpha", "beta"),
        max_chars=600,
        topic="We are the cast.",
        sha256="s" * 64,
    )
    schema = SchemaPlan(
        name="circle",
        path="EXPERIMENTS/Schemas/circle.canvas",
        sha256="c" * 64,
        agents=(alpha, beta),
        edges=(("alpha", "beta"), ("beta", "alpha")),
    )
    turns = (
        TurnPlan(1, alpha, beta),
        TurnPlan(2, beta, alpha, closes_loop=True),
    )
    return ExperimentPlan(scenario, schema, (alpha, beta), turns, 600, True)


def _metrics(phase="consideration", index=1, agent="alpha", target=None):
    return CallMetrics(
        phase=phase, index=index, agent_id=agent, label=agent.title(),
        target=target, model="deepseek-chat", ms=1200,
        prompt_chars=300, completion_chars=120,
        prompt_tokens=80, completion_tokens=20, total_tokens=100,
        attempts=1, truncated=False,
    )


def test_log_filename_comes_from_file_stems():
    plan = _plan()
    assert log_filename(plan.scenario, plan.schema) == (
        "log(theater-deliberation-circle).md")


def test_shared_title_still_gets_distinct_logs_from_file_stems():
    plan = _plan()
    other = replace(plan.scenario,
                    path="EXPERIMENTS/Senarios/Archive/Theater Two.md")
    assert other.title == plan.scenario.title == "Theater Deliberation"
    assert log_filename(other, plan.schema) == "log(theater-two-circle).md"
    assert log_filename(other, plan.schema) != log_filename(
        plan.scenario, plan.schema)


def test_slug_keeps_unicode_letters_and_hyphenates_the_rest():
    assert slug("Θέατρο — Act 1") == "θέατρο-act-1"


def test_begin_writes_frontmatter_once_and_appends_runs(tmp_path):
    plan = _plan()
    book, first = Logbook.begin(
        vault=tmp_path, plan=plan, run_id="run1", started_at=STARTED)
    assert first.startswith("---\ntype: experiment-log")
    assert "[[Theater Deliberation]]" in first
    book.end("complete", rows=[_metrics()])

    book2, second = Logbook.begin(
        vault=tmp_path, plan=plan, run_id="run2", started_at=STARTED)
    text = book.path.read_text(encoding="utf-8")
    assert text.count("type: experiment-log") == 1
    assert text.count("## Run ·") == 2
    assert second.startswith("## Run ·")


def test_callout_keeps_every_line_quoted(tmp_path):
    plan = _plan()
    book, _ = Logbook.begin(
        vault=tmp_path, plan=plan, run_id="run1", started_at=STARTED)
    chunk = book.consideration(
        index=1, agent=plan.cast[0],
        text="first line\n\n> not an escape\nsecond line",
        metrics=_metrics())
    assert "> [!quote]- Private consideration" in chunk
    assert "> first line\n>\n> > not an escape\n> second line" in chunk


def test_statement_and_metrics_table_are_written(tmp_path):
    plan = _plan()
    book, _ = Logbook.begin(
        vault=tmp_path, plan=plan, run_id="run1", started_at=STARTED)
    book.consideration(index=1, agent=plan.cast[0], text="private",
                       metrics=_metrics())
    chunk = book.statement(turn=plan.turns[0], text="public claim",
                           metrics=_metrics("statement", 1, "alpha", "beta"),
                           attempts=1)
    assert "#### Turn 01 · [[04_Workflows/cast/alpha|Alpha]] → " \\
           "[[04_Workflows/cast/beta|Beta]]" in chunk
    end = book.end("complete", rows=[
        _metrics(), _metrics("statement", 1, "alpha", "beta")])
    assert "### Metrics" in end
    assert "| 1 | consideration | alpha | — |" in end
    assert "<!-- run:end run1 · complete -->" in end


def test_parse_log_recovers_runs_turns_and_status(tmp_path):
    plan = _plan()
    book, _ = Logbook.begin(
        vault=tmp_path, plan=plan, run_id="run1", started_at=STARTED)
    book.consideration(index=1, agent=plan.cast[0], text="private",
                       metrics=_metrics())
    book.statement(turn=plan.turns[0], text="public",
                   metrics=_metrics("statement", 1, "alpha", "beta"), attempts=1)
    book.end("complete", rows=[
        _metrics(), _metrics("statement", 1, "alpha", "beta")])
    summary = parse_log(book.path)
    assert summary.path.endswith(
        "EXPERIMENTS/Logs/log(theater-deliberation-circle).md")
    assert summary.title == "log(theater-deliberation-circle)"
    assert summary.scenario == "Theater Deliberation"
    assert summary.runs[0].status == "complete"
    statement = summary.runs[0].turns[1]
    assert statement.agent_id == "alpha"
    assert statement.target == "beta"
    assert statement.ms == 1200


def test_parse_log_marks_a_missing_end_marker_interrupted(tmp_path):
    plan = _plan()
    Logbook.begin(vault=tmp_path, plan=plan, run_id="run1",
                  started_at=STARTED)
    summary = parse_log(
        tmp_path / "EXPERIMENTS" / "Logs" / log_filename(plan.scenario,
                                                         plan.schema))
    assert summary.runs[0].status == "interrupted"


def test_failed_end_marker_carries_the_error(tmp_path):
    plan = _plan()
    book, _ = Logbook.begin(
        vault=tmp_path, plan=plan, run_id="run1", started_at=STARTED)
    end = book.end("failed", error="provider exploded")
    assert "> [!failure] Run failed" in end
    assert "provider exploded" in end
    assert "<!-- run:end run1 · failed -->" in end


def test_list_logs_newest_first(tmp_path):
    plan = _plan()
    book, _ = Logbook.begin(
        vault=tmp_path, plan=plan, run_id="run1",
        started_at="2026-11-11T10:00:00Z")
    book.end("complete")
    later = replace(plan.scenario, title="Later Topic", path="EXPERIMENTS/Senarios/Later.md")
    later_schema = replace(plan.schema, name="other",
                           path="EXPERIMENTS/Schemas/other.canvas")
    book2, _ = Logbook.begin(
        vault=tmp_path, plan=replace(plan, scenario=later, schema=later_schema),
        run_id="run2", started_at="2026-11-11T12:00:00Z")
    book2.end("failed")
    rows = list_logs(tmp_path)
    assert [row.scenario for row in rows] == ["Later Topic",
                                              "Theater Deliberation"]
    assert rows[0].last_status == "failed"


def test_log_path_resolution_refuses_traversal(tmp_path):
    with pytest.raises(ExperimentError):
        resolve_log_path(tmp_path, "../secret.md")
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `venv/bin/python -m pytest tests/test_experiment_logbook.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'talos_src.core.experiment.logbook'`.

- [ ] **Step 3: Implement the writer and parser**

`src/core/experiment/logbook.py`:

- `slug(text)`: NFKC normalize, lowercase, `re.sub(r"[^\w]+", "-", text, flags=re.UNICODE)`, strip `-`; if empty, use `hashlib.sha1(text.encode()).hexdigest()[:8]`.
- `log_filename(scenario, schema)`: `f"log({slug(Path(scenario.path).stem)}-{slug(Path(schema.path).stem)}).md"`.
- `log_path(vault, scenario, schema)`: `vault / LOG_DIR / log_filename(...)`.
- `resolve_log_path(vault, requested)`: reject empty/absolute; resolve under `vault / LOG_DIR`; require `.md`, contained, and a file; bare name resolves uniquely in the Logs folder.
- `_quote(text)`: splitlines; `"> " + line if line else ">"` joined with `\n`; no trailing newline.
- `_anchor(path_stem_no_suffix, label)`: `f"[[{note_path[:-3] if note_path.endswith('.md') else note_path}|{label}]]"` for agents; scenario/schema use `[[stem]]`.
- `CallMetrics` dataclass with the fields above.
- `_metrics_line(metrics, attempts, truncated)`:
  `f"`{metrics.phase} · model={metrics.model} · {metrics.ms} ms · {metrics.completion_chars} chars · tokens {p}/{c} · attempt {attempts}{' · truncated' if truncated else ''}`"`
  with `—` for missing tokens.
- `Logbook`:
  - fields `path`, `relative_path`, `start_offset`, `offset`, `_ended`. `begin` records `start_offset` from the file size before its first write; every `_write` advances `offset`. The runner streams `begin_chunk` at `start_offset` and each later chunk at the offset recorded before that write.
  - `begin(...)`:
    - `path = log_path(...)`; `path.parent.mkdir(parents=True, exist_ok=True)`;
    - header chunk only if `not path.exists()`:
      ```markdown
      ---
      type: experiment-log
      title: "log(theater-deliberation-circle)"
      scenario: "[[Theater Deliberation]]"
      schema: "[[circle.canvas]]"
      created: 2026-11-11
      ---

      # Deliberation log · Theater Deliberation × circle
      ```
    - run chunk:
      ```markdown
      ## Run · {started_at} · {run_id}

      - **Scenario:** [[Theater Deliberation]] (`...path...`)
      - **Schema:** [[circle.canvas]] (`...path...`)
      - **Arrangement:** scenario sha256 `...`, schema sha256 `...`
      - **Cast:** [[...|...]] → ...
      - **Statements:** ≤ {max_chars} chars · closed loop / open chain

      ### Phase A · Private consideration
      ```
    - write header then run via `_write`; return `(book, header + run)`, where `book.start_offset` is the size before the header write and `book.offset` is the size after the run chunk.
  - `phase_b()`: append `### Phase B · Public statements` plus a blank line; return the chunk. The runner calls it once, immediately before the first statement, and streams it.
  - `consideration(index, agent, text, metrics)`: H4 `#### {index:02d} · {anchor}`, blank, callout `> [!quote]- Private consideration`, quoted text, blank, metrics line, newline.
  - `statement(turn, text, metrics, attempts)`: H4 `#### Turn {index:02d} · {speaker anchor} → {target anchor}`, or `#### Turn {index:02d} · {speaker anchor} · close` when there is no target; callout `> [!abstract] Public statement`; quoted; metrics line with attempt/truncated.
  - `end(status, error=None, rows=())`:
    - if `_ended`, return `""`; set `_ended`;
    - if `error`: `> [!failure] Run failed` + quoted error + blank;
    - if `rows`: `### Metrics` + table header + one row per call (phase, agent, target or `—`, chars, ms, tokens or `—`, attempts) + blank;
    - end marker `<!-- run:end {run_id} · {status} -->` + trailing newline;
    - append the index row to `EXPERIMENTS/Logs/Index.md` (create header if absent; append `| started | [[scenario]] | [[schema]] | run_id | status | [[log stem]] |`);
    - return the chunk (not the index row).
  - `_write(chunk)`: open append, write, flush; update `offset += len(chunk.encode("utf-8"))`.
  - Store `run_id` so `end` can write the marker.
- `parse_log(path, vault=None)`:
  - `post = frontmatter.load(path)`; require `type == experiment-log` (else `ExperimentError`);
  - `LogSummary.path` is `str(path)` when `vault` is None, otherwise `path.relative_to(vault).as_posix()`;
  - `title`, `scenario` (strip `[[...]]`), `schema` similarly;
  - split `post.content` on `^## Run · ` headings;
  - per run: parse started/run_id from the heading; `status = "interrupted"` until a line `<!-- run:end {run_id} · {status} -->` is found; parse metrics-table rows under `### Metrics`:
    `| # | Phase | Agent | Target | Chars | ms | Prompt tokens | Completion tokens | Attempts |`;
    skip header/separator; `—` → `None`; build `ParsedTurn`;
  - `last_run_at`/`last_status` from the last parsed run (file order is chronological; append-only).
- `list_logs(vault)`:
  - glob `EXPERIMENTS/Logs/*.md`; skip `Index.md`; parse each with `parse_log(file, vault)`; a broken log is skipped (the other logs still list); return summaries sorted by `last_run_at` descending, path ascending on ties.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `venv/bin/python -m pytest tests/test_experiment_logbook.py -v`
Expected: PASS, 11 tests.

- [ ] **Step 5: Commit**

```bash
git add src/core/experiment/logbook.py tests/test_experiment_logbook.py
git commit -m "feat(experiment): append Obsidian-native run logs"
```

---

### Task 2b: The overview canvas writer

**Files:**
- Create: `src/core/experiment/overview.py`
- Test: `tests/test_experiment_overview.py`

**Interfaces:**
- Consumes: `ExperimentPlan`, `Scenario`, `SchemaPlan`, `SchemaAgent`, `TurnPlan`, `slug` from Task 2.
- Produces: `OVERVIEW_DIR`, `overview_filename(scenario, schema)`, `overview_path(vault, scenario, schema)`, `build_overview(plan) -> Dict[str, Any]`, `write_overview(vault, plan) -> Path`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_experiment_overview.py
"""A derived Obsidian canvas that mirrors the scenario against its schema."""

import json
import sys
from dataclasses import replace
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402,F401 — binds talos_src

from talos_src.core.experiment.overview import (  # noqa: E402
    build_overview,
    overview_filename,
    write_overview,
)
from talos_src.core.experiment.types import TurnPlan  # noqa: E402
from tests.test_experiment_logbook import _plan  # noqa: E402


def test_overview_filename_comes_from_file_stems():
    plan = _plan()
    assert overview_filename(plan.scenario, plan.schema) == (
        "overview(theater-deliberation-circle).canvas")


def test_build_overview_lays_out_the_cast_and_the_chain():
    base = _plan()
    alpha = replace(base.cast[0], x=-600, y=-400)
    beta = replace(base.cast[1], x=200, y=-400)
    plan = replace(
        base, cast=(alpha, beta),
        turns=(TurnPlan(1, alpha, beta),
               TurnPlan(2, beta, alpha, closes_loop=True)),
    )
    canvas = build_overview(plan)
    nodes = {node["id"]: node for node in canvas["nodes"]}

    assert nodes["alpha"] == {
        "id": "alpha", "type": "file",
        "file": "04_Workflows/cast/alpha.md",
        "x": -600, "y": -400, "width": 360, "height": 240,
    }
    groups = [node for node in canvas["nodes"] if node["type"] == "group"]
    assert groups[0]["label"] == "Experiment · Theater Deliberation"
    topic = next(node for node in canvas["nodes"] if node["type"] == "text")
    assert "We are the cast." in topic["text"]
    assert "Alpha → Beta → Alpha" in topic["text"]
    assert "≤ 600" in topic["text"]
    assert canvas["edges"] == [
        {"id": "turn_1_2", "fromNode": "alpha", "toNode": "beta",
         "label": "1 → 2"},
        {"id": "turn_2_1", "fromNode": "beta", "toNode": "alpha",
         "label": "2 → 1"},
    ]


def test_open_chain_has_no_closing_edge():
    base = _plan()
    alpha = replace(base.cast[0], x=0, y=0)
    beta = replace(base.cast[1], x=400, y=0)
    plan = replace(base, cast=(alpha, beta),
                   turns=(TurnPlan(1, alpha, beta),
                          TurnPlan(2, beta, None)),
                   closed_loop=False)
    canvas = build_overview(plan)
    assert [edge["label"] for edge in canvas["edges"]] == ["1 → 2"]
    topic = next(n for n in canvas["nodes"] if n["type"] == "text")
    assert "Alpha → Beta" in topic["text"]
    assert "Alpha → Beta → Alpha" not in topic["text"]


def test_write_overview_writes_and_refreshes(tmp_path):
    plan = _plan()
    path = write_overview(tmp_path, plan)
    assert path == (tmp_path / "EXPERIMENTS" / "Overviews"
                    / "overview(theater-deliberation-circle).canvas")
    data = json.loads(path.read_text(encoding="utf-8"))
    assert len(data["nodes"]) == 4          # group, topic, alpha, beta
    assert len(data["edges"]) == 2

    write_overview(tmp_path, replace(plan, max_chars=400))
    refreshed = json.loads(path.read_text(encoding="utf-8"))
    topic = next(n for n in refreshed["nodes"] if n["type"] == "text")
    assert "≤ 400" in topic["text"]
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `venv/bin/python -m pytest tests/test_experiment_overview.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'talos_src.core.experiment.overview'`.

- [ ] **Step 3: Implement the writer**

`src/core/experiment/overview.py`:

- `OVERVIEW_DIR = "EXPERIMENTS/Overviews"`.
- `overview_filename(scenario, schema)`: `f"overview({slug(Path(scenario.path).stem)}-{slug(Path(schema.path).stem)}).canvas"`.
- `overview_path(vault, scenario, schema)`: `vault / OVERVIEW_DIR / overview_filename(...)`.
- `build_overview(plan)`:
  - cast nodes in `plan.cast` order: `{"id": agent.agent_id, "type": "file", "file": agent.note_path, "x": agent.x, "y": agent.y, "width": 360, "height": 240}`;
  - group: `min_x - 40, min_y - 40`, width `max(x + 360) - min_x + 80`, height `max(y + 240) - min_y + 80`, label `f"Experiment · {plan.scenario.title}"`; emit it **first**;
  - topic text node at `(min_x, min_y - 220)`, `620×180`, text:
    ```markdown
    **{title}**

    {excerpt}

    **Turn order:** {chain}

    Statements ≤ {max_chars} chars · {closed loop|open chain}
    ```
    `excerpt` = topic truncated to 600 chars with `…`; `chain` = labels joined by ` → `, repeating the first label at the end only when `plan.closed_loop`;
  - edges: one per turn that has a target, id `f"turn_{turn.index}_{target_index}"` where `target_index` is the 1-based cast position of the target; label `f"{turn.index} → {target_index}"`. The closing turn therefore reads `{n} → 1`.
- `write_overview(vault, plan)`: `path.parent.mkdir(parents=True, exist_ok=True)`; write `json.dumps(build_overview(plan), ensure_ascii=False, indent=2)` as UTF-8; return the path. Overwrite unconditionally — this artifact is derived.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `venv/bin/python -m pytest tests/test_experiment_overview.py -v`
Expected: PASS, 4 tests.

- [ ] **Step 5: Commit**

```bash
git add src/core/experiment/overview.py tests/test_experiment_overview.py
git commit -m "feat(experiment): derive an overview canvas from the pass schema"
```

---

### Task 3: Prompt builders

**Files:**
- Create: `src/core/experiment/prompts.py`
- Test: `tests/test_experiment_prompts.py`

**Interfaces:**
- Consumes: `Scenario`, `SchemaAgent`, `TurnPlan`.
- Produces: `PRIVATE_MARKER`, `PUBLIC_MARKER`, `build_consideration_prompt(scenario)`, `build_statement_prompt(scenario=, speaker=, target=, private_view=, incoming=, max_chars=, closes_loop=)`, `build_shorten_prompt(text, chars, max_chars)`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_experiment_prompts.py
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402,F401

from talos_src.core.experiment.prompts import (  # noqa: E402
    PRIVATE_MARKER,
    PUBLIC_MARKER,
    build_consideration_prompt,
    build_shorten_prompt,
    build_statement_prompt,
)
from talos_src.core.experiment.types import Scenario, SchemaAgent  # noqa: E402

SCENARIO = Scenario(
    title="Harbour", path="EXPERIMENTS/Senarios/Harbour.md",
    schema="EXPERIMENTS/Schemas/triad.canvas", cast=(),
    max_chars=600, topic="Decide the fate of the harbour.", sha256="s" * 64)
ALPHA = SchemaAgent("alpha", "Alpha", "cast/alpha.md", "default", 0.3, "")
BETA = SchemaAgent("beta", "Beta", "cast/beta.md", "default", None, "")


def test_consideration_prompt_contains_only_the_topic():
    prompt = build_consideration_prompt(SCENARIO)
    assert PRIVATE_MARKER in prompt
    assert "Decide the fate of the harbour." in prompt
    assert "no other participant will read it" in prompt
    assert "Alpha" not in prompt


def test_statement_prompt_carries_private_view_and_incoming_only():
    prompt = build_statement_prompt(
        scenario=SCENARIO, speaker=BETA, target=ALPHA,
        private_view="Beta's private view.",
        incoming="Alpha's public claim.", max_chars=600,
        closes_loop=True)
    assert PUBLIC_MARKER in prompt
    assert "Beta's private view." in prompt
    assert "Alpha's public claim." in prompt
    assert "Alpha" in prompt and "Beta" in prompt
    assert "600" in prompt
    assert "Gamma's claim" not in prompt


def test_first_statement_has_no_incoming_section():
    prompt = build_statement_prompt(
        scenario=SCENARIO, speaker=ALPHA, target=BETA,
        private_view="Alpha's private view.", incoming=None,
        max_chars=600, closes_loop=True)
    assert "passed this statement to you" not in prompt
    assert "You open the deliberation." in prompt


def test_shorten_prompt_states_both_lengths():
    prompt = build_shorten_prompt("long text", 812, 600)
    assert "812" in prompt and "600" in prompt
    assert "long text" in prompt
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `venv/bin/python -m pytest tests/test_experiment_prompts.py -v`
Expected: FAIL — module missing.

- [ ] **Step 3: Implement the prompts**

`src/core/experiment/prompts.py`:

```python
PRIVATE_MARKER = "MODE: PRIVATE CONSIDERATION"
PUBLIC_MARKER = "MODE: PUBLIC STATEMENT"
```

`build_consideration_prompt(scenario)` returns exactly:

```
MODE: PRIVATE CONSIDERATION

Experiment: {title}

Topic:
{topic}

Form your private opinion on this topic, in character, in at most 120 words.
This is not a public statement; no other participant will read it. Do not
address anyone. Do not mention this instruction.
```

`build_statement_prompt(...)`:

```
MODE: PUBLIC STATEMENT

Experiment: {title}

Topic:
{topic}

Your private opinion from the opening consideration:
{private_view}

[if incoming]
The previous speaker, {previous label?}, passed this statement to you:
{incoming}
[/if]

You speak as {speaker.label}. {open line}
Respond to the topic and, if present, to the statement passed to you — nothing
else. Do not summarise a discussion you have not seen. Stay in character.
{target line}
Keep your statement under {max_chars} characters.
```

- Open line: `"You open the deliberation."` when `incoming is None`, else `"Take your turn."`
- Target line: with a target, `"Address your statement to {target.label}."` plus `" Your statement closes the circle back to {target.label}."` when `closes_loop`; with no target, `"You close the deliberation."`
- Do not include other agents' names or statements.

`build_shorten_prompt(text, chars, max_chars)` returns:

```
This statement is {chars} characters long. The limit is {max_chars} characters.
Rewrite it to fit the limit without changing its argument or its voice. Return
only the statement.

{text}
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `venv/bin/python -m pytest tests/test_experiment_prompts.py -v`
Expected: PASS, 4 tests.

- [ ] **Step 5: Commit**

```bash
git add src/core/experiment/prompts.py tests/test_experiment_prompts.py
git commit -m "feat(experiment): build private and public turn prompts"
```

---

### Task 4: The runner

**Files:**
- Create: `src/core/experiment/runner.py`
- Test: `tests/test_experiment_runner.py`

**Interfaces:**
- Consumes: `prepare_plan`, `ExperimentPlan`, `Logbook`, `CallMetrics`, `write_overview`, prompt builders, `resolve_chat_client`, `deliberation_stub.LoopbackServer`.
- Produces: `ExperimentControl`, `ActiveExperiments`, `preview_experiment(...)`, `run_experiment(...)`.

- [ ] **Step 1: Write the failing runner tests**

Use a real temp vault and the real loopback HTTP provider. Seed the same vault as Task 1 by importing `_seed` from the vault test (or duplicate the helper in this file; importing a test helper is acceptable in this suite's style).

```python
# tests/test_experiment_runner.py
"""The real runner against a real loopback OpenAI-compatible server."""

import sys
import threading
import time
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402,F401 — binds talos_src

from talos_src.core.experiment.logbook import log_path  # noqa: E402
from talos_src.core.experiment.runner import (  # noqa: E402
    ActiveExperiments,
    ExperimentControl,
    preview_experiment,
    run_experiment,
)
from talos_src.core.experiment.vault import prepare_plan  # noqa: E402
from tests.deliberation_stub import LoopbackServer  # noqa: E402
from tests.test_experiment_vault import _seed  # noqa: E402


@pytest.fixture
def env(tmp_path, monkeypatch):
    # Same configuration the existing deliberation tests use, so the app
    # resolves the provider exactly as it does in production.
    from src.config import config as dh_config

    monkeypatch.setattr(dh_config, "project_root", tmp_path)
    monkeypatch.setenv("LLM_PROVIDER", "deepseek")
    monkeypatch.delenv("DEEPSEEK_KEY", raising=False)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setattr(dh_config, "llm_provider", "deepseek")
    monkeypatch.setattr(dh_config, "llm_api_key", "")
    monkeypatch.setattr(dh_config, "llm_model", "deepseek-chat")

    with LoopbackServer() as stub:
        monkeypatch.setattr(dh_config, "llm_api_key", "loopback-key")
        monkeypatch.setattr(dh_config, "llm_base_url", stub.base_url)
        vault = (tmp_path / "data" / "users" / "alice" / "projects"
                 / "thesis" / "Verse" / "02.research_vault")
        _seed(vault)
        yield stub, vault


def _run(events_out, **overrides):
    kwargs = dict(
        user_id="alice", project_id="thesis", scenario="Harbour",
        run_id="run1", control=ExperimentControl(),
        active=ActiveExperiments(),
    )
    kwargs.update(overrides)
    for event in run_experiment(**kwargs):
        events_out.append(event)


def test_preview_reports_the_chain(env):
    preview = preview_experiment(
        user_id="alice", project_id="thesis", scenario="Harbour")
    assert preview["ok"] is True
    assert [turn["speaker"] for turn in preview["turns"]] == [
        "alpha", "beta", "gamma"]
    assert preview["turns"][-1]["target"] == "alpha"
    assert preview["provider_calls"] == 6


def test_run_writes_the_whole_log_and_streams_chunks(env):
    stub, vault = env
    stub.state.active_reply = lambda prompt, n: (
        f"PRIVATE-{n}" if "MODE: PRIVATE CONSIDERATION" in prompt
        else f"PUBLIC-{n}")
    events = []
    _run(events)

    start = next(event for event in events if event["type"] == "start")
    appends = [event for event in events if event["type"] == "append"]
    final = next(event for event in events if event["type"] == "final")
    assert start["cast"][0]["agent_id"] == "alpha"
    assert start["overview_path"] == (
        "EXPERIMENTS/Overviews/overview(harbour-triad).canvas")
    assert (vault / start["overview_path"]).is_file()
    assert final["ok"] is True and final["status"] == "complete"
    assert final["turns_completed"] == 3

    log_file = vault / final["log_path"]
    text = log_file.read_text(encoding="utf-8")
    joined = "".join(event["markdown"] for event in appends)
    assert text == joined
    assert "PRIVATE-0" in text and "PUBLIC-5" in text
    assert text.count("> [!quote]- Private consideration") == 3
    assert text.count("> [!abstract] Public statement") == 3
    assert "<!-- run:end run1 · complete -->" in text
    assert len(stub.state.requests) == 6


def test_overview_is_written_before_the_first_provider_call(env):
    stub, vault = env
    stub.state.active_gate = threading.Event()
    stub.state.active_gate_at = 1          # hold alpha's consideration call
    events = []
    worker = threading.Thread(target=lambda: _run(events))
    worker.start()
    deadline = time.monotonic() + 10.0
    while stub.state.active_calls < 1 and time.monotonic() < deadline:
        time.sleep(0.01)
    assert stub.state.active_calls == 1
    start = next(event for event in events if event["type"] == "start")
    overview = vault / start["overview_path"]
    assert overview.is_file()
    stub.state.active_gate.set()
    worker.join(timeout=10.0)
    assert not worker.is_alive()


def test_each_statement_sees_only_the_previous_statement(env):
    stub, _ = env
    stub.state.active_reply = lambda prompt, n: f"TEXT-{n}"
    events = []
    _run(events)

    statements = [
        request for request in stub.state.requests
        if "MODE: PUBLIC STATEMENT" in request["messages"][-1]["content"]
    ]
    assert len(statements) == 3
    turn2 = statements[1]["messages"][-1]["content"]
    assert "TEXT-3" in turn2            # alpha's statement, call index 3
    assert "TEXT-4" not in turn2        # beta's own statement does not exist yet
    assert "TEXT-0" not in turn2        # private opinions are not transcripts
    turn3 = statements[2]["messages"][-1]["content"]
    assert "TEXT-4" in turn3 and "TEXT-3" not in turn3


def test_empty_provider_reply_fails_the_run(env):
    stub, vault = env
    stub.state.active_reply = lambda prompt, n: ""
    events = []
    _run(events)
    final = events[-1]
    assert final["type"] == "final"
    assert final["ok"] is False and final["status"] == "failed"
    text = (vault / final["log_path"]).read_text(encoding="utf-8")
    assert "> [!failure] Run failed" in text
    assert "empty" in final["error"].lower()


def test_provider_error_fails_and_marks_the_log(env):
    stub, vault = env
    stub.state.active_status = 500
    events = []
    _run(events)
    final = events[-1]
    assert final["status"] == "failed"
    text = (vault / final["log_path"]).read_text(encoding="utf-8")
    assert "<!-- run:end run1 · failed -->" in text


def test_cancel_before_the_first_call_stops_and_marks_cancelled(env):
    stub, vault = env
    control = ExperimentControl()
    control.cancel()
    events = []
    _run(events, control=control)
    final = events[-1]
    assert final["status"] == "cancelled"
    assert stub.state.requests == []
    text = (vault / final["log_path"]).read_text(encoding="utf-8")
    assert "<!-- run:end run1 · cancelled -->" in text
    assert "> [!quote]-" not in text


def test_cancel_during_a_call_lets_it_finish_then_stops(env):
    stub, vault = env
    stub.state.active_gate = threading.Event()
    stub.state.active_gate_at = 1          # hold beta's consideration call
    control = ExperimentControl()
    events = []

    worker = threading.Thread(target=lambda: _run(events, control=control))
    worker.start()
    deadline = time.monotonic() + 10.0
    while stub.state.active_calls < 2 and time.monotonic() < deadline:
        time.sleep(0.01)
    assert stub.state.active_calls == 2   # alpha done; beta in flight

    control.cancel()
    stub.state.active_gate.set()
    worker.join(timeout=10.0)
    assert not worker.is_alive()
    final = events[-1]
    assert final["status"] == "cancelled"
    text = (vault / final["log_path"]).read_text(encoding="utf-8")
    # alpha's call finished and was written; beta's finished call is written
    # too before the loop stops at the next boundary.
    assert text.count("> [!quote]-") == 2
    assert "<!-- run:end run1 · cancelled -->" in text


def test_closing_the_generator_writes_the_cancelled_marker(env):
    stub, vault = env
    stub.state.active_reply = lambda prompt, n: f"TEXT-{n}"
    generator = run_experiment(
        user_id="alice", project_id="thesis", scenario="Harbour",
        run_id="run1", control=ExperimentControl(),
        active=ActiveExperiments())
    next(generator)
    next(generator)          # start, then the begin append
    generator.close()
    log_file = vault / "EXPERIMENTS" / "Logs" / (
        "log(harbour-triad).md")
    text = log_file.read_text(encoding="utf-8")
    assert "<!-- run:end run1 · cancelled -->" in text


def test_two_runs_share_one_log_and_append_sections(env):
    events = []
    _run(events, run_id="run1")
    _run(events, run_id="run2")
    _, vault = env
    text = (vault / events[-1]["log_path"]).read_text(encoding="utf-8")
    assert text.count("## Run ·") == 2
    assert text.count("type: experiment-log") == 1


def test_second_run_on_the_same_log_is_refused(env):
    stub, vault = env
    active = ActiveExperiments()
    plan = prepare_plan("alice", "thesis", "Harbour")
    file = log_path(vault, plan.scenario, plan.schema)
    assert active.acquire_log(file, "holder") is True
    try:
        events = []
        _run(events, active=active, control=ExperimentControl())
    finally:
        active.release_log(file, "holder")
    final = events[-1]
    assert final["type"] == "final"
    assert final["ok"] is False
    assert "already" in final["error"].lower()
    assert stub.state.requests == []
```

Notes for the implementer:

- `_run` passes a fresh `ActiveExperiments` per call; for the shared-log test, pass the same instance explicitly.
- The mid-run cancel test holds beta's consideration call on the loopback gate; after `cancel()` and `set()`, the call returns and the loop must stop before gamma's call. The test asserts the process thread has exited, the final says `cancelled`, and the marker is on disk.
- Run the runner tests with a timeout once; a hung thread means the cancellation boundary check is missing.

- [ ] **Step 2: Run the tests to verify they fail**

Run: `venv/bin/python -m pytest tests/test_experiment_runner.py -v`
Expected: FAIL — `ModuleNotFoundError: talos_src.core.experiment.runner`.

- [ ] **Step 3: Implement the runner**

`src/core/experiment/runner.py`:

```python
@dataclass
class ExperimentControl:
    cancel_event: threading.Event = field(default_factory=threading.Event)

    def cancel(self) -> None:
        self.cancel_event.set()

    def cancelled(self) -> bool:
        return self.cancel_event.is_set()


class ActiveExperiments:
    """Live runs (for cancel) and one writer per log file."""
    # dict: run_id -> ExperimentControl
    # dict: log_key(str) -> run_id
    # limit defaults to 8
```

- `register(run_id, control) -> bool` — false at the limit or duplicate id.
- `release(run_id)`, `cancel(run_id) -> bool`, `cancel_all()`.
- `acquire_log(log_path: Path, run_id: str) -> bool`; `release_log(log_path, run_id)` only if the holder matches.
- `__len__`.

```python
@dataclass(frozen=True)
class _CallResult:
    ok: bool
    text: str
    ms: int
    prompt_tokens: Optional[int]
    completion_tokens: Optional[int]
    total_tokens: Optional[int]
    error: Optional[str]


def _complete(client, model, system_prompt, prompt, temperature, clock):
    messages = [{"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt}]
    kwargs = {"model": model, "messages": messages, "stream": False}
    if temperature is not None:
        kwargs["temperature"] = temperature
    started = clock()
    try:
        response = client.chat.completions.create(**kwargs)
    except Exception as exc:  # noqa: BLE001 — transport and SDK failures
        return _CallResult(False, "", _elapsed_ms(clock, started),
                           None, None, None, str(exc))
    content = (response.choices[0].message.content or "").strip()
    usage = getattr(response, "usage", None)
    return _CallResult(True, content, _elapsed_ms(clock, started),
                       getattr(usage, "prompt_tokens", None),
                       getattr(usage, "completion_tokens", None),
                       getattr(usage, "total_tokens", None), None)
```

`preview_experiment(**kwargs)`:
- `prepare_plan`; return:
  ```python
  {"ok": True,
   "scenario": {"title": ..., "path": ..., "sha256": ...},
   "schema": {"name": ..., "path": ..., "sha256": ...},
   "cast": [{"agent_id", "label", "note_path", "model", "temperature"}...],
   "turns": [{"index", "speaker", "label", "target", "target_label"}...],
   "max_chars": plan.max_chars,
   "closed_loop": plan.closed_loop,
   "provider_calls": 2 * len(plan.cast),
   "warnings": list(plan.warnings)}
  ```
  `target` and `target_label` are `None` for an open chain's last turn.
- catch `ExperimentError`, `FileNotFoundError`, `CanvasParseError`, `OSError` → `{"ok": False, "error": str(exc)}`.

Event shapes (all `log_path` values are vault-relative with forward slashes, e.g. `EXPERIMENTS/Logs/log(theater-deliberation-circle).md`):

```python
{"type": "start", "run_id", "log_path", "overview_path",
 "scenario": {"title", "path"}, "schema": {"name", "path"},
 "cast": [{"agent_id", "label", "note_path", "model"}...],
 "turns": [...], "max_chars", "closed_loop", "started_at"}
{"type": "phase", "phase": "consideration" | "statements", "index", "total"}
{"type": "append", "run_id", "markdown", "offset"}          # offset = bytes before this chunk
{"type": "turn", "run_id", "phase": "consideration" | "statement",
 "index", "agent_id", "label", "target", "text", "chars", "metrics"}
{"type": "final", "ok", "status", "run_id"?, "log_path"?,
 "turns_completed", "error"?, "metrics"?, "warnings"?}
```

Serialize a `CallMetrics` with `dataclasses.asdict(metrics)` before putting it in a `turn` event.

`run_experiment(...)`:
1. `active = active or ActiveExperiments()`; `clock = clock or time.monotonic`.
2. Preflight: `plan = prepare_plan(...)`; resolve one client per distinct `agent.model` with `resolve_chat_client(user_id, model)`; on any exception yield one `final` `ok:false` and return. Do not write.
3. `overview_file = write_overview(vault, plan)` — after validation, before any provider call and before the log is touched. An `OSError` here fails the run with a `final` and no log.
4. `log_file = log_path(vault, plan.scenario, plan.schema)`; `if not active.acquire_log(log_file, run_id): yield final refusal; return`.
5. `book, begin_chunk = Logbook.begin(...)`; `rows=[]`; remember `start = book.start_offset`; yield `start` (with `overview_path` vault-relative with forward slashes); yield `append` with `begin_chunk` and `start`.
6. Phase A over `plan.cast`:
   - `_raise_if_cancelled`;
   - yield `phase` `{phase:"consideration", index, total}`;
   - build the prompt, call `_complete`; an error or empty text raises `ExperimentError(f"consideration call for {label} failed: {error or 'empty reply'}")`;
   - `metrics = CallMetrics(...)`; `rows.append(metrics)`;
   - `chunk = book.consideration(...)`; yield `append`; yield `turn` (phase consideration).
7. Before Phase B: yield `phase` `{phase:"statements", index:0, total:len(plan.turns)}`; `chunk = book.phase_b()`; yield `append`.
8. Phase B over `plan.turns`:
   - `_raise_if_cancelled`;
   - incoming = the previous turn's final text (None for turn 1);
   - prompt from `build_statement_prompt`; call; empty/error → raise;
   - if `len(text) > max_chars`: attempt += 1, call `build_shorten_prompt`; errors fail the run; if still over, `text = _truncate(text, max_chars)`, `truncated=True`;
   - metrics for the statement call; rows; `book.statement(...)`; yield append; yield turn; store `text` as the next incoming.
9. `end_chunk = book.end(STATUS_COMPLETE, rows=rows)`; yield append; yield final `ok:true` with aggregate metrics.
10. `except _Cancelled`: `end_chunk = book.end(STATUS_CANCELLED, rows=rows)`, yield append if non-empty, yield final `ok:false,status:"cancelled",turns_completed=...`.
11. `except Exception`: when `book` exists, `end_chunk = book.end(STATUS_FAILED, error=..., rows=rows)` and yield append; yield final `ok:false,status:"failed"`.
12. `finally`: if the book exists and not `book.ended`, write `end(STATUS_CANCELLED, rows=rows)` without yielding (the generator was closed); `active.release_log(log_file, run_id)`.
13. `_raise_if_cancelled` raises a private `_Cancelled`. Check before each call, not after, so an in-flight call finishes and its result is written before the loop stops.
14. `_truncate(text, max_chars)` cuts at the last space within the limit, strips; never appends an ellipsis.
15. `_aggregate(rows)` → `{calls, ms, total_tokens or None, chars, turns}`; `total_tokens` is None when any call omitted usage.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `venv/bin/python -m pytest tests/test_experiment_runner.py -v`
Expected: PASS, 11 tests.

- [ ] **Step 5: Commit**

```bash
git add src/core/experiment/runner.py tests/test_experiment_runner.py
git commit -m "feat(experiment): run private consideration and the pass chain"
```

---

### Task 5: HTTP surface

**Files:**
- Create: `src/routers/experiment.py`
- Modify: `app.py` (import, include, shutdown hook)
- Test: `tests/test_experiment_endpoint.py`

**Interfaces:**
- Consumes: Task 1–4 public functions; `TestClient`; loopback provider.
- Produces: `router`, `ACTIVE`, `shutdown_experiment_runs()`.

- [ ] **Step 1: Write the failing endpoint tests**

```python
# tests/test_experiment_endpoint.py
"""The experiment endpoints through the real FastAPI app."""

import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app import app  # noqa: E402
from tests.deliberation_stub import LoopbackServer  # noqa: E402
from tests.test_experiment_vault import _seed  # noqa: E402

CLIENT = TestClient(app)


@pytest.fixture
def env(tmp_path, monkeypatch):
    # Mirrors tests/test_deliberation_endpoint.py::_configure_loopback.
    from src.config import config as dh_config

    monkeypatch.setattr(dh_config, "project_root", tmp_path)
    monkeypatch.setenv("LLM_PROVIDER", "deepseek")
    monkeypatch.delenv("DEEPSEEK_KEY", raising=False)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setattr(dh_config, "llm_provider", "deepseek")
    monkeypatch.setattr(dh_config, "llm_api_key", "")
    monkeypatch.setattr(dh_config, "llm_model", "deepseek-chat")

    with LoopbackServer() as stub:
        monkeypatch.setattr(dh_config, "llm_api_key", "loopback-key")
        monkeypatch.setattr(dh_config, "llm_base_url", stub.base_url)
        vault = (tmp_path / "data" / "users" / "alice" / "projects"
                 / "thesis" / "Verse" / "02.research_vault")
        _seed(vault)
        yield stub, vault


def _get(path, **params):
    response = CLIENT.get(path, params={"user_id": "alice",
                                        "project_id": "thesis", **params})
    assert response.status_code == 200, response.text
    assert response.headers["cache-control"] == "no-store"
    return response.json()


def _run(**overrides):
    body = {"user_id": "alice", "project_id": "thesis",
            "scenario": "Harbour"}
    body.update(overrides)
    response = CLIENT.post("/api/discourse/experiments/run", json=body)
    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith(
        "application/x-ndjson")
    assert response.headers["cache-control"] == "no-store"
    assert response.headers["x-accel-buffering"] == "no"
    return [json.loads(line) for line in response.text.splitlines() if line]


def test_options_lists_scenarios_and_schemas(env):
    data = _get("/api/discourse/experiments/options")
    assert data["ok"] is True
    assert data["scenarios"][0]["path"] == "EXPERIMENTS/Senarios/Harbour.md"
    assert data["schemas"][0]["path"] == "EXPERIMENTS/Schemas/triad.canvas"


def test_preview_returns_the_chain(env):
    data = _get("/api/discourse/experiments/preview", scenario="Harbour")
    assert data["ok"] is True
    assert data["turns"][0]["speaker"] == "alpha"
    assert data["closed_loop"] is True


def test_preview_refusal_is_ok_false_not_500(env):
    data = _get("/api/discourse/experiments/preview", scenario="Missing")
    assert data["ok"] is False
    assert "not found" in data["error"]


def test_overview_endpoint_writes_the_canvas(env):
    stub, vault = env
    response = CLIENT.post("/api/discourse/experiments/overview", json={
        "user_id": "alice", "project_id": "thesis", "scenario": "Harbour"})
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    data = response.json()
    assert data["ok"] is True
    assert data["path"] == (
        "EXPERIMENTS/Overviews/overview(harbour-triad).canvas")
    assert (vault / data["path"]).is_file()
    assert stub.state.requests == []       # derived from the vault only


def test_overview_refusal_is_ok_false(env):
    response = CLIENT.post("/api/discourse/experiments/overview", json={
        "user_id": "alice", "project_id": "thesis", "scenario": "Missing"})
    assert response.status_code == 200
    assert response.json()["ok"] is False
    assert "not found" in response.json()["error"]


def test_run_streams_and_the_log_reads_back(env):
    stub, vault = env
    stub.state.active_reply = lambda prompt, n: (
        f"PRIVATE-{n}" if "MODE: PRIVATE CONSIDERATION" in prompt
        else f"PUBLIC-{n}")
    events = _run()
    final = events[-1]
    assert final["type"] == "final" and final["ok"] is True
    assert final["status"] == "complete"
    log_file = vault / final["log_path"]
    assert log_file.is_file()

    logs = _get("/api/discourse/experiments/logs")
    assert logs["ok"] is True
    assert logs["logs"][0]["path"] == final["log_path"]
    assert logs["logs"][0]["last_status"] == "complete"

    detail = _get("/api/discourse/experiments/log", path=final["log_path"])
    assert detail["ok"] is True
    assert "Phase A" in detail["raw"]
    assert detail["runs"][0]["status"] == "complete"


def test_run_refusal_is_one_final_envelope(env):
    events = _run(scenario="Missing")
    assert len(events) == 1
    assert events[0]["type"] == "final"
    assert events[0]["ok"] is False
    assert "run_id" not in events[0]


def test_log_read_refuses_traversal(env):
    data = _get("/api/discourse/experiments/log", path="../../etc/passwd")
    assert data["ok"] is False


def test_cancel_unknown_run_reports_not_running(env):
    response = CLIENT.post(
        "/api/discourse/experiments/nope/cancel", json={})
    assert response.status_code == 200
    assert response.json()["ok"] is False
    assert response.json()["status"] == "not-running"
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `venv/bin/python -m pytest tests/test_experiment_endpoint.py -v`
Expected: FAIL — 404 on every path.

- [ ] **Step 3: Implement the router**

`src/routers/experiment.py`:

- Module docstring describing the seven endpoints.
- `router = APIRouter()`; `ACTIVE = ActiveExperiments(limit=8)`.
- `_NDJSON_HEADERS = {"Cache-Control": "no-store", "X-Accel-Buffering": "no"}`.
- `_NO_STORE = {"Cache-Control": "no-store"}`.
- `_REQUEST_FIELDS = frozenset({"user_id", "project_id", "scenario", "schema", "max_chars"})`.
- `_vault(user_id, project_id)` → same path as the runner; when it is not a directory, every GET returns `{"ok": False, "error": f"Vault path '{path}' not found."}` and the run endpoint yields one `final` with the same error, all with the no-store headers.
- `GET /api/discourse/experiments/options`:
  - vault; `list_scenarios(vault)`; `list_canvases(vault)` then keep entries whose `path` starts with `EXPERIMENTS/Schemas/`; each summary already has `name`, `path`, `node_count`, `edge_count` (and `error` for a malformed canvas);
  - return `{ok, scenarios, schemas}`; no-store.
- `GET /api/discourse/experiments/preview`:
  - query `user_id`, `project_id`, `scenario`, `schema=""`, `max_chars=0` (0 means scenario default);
  - call `preview_experiment` with `max_chars=None if max_chars <= 0 else max_chars`; return it; no-store.
- `POST /api/discourse/experiments/overview`:
  - JSON body limited to `_REQUEST_FIELDS`; unknown keys → `{ok:false,error}` naming them; no-store;
  - `prepare_plan(user_id, project_id, scenario, schema, max_chars)`; catch `ExperimentError`, `FileNotFoundError`, `CanvasParseError`, `OSError` → `{ok:false,error}`;
  - `path = write_overview(_vault(user_id, project_id), plan)`; return `{"ok": True, "path": path.relative_to(vault).as_posix()}`; no-store. It never calls a provider.
- `POST /api/discourse/experiments/run`:
  - reject unknown body keys with a single-line NDJSON final;
  - `run_id = uuid.uuid4().hex[:12]`; `control = ExperimentControl()`;
  - `if not ACTIVE.register(run_id, control)` → single-line final with "too many live experiments";
  - generator: `try: for event in run_experiment(...): yield json.dumps(event, ensure_ascii=False) + "\n" finally: ACTIVE.release(run_id)`;
  - return `StreamingResponse(generator(), media_type="application/x-ndjson", headers=_NDJSON_HEADERS)`. A single-line refusal also goes through `StreamingResponse` with the same headers.
- `POST /api/discourse/experiments/{run_id}/cancel`:
  - `ACTIVE.cancel(run_id)` → `{ok: True, run_id, status: "stopping"}` or `{ok: False, run_id, status: "not-running"}`.
- `GET /api/discourse/experiments/logs`: `list_logs(vault)` → `{"ok": True, "logs": [dataclasses.asdict(row) for row in rows]}`; no-store.
- `GET /api/discourse/experiments/log`: `resolve_log_path`, read raw, `parse_log`, return `{"ok": True, "path": relative, "raw": raw, "runs": [dataclasses.asdict(run) for run in summary.runs]}`; errors → `{ok:false, error}`; no-store.
- `shutdown_experiment_runs()`: `ACTIVE.cancel_all()`.

Modify `app.py`:
- add `experiment as experiment_router` to the `from talos_src.routers import (...)` block, alphabetically before `ingest`;
- `app.include_router(experiment_router.router)` after `deliberation_router`;
- `app.add_event_handler("shutdown", experiment_router.shutdown_experiment_runs)`.

- [ ] **Step 4: Run the endpoint tests and the full suite**

Run: `venv/bin/python -m pytest tests/test_experiment_endpoint.py -v`
Expected: PASS, 9 tests.

Run: `venv/bin/python -m pytest -q`
Expected: all green except the two pre-existing failures caused by the concurrent move of `src/core/discourse_graph/Experiment/parliament_scraper.py` (report them by name, do not fix or touch that file).

- [ ] **Step 5: Commit**

```bash
git add src/routers/experiment.py app.py tests/test_experiment_endpoint.py
git commit -m "feat(experiment): expose options, preview, run, cancel and log reads"
```

---

### Task 6: Frontend API and experiment console

**Files:**
- Modify: `frontend/src/api.ts`
- Create: `frontend/src/components/ExperimentConsole.tsx`
- Create: `frontend/src/components/ExperimentLauncher.tsx`
- Create: `frontend/src/components/ExperimentTelemetryTerminal.tsx`
- Create: `frontend/src/components/ExperimentLogBrowser.tsx`

**Interfaces:**
- Consumes: Task 5 endpoints.
- Produces: the exported API types/methods and the four components used by Task 7.

- [ ] **Step 1: Add the API types and stream reader to `frontend/src/api.ts`**

Types (near the deliberation types):

```ts
export interface ExperimentScenarioSummary {
  title: string; path: string; schema: string; cast: string[];
  max_chars: number; error?: string;
}
export interface ExperimentSchemaSummary {
  name: string; path: string; node_count: number; edge_count: number;
  error?: string;
}
export interface ExperimentOptionsResponse {
  ok: boolean; error?: string;
  scenarios: ExperimentScenarioSummary[];
  schemas: ExperimentSchemaSummary[];
}
export interface ExperimentTurnPlan {
  index: number; speaker: string; label: string;
  target: string | null; target_label: string | null;
}
export interface ExperimentPreview {
  ok: boolean; error?: string;
  scenario?: { title: string; path: string; sha256: string };
  schema?: { name: string; path: string; sha256: string };
  cast?: Array<{ agent_id: string; label: string; note_path: string;
                 model: string; temperature: number | null }>;
  turns?: ExperimentTurnPlan[];
  max_chars?: number; closed_loop?: boolean; provider_calls?: number;
  warnings?: string[];
}
export interface ExperimentCallMetrics {
  model: string; ms: number; prompt_chars: number; completion_chars: number;
  prompt_tokens: number | null; completion_tokens: number | null;
  total_tokens: number | null; attempts: number; truncated: boolean;
}
export interface ExperimentStart {
  type: 'start'; run_id: string; log_path: string; overview_path: string;
  scenario: { title: string; path: string };
  schema: { name: string; path: string };
  cast: Array<{ agent_id: string; label: string; note_path: string;
                model: string }>;
  turns: ExperimentTurnPlan[];
  max_chars: number; closed_loop: boolean; started_at: string;
}
export interface ExperimentAppend {
  type: 'append'; run_id: string; markdown: string; offset: number;
}
export interface ExperimentTurnEvent {
  type: 'turn'; run_id: string;
  phase: 'consideration' | 'statement';
  index: number; agent_id: string; label: string;
  target: string | null; text: string; chars: number;
  metrics: ExperimentCallMetrics;
}
export interface ExperimentFinal {
  type: 'final'; ok: boolean;
  status: 'complete' | 'cancelled' | 'failed';
  run_id?: string; log_path?: string; turns_completed: number;
  error?: string;
  metrics?: { calls: number; ms: number; total_tokens: number | null;
              chars: number; turns: number };
  warnings?: string[];
}
export type ExperimentEvent =
  | ExperimentStart | ExperimentAppend | ExperimentTurnEvent | ExperimentFinal
  | { type: 'phase'; phase: 'consideration' | 'statements';
      index: number; total: number };

export interface ExperimentHandlers {
  onEvent?: (event: ExperimentEvent) => void;
  onStart?: (event: ExperimentStart) => void;
  onAppend?: (event: ExperimentAppend) => void;
  onPhase?: (event: { phase: string; index: number; total: number }) => void;
  onTurn?: (event: ExperimentTurnEvent) => void;
  onFinal?: (event: ExperimentFinal) => void;
}

export interface ExperimentLogRun {
  run_id: string; started_at: string; status: string;
  turns: Array<{ phase: string; index: number; agent_id: string;
                 label: string; target: string | null;
                 chars: number; ms: number }>;
  error?: string;
}
export interface ExperimentLogSummary {
  path: string; title: string; scenario: string; schema: string;
  run_count: number; last_run_at: string; last_status: string;
  runs: ExperimentLogRun[];
}
export interface ExperimentLogDetail {
  ok: boolean; error?: string; path?: string; raw?: string;
  runs?: ExperimentLogRun[];
}
```

Stream reader (follow `streamDeliberation`'s shape exactly, including the incremental UTF-8 decoder, buffer line splitting and the "ended without a final envelope" error):

```ts
async function streamExperiment(
  body: Record<string, unknown>,
  handlers: ExperimentHandlers,
  signal?: AbortSignal
): Promise<ExperimentFinal> {
  const res = await fetch('/api/discourse/experiments/run', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
    signal,
  });
  if (!res.ok || !res.body) throw new Error(`experiment stream failed: ${res.status}`);
  // ... decode lines; dispatch by event.type; retain the final
}
```

API methods: `api.ts` exports one `api` object (`import { api } from '../api'`). Add these as members of that object, beside the existing deliberation methods:

```ts
getExperimentOptions: (userId: string, projectId: string) =>
  fetch(`/api/discourse/experiments/options?user_id=${encodeURIComponent(userId)}&project_id=${encodeURIComponent(projectId)}`)
    .then(r => r.json()) as Promise<ExperimentOptionsResponse>,
previewExperiment: (
  userId: string, projectId: string,
  request: { scenario: string; schema?: string; max_chars?: number }
) =>
  fetch(`/api/discourse/experiments/preview?user_id=${encodeURIComponent(userId)}&project_id=${encodeURIComponent(projectId)}&scenario=${encodeURIComponent(request.scenario)}&schema=${encodeURIComponent(request.schema ?? '')}&max_chars=${request.max_chars ?? 0}`)
    .then(r => r.json()) as Promise<ExperimentPreview>,
createExperimentOverview: (
  userId: string, projectId: string,
  request: { scenario: string; schema?: string; max_chars?: number }
) =>
  post<{ ok: boolean; error?: string; path?: string }>(
    '/api/discourse/experiments/overview',
    { user_id: userId, project_id: projectId, ...request }),
startExperiment: (
  userId: string, projectId: string,
  request: { scenario: string; schema?: string; max_chars?: number },
  handlers: ExperimentHandlers = {},
  signal?: AbortSignal
): Promise<ExperimentFinal> =>
  streamExperiment({ user_id: userId, project_id: projectId, ...request }, handlers, signal),
cancelExperiment: (runId: string) =>
  post<{ ok: boolean; run_id: string; status: string }>(
    `/api/discourse/experiments/${encodeURIComponent(runId)}/cancel`, {}),
listExperimentLogs: (userId: string, projectId: string) =>
  fetch(`/api/discourse/experiments/logs?user_id=${encodeURIComponent(userId)}&project_id=${encodeURIComponent(projectId)}`)
    .then(r => r.json()) as Promise<{ ok: boolean; error?: string; logs: ExperimentLogSummary[] }>,
getExperimentLog: (userId: string, projectId: string, path: string) =>
  fetch(`/api/discourse/experiments/log?user_id=${encodeURIComponent(userId)}&project_id=${encodeURIComponent(projectId)}&path=${encodeURIComponent(path)}`)
    .then(r => r.json()) as Promise<ExperimentLogDetail>,
```

- [ ] **Step 2: Build the launcher component**

`ExperimentLauncher.tsx` props:

```ts
interface Props {
  scenarios: ExperimentScenarioSummary[];
  schemas: ExperimentSchemaSummary[];
  scenarioPath: string;
  schemaPath: string;
  maxChars: number;
  preview: ExperimentPreview | null;
  isPreviewing: boolean;
  error: string | null;
  overviewPath: string | null;
  isCreatingOverview: boolean;
  overviewError: string | null;
  onChange: (next: { scenarioPath?: string; schemaPath?: string; maxChars?: number }) => void;
  onInitiate: () => void;
  onCreateOverview: () => void;
  disabled: boolean;
}
```

Render:
- scenario `<select id="experiment-scenario-select">` option value `path`, label `title`, append `(invalid)` when `error`;
- schema `<select id="experiment-schema-select">` option value `path`, label `name`;
- max chars `<input id="experiment-max-chars" type="number" min={100} max={4000}>`;
- preview panel `id="experiment-preview"`:
  - error → `#experiment-preview-error` red block;
  - chain → `#experiment-preview-chain` with one chip per turn:
    `(1) Label` then `→` between chips; a final `↺` chip when `closed_loop`;
  - summary line: `{turns.length} turns · {provider_calls} base calls · one lap`;
- **Create overview canvas** button `id="experiment-overview"`, label exact, disabled when `disabled || isCreatingOverview || !preview?.ok`; beside it `#experiment-overview-path` showing `overviewPath` in a code chip when set, and `#experiment-overview-error` on failure; caption: "A read-only canvas of this cast on the schema layout — open it in Obsidian beside the schema.";
- Initiate button `id="experiment-initiate"`, exact label **Initiate deliberation experiment**, disabled when `disabled || isPreviewing || !preview?.ok`.
- A note: "The scenario and schema are vault files. Edit them in Obsidian; this console only launches and records."

- [ ] **Step 3: Build the telemetry terminal**

`ExperimentTelemetryTerminal.tsx` props:

```ts
interface Props {
  text: string;
  status: 'idle' | 'running' | 'complete' | 'cancelled' | 'failed';
  progress: string;          // e.g. "Phase A · 2/3"
  logPath: string;
  final: ExperimentFinal | null;
  onStop: () => void;
}
```

Render:
- hidden when `status === 'idle'`;
- `id="experiment-terminal"`;
- header: live dot (emerald when running, red failed, amber cancelled), `#experiment-terminal-status` with `data-status={status}`, progress, elapsed/turn text, `#experiment-log-path` code (title = full vault path), Stop button `#experiment-stop` only while running;
- body `<pre id="experiment-terminal-output">` with `text` (monospace, `whitespace-pre-wrap`, `break-words`, auto-scroll to bottom on text change unless the user scrolled up — track with a ref and `onScroll`);
- footer caption: "This is the exact text appended to the log file."
- final metrics line when `final?.metrics`: calls, ms, tokens or `—`.

- [ ] **Step 4: Build the log browser**

`ExperimentLogBrowser.tsx` props `{ user, project, refreshSeq }`. On mount and when `refreshSeq` changes: `api.listExperimentLogs`. Render:
- `#experiment-logs-refresh` button;
- `#experiment-logs-list`: one row per log with scenario, schema, `run_count` runs, `last_run_at`, a status chip; empty state "No experiment logs yet — run one from the Setup tab.";
- clicking a row fetches `getExperimentLog`, sets the selected detail; render `#experiment-log-detail` with the path, run outline chips and a raw `<pre>` of `raw`;
- errors as a red block; no silent empty list.

- [ ] **Step 5: Build the console shell**

`ExperimentConsole.tsx` props `{ open, user, project, onClose, onLog }`.

State: `tab: 'setup' | 'telemetry' | 'logs'`, options, optionsError, scenarioPath, schemaPath, maxChars, preview, previewError, isPreviewing, phase ('idle'|'running'|...), terminalText, progress, logPath, final, overviewPath, isCreatingOverview, overviewError, logsRefreshSeq, abortRef, runIdRef.

Behavior:
- `if (!open) return null`;
- on mount/open: `api.getExperimentOptions(user, project)`; pick the first valid scenario; set `scenarioPath`, its schema, its max_chars; then preview;
- `useEffect` on `[scenarioPath, schemaPath, maxChars]` (debounced 250 ms): `api.previewExperiment`; set preview/error; ignore stale responses with a sequence ref;
- scenario change: also set `schemaPath` to that scenario's `schema` and `maxChars` to its `max_chars` (one handler `chooseScenario`); clear `overviewPath` and `overviewError` whenever the scenario, schema or max chars change, because the derived canvas is now stale;
- create overview:
  - `setIsCreatingOverview(true); setOverviewError(null)`;
  - `api.createExperimentOverview(user, project, { scenario: scenarioPath, schema: schemaPath, max_chars: maxChars })`;
  - on `ok`: `setOverviewPath(result.path)`, `onLog('Overview canvas: ' + result.path)`; on failure: `setOverviewError(result.error)`, `onLog(error, 'warn')`;
- initiate:
  - `setPhase('running'); setTerminalText(''); setFinal(null); setLogPath(''); setTab('telemetry')`;
  - create `AbortController`; `api.startExperiment(user, project, { scenario: scenarioPath, schema: schemaPath, max_chars: maxChars }, handlers, signal)`;
  - `onEvent`: `start` → runIdRef + logPath + `overviewPath`; `append` → append markdown; `phase` → progress; `turn` → progress; `final` → status, final, refresh logs, `onLog` summary;
  - catch: if aborted do nothing; else set failed status + message and `onLog(message, 'warn')`;
- stop: `api.cancelExperiment(runIdRef.current)`; the final arrives; if the request never started, abort;
- close: if running, `cancelExperiment` then abort; always `onClose()`;
- cleanup on unmount: abort;
- tabs `#experiment-tab-setup`, `#experiment-tab-telemetry`, `#experiment-tab-logs`, panels with `role="tabpanel"`; the Setup tab keeps the launcher; if a final exists, Setup shows a "Last run: status · log path" strip;
- modal: `fixed inset-0 z-[95] flex items-center justify-center bg-slate-950/80 p-4 backdrop-blur-sm`, inner panel `flex h-[85vh] w-full max-w-6xl flex-col overflow-hidden rounded-2xl border border-slate-800 bg-slate-950 shadow-2xl`; header with the exact title **Initiate deliberation experiment** and a close button `#experiment-close` whose label is **Stop & close** while running.

- [ ] **Step 6: Typecheck and build**

Run:
```bash
export PATH="$HOME/.nvm/versions/node/v22.23.2/bin:$PATH"
cd frontend && npm run lint && npm run build
```
Expected: both succeed.

- [ ] **Step 7: Commit**

```bash
git add frontend/src/api.ts frontend/src/components/ExperimentConsole.tsx frontend/src/components/ExperimentLauncher.tsx frontend/src/components/ExperimentTelemetryTerminal.tsx frontend/src/components/ExperimentLogBrowser.tsx
git commit -m "feat(studio): add the deliberation experiment console"
```

---

### Task 7: Studio wiring and real browser verification

**Files:**
- Modify: `frontend/src/components/WorkflowStudio.tsx`
- Test: browser QA through the existing CDP harness (no repository test file)

**Interfaces:**
- Consumes: `ExperimentConsole` and the exact DOM ids from Task 6.
- Produces: the visible entry point and the verified end-to-end flow.

- [ ] **Step 1: Add the button and mount the console**

In the spatial branch (the `else` that renders the canvas, not the workspace branch):

- import `FlaskConical` from `lucide-react`;
- add state `const [experimentOpen, setExperimentOpen] = useState(false);`;
- next to the `spatial-canvas-selector`, add:

```tsx
<button
  type="button"
  id="experiment-open"
  onClick={() => setExperimentOpen(true)}
  title="Run the selected scenario's cast along its canvas pass chain"
  className="flex items-center gap-1 rounded-md border border-amber-500/40 bg-amber-500/10 px-2 py-1.5 text-[10px] font-semibold text-amber-200 transition-colors hover:bg-amber-500/20 cursor-pointer"
>
  <FlaskConical className="h-3 w-3" />
  <span>Initiate deliberation experiment</span>
</button>
```

- render near the top level of the component (outside the workspace/canvas branch so it survives a tab switch), while the spatial view is active:

```tsx
{canvasView === 'spatial' && (
  <ExperimentConsole
    open={experimentOpen}
    user={user}
    project={project}
    onClose={() => setExperimentOpen(false)}
    onLog={onLog}
  />
)}
```

- The console's `z-[95]` sits above the fullscreen stage's `z-[90]`.

- [ ] **Step 2: Build and launch**

Run:
```bash
export PATH="$HOME/.nvm/versions/node/v22.23.2/bin:$PATH"
cd frontend && npm run lint && npm run build
```
Then launch the app per the repository's `initiate.bash` (port 7860). For an offline-safe run, point the app's provider at the real loopback server used by the tests; for a real-key run, use the saved Client Key Enclave. Record which was used.

Seed a QA experiment vault for the QA user (`qa_leaves` / its project) with:
- a `04_Workflows/...` trio of persona notes;
- `EXPERIMENTS/Schemas/qa_triad.canvas` (cycle);
- `EXPERIMENTS/Senarios/QA Harbour.md`;
- an empty `EXPERIMENTS/Logs/`.
Do not modify the Panos vault for the test.

- [ ] **Step 3: Drive the real browser**

Start headless Chrome on CDP 9224 with the existing QA profile and driver:
```bash
google-chrome --headless=new --remote-debugging-port=9224 \
  --user-data-dir=/tmp/qa-chrome-profile --no-first-run about:blank &
node /tmp/qa-driver/run.mjs /tmp/qa-run/steps-experiment.json
```

Steps to assert (use `eval` and `wait`):
1. Login, open the Workflow Studio, switch to `#workflow-view-spatial`.
2. Assert `#experiment-open` is visible in the spatial header (`offsetParent !== null`, its rect inside the viewport, text **Initiate deliberation experiment**), then click it; wait for `#experiment-scenario-select`.
3. Select the QA scenario. Wait for `#experiment-preview-chain`; assert its text contains every cast label and the closing `↺`.
4. Click `#experiment-overview`; wait for `#experiment-overview-path`; assert it reads `EXPERIMENTS/Overviews/overview(qa-harbour-qa_triad).canvas` and that the file exists on disk with one file node per cast agent, the `Experiment ·` group, the topic text node, and a closing edge label `n → 1`.
5. Click `#experiment-initiate`; wait for `#experiment-terminal`.
6. Poll until `#experiment-terminal-status` has `data-status="complete"` (timeout 180 s).
7. Read `#experiment-terminal-output` text and `#experiment-log-path`; assert the text contains `Phase A`, `Phase B`, `[!quote]-`, and `[!abstract]`. Assert the run's overview file on disk equals the one from the explicit Create action (same path).
8. Read the log file from disk (Node `fs`) and assert it equals the terminal text **exactly** (fresh log, one run).
9. Open the Past logs tab; wait for `#experiment-logs-list`; assert the log path appears and its status chip says complete. Click it; assert `#experiment-log-detail` contains `Phase A` and `Phase B`.
10. Take screenshots of the setup tab (with the overview path), the live terminal, the completed terminal, and the log detail.
11. Negative case: add a broken scenario note (unknown cast agent) to the QA vault; reopen the console, select it, assert `#experiment-preview-error` names the agent and `#experiment-initiate` is disabled. Also POST the overview endpoint for it and assert `{ok: false}`.
12. Cancel case: start a second run, click `#experiment-stop` after the first appended turn, wait for `data-status="cancelled"`, and assert the log's second run ends with `cancelled`.
13. Assert the console has no `console.error` or uncaught exception in the driver output.

- [ ] **Step 4: Run the full backend suite once more**

Run: `venv/bin/python -m pytest -q`
Expected: all green except the two pre-existing failures named in Task 5 (if they still exist). Report any other failure by name.

- [ ] **Step 5: Commit**

```bash
git add frontend/src/components/WorkflowStudio.tsx
git commit -m "feat(studio): launch deliberation experiments from the canvas"
```

---

## Self-review checklist (run before handing the plan over)

- Spec §4 conventions → Tasks 1, 2. Spec §5 run semantics → Tasks 3, 4. Spec §5.2 events → Tasks 4, 5, 6. Spec §6 log/retrieval → Tasks 2, 5, 6. Spec §7 UI → Tasks 6, 7. Spec §8 API → Task 5. Spec §9 structure → all tasks. Spec addendum (overview canvas + text relays) → Tasks 1, 2b, 4, 5, 6, 7.
- Interface names: `load_scenario`, `load_schema`, `build_plan`, `prepare_plan` (Task 1) are used unchanged in Tasks 4 and 5; `CallMetrics`, `Logbook.begin/consideration/statement/end`, `parse_log`, `list_logs`, `resolve_log_path` (Task 2) are used unchanged in Task 4; `overview_filename`, `overview_path`, `build_overview`, `write_overview` (Task 2b) are used unchanged in Tasks 4 and 5; `ExperimentControl`, `ActiveExperiments`, `preview_experiment`, `run_experiment` (Task 4) are used unchanged in Task 5; `ExperimentFinal`, `ExperimentHandlers`, `getExperimentOptions`, `previewExperiment`, `createExperimentOverview`, `startExperiment`, `cancelExperiment`, `listExperimentLogs`, `getExperimentLog` (Task 6) are used unchanged in Task 7.
- Every Review Focus line maps to a named test above.
- No step decides nothing; every test has a concrete assertion; no production body is transcribed beyond the signatures and the exact copy the spec fixes.
