# Multi-Agent Deliberation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Run a scheme-ordered, multi-turn deliberation between persistent persona chat sessions defined by an Obsidian vault, with private observer logs, deterministic public artifacts, strict timing and token accounting, an NDJSON control surface and a live Studio monitor.

**Architecture:** A synchronous generator engine is the only writer. It parses a Markdown scheme, resolves participants and observers from `agent-workflow-node` notes, keeps one persistent `PersonaSession` per observer, commits each public turn to an in-memory `TurnRecord` list, and renders every artifact from that one list. The router runs the generator behind a worker/queue bridge so `request.is_disconnected()` can enforce the run's `on_disconnect` policy without relying on `GeneratorExit`. The browser renders a tabbed, per-agent workspace — prompt editor, private stance graph and active statements — and opens the run's real `.canvas` file as an explicit drill-down.

**Tech Stack:** Python 3.10, FastAPI 0.115, uvicorn 0.53, rdflib, python-frontmatter, openai 2.41, `ThreadingHTTPServer` loopback fixture, React 19 + TypeScript 7 + Vite 8, Tailwind CSS v4, lucide-react, headless Chrome over CDP.

**Spec:** `docs/superpowers/specs/2026-10-28-multi-agent-deliberation-design.md` — the executor reads the design document alongside this plan. Section references below are to that document.

## Global Constraints

- Only `DH_agentic_workflows` may be modified. `engines/` and sibling repositories are read-only.
- **Do not commit.** The user owns commits in this repository. Every task ends with its verification command and leaves the working tree as-is. This overrides the writing-plans skill's usual commit step and is decided by spec §17 item 10.
- Use the repository venv: `venv/bin/pytest`. Build with Node 20+: `PATH="$HOME/.nvm/versions/node/v22.23.2/bin:$PATH" npm run build`.
- Real network and real files only. Do not monkeypatch `openai.OpenAI` or hand-write completion objects. Tests point a real `openai.OpenAI` client at a real loopback `ThreadingHTTPServer`.
- Defaults are exact: `max_chars=100` (range 20–2000), `observer_roster="scheme"`, `on_disconnect="stop"`, `token_accounting="strict"`.
- Limits are exact: topic ≤ 1,000 characters; scheme turns 1–50 contiguous; private note ≤ 400 characters; context guard 120,000 characters; disconnect polling ≤ 250 ms; registry bound finite.
- Allowed relation values are exactly: `ibis:rebuts`, `aif:conflicts`, `aif:supports`, `ibis:endorses`, `ibis:reframes`, `ibis:respondsTo`, `schema:isBasedOn`.
- Public artifacts never contain private notes, system prompts, API keys or absolute paths. Timing reports contain sizes and counts, never prompt or reply text.
- Timing is always on. Missing token values are `null`, never `0`. A partial token sum is never labeled complete.
- Every scheme/run/canvas/personal-log path is resolved and checked inside `<project>/Verse/02.research_vault`; absolute paths, `..`, escaping symlinks and non-`.md` schemes are refused. A personal-log read additionally requires the agent to appear in that run's `roster.agents`.
- The parser label fallback is `label` → `title` → file stem everywhere.
- Frontend option values are always sent explicitly; a server default must not silently disagree with a visible control.
- The workspace is the visible initial state. Starting a run records the canvas path but does not switch the view; the canvas opens only through `#deliberation-view-canvas`.
- One tab per roster agent: participants first, then observer-only agents by id. Switching tabs never aborts the stream or discards received turns.
- Persona edits change only `model`, `temperature`, `stage` and the body, preserve every other frontmatter key, and apply to the next run because sessions snapshot notes at start.
- Private notes render only in the selected agent's Private Log dashboard. They never enter the canvas, transcript, Turtle, NDJSON events or timing reports.
- No new npm dependency. The deliberation stance graph (§12.5) and the Screen 3 / Workflow Studio graph canvases (§12.6) are native React SVG. The graph canvas follows MindPixel's `Verse/graph.html`: SVG force simulation, pan/zoom, node drag, tooltip, legend and fit, with no iframe, vis.js or PyVis runtime path. `generatePyvisHtml` is deleted once both call sites are gone; `vis.ts` keeps its types, colour maps and `abstractLabel`.
- Run/start agent rows carry `role`, `note_path`, `model`, `temperature`, `stage` and a run-relative `log_path`. Nothing re-derives a directory slug in the browser.

## Review Focus

1. A provider returns a `usage` object with some token fields missing — the call is counted missing, per-call values stay intact, strict totals become `null`, and partial accounting never sums a guessed value.
2. A scheme table has a UTF-8 BOM, CRLF line endings, or an escaped `\|` inside a cell — the parser must read the intended five columns rather than shift them.
3. A persona note uses `label` and a quoted numeric `temperature`, or omits `agent_id` — the label, directory slug and temperature must come out right.
4. A client disconnect races an explicit Stop or application shutdown — exactly one terminal manifest status is written, the worker is joined, and no run stays registered.
5. A scheme, run, personal-log or persona-note path is a symlink escaping the vault, an absolute path or a `..` path, or the run parent cannot be created — validation must fail before any run directory, artifact or note write occurs. A personal-log read must also refuse an agent absent from that run's manifest, and an invalid temperature or empty prompt must leave the persona note byte-for-byte unchanged.

---

## File Structure

**Backend**

- Create `src/core/deliberation/__init__.py` — package marker; export public dataclasses only.
- Create `src/core/deliberation/types.py` — constants, dataclasses, errors, option validation.
- Create `src/core/deliberation/scheme.py` — Markdown table parser.
- Create `src/core/deliberation/prompts.py` — system protocol, graph/prompt renderers, JSON extraction, reply and observation validation.
- Create `src/core/deliberation/timing.py` — monotonic recorder, dataclasses, strict/partial token aggregation, reports.
- Create `src/core/deliberation/artifacts.py` — run folder, atomic writes, canvas/transcript/Turtle/personal-log/manifest/timing renderers, `ArtifactStore`.
- Create `src/core/deliberation/control.py` — bounded `RunRegistry`, reservation, cancel/disconnect controls, shutdown join.
- Create `src/core/deliberation/engine.py` — roster resolution, preflight, persistent sessions, turn loop, event generator.
- Create `src/routers/deliberation.py` — NDJSON run endpoint, cancel endpoint, preview endpoint, personal-log endpoint, worker/queue bridge, disconnect policy.
- Modify `src/routers/discourse.py` — persona-note GET/POST endpoints.
- Modify `src/core/vault/prompt_writer.py` — `load_agent_note` and atomic `save_agent_note` with editable frontmatter; keep `save_agent_prompt` as a wrapper.
- Create `scripts/benchmark_deliberation.py` — repeatable efficiency runner.
- Modify `app.py` — include the router and register the shutdown hook.
- Modify `src/core/vault/parser.py:75` — label fallback.
- Modify `src/core/vault/canvas_parser.py:354` — label fallback.
- Modify `src/core/agent/persona_chat.py:187` — extract `resolve_chat_model` and `resolve_chat_client`.

**Frontend**

- Create `frontend/src/components/DeliberationMonitor.tsx` — setup form, preview, stream lifecycle, tabs and the three-dashboard workspace.
- Create `frontend/src/components/AgentPromptEditor.tsx` — persona metadata and prompt editor.
- Create `frontend/src/components/PersonalGraphViewer.tsx` — private stance graph, filters and entry list.
- Create `frontend/src/components/ActiveStatementInspector.tsx` — per-agent public turns and View in Full Canvas.
- Modify `frontend/src/graph/vis.ts` — optional node color/shape, optional per-edge color, `talos:stance` edge type, optional legend.
- Modify `frontend/src/components/WorkflowStudio.tsx` — toggle, panel, explicit canvas view, serialized refresh.
- Modify `frontend/src/api.ts` — event/request/workspace types, preview/note/log clients, streaming client, cancel client.

**Vault setup (user data)**

- Create `data/users/Panos/projects/assembly_deliberation/Verse/02.research_vault/04_Workflows/parliamentary_deliberation/Habermas.md`.
- Create `.../Wittgenstein.md`.
- Create `.../Newton.md`.
- Leave `template.canvas`, `deliberation_scheme1.md` and `persona_definitions.md` untouched.

**Tests**

- Create `tests/test_deliberation_types.py`, `tests/test_deliberation_scheme.py`, `tests/test_deliberation_prompts.py`, `tests/test_deliberation_timing.py`, `tests/test_deliberation_artifacts.py`, `tests/test_deliberation_control.py`, `tests/test_deliberation_engine.py`, `tests/test_deliberation_endpoint.py`, `tests/test_deliberation_live_http.py`, `tests/test_deliberation_workspace_api.py`, `tests/test_agent_note_api.py`, `tests/test_deliberation_benchmark.py`.
- Create `tests/deliberation_stub.py` — real loopback OpenAI-compatible server, not a collected test.
- Modify `tests/test_obsidian_workflow_parser.py` and `tests/test_obsidian_canvas_parser.py`.
- Create `scripts/verify_deliberation_browser.py` — CDP browser verification.

---

### Task 1: Label compatibility in both vault parsers

**Files:**
- Modify: `src/core/vault/parser.py:75-76`
- Modify: `src/core/vault/canvas_parser.py:354`
- Test: `tests/test_obsidian_workflow_parser.py`, `tests/test_obsidian_canvas_parser.py`

**Interfaces:**
- Consumes: existing `ObsidianWorkflowParser.parse_workflow_graph()` and `ObsidianCanvasParser.parse_canvas()`.
- Produces: both surfaces resolve a note's label as `metadata.get("label") or metadata.get("title") or file_stem`.

- [ ] **Step 1: Write the failing label tests**

Add to `tests/test_obsidian_workflow_parser.py`:

```python
def test_label_wins_over_title_and_stem(tmp_path):
    note = """---
type: agent-workflow-node
label: "Jürgen Habermas"
title: "Old title"
---
Body.
"""
    graph = _node(tmp_path, "Habermas.md", note)
    assert graph.value(TALOS_WF["Habermas"], TALOS_WF.label) == \
        Literal("Jürgen Habermas")


def test_title_wins_when_label_is_absent(tmp_path):
    note = """---
type: agent-workflow-node
title: "Old title"
---
Body.
"""
    graph = _node(tmp_path, "named.md", note)
    assert graph.value(TALOS_WF["named"], TALOS_WF.label) == Literal("Old title")
```

Add to `tests/test_obsidian_canvas_parser.py` a note with both fields, a file node pointing at it, and:

```python
assert node["label"] == "Jürgen Habermas"
assert node["agent_id"] == "Habermas"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `venv/bin/pytest tests/test_obsidian_workflow_parser.py tests/test_obsidian_canvas_parser.py -v`
Expected: the new `label` tests fail because both parsers read `title` only.

- [ ] **Step 3: Implement the fallback**

In `src/core/vault/parser.py`, replace the label literal with:

```python
graph.add((node, TALOS_WF.label,
           Literal(str(metadata.get("label")
                       or metadata.get("title")
                       or md_file.stem))))
```

In `src/core/vault/canvas_parser.py` `_load_note`, replace the label line with:

```python
label = str(metadata.get("label") or metadata.get("title") or note_path.stem)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `venv/bin/pytest tests/test_obsidian_workflow_parser.py tests/test_obsidian_canvas_parser.py -v`
Expected: PASS, including the existing `title` and filename-fallback tests.

- [ ] **Step 5: Verify no commit**

Do not commit. Leave the two modified test files and two parser files in the working tree.

---

### Task 2: Extract the public provider-resolution seam

**Files:**
- Modify: `src/core/agent/persona_chat.py` (`_resolve_client` and its call site in `stream_canvas_agent_response`)
- Test: `tests/test_persona_provider.py` (new)

**Interfaces:**
- Consumes: `src.auth_keys.resolve_api_key`, `src.auth_keys.resolve_llm_provider`, `src.config.config`.
- Produces:
  - `resolve_chat_model(requested_model: str) -> str`
  - `resolve_chat_client(user_id: str, requested_model: str) -> tuple[openai.OpenAI, str]`
  - `stream_canvas_agent_response` uses `resolve_chat_client` instead of `_resolve_client`.

- [ ] **Step 1: Write the failing provider tests**

The test module imports `app` first, following the existing test files, so `talos_src` and the engine roots are bound:

```python
from pathlib import Path
import sys
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402,F401 — binds talos_src and the engine roots


def test_resolve_chat_client_uses_configured_provider(monkeypatch):
    from src.config import config as dh_config
    from talos_src.core.agent.persona_chat import resolve_chat_client

    monkeypatch.setattr(dh_config, "llm_provider", "deepseek")
    monkeypatch.setattr(dh_config, "llm_base_url", "http://127.0.0.1:9999/v1")
    monkeypatch.setattr(dh_config, "llm_api_key", "loopback-key")
    monkeypatch.setattr(dh_config, "llm_model", "loopback-model")
    client, model = resolve_chat_client("alice", "default")
    assert model == "loopback-model"
    assert str(client.base_url).rstrip("/") == "http://127.0.0.1:9999/v1"


def test_missing_key_names_the_provider_not_the_key(monkeypatch):
    from src.config import config as dh_config
    from talos_src.core.agent.persona_chat import (
        PersonaUnavailable, resolve_chat_client,
    )

    monkeypatch.setattr(dh_config, "llm_provider", "deepseek")
    monkeypatch.setattr(dh_config, "llm_api_key", "")
    monkeypatch.setattr("src.auth_keys.resolve_api_key", lambda *a, **k: "")
    with pytest.raises(PersonaUnavailable) as caught:
        resolve_chat_client("alice", "deepseek-chat")
    assert "DeepSeek key" in str(caught.value)
    assert "loopback" not in str(caught.value)
```

Also assert `resolve_chat_model("default")` returns `config.llm_model`, and under `llm_provider="hf"` with `deepseek-chat` maps to `Qwen/Qwen2.5-72B-Instruct`.

- [ ] **Step 2: Run tests to verify they fail**

Run: `venv/bin/pytest tests/test_persona_provider.py -v`
Expected: FAIL with `ImportError` / missing public names.

- [ ] **Step 3: Implement the extraction**

Rename `_resolve_client` to `resolve_chat_client`, split the model mapping into `resolve_chat_model(requested_model)`, and have `resolve_chat_client` call it. Keep the same `PersonaUnavailable` message. Update `stream_canvas_agent_response` to call `resolve_chat_client`. Do not change any other persona-chat behavior.

- [ ] **Step 4: Run the existing persona-chat suite**

Run: `venv/bin/pytest tests/test_canvas_agent_chat.py -v`
Expected: PASS, including the existing scripted-stream tests.

- [ ] **Step 5: Verify no commit**

Leave the working tree uncommitted.

---

### Task 3: Deliberation types, options and errors

**Files:**
- Create: `src/core/deliberation/__init__.py`
- Create: `src/core/deliberation/types.py`
- Test: `tests/test_deliberation_types.py`

**Interfaces:**
- Produces exactly these constants and dataclasses (used by every later task):

```python
DEFAULT_SCHEME_PATH = "04_Workflows/parliamentary_deliberation/deliberation_scheme1.md"
DEFAULT_MAX_CHARS = 100
MIN_MAX_CHARS = 20
MAX_MAX_CHARS = 2000
MAX_TOPIC_CHARS = 1000
MAX_SCHEME_TURNS = 50
MAX_PRIVATE_NOTE_CHARS = 400
MAX_CONTEXT_CHARS = 120_000
ROSTER_MODES = ("scheme", "vault")
DISCONNECT_MODES = ("stop", "continue")
TOKEN_ACCOUNTING_MODES = ("strict", "partial")
ALLOWED_RELATIONS = (
    "ibis:rebuts", "aif:conflicts", "aif:supports", "ibis:endorses",
    "ibis:reframes", "ibis:respondsTo", "schema:isBasedOn",
)
RELATION_ALIASES = {
    "rebuts": "ibis:rebuts",
    "conflicts": "aif:conflicts",
    "supports": "aif:supports",
    "endorses": "ibis:endorses",
    "reframes": "ibis:reframes",
    "respondsto": "ibis:respondsTo",
    "responds-to": "ibis:respondsTo",
    "isbasedon": "schema:isBasedOn",
    "is-based-on": "schema:isBasedOn",
}
```

```python
@dataclass(frozen=True)
class SchemeTurn:
    index: int
    speaker: str
    move: str
    target_concept: str
    ontology_hint: str

@dataclass(frozen=True)
class DeliberationScheme:
    source_path: Path
    source_sha256: str
    turns: tuple[SchemeTurn, ...]

@dataclass(frozen=True)
class DeliberationOptions:
    observer_roster: Literal["scheme", "vault"] = "scheme"
    on_disconnect: Literal["stop", "continue"] = "stop"
    token_accounting: Literal["strict", "partial"] = "strict"

@dataclass
class RunControl:
    cancel_event: threading.Event = field(default_factory=threading.Event)
    client_disconnected: threading.Event = field(default_factory=threading.Event)

@dataclass(frozen=True)
class AgentProfile:
    agent_id: str
    label: str
    note_path: str          # vault-relative, POSIX spelling
    model: str
    temperature: Optional[float]
    stage: Optional[str]
    system_prompt: str

@dataclass(frozen=True)
class TurnRecord:
    index: int
    id: str                 # "turn_001"
    speaker: str            # scheme speaker / agent id
    agent_id: str
    label: str
    move: str
    target_concept: str
    ontology_hint: str
    reply: str
    responds_to: tuple[str, ...]
    relation: str
    char_count: int
    max_chars: int
    truncated: bool

@dataclass(frozen=True)
class PersonalEntry:
    turn: int
    speaker: str
    speaker_label: str
    public_claim: str
    relation: str
    targets: tuple[str, ...]
    stance: str
    note: str
    fallback: bool = False

@dataclass(frozen=True)
class ObserverOutcome:
    agent_id: str
    label: str
    stance: str
    fallback: bool
    ms: float
    total_tokens: Optional[int]

@dataclass(frozen=True)
class RosterResolution:
    participants: tuple[AgentProfile, ...]
    observers: tuple[AgentProfile, ...]
    skipped: tuple[Dict[str, str], ...]
    warnings: tuple[str, ...]

    @property
    def agents(self) -> tuple[AgentProfile, ...]:
        """Participants first, then observer-only agents in observer order."""
        participant_ids = {p.agent_id for p in self.participants}
        return self.participants + tuple(
            o for o in self.observers if o.agent_id not in participant_ids)
```

```python
class DeliberationError(Exception): ...
class SchemeParseError(DeliberationError): ...
class RosterError(DeliberationError): ...
class PromptParseError(DeliberationError): ...
class PersonalLogParseError(DeliberationError): ...
class DeliberationContextTooLarge(DeliberationError): ...
class RegistryFull(DeliberationError): ...
class ArtifactWriteError(DeliberationError): ...

def validate_options(options: DeliberationOptions) -> None:
    """Raise ValueError naming the field for any value outside its mode tuple."""
```

- [ ] **Step 1: Write the failing type tests**

```python
def test_defaults_match_the_approved_contract():
    options = DeliberationOptions()
    assert options == DeliberationOptions("scheme", "stop", "strict")
    assert DEFAULT_MAX_CHARS == 100
    assert MAX_CONTEXT_CHARS == 120_000
    assert "schema:isBasedOn" in ALLOWED_RELATIONS


@pytest.mark.parametrize("field, value", [
    ("observer_roster", "all"),
    ("on_disconnect", "ignore"),
    ("token_accounting", "estimated"),
])
def test_invalid_option_values_are_rejected(field, value):
    options = DeliberationOptions(**{field: value})
    with pytest.raises(ValueError, match=field):
        validate_options(options)


def test_run_control_events_are_independent():
    control = RunControl()
    control.cancel_event.set()
    assert control.cancel_event.is_set()
    assert not control.client_disconnected.is_set()
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `venv/bin/pytest tests/test_deliberation_types.py -v`
Expected: FAIL with `ModuleNotFoundError: talos_src.core.deliberation`.

- [ ] **Step 3: Implement `types.py` and `__init__.py`**

Use `from __future__ import annotations`. Keep `types.py` free of OpenAI, rdflib and engine imports. `validate_options` checks each field against its mode tuple and raises `ValueError(f"{field} must be one of ...")`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `venv/bin/pytest tests/test_deliberation_types.py -v`
Expected: PASS.

- [ ] **Step 5: Verify no commit**

Leave the tree uncommitted.

---

### Task 4: Scheme table parser

**Files:**
- Create: `src/core/deliberation/scheme.py`
- Test: `tests/test_deliberation_scheme.py`

**Interfaces:**
- Consumes: `SchemeTurn`, `DeliberationScheme`, `SchemeParseError`, `MAX_SCHEME_TURNS` from `types.py`.
- Produces: `parse_deliberation_scheme(path: Path) -> DeliberationScheme`.

- [ ] **Step 1: Write the failing scheme tests**

Use real files under `tmp_path`. The central fixture is the supplied 8-turn table (copy the table from the spec or the real scheme note) and assert:

```python
def test_supplied_table_parses_into_eight_ordered_turns(tmp_path):
    scheme = parse_deliberation_scheme(_write(tmp_path, SUPPLIED_TABLE))
    assert [t.index for t in scheme.turns] == list(range(1, 9))
    assert [t.speaker for t in scheme.turns] == [
        "Habermas", "Wittgenstein", "Newton", "Habermas",
        "Wittgenstein", "Newton", "Wittgenstein", "Habermas",
    ]
    assert scheme.turns[0].move == "Initial Stance"
    assert scheme.turns[0].ontology_hint == "ibis:Position, ex:justificationWeight"
    assert scheme.source_sha256 == hashlib.sha256(
        scheme.source_path.read_bytes()).hexdigest()
```

Also assert:

- bold/backtick cells are stripped;
- an escaped pipe `Force \| Mass` parses as one `target_concept` value;
- a UTF-8 BOM and CRLF line endings parse the same as plain LF;
- a malformed header, missing required cell, duplicate turn, gap, zero and 51 turns each raise `SchemeParseError` naming the offending line (for zero turns, naming the file);
- a failed parse returns no partial scheme.

- [ ] **Step 2: Run tests to verify they fail**

Run: `venv/bin/pytest tests/test_deliberation_scheme.py -v`
Expected: FAIL with `ModuleNotFoundError` / missing parser.

- [ ] **Step 3: Implement the parser**

Read bytes, decode `utf-8-sig`, normalize `\r\n`/`\r` to `\n`, hash the original bytes. Scan lines for a header row whose normalized cells are exactly `("turn", "persona", "dialectical move", "target concept", "primary ontology link")`. Normalize a cell with `cell.replace("*", "").replace("`", "").strip()`, then unescape `\|` to `|`. Split rows on unescaped `|` with a character loop that honors `\|`; strip the outer pipes; skip separator rows where every cell matches `^:?-{3,}:?$`. Parse turns with `int`, require required cells non-empty, require `index == expected`, and require `1 <= len(turns) <= MAX_SCHEME_TURNS`. Raise `SchemeParseError(f"line {line_no}: ...")` on every failure.

- [ ] **Step 4: Run tests to verify they pass**

Run: `venv/bin/pytest tests/test_deliberation_scheme.py -v`
Expected: PASS.

- [ ] **Step 5: Verify no commit**

Leave the tree uncommitted.

---

### Task 5: Prompt builders and structured-reply validation

**Files:**
- Create: `src/core/deliberation/prompts.py`
- Test: `tests/test_deliberation_prompts.py`

**Interfaces:**
- Consumes: `TurnRecord`, `PersonalEntry`, `SchemeTurn`, `ALLOWED_RELATIONS`, `RELATION_ALIASES`, `MAX_PRIVATE_NOTE_CHARS`, `PromptParseError`.
- Produces:
  - `strip_citation_markers(text: str) -> str`
  - `build_system_prompt(persona_body: str, max_chars: int) -> str`
  - `render_public_graph(topic: str, turns: Sequence[TurnRecord]) -> str`
  - `render_private_entries(entries: Sequence[PersonalEntry]) -> str`
  - `build_active_prompt(*, topic: str, turn: SchemeTurn, total_turns: int, public_graph: str, private_log: str, allowed_targets: Sequence[str], max_chars: int) -> str`
  - `build_observer_prompt(*, turn: TurnRecord, public_graph: str, private_log: str) -> str`
  - `build_format_correction_prompt(previous: str) -> str`
  - `build_observer_format_correction_prompt(previous: str) -> str`
  - `build_shorten_prompt(previous_reply: str, char_count: int, max_chars: int) -> str`
  - `extract_json_object(raw: str) -> Dict[str, Any]`
  - `parse_active_reply(raw: str, *, allowed_targets: Sequence[str], fallback_target: str, max_chars: int) -> ParsedActiveReply`
  - `parse_observation(raw: str, *, max_note_chars: int = MAX_PRIVATE_NOTE_CHARS) -> ParsedObservation`
  - `ParsedActiveReply(reply, responds_to, relation, char_count, truncated, over_limit, warnings)` with `with_truncation() -> ParsedActiveReply`
  - `ParsedObservation(stance, note, truncated, warnings)`

- [ ] **Step 1: Write the failing prompt tests**

```python
def test_active_prompt_contains_every_prior_turn_and_the_exact_limit():
    prompt = build_active_prompt(
        topic="Legitimacy?",
        turn=SchemeTurn(3, "Newton", "Structural Counter", "Force", "ibis:Position"),
        total_turns=8,
        public_graph=render_public_graph("Legitimacy?", [TURN_1, TURN_2]),
        private_log=render_private_entries([ENTRY_1]),
        allowed_targets=("topic", "turn_001", "turn_002"),
        max_chars=100,
    )
    assert "turn_001" in prompt and "turn_002" in prompt
    assert TURN_1.reply in prompt and TURN_2.reply in prompt
    assert "100 characters" in prompt
    assert "ibis:reframes" in prompt
    assert "I made this claim." in prompt


def test_observer_prompt_never_asks_for_a_public_reply():
    prompt = build_observer_prompt(
        turn=TURN_3, public_graph=GRAPH, private_log="No private notes yet.")
    assert '"stance"' in prompt and '"note"' in prompt
    assert '"reply"' not in prompt
```

Also assert:

- `render_public_graph` preserves turn order and prints relation + targets + full reply;
- `strip_citation_markers("A [cite: 1] B") == "A  B"` (then `build_system_prompt` trims);
- JSON extraction handles a code fence, leading prose, nested objects and trailing prose, and rejects an unclosed object;
- targets accept a string or list, drop unknown ids, de-duplicate, preserve order and cap at three;
- no surviving target falls back to `fallback_target`;
- relation aliases normalize, unknown relation falls back to `ibis:respondsTo` with a warning;
- reply whitespace collapses and `over_limit` is true by exactly one character;
- `with_truncation()` returns exactly `max_chars` characters and `truncated=True`;
- observation stance aliases normalize, unknown stance becomes `neutral` with a warning, and a 401-character note is truncated with a warning;
- empty reply/note raises `PromptParseError`.

- [ ] **Step 2: Run tests to verify they fail**

Run: `venv/bin/pytest tests/test_deliberation_prompts.py -v`
Expected: FAIL with missing module/functions.

- [ ] **Step 3: Implement the prompt module**

Use the protocol text from spec §9.4 verbatim in structure, substituting `N`. Prefix the active prompt with `MODE: ACTIVE SPEAKER` and the observer prompt with `MODE: OBSERVER`; the loopback fixture and tests key off those exact markers. Use labeled blocks (`Public graph:`, `Your private log:`, `Allowed targets:`) so untrusted turn text is visibly data. Implement `extract_json_object` by stripping a fenced block, scanning for the first `{`, counting braces outside strings, and `json.loads` the balanced slice. Normalize reply with `" ".join(text.split())`. Do not add prompt text that exposes private notes in a public field.

- [ ] **Step 4: Run tests to verify they pass**

Run: `venv/bin/pytest tests/test_deliberation_prompts.py -v`
Expected: PASS.

- [ ] **Step 5: Verify no commit**

Leave the tree uncommitted.

---

### Task 6: Timing recorder and strict/partial token reports

**Files:**
- Create: `src/core/deliberation/timing.py`
- Test: `tests/test_deliberation_timing.py`

**Interfaces:**
- Consumes: `DeliberationOptions`, `TOKEN_ACCOUNTING_MODES`.
- Produces exactly:

```python
@dataclass(frozen=True)
class CallTiming:
    agent_id: str
    role: str                 # "active" | "observer"
    turn: int
    attempt: int
    model: str
    ok: bool
    ms: float
    prompt_chars: int
    reply_chars: int
    prompt_tokens: Optional[int]
    completion_tokens: Optional[int]
    total_tokens: Optional[int]
    fallback: bool = False

@dataclass(frozen=True)
class TurnTiming:
    turn: int
    agent_id: str
    active_ms: float
    validation_ms: float
    commit_ms: float
    self_observation_ms: float
    observer_wall_ms: float
    turn_total_ms: float
    unaccounted_ms: float
    reply_chars: int
    active_attempts: tuple[CallTiming, ...]
    observer_calls: tuple[CallTiming, ...]

@dataclass(frozen=True)
class RunTiming:
    run_id: str
    started_at: str
    finished_at: Optional[str]
    duration_ms: float
    setup_ms: float
    turns_ms: float
    teardown_ms: float
    unaccounted_ms: float
    turns: tuple[TurnTiming, ...]
    def summary(self, token_accounting: Literal["strict", "partial"] = "strict") -> Dict[str, Any]
    def report(self, options: DeliberationOptions) -> Dict[str, Any]

class TimingRecorder:
    def __init__(self, run_id: str, *, clock: Callable[[], float] = time.monotonic,
                 wall_clock: Callable[[], str] = _utc_now,
                 warnings: Optional[List[str]] = None) -> None
    def set_run_id(self, run_id: str) -> None
    def start(self) -> None
    def begin_turns(self) -> None
    def begin_turn(self, turn: int, agent_id: str) -> None
    def phase(self, name: str) -> ContextManager[None]
    def add_active_call(self, call: CallTiming) -> None
    def add_observer_call(self, call: CallTiming) -> None
    def end_turn(self, *, reply_chars: int) -> TurnTiming
    def snapshot(self) -> RunTiming
    def finish(self) -> RunTiming
```

`summary()` keys are exactly: `duration_ms`, `setup_ms`, `turns_ms`, `teardown_ms`, `active_ms`, `observer_wall_ms`, `observer_compute_ms`, `model_ms`, `provider_calls`, `retries`, `total_tokens`, `tokens_complete`, `token_reported_calls`, `token_missing_calls`, `turns_per_minute`, `observer_parallelism`.

`report(options)` returns the §10.6 shape: `run_id`, `started_at`, `finished_at`, `options`, `duration_ms`, `phase_totals`, `counts`, `tokens`, `efficiency`, `turns`.

`_utc_now()` returns `datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")`.

Token rule: a call "reported usage" only when `prompt_tokens`, `completion_tokens` and `total_tokens` are all non-null. A call with some fields missing counts as missing and its non-null fields remain in its `CallTiming` but are not summed. `complete = provider_calls > 0 and missing_calls == 0`. Strict sums are `None` when `missing_calls > 0`; partial sums cover reported calls only and are `None` when `reported_calls == 0`.

- [ ] **Step 1: Write the failing timing tests**

```python
class StubClock:
    """A monotonic clock the test advances by hand, in milliseconds."""
    def __init__(self):
        self.ms = 0.0
    def __call__(self):
        return self.ms / 1000.0
    def at(self, ms):
        self.ms = float(ms)


def test_fixed_clock_produces_exact_phase_totals():
    clock = StubClock()
    recorder = TimingRecorder("run", clock=clock)
    recorder.start()                    # setup starts at 0.0
    clock.at(100.0)
    recorder.begin_turns()              # setup ends at 100.0
    recorder.begin_turn(1, "Habermas")  # turn starts at 100.0
    with recorder.phase("active"):
        clock.at(1300.0)                # 1200.0
    with recorder.phase("validation"):
        clock.at(1301.0)                # 1.0
    with recorder.phase("commit"):
        clock.at(1309.0)                # 8.0
    with recorder.phase("self_observation"):
        clock.at(1309.4)                # 0.4
    with recorder.phase("observer_wall"):
        clock.at(2209.4)                # 900.0
    recorder.add_active_call(_call(total_tokens=100))
    turn = recorder.end_turn(reply_chars=40)
    clock.at(2210.0)
    run = recorder.finish()
    assert round(turn.turn_total_ms, 1) == 2109.4
    assert round(turn.unaccounted_ms, 1) == 0.0
    assert run.setup_ms == 100.0
    assert run.turns_ms == turn.turn_total_ms
    assert round(run.teardown_ms, 1) == 0.6
```

Add:

- phase sums, `turns_ms`, `unaccounted_ms` clamp at zero;
- two observer calls nested in `observer_wall` produce `observer_parallelism > 1.0` and `model_ms = active_ms + observer_compute_ms`;
- `turns_per_minute`, `chars_per_active_second`, `tokens_per_active_second`;
- strict null propagation with one missing call;
- partial sum of reported calls with `complete:false` and correct reported/missing counts;
- a record where no call reports usage yields null sums in both modes;
- **Review Focus:** a call with `total_tokens=10` but `prompt_tokens=None` counts as missing, and strict nulls all run totals;
- a clock that raises once is caught, logged and recorded as a warning while the run continues;
- `report()` JSON round-trips, contains no prompt/reply text and its per-turn values sum to the phase totals.

- [ ] **Step 2: Run tests to verify they fail**

Run: `venv/bin/pytest tests/test_deliberation_timing.py -v`
Expected: FAIL with missing module.

- [ ] **Step 3: Implement the recorder and reports**

Round durations to one decimal and rates to two decimals at serialization. `snapshot()` uses teardown `0.0` and measures duration to now; `finish()` sets `finished_at`, measures teardown from the last completed turn's close (or setup end) and is idempotent. `phase` records `max(0.0, exit - entry)` and always records on exception. `_safe_clock` catches exceptions, appends one warning per run and returns the last known time (or `0.0`). `summary`/`report` must never raise on arithmetic edge cases; use `None` for undefined rates and `0.0` only for real zero measurements.

- [ ] **Step 4: Run tests to verify they pass**

Run: `venv/bin/pytest tests/test_deliberation_timing.py -v`
Expected: PASS.

- [ ] **Step 5: Verify no commit**

Leave the tree uncommitted.

---

### Task 7: Public and private artifact renderers

**Files:**
- Create: `src/core/deliberation/artifacts.py` (renderers only)
- Test: `tests/test_deliberation_artifacts.py`

**Interfaces:**
- Consumes: `TurnRecord`, `PersonalEntry`, `AgentProfile`, `DeliberationOptions`, `DeliberationScheme`, `RunTiming`, `TurnTiming`.
- Produces:
  - `render_canvas(*, run_id: str, topic: str, scheme_rel_path: str, records: Sequence[TurnRecord], timings: Sequence[TurnTiming], max_chars: int) -> Dict[str, Any]`
  - `render_transcript(*, run_id: str, topic: str, scheme_rel_path: str, max_chars: int, options: DeliberationOptions, records: Sequence[TurnRecord], timings: Sequence[TurnTiming], summary: Mapping[str, Any]) -> str`
  - `render_turtle(*, run_id: str, topic: str, profiles: Sequence[AgentProfile], records: Sequence[TurnRecord], timings: Sequence[TurnTiming], summary: Mapping[str, Any], options: DeliberationOptions) -> str`
  - `render_personal_log(*, run_id: str, topic: str, profile: AgentProfile, entries: Sequence[PersonalEntry], updated: str) -> str`
  - `PersonalLogEntry`, `PersonalLogView` dataclasses and `parse_personal_log(markdown: str) -> PersonalLogView` — the inverse of `render_personal_log`, used by §11.6.

- [ ] **Step 1: Write the failing renderer tests**

```python
def test_canvas_has_topic_three_turns_and_edges():
    canvas = render_canvas(
        run_id="20261028-153000-a1b2c3", topic="Legitimacy?",
        scheme_rel_path="04_Workflows/parliamentary_deliberation/scheme.md",
        records=THREE_RECORDS, timings=THREE_TIMINGS, max_chars=100)
    ids = [node["id"] for node in canvas["nodes"]]
    assert ids == ["topic", "turn_001", "turn_002", "turn_003"]
    topic_node = canvas["nodes"][0]
    assert (topic_node["id"], topic_node["type"]) == ("topic", "text")
    assert "Legitimacy?" in topic_node["text"]
    assert (topic_node["x"], topic_node["y"]) == (520, -440)
    assert (topic_node["width"], topic_node["height"]) == (460, 220)
    assert canvas["nodes"][1]["x"] == -100
    assert canvas["nodes"][2]["x"] == 520
    assert canvas["nodes"][3]["x"] == 1140
    assert {(e["fromNode"], e["toNode"], e["label"]) for e in canvas["edges"]} == {
        ("turn_001", "topic", "ibis:respondsTo"),
        ("turn_002", "turn_001", "ibis:reframes"),
        ("turn_003", "turn_002", "aif:conflicts"),
    }
```

Assert:

- every turn card contains `Speaker`, `Move`, `Target Concept`, `Primary Ontology`, `Responds To`, `Relation`, `Characters: n / max`, `Idea Description` and the reply;
- the transcript has the header option lines and every turn section, and its `## Timing` table has one row per turn;
- the transcript's timing token line distinguishes complete, partial (`reported of total`, `missing`) and not reported;
- `render_turtle` parses with `rdflib.Graph.parse(data=..., format="turtle")`, a SPARQL query returns one row per turn, turn types/edges are right, `talos:agentId` identifies agents, and the run node carries `tokenAccounting`, `tokensComplete`, reported/missing counts and conditional token totals;
- per-turn `talos:totalTokens` appears only when every call in that turn reported all three fields and counts active + observer calls;
- `render_personal_log` has parseable YAML frontmatter, one section per entry with `Public claim`, `Relation`, `Targets`, `My stance`, `Fallback` and `Private note` lines, and a fenced Turtle block that parses standalone; private text appears in the log and not in canvas/transcript/global Turtle;
- `parse_personal_log(render_personal_log(...))` round-trips every entry's `turn`, `speaker_label`, `public_claim`, `relation`, `targets`, `stance`, `note` and `fallback`, plus `turns_observed`, `updated` and the Turtle snapshot; a section missing `My stance` raises `PersonalLogParseError`;
- two calls with the same records and fixed `updated` produce byte-identical strings for canvas, transcript, Turtle and log.

- [ ] **Step 2: Run tests to verify they fail**

Run: `venv/bin/pytest tests/test_deliberation_artifacts.py -v -k "render"`
Expected: FAIL with missing module/functions.

- [ ] **Step 3: Implement the renderers**

Use the exact layout from spec §10: three columns 620 px apart, rows 600 px apart, turn 1 at `(-100, -100)`, topic at `(520, -440)`, turn width 420/height 300, topic width 460/height 220. Turn id `f"turn_{index:03d}"`. Edge id `f"edge_{from}_{to}"`. Target label: `topic` → `Topic`; `turn_NNN` → `Turn NNN — <label>`.

Turtle: base `https://talos.local/run/<run_id>/`, prefixes `ibis`, `aif`, `schema`, `skos`, `talos` (`http://talos.ai/ontology/deliberation#`), `rdfs`, `run`. Agent local name is `agent_{quote(agent_id, safe='')}` (use `urllib.parse.quote`). Write `rdfs:label`, `talos:agentId`, `aif:claimText`, `talos:turnNumber`, `talos:dialecticalMove`, `talos:targetConcept`, `talos:primaryOntology`, `talos:characterCount`, `talos:truncated`, `talos:activeMs`, `talos:observerWallMs`, `talos:turnDurationMs`, `talos:providerCalls`, conditional `talos:totalTokens`, relation edges and `ibis:asserts`. Serialize with `graph.serialize(format="turtle")`.

The run node's prompt/completion/total triple is derived from every `CallTiming` in `timings` under `options.token_accounting`, not from the compact summary's `total_tokens` alone: under strict, write all three only when every call reported; under partial, write the reported-call sums when at least one call reported, paired with `tokensComplete false`. Always write `tokenAccounting`, `tokensComplete`, `tokensReportedCalls` and `tokensMissingCalls`.

Personal log: build YAML frontmatter with `type`, `run_id`, `agent_id`, `label`, `topic`, `turns_observed`, `updated`; body sections exactly as spec §10.4. Each section writes `**Public claim:**`, `**Relation:**`, `**Targets:**` (backticked ids joined by `, `), `**My stance:**`, `**Fallback:** yes|no`, `**Private note:**`. Normalize claim and note newlines to spaces before writing so every field is one line. The fenced Turtle is re-built from the same entries with its own prefix header.

`PersonalLogEntry` mirrors the section: `turn`, `speaker_label`, `public_claim`, `relation`, `targets`, `stance`, `note`, `fallback`. `PersonalLogView` adds `run_id`, `agent_id`, `label`, `turns_observed`, `updated`, `entries` and `rdf`. `parse_personal_log` loads frontmatter with `frontmatter.loads`, requires `type: personal-deliberation-log`, splits on `^## Turn (\d{3}) — (.+)$`, reads each field up to the next field or heading, extracts backticked targets, parses `yes/no`, and extracts the `turtle` fence after `## RDF snapshot`. Missing required fields or a missing frontmatter key raise `PersonalLogParseError`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `venv/bin/pytest tests/test_deliberation_artifacts.py -v -k "render"`
Expected: PASS.

- [ ] **Step 5: Verify no commit**

Leave the tree uncommitted.

---

### Task 8: Run folder, atomic writes and manifest/timing store

**Files:**
- Modify: `src/core/deliberation/artifacts.py`
- Test: `tests/test_deliberation_artifacts.py`

**Interfaces:**
- Produces:
  - `generate_run_id(now: Optional[datetime] = None) -> str`
  - `create_run_directory(*, scheme_path: Path, vault_root: Path, run_id: Optional[str] = None) -> Tuple[Path, str]`
  - `ArtifactStore` with the constructor and methods below.

```python
class ArtifactStore:
    def __init__(self, *, run_dir: Path, vault_root: Path, run_id: str,
                 topic: str, max_chars: int, options: DeliberationOptions,
                 scheme: DeliberationScheme, scheme_rel_path: str,
                 roster: RosterResolution, profiles: Sequence[AgentProfile],
                 started_at: str, warnings: List[str],
                 wall_clock: Callable[[], str] = _utc_now) -> None: ...
    def write_initial(self, timing: RunTiming) -> List[str]: ...
    def write_turn(self, records: Sequence[TurnRecord], timing: RunTiming,
                   *, status: str = "running") -> List[str]: ...
    def write_personal_logs(self,
                            entries_by_agent: Mapping[str, Sequence[PersonalEntry]]) -> None: ...
    def write_terminal(self, *, status: str, timing: RunTiming,
                       error: Optional[str] = None) -> List[str]: ...
    def artifact_paths(self, *, vault_relative: bool) -> Dict[str, str]: ...
    def roster_agents(self) -> List[Dict[str, Any]]: ...
```

`roster_agents()` returns the tab-ready rows in roster order (participants first, then observer-only): `agent_id`, `label`, `role`, `note_path`, `model`, `temperature`, `stage`, `log_path`. `log_path` is run-relative with the same sanitized slug used for the directory. It is the single source for `run.json.roster.agents` and `start.roster.agents`.

- [ ] **Step 1: Write the failing store tests**

```python
def test_store_writes_a_real_run_folder_and_atomic_artifacts(tmp_path):
    store, timing = _store_with_three_turns(tmp_path)
    warnings = store.write_turn(THREE_RECORDS, timing)
    run_dir = store.run_dir
    assert (run_dir / "conversation.canvas").is_file()
    assert (run_dir / "conversation.md").is_file()
    assert (run_dir / "conversation.ttl").is_file()
    assert (run_dir / "run.json").is_file()
    assert (run_dir / "timings.json").is_file()
    assert (run_dir / "agents" / "Habermas" / "personal_obsidian_logs.md").is_file()
    manifest = json.loads((run_dir / "run.json").read_text())
    assert manifest["options"] == {
        "observer_roster": "scheme", "on_disconnect": "stop",
        "token_accounting": "strict"}
    assert manifest["turns_completed"] == 3
    assert manifest["artifacts"]["canvas"] == "conversation.canvas"
    agents = manifest["roster"]["agents"]
    assert [a["agent_id"] for a in agents] == ["Habermas", "Wittgenstein", "Newton"]
    assert agents[0]["role"] == "speaker"
    assert agents[0]["log_path"] == "agents/Habermas/personal_obsidian_logs.md"
    assert warnings == []
```

Assert also:

- run directory creation is `exist_ok=False`, a collision retries with a new suffix, and every created path stays under the vault;
- a scheme path containing `..` or a symlink escaping the vault is refused;
- an unwritable run parent raises `ArtifactWriteError` and leaves no partial run folder (skip this assertion when `os.geteuid() == 0`);
- agent directory slugs are `[A-Za-z0-9_-]`; two ids that sanitize equal get distinct hash-suffixed directories;
- `write_initial` creates empty personal logs for every observer roster member (including vault-only observers) and writes `run.json` with `status:"running"`, `turns_completed:0`, `total_tokens:null`, `tokens_complete:false`, `token_reported_calls:0`, `token_missing_calls:0`;
- `write_terminal` records `completed`/`stopped`/`failed`, `finished_at` and the optional error;
- only the timing-report write is tolerant: forcing the `timings.json` atomic write to raise (for example by monkeypatching the store's `_write_json` for that path) appends a warning, keeps the rest of the artifacts, and does not raise;
- rewriting the same records with a fixed `wall_clock` produces byte-identical public files and private logs;
- the manifest contains no system prompts, API keys or absolute paths.

- [ ] **Step 2: Run tests to verify they fail**

Run: `venv/bin/pytest tests/test_deliberation_artifacts.py -v -k "store or run_folder"`
Expected: FAIL with missing names.

- [ ] **Step 3: Implement the store**

Atomic write helper: create a sibling `tempfile.NamedTemporaryFile(dir=target.parent, delete=False)`, write UTF-8, `flush`, `os.fsync`, close, `os.replace`; unlink the temp on failure. JSON is `json.dumps(..., ensure_ascii=False, indent=2) + "\n"`.

`generate_run_id`: UTC `YYYYMMDD-HHMMSS-<6 hex>` using `secrets.token_hex(3)`. `create_run_directory`: validate the scheme resolves inside the vault, make `scheme_path.parent / "runs"`, try `mkdir(exist_ok=False)` up to five times with a fresh suffix on collision, and raise `ArtifactWriteError` on OSError. `ArtifactStore` resolves `run_dir` and checks it stays under the vault.

`write_initial` writes canvas, transcript, Turtle, empty personal logs, timing report, then manifest. `write_turn` writes the same public files and personal logs are written separately; timing failure is the only tolerated write failure. `write_terminal` rewrites public files with the terminal status. Manifest `artifacts` is run-relative; `artifact_paths(vault_relative=True)` returns the vault-relative canvas/transcript/graph/timings/agents paths for the stream. The manifest's `roster` block includes `participants`, `observers`, `skipped` and `agents` from `roster_agents()`; there is no separate top-level `agents` key.

- [ ] **Step 4: Run tests to verify they pass**

Run: `venv/bin/pytest tests/test_deliberation_artifacts.py -v`
Expected: PASS.

- [ ] **Step 5: Verify no commit**

Leave the tree uncommitted.

---

### Task 9: Bounded run registry and shutdown join

**Files:**
- Create: `src/core/deliberation/control.py`
- Test: `tests/test_deliberation_control.py`

**Interfaces:**
- Consumes: `RunControl`, `RegistryFull`.
- Produces:

```python
@dataclass
class RunReservation:
    token: str
    control: RunControl
    run_id: Optional[str] = None
    worker: Optional[threading.Thread] = None

class RunRegistry:
    def __init__(self, limit: int = 8) -> None: ...
    def reserve(self, control: Optional[RunControl] = None) -> RunReservation: ...
    def bind(self, reservation: RunReservation, run_id: str) -> None: ...
    def release(self, reservation: RunReservation) -> None: ...
    def set_worker(self, reservation: RunReservation,
                   worker: threading.Thread) -> None: ...
    def cancel(self, run_id: str) -> bool: ...
    def cancel_all(self) -> None: ...
    def shutdown(self, timeout: float = 5.0) -> None: ...
    def __len__(self) -> int: ...
```

- [ ] **Step 1: Write the failing registry tests**

```python
def test_registry_bound_rejects_before_any_run_exists():
    registry = RunRegistry(limit=2)
    first = registry.reserve(RunControl())
    second = registry.reserve(RunControl())
    with pytest.raises(RegistryFull):
        registry.reserve(RunControl())
    registry.release(first)
    assert len(registry) == 1
    registry.release(second)
    assert len(registry) == 0


def test_cancel_only_sets_the_named_run():
    registry = RunRegistry(limit=3)
    a = registry.reserve(RunControl())
    b = registry.reserve(RunControl())
    registry.bind(a, "run-a")
    registry.bind(b, "run-b")
    assert registry.cancel("run-a") is True
    assert a.control.cancel_event.is_set()
    assert not b.control.cancel_event.is_set()
    assert registry.cancel("missing") is False
```

Also assert `cancel_all` sets every registered event, `shutdown` sets every event and joins a real sleep-and-exit worker thread within the timeout, `release` removes both the reservation and the run-id mapping, and `bind` requires a live reservation. Use a `threading.Barrier` in the worker test to make the join observable; no model calls.

- [ ] **Step 2: Run tests to verify they fail**

Run: `venv/bin/pytest tests/test_deliberation_control.py -v`
Expected: FAIL with missing module.

- [ ] **Step 3: Implement the registry**

One `threading.Lock` guards a dict token → reservation and a dict run_id → reservation. `reserve` raises `RegistryFull("run registry is full")` when `len(reservations) >= limit`. `bind` stores the run id and must not silently replace a different reservation. `release` is idempotent. `shutdown` calls `cancel_all`, snapshots workers under the lock, then joins each with the remaining timeout; it never holds the lock while joining.

- [ ] **Step 4: Run tests to verify they pass**

Run: `venv/bin/pytest tests/test_deliberation_control.py -v`
Expected: PASS.

- [ ] **Step 5: Verify no commit**

Leave the tree uncommitted.

---

### Task 10: Roster resolution and preflight

**Files:**
- Create: `src/core/deliberation/engine.py` (preflight half)
- Test: `tests/test_deliberation_engine.py`

**Interfaces:**
- Consumes: `parse_deliberation_scheme`, `load_agent`, `resolve_chat_model`, `resolve_chat_client`, `strip_citation_markers`, `validate_options`, `types`.
- Produces:
  - `preview_deliberation(*, user_id: str, project_id: str, topic: str, scheme: str = "", max_chars: int = DEFAULT_MAX_CHARS, options: Optional[DeliberationOptions] = None) -> Dict[str, Any]`
  - Internal `_prepare_run(...)` reused by `run_deliberation`.

`preview_deliberation` returns:

```python
{
    "scheme_path": "04_Workflows/.../scheme.md",
    "turns": [{"index": 1, "speaker": "Habermas", "label": "Jürgen Habermas",
               "move": "Initial Stance", "target_concept": "..."}],
    "participants": ["Habermas", "Wittgenstein", "Newton"],
    "observers": ["Habermas", "Newton", "Wittgenstein", "ExtraAgent"],
    "agents": [{"agent_id": "Habermas", "label": "Jürgen Habermas",
                "role": "speaker", "model": "deepseek-chat",
                "temperature": 0.7, "stage": "speaker",
                "note_path": "04_Workflows/.../Habermas.md",
                "log_path": None}],
    "skipped": [{"agent_id": "NoModel", "reason": "note has no model"}],
    "provider_calls": 32,
    "warnings": [],
}
```

`agents` is in the same order as `RosterResolution.agents` (participants first, then observer-only agents by id); `preview_deliberation` ignores the topic for validation, so the workspace can preview before the user types one. `log_path` is `None` because no run folder exists yet.

`provider_calls = len(turns) * len(observers)`: each turn makes one active call plus one observer call for every roster member other than the speaker. Participants are always in the observer roster, so the active and observer counts add to the roster size.

- [ ] **Step 1: Write the failing roster tests**

Create a real temp vault under `tmp_path` with three persona notes, an unrelated valid `agent-workflow-node`, a note with no `model`, a duplicate id on two sorted paths, and a scheme table. Then assert:

```python
def test_scheme_roster_never_loads_unrelated_vault_agents(tmp_path):
    preview = preview_deliberation(
        user_id="alice", project_id="thesis", topic="Legitimacy?",
        scheme="04_Workflows/parliamentary_deliberation/scheme.md")
    assert preview["participants"] == ["Habermas", "Wittgenstein", "Newton"]
    assert preview["observers"] == ["Habermas", "Newton", "Wittgenstein"]
    assert [a["agent_id"] for a in preview["agents"]] == \
        ["Habermas", "Wittgenstein", "Newton"]
    assert preview["agents"][0]["role"] == "speaker"
    assert preview["agents"][0]["temperature"] == 0.7
    assert preview["agents"][0]["log_path"] is None
    assert preview["provider_calls"] == 8 + 16


def test_preview_accepts_an_empty_topic(tmp_path):
    preview = preview_deliberation(
        user_id="alice", project_id="thesis", topic="",
        scheme="04_Workflows/parliamentary_deliberation/scheme.md")
    assert preview["participants"] == ["Habermas", "Wittgenstein", "Newton"]


def test_vault_roster_adds_valid_agents_and_skips_invalid_ones(tmp_path):
    preview = preview_deliberation(
        user_id="alice", project_id="thesis", topic="Legitimacy?",
        scheme="04_Workflows/parliamentary_deliberation/scheme.md",
        options=DeliberationOptions(observer_roster="vault"))
    assert "ExtraAgent" in preview["observers"]
    assert preview["observers"] == sorted(preview["observers"])
    assert {"agent_id": "NoModel", "reason": "note has no model"} in preview["skipped"]
    assert preview["agents"][-1]["agent_id"] == "ExtraAgent"
    assert preview["agents"][-1]["role"] == "observer"
    assert preview["provider_calls"] == 8 + 24
```

Also assert:

- a missing scheme speaker, blank persona prompt, missing raw `model` key on a participant, duplicate scheme speaker resolving to one id, and a scheme path containing `..`, an absolute path, a non-`.md` file or a symlink escaping the vault each raise a `DeliberationError` naming the offending value;
- `observer_roster:"scheme"` creates no private log directory for unrelated agents;
- duplicate vault agent ids choose the lexicographically first note path and warn;
- **Review Focus:** a persona note with `label` and quoted `temperature: "0.7"` resolves label and temperature correctly;
- `preview_deliberation` needs no provider key, while `run_deliberation` for a participant with no key yields `final ok:false` and creates no run directory;
- a validation failure creates no run directory (assert `not (vault / "04_Workflows" / "parliamentary_deliberation" / "runs").exists()`).

- [ ] **Step 2: Run tests to verify they fail**

Run: `venv/bin/pytest tests/test_deliberation_engine.py -v -k "preview or roster"`
Expected: FAIL with missing `preview_deliberation`.

- [ ] **Step 3: Implement preflight**

`_scan_agent_notes(vault_root)` walks `sorted(vault_root.glob("**/*.md"))`, skips unreadable/symlinked-escape notes, reads frontmatter, keeps `type == "agent-workflow-node"`, and maps `agent_id` (or stem) to a sorted list of note paths. Keep the raw frontmatter `model` and `label` beside the path.

`_prepare_run`:

1. Validate `user_id`, `project_id`, trimmed topic length, `max_chars` type/range and `validate_options`. Preview passes `require_topic=False`, so the workspace can list agents before the user types a topic.
2. Resolve `<project>/Verse/02.research_vault`; refuse missing.
3. Resolve the scheme under the vault, refusing absolute paths, any `..` part, non-`.md`, a symlink, and a resolved path outside the vault; parse it.
4. For each distinct scheme speaker in first-appearance order: require a note, a raw non-empty `model`, and a non-empty prompt after `strip_citation_markers`. Load `VaultAgent` through `load_agent` for label/temperature/prompt; use the scanned note path. Build `AgentProfile` with `note_path` vault-relative and `stage` from the note frontmatter.
5. Reject two speaker names resolving to one agent id.
6. Build participant clients by declared model: `resolve_chat_model` for the effective model; if no injected `client`, call `resolve_chat_client` and let `PersonaUnavailable` fail with the provider-named message.
7. For `"vault"`, consider every other scanned id; skip with `{"agent_id", "reason"}` for an unreadable note, empty prompt, missing raw model, or `PersonaUnavailable`; append an `observer_skipped: ...` warning. Sort observers by `agent_id`. For `"scheme"`, observers are the participants.
8. Return the vault root, scheme, relative scheme path, roster and a `model -> client` cache.

`preview_deliberation` runs steps 1–5 and 7 with client construction disabled, then computes the plan and call count. It builds `agents` rows from `roster.agents`, marking `role` as `"speaker"` for participants and `"observer"` otherwise, and sets `log_path` to `None`. It returns `warnings` too. It never creates a run directory. In that mode it cannot discover a missing provider key, so its `skipped` list covers only notes with no model, an unreadable body or an empty prompt; the real run may skip additional notes whose model has no constructible client.

- [ ] **Step 4: Run tests to verify they pass**

Run: `venv/bin/pytest tests/test_deliberation_engine.py -v -k "preview or roster"`
Expected: PASS.

- [ ] **Step 5: Verify no commit**

Leave the tree uncommitted.

---

### Task 11: Real loopback fixture and engine happy path

**Files:**
- Create: `tests/deliberation_stub.py`
- Modify: `src/core/deliberation/engine.py` (sessions and turn loop)
- Test: `tests/test_deliberation_engine.py`

**Interfaces:**
- Consumes: preflight, `build_system_prompt`, `build_active_prompt`, `build_observer_prompt`, `parse_active_reply`, `parse_observation`, `TimingRecorder`, `ArtifactStore`, `create_run_directory`.
- Produces: `run_deliberation(*, user_id, project_id, topic, scheme, max_chars, options=DeliberationOptions(), client=None, model_override=None, clock=None, control=None) -> Iterator[Dict[str, Any]]`.

- [ ] **Step 1: Write the real loopback fixture**

Create `tests/deliberation_stub.py` with a real `ThreadingHTTPServer` and `BaseHTTPRequestHandler`:

```python
class LoopbackState:
    def __init__(self):
        self.requests = []
        self.active_delay = 0.0
        self.observer_delay = 0.0
        self.active_gate = None               # optional threading.Event; blocks an active reply
        self.active_gate_at = None            # zero-based active-call index the gate holds; None holds every one
        self.active_calls = 0
        self.active_status = 200              # 500 returns an OpenAI error body
        self.observer_status = 200
        self.drop_active = False              # close without a response
        self.drop_observer = False
        self.omit_usage_for_observer = None   # zero-based observer call index
        self.active_reply = lambda prompt, n: json.dumps({
            "reply": f"Active claim {n}.",
            "responds_to": ["topic"],
            "relation": "ibis:respondsTo",
        })
        self.observer_reply = lambda prompt, n: json.dumps({
            "stance": "conflict", "note": f"Private note {n}."})
        self.observer_calls = 0

class LoopbackServer:
    def __init__(self, state=None): ...
    @property
    def base_url(self) -> str: ...   # "http://127.0.0.1:<port>/v1"
    def __enter__(self): ...
    def __exit__(self, *exc): ...
```

`do_POST` accepts `/v1/chat/completions` and `/chat/completions`, records the JSON body, detects `MODE: OBSERVER` in the last user message, sleeps the configured delay, and, for an active call only, waits on `active_gate` when one is installed and `active_gate_at` is `None` or equals that call's zero-based index (`active_calls` counts up before the wait). This lets the browser test install a gate before a run and deterministically hold turn 4; waiting is released only when the test calls `set()`. It then builds a Chat Completions JSON response with the configured content, and includes `usage: {prompt_tokens, completion_tokens, total_tokens}` unless this observer call is selected for omission. A non-200 `active_status`/`observer_status` returns the OpenAI error shape; the corresponding `drop_*` flag closes the connection without a response. Start `serve_forever` on a daemon thread. The fixture is real network I/O; it never touches `openai.OpenAI` itself.

- [ ] **Step 2: Write the failing happy-path engine test**

```python
def test_engine_runs_three_turns_with_persistent_sessions(tmp_path):
    vault = _seed_vault(tmp_path, turns=3)
    with LoopbackServer() as stub:
        client = openai.OpenAI(api_key="loopback", base_url=stub.base_url)
        events = list(run_deliberation(
            user_id="alice", project_id="thesis", topic="Legitimacy?",
            scheme="04_Workflows/parliamentary_deliberation/scheme.md",
            max_chars=100, client=client,
        ))
    assert [e["type"] for e in events] == [
        "start", "turn_start", "turn", "observations",
        "turn_start", "turn", "observations",
        "turn_start", "turn", "observations", "final",
    ]
    final = events[-1]
    assert final["ok"] is True and final["status"] == "completed"
    assert final["turns_completed"] == 3
    assert len(stub.state.requests) == 3 + 6
```

Assert also:

- each request's `model` matches the persona note (or `model_override`);
- the turn-3 active request's message list contains the turn-1 user prompt and assistant reply, proving persistent session history;
- every active prompt after turn 1 contains all prior replies and target ids;
- every committed reply is ≤ 100 characters;
- the run folder has canvas/transcript/Turtle/manifest/timings and one private log per observer;
- the active speaker's private log starts with `My stance: self` and `Private note: I made this claim.`;
- no private note or system prompt appears in canvas, transcript or global Turtle;
- `turn.timing` carries active/observer counts and the final timing matches `timings.json`;
- `run.json.roster`, `options` and `scheme.turns` match the prepared run;
- the start event's `roster.agents` carries `agent_id`, `label`, `role`, `model`, `temperature`, `stage`, `note_path` and a run-relative `log_path` under `agents/<slug>/` for every roster member.

- [ ] **Step 3: Run test to verify it fails**

Run: `venv/bin/pytest tests/test_deliberation_engine.py::test_engine_runs_three_turns_with_persistent_sessions -v`
Expected: FAIL with missing `run_deliberation` behavior.

- [ ] **Step 4: Implement sessions and the turn loop**

Before the loop, build the run folder and emit the start envelope. `create_run_directory` gives `(run_dir, run_id)`; build `ArtifactStore` from the prepared run (topic, max_chars, options, scheme, relative scheme path, roster, profiles, `started_at`, warnings), call `write_initial`, then yield `start` with `run_id`, vault-relative `run_dir`, `canvas_path`, topic, `max_chars`, vault-relative `scheme`, the dumped options, `roster` (`participants`, `observers`, `skipped`, and `agents` from `store.roster_agents()`), `started_at`, `turn_plan` and `warnings`. The bridge forwards this event unchanged, so the store's rows are the only source of per-agent paths for the workspace.

`PersonaSession` holds `profile`, effective `model`, `client`, `system_prompt` (`build_system_prompt(profile.system_prompt, max_chars)`) and a mutable `history`.

For each `SchemeTurn`:

1. Check `control.cancel_event`; finalize `stopped` before any call.
2. `begin_turns()` once before the first turn; `begin_turn`; emit `turn_start` with plan fields and `elapsed_ms` from `timing.snapshot().duration_ms`.
3. Build `public_graph`, `private_log`, `allowed_targets` (`topic` plus prior ids). Build the active prompt. Enforce `MAX_CONTEXT_CHARS`.
4. Under `phase("active")`, call the provider non-streaming. Append each successful user/assistant exchange to that session's history. Record a `CallTiming` for every attempt. On transport error raise a `DeliberationError` (run fails).
5. Parse the reply. On `PromptParseError`, make one format-correction call; still unusable → fail. If `over_limit`, make one shorten call; still over → `with_truncation()` plus warning.
6. Re-check cancel; discard the in-flight turn and finalize `stopped`.
7. Build `TurnRecord`. Under `phase("commit")`, append it and write canvas/transcript/Turtle/manifest.
8. Under `phase("self_observation")`, append the deterministic self entry and write that persona's log.
9. Under `phase("observer_wall")`, submit one observer call per other roster member in sorted order to a `ThreadPoolExecutor`. Each worker builds the observer prompt from that persona's session and current private log, makes at most two calls, appends a successful exchange to that session's history, and returns `(PersonalEntry, CallTiming, ObserverOutcome)`; failed calls append nothing. After the futures join, consume the results in submission order in the main thread, append each entry, write that persona's log atomically, and record every observer call in the turn timing. Keeping the recorder and shared entry map on the main thread avoids locks in the hot path.
10. `end_turn(reply_chars=...)`; emit `turn` with the compact timing block (`active_attempt_count = len(active_attempts)`, `observer_call_count = len(observer_calls)`, and the final active attempt's `prompt_tokens`/`completion_tokens`/`total_tokens`, or nulls when that call omitted usage), then `observations` with the outcomes. Emit `turn` before `observations`.

After the last turn, append `client_disconnected` warning if set, `timing.finish()`, write terminal artifacts, emit `final`. On every exceptional path, catch, mark the manifest `failed`, and yield a final `ok:false`; on `GeneratorExit`, write a `stopped` manifest in `finally` and re-raise.

- [ ] **Step 5: Run tests to verify they pass**

Run: `venv/bin/pytest tests/test_deliberation_engine.py -v -k "engine_runs_three_turns"`
Expected: PASS.

- [ ] **Step 6: Verify no commit**

Leave the tree uncommitted.

---

### Task 12: Engine failure, retry, stop and context paths

**Files:**
- Modify: `src/core/deliberation/engine.py`
- Test: `tests/test_deliberation_engine.py`

**Interfaces:**
- Consumes: everything from Task 11.
- Produces: the failure semantics in spec §9.8 and §9.7; no new public names.

- [ ] **Step 1: Write the failing robustness tests**

Using `LoopbackServer` modes:

```python
def test_active_500_fails_the_run_but_keeps_partial_artifacts(tmp_path, vault):
    with LoopbackServer() as stub:
        stub.state.active_status = 500
        events = list(run_deliberation(
            user_id="alice", project_id="thesis", topic="Legitimacy?",
            scheme=SCHEME, max_chars=100,
            client=openai.OpenAI(api_key="loopback", base_url=stub.base_url)))
    assert events[-1]["ok"] is False
    assert events[-1]["status"] == "failed"
    manifest = json.loads((_only_run_dir(vault) / "run.json").read_text())
    assert manifest["status"] == "failed"
```

Add tests for:

- active malformed JSON → one format-correction request, then success; malformed twice → `failed`, never a canned reply;
- reply over the limit once → one shorten request containing the exact count and limit; still over → committed reply exactly `max_chars` with `truncated:true` and a warning;
- observer transport failure → one fallback `neutral` entry, warning, run continues; observer invalid JSON → one retry, then fallback;
- observer note over 400 characters → truncated with a warning;
- `control.cancel_event.set()` before a turn → `stopped`, no provider call, completed turns preserved;
- cancel during a delayed active call → the returned turn is discarded, manifest `stopped`, no fourth public turn;
- `MAX_CONTEXT_CHARS` exceeded → `failed` with `DeliberationContextTooLarge`, no silent history truncation;
- closing the generator (`generator.close()`) writes a `stopped` manifest in `finally`;
- `token_accounting: "strict"` with one omitted observer usage → final totals `null`, `tokens_complete:false`, reported/missing counts sum to provider calls;
- `token_accounting: "partial"` → reported-only sum, `tokens_complete:false`, partial `tokens_per_active_second`;
- `on_disconnect:"stop"`/`"continue"` are echoed in the manifest; setting only `client_disconnected` appends the warning and does not stop the run.

- [ ] **Step 2: Run tests to verify they fail**

Run: `venv/bin/pytest tests/test_deliberation_engine.py -v -k "fail or cancel or truncat or context or token_accounting"`
Expected: several FAILs because only the happy path exists.

- [ ] **Step 3: Implement the failure paths**

Use a single `_finalize(status, error=None)` helper that appends the `client_disconnected` warning once, calls `timing.finish()` idempotently, writes terminal artifacts (tolerating only the timing-file warning), and returns the final event. Keep `terminal` and `run_created` flags so `finally` writes `stopped` only when no other terminal state was written. Never invent a public reply; observer fallbacks use `"Observation unavailable: <reason>"` and `stance:"neutral"`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `venv/bin/pytest tests/test_deliberation_engine.py -v`
Expected: PASS.

- [ ] **Step 5: Verify no commit**

Leave the tree uncommitted.

---

### Task 13: NDJSON run endpoint, cancel endpoint and shutdown hook

**Files:**
- Create: `src/routers/deliberation.py`
- Modify: `app.py:100-115`
- Test: `tests/test_deliberation_endpoint.py`

**Interfaces:**
- Consumes: `run_deliberation`, `RunRegistry`, `RunControl`, `DeliberationOptions`, `validate_options`.
- Produces:
  - `POST /api/discourse/deliberation/run`
  - `POST /api/discourse/deliberation/{run_id}/cancel`
  - `shutdown_deliberation_runs() -> None`
  - module-level `REGISTRY: RunRegistry`

- [ ] **Step 1: Write the failing endpoint tests**

Point the engine config at a temp vault and a real loopback server, then use `TestClient(app)`:

```python
def test_run_endpoint_streams_start_turns_and_final(tmp_path, monkeypatch):
    _configure_loopback(tmp_path, monkeypatch)
    response = CLIENT.post(URL, json={
        "user_id": "alice", "project_id": "thesis", "topic": "Legitimacy?",
        "scheme": "04_Workflows/parliamentary_deliberation/scheme.md",
        "max_chars": 100, "observer_roster": "scheme",
        "on_disconnect": "stop", "token_accounting": "strict",
    })
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/x-ndjson")
    lines = [json.loads(line) for line in response.text.splitlines() if line]
    assert lines[0]["type"] == "start"
    assert lines[0]["options"] == {
        "observer_roster": "scheme", "on_disconnect": "stop",
        "token_accounting": "strict"}
    assert lines[-1]["type"] == "final" and lines[-1]["ok"] is True
```

Add tests:

- omitted options resolve to the documented defaults in `start.options`;
- `start["roster"]["agents"]` carries `agent_id`, `role`, `note_path` and `log_path` for every roster member, including a vault-only observer under `observer_roster:"vault"`, and matches the ordering of `start["roster"]["participants"]` then the observer-only ids;
- an unknown field and each invalid option value yield one final `ok:false` and no run directory;
- a non-object JSON body yields one final `ok:false`;
- a full registry yields one final `ok:false` and no run directory, then releasing the slots lets a run start;
- `POST /cancel` for an unknown run returns `ok:false` with `status:"not-running"`; for a live run it sets the event and the stream ends `stopped`;
- `app.router.on_shutdown` contains `shutdown_deliberation_runs` (the hook is registered).
- the endpoint never returns a pre-stream 422 for a misspelled option or field.

- [ ] **Step 2: Run tests to verify they fail**

Run: `venv/bin/pytest tests/test_deliberation_endpoint.py -v`
Expected: FAIL with 404 (no route).

- [ ] **Step 3: Implement the router and bridge**

Parse the JSON body manually in an async endpoint, rejecting unknown fields and invalid types/options before reserving. On parse error or `RegistryFull`, return `StreamingResponse(iter([json.dumps(final) + "\n"]), media_type="application/x-ndjson", headers={"Cache-Control":"no-store","X-Accel-Buffering":"no"})`.

For a valid request: reserve a `RunReservation` with a fresh `RunControl`, start a daemon worker thread, and return an async NDJSON generator. The worker drains `run_deliberation` into a `_RunBridge` queue, binds the reservation when it sees `start["run_id"]`, pushes every event, always pushes a terminal final if the engine did not, and releases the reservation in `finally`. Events are forwarded verbatim: the router never reshapes `start.roster.agents`, because the workspace addresses private logs by the rows the store emitted. `_RunBridge.detach()` makes `push` a no-op, so a detached background run never accumulates events for a viewer that is gone.

The async generator:

- yields queued events as UTF-8 JSON lines;
- checks `await request.is_disconnected()` at least every 250 ms (sleep 50 ms between empty queue reads);
- on `"stop"`: set both `cancel_event` and `client_disconnected`, detach the bridge, and return; on `"continue"`: set `client_disconnected`, detach, and return without cancelling;
- on `GeneratorExit`/cancellation, applies the same policy once, using `cancel_event.is_set()` as the explicit-Stop signal;
- never yields after the final envelope.

`app.py`: import `deliberation as deliberation_router`, include its router, and `app.add_event_handler("shutdown", deliberation_router.shutdown_deliberation_runs)`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `venv/bin/pytest tests/test_deliberation_endpoint.py -v`
Expected: PASS.

- [ ] **Step 5: Verify no commit**

Leave the tree uncommitted.

---

### Task 14: Live HTTP disconnect, continue and background cancel

**Files:**
- Create: `tests/test_deliberation_live_http.py`
- Test: `tests/test_deliberation_live_http.py`

**Interfaces:**
- Consumes: the real app, `LoopbackServer`, `uvicorn.Server`, `httpx`.
- Produces: proof of both disconnect policies and the background-cancel path over a real socket.

- [ ] **Step 1: Write the failing live tests**

Start the real app in-process on a free port:

```python
config = uvicorn.Config(app, host="127.0.0.1", port=port,
                        log_level="warning")
server = uvicorn.Server(config)
thread = threading.Thread(target=server.run, daemon=True)
thread.start()
_wait_for_health(f"http://127.0.0.1:{port}/api/health")
```

Use `httpx.stream("POST", ..., json=payload, timeout=10)` and close the response after three `turn` events. Then poll `run.json`. The module's helpers are `_start_app` (temp vault plus real uvicorn on a free port), `_payload` (the request body with option overrides), `_only_run_dir` (asserts exactly one folder under the scheme's `runs/`) and `_wait_for_status` (polls until the manifest status is in the given set):

```python
def test_disconnect_stop_writes_stopped_manifest(tmp_path, monkeypatch):
    with LoopbackServer() as stub:
        stub.state.active_delay = 0.25
        base = _start_app(tmp_path, monkeypatch, stub)
        with httpx.stream("POST", base + URL, json=_payload(on_disconnect="stop"),
                          timeout=10) as response:
            for line in response.iter_lines():
                if json.loads(line)["type"] == "turn":
                    break
        run_dir = _only_run_dir(tmp_path)
        manifest = _wait_for_status(run_dir, {"stopped"})
        assert manifest["status"] == "stopped"
        assert any("client_disconnected" in w for w in manifest["warnings"])
        before = len(stub.state.requests)
        time.sleep(0.8)
        assert len(stub.state.requests) == before
```

Add tests:

- **Review Focus:** a disconnect racing an explicit `/cancel` produces exactly one terminal status and no worker left registered;
- `on_disconnect:"continue"` closed after turn 3 → all 8 turns land on disk, `run.json` is `completed` with `client_disconnected`, the loopback received the remaining calls, and `len(REGISTRY) == 0` after the worker exits;
- background `continue` run closed after turn 1, then `/cancel` while registered → `stopped` and no later calls;
- full registry → final `ok:false`, no run folder;
- app shutdown while a `continue` run is registered → `shutdown_deliberation_runs()` returns after the worker exits and the manifest is terminal.

- [ ] **Step 2: Run tests to verify they fail**

Run: `venv/bin/pytest tests/test_deliberation_live_http.py -v`
Expected: FAIL because the bridge does not yet apply the disconnect policy correctly (or missing route).

- [ ] **Step 3: Fix the bridge until the live paths pass**

Do not change the engine's contract. The route owns the policy; the engine only observes `client_disconnected`. Ensure the worker keeps draining after a continue-detach, that the queue never blocks the worker when the consumer is gone, and that the registry releases in the worker's `finally`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `venv/bin/pytest tests/test_deliberation_live_http.py -v`
Expected: PASS.

- [ ] **Step 5: Verify no commit**

Leave the tree uncommitted.

---

### Task 15: Efficiency benchmark runner

**Files:**
- Create: `scripts/benchmark_deliberation.py`
- Test: `tests/test_deliberation_benchmark.py`

**Interfaces:**
- Consumes: `preview_deliberation`, `run_deliberation`, `resolve_chat_client`, `LoopbackServer`.
- Produces: `main(argv: Optional[Sequence[str]] = None) -> int` and the JSON report described in spec §15.5.

- [ ] **Step 1: Write the failing benchmark tests**

```python
def test_dry_run_makes_no_provider_calls_and_writes_no_run(tmp_path, capsys):
    with LoopbackServer() as stub:
        code = main([
            "--user", "alice", "--project", "thesis", "--topic", "Legitimacy?",
            "--scheme", SCHEME, "--base-url", stub.base_url,
            "--api-key", "loopback", "--json", str(tmp_path / "report.json"),
        ])
    assert code == 0
    assert len(stub.state.requests) == 0
    assert not (tmp_path / "report.json").exists()
    assert "24" in capsys.readouterr().out
```

Add tests:

- `--run --repeat 2` with two runs creates two run folders and writes a report; the aggregate median is `statistics.median` of the two durations;
- `--run --observer-roster vault` with an extra valid note calls it once per turn and reports the higher planned/actual call count;
- a missing scheme or missing persona exits non-zero with a clear message and no fabricated report;
- strict/partial token aggregation across runs follows the run-level `tokens_complete` policy;
- the report contains no prompt or reply text.

- [ ] **Step 2: Run tests to verify they fail**

Run: `venv/bin/pytest tests/test_deliberation_benchmark.py -v`
Expected: FAIL with missing module.

- [ ] **Step 3: Implement the runner**

Argparse flags exactly: `--user`, `--project`, `--topic`, `--scheme`, `--max-chars`, `--repeat`, `--out`, `--base-url`, `--api-key`, `--model`, `--observer-roster`, `--token-accounting`, `--json`, `--run`. Dry run is the default; `preview_deliberation` supplies the plan and call count and no client is constructed. `--run` drains `run_deliberation` directly with an injected real `openai.OpenAI` for `--base-url/--api-key`, otherwise resolves the saved provider. Aggregate `min`/`median`/`max` for duration, active ms, observer wall ms, observer compute ms, provider calls, turns/minute, chars/active-second and observer parallelism. Token fields follow strict/partial and are `null` rather than guessed.

- [ ] **Step 4: Run tests to verify they pass**

Run: `venv/bin/pytest tests/test_deliberation_benchmark.py -v`
Expected: PASS.

- [ ] **Step 5: Verify no commit**

Leave the tree uncommitted.

---

### Task 16: Create the three persona notes in the real vault

**Files:**
- Create: `data/users/Panos/projects/assembly_deliberation/Verse/02.research_vault/04_Workflows/parliamentary_deliberation/Habermas.md`
- Create: `.../Wittgenstein.md`
- Create: `.../Newton.md`

**Interfaces:**
- Consumes: the label fallback from Task 1 and the parser.
- Produces: three real `agent-workflow-node` notes whose stems are the scheme's persona ids.

- [ ] **Step 1: Write the notes**

Each note uses this frontmatter (the body is copied verbatim from spec Appendix A, keeping the supplied `[cite: …]` markers — the engine strips them at run time):

```yaml
---
type: agent-workflow-node
label: "Jürgen Habermas"
pipeline: "deliberation"
model: "deepseek-chat"
stage: "speaker"
temperature: 0.7
---
```

Use the matching label/model for Wittgenstein and Newton. Do not add `agent_id`; the stem is the id. Do not modify `template.canvas`, `deliberation_scheme1.md` or `persona_definitions.md`.

- [ ] **Step 2: Verify through production code**

Run:

```bash
venv/bin/python -c "
import sys; sys.path.insert(0, '.')
import app
from pathlib import Path
from talos_src.core.vault.agents import load_agent
v = Path('data/users/Panos/projects/assembly_deliberation/Verse/02.research_vault')
for aid in ('Habermas', 'Wittgenstein', 'Newton'):
    a = load_agent(v, aid)
    assert a and a.label and a.system_prompt and a.model == 'deepseek-chat'
    print(aid, '->', a.label)
"
```

Expected: three labeled agents, each with a non-empty prompt.

- [ ] **Step 3: Verify the scheme still resolves**

Run:

```bash
venv/bin/python -c "
import sys; sys.path.insert(0, '.')
import app
from pathlib import Path
from talos_src.core.deliberation.scheme import parse_deliberation_scheme
p = Path('data/users/Panos/projects/assembly_deliberation/Verse/02.research_vault/04_Workflows/parliamentary_deliberation/deliberation_scheme1.md')
s = parse_deliberation_scheme(p)
print(len(s.turns), [t.speaker for t in s.turns])
"
```

Expected: `8 ['Habermas', 'Wittgenstein', 'Newton', 'Habermas', 'Wittgenstein', 'Newton', 'Wittgenstein', 'Habermas']`.

- [ ] **Step 4: Verify no commit**

Leave the vault notes in the working tree; do not commit.

---

### Task 17: Persona note metadata read and write

**Files:**
- Modify: `src/core/vault/prompt_writer.py`
- Modify: `src/routers/discourse.py`
- Test: `tests/test_agent_note_api.py`

**Interfaces:**
- Produces:
  - `AgentNote` frozen dataclass with `agent_id: str`, `label: str`, `model: str`, `temperature: Optional[float]`, `stage: Optional[str]`, `pipeline: str`, `system_prompt: str`, `note_path: str`.
  - `load_agent_note(vault_path: Path, agent_id: str) -> AgentNote`
  - `save_agent_note(vault_path: Path, agent_id: str, *, system_prompt: str, model: Optional[str] = None, temperature: Optional[float] = None, stage: Optional[str] = None) -> AgentNote`
  - `GET /api/discourse/agent-note`, `POST /api/discourse/agent-note`.
- `save_agent_prompt(vault_path, agent_id, prompt)` stays and delegates to `save_agent_note(..., system_prompt=prompt)`, so `/api/discourse/agent-prompt` keeps its prompt-only behavior.

In `save_agent_note`, `None` means "leave unchanged" for all three metadata arguments; `stage=""` (after trimming) removes the frontmatter key. The router rejects an explicit JSON `null` for any of the three before calling the writer, because the spec makes a present field a string/number.

- [ ] **Step 1: Write the failing API tests**

Reuse the real temp-vault fixture shape from `tests/test_agent_prompt_save.py` (`monkeypatch.setattr(dh_config, "project_root", tmp_path)`; vault at `data/users/alice/projects/thesis/Verse/02.research_vault`). Write notes with `frontmatter.dumps`-compatible text and call `TestClient(app)`.

```python
GET_URL = "/api/discourse/agent-note"
POST_URL = "/api/discourse/agent-note"


def test_get_reads_label_metadata_and_body(project_vault):
    note = project_vault / "04_Workflows" / "parliamentary_deliberation" / "habermas.md"
    _write(note, _note(agent_id="Habermas", label="Jürgen Habermas",
                       stage="speaker", temperature=0.7))
    payload = CLIENT.get(GET_URL, params={
        "user_id": "alice", "project_id": "thesis",
        "agent_id": "Habermas",
    }).json()
    assert payload == {
        "ok": True, "agent_id": "Habermas", "label": "Jürgen Habermas",
        "model": "deepseek-chat", "temperature": 0.7, "stage": "speaker",
        "pipeline": "parliamentary_deliberation",
        "system_prompt": "You are Jürgen Habermas.",
        "note_path": "04_Workflows/parliamentary_deliberation/habermas.md",
    }


def test_get_falls_back_to_title_then_stem_and_coerces_quoted_temperature(
        project_vault):
    _write(project_vault / "title_only.md", _note(agent_id="TitleOnly",
                                                  title="Title Only",
                                                  temperature='"0.7"'))
    # A note named stem_only.md with no agent_id, label or title.
    _write(project_vault / "stem_only.md", _note(agent_id="", omit_title=True))
    title = CLIENT.get(GET_URL, params={
        "user_id": "alice", "project_id": "thesis", "agent_id": "TitleOnly",
    }).json()
    stem = CLIENT.get(GET_URL, params={
        "user_id": "alice", "project_id": "thesis", "agent_id": "stem_only",
    }).json()
    assert title["label"] == "Title Only" and title["temperature"] == 0.7
    assert stem["label"] == "stem_only"


def test_post_updates_body_and_only_the_three_metadata_keys(project_vault):
    note = project_vault / "04_Workflows" / "parliamentary_deliberation" / "habermas.md"
    _write(note, _note(agent_id="Habermas", extra_key="keep-me"))
    note.chmod(0o640)
    payload = CLIENT.post(POST_URL, json={
        "user_id": "alice", "project_id": "thesis", "agent_id": "Habermas",
        "system_prompt": "You are Habermas, updated.",
        "model": "deepseek-reasoner", "temperature": 0.2,
        "stage": "opening",
    }).json()
    assert payload["ok"] is True
    assert payload["applies_to"] == "next-run"
    assert payload["bytes"] == len("You are Habermas, updated.".encode("utf-8"))
    saved = frontmatter.load(note)
    assert saved.content == "You are Habermas, updated."
    assert saved.metadata["model"] == "deepseek-reasoner"
    assert saved.metadata["temperature"] == 0.2
    assert saved.metadata["stage"] == "opening"
    assert saved.metadata["extra_key"] == "keep-me"
    assert saved.metadata["outputs"] == ["[[synthesizer_agent_03]]"]
    if stat.S_IMODE(note.stat().st_mode) == 0o640:  # filesystem may not support it
        assert stat.S_IMODE(note.stat().st_mode) == 0o640
    assert [p.name for p in note.parent.iterdir()] == [note.name]
    readback = CLIENT.get(GET_URL, params={
        "user_id": "alice", "project_id": "thesis", "agent_id": "Habermas",
    }).json()
    assert readback["model"] == "deepseek-reasoner"
    assert readback["temperature"] == 0.2
    assert readback["stage"] == "opening"


def test_absent_metadata_is_unchanged_and_empty_stage_removes_the_key(
        project_vault):
    note = project_vault / "habermas.md"
    _write(note, _note(agent_id="Habermas", stage="speaker"))
    CLIENT.post(POST_URL, json={
        "user_id": "alice", "project_id": "thesis", "agent_id": "Habermas",
        "system_prompt": "Body only.",
    })
    unchanged = frontmatter.load(note).metadata
    assert (unchanged["model"], unchanged["temperature"], unchanged["stage"]) \
        == ("deepseek-chat", 0.7, "speaker")
    CLIENT.post(POST_URL, json={
        "user_id": "alice", "project_id": "thesis", "agent_id": "Habermas",
        "system_prompt": "Body only.", "stage": "",
    })
    saved = frontmatter.load(note).metadata
    assert "stage" not in saved
    assert (saved["model"], saved["temperature"]) == ("deepseek-chat", 0.7)


def test_agent_prompt_endpoint_still_saves_only_the_body(project_vault):
    note = project_vault / "habermas.md"
    _write(note, _note(agent_id="Habermas"))
    before = frontmatter.load(note).metadata
    payload = CLIENT.post("/api/discourse/agent-prompt", json={
        "user_id": "alice", "project_id": "thesis", "agent_id": "Habermas",
        "prompt": "Prompt-only save.",
    }).json()
    assert payload["ok"] is True
    saved = frontmatter.load(note)
    assert saved.content == "Prompt-only save."
    assert saved.metadata == before
```

Also assert each negative case returns `{"ok": false, ...}` and leaves both note bytes unchanged:

- POST an unknown field (`"temp": 1`) and an explicit `null` for `model`, `temperature` or `stage`;
- empty/whitespace system prompt, a non-string prompt and 200,001 bytes;
- `model` empty, non-string, 201 characters;
- `temperature` `-0.1`, `2.1`, `"0.7"` and `true`;
- `stage` non-string or 101 characters;
- duplicate notes declaring the same id, a non-`agent-workflow-node` note, a symlinked matching note, an unknown agent and a missing vault;
- missing `user_id`/`project_id`/`agent_id`, and the matching GET failures.

- [ ] **Step 2: Run tests to verify they fail**

Run: `venv/bin/pytest tests/test_agent_note_api.py -v`
Expected: FAIL with 404 (no route).

- [ ] **Step 3: Implement the note reader and writer**

In `prompt_writer.py`, add the frozen `AgentNote` dataclass and `load_agent_note`:
- `_find_note(vault, agent_id)` supplies the unique regular note; keep its symlink and ambiguity refusals.
- Load with `frontmatter.load`; wrap read failures in `AgentPromptError`.
- `label = str(metadata.get("label") or metadata.get("title") or note_path.stem)`; `model = str(metadata.get("model") or "")`; `pipeline = str(metadata.get("pipeline") or "default")`.
- `temperature` is `None` when absent or not coercible by `float`; otherwise the float. `stage` is `str(value).strip() or None`.
- `system_prompt = post.content`; `note_path` is vault-relative POSIX.

`save_agent_note` validates each provided field before writing: `model` is a non-empty string after `strip()` and at most 200 characters; `temperature` is an `int`/`float` that is not `bool`, from 0 to 2 inclusive; `stage` is a string of at most 100 characters after `strip()`; the body goes through `_normalise_prompt` (`MAX_PROMPT_BYTES`). It then `_find_note`s, loads the post, sets `post.metadata["model"]`/`["temperature"]`, sets or pops `stage`, sets `post.content`, and writes atomically. `save_agent_prompt` becomes a two-line wrapper returning `SavedPrompt` from the result.

Extract the existing temporary-file/`fsync`/`chmod`/`os.replace` block from `_replace_body` into `_write_post(note_path: Path, post: frontmatter.Post) -> None`; `_replace_body` and `save_agent_note` both call it. Keep the no-leftover-temp guarantee.

In `discourse.py`, add both routes next to `api_agent_prompt`:
- GET takes `user_id`, `project_id`, `agent_id` query strings (default `""`), resolves `<project>/Verse/02.research_vault`, refuses a missing vault, and returns `{"ok": True, **asdict(note)}` or `{"ok": False, "error": ...}`. Log at info with user/project/agent; never log the body.
- POST takes a JSON body, refuses unknown keys against `{"user_id", "project_id", "agent_id", "system_prompt", "model", "temperature", "stage"}`, validates identity, rejects a present `null` for the three metadata fields, and calls `save_agent_note` with only the fields present. Return `agent_id`, `label`, `model`, `temperature`, `stage`, `pipeline`, `system_prompt`, `note_path`, `bytes` (the saved body's UTF-8 length) and `"applies_to": "next-run"`. `AgentPromptError` and `OSError` become `{"ok": False, "error": ...}`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `venv/bin/pytest tests/test_agent_note_api.py tests/test_agent_prompt_save.py -v`
Expected: PASS; the existing prompt-only suite proves delegation did not change behavior.

- [ ] **Step 5: Verify no commit**

Leave the tree uncommitted.

---

### Task 18: Preview and personal-log workspace endpoints

**Files:**
- Modify: `src/routers/deliberation.py`
- Test: `tests/test_deliberation_workspace_api.py`

**Interfaces:**
- Consumes: `preview_deliberation`, `DeliberationOptions`, `DeliberationError`, `parse_personal_log`, `PersonalLogParseError`.
- Produces:
  - `POST /api/discourse/deliberation/preview`
  - `GET /api/discourse/deliberation/personal-log`
  - Internal `_parse_run_fields(payload: Any, *, require_topic: bool) -> Tuple[Optional[Dict[str, Any]], Optional[str]]`
  - Internal `_contained_path(base: Path, relative: str) -> Path`
  - Internal `_resolve_run_folder(vault_root: Path, run_dir: str) -> Path`

- [ ] **Step 1: Write the failing workspace API tests**

Seed a real temp vault (same project-root monkeypatch as Task 17) with three persona notes and a three-turn scheme table:

```python
SCHEME = """
| Turn | Persona | Dialectical Move | Target Concept | Primary Ontology Link |
|---|---|---|---|---|
| 1 | Habermas | Initial Stance | Legitimacy | ibis:Position |
| 2 | Wittgenstein | Rebuttal | Rule Following | ibis:rebuts |
| 3 | Newton | Synthesis | Force | aif:supports |
"""
PREVIEW_URL = "/api/discourse/deliberation/preview"
LOG_URL = "/api/discourse/deliberation/personal-log"


def test_preview_lists_tab_ready_agents_without_a_topic_or_key(project_vault):
    _seed_three_agents(project_vault)
    payload = CLIENT.post(PREVIEW_URL, json={
        "user_id": "alice", "project_id": "thesis", "topic": "",
        "scheme": "04_Workflows/parliamentary_deliberation/scheme.md",
        "max_chars": 100, "observer_roster": "scheme",
        "on_disconnect": "stop", "token_accounting": "strict",
    }).json()
    assert payload["ok"] is True
    assert [a["agent_id"] for a in payload["agents"]] == [
        "Habermas", "Wittgenstein", "Newton"]
    assert payload["agents"][0] == {
        "agent_id": "Habermas", "label": "Jürgen Habermas",
        "role": "speaker", "model": "deepseek-chat", "temperature": 0.7,
        "stage": "speaker",
        "note_path": "04_Workflows/parliamentary_deliberation/Habermas.md",
        "log_path": None,
    }
    assert payload["provider_calls"] == 3 * 3
    assert payload["warnings"] == []
    assert not (project_vault / "04_Workflows" / "parliamentary_deliberation"
                / "runs").exists()


def test_preview_refuses_unknown_fields_and_bad_options(project_vault):
    _seed_three_agents(project_vault)
    for body in (
        {"user_id": "alice", "project_id": "thesis", "topic": "",
         "scheme": "04_Workflows/parliamentary_deliberation/scheme.md",
         "observer_rosters": "scheme"},
        {"user_id": "alice", "project_id": "thesis", "topic": "",
         "scheme": "04_Workflows/parliamentary_deliberation/scheme.md",
         "observer_roster": "everyone"},
        {"user_id": "alice", "project_id": "thesis", "topic": "",
         "scheme": "../outside.md"},
    ):
        payload = CLIENT.post(PREVIEW_URL, json=body).json()
        assert payload["ok"] is False and payload["error"]
    assert not (project_vault / "04_Workflows" / "parliamentary_deliberation"
                / "runs").exists()
```

For the log, build a real run folder and use the production renderer, not a hand-shaped response:

```python
def test_personal_log_returns_entries_rdf_and_manifest_identity(project_vault):
    run_dir = _write_run(project_vault, status="completed")
    response = CLIENT.get(LOG_URL, params={
        "user_id": "alice", "project_id": "thesis",
        "run_dir": run_dir.relative_to(project_vault).as_posix(),
        "agent_id": "Habermas",
    })
    payload = response.json()
    assert response.headers["cache-control"] == "no-store"
    assert payload["ok"] is True
    assert (payload["run_id"], payload["agent_id"], payload["label"],
            payload["role"]) == ("20261028-153000-a1b2c3", "Habermas",
                                 "Jürgen Habermas", "speaker")
    assert payload["turns_observed"] == 1
    assert payload["pending"] is False
    assert payload["entries"] == [{
        "turn": 1, "speaker_label": "Ludwig Wittgenstein",
        "public_claim": "Rules are prior to meaning.",
        "relation": "ibis:rebuts", "targets": ["turn_001"],
        "stance": "conflict", "note": "He ignores the lifeworld.",
        "fallback": False,
    }]
    assert payload["rdf"].startswith("@prefix")
    assert str(project_vault) not in response.text
```

`_write_run` creates `.../runs/20261028-153000-a1b2c3/run.json` with a `roster.agents` row and writes the log through `render_personal_log(run_id=..., topic=..., profile=AgentProfile(...), entries=[PersonalEntry(...)], updated="2026-10-28T15:31:04Z")`.

Assert also:

- a `running` manifest with an empty log returns `ok:true`, `pending:true`, `entries:[]`, `rdf:""`, and no `updated`;
- a `completed` manifest with a missing log returns `ok:false`;
- unknown run folder, unknown agent id, an agent absent from `roster.agents`, and a blank `run_dir` are `ok:false`;
- `run_dir` as an absolute path, containing `..`, a backslash, or a symlink to a directory outside the vault is `ok:false`;
- a manifest `log_path` that is absolute, contains `..`, or is a symlink to a file outside the run folder is `ok:false`;
- a log missing `**My stance:**` returns `ok:false` naming the parse failure;
- the pending response and every error also carry `Cache-Control: no-store`;
- an invalid preview never constructs a provider client and leaves no run directory.

- [ ] **Step 2: Run tests to verify they fail**

Run: `venv/bin/pytest tests/test_deliberation_workspace_api.py -v`
Expected: FAIL with 404/405 on both routes.

- [ ] **Step 3: Implement preview and personal-log reads**

Extract the existing run endpoint's field validation into `_parse_run_fields(payload, *, require_topic)`. It requires an object, refuses unknown fields against §8.4's exact set, requires non-empty `user_id`/`project_id`, accepts `topic=""` when `require_topic=False`, validates `scheme` as a string, `max_chars` as an `int` (not `bool`) in 20–2000, and each option against its literal values; it returns the normalized dict or `(None, error)`. The run endpoint calls it with `require_topic=True`; preview calls it with `False`.

`api_deliberation_preview` calls `preview_deliberation(..., options=DeliberationOptions(...))`, catches `DeliberationError`, and returns `{"ok": True, **preview}` or `{"ok": False, "error": ...}` with HTTP 200. It never imports or constructs a provider client.

`_contained_path(base, relative)` refuses an empty value, a `Path.is_absolute()` value, any `..` part, any backslash, a symlink at any component from `base` downward, and a resolved path outside `base.resolve()`. It returns the resolved path without requiring the final file to exist. `_resolve_run_folder(vault_root, run_dir)` applies it and requires a directory.

`api_personal_log`:
1. Set `Cache-Control: no-store` before any branch.
2. Require `user_id`, `project_id`, `run_dir`, `agent_id`; resolve the vault and `_resolve_run_folder`.
3. Read `_contained_path(run_dir, "run.json")`; a missing or unparsable manifest is `ok:false`.
4. Find the requested `agent_id` in `manifest["roster"]["agents"]`; absent is a refusal. Take `label`, `role` and `log_path` from that row; never derive the path from `agent_id`.
5. Resolve `_contained_path(run_dir, log_path)`. If it is missing: `status == "running"` returns the pending response, otherwise `ok:false`.
6. `parse_personal_log(log_path.read_text(encoding="utf-8"))`; a `PersonalLogParseError` is `ok:false`.
7. If the run is `running` and `view.entries` is empty, return pending. Otherwise return `run_id`, `agent_id`, `label`, `role`, `log_path` (run-relative, as the manifest wrote it), `turns_observed`, `updated`, `pending:false`, `[asdict(entry) for entry in view.entries]` and `view.rdf`.

Error text names the vault-relative input or the field, never an absolute path.

- [ ] **Step 4: Run tests to verify they pass**

Run: `venv/bin/pytest tests/test_deliberation_workspace_api.py -v`
Expected: PASS.

- [ ] **Step 5: Verify no commit**

Leave the tree uncommitted.

---

### Task 19: Frontend deliberation API types and stream client

**Files:**
- Modify: `frontend/src/api.ts`
- Verification: TypeScript compile

**Interfaces:**
- Produces every type in spec §12.4 — `ObserverRoster`, `OnDisconnect`, `TokenAccounting`, `DeliberationRequest`, `DeliberationStart`, `DeliberationTurnStart`, `DeliberationTurn`, `DeliberationObservations`, `DeliberationFinal`, `DeliberationHandlers`, `DeliberationRole`, `DeliberationRosterAgent`, `DeliberationPreview`, `AgentNoteResponse`, `AgentNoteSaveRequest`, `PersonalLogEntry`, `PersonalLogResponse` — plus `DeliberationTurnRecord`.
- Produces `api.startDeliberation`, `api.cancelDeliberation`, `api.previewDeliberation`, `api.getAgentNote`, `api.saveAgentNote`, `api.getPersonalLog`.

- [ ] **Step 1: Add the typed event/request/workspace interfaces**

Event payloads mirror the JSON in spec §11.1 exactly:

```ts
export interface DeliberationTurnRecord {
  turn: DeliberationTurn;
  timing?: Partial<DeliberationTurnTiming>;
}
```

`DeliberationStart.roster` is `{ participants: string[]; observers: string[]; skipped: Array<{ agent_id: string; reason: string }>; agents: DeliberationRosterAgent[] }`. `DeliberationTurn` carries the `turn` object's fields (`index`, `id`, `speaker`, `agent_id`, `label`, `move`, `target_concept`, `ontology_hint`, `reply`, `responds_to`, `relation`, `char_count`, `max_chars`, `truncated`). `DeliberationObservations.observers` entries carry `agent_id`, `label`, `stance`, `fallback`, `ms`, `total_tokens`. `DeliberationFinal.timing` and every handler's timing argument use `Partial<DeliberationTurnTiming>` / optional fields, so a server without timing still parses; the workspace renders absent timing as "timing not reported", never zero.

Add the §12.4 workspace types verbatim. `DeliberationPreview.agents` and `DeliberationStart.roster.agents` use the same `DeliberationRosterAgent` row, so no component re-derives a log path.

- [ ] **Step 2: Add the streaming reader and workspace clients**

Implement `streamDeliberation` with the same incremental UTF-8/newline loop as `streamCanvasChat`; parse each non-empty line, dispatch `start`/`turn_start`/`turn`/`observations`/`final`, retain the final envelope and throw `"the deliberation stream ended without a final envelope"` when it is missing. Add:

```ts
startDeliberation: (
  userId: string,
  projectId: string,
  request: DeliberationRequest,
  handlers: DeliberationHandlers,
  signal?: AbortSignal
) => Promise<DeliberationFinal>;
cancelDeliberation: (runId: string) =>
  Promise<{ ok: boolean; run_id: string; status: string }>;
previewDeliberation: (
  userId: string,
  projectId: string,
  request: DeliberationRequest
) => Promise<DeliberationPreview>;
getAgentNote: (
  userId: string,
  projectId: string,
  agentId: string
) => Promise<AgentNoteResponse>;
saveAgentNote: (
  userId: string,
  projectId: string,
  request: AgentNoteSaveRequest
) => Promise<AgentNoteResponse>;
getPersonalLog: (
  userId: string,
  projectId: string,
  runDir: string,
  agentId: string
) => Promise<PersonalLogResponse>;
```

`startDeliberation` posts `{ user_id, project_id, ...request }` to `/api/discourse/deliberation/run` and must not use the non-streaming `post()` helper. `cancelDeliberation` posts to `/api/discourse/deliberation/${encodeURIComponent(runId)}/cancel`. `previewDeliberation` and `saveAgentNote` use `post()` with `/api/discourse/deliberation/preview` and `/api/discourse/agent-note`. `getAgentNote` and `getPersonalLog` use `fetch` with `URLSearchParams` (the same pattern as `workflowGraph`) and throw on a non-2xx response; their `ok:false` bodies are data, not exceptions.

- [ ] **Step 3: Verify the TypeScript build**

Run: `cd frontend && PATH="$HOME/.nvm/versions/node/v22.23.2/bin:$PATH" npm run lint`
Expected: PASS. No new dependency.

- [ ] **Step 4: Verify no commit**

Leave the tree uncommitted.

---

### Task 20: Canvas workspace, resizable agent cards and native stance graph

**Files:**
- Create: `frontend/src/components/DeliberationBoard.tsx`
- Create: `frontend/src/components/DeliberationSpace.tsx`
- Create: `frontend/src/components/AgentChatPanel.tsx`
- Create: `frontend/src/components/AgentPromptEditor.tsx`
- Create: `frontend/src/components/AgentHistoryPanel.tsx`
- Create: `frontend/src/components/DeliberationMonitor.tsx`
- Verification: TypeScript compile; behavior proven in Task 22

**Interfaces:**
- Consumes: the Task 19 types and clients; `api.canvasAgentChat(userId, projectId, agentId, userMessage, history, handlers?, signal?)`, `api.cancelCanvasChat(runId)`, `CanvasChatMessage`.
- Produces:

```ts
export interface SpaceGeometry {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface DeliberationBoardProps {
  spaces: Array<{ id: string; geometry: SpaceGeometry; node: ReactNode }>;
  selectedIds: string[];
  /** Marquee selection is armed; empty-space dragging then selects instead
   *  of panning. Owned by the monitor so it survives roster refreshes. */
  selectionMode: boolean;
  onSelectionModeChange: (on: boolean) => void;
  onSelect: (id: string, additive: boolean) => void;
  onClearSelection: () => void;
  onGeometryChange: (id: string, geometry: SpaceGeometry) => void;
}

export interface DeliberationSpaceProps {
  /** Agent slug: the agent id lowercased, every non-[a-z0-9] run replaced by '-'. */
  id: string;
  label: string;
  role: DeliberationRole;
  selected: boolean;
  tab: 'chat' | 'prompt' | 'history';
  onTab: (tab: 'chat' | 'prompt' | 'history') => void;
  /** The three panels, always mounted; inactive ones are hidden. */
  children: ReactNode;
}

export interface AgentChatPanelProps {
  user: string;
  project: string;
  agent: DeliberationRosterAgent;
  slug: string;
  messages: CanvasChatMessage[];
  onMessages: (updater: (previous: CanvasChatMessage[]) => CanvasChatMessage[]) => void;
  onLog?: (message: string, level?: 'info' | 'warn') => void;
}

export interface AgentPromptEditorProps {
  user: string;
  project: string;
  agent: DeliberationRosterAgent;
  slug: string;
  onLog?: (message: string, level?: 'info' | 'warn') => void;
}

export interface AgentHistoryPanelProps {
  user: string;
  project: string;
  runDir: string;
  agent: DeliberationRosterAgent;
  slug: string;
  version: number;
  turns: DeliberationTurnRecord[];
  maxChars: number;
  canvasPath: string;
  onViewCanvas: (canvasPath: string) => void;
}
```

- [ ] **Step 1: Build `DeliberationBoard` with Obsidian-canvas mechanics**

The board is the only new mechanic, and it copies the interaction language of
an Obsidian canvas rather than inventing one. Root `#deliberation-board` is
`position: relative; overflow: hidden; min-height: 520px; touch-action: none`.

- View state is `{ panX, panY, scale }`, scale clamped to `0.25–2.0`. Wheel
  zooms around the pointer; a content layer is transformed with
  `translate(panX, panY) scale(scale)` so authored coordinates stay intact.
- Each space is a wrapper `#deliberation-space-<id>` positioned from its
  `SpaceGeometry`; it carries `data-space-id`, `aria-selected`, and
  `data-x`/`data-y`/`data-width`/`data-height` for the browser test.
- With `selectionMode` on, a pointer drag on empty space draws
  `#deliberation-marquee` and selects every intersecting wrapper through
  `onSelect(id, true)` (the shift/ctrl key makes it additive); with it off,
  the same drag pans. A click on empty space calls `onClearSelection()` unless
  the press was additive.
- Dragging a space starts on its `[data-space-drag]` header (buttons stop
  propagation) and calls `onGeometryChange` on pointerup with the moved
  `x`/`y`.
- Eight handles per selected wrapper, `data-resize="n|s|e|w|ne|nw|se|sw"`,
  resize from the pressed edge/corner with a `300×240` minimum; commit through
  `onGeometryChange` on pointerup. Resizing never remounts the node.
- The toolbar above the surface holds `#deliberation-selection-toggle`
  (`aria-pressed`, on by default) and `#deliberation-fit` (re-fits every space
  into the viewport) plus `#deliberation-selected-count` ("n selected").
- Cards are brought to the front by z-index in the order they were last
  selected or dragged; untouched cards keep roster order.
- No new dependency. Do not use `CanvasSpatialView` or `vis.ts`; the board is
  independent of the Obsidian canvas file format.

- [ ] **Step 2: Build `DeliberationSpace`**

Root `#deliberation-agent-card-<id>` with `aria-selected`. Its header carries
`data-space-drag`, the label, an "observer" badge for role `observer`, and
three tab buttons `#deliberation-agent-card-<id>-tab-chat`,
`-tab-prompt`, `-tab-history`. The three panels are always rendered inside
`#deliberation-workspace-panels-<id>`; inactive panels get the `hidden`
attribute, so a transcript, a running chat reply and a fetched history all
keep their state when the tab or the selected space changes. Panels scroll
inside the space; the card fills the board wrapper.

- [ ] **Step 3: Build `AgentChatPanel`**

- Renders the transcript `#deliberation-chat-log-<slug>` (role, content, and
  the `error` text on a failed assistant turn), the composer
  `#deliberation-chat-input-<slug>`, Send `#deliberation-chat-send-<slug>`,
  Stop `#deliberation-chat-stop-<slug>` while streaming, and
  `#deliberation-chat-status-<slug>`.
- Send passes the messages received so far as `history`, appends the user
  turn through `onMessages`, creates an assistant turn and appends `onDelta`
  text to it as it streams. On `onFinal`, replace the assistant content with
  `reply` (or keep the partial text and set `error`). Never throw past the
  component.
- `onStart` stores the chat `run_id`; Stop calls `api.cancelCanvasChat(runId)`.
  Abort the fetch on unmount. Enter sends, Shift+Enter inserts a newline.
- Chat messages are not part of the deliberation run: they never enter its
  canvas, transcript, Turtle, timing or NDJSON events.

- [ ] **Step 4: Build `AgentPromptEditor`**

- Fetch `api.getAgentNote(user, project, agent.agent_id)` on those three
  values; ignore stale replies with a request-id ref; clear fields on a new
  load.
- Render `#deliberation-prompt-model-<slug>` (text),
  `#deliberation-prompt-temperature-<slug>` (number, step 0.1, min 0, max 2),
  `#deliberation-prompt-stage-<slug>` (text),
  `#deliberation-prompt-body-<slug>` (textarea), the read-only note path
  `#deliberation-prompt-note-path-<slug>`, Save
  `#deliberation-prompt-save-<slug>` and
  `#deliberation-prompt-status-<slug>`.
- Save posts `{ agent_id, system_prompt, model, temperature: Number(temperature), stage }`.
  On `ok:true` write the saved fields back and show exactly
  "Saved. Applies to the next run."; on `ok:false` show the error and keep
  the typed values. A load failure shows "The persona note could not be read."
  plus the server error. Save is disabled only while a save is in flight or
  the load failed. The editor stays usable during a run; a saved edit applies
  to the next run.

- [ ] **Step 5: Build `AgentHistoryPanel`**

- Public turns: filter `turns` by `turn.agent_id === agent.agent_id`. Each card
  keeps the global ids `#deliberation-turn-${String(turn.index).padStart(3, '0')}`
  and `...-timing` (a turn has exactly one speaker), shows the reply, move,
  relation, target ids, `Characters: ${turn.char_count} / ${turn.max_chars || maxChars}`,
  a Truncated badge and a footer such as `Active 1.2s · Observers 0.9s · Total 2.1s`;
  absent timing renders "timing not reported", never 0. An observer-only agent
  renders "Observer only — this agent never speaks in this scheme" and no
  cards. `#deliberation-view-canvas` is disabled while `canvasPath` is empty
  and otherwise calls `onViewCanvas(canvasPath)`.
- Private entries: fetch `api.getPersonalLog(user, project, runDir, agent.agent_id)`
  on `[user, project, runDir, agent.agent_id, version]` with a request-id
  guard. An empty `runDir` renders "Start a deliberation to record private
  observations." and does not fetch. `pending`/empty renders "No observations
  yet."; a failed read renders the error inline and leaves the panel intact.
- Entries live in `#deliberation-private-entries-<slug>`; each row carries
  `data-entry-id` and shows turn number, `speaker_label`, `public_claim`,
  `relation`, `targets`, stance, a fallback badge when `fallback`, and `note`.
  This panel is the only surface that renders private text.
- The stance graph is a native inline `<svg id="deliberation-private-graph-<slug>">`
  with `viewBox="0 0 360 280"`: the agent node in the centre at `(180, 140)`,
  one `<g data-entry-id>` node per visible entry on a circle of radius 105
  (`-90°` for a single entry, otherwise `-90° + i·360°/n`), an edge `<line
  data-stance>` from the centre to each node, and a stance-coloured circle
  (`r=12`) with a 14-character truncated label. Clicking a node highlights and
  scrolls its entry row into view. Stance colours: support `#10B981`, conflict
  `#EF4444`, reframe `#8B5CF6`, neutral `#64748B`, self `#A855F7`.
  The deliberation workspace never imports `generatePyvisHtml`, never renders
  an iframe, and does not use the Talos RDF/Vis.js viewer.
- Five filters `#deliberation-private-filter-support-<slug>`, `-conflict-`,
  `-reframe-`, `-neutral-` and `-self-<slug>`, all checked by default; unchecking
  removes that stance from both the list and the SVG; a filtered-empty list
  says "No entries match these filters."

- [ ] **Step 6: Build the monitor's setup form, preview, spaces and layout**

- Form ids and defaults exactly as spec §12.2; Start is disabled until the
  trimmed topic is non-empty; the three option selects are disabled while a
  run is active; send explicit values.
- `#deliberation-preview` calls `api.previewDeliberation` with the current
  form values (empty topic allowed). Also preview on mount and, after a 300 ms
  debounce, when `scheme` or `observerRoster` changes. A request-id ref drops
  stale replies. On `ok:true` set the roster and keep the selected agent if it
  still exists, otherwise select the first participant; on `ok:false` show the
  error in `#deliberation-preview-status` and keep Start available.
- The board (`#deliberation-workspace` wraps the toolbar and
  `#deliberation-board`) appears whenever a preview or run roster exists. It
  has one space per `roster.agents` row, ordered as returned, with
  `id = agent_id.toLowerCase().replace(/[^a-z0-9]+/g, '-')`.
- Layout state is `Record<slug, SpaceGeometry>`; initial tiling is width 380,
  height 520, gap 24, three per row (`x = 24 + col·404`, `y = 24 + row·544`).
  Load it once from `localStorage['talos.deliberation.spaces.<user>.<project>']`
  inside try/catch, ignore invalid entries, and save on every change. Geometry
  survives tab switches, selection changes, roster refreshes and stream events.
- Selection: `selectionMode` starts true; click selects one space, Shift/Ctrl
  adds or removes, marquee selects intersecting spaces, `#deliberation-selected-count`
  reflects the list, and the last selected slug is the active context. The
  tab for each slug defaults to `chat` and is remembered per slug.
- `#deliberation-agent-card-<slug>` contains `AgentChatPanel`,
  `AgentPromptEditor` and `AgentHistoryPanel` for that agent, all mounted.
  Selecting a space or changing a tab must not abort the stream, clear received
  turns, unmount a chat panel or lose a transcript.
- Chat messages are `Record<slug, CanvasChatMessage[]>` in the monitor and are
  passed through `onMessages`; they survive every selection/tab change.
- Render the global `#deliberation-observations-${paddedTurn}` line after each
  `observations` event exactly as before, plus `#deliberation-status`,
  `#deliberation-progress`, `#deliberation-elapsed`, `#deliberation-error`,
  `#deliberation-final`, and the Timing `<details>` with the stable child ids
  from spec §12.2 from the first turn.
- A Clear action appears only after a terminal state. It clears run id, run
  dir, canvas path, turns, observations, final/timing, elapsed and selection,
  restores the preview roster with the first participant selected, and leaves
  the form values, space geometry, tabs and chat transcripts intact.

- [ ] **Step 7: Implement the stream lifecycle and live timing**

`start` creates an `AbortController`, resets per-run state, starts a
`performance.now()` plus one-second elapsed interval, and calls
`api.startDeliberation`. Keep `onRunStarted` and `onTurnCommitted` in refs so
the stream closure never calls a stale handler. Handlers:

- `onStart`: store run id, canvas path, run folder, options, warnings and max
  chars; replace the preview roster with the authoritative `roster.agents`;
  select the first participant; call `onRunStarted(canvasPath, runId)` exactly
  once; set status running.
- `onTurnStart`: set the active speaker and progress text `Turn N of M`.
- `onTurn`: append `{ turn, timing }`, bump the private-log version, call
  `onTurnCommitted()`.
- `onObservations`: store the observation entry by turn, bump the
  private-log version.
- `onFinal`: settle the terminal state from `ok`/`status`; when `timing` is
  present, replace elapsed with `timing.duration_ms` and the timing section
  with the full final timing; bump the private-log version once; clear the
  interval.

Until `final.timing` arrives, derive the live aggregate from the events
already received: sum `active_attempt_count + observer_call_count` for provider
calls, sum each turn's `turn_total_ms` and the observations'
`observer_wall_ms`/`observer_compute_ms`, count an active call as having
reported usage when its turn-level `total_tokens` is non-null, and count an
observer entry as having reported usage when its `total_tokens` is non-null.
Then `missing = provider_calls - reported`. On `final`, replace the live
aggregate with `final.timing`, which is authoritative. Never count an observer
retry twice: `observer_call_count` includes every attempt, while each observer
entry counts at most one reported call.

Stop awaits `api.cancelDeliberation(runId)`, then aborts, clears the interval
and settles on "Stopped" without waiting for a final envelope. An unexpected
stream end without an explicit Stop or `final` settles on "Disconnected",
keeps existing turn cards and does not claim the server stopped. On unmount
while running, follow `onDisconnect`: `"stop"` calls cancel and aborts;
`"continue"` aborts without cancel. Guard every state update with a mounted
ref.

Render timing as:

- complete: `Tokens: 1,800 total (24 calls reported)`;
- partial: `Tokens: partial — 1,200 across 23 of 24 calls (1 missing)`;
- strict with any missing call: `Tokens: not reported (strict; 1 call omitted usage)` — never show the reported-only sum as a strict total;
- absent/not reported: `Tokens: not reported`.

- [ ] **Step 8: Verify the TypeScript build**

Run: `cd frontend && PATH="$HOME/.nvm/versions/node/v22.23.2/bin:$PATH" npm run lint`
Expected: PASS.

- [ ] **Step 9: Verify no commit**

Leave the tree uncommitted.

---

### Task 21: Workflow Studio integration and serialized canvas refresh

**Files:**
- Modify: `frontend/src/components/WorkflowStudio.tsx`
- Verification: TypeScript compile; behavior proven in Task 22

**Interfaces:**
- Consumes: `DeliberationMonitor`, `api.obsidianCanvas`.
- Produces: `#workflow-deliberation-toggle`, the full-width panel, and an explicit `onViewCanvas` drill-down with a serialized, view-guarded refresh.

- [ ] **Step 1: Add the toggle and panel**

Add `const [deliberationOpen, setDeliberationOpen] = useState(false);` and a header button `#workflow-deliberation-toggle` with `aria-expanded`, using the existing `MessageSquare` icon and "Deliberation" label. Render the panel immediately after the header block, outside `showStudio`, so it is available even while the vault view is loading:

```tsx
{deliberationOpen && (
  <div id="deliberation-panel">
    <DeliberationMonitor
      user={user}
      project={project}
      onRunStarted={handleRunStarted}
      onTurnCommitted={() => { void refreshRunCanvas(runCanvasPathRef.current); }}
      onViewCanvas={handleViewCanvas}
      onLog={onLog}
    />
  </div>
)}
```

Opening the panel must not replace the agent inspector or unmount chat cells.

- [ ] **Step 2: Add serialized, view-guarded run-canvas loading**

`onRunStarted` only records the path. The view changes only when the workspace calls `onViewCanvas`. Add the refs and callbacks:

```tsx
const runCanvasPathRef = useRef<string>('');
const runCanvasRequestIdRef = useRef(0);
const runCanvasChainRef = useRef<Promise<void>>(Promise.resolve());
const canvasViewRef = useRef(canvasView);
canvasViewRef.current = canvasView;
const canvasPathRef = useRef(canvasPath);
canvasPathRef.current = canvasPath;
const onLogRef = useRef(onLog);
onLogRef.current = onLog;

const loadRunCanvas = useCallback((path: string) => {
  const requestId = ++runCanvasRequestIdRef.current;
  const task = async () => {
    if (!user || !project || !path) return;
    try {
      const layout = await api.obsidianCanvas(user, project, path);
      if (requestId !== runCanvasRequestIdRef.current) return;
      if (layout.ok && layout.path === path) {
        setSpatialCanvas(layout);
        setCanvasPath(path);
      }
    } catch (err) {
      onLogRef.current?.(
        `Run canvas refresh failed: ${err instanceof Error ? err.message : err}`,
        'warn');
    }
  };
  runCanvasChainRef.current = runCanvasChainRef.current.then(task, task);
  return runCanvasChainRef.current;
}, [user, project]);

/** Refresh only while the spatial view is showing this run's canvas. A
 *  background run must not yank the user away from another canvas. */
const refreshRunCanvas = useCallback((path: string) => {
  if (canvasViewRef.current !== 'spatial' || canvasPathRef.current !== path) {
    return Promise.resolve();
  }
  return loadRunCanvas(path);
}, [loadRunCanvas]);

const handleRunStarted = useCallback((canvasPath: string) => {
  runCanvasPathRef.current = canvasPath;
}, []);

const handleViewCanvas = useCallback((canvasPath: string) => {
  if (!canvasPath) return;
  setCanvasView('spatial');
  setCanvasPath(canvasPath);
  setSpatialSelected([]);
  setSpatialFocusedId(null);
  setSpatialSelectionMode(false);
  void loadRunCanvas(canvasPath);
}, [loadRunCanvas]);
```

A second turn arriving during a read queues behind it; the request-id guard means an older payload cannot overwrite a newer one. `onRunStarted` is not called for a validation failure, so no empty canvas is requested. At final, leave whichever view is open; the run canvas is still listed by the existing picker.

- [ ] **Step 3: Verify the TypeScript build**

Run: `cd frontend && PATH="$HOME/.nvm/versions/node/v22.23.2/bin:$PATH" npm run lint`
Expected: PASS.

- [ ] **Step 4: Verify no commit**

Leave the tree uncommitted.

---

### Task 22: Browser end-to-end verification

**Files:**
- Create: `scripts/verify_deliberation_browser.py`
- Verification: the script drives headless Chrome over CDP.

**Interfaces:**
- Consumes: the app, `tests/deliberation_stub.LoopbackServer`, the existing `/tmp/talos_canvas_chat_browser.py` CDP helpers (`CDP`, `wait_for`, `evaluate`, `free_port`) and `/tmp/talos_spatial_browser.py` stack/project helpers.
- Produces: screenshots and a non-zero exit on any failed assertion.

- [ ] **Step 1: Build the frontend**

Run: `cd frontend && PATH="$HOME/.nvm/versions/node/v22.23.2/bin:$PATH" npm run build`
Expected: `dist/` refreshed.

- [ ] **Step 2: Write the browser script**

The script inserts the repository root on `sys.path` and imports `tests.deliberation_stub.LoopbackServer`, so the stub is the same real server the unit tests use. Seed a temp `TALOS_PROJECT_ROOT` with, at the `thesis` project the existing helpers open:

- three persona notes under `Verse/02.research_vault/04_Workflows/parliamentary_deliberation/` (the real labels, bodies, `model: deepseek-chat`, `temperature: 0.7`, `stage: speaker`);
- one extra valid `agent-workflow-node` (`ExtraObserver`) and one note with no model;
- an 8-turn `deliberation_scheme1.md` under `04_Workflows/parliamentary_deliberation/`, speakers in the real scheme's order (Habermas, Wittgenstein, Newton, Habermas, Wittgenstein, Newton, Wittgenstein, Habermas), so the mount preview succeeds before the form is touched;
- accounts for both `Panos` and `researcher_alpha` (the Quick Demo login may target either).

Before Start, install `stub.state.active_gate = threading.Event()` and `stub.state.active_gate_at = 3`, so the fourth active call is held deterministically rather than racing a poll; set `stub.state.omit_usage_for_observer = 0` so exactly one completed observer call reports no tokens. Leave `observer_reply` at its default: every observer entry is `conflict`, which together with the deterministic self entry gives Habermas three rows to filter.

Start the loopback stub and uvicorn as real subprocesses/threads with `TALOS_PROJECT_ROOT`, `DEEPSEEK_KEY`, `LLM_PROVIDER=deepseek`, `LLM_BASE_URL=<stub>/v1`, `LLM_MODEL=loopback-model`. Drive Chrome with the existing CDP harness.

Assertions:

1. Open Screen 4 and click `#workflow-deliberation-toggle`.
2. Wait for the mounted preview: `#deliberation-workspace` exists; `#deliberation-agent-card-habermas`, `-wittgenstein` and `-newton` exist; the Habermas card has `aria-selected="true"`; `#deliberation-selection-toggle` has `aria-pressed="true"`. The setup defaults are `scheme`, `stop`, `strict`. Assert `#workflow-view-spatial` is not `aria-pressed="true"`: opening the workspace did not select the spatial canvas.
3. Click `#deliberation-agent-card-habermas-tab-prompt`: `#deliberation-prompt-model-habermas` is `deepseek-chat`, `#deliberation-prompt-temperature-habermas` is `0.7`, `#deliberation-prompt-stage-habermas` is `speaker`, and `#deliberation-prompt-body-habermas` contains the seeded body. Edit the body to `You are Habermas, updated by the browser test.`, change model to `deepseek-reasoner`, temperature to `0.8`, stage to `opening`; click `#deliberation-prompt-save-habermas`; wait for `#deliberation-prompt-status-habermas` to contain `Applies to the next run.`. Re-read the note from disk and assert the body plus those three frontmatter keys (`temperature: 0.8`), every other key unchanged.
4. Click the Wittgenstein card header, assert its card becomes selected and `#deliberation-prompt-body-wittgenstein` shows his body; click the Habermas card again and assert the saved values are read back. This proves switching spaces only swaps the selected agent.
4a. Prove the canvas mechanics. Drag `#deliberation-space-habermas [data-resize="se"]` by (90, 70); assert the wrapper's `data-width`/`data-height` grew by at least 80/60 and `#deliberation-chat-log-habermas` is still mounted. With `#deliberation-selection-toggle` already `aria-pressed="true"`, drag from empty board space across the Habermas and Wittgenstein cards; assert `#deliberation-selected-count` reads `2 selected` and both wrappers have `aria-selected="true"`. Click the Habermas header to return to one selection.
5. Fill `#deliberation-topic`, `#deliberation-scheme`, `#deliberation-max-chars=100`; select `vault`, `continue`, `partial`. Start.
6. Click `#deliberation-agent-card-habermas-tab-history` and wait for `#deliberation-turn-001`; assert the card contains `Characters: n / 100`, the target ids, and a non-zero `#deliberation-turn-001-timing`. Assert the first recorded request body's `model` is `deepseek-reasoner` and its messages contain `You are Habermas, updated by the browser test.`, proving the saved note applied to the next run. Assert `#deliberation-agent-card-extraobserver` exists with the observer badge, so the vault-only agent has a space. Select Wittgenstein, open its History tab and wait for `#deliberation-turn-002`; select Newton, open its History tab and wait for `#deliberation-turn-003`; return to Habermas and assert `#deliberation-turn-001` is still present. Assert `#deliberation-progress` matches `/Turn [34] of 8/`.
7. On Habermas's History tab, assert `#deliberation-private-graph-habermas` is an `<svg>` (not an iframe) and `#deliberation-private-entries-habermas` has exactly three rows: his self entry for turn 1 with `I made this claim.`, and conflict observations of turns 2 and 3 carrying the stub's `Private note` text. Uncheck `#deliberation-private-filter-conflict-habermas`; assert the list drops to the single self row, no conflict row remains, and the SVG has one node. Recheck it and assert three rows return. The public turn cards and setup form stay intact.
8. Assert `#deliberation-view-canvas` is enabled; click it. Assert `#workflow-view-spatial` has `aria-pressed="true"` and the spatial stage contains `[data-node-id="topic"]`, `[data-node-id="turn_001"]` and `[data-node-id="turn_003"]`. Read the run canvas file on disk and assert the same node ids. This proves the workspace action opened the real public canvas.
9. Read `run.json`; assert `options` equals the three selected controls, `roster.observers` includes `ExtraObserver`, and every `roster.agents` row has a run-relative `log_path` whose file exists. Assert the canvas, transcript and Turtle files do not contain `Private note` or the updated persona system prompt. Call `GET /api/discourse/deliberation/personal-log` for `ExtraObserver` with the run's vault-relative `run_dir`; assert `ok:true` and at least one entry.
10. Assert `#deliberation-elapsed` advances. Expand `#deliberation-timing`; assert total/active/observer/tokens/efficiency children are present and `#deliberation-timing-tokens` contains `11 of 12` with `partial` (three completed turns: 3 active + 9 observer calls, one stub omission). Assert it also shows `missing`.
11. The gate installed before Start is holding the fourth active call. Wait until `#deliberation-progress` reads `Turn 4 of 8`; click `#deliberation-stop`; wait for the UI to settle on `Stopped` (the cancel POST has then reached the server); call `stub.state.active_gate.set()` to release the held call. Assert turn 4 is never committed: poll `run.json` and assert `status == "stopped"` and `turns_completed == 3`. Explicit Stop overrides `on_disconnect: "continue"`, and the held real HTTP request proves the cancel path interrupts the network wait rather than a timing coincidence.
11a. Prove the chat surface after Stop. On Habermas's Chat tab, type `Summarise your position.` into `#deliberation-chat-input-habermas`, click `#deliberation-chat-send-habermas`, and wait for `#deliberation-chat-log-habermas` to gain a non-empty assistant turn. Assert the user turn is still rendered, `#deliberation-chat-status-habermas` clears when the stream ends, and switching to the Prompt tab and back leaves both turns in place (the transcript survives tab changes). This chat is not part of the run: `run.json` still reports `turns_completed == 3`.
12. Save screenshots under `/tmp/talos-deliberation-*.png`, including the workspace on each tab, the private graph and the full canvas.

- [ ] **Step 3: Run the browser verification**

Run: `venv/bin/python scripts/verify_deliberation_browser.py`
Expected: exit 0, screenshots written, no console assertion failure.

- [ ] **Step 4: Verify no commit**

Leave the tree uncommitted.

---

### Task 23: Native Obsidian graph canvas (replaces the Vis.js RDF viewer)

**Files:**
- Create: `frontend/src/components/ObsidianGraphCanvas.tsx`
- Modify: `frontend/src/App.tsx` (the `#talos-rdf-canvas-window` block, the global message listener, the `generatePyvisHtml` import, header/telemetry copy)
- Modify: `frontend/src/components/WorkflowStudio.tsx` (the `rdf` canvas view, its message listener and resize plumbing)
- Modify: `frontend/src/graph/vis.ts` (remove `generatePyvisHtml` and `inlineJson`)
- Modify: `src/routers/terminal.py` (welcome copy)
- Test: `scripts/verify_native_graph_browser.py`

**Interfaces:**
- Consumes: `GraphNodeData`, `GraphEdgeData`, `TYPE_COLOR_MAP`, `EDGE_COLOR_MAP`, `abstractLabel` from `frontend/src/graph/vis.ts`; `displayGraph`, `selectedNode`, `setSelectedNode`, `setIsHudOpen`, `addLog` in `App.tsx`; `graph`, `selected`, `setSelected`, `setView` in `WorkflowStudio.tsx`.
- Produces: `ObsidianGraphCanvas` with props
  `{ nodes: GraphNodeData[]; edges: GraphEdgeData[]; onSelectNode?: (node: GraphNodeData) => void; selectedId?: string | null; className?: string }`
  and the DOM contract `#talos-obsidian-graph` (the `<svg>`), `#obsidian-graph-search`, `#obsidian-graph-freeze`, `#obsidian-graph-fit`, `#talos-node-inspector`, `[data-node-id="<id>"]`, `[data-edge-type="<type>"]`, `data-pos` on each node group, `data-zoom` on the SVG, `.obsidian-graph-tooltip`, `.obsidian-graph-legend`. `generatePyvisHtml` no longer exists.

- [ ] **Step 1: Write the failing browser proof**

Create `scripts/verify_native_graph_browser.py`. Reuse the `/tmp/talos_canvas_chat_browser.py` CDP helpers (`CDP`, `wait_for`, `evaluate`, `free_port`, `page_websocket_url`) and `/tmp/talos_spatial_browser.py`'s uvicorn/Chrome stack, as Task 22 does. Seed a temp `TALOS_PROJECT_ROOT` with one workflow agent note and an `outputs` edge so the Workflow Studio graph loads.

Assertions:

1. Log in, click `#nav-screen-3`, wait for `#talos-obsidian-graph`; assert `#talos-vis-iframe` does not exist and the SVG has more than zero `[data-node-id]` groups and more than zero `[data-edge-type]` lines.
2. Read one node's `data-pos`, drag its group by (80, 40), and assert `data-pos` changed.
3. Read the SVG's `data-zoom`, dispatch a wheel event over the graph, and assert `data-zoom` increased; `#obsidian-graph-fit` returns a node inside the viewport.
4. Click a node; assert `#talos-node-inspector` appears and contains the node's id.
5. Type a node's label into `#obsidian-graph-search`; assert every non-matching `[data-node-id]` group carries `data-dimmed="true"` and the match does not.
6. Click `#obsidian-graph-freeze`; sample a node's `data-pos` twice 400 ms apart and assert it is unchanged; click again and assert it resumes.
7. Click `#nav-screen-4`, load the workflow graph, click `#workflow-view-rdf`; assert `#workflow-vis-iframe` does not exist, `#talos-obsidian-graph` exists, and clicking a node sets the inspector's selected note.
8. Save `/tmp/talos-native-graph.png` and exit non-zero on any failed assertion.

Run: `venv/bin/python scripts/verify_native_graph_browser.py`
Expected: FAIL — `#talos-obsidian-graph` is absent because Screen 3 still renders the PyVis iframe.

- [ ] **Step 2: Implement the native canvas**

Create `ObsidianGraphCanvas.tsx`, modelled on MindPixel's `Verse/graph.html`:

- Native `<svg>` filling its container; one `<line>` per edge and one `<g><circle/><text/>` per node, coloured by `TYPE_COLOR_MAP` / `EDGE_COLOR_MAP`, labelled with `abstractLabel(label)`; node radius `5 + sqrt(degree)` capped at 18; node type also shapes the marker (issue/agent nodes are rounded rects, others circles).
- Hand-rolled force loop in a `requestAnimationFrame` tick (no D3, no new dependency): link springs (`ideal 90 px`, strength 0.02), many-body repulsion (`-220`, capped at 420 px), centering gravity (`0.008`), collision (`radius + 6`), damping `0.82`, alpha `1 → 0.005` by `×0.985`; stop ticking when alpha is below the floor or `Freeze` is on. Initial positions are deterministic (golden-angle spiral by index) so the first frame is stable. Positions live in a ref and each frame bumps a render counter.
- Pan by dragging empty space, wheel zoom `0.15-4` anchored at the pointer (attach a native non-passive `wheel` listener), node drag pins the node while dragging and releases it, hover tooltip shows label/type/degree.
- `Search` (`#obsidian-graph-search`) dims non-matching nodes (`data-dimmed="true"`, opacity 0.15; `*` acts as a wildcard); `Freeze` (`#obsidian-graph-freeze`, `aria-pressed`) stops/resumes the loop; `Fit` (`#obsidian-graph-fit`) frames every node with 48 px padding; the graph auto-fits once after stabilization and re-fits on container resize through a `ResizeObserver`.
- Legend from the node/edge types present plus an info bar (`n nodes · m edges`). The dark Studio surface is the palette background; no light/dark media switch.

- [ ] **Step 3: Replace both viewers and the copy**

`App.tsx`: delete `currentGraphHtml`, render
`<ObsidianGraphCanvas nodes={displayGraph.nodes} edges={displayGraph.edges} selectedId={selectedNode?.id ?? null} onSelectNode={node => { setSelectedNode(node); setIsHudOpen(true); addLog(...); }} />`
in place of the `#talos-vis-iframe`; add `id="talos-node-inspector"` to the HUD container; remove the now-dead `message` listener and the `generatePyvisHtml` import; update the header badge, subtitle, canvas title, "ForceAtlas2 Based" chip, telemetry lines and comments to the native force-simulation wording.

`WorkflowStudio.tsx`: render the same component in the `rdf` view in place of `#workflow-vis-iframe`; feed its `onSelectNode` the existing selection logic (keep the prompt view for a note without a body); delete `iframeRef`, `graphHtml`, the `message` listener, `notifyGraphResize` and the post-paint resize timers. Its own Esc/fullscreen handling stays.

`vis.ts`: remove `generatePyvisHtml` and `inlineJson`; keep the interfaces, maps and `abstractLabel`. `terminal.py`: the welcome line describes the native Obsidian canvas.

- [ ] **Step 4: Verify the build and the browser proof**

Run:
```bash
cd frontend
PATH="$HOME/.nvm/versions/node/v22.23.2/bin:$PATH" npm run lint
PATH="$HOME/.nvm/versions/node/v22.23.2/bin:$PATH" npm run build
```
Expected: both PASS (the build refreshes `dist/`, which the browser script serves).

Then run: `venv/bin/python scripts/verify_native_graph_browser.py`
Expected: PASS, `/tmp/talos-native-graph.png` written.

- [ ] **Step 5: Verify no commit**

Leave the tree uncommitted.

---

### Task 24: Full regression

**Files:**
- No new files.

**Interfaces:**
- Consumes: the whole feature.
- Produces: evidence that the new surface did not regress the existing studio.

- [ ] **Step 1: Run the full backend suite**

Run: `venv/bin/pytest -q`
Expected: all tests pass. Any pre-existing failure must be reported by name; do not claim a green suite if one is red.

- [ ] **Step 2: Run the frontend typecheck and build**

Run:

```bash
cd frontend
PATH="$HOME/.nvm/versions/node/v22.23.2/bin:$PATH" npm run lint
PATH="$HOME/.nvm/versions/node/v22.23.2/bin:$PATH" npm run build
```

Expected: both succeed.

- [ ] **Step 3: Run the existing browser scripts**

Run, when present:

```bash
venv/bin/python /tmp/talos_spatial_browser.py
venv/bin/python /tmp/talos_canvas_chat_browser.py
venv/bin/python /tmp/talos_selection_browser.py
```

Expected: pass, proving the new panel did not break the spatial canvas, chat cells, selection tool or fullscreen.

- [ ] **Step 4: Re-run the deliberation browser script**

Run: `venv/bin/python scripts/verify_deliberation_browser.py`
Expected: pass.

- [ ] **Step 5: Verify no commit**

Leave the entire working tree uncommitted. Report the commands run and their outcomes.

---

## Self-Review

**Spec coverage:** Every spec section maps to a task. §8.1 → Tasks 1, 10, 16. §8.2–8.4 → Tasks 4, 3, 13, 18. §9.1 → Task 10. §9.2–9.3 → Tasks 8, 11. §9.4–9.6 → Tasks 5, 11. §9.7–9.8 → Tasks 12, 13, 14. §9.9–9.10 → Tasks 6, 11. §10.1–10.6 → Tasks 7, 8. §11.1–11.3 → Tasks 13, 19. §11.4–11.6 → Tasks 17, 18. §12.1–12.6 → Tasks 19, 20, 21, 23. §13–14 → Tasks 8, 10, 12, 13, 14, 17, 18. §15.1 → Tasks 4–10, 17, 18. §15.2 → Tasks 11–14. §15.3 → Task 22. §15.4 → Task 24. §15.5 → Task 15. §16–18 → the file structure and task interfaces.

**Step scan:** Every task has a failing test or a compile gate, a failing run, an implementation step with exact signatures, a passing run and a no-commit verification. No step says "handle edge cases" or leaves a name undefined. The frontend tasks are proven by the lint/build gate plus Task 22's browser assertions, because the repository has no component-test harness; every stable id the browser script uses is fixed in Task 20. The only deliberately open items are the builder calls the spec leaves open (CSS styling, exact bridge internals, benchmark table widths); those are constrained by the stable ids, the 250 ms polling ceiling and the named report fields above.

**Type consistency:** `TurnRecord.id` is always `turn_NNN`; `responds_to` is always a tuple; `AgentProfile.note_path` is always vault-relative; `DeliberationRosterAgent.log_path` is run-relative and comes only from `ArtifactStore.roster_agents()`; `AgentNote` is the one note-read/write shape; `PersonalLogEntry` is shared by the renderer, parser and `GET personal-log`; `RunTiming.summary` uses `total_tokens`/`tokens_complete`/`token_reported_calls`/`token_missing_calls`, while `timings.json` uses `tokens.complete`/`tokens.reported_calls`/`tokens.missing_calls`; the stream's `final.timing` and `run.json.timing` share the compact summary; `ArtifactStore.artifact_paths(vault_relative=...)` is the only path-conversion seam.

**Review Focus tests:** 1 → Task 6 (`total_tokens=10` with missing prompt field). 2 → Task 4 (BOM/CRLF/escaped pipe). 3 → Task 10 (label plus quoted temperature). 4 → Tasks 9 and 14 (registry join, disconnect/cancel race). 5 → Tasks 8, 10, 17 and 18 (unwritable parent, escaping symlink, note write refusal that leaves bytes unchanged, personal-log containment and manifest membership).

**Proportion:** The plan names interfaces and decisions; it does not transcribe function bodies except where the algorithm is not determined by a signature (Markdown row splitting, JSON brace extraction, path containment and the Turtle predicates). The test snippets are the contract; the implementation prose is the minimum needed to make each contract unambiguous.
