# Deliberation Evidence Edges (Increment 2) — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make `Jc` and the justification half of `DQI` respond to real persona-memory evidence by validating structured `evidence_ids`, emitting deterministic `schema:isBasedOn` evidence nodes and bounded `ex:justificationWeight` values.

**Architecture:** The speaker envelope gains optional `evidence_ids`; the engine validates them against the records actually shown in `[MEMORY STATUS]`, records verified/rejected ids in `run.json`, and stores them on the turn. `render_turtle()` mints `https://talos.local/evidence/<encoded id>` nodes and weights the claim/evidence; the metric compiler preserves them, so the existing `Jc`/`DQI` presets become non-zero for grounded claims. Deliberation turns stop receiving chat-style prose citation guidance.

**Tech Stack:** Python 3.11+, rdflib, FastAPI, embedded Qdrant through LlamaIndex, local MiniLM embeddings, pytest with a real loopback OpenAI-compatible server.

**Spec:** `docs/superpowers/specs/2026-11-17-deliberation-evidence-edges-design.md`

## Global Constraints

- Exact field names in run.json and turn payloads: `evidence_ids` (verified) and `rejected_evidence_ids`.
- Evidence URI base: `https://talos.local/evidence/<percent-encoded chunk id>`.
- Weight policy: `k = len(verified unique evidence_ids)`; each verified evidence node and the claim carry `1/3` per-link weight, claim weight `min(1.0, k/3)`. When `k == 0`, emit **no** `ex:justificationWeight` triple and no evidence node.
- Validate only against records actually shown to the model: `context.chunk_ids` when `context.used` is true; otherwise the allowed set is empty.
- Missing `evidence_ids` stays valid for backward compatibility.
- Do not change the observer envelope, `memory_snapshot_digest`, canvas/Markdown/private-log formats, or the metric-compiler code.
- Verify with the real loopback provider and a real embedded Qdrant store; no provider/store mocks.
- Commit only if the human partner asks.

## Review Focus

1. **Fabricated ids** — an id not shown in the model's `[MEMORY STATUS]` block is rejected, logged, and produces no edge or weight.
2. **No retrieval** — disabled/no-memory/no-query/low-token-capital/low-relevance/error yields an empty allowed set; every returned id is rejected.
3. **Ungrounded turn** — `k == 0` emits no `ex:justificationWeight` at all, not a fabricated zero.
4. **Duplicate and capped ids** — duplicates collapse; `k > 3` still yields weight `1.0` and `Jc <= 1.0`.
5. **Retries** — format correction and shortening validate against the same allowed set and cannot launder a new id.

---

### Task 1: Evidence schema, parser and prompt contract

**Files:**
- Modify: `src/core/deliberation/types.py` (`EVIDENCE_LINK_WEIGHT`, `TurnRecord`)
- Modify: `src/core/deliberation/prompts.py` (`ParsedActiveReply`, protocol, active/correction/shorten prompts, `parse_active_reply`)
- Test: `tests/test_deliberation_prompts.py`, `tests/test_deliberation_types.py`

**Interfaces:**
- `EVIDENCE_LINK_WEIGHT = 1.0 / 3.0`
- `TurnRecord.evidence_ids: tuple[str, ...] = ()`, `TurnRecord.rejected_evidence_ids: tuple[str, ...] = ()`
- `ParsedActiveReply.evidence_ids`, `.rejected_evidence_ids`
- `parse_active_reply(raw, *, allowed_targets, fallback_target, max_chars, allowed_evidence_ids=())`

- [ ] **Step 1: Write the failing tests**

Add to `tests/test_deliberation_prompts.py`:

```python
def _active_with_evidence(evidence):
    return _active_json(evidence_ids=evidence)


def test_active_reply_keeps_only_verified_evidence_ids():
    parsed = parse_active_reply(
        _active_with_evidence(["ev-1", "fake", "ev-1", "ev-2"]),
        allowed_targets=ALLOWED_TARGETS, fallback_target="turn_002",
        max_chars=100, allowed_evidence_ids=("ev-1", "ev-2"))

    assert parsed.evidence_ids == ("ev-1", "ev-2")
    assert parsed.rejected_evidence_ids == ("fake",)
    assert any("evidence" in warning for warning in parsed.warnings)


def test_missing_evidence_ids_is_valid_and_empty():
    parsed = _parse_active(_active_json())
    assert parsed.evidence_ids == ()
    assert parsed.rejected_evidence_ids == ()
    assert parsed.warnings == ()


def test_a_string_evidence_id_is_one_candidate():
    parsed = parse_active_reply(
        _active_with_evidence("ev-1"),
        allowed_targets=ALLOWED_TARGETS, fallback_target="turn_002",
        max_chars=100, allowed_evidence_ids=("ev-1",))
    assert parsed.evidence_ids == ("ev-1",)


def test_evidence_ids_are_rejected_when_nothing_was_shown():
    parsed = _parse_active(
        _active_with_evidence(["ev-1"]),
        allowed_evidence_ids=())
    assert parsed.evidence_ids == ()
    assert parsed.rejected_evidence_ids == ("ev-1",)


def test_truncation_preserves_evidence_ids():
    parsed = _parse_active(
        _active_with_evidence(["ev-1"]),
        allowed_evidence_ids=("ev-1",), max_chars=5)
    assert parsed.with_truncation().evidence_ids == ("ev-1",)


def test_active_prompt_asks_for_evidence_ids():
    prompt = build_active_prompt(
        topic="Legitimacy?", turn=ACTIVE_TURN, total_turns=8,
        public_graph=GRAPH, private_log="No private notes yet.",
        allowed_targets=ALLOWED_TARGETS, max_chars=100)
    assert '"evidence_ids"' in prompt
    assert "never invent" in prompt


def test_system_protocol_lists_evidence_ids():
    prompt = build_system_prompt("Persona A.", 100)
    assert '"evidence_ids"' in prompt
    assert "only" in prompt and "memory" in prompt
```

Update `_parse_active` in the test module to accept `allowed_evidence_ids=()` and forward it. Add `evidence_ids` to `_active_json`'s default payload? No: default must remain without the key to prove backward compatibility.

Add to `tests/test_deliberation_types.py`:

```python
def test_evidence_link_weight_is_one_third():
    from talos_src.core.deliberation.types import EVIDENCE_LINK_WEIGHT
    assert EVIDENCE_LINK_WEIGHT == pytest.approx(1.0 / 3.0)
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `pytest tests/test_deliberation_prompts.py -k evidence tests/test_deliberation_types.py::test_evidence_link_weight_is_one_third -v`
Expected: FAIL because the fields/parameter do not exist.

- [ ] **Step 3: Implement**

- `types.py`: add `EVIDENCE_LINK_WEIGHT = 1.0 / 3.0`; add the two defaulted fields at the end of `TurnRecord`.
- `prompts.py`:
  - Add `evidence_ids` and `rejected_evidence_ids` to `ParsedActiveReply` with `()` defaults; `with_truncation()` already uses `replace`.
  - Add `_normalize_evidence(value, allowed_ids) -> (kept, rejected, warnings)`: `None` → empty; string → one candidate; list/tuple → candidates; anything else → empty plus a warning. Strip strings, keep allowed ids in model order, dedupe; collect unknown non-empty strings as rejected; one warning `"N evidence id(s) were not in this turn's retrieved records"`.
  - Extend `parse_active_reply` with `allowed_evidence_ids: Sequence[str] = ()` and populate the fields.
  - Extend `_SYSTEM_PROTOCOL_TEMPLATE`'s SPEAKER object with `"evidence_ids": ["..."]` and the only-shown-ids rule.
  - Extend `build_active_prompt`'s required keys and rule.
  - Extend `build_format_correction_prompt` and `build_shorten_prompt` to require `evidence_ids` and keep the same ids.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `pytest tests/test_deliberation_prompts.py tests/test_deliberation_types.py -v`
Expected: PASS, including all pre-existing prompt tests.

- [ ] **Step 5: Commit (only if requested)**

```bash
git add tests/test_deliberation_prompts.py tests/test_deliberation_types.py \
  src/core/deliberation/types.py src/core/deliberation/prompts.py
git commit -m "feat(deliberation): accept verified evidence ids"
```

---

### Task 2: Evidence nodes, weights and the run.json evidence block

**Files:**
- Modify: `src/core/deliberation/artifacts.py`
- Test: `tests/test_deliberation_artifacts.py`

**Interfaces:**
- `EVIDENCE_BASE = "https://talos.local/evidence/"`
- `evidence_uri(chunk_id: str) -> URIRef`
- `ArtifactStore.write_turn(..., evidence: Optional[Sequence[Mapping[str, Any]]] = None)`
- `ArtifactStore.write_terminal(..., evidence: Optional[Sequence[Mapping[str, Any]]] = None)`
- `ArtifactStore.write_evidence(evidence: Sequence[Mapping[str, Any]]) -> None`
- Manifest: `"evidence": {"turns": [{"turn", "agent_id", "evidence_ids", "rejected_evidence_ids"}]}`

- [ ] **Step 1: Write the failing tests**

Add to `tests/test_deliberation_artifacts.py`:

```python
def test_grounded_turn_emits_evidence_nodes_and_weights(tmp_path):
    record = dataclasses.replace(
        THREE_RECORDS[0], evidence_ids=("hv-1", "hv-2"))
    store, timing = _store_with_three_turns(tmp_path)
    store.write_turn((record,), timing)

    graph = Graph().parse(store.run_dir / "conversation.ttl",
                          format="turtle")
    turn = RUN[record.id]
    evidence = {str(obj) for obj in graph.objects(turn, SCHEMA.isBasedOn)}
    assert evidence == {
        "https://talos.local/evidence/hv-1",
        "https://talos.local/evidence/hv-2",
    }
    for uri in evidence:
        node = URIRef(uri)
        assert (node, RDF.type, EX.Evidence) in graph
        assert float(next(graph.objects(node, EX.justificationWeight))) == (
            pytest.approx(1 / 3))
    assert float(next(graph.objects(turn, EX.justificationWeight))) == (
        pytest.approx(2 / 3))


def test_ungrounded_turn_emits_no_weight_or_edge(tmp_path):
    store, timing = _store_with_three_turns(tmp_path)
    store.write_turn(THREE_RECORDS, timing)

    graph = Graph().parse(store.run_dir / "conversation.ttl",
                          format="turtle")
    turn = RUN[THREE_RECORDS[0].id]
    assert not list(graph.objects(turn, EX.justificationWeight))
    assert not list(graph.objects(turn, SCHEMA.isBasedOn))


def test_duplicate_evidence_ids_collapse_and_weight_is_capped(tmp_path):
    record = dataclasses.replace(
        THREE_RECORDS[0], evidence_ids=("a", "a", "b", "c", "d"))
    store, timing = _store_with_three_turns(tmp_path)
    store.write_turn((record,), timing)
    graph = Graph().parse(store.run_dir / "conversation.ttl",
                          format="turtle")
    turn = RUN[record.id]
    assert len(list(graph.objects(turn, SCHEMA.isBasedOn))) == 4
    assert float(next(graph.objects(turn, EX.justificationWeight))) == 1.0


def test_manifest_evidence_block_is_deterministic(tmp_path):
    store, timing = _store_with_three_turns(tmp_path)
    records = [
        {"turn": 2, "agent_id": "Wittgenstein", "evidence_ids": [],
         "rejected_evidence_ids": ["ghost"]},
        {"turn": 1, "agent_id": "Habermas", "evidence_ids": ["hv-1"],
         "rejected_evidence_ids": []},
    ]
    store.write_turn(THREE_RECORDS, timing, evidence=records)
    first = json.loads((store.run_dir / "run.json").read_text())["evidence"]
    assert first["turns"] == [records[1], records[0]]

    store.write_turn(THREE_RECORDS, timing, evidence=list(reversed(records)))
    second = json.loads((store.run_dir / "run.json").read_text())["evidence"]
    assert second == first
```

Add imports for `URIRef`, `EX`, `SCHEMA`, `RDF` (already imported in the test module).

- [ ] **Step 2: Run the tests to verify they fail**

Run: `pytest tests/test_deliberation_artifacts.py -k "evidence or ungrounded or duplicate" -v`
Expected: FAIL because the fields/triples do not exist.

- [ ] **Step 3: Implement**

In `artifacts.py`:

- Add `EX = Namespace("http://example.org/ontology/")`, `EVIDENCE_BASE = "https://talos.local/evidence/"`.
- Add `_evidence_uri(chunk_id)` using `URIRef(EVIDENCE_BASE + quote(str(chunk_id), safe=""))` and a `_weight_literal(value)` using `XSD.float`.
- Bind `ex` and `evidence` in `_turtle_graph`.
- In `render_turtle`, for each record:
  - `verified = tuple(dict.fromkeys(record.evidence_ids))`
  - for each id: add `RDF.type EX.Evidence`, `RDFS.label`, `TALOS.chunkId`, `EX.justificationWeight EVIDENCE_LINK_WEIGHT`, and `(turn, SCHEMA.isBasedOn, evidence)`.
  - if `verified`: add `(turn, EX.justificationWeight, min(1.0, EVIDENCE_LINK_WEIGHT * len(verified)))`.
- `ArtifactStore`: `_evidence` tuple; `_evidence_manifest()` sorts by `(turn, agent_id)` and returns `{"turns": [...]}`; `_manifest()` adds `"evidence"`; `write_turn`/`write_terminal` accept `evidence`; add `write_evidence`.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `pytest tests/test_deliberation_artifacts.py -v`
Expected: PASS.

- [ ] **Step 5: Commit (only if requested)**

```bash
git add tests/test_deliberation_artifacts.py src/core/deliberation/artifacts.py
git commit -m "feat(deliberation): emit evidence nodes and weights"
```

---

### Task 3: Engine validation, audit block and Jc/DQI proof

**Files:**
- Modify: `src/core/deliberation/engine.py`
- Test: `tests/test_deliberation_evidence.py` (new)

**Interfaces:**
- `_validate_active_reply(..., allowed_evidence_ids: Sequence[str])`
- Engine evidence records use `evidence_ids` / `rejected_evidence_ids`.
- `TurnRecord` and the `turn` event carry both arrays.

- [ ] **Step 1: Write the failing end-to-end tests**

Create `tests/test_deliberation_evidence.py` (reuse `_seed_vault`, `_configure_engine`, `SCHEME_REL` and `LoopbackServer`):

```python
"""Real loopback + real Qdrant proof that evidence moves Jc and DQI."""

import json
import sys
from pathlib import Path

import openai
import pytest
from rdflib import Graph, URIRef
from rdflib.namespace import RDF

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402,F401 — binds talos_src

from talos_src.core.deliberation.artifacts import _evidence_uri
from talos_src.core.deliberation.engine import run_deliberation
from talos_src.core.deliberation.metric_compiler import compile_run_metrics
from talos_src.core.deliberation.types import DeliberationOptions
from talos_src.core.discourse_graph.ontology import EX, SCHEMA
from talos_src.core.discourse_graph.sparql import (
    PRESET_QUERIES, execute_query,
)
from talos_src.core.rag.schemas import MemoryChunk
from talos_src.core.rag.vector_store import (
    agent_store_path, get_store, reset_stores,
)
from tests.deliberation_stub import LoopbackServer
from tests.test_deliberation_engine import (
    SCHEME_REL, _configure_engine, _seed_vault,
)

GROUNDED = "Habermas-001"


@pytest.fixture(autouse=True)
def _env(tmp_path, monkeypatch):
    monkeypatch.setenv("TALOS_RAG_ENABLED", "true")
    monkeypatch.setenv("TALOS_RAG_MIN_SCORE", "0.0")
    monkeypatch.setenv("TALOS_RAG_MIN_TOKEN_CAPITAL", "0")
    _configure_engine(tmp_path, monkeypatch)
    yield
    reset_stores()


def _seed_memory(agent_id):
    get_store(agent_store_path("alice", agent_id)).replace_agent(
        agent_id, [MemoryChunk(
            chunk_id=f"{agent_id}-001", agent_id=agent_id,
            topic="Legitimacy", stance="support",
            text="My archived position: legitimacy requires communicative power.",
            metadata={})])


def _run(tmp_path):
    _seed_memory("Habermas")
    _seed_vault(tmp_path, turns=2)
    with LoopbackServer() as stub:
        def reply(prompt, n):
            ids = [GROUNDED] if n == 0 else [GROUNDED, "fake-404"]
            return json.dumps({
                "reply": f"Claim {n}.",
                "responds_to": ["topic"],
                "relation": "ibis:respondsTo",
                "evidence_ids": ids,
            })
        stub.state.active_reply = reply
        client = openai.OpenAI(api_key="loopback", base_url=stub.base_url)
        events = list(run_deliberation(
            user_id="alice", project_id="thesis", topic="Legitimacy?",
            scheme=SCHEME_REL, max_chars=100, client=client,
            options=DeliberationOptions(memory_enabled=True)))
    vault = (tmp_path / "data" / "users" / "alice" / "projects" / "thesis"
             / "Verse" / "02.research_vault")
    run_dir = vault / events[0]["run_dir"]
    return events, run_dir


def test_grounded_and_ungrounded_turns_are_frozen_correctly(tmp_path):
    events, run_dir = _run(tmp_path)
    assert events[-1]["ok"] is True
    manifest = json.loads((run_dir / "run.json").read_text())
    by_turn = {row["turn"]: row for row in manifest["evidence"]["turns"]}
    assert by_turn[1]["evidence_ids"] == [GROUNDED]
    assert by_turn[1]["rejected_evidence_ids"] == []
    assert by_turn[2]["evidence_ids"] == []
    assert by_turn[2]["rejected_evidence_ids"] == [GROUNDED, "fake-404"]
    turn_events = [e["turn"] for e in events if e["type"] == "turn"]
    assert turn_events[0]["evidence_ids"] == [GROUNDED]
    assert turn_events[1]["rejected_evidence_ids"] == [GROUNDED, "fake-404"]


def test_rdf_has_evidence_edges_weights_and_no_zero_for_ungrounded(tmp_path):
    _events, run_dir = _run(tmp_path)
    graph = Graph().parse(run_dir / "conversation.ttl", format="turtle")
    turn_1 = URIRef(f"https://talos.local/run/{json.loads((run_dir / 'run.json').read_text())['run_id']}/turn_001")
    turn_2 = URIRef(str(turn_1).replace("turn_001", "turn_002"))
    evidence = _evidence_uri(GROUNDED)
    assert (turn_1, SCHEMA.isBasedOn, evidence) in graph
    assert (evidence, RDF.type, EX.Evidence) in graph
    assert float(next(graph.objects(turn_1, EX.justificationWeight))) == (
        pytest.approx(1 / 3))
    assert not list(graph.objects(turn_2, SCHEMA.isBasedOn))
    assert not list(graph.objects(turn_2, EX.justificationWeight))


def test_compiled_metrics_report_nonzero_jc_and_dqi(tmp_path):
    _events, run_dir = _run(tmp_path)
    metrics = compile_run_metrics(run_dir).read_text(encoding="utf-8")

    jc = execute_query(metrics, PRESET_QUERIES["Claim Justification Score (Jc)"])
    assert "Error" not in jc.columns
    rows = {str(row["claim"]): row for row in jc.to_dict("records")}
    grounded = next(row for claim, row in rows.items()
                    if claim.endswith("/turn_001"))
    ungrounded = next(row for claim, row in rows.items()
                      if claim.endswith("/turn_002"))
    assert float(grounded["boundedJustificationScore"]) == pytest.approx(
        1 / 3, abs=1e-6)
    assert float(ungrounded["boundedJustificationScore"]) == 0.0

    dqi = execute_query(metrics, PRESET_QUERIES["Discourse Quality Index (DQI)"])
    assert "Error" not in dqi.columns
    by_speaker = {str(row["speaker"]): row for row in dqi.to_dict("records")}
    habermas = next(row for speaker, row in by_speaker.items()
                    if speaker.endswith("/agent_Habermas"))
    assert float(habermas["compositeDQI"]) > 0.0
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `pytest tests/test_deliberation_evidence.py -v`
Expected: FAIL because the engine never validates or records evidence.

- [ ] **Step 3: Implement the engine flow**

- Import `TurnRecord` fields already there.
- Define `evidence_records: List[Dict[str, Any]] = []` beside `memory_records`.
- After `agent_turn = builder.build(...)`, compute:
  `allowed_evidence_ids = tuple(agent_turn.context.chunk_ids) if agent_turn.context is not None and agent_turn.context.used else ()`.
- Pass `allowed_evidence_ids` to `_validate_active_reply` and every `parse_active_reply` call inside it.
- After `parsed` and warnings, append the evidence record with the exact field names.
- Add the fields to `TurnRecord` construction.
- Add them to the `turn` event's `"turn"` object.
- Pass `evidence=evidence_records` to `store.write_turn` and `write_terminal`.
- `_finalize` must close over `evidence_records`.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `pytest tests/test_deliberation_evidence.py -v`
Expected: PASS.

- [ ] **Step 5: Run the existing engine/artifact/metric suites**

Run: `pytest tests/test_deliberation_engine.py tests/test_deliberation_artifacts.py tests/test_metric_compiler.py tests/test_deliberation_memory.py -q`
Expected: PASS after updating any exact turn-event/manifest expectations.

- [ ] **Step 6: Commit (only if requested)**

```bash
git add tests/test_deliberation_evidence.py src/core/deliberation/engine.py
git commit -m "feat(deliberation): validate evidence ids and prove Jc/DQI"
```

---

### Task 4: Suppress prose citation guidance for deliberation

**Files:**
- Modify: `src/core/rag/prompts.py` (`_status_lines`, `compose_system_prompt`)
- Modify: `src/core/rag/turn.py` (`prepare_turn`)
- Modify: `src/core/agent/turn_builder.py`
- Test: `tests/test_rag_turn.py`, `tests/test_agent_turn_builder.py`

**Interfaces:**
- `compose_system_prompt(..., citation_guidance: bool = True)`
- `prepare_turn(..., citation_guidance: bool = True)`
- `AgentTurnBuilder.build()` passes `citation_guidance=False`.

- [ ] **Step 1: Write the failing tests**

Add to `tests/test_rag_turn.py`:

```python
def test_citation_guidance_can_be_suppressed(env):
    _seed("zoe")
    turn = prepare_turn(
        user_id="alice", agent_id="zoe", system_prompt="P",
        query="education", attach_to="user", message_prompt="MODE",
        citation_guidance=False)
    assert "[MEMORY STATUS]:" in turn.message_prompt
    assert "append its id in square brackets" not in turn.message_prompt
    assert "zoe-01" in turn.message_prompt
```

Add to `tests/test_agent_turn_builder.py`:

```python
def test_deliberation_turns_do_not_ask_for_prose_citations(env):
    _seed()
    turn = AgentTurnBuilder(user_id="alice", memory_enabled=True).build(
        mode="deliberate", agent_id="nd_party_agent",
        system_prompt=SYSTEM, mode_prompt="MODE: ACTIVE", query="Legitimacy")
    assert "[MEMORY STATUS]:" in turn.user_prompt
    assert "append its id in square brackets" not in turn.user_prompt
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `pytest tests/test_rag_turn.py::test_citation_guidance_can_be_suppressed tests/test_agent_turn_builder.py::test_deliberation_turns_do_not_ask_for_prose_citations -v`
Expected: FAIL because the flag and suppression do not exist.

- [ ] **Step 3: Implement**

- `prompts.py`: add `citation_guidance: bool = True` to `_status_lines` and `compose_system_prompt`; guard the citation-example block with it. Default preserves all existing callers.
- `turn.py`: add `citation_guidance: bool = True` to `prepare_turn`; pass it to both `compose_system_prompt` calls.
- `turn_builder.py`: pass `citation_guidance=False` in the `prepare_turn` call.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `pytest tests/test_rag_turn.py tests/test_agent_turn_builder.py -q`
Expected: PASS; existing chat/experiment guidance tests remain green (default True).

- [ ] **Step 5: Commit (only if requested)**

```bash
git add tests/test_rag_turn.py tests/test_agent_turn_builder.py \
  src/core/rag/prompts.py src/core/rag/turn.py src/core/agent/turn_builder.py
git commit -m "feat(deliberation): prefer structured evidence over prose citations"
```

---

### Task 5: Frontend contract, regression and full-suite proof

**Files:**
- Modify: `frontend/src/api.ts` (add the run.json evidence manifest types; the turn fields already exist)
- Modify: any test whose exact prompt/turn-event expectations changed.
- Test: full targeted suite plus `pytest tests -q`.

**Interfaces:**
- `DeliberationEvidenceRecord { turn: number; agent_id: string; evidence_ids: string[]; rejected_evidence_ids: string[] }`
- `DeliberationEvidenceManifest { turns: DeliberationEvidenceRecord[] }`

- [ ] **Step 1: Add the frontend manifest types**

Append near `DeliberationMemoryRetrieval`:

```ts
/** One turn's validated evidence, frozen into run.json. */
export interface DeliberationEvidenceRecord {
  turn: number;
  agent_id: string;
  evidence_ids: string[];
  rejected_evidence_ids: string[];
}

/** The `evidence` block of run.json. */
export interface DeliberationEvidenceManifest {
  turns: DeliberationEvidenceRecord[];
}
```

Verify `DeliberationTurn` already declares `evidence_ids?` and `rejected_evidence_ids?`; if not, add them. Do not touch the untracked frontend components or the pre-existing `bindExperimentAgent` edit.

- [ ] **Step 2: Run the targeted suite**

Run: `pytest tests/test_deliberation_prompts.py tests/test_deliberation_types.py tests/test_deliberation_artifacts.py tests/test_deliberation_engine.py tests/test_deliberation_evidence.py tests/test_deliberation_memory.py tests/test_metric_compiler.py tests/test_rag_turn.py tests/test_agent_turn_builder.py -q`
Expected: PASS.

- [ ] **Step 3: Run the full suite once**

Run: `pytest tests -q`
Expected: 0 failures; report the pass/skip counts.

- [ ] **Step 4: Audit a real run**

Inspect the run.json and `conversation.ttl` produced by `test_grounded_and_ungrounded_turns_are_frozen_correctly`:
- `evidence.turns` uses `evidence_ids` / `rejected_evidence_ids`.
- The grounded turn has one `schema:isBasedOn` and weights `1/3`; the ungrounded turn has no weight triple.
- `compile_run_metrics()` output has `Jc > 0` for the grounded claim and `DQI > 0` for Habermas.
Record the observed values in the ledger.

- [ ] **Step 5: Commit (only if requested)**

```bash
git add frontend/src/api.ts
git commit -m "feat(deliberation): type the evidence audit manifest"
```
