# DQI Metric Pipeline Realignment & Server-Side Batch Evaluation — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the six deliberative-quality presets correct under aggregate fan-out, make the synthesis prompt state the vocabulary those presets join over, and expose all six plus the health panel through one server-side `POST /api/sparql/batch` call.

**Architecture:** `ontology.py` gains the metric-bearing vocabulary as named constants and an `abbreviate()` helper, so the SPARQL presets and the synthesis prompt are generated from one definition instead of two drifting string literals. Each preset in `sparql.py` is rewritten to collapse fan-out in an inner `GROUP BY` subquery, guarded so rdflib's phantom group cannot reach an aggregate. `evaluate_presets(ttl)` runs all six and returns a per-preset outcome plus the health fields; `discourse.py` stays a thin HTTP controller over it.

**Tech Stack:** Python 3, rdflib 7.6.0 (via Digital_Humanities' `src.queries.execute_sparql`), pandas, FastAPI (`app.py`), pytest.

**Spec:** `docs/superpowers/specs/2026-10-13-dqi-batch-evaluation-design.md`

## Global Constraints

- The SPARQL engine is **rdflib 7.6.0**, reached through DH's `src.queries.execute_sparql`. `execute_query` never raises for a bad graph or a bad query — it returns a one-row DataFrame with `Error` + `Phase` (`input` / `parse` / `query`), and a genuinely empty DataFrame for a query with no matches. Never return canned rows on failure.
- **Every aggregate must be computed over a row set with exactly one row per counted entity.** This is the invariant the whole plan turns on.
- `aif:` is `http://www.arg.tech/aif#` — never the `arg.dundee.ac.uk` host. `schema:` is **https**, never http.
- Every preset declares each prefix it uses.
- `PRESET_QUERIES` keys are the **full preset names** and are used verbatim as the `results` keys of the batch response.
- Router failures are `{"ok": False, "error": ...}` with HTTP **200** — the convention in `src/routers/discourse.py`. Do not introduce `HTTPException` or 400s.
- Tests import functions directly; `TestClient` is instantiated **inside** the test that needs it.
- Commit only in this repository. End every commit message with `Co-Authored-By: Claude Code <noreply@anthropic.com>`.

## Deviations from the spec (read before starting)

The spec's §3.3 query bodies were designed against the standard, not against rdflib 7.6.0. Every preset was then run on nine graph shapes; three of the spec's shapes are **broken in this rdflib** and are replaced here with shapes that were verified. Transcribing §3.3 faithfully would ship broken queries.

| Spec says | Measured reality | This plan |
|---|---|---|
| §3.3 DQI: aggregate over a wrapper that aggregates over a subquery | rdflib collapses a two-level `SELECT agg { { SELECT agg … } }` to a single row on real data | One collapse subquery inside a single aggregating level. |
| §3.3 Ti: `OPTIONAL { SELECT ?speaker (SAMPLE(?lbl) AS ?speakerName) … }` | `rdflib.plugins.sparql.sparql.AlreadyBound: None` on 5 of 10 graph shapes — the label subquery returns zero rows, rdflib fabricates a group, and joining it to the outer fabricated group collides | The label is pulled into the turn-level collapse with `SAMPLE(?lbl)`; no `OPTIONAL` subquery. |
| §3.3 Jc: per-claim collapse with no guard | One all-unbound junk row on an empty graph | `HAVING (COUNT(?label) > 0)` drops the phantom group. |
| §2 / §8 **D5**: Jc "uses `rdfs:label` with no `PREFIX rdfs:` declared" and "fails to parse" | **Does not reproduce.** rdflib binds a default namespace set including `rdfs`, and `Graph.query()` seeds the query with `graph.namespaces()`. The current Jc returns a row on a Turtle that binds neither — verified with a full-URI `<http://www.w3.org/2000/01/rdf-schema#label>` predicate. | Downgraded from defect to **hygiene**: the declaration is added and a static consistency test pins it, but no test claims a parse failure. |
| §5: "400 from the router" for a missing TTL | `discourse.py` has no 400 anywhere; `api_health_report` returns `{"ok": False, "error": "Empty TTL."}` at 200 | Follow `discourse.py`: 200 + `ok: False`. |
| §3.2: "Add a `_predicate_block()` helper" | — | Implemented as the module constant `_PREDICATE_BLOCK`, generated from `_PREDICATE_LINES`, mirroring `_NAMESPACE_BLOCK` (its neighbour at `builder.py:89`) rather than the function the spec names. Same content, same generate-from-constants rationale; the neighbouring idiom wins. |
| §2 D-defects implying the empty-graph crash is a live bug | The **old** queries never aggregate over a subquery, so they do not raise on an empty graph — verified: all six return rows (not errors) on a one-triple graph | The phantom group is a hazard **introduced by** the new collapse shape. The `COALESCE` + `HAVING` guards are what keep it from biting, and `BARE`/`PERSON_ONLY` tests pin that they stay. |

Two spec sections are followed **exactly as written** even though a plainer implementation suggests itself, so an implementer who reads the spec beside this plan does not think one of them is the plan's error: §5's parse-failure row (`ok: false`, `phase: "parse"`, **no `results` key**) and §3.5's `health_fields(ttl, graph=None)` signature with the graph threaded through from `evaluate_presets` (§3.4's "parses the TTL once").

**One intentional behaviour change**, called out in §3.6 and changed in the docs in the same commit: `Jc` for an un-evidenced claim goes from `0.0` to the claim's own `ex:justificationWeight`. Measured on the real `CANONICAL_BUDGET_TTL`: `Claim_HousingSubsidies` and `Claim_LabFunding` go from `0.0` / `0.0` to `0.95` / `0.82`.

**One addition beyond the spec:** DQI's `?rebuttalCount` becomes `COUNT(DISTINCT ?otherClaim)`. Without `DISTINCT`, the per-claim collapse still cross-joins a claim's weight rows against its rebuttal rows, so a claim with two weights and two rebuttals reports **4** edges where there are **2**. Verified: `DISTINCT` restores the old query's `2` on the same graph.

## Review Focus

Five input classes the spec implies but whose tests no task's title advertises. Each line has its test in the owning task.

1. **A speaker with two `rdfs:label`s, or a claim with two `ex:justificationWeight`s** — the aggregate must not multiply by the extra row. Owning tasks: 3 (DQI), 6 (Ti).
2. **A graph with no claims, no turns and no concepts** — every preset must return an empty frame, not an `Error` row and not an exception. Owning tasks: 3, 4, 5, 6, 7.
3. **A non-numeric `ex:justificationWeight` / `ex:durationSeconds`** — must degrade to `0.0` and keep counting the entity, never raise. Owning tasks: 3, 4, 6.
4. **One preset failing while the others succeed** — the batch must report that preset's failure and still return the rest. Owning task: 9.
5. **The benchmark fallback graph reaching the UI as a real deliberation** — `is_fallback` must be `True` so the caller can label it. Owning task: 9.

---

## File Structure

| File | Responsibility | Change |
|---|---|---|
| `src/core/discourse_graph/ontology.py` | The vocabulary. Names the classes and predicates the metrics join over, and renders an IRI as `prefix:local`. | Modify |
| `src/core/discourse_graph/builder.py` | The synthesis prompt. Generates its namespace **and predicate** blocks from `ontology.py`. | Modify |
| `src/core/discourse_graph/sparql.py` | The six presets + `execute_query` + the new `evaluate_presets`. | Modify |
| `src/core/discourse_graph/invariants.py` | `health_fields` — the presentation adapter for the health panel. | Modify |
| `src/core/discourse_graph/__init__.py` | Package exports. | Modify |
| `src/routers/discourse.py` | HTTP controller. Adds one route. | Modify |
| `tests/test_sparql_batch.py` | Fixtures, preset regressions, batch contract, HTTP contract. | Create |
| `docs/EXPLAINABILITY_GRAPH.md` | The metric dictionary. | Modify |

`tests/test_sparql_batch.py` is built up across Tasks 1–10: Task 1 creates it with the vocabulary tests, Task 3 adds the shared fixtures and helpers every later task uses, and each task after that appends its own tests.

---

## Task 1: Name the metric-bearing vocabulary

**Files:**
- Modify: `src/core/discourse_graph/ontology.py` (after the predicate tuples at lines 111–120)
- Test: `tests/test_sparql_batch.py`

**Interfaces:**
- Consumes: nothing.
- Produces: `JUSTIFICATION_WEIGHT`, `DURATION_SECONDS`, `SPEECH_ACT_CLASS`, `EVIDENCE_CLASS`, `SPEAKER_PREDICATE`, `CONCEPT_CLASS` (all `rdflib.URIRef`); `SPEECH_ACT_PREDICATES: tuple[URIRef, URIRef]`; `abbreviate(iri) -> str`. The already-present `REBUTTAL_PREDICATES`, `RESPONSE_PREDICATES`, `ASSERTION_PREDICATES`, `EVIDENCE_PREDICATES` tuples are used by Task 2 unchanged.

- [ ] **Step 1: Write the failing test**

Add to a new `tests/test_sparql_batch.py`:

```python
"""Regression and contract tests for the discourse-graph preset queries.

The presets in ``sparql.py`` are the operational definitions of the
deliberative-quality metrics. They are pinned here with the exact numbers they
produce on graphs built to the vocabulary in ``ontology.py`` — a metric whose
query is not pinned is a number nobody can audit.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402 — binds engine roots + loads talos_src
from app import talos_src  # noqa: E402,F401

from talos_src.core.discourse_graph import (  # noqa: E402
    PRESET_QUERIES,
    execute_query,
)
from talos_src.core.discourse_graph.ontology import (  # noqa: E402
    CONCEPT_CLASS,
    DURATION_SECONDS,
    EVIDENCE_CLASS,
    JUSTIFICATION_WEIGHT,
    SPEAKER_PREDICATE,
    SPEECH_ACT_CLASS,
    SPEECH_ACT_PREDICATES,
    abbreviate,
)


class TestMetricVocabulary:
    """The names the presets and the prompt both have to agree on."""

    def test_metric_vocabulary_resolves_to_the_ontology_namespaces(self):
        assert str(JUSTIFICATION_WEIGHT) == "http://example.org/ontology/justificationWeight"
        assert str(DURATION_SECONDS) == "http://example.org/ontology/durationSeconds"
        assert str(SPEECH_ACT_CLASS) == "http://example.org/ontology/SpeechAct"
        assert str(EVIDENCE_CLASS) == "http://example.org/ontology/Evidence"
        assert str(SPEAKER_PREDICATE) == "https://schema.org/speaker"
        assert str(CONCEPT_CLASS) == "http://www.w3.org/2004/02/skos/core#Concept"

    def test_speech_act_predicates_are_the_two_the_ti_preset_reads(self):
        assert SPEECH_ACT_PREDICATES == (SPEAKER_PREDICATE, DURATION_SECONDS)

    def test_abbreviate_renders_a_declared_namespace_as_prefix_local(self):
        assert abbreviate(JUSTIFICATION_WEIGHT) == "ex:justificationWeight"
        assert abbreviate(SPEAKER_PREDICATE) == "schema:speaker"
        assert abbreviate(SPEECH_ACT_CLASS) == "ex:SpeechAct"

    def test_abbreviate_leaves_an_undeclared_iri_alone(self):
        from rdflib import URIRef

        stranger = URIRef("http://not-in-prefixes.example/x")
        assert abbreviate(stranger) == "http://not-in-prefixes.example/x"
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `python -m pytest tests/test_sparql_batch.py -v`
Expected: FAIL — `ImportError: cannot import name 'CONCEPT_CLASS' from 'talos_src.core.discourse_graph.ontology'`

- [ ] **Step 3: Add the constants and the helper**

In `src/core/discourse_graph/ontology.py`, immediately after the existing predicate tuples (they end at line 120, after `EVIDENCE_PREDICATES`), add:

```python
# ── Metric-bearing vocabulary ────────────────────────────────────────────────
# The classes and properties the preset queries in `sparql.py` join over. They
# are named once, here, so that the SPARQL and the synthesis prompt are
# generated from one definition rather than two string literals that drift —
# the presets and the prompt are the two halves of the same contract, and a
# prompt that stops naming a predicate makes a metric silently report zero.
JUSTIFICATION_WEIGHT = EX.justificationWeight
DURATION_SECONDS = EX.durationSeconds
SPEECH_ACT_CLASS = EX.SpeechAct
EVIDENCE_CLASS = EX.Evidence
SPEAKER_PREDICATE = SCHEMA.speaker
CONCEPT_CLASS = SKOS.Concept

#: The properties a reified turn carries: who spoke, and for how long.
SPEECH_ACT_PREDICATES = (SPEAKER_PREDICATE, DURATION_SECONDS)


def abbreviate(iri) -> str:
    """Render an IRI as ``prefix:local`` using :data:`PREFIXES`.

    The prompt is generated from these constants, so it needs the same
    short spelling a SPARQL query would use — a prompt that says
    ``<http://example.org/ontology/justificationWeight>`` is one the model
    will paraphrase. An IRI in no declared namespace is returned unchanged
    rather than being silently mangled.
    """
    text = str(iri)
    for prefix, namespace in PREFIXES.items():
        ns = str(namespace)
        if text.startswith(ns):
            return f"{prefix}:{text[len(ns):]}"
    return text
```

- [ ] **Step 4: Run the test to verify it passes**

Run: `python -m pytest tests/test_sparql_batch.py -v`
Expected: PASS — 4 passed

- [ ] **Step 5: Commit**

```bash
git add src/core/discourse_graph/ontology.py tests/test_sparql_batch.py
git commit -m "feat(ontology): name the metric-bearing vocabulary once

The presets in sparql.py and the synthesis prompt in builder.py both have
to agree on ex:justificationWeight, schema:speaker and the rest. They were
two independent sets of string literals, which is how the prompt came to
stop naming them at all.

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

## Task 2: Restore the semantic requirements the presets read

**Files:**
- Modify: `src/core/discourse_graph/builder.py` (lines 89–138)
- Test: `tests/test_sparql_batch.py`

**Interfaces:**
- Consumes: `abbreviate`, `SPEECH_ACT_CLASS`, `SPEECH_ACT_PREDICATES`, `JUSTIFICATION_WEIGHT`, `EVIDENCE_CLASS`, `SPEAKER_PREDICATE`, `ASSERTION_PREDICATES`, `RESPONSE_PREDICATES`, `REBUTTAL_PREDICATES`, `EVIDENCE_PREDICATES`, `CONCEPT_CLASS` from Task 1.
- Produces: `_PREDICATE_BLOCK: str` and a `SYSTEM_PROMPT` that names them. No signature changes — `build_discourse_graph(text, user_id, project_id)` is untouched.

- [ ] **Step 1: Write the failing test**

Append to `tests/test_sparql_batch.py`:

```python
from talos_src.core.discourse_graph.builder import SYSTEM_PROMPT  # noqa: E402


class TestSynthesisPrompt:
    """The prompt is the only description of the graph the metrics need.

    The extraction model cannot read the code, so a requirement the prompt
    omits is a requirement the graph will not satisfy — and the presets then
    report zero rows rather than an error.
    """

    def test_prompt_types_speech_acts_with_the_class_ti_reads(self):
        assert abbreviate(SPEECH_ACT_CLASS) in SYSTEM_PROMPT
        assert "prov:Activity" in SYSTEM_PROMPT

    def test_prompt_names_every_property_the_presets_join_over(self):
        from talos_src.core.discourse_graph.ontology import (
            ASSERTION_PREDICATES,
            EVIDENCE_PREDICATES,
            RESPONSE_PREDICATES,
        )

        required = (
            JUSTIFICATION_WEIGHT,
            SPEAKER_PREDICATE,
            SPEECH_ACT_CLASS,
            CONCEPT_CLASS,
            *SPEECH_ACT_PREDICATES,
            *ASSERTION_PREDICATES,
            *RESPONSE_PREDICATES,
            EVIDENCE_PREDICATES[0],
        )
        missing = [abbreviate(iri) for iri in required
                   if abbreviate(iri) not in SYSTEM_PROMPT]
        assert not missing, f"prompt never names {missing}"

    def test_prompt_states_the_weight_range_the_range_claim_depends_on(self):
        assert "0" in SYSTEM_PROMPT and "1" in SYSTEM_PROMPT
        assert "xsd:float" in SYSTEM_PROMPT

    def test_prompt_types_evidence_so_it_is_not_an_anonymous_node(self):
        """Jc joins on the weight, but a reader of the graph needs the class."""
        assert abbreviate(EVIDENCE_CLASS) in SYSTEM_PROMPT
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `python -m pytest tests/test_sparql_batch.py::TestSynthesisPrompt -v`
Expected: FAIL — `test_prompt_types_speech_acts_with_the_class_ti_reads` fails on `ex:SpeechAct` (the prompt says `prov:Activity`), and `test_prompt_names_every_property_the_presets_join_over` fails listing all nine.

- [ ] **Step 3: Generate the predicate block and rewrite the prompt**

In `src/core/discourse_graph/builder.py`, replace the `_NAMESPACE_BLOCK` block (lines 89–100) with the namespace block **plus** a predicate block. Keep the existing comment on `_NAMESPACE_BLOCK` verbatim and add:

```python
#: The property block, generated from the metric vocabulary for the same reason
#: as the namespace block above. Every one of these is read by a preset, and a
#: prompt that stops naming one does not break loudly — the metric reports zero
#: rows over a graph that simply never used the predicate.
_PREDICATE_LINES = (
    (ASSERTION_PREDICATES[0], "Person -> the Position it puts forward"),
    (RESPONSE_PREDICATES[0], "Position -> the Issue it answers"),
    (REBUTTAL_PREDICATES[0], "Position -> the Position it attacks, directed"),
    (JUSTIFICATION_WEIGHT, "xsd:float in [0,1] on every Position and Evidence"),
    (SPEECH_ACT_CLASS, "one utterance by one speaker (xsd:float seconds via "
                       f"{abbreviate(DURATION_SECONDS)})"),
    (SPEAKER_PREDICATE, "ex:SpeechAct -> the schema:Person who spoke"),
    (EVIDENCE_PREDICATES[0], "Position -> the Evidence node supporting it"),
    (CONCEPT_CLASS, "a topic, linked with skos:related so it has neighbours"),
)

_PREDICATE_BLOCK = "\n".join(
    f"  {abbreviate(iri):22s} {description}"
    for iri, description in _PREDICATE_LINES
)
```

Then replace `SYSTEM_PROMPT` (lines 105–138) with:

```python
SYSTEM_PROMPT = (
    "Extract the deliberation into an IBIS/AIF/SKOS knowledge graph.\n"
    "\n"
    "Use exactly these namespace declarations. They are load-bearing: the\n"
    "SPARQL presets, the canvas and the analytics all match on them, so any\n"
    "other spelling of the same vocabulary is a different node.\n"
    f"{_NAMESPACE_BLOCK}\n"
    "\n"
    "In particular aif: is <http://www.arg.tech/aif#>, never the\n"
    "arg.dundee.ac.uk host, and schema: is https, never http.\n"
    "\n"
    "Type every node with the classes below. Do not invent local classes\n"
    "such as ex:Argument — an argument IS an ibis:Position, and a node typed\n"
    "any other way is invisible to the conflict metrics and the canvas.\n"
    "  ibis:Issue           the question under deliberation\n"
    "  ibis:Position        a claim or argument (also type it aif:I-node)\n"
    "  skos:Concept         a topic a claim is about\n"
    "  schema:Person        a speaker\n"
    "  ex:Evidence          a document, audit or datum a claim rests on\n"
    "  ex:SpeechAct         one utterance by one speaker — also type it\n"
    "                       prov:Activity, the superclass the analytics read\n"
    "\n"
    "Link the graph with these properties. Every one is read by a metric, so a\n"
    "graph that omits one does not fail loudly — the metric reports zero:\n"
    f"{_PREDICATE_BLOCK}\n"
    "\n"
    "Requirements the metrics above depend on:\n"
    "  - Reify the speech, do not just attribute the claim. Every utterance\n"
    "    becomes its own ex:SpeechAct node with a schema:speaker and an\n"
    "    ex:durationSeconds, because floor time is measured per turn, not\n"
    "    per speaker.\n"
    "  - Every schema:Person gets at least one ex:SpeechAct and every\n"
    "    ibis:Position is asserted by exactly one speaker.\n"
    "  - Weigh every Position and every Evidence with an\n"
    "    ex:justificationWeight as an xsd:float between 0 and 1. A claim\n"
    "    without a weight scores zero rather than being dropped.\n"
    "  - Bind evidence with schema:isBasedOn from the Position to the\n"
    "    supporting ex:Evidence node. Evidence carries its own weight.\n"
    "  - Link every Position to the Issue it answers with ibis:respondsTo;\n"
    "    an unlinked Position is invisible to node divergence.\n"
    "  - Link claims to their skos:Concept topics with skos:related so the\n"
    "    concept has neighbours; an unlinked concept has zero centrality.\n"
    "\n"
    "Invariants, all of which must hold:\n"
    "  I.   Every node is reachable from every other — one connected\n"
    "       component, no orphans.\n"
    "  II.  No phatic noise (greetings, thanks, filler) as nodes.\n"
    "  III. Rebuttals are directed: ibis:rebuts/aif:conflicts point from the\n"
    "       disagreeing position to the one it attacks, never both ways.\n"
    "  IV.  rdfs:label is 3-7 words on every node; a 3-word floor applies to\n"
    "       ibis:Issue and ibis:Position only. aif:claimText holds the\n"
    "       verbatim wording, unsummarized.\n"
    "  V.   Every IRI lives in a namespace above, with a non-empty local name\n"
    "       and no whitespace in it.\n"
    "\n"
    "Return a JSON object whose 'ttl' field holds the Turtle RDF document."
)
```

Add the imports the new constants need to the top of `builder.py`, next to the existing `from .ontology import ...` line:

```python
from .ontology import (  # noqa: F401 — PREFIXES is used by _NAMESPACE_BLOCK
    ASSERTION_PREDICATES,
    CONCEPT_CLASS,
    DURATION_SECONDS,
    EVIDENCE_PREDICATES,
    JUSTIFICATION_WEIGHT,
    PREFIXES,
    REBUTTAL_PREDICATES,
    RESPONSE_PREDICATES,
    SPEAKER_PREDICATE,
    SPEECH_ACT_CLASS,
    abbreviate,
)
```

Keep whatever else the file already imports from `.ontology` in the same statement rather than adding a second import block.

**Invariant I stays prompt guidance only.** Do not add a graph-mutating repair pass; `build_discourse_graph`'s fallback path and `verify_invariants`' report-don't-repair contract are unchanged.

- [ ] **Step 4: Run the test to verify it passes**

Run: `python -m pytest tests/test_sparql_batch.py -v`
Expected: PASS — 8 passed

- [ ] **Step 5: Commit**

```bash
git add src/core/discourse_graph/builder.py tests/test_sparql_batch.py
git commit -m "feat(builder): restore the semantic requirements the presets read

The prompt typed speech acts only as prov:Activity and named no properties
at all, so Ti's '?turn a ex:SpeechAct' matched nothing and Jc's evidence
join had nothing to bind. The predicate block is now generated from the
ontology constants the way the namespace block already was.

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

## Task 3: Stop the DQI aggregates fanning out

**Files:**
- Modify: `src/core/discourse_graph/sparql.py` (lines 78–101, the `Discourse Quality Index (DQI)` entry)
- Test: `tests/test_sparql_batch.py`

**Interfaces:**
- Consumes: the shared fixtures added in this task.
- Produces: `DELIBERATION_TTL`, `FANOUT_TTL`, `MULTI_LABEL_TTL`, `BARE_TTL`, `PERSON_ONLY_TTL`, and the helpers `_rows(preset, ttl)` / `_by_local(rows, column)` — every later query task uses them. The DQI result columns become `speaker, totalClaims, meanJustification, rebuttalCount, rebuttingClaims, compositeDQI`.

- [ ] **Step 1: Add the shared fixtures and helpers, and write the failing tests**

Append to `tests/test_sparql_batch.py`:

```python
# ── fixtures ─────────────────────────────────────────────────────────────────
_TURTLE_PREFIX = """@prefix ex: <http://example.org/ontology/> .
@prefix ibis: <http://purl.org/ibis#> .
@prefix aif: <http://www.arg.tech/aif#> .
@prefix skos: <http://www.w3.org/2004/02/skos/core#> .
@prefix schema: <https://schema.org/> .
@prefix prov: <http://www.w3.org/ns/prov#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
"""

#: A complete deliberation: one issue, three speakers with one turn each, three
#: claims of which two rebut each other, one piece of evidence, two concepts.
DELIBERATION_TTL = _TURTLE_PREFIX + """
ex:Issue_Surplus a ibis:Issue ; rdfs:label "Surplus Budget Allocation" .

ex:Speaker_Alex a schema:Person ; rdfs:label "Representative Alex" .
ex:Speaker_Maria a schema:Person ; rdfs:label "Representative Maria" .
ex:Speaker_Tom a schema:Person ; rdfs:label "Representative Tom" .

ex:Claim_Labs a ibis:Position ; rdfs:label "Fund the labs" ;
    ex:justificationWeight "0.8"^^xsd:float ;
    ibis:respondsTo ex:Issue_Surplus ;
    ibis:rebuts ex:Claim_Housing ;
    schema:isBasedOn ex:Evidence_CostAudit .

ex:Evidence_CostAudit a ex:Evidence ; rdfs:label "Cost audit" ;
    ex:justificationWeight "0.7"^^xsd:float .

ex:Claim_Housing a ibis:Position ; rdfs:label "Housing subsidies" ;
    ex:justificationWeight "0.6"^^xsd:float ;
    ibis:respondsTo ex:Issue_Surplus ;
    ibis:rebuts ex:Claim_Labs .

ex:Claim_Transit a ibis:Position ; rdfs:label "Transit expansion" ;
    ex:justificationWeight "0.5"^^xsd:float ;
    ibis:respondsTo ex:Issue_Surplus .

ex:Speaker_Alex ibis:asserts ex:Claim_Labs .
ex:Speaker_Maria ibis:asserts ex:Claim_Housing .
ex:Speaker_Tom ibis:asserts ex:Claim_Transit .

ex:Turn_Maria a ex:SpeechAct ; schema:speaker ex:Speaker_Maria ;
    ex:durationSeconds "90"^^xsd:float .
ex:Turn_Alex a ex:SpeechAct ; schema:speaker ex:Speaker_Alex ;
    ex:durationSeconds "60"^^xsd:float .
ex:Turn_Tom a ex:SpeechAct ; schema:speaker ex:Speaker_Tom ;
    ex:durationSeconds "30"^^xsd:float .

ex:Concept_Housing a skos:Concept ; rdfs:label "Housing" ;
    skos:related ex:Concept_Labs, ex:Concept_Transit .
ex:Concept_Labs a skos:Concept ; rdfs:label "Labs" .
"""

#: One speaker, one claim carrying TWO weights and TWO rebuttals, plus a second
#: claim. Every per-claim aggregate over the raw join is doubled here.
FANOUT_TTL = _TURTLE_PREFIX + """
ex:S1 a schema:Person ; rdfs:label "Speaker One" ; ibis:asserts ex:C1, ex:C2 .
ex:C1 a ibis:Position ;
    ex:justificationWeight "0.4"^^xsd:float, "0.8"^^xsd:float ;
    ibis:rebuts ex:X1, ex:X2 .
ex:C2 a ibis:Position ; ex:justificationWeight "0.3"^^xsd:float .
ex:X1 a ibis:Position ; ibis:rebuts ex:X0 .
ex:X2 a ibis:Position ; ibis:rebuts ex:X0 .
ex:X0 a ibis:Position .
"""

#: One speaker with TWO labels and two turns. The label join doubles both the
#: turn count and the floor time if it is not collapsed to one row per turn.
MULTI_LABEL_TTL = _TURTLE_PREFIX + """
ex:S1 a schema:Person ; rdfs:label "Speaker One" ; rdfs:label "S. One" .
ex:T1 a ex:SpeechAct ; schema:speaker ex:S1 ; ex:durationSeconds "45"^^xsd:integer .
ex:T2 a ex:SpeechAct ; schema:speaker ex:S1 ; ex:durationSeconds "60"^^xsd:integer .
"""

#: A non-numeric weight and a non-numeric duration on an otherwise real graph.
NON_NUMERIC_TTL = _TURTLE_PREFIX + """
ex:S1 a schema:Person ; rdfs:label "Speaker One" ; ibis:asserts ex:C1 .
ex:C1 a ibis:Position ; rdfs:label "One" ; ex:justificationWeight "not-a-number" .
ex:T1 a ex:SpeechAct ; schema:speaker ex:S1 ; ex:durationSeconds "oops" .
"""

#: No claims, no turns, no concepts — the shape a failed extraction leaves.
BARE_TTL = _TURTLE_PREFIX + "\nex:Nothing a ibis:Issue .\n"

#: A speaker and nothing else. Every aggregate's row source is empty.
PERSON_ONLY_TTL = _TURTLE_PREFIX + '''
ex:S1 a schema:Person ; rdfs:label "Speaker One" .
'''


def _rows(preset: str, ttl: str) -> list:
    """Run one preset and return its rows as dicts, failing on an Error row.

    The engine reports failures as an ``Error`` + ``Phase`` row rather than
    raising, so a test that ignored that would read a crash as zero rows.
    """
    df = execute_query(ttl, PRESET_QUERIES[preset])
    assert "Error" not in df.columns, (
        f"{preset} errored on {ttl[:40]!r}: {df.iloc[0].to_dict()}")
    return df.fillna("").to_dict("records")


def _by_local(rows: list, column: str) -> dict:
    """Index rows by the local name of a URI-valued column."""
    return {str(row[column]).rsplit("/", 1)[-1]: row for row in rows}


DQI = "Discourse Quality Index (DQI)"


class TestDiscourseQualityIndex:
    def test_dqi_reports_justification_and_engagement_per_speaker(self):
        rows = _by_local(_rows(DQI, DELIBERATION_TTL), "speaker")
        assert set(rows) == {"Speaker_Alex", "Speaker_Maria", "Speaker_Tom"}

        alex = rows["Speaker_Alex"]
        assert int(alex["totalClaims"]) == 1
        assert float(alex["meanJustification"]) == pytest.approx(0.8)
        assert int(alex["rebuttalCount"]) == 1
        assert int(alex["rebuttingClaims"]) == 1
        assert float(alex["compositeDQI"]) == pytest.approx(0.9)

        tom = rows["Speaker_Tom"]
        assert int(tom["rebuttalCount"]) == 0
        assert int(tom["rebuttingClaims"]) == 0
        assert float(tom["compositeDQI"]) == pytest.approx(0.25)

    def test_dqi_does_not_multiply_a_claim_by_its_weights_and_rebuttals(self):
        rows = _rows(DQI, FANOUT_TTL)
        assert len(rows) == 1
        row = rows[0]
        assert int(row["totalClaims"]) == 2
        assert float(row["meanJustification"]) == pytest.approx(0.55)
        assert int(row["rebuttalCount"]) == 2
        assert int(row["rebuttingClaims"]) == 1
        assert float(row["compositeDQI"]) == pytest.approx(0.525)

    def test_dqi_stays_within_its_documented_range(self):
        for ttl in (DELIBERATION_TTL, FANOUT_TTL, MULTI_LABEL_TTL,
                    NON_NUMERIC_TTL, PERSON_ONLY_TTL):
            for row in _rows(DQI, ttl):
                assert 0.0 <= float(row["compositeDQI"]) <= 1.0

    def test_dqi_treats_a_non_numeric_weight_as_zero_without_dropping_the_claim(self):
        rows = _rows(DQI, NON_NUMERIC_TTL)
        assert len(rows) == 1
        assert int(rows[0]["totalClaims"]) == 1
        assert float(rows[0]["meanJustification"]) == pytest.approx(0.0)
        assert float(rows[0]["compositeDQI"]) == pytest.approx(0.0)

    def test_dqi_returns_no_rows_rather_than_raising_on_an_empty_graph(self):
        assert _rows(DQI, BARE_TTL) == []
        assert _rows(DQI, PERSON_ONLY_TTL) == []
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `python -m pytest tests/test_sparql_batch.py::TestDiscourseQualityIndex -v`
Expected: FAIL — `KeyError: 'rebuttingClaims'` on the first two, and the range test fails with `compositeDQI` of `1.175` on `FANOUT_TTL`.

- [ ] **Step 3: Rewrite the DQI preset**

In `src/core/discourse_graph/sparql.py`, replace the value of `"Discourse Quality Index (DQI)"` (lines 78–101) with:

```python
    "Discourse Quality Index (DQI)": """PREFIX ex: <http://example.org/ontology/>
PREFIX ibis: <http://purl.org/ibis#>
PREFIX aif: <http://www.arg.tech/aif#>
PREFIX schema: <https://schema.org/>
PREFIX xsd: <http://www.w3.org/2001/XMLSchema#>

SELECT ?speaker
       (COUNT(?claim) AS ?totalClaims)
       (AVG(COALESCE(?claimWeight, 0.0e0)) AS ?meanJustification)
       (SUM(COALESCE(?rebuttalEdges, 0)) AS ?rebuttalCount)
       (SUM(IF(COALESCE(?rebuttalEdges, 0) > 0, 1, 0)) AS ?rebuttingClaims)
       (xsd:float(0.5 * AVG(COALESCE(?claimWeight, 0.0e0))
        + 0.5 * (SUM(IF(COALESCE(?rebuttalEdges, 0) > 0, 1, 0)) / COUNT(?claim)))
        AS ?compositeDQI)
WHERE {
    {
        SELECT ?speaker ?claim
               (MAX(COALESCE(xsd:float(?w), 0.0)) AS ?claimWeight)
               (COUNT(DISTINCT ?otherClaim) AS ?rebuttalEdges)
        WHERE {
            ?speaker a schema:Person ;
                     ibis:asserts ?claim .
            ?claim a ibis:Position .
            OPTIONAL { ?claim ex:justificationWeight ?w . }
            OPTIONAL { ?claim (ibis:rebuts|aif:conflicts) ?otherClaim . }
        }
        GROUP BY ?speaker ?claim
    }
}
GROUP BY ?speaker
HAVING (COUNT(?claim) > 0)
ORDER BY DESC(?compositeDQI)""",
```

Three things in that text are load-bearing and must not be "simplified" away:

- the inner `GROUP BY ?speaker ?claim` subquery — it is what gives every outer aggregate exactly one row per claim, and therefore what stops `AVG(?claimWeight)` from averaging a claim's weights once per rebuttal;
- `COALESCE` **inside every aggregate argument** — when a subquery returns zero rows rdflib synthesises one all-unbound group, and an aggregate that touches an unbound variable produces a `SPARQLTypeError` value that `Sum.update` turns into `AttributeError`. `HAVING` alone does not prevent this: rdflib evaluates the projection before applying it;
- `COUNT(DISTINCT ?otherClaim)` — without `DISTINCT`, a claim's two weight rows cross-join its two rebuttal rows and the edge count doubles.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `python -m pytest tests/test_sparql_batch.py -v`
Expected: PASS — 13 passed

- [ ] **Step 5: Commit**

```bash
git add src/core/discourse_graph/sparql.py tests/test_sparql_batch.py
git commit -m "fix(sparql): stop the DQI aggregates fanning out

The old query joined weights and rebuttals in one flat BGP, so a claim with
two weights and two rebuttals contributed four rows and SUM(weight) counted
its weight four times. A speaker's mean justification could exceed 1.0 and
the composite is documented as a [0,1] score.

Every aggregate now reads a collapse subquery holding one row per
(speaker, claim). The COALESCE guards and HAVING are what keep rdflib's
synthetic group for an empty subquery out of the aggregates.

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

## Task 4: Fall Jc back to the claim's own weight

**Files:**
- Modify: `src/core/discourse_graph/sparql.py` (lines 103–124, the `Claim Justification Score (Jc)` entry)
- Test: `tests/test_sparql_batch.py`

**Interfaces:**
- Consumes: `_rows`, `_by_local`, the fixtures from Task 3.
- Produces: Jc result columns `claim, labelSample, evidenceCount, directWeight, evidenceWeight, rawJustification, boundedJustificationScore`.

- [ ] **Step 1: Write the failing tests**

```python
JC = "Claim Justification Score (Jc)"


class TestClaimJustificationScore:
    def test_jc_uses_evidence_weights_when_a_claim_has_evidence(self):
        rows = _by_local(_rows(JC, DELIBERATION_TTL), "claim")
        labs = rows["Claim_Labs"]
        assert int(labs["evidenceCount"]) == 1
        assert float(labs["directWeight"]) == pytest.approx(0.8)
        assert float(labs["evidenceWeight"]) == pytest.approx(0.7)
        assert float(labs["rawJustification"]) == pytest.approx(0.7)
        assert float(labs["boundedJustificationScore"]) == pytest.approx(0.7)

    def test_jc_falls_back_to_the_claims_own_weight_without_evidence(self):
        rows = _by_local(_rows(JC, DELIBERATION_TTL), "claim")
        housing = rows["Claim_Housing"]
        assert int(housing["evidenceCount"]) == 0
        assert float(housing["evidenceWeight"]) == pytest.approx(0.0)
        assert float(housing["directWeight"]) == pytest.approx(0.6)
        assert float(housing["boundedJustificationScore"]) == pytest.approx(0.6)
        assert float(rows["Claim_Transit"]["boundedJustificationScore"]) == pytest.approx(0.5)

    def test_jc_bounds_an_over_justified_claim_at_one(self):
        ttl = _TURTLE_PREFIX + """
        ex:C1 a ibis:Position ; rdfs:label "One" ;
            ex:justificationWeight "0.9"^^xsd:float ;
            schema:isBasedOn ex:E1, ex:E2 .
        ex:E1 a ex:Evidence ; ex:justificationWeight "0.9"^^xsd:float .
        ex:E2 a ex:Evidence ; ex:justificationWeight "0.9"^^xsd:float .
        """
        row = _rows(JC, ttl)[0]
        assert float(row["rawJustification"]) == pytest.approx(1.8)
        assert float(row["boundedJustificationScore"]) == pytest.approx(1.0)

    def test_jc_returns_no_rows_rather_than_raising_on_an_empty_graph(self):
        assert _rows(JC, BARE_TTL) == []
        assert _rows(JC, PERSON_ONLY_TTL) == []

    def test_jc_degrades_a_non_numeric_weight_to_zero(self):
        row = _rows(JC, NON_NUMERIC_TTL)[0]
        assert float(row["directWeight"]) == pytest.approx(0.0)
        assert float(row["boundedJustificationScore"]) == pytest.approx(0.0)

    def test_jc_falls_back_when_evidence_carries_no_weight(self):
        """An unweighted evidence node is not evidence for scoring purposes.

        The evidence subquery joins on `ex:justificationWeight`, so a node
        without one contributes no row at all — the claim falls back to its
        own weight rather than to zero, which is the third branch of the
        policy the spec fixes.
        """
        ttl = _TURTLE_PREFIX + """
        ex:C1 a ibis:Position ; rdfs:label "One" ;
            ex:justificationWeight "0.4"^^xsd:float ;
            schema:isBasedOn ex:E1 .
        ex:E1 a ex:Evidence ; rdfs:label "An unweighted document" .
        """
        row = _rows(JC, ttl)[0]
        assert int(row["evidenceCount"]) == 0
        assert float(row["directWeight"]) == pytest.approx(0.4)
        assert float(row["boundedJustificationScore"]) == pytest.approx(0.4)
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `python -m pytest tests/test_sparql_batch.py::TestClaimJustificationScore -v`
Expected: FAIL — `KeyError: 'directWeight'`, and the fallback test sees `0.0` where it expects `0.6`.

- [ ] **Step 3: Rewrite the Jc preset**

Replace the value of `"Claim Justification Score (Jc)"` (lines 103–124) with:

```python
    "Claim Justification Score (Jc)": """PREFIX ex: <http://example.org/ontology/>
PREFIX ibis: <http://purl.org/ibis#>
PREFIX schema: <https://schema.org/>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
PREFIX xsd: <http://www.w3.org/2001/XMLSchema#>

SELECT ?claim ?labelSample ?evidenceCount ?directWeight ?evidenceWeight
       ?rawJustification ?boundedJustificationScore
WHERE {
    {
        SELECT ?claim
               (SAMPLE(?label) AS ?labelSample)
               (MAX(COALESCE(xsd:float(?dw), 0.0)) AS ?directWeight)
        WHERE {
            ?claim a ibis:Position ;
                   rdfs:label ?label .
            OPTIONAL { ?claim ex:justificationWeight ?dw . }
        }
        GROUP BY ?claim
        HAVING (COUNT(?label) > 0)
    }
    OPTIONAL {
        SELECT ?claim
               (COUNT(DISTINCT ?evidence) AS ?rawEvidenceCount)
               (SUM(COALESCE(xsd:float(?ew), 0.0)) AS ?rawEvidenceWeight)
        WHERE {
            ?claim (schema:isBasedOn|schema:mentions) ?evidence .
            ?evidence ex:justificationWeight ?ew .
        }
        GROUP BY ?claim
    }
    BIND(COALESCE(?rawEvidenceCount, 0) AS ?evidenceCount)
    BIND(COALESCE(?rawEvidenceWeight, 0.0) AS ?evidenceWeight)
    BIND(IF(?evidenceCount > 0, ?evidenceWeight, ?directWeight) AS ?rawJustification)
    BIND(IF(?rawJustification > 1.0, 1.0, ?rawJustification) AS ?boundedJustificationScore)
}
ORDER BY DESC(?boundedJustificationScore)""",
```

Note the policy this encodes, which is the spec's chosen option: **evidence when there is evidence, the claim's own weight when there is not.** `MAX` over the claim's weights means a claim with two weights uses the stronger one rather than their sum. `HAVING (COUNT(?label) > 0)` drops the all-unbound row rdflib synthesises for a claim-less graph — without it, an empty graph yields one junk row.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `python -m pytest tests/test_sparql_batch.py -v`
Expected: PASS — 19 passed

- [ ] **Step 5: Commit**

```bash
git add src/core/discourse_graph/sparql.py tests/test_sparql_batch.py
git commit -m "fix(sparql): fall Jc back to the claim's own weight

A claim nobody attached evidence to scored 0.0, which conflates 'poorly
justified' with 'the extractor did not bind evidence'. The claim's own
ex:justificationWeight is the signal that survives; evidence overrides it
when present. directWeight and evidenceWeight are both in the result so the
branch taken is visible rather than inferred.

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

## Task 5: Count only real neighbours in hub centrality

**Files:**
- Modify: `src/core/discourse_graph/sparql.py` (lines 64–76, the `Hub Centrality (W_hub)` entry)
- Test: `tests/test_sparql_batch.py`

**Interfaces:**
- Consumes: `_rows`, `_by_local`, the fixtures from Task 3.
- Produces: `concept, conceptLabel, degreeCentrality`.

- [ ] **Step 1: Write the failing tests**

```python
HUB = "Hub Centrality (W_hub)"


class TestHubCentrality:
    def test_hub_counts_neighbours_not_the_type_and_label_triples(self):
        rows = _by_local(_rows(HUB, DELIBERATION_TTL), "concept")
        assert float(rows["Concept_Housing"]["degreeCentrality"]) == 2.0
        assert float(rows["Concept_Labs"]["degreeCentrality"]) == 1.0

    def test_hub_counts_a_neighbour_once_however_many_predicates_link_it(self):
        """`skos:related ex:C2, ex:C2` is one triple; `skos:broader` adds a second."""
        ttl = _TURTLE_PREFIX + """
        ex:C1 a skos:Concept ; rdfs:label "One" ;
            skos:related ex:C2, ex:C2 ; skos:broader ex:C2 .
        ex:C2 a skos:Concept ; rdfs:label "Two" .
        """
        rows = _by_local(_rows(HUB, ttl), "concept")
        assert set(rows) == {"C1", "C2"}
        assert float(rows["C1"]["degreeCentrality"]) == 1.0
        assert float(rows["C2"]["degreeCentrality"]) == 1.0

    def test_hub_returns_no_rows_on_a_graph_without_concepts(self):
        for ttl in (BARE_TTL, PERSON_ONLY_TTL, NON_NUMERIC_TTL):
            assert _rows(HUB, ttl) == []
        assert _rows(HUB, DELIBERATION_TTL)
```

Note the second test indexes by concept rather than by row position: `ORDER BY DESC(?degreeCentrality)` leaves ties unordered, so `rows[0]` is not stable. Both concepts are `1.0` here, and asserting on a position would pass or fail at rdflib's whim.
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `python -m pytest tests/test_sparql_batch.py::TestHubCentrality -v`
Expected: FAIL — `Concept_Housing` reports `4.0` and `Concept_Labs` `3.0`. The old query counts the `rdf:type` triple and the `rdfs:label` triple as neighbours.

- [ ] **Step 3: Rewrite the Hub preset**

Replace the value of `"Hub Centrality (W_hub)"` (lines 64–76) with:

```python
    "Hub Centrality (W_hub)": """PREFIX skos: <http://www.w3.org/2004/02/skos/core#>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>

SELECT ?concept ?conceptLabel (COUNT(DISTINCT ?neighbour) AS ?degreeCentrality)
WHERE {
  ?concept a skos:Concept ;
           rdfs:label ?conceptLabel .
  { ?concept ?p ?neighbour . FILTER(?p NOT IN (rdf:type, rdfs:label)) }
  UNION
  { ?neighbour ?p2 ?concept . FILTER(?p2 NOT IN (rdf:type, rdfs:label)) }
}
GROUP BY ?concept ?conceptLabel
ORDER BY DESC(?degreeCentrality)""",
```

Two corrections: `rdf:type` and `rdfs:label` are not neighbours, and `DISTINCT` means a concept related to the same neighbour by two predicates counts once. Without either, centrality ranks concepts partly by how many classes and labels they happen to carry.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `python -m pytest tests/test_sparql_batch.py -v`
Expected: PASS — 22 passed

- [ ] **Step 5: Commit**

```bash
git add src/core/discourse_graph/sparql.py tests/test_sparql_batch.py
git commit -m "fix(sparql): count only real neighbours in hub centrality

COUNT(?connected) over an unfiltered UNION counted each concept's own
rdf:type and rdfs:label triple, so every concept scored at least 2 before
any topical edge was considered. Both directions are still counted; the
neighbours are now distinct and exclude the structural predicates.

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

## Task 6: Stop Ti fanning out on repeated speaker labels

**Files:**
- Modify: `src/core/discourse_graph/sparql.py` (lines 155–176, the `Procedural Floor Time Distribution (Ti)` entry)
- Test: `tests/test_sparql_batch.py`

**Interfaces:**
- Consumes: `_rows`, `_by_local`, the fixtures from Task 3.
- Produces: `speaker, speakerName, totalFloorTimeSeconds, turnCount`.

- [ ] **Step 1: Write the failing tests**

```python
TI = "Procedural Floor Time Distribution (Ti)"


class TestProceduralFloorTime:
    def test_ti_sums_each_speakers_turn_seconds(self):
        rows = _by_local(_rows(TI, DELIBERATION_TTL), "speaker")
        assert set(rows) == {"Speaker_Alex", "Speaker_Maria", "Speaker_Tom"}
        assert float(rows["Speaker_Maria"]["totalFloorTimeSeconds"]) == pytest.approx(90.0)
        assert float(rows["Speaker_Alex"]["totalFloorTimeSeconds"]) == pytest.approx(60.0)
        assert float(rows["Speaker_Tom"]["totalFloorTimeSeconds"]) == pytest.approx(30.0)
        assert int(rows["Speaker_Maria"]["turnCount"]) == 1
        assert rows["Speaker_Maria"]["speakerName"] == "Representative Maria"

    def test_ti_does_not_multiply_turns_by_the_speakers_labels(self):
        rows = _rows(TI, MULTI_LABEL_TTL)
        assert len(rows) == 1
        assert float(rows[0]["totalFloorTimeSeconds"]) == pytest.approx(105.0)
        assert int(rows[0]["turnCount"]) == 2
        assert rows[0]["speakerName"] in {"Speaker One", "S. One"}

    def test_ti_counts_a_turn_with_an_unusable_duration_but_adds_no_time(self):
        rows = _rows(TI, NON_NUMERIC_TTL)
        assert len(rows) == 1
        assert float(rows[0]["totalFloorTimeSeconds"]) == pytest.approx(0.0)
        assert int(rows[0]["turnCount"]) == 1

    def test_ti_returns_no_rows_rather_than_raising_without_turns(self):
        assert _rows(TI, BARE_TTL) == []
        assert _rows(TI, PERSON_ONLY_TTL) == []
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `python -m pytest tests/test_sparql_batch.py::TestProceduralFloorTime -v`
Expected: FAIL — `MULTI_LABEL_TTL` reports `210.0` seconds over `4` turns instead of `105.0` over `2`.

- [ ] **Step 3: Rewrite the Ti preset**

Replace the value of `"Procedural Floor Time Distribution (Ti)"` (lines 155–176) with:

```python
    "Procedural Floor Time Distribution (Ti)": """PREFIX ex: <http://example.org/ontology/>
PREFIX schema: <https://schema.org/>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
PREFIX xsd: <http://www.w3.org/2001/XMLSchema#>

SELECT ?speaker
       (SAMPLE(?turnSpeakerName) AS ?speakerName)
       (SUM(COALESCE(?turnDuration, 0.0)) AS ?totalFloorTimeSeconds)
       (COUNT(?turn) AS ?turnCount)
WHERE {
    {
        SELECT ?speaker ?turn
               (MAX(COALESCE(xsd:float(?d), 0.0)) AS ?turnDuration)
               (SAMPLE(?lbl) AS ?turnSpeakerName)
        WHERE {
            ?turn a ex:SpeechAct ;
                  schema:speaker ?speaker ;
                  ex:durationSeconds ?d .
            OPTIONAL { ?speaker rdfs:label ?lbl . }
        }
        GROUP BY ?speaker ?turn
    }
}
GROUP BY ?speaker
HAVING (COUNT(?turn) > 0)
ORDER BY DESC(?totalFloorTimeSeconds)""",
```

The label is pulled into the turn-level collapse rather than joined in a second subquery. Two reasons, both measured: `SAMPLE` gives one row per turn no matter how many labels the speaker carries, and a separate `OPTIONAL { SELECT … GROUP BY ?speaker }` label subquery raises `rdflib.plugins.sparql.sparql.AlreadyBound` on graphs where no speaker is labelled — rdflib fabricates a group for it and joining that to the outer subquery's own fabricated group collides. `MAX` over the durations means a turn carrying two `ex:durationSeconds` values takes the longer one rather than their sum.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `python -m pytest tests/test_sparql_batch.py -v`
Expected: PASS — 26 passed

- [ ] **Step 5: Commit**

```bash
git add src/core/discourse_graph/sparql.py tests/test_sparql_batch.py
git commit -m "fix(sparql): stop Ti fanning out on repeated speaker labels

The OPTIONAL label join sat beside the turn join in one BGP, so a speaker
with two rdfs:label triples contributed two rows per turn and both the
floor time and the turn count doubled. Floor time is the input to
procedural equality, which is a [0,1] score, so the doubling was not
cosmetic.

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

## Task 7: Drop the unbound faction column, and pin all six presets

**Files:**
- Modify: `src/core/discourse_graph/sparql.py` (lines 47–62, the `Node Divergence (D_nd)` entry)
- Test: `tests/test_sparql_batch.py`

**Interfaces:**
- Consumes: `_rows`, `_by_local`, the fixtures from Task 3.
- Produces: `issueLabel, pos1Label, pos2Label` — three columns, not four. The cross-cutting `TestEveryPreset` class is the last thing added to the test file by a query task.

- [ ] **Step 1: Write the failing tests**

```python
DND = "Node Divergence (D_nd)"


class TestNodeDivergence:
    def test_dnd_returns_each_directed_rebuttal_between_positions_on_an_issue(self):
        rows = _rows(DND, DELIBERATION_TTL)
        assert len(rows) == 2
        pairs = {(r["pos1Label"], r["pos2Label"]) for r in rows}
        assert pairs == {("Fund the labs", "Housing subsidies"),
                         ("Housing subsidies", "Fund the labs")}
        assert all(r["issueLabel"] == "Surplus Budget Allocation" for r in rows)

    def test_dnd_projects_no_column_it_never_binds(self):
        df = execute_query(DELIBERATION_TTL, PRESET_QUERIES[DND])
        assert list(df.columns) == ["issueLabel", "pos1Label", "pos2Label"]

    def test_dnd_returns_no_rows_on_a_graph_without_issues(self):
        assert _rows(DND, BARE_TTL) == []
        assert _rows(DND, PERSON_ONLY_TTL) == []


def _declared_prefixes(query: str) -> set:
    import re

    return {m.group(1).lower()
            for m in re.finditer(r"(?im)^\s*PREFIX\s+([A-Za-z][\w-]*)\s*:", query)}


def _used_prefixes(query: str) -> set:
    import re

    body = re.sub(r"(?im)^\s*PREFIX\s+[A-Za-z][\w-]*\s*:", "", query)
    return {m.group(1).lower()
            for m in re.finditer(r"(?<![\w:/#])([A-Za-z][\w-]*):(?![/])", body)}


class TestEveryPreset:
    """Properties that have to hold for all six at once, not one at a time."""

    ALL_FIXTURES = (DELIBERATION_TTL, FANOUT_TTL, MULTI_LABEL_TTL,
                    NON_NUMERIC_TTL, BARE_TTL, PERSON_ONLY_TTL)

    def test_every_preset_declares_every_prefix_it_uses(self):
        for name, query in PRESET_QUERIES.items():
            missing = _used_prefixes(query) - _declared_prefixes(query)
            assert not missing, f"{name} uses undeclared prefix(es): {sorted(missing)}"

    def test_no_preset_errors_on_any_fixture(self):
        for ttl in self.ALL_FIXTURES:
            for name in PRESET_QUERIES:
                df = execute_query(ttl, PRESET_QUERIES[name])
                assert "Error" not in df.columns, (
                    f"{name} errored: {df.iloc[0].to_dict()}")

    def test_every_preset_produces_rows_on_a_complete_deliberation(self):
        for name in PRESET_QUERIES:
            assert _rows(name, DELIBERATION_TTL), f"{name} returned no rows"

    def test_every_projected_column_is_bound_on_every_row(self):
        """No preset may project a column its own patterns cannot bind."""
        for name in PRESET_QUERIES:
            for row in _rows(name, DELIBERATION_TTL):
                blank = [column for column, value in row.items() if value == ""]
                assert not blank, f"{name} left {blank} blank on {row}"

    def test_the_benchmark_graph_scores_as_it_did_before_the_rewrite(self):
        """Behaviour preservation where the old queries were already correct.

        These are the values the pre-change DQI returned on
        ``CANONICAL_BUDGET_TTL``, recorded here before the rewrite: each is a
        per-speaker ``(meanJustification, compositeDQI)``. The new query adds
        ``rebuttingClaims`` and reports the means without decimal noise, but
        must not move a number the old query already computed.
        """
        from talos_src.core.discourse_graph.builder import CANONICAL_BUDGET_TTL

        rows = _by_local(_rows(DQI, CANONICAL_BUDGET_TTL), "speaker")
        before = {
            "Speaker_Maria": (0.9499999999999999555910790150, 0.975),
            "Speaker_Alex": (0.8199999999999999511501869165, 0.9099999999999999),
        }
        assert set(rows) == set(before)
        for speaker, (mean, composite) in before.items():
            assert float(rows[speaker]["meanJustification"]) == pytest.approx(mean)
            assert float(rows[speaker]["compositeDQI"]) == pytest.approx(composite)
            assert int(rows[speaker]["rebuttalCount"]) == 1

        # Ti is unchanged in behaviour on this graph: the benchmark reifies no
        # turns, so there is no floor time to report and there never was.
        assert _rows(TI, CANONICAL_BUDGET_TTL) == []
```

Note what this pair of tests is worth. Before the DQI rewrite, `test_every_projected_column_is_bound_on_every_row` **fails** — D_nd's unbound `faction1` is a blank cell. After Task 7 it passes. The benchmark test passes before and after; it is a pin against the rewrite moving a number it had no business moving, not a failing-first test. Do not "fix" it by loosening the numbers.

- [ ] **Step 2: Run the tests to verify they fail**

Run: `python -m pytest tests/test_sparql_batch.py -v`
Expected: FAIL — two failures, both about the same column. `test_dnd_projects_no_column_it_never_binds` sees `['issueLabel', 'faction1', 'pos1Label', 'pos2Label']`, and `test_every_projected_column_is_bound_on_every_row` reports `D_nd left ['faction1'] blank`. `test_the_benchmark_graph_scores_as_it_did_before_the_rewrite` **passes already** — it is a pin on the earlier rewrites, not a failing-first test, and a red result there means an earlier task moved a number it should not have. Every other test in the file passes.

- [ ] **Step 3: Drop the projection**

Replace the value of `"Node Divergence (D_nd)"` (lines 47–62) with:

```python
    "Node Divergence (D_nd)": """PREFIX ibis: <http://purl.org/ibis#>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>

SELECT ?issueLabel ?pos1Label ?pos2Label
WHERE {
  ?issue a ibis:Issue ;
         rdfs:label ?issueLabel .

  ?pos1 ibis:respondsTo ?issue ;
        rdfs:label ?pos1Label ;
        ibis:rebuts ?pos2 .

  ?pos2 ibis:respondsTo ?issue ;
        rdfs:label ?pos2Label .
}""",
```

The only change is that `?faction1` is gone from the projection. It was never bound by any pattern, so the query returned a permanently blank column — and because the engine serialises every column, that blank reached the API payload and the frontend's table as an empty "faction" field. Faction detection is what the *two position labels* are for.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `python -m pytest tests/test_sparql_batch.py -v`
Expected: PASS — 34 passed

- [ ] **Step 5: Run the whole suite to check for collateral damage**

Run: `python -m pytest tests/ -q`
Expected: PASS, with the same pass count as before plus the 34 new tests. Nothing existing needs updating: the only file that mentions these metric names is `tests/test_habermas_metrics.py`, and it imports `src.tools.triples.compute_hub_nodes` and `src.analytics.health_diagnostics` — Digital_Humanities' own functions, a **different** registry from this repo's `PRESET_QUERIES`. If that file starts failing, something here reached across the engine boundary; stop and find out what.

- [ ] **Step 6: Commit**

```bash
git add src/core/discourse_graph/sparql.py tests/test_sparql_batch.py
git commit -m "fix(sparql): drop the unbound faction column from D_nd

?faction1 was projected but never bound by any pattern, so every row
carried an empty faction field into the API payload. Faction detection
reads the two position labels; the column was never anything else.

Also pins all six presets together: prefix declarations, no errors on any
of six graph shapes, and rows on a complete deliberation.

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

## Task 8: Compute procedural equality instead of reporting a dash

**Files:**
- Modify: `src/core/discourse_graph/invariants.py` (lines 321–353)
- Test: `tests/test_sparql_batch.py`

**Interfaces:**
- Consumes: `DELIBERATION_TTL`, `BARE_TTL` from Task 3.
- Produces: `health_fields(ttl) -> dict` with an unchanged key set, but `procedural_equality` is now a number instead of `"—"`. Task 9 returns this dict as the batch response's `health` key.

- [ ] **Step 1: Write the failing tests**

```python
from talos_src.core.discourse_graph import health_fields  # noqa: E402


class TestHealthFields:
    def test_procedural_equality_is_computed_rather_than_a_placeholder(self):
        health = health_fields(DELIBERATION_TTL)
        assert health["procedural_equality"] == pytest.approx(0.778)

    def test_procedural_equality_passes_through_the_documented_default(self):
        """No speech acts is a defined 1.0, not a missing value."""
        assert health_fields(BARE_TTL)["procedural_equality"] == pytest.approx(1.0)

    def test_health_fields_keeps_its_panel_contract(self):
        health = health_fields(DELIBERATION_TTL)
        assert set(health) == {
            "connectivity_ratio", "fragmentation_index", "siloed_components",
            "procedural_equality", "is_healthy", "health_verdict",
        }
        assert health["health_verdict"] == "siloed"
        assert health["is_healthy"] is False

    def test_health_fields_reports_a_diagnostics_outage_instead_of_raising(self):
        assert "error" in health_fields("this is not turtle at all")

    def test_procedural_equality_prefers_a_parsed_graph_over_the_string(self):
        """The batch path parses once; health must consume that graph, not re-parse.

        The TTL here is deliberately unusable, so a `0.778` proves the number
        came from the graph argument rather than from re-reading the string.
        """
        import rdflib

        from talos_src.core.discourse_graph.invariants import _procedural_equality
        from src.analytics.health_diagnostics import compute_procedural_equality

        graph = rdflib.Graph()
        graph.parse(data=DELIBERATION_TTL, format="turtle")
        assert _procedural_equality("not turtle", graph,
                                    compute_procedural_equality) == pytest.approx(0.778)
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `python -m pytest tests/test_sparql_batch.py::TestHealthFields -v`
Expected: FAIL — `procedural_equality` is `'—'`, so `pytest.approx` raises `TypeError`.

- [ ] **Step 3: Move the import inside the try and wire the computation**

In `src/core/discourse_graph/invariants.py`, replace `health_fields` (lines 321–353) with:

```python
def health_fields(ttl: str, graph: Graph | None = None) -> Dict[str, Any]:
    """Invariant summary in the shape the Studio's health panel expects.

    Distinct from :func:`verify_invariants` on purpose. ``verify_invariants``
    is this repository's *own* structural reading of the five invariants and
    runs with nothing but rdflib. ``health_fields`` is the **presentation
    adapter**: it asks Digital_Humanities' analytics engine
    (``src.analytics.health_diagnostics``) for the deliberative-health numbers
    the frontend renders — connectivity ratio, fragmentation index,
    procedural equality — and reshapes them to the ``HealthReport`` interface
    in ``frontend/src/api.ts``.

    The two are complementary, not duplicates: the invariants say whether the
    *document* is well-formed; the health report says whether the *debate* it
    describes is healthy. Failures are reported as ``{"error": ...}`` so a
    diagnostics outage degrades the panel instead of failing the request.

    ``graph`` is the document already parsed by a caller that needs a graph
    anyway — :func:`~talos_src.core.discourse_graph.evaluate_presets` — so the
    batch path does not parse the same Turtle twice. Callers holding only a
    string may omit it.

    ``procedural_equality`` is the exception to "reshapes them":
    ``graph_health_report`` does not return it, so it is computed here from
    the same engine's :func:`compute_procedural_equality`. It was reported as
    an em dash for as long as the panel has existed. If the engine ever starts
    returning the key itself, the ``"—"`` check below retires this fallback
    without a code change. A graph the Gini cannot be taken over still reports
    the em dash, and the two documented ``1.0`` defaults (no speech acts at
    all; a single speaker) pass through as the numbers they are.
    """
    try:
        from src.analytics.health_diagnostics import (  # Digital_Humanities
            compute_procedural_equality,
            graph_health_report,
        )

        rep = graph_health_report(ttl)
        siloing = rep.get("siloing", {})
        fields = {
            "connectivity_ratio": rep.get("connectivity_ratio", "—"),
            "fragmentation_index": rep.get("fragmentation_index", "—"),
            "siloed_components": siloing.get("siloed_components", "—"),
            "procedural_equality": rep.get("procedural_equality", "—"),
            "is_healthy": bool(siloing.get("is_healthy", False)),
            "health_verdict": str(rep.get("health_verdict", "—")),
        }
        if fields["procedural_equality"] == "—":
            fields["procedural_equality"] = _procedural_equality(
                ttl, graph, compute_procedural_equality)
        return fields
    except Exception as exc:
        logger.warning("[health] diagnostics failed: %s", exc)
        return {"error": f"Diagnostics failed: {exc}"}


def _procedural_equality(ttl: str, graph: Graph | None, compute) -> Any:
    """``1 − Gini`` of floor time, or the em dash when it cannot be taken.

    The engine's function takes a parsed :class:`rdflib.Graph`, not a Turtle
    string. A caller that already parsed one passes it in; a caller holding
    only a string gets it parsed here. A document that will not parse leaves
    the field at its em dash rather than failing the whole panel: the other
    five numbers are still worth showing, and this one is the newest arrival.
    """
    if graph is None:
        try:
            graph = Graph()
            graph.parse(data=ttl, format="turtle")
        except Exception as exc:
            logger.warning("[health] procedural equality skipped: %s", exc)
            return "—"

    try:
        reported = compute(graph)
    except Exception as exc:
        logger.warning("[health] procedural equality failed: %s", exc)
        return "—"

    if not isinstance(reported, dict) or "procedural_equality" not in reported:
        return "—"
    return reported["procedural_equality"]
```

`Graph` is already imported at line 38 and `from __future__ import annotations` at line 34 makes the `Graph | None` annotation a string, so neither import block changes.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `python -m pytest tests/test_sparql_batch.py -v`
Expected: PASS — 39 passed

- [ ] **Step 5: Commit**

```bash
git add src/core/discourse_graph/invariants.py tests/test_sparql_batch.py
git commit -m "fix(health): compute procedural equality instead of reporting a dash

graph_health_report does not return a procedural_equality key, so the
panel's field was the em dash for every graph. The engine's
compute_procedural_equality does compute it; it was exported from
src.analytics and called from nowhere.

The engine import also moves inside the try, so an engine that is not
importable degrades the panel instead of raising out of the endpoint.

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

## Task 9: Evaluate every preset in one call

**Files:**
- Modify: `src/core/discourse_graph/sparql.py` (append after `execute_query`'s helper `_execute_locally`)
- Modify: `src/core/discourse_graph/__init__.py` (line 57 import, and `__all__`)
- Test: `tests/test_sparql_batch.py`

**Interfaces:**
- Consumes: `health_fields` (Task 8), `PRESET_QUERIES` and `execute_query` (existing).
- Produces:

```python
def evaluate_presets(ttl_content: str) -> Dict[str, Any]
```

returning

```python
{
    "ok": bool,           # parsed, and at least one preset produced rows
    "is_fallback": bool,  # the TTL is the benchmark graph synthesis falls back to
    "health": {...},      # health_fields(ttl_content)
    "results": {          # keyed by full preset name
        "<preset>": {"ok": True, "columns": [...], "rows": [[...], ...]},
        "<preset>": {"ok": False, "error": "...", "phase": "input"|"parse"|"query"},
    },
}
```

Task 10 calls this and returns it verbatim.

- [ ] **Step 1: Write the failing tests**

```python
from talos_src.core.discourse_graph import evaluate_presets  # noqa: E402


class TestEvaluatePresets:
    def test_every_preset_is_reported_under_its_full_name(self):
        report = evaluate_presets(DELIBERATION_TTL)
        assert set(report["results"]) == set(PRESET_QUERIES)
        for name, result in report["results"].items():
            assert result["ok"] is True, f"{name}: {result}"
            assert result["columns"]
            assert result["rows"], f"{name} returned no rows"

    def test_a_successful_report_is_marked_ok(self):
        assert evaluate_presets(DELIBERATION_TTL)["ok"] is True

    def test_no_rows_is_a_finding_and_not_a_failure(self):
        """Spec §5: 'returned no rows' and 'failed to run' must stay distinct.

        The benchmark-preset R returns one row even on an empty document, so
        the per-preset flags — not the call-level `ok` — are what carry this.
        """
        report = evaluate_presets(BARE_TTL)
        assert report["results"][DQI]["rows"] == []
        assert report["results"][DQI]["ok"] is True  # the query ran fine
        assert "error" not in report["results"][DQI]

    def test_an_unparseable_document_fails_the_whole_call(self):
        """Spec §5: no `results` — there are no per-preset outcomes to report."""
        report = evaluate_presets("this is not turtle")
        assert report["ok"] is False
        assert report["phase"] == "parse"
        assert report["error"]
        assert "results" not in report

    def test_the_benchmark_fallback_graph_is_labelled(self):
        from talos_src.core.discourse_graph.builder import CANONICAL_BUDGET_TTL

        assert evaluate_presets(CANONICAL_BUDGET_TTL)["is_fallback"] is True
        assert evaluate_presets(DELIBERATION_TTL)["is_fallback"] is False

    def test_the_report_carries_the_health_panel(self):
        report = evaluate_presets(DELIBERATION_TTL)
        assert report["health"]["procedural_equality"] == pytest.approx(0.778)
        assert report["health"]["health_verdict"] == "siloed"

    def test_one_failing_preset_does_not_take_the_others_with_it(self):
        """A preset whose query is broken reports that and nothing else does."""
        import talos_src.core.discourse_graph.sparql as sparql

        broken = dict(PRESET_QUERIES)
        broken["Hub Centrality (W_hub)"] = "SELECT ?x WHERE { ?x a ?y "
        original = sparql.PRESET_QUERIES
        sparql.PRESET_QUERIES = broken
        try:
            report = evaluate_presets(DELIBERATION_TTL)
        finally:
            sparql.PRESET_QUERIES = original

        assert report["results"]["Hub Centrality (W_hub)"]["ok"] is False
        assert report["results"]["Hub Centrality (W_hub)"]["phase"] == "query"
        assert report["results"][DQI]["ok"] is True
        assert report["results"][DQI]["rows"]
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `python -m pytest tests/test_sparql_batch.py::TestEvaluatePresets -v`
Expected: FAIL — `ImportError: cannot import name 'evaluate_presets'`

- [ ] **Step 3: Implement `evaluate_presets`**

Append to `src/core/discourse_graph/sparql.py`:

```python
def evaluate_presets(ttl_content: str) -> Dict[str, Any]:
    """Run every preset against one Turtle document and report each outcome.

    The batch is *per-preset*, not all-or-nothing: a document that defeats one
    query still answers the other five, and the one that failed says so with
    the phase it failed in. That distinction matters here because the presets
    read different parts of the graph — a deliberation with no reified turns
    has no floor time to report but plenty of claim structure.

    ``ok`` means the document parsed and at least one preset produced rows; it
    is not a claim about every preset. Callers decide what a partial report
    means for them. ``is_fallback`` says the document is the benchmark graph
    synthesis substitutes when extraction fails, which is the one case where
    a complete set of plausible metrics describes no real deliberation.

    The document is parsed once, up front, for two reasons: an unparseable
    document is a failure of the whole call rather than of six independent
    queries, and the graph that comes out is what ``health_fields`` needs to
    compute procedural equality without parsing the same Turtle again.
    """
    import rdflib

    is_fallback = _is_canonical_fallback(ttl_content)
    graph = rdflib.Graph()
    try:
        graph.parse(data=ttl_content, format="turtle")
    except Exception as exc:
        return {
            "ok": False,
            "error": f"Turtle parse failed: {exc}",
            "phase": "parse",
            "is_fallback": is_fallback,
            "health": health_fields(ttl_content),
        }

    results: Dict[str, Any] = {}
    any_rows = False

    for name, query in PRESET_QUERIES.items():
        df = execute_query(ttl_content, query)
        if "Error" in df.columns:
            row = df.iloc[0]
            results[name] = {
                "ok": False,
                "error": str(row.get("Error", "")),
                "phase": str(row.get("Phase", "query")),
            }
            continue
        rows = df.fillna("").values.tolist()
        results[name] = {
            "ok": True,
            "columns": [str(column) for column in df.columns],
            "rows": rows,
        }
        if rows:
            any_rows = True

    return {
        "ok": any_rows,
        "is_fallback": is_fallback,
        "health": health_fields(ttl_content, graph),
        "results": results,
    }


def _is_canonical_fallback(ttl_content: str) -> bool:
    """True when this document is the benchmark graph extraction falls back to.

    Compared with whitespace collapsed, so a reindented copy of the benchmark
    is still recognised. The comparison is textual rather than graph-isomorphic
    because the only producer of this document is the fallback branch itself,
    which assigns the constant directly.
    """
    from .builder import CANONICAL_BUDGET_TTL

    def collapsed(text: str) -> str:
        return " ".join(text.split())

    return bool(ttl_content.strip()) and collapsed(ttl_content) == collapsed(
        CANONICAL_BUDGET_TTL)
```

Add `Any` to the typing import at line 43:

```python
from typing import Any, Dict
```

`import rdflib` stays **inside** `evaluate_presets`, matching the file: `execute_query` imports pandas locally and `_execute_locally` imports rdflib locally, so this module carries no module-level rdflib dependency.

Add the invariant import at the top of `sparql.py`, after the typing import:

```python
from .invariants import health_fields
```

If that import cycles (`invariants` importing `sparql`), import it inside `evaluate_presets` instead, beside the `CANONICAL_BUDGET_TTL` import — but check first with `python -c "import talos_src.core.discourse_graph"`.

In `src/core/discourse_graph/__init__.py`, add `evaluate_presets` to the `from .sparql import ...` line (line 57) so it reads:

```python
from .sparql import PRESET_QUERIES, evaluate_presets, execute_query
```

and add `"evaluate_presets",` to `__all__`, after `"execute_query",`.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `python -m pytest tests/test_sparql_batch.py -v`
Expected: PASS — 46 passed

- [ ] **Step 5: Commit**

```bash
git add src/core/discourse_graph/sparql.py src/core/discourse_graph/__init__.py tests/test_sparql_batch.py
git commit -m "feat(sparql): evaluate every preset in one call

evaluate_presets runs all six against one document and reports each
outcome separately, so a graph that defeats one query still answers the
other five. It also labels the benchmark fallback graph: is_fallback is the
difference between a deliberation with no rebuttals and a fabricated one
with nothing but.

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

## Task 10: Expose the batch evaluation over HTTP

**Files:**
- Modify: `src/routers/discourse.py` (import block lines 8–14, and a new route after `api_sparql`)
- Test: `tests/test_sparql_batch.py`

**Interfaces:**
- Consumes: `evaluate_presets` (Task 9).
- Produces: `POST /api/sparql/batch`, request `{"ttl": str, "user_id": str|None, "project_id": str|None}`, response exactly the dict `evaluate_presets` returns.

- [ ] **Step 1: Write the failing tests**

```python
class TestBatchEndpoint:
    def test_the_route_returns_every_preset_and_the_health_panel(self):
        from fastapi.testclient import TestClient

        import app as studio

        client = TestClient(studio.app)
        response = client.post("/api/sparql/batch",
                               json={"ttl": DELIBERATION_TTL,
                                     "user_id": "researcher_alpha",
                                     "project_id": "assembly_deliberation"})
        assert response.status_code == 200
        body = response.json()
        assert body["ok"] is True
        assert body["is_fallback"] is False
        assert set(body["results"]) == set(PRESET_QUERIES)
        assert body["results"][DQI]["rows"]
        assert body["health"]["procedural_equality"] == pytest.approx(0.778)

    def test_a_missing_ttl_is_rejected_without_a_400(self):
        """This router reports failures as ok:False at 200, never as an HTTP error."""
        from fastapi.testclient import TestClient

        import app as studio

        client = TestClient(studio.app)
        for payload in ({}, {"ttl": ""}, {"ttl": "   "}, {"ttl": 42}):
            response = client.post("/api/sparql/batch", json=payload)
            assert response.status_code == 200
            assert response.json()["ok"] is False
            assert response.json()["error"]

    def test_the_batch_route_does_not_shadow_the_single_query_route(self):
        from fastapi.testclient import TestClient

        import app as studio

        client = TestClient(studio.app)
        response = client.post("/api/sparql",
                               json={"ttl": DELIBERATION_TTL,
                                     "query": PRESET_QUERIES[DQI]})
        assert response.status_code == 200
        assert response.json()["ok"] is True
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `python -m pytest tests/test_sparql_batch.py::TestBatchEndpoint -v`
Expected: FAIL — `404` for `/api/sparql/batch`.

- [ ] **Step 3: Add the route**

In `src/routers/discourse.py`, add `evaluate_presets` to the import block:

```python
from ..core.discourse_graph import (
    PRESET_QUERIES,
    build_discourse_graph,
    evaluate_presets,
    execute_query,
    health_fields,
    ttl_to_graph_json,
)
```

and add the route directly after `api_sparql`:

```python
@router.post("/api/sparql/batch")
def api_sparql_batch(payload: Dict[str, Any] = Body(...)):
    """Every preset, plus the health panel, in one round trip.

    The caller gets one response instead of six, which is what lets the UI
    show the metrics as a set rather than as six independent panels that can
    silently disagree about which graph they describe.

    ``user_id`` and ``project_id`` are accepted for the payload shape the
    frontend already sends and recorded for audit; they do not reach the
    queries, which read the document and nothing else.
    """
    ttl = payload.get("ttl", "")
    if not isinstance(ttl, str) or not ttl.strip():
        return {"ok": False, "error": "A non-empty 'ttl' string is required."}
    logger.info("[batch] preset evaluation for user=%s project=%s",
                payload.get("user_id"), payload.get("project_id"))
    return evaluate_presets(ttl)
```

Declared *after* `api_sparql` on purpose: `/api/sparql` and `/api/sparql/batch` are distinct literal paths so order does not affect routing, but keeping them adjacent makes the relationship obvious.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `python -m pytest tests/test_sparql_batch.py -v`
Expected: PASS — 49 passed

- [ ] **Step 5: Run the whole suite and commit**

Run: `python -m pytest tests/ -q`
Expected: PASS.

```bash
git add src/routers/discourse.py tests/test_sparql_batch.py
git commit -m "feat(api): expose the batch preset evaluation

One call returns all six metrics plus the health panel, so a client cannot
render metrics from one graph beside health from another. Failures follow
this router's convention: ok:False at 200, not an HTTP error.

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

## Task 11: Realign the metric dictionary

**Files:**
- Modify: `docs/EXPLAINABILITY_GRAPH.md` (lines 255–275 Jc, 303–318 DQI, 320–331 Ti, 333–337 Procedural Equality, 358–372 W_hub, 373–380 D_nd, 244–253 Summary)
- Test: `tests/test_sparql_batch.py`

**Interfaces:**
- Consumes: everything above. No code.
- Produces: a doc whose formulas match the executed queries. Nothing imports it, so its test is a consistency check between the doc and `PRESET_QUERIES`.

- [ ] **Step 1: Write the failing test**

```python
class TestDocumentationMatchesTheQueries:
    """The dictionary is the only place a reader learns what a metric means."""

    def _doc(self) -> str:
        return (PROJECT_ROOT / "docs" / "EXPLAINABILITY_GRAPH.md").read_text()

    def test_the_batch_endpoint_is_documented_as_the_route_to_the_ui(self):
        doc = self._doc()
        assert "/api/sparql/batch" in doc

    def test_jc_documents_its_fallback_rather_than_a_zero(self):
        doc = self._doc()
        jc = doc.split("### `Jc` — Claim Justification Score")[1].split("### ")[0]
        assert "directWeight" in jc
        assert "evidenceWeight" in jc
        assert "Jc = 0.0" not in jc

    def test_jc_is_no_longer_described_as_a_term_in_dqi(self):
        """DQI reads the claim's own weight, not the weight of its evidence."""
        jc = self._doc().split("### `Jc` — Claim Justification Score")[1].split("### ")[0]
        assert "usable as a term in" not in jc

    def test_the_dqi_formula_matches_the_query(self):
        doc = self._doc()
        dqi = doc.split("### `DQI` — Discourse Quality Index")[1].split("### ")[0]
        assert "rebuttingClaims" in dqi
        assert "Σ Jc" not in dqi

    def test_hub_centrality_documents_its_distinct_neighbours(self):
        doc = self._doc()
        hub = doc.split("### `W_hub` — Hub Centrality")[1].split("### ")[0]
        assert "rdf:type" in hub and "rdfs:label" in hub
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `python -m pytest tests/test_sparql_batch.py::TestDocumentationMatchesTheQueries -v`
Expected: FAIL — four failures.

- [ ] **Step 3: Edit the dictionary**

**In the §4 intro (after line 242),** add a paragraph:

```markdown
Every preset is also available in one call: `POST /api/sparql/batch` returns
all six result sets plus the health panel for a single document. That endpoint
is the route the UI uses, because metrics fetched separately can describe
different graphs without saying so.
```

**Replace the `Jc` section body (lines 269–275)** with:

```markdown
```
Jc(claim) = min(1.0, Σ weight(e) for e in evidence(claim))   when evidence exists
Jc(claim) = min(1.0, weight(claim))                          otherwise
```

`rawJustification` is the unbounded sum, kept in the result beside the bounded
score so an over-justified claim is visible rather than clipped silently — a
claim scoring 2.4 has more evidence than the scale can express, and that is
worth seeing. Bounding at 1.0 keeps `Jc` comparable across claims.

`Jc` is **not** a term in `DQI`, despite what this section used to say. `DQI`
reads the claim's own `ex:justificationWeight`; `Jc` reads the weight of the
evidence behind it. The two measure different things — how strongly a claim
was put, and how well it is supported — and a claim where they diverge is
worth a second look rather than an averaged-away score.

The fallback is the part worth reading twice. A claim with **no** evidence rows
does not score `0.0`; it scores its own `ex:justificationWeight`, which is the
signal that survives an extractor that never bound evidence. Scoring it zero
conflates *poorly justified* with *not recorded*, and those want different
responses. `directWeight` and `evidenceWeight` are both in the result so the
branch taken is visible rather than inferred: `evidenceCount = 0` with a
non-zero score is the fallback, not a bug.
```

**Replace the `DQI` section body (lines 303–318)** with:

```markdown
> Per speaker: mean assertion strength blended 50/50 with rebuttal rate.

```
DQI(s) = 0.5 · ( Σ weight(c) / |claims of s| )
       + 0.5 · ( |claims of s with ≥1 rebuttal| / |claims of s| )
```

Note the second term: it is the share of a speaker's claims that engage with
another claim, not the number of rebuttal edges. A claim rebutting three
others counts once — engaging is the property, and counting edges would let one
prolific claim carry a speaker's whole score.

Two components, equally weighted, and the 50/50 split is a **choice** rather
than a derived quantity: it says a speaker who argues well but never engages
is worth half a score, and so is one who engages constantly without
substantiating anything. Changing the weights changes what the index rewards.

Both terms are in `[0, 1]` by construction — the mean over one row per claim,
the share over the same row set — so `compositeDQI ∈ [0, 1]`. `rebuttingClaims`
is reported beside `totalClaims` because the ratio is the metric and the two
counts are what a reader checks it against.

A speaker's claims are collapsed to one row each before any aggregate runs.
This is load-bearing: a claim carrying two `ex:justificationWeight` values and
two rebuttals contributes four rows to a flat join, and the mean over those
rows is not the mean over the claims.
```

**Replace the `Ti` section body (lines 328–331)** with:

```markdown
Unlike the metrics above this is a **distribution, not a score** — one row per
speaker, and the interesting content is the spread, not any single row. It is
the input to Procedural Equality below, which is where the spread becomes a
number.

Each turn is collapsed to one row before the sum, so a speaker carrying two
`rdfs:label` values does not double their own floor time. A turn whose
`ex:durationSeconds` is not a number counts as a turn and contributes `0.0`
seconds: the speaker did speak, and the missing duration is not grounds for
dropping them from an equality measure.
```

**Replace the Procedural Equality paragraph at lines 335–337** with:

```markdown
Computed by Digital_Humanities' `src.analytics.health_diagnostics.compute_procedural_equality`,
not by a preset here, because it is a property of a distribution rather than a
query result. It reaches the UI through `health_fields`, which calls that
function directly: `graph_health_report` does not return the value, so before
that call was wired the panel showed an em dash for every graph.
```

**Replace the `W_hub` section body (lines 363–370)** with:

```markdown
```
W_hub(c) = |{ distinct nodes connected to c, in either direction }|
```

Counted over both directions via `UNION`, because a concept that is only ever
an object is still central — but the count is `DISTINCT` and excludes
`rdf:type` and `rdfs:label`. Without either exclusion a concept scores 2 before
any topical edge is considered, and the ranking partly measures how many
classes and labels a node happens to carry rather than what the debate orbits.
`ORDER BY DESC(?degreeCentrality)` puts the debate's actual subject matter at
the top — useful for the question "what was this session really about", which
is often not what the agenda said.
```

**Replace the `D_nd` closing sentence (line 380)** with:

```markdown
An issue with **one** position is a statement, not a disagreement, and produces
no row — which is itself the finding. The result carries the issue and the two
position labels; faction detection reads the pair, so the query projects no
faction column of its own.
```

- [ ] **Step 4: Run the test to verify it passes**

Run: `python -m pytest tests/test_sparql_batch.py -v`
Expected: PASS — 54 passed

- [ ] **Step 5: Run the whole suite**

Run: `python -m pytest tests/ -q`
Expected: PASS. Report the actual counts; do not describe a run you did not see.

- [ ] **Step 6: Commit**

```bash
git add docs/EXPLAINABILITY_GRAPH.md tests/test_sparql_batch.py
git commit -m "docs(explain): realign the metric dictionary with the queries

Jc's 'no evidence means 0.0' paragraph described a policy the query no
longer implements; DQI's formula described a rebuttal-edge count where the
query computes a share of engaging claims; W_hub did not say its neighbours
were distinct or that it excluded the structural predicates. Adds the batch
endpoint as the route the UI reads.

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

## Self-review notes (for the implementer)

- **Tasks 3–7 all edit the same dict in `sparql.py`.** Each task replaces exactly one entry and adds tests for it. If you are executing out of order, each replacement is independent — the dict keys are unique and no task reads another's query text.
- **Task 8 must precede Task 9.** `evaluate_presets` returns `health_fields(...)`, so Task 9's `test_the_report_carries_the_health_panel` asserts `0.778`, which only Task 8 makes true.
- **`pytest.approx` for every float.** The engine stringifies values from floating-point arithmetic: `compositeDQI` on the benchmark graph is `"0.9099999999999999"`, not `"0.91"`. Never compare these as strings.
- **The four fixtures are deliberately small.** They are hand-built to the vocabulary rather than extracted, so each one isolates one shape: fan-out, repeated labels, unusable values, emptiness.
