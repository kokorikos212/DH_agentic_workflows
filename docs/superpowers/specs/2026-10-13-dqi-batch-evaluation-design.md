# DQI Metric Pipeline Realignment & Server-Side Batch Evaluation

**Date:** 2026-10-13
**Status:** design approved in conversation; awaiting review of this document
**Scope:** `src/core/discourse_graph/`, `src/routers/discourse.py`,
`tests/`, `docs/EXPLAINABILITY_GRAPH.md`

---

## 1. Intent

The audit that precedes this design established that the DQI panel does not
show fabricated numbers. There is no stub returning fake metrics. The problem
is the inverse and less visible: the **live** synthesis path produces a graph
that four of the six preset queries cannot read, and the **fallback** path
produces real query output describing a debate nobody had. Neither failure is
visible in the UI, which reports both as numbers.

This design does not add features. It makes the six presets measure what their
documentation says they measure, restores the graph shape they require into the
synthesis prompt, and puts the whole evaluation behind one server-side call so
the UI has a single trustworthy source instead of client-side constants.

**Success criteria**

1. A synthesized graph contains the entities and properties the presets read,
   because the prompt asks for them by name.
2. Each of the six presets returns at least one row on a conforming graph, with
   every projected column bound — no empty columns, no `None`.
3. Each metric's value on a known graph matches its documented formula.
4. The UI can obtain all six results plus the health block in one request, and
   can tell whether the graph it evaluated was the fallback.
5. `procedural_equality` reaches the UI, instead of always reading `—`.
6. The metrics dictionary in `docs/EXPLAINABILITY_GRAPH.md` matches the code.

**Non-goals.** Changing the 50/50 blend in DQI. Re-weighting any metric.
Replacing the frontend's benchmark constants with API calls — the endpoint this
design adds makes that possible, but the frontend change is a separate task
(§8).

---

## 2. Verified defect inventory

Every item below was confirmed by executing the query against a real graph, not
by reading the source. The evidence column quotes observed output.

| # | Defect | Location | Trigger | Evidence |
|---|---|---|---|---|
| D1 | `SUM(?weight)` aggregates over the claim × rebuttal cross product | DQI preset | **any well-formed graph** where a claim rebuts ≥2 claims | claim weight `0.6` → `meanJustification` `1.2`, `compositeDQI` `1.6` |
| D2 | Degree centrality counts every triple touching a concept, including its `rdf:type` and `rdfs:label` | Hub preset | every graph | reciprocal `A↔B` → degree `4`; truth `1` |
| D3 | `SUM(duration)` / `COUNT(turn)` aggregate over the speaker's label cross product | Ti preset | speaker with 2 `rdfs:label` triples | 2 turns / 105 s → **4 turns / 210 s** |
| D4 | Same cross product, applied to `ex:durationSeconds` | Ti preset | turn with 2 duration values | 1 turn / 50 s → 2 turns / 95 s |
| D5 | Jc projects `rdfs:label` with no `PREFIX rdfs:` declared | Jc preset | — | **does not reproduce.** `Graph.query()` seeds a query with `graph.namespaces()` and `Graph()` binds `rdfs` by default, so the undeclared prefix resolves; verified with a Turtle that binds neither and a full-IRI `rdfs:label` predicate, which still returns a row. Downgraded to hygiene: the declaration is added and pinned by a test, but nothing claims a parse failure. |
| D6 | `?faction1` selected but never bound | D_nd preset | every graph | column of `None` |
| D7 | Jc reads weights only from evidence nodes; DQI reads them from claims | Jc preset | any graph whose weights sit on claims | same graph → DQI reports values, Jc reports `0.0` |
| D8 | `health_fields` never populates `procedural_equality` | `invariants.py:338` | every graph | `—` in all three graph shapes tested; `graph_health_report` never returns the key, and `compute_procedural_equality` is called from nowhere |
| D9 | The engine import sits outside the `try` in `health_fields` | `invariants.py:338` | engine import failure | escapes as an unhandled 500 rather than the intended degraded response |
| D10 | `SYSTEM_PROMPT` names five classes and **no properties** | `builder.py:105-138` | every synthesis | a conforming graph yields zero rows for DQI, Jc, D_nd, W_hub, Ti |
| D11 | `graph_health_report` omits `procedural_equality` from its return dict | engine, vendored | every graph | key absent from all returned dicts |
| D12 | `SYSTEM_PROMPT` instructs the model to type reified speech acts `prov:Activity`; the Ti preset reads `a ex:SpeechAct` | `builder.py:123` | every synthesis | the prompt names the **wrong class**: a model following it exactly produces a graph where Ti returns zero rows |

D1 and D2 are the severe ones: they fire on well-formed graphs, silently, and
produce numbers outside the metric's documented range.

**Why D1 survived.** `CANONICAL_BUDGET_TTL` gives every claim exactly one
rebuttal edge, so the cross product is 1:1 and the bug is invisible. The
benchmark graph is the one graph where the defect cannot appear.

---

## 3. Design

### 3.1 Vocabulary constants — `ontology.py`

`ontology.py` currently documents `ex:justificationWeight`, `ex:SpeechAct` and
`ex:durationSeconds` in a docstring (lines 16–18) while declaring constants for
none of them. The prompt therefore spells them as text, and the two drift
independently. Add, beside the existing predicate tuples at lines 111–120:

```python
# Metric-bearing vocabulary
JUSTIFICATION_WEIGHT = EX.justificationWeight
DURATION_SECONDS     = EX.durationSeconds
SPEECH_ACT_CLASS     = EX.SpeechAct
EVIDENCE_CLASS       = EX.Evidence
SPEAKER_PREDICATE    = SCHEMA.speaker
CONCEPT_CLASS        = SKOS.Concept

SPEECH_ACT_PREDICATES = (SCHEMA.speaker, EX.durationSeconds)
```

These are the single source for both the prompt text (§3.2) and the preset
queries (§3.3). The existing four tuples stay as they are.

### 3.2 Prompt restoration — `builder.py`

`SYSTEM_PROMPT` is an implicitly-concatenated string with a single
`f"{_NAMESPACE_BLOCK}\n"` interpolation at line 111, so a second generated block
drops in as another segment with no restructuring.

It has two gaps. It names five classes and **no properties**, so a model
following it faithfully emits a graph in which `ibis:asserts`,
`ex:justificationWeight`, `ibis:respondsTo` and `ex:durationSeconds` never
appear. And its class list assigns reified speech acts to `prov:Activity`
(line 123) while the Ti preset matches `?turn a ex:SpeechAct` — the prompt names
the wrong class, so Ti returns zero rows even under perfect compliance.

Add a `_predicate_block()` helper rendering the topology requirements from the
§3.1 constants, mirroring `_NAMESPACE_BLOCK` at line 97, and interpolate it.
Correct the speech-act class line to `ex:SpeechAct`; `prov:Activity` may be
carried alongside it for PROV-O interop, but no preset requires it. The restored
requirements:

- **Speech-act reification.** Each speaker turn is an `ex:SpeechAct` carrying
  `schema:speaker` and `ex:durationSeconds`, linked to the claims it makes by
  `ibis:asserts`.
- **Speaker attribution.** `schema:Person` speakers `ibis:asserts` their
  `ibis:Position` claims — this is the join DQI and R depend on.
- **Justification weights.** Every claim carries `ex:justificationWeight` as an
  `xsd:float` in `[0.0, 1.0]`. This is what makes DQI's range claim true.
- **Evidence binding.** A claim citing evidence links it directly
  (`schema:isBasedOn` or `schema:mentions`), and the evidence node carries its
  own `ex:justificationWeight`. Restoring this is what makes Jc non-zero under
  the §3.3 policy.
- **Response linkage.** Claims link to their issue with `ibis:respondsTo`, and
  to what they answer with `ibis:rebuts` (Invariant III already requires
  directed rebuttals; this adds the issue link D_nd needs).
- **Concept linkage.** Topics are `skos:Concept` nodes reachable from claims, so
  W_hub has edges to count.

**Invariant I stays prompt-guidance only.** No graph-mutating repair pass is
added; the existing invariant checks continue to report, not rewrite.

### 3.3 Query integrity — `sparql.py`

The governing principle, which D1–D4 all violate: **every aggregate must be
computed over a row set with exactly one row per counted entity.** Where a
property is many-valued or optional, the fan-out is collapsed by a `GROUP BY`
inside a subquery, never by joining a second per-entity subquery.

**These bodies were re-derived under rdflib 7.6.0, not only under the standard.**
The versions first drafted here aggregated over a wrapper that itself aggregated
over a subquery, joined a label subquery inside `OPTIONAL`, and wrapped
aggregates with `COALESCE` from the outside. All three failed on real graphs, each
in the way recorded under the preset it belongs to; the bodies below are the ones
that were executed, and the plan carries the same text.

#### DQI — rewritten and verified

The verification note matters: the first formulation tried here joined a second
per-claim subquery inside `OPTIONAL`, and rdflib **cross-joined** it rather than
joining on `?claim`, attributing one speaker's rebuttal to another. The form
below collapses the fan-out inside a single `GROUP BY ?speaker ?claim`, which
rdflib handles correctly.

```sparql
PREFIX ex: <http://example.org/ontology/>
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
ORDER BY DESC(?compositeDQI)
```

Behaviour of each change:

- `MAX(COALESCE(xsd:float(?w), 0.0))` inside the per-claim group deduplicates a
  multi-valued weight deterministically, coerces a non-numeric one to `0.0`, and
  makes a weightless claim contribute `0.0` rather than dropping the claim. A
  claim with no stated weight is unsubstantiated, not absent. `SAMPLE` was
  rejected: rdflib does not guarantee which value it returns.
- `COALESCE` sits **inside** every aggregate argument, not around the aggregate.
  rdflib evaluates a query whose row source is a zero-row subquery by
  synthesising one all-unbound group; `Sum.update` then raises `AttributeError`
  on the unbound value, which its own `SPARQLTypeError` handling does not catch.
  `HAVING` cannot prevent this — rdflib evaluates the projection expressions
  **before** `HAVING` — so the inner `COALESCE` is the guard, and the outer
  `HAVING (COUNT(?claim) > 0)` is what drops the phantom group from the output.
- `COUNT(DISTINCT ?otherClaim)` for `?rebuttalEdges`. Without `DISTINCT` the
  per-claim collapse still cross-joins a claim's weight rows against its
  rebuttal rows: a claim with two weights and two rebuttals reports `4` edges
  where there are `2`.
- `?rebuttalCount` keeps its current meaning (rebuttal **edges**) so the
  frontend's benchmark row keys still line up. `?rebuttingClaims` is new and is
  the normalized term the composite uses.
- `compositeDQI` is bounded **structurally** rather than by clamping:
  `rebuttingClaims ≤ totalClaims` by construction, and `meanJustification ∈
  [0,1]` whenever weights are in `[0,1]` — which §3.2 now requires and the tests
  assert. A clamp was rejected because it would have hidden D1: the broken case
  clamps to exactly `1.0`, a plausible-looking value.

Verified on four graph shapes (fan-out, mixed per-claim flags, duplicate
weights, weightless claims). On `CANONICAL_BUDGET_TTL` the new query returns
values **identical** to the old one — `Alex 0.82 / 0.91`, `Maria 0.95 / 0.975` —
plus clean float output where the old query emitted
`0.8199999999999999511501869165`.

#### Jc — rewritten and verified

```sparql
PREFIX ex: <http://example.org/ontology/>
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
               (COUNT(?evidence) AS ?rawEvidenceCount)
               (SUM(?evidenceWeight) AS ?rawEvidenceWeight)
        WHERE {
            {
                SELECT ?claim ?evidence
                       (MAX(COALESCE(xsd:float(?ew), 0.0)) AS ?evidenceWeight)
                WHERE {
                    ?claim (schema:isBasedOn|schema:mentions) ?evidence .
                    ?evidence ex:justificationWeight ?ew .
                }
                GROUP BY ?claim ?evidence
            }
        }
        GROUP BY ?claim
    }
    BIND(COALESCE(?rawEvidenceCount, 0) AS ?evidenceCount)
    BIND(COALESCE(?rawEvidenceWeight, 0.0) AS ?evidenceWeight)
    BIND(IF(?evidenceCount > 0, ?evidenceWeight, ?directWeight) AS ?rawJustification)
    BIND(IF(?rawJustification > 1.0, 1.0, ?rawJustification) AS ?boundedJustificationScore)
}
ORDER BY DESC(?boundedJustificationScore)
```

`PREFIX rdfs:` fixes D5. The weight policy (approved) resolves D7: **weights
come from the claim's evidence when it cites any, and from the claim's own
asserted strength otherwise.** Evidence counts as support only when it carries a
weight — an unweighted evidence node leaves the fallback in force.

The two coalescing `BIND`s exist so `?evidenceCount` reaches the UI as `0`
rather than unbound, which is the contract `EXPLAINABILITY_GRAPH.md` already
documents ("a claim with no evidence rows still appears, with `evidenceCount =
0`"). `?directWeight` and `?evidenceWeight` are new and expose which branch
produced the score, so the policy is auditable from the result rather than
inferred.

Verified on four shapes: no evidence, weighted evidence, unweighted evidence,
and weightless/duplicated weights. All columns bound in all cases.

#### Hub Centrality — corrected

```sparql
SELECT ?concept (SAMPLE(?lbl) AS ?conceptLabel)
       (COUNT(DISTINCT ?neighbour) AS ?degreeCentrality)
WHERE {
  ?concept a skos:Concept ;
           rdfs:label ?lbl .
  { ?concept ?p ?neighbour .
    FILTER(?p NOT IN (rdf:type, rdfs:label) && !isLiteral(?neighbour)) }
  UNION
  { ?neighbour ?p2 ?concept . FILTER(?p2 NOT IN (rdf:type, rdfs:label)) }
}
GROUP BY ?concept
ORDER BY DESC(?degreeCentrality)
```

Requires a new `PREFIX rdf:`. `COUNT(DISTINCT ?neighbour)` plus the filters make
the query match its own documented definition — `W_hub(c) = |{nodes connected to
c, in either direction}|`. The current query counts a `rdfs:label` **literal** as
a connected node, and counts a reciprocal pair twice.

Excluding `rdfs:label` by predicate is not enough on its own: any other
literal-valued property — `skos:prefLabel` is the one an extractor is most
likely to add to a `skos:Concept` — would still be counted as a neighbour, which
is the same defect arriving by a different predicate. A literal is not a node
the debate orbits, so the first branch filters on `!isLiteral(?neighbour)`.
Only that branch needs it: literals cannot be subjects, so nothing in the second
branch can be one.

`GROUP BY ?concept` with `SAMPLE(?lbl)` keeps the row grain at one per concept.
Grouping by the label as well would emit a row per label, so a concept carrying
two of them would appear twice in a panel that asked "what was this session
really about" — the same multi-valued-property fan-out the other presets
collapse with `SAMPLE`.

Verified: reciprocal `A↔B` → `1` (was `4`); a five-concept graph → `A=3, C=2,
D=2, B=1` (was `6, 5, 5, 4`).

#### Ti — corrected

```sparql
PREFIX ex: <http://example.org/ontology/>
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
ORDER BY DESC(?totalFloorTimeSeconds)
```

The label is pulled into the turn-level collapse rather than joined in a second
subquery, for a measured reason: a separate `OPTIONAL { SELECT ?speaker
(SAMPLE(?lbl) AS ?speakerName) … GROUP BY ?speaker }` raises
`rdflib.plugins.sparql.sparql.AlreadyBound` on every graph where no speaker is
labelled — rdflib fabricates a group for the zero-row subquery, and joining that
to the outer subquery's own fabricated group collides. Inside the turn-level
group the `SAMPLE` is ordinary aggregation: exactly one row per turn however many
labels the speaker carries, and a speaker with no label keeps an unbound
`?speakerName`, unchanged from current behaviour. The inner `GROUP BY ?speaker
?turn` collapses repeated `ex:durationSeconds` values (D4), and `MAX` means a turn
carrying two durations takes the longer one rather than their sum.

Verified: two labels → `2 turns / 105 s` (was `4 / 210`); two durations →
`1 / 50` (was `2 / 95`); single-label, labelled-absent and multi-speaker cases
all unchanged.

#### D_nd — projection fixed

Drop `?faction1` from the `SELECT`. It was never bound, and the frontend renders
columns from the row keys it receives (`Object.keys(...)`), so removing it
requires no client change. The remaining rows are identical.

#### R — audited, unchanged

`R` is correct as written: its two subqueries each return exactly one row, so it
has no fan-out, and `FILTER(?s1 != ?s2)` does precisely what its documentation
claims. `D_nd`'s join is likewise sound once the orphan variable is removed.

### 3.4 Batch evaluation

**`evaluate_presets(ttl_content: str) -> Dict[str, Any]` in `sparql.py`.** It
takes the TTL and nothing else; `user_id` and `project_id` belong to the HTTP
layer and stop there.

Placed beside `execute_query` so the preset set and the code that runs it stay in
one module, and `discourse.py` stays a thin controller. It parses the TTL once
into an `rdflib.Graph`, iterates `PRESET_QUERIES`, and executes each **through
`execute_query`, whose `(ttl_content, sparql_query)` signature is unchanged** —
no fork of the query path, and each preset still benefits from the engine's
phase-aware error reporting.

Per-preset outcomes are isolated: one failing query yields an error entry for
that preset and leaves the others intact. A parse failure fails the whole call,
since no preset can run.

Returns:

```python
{
    "ok": bool,                # parsed, and at least one preset produced rows
    "is_fallback": bool,       # TTL matches CANONICAL_BUDGET_TTL after normalization
    "health": { ... },         # health_fields(...) — see §3.5
    "results": {
        "Discourse Quality Index (DQI)": {
            "ok": True,
            "columns": [...],
            "rows": [[...], ...],
        },
        "Claim Justification Score (Jc)": {
            "ok": False,
            "error": "...",
            "phase": "parse" | "query" | "input",
        },
        ...
    },
}
```

`results` is keyed by **full preset name** because that is the key the frontend
already indexes by (`App.tsx` reads `sparqlResults[presetName]`). Slug keys would
have required a client-side mapping with no benefit.

`is_fallback` compares the submitted TTL against `CANONICAL_BUDGET_TTL` after
whitespace normalization, so a fallback graph is labelled as one rather than
presented as synthesis output. This is the honest fix available without changing
how synthesis decides to fall back.

**`POST /api/sparql/batch` in `discourse.py`.**

Takes `{"ttl": str, "user_id": str | None, "project_id": str | None}`. Validates
that `ttl` is a non-empty string, delegates to `evaluate_presets`, returns its
dict. `user_id` and `project_id` are accepted and passed through for logging and
correlation; they do not alter evaluation in this change.

The existing `/api/sparql`, `/api/presets`, `/api/health_report` and
`/api/synthesize_graph` routes keep their current contracts.

### 3.5 Health safeguard — `invariants.py`

`health_fields(ttl, graph=None)`:

1. Move the engine import **inside** the `try` (fixes D9). An import failure
   should degrade, not 500.
2. Prefer `graph_health_report`'s `procedural_equality` if the engine starts
   returning it, so the safeguard retires itself.
3. Otherwise compute it via the engine's own
   `compute_procedural_equality(rdf_graph)`, which is exported from
   `src.analytics` but **called from nowhere** — this is the missing wire
   (fixes D8, D11). It takes an `rdflib.Graph`, not a string. Pass the graph
   `evaluate_presets` already parsed; when called from the other routes, which
   pass only a TTL string, parse once here. A parse failure leaves
   `procedural_equality` as `"—"` and logs a warning rather than breaking health
   reporting that currently works.
4. The value passes through unchanged — including the two documented `1.0`
   defaults (no `ex:SpeechAct` nodes; a single speaker). Those are real
   semantics, not errors.

The remaining health keys keep coming from `graph_health_report` and are
reported as the engine computes them.

### 3.6 Documentation realignment — `EXPLAINABILITY_GRAPH.md`

The metrics dictionary describes behaviour the code does not have, in three
places that this change touches. It must move with the code:

- **Jc** — the section states "a claim with **no** evidence rows still appears,
  with `evidenceCount = 0` and `Jc = 0.0`". The approved policy supersedes the
  `Jc = 0.0` half: the score now falls back to the claim's own weight. Rewrite
  that paragraph to state the fallback explicitly, and document `directWeight`
  and `evidenceWeight`. This is a deliberate semantic change to documented
  behaviour, not an implementation detail — it belongs in the doc, and it is
  called out here so it is not mistaken for drift later.
- **DQI** — the section's heading says "mean assertion strength blended 50/50
  with rebuttal rate" but its formula reads `Σ Jc(...) / |claims|`, and DQI does
  not read `Jc`. It reads the claim's own `ex:justificationWeight`. Correct the
  formula to match the heading, document `rebuttingClaims`, and state that the
  `[0, 1]` range now holds by construction. Also correct the Jc section's claim
  that `Jc` is "usable as a term in `DQI`" — the two measure different things
  (evidence weight vs asserted strength) and DQI does not consume Jc.
- **W_hub** — state that neighbours are counted distinctly and that `rdf:type`
  and `rdfs:label` are excluded, since the current sentence ("nodes connected to
  c") does not by itself rule out the literal-counting the code was doing.
- **Procedural Equality** — the section already documents the correct formula
  and defaults. It becomes accurate rather than aspirational once §3.5 lands;
  add the batch endpoint as its route to the UI.

---

## 4. Data flow

```
transcript
   │
   ├─ builder.build_discourse_graph ──► SYSTEM_PROMPT (§3.2, constants from §3.1)
   │        │
   │        ├─ success ──► synthesized TTL ──┐
   │        └─ failure ──► CANONICAL_BUDGET_TTL ──┤
   │                                             │
   └─ POST /api/sparql/batch ──► evaluate_presets(ttl) ──► parse once ──► Graph
                                            │                              │
                                            ├─► execute_query × 6 presets ◄┘
                                            │        (§3.3, isolated failures)
                                            │
                                            └─► health_fields(ttl, graph) ◄── §3.5
                                                     │
                                                     └─ compute_procedural_equality
                                            │
                                            ▼
                        {ok, is_fallback, health, results{full preset name → …}}
```

`is_fallback` is decided at the top of `evaluate_presets`, before evaluation, by
comparing the TTL with `CANONICAL_BUDGET_TTL`.

---

## 5. Error handling

| Failure | Behaviour |
|---|---|
| TTL does not parse | whole call fails: `ok: false`, `phase: "parse"`, no `results` |
| One preset's query fails | that entry gets `ok: false` with its `phase`; other presets unaffected; call-level `ok` still reflects overall success |
| A preset returns zero rows | `ok: true`, empty `rows` — an empty result is a finding, not an error |
| Engine import fails in `health_fields` | caught inside the `try`; health degrades to `{"error": ...}` (fixes D9) |
| `compute_procedural_equality` raises | `procedural_equality` stays `"—"`, warning logged; other health keys unaffected |
| `ttl` missing / not a string | 400 from the router before evaluation |

The distinction between "returned no rows" and "failed to run" is preserved
throughout: those are different findings and the UI must be able to tell them
apart.

---

## 6. Testing

New file `tests/test_sparql_batch.py`. Functions are imported directly, per the
existing convention; `fastapi.testclient.TestClient(app)` is instantiated locally
in the HTTP test only. (Confirmed available — `httpx 0.28.1` is installed and
`TestClient` constructs against this app.)

**Fixture graph** — a synthetic deliberation carrying `ex:SpeechAct` turns with
`schema:speaker` and `ex:durationSeconds`, `schema:Person` speakers linked by
`ibis:asserts`, `ibis:Position` claims with bounded `ex:justificationWeight`,
`ibis:respondsTo` issue links, directed `ibis:rebuts`, `skos:Concept` topics, and
one claim citing a weighted evidence node.

1. **All six presets return non-zero rows** on the fixture, with every projected
   column bound on every row — the direct test of "clean columns" and of D10.
2. **Regression tests, one per defect, asserting the corrected value:**
   - D1 — a claim rebutting two others: `meanJustification` equals the claim's
     weight and `compositeDQI ∈ [0,1]`. Pins `0.6 → 0.8`, not `1.2 → 1.6`.
   - D2 — reciprocal concept pair: `degreeCentrality == 1`.
   - D3/D4 — repeated label and repeated duration: turn count and seconds equal
     the truth.
   - D5 — **every preset declares every prefix it uses.** This is a general
     invariant, not a Jc-specific assertion, so the class cannot recur.
   - D6 — `faction1` absent from D_nd's columns.
   - D7 — the fallback policy: no evidence → claim weight; weighted evidence →
     evidence weight; unweighted evidence → claim weight.
   - D10/D12 — **prompt-content assertions**: `SYSTEM_PROMPT` names every
     property the presets read (`ibis:asserts`, `ex:justificationWeight`,
     `ibis:respondsTo`, `ex:durationSeconds`, `schema:speaker`) and types
     speech acts as `ex:SpeechAct`, not `prov:Activity`. No query-side test can
     catch a prompt that instructs the model wrongly, so this asserts on the
     prompt text itself.
   - **Behaviour preservation** — on `CANONICAL_BUDGET_TTL`, DQI and Ti return
     the same values as before the change, so the rewrites are provably
     behaviour-preserving where the old queries were already correct.
3. **`evaluate_presets` contract** — `results` keyed by full preset name;
   `is_fallback` true for `CANONICAL_BUDGET_TTL` and false for the fixture;
   malformed TTL → `ok: false` with `phase: "parse"`; a preset failing in
   isolation does not remove the others.
4. **HTTP contract** — one `TestClient` test posting to `/api/sparql/batch`,
   asserting the response shape and that `health.procedural_equality` is present
   and numeric rather than `"—"`.
5. **Regression** — run `pytest tests/` in full. The suite is 421 tests
   (`docs/README.md` records 408 passing + 13 skipped); any existing test that
   asserted the old DQI/Jc/Ti/Hub values is updated to the corrected values,
   with the reason recorded in the test.

---

## 7. Risks

| Risk | Mitigation |
|---|---|
| The rewritten DQI changes values the UI already displays | Verified identical on `CANONICAL_BUDGET_TTL` (test 2, final bullet); it differs only where the old query was wrong |
| The Jc policy change alters documented behaviour | Called out explicitly in §3.6 and changed in the doc in the same commit |
| rdflib cross-joins a subquery inside `OPTIONAL` instead of joining on the shared variable | Encountered twice during design; both presets now collapse fan-out with an inner `GROUP BY` rather than a joined subquery. Noted for the implementer: **verify any new preset's row count on a fan-out graph before trusting its aggregates.** |
| Prompt-driven graph shape is not guaranteed | The presets degrade to zero rows, which test 1 catches on the fixture; the prompt is guidance, and the invariant checks still report rather than repair |

---

## 8. Out of scope

- The frontend's `BENCHMARK_CASES` literals and unconditional UI claims. The
  batch endpoint is the prerequisite for replacing them; that change is its own
  task.
- The frontend's duplicate copy of the preset queries (`App.tsx`). It holds the
  pre-rewrite bodies, so it carries D1–D4 as well as D5 — and D5 there is the
  same hygiene issue, not a parse failure. The batch endpoint is the prerequisite
  for deleting it; until then the two copies disagree, which is the reason the
  prompts and presets are generated from one vocabulary in §3.1–3.2.
- `compositeDQI`'s 50/50 weighting, and any metric's thresholds.
- Making synthesis fail loudly instead of falling back — `is_fallback` labels
  the fallback, it does not remove it.
