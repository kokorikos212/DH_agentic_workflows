# The Explainability Graph

How a transcript becomes an RDF knowledge graph, what structural guarantees
that graph carries, and what the numbers computed over it mean.

This document is the prose half of
[`src/core/discourse_graph/`](../src/core/discourse_graph/). Every claim here
has an enforcing function named next to it; if the two ever disagree, the code
is right and this file is a bug.

**Contents**

1. [Lifecycle — transcript to triples](#1-lifecycle--transcript-to-triples)
2. [The ontology](#2-the-ontology)
3. [Invariant Specification Table](#3-invariant-specification-table)
4. [SPARQL metrics dictionary](#4-sparql-metrics-dictionary)
5. [Degradation — what happens when a stage fails](#5-degradation--what-happens-when-a-stage-fails)

---

## 1. Lifecycle — transcript to triples

One function owns the whole path:
[`build_discourse_graph(text, user_id, project_id, genre=None)`](../src/core/discourse_graph/builder.py#L142).
It returns `(turtle, embedded_html, note)` and is called by
`POST /api/synthesize_graph`. Seven stages, in order, with two deterministic
checkpoints between them:

### Stage 1 — Guard

An empty corpus is refused before any API call is paid for. Returns
`("", "", "Error: empty corpus.")`.

### Stage 1.5 — Triage

[`detect_discourse_genre`](../src/core/discourse_graph/triage.py) classifies
the corpus **before** any model call, from regex cues only — no LLM, no
network. It returns one of three
[`DiscourseGenre`](../src/core/discourse_graph/triage.py) values:

| Genre | Shape | Typical cues |
| --- | --- | --- |
| `resolution` | One institution speaking with one voice | `Resolution`, `Decision No.`, `Board of Directors`, `General Assembly`, and their Greek equivalents |
| `deliberation` | Several speakers taking turns | two or more `Name:` speaker labels, or `Turn N:` markers |
| `statement` | One person, one position | neither of the above (the fallback) |

Dialogue markers are checked **before** institutional headers: a transcript
of a board meeting contains the word "resolution" and would otherwise be
classified from the wrong cue. Accent stripping makes the Greek headers match
whether or not the source capitalised them (uppercase Greek drops accents).
`coerce_genre` validates an explicit caller-supplied value; the same call
backs the genre selector's manual override and the `POST /api/triage`
pre-flight the UI uses to label the selector.

### Stage 2 — Extract

`src.pipeline.run_pipeline` (Digital_Humanities) is driven with the prompt
profile for the resolved genre
([`system_prompt_for`](../src/core/discourse_graph/builder.py#L287)) and up to
12 iterations. The prompt states the ontology, the invariants and the output
envelope, because the extraction model is the one component of this system
that cannot read the code. [`SYSTEM_PROMPT`](../src/core/discourse_graph/builder.py#L282)
remains the **deliberation** profile, so callers that predate the genre work
get the same prompt they always did.

Each profile pins what its genre must not produce: a resolution may use
`schema:Organization`, `ibis:Issue`/`Position`, `aif:supports`,
`schema:isBasedOn` and `skos:Concept` but not `ibis:rebuts`,
`aif:conflicts` or `schema:Person`; a deliberation keeps persons, speech
acts and rebuttals; a statement permits one person and one position and bans
synthetic opposition.

It states the ontology *literally* — the ten namespace declarations are
generated from `ontology.PREFIXES`, and the node classes are listed by name.
A hand-written copy would be a second source of truth that drifts, and this
one did: the prompt named no namespaces and no classes, so a live run reached
for the AIF URI that dominates its training data and typed 11 of 20 nodes
`ex:Argument`, a local class nothing downstream recognizes. Both defects are
the same defect, and both are now fixed at the source rather than only caught
by [Invariant V](#3-invariant-specification-table) after the fact.

The response arrives in one of three shapes, all legitimate:

| Shape | Meaning | Handling |
| --- | --- | --- |
| Turtle inline | `"@prefix"` present in the string | used directly |
| JSON envelope | `{"ttl": "…"}` | [`_ttl_from_json`](../src/core/discourse_graph/builder.py#L104) |
| Neither | the writer tool persisted it instead | [`_ttl_from_sandbox`](../src/core/discourse_graph/builder.py#L118) adopts the newest `.ttl` in the project sandbox |

### Stage 3 — Clean

[`clean_ttl`](../src/core/discourse_graph/repair.py#L27) strips markdown code
fences. Pure string work, cannot fail, and needed more often than any other
fix: models trained on chat data habitually answer with ` ```turtle ` fences,
and rdflib rejects the fence as syntax.

### Stage 4 — Validate

[`ttl_parses`](../src/core/discourse_graph/repair.py#L45) is the gate. It asks
rdflib whether the cleaned text is valid Turtle. **This is the single point
that decides whether an LLM response may reach the canvas.**

### Stage 5 — Repair

Only if stage 4 said no. [`repair_ttl`](../src/core/discourse_graph/repair.py#L62)
spends one **paid** LLM round-trip asking the model to fix its own syntax,
truncating to 6000 characters. It never raises: every failure — no key,
network error, malformed JSON, a model that answers with prose — collapses to
`""` so the caller has one branch to write.

The ordering is deliberate: cleaning is free, validation is cheap and local,
repair costs money.

### Stage 5.5 — Genre enforcement

[`enforce_genre_constraints`](../src/core/discourse_graph/constraints.py) runs
after repair and before verification, and only on a response that did **not**
fall back to the benchmark graph. It is deterministic triple rewriting,
because the prompt asks for a constraint and the graph must be guaranteed to
hold it: a model that ignores `FORBIDDEN PREDICATES` cannot ship a false
rebuttal.

| Genre | Rewrite |
| --- | --- |
| `resolution` | every `ibis:rebuts`/`aif:conflicts` becomes `aif:supports` (self-loops are dropped); every `schema:Person` and `ex:SpeechAct` node is removed |
| `statement` | Positions not grounded by `ibis:respondsTo` or a positive relational edge are removed as synthetic counter-claims; all surviving rebuttal edges are dropped; only the person asserting the most surviving Positions is kept |
| `deliberation` | vocabulary is left alone; only isolation binding applies |

Every genre then binds isolated subject nodes to the root `ibis:Issue` —
Positions by `ibis:respondsTo`, other nodes by `schema:about` — so Invariant
I is enforced structurally rather than hoped for. Every rewrite appends a
sentence to the `note`, so the UI reports exactly what was changed.
Isolation binding is skipped when there is no root Issue, and the note says
so when there were candidates to bind.

### Stage 6 — Verify

[`verify_invariants`](../src/core/discourse_graph/invariants.py#L281) parses
the document and reports per-invariant verdicts for I–V. The verdicts are
logged and folded into the `note`; **the graph is reported on, never
rejected.** A violation is information about the extraction, not a reason to
withhold the canvas.

### Stage 7 — Render

[`build_embedded_graph_html`](../src/core/discourse_graph/visualizer.py#L572)
produces the self-contained Vis.js document, with the CDN references rewritten
to the locally vendored `vis-network` assets so the canvas renders offline.

### The `note`

The `note` returned alongside the Turtle is the honest record of provenance —
it says which stages degraded and how much of the response is the user's
corpus versus scaffolding. It is surfaced in the UI and should never be
dropped: a graph that silently fell back to the benchmark document while
claiming to describe the user's debate is the failure mode this field exists
to prevent.

---

## 2. The ontology

Canonical namespaces, defined once in
[`ontology.py`](../src/core/discourse_graph/ontology.py):

| Prefix | Namespace | Used for |
| --- | --- | --- |
| `ibis` | `http://purl.org/ibis#` | Issue / Position / `respondsTo` / `rebuts` / `asserts` / `endorses` |
| `aif` | `http://www.arg.tech/aif#` | `I-node`, `conflicts`, `supports`, and `aif:claimText` for verbatim wording |
| `skos` | `http://www.w3.org/2004/02/skos/core#` | `Concept` — the topics a debate orbits |
| `prov` | `http://www.w3.org/ns/prov#` | Provenance (`wasAttributedTo`) |
| `schema` | `https://schema.org/` | `Person`, `Organization`, `isBasedOn`, `mentions`, `speaker` |
| `ex` | `http://example.org/ontology/` | Local terms: `justificationWeight`, `SpeechAct`, `durationSeconds` |
| `nif` | `http://persistence.uni-leipzig.org/nlp2rdf/ontologies/nif-core#` | `anchorOf` — the verbatim span an evidence node is grounded in |

Two URIs are load-bearing and easy to get wrong:

- **`http://www.arg.tech/aif#`**, not `http://www.arg.dundee.ac.uk/aif#`.
- **`https://schema.org/`**, not `http://schema.org/`.

Both wrong forms appear in circulation. rdflib treats each as a *different*
node, so adopting one silently splits the graph in two without raising
anything — which is precisely what
[Invariant V](#3-invariant-specification-table) catches.
`LEGACY_NAMESPACE_ALIASES` in `ontology.py` maps the drifted forms to the
canonical ones so the violation can be reported with its correction.

That table is **derived, not hand-listed**: every entry contributes its
`http`/`https` twin, and so does every canonical namespace. The rule is
scheme-insensitive because the drift is. A live synthesis run emitted
`https://www.arg.dundee.ac.uk/aif#` — the *other scheme* of a listed host —
and a hand-written table carrying only the `http://` spelling let all 20
mis-typed claim nodes pass as canonical.

The twin rule does not make `normalize_namespace` scheme-blind, which would be
self-defeating: the twin of the legacy `http://schema.org/` is the canonical
`https://schema.org/`, so a blind match would flag the correct Schema.org
namespace as drift from itself and fail every valid graph. Twins that are
themselves canonical are therefore skipped.

### The two-label rule

Every Issue and Position carries **two** pieces of text, and they are not
interchangeable:

| Property | Content | Example |
| --- | --- | --- |
| `rdfs:label` | a 3–7 word **summary**, generated | `"Allocate surplus to computing labs"` |
| `aif:claimText` | the **verbatim** transcript wording | `"We must prioritize lab equipment. Modernizing our computing labs directly impacts academic output."` |

The label is for the canvas, where a full sentence is unreadable at node size.
The claim text is for the record — it is the evidence a reader checks the
summary against, so it must never be paraphrased. Invariant IV enforces the
first bound; nothing enforces the second, which is why the synthesis prompt
asks for `verbatim aif:claimText` explicitly.

---

## 3. Invariant Specification Table

Five structural rules. They are the same rules the synthesis prompt asks the
LLM to respect, restated as checks that run against the resulting Turtle —
because a rule that is only *requested* is not a guarantee.

All five live in [`invariants.py`](../src/core/discourse_graph/invariants.py)
and are registered in the `CHECKS` tuple.

| # | Invariant | What it protects | Enforcing function | Fails when |
| --- | --- | --- | --- | --- |
| **I** | Single-component connectivity | One debate, not a pile of islands. A fragmented graph means the extraction never related the claims to the issue. | [`check_connectivity`](../src/core/discourse_graph/invariants.py#L95) | Union-find over URI↔URI links finds more than one component. Orphans — nodes attached only by a literal — are counted and named, since a claim that relates to nothing is extraction noise even though it carries a label. |
| **II** | Phatic noise purge | Backchannels ("Okay.", "Yeah.", "Mm-hmm") are turn-taking, not deliberation. They must never become nodes. | [`check_phatic_noise`](../src/core/discourse_graph/invariants.py#L147) | Any `rdfs:label` whose **every** word is a phatic token. So `"Okay, so"` and `"Yeah right"` fail, while `"So the budget"` does not. Scanned by label, not by `rdf:type` — a backchannel that reached the graph is usually untyped, which is exactly the case this exists to catch. |
| **III** | Directed rebuttals | `rebuts`/`conflicts` must link two *distinct, typed* Positions. A self-loop or an untyped endpoint silently corrupts every conflict metric. | [`check_directed_rebuttals`](../src/core/discourse_graph/invariants.py#L174) | Three ways, all checked: a **self-loop** (`A rebuts A` — a claim cannot conflict with itself); a **literal object** (no position at the other end); an **untyped endpoint** (not an `ibis:Position`/`aif:I-node`, so the metrics that join through `ibis:asserts` will not see it). |
| **IV** | Concise labels (3–7 words) | Keeps the canvas readable and holds verbatim wording in `aif:claimText` where it belongs. | [`check_label_bounds`](../src/core/discourse_graph/invariants.py#L212) | A label over 7 words (any node), or under 3 words **on an `ibis:Issue` / `ibis:Position`**. The floor is scoped deliberately — see below. |
| **V** | Canonical URI normalization | One namespace per concept. A drifted IRI is a different node to rdflib, so it fractures the graph with no error raised. | [`check_uri_canonicalization`](../src/core/discourse_graph/invariants.py#L239) | A **drifted namespace** (`http://schema.org/` for `https://schema.org/`), an **empty local name** (`http://purl.org/ibis#` — a node nothing can refer to), or **whitespace in the local name** (the signature of an LLM interpolating a sentence into an IRI). |

### Note on Invariant IV's floor

A literal 3–7 bound on *every* label would flag the canonical benchmark graph
itself: `ex:Speaker_Alex rdfs:label "Representative Alex"` is two words, and
correct. The asymmetry is the point —

- The **3-word floor** applies only to `ibis:Issue` and `ibis:Position`, whose
  labels are machine-generated summaries of a full sentence. Two words there
  means the summarization dropped the proposition.
- The **7-word ceiling** applies to every labelled node, because it is what
  the canvas actually enforces —
  [`GraphBuilder.abstract_label`](../src/core/discourse_graph/visualizer.py#L126)
  truncates past it and the verbatim wording stays in the `aif:claimText`
  hover tooltip.

A `schema:Person` label is a proper name, held to the ceiling only.

### What the checks deliberately do not do

`verify_invariants` **never raises on a violating graph.** A verifier that
throws is useless for reporting. The only failure mode is an unparseable
document, which comes back as a top-level `{"ok": False, "error": …}` — an
unparseable graph has no structure to check, and saying so beats five
meaningless verdicts.

The return shape:

```python
{"ok": bool, "triples": int,
 "invariants": [{"id", "name", "passed", "detail", "violations"}, …],
 "failed": ["IV", …]}
```

### Two readings of "health", and why both exist

| Function | Answers | Engine | Where |
| --- | --- | --- | --- |
| `verify_invariants` | Is the **document** well-formed? | rdflib only | this repository |
| `health_fields` | Is the **debate** it describes healthy? | Digital_Humanities `src.analytics.health_diagnostics` | this repository, adapter |

`health_fields` reshapes DH's `graph_health_report` into the `HealthReport`
interface in `frontend/src/api.ts`, and reports failures as `{"error": …}` so
a diagnostics outage degrades the panel rather than failing the request. The
two are complementary, not duplicates — a graph can be impeccably well-formed
while describing a debate in which nobody engages anybody.

`health_fields(ttl, graph=None, genre=None)` accepts the same genre the
synthesis ran with. A resolution or a statement has no speaker turn-taking,
so floor time cannot be unequal by construction: those genres report the
numeric `procedural_equality` of `1.0` directly instead of asking the engine
to compute a Gini over speech acts that do not exist. An unknown or absent
genre falls back to the normal computation.

---

## 4. SPARQL metrics dictionary

Six metrics, defined in
[`PRESET_QUERIES`](../src/core/discourse_graph/sparql.py#L46). They live next
to the ontology because a metric whose query is not readable beside the
vocabulary it joins over is a number nobody can audit.

**Execution is delegated.** The queries are this repository's; the executor is
not. `execute_query` reaches Digital_Humanities' `src.queries.execute_sparql`,
which is phase-aware about parse-vs-query errors and returns a genuinely empty
frame for a query with no matches. An earlier revision of this module returned
canned DataFrames of plausible-looking speakers and scores when rdflib was
unavailable — fabricated deliberation metrics presented as query output. That
branch is gone; a failure now reports its error.

Every preset is also available in one call: `POST /api/sparql/batch` returns
all six result sets plus the health panel for a single document. That endpoint
is the route the UI uses, because metrics fetched separately can describe
different graphs without saying so.

### Summary

| Preset | Symbol | Reads | Range |
| --- | --- | --- | --- |
| Discourse Quality Index | `DQI` | per speaker: mean justification blended 50/50 with rebuttal rate | [0, 1] |
| Claim Justification Score | `Jc` | per claim: weight of supporting evidence, bounded | [0, 1] |
| Discourse Reciprocity | `R` | cross-speaker interaction rate | [0, 1] |
| Procedural Floor Time Distribution | `Ti` | speaking seconds per participant | ≥ 0 s |
| Hub Centrality | `W_hub` | degree centrality per `skos:Concept` | ≥ 0 |
| Node Divergence | `D_nd` | Issue → competing positions | rows |

### `Jc` — Claim Justification Score

> Per claim: the weight of supporting evidence, **bounded at 1.0**.

```sparql
?claim a ibis:Position ; rdfs:label ?claimLabel .
OPTIONAL { ?claim (schema:isBasedOn|schema:mentions) ?evidence .
           ?evidence ex:justificationWeight ?weight . }
```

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

### `R` — Discourse Reciprocity

> Cross-speaker interaction rate: the share of claims answered by someone else.

```sparql
VALUES ?predicate { ibis:rebuts aif:conflicts ibis:respondsTo ibis:reframes }
?c1 ?predicate ?c2 . ?s1 ibis:asserts ?c1 . ?s2 ibis:asserts ?c2 .
FILTER(?s1 != ?s2)
```

```
R = |{cross-speaker claim responses}| / |{claims}|
```

The `FILTER(?s1 != ?s2)` is the whole metric. Without it this counts *edges*
and measures how much was said; with it, it counts only exchanges where the
second claim came from a different speaker — a monologue scores 0 however long
it runs.

`R` is the deliberative counterpart to `Ti` below: floor time says who
*spoke*, reciprocity says whether anyone *answered*.

**Reading it:** `R → 1` is a genuine exchange. `R ≈ 0` with high `Ti` is a
series of statements, and the health panel's `is_healthy` flag does not catch
it on its own — `R` is where that shows up.

### `DQI` — Discourse Quality Index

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

### `Ti` — Procedural Floor Time Distribution

> Speaking seconds per participant, from reified `ex:SpeechAct` turns.

```sparql
?turn a ex:SpeechAct ; schema:speaker ?speaker ; ex:durationSeconds ?duration .
```

Unlike the metrics above this is a **distribution, not a score** — one row per
speaker, and the interesting content is the spread, not any single row. It is
the input to Procedural Equality below, which is where the spread becomes a
number.

Each turn is collapsed to one row before the sum, so a speaker carrying two
`rdfs:label` values does not double their own floor time. A turn whose
`ex:durationSeconds` is not a number counts as a turn and contributes `0.0`
seconds: the speaker did speak, and the missing duration is not grounds for
dropping them from an equality measure.

### Procedural Equality — `1 − G_time`

Computed by Digital_Humanities' `src.analytics.health_diagnostics.compute_procedural_equality`,
not by a preset here, because it is a property of a distribution rather than a
query result. It reaches the UI through `health_fields`, which calls that
function directly: `graph_health_report` does not return the value, so before
that call was wired the panel showed an em dash for every graph.

```
G_time = Σᵢ Σⱼ |xᵢ − xⱼ| / (2 n² x̄)        Gini over per-speaker floor time
Q_proc = 1 − G_time                         ∈ [0, 1]
```

`0` is one voice holding the entire floor; `1` is every speaker perfectly
equal. **Read it as equality of airtime, not of quality** — a debate where one
speaker dominates because the others had nothing to say still scores poorly,
and that is the intent: the metric measures the procedure, not the merits.

Two defined defaults, both `1.0` (perfect equality):

- no `ex:SpeechAct` nodes at all — nothing was reified, so there is no
  inequality to report (logged as a warning);
- a single speaker holds the floor — with n = 1 there is no distribution.

Both are worth distinguishing from a genuine `1.0` over several speakers when
reading the panel.

### `W_hub` — Hub Centrality

> Degree centrality per `skos:Concept`: which topics the debate actually
> orbits.

```
W_hub(c) = |{ distinct nodes connected to c, in either direction }|
```

Counted over both directions via `UNION`, because a concept that is only ever
an object is still central — but the count is `DISTINCT`, excludes `rdf:type`
and `rdfs:label`, and ignores literals. Without those exclusions a concept
scores 2 before any topical edge is considered, and the ranking partly measures
how many classes, labels and `skos:prefLabel` strings a node happens to carry
rather than what the debate orbits. One row per concept: a concept with two
labels is one topic, not two.
`ORDER BY DESC(?degreeCentrality)` puts the debate's actual subject matter at
the top — useful for the question "what was this session really about", which
is often not what the agenda said.

### `D_nd` — Node Divergence

> Issue → competing positions, for faction detection.

Returns one row per `(issue, position₁, position₂)` triple where both
positions `respondsTo` the same issue and one `rebuts` the other. This is the
structural signature of a live disagreement: two claims about the same
question, in conflict. An issue with **one** position is a statement, not a
disagreement, and produces no row — which is itself the finding. The result
carries the issue and the two position labels; faction detection reads the
pair, so the query projects no faction column of its own.

### Companion measures from the health report

Three more numbers reach the UI through `health_fields`, computed by DH over a
NetworkX projection of the graph rather than by SPARQL:

| Measure | Formula | Reads |
| --- | --- | --- |
| Connectivity ratio | `\|V_mutually reframing\| / max(1, \|V_isolated\|)` | Nodes in an `ibis:reframes`/`ibis:resolves` edge, over degree-0 nodes. `inf` when nothing is isolated, reported as `total_nodes`. |
| Fragmentation index | `F = 1 − \|C_max\| / \|V\|` | `0.0` is fully connected; approaching `1.0` is severe fragmentation. |
| Siloed components | WCCs of size ≥ 2 with **zero** cross-component `reframes`/`resolves`/`supports`/`conflicts` edges | Echo chambers deliberation cannot penetrate. |

The verdict derives from those three, in this precedence:
`siloed` (any silo) → `fragmented` (`F > 0.5`) → `healthy`. `empty` for a
graph with no nodes.

---

## 5. Degradation — what happens when a stage fails

Failure is always survivable. Every stage that can fail has a defined
degradation, ending at
[`CANONICAL_BUDGET_TTL`](../src/core/discourse_graph/builder.py#L55) — a
hand-written IBIS/AIF graph of a university budget debate, valid and
invariant-satisfying — so `POST /api/synthesize_graph` returns a renderable
document even when the LLM, the network or the key vault are unavailable.

| Stage | Failure | Result |
| --- | --- | --- |
| 1 Guard | empty corpus | `("", "", "Error: empty corpus.")` |
| 2 Extract | pipeline raised | `note` records it → benchmark fallback |
| 2 Extract | no inline TTL, nothing in sandbox | `note` records it → benchmark fallback |
| 3 Clean | — | cannot fail |
| 4 Validate | does not parse | stage 5 |
| 5 Repair | no key / network / prose answer | benchmark fallback |
| 6 Verify | document unparseable | reported in `note`, canvas still renders |
| 7 Render | — | cannot fail on a parsed graph |

The canvas, the SPARQL lab and the health panel all work on whatever survives,
which is the point: a degraded answer that says so is more useful than an
error page, and the `note` is what keeps "degraded" from becoming "silently
wrong".

### What is *not* degraded

Invariant violations do not block rendering, and that is a deliberate
asymmetry: the invariants are a *report* on the extraction, and a reader who
can see a fragmented graph alongside the note saying `Invariant violations:
I, IV` is better served than one who sees an error page. The failure this
guards against is the opposite one — a violation that nobody is told about.

---

## Related

- [README.md](README.md) — the studio as a whole: layout, setup, REST API
- [`src/core/discourse_graph/`](../src/core/discourse_graph/) — the code this
  documents, module by module
- [`scripts/legacy/README.md`](../scripts/legacy/README.md) — retired entry
  points, including the old `validate_pipeline.py`
