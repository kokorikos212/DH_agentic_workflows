# Genre-Adaptive Ontology Extraction — Design

**Date:** 2026-10-18
**Status:** approved (user-approved defaults and deterministic enforcement)
**Supersedes:** the single deliberation profile in `builder.SYSTEM_PROMPT`

## Intent

The synthesis pipeline currently applies one Habermasian deliberation schema to
every corpus. Benchmarks against institutional resolutions, single-source
declarations and uni-directional statements exposed four failures:

1. Supportive sub-clauses of one resolution receive `ibis:rebuts` /
   `aif:conflicts` edges.
2. Explicit agreement is inverted into a counter-claim.
3. The model fabricates officers (`schema:Person`) and evidence
   (`ex:Evidence`) to satisfy the schema.
4. A single-source statement grows a synthetic counter-position, fragmenting
   the graph.

The fix is genre-adaptive extraction: detect the discourse genre before
synthesis, select a profile that states only that genre's allowed vocabulary,
then enforce the profile's hard bans deterministically after extraction.

## Genres

| Enum member | API value | Shape |
|---|---|---|
| `SINGLE_INSTITUTIONAL_RESOLUTION` | `resolution` | One collective `schema:Organization`, consensus, no turn-taking |
| `MULTI_SPEAKER_DELIBERATION` | `deliberation` | Multiple `schema:Person` speakers, reified turns, explicit conflict |
| `SINGLE_POSITION_STATEMENT` | `statement` | One `schema:Person`, one position, no intra-text opposition |

## Approved decisions

1. **Triage is deterministic** — regex and speaker cues, no LLM call.
2. **`SYSTEM_PROMPT` remains the deliberation profile**, so the existing
   prompt-contract tests and the default frontend behavior are unchanged.
3. **`health_fields(ttl, graph=None, genre=None)`** — `genre` is an optional
   keyword. Single-source genres report numeric `1.0` for
   `procedural_equality`, never `"N/A"`.
4. **Enforcement lives in Talos**, not in the vendored engines. `engines/` is
   synced from upstream and is not patched for this feature.
5. **Frontend types and the visualizer** learn `schema:Organization`,
   `ibis:endorses` and `aif:supports`.
6. **All existing tests must pass** (the suite currently collects 515).

## Deterministic enforcement

Prompting is necessary but not sufficient: offline regression tests and
academic evaluation cannot depend on stochastic compliance. After the
extraction result parses, `constraints.enforce_genre_constraints(ttl, genre)`
rewrites it:

### Resolution

- Every `ibis:rebuts` / `aif:conflicts` edge is removed.
  - A self-loop is dropped.
  - Any other edge is rewritten as `aif:supports` (the propositions are
    sub-clauses of the same collective motion).
- Every `schema:Person` and `ex:SpeechAct` node is removed, with all incident
  triples. Individual officers and turn-taking are not part of this genre.
- Evidence links (`schema:isBasedOn`) and `nif:anchorOf` grounding are left
  untouched.

### Statement

- Positions with no grounding (`ibis:respondsTo` or a positive relational
  predicate to another position) are removed as synthetic counter-claims,
  together with their incident triples.
- All remaining rebuttal/conflict edges are removed.
- All but one `schema:Person` are removed. The retained speaker is the one
  asserting the most positions; ties break on IRI order.
- Genuine supporting sub-claims and evidence links survive.

### Deliberation

No structural rewriting. Rebuttals, conflicts, people, speech acts and
endorsements are preserved.

### All genres

After the genre rules, isolated URI nodes are bound to the root `ibis:Issue`:
a `ibis:Position` receives `ibis:respondsTo`; any other node receives
`schema:about` from the issue. If no `ibis:Issue` exists, binding is skipped
and the note says so — the graph is not given an invented root.

## Evidence grounding

Every profile instructs the model that an `ex:Evidence` node must carry a
verbatim factual reference from the corpus in `nif:anchorOf` (NIF 2.0). If no
study, audit or metric is cited, no evidence node is emitted. A standalone
position is valid.

## Non-goals

- Semantic agreement detection beyond the explicit-cue rule in the
  deliberation prompt.
- Automatic extraction of the issuing organization's name.
- Changing the seven-stage builder contract, the five invariants, or the
  SPARQL presets.
- Editing `engines/`.

## Anti-goals

- A genre classifier that calls the LLM (latency, cost, and non-determinism).
- Dropping nodes or edges silently; every deterministic rewrite is named in
  the synthesis `note`.
- Fabricating an organization, issue or evidence node to satisfy a schema.
