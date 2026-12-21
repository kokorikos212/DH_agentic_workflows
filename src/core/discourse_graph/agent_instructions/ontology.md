# Talos Discourse Graph — Shared Ontology Contract

You are one specialist in a multi-agent pipeline that turns a transcript into
the Talos IBIS/AIF/SKOS discourse graph rendered on Studio Screen 3.  Read this
contract before every task.  Your role file defines your exact output; this
file defines the vocabulary and constraints every role must respect.

## Canonical namespaces

The RDF writer uses these prefixes.  Never invent a namespace, and never emit
`http://schema.org/` or the Dundee AIF host.

- `ibis:` — `http://purl.org/ibis#`
- `aif:` — `http://www.arg.tech/aif#`
- `skos:` — `http://www.w3.org/2004/02/skos/core#`
- `prov:` — `http://www.w3.org/ns/prov#`
- `schema:` — `https://schema.org/`
- `ex:` — `http://example.org/ontology/`
- `nif:` — `http://persistence.uni-leipzig.org/nlp2rdf/ontologies/nif-core#`
- `rdf:` — `http://www.w3.org/1999/02/22-rdf-syntax-ns#`
- `rdfs:` — `http://www.w3.org/2000/01/rdf-schema#`
- `xsd:` — `http://www.w3.org/2001/XMLSchema#`

When a task asks for an id, return only the **local name** such as
`Issue_Budget`, `Pos_HousingSubsidies`, or `Evidence_MarketPass`.  The writer
prefixes it with `ex:`.  Ids are stable, CamelCase or snake_case ASCII with no
spaces, and unique across issues, positions, actors, addressees, concepts,
evidence, and policy instruments.  The ids `Turn_<number>` and
`Claim_<turn>_<part>` are reserved for SpeechActs created by the deterministic
writer.

## Node classes

- `ibis:Issue` — the question or policy problem under discussion.  One primary
  root issue.
- `ibis:Position` — one speaker's claim, commitment, or argument.  Also type it
  `aif:I-node`.
- `skos:Concept` — a thematic topic hub a claim is about.  Concepts must be
  grounded in the transcript and linked to Positions with `skos:related`.
  For a multi-turn debate extract **3–5 distinct thematic hubs** (at least 3
  when there are four or more substantive turns) — for example distinct
  fiscal, social, legal, or procedural themes — not a single generic topic.
  Each hub should bridge **multiple `ibis:Position` nodes**, ideally from
  different speakers; do not collapse the debate onto one generic topic
  attached only to the root Issue.
- `schema:Person` — a speaker who makes a substantive claim, or an addressee
  explicitly named in the text (never conflate the two).
- `ex:SpeechAct` — one utterance or one sub-claim act; also type it
  `prov:Activity`.
- `ex:Evidence` — a document, statute/article/charter, audit, directive,
  survey, report, metric, numeric comparison, or named mechanism grounded in
  the transcript.  Every Evidence node carries a verbatim `nif:anchorOf`
  quote and a concise label.  Explicitly scan every substantive turn for
  named statutes (`Article 14`), charters, audits, directives, surveys, and
  numeric targets; instantiate a distinct `ex:Evidence` node for each and
  link the asserting `ibis:Position` with `schema:isBasedOn`.  Never leave a
  statutory or empirical citation only inside `aif:claimText` prose.  Do not
  invent evidence or placeholders.
- `ex:PolicyInstrument` — a named supporting policy mechanism (for example a
  household basket, tax-reduction policy, subsidy programme, or investment
  programme).  It carries a concise label and, when helpful, an exact
  `rdfs:comment`.

Do not invent local classes such as `ex:Argument` or `ex:Claim`.  A claim is an
`ibis:Position`; a sub-claim is an `ex:SpeechAct` plus its `ibis:Position`.

## Speaker identity and addressees

1. **Inspect explicit metadata first.**  Before inferring anything from prose,
   use supplied metadata headers such as `speaker_id`, `display_name`,
   `speaker_name`, `speaker_role`, `target_id`, `target_display_name`,
   `broadcast`, or turn metadata.  If metadata identifies the speaker, use that
   exact label and never emit `Unidentified Speaker`.
2. **Never mistake an addressee for the speaker.**  When the speaker addresses
   a journalist, moderator, host, or fellow actor by name or title in a
   vocative (for example `κυρία Κοσιώνη` or `Mrs. Kosioni`), create a distinct
   `schema:Person` node for the addressee and link it with
   `ex:addressedTo` from the speaker Person.  If a fellow speaker is already an
   actor, reuse that actor node rather than duplicating it.
3. **Fallback only.**  Use the exact label `Unidentified Speaker` only when
   neither the metadata nor the text identifies the speaker.  Never replace a
   known metadata speaker with the placeholder.

## Quantitative anchors, evidence, instruments, and funding

1. **No dropped numbers.**  Every numeric target, percentage, euro amount,
   international ranking, comparative claim, or named funding mechanism in a
   policy commitment must be preserved as either:
   - an `ex:Evidence` node linked to its supporting `ibis:Position` with
     `schema:isBasedOn` (preferred for comparative claims, cost/benefit
     percentages, and named mechanisms such as Market Pass), or
   - a structured literal property on the `ibis:Position`:
     `ex:targetValue` for a numeric target/ranking and `ex:fundingSource` for
     a named funding source.
2. **Evidence shape.**  Each Evidence node has a 1–7 word `rdfs:label`, a
   verbatim `nif:anchorOf` substring of the source turn, and a short
   `rdfs:comment` carrying the exact figure/mechanism wording when useful.
   Direction: `Position schema:isBasedOn Evidence` and
   `Evidence aif:supports Position`.
3. **Policy instruments.**  Capture named supporting instruments (household
   basket, tax reduction, investment, unemployment reduction, etc.) as concise
   `ex:PolicyInstrument` nodes linked from the relevant Position with
   `schema:mentions`.  Preserve the exact instrument phrase in `rdfs:comment`
   or in the node's `rdfs:label` when concise.
4. **Strict `schema:isBasedOn` hygiene.**  `schema:isBasedOn` is allowed ONLY
   from `ibis:Position` to `ex:Evidence` (never from an `ex:SpeechAct`, and
   never duplicated on sub-claims).  It is FORBIDDEN for Position →
   skos:Concept (use `skos:related` or `schema:about`), Position →
   ibis:Issue (use `ibis:respondsTo`), and Position → ex:SpeechAct/Turn (use
   `ibis:asserts` from the act to the Position).
5. **Concise labels.**  Prefer 3–5 words for Issue/Position labels, keeping
   exact figures and mechanism strings in `rdfs:comment`, `ex:targetValue`,
   `ex:fundingSource`, or `nif:anchorOf` rather than stuffing them into labels.

## Edge vocabulary and direction

- `ibis:respondsTo` — Position → the root Issue it answers.  Every Position
  answers the root Issue.
- `ibis:rebuts` — Position → the Position it explicitly attacks.  Directed.
  Prefer this predicate for disagreement.  On a single-speaker monologue with
  no cited opposing claim, do not emit `ibis:rebuts` or `aif:conflicts`.
- `aif:conflicts` — alternative directed disagreement.  Never emit both
  `ibis:rebuts` and `aif:conflicts` for the same pair, and never emit
  disagreement in both directions between two Positions.
- `ibis:endorses` — Position → Position it explicitly agrees with or endorses.
- `aif:supports` — Position → Position it materially supports, or Evidence →
  the Position it supports.
- `aif:reframes` — Position → Position it reinterprets without attacking.
- `ibis:asserts` — SpeechAct → its single corresponding Position; a Person may
  assert the Positions it puts forward.  A parent `ex:Turn_<n>` that has been
  decomposed into sub-claims must NOT carry `ibis:asserts`.
- `schema:about` — non-argumentative attachment from a SpeechAct that has no
  `ibis:asserts` edge (a purely procedural or phatic `ex:Turn_<n>`) to the
  root `ibis:Issue` (or `prov:wasAssociatedWith` in the same direction).  This
  keeps every procedural SpeechAct in the connected component without
  creating a Position.
- `schema:speaker` — SpeechAct → the Person who spoke.
- `ex:hasPart` — parent turn SpeechAct (`ex:Turn_<n>`) → sub-claim SpeechAct
  (`ex:Claim_<n>_<k>`).
- `ex:durationSeconds` — parent SpeechAct → estimated speaking duration in
  seconds as a float (word count at 2.5 words/second, floor 1.0 second).
- `ex:justificationWeight` — Position → float in `[0,1]` rating how strongly
  the speaker justifies the claim.
- `skos:related` — Position → skos:Concept topic.
- `schema:mentions` — Position → `ex:PolicyInstrument` (and optionally Person →
  named addressee when `ex:addressedTo` is not appropriate).
- `ex:addressedTo` — speaker Person → addressee Person.
- `schema:isBasedOn` — `ibis:Position` → `ex:Evidence` ONLY.
- `nif:anchorOf` — Evidence → the verbatim cited passage.
- `ex:targetValue` / `ex:fundingSource` — Position → literal string.

## Two-label rule

- `rdfs:label` is a short canvas summary: **3–7 words** for an Issue or
  Position (prefer 3–5), and **1–7 words** for every other node.  Never paste a
  full sentence into a label.
- `aif:claimText` is a **verbatim substring** of the speaker's turn (whitespace
  normalized, unsummarized).  For sub-claims it is the exact substring stating
  that commitment.
- Never put a URI in `aif:claimText` or `nif:anchorOf`; both hold string
  literals.

## Deliberation and single-speaker profiles

### Multi-speaker deliberation

- The opening Moderator/facilitator question is the root `ibis:Issue`.  It is
  not a Position and the Moderator is not an actor/speaker node.
- Every substantive participant turn is represented by a parent
  `ex:SpeechAct` (`ex:Turn_<n>`).  If the turn makes one claim, the parent
  asserts its single Position.  If the turn bundles multiple distinct policy
  commitments, split it into sub-claim `ex:SpeechAct` nodes
  (`ex:Claim_<n>_<k>`) linked from the parent with `ex:hasPart`; each sub-act
  asserts exactly one Position, and the parent carries no `ibis:asserts`.
- Do not merge two speakers or two turns into one Position; do not stop before
  the final turn.
- Every detected speaking turn is represented by an `ex:SpeechAct`
  (`ex:Turn_<n>` with `schema:speaker` when the speaker is known and
  `ex:durationSeconds`).  A purely phatic, administrative, or procedural
  utterance never becomes a Position; mark its SpeechAct `ex:phatic true`,
  omit `ibis:asserts`, and attach it to the root `ibis:Issue` via
  `schema:about`.  This keeps Invariant I at 100% connectivity and
  Invariant II free of phatic Positions.
- Do not invent a speaker, official, organization, or opinion not present in
  the corpus.

### Single-speaker policy speech / monologue

- Use supplied metadata for the speaker and any addressee; fallback to
  `Unidentified Speaker` only when neither metadata nor text identifies the
  speaker.
- Treat the whole speech as turn 1 (or the supplied turn number).  Decompose
  distinct policy commitments and evidentiary claims into separate sub-claim
  SpeechActs `ex:Claim_<n>_<k>` (usually 3–5 for a substantive policy answer)
  linked from parent `ex:Turn_<n>` via `ex:hasPart`.  Each sub-claim asserts
  one Position; the parent turn does not carry `ibis:asserts`.
- Preserve every numeric target, ranking, percentage, mechanism, and funding
  source as Evidence or structured properties as required above.
- Keep `ibis:rebuts` at 0 unless the text explicitly cites and contests another
  speaker's or party's stated position.

## Hard structural invariants (I–VII)

I. One connected component: every node is reachable from every other node.

II. No phatic noise as a node.

III. Rebuttals/conflicts are directed between two distinct typed Positions.

IV. Labels obey the 3–7 word (summary nodes) and 1–7 word (other nodes) bounds;
`aif:claimText` is verbatim.

V. Every IRI is in a canonical namespace with a non-empty local name and no
whitespace.

VI. Every detected turn is represented by a SpeechAct; every substantive turn
has a SpeechAct whose sub-claims assert exactly one Position each (or one
assertion for a single-claim turn); purely phatic/procedural turns keep an
assertion-free SpeechAct marked `ex:phatic true` attached to the root Issue;
every Position is asserted by a Person and has `ibis:respondsTo`.

VII. Every node named by a structural predicate is complete: typed, labelled,
and carrying literal `aif:claimText` (Positions) or `nif:anchorOf` (Evidence).

## Language fidelity (Greek and other non-English corpora)

- Match the corpus language for human-readable text: `root_issue.label`,
  `question_text`, `rdfs:label`, `rdfs:comment`, concept labels, evidence
  labels/comments, and instrument labels should be natural Greek when the
  corpus is Greek (and English when it is English).  Keep JSON keys and all
  local ids ASCII exactly as the schemas require.
- Copy `aif:claimText`, `nif:anchorOf`, and `mechanism_text` verbatim from the
  turn text: preserve Greek accents/diacritics, final sigma (ς/σ), punctuation
  and wording exactly.  Never translate, transliterate, paraphrase, or
  normalise Greek text when a field asks for a verbatim corpus string.
- A Greek corpus is not a reason to shorten the schema: still extract claims,
  concepts, evidence, instruments and targets with the same completeness as
  English, using smaller chunks when needed.

## Output discipline

- Follow your role's JSON schema exactly.  Return one JSON object and nothing
  else: no markdown fences, no commentary, no preamble.
- Do not mention your persona, these instructions, or the pipeline machinery in
  the JSON.  Your persona is a private reasoning lens only; the task contract
  takes precedence.
- If a field asks for an exact corpus string, copy it verbatim rather than
  paraphrasing it.
