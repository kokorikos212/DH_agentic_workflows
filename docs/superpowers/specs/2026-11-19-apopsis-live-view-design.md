# Apopsis Live Debate & Statistics — Design

**Date:** 2026-11-19
**Status:** proposal — no code written
**Source directive:** “Live Real-Time APOPSIS View & Streaming Integration
(Phase 2)” (pasted brief, 2026-11-19)

## Intent

Turn the post-hoc Apopsis round-trip into a live part of the deliberation
itself. As each turn commits, the Studio sends the current run bundle to an
Apopsis target, fetches/updates ACC and QUA, persists the three Apopsis
artifacts, and streams a snapshot that drives an Apopsis-structured debate
view: Issue → Positions → Pro/Con arguments with evidence and aspect tags →
observer aspect votes → live s-mDiCE statistics. No CLI and no manual Reload
for the live path.

## Current state (inspected)

- `src/core/apopsis_bridge/client.py` is a full-payload client:
  `POST /imports` (canonical JSON, `Idempotency-Key`, optional bearer token)
  and `GET /imports/{import_id}/scores` (202 pending polling). There is no
  append/incremental endpoint.
- `submit_run` submits one payload and writes `apopsis_receipt.json`;
  `fetch_and_attach_scores` joins `scores.json` back by `turn_index`.
- `tests/apopsis_stub.ApopsisLoopbackServer` serves the canonical contract but
  returns **preset scores** (`state.scores` / `score_factory`); it does not
  compute s-mDiCE. `tests/apopsis_servlet_stub.ServletLoopbackServer` also
  returns preset scores. **There is no ACC/QUA scorer in the repository.**
- `compiler.py` builds `apopsis_payload.json`: Issue, Positions (one per
  turn), Arguments (relations mapped to supports/objectsTo/respondsTo),
  Evidence, Votes (observer `support`→accept, `conflict`→reject,
  `neutral`→abstain, `reframe`→annotation) and Annotations. **Votes carry no
  aspect tag**; the servlet adapter applies one configured
  `APOPSIS_ATTACK_ASPECT` to every attack.
- Observer output is `{"stance", "note"}` only; personal logs render/parse
  stance and note.
- `engine.py` streams NDJSON `start`, `turn_start`, `turn`, `observations`,
  `final`; it writes `run.json`, `conversation.ttl`, `timings.json` and
  personal logs before the `turn` event. `metric_compiler.compile_run_metrics`
  + `sparql.evaluate_presets` produce DQI/Jc/R/Ti/W_hub/D_nd.
- The frontend monitor owns the launch form, provenance, turn cards and the
  read-only Apopsis panel. `DeliberationApopsisPanel` reads
  receipt/scores/payload/metrics from the run folder after the fact.
- The static `artifacts/apopsis-demo/.../results.html` is the demo reference:
  status chip, KPI row, per-turn ACC/QUA bars, debate graph/argument table,
  six metrics, artifact links.
- The Apopsis paper (`docs/978-3-319-69459-7_16.pdf`, Ymeralli et al.)
  describes s-mDiCE qualitatively (voting, dialogue, congruence, acceptance,
  quality, aspects, base score, blank arguments) and refers the exact
  functions to reference [2]. **No exact formula or aspect weights are in the
  repository.**

## Goals

- Emit a live `apopsis` snapshot after every committed turn, in the existing
  NDJSON stream (SSE is not the current transport; we extend it, not replace
  it).
- Use the in-process local `s-mDiCE` engine when `APOPSIS_BASE_URL` is unset;
  use the configured canonical HTTP/servlet service when it is set.
- Persist `apopsis_payload.json`, `apopsis_receipt.json`, `scores.json` after
  each turn so a post-hoc read is always current.
- Render the Apopsis hierarchy in the Studio: Issue banner + stage + roster;
  Position cards; nested pro/con arguments with persona, evidence chips and
  aspect tags; observer aspect votes; live ACC/QUA gauges; aspect breakdown,
  stance clusters and the six discourse metrics.
- Never let Apopsis failure fail a deliberation; a failed/partial snapshot is
  a warning and a distinct badge.

## Non-goals

- No new external dependency, no SSE rewrite, no browser-held credentials.
- No change to the deliberation engine’s public prompt/turn content; the
  observer aspect is additive.
- No fake scores: a missing score is absent/null, never 0; a local score is
  clearly badged as the local engine.
- No campaign UI; the campaign runner keeps its summary columns (the live
  hook is per run).
- Exact parity with the original Apopsis scoring implementation is subject to
  the open decision below (no formula in the repo).

## Approaches considered

**A (chosen): live engine hook + local scorer + NDJSON `apopsis` event.**
After the observer wall commits a turn, `ArtifactStore` has the artifacts; a
`LiveApopsisSession` compiles the bundle, submits/fetches (local or remote),
persists the files, builds a snapshot and yields it. The frontend consumes it
and renders the live view. It is the only approach that is genuinely live and
uses the existing stream.

**B: frontend polling `readFile` after each turn.** The monitor would compile
nothing, so no payload/scores exist without the CLI; and polling cannot show
per-turn score changes before the run ends. Rejected.

**C: a separate results page/route.** It would still be post-hoc, duplicate
the monitor, and fail the live-outline requirement. Rejected.

## Design decisions (proposed)

1. **Transport:** extend the existing NDJSON stream with
   `{"type": "apopsis", ...}` after each `turn`; keep `final` last. The
   existing `streamDeliberation` parser gains `onApopsis`.
2. **Local engine + in-process loopback:** create
   `src/core/apopsis_bridge/local.py` with a deterministic
   `LocalApopsisEngine` (formal s-mDiCE scoring) and `LocalApopsisServer`
   (the canonical HTTP contract on `127.0.0.1:0`, serving the engine). When no
   `APOPSIS_BASE_URL` is configured, `LiveApopsisSession` starts this server
   in-process and drives it with the normal `HttpApopsisClient`, so the local
   fallback exercises the exact remote transport path; the session stops the
   server at the end. The UI badge says **Local s-mDiCE engine**; a configured
   host says **Remote Apopsis**. The test loopback stub may use the same
   engine for its scores, but production code does not import `tests/`.
3. **Aspect votes:** extend the observer JSON with an optional `aspect`
   (`incorrect` | `irrelevant` | `insufficient`) required when `stance` is
   `conflict`. A missing/unknown value is warned and left absent in the
   personal log and payload, never fabricated; the local engine scores an
   absent conflict as `insufficient`, while a servlet submission applies the
   configured `APOPSIS_ATTACK_ASPECT`. Older logs without the field still
   parse (aspect absent).
4. **Argument attribution:** an observer entry’s `targets` select the
   outgoing argument(s) from the current turn; the vote’s stance/aspect is
   attributed to the position and to those targeted arguments. This makes
   per-argument ACC/QUA computable. If no target matches a relation, the vote
   stays position-level with a warning.
5. **Scoring policy (local) — formal s-mDiCE, supplied by the human partner
   (Patkos, Flouris & Bikakis, ECAI 2016; APOPSIS instantiation):**
   - Aspects `d1=incorrect, d2=irrelevant, d3=insufficient`; each aspect has
     its own supporters/attackers, base score and vote counts.
   - Constants: `BaseScore=0.5`, `VoteAcceptance=0.35`,
     `WilsonBound=1.96`, `GDiffDegree=3.0`, `AsR=1.0`;
     `w_acc=[0.4,0.4,0.2]`, `w_qua=[0.2,0.4,0.4]`.
   - `g_vot(V+,V-)` = Wilson lower bound of `V+/(V++V-)` (z=1.96),
     `0.5` when there are no votes, blended with the base score by
     `VoteAcceptance` (0.35): `(1-0.35)*0.5 + 0.35*wilson`.
   - `g_set(S)` = probabilistic sum `1-Π(1-s)`; empty set → 0.
   - `G_2(bs,v)` = `(1-0.35)*bs + 0.35*v`.
   - `G_1(a)` = `BaseScore` for a contentful argument, `g_vot` for a blank
     vote argument.
   - `g_dlg(x0,xs,xa)` = `clamp01((x0 + (1-x0)*xs) * (1 - xa**GDiffDegree))`
     (support reinforces, opposition dampened by `GDiffDegree`).
   - `g_cng(xv,xs,xa)` = `clamp01(xv * (1 - xa**GDiffDegree) -
     AsR * (1-xv) * xs)` (attacks and explanatory supports penalize quality;
     a self-sufficient strong argument is not penalized by supports).
   - `s_dlg_x(a)` recursively applies `g_dlg` over direct aspect supporters
     and attackers; `s_cng_x(a)` applies `g_cng` over contentful supporters/
     attackers only.
   - `ACC(a)=Σ w_acc_x*s_dlg_x(a)`,
     `QUA(a)=Σ w_qua_x*s_cng_x(a)`; a contentful argument with no reactions
     therefore starts at `0.5` (the modelled base), not absent and not 0.
   - Mapping from our payload: observer `accept` votes and `supports`
     arguments count in **every** aspect; `reject` votes and `objectsTo`
     arguments count only in their tagged aspect (`insufficient` for local
     scoring when untagged; the servlet applies its configured default); an
     observer vote is attributed to the current position
     and to the outgoing argument(s) selected by its `targets`; positions
     aggregate incoming arguments and their own votes; arguments are
     contentful nodes with their attributed votes. Missing remote scores
     remain absent/em dash; a local score is never fabricated as 0.
   - Stance clusters: deterministic accept/reject/abstain buckets with agent
     ids; no K-means dependency.
   - The exact `g_dlg`/`g_cng` bodies above are the bounded instantiation of
     the paper’s generic operators; if the original bodies differ, they are
     one-place swaps. The equations/weights are otherwise the supplied
     specification.
6. **Remote live:** the current canonical contract is full-payload submit.
   Each turn re-compiles the growing payload and submits it (new content hash
   → new import), then fetches scores with a short deadline; the final sync
   uses the configured wait to settle. The servlet adapter also re-creates
   the debate per submit; this is best-effort and may be expensive. The local
   engine is the primary live path; remote remains authoritative when
   configured. A remote failure is a warning/status, never a failed run.
7. **Discourse metrics:** after each turn, `compile_run_metrics(run_dir)` and
   `evaluate_presets` provide DQI/Jc/R/Ti/W_hub/D_nd for the snapshot; missing
   values are null/absent, never zero.
8. **Run option:** add `apopsis_live: bool` to the run options (default true
   in the router/UI, false at the raw engine layer unless a session is
   supplied) so the engine tests stay stable and the Studio gets live by
   default. Record it in `run.json`/the start event; older servers omit it.
9. **Frontend:** the monitor’s right pane becomes **Apopsis Live** (default
   when a run exists), with tabs for **Provenance** and **Turns**. The
   launch form and memory toggle stay. The read-only `DeliberationApopsisPanel`
   remains the fallback for runs without live events/older servers and for
   post-hoc files.
10. **Layout:** Issue banner (topic, stage chip, roster badges), Stage 1/2
    indicator, Position cards, nested pro/con argument cards (persona, evidence
    chips, aspect tags), observer vote table, live ACC/QUA gauges, aspect
    breakdown, stance clusters, six metrics, artifact links. Match the
    reference hierarchy; use the Studio’s dark language and the validated
    two-series palette for scores.
11. **Badges:** `Local s-mDiCE engine` vs `Remote Apopsis` in the header; a
    partial/failed warning is distinct and never looks “scored”.
12. **No credentials:** the browser receives only ids, counts, labels and a
    sanitized source label; no token/base_url with credentials.

## Decisions confirmed by the human partner (2026-11-19)

1. **s-mDiCE:** implement the formal equations and APOPSIS parameters above
   (`BaseScore=0.5`, `VoteAcceptance=0.35`, `WilsonBound=1.96`,
   `GDiffDegree=3.0`, `AsR=1.0`; ACC weights 0.4/0.4/0.2; QUA weights
   0.2/0.4/0.4). The bounded `g_dlg`/`g_cng` bodies are the one-place
   instantiation of the paper’s generic operators.
2. **Aspects:** extend the observer schema/personal log/compiler vote with an
   optional `aspect` required for conflict; older logs parse with it absent.
3. **Remote live:** per-turn full-payload resubmission (a new import per
   turn; servlet re-creates the debate) is accepted as best-effort; the local
   engine is the true live path.
4. **Scope and execution:** the live view replaces the monitor’s right pane
   (Provenance/Turns tabs remain; the read-only panel is the fallback);
   native inline execution.
5. **Stage semantics:** Stage 1 = positions only; Stage 2 = once arguments or
   votes exist.

## Remaining assumptions (one-place adjustments if wrong)

- `supports`/accept reactions count in every aspect; only conflict/aspect
  reactions are aspect-specific.
- An observer vote is attributed to the current position and to the outgoing
  arguments its `targets` select; untargeted votes stay position-level.
- A contentful node with no reactions scores at the modelled base `0.5`; a
  remote missing score stays absent/em dash.
- The exact `g_dlg`/`g_cng` bodies are the bounded formulas in decision 5;
  if the original paper’s bodies differ, they swap in one function.

## Verification strategy

- Real Python tests: local engine scores from real payloads; observer aspect
  parsing; the real engine with `tests.deliberation_stub.LoopbackServer`
  provider + live session; event ordering and files; canonical loopback
  remote path; failure path; full suite.
- Real browser: a gated multi-turn run (turn 2 held) shows turn 1’s position,
  observer vote/aspect and ACC/QUA while the run is still streaming; release
  turn 2 and see a nested argument/aspect/updated scores; files exist; local
  badge; then a remote canonical loopback run shows the remote badge/scores.
  No `apopsis_roundtrip.py`, no manual Reload. Screenshots + the existing
  monitor harness regression.
- `npm run lint` + `npm run build` under Node 22; full pytest.
