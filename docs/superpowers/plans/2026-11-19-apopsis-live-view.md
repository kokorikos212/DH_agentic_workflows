# Live Apopsis Debate & Statistics — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Stream a live Apopsis snapshot after every committed deliberation turn and render it as an Issue → Positions → Pro/Con arguments + aspect votes + live ACC/QUA view, with a local s-mDiCE engine when no remote host is configured.

**Architecture:** The deliberation engine gains an optional `LiveApopsisSession` that compiles the current payload, submits/scores locally or remotely, persists the three Apopsis artifacts, and yields an `apopsis` NDJSON event after each turn. The frontend consumes that event into a new `ApopsisLiveView` that replaces the monitor’s right pane (with Provenance/Turns tabs), while the existing read-only panel remains the fallback.

**Tech Stack:** Python 3.10, FastAPI NDJSON stream, rdflib metrics, the existing Apopsis HTTP/servlet clients, React 19/TypeScript, Vite, real loopback HTTP servers, headless Chrome.

**Spec:** `docs/superpowers/specs/2026-11-19-apopsis-live-view-design.md`

## Global Constraints

- No new Python or npm dependency. Deterministic local scoring; no K-means package.
- Keep the existing NDJSON transport (`start`, `turn_start`, `turn`, `observations`, `final`); add `apopsis`; do not add SSE.
- No browser ever receives a token, password or credential-bearing URL. The source badge is `Local s-mDiCE engine` or `Remote Apopsis` only.
- Missing scores are absent/null, never `0`; a partial/failed snapshot never looks scored.
- Apopsis failure never fails a deliberation; it becomes a warning/status.
- Older logs, payloads and runs without `aspect`/live events still parse and render.
- The raw engine layer stays live-off unless a session is supplied; the router/Studio defaults `apopsis_live` to true.
- **No commits unless the human partner asks**; the repo has a no-commit working rule.

## Review Focus

- The Apopsis sync must not reorder or delay the `turn` event a reader already sees; a gated turn-2 provider must show turn 1’s stats while the run is still streaming. Pin in Task 4 and the browser proof.
- A pending/unmatched remote score renders as absent/em dash (never `0.0`), while a local contentful node with no reactions is the modelled base `0.5`; a genuine local `0.0` and a partial/failed status must stay distinguishable and never look scored. Pin in Tasks 1, 3, 5, 6.
- An older observer log with no `aspect`, and an observer vote whose `targets` match no outgoing argument, must still produce a position-level score with a warning rather than crash or fabricate an argument score. Pin in Task 2/3.
- Remote per-turn resubmission creates a new import (and the servlet a new debate); the UI must show the latest source truth and not mix local and remote scores. Pin in Task 3/5.
- The live view must be recoverable after a reload: the persisted receipt/scores/payload and the fallback panel must agree with the streamed snapshot’s per-turn numbers. Pin in Task 6.

---

### Task 1: Local s-mDiCE engine and in-process loopback

**Files:**
- Create: `src/core/apopsis_bridge/local.py`
- Test: `tests/test_apopsis_local.py`

**Interfaces:**
- Produces:
  - `ASPECTS = ("incorrect", "irrelevant", "insufficient")`
  - `BASE_SCORE=0.5`, `VOTE_ACCEPTANCE=0.35`, `WILSON_BOUND=1.96`,
    `GDIFF_DEGREE=3.0`, `ASR=1.0`,
    `ACC_WEIGHTS=(0.4,0.4,0.2)`, `QUA_WEIGHTS=(0.2,0.4,0.4)`.
  - `LocalApopsisEngine(*, base_score=BASE_SCORE, vote_acceptance=VOTE_ACCEPTANCE, wilson_bound=WILSON_BOUND, gdiff_degree=GDIFF_DEGREE, asr=ASR, acc_weights=ACC_WEIGHTS, qua_weights=QUA_WEIGHTS)`
  - `LocalApopsisEngine.score(payload: Mapping[str, Any]) -> Mapping[str, Any]` returning
    `{"source": "local", "scores": [{"turn_index", "acceptance", "quality"}], "positions": [...], "arguments": [...], "votes": [...], "aspect_breakdown": {...}, "stance_clusters": {...}, "warnings": [...]}`.
  - `LocalApopsisServer(engine: LocalApopsisEngine, *, host="127.0.0.1", port=0)` with `.start() -> str` (base URL), `.close()`, and the canonical `POST /imports` / `GET /imports/{id}/scores` contract; scores come from the engine.
- Consumes: the payload shape from `compiler.compile_apopsis_bundle`; `HttpApopsisClient` for the HTTP round-trip.

- [ ] **Step 1: Write the failing tests**

In `tests/test_apopsis_local.py`, write real-payload tests (no mocks) pinned to the formal equations:

- `test_g_vot_is_the_wilson_blend`: `g_vot(0,0) == 0.5`; `g_vot(10,0)` is in `(0.5, 1.0)`; `g_vot(1,1) < g_vot(2,1) < g_vot(2,0)`.
- `test_g_set_probabilistic_sum`: empty → 0; `{0.5,0.5}` → 0.75; `{1}` → 1.
- `test_aspect_weights_are_the_supplied_values`: ACC weights `[0.4,0.4,0.2]`, QUA `[0.2,0.4,0.4]` in incorrect/irrelevant/insufficient order.
- `test_contentful_argument_without_reactions_is_the_base_score`: ACC == QUA == 0.5 (not None, not 0).
- `test_conflict_aspect_only_lowers_that_aspect`: an `incorrect` attack leaves the irrelevant/insufficient aspect strengths at base; final ACC/QUA use 0.4/0.4/0.2 and 0.2/0.4/0.4 respectively.
- `test_support_votes_and_supports_count_in_every_aspect`: a support vote/supporting argument raises all three aspect strengths.
- `test_dialogue_strength_recurses_and_dampens_opposition`: a supporting node raises `s_dlg`; an attacking node lowers it; an attack of 0.5 lowers less than an attack of 1.0 at `GDiffDegree=3`.
- `test_quality_penalizes_explanatory_supports_for_weak_arguments`:
  `g_cng(xv=0.5,xs=0.5,xa=0) < g_cng(0.5,0,0)`; `g_cng(1,1,0) == 1` (self-sufficient).
- `test_blank_vote_arguments_use_wilson`: accept/reject votes enter the position via `g_vot` blank arguments; abstains do not.
- `test_position_and_argument_scores_are_both_present`: a position aggregates incoming arguments/votes; its outgoing argument nodes carry their own aspect-tagged scores.
- `test_local_server_speaks_the_canonical_contract`: start `LocalApopsisServer`, build `HttpApopsisClient(ApopsisConfig(base_url=server.start(), transport="http"))`, `submit` a real payload and `fetch_scores`; assert contract/import id/positions and that the scores match `LocalApopsisEngine().score(payload)["scores"]`; close the server.

- [ ] **Step 2: Run tests to verify they fail**

Run: `venv/bin/python -m pytest tests/test_apopsis_local.py -q`
Expected: FAIL with `ModuleNotFoundError`/missing attributes.

- [ ] **Step 3: Implement `local.py`**

Implement the formal s-mDiCE from the spec:
- Wilson lower bound `wilson(V+,V-)` with z=1.96; `g_vot=(1-vote_acceptance)*base_score+vote_acceptance*wilson`.
- `g_set`, `G_2`, `G_1`, `g_dlg=(x0+(1-x0)*xs)*(1-xa**gdiff_degree)` clamped,
  `g_cng=(xv*(1-xa**gdiff_degree)-asr*(1-xv)*xs)` clamped.
- Per aspect: build direct supporters/attackers from incoming arguments and
  blank vote arguments; recurse memoized over the acyclic position/argument
  graph (no cycles by turn index; detect and warn if one appears).
- `ACC=Σ w_acc*s_dlg`, `QUA=Σ w_qua*s_cng` per contentful node; base 0.5 when
  no reactions. Map supports/accept to every aspect and conflict/aspect to its
  own aspect. Return per-turn `scores` for `attach_apopsis_scores`, plus the
  position/argument/aspect/stance structures for the live snapshot.
  Deterministic ordering by `turn_index`/`key`.

- [ ] **Step 4: Run the tests**

Run: `venv/bin/python -m pytest tests/test_apopsis_local.py tests/test_apopsis_bridge.py tests/test_apopsis_roundtrip.py -q`
Expected: PASS.

---

### Task 2: Aspect-tagged observer votes

**Files:**
- Modify: `src/core/deliberation/prompts.py` (observer protocol, prompt, correction prompt, observer parse/validate)
- Modify: `src/core/deliberation/artifacts.py` (`PersonalEntry`, personal-log render/parse/RDF, headers/columns)
- Modify: `src/core/deliberation/engine.py` (observer entry construction; self-observation aspect)
- Modify: `src/core/apopsis_bridge/compiler.py` (vote `aspect`, targeted argument attribution)
- Modify: `src/core/apopsis_bridge/servlet.py` (use the payload aspect, fall back to config)
- Test: `tests/test_deliberation_observer_aspect.py`, extend `tests/test_deliberation_prompts.py`, `tests/test_deliberation_artifacts.py`, `tests/test_apopsis_bridge.py`

**Interfaces:**
- Produces: `PersonalEntry.aspect: Optional[str]` (one of `ASPECTS`, `None` for self/neutral/reframe).
- Observer JSON: `{"stance", "note", "aspect"}`; `aspect` required for `conflict`, ignored/allowed absent otherwise.
- Compiler vote: `{"aspect": "incorrect"|"irrelevant"|"insufficient"|None, "targets": [...]}`; each vote also names the outgoing argument keys it qualifies.
- Consumes: `ASPECTS` from Task 1 (or a shared constant).

- [ ] **Step 1: Write the failing tests**

`tests/test_deliberation_observer_aspect.py`:
- `test_observer_prompt_tells_a_conflict_to_name_an_aspect` (prompt text contains all three).
- `test_observer_parser_accepts_each_aspect` and `test_observer_parser_rejects_an_unknown_aspect` (real JSON strings through the public parser).
- `test_personal_log_roundtrips_the_aspect` (render then `parse_personal_log`; aspect survives).
- `test_older_log_without_an_aspect_still_parses` (the field is absent; `entry.aspect is None`).
- `test_compiler_vote_carries_the_aspect_and_targets` (build a real run folder fixture; compile; inspect `votes[].aspect` and the argument linkage).
- `test_servlet_uses_the_vote_aspect_with_the_config_default_only_when_absent` (the servlet stub records the attack `aspect`).

- [ ] **Step 2: Run tests to verify they fail**

Run: `venv/bin/python -m pytest tests/test_deliberation_observer_aspect.py -q`
Expected: FAIL (missing aspect fields/prompt text).

- [ ] **Step 3: Implement the additive aspect pipeline**

Update the observer protocol/prompts and parser; add `aspect` to the personal log header/rows and RDF; construct `PersonalEntry.aspect` in the engine; parse it in the compiler’s vote and map it to outgoing arguments from the vote’s `targets` (warning when a target has no argument). Keep absent-aspect compatibility (fallback to `APOPSIS_ATTACK_ASPECT` only for server submission, not as a fabricated personal-log value).

- [ ] **Step 4: Run the tests**

Run: `venv/bin/python -m pytest tests/test_deliberation_observer_aspect.py tests/test_deliberation_prompts.py tests/test_deliberation_artifacts.py tests/test_apopsis_bridge.py tests/test_apopsis_client.py -q`
Expected: PASS.

---

### Task 3: Live Apopsis session and snapshot

**Files:**
- Create: `src/core/apopsis_bridge/live.py`
- Test: `tests/test_apopsis_live.py`

**Interfaces:**
- Produces:
  - `LiveApopsisSession(run_dir: Path, *, user_id: str = "", base_url: str = "", transport: str = "", live_score_wait_s: float = 1.5, settle_score_wait_s: float | None = None)`.
  - `.source` → `"local" | "remote"`.
  - `.sync(turn_index: int, *, settle: bool = False) -> Optional[Mapping[str, Any]]` returning the `apopsis` event body
    `{type: "apopsis", run_id, turn_index, source, status, import_id, snapshot, warnings}` or `None` if no turn committed.
  - `snapshot`: `{stage, issue, roster, positions, arguments, votes, metrics, aspect_breakdown, stance_clusters, acceptance_mean, quality_mean, scored_positions, unmatched}`.
- Consumes: `compile_apopsis_bundle`, `submit_run`, `fetch_and_attach_scores`, `LocalApopsisClient` (Task 1), `compile_run_metrics` + `evaluate_presets`.

- [ ] **Step 1: Write the failing tests**

`tests/test_apopsis_live.py` (real run folders, no mocks):
- `test_local_sync_writes_payload_receipt_and_scores_per_turn`: after a turn, all three files exist; receipt transport `local`, source `local`.
- `test_local_sync_snapshot_has_positions_arguments_votes_aspects_and_metrics`: positions/arguments/votes/aspects present; six metric keys; ACC/QUA present for reacted positions and the modelled base 0.5 for unreacted contentful positions (a remote missing score stays absent).
- `test_remote_sync_uses_the_canonical_loopback`: start `ApopsisLoopbackServer`, pass its `base_url`; source `remote`; receipt import id; scores attached.
- `test_servlet_transport_syncs_through_the_servlet_stub`: start `ServletLoopbackServer`, pass its base URL/transport/credentials in the session; source `remote`; receipt and scores written; the recorded attack uses the vote’s aspect.
- `test_remote_failure_is_a_warning`: point at a closed port; `sync` returns status `failed` + warning; artifacts remain readable; it does not raise.
- `test_no_base_url_selects_the_local_engine`: empty base URL chooses local and does not open a socket.
- `test_second_sync_updates_scores`: two turns produce different per-position values and a new receipt/scores hash.

- [ ] **Step 2: Run tests to verify they fail**

Run: `venv/bin/python -m pytest tests/test_apopsis_live.py -q`
Expected: FAIL (`ModuleNotFoundError: live`).

- [ ] **Step 3: Implement `live.py`**

Compile the bundle from the run folder; choose local/remote; submit/fetch with the bounded live wait; persist receipt/scores through the existing functions; build the snapshot from the payload + `LocalApopsisEngine` (or service scores joined to positions) + compiled metrics. Catch `ApopsisClientError`/`ApopsisPartialSubmissionError`/contract errors as `failed`/`partial` with warnings. Never raise to the engine.

- [ ] **Step 4: Run the tests**

Run: `venv/bin/python -m pytest tests/test_apopsis_live.py -q`
Expected: PASS.

---

### Task 4: Engine/router live hook and NDJSON event

**Files:**
- Modify: `src/core/deliberation/types.py` (`DeliberationOptions.apopsis_live: bool = True`)
- Modify: `src/core/deliberation/engine.py` (accept an optional live session; after the `turn` yield call `sync`; yield `apopsis`; final settle; record the option)
- Modify: `src/routers/deliberation.py` (parse `apopsis_live`; build the session from the server config; pass it; start event options)
- Test: `tests/test_deliberation_live_apopsis.py`, extend `tests/test_deliberation_endpoint.py`, `tests/test_deliberation_types.py`

**Interfaces:**
- Consumes: `LiveApopsisSession` (Task 3).
- Produces: `run_deliberation(..., live_apopsis: Optional[Any] = None)`; engine yields `apopsis` events; `DeliberationStart.options.apopsis_live`; the router builds a local session when no `APOPSIS_BASE_URL`/explicit client is configured.
- Event order: `turn` → `apopsis` → next `turn_start`; the final `apopsis` (settle) precedes `final` when a session exists.

- [ ] **Step 1: Write the failing tests**

`tests/test_deliberation_live_apopsis.py` (real engine + `LoopbackServer` provider + local session):
- `test_each_turn_is_followed_by_an_apopsis_event`: event types `["turn", "apopsis", "turn", "apopsis", ..., "final"]`; the apopsis `turn_index` matches.
- `test_live_scores_change_after_each_turn`: turn 1’s acceptance differs from turn 2’s; both snapshots are present.
- `test_apopsis_files_exist_before_the_run_ends`: wrap the stream and inspect the run folder after the first `apopsis` event, before the final.
- `test_apopsis_off_keeps_the_old_event_sequence`: `apopsis_live=False` yields no `apopsis` events.
- `test_remote_loopback_live_path`: pass an `ApopsisLoopbackServer` base URL; source `remote`.
- Endpoint/type tests: the preview/start options include `apopsis_live`; a request with false omits events; the start event carries it; run.json records it.

- [ ] **Step 2: Run tests to verify they fail**

Run: `venv/bin/python -m pytest tests/test_deliberation_live_apopsis.py -q`
Expected: FAIL (no `apopsis` events/option).

- [ ] **Step 3: Implement the option, hook and router session**

Add the option and validation; in `run_deliberation`, if `live_apopsis` is provided, after yielding the `turn` event call `live_apopsis.sync(record.index)` and yield the returned event before continuing; at `_finalize` call a final settle and yield its event before `final`; catch nothing that a session should already have contained. In the router, build a `LiveApopsisSession` with the project/run dir, `user_id`, `APOPSIS_BASE_URL`/transport from env when `apopsis_live` is true; local when unset. No credentials in the request/response.

- [ ] **Step 4: Run the tests**

Run: `venv/bin/python -m pytest tests/test_deliberation_live_apopsis.py tests/test_deliberation_endpoint.py tests/test_deliberation_types.py tests/test_deliberation_engine.py -q`
Expected: PASS.

---

### Task 5: Frontend live types and Apopsis Live view

**Files:**
- Modify: `frontend/src/api.ts` (live snapshot/event types, `onApopsis`, `DeliberationOptions.apopsis_live`, start options)
- Create: `frontend/src/components/ApopsisLiveView.tsx`
- Create: `frontend/src/components/ApopsisAspectTable.tsx`
- Create: `frontend/src/components/ApopsisStanceClusters.tsx`
- Modify: `frontend/src/components/DeliberationMonitor.tsx` (live state, tabs, new primary pane, source badge, form toggle)
- Create: `frontend/scripts/verify_apopsis_live.py`
- Modify: `docs/superpowers/plans/2026-11-18-apopsis-frontend-phase2-notes.md`
- Test: the browser harness (written first), `npm run lint`/`build`

**Interfaces:**
- Produces:
  - `ApopsisLiveEvent`, `ApopsisLiveSnapshot`, `ApopsisLivePosition`, `ApopsisLiveArgument`, `ApopsisLiveVote`.
  - `DeliberationHandlers.onApopsis`.
  - `ApopsisLiveView({ snapshot, issue, roster, source, status, warnings, artifacts })`.
  - DOM hooks for the harness: `#apopsis-live`, `#apopsis-live-source`, `#apopsis-stage`, `#apopsis-position-<turn_index>`, `#apopsis-argument-<key>`, `#apopsis-vote-<agent_id>`, `#apopsis-acc-<target>`, `#apopsis-qua-<target>`, `#apopsis-aspect-table`, `#apopsis-stance-clusters`, `#apopsis-metrics`, and a `data-apopsis-live-status` attribute.
- Consumes: Task 3’s event shape and Task 4’s stream.

- [ ] **Step 1: Write the failing browser harness (before the view)**

Create `frontend/scripts/verify_apopsis_live.py` (reuse the real app, temp vault/scheme, `tests.deliberation_stub.LoopbackServer` provider and CDP helpers from `verify_deliberation_provenance.py`). Checks:
- local run with no `APOPSIS_BASE_URL`; gate turn 2; after turn 1 assert `#apopsis-live`, `#apopsis-stage` says **Stage 1: Positions**, `#apopsis-position-1`, an observer vote (accept/reject + aspect), a non-empty `#apopsis-acc-1`/`#apopsis-qua-1`, the **Local s-mDiCE engine** badge, and the three Apopsis files in the run folder **while the run is still running**.
- release turn 2; assert a nested argument card `#apopsis-argument-*`, an aspect tag, updated ACC/QUA, `#apopsis-aspect-table`, `#apopsis-stance-clusters`, `#apopsis-metrics`.
- remote run with `tests.apopsis_stub.ApopsisLoopbackServer`: assert the **Remote Apopsis** badge and service scores.
- closed-port run: assert `data-apopsis-live-status` is failed/partial with a warning; the run still completes; no credential string in the DOM.
- assert the Provenance/Turns tabs and the fallback panel still work.
- screenshots under `artifacts/apopsis-live-proof/`.
Run it and expect failure (no live view/event).

- [ ] **Step 2: Add types and the stream handler**

Parse `{"type":"apopsis"}` in `streamDeliberation`, call `handlers.onApopsis`; add `apopsis_live?: boolean` to the request/start options; keep older servers compatible.

- [ ] **Step 3: Build the view**

`ApopsisLiveView` renders:
- Issue banner, stage chip (**Stage 1: Positions** / **Stage 2: Pro/Con & Aspect Voting**), roster badges, source/status badge.
- Position cards; nested argument cards grouped `supports` vs `objectsTo`/`respondsTo`; persona, evidence chips, aspect tags; per-position/argument ACC/QUA gauges (em dash when absent); observer votes (accept/reject/aspect/abstain) with agent labels.
- Aspect breakdown table (counts + penalty weights + weighted contribution), stance clusters, six discourse metrics.
- Empty/waiting, partial, failed and no-live states with `data-apopsis-live-status`.

- [ ] **Step 4: Integrate into the monitor**

State `liveSnapshot`; clear on `begin`; update on `onApopsis`; the right pane defaults to **Apopsis Live** when a run exists, with **Provenance** and **Turns** tabs; the read-only `DeliberationApopsisPanel` remains for runs without live events; the memory toggle and Start/Stop are unchanged; a **Live Apopsis** toggle (default on) sends `apopsis_live`. Turn cards use the live per-turn score when present.

- [ ] **Step 5: Typecheck/build and run the harness**

Run: `cd frontend && export PATH="$HOME/.nvm/versions/node/v22.23.2/bin:$PATH" && npm run lint && npm run build`
Then: `venv/bin/python frontend/scripts/verify_apopsis_live.py`
Expected: both exit 0; the proof shows turn 1’s stats before turn 2 is released.

---

### Task 6: Full live proof, regression and docs

**Files:**
- Modify: `frontend/scripts/verify_apopsis_live.py` (written in Task 5; finish the remote/negative cases)
- Modify: `docs/superpowers/plans/2026-11-18-apopsis-frontend-phase2-notes.md` (live supersedes the post-hoc-only note)
- Test: the new harness, the existing `verify_deliberation_provenance.py`, full pytest

- [ ] **Step 1: Finish and run the live proof**

The harness written in Task 5 covers the local gated run. Add the remote and failure cases if they were deferred:
- Remote: start `tests.apopsis_stub.ApopsisLoopbackServer` and set its URL; run; assert the **Remote Apopsis** badge and service scores.
- Negative: point at a closed port; assert the run completes with a failed/partial Apopsis badge and warning, no lost turns; assert no credentials in the DOM.
- Fallback: the Provenance/Turns tabs and the read-only panel still work; screenshots under `artifacts/apopsis-live-proof/`.

Run: `venv/bin/python frontend/scripts/verify_apopsis_live.py`
Expected: exit 0; turn 1’s stats were visible before turn 2 was released.

- [ ] **Step 2: Regression**

Run: `venv/bin/python frontend/scripts/verify_deliberation_provenance.py` (existing 25 checks) and `venv/bin/python -m pytest tests -q`.
Expected: green; the new event does not break older runs or the panel.

- [ ] **Step 3: Update the Phase 2 note**

Replace the “Phase 1 read-only / Phase 2 endpoints” wording with the shipped live flow, the local-vs-remote source, the aspect schema, the scoring policy/weights, and the remaining exact-s-mDiCE/append-service limitation.

---

## Verification commands

```bash
export PATH="$HOME/.nvm/versions/node/v22.23.2/bin:$PATH"
cd frontend && npm run lint && npm run build
cd .. && venv/bin/python -m pytest tests -q
venv/bin/python frontend/scripts/verify_apopsis_live.py
venv/bin/python frontend/scripts/verify_deliberation_provenance.py
```

The browser proof must show turn 1’s statistics while turn 2 is still gated; a green build without that is not completion.
