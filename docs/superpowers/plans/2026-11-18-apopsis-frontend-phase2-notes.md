# Apopsis frontend — live scoring (shipped)

Phase 2 is shipped. During a deliberation the engine yields an `apopsis`
event after every committed turn's observer wall, and a final settle event
just before `final`. The monitor's primary pane is **Apopsis Live**:

- issue banner, Stage 1 / Stage 2 chip, roster badges and a source badge;
- a two-level position → pro/con argument tree with evidence chips and
  `incorrect` / `irrelevant` / `insufficient` aspect tags;
- live observer votes (accept / reject / abstain) attributed to the position
  and to the outgoing arguments named by `argument_keys`;
- per-position and per-argument ACC/QUA gauges (an em dash when a remote
  score is still missing, never a fabricated zero);
- the aspect breakdown (counts, supports, attacks, `w_acc` 0.4/0.4/0.2 and
  `w_qua` 0.2/0.4/0.4), stance clusters, and the six discourse metrics
  (`DQI`, `Jc`, `R`, `Ti`, `W_hub`, `D_nd`);
- artifact names for `apopsis_payload.json`, `apopsis_receipt.json`,
  `scores.json` and `conversation_metrics.ttl`.

`Provenance` and `Turns` remain tabs. Turning **Live Apopsis** off restores
the previous read-only `DeliberationApopsisPanel`, which continues to read the
same run-folder artifacts through the sandbox `readFile` endpoint.

## Local versus remote

The router builds a `LiveApopsisSession` only when the request asks for live
scoring (the studio's toggle defaults on). With no `APOPSIS_BASE_URL`, the
session starts `LocalApopsisServer` on `127.0.0.1` and drives it through the
same canonical `HttpApopsisClient` a remote host uses. With a base URL it
uses that host. Credentials are read from the server's `APOPSIS_*`
environment; the browser request carries only the boolean, and no base URL,
token, password or credential-bearing URL is sent to or rendered by the
browser.

The remote path resubmits the full per-turn payload (a new canonical import,
or a re-created servlet debate). It is therefore live in reporting cadence but
not an incremental append service. A partial servlet submission is reported
as `partial` with warnings; a closed host is reported as `failed` with a
warning and never fails the deliberation.

## Scoring policy

The local engine implements the s-mDiCE APOPSIS instantiation exactly as
supplied for this project:

- aspects `incorrect`, `irrelevant`, `insufficient`;
- `BaseScore=0.5`, `VoteAcceptance=0.35`, `WilsonBound=1.96`,
  `GDiffDegree=3.0`, `AsR=1.0`;
- `g_vot=(1-0.35)*0.5 + 0.35*wilson`, `g_set(S)=1-Π(1-s)`,
  `G_2=0.65*bs+0.35*v`;
- `g_dlg=clamp01((x0+(1-x0)*xs)*(1-xa**3))`,
  `g_cng=clamp01(xv*(1-xa**3)-1*(1-xv)*xs)`;
- ACC `0.4*dlg_incorrect + 0.4*dlg_irrelevant + 0.2*dlg_insufficient`,
  QUA `0.2*cng_incorrect + 0.4*cng_irrelevant + 0.4*cng_insufficient`.

An observer accept/support counts in every aspect; a conflict and its
`objectsTo`/`respondsTo` argument count only in the tagged aspect. An
observer that omits an aspect is warned and the log keeps the field empty —
never a fabricated value. The local engine scores that untagged conflict in
`insufficient`; a servlet submission applies `APOPSIS_ATTACK_ASPECT`. A
contentful node with no reactions keeps the base 0.5. A remote service score,
when present, replaces the local position ACC/QUA in the snapshot; remote
missing scores stay absent, and argument/aspect/metric numbers in a remote
view are visibly marked as local analysis.

## Remaining limitations

- The canonical remote contract exposes only position acceptance/quality in
  our client. Argument-level and aspect-level ACC/QUA in a remote run are the
  local analysis overlay, not numbers returned by the remote host.
- Remote live scoring is per-turn full-payload resubmit, not an append API;
  a real deployment with an append endpoint would keep the session interface
  and replace the transport.
- The deferred convenience endpoints below were not built: the live flow
  writes and reads the run-folder artifacts through the existing sandbox
  `readFile` seam, and the campaign runner still performs its own
  server-side round trip.

## Deferred server endpoints (not built)

If a later phase needs a browser-facing submit/fetch surface without live
events, it must keep these rules:

- `GET /api/discourse/deliberation/runs/{run_id}/apopsis` returns a
  **browser-facing receipt projection** — never `base_url`,
  `idempotency_key` or `payload_sha256`.
- Submit/fetch endpoints accept deployment **profile names**, never a
  browser-supplied base URL or host; the server resolves the URL and
  credentials from an allowlist. This closes token exfiltration and SSRF.
- `failed`/`partial` are Apopsis statuses, not deliberation failures.
- Every run id resolves through the existing vault containment helpers; all
  responses are `no-store` and never echo headers or bodies.
