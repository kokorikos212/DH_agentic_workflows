# Apopsis Client & Score Round-Trip — Design

**Date:** 2026-11-18
**Builds on:** `apopsis-bridge-v0` (`src/core/apopsis_bridge/compiler.py`), `compile_run_metrics()`, the campaign runner, and the merged evidence edges.
**Approach chosen:** pluggable client + documented contract + real loopback servers, with a servlet adapter shaped around the observed Apopsis demo API.

## Intent

The v0 bridge stops at a file: `apopsis_payload.json`. Nothing submits it to an
Apopsis deployment, and nothing brings acceptance/quality scores back. This
increment closes that loop:

1. Submit a completed run's payload to an Apopsis service.
2. Persist a receipt that maps Talos turn indices to the external Apopsis
   entities (the service does not store our `urn:apopsis:*` keys).
3. Fetch the service's acceptance/quality scores, normalize them to the
   existing `attach_apopsis_scores()` shape, and write `scores.json`.
4. Surface those scores in the campaign summary next to the SPARQL metrics.

The target is approach 3: a client interface with two implementations — a
documented JSON-over-HTTP contract (implemented by a real loopback server in
tests) and a servlet adapter built from the public Apopsis demo's own client
code. No test and no default ever calls the public demo.

## Goals

- `HttpApopsisClient` speaks a versioned, documented JSON contract over real
  HTTP (`requests`), with bearer auth, idempotent submission, bounded retries
  and asynchronous score polling.
- `ServletApopsisClient` logs in, creates an Issue/positions/arguments/votes,
  and reads scores through the servlet routes observed in the demo.
- `roundtrip_run(run_dir, client)` submits, writes `apopsis_receipt.json`,
  fetches scores, and calls `attach_apopsis_scores()` unchanged.
- `scripts/apopsis_roundtrip.py` runs the round-trip for one run folder.
- `run_campaign(..., apopsis_client=...)` performs the round-trip per cell and
  adds score columns to `campaign_summary.csv`/JSONL.
- Tests use only real loopback HTTP servers, real run folders, real loopback
  OpenAI and real Qdrant. No provider/store/client mocks.
- Credentials never reach an artifact, a CSV, a log or git.

## Non-goals

- Reimplementing Apopsis's s-mDiCE scoring. We consume the service's numbers.
- A Studio router or frontend surface for submission/scoring.
- Writing to the public FORTH demo, in tests or by default.
- Automatic invocation from `engine.py`, `prompts.py` or `artifacts.py`.
- Parallel campaign execution (embedded Qdrant remains single-process).
- Storing credentials in campaign YAML or run artifacts.

## Anti-goals

- Fabricating a score when the service is unavailable, unscored or returns an
  unparseable value. Missing scores stay missing; they are never zero.
- Sending private observer notes, system prompts, memory records or credentials
  to Apopsis. The bridge payload already excludes private text; the client
  sends nothing else.
- Treating a 202/empty score response as success-with-zero.
- Making an Apopsis outage fail a completed deliberation cell. The run stays
  `completed`; only `apopsis_status` records the failure.
- A hidden default endpoint. `base_url` is always explicit.

## Constraints

- Python 3.10, standard library + `requests` (already pinned).
- Do not edit `src/core/deliberation/engine.py`, `prompts.py` or
  `artifacts.py`.
- Reuse `compile_apopsis_bundle()` and `attach_apopsis_scores()` as-is.
- Every network test uses a loopback server on `127.0.0.1`; the suite must run
  with the network unplugged.
- Receipts and `scores.json` are deterministic for the same inputs/responses.
- The campaign stays sequential and failure-isolated.
- Public demo servlet shapes are observations, not a contract; isolate them in
  one adapter.

## Approaches considered

1. **Target a private live Apopsis directly.** Best fidelity, but there is no
   base URL, account, credential or API schema in this project; building
   against an unavailable service cannot be verified.
2. **Target the public FORTH demo.** It is live and its client code is
   readable, but it is undocumented, session-based, has no bulk import, and
   writing debate content into someone else's demo is not acceptable without
   explicit permission.
3. **Pluggable client + canonical contract + loopback + servlet adapter
   (chosen).** Defines a contract we can test now, keeps the campaign
   integration stable, and isolates the reverse-engineered demo routes behind
   one adapter that can be pointed at a real instance later. Cost: two client
   implementations and a servlet adapter that remains best-effort until a real
   deployment is available.

## Canonical contract — `apopsis-client-v0`

The canonical client is plain JSON over HTTP. Any future Apopsis service (or a
thin shim in front of one) implements this; the loopback test server is the
reference implementation.

### Submit

```
POST {base_url}/imports
Authorization: Bearer <token>          # omitted when no token is configured
Content-Type: application/json
Accept: application/json
Idempotency-Key: <sha256 of the canonical payload JSON>
```

Body: the payload object, serialized as canonical JSON. Canonical JSON is
`json.dumps(payload, sort_keys=True, separators=(",", ":"),
ensure_ascii=False)` encoded as UTF-8. The client sends those exact bytes; the
body need not be byte-identical to `apopsis_payload.json`. The server
recomputes the key from the received body, so a retry is idempotent without
requiring the original file bytes.

Success `200`/`201`:

```json
{
  "contract": "apopsis-client-v0",
  "import_id": "import-...",
  "run_id": "<payload run_id>",
  "positions": {"1": "https://apopsis.example/argument/123", "2": "..."},
  "warnings": ["..."]
}
```

`positions` keys are turn indices as strings; every payload position may be
absent. The same `Idempotency-Key` must return the same `import_id`; the
client never relies on that for correctness but uses it on retry.

### Scores

```
GET {base_url}/imports/{import_id}/scores?run_id=<run_id>
Authorization: Bearer <token>
Accept: application/json
```

Success `200`:

```json
{
  "run_id": "...",
  "scores": [
    {"turn_index": 1, "acceptance": 0.8, "quality": 0.7}
  ],
  "unmatched": [
    {"turn_index": 99, "acceptance": 0.4}
  ]
}
```

- `turn_index` is a required integer; `acceptance`/`quality` are optional
  numbers; extra keys are preserved.
- Duplicate `turn_index` values in `scores` are a contract error.
- Pending `202`: `{"status": "pending", "retry_after_s": 1}`. The client sleeps
  and retries until `score_wait_s` (default 30 s), then returns an empty score
  set with a warning. It never treats pending as zero.
- Unknown import `404` is a contract error.
- The client merges `unmatched` into the score list it hands to
  `attach_apopsis_scores()`; that function reclassifies each item against the
  run's scheme turns, so the run's own turns remain the authority.

### Versioning

Payload `apopsis-bridge-v0` is unchanged. The receipt and client contract are
`apopsis-client-v0`. A mismatched `contract` field is a contract error.

## Client interface

`src/core/apopsis_bridge/client.py`:

```python
class ApopsisClient(Protocol):
    base_url: str
    def submit(self, payload: Mapping[str, Any], *,
               idempotency_key: str) -> ApopsisSubmission: ...
    def fetch_scores(self, submission: ApopsisSubmission) -> Mapping[str, Any]: ...

@dataclass(frozen=True)
class ApopsisSubmission:
    import_id: str
    run_id: str
    positions: Mapping[int, str]
    warnings: Tuple[str, ...] = ()
```

Errors:

```text
ApopsisClientError(ValueError)
├── ApopsisConfigError        # missing/invalid base URL, credentials, transport
├── ApopsisAuthError          # 401/403 or login failure
├── ApopsisTransportError     # connection refused, timeout, exhausted retries
├── ApopsisContractError      # malformed body, missing field, duplicate turn
├── ApopsisScoreError         # unusable score value
└── ApopsisPartialSubmissionError
    # servlet adapter only; carries import_id, positions, warnings
```

`ApopsisConfig` is a frozen dataclass: `base_url`, `transport`
(`"http" | "servlet"`), `token`, `username`, `password`, `email=""`
(defaults to `username` when empty), `timeout_s=10.0`, `max_retries=2`,
`score_wait_s=30.0`, `category="General"`,
`attack_aspect="Insufficient"`. `from_env()` reads:

```
APOPSIS_BASE_URL, APOPSIS_TRANSPORT, APOPSIS_TOKEN,
APOPSIS_USERNAME, APOPSIS_PASSWORD, APOPSIS_EMAIL,
APOPSIS_TIMEOUT_S, APOPSIS_MAX_RETRIES, APOPSIS_SCORE_WAIT_S,
APOPSIS_CATEGORY, APOPSIS_ATTACK_ASPECT
```

Explicit arguments override environment values. `base_url` is required for any
network client; there is no built-in default.

Retry policy (both clients, where safe): retry connection errors, timeouts,
`429`, `500`, `502`, `503`, `504`; `max_retries` with exponential backoff
(0.5 s, 1 s, capped at 5 s); honor `Retry-After` when it is a small integer.
POST submission is retried only when an `Idempotency-Key` is in use (the HTTP
contract). The servlet adapter does not retry content-creating POSTs.

## HTTP client

`HttpApopsisClient` uses `requests.Session`, `allow_redirects=False`, and
validates:

- `contract` equals `apopsis-client-v0`;
- `run_id` matches the submitted payload;
- `import_id` is non-empty;
- every `positions` key parses as an integer and every value is a non-empty
  string;
- score objects have an integer `turn_index`, numeric `acceptance`/`quality`
  when present, and no duplicate turn indices.

A `202` score response is polled; a `429`/`5xx` is retried; a `4xx` is not.
`submit()` serializes the payload canonically and recomputes the idempotency
key itself; a caller-supplied key that differs is an `ApopsisContractError`.
`ServletApopsisClient` ignores the key and relies on the receipt for local
idempotency.

## Servlet client (demo-shaped)

`ServletApopsisClient` isolates the routes read from the public demo's
JavaScript. Base URL is the deployment root, e.g.
`http://host/apopsis/`.

**Source of the observations:** `js/login.js`, `js/dialogue.js`,
`js/home.js` and `js/debate_analysis.js` served by
`http://demos.isl.ics.forth.gr/apopsis/` (fetched 2026-11-18). The JavaScript is
third-party code and is not vendored; the adapter is the only place these
shapes live, and it is validated against `tests/apopsis_servlet_stub.py`, not
against the live demo.

| Step | Route (relative) | Request JSON | Observed response |
|---|---|---|---|
| Login | `gr.forth.ics.portal.logging/LoginServlet` | `username`, `password` (URL-encoded) | non-null JSON; session cookie |
| Create issue | `gr.forth.ics.portal.servletFiles/DebateServlet` | `category`, `topics` (encoded list), `issue` (encoded), `millis`, `username` | array; issue URI at `data[1]` |
| Position | `gr.forth.ics.portal.servletFiles/PositionServlet` | `positionpost`, `issueValue`, `email`, `array`, `issue`, `millis`, `username` | array; position URI at `data[6]` |
| Support | `.../SupportCommentServlet` | `positionURI`, `supportID`, `supportpost`, `millis`, `suppMap`, `username` | array |
| Attack | `.../AttackCommentServlet` | `positionURI`, `attackID`, `attackValue`, `aspect`, `millis` | array |
| Vote up | `.../VoteUpServlet` | `voteUp`, `commurl`, `currentURL`, `millis`, `username` | array |
| Vote down | `.../VoteDownServlet` | same, down payload | array |
| Scores | `.../onLoadUpdateScoresServlet` | `uri`, `thisComm` | array of `[uri, score]` (or objects) |

Content types mirror the demo: `text/plain` for most, `application/json` for
`DebateServlet` and `PositionServlet`.

Field values (all strings that the demo URL-encodes are encoded with
`urllib.parse.quote(..., safe="")`):

- `DebateServlet`: `category` = config `category`; `topics` = list of encoded
  payload topic labels; `issue` = encoded issue label; `millis` = integer
  milliseconds (the demo uses a 0–999 uniqueness salt); `username` = encoded
  config username.
- `PositionServlet`: `positionpost` = encoded position claim; `issueValue` =
  encoded issue label; `email` = `config.email or config.username`; `array` =
  list of encoded target-concept labels for that position (possibly empty);
  `issue` = encoded issue label; `millis`; `username` = encoded username.
- `SupportCommentServlet`: `positionURI` = source position URI; `supportID` =
  target URI (created Issue URI or mapped position URI); `supportpost` =
  encoded provenance marker; `millis`; `suppMap` = encoded target-concept
  label; `username` = encoded username.
- `AttackCommentServlet`: `positionURI` = source position URI; `attackID` =
  target URI; `attackValue` = encoded provenance marker; `aspect` =
  `attack_aspect`; `millis`.
- `VoteUpServlet` / `VoteDownServlet`: `voteUp` = `1`; `commurl` = target URI;
  `currentURL` = source position URI; `millis`; `username` = encoded username.
- `onLoadUpdateScoresServlet`: `uri` = position URI; `thisComm` = position URI.

Payload `to` resolution for arguments: `issue:<run_id>` → the created Issue
URI; `position:<run_id>:<turn>` → that turn's mapped position URI; anything
else is skipped with a warning. Evidence ids are **not** sent to any servlet
field; they remain in the payload/provenance and the receipt.

Mapping rules:

- One Apopsis Issue = the payload issue label; topics = payload topic labels.
- One position per payload position, in `turn_index` order; the receipt records
  `turn_index → external position URI`.
- `supports` → SupportComment; `objectsTo` → AttackComment with
  `attack_aspect` (default `"Insufficient"`, recorded as a warning because
  Talos relations are not Apopsis aspects). `respondsTo` without valence and
  `reframe` have no servlet equivalent → skipped with a warning.
- Vote `accept` → VoteUp; `reject` → VoteDown; `abstain` → skipped with a
  warning. `reframe` annotations are not votes and are skipped.
- Comment text is a deterministic provenance marker:
  `"[Talos] <source_relation> → <target>"`. It is not a fabricated claim.
- Scores: for each mapped position URI, `onLoadUpdateScoresServlet` is called.
  A pair `[uri, score]` maps `acceptance=score` and omits `quality`; an object
  with `acceptance`/`quality` maps both. Non-numeric values are skipped with a
  warning. The scalar-score limitation is recorded in the receipt warnings.
- `import_id` is the created issue URI. The servlet has no bulk import, so
  submission is a sequence of POSTs.
- Idempotency is local: `submit_run` reuses a `submitted`/`scored` receipt
  whose `payload_sha256`/`base_url`/transport match unless `force=True`; a
  `partial` receipt blocks reuse (see Receipt and orchestration). A
  mid-sequence failure raises `ApopsisPartialSubmissionError` with the mapping
  created so far; the orchestrator writes a `partial` receipt. Partial content
  cannot be undone automatically; that limitation is documented in the
  receipt warning.
- All observed array indices live in named constants at the top of
  `servlet.py`; a real instance that differs is a one-place adjustment.

## Receipt and orchestration

`src/core/apopsis_bridge/client.py` also owns:

```python
APOPSIS_RECEIPT_NAME = "apopsis_receipt.json"

def submit_run(run_dir, client, *, user_id="", force=False) -> ApopsisReceipt
def fetch_and_attach_scores(run_dir, client, *, user_id="") -> Optional[Path]
def roundtrip_run(run_dir, client, *, user_id="", force=False) -> RoundTripResult
```

`submit_run`:

1. If `apopsis_payload.json` is missing, call `compile_apopsis_bundle()`.
2. Read the exact payload bytes and compute `payload_sha256`; compute the
   canonical-JSON `idempotency_key`.
3. Reuse a receipt unless `force=True` only when its status is `submitted` or
   `scored` and its base URL, `payload_sha256` and transport match. A
   `partial` receipt is not reused: `submit_run` raises
   `ApopsisPartialSubmissionError` with the recorded mapping. `--force`
   resubmits, which may duplicate content; there is no automatic resume in
   this increment.
4. Otherwise call `client.submit(payload, idempotency_key=idempotency_key)`
   and write the receipt atomically. `payload_sha256` is the hash of the
   payload file bytes, used to match a re-run; `idempotency_key` is the
   canonical-JSON hash sent to the service.

Receipt (deterministic, no credentials, no timestamps):

```json
{
  "version": "apopsis-client-v0",
  "run_id": "...",
  "base_url": "...",
  "transport": "http",
  "idempotency_key": "<sha256>",
  "payload_sha256": "<sha256>",
  "import_id": "...",
  "positions": {"1": "..."},
  "status": "submitted",
  "last_scores_sha256": "",
  "warnings": []
}
```

`fetch_and_attach_scores` reads the receipt (including a `partial` receipt, for
read-only score fetching), fetches scores, passes `{"scores": scores +
unmatched}` to `attach_apopsis_scores()`, then rewrites the receipt with
`status="scored"` — a receipt that was `partial` keeps `status="partial"` and
records the digest/warnings — the scores digest, and warnings. If no scores
arrive, nothing is passed to the joiner: the return value is `None`, `status`
stays `"submitted"` (or `"partial"`), no `scores.json` is written, and the
call succeeds with a warning. When scores are written, the return value is the
`scores.json` path. `RoundTripResult.scores_path` is `Optional[Path]`.

`roundtrip_run` composes the two and returns `RoundTripResult(receipt,
payload_path, scores_path, scores_count, unmatched_count, warnings)`.
`fetch_and_attach_scores` is exposed separately so a later score pull can
reuse a submission.

## Campaign integration

`CampaignConfig` gains an optional frozen `ApopsisCampaignConfig` (`base_url`,
`transport`, `category`, `timeout_s`) parsed from an optional `apopsis` block
in YAML/JSON. Credentials come only from the environment. CLI flags
`--apopsis-base-url`, `--apopsis-transport`, `--apopsis-category` override.

`run_campaign(..., apopsis_client=None)`:

- Client construction is a campaign preflight: it happens once, before the
  workspace copy and any cell. If `apopsis_client` is None and the config has
  an `apopsis` block, construct one from config + environment. An invalid
  transport, missing base URL or missing servlet credentials raise
  `ApopsisConfigError` → `CampaignError`, aborting before the first run (the
  CLI exits 1). Only errors raised after construction are contained per cell.
  If neither a client nor an `apopsis` block exists, no round-trip happens.
- After `compile_apopsis_bundle()` in a successful cell, call
  `roundtrip_run(run_dir, client)`. On `ApopsisClientError`, set
  `apopsis_status="failed"` and `apopsis_error`; do not fail the cell.
- Add `SUMMARY_COLUMNS`:

```
apopsis_status, apopsis_import_id,
apopsis_acceptance_mean, apopsis_quality_mean,
apopsis_scored_turns, apopsis_unmatched,
apopsis_scores_path, apopsis_error
```

- `_row_for()` defaults them to empty/None/0 so failed rows stay rectangular.
- `apopsis_status` is `scored` when `scores.json` was written, `submitted`
  when submission succeeded but no scores arrived, `partial` when the servlet
  adapter failed mid-sequence, and `failed` for transport/auth/contract errors.
  A `partial` row fills `apopsis_import_id` and `apopsis_scores_path` from the
  partial receipt when available; `apopsis_scores_path` is empty whenever no
  `scores.json` exists.
- Means are over numeric values only; missing quality does not become zero.
  `apopsis_scored_turns` counts rows in `scores.json`'s `scores` list;
  `apopsis_unmatched` counts its `unmatched` list.
- The campaign log JSONL carries the same row.

## CLI

`scripts/apopsis_roundtrip.py`:

```
--run-dir DIR                 required
--transport http|servlet      default env/APOPSIS_TRANSPORT or "http"
--base-url URL                default env/APOPSIS_BASE_URL; required
--category NAME               servlet only
--scores-only                 reuse an existing receipt; do not submit
--force                       resubmit even when a receipt matches
--user-id ID                  payload username inference override
```

Exit 0 when submission (or `--scores-only` fetch) succeeds; 1 on config,
auth, transport or contract error. A successful fetch with no scores still
exits 0 and prints `scores: 0`, omitting the scores path. It prints
`import_id`, `scores`, `unmatched`, receipt and scores paths. Credentials are
read from the environment only.

## Security

- Token/password live only in `ApopsisConfig` and the `requests.Session`;
  never in a receipt, `scores.json`, `run.json`, CSV, log or exception text.
- Error messages may name the base URL and route, never headers or bodies.
- No request/response body logging.
- `base_url` must be `http`/`https`; no implicit host.
- The servlet adapter sends only public payload data (issue/topic/claim text,
  relations and the provenance marker) — never private notes, prompts, memory
  records or evidence ids.
- TLS verification is on by default.
- Tests never touch a non-loopback host.

## Verification

`tests/apopsis_stub.py` — canonical loopback server (`ThreadingHTTPServer`,
real HTTP), with state for token, imports, positions, scores, pending/202,
error sequences, dropped connections and a request log.

`tests/apopsis_servlet_stub.py` — demo-shaped loopback: login/session cookie,
`DebateServlet`, `PositionServlet`, support/attack/vote routes, score route,
with failure knobs and a request log.

`tests/test_apopsis_client.py`:

- HTTP: submit/fetch happy path; idempotent resubmission returns the same
  import id and the server recomputes the canonical key from the received
  body; 401; 500→retry→200; 202→poll→200; malformed JSON; unreachable;
  receipt byte-determinism; no credentials in receipt.
- Servlet: login; issue/positions/arguments/votes created with the expected
  request fields; mapping persisted; neutral/reframe/abstain skipped with
  warnings; scalar score normalized; auth failure; partial submission raises
  with the partial mapping, blocks reuse without `force`, and still permits a
  read-only score fetch.
- Preflight: an invalid Apopsis config aborts `run_campaign` before any cell;
  a post-construction client failure is contained to its cell.

`tests/test_apopsis_roundtrip.py`:

- A real run (reusing the existing loopback-OpenAI + Qdrant fixture) →
  payload → canonical loopback round-trip → `apopsis_receipt.json` +
  `scores.json`; matched turns and means; rerun is idempotent; `--scores-only`
  path; no scores returns `None` and writes no file (no zeros).
- A partial servlet receipt: `submit_run` refuses without `force`,
  `fetch_and_attach_scores` still reads it, and the campaign row reports
  `apopsis_status="partial"` with the import id when present.
- One real one-cell campaign with a loopback Apopsis client asserts the score
  columns and that an Apopsis failure leaves the cell `completed` with
  `apopsis_status="failed"`; a malformed Apopsis config aborts before any
  cell.

Full `pytest tests -q` green; no network dependency; no mocks in the new
tests.

## What is left to the builder

- Exact module split/helper names and dataclass field order.
- Circuit-breaker/backoff constants beyond the stated defaults.
- Test-file organization and fixture reuse between `test_apopsis_bridge.py`,
  `test_apopsis_roundtrip.py` and `test_campaign_runner.py`.
- Column order within the appended `SUMMARY_COLUMNS` block.
- The servlet adapter's array-index constants are observations; a real
  instance may require adjusting them in one place.

## Risks

- The servlet API was read from public demo JavaScript; a real deployment may
  differ. The adapter is isolated, and no test asserts the live demo.
- Apopsis may score asynchronously. The HTTP contract models this with `202`
  polling; the servlet adapter is synchronous.
- A scalar servlet score may represent overall strength, not ACC/QUA. It maps
  to `acceptance`, `quality` is omitted, and the receipt warns.
- A partial servlet submission cannot be rolled back automatically. The
  partial receipt and warning make the state visible; retrying with `force`
  may duplicate content.
