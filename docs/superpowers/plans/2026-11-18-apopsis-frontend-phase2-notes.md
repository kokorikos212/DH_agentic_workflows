# Apopsis frontend — Phase 2 backend endpoints

Phase 1 (shipped) is read-only: the panel reads `apopsis_receipt.json`,
`scores.json`, `apopsis_payload.json` and `conversation_metrics.ttl` through
the existing sandbox `readFile` endpoint. Nothing is submitted and no
credential reaches the browser.

Phase 2 needs these server endpoints before any Submit/Fetch/campaign UI is
honest:

## 1. Read (optional consolidation)

`GET /api/discourse/deliberation/runs/{run_id}/apopsis`

Returns `{ok, run_dir, receipt, scores, artifacts, error?}` with the same
containment and `Cache-Control: no-store` rules as the other deliberation
reads. `receipt` is the **browser-facing projection** — the same shape as
`DeliberationApopsisReceipt` in `frontend/src/api.ts`: `version`, `run_id`,
`transport`, `import_id`, `positions`, `status`, `last_scores_sha256`,
`warnings`. It never includes `base_url`, `idempotency_key` or
`payload_sha256`. The endpoint would replace the panel's four sandbox reads
and keep shape validation in one place. Auth/session follows the
deliberation API.

## 2. Submit

`POST /api/discourse/deliberation/runs/{run_id}/apopsis`

Body: `{deployment?, transport?, category?, force?}`. **No `base_url` is
accepted from the browser.** `deployment` is an optional name of a
server-side, allowlisted Apopsis profile (base URL + credential source);
omitting it uses the default configured profile. An unknown profile is a
4xx before any network call. The base URL and credentials are resolved
**only server-side** (config/environment); a project user can never make the
server contact an arbitrary host with its bearer token/servlet session.
The handler calls the existing `roundtrip_run`/`submit_run`, writes the
receipt, and returns `{ok, receipt, error?}` with the browser-facing receipt
projection. A failed round-trip must be reported as an Apopsis status, never
fail or hide the completed deliberation run. The response must not include a
token, password, authorization header, request body, or a credential-bearing
URL.

## 3. Fetch scores

`POST /api/discourse/deliberation/runs/{run_id}/apopsis/scores`

Body: `{deployment?}` only (or empty; the receipt's server-resolved profile
is reused). **No `base_url`.** Calls `fetch_and_attach_scores` server-side,
writes `scores.json`, returns `{ok, scores, unmatched, error?}`. Same
credential and profile-allowlist rule as Submit.

## 4. Campaign rows

- `GET /api/discourse/campaigns` — list campaign ids/names under an
  allowlisted campaign root.
- `GET /api/discourse/campaigns/{campaign_id}/rows` — typed
  `campaign_summary.csv`/`.parquet` rows, read server-side.

The browser never parses an arbitrary host path; the server validates the
campaign id against the allowlisted root. The row type carries the existing
`apopsis_status`, `apopsis_import_id`, `apopsis_acceptance_mean`,
`apopsis_quality_mean`, `apopsis_scored_turns`, `apopsis_unmatched`,
`apopsis_scores_path` and `apopsis_error` fields, with a campaign-level
`failed` row still distinct from a completed run.

## Security and behavior rules

- Credentials stay in the server process; no endpoint reflects them.
- **No browser-supplied base URL or host.** Deployment profiles are an
  allowlist resolved server-side, which closes both the token-exfiltration
  path (attacker URL receives the bearer token) and SSRF. Do not add a raw
  `base_url` field to any browser request later.
- Every response carrying a receipt uses the browser-facing projection, never
  the raw file (no `base_url`/`idempotency_key`/`payload_sha256`).
- `failed` is a campaign/round-trip status field, not a deliberation failure.
- All run ids resolve through the existing vault containment helpers; no
  client-supplied filesystem path is trusted.
- POST endpoints follow the existing CSRF/origin and auth conventions.
- Responses are `no-store`; errors name the base URL/route only, never
  headers or bodies.

Phase 1 deliberately ships none of these; it leaves the typed read result as
the seam to swap in the consolidated endpoint without changing the panel.
