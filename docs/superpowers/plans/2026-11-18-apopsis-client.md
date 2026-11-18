# Apopsis Client & Score Round-Trip Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Submit a completed Talos run's `apopsis_payload.json` to an Apopsis service, persist a turn→entity receipt, fetch acceptance/quality scores into `scores.json`, and surface them in campaign rows — with a canonical HTTP client, a demo-shaped servlet adapter, and real loopback servers only.

**Architecture:** A client protocol with two implementations: `HttpApopsisClient` speaks a versioned canonical JSON contract (`apopsis-client-v0`), and `ServletApopsisClient` drives the observed Apopsis demo servlets. An orchestrator reuses the existing `compile_apopsis_bundle()` and `attach_apopsis_scores()` and writes a deterministic `apopsis_receipt.json`. The campaign constructs the client once as a preflight and round-trips each successful cell.

**Tech Stack:** Python 3.10, `requests`, `rdflib`, `pandas`, `pytest`, standard-library `ThreadingHTTPServer`, and the existing loopback OpenAI + embedded Qdrant fixtures.

**Spec:** `docs/superpowers/specs/2026-11-18-apopsis-client-design.md`

## Global Constraints

- Work on branch `feat/apopsis-client`; merge only after the full suite is green.
- Do not edit `src/core/deliberation/engine.py`, `prompts.py` or `artifacts.py`.
- Reuse `compile_apopsis_bundle()` and `attach_apopsis_scores()` unchanged.
- Every network test uses a real loopback server on `127.0.0.1`; no `unittest.mock`, no `monkeypatch` of HTTP, no live demo or internet.
- `base_url` is always explicit; there is no default host. Never target `demos.isl.ics.forth.gr` in code or tests.
- A missing score is never `0`; no `scores.json` is written when no scores arrive.
- Credentials/tokens never reach a receipt, `scores.json`, `run.json`, CSV, log, exception text or git.
- Receipts and `scores.json` are deterministic for the same inputs/responses.
- Campaign execution stays sequential; a post-construction Apopsis failure never fails a completed deliberation cell.
- Canonical JSON = `json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")`.

## Review Focus

1. **Unreachable or failing Apopsis** — a real transport/500/timeout must surface as `ApopsisTransportError` with no content side effects, and a campaign cell must stay `completed` with `apopsis_status="failed"`.
2. **Pending (202) scores** — polling is bounded; a timeout yields an empty score set, not zeros, and writes no `scores.json`.
3. **Partial servlet submission** — the receipt is `partial`, reuse without `--force` is refused, and a score pull still works read-only.
4. **Auth failures** — a bad token or rejected login is `ApopsisAuthError` and creates no Issue/position.
5. **No scores / missing quality** — `fetch_and_attach_scores` returns `None`, no file is written, and campaign means stay blank rather than zero.

---

### Task 1: Canonical contract surface + loopback server

**Files:**
- Create: `src/core/apopsis_bridge/client.py`
- Create: `tests/apopsis_stub.py`
- Create: `tests/test_apopsis_client.py`

**Interfaces:**
- Produces:
  - `APOPSIS_CONTRACT = "apopsis-client-v0"`
  - `ApopsisClientError(ValueError)`, `ApopsisConfigError`, `ApopsisAuthError`, `ApopsisTransportError`, `ApopsisContractError`, `ApopsisScoreError`, `ApopsisPartialSubmissionError`
  - `ApopsisConfig` (fields: `base_url`, `transport="http"`, `token=None`, `username=""`, `password=""`, `email=""`, `timeout_s=10.0`, `max_retries=2`, `score_wait_s=30.0`, `category="General"`, `attack_aspect="Insufficient"`), `ApopsisConfig.from_env(**overrides)`, `ApopsisConfig.validate()`
  - `ApopsisSubmission(import_id: str, run_id: str, positions: Mapping[int, str], warnings: Tuple[str, ...] = ())`
  - `canonical_json_bytes(value: Any) -> bytes` (the UTF-8 canonical JSON used for the key and the body)
  - `HttpApopsisClient(config)` with `base_url`, `submit(payload, *, idempotency_key="") -> ApopsisSubmission`, `fetch_scores(submission) -> Mapping[str, Any]`
  - `tests/apopsis_stub.py`: `ApopsisLoopbackServer` (context manager with `.base_url`, `.state`) and `ApopsisLoopbackState` (`.token`, `.imports`, `.scores`, `.score_factory`, `.status_sequence`, `.pending_count`, `.malformed`, `.requests`, `.reset()`)

- [ ] **Step 1: Write the failing tests**

Create `tests/test_apopsis_client.py` with the project bootstrap used by the other Apopsis tests (`import app`, then `from talos_src.core.apopsis_bridge.client import ...`). Add:

```python
def test_submits_a_run_and_fetches_its_scores():
    with ApopsisLoopbackServer() as server:
        server.state.token = "secret"
        server.state.scores["run-1"] = [
            {"turn_index": 1, "acceptance": 0.8, "quality": 0.7},
            {"turn_index": 2, "acceptance": 0.4, "quality": 0.5},
        ]
        client = HttpApopsisClient(ApopsisConfig(
            base_url=server.base_url, token="secret"))
        submission = client.submit(
            {"run_id": "run-1", "positions": [{"turn_index": 1},
                                              {"turn_index": 2}]})
        scores = client.fetch_scores(submission)

    assert submission.import_id
    assert submission.run_id == "run-1"
    assert submission.positions == {1: "urn:apopsis:position:run-1:001",
                                    2: "urn:apopsis:position:run-1:002"}
    assert scores["run_id"] == "run-1"
    assert scores["scores"][0]["acceptance"] == pytest.approx(0.8)


def test_a_bad_token_is_an_auth_error():
    with ApopsisLoopbackServer() as server:
        server.state.token = "secret"
        client = HttpApopsisClient(ApopsisConfig(
            base_url=server.base_url, token="wrong"))
        with pytest.raises(ApopsisAuthError):
            client.submit({"run_id": "run-1", "positions": []})


def test_an_unreachable_base_url_is_a_transport_error():
    client = HttpApopsisClient(ApopsisConfig(
        base_url="http://127.0.0.1:1", max_retries=0, timeout_s=0.2))
    with pytest.raises(ApopsisTransportError):
        client.submit({"run_id": "run-1", "positions": []})


def test_a_malformed_response_is_a_contract_error():
    with ApopsisLoopbackServer() as server:
        server.state.malformed = True
        client = HttpApopsisClient(ApopsisConfig(base_url=server.base_url))
        with pytest.raises(ApopsisContractError):
            client.submit({"run_id": "run-1", "positions": []})


def test_config_requires_an_explicit_http_url_and_known_transport():
    with pytest.raises(ApopsisConfigError):
        ApopsisConfig(base_url="").validate()
    with pytest.raises(ApopsisConfigError):
        ApopsisConfig(base_url="ftp://host", transport="http").validate()
    with pytest.raises(ApopsisConfigError):
        ApopsisConfig(base_url="http://host", transport="carrier-pigeon").validate()
    config = ApopsisConfig.from_env(
        base_url="http://host", token="t", username="u")
    assert config.email == "u"
```

- [ ] **Step 2: Run the test and verify it fails**

Run: `pytest tests/test_apopsis_client.py -q`
Expected: collection error (`client.py` / `apopsis_stub.py` missing).

- [ ] **Step 3: Implement the loopback server and the minimal HTTP client**

`tests/apopsis_stub.py`: `ThreadingHTTPServer` on `("127.0.0.1", 0)`, `protocol_version = "HTTP/1.1"`, quiet `log_message`. Routes:

- `POST /imports`: if `state.token`, require `Authorization: Bearer <token>` else 401. Parse the body; recompute `sha256(canonical JSON(body))`; if `Idempotency-Key` is present and differs, 400. If the key was seen, return the stored import. Otherwise mint `import-<n>` and store the payload plus `positions = {str(p["turn_index"]): "urn:apopsis:position:" + run_id + ":" + f"{p['turn_index']:03d}" for p in payload.get("positions", []) if "turn_index" in p}`. Return `200` with `{"contract": "apopsis-client-v0", "import_id", "run_id", "positions", "warnings": []}`.
- `GET /imports/{import_id}/scores`: auth as above; 404 for unknown import; `state.pending_count` decrements and returns `202 {"status": "pending", "retry_after_s": 0}`; otherwise `200 {"run_id": ..., "scores": state.score_factory(run_id) if state.score_factory else state.scores.get(run_id, []), "unmatched": []}`.
- `state.malformed` returns `200` with body `not json`; `state.status_sequence` pops one status and returns a 500 JSON error when non-200.
- Record `{"method", "path", "headers", "body"}` in `state.requests`.

`client.py`: config validation (`http`/`https`, transport in `("http", "servlet")`, non-empty base URL), `_canonical_bytes`, `_request` using `requests.Session` with `allow_redirects=False`, JSON parsing, auth/contract/transport error mapping, and the position/run_id/import_id validation described in the spec. `fetch_scores` returns the parsed mapping.

- [ ] **Step 4: Run the tests and verify they pass**

Run: `pytest tests/test_apopsis_client.py -q`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/core/apopsis_bridge/client.py tests/apopsis_stub.py tests/test_apopsis_client.py
git commit -m "feat(apopsis): add canonical client contract and loopback server"
```

---

### Task 2: Retries, canonical idempotency, pending scores, contract validation

**Files:**
- Modify: `src/core/apopsis_bridge/client.py`
- Modify: `tests/apopsis_stub.py`
- Modify: `tests/test_apopsis_client.py`

**Interfaces:**
- Produces: `HttpApopsisClient` retries connection errors/timeouts/429/5xx up to `max_retries` with backoff; polls `202` until `score_wait_s`; adds client-generated `warnings` to the score mapping.
- `submit()` recomputes the canonical key and raises `ApopsisContractError` when a non-empty caller key differs.

- [ ] **Step 1: Write the failing tests**

Add `import hashlib` and `canonical_json_bytes` to the test module's imports, then add:

```python
def test_a_server_error_is_retried_then_succeeds():
    with ApopsisLoopbackServer() as server:
        server.state.status_sequence = [500]
        client = HttpApopsisClient(ApopsisConfig(
            base_url=server.base_url, max_retries=2))
        submission = client.submit({"run_id": "run-1", "positions": []})
    assert submission.run_id == "run-1"
    assert len(server.state.requests) == 2


def test_exhausted_retries_raise_a_transport_error():
    with ApopsisLoopbackServer() as server:
        server.state.status_sequence = [500, 500, 500]
        client = HttpApopsisClient(ApopsisConfig(
            base_url=server.base_url, max_retries=1))
        with pytest.raises(ApopsisTransportError):
            client.submit({"run_id": "run-1", "positions": []})


def test_pending_scores_are_polled_until_ready():
    with ApopsisLoopbackServer() as server:
        server.state.pending_count = 1
        server.state.scores["run-1"] = [{"turn_index": 1, "acceptance": 0.5}]
        client = HttpApopsisClient(ApopsisConfig(
            base_url=server.base_url, score_wait_s=5.0))
        submission = client.submit({"run_id": "run-1", "positions": []})
        scores = client.fetch_scores(submission)
    assert scores["scores"] == [{"turn_index": 1, "acceptance": 0.5}]


def test_pending_timeout_returns_no_scores_with_a_warning():
    with ApopsisLoopbackServer() as server:
        server.state.pending_count = 99
        client = HttpApopsisClient(ApopsisConfig(
            base_url=server.base_url, score_wait_s=0.2))
        submission = client.submit({"run_id": "run-1", "positions": []})
        scores = client.fetch_scores(submission)
    assert scores["scores"] == []
    assert scores["warnings"]


def test_the_sent_idempotency_key_matches_the_sent_body():
    with ApopsisLoopbackServer() as server:
        client = HttpApopsisClient(ApopsisConfig(base_url=server.base_url))
        client.submit({"run_id": "run-1", "positions": []})
    request = server.state.requests[0]
    expected = hashlib.sha256(canonical_json_bytes(request["body"])).hexdigest()
    assert request["headers"]["Idempotency-Key"] == expected


def test_a_wrong_idempotency_key_is_a_contract_error():
    with ApopsisLoopbackServer() as server:
        client = HttpApopsisClient(ApopsisConfig(base_url=server.base_url))
        with pytest.raises(ApopsisContractError):
            client.submit({"run_id": "run-1", "positions": []},
                          idempotency_key="0" * 64)


def test_duplicate_turn_indices_are_a_contract_error():
    with ApopsisLoopbackServer() as server:
        server.state.scores["run-1"] = [
            {"turn_index": 1, "acceptance": 0.2},
            {"turn_index": 1, "acceptance": 0.3},
        ]
        client = HttpApopsisClient(ApopsisConfig(base_url=server.base_url))
        submission = client.submit({"run_id": "run-1", "positions": []})
        with pytest.raises(ApopsisContractError):
            client.fetch_scores(submission)
```

- [ ] **Step 2: Run and verify failure**

Run: `pytest tests/test_apopsis_client.py -q`
Expected: the new tests fail (no retry/poll/validation).

- [ ] **Step 3: Implement**

Add `_request_with_retries` (retry connection errors, timeouts, 429 and 5xx; exponential backoff 0.5 s, 1 s, capped 5 s; `Retry-After` bounded), `fetch_scores` polling with `time.monotonic()` deadline and `retry_after_s`, `_validate_scores` (integer `turn_index`, numeric optional acceptance/quality, duplicate turn indices), and the canonical-Key check. Add stub support for `status_sequence`, `pending_count`, and request header/body logging.

- [ ] **Step 4: Run and verify pass**

Run: `pytest tests/test_apopsis_client.py -q`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/core/apopsis_bridge/client.py tests/apopsis_stub.py tests/test_apopsis_client.py
git commit -m "feat(apopsis): retry, poll and validate the canonical contract"
```

---

### Task 3: Receipt and round-trip orchestration

**Files:**
- Modify: `src/core/apopsis_bridge/client.py`
- Create: `tests/test_apopsis_roundtrip.py`

**Interfaces:**
- Produces:
  - `APOPSIS_RECEIPT_NAME = "apopsis_receipt.json"`
  - `ApopsisReceipt` frozen dataclass with fields `version`, `run_id`, `base_url`, `transport`, `idempotency_key`, `payload_sha256`, `import_id`, `positions`, `status`, `last_scores_sha256=""`, `warnings=()`; `.to_payload()`, `.from_payload(data)`, `.read(run_dir) -> Optional[ApopsisReceipt]`, `.write(run_dir) -> Path`
  - `RoundTripResult(receipt, payload_path, scores_path: Optional[Path], scores_count: int, unmatched_count: int, warnings: Tuple[str, ...])`
  - `submit_run(run_dir, client, *, user_id="", force=False) -> ApopsisReceipt`
  - `fetch_and_attach_scores(run_dir, client, *, user_id="") -> Optional[Path]`
  - `roundtrip_run(run_dir, client, *, user_id="", force=False) -> RoundTripResult`
  - `client_from_config(config: ApopsisConfig) -> ApopsisClient` (http or servlet)
- Consumes: `compile_apopsis_bundle`, `attach_apopsis_scores`, `APOPSIS_PAYLOAD_NAME` from `.compiler`.

- [ ] **Step 1: Write the failing tests**

Create `tests/test_apopsis_roundtrip.py`. Reuse the real rendered run folder:

```python
from tests.test_metric_compiler import _write_run_folder, RUN_ID
from talos_src.core.apopsis_bridge.client import (
    APOPSIS_RECEIPT_NAME, ApopsisConfig, HttpApopsisClient,
    fetch_and_attach_scores, roundtrip_run, submit_run)
from talos_src.core.apopsis_bridge.compiler import APOPSIS_PAYLOAD_NAME, SCORES_NAME

@pytest.fixture
def run_dir(tmp_path):
    return _write_run_folder(tmp_path)
```

Add:

```python
def test_roundtrip_writes_a_receipt_and_joined_scores(run_dir):
    with ApopsisLoopbackServer() as server:
        server.state.scores[RUN_ID] = [
            {"turn_index": 1, "acceptance": 0.8, "quality": 0.6},
            {"turn_index": 2, "acceptance": 0.5, "quality": 0.4},
        ]
        client = HttpApopsisClient(ApopsisConfig(
            base_url=server.base_url, token="secret"))
        result = roundtrip_run(run_dir, client, user_id="alice")

    assert (run_dir / APOPSIS_RECEIPT_NAME).is_file()
    assert result.receipt.status == "scored"
    assert result.scores_path == run_dir / SCORES_NAME
    assert result.scores_count == 2
    scores = json.loads((run_dir / SCORES_NAME).read_text())
    assert [item["turn_index"] for item in scores["scores"]] == [1, 2]
    receipt_text = (run_dir / APOPSIS_RECEIPT_NAME).read_text()
    assert "secret" not in receipt_text


def test_a_second_roundtrip_reuses_the_receipt(run_dir):
    payload_scores = [{"turn_index": 1, "acceptance": 0.8}]
    with ApopsisLoopbackServer() as server:
        server.state.scores[RUN_ID] = payload_scores
        client = HttpApopsisClient(ApopsisConfig(base_url=server.base_url))
        first = roundtrip_run(run_dir, client, user_id="alice")
        first_bytes = (run_dir / APOPSIS_RECEIPT_NAME).read_bytes()
        second = roundtrip_run(run_dir, client, user_id="alice")
        assert len(server.state.imports) == 1

    assert first.receipt.import_id == second.receipt.import_id
    assert (run_dir / APOPSIS_RECEIPT_NAME).read_bytes() == first_bytes


def test_no_scores_writes_no_scores_file(run_dir):
    with ApopsisLoopbackServer() as server:
        client = HttpApopsisClient(ApopsisConfig(base_url=server.base_url))
        result = roundtrip_run(run_dir, client, user_id="alice")

    assert result.scores_path is None
    assert result.scores_count == 0
    assert not (run_dir / SCORES_NAME).exists()
    assert result.receipt.status == "submitted"


def test_scores_only_reads_an_existing_receipt(run_dir):
    with ApopsisLoopbackServer() as server:
        server.state.scores[RUN_ID] = [{"turn_index": 1, "acceptance": 0.9}]
        client = HttpApopsisClient(ApopsisConfig(base_url=server.base_url))
        submit_run(run_dir, client, user_id="alice")
        path = fetch_and_attach_scores(run_dir, client)

    assert path == run_dir / SCORES_NAME
    assert len(server.state.requests) == 2  # submit + one score fetch


def test_missing_payload_is_compiled_before_submission(run_dir):
    with ApopsisLoopbackServer() as server:
        client = HttpApopsisClient(ApopsisConfig(base_url=server.base_url))
        submit_run(run_dir, client, user_id="alice")
    assert (run_dir / APOPSIS_PAYLOAD_NAME).is_file()
```

- [ ] **Step 2: Run and verify failure**

Run: `pytest tests/test_apopsis_roundtrip.py -q`
Expected: ImportError / missing symbols.

- [ ] **Step 3: Implement**

`submit_run`: compile payload if missing; read file bytes and parsed payload; `payload_sha256`; canonical key; read receipt; reuse only `submitted`/`scored` with matching base URL, payload hash and transport; a `partial` receipt raises `ApopsisPartialSubmissionError`. On client submit, write the receipt atomically through `compiler._write_payload` (same deterministic writer); on `ApopsisPartialSubmissionError`, write `status="partial"` with the exception's submission and re-raise.

`fetch_and_attach_scores`: read receipt (raise `ApopsisContractError` if missing); validate `client.base_url == receipt.base_url`; call `client.fetch_scores(ApopsisSubmission(...))`; strip client `warnings`; if the combined score list is empty, update the receipt status/warnings and return `None`; else call `attach_apopsis_scores(run_dir, {"scores": scores + unmatched})`, hash the written file into `last_scores_sha256`, set `status="scored"` unless the receipt was `partial` (then keep `"partial"`), rewrite the receipt, return the path.

`roundtrip_run`: `submit_run`, then `fetch_and_attach_scores`; read `scores.json` for counts (0/None when absent); return `RoundTripResult` with combined warnings.

`client_from_config`: import lazily to avoid a cycle; return `ServletApopsisClient` for `"servlet"`, else `HttpApopsisClient`.

- [ ] **Step 4: Run and verify pass**

Run: `pytest tests/test_apopsis_roundtrip.py -q`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/core/apopsis_bridge/client.py tests/test_apopsis_roundtrip.py
git commit -m "feat(apopsis): persist receipts and attach fetched scores"
```

---

### Task 4: Servlet adapter + demo-shaped loopback

**Files:**
- Create: `src/core/apopsis_bridge/servlet.py`
- Create: `tests/apopsis_servlet_stub.py`
- Modify: `tests/test_apopsis_client.py`
- Modify: `tests/test_apopsis_roundtrip.py`

**Interfaces:**
- Produces: `ServletApopsisClient(config)` with `base_url`, `submit(payload, *, idempotency_key="") -> ApopsisSubmission`, `fetch_scores(submission) -> Mapping[str, Any]`.
- Route/field constants at module top: `LOGIN_ROUTE`, `DEBATE_ROUTE`, `POSITION_ROUTE`, `SUPPORT_ROUTE`, `ATTACK_ROUTE`, `VOTE_UP_ROUTE`, `VOTE_DOWN_ROUTE`, `SCORES_ROUTE`, and the observed indices `ISSUE_URI_INDEX = 1`, `POSITION_URI_INDEX = 6`.
- `tests/apopsis_servlet_stub.py`: `ServletLoopbackServer` (`.base_url` ends with `/apopsis/`, `.state`), `ServletLoopbackState` (`.username`, `.password`, `.scores: dict[int, float]`, `.fail_on`, `.fail_at_call`, `.requests`, `.reset()`). `fail_at_call` is 1-based: the named route returns `500` on that call and succeeds on the others.

- [ ] **Step 1: Write the failing tests**

Add to `tests/test_apopsis_client.py`:

```python
def test_servlet_creates_the_debate_and_reads_scores():
    payload = {
        "run_id": "run-1",
        "issue": {"label": "Legitimacy?"},
        "topics": [{"label": "Legitimacy"}, {"label": "Rules"}],
        "positions": [
            {"turn_index": 1, "claim": "Claim one.", "target_concept": "Legitimacy"},
            {"turn_index": 2, "claim": "Claim two.", "target_concept": "Rules"},
        ],
        "arguments": [
            {"from_position": "position:run-1:001", "to": "issue:run-1",
             "mapping": "objectsTo", "source_relation": "ibis:rebuts",
             "target": "topic"},
        ],
        "votes": [
            {"turn_index": 1, "vote": "accept", "agent_id": "a"},
            {"turn_index": 1, "vote": "abstain", "agent_id": "b"},
        ],
        "evidence": [],
    }
    with ServletLoopbackServer() as server:
        server.state.scores = {1: 0.7, 2: 0.2}
        client = ServletApopsisClient(ApopsisConfig(
            base_url=server.base_url, transport="servlet",
            username="alice", password="pw"))
        submission = client.submit(payload)
        scores = client.fetch_scores(submission)

    assert set(submission.positions) == {1, 2}
    assert any(r["path"].endswith("DebateServlet") for r in server.state.requests)
    assert any(r["path"].endswith("PositionServlet") for r in server.state.requests)
    assert any(r["path"].endswith("AttackCommentServlet") for r in server.state.requests)
    assert sum(r["path"].endswith("VoteUpServlet") for r in server.state.requests) == 1
    assert sum(r["path"].endswith("VoteDownServlet") for r in server.state.requests) == 0
    assert "abstain" in " ".join(submission.warnings)
    assert scores["scores"] == [
        {"turn_index": 1, "acceptance": 0.7},
        {"turn_index": 2, "acceptance": 0.2},
    ]
    assert all("quality" not in item for item in scores["scores"])


def test_servlet_login_failure_is_an_auth_error():
    with ServletLoopbackServer() as server:
        client = ServletApopsisClient(ApopsisConfig(
            base_url=server.base_url, transport="servlet",
            username="alice", password="wrong"))
        with pytest.raises(ApopsisAuthError):
            client.submit({"run_id": "run-1", "positions": []})
    assert not any("PositionServlet" in r["path"]
                   for r in server.state.requests)


def test_servlet_partial_failure_carries_the_mapping():
    with ServletLoopbackServer() as server:
        server.state.fail_on = "PositionServlet"
        server.state.fail_at_call = 2
        client = ServletApopsisClient(ApopsisConfig(
            base_url=server.base_url, transport="servlet",
            username="alice", password="pw"))
        with pytest.raises(ApopsisPartialSubmissionError) as excinfo:
            client.submit({"run_id": "run-1", "positions": [
                {"turn_index": 1, "claim": "One.", "target_concept": "A"},
                {"turn_index": 2, "claim": "Two.", "target_concept": "B"},
            ]})
    assert set(excinfo.value.submission.positions) == {1}
```

Add this to `tests/test_apopsis_roundtrip.py` (it needs the `run_dir` fixture and the orchestrator and servlet imports):

```python
def test_partial_receipt_blocks_reuse_but_allows_scores_only(run_dir):
    with ServletLoopbackServer() as server:
        server.state.fail_on = "PositionServlet"
        server.state.fail_at_call = 2
        server.state.scores = {1: 0.5}
        client = ServletApopsisClient(ApopsisConfig(
            base_url=server.base_url, transport="servlet",
            username="alice", password="pw"))
        with pytest.raises(ApopsisPartialSubmissionError):
            roundtrip_run(run_dir, client, user_id="alice")
        with pytest.raises(ApopsisPartialSubmissionError):
            submit_run(run_dir, client, user_id="alice")  # no force
        path = fetch_and_attach_scores(run_dir, client)
        receipt = ApopsisReceipt.read(run_dir)

    assert path is not None and path.is_file()
    assert receipt.status == "partial"
```

Also test that a `respondsTo`-without-valence argument and a `reframe` are skipped with warnings and no support/attack request.

- [ ] **Step 2: Run and verify failure**

Run: `pytest tests/test_apopsis_client.py -q`
Expected: ImportError for `ServletApopsisClient` / missing stub.

- [ ] **Step 3: Implement**

`servlet.py`: `requests.Session`; lazy `login()` posts URL-encoded `{username, password}` as `text/plain` to `LOGIN_ROUTE`, treats a null response as `ApopsisAuthError`, and keeps the session cookie. `submit()` creates the Issue (`DebateServlet`, JSON content type), then positions in turn order (`PositionServlet`, JSON), then arguments (`SupportCommentServlet`/`AttackCommentServlet`, `text/plain`; `respondsTo` without valence and `reframe` skipped with warnings; `attack_aspect` warning included once), then votes (`VoteUpServlet`/`VoteDownServlet`; abstain skipped with a warning). `import_id` is the Issue URI. A non-2xx or malformed array raises `ApopsisPartialSubmissionError` carrying the mapping built so far. `fetch_scores()` calls `SCORES_ROUTE` per mapped position and normalizes a `[uri, score]` pair to `{"turn_index": i, "acceptance": float(score)}`; objects with `acceptance`/`quality` map both; non-numeric values are skipped with warnings. Never retry content-creating POSTs.

`tests/apopsis_servlet_stub.py`: real `ThreadingHTTPServer` at `/apopsis/`, cookie-gated routes, the array shapes above, a request log, `fail_on`/`fail_at_call` knobs, and per-turn scores.

- [ ] **Step 4: Run and verify pass**

Run: `pytest tests/test_apopsis_client.py -q`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/core/apopsis_bridge/servlet.py tests/apopsis_servlet_stub.py tests/test_apopsis_client.py
git commit -m "feat(apopsis): add the demo-shaped servlet adapter"
```

---

### Task 5: Campaign integration

**Files:**
- Modify: `src/core/experiment/campaign.py`
- Modify: `tests/test_campaign_runner.py`

**Interfaces:**
- Produces:
  - `ApopsisCampaignConfig(base_url: str, transport: str = "http", category: str = "General", timeout_s: float = 10.0)`
  - `CampaignConfig.apopsis: Optional[ApopsisCampaignConfig] = None`
  - `campaign_config_from_mapping` parses an optional `apopsis` block.
  - `run_campaign(..., apopsis_client=None)` constructs the client once before the cells; `ApopsisConfigError` becomes `CampaignError`.
  - `SUMMARY_COLUMNS` gains `apopsis_status`, `apopsis_import_id`, `apopsis_acceptance_mean`, `apopsis_quality_mean`, `apopsis_scored_turns`, `apopsis_unmatched`, `apopsis_scores_path`, `apopsis_error`.
- Consumes: `roundtrip_run`, `ApopsisPartialSubmissionError`, `ApopsisClientError`, `ApopsisConfig`, `client_from_config` from `..apopsis_bridge.client`.

- [ ] **Step 1: Write the failing tests**

Add `CampaignError` to the existing campaign import, plus
`from talos_src.core.apopsis_bridge.client import ApopsisConfig, HttpApopsisClient`,
`from talos_src.core.apopsis_bridge.servlet import ServletApopsisClient`,
`from tests.apopsis_stub import ApopsisLoopbackServer` and
`from tests.apopsis_servlet_stub import ServletLoopbackServer`. Add to `tests/test_campaign_runner.py`:

```python
def test_campaign_rows_carry_apopsis_scores(tmp_path):
    with ApopsisLoopbackServer() as apopsis:
        apopsis.state.score_factory = lambda run_id: [
            {"turn_index": 1, "acceptance": 0.8, "quality": 0.6},
            {"turn_index": 2, "acceptance": 0.4, "quality": 0.3},
        ]
        client = HttpApopsisClient(ApopsisConfig(base_url=apopsis.base_url))
        result, _ = _run_campaign(
            tmp_path, config=_config(tmp_path, memory_enabled=[True]),
            apopsis_client=client)

    row = result.rows[0]
    assert row["status"] == "completed"
    assert row["apopsis_status"] == "scored"
    assert row["apopsis_scored_turns"] == 2
    assert row["apopsis_acceptance_mean"] == pytest.approx(0.6)
    assert Path(row["apopsis_scores_path"]).is_file()


def test_apopsis_outage_still_leaves_the_cell_completed(tmp_path):
    with ApopsisLoopbackServer() as apopsis:
        apopsis.state.status_sequence = [500] * 10
        client = HttpApopsisClient(ApopsisConfig(
            base_url=apopsis.base_url, max_retries=0))
        result, _ = _run_campaign(
            tmp_path, config=_config(tmp_path, memory_enabled=[True]),
            apopsis_client=client)

    row = result.rows[0]
    assert row["status"] == "completed"
    assert row["apopsis_status"] == "failed"
    assert row["apopsis_error"]


def test_a_bad_apopsis_config_aborts_before_any_cell(tmp_path):
    config = _config(tmp_path, apopsis={"base_url": "", "transport": "servlet"})
    with pytest.raises(CampaignError):
        run_campaign(config, client=None, project_root=tmp_path)
    assert not (tmp_path / "campaign").exists()


def test_partial_apopsis_submission_is_reported_on_the_row(tmp_path):
    with ServletLoopbackServer() as apopsis:
        apopsis.state.fail_on = "PositionServlet"
        apopsis.state.fail_at_call = 2
        client = ServletApopsisClient(ApopsisConfig(
            base_url=apopsis.base_url, transport="servlet",
            username="alice", password="pw"))
        result, _ = _run_campaign(
            tmp_path, config=_config(tmp_path, memory_enabled=[True]),
            apopsis_client=client)

    row = result.rows[0]
    assert row["status"] == "completed"
    assert row["apopsis_status"] == "partial"
    assert row["apopsis_import_id"]
    assert row["apopsis_error"]
```

Update `_run_campaign` in that file to accept `apopsis_client=None` and pass it to `run_campaign`. The stub's `score_factory` hook is part of Task 1's state (add it there if not already).

- [ ] **Step 2: Run and verify failure**

Run: `pytest tests/test_campaign_runner.py -q`
Expected: new tests fail (unknown `apopsis`, extra columns missing).

- [ ] **Step 3: Implement**

Add the dataclass and config parsing (reject unknown/missing fields with `CampaignError`), preflight client construction (env + campaign fields; `ApopsisConfigError` → `CampaignError`) before the output-dir check, pass the client to `_run_cell`, and call `roundtrip_run` after `compile_apopsis_bundle`. Catch `ApopsisPartialSubmissionError` → `partial` + import id/error; catch `ApopsisClientError` → `failed` + error; do not alter `status`. Add `_score_values(scores_path)` to compute numeric means/counts/unmatched and merge into the row. Append the columns and defaults. Update `_summary_row` to call `_score_values`.

- [ ] **Step 4: Run and verify pass**

Run: `pytest tests/test_campaign_runner.py -q`
Expected: PASS (including the existing two-cell test).

- [ ] **Step 5: Commit**

```bash
git add src/core/experiment/campaign.py tests/test_campaign_runner.py
git commit -m "feat(campaign): round-trip Apopsis scores into the summary"
```

---

### Task 6: CLIs

**Files:**
- Create: `scripts/apopsis_roundtrip.py`
- Modify: `scripts/run_campaign.py`
- Modify: `tests/test_campaign_runner.py` (CLI help test) and `tests/test_apopsis_roundtrip.py` (roundtrip CLI test)

**Interfaces:**
- Produces: `scripts/apopsis_roundtrip.py` with the flags from the spec; exit 0 on success (including `scores: 0`), 1 on config/auth/transport/contract error.
- `scripts/run_campaign.py` gains `--apopsis-base-url`, `--apopsis-transport`, `--apopsis-category`; build/override `ApopsisCampaignConfig`.

- [ ] **Step 1: Write the failing tests**

```python
def test_apopsis_roundtrip_cli_help_exits_zero():
    result = subprocess.run(
        [sys.executable, "scripts/apopsis_roundtrip.py", "--help"],
        cwd=PROJECT_ROOT, capture_output=True, text=True)
    assert result.returncode == 0
    assert "--run-dir" in result.stdout


def test_apopsis_roundtrip_cli_rejects_a_missing_base_url(run_dir):
    result = subprocess.run(
        [sys.executable, "scripts/apopsis_roundtrip.py",
         "--run-dir", str(run_dir), "--user-id", "alice"],
        cwd=PROJECT_ROOT, capture_output=True, text=True,
        env={k: v for k, v in os.environ.items() if not k.startswith("APOPSIS_")})
    assert result.returncode == 1
    assert "base URL" in (result.stdout + result.stderr)


def test_apopsis_roundtrip_cli_round_trips_against_loopback(run_dir):
    with ApopsisLoopbackServer() as server:
        server.state.scores[RUN_ID] = [{"turn_index": 1, "acceptance": 0.5}]
        env = dict(os.environ, APOPSIS_BASE_URL=server.base_url)
        result = subprocess.run(
            [sys.executable, "scripts/apopsis_roundtrip.py",
             "--run-dir", str(run_dir), "--user-id", "alice"],
            cwd=PROJECT_ROOT, capture_output=True, text=True, env=env)
    assert result.returncode == 0, result.stderr
    assert "scores: 1" in result.stdout
```

Also assert `run_campaign.py --help` lists the three Apopsis flags.

- [ ] **Step 2: Run and verify failure**

Run: `pytest tests/test_apopsis_roundtrip.py tests/test_campaign_runner.py -q -k "cli"`
Expected: missing script/flags.

- [ ] **Step 3: Implement**

`scripts/apopsis_roundtrip.py`: bootstrap like the other scripts (`import app`), argparse, `ApopsisConfig.from_env(...)` with flag overrides, `client_from_config`, `fetch_and_attach_scores` for `--scores-only`, else `roundtrip_run`; print import id, scores count, unmatched, receipt/scores paths; map `ApopsisClientError` to stderr + exit 1. No credentials in output.

`scripts/run_campaign.py`: add the flags; if any is present, build/replace `ApopsisCampaignConfig` on the loaded config (requiring a base URL, error otherwise); pass through `run_campaign`.

- [ ] **Step 4: Run and verify pass**

Run: `pytest tests/test_apopsis_roundtrip.py tests/test_campaign_runner.py -q -k "cli"`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add scripts/apopsis_roundtrip.py scripts/run_campaign.py tests/test_apopsis_roundtrip.py tests/test_campaign_runner.py
git commit -m "feat(apopsis): add round-trip and campaign CLI flags"
```

---

### Task 7: Package exports and full verification

**Files:**
- Modify: `src/core/apopsis_bridge/__init__.py`
- Modify: `tests/test_apopsis_client.py` (import-surface test)

**Interfaces:**
- `from talos_src.core.apopsis_bridge import (ApopsisConfig, HttpApopsisClient, ServletApopsisClient, ApopsisReceipt, RoundTripResult, roundtrip_run, submit_run, fetch_and_attach_scores, client_from_config, ApopsisClientError, ApopsisPartialSubmissionError, APOPSIS_RECEIPT_NAME)` works.

- [ ] **Step 1: Write the failing test**

```python
def test_package_exports_the_client_surface():
    from talos_src.core.apopsis_bridge import (
        APOPSIS_RECEIPT_NAME, ApopsisConfig, ApopsisReceipt,
        HttpApopsisClient, RoundTripResult, ServletApopsisClient,
        client_from_config, fetch_and_attach_scores, roundtrip_run,
        submit_run)
    assert APOPSIS_RECEIPT_NAME == "apopsis_receipt.json"
```

- [ ] **Step 2: Run and verify failure**

Run: `pytest tests/test_apopsis_client.py::test_package_exports_the_client_surface -q`
Expected: ImportError.

- [ ] **Step 3: Add the exports**

Export the names from `client.py` and `servlet.py` (import `ServletApopsisClient` lazily or directly; the module has no third-party import beyond `requests`).

- [ ] **Step 4: Run the focused suites**

Run: `pytest tests/test_apopsis_client.py tests/test_apopsis_roundtrip.py tests/test_campaign_runner.py tests/test_apopsis_bridge.py tests/test_metric_compiler.py -q`
Expected: PASS, 0 failures.

- [ ] **Step 5: Run the full suite**

Run: `pytest tests -q`
Expected: PASS. Record the exact passed/skipped/failed counts.

- [ ] **Step 6: Verify no live-network escape**

Run: `rg -n "demos\\.isl|ics\\.forth|http://[^1]" src/core/apopsis_bridge scripts/apopsis_roundtrip.py`
Expected: no hard-coded external host. The only URLs are `urn:` and test loopback.

- [ ] **Step 7: Commit**

```bash
git add src/core/apopsis_bridge/__init__.py tests/test_apopsis_client.py
git commit -m "feat(apopsis): export the client and round-trip surface"
```

---

## Completion checklist

- [ ] `apopsis_receipt.json` maps every submitted turn to its external entity.
- [ ] `scores.json` is written only when scores exist; missing values never become zero.
- [ ] Campaign rows carry all eight Apopsis columns; an outage leaves the cell `completed`.
- [ ] HTTP and servlet clients each pass against their real loopback servers; no mocks.
- [ ] No credential appears in any artifact, log, CSV or exception text.
- [ ] Full `pytest tests -q` is green.
- [ ] Branch `feat/apopsis-client` merged to `main` after review.
