"""The canonical Apopsis client contract and its HTTP implementation.

The client is deliberately small: one JSON-over-HTTP contract, one receipt,
and no knowledge of the deliberation engine. A servlet adapter lives beside
this module for a deployment that exposes the demo's routes; the loopback
server in ``tests/apopsis_stub.py`` implements this contract for tests.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Mapping, Optional, Tuple
from urllib.parse import quote, urlsplit

import requests

from .compiler import (
    APOPSIS_PAYLOAD_NAME,
    SCORES_NAME,
    _write_payload,
    attach_apopsis_scores,
    compile_apopsis_bundle,
)

APOPSIS_CONTRACT = "apopsis-client-v0"
APOPSIS_RECEIPT_NAME = "apopsis_receipt.json"
_TRANSPORTS = ("http", "servlet")


class ApopsisClientError(ValueError):
    """The Apopsis client cannot complete the request."""


class ApopsisConfigError(ApopsisClientError):
    """The client configuration is missing or invalid."""


class ApopsisAuthError(ApopsisClientError):
    """The service rejected the token or the login."""


class ApopsisTransportError(ApopsisClientError):
    """The service is unreachable or kept failing."""


class ApopsisContractError(ApopsisClientError):
    """The service returned a body the contract does not allow."""


class ApopsisScoreError(ApopsisClientError):
    """A score value cannot be normalized."""


class ApopsisPartialSubmissionError(ApopsisClientError):
    """A servlet submission failed after creating part of the debate."""

    def __init__(self, message: str, *, submission: "ApopsisSubmission") -> None:
        super().__init__(message)
        self.submission = submission


def canonical_json_bytes(value: Any) -> bytes:
    """The UTF-8 canonical JSON used for the body and the idempotency key."""
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"),
        ensure_ascii=False).encode("utf-8")


@dataclass(frozen=True)
class ApopsisSubmission:
    import_id: str
    run_id: str
    positions: Mapping[int, str]
    warnings: Tuple[str, ...] = ()


@dataclass(frozen=True)
class ApopsisReceipt:
    version: str
    run_id: str
    base_url: str
    transport: str
    idempotency_key: str
    payload_sha256: str
    import_id: str
    positions: Mapping[int, str]
    status: str
    last_scores_sha256: str = ""
    warnings: Tuple[str, ...] = ()

    def to_payload(self) -> Mapping[str, Any]:
        return {
            "version": self.version,
            "run_id": self.run_id,
            "base_url": self.base_url,
            "transport": self.transport,
            "idempotency_key": self.idempotency_key,
            "payload_sha256": self.payload_sha256,
            "import_id": self.import_id,
            "positions": {
                str(key): value
                for key, value in sorted(self.positions.items())
            },
            "status": self.status,
            "last_scores_sha256": self.last_scores_sha256,
            "warnings": list(self.warnings),
        }

    @classmethod
    def from_payload(cls, data: Mapping[str, Any]) -> "ApopsisReceipt":
        if not isinstance(data, Mapping):
            raise ApopsisContractError("receipt is not a JSON object")
        if data.get("version") != APOPSIS_CONTRACT:
            raise ApopsisContractError(
                "receipt contract version is not supported")
        try:
            positions = {
                int(key): str(value)
                for key, value in (data.get("positions") or {}).items()
            }
        except (TypeError, ValueError) as exc:
            raise ApopsisContractError(
                "receipt position key is not an integer") from exc
        status = str(data.get("status") or "")
        if status not in ("submitted", "scored", "partial"):
            raise ApopsisContractError(
                f"receipt status {status!r} is not recognized")
        return cls(
            version=APOPSIS_CONTRACT,
            run_id=str(data.get("run_id") or ""),
            base_url=str(data.get("base_url") or ""),
            transport=str(data.get("transport") or ""),
            idempotency_key=str(data.get("idempotency_key") or ""),
            payload_sha256=str(data.get("payload_sha256") or ""),
            import_id=str(data.get("import_id") or ""),
            positions=positions,
            status=status,
            last_scores_sha256=str(data.get("last_scores_sha256") or ""),
            warnings=tuple(str(item) for item in data.get("warnings") or ()),
        )

    @classmethod
    def read(cls, run_dir: Path) -> Optional["ApopsisReceipt"]:
        path = Path(run_dir) / APOPSIS_RECEIPT_NAME
        if not path.is_file():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ApopsisContractError(f"receipt is unreadable: {exc}") from exc
        return cls.from_payload(data)

    def write(self, run_dir: Path) -> Path:
        path = Path(run_dir) / APOPSIS_RECEIPT_NAME
        _write_payload(path, self.to_payload())
        return path


@dataclass(frozen=True)
class RoundTripResult:
    receipt: ApopsisReceipt
    payload_path: Path
    scores_path: Optional[Path]
    scores_count: int
    unmatched_count: int
    warnings: Tuple[str, ...] = ()


@dataclass(frozen=True)
class ApopsisConfig:
    base_url: str
    transport: str = "http"
    token: Optional[str] = None
    username: str = ""
    password: str = ""
    email: str = ""
    timeout_s: float = 10.0
    max_retries: int = 2
    score_wait_s: float = 30.0
    category: str = "General"
    attack_aspect: str = "Insufficient"

    def validate(self) -> None:
        if not isinstance(self.base_url, str) or not self.base_url.strip():
            raise ApopsisConfigError("base URL is required")
        scheme = self.base_url.strip().split("://", 1)[0].lower()
        if scheme not in ("http", "https"):
            raise ApopsisConfigError(
                "base URL must start with http:// or https://")
        parsed = urlsplit(self.base_url.strip())
        if parsed.username or parsed.password:
            raise ApopsisConfigError(
                "base URL must not embed credentials")
        if self.transport not in _TRANSPORTS:
            raise ApopsisConfigError(
                f"transport must be one of {_TRANSPORTS}")
        if self.timeout_s <= 0:
            raise ApopsisConfigError("timeout_s must be positive")
        if self.max_retries < 0:
            raise ApopsisConfigError("max_retries must be non-negative")
        if self.score_wait_s < 0:
            raise ApopsisConfigError("score_wait_s must be non-negative")
        if self.transport == "servlet" and (
                not self.username or not self.password):
            raise ApopsisConfigError(
                "servlet transport requires username and password")

    @classmethod
    def from_env(cls, **overrides: Any) -> "ApopsisConfig":
        def text(name: str, default: str) -> str:
            return os.environ.get(name, default)

        def number(name: str, default: float, cast=float):
            raw = os.environ.get(name)
            if raw is None or raw == "":
                return default
            try:
                return cast(raw)
            except ValueError as exc:
                raise ApopsisConfigError(
                    f"{name} must be numeric") from exc

        values = {
            "base_url": text("APOPSIS_BASE_URL", ""),
            "transport": text("APOPSIS_TRANSPORT", "http"),
            "token": os.environ.get("APOPSIS_TOKEN") or None,
            "username": text("APOPSIS_USERNAME", ""),
            "password": text("APOPSIS_PASSWORD", ""),
            "email": text("APOPSIS_EMAIL", ""),
            "timeout_s": number("APOPSIS_TIMEOUT_S", 10.0),
            "max_retries": number("APOPSIS_MAX_RETRIES", 2, int),
            "score_wait_s": number("APOPSIS_SCORE_WAIT_S", 30.0),
            "category": text("APOPSIS_CATEGORY", "General"),
            "attack_aspect": text("APOPSIS_ATTACK_ASPECT", "Insufficient"),
        }
        values.update({key: value for key, value in overrides.items()
                       if value is not None})
        if not values["email"]:
            values["email"] = values["username"]
        return cls(**values)


def _retry_after(response: requests.Response) -> Optional[float]:
    value = response.headers.get("Retry-After")
    if value is None:
        return None
    try:
        return max(0.0, float(value))
    except (TypeError, ValueError):
        return None


def _validate_scores(data: Mapping[str, Any]) -> None:
    scores = data.get("scores")
    unmatched = data.get("unmatched", [])
    if not isinstance(scores, list):
        raise ApopsisContractError("scores response has no scores list")
    if not isinstance(unmatched, list):
        raise ApopsisContractError("scores response has no unmatched list")
    seen = set()
    for item in list(scores) + list(unmatched):
        if not isinstance(item, Mapping):
            raise ApopsisContractError("each score must be a JSON object")
        turn_index = item.get("turn_index")
        if isinstance(turn_index, bool) or not isinstance(turn_index, int):
            raise ApopsisContractError(
                "each score needs an integer turn_index")
        for key in ("acceptance", "quality"):
            value = item.get(key)
            if value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ApopsisScoreError(f"{key} is not numeric")
        if turn_index in seen:
            raise ApopsisContractError(
                f"duplicate score for turn_index {turn_index}")
        seen.add(turn_index)


class HttpApopsisClient:
    """The canonical JSON-over-HTTP client."""

    def __init__(self, config: ApopsisConfig) -> None:
        config.validate()
        self.config = config
        self.base_url = config.base_url.rstrip("/")
        self._session = requests.Session()

    def submit(self, payload: Mapping[str, Any], *,
               idempotency_key: str = "") -> ApopsisSubmission:
        body = canonical_json_bytes(payload)
        digest = hashlib.sha256(body).hexdigest()
        if idempotency_key and idempotency_key != digest:
            raise ApopsisContractError(
                "idempotency_key does not match the canonical payload")
        headers = {
            "Accept": "application/json",
            "Content-Type": "application/json",
            "Idempotency-Key": digest,
        }
        if self.config.token:
            headers["Authorization"] = f"Bearer {self.config.token}"
        response = self._request(
            "POST", "/imports", data=body, headers=headers)
        data = self._json(response, "submit")
        if data.get("contract") != APOPSIS_CONTRACT:
            raise ApopsisContractError(
                f"unexpected Apopsis contract {data.get('contract')!r}")
        import_id = data.get("import_id")
        if not isinstance(import_id, str) or not import_id:
            raise ApopsisContractError("submit response has no import_id")
        run_id = str(data.get("run_id") or payload.get("run_id") or "")
        if payload.get("run_id") is not None and run_id != str(payload["run_id"]):
            raise ApopsisContractError("submit response run_id does not match")
        raw_positions = data.get("positions")
        if not isinstance(raw_positions, Mapping):
            raise ApopsisContractError("submit response has no positions map")
        positions = {}
        for key, value in raw_positions.items():
            try:
                index = int(key)
            except (TypeError, ValueError) as exc:
                raise ApopsisContractError(
                    "position key is not an integer turn index") from exc
            if not isinstance(value, str) or not value.strip():
                raise ApopsisContractError("position URI is empty")
            positions[index] = value
        warnings = data.get("warnings") or ()
        return ApopsisSubmission(
            import_id=import_id, run_id=run_id, positions=positions,
            warnings=tuple(str(item) for item in warnings))

    def fetch_scores(self, submission: ApopsisSubmission) -> Mapping[str, Any]:
        headers = {"Accept": "application/json"}
        if self.config.token:
            headers["Authorization"] = f"Bearer {self.config.token}"
        path = f"/imports/{quote(submission.import_id, safe='')}/scores"
        warnings = []
        deadline = time.monotonic() + self.config.score_wait_s
        while True:
            response = self._request(
                "GET", path, params={"run_id": submission.run_id},
                headers=headers)
            if response.status_code == 202:
                pending = self._json(response, "scores")
                if time.monotonic() >= deadline:
                    warnings.append("scores were still pending when the wait expired")
                    return {
                        "run_id": submission.run_id,
                        "scores": [],
                        "unmatched": [],
                        "warnings": warnings,
                    }
                retry_after = pending.get("retry_after_s")
                if retry_after is None:
                    delay = 0.1
                else:
                    try:
                        delay = max(0.01, min(5.0, float(retry_after)))
                    except (TypeError, ValueError):
                        delay = 0.1
                time.sleep(min(delay, max(0.0, deadline - time.monotonic())))
                continue
            data = self._json(response, "scores")
            response_run = data.get("run_id")
            if (response_run is not None
                    and str(response_run) != submission.run_id):
                raise ApopsisContractError(
                    "scores response run_id does not match the submission")
            _validate_scores(data)
            result = dict(data)
            result["warnings"] = list(data.get("warnings") or ()) + warnings
            return result

    # ── transport ───────────────────────────────────────────────────────────

    def _request(self, method: str, path: str, *, data: Any = None,
                 params: Optional[Mapping[str, Any]] = None,
                 headers: Optional[Mapping[str, str]] = None) -> requests.Response:
        attempts = self.config.max_retries + 1
        last_error: Optional[Exception] = None
        for attempt in range(attempts):
            try:
                response = self._session.request(
                    method, self.base_url + path, data=data, params=params,
                    headers=headers, timeout=self.config.timeout_s,
                    allow_redirects=False)
            except requests.RequestException as exc:
                last_error = exc
                if attempt + 1 >= attempts:
                    raise ApopsisTransportError(
                        f"{method} {path} failed: {exc}") from exc
                self._sleep(attempt, None)
                continue
            status = response.status_code
            if status in (401, 403):
                raise ApopsisAuthError(
                    f"{method} {path} rejected the credentials")
            if status == 429 or status >= 500:
                if attempt + 1 >= attempts:
                    raise ApopsisTransportError(
                        f"{method} {path} returned {status}")
                self._sleep(attempt, _retry_after(response))
                continue
            if status >= 400:
                raise ApopsisContractError(
                    f"{method} {path} returned {status}")
            return response
        raise ApopsisTransportError(
            f"{method} {path} failed: {last_error}")

    def _sleep(self, attempt: int, retry_after: Optional[float]) -> None:
        if retry_after is not None:
            delay = max(0.01, min(5.0, retry_after))
        else:
            delay = min(5.0, 0.5 * (2 ** attempt))
        time.sleep(delay)

    def _json(self, response: requests.Response, action: str) -> Mapping[str, Any]:
        try:
            data = response.json()
        except ValueError as exc:
            raise ApopsisContractError(
                f"{action} response is not JSON") from exc
        if not isinstance(data, Mapping):
            raise ApopsisContractError(
                f"{action} response is not a JSON object")
        return data


# ── receipt orchestration ────────────────────────────────────────────────────

def submit_run(run_dir: Path, client: Any, *,
               user_id: str = "", force: bool = False) -> ApopsisReceipt:
    """Compile the payload if needed, submit it, and persist the receipt."""
    run_dir = Path(run_dir).resolve()
    payload_path = run_dir / APOPSIS_PAYLOAD_NAME
    if not payload_path.is_file():
        compile_apopsis_bundle(run_dir, user_id=user_id)
    payload_bytes = payload_path.read_bytes()
    try:
        payload = json.loads(payload_bytes.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise ApopsisContractError(
            "apopsis_payload.json is not JSON") from exc
    if not isinstance(payload, Mapping):
        raise ApopsisContractError(
            "apopsis_payload.json is not a JSON object")
    payload_sha = hashlib.sha256(payload_bytes).hexdigest()
    idempotency_key = hashlib.sha256(canonical_json_bytes(payload)).hexdigest()

    existing = ApopsisReceipt.read(run_dir)
    if existing is not None and not force:
        if existing.status == "partial":
            raise ApopsisPartialSubmissionError(
                "the receipt records a partial submission; "
                "use force to resubmit",
                submission=ApopsisSubmission(
                    existing.import_id, existing.run_id,
                    existing.positions, existing.warnings))
        if (existing.base_url == client.base_url
                and existing.transport == client.config.transport
                and existing.payload_sha256 == payload_sha):
            return existing

    try:
        submission = client.submit(
            payload, idempotency_key=idempotency_key)
    except ApopsisPartialSubmissionError as exc:
        receipt = ApopsisReceipt(
            version=APOPSIS_CONTRACT,
            run_id=exc.submission.run_id or str(payload.get("run_id") or ""),
            base_url=client.base_url,
            transport=client.config.transport,
            idempotency_key=idempotency_key,
            payload_sha256=payload_sha,
            import_id=exc.submission.import_id,
            positions=exc.submission.positions,
            status="partial",
            warnings=tuple(exc.submission.warnings) + (str(exc),),
        )
        receipt.write(run_dir)
        raise

    receipt = ApopsisReceipt(
        version=APOPSIS_CONTRACT,
        run_id=submission.run_id or str(payload.get("run_id") or ""),
        base_url=client.base_url,
        transport=client.config.transport,
        idempotency_key=idempotency_key,
        payload_sha256=payload_sha,
        import_id=submission.import_id,
        positions=submission.positions,
        status="submitted",
        warnings=tuple(submission.warnings),
    )
    receipt.write(run_dir)
    return receipt


def fetch_and_attach_scores(run_dir: Path, client: Any, *,
                            user_id: str = "") -> Optional[Path]:
    """Fetch scores for the receipt's import and join them onto the run."""
    run_dir = Path(run_dir).resolve()
    receipt = ApopsisReceipt.read(run_dir)
    if receipt is None:
        raise ApopsisContractError(
            "no apopsis_receipt.json; submit the run first")
    if receipt.base_url != client.base_url:
        raise ApopsisContractError(
            "receipt belongs to a different Apopsis base URL")
    submission = ApopsisSubmission(
        receipt.import_id, receipt.run_id, receipt.positions, receipt.warnings)
    data = client.fetch_scores(submission)
    client_warnings = tuple(
        str(item) for item in data.get("warnings") or ())
    combined = (
        list(data.get("scores") or ())
        + list(data.get("unmatched") or ())
    )
    merged_warnings = tuple(sorted(set(receipt.warnings) | set(client_warnings)))
    if not combined:
        existing_scores = run_dir / SCORES_NAME
        if existing_scores.is_file():
            retained = (
                "score refresh returned no scores; existing scores retained")
            updated = replace(
                receipt,
                warnings=tuple(sorted(
                    set(merged_warnings) | {retained})),
            )
            updated.write(run_dir)
            return existing_scores
        updated = replace(receipt, warnings=merged_warnings)
        updated.write(run_dir)
        return None

    scores_path = attach_apopsis_scores(run_dir, {"scores": combined})
    score_sha = hashlib.sha256(scores_path.read_bytes()).hexdigest()
    status = "partial" if receipt.status == "partial" else "scored"
    updated = replace(
        receipt,
        status=status,
        last_scores_sha256=score_sha,
        warnings=merged_warnings,
    )
    updated.write(run_dir)
    return scores_path


def roundtrip_run(run_dir: Path, client: Any, *,
                  user_id: str = "", force: bool = False) -> RoundTripResult:
    """Submit the run and attach whatever scores the service has now."""
    run_dir = Path(run_dir).resolve()
    receipt = submit_run(run_dir, client, user_id=user_id, force=force)
    scores_path = fetch_and_attach_scores(run_dir, client, user_id=user_id)
    receipt = ApopsisReceipt.read(run_dir) or receipt
    scores_count = unmatched_count = 0
    if scores_path is not None and scores_path.is_file():
        data = json.loads(scores_path.read_text(encoding="utf-8"))
        scores_count = len(data.get("scores") or ())
        unmatched_count = len(data.get("unmatched") or ())
    return RoundTripResult(
        receipt=receipt,
        payload_path=run_dir / APOPSIS_PAYLOAD_NAME,
        scores_path=scores_path,
        scores_count=scores_count,
        unmatched_count=unmatched_count,
        warnings=tuple(receipt.warnings),
    )


def client_from_config(config: ApopsisConfig) -> Any:
    """Build the transport selected by the config; servlet imports lazily."""
    config.validate()
    if config.transport == "servlet":
        from .servlet import ServletApopsisClient
        return ServletApopsisClient(config)
    return HttpApopsisClient(config)
