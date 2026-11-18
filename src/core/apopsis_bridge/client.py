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
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Tuple
from urllib.parse import quote

import requests

APOPSIS_CONTRACT = "apopsis-client-v0"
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
            raise ApopsisConfigError("base_url is required")
        scheme = self.base_url.strip().split("://", 1)[0].lower()
        if scheme not in ("http", "https"):
            raise ApopsisConfigError("base_url must start with http:// or https://")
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
