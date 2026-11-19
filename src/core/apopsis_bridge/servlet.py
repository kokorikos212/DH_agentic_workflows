"""Servlet-shaped Apopsis adapter for the observed demo routes.

The public Apopsis demo is a JSP/servlet application with no bulk import:
an Issue is created, then positions, comments and votes. This adapter turns
the canonical payload into that sequence and normalizes the demo's score
arrays back to the canonical score shape. It is deliberately the only place
the observed route/array details live; a real deployment that differs is a
one-place adjustment, and the tests use our loopback emulator, never the
demo.
"""

from __future__ import annotations

import json
import time
from typing import Any, Dict, List, Mapping, Optional, Tuple
from urllib.parse import quote

import requests

from .client import (
    ApopsisAuthError,
    ApopsisClientError,
    ApopsisConfig,
    ApopsisContractError,
    ApopsisPartialSubmissionError,
    ApopsisSubmission,
    ApopsisTransportError,
)

LOGIN_ROUTE = "gr.forth.ics.portal.logging/LoginServlet"
DEBATE_ROUTE = "gr.forth.ics.portal.servletFiles/DebateServlet"
POSITION_ROUTE = "gr.forth.ics.portal.servletFiles/PositionServlet"
SUPPORT_ROUTE = "gr.forth.ics.portal.servletFiles/SupportCommentServlet"
ATTACK_ROUTE = "gr.forth.ics.portal.servletFiles/AttackCommentServlet"
VOTE_UP_ROUTE = "gr.forth.ics.portal.servletFiles/VoteUpServlet"
VOTE_DOWN_ROUTE = "gr.forth.ics.portal.servletFiles/VoteDownServlet"
SCORES_ROUTE = (
    "gr.forth.ics.portal.servletFiles/onLoadUpdateScoresServlet")

ISSUE_URI_INDEX = 1
POSITION_URI_INDEX = 6


def _millis() -> int:
    return int(time.time() * 1000) % 1000


def _number(value: Any) -> Optional[float]:
    if isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


class ServletApopsisClient:
    """Drive the demo's Issue/position/comment/vote/scores servlets."""

    def __init__(self, config: ApopsisConfig) -> None:
        config.validate()
        self.config = config
        self.base_url = config.base_url.rstrip("/") + "/"
        self._session = requests.Session()
        self._logged_in = False

    # ── submission ──────────────────────────────────────────────────────────

    def submit(self, payload: Mapping[str, Any], *,
               idempotency_key: str = "") -> ApopsisSubmission:
        if not isinstance(payload, Mapping):
            raise ApopsisContractError("payload is not a JSON object")
        run_id = str(payload.get("run_id") or "")
        issue = payload.get("issue") or {}
        issue_label = str(issue.get("label") or "") if isinstance(
            issue, Mapping) else ""
        topics = [
            str(topic.get("label") or "")
            for topic in payload.get("topics") or ()
            if isinstance(topic, Mapping) and topic.get("label")
        ]
        positions_payload = [
            item for item in payload.get("positions") or ()
            if isinstance(item, Mapping) and "turn_index" in item
        ]
        positions_payload.sort(key=lambda item: int(item["turn_index"]))

        self._ensure_login()
        warnings: List[str] = []
        issue_uri = ""
        positions: Dict[int, str] = {}

        try:
            debate = self._post(DEBATE_ROUTE, {
                "category": self.config.category,
                "topics": [quote(topic, safe="") for topic in topics],
                "issue": quote(issue_label, safe=""),
                "millis": _millis(),
                "username": quote(self.config.username, safe=""),
            }, json_content=True)
            issue_uri = self._array_item(debate, ISSUE_URI_INDEX, "issue URI")
            for item in positions_payload:
                index = int(item["turn_index"])
                data = self._post(POSITION_ROUTE, {
                    "positionpost": quote(
                        str(item.get("claim") or ""), safe=""),
                    "issueValue": quote(issue_label, safe=""),
                    "email": self.config.email or self.config.username,
                    "array": (
                        [quote(str(item.get("target_concept") or ""), safe="")]
                        if item.get("target_concept") else []),
                    "issue": quote(issue_label, safe=""),
                    "millis": _millis(),
                    "username": quote(self.config.username, safe=""),
                }, json_content=True)
                positions[index] = self._array_item(
                    data, POSITION_URI_INDEX, "position URI")
        except ApopsisClientError as exc:
            raise ApopsisPartialSubmissionError(
                str(exc),
                submission=ApopsisSubmission(
                    import_id=issue_uri, run_id=run_id,
                    positions=dict(positions), warnings=tuple(warnings)),
            ) from exc

        try:
            self._create_arguments(
                payload, issue_uri, positions, warnings)
            self._create_votes(payload, positions, warnings)
        except ApopsisClientError as exc:
            raise ApopsisPartialSubmissionError(
                str(exc),
                submission=ApopsisSubmission(
                    import_id=issue_uri, run_id=run_id,
                    positions=dict(positions), warnings=tuple(warnings)),
            ) from exc

        return ApopsisSubmission(
            import_id=issue_uri, run_id=run_id,
            positions=positions, warnings=tuple(warnings))

    def _create_arguments(
        self, payload: Mapping[str, Any], issue_uri: str,
        positions: Mapping[int, str], warnings: List[str],
    ) -> None:
        aspect_warned = False
        for argument in payload.get("arguments") or ():
            if not isinstance(argument, Mapping):
                continue
            mapping = str(argument.get("mapping") or "")
            annotation = argument.get("annotation")
            source = self._position_uri(
                argument.get("from_position"), positions)
            if mapping not in ("supports", "objectsTo") or annotation:
                warnings.append(
                    "skipped "
                    f"{argument.get('source_relation') or mapping or 'argument'}"
                    f" (annotation={annotation or 'none'}): "
                    "no servlet equivalent")
                continue
            target = self._target_uri(
                argument.get("to"), issue_uri, positions)
            if source is None or target is None:
                warnings.append(
                    f"skipped {argument.get('source_relation') or mapping}: "
                    "unresolved target")
                continue
            marker = (
                f"[Talos] {argument.get('source_relation') or ''}"
                f" -> {argument.get('target') or ''}")
            if mapping == "objectsTo":
                aspect = str(
                    argument.get("aspect") or self.config.attack_aspect)
                self._post(ATTACK_ROUTE, {
                    "positionURI": source,
                    "attackID": target,
                    "attackValue": quote(marker, safe=""),
                    "aspect": aspect,
                    "millis": _millis(),
                }, json_content=False)
                if not aspect_warned:
                    warnings.append(
                        "Talos relations are mapped to the "
                        f"{aspect} attack aspect")
                    aspect_warned = True
            else:
                self._post(SUPPORT_ROUTE, {
                    "positionURI": source,
                    "supportID": target,
                    "supportpost": quote(marker, safe=""),
                    "millis": _millis(),
                    "suppMap": quote(
                        str(argument.get("target") or ""), safe=""),
                    "username": quote(self.config.username, safe=""),
                }, json_content=False)

    def _create_votes(
        self, payload: Mapping[str, Any],
        positions: Mapping[int, str], warnings: List[str],
    ) -> None:
        for vote in payload.get("votes") or ():
            if not isinstance(vote, Mapping):
                continue
            choice = str(vote.get("vote") or "")
            try:
                turn = int(vote.get("turn_index"))
            except (TypeError, ValueError):
                warnings.append("skipped a vote with no turn index")
                continue
            uri = positions.get(turn)
            if choice not in ("accept", "reject"):
                warnings.append(
                    f"skipped {choice or 'unknown'} vote on turn {turn}: "
                    "no servlet vote")
                continue
            if uri is None:
                warnings.append(
                    f"skipped {choice} vote on turn {turn}: "
                    "no mapped position")
                continue
            route = VOTE_UP_ROUTE if choice == "accept" else VOTE_DOWN_ROUTE
            username = str(vote.get("username") or self.config.username)
            self._post(route, {
                "voteUp": 1,
                "commurl": uri,
                "currentURL": uri,
                "millis": _millis(),
                "username": quote(username, safe=""),
            }, json_content=False)

    # ── scores ──────────────────────────────────────────────────────────────

    def fetch_scores(self, submission: ApopsisSubmission) -> Mapping[str, Any]:
        self._ensure_login()
        scores: List[Dict[str, Any]] = []
        warnings: List[str] = []
        for turn, uri in sorted(submission.positions.items()):
            data = self._post(
                SCORES_ROUTE, {"uri": uri, "thisComm": uri},
                json_content=False)
            if not isinstance(data, list):
                raise ApopsisContractError(
                    "score response is not an array")
            found = self._score_for(data, uri)
            if found is None:
                warnings.append(
                    f"no score returned for turn {turn}")
                continue
            if isinstance(found, Mapping):
                item: Dict[str, Any] = {"turn_index": turn}
                for key in ("acceptance", "quality"):
                    if key not in found:
                        continue
                    value = _number(found[key])
                    if value is None:
                        warnings.append(
                            f"skipped non-numeric {key} on turn {turn}")
                    else:
                        item[key] = value
                if len(item) == 1:
                    continue
                scores.append(item)
                continue
            value = _number(found)
            if value is None:
                warnings.append(
                    f"skipped non-numeric score on turn {turn}")
                continue
            scores.append({"turn_index": turn, "acceptance": value})
        return {
            "run_id": submission.run_id,
            "scores": scores,
            "unmatched": [],
            "warnings": warnings,
        }

    @staticmethod
    def _score_for(data: List[Any], uri: str) -> Any:
        for item in data:
            if isinstance(item, Mapping):
                item_uri = str(item.get("uri") or uri)
                if item_uri == uri:
                    return item
                continue
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                if str(item[0]) == uri:
                    return item[1]
        return None

    # ── transport and helpers ───────────────────────────────────────────────

    def _ensure_login(self) -> None:
        if not self._logged_in:
            self.login()

    def login(self) -> None:
        body = {
            "username": quote(self.config.username, safe=""),
            "password": quote(self.config.password, safe=""),
        }
        response = self._send(
            LOGIN_ROUTE, body, json_content=False)
        if response.status_code in (401, 403):
            raise ApopsisAuthError("Apopsis login was rejected")
        if response.status_code >= 400:
            raise ApopsisAuthError(
                f"Apopsis login returned {response.status_code}")
        try:
            data = response.json()
        except ValueError as exc:
            raise ApopsisContractError(
                "login response is not JSON") from exc
        if not data:
            raise ApopsisAuthError("Apopsis login was rejected")
        self._logged_in = True

    def _post(self, route: str, body: Mapping[str, Any], *,
              json_content: bool) -> Any:
        response = self._send(route, body, json_content=json_content)
        if response.status_code in (401, 403):
            raise ApopsisAuthError(
                f"Apopsis {route} rejected the session")
        if response.status_code >= 500:
            raise ApopsisTransportError(
                f"Apopsis {route} returned {response.status_code}")
        if response.status_code >= 400:
            raise ApopsisContractError(
                f"Apopsis {route} returned {response.status_code}")
        try:
            return response.json()
        except ValueError as exc:
            raise ApopsisContractError(
                f"Apopsis {route} response is not JSON") from exc

    def _send(self, route: str, body: Mapping[str, Any], *,
              json_content: bool) -> requests.Response:
        headers = {
            "Accept": "application/json",
            "Content-Type": (
                "application/json" if json_content else "text/plain"),
        }
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        try:
            return self._session.post(
                self.base_url + route, data=data, headers=headers,
                timeout=self.config.timeout_s, allow_redirects=False)
        except requests.RequestException as exc:
            raise ApopsisTransportError(
                f"Apopsis {route} failed: {exc}") from exc

    @staticmethod
    def _array_item(data: Any, index: int, what: str) -> str:
        if (not isinstance(data, list) or len(data) <= index
                or not isinstance(data[index], str)
                or not data[index].strip()):
            raise ApopsisContractError(
                f"servlet response has no {what}")
        return data[index]

    @staticmethod
    def _position_uri(
        key: Any, positions: Mapping[int, str],
    ) -> Optional[str]:
        text = str(key or "")
        if not text.startswith("position:"):
            return None
        try:
            index = int(text.rsplit(":", 1)[1])
        except (IndexError, ValueError):
            return None
        return positions.get(index)

    @staticmethod
    def _target_uri(
        key: Any, issue_uri: str, positions: Mapping[int, str],
    ) -> Optional[str]:
        text = str(key or "")
        if text.startswith("issue:"):
            return issue_uri
        return ServletApopsisClient._position_uri(text, positions)
