"""Local s-mDiCE scoring and the canonical in-process Apopsis loopback.

``LocalApopsisEngine`` implements the symmetric multi-dimensional Comment
Evaluation (Patkos, Flouris & Bikakis, ECAI 2016) with the APOPSIS aspect
instantiation supplied for this project:

* aspects ``incorrect``, ``irrelevant``, ``insufficient``;
* ``BaseScore=0.5``, ``VoteAcceptance=0.35``, ``WilsonBound=1.96``,
  ``GDiffDegree=3.0``, ``AsR=1.0``;
* ACC aspect weights ``0.4/0.4/0.2`` and QUA ``0.2/0.4/0.4``.

``LocalApopsisServer`` serves the canonical ``POST /imports`` and
``GET /imports/{import_id}/scores`` contract on loopback and scores every
submission with the engine. The live deliberation hook starts it in-process
when no remote ``APOPSIS_BASE_URL`` is configured, so the local fallback uses
the exact same client/transport path as a remote host.

Mapping from the studio payload: an observer ``accept`` vote and a
``supports`` argument count in every aspect; a ``reject`` vote and an
``objectsTo``/``respondsTo`` argument count only in their tagged aspect
(``insufficient`` when untagged). A contentful node with no reactions keeps
the modelled base score; blank vote arguments are included only when the
aspect actually has votes.
"""

from __future__ import annotations

import hashlib
import json
import math
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple
from urllib.parse import quote, urlsplit

from .client import APOPSIS_CONTRACT, ApopsisSubmission

ASPECTS: Tuple[str, str, str] = ("incorrect", "irrelevant", "insufficient")
BASE_SCORE = 0.5
VOTE_ACCEPTANCE = 0.35
WILSON_BOUND = 1.96
GDIFF_DEGREE = 3.0
ASR = 1.0
ACC_WEIGHTS = (0.4, 0.4, 0.2)
QUA_WEIGHTS = (0.2, 0.4, 0.4)


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _aspect(value: Any) -> Optional[str]:
    return value if value in ASPECTS else None


def wilson_lower(pos: int, neg: int, z: float = WILSON_BOUND) -> float:
    """Wilson score lower bound on ``pos/(pos+neg)``; 0.5 with no votes."""
    total = int(pos) + int(neg)
    if total <= 0:
        return 0.5
    p = float(pos) / total
    denominator = 1.0 + z * z / total
    centre = p + z * z / (2 * total)
    margin = z * math.sqrt(
        (p * (1.0 - p) + z * z / (4 * total)) / total)
    return _clamp01((centre - margin) / denominator)


def g_vot(pos: int, neg: int, *, base: float = BASE_SCORE,
          alpha: float = VOTE_ACCEPTANCE,
          z: float = WILSON_BOUND) -> float:
    """The vote strength: Wilson lower bound blended with the base score."""
    return ((1.0 - alpha) * base
            + alpha * wilson_lower(pos, neg, z))


def g_set(values: Iterable[float]) -> float:
    """Probabilistic sum; the empty set is 0."""
    complement = 1.0
    for value in values:
        complement *= 1.0 - _clamp01(value)
    return _clamp01(1.0 - complement)


def g_2(base: float, votes: float,
        alpha: float = VOTE_ACCEPTANCE) -> float:
    """Blend a contentful argument's base with its vote strength."""
    return _clamp01((1.0 - alpha) * base + alpha * votes)


def g_dlg(x0: float, xs: float, xa: float,
          degree: float = GDIFF_DEGREE) -> float:
    """Dialogue strength: support reinforces, opposition is dampened."""
    support = x0 + (1.0 - x0) * _clamp01(xs)
    attack = _clamp01(xa) ** degree
    return _clamp01(support * (1.0 - attack))


def g_cng(xv: float, xs: float, xa: float,
          degree: float = GDIFF_DEGREE, asr: float = ASR) -> float:
    """Congruence strength: attacks and explanatory supports penalize."""
    attack = _clamp01(xa) ** degree
    explanatory = asr * (1.0 - xv) * _clamp01(xs)
    return _clamp01(xv * (1.0 - attack) - explanatory)


class _VoteCounts:
    """Per-aspect accept/reject counts for one node."""

    def __init__(self) -> None:
        self.accept = {aspect: 0 for aspect in ASPECTS}
        self.reject = {aspect: 0 for aspect in ASPECTS}
        self.agents = {"accept": [], "reject": [], "abstain": []}

    def add(self, vote: Mapping[str, Any]) -> None:
        choice = str(vote.get("vote") or "")
        agent = str(vote.get("agent_id") or "")
        if choice == "accept":
            self.agents["accept"].append(agent)
            for aspect in ASPECTS:
                self.accept[aspect] += 1
        elif choice == "reject":
            self.agents["reject"].append(agent)
            tagged = _aspect(vote.get("aspect")) or "insufficient"
            self.reject[tagged] += 1
        elif choice == "abstain":
            self.agents["abstain"].append(agent)

    def total(self, aspect: str) -> int:
        return self.accept[aspect] + self.reject[aspect]


class LocalApopsisEngine:
    """Deterministic s-mDiCE scorer over one compiled Apopsis payload."""

    def __init__(
        self,
        *,
        base_score: float = BASE_SCORE,
        vote_acceptance: float = VOTE_ACCEPTANCE,
        wilson_bound: float = WILSON_BOUND,
        gdiff_degree: float = GDIFF_DEGREE,
        asr: float = ASR,
        acc_weights: Sequence[float] = ACC_WEIGHTS,
        qua_weights: Sequence[float] = QUA_WEIGHTS,
    ) -> None:
        self.base_score = float(base_score)
        self.vote_acceptance = float(vote_acceptance)
        self.wilson_bound = float(wilson_bound)
        self.gdiff_degree = float(gdiff_degree)
        self.asr = float(asr)
        self.acc_weights = tuple(float(value) for value in acc_weights)
        self.qua_weights = tuple(float(value) for value in qua_weights)

    # ── parameterized operators ────────────────────────────────────────────

    def _g_vot(self, pos: int, neg: int) -> float:
        return g_vot(
            pos, neg, base=self.base_score, alpha=self.vote_acceptance,
            z=self.wilson_bound)

    def _g_2(self, value: float, votes: float) -> float:
        return g_2(value, votes, alpha=self.vote_acceptance)

    def _g_dlg(self, x0: float, xs: float, xa: float) -> float:
        return g_dlg(x0, xs, xa, degree=self.gdiff_degree)

    def _g_cng(self, xv: float, xs: float, xa: float) -> float:
        return g_cng(xv, xs, xa, degree=self.gdiff_degree, asr=self.asr)

    # ── payload graph ──────────────────────────────────────────────────────

    def score(self, payload: Mapping[str, Any]) -> Dict[str, Any]:
        positions = [
            item for item in payload.get("positions") or ()
            if isinstance(item, Mapping) and isinstance(
                item.get("turn_index"), int)]
        arguments = [
            item for item in payload.get("arguments") or ()
            if isinstance(item, Mapping) and isinstance(item.get("key"), str)]
        votes = [
            item for item in payload.get("votes") or ()
            if isinstance(item, Mapping)]
        warnings: List[str] = []

        nodes: Dict[str, Dict[str, Any]] = {}
        by_turn: Dict[int, Dict[str, Any]] = {}
        for item in positions:
            node = {"kind": "position", "data": item,
                    "turn_index": int(item["turn_index"])}
            nodes[str(item.get("key") or "")] = node
            by_turn[int(item["turn_index"])] = node
        for item in arguments:
            nodes[str(item["key"])] = {
                "kind": "argument", "data": item,
                "turn_index": int(item.get("turn_index") or 0)}

        # Incoming edges per target node: (source node key, mapping, aspect).
        incoming: Dict[str, List[Tuple[str, str, Optional[str]]]] = {
            key: [] for key in nodes}
        for item in arguments:
            if str(item.get("annotation") or "") == "reframe":
                continue
            target = str(item.get("to") or "")
            source = str(item.get("key"))
            if target not in nodes or source not in nodes:
                continue  # the Issue/topic or a missing target has no score
            mapping = str(item.get("mapping") or "respondsTo")
            if mapping not in ("supports", "objectsTo", "respondsTo"):
                mapping = "respondsTo"
            aspect = _aspect(item.get("aspect"))
            incoming[target].append((source, mapping, aspect))

        vote_counts: Dict[str, _VoteCounts] = {
            key: _VoteCounts() for key in nodes}
        for item in votes:
            turn = item.get("turn_index")
            if not isinstance(turn, int) or isinstance(turn, bool):
                continue
            target_nodes: List[str] = []
            position = by_turn.get(turn)
            if position is not None:
                target_nodes.append(str(position["data"]["key"]))
            for key in item.get("argument_keys") or ():
                if isinstance(key, str) and key in nodes:
                    target_nodes.append(key)
            if not target_nodes:
                warnings.append(
                    f"vote on turn {turn} has no scoreable target")
            for key in dict.fromkeys(target_nodes):
                vote_counts[key].add(item)

        memo_dlg: Dict[Tuple[str, str], float] = {}
        memo_cng: Dict[Tuple[str, str], float] = {}
        visiting: set[Tuple[str, str]] = set()

        def dlg(key: str, aspect: str) -> float:
            cache_key = (key, aspect)
            if cache_key in memo_dlg:
                return memo_dlg[cache_key]
            if cache_key in visiting:
                warnings.append(
                    f"cycle in {key} ({aspect}); using the base score")
                return self.base_score
            visiting.add(cache_key)
            node = nodes[key]
            counts = vote_counts[key]
            supporters: List[float] = []
            attackers: List[float] = []
            if counts.total(aspect) > 0:
                supporters.append(
                    self._g_vot(counts.accept[aspect], counts.reject[aspect]))
                attackers.append(
                    self._g_vot(counts.reject[aspect], counts.accept[aspect]))
            for source, mapping, tagged in incoming[key]:
                if mapping == "supports":
                    supporters.append(dlg(source, aspect))
                elif (tagged or "insufficient") == aspect:
                    attackers.append(dlg(source, aspect))
            value = self._g_dlg(
                self.base_score, g_set(supporters), g_set(attackers))
            visiting.remove(cache_key)
            memo_dlg[cache_key] = value
            return value

        def cng(key: str, aspect: str) -> float:
            cache_key = (key, aspect)
            if cache_key in memo_cng:
                return memo_cng[cache_key]
            if cache_key in visiting:
                warnings.append(
                    f"cycle in {key} ({aspect}); using the base score")
                return self.base_score
            visiting.add(cache_key)
            counts = vote_counts[key]
            xv = self._g_2(
                self.base_score,
                self._g_vot(counts.accept[aspect], counts.reject[aspect]))
            supporters: List[float] = []
            attackers: List[float] = []
            for source, mapping, tagged in incoming[key]:
                if mapping == "supports":
                    supporters.append(dlg(source, aspect))
                elif (tagged or "insufficient") == aspect:
                    attackers.append(dlg(source, aspect))
            value = self._g_cng(xv, g_set(supporters), g_set(attackers))
            visiting.remove(cache_key)
            memo_cng[cache_key] = value
            return value

        def scores_for(key: str) -> Tuple[float, float, Dict[str, Any]]:
            aspects: Dict[str, Dict[str, float]] = {}
            for aspect in ASPECTS:
                aspects[aspect] = {
                    "dlg": dlg(key, aspect),
                    "cng": cng(key, aspect),
                }
            acceptance = sum(
                weight * aspects[aspect]["dlg"]
                for weight, aspect in zip(self.acc_weights, ASPECTS))
            quality = sum(
                weight * aspects[aspect]["cng"]
                for weight, aspect in zip(self.qua_weights, ASPECTS))
            return acceptance, quality, aspects

        positions_out: List[Dict[str, Any]] = []
        scores: List[Dict[str, Any]] = []
        for item in sorted(positions, key=lambda row: row["turn_index"]):
            key = str(item["key"])
            counts = vote_counts[key]
            acceptance, quality, aspects = scores_for(key)
            positions_out.append({
                **dict(item),
                "acceptance": acceptance,
                "quality": quality,
                "aspects": aspects,
                "votes": {
                    "accept": len(counts.agents["accept"]),
                    "reject": len(counts.agents["reject"]),
                    "abstain": len(counts.agents["abstain"]),
                },
                "aspect_votes": {
                    aspect: {
                        "accept": counts.accept[aspect],
                        "reject": counts.reject[aspect],
                    }
                    for aspect in ASPECTS
                },
                "stance_clusters": {
                    choice: list(agents)
                    for choice, agents in counts.agents.items()
                },
            })
            scores.append({
                "turn_index": int(item["turn_index"]),
                "acceptance": acceptance,
                "quality": quality,
            })

        arguments_out: List[Dict[str, Any]] = []
        for item in sorted(arguments, key=lambda row: str(row["key"])):
            key = str(item["key"])
            counts = vote_counts[key]
            acceptance, quality, aspects = scores_for(key)
            arguments_out.append({
                **dict(item),
                "acceptance": acceptance,
                "quality": quality,
                "aspects": aspects,
                "aspect": (_aspect(item.get("aspect"))
                           or ("insufficient"
                               if str(item.get("mapping")) in (
                                   "objectsTo", "respondsTo") else None)),
                "votes": {
                    "accept": len(counts.agents["accept"]),
                    "reject": len(counts.agents["reject"]),
                    "abstain": len(counts.agents["abstain"]),
                },
            })

        aspect_breakdown: Dict[str, Dict[str, Any]] = {}
        for index, aspect in enumerate(ASPECTS):
            rejects = sum(
                counts.reject[aspect] for counts in vote_counts.values())
            accepts = sum(
                counts.accept[aspect] for counts in vote_counts.values())
            attacks = sum(
                1 for item in arguments
                if str(item.get("annotation") or "") != "reframe"
                and (_aspect(item.get("aspect")) or "insufficient") == aspect
                and str(item.get("mapping")) in ("objectsTo", "respondsTo"))
            supports = sum(
                1 for item in arguments
                if str(item.get("annotation") or "") != "reframe"
                and str(item.get("mapping")) == "supports")
            aspect_breakdown[aspect] = {
                "accept": accepts,
                "reject": rejects,
                "supports": supports,
                "attacks": attacks,
                "weight_acc": self.acc_weights[index],
                "weight_qua": self.qua_weights[index],
            }

        stance_clusters: Dict[str, Dict[str, List[str]]] = {}
        for item in positions:
            turn = int(item["turn_index"])
            counts = vote_counts[str(item["key"])]
            stance_clusters[str(turn)] = {
                choice: list(agents)
                for choice, agents in counts.agents.items()
            }

        return {
            "source": "local",
            "run_id": str(payload.get("run_id") or ""),
            "scores": scores,
            "positions": positions_out,
            "arguments": arguments_out,
            "votes": [dict(item) for item in votes],
            "aspect_breakdown": aspect_breakdown,
            "stance_clusters": stance_clusters,
            "warnings": warnings,
        }


class _LocalHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: "_LocalHTTPServer"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        pass

    def _send(self, status: int, body: Any) -> None:
        data = json.dumps(body).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _read(self) -> Optional[Any]:
        try:
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length) if length else b""
            return json.loads(raw.decode("utf-8")) if raw else None
        except (ValueError, UnicodeDecodeError):
            return None

    def do_POST(self) -> None:  # noqa: N802 — BaseHTTPRequestHandler API
        if self.path != "/imports":
            self._send(404, {"error": {"message": "unknown path"}})
            return
        payload = self._read()
        if not isinstance(payload, dict):
            self._send(400, {"error": {"message": "invalid JSON"}})
            return
        digest = hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":"),
                       ensure_ascii=False).encode("utf-8")).hexdigest()
        supplied = self.headers.get("Idempotency-Key")
        if supplied is not None and supplied != digest:
            self._send(400, {"error": {"message": "idempotency key"}})
            return
        state = self.server.state
        with state["lock"]:
            existing = state["imports"].get(digest)
            if existing is not None:
                self._send(200, existing["response"])
                return
            run_id = str(payload.get("run_id") or "")
            positions = {
                str(item["turn_index"]): str(item.get("uri") or "")
                for item in payload.get("positions") or ()
                if isinstance(item, dict)
                and isinstance(item.get("turn_index"), int)
            }
            import_id = f"local-{len(state['imports']) + 1}"
            response = {
                "contract": APOPSIS_CONTRACT,
                "import_id": import_id,
                "run_id": run_id,
                "positions": positions,
                "warnings": [],
            }
            state["imports"][digest] = {
                "payload": payload,
                "import_id": import_id,
                "response": response,
            }
        self._send(200, response)

    def do_GET(self) -> None:  # noqa: N802 — BaseHTTPRequestHandler API
        path = urlsplit(self.path).path
        prefix = "/imports/"
        if not path.startswith(prefix) or not path.endswith("/scores"):
            self._send(404, {"error": {"message": "unknown path"}})
            return
        import_id = path[len(prefix):-len("/scores")].strip("/")
        state = self.server.state
        with state["lock"]:
            record = next(
                (item for item in state["imports"].values()
                 if item["import_id"] == import_id), None)
        if record is None:
            self._send(404, {"error": {"message": "unknown import"}})
            return
        scored = self.server.engine.score(record["payload"])
        self._send(200, {
            "run_id": scored["run_id"],
            "scores": scored["scores"],
            "unmatched": [],
            "warnings": scored["warnings"],
        })


class _LocalHTTPServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, engine: LocalApopsisEngine):
        super().__init__(address, _LocalHandler)
        self.engine = engine
        self.state = {"imports": {}, "lock": threading.Lock()}


class LocalApopsisServer:
    """The canonical Apopsis HTTP contract on loopback, scored locally."""

    def __init__(self, engine: LocalApopsisEngine, *,
                 host: str = "127.0.0.1", port: int = 0) -> None:
        self.engine = engine
        self.host = host
        self.port = port
        self._server: Optional[_LocalHTTPServer] = None
        self._thread: Optional[threading.Thread] = None

    def start(self) -> str:
        if self._server is not None:
            return self.base_url
        self._server = _LocalHTTPServer((self.host, self.port), self.engine)
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            name="apopsis-local", daemon=True)
        self._thread.start()
        return self.base_url

    @property
    def base_url(self) -> str:
        if self._server is None:
            return ""
        host, port = self._server.server_address[:2]
        return f"http://{host}:{port}"

    def close(self) -> None:
        server, thread = self._server, self._thread
        self._server = None
        self._thread = None
        if server is not None:
            server.shutdown()
            server.server_close()
        if thread is not None:
            thread.join(timeout=5)
