"""Live per-turn Apopsis scoring for a running deliberation.

One ``LiveApopsisSession`` owns the Apopsis side of a single run: it compiles
the canonical payload from the run folder after every committed turn, submits
it through the same canonical client a remote deployment uses, and returns the
snapshot the studio renders. With no base URL it starts the local s-mDiCE
engine on loopback, so the live view works offline without a second code path.

Failures belong in the stream, not in the deliberation: every error is caught
and reported as an ``apopsis`` event with ``status`` ``failed`` or ``partial``
and a warning. The engine never sees an exception from here.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Union

from .client import (
    APOPSIS_RECEIPT_NAME,
    SCORES_NAME,
    ApopsisConfig,
    ApopsisPartialSubmissionError,
    ApopsisReceipt,
    client_from_config,
    fetch_and_attach_scores,
    submit_run,
)
from .compiler import APOPSIS_PAYLOAD_NAME, compile_apopsis_bundle
from .local import (
    ASPECTS,
    LocalApopsisEngine,
    LocalApopsisServer,
    summarize_positions,
)

METRICS_NAME = "conversation_metrics.ttl"
SNAPSHOT_NAME = "apopsis_snapshot.json"

#: A per-turn sync must not let one slow host hold the deliberation stream.
#: The final settle is allowed the configured timeout; per-turn calls are not.
LIVE_REQUEST_TIMEOUT_S = 2.0

#: Short studio key → the exact SPARQL preset name.
METRIC_PRESETS: Dict[str, str] = {
    "DQI": "Discourse Quality Index (DQI)",
    "Jc": "Claim Justification Score (Jc)",
    "R": "Discourse Reciprocity (R)",
    "Ti": "Procedural Floor Time Distribution (Ti)",
    "W_hub": "Hub Centrality (W_hub)",
    "D_nd": "Node Divergence (D_nd)",
}

PathLike = Union[str, Path]


def _empty_metrics(error: str = "") -> Dict[str, Dict[str, Any]]:
    return {
        key: {
            "ok": False,
            "columns": [],
            "rows": [],
            "error": error or "metrics are not available yet",
        }
        for key in METRIC_PRESETS
    }


def _empty_snapshot(error: str = "") -> Dict[str, Any]:
    return {
        "stage": 1,
        "issue": {"key": "", "label": ""},
        "roster": {"participants": [], "observers": [], "agents": []},
        "positions": [],
        "arguments": [],
        "votes": [],
        "metrics": _empty_metrics(error),
        "aspect_breakdown": {
            aspect: {
                "accept": 0, "reject": 0, "supports": 0, "attacks": 0,
                "weight_acc": 0.0, "weight_qua": 0.0,
            }
            for aspect in ASPECTS
        },
        "stance_clusters": {},
        "acceptance_mean": None,
        "quality_mean": None,
        "acceptance_median": None,
        "quality_median": None,
        "voted_turns": 0,
        "total_turns": 0,
        "scored_positions": 0,
        "unmatched": [],
        "artifacts": {},
    }


def _number(value: Any) -> Optional[float]:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    return None


class LiveApopsisSession:
    """Score one run after each committed turn and describe what was scored.

    ``run_dir`` may be bound later with :meth:`bind`; the router constructs the
    session before the engine has allocated the run folder. ``base_url`` and
    the credentials default to the ``APOPSIS_*`` environment, and an empty base
    URL selects the in-process loopback engine.
    """

    def __init__(
        self,
        run_dir: Optional[PathLike] = None,
        *,
        user_id: str = "",
        base_url: str = "",
        transport: str = "",
        token: str = "",
        username: str = "",
        password: str = "",
        email: str = "",
        live_score_wait_s: float = 1.5,
        settle_score_wait_s: Optional[float] = None,
        timeout_s: Optional[float] = None,
        max_retries: Optional[int] = None,
    ) -> None:
        self.run_dir: Optional[Path] = (
            Path(run_dir).resolve() if run_dir is not None else None)
        self.user_id = user_id
        self.live_score_wait_s = max(0.0, float(live_score_wait_s))
        self.settle_score_wait_s = (
            max(0.0, float(settle_score_wait_s))
            if settle_score_wait_s is not None else None)
        self._timeout_s = timeout_s
        self._max_retries = max_retries
        self._explicit_base_url = str(base_url or "").strip()
        self._transport = (
            str(transport or "").strip()
            or os.environ.get("APOPSIS_TRANSPORT", "http"))
        self._token = token
        self._username = username
        self._password = password
        self._email = email

        env_base = os.environ.get("APOPSIS_BASE_URL", "").strip()
        self._remote_base_url = self._explicit_base_url or env_base
        self.source = "remote" if self._remote_base_url else "local"
        self._engine = LocalApopsisEngine()
        self._local: Optional[LocalApopsisServer] = None
        self._local_url = ""
        self._closed = False
        if self.source == "local":
            self._local = LocalApopsisServer(self._engine)

    def bind(self, run_dir: PathLike) -> "LiveApopsisSession":
        """Attach the run folder the engine allocated for this run."""
        self.run_dir = Path(run_dir).resolve()
        return self

    # ── the per-turn entry point ────────────────────────────────────────────

    def sync(self, turn_index: int, *,
             settle: bool = False) -> Optional[Mapping[str, Any]]:
        """Compile, submit and score; never raise to the engine."""
        if isinstance(turn_index, bool) or not isinstance(turn_index, int):
            return None
        if turn_index < 1 or self.run_dir is None or self._closed:
            return None

        warnings: List[str] = []
        run_id = ""
        payload: Optional[Mapping[str, Any]] = None
        status = "failed"
        import_id = ""
        receipt: Optional[ApopsisReceipt] = None

        try:
            payload = self._compile(warnings)
            if payload is None:
                return {
                    "type": "apopsis",
                    "run_id": "",
                    "turn_index": turn_index,
                    "source": self.source,
                    "status": "failed",
                    "import_id": "",
                    "snapshot": _empty_snapshot(
                        warnings[-1] if warnings else "payload unavailable"),
                    "warnings": sorted(set(warnings)),
                }
            run_id = str(payload.get("run_id") or "")
            if not payload.get("positions"):
                return None
            analysis = self._engine.score(payload)
            warnings.extend(
                self._sanitize_text(str(item))
                for item in payload.get("warnings") or ())
            metrics, metric_warnings = self._metrics()
            warnings.extend(metric_warnings)

            try:
                client = self._client_for(settle)
                existing = self._read_receipt()
                # A partial servlet submission otherwise blocks every later
                # turn behind the same receipt. Re-attempting it is the point
                # of the live retry; a canonical host is idempotent by digest.
                force = existing is not None and existing.status == "partial"
                receipt = submit_run(
                    self.run_dir, client, user_id=self.user_id, force=force)
                fetch_and_attach_scores(
                    self.run_dir, client, user_id=self.user_id)
                receipt = (
                    ApopsisReceipt.read(self.run_dir) or receipt)
                import_id = receipt.import_id
                status = receipt.status
            except ApopsisPartialSubmissionError as exc:
                receipt = self._read_receipt()
                import_id = receipt.import_id if receipt else ""
                status = "partial"
                warnings.append(self._sanitize_text(str(exc)))
                self._try_refresh_scores(warnings)
            except Exception as exc:  # noqa: BLE001 — one failed host, one event
                receipt = self._read_receipt()
                import_id = receipt.import_id if receipt else ""
                status = "failed"
                warnings.append(
                    f"Apopsis sync failed: {self._safe_error(exc)}")

            if receipt is not None:
                warnings.extend(
                    self._sanitize_text(str(item))
                    for item in receipt.warnings)
            else:
                receipt = self._read_receipt()
            warnings.extend(
                self._sanitize_text(str(item))
                for item in analysis.get("warnings") or ())
            snapshot = self._snapshot(
                payload=payload, analysis=analysis, metrics=metrics,
                receipt=receipt, warnings=warnings)
            self._write_snapshot(
                snapshot, run_id=run_id, status=status)
            return {
                "type": "apopsis",
                "run_id": run_id,
                "turn_index": turn_index,
                "source": self.source,
                "status": status,
                "import_id": import_id,
                "snapshot": snapshot,
                "warnings": sorted(set(warnings)),
            }
        except Exception as exc:  # noqa: BLE001 — the stream must continue
            warnings.append(
                f"Apopsis live view failed: {self._safe_error(exc)}")
            return {
                "type": "apopsis",
                "run_id": run_id,
                "turn_index": turn_index,
                "source": self.source,
                "status": "failed",
                "import_id": import_id,
                "snapshot": _empty_snapshot(str(exc)),
                "warnings": sorted(set(warnings)),
            }

    def snapshot_from_artifacts(self) -> Optional[Mapping[str, Any]]:
        """Build and persist the snapshot from a finished run's artifacts.

        Live scoring writes the snapshot as it goes. A run whose live scoring
        was off, or an older run that predates snapshot persistence, still has
        the canonical payload, the local analysis and the discourse metrics in
        its folder; this method uses the same local path to materialise the
        snapshot on first read. It never submits to a remote host.
        """
        if self.run_dir is None or self._closed:
            return None
        warnings: List[str] = []
        payload = self._read_payload()
        if payload is None or not payload.get("positions"):
            payload = self._compile(warnings)
        if payload is None or not payload.get("positions"):
            return None
        analysis = self._engine.score(payload)
        metrics, metric_warnings = self._metrics()
        warnings.extend(
            self._sanitize_text(str(item))
            for item in payload.get("warnings") or ())
        warnings.extend(metric_warnings)
        warnings.extend(
            self._sanitize_text(str(item))
            for item in analysis.get("warnings") or ())
        receipt = self._read_receipt()
        if receipt is not None:
            warnings.extend(
                self._sanitize_text(str(item))
                for item in receipt.warnings)

        # This is always the local analysis, even when the environment names
        # a remote host: backfill must not drop a score merely because the
        # remote did not return one.
        previous_source = self.source
        self.source = "local"
        try:
            snapshot = self._snapshot(
                payload=payload, analysis=analysis, metrics=metrics,
                receipt=receipt, warnings=warnings)
        finally:
            self.source = previous_source
        run_id = str(payload.get("run_id") or "")
        status = receipt.status if receipt is not None else "scored"
        self._write_snapshot(snapshot, run_id=run_id, status=status,
                             source="local")
        return snapshot

    def close(self) -> None:
        """Stop the local loopback server, if this session started one."""
        self._closed = True
        if self._local is not None:
            self._local.close()
            self._local = None

    # ── compile, transport and read-back ────────────────────────────────────

    def _sanitize_text(self, text: str) -> str:
        """Keep absolute server paths out of the browser-facing event."""
        if self.run_dir is not None:
            return text.replace(str(self.run_dir), "<run>")
        return text

    def _safe_error(self, exc: BaseException) -> str:
        return f"{type(exc).__name__}: {self._sanitize_text(str(exc))}"

    def _compile(
        self, warnings: List[str],
    ) -> Optional[Mapping[str, Any]]:
        try:
            path = compile_apopsis_bundle(
                self.run_dir, user_id=self.user_id)
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001 — an unfinished run is normal
            warnings.append(
                f"Apopsis payload is not ready: {self._safe_error(exc)}")
            return None
        return data if isinstance(data, Mapping) else None

    def _client_for(self, settle: bool) -> Any:
        if settle:
            wait = self.settle_score_wait_s
            if wait is None:
                try:
                    wait = max(
                        0.0, float(os.environ.get(
                            "APOPSIS_SCORE_WAIT_S", "30")))
                except ValueError:
                    wait = 30.0
        else:
            wait = self.live_score_wait_s
        if self.source == "local":
            if self._local is None:
                raise RuntimeError("the local Apopsis server is closed")
            if not self._local_url:
                self._local_url = self._local.start()
            base_url = self._local_url
            transport = "http"
        else:
            base_url = self._remote_base_url
            transport = self._transport
        overrides: Dict[str, Any] = {
            "base_url": base_url,
            "transport": transport,
            "score_wait_s": wait,
        }
        if self._token:
            overrides["token"] = self._token
        if self._username:
            overrides["username"] = self._username
        if self._password:
            overrides["password"] = self._password
        if self._email:
            overrides["email"] = self._email
        if self._timeout_s is not None:
            overrides["timeout_s"] = self._timeout_s
        if self._max_retries is not None:
            overrides["max_retries"] = self._max_retries
        if not settle:
            configured = overrides.get("timeout_s")
            overrides["timeout_s"] = min(
                LIVE_REQUEST_TIMEOUT_S,
                float(configured)
                if configured is not None else LIVE_REQUEST_TIMEOUT_S)
            overrides["max_retries"] = 0
        config = ApopsisConfig.from_env(**overrides)
        return client_from_config(config)

    def _read_receipt(self) -> Optional[ApopsisReceipt]:
        try:
            return ApopsisReceipt.read(self.run_dir)
        except Exception:  # noqa: BLE001 — an unreadable receipt is a warning
            return None

    def _try_refresh_scores(self, warnings: List[str]) -> None:
        try:
            client = self._client_for(settle=False)
            fetch_and_attach_scores(
                self.run_dir, client, user_id=self.user_id)
        except Exception as exc:  # noqa: BLE001 — partial stays partial
            warnings.append(
                f"Apopsis score refresh failed: {self._safe_error(exc)}")

    def _scores(self) -> Mapping[str, Any]:
        path = self.run_dir / SCORES_NAME
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, Mapping) else {}

    def _read_payload(self) -> Optional[Mapping[str, Any]]:
        """The saved canonical payload, when the run already has one.

        Backfill prefers it over recompiling so a read does not rewrite an
        artifact the run already produced; an absent or unusable payload
        falls through to the compiler.
        """
        path = self.run_dir / APOPSIS_PAYLOAD_NAME
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return data if isinstance(data, Mapping) else None

    def _metrics(self):
        warnings: List[str] = []
        try:
            from ..deliberation.metric_compiler import compile_run_metrics
            from ..discourse_graph.sparql import evaluate_presets
            path = compile_run_metrics(self.run_dir)
            ttl = path.read_text(encoding="utf-8")
            report = evaluate_presets(ttl)
        except Exception as exc:  # noqa: BLE001 — metrics follow the token
            safe = self._safe_error(exc)
            warnings.append(f"discourse metrics are not ready: {safe}")
            return _empty_metrics(safe), warnings

        results = report.get("results") or {}
        metrics: Dict[str, Dict[str, Any]] = {}
        for short, preset in METRIC_PRESETS.items():
            row = results.get(preset)
            if not isinstance(row, Mapping):
                metrics[short] = {
                    "ok": False, "columns": [], "rows": [],
                    "error": "preset did not run",
                }
                continue
            item: Dict[str, Any] = {
                "ok": bool(row.get("ok")),
                "columns": [str(column)
                            for column in row.get("columns") or ()],
                "rows": [list(part) for part in row.get("rows") or ()],
            }
            if not item["ok"]:
                item["error"] = str(row.get("error") or "query failed")
            metrics[short] = item
        if not report.get("ok"):
            warnings.append("discourse metric presets returned no rows yet")
        return metrics, warnings

    def _write_snapshot(
        self, snapshot: Mapping[str, Any], *,
        run_id: str,
        status: str,
        source: Optional[str] = None,
    ) -> None:
        """Atomically persist the browser snapshot beside the run artifacts.

        Writing is best-effort: a read-only folder or a race with the engine
        must not turn a scored turn into a failed one.
        """
        if self.run_dir is None:
            return
        document = dict(snapshot)
        document["run_id"] = run_id
        document["source"] = source or self.source
        document["status"] = status
        path = self.run_dir / SNAPSHOT_NAME
        temporary = path.with_name(f".{path.name}.tmp")
        try:
            temporary.write_text(
                json.dumps(
                    document, indent=2, sort_keys=True,
                    ensure_ascii=False) + "\n",
                encoding="utf-8")
            os.replace(temporary, path)
        except OSError:
            try:
                temporary.unlink()
            except OSError:
                pass

    def _snapshot(
        self, *, payload: Mapping[str, Any], analysis: Mapping[str, Any],
        metrics: Dict[str, Dict[str, Any]],
        receipt: Optional[ApopsisReceipt], warnings: List[str],
    ) -> Dict[str, Any]:
        scores_data = self._scores()
        service_scores: Dict[int, Mapping[str, Any]] = {}
        for item in scores_data.get("scores") or ():
            if not isinstance(item, Mapping):
                continue
            turn = item.get("turn_index")
            if isinstance(turn, int) and not isinstance(turn, bool):
                service_scores[turn] = item

        positions: List[Dict[str, Any]] = []
        for item in analysis.get("positions") or ():
            position = dict(item)
            turn = int(position["turn_index"])
            score = service_scores.get(turn)
            if position.get("status") == "unvoted":
                # Zero observer votes means no observer-derived score: never
                # let the 0.50 prior or a stale service row fill it in.
                position["acceptance"] = None
                position["quality"] = None
                position["aspects"] = None
            elif score is not None:
                for key in ("acceptance", "quality"):
                    value = _number(score.get(key))
                    if value is not None:
                        position[key] = value
                    elif self.source == "remote":
                        position.pop(key, None)
                position["score_source"] = self.source
            elif self.source == "remote":
                position.pop("acceptance", None)
                position.pop("quality", None)
                position["score_source"] = None
            else:
                position["score_source"] = "local"
            if position.get("status") == "unvoted":
                position.setdefault("score_source", self.source)
            positions.append(position)

        arguments: List[Dict[str, Any]] = []
        for item in analysis.get("arguments") or ():
            argument = dict(item)
            argument["score_source"] = "analysis"
            arguments.append(argument)

        run = self._read_run()
        roster = run.get("roster") or {}
        issue = payload.get("issue") or {}
        argument_tree = any(
            str(item.get("to") or "").startswith("position:")
            for item in payload.get("arguments") or ()
            if isinstance(item, Mapping))
        summary = summarize_positions(positions)
        artifacts = {
            "payload": APOPSIS_PAYLOAD_NAME,
        }
        if (self.run_dir / APOPSIS_RECEIPT_NAME).is_file():
            artifacts["receipt"] = APOPSIS_RECEIPT_NAME
        if (self.run_dir / SCORES_NAME).is_file():
            artifacts["scores"] = SCORES_NAME
        if (self.run_dir / METRICS_NAME).is_file():
            artifacts["metrics"] = METRICS_NAME

        return {
            "stage": 2 if argument_tree else 1,
            "issue": {
                "key": str(issue.get("key") or ""),
                "label": str(issue.get("label") or ""),
            },
            "roster": {
                "participants": [
                    str(item) for item in roster.get("participants") or ()],
                "observers": [
                    str(item) for item in roster.get("observers") or ()],
                "agents": [
                    {
                        "agent_id": str(row.get("agent_id") or ""),
                        "label": str(row.get("label") or ""),
                        "role": str(row.get("role") or ""),
                    }
                    for row in roster.get("agents") or ()
                    if isinstance(row, Mapping)
                ],
            },
            "positions": positions,
            "arguments": arguments,
            "votes": [dict(item) for item in analysis.get("votes") or ()
                      if isinstance(item, Mapping)],
            "metrics": metrics,
            "aspect_breakdown": analysis.get("aspect_breakdown") or {},
            "stance_clusters": analysis.get("stance_clusters") or {},
            "acceptance_mean": summary["acceptance_mean"],
            "quality_mean": summary["quality_mean"],
            "acceptance_median": summary["acceptance_median"],
            "quality_median": summary["quality_median"],
            "voted_turns": summary["voted_turns"],
            "total_turns": summary["total_turns"],
            "scored_positions": summary["scored_positions"],
            "unmatched": list(scores_data.get("unmatched") or ()),
            "artifacts": artifacts,
            "warnings": sorted(set(warnings)),
        }

    def _read_run(self) -> Mapping[str, Any]:
        try:
            data = json.loads(
                (self.run_dir / "run.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, Mapping) else {}
