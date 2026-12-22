"""Screen 3 integration: Plurals deliberation graph with legacy fallback.

The frontend sends ``engine: "plurals"`` for its default synthesis button.
This module resolves the active OpenAI-compatible deployment through the
repository's single LLM seam (``src.llm.resolve_llm_target``), runs the three
role-specialist Plurals agents, renders the graph, and returns the same
``(ttl, html, note)`` contract the existing builder uses.

Non-Plurals genres (institutional resolutions) and explicit legacy requests
use :func:`builder.build_discourse_graph`.  A Plurals failure is reported
honestly as an empty graph instead of launching the slow legacy tool-loop
or substituting the benchmark template graph; the frontend surfaces the
error and keeps the previous canvas labelled as not newly synthesized.
"""

from __future__ import annotations

import logging
import os
import time
import uuid
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

from ..telemetry import log_pipeline
from .builder import build_discourse_graph
from .triage import DiscourseGenre, coerce_genre, detect_discourse_genre
from .visualizer import build_embedded_graph_html

logger = logging.getLogger("talos.core.discourse_graph.plurals_integration")


def _graph_reason_code(exc: BaseException) -> str:
    code = str(getattr(exc, "reason_code", "") or "")
    if code and code != "graph_creation_error":
        return code
    text = str(exc or "").lower()
    if "timeout" in text or "timed out" in text:
        return "timeout"
    if ("context" in text or "token limit" in text
            or "too many tokens" in text):
        return "context_overflow"
    if ("preflight" in text or "not configured" in text
            or "not advertised" in text or "no " in text and "configured" in text):
        return "backend_unavailable"
    if "parseable json" in text:
        return "parse_error"
    return code or "graph_creation_error"


def _friendly_endpoint_error(exc: BaseException) -> str:
    """A concise, actionable preflight error instead of a proxy HTML page."""

    text = str(exc or "")
    lowered = text.lower()
    status = getattr(exc, "status_code", None)
    if (status == 503 or "503 service unavailable" in lowered
            or "service unavailable" in lowered and "<html" in lowered):
        return ("HTTP 503 Service Unavailable — the lab model endpoint is "
                "temporarily unavailable or restarting; retry shortly")
    if "timeout" in lowered or "timed out" in lowered:
        return "request timed out while probing the lab model endpoint"
    if "connection" in lowered or "unreachable" in lowered:
        return "could not connect to the lab model endpoint"
    return f"{type(exc).__name__}: {text[:300]}"


def _is_transient_endpoint_error(exc: BaseException) -> bool:
    status = getattr(exc, "status_code", None)
    text = str(exc or "").lower()
    return (status == 503 or "503 service unavailable" in text
            or "timeout" in text or "timed out" in text
            or "connection" in text or "unreachable" in text)


def _route_event(event: str, audit_id: str,
                 data: Optional[Dict[str, Any]] = None,
                 *, level: str = "info") -> None:
    """Emit one Screen 3 route/fallback audit row to the telemetry dock."""

    payload: Dict[str, Any] = {"audit_id": audit_id}
    if data:
        payload.update(data)
    try:
        log_pipeline(event, payload, level=level)
    except Exception:  # noqa: BLE001 - telemetry must not break synthesis
        logger.debug("plurals integration telemetry emit failed", exc_info=True)
    try:
        from ..synthesis_jobs import notify_synthesis_progress
        notify_synthesis_progress(audit_id, event, payload)
    except Exception:  # noqa: BLE001 - progress must not break synthesis
        pass


@dataclass
class ScreenGraphResult:
    ttl: str
    html: str
    note: str
    engine: str
    engine_info: Dict[str, Any]


def resolve_plurals_backend(*, user_id: str = "", requested_model: str = ""
                            ) -> Tuple[Any, Dict[str, Any]]:
    """Resolve the active lab/OpenAI-compatible deployment for Plurals."""

    from src.llm import LLMConfigurationError, resolve_llm_target

    from ..plurals_runtime import OpenAICompatibleBackend
    from .plurals_graph import GraphCreationError

    target = resolve_llm_target(
        user_id, requested_model or "", require_tools=False)
    if not target.configured:
        raise GraphCreationError(
            f"No {target.key_label} configured for the '{target.profile}' "
            "profile. Save one in the Client Key Enclave (Screen 1).")
    backend = OpenAICompatibleBackend(
        model=target.model,
        base_url=target.base_url,
        api_key=target.api_key,
        timeout=float(os.environ.get("TALOS_PLURALS_TIMEOUT_SECONDS", "600")),
        max_retries=int(os.environ.get("TALOS_PLURALS_MAX_RETRIES", "1")),
        enable_thinking=False,
    )
    advertised = None
    for attempt in (1, 2):
        try:
            advertised = backend.list_models()
            break
        except LLMConfigurationError:
            raise
        except Exception as exc:
            if attempt == 1 and _is_transient_endpoint_error(exc):
                time.sleep(0.4)
                continue
            raise GraphCreationError(
                "LLM endpoint preflight failed for profile "
                f"'{target.profile}': {_friendly_endpoint_error(exc)}"
            ) from exc
    if advertised and target.model not in advertised:
        raise GraphCreationError(
            f"configured model {target.model!r} is not advertised by "
            f"'{target.profile}' (models: {advertised})")
    return backend, {
        "profile": target.profile,
        "provider": target.provider,
        "model": target.model,
    }


def _plurals_note(result: Any, info: Dict[str, Any]) -> str:
    passed = [
        item.get("id") for item in result.report.get("invariants", [])
        if item.get("passed")
    ]
    agents = ", ".join(agent.role for agent in result.agents)
    coverage = (result.report.get("turn_audit") or {}).get("act_coverage")
    parts = [
        f"Plurals multi-agent graph via {info.get('model', 'configured model')}: "
        f"{len(result.agents)} role-specialist agents ({agents}); "
        f"{result.report.get('triples', 0)} triples.",
        f"Invariants {', '.join(str(item) for item in passed)} hold."
        if passed else "Invariant report unavailable.",
    ]
    if coverage is not None:
        parts.append(f"Turn-act coverage {coverage:.0%}.")
    if result.notes:
        parts.append(" ".join(result.notes))
    return " ".join(parts).strip()


def build_screen_graph(
    text: str,
    user_id: str,
    project_id: str,
    *,
    genre: Optional[DiscourseGenre | str] = None,
    engine: str = "plurals",
    requested_model: str = "",
    backend: Any = None,
    backend_info: Optional[Dict[str, Any]] = None,
    metadata: Optional[Dict[str, Any]] = None,
    audit_id: Optional[str] = None,
) -> ScreenGraphResult:
    """Build a Screen 3 graph through Plurals, or fall back to the old path."""

    started = time.perf_counter()
    audit_id = audit_id or f"pg_{uuid.uuid4().hex[:12]}"
    requested_engine = (engine or "plurals").strip().lower()
    resolved_genre = coerce_genre(genre) or detect_discourse_genre(text)
    _route_event("plurals_graph_route", audit_id, {
        "requested_engine": requested_engine,
        "resolved_genre": resolved_genre.value,
        "genre_was_explicit": coerce_genre(genre) is not None,
        "text_chars": len(text) if isinstance(text, str) else 0,
        "has_metadata": bool(metadata),
        "metadata_keys": sorted(str(key) for key in (metadata or {}).keys()),
        "requested_model": requested_model or "",
        "injected_backend": backend is not None,
        "user_id_present": bool(user_id),
        "project_id_present": bool(project_id),
    })
    if requested_engine not in {"plurals", "legacy"}:
        _route_event("plurals_graph_screen_failed", audit_id, {
            "phase": "route",
            "error_type": "ValueError",
            "error": (
                f"unknown synthesis engine {engine!r}; "
                "expected 'plurals' or 'legacy'"),
        }, level="error")
        raise ValueError(
            f"unknown synthesis engine {engine!r}; expected 'plurals' or 'legacy'")

    plurals_genres = (
        DiscourseGenre.MULTI_SPEAKER_DELIBERATION,
        DiscourseGenre.SINGLE_POSITION_STATEMENT,
    )
    if requested_engine == "legacy" or resolved_genre not in plurals_genres:
        reason = ("legacy_requested" if requested_engine == "legacy"
                  else "genre_not_supported_by_plurals")
        _route_event("plurals_graph_route_legacy", audit_id, {
            "reason": reason,
            "resolved_genre": resolved_genre.value,
        })
        ttl, html, note = build_discourse_graph(
            text, user_id, project_id, genre=resolved_genre,
            metadata=metadata)
        info: Dict[str, Any] = {"genre": resolved_genre.value}
        if requested_engine == "plurals":
            info["reason"] = "plurals_supports_deliberation_only"
            note = (
                "Plurals agents support multi-speaker deliberation and "
                "single-speaker statements; used the existing synthesis "
                f"pipeline for {resolved_genre.value}. " + note).strip()
        _route_event("plurals_graph_screen_complete", audit_id, {
            "engine": "legacy",
            "reason": reason,
            "resolved_genre": resolved_genre.value,
            "elapsed_ms": round((time.perf_counter() - started) * 1000, 1),
            "ttl_chars": len(ttl),
            "html_chars": len(html),
        })
        return ScreenGraphResult(
            ttl=ttl, html=html, note=note, engine="legacy", engine_info=info)

    from .plurals_graph import DEFAULT_SEED, create_graph_from_text

    info = dict(backend_info or {})
    try:
        if backend is None:
            backend_started = time.perf_counter()
            try:
                backend, resolved_info = resolve_plurals_backend(
                    user_id=user_id, requested_model=requested_model)
            except Exception as exc:
                _route_event("plurals_graph_backend_failed", audit_id, {
                    "profile": "",
                    "requested_model": requested_model or "",
                    "elapsed_ms": round(
                        (time.perf_counter() - backend_started) * 1000, 1),
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }, level="error")
                raise
            info.update(resolved_info)
            _route_event("plurals_graph_backend_ready", audit_id, {
                "profile": resolved_info.get("profile", ""),
                "provider": resolved_info.get("provider", ""),
                "model": resolved_info.get("model", ""),
                "elapsed_ms": round(
                    (time.perf_counter() - backend_started) * 1000, 1),
            })
        else:
            info.setdefault("model", str(getattr(backend, "model", "") or ""))
            _route_event("plurals_graph_backend_ready", audit_id, {
                "profile": info.get("profile", ""),
                "provider": info.get("provider", ""),
                "model": info.get("model", ""),
                "injected_backend": True,
                "backend_type": type(backend).__name__,
            })
        model_id = str(info.get("model") or getattr(backend, "model", ""))
        result = create_graph_from_text(
            text,
            model=model_id,
            backend=backend,
            seed=DEFAULT_SEED,
            max_attempts=2,
            metadata=metadata,
            audit_id=audit_id,
        )
        html = build_embedded_graph_html(result.ttl)
        agents = [agent.role for agent in result.agents]
        info.update({
            "agents": agents,
            "triples": int(result.report.get("triples", 0)),
            "invariants": [
                item.get("id") for item in result.report.get("invariants", [])
                if item.get("passed")
            ],
            "annotation_audit": result.report.get("annotation_audit"),
            "chunking": result.report.get("chunking"),
            "claim_extension": result.report.get("claim_extension"),
            "fallback": False,
        })
        _route_event("plurals_graph_screen_complete", audit_id, {
            "engine": "plurals",
            "model": model_id,
            "resolved_genre": resolved_genre.value,
            "elapsed_ms": round((time.perf_counter() - started) * 1000, 1),
            "triples": info["triples"],
            "agents": agents,
            "failed_invariants": [
                item.get("id")
                for item in result.report.get("invariants", [])
                if not item.get("passed")
            ],
            "annotation_audit_ok": bool(
                (result.report.get("annotation_audit") or {}).get("ok")),
            "ttl_chars": len(result.ttl),
            "html_chars": len(html),
        })
        return ScreenGraphResult(
            ttl=result.ttl,
            html=html,
            note=_plurals_note(result, info),
            engine="plurals",
            engine_info=info,
        )
    except Exception as exc:  # noqa: BLE001 - report failure honestly
        reason = f"{type(exc).__name__}: {exc}"
        reason_code = _graph_reason_code(exc)
        chunk_index = getattr(exc, "chunk_index", None)
        logger.warning(
            "[plurals] graph creation failed [%s] without legacy fallback: %s",
            reason_code, reason)
        info["failed"] = True
        info["fallback"] = False
        info["failure_reason"] = reason
        info["failure_reason_code"] = reason_code
        if chunk_index is not None:
            info["failure_chunk_index"] = chunk_index
        _route_event("plurals_graph_failure", audit_id, {
            "model": str(info.get("model", "")),
            "profile": str(info.get("profile", "")),
            "resolved_genre": resolved_genre.value,
            "elapsed_ms": round((time.perf_counter() - started) * 1000, 1),
            "error_type": type(exc).__name__,
            "reason_code": reason_code,
            **({"chunk_index": chunk_index}
               if chunk_index is not None else {}),
            "error": reason,
            "action": "fail_without_legacy_fallback",
        }, level="warn")
        note = (
            f"Plurals graph creation failed [{reason_code}] ({reason}). "
            "No graph was produced. The legacy tool-loop fallback was not "
            "started (it is slow and can substitute the benchmark template); "
            "retry when the model endpoint is available."
        )
        _route_event("plurals_graph_screen_complete", audit_id, {
            "engine": "plurals_failed",
            "ok": False,
            "model": str(info.get("model", "")),
            "resolved_genre": resolved_genre.value,
            "fallback_reason": reason,
            "fallback_reason_code": reason_code,
            "elapsed_ms": round((time.perf_counter() - started) * 1000, 1),
            "ttl_chars": 0,
            "html_chars": 0,
        }, level="warn")
        return ScreenGraphResult(
            ttl="", html="", note=note, engine="plurals", engine_info=info)


__all__ = [
    "ScreenGraphResult",
    "build_screen_graph",
    "resolve_plurals_backend",
]
