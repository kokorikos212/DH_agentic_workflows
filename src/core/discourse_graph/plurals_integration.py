"""Screen 3 integration: Plurals deliberation graph with legacy fallback.

The frontend sends ``engine: "plurals"`` for its default synthesis button.
This module resolves the active OpenAI-compatible deployment through the
repository's single LLM seam (``src.llm.resolve_llm_target``), runs the three
random-persona Plurals agents, renders the graph, and returns the same
``(ttl, html, note)`` contract the existing builder uses.

If the corpus is not a multi-speaker deliberation, or the Plurals path fails
for any reason (missing key, unreachable endpoint, schema repair exhausted),
the request falls back to :func:`builder.build_discourse_graph` so Screen 3
always remains usable.  The response records which engine actually ran.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

from .builder import build_discourse_graph
from .triage import DiscourseGenre, coerce_genre, detect_discourse_genre
from .visualizer import build_embedded_graph_html

logger = logging.getLogger("talos.core.discourse_graph.plurals_integration")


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
        timeout=90.0,
        max_retries=1,
        enable_thinking=False,
    )
    try:
        advertised = backend.list_models()
    except LLMConfigurationError:
        raise
    except Exception as exc:
        raise GraphCreationError(
            f"LLM endpoint preflight failed for profile '{target.profile}': "
            f"{type(exc).__name__}: {exc}") from exc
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
        f"{len(result.agents)} randomized-persona agents ({agents}); "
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
) -> ScreenGraphResult:
    """Build a Screen 3 graph through Plurals, or fall back to the old path."""

    requested_engine = (engine or "plurals").strip().lower()
    resolved_genre = coerce_genre(genre) or detect_discourse_genre(text)
    if requested_engine not in {"plurals", "legacy"}:
        raise ValueError(
            f"unknown synthesis engine {engine!r}; expected 'plurals' or 'legacy'")

    if (requested_engine == "legacy"
            or resolved_genre is not DiscourseGenre.MULTI_SPEAKER_DELIBERATION):
        ttl, html, note = build_discourse_graph(
            text, user_id, project_id, genre=resolved_genre)
        info: Dict[str, Any] = {"genre": resolved_genre.value}
        if requested_engine == "plurals":
            info["reason"] = "plurals_supports_deliberation_only"
            note = (
                "Plurals agents currently support multi-speaker deliberation; "
                "used the existing synthesis pipeline for "
                f"{resolved_genre.value}. " + note).strip()
        return ScreenGraphResult(
            ttl=ttl, html=html, note=note, engine="legacy", engine_info=info)

    from .plurals_graph import DEFAULT_SEED, create_graph_from_text

    info = dict(backend_info or {})
    try:
        if backend is None:
            backend, resolved_info = resolve_plurals_backend(
                user_id=user_id, requested_model=requested_model)
            info.update(resolved_info)
        else:
            info.setdefault("model", str(getattr(backend, "model", "") or ""))
        model_id = str(info.get("model") or getattr(backend, "model", ""))
        result = create_graph_from_text(
            text,
            model=model_id,
            backend=backend,
            seed=DEFAULT_SEED,
            max_attempts=2,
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
            "fallback": False,
        })
        return ScreenGraphResult(
            ttl=result.ttl,
            html=html,
            note=_plurals_note(result, info),
            engine="plurals",
            engine_info=info,
        )
    except Exception as exc:  # noqa: BLE001 - fallback is the screen contract
        reason = f"{type(exc).__name__}: {exc}"
        logger.warning("[plurals] falling back to legacy synthesis: %s", reason)
        info["fallback"] = True
        info["fallback_reason"] = reason

    ttl, html, legacy_note = build_discourse_graph(
        text, user_id, project_id, genre=resolved_genre)
    fallback_note = (
        f"Plurals graph creation failed ({info['fallback_reason']}); "
        "fell back to the existing synthesis pipeline. " + legacy_note).strip()
    return ScreenGraphResult(
        ttl=ttl,
        html=html,
        note=fallback_note,
        engine="legacy_fallback",
        engine_info=info,
    )


__all__ = [
    "ScreenGraphResult",
    "build_screen_graph",
    "resolve_plurals_backend",
]
