"""Unified retrieval-and-analysis service for the Screen-2 research workbench.

Two retrieval sources historically fed two UI surfaces:

* the SQLite/FTS5 *full-speech catalogue* (Screen-2 Parliament Search), and
* per-persona embedded Qdrant memory (topic slices / analyst lab).

This module normalises both into one ``SpeechItem`` shape, merges them for
the default ``hybrid`` scope, and runs the existing deterministic NLP bundle
builder once over the merged set.  The response carries lightweight summaries
for every result and the full annotated HTML/text only for the active speech;
the UI hydrates another speech through :func:`hydrate_speech` on click.

The older endpoints remain available as compatibility wrappers while the
single ``/api/nlp/query-and-analyze`` route becomes the workbench contract.
"""

from __future__ import annotations

import io
import logging
import re
import time
import zipfile
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
from xml.sax.saxutils import escape as xml_escape

from .nlp_analyzer import (
    NlpAnalysisBundle,
    analyse_items,
    extract_entities,
    load_persona_baseline,
    render_annotated_html,
)
from ..rag.service import search_memory
from ..search.catalog import (
    CorpusCatalog,
    SearchFilters,
    SearchIndexError,
)
from ..search.concepts import is_curated_label, resolve_concepts
from ..search.service import search_speeches
from ..search.text import fold_text, highlight_ranges, make_snippet

SCOPES = frozenset({"hybrid", "slice", "speech", "agent"})
_DEFAULT_LIMIT = 20
_MAX_LIMIT = 50
_DEFAULT_TOP_K = 8
_MAX_TOP_K = 10
_MAX_TEXT_CHARS = 24_000

logger = logging.getLogger("talos.search")
_MAX_SPEECHES = 50

_GREEK_CHUNK_RE = re.compile(
    r"^(?P<prefix>grpar-\d{8}-[0-9a-f]{8})-t(?P<turn>\d+)-c\d+$",
    re.IGNORECASE)


def _int_value(value: Any, default: int, minimum: int, maximum: int) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        parsed = default
    return max(minimum, min(maximum, parsed))


def _string_list(value: Any) -> List[str]:
    if not isinstance(value, list):
        return []
    return list(dict.fromkeys(
        str(item).strip() for item in value if str(item).strip()))


def _filters(payload: Dict[str, Any]) -> SearchFilters:
    raw = payload.get("filters")
    if not isinstance(raw, dict):
        raw = {}
    year: Optional[int] = None
    if raw.get("year") not in (None, ""):
        try:
            year = int(raw["year"])
        except (TypeError, ValueError):
            year = None
    return SearchFilters(
        date_from=str(raw.get("date_from") or "").strip(),
        date_to=str(raw.get("date_to") or "").strip(),
        year=year,
        speaker_id=str(raw.get("speaker_id") or "").strip(),
        session_id=str(raw.get("session_id") or "").strip(),
        party_id=str(raw.get("party") or raw.get("party_id") or "").strip(),
        chamber=str(raw.get("chamber") or "").strip(),
        include_presiding=bool(raw.get("include_presiding", False)),
    )


def _query_terms(query: str) -> Tuple[str, ...]:
    text = str(query or "").strip()
    return (text,) if text else ()


_QUERY_SPLIT_STOPWORDS = frozenset({
    "the", "a", "an", "of", "in", "on", "for", "to", "and", "or", "is",
    "are", "was", "were", "what", "how", "why", "who", "does", "did",
    "say", "about", "with", "from", "by", "at", "as", "that", "this",
    "these", "those", "και", "ή", "ο", "η", "το", "οι", "τα", "του",
    "της", "των", "στο", "στη", "στην", "για", "με", "σε", "που", "τι",
    "πως", "ποιος", "ποια", "απο", "ως", "ειναι", "ηταν", "να", "δεν",
    "μια", "ενα",
})


def _workbench_concept_labels(query: str, mode: str) -> List[str]:
    """Labels the 'All terms' mode should require together.

    ``resolve_concepts`` already splits commas and conjunctions. This adds
    the common two-to-four-word entry (``βία μετανάστες``) as separate
    concepts, while leaving curated phrases and natural-language questions
    alone.
    """
    text = str(query or "").strip()
    if not text:
        return []
    parts = [
        part.strip()
        for part in re.split(
            r"\s+(?:and|or|και|ή)\s+|[,;]+", text, flags=re.IGNORECASE)
        if part.strip()
    ]
    if len(parts) > 1:
        return parts
    if mode != "all" or is_curated_label(text):
        return [text]
    tokens = re.findall(r"\w+", text, flags=re.UNICODE)
    if not 2 <= len(tokens) <= 4:
        return [text]
    if any(token.casefold() in _QUERY_SPLIT_STOPWORDS for token in tokens):
        return [text]
    return tokens


def _concept_term_groups(
    labels: Sequence[str], query: str, *, user_id: str,
) -> List[List[str]]:
    """One term list per resolved concept, used for AND filtering."""
    groups: List[List[str]] = []
    for concept in resolve_concepts(labels, query, user_id=user_id):
        terms = [
            fold_text(str(term).strip().rstrip("*"))
            for term in concept.query_terms
            if str(term).strip()
        ]
        if terms:
            groups.append(terms)
    return groups


def _matches_all_concepts(text: str, groups: Sequence[Sequence[str]]) -> bool:
    """True when the text carries at least one term from every concept."""
    if not groups:
        return True
    folded = fold_text(text)
    return all(
        any(term and term in folded for term in group)
        for group in groups
    )


def _speaker_payload(row: Dict[str, Any]) -> Dict[str, str]:
    return {
        "id": str(row.get("speaker_id") or ""),
        "name": str(row.get("speaker_name") or "Unknown speaker"),
        "role": str(row.get("speaker_role") or ""),
        "party": str(row.get("party_label") or row.get("speaker_party") or ""),
        "party_id": str(row.get("party_id") or ""),
    }


def _session_payload(row: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "id": str(row.get("session_id") or ""),
        "title": str(row.get("session_title") or row.get("topic") or ""),
        "date": str(row.get("session_date") or row.get("sitting_date") or ""),
        "year": row.get("year"),
        "url": str(row.get("source_url") or ""),
    }


def _chunk_speech_id(chunk: Any) -> str:
    """Canonical speech/turn id for a Qdrant chunk.

    EP chunks carry ``metadata.speech_id``.  Greek corpus chunks encode the
    turn in ``grpar-YYYYMMDD-<session>-tNNNN-cNN``; the FTS catalogue calls
    the same turn ``<session_id>:tN``.  Without either, the chunk id is a
    stable fallback.
    """
    metadata = dict(getattr(chunk, "metadata", {}) or {})
    explicit = str(metadata.get("speech_id") or "").strip()
    if explicit:
        return explicit
    chunk_id = str(getattr(chunk, "chunk_id", "") or "")
    match = _GREEK_CHUNK_RE.match(chunk_id)
    session_id = str(metadata.get("session_id") or "").strip()
    if match and session_id:
        return f"{session_id}:t{int(match.group('turn'))}"
    return chunk_id


def _agent_speaker_ids(agent_id: str, *, user_id: str) -> List[str]:
    """Catalogue speaker ids that belong to one persona card."""
    ids: List[str] = []
    baseline = load_persona_baseline(agent_id, user_id=user_id)
    for key in ("source_author_id",):
        value = str(baseline.get(key) or "").strip()
        if value:
            ids.append(value)
    ids.extend(
        str(item).strip()
        for item in (baseline.get("source_author_ids") or [])
        if str(item).strip()
    )
    ep_person_id = str(baseline.get("ep_person_id") or "").strip()
    if ep_person_id:
        ids.append(f"ep-{ep_person_id}")
    if agent_id.startswith(("grpar-", "ep-")):
        ids.append(agent_id)
    return list(dict.fromkeys(ids))


def _make_item(
    *,
    row: Dict[str, Any],
    text: str,
    source: str,
    score: float,
    query_terms: Sequence[str],
    snippet: str = "",
    highlights: Optional[Sequence[Dict[str, int]]] = None,
    agent_id: str = "",
) -> Dict[str, Any]:
    row = dict(row)
    if not snippet:
        snippet, highlights = make_snippet(text, tuple(query_terms))
    return {
        "speech_id": str(row.get("speech_id") or ""),
        "speaker": _speaker_payload(row),
        "session": _session_payload(row),
        "chamber": str(row.get("chamber") or "Hellenic Parliament"),
        "text": text[:_MAX_TEXT_CHARS],
        "snippet": snippet,
        "highlights": list(highlights or []),
        "snippets": [{
            "concept": "",
            "text": snippet,
            "highlights": list(highlights or []),
        }],
        "score": float(score),
        "sources": [source],
        "agent_id": agent_id,
        "metadata": row,
        "query_terms": list(query_terms),
    }


def _catalog_items(
    speech_ids: Sequence[str],
    *,
    query_terms: Sequence[str],
    catalog: CorpusCatalog,
    hits_by_id: Optional[Dict[str, Dict[str, Any]]] = None,
    agent_id: str = "",
) -> List[Dict[str, Any]]:
    hits_by_id = hits_by_id or {}
    items: List[Dict[str, Any]] = []
    for speech_id in speech_ids[:_MAX_SPEECHES]:
        speech = catalog.full_speech(speech_id)
        if not speech:
            continue
        rows = speech.get("chunks") or []
        if not rows:
            continue
        hit = hits_by_id.get(speech_id, {})
        snippets = hit.get("snippets") or []
        snippet = str(snippets[0].get("text") if snippets else "")
        highlights = (snippets[0].get("highlights") if snippets else []) or []
        item = _make_item(
            row=rows[0],
            text=str(speech.get("full_text") or ""),
            source="fts",
            score=float(hit.get("score") or 0.0),
            query_terms=query_terms,
            snippet=snippet,
            highlights=highlights,
            agent_id=agent_id,
        )
        item["snippets"] = [{
            "concept": str(snippet_row.get("concept") or ""),
            "text": str(snippet_row.get("text") or ""),
            "highlights": list(snippet_row.get("highlights") or []),
        } for snippet_row in snippets[:3]]
        items.append(item)
    return items


def _agent_catalog_items(
    agent_ids: Sequence[str], *, user_id: str, query_terms: Sequence[str],
    limit: int, offset: int, filters: SearchFilters,
) -> Tuple[List[Dict[str, Any]], List[str]]:
    warnings: List[str] = []
    items: List[Dict[str, Any]] = []
    with CorpusCatalog() as catalog:
        for agent_id in agent_ids:
            speaker_ids = _agent_speaker_ids(agent_id, user_id=user_id)
            if not speaker_ids:
                logger.warning(
                    "agent scope %s: no catalogue speaker mapping; "
                    "skipped FTS", agent_id)
                warnings.append(
                    f"{agent_id}: no catalogue speaker mapping was found; "
                    "skipped the FTS agent scope.")
                continue
            try:
                rows = catalog.speech_rows_for_speaker_ids(
                    speaker_ids, limit=limit, offset=offset)
            except SearchIndexError as exc:
                logger.warning("agent scope %s: %s", agent_id, exc)
                warnings.append(f"{agent_id}: {exc}")
                continue
            items.extend(_catalog_items(
                [str(row.get("speech_id") or "") for row in rows],
                query_terms=query_terms,
                catalog=catalog,
                agent_id=agent_id,
            ))
    return items, warnings


def _qdrant_items(
    agent_ids: Sequence[str], *, user_id: str, query: str, top_k: int,
) -> Tuple[List[Dict[str, Any]], List[str]]:
    items: List[Dict[str, Any]] = []
    warnings: List[str] = []
    terms = _query_terms(query)
    for agent_id in agent_ids:
        try:
            context = search_memory(
                user_id=user_id, agent_id=agent_id, query=query,
                top_k=top_k)
        except Exception as exc:  # noqa: BLE001 — one source may be locked
            logger.warning(
                "qdrant retrieval failed agent=%s: %s", agent_id, exc)
            warnings.append(f"{agent_id}: Qdrant retrieval skipped: {exc}")
            continue
        for chunk in context.chunks:
            metadata = dict(chunk.metadata or {})
            row = {
                "speech_id": _chunk_speech_id(chunk),
                "speaker_id": agent_id,
                "speaker_name": (
                    load_persona_baseline(
                        agent_id, user_id=user_id).get("display_name")
                    or agent_id),
                "speaker_role": "persona memory",
                "session_date": (
                    metadata.get("sitting_date")
                    or metadata.get("session_date") or ""),
                "session_title": (
                    metadata.get("debate_title")
                    or metadata.get("session_title") or chunk.topic or ""),
                "chamber": metadata.get("chamber") or "",
                "source_url": metadata.get("source_url") or "",
                "party_label": (
                    metadata.get("party") or metadata.get("political_party")
                    or ""),
                **metadata,
            }
            snippet, highlights = make_snippet(chunk.text, terms)
            items.append(_make_item(
                row=row,
                text=chunk.text,
                source="qdrant",
                score=float(chunk.score),
                query_terms=terms,
                snippet=snippet,
                highlights=highlights,
                agent_id=agent_id,
            ))
    return items, warnings


def _merge_items(items: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Deduplicate by canonical speech/turn id and merge source evidence."""
    merged: Dict[str, Dict[str, Any]] = {}
    for item in items:
        speech_id = str(item.get("speech_id") or "")
        if not speech_id:
            continue
        existing = merged.get(speech_id)
        if existing is None:
            merged[speech_id] = item
            continue
        prior_sources = list(existing.get("sources", []))
        existing["sources"] = list(dict.fromkeys(
            [*prior_sources, *item.get("sources", [])]))
        existing["score"] = max(
            float(existing.get("score") or 0.0),
            float(item.get("score") or 0.0))
        # The catalogue's full speech is authoritative; Qdrant chunks only
        # supply evidence when the catalogue did not return that turn.
        if "fts" not in prior_sources and item.get("text"):
            existing["text"] = (
                f"{existing.get('text', '')}\n\n{item['text']}").strip()
        if not existing.get("snippet") and item.get("snippet"):
            existing["snippet"] = item["snippet"]
            existing["highlights"] = item.get("highlights") or []
        if item.get("agent_id") and not existing.get("agent_id"):
            existing["agent_id"] = item["agent_id"]
    return list(merged.values())


def _entity_counts(
    bundle: Optional[NlpAnalysisBundle],
) -> Dict[str, Dict[str, int]]:
    counts: Dict[str, Dict[str, int]] = {}
    for span in (bundle.entities if bundle is not None else []):
        bucket = counts.setdefault(span.speech_id, {})
        bucket[span.label] = bucket.get(span.label, 0) + 1
    return counts


def _speech_summary(
    item: Dict[str, Any], *, bundle: Optional[NlpAnalysisBundle],
    active_speech_id: str, counts: Dict[str, Dict[str, int]],
) -> Dict[str, Any]:
    speech_id = str(item.get("speech_id") or "")
    annotated = next(
        (row for row in (bundle.annotated_speeches if bundle else [])
         if row.speech_id == speech_id), None)
    session = item.get("session") or {}
    snippets = item.get("snippets") or []
    return {
        "speech_id": speech_id,
        "speaker": item.get("speaker") or {},
        "session": session,
        "chamber": item.get("chamber") or "",
        "snippet": item.get("snippet") or "",
        "snippet_concept": str(
            (snippets[0].get("concept") if snippets else "") or ""),
        "snippets": snippets,
        "highlights": item.get("highlights") or [],
        "query_terms": list(item.get("query_terms") or []),
        "score": round(float(item.get("score") or 0.0), 4),
        "sources": item.get("sources") or [],
        "agent_id": str(item.get("agent_id") or ""),
        "source_url": str(
            (item.get("metadata") or {}).get("source_url")
            or session.get("url") or ""),
        "entity_counts": counts.get(speech_id, {}),
        "char_count": (
            annotated.char_count if annotated
            else len(str(item.get("text") or ""))),
        "has_full_text": speech_id == active_speech_id,
    }


def _active_speech(
    item: Dict[str, Any], bundle: Optional[NlpAnalysisBundle],
    query_terms: Sequence[str],
) -> Dict[str, Any]:
    speech_id = str(item.get("speech_id") or "")
    annotated = next(
        (row for row in (bundle.annotated_speeches if bundle else [])
         if row.speech_id == speech_id), None)
    if annotated is None:
        text = str(item.get("text") or "")
        # Extracting NER is exactly the optional pass: retrieval-only
        # responses must not pay for it or render entity marks.
        spans = (extract_entities(text, speech_id=speech_id)
                 if bundle is not None else [])
        html = render_annotated_html(text, spans)
        annotated = type("_FallbackAnnotation", (), {
            "text": text, "html": html, "char_count": len(text),
            "speaker_name": item.get("speaker", {}).get("name", ""),
            "speaker_id": item.get("speaker", {}).get("id", ""),
            "session_date": item.get("session", {}).get("date", ""),
            "session_title": item.get("session", {}).get("title", ""),
        })()
    spans = (
        [span for span in bundle.entities if span.speech_id == speech_id]
        if bundle is not None else [])
    highlights = highlight_ranges(annotated.text, tuple(query_terms))
    session = item.get("session") or {}
    return {
        "speech_id": speech_id,
        "speaker": item.get("speaker") or {},
        "session": session,
        "chamber": item.get("chamber") or "",
        "source_url": str(
            (item.get("metadata") or {}).get("source_url")
            or session.get("url") or ""),
        "text": annotated.text,
        "html": render_annotated_html(annotated.text, spans, highlights),
        "query_highlights": highlights,
        "entities": [span.model_dump() for span in spans],
        "char_count": annotated.char_count,
    }


def query_and_analyze(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Retrieve, merge and analyse in one request.

    ``scope`` is one of ``hybrid`` (default), ``slice``, ``speech`` or
    ``agent``.  The response carries summaries and metrics for every
    matched speech and the full annotated transcript only for
    ``active_speech_id``; ``hydrate_speech`` fills another on click.
    """
    started = time.perf_counter()
    user_id = str(payload.get("user_id") or "").strip()
    project_id = str(payload.get("project_id") or "").strip()
    query = str(payload.get("query") or "").strip()
    scope = str(payload.get("scope") or "hybrid").strip().lower()
    if scope not in SCOPES:
        return {"ok": False, "error": f"unknown scope '{scope}'"}
    if not user_id or not project_id:
        return {"ok": False, "error": "user_id and project_id are required"}
    if scope in {"speech", "hybrid", "slice"} and not query:
        return {"ok": False, "error": "query is required for this scope"}
    agent_ids = _string_list(payload.get("agent_ids"))
    speech_ids = _string_list(payload.get("speech_ids"))
    if scope in {"slice", "agent"} and not agent_ids and not speech_ids:
        return {"ok": False,
                "error": "agent_ids (or explicit speech_ids) are required"}
    mode = str(payload.get("mode") or "any").strip().lower()
    if mode not in {"all", "any"}:
        return {"ok": False, "error": "mode must be 'all' or 'any'"}
    concept_labels = _workbench_concept_labels(query, mode)
    analyze_speech_ids = set(_string_list(payload.get("analyze_speech_ids")))
    limit = _int_value(payload.get("limit"), _DEFAULT_LIMIT, 1, _MAX_LIMIT)
    offset = _int_value(payload.get("offset"), 0, 0, 500)
    top_k = _int_value(payload.get("top_k"), _DEFAULT_TOP_K, 1, _MAX_TOP_K)
    analyze = bool(payload.get("analyze", True))
    filters = _filters(payload)
    query_terms = _query_terms(query)
    logger.info(
        "workbench request user=%s project=%s scope=%s mode=%s query=%r "
        "agents=%d speech_ids=%d filters=%s limit=%d offset=%d top_k=%d "
        "analyze=%s",
        user_id, project_id, scope, mode, query, len(agent_ids),
        len(speech_ids), filters, limit, offset, top_k, analyze)
    # FTS retrieval expands the query through the curated concept index. The
    # expanded terms are the retrieval basis, so they are also the terms the
    # fetched transcript marks; Qdrant-only items keep the raw query terms.
    fts_terms: Tuple[str, ...] = query_terms
    concept_groups: List[List[str]] = []
    query_breakdown: List[Dict[str, Any]] = []
    warnings: List[str] = []
    items: List[Dict[str, Any]] = []
    source_counts: Dict[str, int] = {"fts": 0, "qdrant": 0}

    if speech_ids:
        with CorpusCatalog() as catalog:
            items = _catalog_items(
                speech_ids, query_terms=query_terms, catalog=catalog)
        source_counts["fts"] += len(items)
    elif scope == "agent":
        items, agent_warnings = _agent_catalog_items(
            agent_ids, user_id=user_id, query_terms=query_terms,
            limit=limit, offset=offset, filters=filters)
        warnings.extend(agent_warnings)
        source_counts["fts"] += len(items)
        if not items and query:
            qdrant_items, qdrant_warnings = _qdrant_items(
                agent_ids, user_id=user_id, query=query, top_k=top_k)
            warnings.extend(qdrant_warnings)
            if mode == "all":
                groups = _concept_term_groups(
                    concept_labels or [query], query, user_id=user_id)
                qdrant_items = [
                    item for item in qdrant_items
                    if _matches_all_concepts(
                        str(item.get("text") or ""), groups)
                ]
            items = qdrant_items
            source_counts["qdrant"] += len(qdrant_items)
            logger.info(
                "workbench agent-scope qdrant agents=%d items=%d "
                "warnings=%d",
                len(agent_ids), len(qdrant_items), len(qdrant_warnings))
    else:
        if scope in {"speech", "hybrid"}:
            search = search_speeches({
                "user_id": user_id,
                "project_id": project_id,
                "query": query,
                "concepts": concept_labels or [query],
                "mode": mode,
                "filters": payload.get("filters") or {},
                "limit": limit,
                "offset": offset,
            })
            if not search.get("ok"):
                detail = str(search.get("error") or "FTS search failed")
                warnings.append(detail)
                logger.warning("workbench FTS stage failed: %s", detail)
            else:
                query_breakdown = [{
                    "id": str(concept.get("id") or ""),
                    "label": str(
                        concept.get("label") or concept.get("id") or ""),
                    "terms": [
                        str(term).strip()
                        for term in (concept.get("terms") or [])
                        if str(term).strip()
                    ],
                    "count": int(concept.get("count") or 0),
                } for concept in (search.get("concepts") or [])]
                concept_groups = [
                    [
                        fold_text(term)
                        for term in concept["terms"]
                        if term
                    ]
                    for concept in query_breakdown
                    if concept["terms"]
                ]
                concept_terms = [
                    term
                    for concept in query_breakdown
                    for term in concept["terms"]
                ]
                if concept_terms:
                    fts_terms = tuple(dict.fromkeys(concept_terms))
                hits = search.get("results") or []
                hit_by_id = {
                    str(hit.get("speech_id")): hit for hit in hits
                    if hit.get("speech_id")
                }
                with CorpusCatalog() as catalog:
                    fts_items = _catalog_items(
                        list(hit_by_id), query_terms=fts_terms,
                        catalog=catalog, hits_by_id=hit_by_id)
                items.extend(fts_items)
                source_counts["fts"] += len(fts_items)
                logger.info(
                    "workbench FTS concepts=%s hits=%d expanded_terms=%d "
                    "items=%d",
                    [group["label"] for group in query_breakdown],
                    len(hits), len(fts_terms), len(fts_items))
        if scope in {"slice", "hybrid"} and agent_ids:
            qdrant_items, qdrant_warnings = _qdrant_items(
                agent_ids, user_id=user_id, query=query, top_k=top_k)
            warnings.extend(qdrant_warnings)
            if mode == "all" and query:
                if not concept_groups:
                    concept_groups = _concept_term_groups(
                        concept_labels or [query], query, user_id=user_id)
                qdrant_items = [
                    item for item in qdrant_items
                    if _matches_all_concepts(
                        str(item.get("text") or ""), concept_groups)
                ]
            items.extend(qdrant_items)
            source_counts["qdrant"] += len(qdrant_items)
            logger.info(
                "workbench qdrant agents=%d items=%d warnings=%d",
                len(agent_ids), len(qdrant_items), len(qdrant_warnings))

    merged = _merge_items(items)
    merged.sort(key=lambda item: (
        -float(item.get("score") or 0.0),
        -len(str(item.get("text") or "")),
        str(item.get("speech_id") or ""),
    ))
    merged = merged[:limit]
    if not merged:
        logger.warning(
            "workbench no results scope=%s source_counts=%s warnings=%s "
            "elapsed_ms=%d",
            scope, source_counts, warnings,
            int((time.perf_counter() - started) * 1000))
        return {
            "ok": False,
            "error": "No speech or persona-memory slice matched this request.",
            "warnings": warnings,
            "scope": scope,
            "query": query,
            "generated_at": _now(),
        }

    active_id = str(payload.get("active_speech_id") or "").strip()
    active_item = next(
        (item for item in merged if item["speech_id"] == active_id), None)
    if active_item is None:
        active_item = merged[0]
    active_id = active_item["speech_id"]

    bundle: Optional[NlpAnalysisBundle] = None
    analyzed_ids: List[str] = []
    if analyze:
        analysis_items = [{
            "speech_id": item["speech_id"],
            "speaker_id": item["speaker"].get("id", ""),
            "speaker_name": item["speaker"].get("name", ""),
            "session_date": item["session"].get("date", ""),
            "session_title": item["session"].get("title", ""),
            "text": item.get("text", ""),
            "metadata": item.get("metadata") or {},
            "agent_id": item.get("agent_id", ""),
        } for item in merged]
        if analyze_speech_ids:
            selected = [
                item for item in analysis_items
                if item["speech_id"] in analyze_speech_ids
            ]
            if not selected:
                selected = [
                    item for item in analysis_items
                    if item["speech_id"] == active_id
                ]
            analysis_items = selected or analysis_items[:1]
        analyzed_ids = [item["speech_id"] for item in analysis_items]
        bundle = analyse_items(
            analysis_items, scope=scope, query=query, user_id=user_id,
            agent_ids=agent_ids)
        warnings = list(dict.fromkeys(warnings + bundle.warnings))[:12]
    counts = _entity_counts(bundle)
    summaries = [
        _speech_summary(
            item, bundle=bundle, active_speech_id=active_id, counts=counts)
        for item in merged
    ]
    active_terms = tuple(
        active_item.get("query_terms") or query_terms)
    active = _active_speech(active_item, bundle, active_terms)
    summaries_next = [
        {**row, "has_full_text": row["speech_id"] == active_id}
        for row in summaries
    ]
    if not query_breakdown and query_terms:
        query_breakdown = [{
            "id": "query",
            "label": "Query terms",
            "terms": list(query_terms),
            "count": len(merged),
        }]
    logger.info(
        "workbench results=%d sources=%s elapsed_ms=%d analyze=%s "
        "warnings=%d",
        len(merged), source_counts,
        int((time.perf_counter() - started) * 1000), analyze,
        len(warnings))
    return {
        "ok": True,
        "query": query,
        "scope": scope,
        "generated_at": _now(),
        "engine": bundle.engine if bundle is not None else "none",
        "analysis_enabled": analyze,
        "match_mode": mode,
        "analyzed_speech_ids": analyzed_ids,
        "highlight_terms": list(active_terms),
        "query_breakdown": query_breakdown,
        "retrieval": {
            "source": "+".join(
                name for name, count in source_counts.items() if count)
                or "empty",
            "source_counts": source_counts,
            "elapsed_ms": int((time.perf_counter() - started) * 1000),
            "total": len(merged),
            "returned": len(merged),
            "speeches": summaries_next,
        },
        "active_speech_id": active_id,
        "active_speech": active,
        "stylometry": (
            [row.model_dump() for row in bundle.stylometry]
            if bundle is not None else []),
        "entities": (
            [span.model_dump() for span in bundle.entities]
            if bundle is not None else []),
        "entity_table": (
            [row.model_dump() for row in bundle.entity_table]
            if bundle is not None else []),
        "summary_counts": {
            "speeches": len(merged),
            "speakers": len({
                row["speaker"].get("id") or row["speaker"].get("name")
                for row in summaries if row.get("speaker")
            }),
            "entities_by_type": _entity_totals(counts),
            "metrics": len(bundle.stylometry) if bundle is not None else 0,
        },
        "warnings": warnings,
    }


def hydrate_speech(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Load one summary's full transcript, with or without the NLP pass."""
    user_id = str(payload.get("user_id") or "").strip()
    project_id = str(payload.get("project_id") or "").strip()
    speech_id = str(payload.get("speech_id") or "").strip()
    query = str(payload.get("query") or "").strip()
    agent_id = str(payload.get("agent_id") or "").strip()
    if not user_id or not project_id or not speech_id:
        return {"ok": False, "error": "user_id, project_id and speech_id are required"}
    requested_terms = payload.get("terms")
    if isinstance(requested_terms, list) and requested_terms:
        highlight_terms = tuple(
            str(term).strip() for term in requested_terms
            if str(term).strip())
    else:
        highlight_terms = _query_terms(query)
    analyze = bool(payload.get("analyze", True))
    with CorpusCatalog() as catalog:
        speech = catalog.full_speech(speech_id)
    if speech:
        rows = speech.get("chunks") or []
        if rows:
            text = str(speech.get("full_text") or "")
            spans = (extract_entities(text, speech_id=speech_id)
                     if analyze else [])
            highlights = highlight_ranges(text, highlight_terms)
            return {
                "ok": True,
                "active_speech": {
                    "speech_id": speech_id,
                    "speaker": _speaker_payload(rows[0]),
                    "session": _session_payload(rows[0]),
                    "chamber": str(rows[0].get("chamber") or ""),
                    "source_url": str(rows[0].get("source_url") or ""),
                    "text": text,
                    "html": render_annotated_html(text, spans, highlights),
                    "query_highlights": highlights,
                    "entities": [span.model_dump() for span in spans],
                    "char_count": len(text),
                },
            }
    if agent_id and query:
        context = search_memory(
            user_id=user_id, agent_id=agent_id, query=query, top_k=10)
        for chunk in context.chunks:
            if _chunk_speech_id(chunk) != speech_id:
                continue
            spans = (extract_entities(chunk.text, speech_id=speech_id)
                     if analyze else [])
            highlights = highlight_ranges(chunk.text, highlight_terms)
            return {
                "ok": True,
                "active_speech": {
                    "speech_id": speech_id,
                    "speaker": {"id": agent_id, "name": agent_id},
                    "session": {"date": "", "title": chunk.topic},
                    "chamber": str(chunk.metadata.get("chamber") or ""),
                    "source_url": str(
                        chunk.metadata.get("source_url") or ""),
                    "text": chunk.text,
                    "html": render_annotated_html(
                        chunk.text, spans, highlights),
                    "query_highlights": highlights,
                    "entities": [span.model_dump() for span in spans],
                    "char_count": len(chunk.text),
                },
            }
    return {"ok": False, "error": "The speech could not be hydrated."}


_ODT_MIME = "application/vnd.oasis.opendocument.text"


def _odt_paragraphs(text: str) -> List[str]:
    """Split the record into readable paragraphs without losing text."""
    paragraphs = [
        part.strip()
        for part in re.split(r"\n\s*\n", str(text or ""))
        if part.strip()
    ]
    if not paragraphs:
        return [""]
    return paragraphs


def _odt_document(
    *, title: str, metadata_lines: Sequence[str], body: str,
) -> bytes:
    """Build a minimal valid ODT (OpenDocument Text) package."""
    head = "".join(
        f'<text:p text:style-name="Citation">{xml_escape(line)}</text:p>'
        for line in metadata_lines if line
    )
    paragraphs = "".join(
        f"<text:p>{xml_escape(paragraph)}</text:p>"
        for paragraph in _odt_paragraphs(body)
    )
    content = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<office:document-content '
        'xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" '
        'xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0" '
        'xmlns:style="urn:oasis:names:tc:opendocument:xmlns:style:1.0" '
        'xmlns:fo="urn:oasis:names:tc:opendocument:xmlns:xsl-fo-compatible:1.0" '
        'office:version="1.3">'
        '<office:automatic-styles/>'
        '<office:body><office:text>'
        f'<text:h text:style-name="Title" text:outline-level="1">'
        f'{xml_escape(title)}</text:h>'
        f'{head}'
        '<text:p text:style-name="Citation">'
        '— complete parliamentary record —</text:p>'
        f'{paragraphs}'
        '</office:text></office:body>'
        '</office:document-content>'
    )
    styles = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<office:document-styles '
        'xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" '
        'xmlns:style="urn:oasis:names:tc:opendocument:xmlns:style:1.0" '
        'xmlns:fo="urn:oasis:names:tc:opendocument:xmlns:xsl-fo-compatible:1.0" '
        'office:version="1.3">'
        '<office:styles>'
        '<style:default-style style:family="paragraph">'
        '<style:text-properties fo:font-family="Liberation Serif" '
        'fo:font-size="11pt"/></style:default-style>'
        '<style:style style:name="Title" style:family="paragraph">'
        '<style:text-properties fo:font-size="18pt" '
        'fo:font-weight="bold"/></style:style>'
        '<style:style style:name="Citation" style:family="paragraph">'
        '<style:text-properties fo:font-size="9pt" fo:color="#555555"/>'
        '</style:style>'
        '</office:styles>'
        '</office:document-styles>'
    )
    meta = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<office:document-meta '
        'xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" '
        'xmlns:meta="urn:oasis:names:tc:opendocument:xmlns:meta:1.0" '
        'xmlns:dc="http://purl.org/dc/elements/1.1/" '
        'office:version="1.3">'
        '<office:meta>'
        f'<dc:title>{xml_escape(title)}</dc:title>'
        '<dc:creator>Talos Studio</dc:creator>'
        f'<meta:creation-date>{datetime.now(timezone.utc).isoformat()}</meta:creation-date>'
        '</office:meta>'
        '</office:document-meta>'
    )
    manifest = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<manifest:manifest '
        'xmlns:manifest="urn:oasis:names:tc:opendocument:xmlns:manifest:1.0" '
        'manifest:version="1.3">'
        f'<manifest:file-entry manifest:full-path="/" '
        f'manifest:media-type="{_ODT_MIME}"/>'
        '<manifest:file-entry manifest:full-path="content.xml" '
        'manifest:media-type="text/xml"/>'
        '<manifest:file-entry manifest:full-path="styles.xml" '
        'manifest:media-type="text/xml"/>'
        '<manifest:file-entry manifest:full-path="meta.xml" '
        'manifest:media-type="text/xml"/>'
        '</manifest:manifest>'
    )
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        # ODF requires the mimetype entry first and uncompressed.
        archive.writestr(
            "mimetype", _ODT_MIME, compress_type=zipfile.ZIP_STORED)
        archive.writestr(
            "content.xml", content, compress_type=zipfile.ZIP_DEFLATED)
        archive.writestr(
            "styles.xml", styles, compress_type=zipfile.ZIP_DEFLATED)
        archive.writestr(
            "meta.xml", meta, compress_type=zipfile.ZIP_DEFLATED)
        archive.writestr(
            "META-INF/manifest.xml", manifest,
            compress_type=zipfile.ZIP_DEFLATED)
    return buffer.getvalue()


def export_speech_odt(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Return the complete parliamentary record as an ODT document.

    The record title comes from the catalogue session/debate metadata, so the
    exported document states which complete deliberation the speech belongs
    to, in addition to speaker, date, chamber and source URL.
    """
    hydrated = hydrate_speech({**payload, "analyze": False})
    if not hydrated.get("ok"):
        return hydrated
    speech = hydrated.get("active_speech") or {}
    speaker = speech.get("speaker") or {}
    session = speech.get("session") or {}
    record_title = str(session.get("title") or "Parliamentary record")
    title = f"{speaker.get('name') or 'Speech'} — {record_title}"
    metadata_lines = [
        f"Speaker: {speaker.get('name') or 'Unknown speaker'}",
        f"Record: {record_title}",
        f"Record id: {session.get('id') or ''}",
        f"Sitting date: {session.get('date') or ''}",
        f"Chamber: {speech.get('chamber') or ''}",
        f"Source: {speech.get('source_url') or session.get('url') or ''}",
    ]
    content = _odt_document(
        title=title,
        metadata_lines=metadata_lines,
        body=str(speech.get("text") or ""),
    )
    safe_id = re.sub(
        r"[^A-Za-z0-9._-]+", "_",
        str(speech.get("speech_id") or "speech"))
    return {
        "ok": True,
        "content": content,
        "media_type": _ODT_MIME,
        "filename": f"talos-record-{safe_id}.odt",
    }


def _entity_totals(counts: Dict[str, Dict[str, int]]) -> Dict[str, int]:
    totals: Dict[str, int] = {}
    for bucket in counts.values():
        for label, value in bucket.items():
            totals[label] = totals.get(label, 0) + value
    return totals


def _now() -> str:
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
