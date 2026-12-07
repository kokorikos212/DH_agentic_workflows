"""Query orchestration for the parliamentary corpus search.

Phase 1 is intentionally lexical and deterministic: FTS5 ranks passages,
concepts are expanded from the curated Greek dictionary, and results are
grouped by speech. The API shape is the same one the frontend already
expects, so a later dense index can be fused in behind this module without
changing the UI contract.
"""

from __future__ import annotations

import logging
import time
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence

from .catalog import (
    CorpusCatalog,
    SearchFilters,
    SearchIndexError,
)
from .concepts import Concept, resolve_concepts
from .text import highlight_ranges, make_snippet, tokens

_GREEK_STOPWORDS = frozenset({
    "και", "να", "το", "τη", "της", "των", "στο", "στη", "στην", "για",
    "με", "απο", "που", "ειναι", "ως", "σε", "τα", "ο", "η", "οι", "δε",
    "δεν", "μια", "ενα", "ενω", "αλλα", "ομως", "οπως", "αυτο", "αυτη",
    "αυτοι", "αυτα", "προς", "κατα", "μετα", "χωρις", "οτι", "αν", "θα",
    "εχει", "εχουν", "ηταν", "κανει", "κανουν", "πολυ", "ολα", "ολο",
    "ολες", "ολων", "απο", "καθε", "τι", "ποιο", "ποια", "πρεπει",
})

logger = logging.getLogger("talos.search")


def _requests_filters(payload: Dict[str, Any]) -> SearchFilters:
    raw = payload.get("filters")
    if not isinstance(raw, dict):
        raw = {}
    year: Optional[int] = None
    try:
        if raw.get("year") not in (None, ""):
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


def _int_value(payload: Dict[str, Any], name: str, default: int,
               minimum: int, maximum: int) -> int:
    try:
        value = int(payload.get(name, default))
    except (TypeError, ValueError):
        value = default
    return max(minimum, min(maximum, value))


def _hit_payload(row: Dict[str, Any], concepts: Sequence[str],
                 snippets: List[Dict[str, Any]], score: float,
                 char_count: int) -> Dict[str, Any]:
    return {
        "speech_id": str(row.get("speech_id") or ""),
        "speaker": {
            "id": str(row.get("speaker_id") or ""),
            "name": str(row.get("speaker_name") or "Άγνωστος ομιλητής"),
            "role": str(row.get("speaker_role") or ""),
            "party": str(row.get("party_label")
                         or row.get("speaker_party") or ""),
            "party_id": str(row.get("party_id") or ""),
        },
        "session": {
            "id": str(row.get("session_id") or ""),
            "title": str(row.get("session_title") or ""),
            "date": str(row.get("session_date") or ""),
            "year": row.get("year"),
            "url": str(row.get("source_url") or ""),
        },
        "snippets": snippets,
        "score": round(float(score), 3),
        "coverage": list(concepts),
        "source_url": str(row.get("source_url") or ""),
        "chamber": str(row.get("chamber") or "Hellenic Parliament"),
        "is_presiding": bool(row.get("is_presiding")),
        "char_count": int(char_count or 0),
    }


def search_speeches(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Search the corpus and return speech-level hits."""
    started = time.perf_counter()
    query = str(payload.get("query") or "").strip()
    if len(query) > 4000:
        return {"ok": False, "error": "The search query is too long."}
    requested = payload.get("concepts")
    labels = [str(item) for item in requested] if isinstance(requested, list) else []
    concepts = resolve_concepts(
        labels, query, user_id=str(payload.get("user_id") or ""))
    if not concepts:
        return {"ok": False, "error": "Enter a topic or concept to search."}
    mode = str(payload.get("mode") or "any").strip().lower()
    if mode not in {"all", "any"}:
        return {"ok": False, "error": "mode must be 'all' or 'any'."}
    limit = _int_value(payload, "limit", 20, 1, 50)
    offset = _int_value(payload, "offset", 0, 0, 500)
    filters = _requests_filters(payload)
    similar_to = str(payload.get("similar_to") or "").strip()
    if similar_to:
        return similar_speeches(payload)

    logger.info(
        "corpus search query=%r concepts=%s mode=%s filters=%s "
        "limit=%d offset=%d",
        query, [concept.id for concept in concepts], mode, filters,
        limit, offset)

    try:
        with CorpusCatalog() as catalog:
            status = catalog.status()
            if not status.get("ready"):
                detail = status.get(
                    "error",
                    "The corpus search index is not built. Run "
                    "scripts/build_parliament_search_index.py.")
                logger.warning("corpus search unavailable: %s", detail)
                return {"ok": False, "error": detail}
            concepts_for_counts = concepts
            id_sets = {
                concept.id: catalog.speech_ids(concept, filters)
                for concept in concepts_for_counts
            }
            counts = {
                concept.label: len(id_sets[concept.id])
                for concept in concepts
            }
            total_matches = (
                len(set.intersection(*id_sets.values()))
                if mode == "all"
                else len(set.union(*id_sets.values()))
            )
            if len(concepts) > 1:
                all_ids = set.intersection(*id_sets.values())
                counts["Both"] = len(all_ids)
                counts["Total"] = len(set.union(*id_sets.values()))

            logger.info(
                "corpus index ready: chunks=%s speeches=%s "
                "concept_counts=%s total=%d",
                status.get("chunk_count"), status.get("speech_count"),
                counts, total_matches)

            candidate_limit = min(
                400, max(140, (limit + offset) * 8, 120 * len(concepts)))
            if mode == "all":
                eligible = set.intersection(*id_sets.values()) if id_sets else set()
                if eligible:
                    rows_by_concept = {
                        concept.id: catalog.best_chunks_for(
                            concept, filters, eligible)
                        for concept in concepts
                    }
                else:
                    rows_by_concept = {concept.id: [] for concept in concepts}
            else:
                rows_by_concept = {
                    concept.id: catalog.search_concept(
                        concept, filters, limit=candidate_limit)
                    for concept in concepts
                }
            entries: Dict[str, Dict[str, Any]] = {}
            for concept in concepts:
                for rank, row in enumerate(rows_by_concept[concept.id], start=1):
                    speech_id = str(row.get("speech_id") or "")
                    if not speech_id:
                        continue
                    entry = entries.setdefault(speech_id, {
                        "row": row,
                        "chunks": {},
                        "rrf": 0.0,
                        "coverage": set(),
                    })
                    if concept.id in entry["chunks"]:
                        continue
                    entry["coverage"].add(concept.id)
                    entry["chunks"][concept.id] = row
                    entry["rrf"] += 1.0 / (60.0 + rank)

            wanted = {concept.id for concept in concepts}
            filtered: List[Dict[str, Any]] = []
            for entry in entries.values():
                coverage = entry["coverage"]
                if mode == "all" and not wanted.issubset(coverage):
                    continue
                if mode == "any" and not coverage:
                    continue
                filtered.append(entry)
            filtered.sort(
                key=lambda entry: str(entry["row"].get("session_date") or ""),
                reverse=True,
            )
            filtered.sort(
                key=lambda entry: (
                    -entry["rrf"],
                    -len(entry["coverage"]),
                ),
            )
            page = filtered[offset:offset + limit]
            max_rrf = max((entry["rrf"] for entry in filtered), default=1.0)
            results: List[Dict[str, Any]] = []
            for entry in page:
                row = entry["row"]
                concept_rows = entry["chunks"]
                ordered_concepts = [
                    concept for concept in concepts
                    if concept.id in concept_rows
                ]
                snippets: List[Dict[str, Any]] = []
                char_count = 0
                for concept in ordered_concepts:
                    chunk = concept_rows[concept.id]
                    text = str(chunk.get("text") or "")
                    snippet, highlights = make_snippet(
                        text, concept.query_terms)
                    snippets.append({
                        "concept": concept.label,
                        "text": snippet,
                        "highlights": highlights,
                    })
                    char_count = max(
                        char_count, int(chunk.get("char_end") or 0))
                results.append(_hit_payload(
                    row,
                    [concept.id for concept in ordered_concepts],
                    snippets,
                    entry["rrf"] / max_rrf if max_rrf else 0.0,
                    char_count,
                ))
            concept_payload = [
                {
                    "id": concept.id,
                    "label": concept.label,
                    "terms": [term.rstrip("*") for term in concept.query_terms],
                    "count": counts.get(concept.label, 0),
                }
                for concept in concepts
            ]
            elapsed = int((time.perf_counter() - started) * 1000)
            logger.info(
                "corpus search returned=%d total=%d in %d ms",
                len(results), total_matches, elapsed)
            return {
                "ok": True,
                "query": query,
                "concepts": concept_payload,
                "mode": mode,
                "counts": counts,
                "results": results,
                "total": total_matches,
                "limit": limit,
                "offset": offset,
                "elapsed_ms": elapsed,
                "index": {
                    "ready": True,
                    "chunk_count": status.get("chunk_count"),
                    "speech_count": status.get("speech_count"),
                    "party_chunk_count": status.get("party_chunk_count"),
                    "party_speech_count": status.get("party_speech_count"),
                    "party_coverage": status.get("party_coverage"),
                    "europarl_row_count": status.get(
                        "europarl_row_count", 0),
                    "europarl_chunk_count": status.get(
                        "europarl_chunk_count", 0),
                    "europarl_speech_count": status.get(
                        "europarl_speech_count", 0),
                    "chambers": status.get("chambers", []),
                    "model": status.get("model"),
                    "coverage": status.get("coverage"),
                    "built_at": status.get("built_at"),
                },
                "facets": catalog.facets(filters),
                "preview": False,
            }
    except (SearchIndexError, OSError, ValueError) as exc:
        logger.warning("corpus search failed: %s", exc)
        return {"ok": False, "error": str(exc)}


def _similar_query(full_text: str) -> str:
    counts = Counter(
        token for token in tokens(full_text)
        if len(token) >= 4 and token not in _GREEK_STOPWORDS
    )
    ranked = [token for token, _ in counts.most_common(14)]
    return " ".join(ranked)


def similar_speeches(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Lexical 'more like this' for one selected speech."""
    speech_id = str(payload.get("similar_to") or "").strip()
    if not speech_id:
        return {"ok": False, "error": "similar_to is required."}
    try:
        with CorpusCatalog() as catalog:
            detail = catalog.full_speech(speech_id)
    except (SearchIndexError, OSError, ValueError) as exc:
        return {"ok": False, "error": str(exc)}
    if not detail:
        return {"ok": False, "error": "The selected speech was not found."}
    text = str(detail.get("full_text") or "")
    pseudo = _similar_query(text)
    if not pseudo:
        return {"ok": False, "error": "The selected speech has no searchable text."}
    next_payload = dict(payload)
    next_payload.pop("similar_to", None)
    next_payload["query"] = pseudo
    next_payload["concepts"] = [pseudo]
    next_payload["mode"] = "any"
    response = search_speeches(next_payload)
    if not response.get("ok"):
        return response
    response["query"] = "Similar speeches"
    response["similar_to"] = speech_id
    response["results"] = [
        hit for hit in response.get("results", [])
        if hit.get("speech_id") != speech_id
    ]
    return response


def speech_detail(speech_id: str,
                  terms: Sequence[str] = ()) -> Dict[str, Any]:
    """Return the full selected speech plus surrounding turns."""
    try:
        with CorpusCatalog() as catalog:
            detail = catalog.full_speech(speech_id)
    except (SearchIndexError, OSError, ValueError) as exc:
        return {"ok": False, "error": str(exc)}
    if not detail:
        return {"ok": False, "error": "The selected speech was not found."}
    rows = detail.get("chunks") or []
    first = rows[0] if rows else {}
    full_text = str(detail.get("full_text") or "")
    full_highlights: List[Dict[str, int]] = []
    if full_text and terms:
        full_highlights = highlight_ranges(
            full_text, tuple(str(term) for term in terms))
    snippets = []
    for row in rows[:3]:
        snippet, highlights = make_snippet(str(row.get("text") or ""), ())
        snippets.append({
            "concept": "",
            "text": snippet,
            "highlights": highlights,
        })
    return {
        "ok": True,
        "speech_id": speech_id,
        "speaker": {
            "id": str(first.get("speaker_id") or ""),
            "name": str(first.get("speaker_name") or "Άγνωστος ομιλητής"),
            "role": str(first.get("speaker_role") or ""),
            "party": str(first.get("party_label")
                         or first.get("speaker_party") or ""),
            "party_id": str(first.get("party_id") or ""),
        },
        "session": {
            "id": str(first.get("session_id") or ""),
            "title": str(first.get("session_title") or ""),
            "date": str(first.get("session_date") or ""),
            "year": first.get("year"),
            "url": str(first.get("source_url") or ""),
        },
        "snippets": snippets,
        "full_text": full_text,
        "highlights": full_highlights,
        "context_before": detail.get("context_before") or [],
        "context_after": detail.get("context_after") or [],
        "source_url": str(first.get("source_url") or ""),
        "chamber": str(first.get("chamber") or "Hellenic Parliament"),
        "is_presiding": bool(first.get("is_presiding")),
        "char_count": len(full_text),
    }


def search_status() -> Dict[str, Any]:
    try:
        with CorpusCatalog() as catalog:
            status = catalog.status()
    except (SearchIndexError, OSError, ValueError) as exc:
        return {"ok": False, "error": str(exc), "ready": False}
    status["ok"] = bool(status.get("ready"))
    return status


def search_facets(payload: Dict[str, Any]) -> Dict[str, Any]:
    filters = _requests_filters(payload)
    try:
        with CorpusCatalog() as catalog:
            return {"ok": True, "facets": catalog.facets(filters)}
    except (SearchIndexError, OSError, ValueError) as exc:
        return {"ok": False, "error": str(exc)}
