"""Year-window discovery for the plenary archive.

The archive exposes 10 rows per page with a ``pageNo`` pager and reports the
total in the results header. We scan one calendar year at a time in ascending
order: year windows are small (well under the 50-row parser cap), new
sittings appear at the tail, and a failed year can be resumed without
restarting a 650-page sweep.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

from ..sessions import PlenarySessionClient
from .models import SessionRef, utc_now
from .state import CorpusPaths, load_catalog, save_catalog


class DiscoveryError(RuntimeError):
    """The archive returned a results page that could not be reconciled."""


@dataclass
class RateLimiter:
    """A simple serial request throttle measured in requests per second."""

    rps: float = 0.5

    def __post_init__(self) -> None:
        self._interval = 0.0 if self.rps <= 0 else 1.0 / self.rps
        self._last = 0.0

    def wait(self) -> None:
        if self._interval <= 0:
            return
        now = time.monotonic()
        remaining = self._interval - (now - self._last)
        if remaining > 0:
            time.sleep(remaining)
        self._last = time.monotonic()


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _parse_timestamp(value: str) -> Optional[datetime]:
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def year_is_fresh(record: Dict[str, Any], *, max_age_days: int,
                  now: datetime) -> bool:
    """Whether a previous successful year scan is still inside its TTL."""
    if record.get("status") != "ok":
        return False
    scanned = _parse_timestamp(str(record.get("last_scanned_at") or ""))
    if scanned is None:
        return False
    return now - scanned <= timedelta(days=max(0, max_age_days))


def _coverage(refs: Iterable[SessionRef]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for ref in refs:
        formats = {candidate.format for candidate in ref.candidates}
        for fmt in formats:
            counts[fmt] = counts.get(fmt, 0) + 1
        if not formats:
            counts["none"] = counts.get("none", 0) + 1
    return dict(sorted(counts.items()))


def discover_year(
    client: PlenarySessionClient,
    year: int,
    *,
    refresh: str = "auto",
    max_age_days: int = 30,
    throttle: Optional[RateLimiter] = None,
    now: Optional[datetime] = None,
    previous: Optional[Dict[str, Any]] = None,
    on_event: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    """Discover every sitting in ``year``.

    Returns a report containing ``refs`` and per-year statistics. No disk
    writes happen here; the caller decides whether this is a dry run.
    """
    current = now or _now()
    previous = previous or {}
    if refresh not in ("auto", "always", "never"):
        raise ValueError("refresh must be 'auto', 'always' or 'never'")
    if refresh == "never" and previous.get("status") == "ok":
        return {
            "year": year,
            "skipped": True,
            "refs": [],
            "stats": dict(previous),
        }
    if (refresh == "auto" and year < current.year
            and year_is_fresh(previous, max_age_days=max_age_days,
                              now=current)):
        return {
            "year": year,
            "skipped": True,
            "refs": [],
            "stats": dict(previous),
        }

    date_from = f"01/01/{year}"
    if year < current.year:
        date_to = f"31/12/{year}"
    else:
        date_to = current.strftime("%d/%m/%Y")

    page = 1
    refs: List[SessionRef] = []
    seen: set[str] = set()
    pages_reported: Optional[int] = None
    total_reported: Optional[int] = None
    search_url = ""
    while page <= 10_000:
        if throttle is not None:
            throttle.wait()
        result = client.search_sessions_page(
            date_from=date_from, date_to=date_to, page=page,
            max_results=50, deep_scrape=False, sort_direction="asc")
        search_url = result.search_url or search_url
        if result.total_reported is not None:
            total_reported = result.total_reported
        if result.pages_reported is not None:
            pages_reported = result.pages_reported
        if not result.records and page == 1 and (total_reported or 0) > 0:
            raise DiscoveryError(
                f"{year}: the archive reported {total_reported} sittings "
                "but returned no parsable rows")
        for record in result.records:
            ref = SessionRef.from_record(record)
            if not ref.session_id or ref.session_id in seen:
                continue
            seen.add(ref.session_id)
            refs.append(ref)
        if pages_reported is not None:
            if page >= pages_reported:
                break
        elif not result.records:
            break
        page += 1

    refs.sort(key=lambda item: (item.session_date, item.session_id))
    stats = {
        "year": year,
        "date_from": date_from,
        "date_to": date_to,
        "total_reported": total_reported,
        "pages_reported": pages_reported,
        "pages_scanned": page,
        "parsed_count": len(refs),
        "unique_ids": len(seen),
        "missing_rows": (
            max(0, total_reported - len(refs))
            if total_reported is not None else None),
        "sessions_with_format": _coverage(refs),
        "status": "ok",
        "last_scanned_at": utc_now(),
        "search_url": search_url,
    }
    if on_event:
        on_event({"phase": "discovery", "year": year, **stats})
    return {"year": year, "skipped": False, "refs": refs, "stats": stats}


def discover_range(
    client: PlenarySessionClient,
    from_year: int,
    to_year: int,
    *,
    refresh: str = "auto",
    max_age_days: int = 30,
    throttle: Optional[RateLimiter] = None,
    previous_years: Optional[Dict[str, Dict[str, Any]]] = None,
    on_event: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    """Discover a contiguous year range and return refs plus per-year stats."""
    if from_year > to_year:
        raise ValueError("from_year must not be after to_year")
    previous_years = previous_years or {}
    all_refs: Dict[str, SessionRef] = {}
    stats: Dict[str, Dict[str, Any]] = {}
    for year in range(int(from_year), int(to_year) + 1):
        report = discover_year(
            client, year, refresh=refresh, max_age_days=max_age_days,
            throttle=throttle, previous=previous_years.get(str(year)),
            on_event=on_event)
        year_stats = dict(report["stats"])
        year_stats["skipped"] = bool(report["skipped"])
        stats[str(year)] = year_stats
        for ref in report["refs"]:
            existing = all_refs.get(ref.session_id)
            if existing is None:
                all_refs[ref.session_id] = ref
            else:
                _merge_ref(existing, ref)
    refs = sorted(all_refs.values(),
                  key=lambda item: (item.session_date, item.session_id))
    return {
        "refs": refs,
        "years": stats,
        "totals": {
            "sessions": len(refs),
            "years": len(stats),
            "missing_rows": sum(
                int(item.get("missing_rows") or 0)
                for item in stats.values()),
        },
    }


def _merge_ref(existing: SessionRef, incoming: SessionRef) -> None:
    known = {(candidate.format, candidate.url)
             for candidate in existing.candidates}
    for candidate in incoming.candidates:
        if (candidate.format, candidate.url) not in known:
            existing.candidates.append(candidate)
            known.add((candidate.format, candidate.url))
    for attribute in (
            "session_title", "session_details_url", "period", "series",
            "session_number", "description", "broadcast_video_url"):
        if not getattr(existing, attribute, ""):
            setattr(existing, attribute, getattr(incoming, attribute, ""))


def merge_catalog(
    catalog: Dict[str, Dict[str, Any]],
    refs: Sequence[SessionRef],
    *,
    now: Optional[str] = None,
) -> Dict[str, int]:
    """Upsert discovered refs into the catalog, preserving first-seen times."""
    timestamp = now or utc_now()
    added = 0
    updated = 0
    for ref in refs:
        payload = ref.to_dict()
        existing = catalog.get(ref.session_id)
        if existing is None:
            payload["first_seen_at"] = timestamp
            payload["last_seen_at"] = timestamp
            payload["status"] = "discovered"
            catalog[ref.session_id] = payload
            added += 1
            continue
        known = {
            (item.get("format"), item.get("url"))
            for item in existing.get("candidates") or []
        }
        candidates = list(existing.get("candidates") or [])
        for candidate in payload["candidates"]:
            key = (candidate.get("format"), candidate.get("url"))
            if key not in known:
                candidates.append(candidate)
                known.add(key)
        existing.update({
            key: value for key, value in payload.items()
            if key not in ("first_seen_at", "last_seen_at", "status",
                           "candidates")
        })
        existing["candidates"] = candidates
        existing["last_seen_at"] = timestamp
        if existing.get("status") in (None, "", "disappeared"):
            existing["status"] = "discovered"
        updated += 1
    return {"added": added, "updated": updated, "total": len(catalog)}


def persist_discovery(
    paths: CorpusPaths,
    *,
    refs: Sequence[SessionRef],
    years: Dict[str, Dict[str, Any]],
    totals: Dict[str, Any],
    dry_run: bool = False,
) -> Dict[str, int]:
    """Merge refs into the catalog and save the discovery state."""
    if dry_run:
        return {"added": 0, "updated": 0, "total": 0}
    catalog = load_catalog(paths)
    counts = merge_catalog(catalog, refs)
    save_catalog(paths, catalog)
    previous = {}
    from .state import read_json  # local import avoids a cycle at module load

    state_path = paths.state_file("discovery")
    stored = read_json(state_path, {})
    if isinstance(stored, dict):
        previous = dict(stored.get("years") or {})
    previous.update({str(key): value for key, value in years.items()})
    from .state import atomic_write_json

    atomic_write_json(state_path, {
        "years": previous,
        "totals": totals,
        "last_run_at": utc_now(),
    })
    return counts


def discovery_summary(
    refs: Sequence[SessionRef],
    years: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """Return the JSON payload written to ``qa/discovery_summary.json``."""
    by_year: Dict[str, int] = {}
    formats: Dict[str, int] = {}
    no_transcript = 0
    for ref in refs:
        year = ref.session_date[:4] if ref.session_date else "unknown"
        by_year[year] = by_year.get(year, 0) + 1
        seen_formats = {candidate.format for candidate in ref.candidates}
        for fmt in seen_formats:
            formats[fmt] = formats.get(fmt, 0) + 1
        if not seen_formats:
            no_transcript += 1
    return {
        "generated_at": utc_now(),
        "total_sessions": len(refs),
        "by_year": dict(sorted(by_year.items())),
        "by_format": dict(sorted(formats.items())),
        "sessions_without_transcript": no_transcript,
        "per_year": years,
    }
