"""Offline tests for year-window discovery and the session catalog."""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402 — binds the engine roots and loads talos_src
from app import talos_src  # noqa: E402

from talos_src.core.parliament.corpus.discovery import (  # noqa: E402
    DiscoveryError,
    RateLimiter,
    discover_year,
    merge_catalog,
    persist_discovery,
)
from talos_src.core.parliament.corpus.models import SessionRef  # noqa: E402
from talos_src.core.parliament.corpus.state import (  # noqa: E402
    ensure_layout,
    read_json,
    read_jsonl,
)
from talos_src.core.parliament.sessions import (  # noqa: E402
    ParliamentSessionRecord,
    SessionSearchPage,
    parse_session_search_page,
)

NOW = datetime(2026, 11, 18, tzinfo=timezone.utc)


def _record(session_id: str, *, date: str = "01/01/2013",
            title: str = "Συνεδρίαση Α΄",
            pdf: str = "https://www.hellenicparliament.gr/a.pdf"
            ) -> ParliamentSessionRecord:
    return ParliamentSessionRecord(
        session_id=session_id, session_title=title, session_date=date,
        session_details_url="", pdf_transcript_url=pdf)


class FakeClient:
    def __init__(self, pages):
        self.pages = pages
        self.calls = []

    def search_sessions_page(self, **kwargs):
        self.calls.append(dict(kwargs))
        return self.pages[kwargs["page"] - 1]


def _page(records, *, total=None, pages=None, page_no=1):
    return SessionSearchPage(
        records=records, total_reported=total, pages_reported=pages,
        page_no=page_no, search_url="https://example.test")


def test_discover_year_paginates_and_deduplicates():
    client = FakeClient([
        _page([_record("a"), _record("b")], total=3, pages=2, page_no=1),
        _page([_record("b"), _record("c")], total=3, pages=2, page_no=2),
    ])
    report = discover_year(
        client, 2013, refresh="always", throttle=RateLimiter(0), now=NOW)
    assert [ref.session_id for ref in report["refs"]] == ["a", "b", "c"]
    assert [call["page"] for call in client.calls] == [1, 2]
    assert report["stats"]["parsed_count"] == 3
    assert report["stats"]["missing_rows"] == 0
    assert report["stats"]["pages_scanned"] == 2


def test_discover_year_reports_missing_rows():
    client = FakeClient([
        _page([_record("a")], total=3, pages=1, page_no=1),
    ])
    report = discover_year(
        client, 2013, refresh="always", throttle=RateLimiter(0), now=NOW)
    assert report["stats"]["total_reported"] == 3
    assert report["stats"]["missing_rows"] == 2


def test_discover_year_raises_when_reported_rows_are_unparsable():
    client = FakeClient([_page([], total=4, pages=1, page_no=1)])
    with pytest.raises(DiscoveryError, match="no parsable rows"):
        discover_year(client, 2013, refresh="always",
                      throttle=RateLimiter(0), now=NOW)


def test_discover_year_skips_a_fresh_closed_year():
    client = FakeClient([])
    report = discover_year(
        client, 2013, refresh="auto", max_age_days=30, now=NOW,
        throttle=RateLimiter(0),
        previous={"status": "ok",
                  "last_scanned_at": "2026-11-01T00:00:00+00:00"})
    assert report["skipped"] is True
    assert client.calls == []


def test_discover_year_always_rescans_the_current_year():
    client = FakeClient([
        _page([_record("a", date="01/01/2026")], total=1, pages=1)])
    report = discover_year(
        client, 2026, refresh="auto", max_age_days=30, now=NOW,
        throttle=RateLimiter(0),
        previous={"status": "ok",
                  "last_scanned_at": "2026-11-17T00:00:00+00:00"})
    assert report["skipped"] is False
    assert len(client.calls) == 1


def test_discover_year_stops_on_an_empty_page_without_a_summary():
    client = FakeClient([
        _page([_record("a")], total=None, pages=None, page_no=1),
        _page([], total=None, pages=None, page_no=2),
    ])
    report = discover_year(
        client, 2013, refresh="always", throttle=RateLimiter(0), now=NOW)
    assert [ref.session_id for ref in report["refs"]] == ["a"]
    assert [call["page"] for call in client.calls] == [1, 2]


def test_same_day_sittings_get_distinct_fallback_ids():
    page = (
        '<html><body><table>'
        '<tr><td>10/01/2013 (πρωί)</td><td>ΙΕ΄</td><td>Α΄</td>'
        '<td>Α΄</td><td>Πρωινή</td>'
        '<td><a href="/x/a.pdf">pdf</a></td></tr>'
        '<tr><td>10/01/2013 (απόγευμα)</td><td>ΙΕ΄</td><td>Α΄</td>'
        '<td>Β΄</td><td>Απογευματινή</td>'
        '<td><a href="/x/b.pdf">pdf</a></td></tr>'
        '</table></body></html>')
    records = parse_session_search_page(page)
    assert len(records) == 2
    assert records[0].session_id != records[1].session_id
    assert all(item.session_id.startswith("SYN_10012013_")
               for item in records)


def test_merge_catalog_preserves_first_seen_and_merges_candidates():
    ref = SessionRef.from_record(_record("a"))
    catalog = {}
    merge_catalog(catalog, [ref], now="2026-11-18T10:00:00+00:00")
    first_seen = catalog["a"]["first_seen_at"]
    newer = SessionRef.from_record(_record(
        "a", pdf="https://www.hellenicparliament.gr/b.pdf"))
    merge_catalog(catalog, [newer], now="2026-11-18T11:00:00+00:00")
    assert catalog["a"]["first_seen_at"] == first_seen
    assert catalog["a"]["last_seen_at"] == "2026-11-18T11:00:00+00:00"
    assert len(catalog["a"]["candidates"]) == 2


def test_persist_discovery_dry_run_writes_nothing(tmp_path):
    paths = ensure_layout(tmp_path)
    ref = SessionRef.from_record(_record("a"))
    persist_discovery(
        paths, refs=[ref], years={"2013": {"status": "ok"}},
        totals={"sessions": 1}, dry_run=True)
    assert not paths.catalog_file.exists()
    assert not paths.state_file("discovery").exists()


def test_persist_discovery_writes_catalog_and_state(tmp_path):
    paths = ensure_layout(tmp_path)
    ref = SessionRef.from_record(_record("a"))
    persist_discovery(
        paths, refs=[ref], years={"2013": {"status": "ok"}},
        totals={"sessions": 1})
    rows = read_jsonl(paths.catalog_file)
    assert [row["session_id"] for row in rows] == ["a"]
    state = read_json(paths.state_file("discovery"), {})
    assert state["years"]["2013"]["status"] == "ok"
    assert state["totals"]["sessions"] == 1
